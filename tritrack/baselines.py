"""
tritrack/baselines.py
====================
Unified sequential change-point detectors, 12-method ablation wrapper
(single tracks, pairwise OR, symmetric & skewed Tri-track, raw Concat, and
H0 z-scored Concat-z), decoupled causal fault attribution (v1 3-way rule +
v2 H0-calibrated 4-class multi-label), high-statistics ARL0 calibration with
Garwood + Bootstrap 95% CIs, and 6-policy downstream evaluation (cost-matrix
regret + concrete Fog task-queue SLA simulator).
"""

import numpy as np

from tritrack.simulator import (
    FogTaskQueueSimulator,
    arl0_confidence_intervals,
)


# =========================================================================
# 1. BASE ADAPTIVE EWMA-CUSUM DETECTOR
# =========================================================================

class CUSUMDetector:
    """Adaptive EWMA-CUSUM on Euclidean deviation ||x_t - mu_{t-1}||_2."""

    def __init__(
        self,
        kappa=0.05,
        threshold=1.0,
        alpha=0.05,
        refractory=10,
        warmup=20,
    ):
        self.kappa = float(kappa)
        self.threshold = float(threshold)
        self.alpha = float(alpha)
        self.refractory = int(refractory)
        self.warmup = int(warmup)
        self.reset()

    def reset(self):
        self.S = 0.0
        self.mu = None
        self.last_alarm = -10**9
        self.alarms = []

    def step(self, x, t):
        x = np.asarray(x, dtype=np.float32)
        if self.mu is None:
            self.mu = x.copy()
            return 0.0
        dist = float(np.linalg.norm(x - self.mu))
        self.S = max(0.0, self.S + dist - self.kappa)
        alarm = (
            self.S >= self.threshold
            and t >= self.warmup
            and (t - self.last_alarm > self.refractory)
        )
        if alarm:
            self.last_alarm = t
            self.S = 0.0
            self.mu = x.copy()
            self.alarms.append(int(t))
        else:
            self.mu = (1.0 - self.alpha) * self.mu + self.alpha * x
        return self.S


# =========================================================================
# 2. DECOUPLED CAUSAL FAULT ATTRIBUTION (3-WAY v1 & 4-CLASS MULTI-LABEL v2)
# =========================================================================

STRUCTURAL_CLASSES = [
    "node_disruption",
    "link_degradation",
    "topology_reconfig",
]

MULTILABEL_CLASSES = [
    "node_disruption",
    "link_degradation",
    "topology_reconfig",
    "telemetry_drift",
]

SCENARIO_TRUE_STRUCTURAL = {
    "S1->S2": "node_disruption",
    "S1->S3": "link_degradation",
    "S1->S4": "node_disruption",
    "S1->S5": "topology_reconfig",
    "S2->S3": "link_degradation",
    "S1->S6": "node_disruption",
    "S1->S7": "topology_reconfig",
    "S1->S8": "telemetry_drift",
}

SCENARIO_TRUE_MULTILABEL = {
    "S1->S2": ["node_disruption"],
    "S1->S3": ["link_degradation"],
    "S1->S4": ["node_disruption"],
    "S1->S5": ["topology_reconfig"],
    "S2->S3": ["link_degradation"],
    "S1->S6": ["node_disruption", "link_degradation"],
    "S1->S7": ["topology_reconfig"],
    "S1->S8": ["telemetry_drift"],
}


def fit_attribution_h0_params(stats_streams, spec_streams, window=10, warmup=25):
    """Empirically calibrate H0 quantiles for 4-class causal multi-label attribution.

    Eliminates arbitrary magic thresholds by fitting upper quantiles on H0 streams:
      - tau_node      : active node ratio span max(r) - min(r)
      - tau_dens_drop : lagged active edge density drop ref_dens - post_dens
      - tau_dens_rise : lagged active edge density rise post_dens - ref_dens
      - tau_spec      : lagged normalized Laplacian shift ||post_spec - ref_spec||_2
      - tau_telem     : lagged nodal telemetry shift ||post_telem - ref_telem||_2
    """
    node_ranges, dens_drops, dens_rises, spec_shifts, telem_shifts = [], [], [], [], []
    for s_seq, sp_seq in zip(stats_streams, spec_streams):
        n_hist = [float(v[0]) for v in s_seq]
        d_hist = [float(v[1]) / max(float(v[0]) ** 2, 1e-6) for v in s_seq]
        tm_hist = [np.asarray(v[3:6], dtype=np.float64) for v in s_seq]
        sp_arr = [np.asarray(v, dtype=np.float64) for v in sp_seq]
        T = len(s_seq)
        for t in range(warmup, T - window):
            ref_lo = max(0, t - 21)
            ref_hi = max(1, t - 6)
            ref_d = float(np.mean(d_hist[ref_lo:ref_hi]))
            ref_sp = np.mean(sp_arr[ref_lo:ref_hi], axis=0)
            ref_tm = np.mean(tm_hist[ref_lo:ref_hi], axis=0)

            n_seg = n_hist[max(0, t - 1) : t + window + 1]
            node_ranges.append(max(n_seg) - min(n_seg))
            d_post = float(np.mean(d_hist[t : t + window + 1]))
            dens_drops.append(max(0.0, ref_d - d_post))
            dens_rises.append(max(0.0, d_post - ref_d))
            sp_post = np.mean(sp_arr[t : t + window + 1], axis=0)
            spec_shifts.append(float(np.linalg.norm(sp_post - ref_sp)))
            tm_post = np.mean(tm_hist[t : t + window + 1], axis=0)
            telem_shifts.append(float(np.linalg.norm(tm_post - ref_tm)))

    nr = np.asarray(node_ranges, dtype=float)
    dd = np.asarray(dens_drops, dtype=float)
    dr = np.asarray(dens_rises, dtype=float)
    ss = np.asarray(spec_shifts, dtype=float)
    ts = np.asarray(telem_shifts, dtype=float)

    return {
        "tau_node": float(max(np.quantile(nr, 0.995) * 1.15, 1e-3)),
        "tau_dens_drop": float(max(np.quantile(dd, 0.99) * 1.10, 0.005)),
        "tau_dens_rise": float(max(np.quantile(dr, 0.99) * 1.10, 0.005)),
        "tau_spec": float(max(np.quantile(ss, 0.99) * 1.10, 0.05)),
        "tau_telem": float(max(np.quantile(ts, 0.995) * 1.25, 0.035)),
    }


class CausalFaultAttributor:
    """Standalone strictly causal fault-attribution layer attachable to ANY detector."""

    def __init__(self, confirm_window=10, h0_params=None):
        self.confirm_window = int(confirm_window)
        self.h0_params = h0_params or {
            "tau_node": 1e-3,
            "tau_dens_drop": 0.005,
            "tau_dens_rise": 0.005,
            "tau_spec": 0.12,
            "tau_telem": 0.04,
        }
        self.reset()

    def reset(self):
        self._n_hist = []
        self._dens_hist = []
        self._spec_hist = []
        self._telem_hist = []
        self.events = []
        self._open_events = []

    @staticmethod
    def _classify_v1(n_min, n_max, active_dens, ref_dens):
        if (n_max - n_min) > 1e-3:
            return "node_disruption"
        if active_dens < ref_dens - 0.005:
            return "link_degradation"
        return "topology_reconfig"

    def _classify_multilabel_v2(
        self,
        n_min,
        n_max,
        post_dens_seq,
        ref_dens,
        post_spec_mean,
        ref_spec,
        post_telem_mean,
        ref_telem,
    ):
        """H0-calibrated 4-class multi-label causal isolation."""
        labels = []
        p = self.h0_params
        post_dens_mean = float(np.mean(post_dens_seq))
        post_dens_end = float(post_dens_seq[-1])
        node_span = n_max - n_min
        dens_drop = ref_dens - post_dens_mean
        dens_end_drop = ref_dens - post_dens_end
        dens_rise = post_dens_mean - ref_dens
        spec_dev = float(np.linalg.norm(post_spec_mean - ref_spec))
        telem_dev = float(np.linalg.norm(post_telem_mean - ref_telem))

        has_node = node_span > p["tau_node"]
        if has_node:
            labels.append("node_disruption")

        if not has_node:
            has_link = dens_drop > p["tau_dens_drop"]
        else:
            # Distinguish compound churn+link (S6) from pure churn/cascade (S2/S4):
            # require sustained monotonic density erosion (>= 30% drop by window end)
            has_link = (
                dens_drop > p["tau_dens_drop"]
                and dens_end_drop > max(2.5 * p["tau_dens_drop"], 0.30 * ref_dens)
                and (len(post_dens_seq) < 3 or post_dens_seq[-1] < post_dens_seq[0] - 0.005)
            )
        if has_link:
            labels.append("link_degradation")

        has_reconfig = dens_rise > p["tau_dens_rise"] or (
            spec_dev > p["tau_spec"] and not has_link and not has_node
        )
        if has_reconfig:
            labels.append("topology_reconfig")

        # Pure telemetry drift (S8): nodal CPU/mem/battery shift without structural fault
        if (not has_node) and (not has_link) and (not has_reconfig) and telem_dev > p["tau_telem"]:
            labels.append("telemetry_drift")

        if not labels:
            scores = {
                "node_disruption": node_span / max(p["tau_node"], 1e-6),
                "link_degradation": max(0.0, dens_drop) / max(p["tau_dens_drop"], 1e-6),
                "topology_reconfig": max(
                    max(0.0, dens_rise) / max(p["tau_dens_rise"], 1e-6),
                    spec_dev / max(p["tau_spec"], 1e-6),
                ),
                "telemetry_drift": telem_dev / max(p["tau_telem"], 1e-6),
            }
            labels = [max(scores, key=scores.get)]
        return sorted(set(labels))

    def step(self, stats_vec, spec_vec, t, alarm_fired, extra_meta=None):
        n_ratio = float(stats_vec[0])
        active_dens = float(stats_vec[1]) / max(n_ratio * n_ratio, 1e-6)
        spec_arr = np.asarray(spec_vec, dtype=np.float64)
        telem_arr = np.asarray(stats_vec[3:6], dtype=np.float64)

        self._n_hist.append(n_ratio)
        self._dens_hist.append(active_dens)
        self._spec_hist.append(spec_arr)
        self._telem_hist.append(telem_arr)

        if alarm_fired:
            hist_len = len(self._dens_hist)
            ref_lo = max(0, hist_len - 21)
            ref_hi = max(1, hist_len - 6)
            if ref_hi > ref_lo:
                ref_dens = float(np.mean(self._dens_hist[ref_lo:ref_hi]))
                ref_spec = np.mean(self._spec_hist[ref_lo:ref_hi], axis=0)
                ref_telem = np.mean(self._telem_hist[ref_lo:ref_hi], axis=0)
            else:
                ref_dens = self._dens_hist[max(0, hist_len - 2)]
                ref_spec = self._spec_hist[max(0, hist_len - 2)]
                ref_telem = self._telem_hist[max(0, hist_len - 2)]

            n_pre = self._n_hist[max(0, hist_len - 2)]
            n_min = min(n_pre, n_ratio)
            n_max = max(n_pre, n_ratio)

            init_v1 = self._classify_v1(n_min, n_max, active_dens, ref_dens)
            init_ml = self._classify_multilabel_v2(
                n_min,
                n_max,
                [active_dens],
                ref_dens,
                spec_arr,
                ref_spec,
                telem_arr,
                ref_telem,
            )
            ev = {
                "t": int(t),
                "attribution": init_v1,
                "attribution_history": [(int(t), init_v1)],
                "multilabel_v2": init_ml,
                "multilabel_history": [(int(t), init_ml)],
                "_ref_dens": ref_dens,
                "_ref_spec": ref_spec,
                "_ref_telem": ref_telem,
                "_n_min": n_min,
                "_n_max": n_max,
                "_post_dens": [active_dens],
                "_post_spec": [spec_arr],
                "_post_telem": [telem_arr],
            }
            if extra_meta:
                ev.update(extra_meta)
            self.events.append(ev)
            self._open_events.append(ev)

        still_open = []
        for ev in self._open_events:
            if t > ev["t"]:
                ev["_n_min"] = min(ev["_n_min"], n_ratio)
                ev["_n_max"] = max(ev["_n_max"], n_ratio)
                ev["_post_dens"].append(active_dens)
                ev["_post_spec"].append(spec_arr)
                ev["_post_telem"].append(telem_arr)

                new_v1 = self._classify_v1(
                    ev["_n_min"], ev["_n_max"], active_dens, ev["_ref_dens"]
                )
                if new_v1 != ev["attribution"]:
                    ev["attribution"] = new_v1
                    ev["attribution_history"].append((int(t), new_v1))

                new_ml = self._classify_multilabel_v2(
                    ev["_n_min"],
                    ev["_n_max"],
                    ev["_post_dens"],
                    ev["_ref_dens"],
                    np.mean(ev["_post_spec"], axis=0),
                    ev["_ref_spec"],
                    np.mean(ev["_post_telem"], axis=0),
                    ev["_ref_telem"],
                )
                if new_ml != ev["multilabel_v2"]:
                    ev["multilabel_v2"] = new_ml
                    ev["multilabel_history"].append((int(t), new_ml))

            if t - ev["t"] < self.confirm_window:
                still_open.append(ev)
        self._open_events = still_open

    def finalize(self):
        self._open_events = []


# =========================================================================
# 3. GENERALIZED MULTI-TRACK OR FUSION & CONCATENATED DETECTORS
# =========================================================================

class MultiTrackFusion:
    """Symmetric or skewed OR fusion over any subset of {Track1, Track2, Track3}
    with non-truncating confirmation accounting and attached CausalFaultAttributor.
    """

    def __init__(
        self,
        detectors_dict,
        confirm_window=10,
        refractory=10,
        h0_attr_params=None,
    ):
        self.detectors = dict(detectors_dict)
        self.track_names = list(self.detectors.keys())
        self.confirm_window = int(confirm_window)
        self.refractory = int(refractory)
        self.attributor = CausalFaultAttributor(
            confirm_window=confirm_window, h0_params=h0_attr_params
        )
        self.reset()

    def reset(self):
        for det in self.detectors.values():
            det.reset()
        self.attributor.reset()
        self.alarms = []
        self.last_alarm = -10**9
        self._open_track_events = []

    @property
    def events(self):
        return self.attributor.events

    def step(self, stats_vec, ph_vec, spec_vec, t):
        vec_map = {"Track1": stats_vec, "Track2": ph_vec, "Track3": spec_vec}
        fired = {}
        for name, det in self.detectors.items():
            det.step(vec_map[name], t)
            fired[name] = bool(det.alarms and det.alarms[-1] == t)

        any_fired = any(fired.values())
        triggered_now = False
        extra_meta = None
        if any_fired and (t - self.last_alarm > self.refractory):
            triggered_now = True
            self.last_alarm = t
            self.alarms.append(int(t))
            triggers = [name for name in self.track_names if fired[name]]
            extra_meta = {
                "triggers": triggers,
                "t_tracks": {
                    name: (int(t) if fired[name] else None)
                    for name in self.track_names
                },
                "n_tracks": len(triggers),
                "t_confirm": int(t) if len(triggers) >= 2 else None,
                "confirm_latency": 0 if len(triggers) >= 2 else None,
                "status": "confirmed" if len(triggers) >= 2 else "pending",
            }

        self.attributor.step(
            stats_vec, spec_vec, t, alarm_fired=triggered_now, extra_meta=extra_meta
        )
        if triggered_now:
            self._open_track_events.append(self.attributor.events[-1])

        still_open = []
        for ev in self._open_track_events:
            for name in self.track_names:
                if fired[name] and ev["t_tracks"][name] is None:
                    ev["t_tracks"][name] = int(t)
            n_active = sum(1 for v in ev["t_tracks"].values() if v is not None)
            ev["n_tracks"] = n_active
            if ev["t_confirm"] is None and n_active >= 2:
                ev["t_confirm"] = int(t)
                ev["confirm_latency"] = int(t - ev["t"])
                ev["status"] = "confirmed"
            if t - ev["t"] >= self.confirm_window:
                if ev["status"] == "pending":
                    ev["status"] = "single_track"
            else:
                still_open.append(ev)
        self._open_track_events = still_open
        return triggered_now

    def finalize(self):
        for ev in self._open_track_events:
            if ev["status"] == "pending":
                ev["status"] = "single_track"
        self._open_track_events = []
        self.attributor.finalize()


class ConcatCUSUMWrapper:
    """Single-CUSUM baseline on raw or H0 z-score concatenated track vectors."""

    def __init__(
        self,
        tracks,
        kappa,
        threshold,
        mean_h0=None,
        std_h0=None,
        confirm_window=10,
        refractory=10,
        warmup=20,
        h0_attr_params=None,
    ):
        self.tracks = tuple(tracks)
        self.det = CUSUMDetector(
            kappa=kappa,
            threshold=threshold,
            alpha=0.05,
            refractory=refractory,
            warmup=warmup,
        )
        self.mean_h0 = None if mean_h0 is None else np.asarray(mean_h0, dtype=np.float32)
        self.std_h0 = (
            None
            if std_h0 is None
            else np.maximum(np.asarray(std_h0, dtype=np.float32), 1e-2)
        )
        self.attributor = CausalFaultAttributor(
            confirm_window=confirm_window, h0_params=h0_attr_params
        )
        self.reset()

    def reset(self):
        self.det.reset()
        self.attributor.reset()

    @property
    def alarms(self):
        return self.det.alarms

    @property
    def events(self):
        return self.attributor.events

    def _concat(self, stats_vec, ph_vec, spec_vec):
        vmap = {"Track1": stats_vec, "Track2": ph_vec, "Track3": spec_vec}
        vec = np.concatenate([vmap[k] for k in self.tracks]).astype(np.float32)
        if self.mean_h0 is not None and self.std_h0 is not None:
            vec = (vec - self.mean_h0) / self.std_h0
        return vec

    def step(self, stats_vec, ph_vec, spec_vec, t):
        vec = self._concat(stats_vec, ph_vec, spec_vec)
        self.det.step(vec, t)
        fired = bool(self.det.alarms and self.det.alarms[-1] == t)
        self.attributor.step(
            stats_vec,
            spec_vec,
            t,
            alarm_fired=fired,
            extra_meta={"n_tracks": 1, "confirm_latency": None} if fired else None,
        )
        return fired

    def finalize(self):
        self.attributor.finalize()


# =========================================================================
# 4. HIGH-STATISTICS CALIBRATION & ARL0 ESTIMATION WITH 95% CIs
# =========================================================================

def calibrate_cusum_kappa(stream_list, alpha=0.05, warmup=10, k_sigma=1.0):
    devs = []
    for seq in stream_list:
        mu = None
        for t, x in enumerate(seq):
            x = np.asarray(x, dtype=np.float32)
            if mu is None:
                mu = x.copy()
                continue
            d = float(np.linalg.norm(x - mu))
            if t >= warmup:
                devs.append(d)
            mu = (1.0 - alpha) * mu + alpha * x
    arr = np.asarray(devs, dtype=float)
    return max(float(arr.mean() + k_sigma * arr.std()), 1e-4)


def calibrate_threshold_empirical(
    det_factory,
    stream_list,
    target_alpha=0.005,
    warmup=20,
    lo=1e-4,
    hi=10.0,
    max_hi=1e5,
    n_iter=20,
):
    def _eval(thresh):
        total_alarms = 0
        total_active = 0
        for seq in stream_list:
            det = det_factory(thresh)
            for t, x in enumerate(seq):
                det.step(x, t)
            total_alarms += sum(1 for a in det.alarms if a >= warmup)
            total_active += max(len(seq) - warmup, 0)
        return total_alarms / max(total_active, 1), total_alarms, total_active

    cur_hi = float(hi)
    alpha_hi, k_hi, N_tot = _eval(cur_hi)
    while alpha_hi > target_alpha and cur_hi < max_hi:
        cur_hi = min(cur_hi * 2.0, max_hi)
        alpha_hi, k_hi, N_tot = _eval(cur_hi)

    cur_lo = float(lo)
    best_th, best_alpha, best_k = cur_hi, alpha_hi, k_hi
    for _ in range(n_iter):
        mid = 0.5 * (cur_lo + cur_hi)
        a_mid, k_mid, _ = _eval(mid)
        if a_mid <= target_alpha:
            best_th, best_alpha, best_k = mid, a_mid, k_mid
            cur_hi = mid
        else:
            cur_lo = mid
    return float(best_th), float(best_alpha), int(best_k), int(N_tot)


def estimate_wrapper_arl0_with_ci(wrapper_factory, streams_dict, warmup=20):
    """Estimate ARL0 + Garwood & Episode-Bootstrap 95% CIs on any detector wrapper."""
    ep_counts, ep_steps, first_rls = [], [], []
    n_eps = len(streams_dict["stats"])
    for ep in range(n_eps):
        det = wrapper_factory()
        s_seq = streams_dict["stats"][ep]
        p_seq = streams_dict["ph"][ep]
        sp_seq = streams_dict["spec"][ep]
        for t in range(len(s_seq)):
            det.step(s_seq[t], p_seq[t], sp_seq[t], t)
        det.finalize()
        active = [a for a in det.alarms if a >= warmup]
        active_len = max(len(s_seq) - warmup, 0)
        ep_counts.append(len(active))
        ep_steps.append(active_len)
        first_rls.append(float(active[0] - warmup) if active else float(active_len))

    res = arl0_confidence_intervals(ep_counts, ep_steps)
    res["mean_first_rl_censored"] = float(np.mean(first_rls))
    return res


# =========================================================================
# 5. DOWNSTREAM SCHEDULER EVALUATION (COST-MATRIX REGRET + FOG TASK-QUEUE SLA)
# =========================================================================

SCHEDULER_COST_TABLE = {
    "S1_nominal": {"nominal": 0.00, "conservative": 0.15, "aggressive": 0.60},
    "S2_churn": {"nominal": 1.00, "conservative": 0.55, "aggressive": 0.15},
    "S3_link_degradation": {"nominal": 0.45, "conservative": 0.10, "aggressive": 0.55},
    "S4_cascading": {"nominal": 1.00, "conservative": 0.60, "aggressive": 0.15},
    "S5_reconfig": {"nominal": 0.85, "conservative": 0.45, "aggressive": 0.15},
    "S6_compound_churn_link": {"nominal": 1.00, "conservative": 0.45, "aggressive": 0.25},
    "S7_isodensity_rewiring": {"nominal": 0.80, "conservative": 0.40, "aggressive": 0.15},
    "S8_telemetry_drift": {"nominal": 0.60, "conservative": 0.15, "aggressive": 0.45},
}

ATTRIBUTION_TO_MODE = {
    "node_disruption": "aggressive",
    "link_degradation": "conservative",
    "topology_reconfig": "aggressive",
    "telemetry_drift": "conservative",
}


def _optimal_mode_for_regime(regime):
    costs = SCHEDULER_COST_TABLE[regime]
    return min(costs, key=costs.get)


def _optimal_step_cost(regime):
    return min(SCHEDULER_COST_TABLE[regime].values())


def _extract_causal_mode_schedule(events, start_mode, use_multilabel=False):
    updates = {}
    latched_idx = None
    for idx, ev in enumerate(events):
        hist = ev["multilabel_history"] if use_multilabel else ev["attribution_history"]
        for t_upd, lbl in hist:
            if use_multilabel:
                if "node_disruption" in lbl or "topology_reconfig" in lbl:
                    mode = "aggressive"
                else:
                    mode = "conservative"
            else:
                mode = ATTRIBUTION_TO_MODE[lbl]
            if latched_idx is None:
                if mode != start_mode:
                    latched_idx = idx
                    updates[int(t_upd)] = mode
            elif latched_idx == idx:
                updates[int(t_upd)] = mode
        if latched_idx is not None:
            break
    return updates


def evaluate_downstream_policies(
    regime_at,
    scalar_spec_alarms,
    attributed_models_events,
    graph_seq=None,
    queue_seed=0,
    use_multilabel=False,
):
    """Evaluate timeout-free downstream scheduling policies on BOTH:
      1. Cumulative operational regret (cost matrix)
      2. Concrete Fog task-queue SLA violation rate (%) & mean latency (ms)

    Policies:
      - Static-PreRegime
      - Scalar-Aggressive (triggered by CUSUM-T3 Spec)
      - Scalar-Conservative (triggered by CUSUM-T3 Spec)
      - Attributed-<ModelName> for every model in `attributed_models_events`
        (e.g., CUSUM-T1, CUSUM-T3 (Spec), OR(T1,T3) @a/2, Tri-track @a/3)
    """
    T = len(regime_at)
    start_mode = _optimal_mode_for_regime(regime_at[0])
    scalar_set = set(int(a) for a in scalar_spec_alarms)

    attr_schedules = {
        f"Attributed-{m}": _extract_causal_mode_schedule(evs, start_mode, use_multilabel)
        for m, evs in attributed_models_events.items()
    }

    policies = (
        ["Static-PreRegime", "Scalar-Aggressive", "Scalar-Conservative"]
        + list(attr_schedules.keys())
    )
    modes = {p: start_mode for p in policies}
    regret = {p: 0.0 for p in policies}
    sla_viols = {p: [] for p in policies}
    latencies = {p: [] for p in policies}

    q_sims = (
        {p: FogTaskQueueSimulator(seed=queue_seed) for p in policies}
        if graph_seq is not None
        else None
    )

    for t in range(T):
        reg = regime_at[t]
        opt_c = _optimal_step_cost(reg)

        if t in scalar_set:
            modes["Scalar-Aggressive"] = "aggressive"
            modes["Scalar-Conservative"] = "conservative"
        for pname, upd in attr_schedules.items():
            if t in upd:
                modes[pname] = upd[t]

        for p in policies:
            regret[p] += SCHEDULER_COST_TABLE[reg][modes[p]] - opt_c
            if q_sims is not None:
                A_t, X_t = graph_seq[t]
                sv, lat = q_sims[p].step_metrics(A_t, X_t, reg, modes[p])
                sla_viols[p].append(sv)
                latencies[p].append(lat)

    out = {"regret": regret}
    if q_sims is not None:
        out["sla_violation_rate"] = {p: float(np.mean(sla_viols[p])) for p in policies}
        out["mean_latency_ms"] = {p: float(np.mean(latencies[p])) for p in policies}
    return out
