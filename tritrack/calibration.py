"""
tritrack/calibration.py
===============
Building blocks for the calibrated-ARL0 experiments of the
Tri-track manuscript (major comments M1-M6):

  * GradedFogGraphGenerator  - same simulator as fog_sim_unified, with a single
                               `intensity` knob per fault type (M3).
  * simulate_dataset         - parallel feature-stream generation (T1/T2/T3 +
                               node liveness), cached to .npz.
  * batch_cusum / fuse_or    - vectorised, alarm-for-alarm re-implementation of
                               baselines_unified.CUSUMDetector and the OR fusion
                               of MultiTrackFusion (checked in
                               tests/test_revision_equivalence.py), so that very
                               long ARL0 runs (10^6 steps) are tractable (M1/M2).
  * calibrate_thresholds     - threshold search for many target ARL0 at once.
  * heartbeat_alarms         - timeout heartbeat failure detector baseline (M6).
  * run_online_recal         - Tri-track with online re-calibration after each
                               alarm, no prior knowledge of the new regime (M5).
  * emulate_mobile_fog_trace / inject_fault / trace_episode_features
                             - trace-driven evaluation through the existing
                               RealTraceGraphStream CSV adapter (M4).

Nothing in the v1 (*_clean.py) or v2 (*_unified.py) files is modified, so the
results already reported in the paper remain reproducible.
"""

import csv
import os
import tempfile
from multiprocessing import Pool

import numpy as np

from tritrack.simulator import (
    FogGraphGenerator,
    RealTraceGraphStream,
    arl0_confidence_intervals,
    compute_graph_stats,
    compute_ph_signature,
    compute_spectral_signature,
)

FEATURES = ("stats", "ph", "spec")


# =========================================================================
# 1. GRADED-INTENSITY SIMULATOR (M3)
# =========================================================================

class GradedFogGraphGenerator(FogGraphGenerator):
    """FogGraphGenerator with a tunable per-step fault intensity.

    intensity=None reproduces the original generator exactly. Otherwise the
    meaning of `intensity` depends on the regime:
      S2_churn               expected fraction of nodes toggled per step
                             (Binomial(M0, p); original ~U(0.05, 0.15))
      S3_link_degradation    probability that each active edge fails per step
                             (original: 6 % of active edges per step)
      S5_reconfig            density multiplier of the re-drawn graph
                             (original: 2.0)
      S7_isodensity_rewiring fraction of cross-zone edges rewired per step
                             (original: 0.60)
      S8_telemetry_drift     drift rate per step (original: 0.04)
    """

    GRADED = (
        "S2_churn",
        "S3_link_degradation",
        "S5_reconfig",
        "S7_isodensity_rewiring",
        "S8_telemetry_drift",
    )

    def __init__(self, *args, intensity=None, **kwargs):
        self.intensity = None if intensity is None else float(intensity)
        super().__init__(*args, **kwargs)

    def _toggle_nodes(self, idx):
        for i in idx:
            if self.alive[i]:
                self.alive[i] = False
                self.adj[i, :] = 0.0
                self.adj[:, i] = 0.0
            else:
                self._revive_node(int(i))
        if int(self.alive.sum()) < self.M0 // 2:
            dead = np.where(~self.alive)[0]
            need = (self.M0 // 2) - int(self.alive.sum())
            for i in self.rng.choice(dead, size=need, replace=False):
                self._revive_node(int(i))

    def step(self, regime, t):
        if self.intensity is None or regime not in self.GRADED:
            return super().step(regime, t)
        p = self.intensity
        noise = self.rng.normal(0.0, self.feat_sigma, size=self.features.shape).astype(np.float32)
        self.features = np.clip(
            self.mu_feat + self.phi * (self.features - self.mu_feat) + noise, 0.0, 1.0
        )
        self._cascade_next.clear()
        if regime == "S2_churn":
            n_toggle = int(self.rng.binomial(self.M0, p))
            if n_toggle > 0:
                self._toggle_nodes(self.rng.choice(self.M0, size=n_toggle, replace=False))
        elif regime == "S3_link_degradation":
            iu, ju = np.triu_indices(self.M0, k=1)
            existing = np.where((self.adj[iu, ju] > 0.5) & self.alive[iu] & self.alive[ju])[0]
            if len(existing) > 0:
                drop = existing[self.rng.random(len(existing)) < p]
                self.adj[iu[drop], ju[drop]] = 0.0
                self.adj[ju[drop], iu[drop]] = 0.0
        elif regime == "S5_reconfig":
            self.alive = np.ones(self.M0, dtype=bool)
            self.adj = self._erdos_renyi(self.M0, min(0.40, p * self._eq_p))
        elif regime == "S7_isodensity_rewiring":
            self._isodensity_edge_rewiring(swap_frac=p)
        elif regime == "S8_telemetry_drift":
            self._nominal_edge_flicker()
            self._drift_step += 1
            shift = min(0.35, p * self._drift_step)
            self.features[:, 0] = np.clip(self.features[:, 0] + shift, 0.0, 1.0)
            self.features[:, 1] = np.clip(self.features[:, 1] + 0.75 * shift, 0.0, 1.0)
            self.features[:, 2] = np.clip(self.features[:, 2] - 0.60 * shift, 0.0, 1.0)
        return self.get_graph()


def extract_features(A, X, M0, k_spec=10):
    return (
        compute_graph_stats(A, X, M0=M0),
        compute_ph_signature(A, X, max_dim=1)["features"],
        compute_spectral_signature(A, k=k_spec, normalized=True),
    )


def simulate_episode(job):
    """job = (topology, M, seed, r0, r1, ct, T, intensity).

    Same protocol as run_unified_reviewer_suite.run_episode: 30 burn-in steps
    when r0 != S1, regime r0 for t < ct and r1 for t >= ct. The intensity knob
    only applies to the post-change regime r1.
    """
    topology, M, seed, r0, r1, ct, T, intensity = job
    gen = GradedFogGraphGenerator(M, topology_mode=topology, seed=seed, intensity=None)
    if r0 != "S1_nominal":
        for tb in range(30):
            gen.step(r0, -30 + tb)
    out = {
        "stats": np.zeros((T, 6), np.float32),
        "ph": np.zeros((T, 6), np.float32),
        "spec": np.zeros((T, 10), np.float32),
        "alive": np.zeros((T, M), bool),
    }
    for t in range(T):
        if t == ct:
            gen.intensity = None if intensity is None else float(intensity)
        A, X = gen.step(r0 if t < ct else r1, t)
        s, p, sp = extract_features(A, X, M)
        out["stats"][t], out["ph"][t], out["spec"][t] = s, p, sp
        out["alive"][t] = gen.alive
    return out


def simulate_dataset(
    r0, r1, ct, T, n_eps, seed_base, topology="paper", M=32, intensity=None,
    procs=4, cache_dir=None, tag=None,
):
    """Generate n_eps episodes and stack them into (N, T, d) arrays."""
    cache_path = None
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        key = tag or f"{topology}_M{M}_{r0}_{r1}_ct{ct}_T{T}_N{n_eps}_s{seed_base}_i{intensity}"
        cache_path = os.path.join(cache_dir, key.replace(">", "").replace(" ", "") + ".npz")
        if os.path.exists(cache_path):
            z = np.load(cache_path)
            return {k: z[k] for k in z.files}
    jobs = [(topology, M, seed_base + e, r0, r1, ct, T, intensity) for e in range(n_eps)]
    if procs > 1:
        with Pool(procs) as pool:
            eps = pool.map(simulate_episode, jobs, chunksize=max(1, n_eps // (8 * procs)))
    else:
        eps = [simulate_episode(j) for j in jobs]
    data = {k: np.stack([e[k] for e in eps]) for k in eps[0]}
    if cache_path is not None:
        np.savez_compressed(cache_path, **data)
    return data


# =========================================================================
# 2. VECTORISED EWMA-CUSUM, OR FUSION, CALIBRATION (M1 / M2)
# =========================================================================

def kappa_and_dev_stats(X, alpha=0.05, warmup=10, k_sigma=1.0):
    """Vectorised baselines_unified.calibrate_cusum_kappa over (N, T, d).

    Returns (kappa, mean_dev, std_dev)."""
    X = np.asarray(X, np.float32)
    N, T, _ = X.shape
    mu = X[:, 0].copy()
    a, b = np.float32(alpha), np.float32(1.0 - alpha)
    devs = []
    for t in range(1, T):
        d = np.linalg.norm(X[:, t] - mu, axis=1)
        if t >= warmup:
            devs.append(d.astype(np.float64))
        mu = b * mu + a * X[:, t]
    arr = np.concatenate(devs)
    m, s = float(arr.mean()), float(arr.std())
    return max(m + k_sigma * s, 1e-4), m, s


def batch_cusum(X, kappa, thresholds, alpha=0.05, refractory=10, warmup=20):
    """Alarm-for-alarm vectorisation of baselines_unified.CUSUMDetector.

    X: (N, T, d) feature streams (one detector reset per episode).
    thresholds: (H,) thresholds evaluated in parallel.
    Returns a boolean alarm array of shape (H, N, T).
    """
    X = np.asarray(X, np.float32)
    N, T, d = X.shape
    th = np.atleast_1d(np.asarray(thresholds, dtype=np.float64))
    H = len(th)
    mu = np.repeat(X[None, :, 0, :], H, axis=0)
    S = np.zeros((H, N))
    last = np.full((H, N), -(10**9), dtype=np.int64)
    alarms = np.zeros((H, N, T), dtype=bool)
    a, b = np.float32(alpha), np.float32(1.0 - alpha)
    thc = th[:, None]
    kappa = float(kappa)
    for t in range(1, T):
        x = X[None, :, t, :]
        diff = x - mu
        dist = np.sqrt(np.einsum("hnd,hnd->hn", diff, diff))
        S = np.maximum(0.0, S + dist.astype(np.float64) - kappa)
        mu = b * mu + a * x
        if t >= warmup:
            al = (S >= thc) & ((t - last) > refractory)
            if al.any():
                S[al] = 0.0
                last[al] = t
                mu[al] = np.broadcast_to(x, mu.shape)[al]
                alarms[:, :, t] = al
    return alarms


def fuse_or(alarm_list, refractory=10):
    """OR fusion with a fusion-level refractory period (MultiTrackFusion)."""
    any_ = np.logical_or.reduce([np.asarray(a, bool) for a in alarm_list])
    N, T = any_.shape
    out = np.zeros_like(any_)
    last = np.full(N, -(10**9), dtype=np.int64)
    for t in range(T):
        f = any_[:, t] & ((t - last) > refractory)
        out[:, t] = f
        last[f] = t
    return out


def alarm_rate(alarms, warmup=20):
    """Alarms per active step for an (H, N, T) or (N, T) array."""
    a = np.asarray(alarms)
    if a.ndim == 2:
        a = a[None]
    N, T = a.shape[1], a.shape[2]
    k = a[:, :, warmup:].sum(axis=(1, 2))
    return k / float(N * max(T - warmup, 1)), k


def calibrate_thresholds(X, kappa, target_rates, warmup=20, refractory=10,
                         n_refine=3, n_grid=40, runner=None):
    """Smallest threshold whose (monotone-envelope) empirical alarm rate on the
    calibration streams is <= each target rate.

    Same criterion as baselines_unified.calibrate_threshold_empirical, but all
    targets are searched at once with batched grid refinement.
    `runner(X, thresholds) -> (H, N, T) alarms` replaces the EWMA-CUSUM for
    other statistics (e.g. the MEWMA fusion); `kappa` then only sets the
    scale of the initial threshold grid.
    Returns {target_rate: (threshold, achieved_rate, n_alarms)}.
    """
    targets = sorted(set(float(r) for r in target_rates))
    evaluated = {}

    def _eval(hs):
        hs = np.asarray(sorted(set(float(h) for h in hs if h not in evaluated)))
        if len(hs) == 0:
            return
        for i in range(0, len(hs), 64):
            chunk = hs[i:i + 64]
            if runner is None:
                al = batch_cusum(X, kappa, chunk, refractory=refractory, warmup=warmup)
            else:
                al = runner(X, chunk)
            r, k = alarm_rate(al, warmup)
            for h, rr, kk in zip(chunk, r, k):
                evaluated[float(h)] = (float(rr), int(kk))

    hi = kappa * 1e3
    _eval(kappa * np.geomspace(1e-2, 1e3, n_grid))
    while evaluated[max(evaluated)][0] > min(targets) and hi < kappa * 1e7:
        hi *= 10.0
        _eval(np.geomspace(hi / 10.0, hi, 8))

    def _envelope():
        hs = np.array(sorted(evaluated))
        rs = np.array([evaluated[h][0] for h in hs])
        env = np.maximum.accumulate(rs[::-1])[::-1]
        return hs, rs, env

    for _ in range(n_refine):
        hs, rs, env = _envelope()
        new = []
        for r in targets:
            j = int(np.argmax(env <= r)) if np.any(env <= r) else len(hs) - 1
            if j > 0:
                new.extend(np.linspace(hs[j - 1], hs[j], 12)[1:-1])
        _eval(new)

    hs, rs, env = _envelope()
    out = {}
    for r in targets:
        j = int(np.argmax(env <= r)) if np.any(env <= r) else len(hs) - 1
        h = float(hs[j])
        out[r] = (h, evaluated[h][0], evaluated[h][1])
    return out


def delay_metrics(alarms, ct, warmup=20, paper_horizon=40, n_boot=2000, seed=0):
    """Detection-delay metrics for an (N, T) alarm array with change at ct."""
    a = np.asarray(alarms, bool)
    N, T = a.shape
    horizon = T - ct
    delays = np.full(N, np.nan)
    for e in range(N):
        idx = np.flatnonzero(a[e, ct:])
        if len(idx):
            delays[e] = idx[0]
    det = ~np.isnan(delays)
    cens_full = np.where(det, delays, horizon)
    det40 = det & (np.nan_to_num(delays, nan=1e9) < paper_horizon)
    cens40 = np.where(det40, delays, paper_horizon)
    rng = np.random.default_rng(seed)
    bi = rng.integers(0, N, size=(n_boot, N))
    boot = cens_full[bi].mean(axis=1)
    fa = a[:, warmup:ct].sum()
    return {
        "n_episodes": int(N),
        "post_change_horizon": int(horizon),
        "mean_delay_censored": float(cens_full.mean()),
        "mean_delay_censored_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
        "miss_rate": float(1.0 - det.mean()),
        "cond_mean_delay": float(np.nanmean(delays)) if det.any() else None,
        "median_delay_censored": float(np.median(cens_full)),
        "mean_delay_censored_h40": float(cens40.mean()),
        "miss_rate_h40": float(1.0 - det40.mean()),
        "pre_change_false_alarms": int(fa),
        "pre_change_far": float(fa / max(N * (ct - warmup), 1)),
    }


def arl0_from_alarms(alarms, warmup=20):
    a = np.asarray(alarms, bool)
    counts = a[:, warmup:].sum(axis=1)
    steps = np.full(a.shape[0], a.shape[1] - warmup)
    res = arl0_confidence_intervals(counts, steps, n_boot=2000)
    zero = int(res["alarms"]) == 0
    return {
        "alarms": int(res["alarms"]),
        "active_steps": int(res["active_steps"]),
        # no alarm: the rate estimate is 0 and ARL0 is unbounded; report the
        # Garwood lower bound instead of the exposure (fog_sim_unified keeps
        # the exposure for backward compatibility with the v2 outputs)
        "arl0": None if zero else res["arl0"],
        "arl0_censored": zero,
        "arl0_lower_bound_garwood": res["arl0_ci_garwood"][0] if zero else None,
        "arl0_ci_garwood": res["arl0_ci_garwood"],
        "arl0_ci_boot": res["arl0_ci_boot"],
    }


# =========================================================================
# 3. HEARTBEAT FAILURE-DETECTOR BASELINE (M6)
# =========================================================================

def heartbeat_raw(alive, p_loss, taus, seed):
    """Timeout heartbeat detector.

    Every alive node sends one heartbeat per step; each heartbeat is lost
    independently with probability p_loss. A node is suspected once tau
    consecutive heartbeats are missing. Returns (len(taus), N, T) booleans that
    are True when at least one node becomes newly suspected at step t.
    """
    alive = np.asarray(alive, bool)
    N, T, M = alive.shape
    rng = np.random.default_rng(seed)
    counters = np.zeros((N, M), np.int32)
    taus = list(taus)
    out = np.zeros((len(taus), N, T), bool)
    for t in range(T):
        recv = alive[:, t] & (rng.random((N, M), dtype=np.float32) >= p_loss)
        counters = np.where(recv, 0, counters + 1)
        for i, tau in enumerate(taus):
            out[i, :, t] = (counters == tau).any(axis=1)
    return out


def apply_refractory(raw, refractory=10, warmup=20):
    raw = np.asarray(raw, bool)
    single = raw.ndim == 2
    if single:
        raw = raw[None]
    H, N, T = raw.shape
    out = np.zeros_like(raw)
    last = np.full((H, N), -(10**9), dtype=np.int64)
    for t in range(warmup, T):
        f = raw[:, :, t] & ((t - last) > refractory)
        out[:, :, t] = f
        last[f] = t
    return out[0] if single else out


# =========================================================================
# 4. ONLINE RE-CALIBRATION (M5)
# =========================================================================

def run_online_recal(Xs, kappas, hs, dev_stds, window=40, alpha=0.05, refractory=10,
                     warmup=20):
    """OR-fused EWMA-CUSUM tracks with online re-calibration.

    Thresholds start from the S1 (nominal) calibration only. After every fused
    alarm all tracks reset their reference to the current vector and stay
    muted for `window` steps while the feature vectors are collected. Each track then
    sets kappa' = mean' + std' of those deviations (the same rule as offline
    calibration) and h' = h_S1 * std' / std_S1. If the deviations of the new
    regime have the same shape as on S1 up to location and scale, the CUSUM
    increments d - kappa are then the S1 increments times std'/std_S1, so the
    S1 false-alarm calibration carries over. No data from the new regime is
    needed beforehand.

    Xs: list of (T, d) arrays, one per track. Returns (alarm_times,
    recal_end_times).
    """
    n_tr = len(Xs)
    T = Xs[0].shape[0]
    k0 = [float(k) for k in kappas]
    h0 = [float(h) for h in hs]
    s0 = [max(float(v), 1e-9) for v in dev_stds]
    kap, thr = list(k0), list(h0)
    mu = [np.asarray(X[0], np.float32).copy() for X in Xs]
    S = [0.0] * n_tr
    last = [-(10**9)] * n_tr
    a, b = np.float32(alpha), np.float32(1.0 - alpha)
    fused_last = -(10**9)
    recal_until = -1
    rec_start = -1
    buf = [[] for _ in range(n_tr)]
    alarms, recal_ends = [], []
    for t in range(1, T):
        fired = False
        in_recal = t <= recal_until
        for i in range(n_tr):
            x = Xs[i][t]
            dist = float(np.linalg.norm(x - mu[i]))
            if in_recal:
                buf[i].append(np.asarray(x, np.float32))
                mu[i] = b * mu[i] + a * x
                continue
            S[i] = max(0.0, S[i] + dist - kap[i])
            if S[i] >= thr[i] and t >= warmup and (t - last[i]) > refractory:
                last[i] = t
                S[i] = 0.0
                mu[i] = np.asarray(x, np.float32).copy()
                fired = True
            else:
                mu[i] = b * mu[i] + a * x
        if in_recal and t == recal_until:
            for i in range(n_tr):
                # replay the EWMA over the window, started at the window mean,
                # so that the deviations are not inflated by the start-up
                # transient of the reference
                Xw = np.stack(buf[i])
                m_ref = Xw.mean(axis=0).astype(np.float32)
                d = []
                for xw in Xw:
                    d.append(float(np.linalg.norm(xw - m_ref)))
                    m_ref = b * m_ref + a * xw
                d = np.asarray(d)
                kap[i] = max(float(d.mean() + d.std()), 1e-4)
                thr[i] = h0[i] * max(float(d.std()), 1e-9) / s0[i]
                mu[i] = m_ref
                S[i] = 0.0
            recal_ends.append(t)
        if fired and (t - fused_last) > refractory:
            fused_last = t
            alarms.append(t)
            rec_start = t
            recal_until = t + window
            for i in range(n_tr):
                mu[i] = np.asarray(Xs[i][t], np.float32).copy()
                S[i] = 0.0
                buf[i] = []
    return alarms, recal_ends


def _recal_job(job):
    Xs, kappas, hs, dev_stds, window = job
    return run_online_recal(Xs, kappas, hs, dev_stds, window=window)


def run_online_recal_many(X_by_track, kappas, hs, dev_stds, window, procs=4):
    """X_by_track: list of (N, T, d). Returns list of (alarms, recal_ends)."""
    N = X_by_track[0].shape[0]
    jobs = [([X[e] for X in X_by_track], kappas, hs, dev_stds, window) for e in range(N)]
    if procs > 1:
        with Pool(procs) as pool:
            return pool.map(_recal_job, jobs, chunksize=max(1, N // (4 * procs)))
    return [_recal_job(j) for j in jobs]


# =========================================================================
# 5. TRACE-DRIVEN EVALUATION THROUGH RealTraceGraphStream (M4)
# =========================================================================

def emulate_mobile_fog_trace(n_nodes=40, T=400, seed=0, radio=0.25,
                             link_rel=0.9, speed=(0.004, 0.015)):
    """Random-waypoint wireless Fog/Edge emulator, independent of
    FogGraphGenerator. Returns (edges_by_step, nodes_by_step):
      edges_by_step[t] = list of (u, v)
      nodes_by_step[t] = {node_id: (cpu, mem, battery, heartbeat)}
    Links exist when two nodes are within radio range and the link is up
    (each in-range link is up with probability link_rel at each step).
    """
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, 1, (n_nodes, 2))
    way = rng.uniform(0, 1, (n_nodes, 2))
    spd = rng.uniform(speed[0], speed[1], n_nodes)
    base_cpu = rng.uniform(0.2, 0.5, n_nodes)
    battery = rng.uniform(0.7, 1.0, n_nodes)
    cpu = base_cpu.copy()
    edges_by_step, nodes_by_step = [], []
    iu, ju = np.triu_indices(n_nodes, k=1)
    for _ in range(T):
        vec = way - pos
        dist = np.linalg.norm(vec, axis=1)
        arrive = dist <= spd
        pos = np.where(arrive[:, None], way, pos + vec / np.maximum(dist, 1e-9)[:, None] * spd[:, None])
        n_new = int(arrive.sum())
        if n_new:
            way[arrive] = rng.uniform(0, 1, (n_new, 2))
            spd[arrive] = rng.uniform(speed[0], speed[1], n_new)
        d = np.linalg.norm(pos[iu] - pos[ju], axis=1)
        up = (d < radio) & (rng.random(len(d)) < link_rel)
        e = list(zip(iu[up].tolist(), ju[up].tolist()))
        deg = np.bincount(np.concatenate([iu[up], ju[up]]), minlength=n_nodes) / (n_nodes - 1)
        cpu = 0.85 * cpu + 0.15 * (base_cpu + 0.3 * deg) + rng.normal(0, 0.01, n_nodes)
        battery = np.clip(battery - 0.0004 - 0.0004 * cpu + rng.normal(0, 0.0005, n_nodes), 0.05, 1.0)
        mem = np.clip(0.8 * cpu + rng.normal(0, 0.01, n_nodes), 0, 1)
        nodes = {
            i: (float(np.clip(cpu[i], 0, 1)), float(mem[i]), float(battery[i]), 1.0)
            for i in range(n_nodes)
        }
        edges_by_step.append(e)
        nodes_by_step.append(nodes)
    return edges_by_step, nodes_by_step


TRACE_FAULTS = ("node_crash", "link_degradation", "partition", "telemetry_drift")


def inject_fault(edges_by_step, nodes_by_step, fault, t_fault, seed=0,
                 crash_frac=0.15, link_drop=0.30, cut_prob=0.80, drift_rate=0.01):
    """Inject a labelled fault from step t_fault onward into ANY edge-list trace
    (emulated or real). nodes_by_step may be None for edge-only traces; then
    telemetry_drift is not available.
      node_crash       a random crash_frac of nodes disappears (edges + rows)
      link_degradation each edge is lost with probability link_drop
      partition        nodes split at random into two groups; each cross-group
                       edge is lost with probability cut_prob (node count kept)
      telemetry_drift  cpu/mem rise and battery falls linearly (cap 0.35)
    """
    rng = np.random.default_rng(seed)
    T = len(edges_by_step)
    all_nodes = sorted({u for es in edges_by_step for e in es for u in e})
    edges = [list(es) for es in edges_by_step]
    nodes = None if nodes_by_step is None else [dict(n) for n in nodes_by_step]
    if fault == "node_crash":
        k = max(1, int(round(crash_frac * len(all_nodes))))
        dead = set(rng.choice(all_nodes, size=k, replace=False).tolist())
        for t in range(t_fault, T):
            edges[t] = [(u, v) for (u, v) in edges[t] if u not in dead and v not in dead]
            if nodes is not None:
                nodes[t] = {i: f for i, f in nodes[t].items() if i not in dead}
    elif fault == "link_degradation":
        for t in range(t_fault, T):
            edges[t] = [e for e in edges[t] if rng.random() >= link_drop]
    elif fault == "partition":
        side = {n: bool(rng.random() < 0.5) for n in all_nodes}
        for t in range(t_fault, T):
            edges[t] = [(u, v) for (u, v) in edges[t]
                        if side[u] == side[v] or rng.random() >= cut_prob]
    elif fault == "telemetry_drift":
        if nodes is None:
            raise ValueError("telemetry_drift needs node telemetry rows")
        for t in range(t_fault, T):
            s = min(0.35, drift_rate * (t - t_fault + 1))
            nodes[t] = {
                i: (min(1.0, c + s), min(1.0, m + 0.75 * s), max(0.0, b - 0.6 * s), hb)
                for i, (c, m, b, hb) in nodes[t].items()
            }
    else:
        raise ValueError(fault)
    return edges, nodes


def write_trace_csv(edges_by_step, nodes_by_step, edges_path, nodes_path=None, step0=0):
    with open(edges_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "u", "v"])
        for t, es in enumerate(edges_by_step):
            for u, v in es:
                w.writerow([step0 + t, u, v])
    if nodes_path is not None and nodes_by_step is not None:
        with open(nodes_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "node_id", "cpu", "mem", "battery", "heartbeat"])
            for t, ns in enumerate(nodes_by_step):
                for i, (c, m, b, hb) in sorted(ns.items()):
                    w.writerow([step0 + t, i, f"{c:.5f}", f"{m:.5f}", f"{b:.5f}", f"{hb:.1f}"])


def trace_episode_features(edges_by_step, nodes_by_step, max_nodes=128, seed=0, k_spec=10):
    """Write the episode to CSV, read it back with the existing
    RealTraceGraphStream adapter and extract T1/T2/T3 per snapshot."""
    with tempfile.TemporaryDirectory() as td:
        ep = os.path.join(td, "edges.csv")
        npth = os.path.join(td, "nodes.csv") if nodes_by_step is not None else None
        write_trace_csv(edges_by_step, nodes_by_step, ep, npth)
        stream = RealTraceGraphStream(ep, nodes_csv=npth, max_nodes=max_nodes, seed=seed)
    T = len(stream)
    out = {"stats": np.zeros((T, 6), np.float32), "ph": np.zeros((T, 6), np.float32),
           "spec": np.zeros((T, 10), np.float32)}
    for i, (_, A, X) in enumerate(stream):
        s, p, sp = extract_features(A, X, stream.M0, k_spec)
        out["stats"][i], out["ph"][i], out["spec"][i] = s, p, sp
    out["M0"] = stream.M0
    out["raw_steps"] = np.asarray(stream.steps)
    return out


def _emulated_trace_job(job):
    seed, T, fault, t_fault, n_nodes = job
    e, n = emulate_mobile_fog_trace(n_nodes=n_nodes, T=T, seed=seed)
    if fault is not None:
        e, n = inject_fault(e, n, fault, t_fault, seed=seed + 7)
    f = trace_episode_features(e, n, seed=seed)
    if len(f["raw_steps"]) != T:
        raise RuntimeError("trace adapter dropped empty snapshots")
    return f


def emulated_trace_dataset(n_eps, T, seed_base, fault=None, t_fault=None, n_nodes=40, procs=4):
    jobs = [(seed_base + e, T, fault, t_fault, n_nodes) for e in range(n_eps)]
    with Pool(procs) as pool:
        eps = pool.map(_emulated_trace_job, jobs, chunksize=max(1, n_eps // (4 * procs)))
    return {k: np.stack([e[k] for e in eps]) for k in FEATURES}, [int(e["M0"]) for e in eps]


def load_edge_trace(edges_csv, nodes_csv=None):
    """Read a real (step,u,v) trace into contiguous per-step lists (steps are
    re-indexed 0..T-1 in sorted order; steps with no edge are kept empty)."""
    by = {}
    with open(edges_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            u, v = int(row["u"]), int(row["v"])
            if u != v:
                by.setdefault(int(row["step"]), []).append((u, v))
    steps = sorted(by)
    edges = [by[s] for s in steps]
    nodes = None
    if nodes_csv is not None:
        nb = {}
        with open(nodes_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                nb.setdefault(int(row["step"]), {})[int(row["node_id"])] = (
                    float(row.get("cpu", 0.4)), float(row.get("mem", 0.4)),
                    float(row.get("battery", 0.8)), float(row.get("heartbeat", 1.0)))
        nodes = [nb.get(s, {}) for s in steps]
    return edges, nodes
