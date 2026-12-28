"""
experiments/intel_trace.py
=======================
Real-trace evaluation on the Intel Berkeley Research Lab deployment
(54 Mica2Dot motes, 28 Feb - 5 Apr 2004; files data.txt, connectivity.txt,
mote_locs.txt from the public Intel Lab Data page, not redistributed here).

What is real and what is not
  * Node presence: real. A mote is present at step t if it reported in the
    current or the previous 2-minute bucket (heartbeat timeout of 2 buckets).
  * Telemetry: real. Median of the bucket's readings, last value carried
    while the mote is present: cpu <- temperature (15-40 C -> 0-1),
    mem <- humidity (0-100 % -> 0-1), battery <- voltage (2.0-2.8 V -> 0-1).
  * Links: the dataset only gives the per-pair delivery probability averaged
    over the whole deployment. At each step a link between two present motes
    is drawn with that (symmetrised) probability. Link dynamics are
    therefore synthetic draws around real link qualities; several draws
    (seeds) are used for calibration.

Experiments
  A. Injected, labelled faults on quiet real windows (days 6.5-9.5), with
     thresholds calibrated on days 0.5-6.5 (several link draws; blocks and
     windows that contain a real fault event are left out), for the OR
     Tri-track, the MEWMA, the hybrid fusion and reference single-track /
     concatenation detectors.
  B. Real events over the whole deployment (one continuous run, no
     injection): alarm rate per period, and the share of real permanent mote
     losses and real sensor-failure onsets (temperature > 60 C or humidity
     outside 0-100 %) followed by an alarm within one hour, against the
     same hit rate at all eligible steps within one day of each event.

Usage
  python -m experiments.intel_trace --data-dir intel_raw --output results/intel_trace
"""

import argparse
import datetime as dt
import json
import os
import time

import numpy as np

from tritrack.mewma import batch_mewma, fit_mewma, stack_tracks
from tritrack.calibration import (
    TRACE_FAULTS, arl0_from_alarms, calibrate_thresholds, delay_metrics,
    extract_features, inject_fault,
)
from experiments.two_channel import HybridCalib, hybrid_alarms
from experiments.calibrated_detection import METHODS, add_c13z, calibrate, log, method_alarms, to_jsonable

M0 = 54
BUCKET = 120          # seconds per step
TIMEOUT = 2           # buckets
DAY = 86400 // BUCKET  # steps per day
LAM, BETA = 0.002, 0.2  # hybrid / MEWMA settings tuned in run_hybrid_experiments (wide grid)
CMP_METHODS = ["CUSUM-T1", "OR(T1,T3) @a/2", "Tri-track @a/3", "Concat-z(T1+T3)"]


# ------------------------------------------------------------------ loading
def load_intel(data_dir):
    t0 = dt.datetime(2004, 2, 28)
    rows = []
    with open(os.path.join(data_dir, "data.txt"), "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            a = line.split()
            if len(a) < 4:
                continue
            try:
                m = int(a[3])
                T = dt.datetime.strptime(a[0] + " " + a[1].split(".")[0], "%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue
            if not 1 <= m <= M0:
                continue
            vals = [float(x) for x in a[4:8]] if len(a) == 8 else [np.nan] * 4
            rows.append(((T - t0).total_seconds(), m, *vals))
    R = np.array(rows)
    P = np.full((M0 + 1, M0 + 1), np.nan)
    with open(os.path.join(data_dir, "connectivity.txt"), "r", encoding="utf-8") as f:
        for line in f:
            a = line.split()
            if len(a) < 3:
                continue
            s, r, p = int(a[0]), int(a[1]), float(a[2])
            if 1 <= s <= M0 and 1 <= r <= M0 and s != r:
                P[s, r] = p
    P = P[1:, 1:]
    S = np.where(np.isfinite(P) & np.isfinite(P.T), (P + P.T) / 2,
                 np.where(np.isfinite(P), P, np.where(np.isfinite(P.T), P.T, 0.0)))
    np.fill_diagonal(S, 0.0)
    return R, S


def bucketize(R):
    """Presence (T, M0) and telemetry (T, M0, 4) per 2-minute step."""
    b = (R[:, 0] // BUCKET).astype(int)
    T = b.max() + 1
    rep = np.zeros((T, M0), bool)
    rep[b, R[:, 1].astype(int) - 1] = True
    present = rep.copy()
    for k in range(1, TIMEOUT):
        present[k:] |= rep[:-k]
    tele = np.full((T, M0, 4), np.nan)
    order = np.lexsort((R[:, 1], b))
    Rs, bs = R[order], b[order]
    keys = bs * 100 + Rs[:, 1].astype(int)
    _, start = np.unique(keys, return_index=True)
    ends = np.append(start[1:], len(keys))
    for s0, e0 in zip(start, ends):
        vals = Rs[s0:e0, 2:6]
        with np.errstate(all="ignore"):
            tele[bs[s0], int(Rs[s0, 1]) - 1] = np.nanmedian(vals, axis=0) if np.isfinite(vals).any() else np.nan
    for t in range(1, T):  # carry last value while present
        miss = ~np.isfinite(tele[t, :, 0])
        tele[t, miss] = tele[t - 1, miss]
    temp, hum, volt = tele[..., 0], tele[..., 1], tele[..., 3]
    feat = np.stack([np.clip((temp - 15.0) / 25.0, 0, 1), np.clip(hum / 100.0, 0, 1),
                     np.clip((volt - 2.0) / 0.8, 0, 1), np.ones_like(temp)], axis=-1)
    feat = np.nan_to_num(feat, nan=0.5)
    return present, feat


def to_lists(present, feat, S, t_lo, t_hi, seed):
    """Edge/node lists (the format of revision_lib.inject_fault) for steps
    [t_lo, t_hi), with links drawn from the real delivery probabilities."""
    rng = np.random.default_rng(seed)
    iu, ju = np.triu_indices(M0, k=1)
    pij = S[iu, ju]
    edges, nodes = [], []
    for t in range(t_lo, t_hi):
        pr = present[t]
        up = pr[iu] & pr[ju] & (rng.random(len(pij)) < pij)
        edges.append(list(zip(iu[up].tolist(), ju[up].tolist())))
        nodes.append({int(i): tuple(float(v) for v in feat[t, i]) for i in np.flatnonzero(pr)})
    return edges, nodes


def lists_features(edges, nodes):
    """T1/T2/T3 per step; present nodes = nodes with telemetry rows (isolated
    motes included), M0 fixed at 54."""
    T = len(edges)
    out = {"stats": np.zeros((T, 6), np.float32), "ph": np.zeros((T, 6), np.float32),
           "spec": np.zeros((T, 10), np.float32)}
    for t in range(T):
        ids = sorted(set(nodes[t]) | {u for e in edges[t] for u in e})
        idx = {n: i for i, n in enumerate(ids)}
        A = np.zeros((len(ids), len(ids)), np.float32)
        for u, v in edges[t]:
            A[idx[u], idx[v]] = A[idx[v], idx[u]] = 1.0
        X = np.array([nodes[t].get(n, (0.5, 0.5, 0.5, 1.0)) for n in ids], np.float32).reshape(-1, 4)
        if len(ids) == 0:
            A = np.zeros((0, 0), np.float32)
            X = np.zeros((0, 4), np.float32)
        s, p, sp = extract_features(A, X, M0)
        out["stats"][t], out["ph"][t], out["spec"][t] = s, p, sp
    return out


def stack(eps):
    return {k: np.stack([e[k] for e in eps]) for k in ("stats", "ph", "spec")}


def real_event_steps(R):
    """Steps of real fault events: permanent mote loss (last report + timeout)
    and sensor-failure onset (first reading with temperature > 60 C or
    humidity outside 0-100 %)."""
    last = {m: R[R[:, 1] == m, 0].max() for m in range(1, M0 + 1)}
    bad = (R[:, 2] > 60) | (R[:, 3] < 0) | (R[:, 3] > 100)
    onset = {m: R[(R[:, 1] == m) & bad, 0].min() for m in range(1, M0 + 1) if ((R[:, 1] == m) & bad).any()}
    deaths = sorted(int(v // BUCKET) + TIMEOUT for v in last.values())
    onsets = sorted(int(v // BUCKET) for v in onset.values())
    return deaths, onsets


def clean(t_lo, t_hi, events, margin=20):
    return not any(t_lo - margin <= e < t_hi for e in events)


def blocks(present, feat, S, d_lo, d_hi, B, seeds, events=()):
    eps = []
    for sd in seeds:
        for t in range(int(d_lo * DAY), int(d_hi * DAY) - B + 1, B):
            if not clean(t, t + B, events):
                continue
            e, n = to_lists(present, feat, S, t, t + B, seed=sd * 1000003 + t)
            eps.append(lists_features(e, n))
    return stack(eps)


# ------------------------------------------------------------- detectors
class Detectors:
    """OR / single tracks / Concat-z, MEWMA and hybrid, calibrated on one set."""

    def __init__(self, cal, Ls):
        self.Ls = Ls
        self.cal_or = calibrate(cal, Ls)
        X = stack_tracks(cal)
        self.mw = fit_mewma(X, LAM)
        res = calibrate_thresholds(X, 22.0, [1.0 / L for L in Ls],
                                   runner=lambda X_, hs: batch_mewma(X_, self.mw, hs))
        self.mw_th = {L: res[1.0 / L][0] for L in Ls}
        self.hyb = HybridCalib(cal, LAM, [BETA], Ls)

    def alarms(self, data):
        add_c13z(data, self.cal_or["z"])
        al = method_alarms(data, self.cal_or, self.Ls, methods=CMP_METHODS)
        am = batch_mewma(stack_tracks(data), self.mw, [self.mw_th[L] for L in self.Ls])
        ch = self.hyb.channels(data, [(BETA, L) for L in self.Ls])
        for i, L in enumerate(self.Ls):
            al[L]["MEWMA"] = am[i]
            al[L]["Hybrid"] = hybrid_alarms(*ch[(BETA, L)])
        return al


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="intel_raw")
    ap.add_argument("--output", default="results/intel_trace")
    ap.add_argument("--seeds", type=int, default=5, help="link draws for calibration/validation/faults")
    ap.add_argument("--block", type=int, default=200)
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    t0 = time.time()
    Ls = [200, 1000]
    B = args.block
    log("loading Intel Lab files")
    R, S = load_intel(args.data_dir)
    present, feat = bucketize(R)
    T = present.shape[0]
    n_present = present.sum(axis=1)
    out = {"metadata": {"bucket_s": BUCKET, "timeout_buckets": TIMEOUT, "steps": int(T), "M0": M0,
                        "link_density_expected": float(S[np.triu_indices(M0, 1)].mean()),
                        "seeds": args.seeds, "block": B, "lam": LAM, "beta": BETA,
                        "calibration_days": [0.5, 6.5], "validation_days": [6.5, 9.5]},
           "present_per_day": [float(n_present[d * DAY:(d + 1) * DAY].mean()) for d in range(T // DAY + 1)
                               if d * DAY < T]}

    # ---------------- A. injected faults on quiet real windows ----------------
    deaths, onsets = real_event_steps(R)
    events = deaths + onsets
    out["metadata"]["blocks_exclude_real_events"] = True
    log("calibration blocks (days 0.5-6.5, blocks with a real fault event left out)")
    cal = blocks(present, feat, S, 0.5, 6.5, B, range(args.seeds), events)
    log(f"  {cal['stats'].shape[0]} blocks")
    det = Detectors(cal, Ls)
    log("validation blocks (days 6.5-9.5)")
    val = blocks(present, feat, S, 6.5, 9.5, B, range(100, 100 + args.seeds), events)
    out["metadata"]["n_cal_blocks"] = int(cal["stats"].shape[0])
    out["metadata"]["n_val_blocks"] = int(val["stats"].shape[0])
    al = det.alarms(val)
    out["validation"] = {L: {m: arl0_from_alarms(a) for m, a in al[L].items()} for L in Ls}
    for L in Ls:
        log(f"  ARL0 target {L}: " + ", ".join(f"{m}={v['arl0']:.0f}" for m, v in out['validation'][L].items()
                                             if v['arl0'] is not None))
    log("injected faults on days 6.5-9.5")
    W, CTF = 300, 200
    out["injected"] = {}
    for fi, fault in enumerate(TRACE_FAULTS):
        eps = []
        for sd in range(200, 200 + args.seeds):
            for t in range(int(6.5 * DAY), int(9.5 * DAY) - W + 1, 100):
                if not clean(t, t + W, events):
                    continue
                e, n = to_lists(present, feat, S, t, t + W, seed=sd * 1000003 + t)
                e, n = inject_fault(e, n, fault, CTF, seed=fi * 7919 + sd * 31 + t)
                eps.append(lists_features(e, n))
        d = stack(eps)
        a = det.alarms(d)
        out["injected"][fault] = {L: {m: delay_metrics(x, CTF) for m, x in a[L].items()} for L in Ls}
        log(f"  {fault}: {d['stats'].shape[0]} episodes")

    # ---------------- B. real events, whole deployment ----------------
    log("continuous run over the whole deployment (real events)")
    e, n = to_lists(present, feat, S, 0, T, seed=424242)
    full = lists_features(e, n)
    full1 = {k: v[None] for k, v in full.items()}
    a = det.alarms(full1)
    # real events
    H = 3600 // BUCKET  # one hour
    ok = lambda t: 0 <= t < T - H and n_present[max(0, t - H):t + H].min() >= 10
    death_steps = [t for t in deaths if ok(t)]
    onset_steps = [t for t in onsets if ok(t)]
    eligible = np.array([ok(t) for t in range(T)])
    periods = {"nominal days 0.5-9.5": (int(0.5 * DAY), int(9.5 * DAY)),
               "degraded days 16-32": (16 * DAY, 32 * DAY)}
    out["real_events"] = {"n_mote_losses_evaluated": len(death_steps),
                          "n_sensor_failure_onsets_evaluated": len(onset_steps),
                          "window_steps": H, "methods": {}}
    for L in Ls:
        out["real_events"]["methods"][L] = {}
        for m, x in a[L].items():
            x = x[0]
            at = np.flatnonzero(x)
            rate = {k: float(x[lo:hi].sum() / (hi - lo)) for k, (lo, hi) in periods.items()}
            hit = lambda ts: float(np.mean([np.any((at >= t) & (at < t + H)) for t in ts])) if ts else None
            win = np.zeros(T, bool)  # alarm within the next H steps, for every step
            cs = np.concatenate([[0], np.cumsum(x)])
            win[:T - H] = (cs[H:T] - cs[:T - H]) > 0

            def local_chance(ts):
                # same hit rule at all eligible steps within +/- 1 day of each event
                if not ts:
                    return None
                vals = []
                for t in ts:
                    lo, hi = max(0, t - DAY), min(T - H, t + DAY)
                    sel = eligible[lo:hi]
                    if sel.any():
                        vals.append(win[lo:hi][sel].mean())
                return float(np.mean(vals)) if vals else None
            out["real_events"]["methods"][L][m] = {
                "alarms_per_step": rate,
                "mote_loss_hit_within_1h": hit(death_steps),
                "sensor_failure_hit_within_1h": hit(onset_steps),
                "chance_mote_loss_local": local_chance(death_steps),
                "chance_sensor_failure_local": local_chance(onset_steps),
            }
    out["metadata"]["runtime_min"] = (time.time() - t0) / 60
    out = to_jsonable(out)
    with open(os.path.join(args.output, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    write_summary(out, args.output)
    log(f"done in {(time.time()-t0)/60:.1f} min")


def write_summary(r, out_dir):
    f2 = lambda x, nd=2: "—" if x is None else f"{x:.{nd}f}"
    pct = lambda x: "—" if x is None else f"{100*x:.0f}%"
    L_ = []
    p = L_.append
    md = r["metadata"]
    p("# Intel Berkeley Lab trace — summary (generated)\n")
    p(f"{md['steps']} steps of {md['bucket_s']} s; node presence and telemetry are real; links are drawn "
      f"at each step from the real per-pair delivery probabilities (expected density "
      f"{md['link_density_expected']:.3f}); {md['seeds']} link draws; calibration days 0.5-6.5, "
      "validation and injected faults days 6.5-9.5, leaving out blocks and windows that contain a real "
      f"fault event ({md.get('n_cal_blocks')} calibration and {md.get('n_val_blocks')} validation blocks). "
      "Hybrid: lambda = 0.002, beta = 0.2.\n")
    p("Mean present motes per day: " + ", ".join(f"{x:.0f}" for x in r["present_per_day"]) + "\n")
    meths = list(next(iter(r["validation"].values())).keys())
    p("## A. Injected faults on quiet real windows (fault at step 200, censored at 100)\n")
    for L in r["validation"]:
        p(f"### ARL0 target {L}\n")
        p("| method | measured ARL0 [Garwood 95%] | " + " | ".join(r["injected"]) + " |")
        p("|---|---|" + "---|" * len(r["injected"]))
        for m in meths:
            v = r["validation"][L][m]
            ci = v["arl0_ci_garwood"]
            cis = f"[{f2(ci[0],0)}, {f2(ci[1],0) if ci[1] is not None else 'inf'}]"
            cells = [f"{f2(r['injected'][fl][L][m]['mean_delay_censored'])} "
                     f"({f2(100*r['injected'][fl][L][m]['miss_rate'],0)}%)" for fl in r["injected"]]
            est = (f"no alarm in {v['active_steps']} steps, > {f2(v['arl0_lower_bound_garwood'],0)}"
                   if v.get("arl0_censored") else f"{f2(v['arl0'],0)} {cis}")
            p(f"| {m} | {est} | " + " | ".join(cells) + " |")
        p("")
    re_ = r["real_events"]
    p(f"## B. Real events, one continuous run ({re_['n_mote_losses_evaluated']} permanent mote losses, "
      f"{re_['n_sensor_failure_onsets_evaluated']} sensor-failure onsets, window {re_['window_steps']} steps = 1 h)\n")
    for L, byM in re_["methods"].items():
        p(f"### ARL0 target {L}\n")
        p("| method | alarms/step nominal | alarms/step degraded | mote loss hit (1 h) | chance | sensor failure hit (1 h) | chance |")
        p("|---|---|---|---|---|---|---|")
        for m, v in byM.items():
            rr = list(v["alarms_per_step"].values())
            p(f"| {m} | {f2(rr[0],4)} | {f2(rr[1],4)} | {pct(v['mote_loss_hit_within_1h'])} | "
              f"{pct(v['chance_mote_loss_local'])} | {pct(v['sensor_failure_hit_within_1h'])} | "
              f"{pct(v['chance_sensor_failure_local'])} |")
        p("")
    p("Chance = share of all eligible steps within one day of each event that are followed by an alarm "
      "within one hour (same detector, same run): the hit rate expected without any link to the event.")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L_))


if __name__ == "__main__":
    main()
