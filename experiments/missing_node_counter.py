"""
experiments/missing_node_counter.py
=====================
Simple operational comparator: a missing-node counter,
next to the Tri-track OR and the hybrid, on the two real-data experiments.

Monitor: m_t = M0 * (max(r_{t-30}, ..., r_{t-1}) - r_t), the number of nodes
missing with respect to the best presence of the last 30 steps (r = active
node ratio, Track 1 feature 0). Alarm when m_t >= h, 10-step refractory,
20-step warm-up; h calibrated on the same calibration blocks and targets
as the other detectors. A sensor-quality threshold monitor is not used: the
Intel sensor-failure events are defined by such thresholds, so it would
detect them by construction.

  intel     Injected faults (same windows and link draws as
            experiments/intel_trace.py), realised ARL0 on the validation
            blocks, real events over the whole deployment (hit within one
            hour against the local chance level), and the first day on
            which the daily alarm count exceeds the nominal mean + 3 SD of
            days 0.5-9.5 (earliest flag of the degraded period).
  flocklab  Injected faults and alarms per day on the real test half (same
            episodes as experiments/flocklab.py).

Hybrid and OR values are recomputed here on the same data with the same
code, so the three detectors are compared on identical episodes.

Usage
  python -m experiments.missing_node_counter --intel-dir intel_raw --flocklab-dir flocklab_zips --output results/missing_node_counter
"""

import argparse
import json
import os
import time

import numpy as np

from tritrack.published_baselines import score_runner
from tritrack.calibration import TRACE_FAULTS, arl0_from_alarms, calibrate_thresholds, delay_metrics, inject_fault
from experiments.calibrated_detection import log, to_jsonable

W_MAX = 30


def counter_score(stats, M0):
    r = stats[..., 0].astype(np.float64)
    N, T = r.shape
    sc = np.full((N, T), -np.inf)
    for t in range(W_MAX, T):
        sc[:, t] = M0 * (r[:, t - W_MAX:t].max(1) - r[:, t])
    return sc


def counter_thresholds(cal_stats, M0, Ls):
    sc = counter_score(cal_stats, M0)
    res = calibrate_thresholds(sc, 1.0, [1.0 / L for L in Ls], runner=score_runner(sc))
    return {L: res[1.0 / L][0] for L in Ls}


def counter_alarms(stats, M0, th, Ls):
    sc = counter_score(stats, M0)
    a = score_runner(sc)(None, [th[L] for L in Ls])
    return {L: a[i] for i, L in enumerate(Ls)}


# --------------------------------------------------------------- Intel
def run_intel(args):
    from experiments.intel_trace import (DAY, M0, BUCKET, Detectors, blocks, bucketize, clean, inject_fault as _f,
                                      lists_features, load_intel, real_event_steps, stack, to_lists)
    Ls = [200, 1000]
    R, S = load_intel(args.intel_dir)
    present, feat = bucketize(R)
    T = present.shape[0]
    n_present = present.sum(1)
    deaths, onsets = real_event_steps(R)
    events = deaths + onsets
    cal = blocks(present, feat, S, 0.5, 6.5, 200, range(5), events)
    det = Detectors(cal, Ls)
    th = counter_thresholds(cal["stats"], M0, Ls)
    val = blocks(present, feat, S, 6.5, 9.5, 200, range(100, 105), events)
    av, ac = det.alarms(val), counter_alarms(val["stats"], M0, th, Ls)
    pick = lambda al, L: {"Tri-track OR": al[L]["Tri-track @a/3"], "Hybrid": al[L]["Hybrid"]}
    out = {"validation": {L: {**{m: arl0_from_alarms(a) for m, a in pick(av, L).items()},
                              "Missing-node counter": arl0_from_alarms(ac[L])} for L in Ls}, "injected": {}}
    W, CTF = 300, 200
    for fi, fault in enumerate(TRACE_FAULTS):
        eps = []
        for sd in range(200, 205):
            for t in range(int(6.5 * DAY), int(9.5 * DAY) - W + 1, 100):
                if not clean(t, t + W, events):
                    continue
                e, n = to_lists(present, feat, S, t, t + W, seed=sd * 1000003 + t)
                e, n = inject_fault(e, n, fault, CTF, seed=fi * 7919 + sd * 31 + t)
                eps.append(lists_features(e, n))
        d = stack(eps)
        a, c = det.alarms(d), counter_alarms(d["stats"], M0, th, Ls)
        out["injected"][fault] = {L: {**{m: delay_metrics(x, CTF) for m, x in pick(a, L).items()},
                                      "Missing-node counter": delay_metrics(c[L], CTF)} for L in Ls}
        log(f"  intel {fault}")
    e, n = to_lists(present, feat, S, 0, T, seed=424242)
    full = {k: v[None] for k, v in lists_features(e, n).items()}
    a, c = det.alarms(full), counter_alarms(full["stats"], M0, th, Ls)
    H = 3600 // BUCKET
    ok = lambda t: 0 <= t < T - H and n_present[max(0, t - H):t + H].min() >= 10
    ds, os_ = [t for t in deaths if ok(t)], [t for t in onsets if ok(t)]
    elig = np.array([ok(t) for t in range(T)])
    out["real_events"] = {"n_mote_losses": len(ds), "n_sensor_onsets": len(os_), "methods": {}}
    for L in Ls:
        out["real_events"]["methods"][L] = {}
        for m, x in {**pick(a, L), "Missing-node counter": c[L]}.items():
            x = x[0]
            cs = np.concatenate([[0], np.cumsum(x)])
            win = np.zeros(T, bool)
            win[:T - H] = (cs[H:T] - cs[:T - H]) > 0
            hit = lambda ts: float(np.mean([win[t] for t in ts])) if ts else None

            def chance(ts):
                v = []
                for t in ts:
                    lo, hi = max(0, t - DAY), min(T - H, t + DAY)
                    s_ = elig[lo:hi]
                    if s_.any():
                        v.append(win[lo:hi][s_].mean())
                return float(np.mean(v)) if v else None
            daily = np.array([x[d * DAY:(d + 1) * DAY].sum() for d in range(T // DAY)])
            nom = daily[1:9]
            thr = nom.mean() + 3 * nom.std()
            flag = next((d for d in range(9, len(daily)) if daily[d] > thr), None)
            out["real_events"]["methods"][L][m] = {
                "mote_loss_hit_1h": hit(ds), "mote_loss_chance": chance(ds),
                "sensor_onset_hit_1h": hit(os_), "sensor_onset_chance": chance(os_),
                "alarms_per_day_days_0_9": float(nom.mean()), "first_flagged_day": flag,
                "daily_alarms": daily.tolist()}
    return out


# ------------------------------------------------------------ FlockLab
def run_flocklab(args):
    from experiments.flocklab import FAULTS, LS, STRIDE, TF, W, Det, featurize, inject, load_platform, present_of
    out = {}
    for p in ("sky", "dpp"):
        P, hours, nodes = load_platform(args.flocklab_dir, p)
        pres = present_of(P)
        T, M0 = P.shape[0], len(nodes)
        half = T // 2
        cal = featurize([(P[s:s + W], pres[s:s + W], 17 + s) for s in range(0, half - W + 1, STRIDE)], M0, args.procs)
        det = Det(cal, LS)
        th = counter_thresholds(cal["stats"], M0, LS)
        starts = range(half, T - W + 1, STRIDE)
        val = featurize([(P[s:s + W], pres[s:s + W], 17 + s) for s in starts], M0, args.procs)
        av, ac = det.alarms(val), counter_alarms(val["stats"], M0, th, LS)
        cont = featurize([(P[half:], pres[half:], 99)], M0, 1)
        ah, chh = det.alarms(cont), counter_alarms(cont["stats"], M0, th, LS)
        days = (hours[-1] - hours[half]) / 24
        R = {"validation": {}, "alarms_per_day": {}, "injected": {}}
        for L in LS:
            sel = {"Tri-track OR": av[L]["Tri-track OR"], "Hybrid": av[L]["Hybrid"], "Missing-node counter": ac[L]}
            R["validation"][L] = {m: arl0_from_alarms(a) for m, a in sel.items()}
            selc = {"Tri-track OR": ah[L]["Tri-track OR"], "Hybrid": ah[L]["Hybrid"], "Missing-node counter": chh[L]}
            R["alarms_per_day"][L] = {m: float(a[0, 20:].sum() / days) for m, a in selc.items()}
        for fi, fault in enumerate(FAULTS):
            segs = [(*inject(P[s:s + W], pres[s:s + W], fault, TF, seed=1000 * fi + s), 17 + s) for s in starts]
            d = featurize(segs, M0, args.procs)
            a, c = det.alarms(d), counter_alarms(d["stats"], M0, th, LS)
            R["injected"][fault] = {L: {"Tri-track OR": delay_metrics(a[L]["Tri-track OR"], TF),
                                        "Hybrid": delay_metrics(a[L]["Hybrid"], TF),
                                        "Missing-node counter": delay_metrics(c[L], TF)} for L in LS}
        out[p] = R
        log(f"  flocklab {p} done")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intel-dir", default="intel_raw")
    ap.add_argument("--flocklab-dir", default="flocklab_zips")
    ap.add_argument("--output", default="results/missing_node_counter")
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    t0 = time.time()
    out = {"metadata": {"monitor": f"missing nodes vs max of last {W_MAX} steps"}}
    out["flocklab"] = run_flocklab(args)
    json.dump(to_jsonable(out), open(os.path.join(args.output, "results.json"), "w"), indent=1)
    out["intel"] = run_intel(args)
    out["metadata"]["runtime_min"] = (time.time() - t0) / 60
    out = to_jsonable(out)
    json.dump(out, open(os.path.join(args.output, "results.json"), "w"), indent=1)
    write_summary(out, args.output)
    log(f"done in {(time.time()-t0)/60:.1f} min")


def write_summary(r, out_dir):
    pc = lambda x: "-" if x is None else f"{100*x:.0f} %"
    f0 = lambda x: "-" if x is None else f"{x:.0f}"
    M = ["Tri-track OR", "Hybrid", "Missing-node counter"]
    L_ = ["# Simple operational comparator: missing-node counter\n", r["metadata"]["monitor"] + ".\n"]
    I = r["intel"]
    L_.append("## Intel Berkeley Lab\n")
    for L in ("200", "1000"):
        L_.append(f"\n### ARL0 target {L}: realised ARL0 on validation blocks, then mean censored delay (miss %) on injected faults\n")
        L_.append("| Detector | realised ARL0 | " + " | ".join(I["injected"]) + " |")
        L_.append("|---" * (len(I["injected"]) + 2) + "|")
        for m in M:
            v = I["validation"][L][m]
            arl = f"no alarm, > {f0(v.get('arl0_lower_bound_garwood'))}" if v.get("arl0_censored") else f0(v["arl0"])
            L_.append(f"| {m} | {arl} | " + " | ".join(
                f"{I['injected'][f][L][m]['mean_delay_censored']:.1f} ({100*I['injected'][f][L][m]['miss_rate']:.0f})"
                for f in I["injected"]) + " |")
        L_.append(f"\nReal events, target {L} ({I['real_events']['n_mote_losses']} mote losses, "
                  f"{I['real_events']['n_sensor_onsets']} sensor-failure onsets): hit within 1 h vs local chance; "
                  "alarms per day on days 0.5-9.5; first day above nominal mean + 3 SD\n")
        L_.append("| Detector | mote loss | sensor failure | alarms/day nominal | first flagged day |\n|---|---|---|---|---|")
        for m in M:
            v = I["real_events"]["methods"][L][m]
            L_.append(f"| {m} | {pc(v['mote_loss_hit_1h'])} vs {pc(v['mote_loss_chance'])} | "
                      f"{pc(v['sensor_onset_hit_1h'])} vs {pc(v['sensor_onset_chance'])} | "
                      f"{v['alarms_per_day_days_0_9']:.1f} | {'-' if v['first_flagged_day'] is None else v['first_flagged_day']} |")
    for p, R in r["flocklab"].items():
        L_.append(f"\n## FlockLab {p}\n")
        for L in ("50", "100"):
            L_.append(f"\n### ARL0 target {L}: realised ARL0, alarms/day, then mean censored delay (miss %)\n")
            faults = list(R["injected"])
            L_.append("| Detector | realised ARL0 | alarms/day | " + " | ".join(faults) + " |")
            L_.append("|---" * (len(faults) + 3) + "|")
            for m in M:
                v = R["validation"][L][m]
                arl = f"no alarm, > {f0(v.get('arl0_lower_bound_garwood'))}" if v.get("arl0_censored") else f0(v["arl0"])
                L_.append(f"| {m} | {arl} | {R['alarms_per_day'][L][m]:.2f} | " + " | ".join(
                    f"{R['injected'][f][L][m]['mean_delay_censored']:.1f} ({100*R['injected'][f][L][m]['miss_rate']:.0f})"
                    for f in faults) + " |")
    open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8").write("\n".join(L_) + "\n")


if __name__ == "__main__":
    main()
