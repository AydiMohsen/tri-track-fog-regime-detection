"""
experiments/flocklab_recalibration.py
=============================
Rolling (weekly) recalibration on the FlockLab measured-link trace, against
the static calibration of experiments/flocklab.py.

Protocol (fixed before running)
  * Same graphs, blocks (60 tests), fault episodes and detectors as
    experiments/flocklab.py; same test half.
  * The test half is cut into 7-day weeks. Before each week, every detector
    is recalibrated (kappas, thresholds, MEWMA model, PCA) on the blocks that
    lie entirely in the previous K days (K = 28 or 56; blocks start every
    2 tests) and before the start of the week. An expanding window (all
    past data) was added after the first run, in which the 28- and 56-day
    windows gave more false alarms than the static calibration. No data from the week itself
    or later is used.
  * Validation blocks and fault episodes (start every 5 tests) use the
    thresholds of the week in which they start. Realised ARL0 is pooled over
    the test half (Garwood CI) and compared with the static calibration.

Usage
  python -m experiments.flocklab_recalibration --data-dir flocklab_zips --output results/flocklab_recalibration
"""

import argparse
import json
import os
import time

import numpy as np

from tritrack.calibration import arl0_from_alarms, delay_metrics
from experiments.flocklab import (
    FAULTS, LS, METHODS, STRIDE, TF, W, Det, featurize, inject, load_platform, present_of,
)
from experiments.calibrated_detection import log, to_jsonable

WINDOWS_DAYS = [28, 56, 0]   # 0 = all past data (expanding window, added after the first run)
WEEK_H = 7 * 24
CAL_STRIDE = 2


def sub(d, idx):
    return {k: v[idx] for k, v in d.items()}


def run_platform(platform, args):
    P, hours, nodes = load_platform(args.data_dir, platform)
    pres = present_of(P)
    T, M0 = P.shape[0], len(nodes)
    half = T // 2
    log(f"{platform}: featurising all blocks")
    all_starts = np.arange(0, T - W + 1)
    feats = featurize([(P[s:s + W], pres[s:s + W], 17 + s) for s in all_starts], M0, args.procs)
    starts_test = np.arange(half, T - W + 1, STRIDE)
    h_test0 = hours[half]
    week_of = ((hours[starts_test] - h_test0) // WEEK_H).astype(int)
    out = {"n_weeks": int(week_of.max() + 1), "windows": {}}

    fault_data = {}
    for fi, fault in enumerate(FAULTS):
        segs = [(*inject(P[s:s + W], pres[s:s + W], fault, TF, seed=1000 * fi + s), 17 + s) for s in starts_test]
        fault_data[fault] = featurize(segs, M0, args.procs)

    for K in WINDOWS_DAYS:
        val_al = {L: {m: [] for m in METHODS} for L in LS}
        flt_al = {f: {L: {m: [] for m in METHODS} for L in LS} for f in FAULTS}
        order = []
        skipped = 0
        n_cal = []
        for w in range(out["n_weeks"]):
            sel = np.flatnonzero(week_of == w)
            if not len(sel):
                continue
            wk_start_h = h_test0 + w * WEEK_H
            ok = (((hours[all_starts] >= wk_start_h - K * 24) | (K == 0)) &
                  (hours[np.minimum(all_starts + W - 1, T - 1)] < wk_start_h) &
                  (all_starts % CAL_STRIDE == 0))
            cal_idx = all_starts[ok]
            if len(cal_idx) < 8:
                skipped += len(sel)
                continue
            n_cal.append(int(len(cal_idx)))
            det = Det(sub(feats, cal_idx), LS)
            a = det.alarms(sub(feats, starts_test[sel]))
            for L in LS:
                for m in METHODS:
                    val_al[L][m].append(a[L][m])
            for f in FAULTS:
                af = det.alarms(sub(fault_data[f], sel))
                for L in LS:
                    for m in METHODS:
                        flt_al[f][L][m].append(af[L][m])
            order.append(sel)
        res = {"weeks_used": len(n_cal), "blocks_skipped_no_history": int(skipped),
               "cal_blocks_per_week": [int(np.min(n_cal)), int(np.median(n_cal)), int(np.max(n_cal))],
               "validation": {}, "injected": {}}
        for L in LS:
            res["validation"][L] = {m: arl0_from_alarms(np.concatenate(val_al[L][m])) for m in METHODS}
        for f in FAULTS:
            res["injected"][f] = {L: {m: delay_metrics(np.concatenate(flt_al[f][L][m]), TF) for m in METHODS}
                                  for L in LS}
        out["windows"][K] = res
        v = res["validation"][100]
        log(f"  K={K}d: ARL0@100 " + ", ".join(f"{m[:8]}={v[m]['arl0']:.0f}" for m in METHODS if v[m]["arl0"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="flocklab_zips")
    ap.add_argument("--output", default="results/flocklab_recalibration")
    ap.add_argument("--static-json", default="results/flocklab/results.json")
    ap.add_argument("--platforms", nargs="+", default=["sky", "dpp"])
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    t0 = time.time()
    out = {"metadata": {"windows_days": WINDOWS_DAYS, "recalibration_period_days": 7,
                        "cal_block_stride": CAL_STRIDE, "L": LS}}
    for p in args.platforms:
        out[p] = run_platform(p, args)
        json.dump(to_jsonable(out), open(os.path.join(args.output, "results.json"), "w"), indent=1)
    out["metadata"]["runtime_min"] = (time.time() - t0) / 60
    out = to_jsonable(out)
    json.dump(out, open(os.path.join(args.output, "results.json"), "w"), indent=1)
    static = json.load(open(args.static_json)) if os.path.exists(args.static_json) else None
    write_summary(out, static, args.output, args.platforms)
    log(f"done in {(time.time()-t0)/60:.1f} min")


def write_summary(r, static, out_dir, platforms):
    f0 = lambda x: "-" if x is None else f"{x:.0f}"
    cell = lambda v: "-" if v["arl0"] is None else f"{v['arl0']:.0f} [{f0(v['arl0_ci_garwood'][0])}; {f0(v['arl0_ci_garwood'][1])}]"
    L_ = ["# FlockLab: weekly rolling recalibration vs static calibration\n"]
    for p in platforms:
        R = r[p]
        L_.append(f"\n## Platform {p} ({R['n_weeks']} test weeks)\n")
        for x in LS:
            L_.append(f"\n### Realised ARL0, target {x} (Garwood 95 % CI)\n")
            hdr = ["static"] + [(f"rolling {K} d" if K else "expanding (all past)") for K in WINDOWS_DAYS]
            L_.append("| Method | " + " | ".join(hdr) + " |")
            L_.append("|---" * (len(hdr) + 1) + "|")
            for m in METHODS:
                cells = [cell(static[p]["validation_blocks"][str(x)][m]) if static else "-"]
                cells += [cell(R["windows"][str(K)]["validation"][str(x)][m]) for K in WINDOWS_DAYS]
                L_.append(f"| {m} | " + " | ".join(cells) + " |")
        for x in ("50", "100"):
            L_.append(f"\n### Injected faults, target {x}: mean censored delay [miss %], static / rolling 28 d / rolling 56 d / expanding\n")
            L_.append("| Fault | " + " | ".join(METHODS) + " |")
            L_.append("|---" * (len(METHODS) + 1) + "|")
            for f in FAULTS:
                cells = []
                for m in METHODS:
                    parts = []
                    if static:
                        v = static[p]["injected"][f][x][m]
                        parts.append(f"{v['mean_delay_censored']:.1f} [{100*v['miss_rate']:.0f}]")
                    for K in WINDOWS_DAYS:
                        v = R["windows"][str(K)]["injected"][f][x][m]
                        parts.append(f"{v['mean_delay_censored']:.1f} [{100*v['miss_rate']:.0f}]")
                    cells.append(" / ".join(parts))
                L_.append(f"| {f} | " + " | ".join(cells) + " |")
        for K in WINDOWS_DAYS:
            w = R["windows"][str(K)]
            L_.append(f"\nRolling {K} d: {w['weeks_used']} weeks recalibrated, calibration blocks per week "
                      f"min/median/max {w['cal_blocks_per_week']}, {w['blocks_skipped_no_history']} test blocks skipped.")
    open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8").write("\n".join(L_) + "\n")


if __name__ == "__main__":
    main()
