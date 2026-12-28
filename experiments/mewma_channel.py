"""
experiments/mewma_channel.py
========================
Joint MEWMA fusion of the three tracks with per-track diagnosis (see
tritrack/mewma.py), evaluated as a variant next to the OR fusion.

Protocol
  1. Tuning (separate seeds 700000+): lam is chosen on dedicated tuning
     episodes of the seven S1 transitions, at ARL0 target 1000, with
     thresholds calibrated on H0 streams only. Test data are never used.
  2. Test: exactly the same calibration, validation, change, intensity and
     emulated-trace episodes as experiments/calibrated_detection.py (same seeds,
     same cache), so the OR results in results/calibrated_detection/ are directly
     comparable.
  3. Diagnosis: first post-change alarm of the MEWMA fusion, dominant
     feature group / track and fault class; compared with the v1 and v2
     attribution rules of the original Tri-track (OR fusion) on the same
     episodes.

Usage
  python -m experiments.mewma_channel --cache cache --output results/mewma_channel \
         [--or-json results/calibrated_detection/results.json] [--quick]
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tritrack.baselines import (  # noqa: E402
    SCENARIO_TRUE_MULTILABEL, SCENARIO_TRUE_STRUCTURAL, CUSUMDetector,
    MultiTrackFusion, fit_attribution_h0_params,
)
from tritrack.mewma import batch_mewma, diagnose, fit_mewma, stack_tracks  # noqa: E402
from tritrack.calibration import (  # noqa: E402
    TRACE_FAULTS, arl0_from_alarms, calibrate_thresholds, delay_metrics,
    emulated_trace_dataset, simulate_dataset,
)
from experiments.calibrated_detection import (  # noqa: E402
    CT, INTENSITY_GRID, S1_SCENARIOS, T_CHANGE, TRACE_CT, calibrate, log, to_jsonable,
)

LAM_GRID = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8]
TEST_SCENARIOS = list(S1_SCENARIOS.items()) + [("S2->S3", "S3_link_degradation")]


def mewma_calibrate(X, model, Ls):
    res = calibrate_thresholds(X, 22.0, [1.0 / L for L in Ls],
                               runner=lambda X_, hs: batch_mewma(X_, model, hs))
    return {L: res[1.0 / L][0] for L in Ls}


def mewma_alarms(X, model, ths):
    Ls = list(ths)
    al = batch_mewma(X, model, [ths[L] for L in Ls])
    return {L: al[i] for i, L in enumerate(Ls)}


def _orig_attr_job(job):
    s, p, sp, kap, th, h0, ct = job
    f = MultiTrackFusion({
        "Track1": CUSUMDetector(kap["stats"], th["stats"], warmup=20),
        "Track2": CUSUMDetector(kap["ph"], th["ph"], warmup=20),
        "Track3": CUSUMDetector(kap["spec"], th["spec"], warmup=20),
    }, h0_attr_params=h0)
    for t in range(s.shape[0]):
        f.step(s[t], p[t], sp[t], t)
    f.finalize()
    post = [ev for ev in f.events if ev["t"] >= ct]
    if not post:
        return None
    return post[0]["attribution"], list(post[0]["multilabel_v2"]), list(post[0]["triggers"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--output", default="results/mewma_channel")
    ap.add_argument("--or-json", default="results/calibrated_detection/results.json")
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    q = args.quick
    os.makedirs(args.output, exist_ok=True)
    t0 = time.time()
    kw = dict(topology="paper", M=32, procs=args.procs, cache_dir=args.cache)
    n_cal, T_cal = (40, 800) if q else (500, 2000)
    n_s2, T_s2 = (30, 800) if q else (300, 2000)
    n_ch = 30 if q else 200
    n_tune = 20 if q else 60
    L_grid = [100, 200, 1000] if q else [100, 200, 500, 1000, 2000, 5000, 10000]
    int_L = [200, 1000] if q else [200, 10000]
    diag_L = [1000] if q else [1000, 10000]
    trace_L = [200] if q else [200, 1000]
    out = {"metadata": {"quick": q, "lam_grid": LAM_GRID, "ridge": 0.05, "alpha_ref": 0.05,
                        "tuning": f"{n_tune} episodes per S1 transition, seeds 700000+, ARL0 target 1000"}}

    log("loading S1 calibration / validation streams")
    cal = simulate_dataset("S1_nominal", "S1_nominal", 0, T_cal, n_cal, 200000, **kw)
    val = simulate_dataset("S1_nominal", "S1_nominal", 0, T_cal, n_cal, 220000, **kw)
    Xcal, Xval = stack_tracks(cal), stack_tracks(val)

    # ---------------- 1. tuning of lam on separate episodes ----------------
    log("tuning lam")
    n_sub = min(200, n_cal)
    tune_sets = {scen: stack_tracks(simulate_dataset("S1_nominal", r1, CT, T_CHANGE, n_tune,
                                                      700000 + 1000 * i, **kw))
                 for i, (scen, r1) in enumerate(S1_SCENARIOS.items())}
    tuning = {}
    for lam in LAM_GRID:
        mdl = fit_mewma(Xcal[:n_sub], lam)
        th = mewma_calibrate(Xcal[:n_sub], mdl, [1000])
        dl = {s: delay_metrics(batch_mewma(X, mdl, [th[1000]])[0], CT)["mean_delay_censored"]
              for s, X in tune_sets.items()}
        tuning[lam] = {"per_transition": dl, "mean": float(np.mean(list(dl.values())))}
        log(f"  lam={lam}: tuning mean delay={tuning[lam]['mean']:.2f}")
    lam_star = min(tuning, key=lambda k: tuning[k]["mean"])
    out["tuning"] = tuning
    out["lam_selected"] = lam_star
    log(f"selected lam={lam_star}")

    # ---------------- 2. test: ARL0 + delays ----------------
    model = fit_mewma(Xcal, lam_star)
    ths = mewma_calibrate(Xcal, model, sorted(set(L_grid) | set(int_L) | set(diag_L)))
    out["thresholds_S1"] = ths
    out["h0_mean_Q_S1"] = model["h0_mean_Q"]
    al = mewma_alarms(Xval, model, {L: ths[L] for L in L_grid})
    out["validation_S1"] = {L: arl0_from_alarms(al[L]) for L in L_grid}
    for L in L_grid:
        v = out["validation_S1"][L]
        log(f"  S1 ARL0 target {L}: {v['arl0']:.0f} {v['arl0_ci_garwood']}")

    log("S2 calibration / validation")
    cal2 = simulate_dataset("S2_churn", "S2_churn", 0, T_s2, n_s2, 240000, **kw)
    val2 = simulate_dataset("S2_churn", "S2_churn", 0, T_s2, n_s2, 260000, **kw)
    model2 = fit_mewma(stack_tracks(cal2), lam_star)
    ths2 = mewma_calibrate(stack_tracks(cal2), model2, sorted(set(L_grid) | set(diag_L)))
    al = mewma_alarms(stack_tracks(val2), model2, {L: ths2[L] for L in L_grid})
    out["validation_S2"] = {L: arl0_from_alarms(al[L]) for L in L_grid}

    # OR Tri-track thresholds for the attribution comparison (same calibration as before)
    log("OR Tri-track calibration for the attribution comparison")
    cal_or = calibrate(cal, diag_L)
    cal_or2 = calibrate(cal2, diag_L)
    h0_1 = fit_attribution_h0_params(list(cal["stats"][:200, :200]), list(cal["spec"][:200, :200]))
    h0_2 = fit_attribution_h0_params(list(cal2["stats"][:200, :200]), list(cal2["spec"][:200, :200]))
    del cal2, val2

    out["delays"], out["diagnosis"] = {}, {}
    for si, (scen, r1) in enumerate(TEST_SCENARIOS):
        r0 = "S2_churn" if scen == "S2->S3" else "S1_nominal"
        d = simulate_dataset(r0, r1, CT, T_CHANGE, n_ch, 300000 + 1000 * si, **kw)
        X = stack_tracks(d)
        mdl, th = (model2, ths2) if r0 == "S2_churn" else (model, ths)
        al = mewma_alarms(X, mdl, {L: th[L] for L in L_grid})
        out["delays"][scen] = {L: delay_metrics(al[L], CT) for L in L_grid}
        out["diagnosis"][scen] = {}
        for L in diag_L:
            a1, zs = batch_mewma(X, mdl, [th[L]], keep_z=True)
            groups, tracks, classes = {}, {}, {}
            n_det, n_ok = 0, 0
            truth = set(SCENARIO_TRUE_MULTILABEL[scen])
            for e in range(X.shape[0]):
                post = np.flatnonzero(a1[0, e, CT:])
                if not len(post):
                    continue
                dg = diagnose(zs[(e, CT + int(post[0]))], mdl)
                n_det += 1
                n_ok += int(dg["fault_class"] in truth)
                groups[dg["group"]] = groups.get(dg["group"], 0) + 1
                tracks[dg["track"]] = tracks.get(dg["track"], 0) + 1
                classes[dg["fault_class"]] = classes.get(dg["fault_class"], 0) + 1
            # original Tri-track (OR) attribution on the same episodes
            co, h0 = (cal_or2, h0_2) if r0 == "S2_churn" else (cal_or, h0_1)
            thr = {f: co["th"][(f, 3, L)] for f in ("stats", "ph", "spec")}
            jobs = [(d["stats"][e], d["ph"][e], d["spec"][e], co["kappa"], thr, h0, CT)
                    for e in range(X.shape[0])]
            with Pool(args.procs) as pool:
                res = pool.map(_orig_attr_job, jobs, chunksize=8)
            res = [r for r in res if r is not None]
            v1_ok = sum(1 for r in res if r[0] == SCENARIO_TRUE_STRUCTURAL[scen])
            v2_ok = sum(1 for r in res if set(r[1]) == truth)
            trig = {}
            for r in res:
                for tname in r[2]:
                    trig[tname] = trig.get(tname, 0) + 1
            out["diagnosis"][scen][L] = {
                "mewma": {"n_detected": n_det, "class_correct": n_ok,
                          "class_accuracy": n_ok / n_det if n_det else None,
                          "dominant_group": groups, "dominant_track": tracks, "predicted_class": classes},
                "or_tritrack": {"n_detected": len(res),
                                "v1_accuracy": v1_ok / len(res) if res else None,
                                "v2_exact": v2_ok / len(res) if res else None,
                                "first_alarm_triggers": trig},
                "truth_multilabel": sorted(truth),
            }
        log(f"  {scen}: L=1000 delay={out['delays'][scen][1000]['mean_delay_censored']:.2f} "
            f"| diag acc={out['diagnosis'][scen][diag_L[0]]['mewma']['class_accuracy']}")

    # ---------------- intensity ----------------
    out["intensity"] = {}
    for fi, (reg, levels) in enumerate(INTENSITY_GRID.items()):
        out["intensity"][reg] = {}
        for li, lev in enumerate(levels):
            if q and li % 2:
                continue
            d = simulate_dataset("S1_nominal", reg, CT, T_CHANGE, n_ch, 400000 + 10000 * fi + 1000 * li,
                                 intensity=lev, **kw)
            al = mewma_alarms(stack_tracks(d), model, {L: ths[L] for L in int_L})
            out["intensity"][reg][lev] = {L: delay_metrics(al[L], CT) for L in int_L}
    log("intensity done")

    # ---------------- emulated trace ----------------
    tc, _ = emulated_trace_dataset(*((10, 300) if q else (50, 400)), 600000, procs=args.procs)
    tv, _ = emulated_trace_dataset(*((10, 300) if q else (50, 400)), 610000, procs=args.procs)
    mt = fit_mewma(stack_tracks(tc), lam_star)
    tht = mewma_calibrate(stack_tracks(tc), mt, trace_L)
    al = mewma_alarms(stack_tracks(tv), mt, tht)
    out["trace"] = {"validation": {L: arl0_from_alarms(al[L]) for L in trace_L}, "delays": {}}
    for fi, fault in enumerate(TRACE_FAULTS):
        d, _ = emulated_trace_dataset(15 if q else 60, 300, 620000 + 1000 * fi, fault=fault,
                                      t_fault=TRACE_CT, procs=args.procs)
        al = mewma_alarms(stack_tracks(d), mt, tht)
        out["trace"]["delays"][fault] = {L: delay_metrics(al[L], TRACE_CT) for L in trace_L}
    log("trace done")

    out["metadata"]["runtime_min"] = (time.time() - t0) / 60.0
    out = to_jsonable(out)
    with open(os.path.join(args.output, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    orr = None
    if args.or_json and os.path.exists(args.or_json):
        with open(args.or_json, "r", encoding="utf-8") as f:
            orr = json.load(f)
    write_summary(out, orr, args.output)
    if orr is not None:
        figure(out, orr, args.output)
    log(f"done in {(time.time()-t0)/60:.1f} min")


def _f(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def _ci(c):
    return "—" if c is None else f"[{_f(c[0],0)}, {_f(c[1],0) if c[1] is not None else 'inf'}]"


def write_summary(r, orr, out_dir):
    L_ = []
    p = L_.append
    p("# MEWMA joint fusion + per-track diagnosis — summary (generated)\n")
    p(f"Selected lam = {r['lam_selected']} (tuning episodes only). OR = Tri-track @a/3 from "
      "results/calibrated_detection/results.json on the same episodes. Delays in steps, censored at 200 post-change steps.\n")
    p("## Tuning (mean censored delay over the 7 S1 transitions, ARL0 target 1000)\n")
    p("| lam | " + " | ".join(next(iter(r["tuning"].values()))["per_transition"].keys()) + " | mean |")
    p("|---|" + "---|" * 8)
    for lam, v in r["tuning"].items():
        p(f"| {lam} | " + " | ".join(_f(x) for x in v["per_transition"].values()) + f" | {_f(v['mean'])} |")
    p("")
    p("## ARL0 validation (independent streams, Garwood 95% CI)\n")
    p("| target | MEWMA S1 | OR S1 | MEWMA S2 | OR S2 |")
    p("|---|---|---|---|---|")
    for L in r["validation_S1"]:
        m1, m2 = r["validation_S1"][L], r["validation_S2"].get(L)
        o1 = orr["arl"]["validation"]["S1_nominal"].get(L, {}).get("Tri-track @a/3") if orr else None
        o2 = orr["arl"]["validation"]["S2_churn"].get(L, {}).get("Tri-track @a/3") if orr else None
        cell = lambda v: "—" if v is None else f"{_f(v['arl0'],0)} {_ci(v['arl0_ci_garwood'])}"
        p(f"| {L} | {cell(m1)} | {cell(o1)} | {cell(m2)} | {cell(o2)} |")
    p("")
    p("## Mean delay (miss rate): MEWMA vs OR\n")
    Ls = list(next(iter(r["delays"].values())).keys())
    p("| transition | " + " | ".join(f"L={L} MEWMA | L={L} OR" for L in Ls) + " |")
    p("|---|" + "---|" * (2 * len(Ls)))
    for scen, byL in r["delays"].items():
        cells = []
        for L in Ls:
            m = byL[L]
            o = orr["arl"]["delays"].get(scen, {}).get(L, {}).get("Tri-track @a/3") if orr else None
            cells.append(f"{_f(m['mean_delay_censored'])} ({_f(100*m['miss_rate'],0)}%)")
            cells.append("—" if o is None else f"{_f(o['mean_delay_censored'])} ({_f(100*o['miss_rate'],0)}%)")
        p(f"| {scen} | " + " | ".join(cells) + " |")
    p("")
    p("## Graded intensity: MEWMA vs OR\n")
    for reg, byLev in r["intensity"].items():
        Li = list(next(iter(byLev.values())).keys())
        p(f"**{reg}**\n")
        p("| intensity | " + " | ".join(f"L={L} MEWMA | L={L} OR" for L in Li) + " |")
        p("|---|" + "---|" * (2 * len(Li)))
        for lev, byL in byLev.items():
            cells = []
            for L in Li:
                m = byL[L]
                o = orr["intensity"]["delays"].get(reg, {}).get(lev, {}).get(L, {}).get("Tri-track @a/3") if orr else None
                cells.append(f"{_f(m['mean_delay_censored'])} ({_f(100*m['miss_rate'],0)}%)")
                cells.append("—" if o is None else f"{_f(o['mean_delay_censored'])} ({_f(100*o['miss_rate'],0)}%)")
            p(f"| {lev} | " + " | ".join(cells) + " |")
        p("")
    p("## Emulated trace (fault at step 200, censored at 100): MEWMA vs OR\n")
    for L, v in r["trace"]["validation"].items():
        o = orr["trace"]["validation"].get(L, {}).get("Tri-track @a/3") if orr else None
        p(f"ARL0 target {L}: MEWMA {_f(v['arl0'],0)} {_ci(v['arl0_ci_garwood'])}"
          + ("" if o is None else f"; OR {_f(o['arl0'],0)} {_ci(o['arl0_ci_garwood'])}") + "\n")
        p("| fault | MEWMA | OR |")
        p("|---|---|---|")
        for fault, byL in r["trace"]["delays"].items():
            m = byL[L]
            o2 = orr["trace"]["delays"].get(fault, {}).get(L, {}).get("Tri-track @a/3") if orr else None
            p(f"| {fault} | {_f(m['mean_delay_censored'])} ({_f(100*m['miss_rate'],0)}%) | "
              + ("—" if o2 is None else f"{_f(o2['mean_delay_censored'])} ({_f(100*o2['miss_rate'],0)}%)") + " |")
        p("")
    p("## Diagnosis on the first post-change alarm\n")
    p("MEWMA: dominant feature group -> fault class (rule fixed before testing); accuracy = predicted "
      "class in the true label set. OR: original v1 rule (3 classes) and v2 rule (exact multi-label match).\n")
    for L in next(iter(r["diagnosis"].values())).keys():
        p(f"### ARL0 target {L}\n")
        p("| transition | truth | MEWMA detected | MEWMA class acc. | MEWMA dominant track | OR v1 acc. | OR v2 exact | OR first-alarm triggers |")
        p("|---|---|---|---|---|---|---|---|")
        for scen, byL in r["diagnosis"].items():
            dg = byL[L]
            m, o = dg["mewma"], dg["or_tritrack"]
            pct = lambda x: "—" if x is None else f"{100*x:.0f}%"
            p(f"| {scen} | {'+'.join(dg['truth_multilabel'])} | {m['n_detected']} | {pct(m['class_accuracy'])} | "
              f"{', '.join(f'{k} {v}' for k, v in sorted(m['dominant_track'].items()))} | {pct(o['v1_accuracy'])} | "
              f"{pct(o['v2_exact'])} | {', '.join(f'{k} {v}' for k, v in sorted(o['first_alarm_triggers'].items()))} |")
        p("")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L_))


def figure(r, orr, out_dir):
    scens = list(r["delays"].keys())
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), squeeze=False)
    for ax, scen in zip(axes.flat, scens):
        reg = "S2_churn" if scen == "S2->S3" else "S1_nominal"
        vkey = "validation_S2" if scen == "S2->S3" else "validation_S1"
        xs, ys, xo, yo = [], [], [], []
        for L in r["delays"][scen]:
            v = r[vkey].get(L)
            if v and v["arl0"]:
                xs.append(v["arl0"])
                ys.append(r["delays"][scen][L]["mean_delay_censored"])
            o = orr["arl"]["delays"].get(scen, {}).get(L, {}).get("Tri-track @a/3")
            ov = orr["arl"]["validation"][reg].get(L, {}).get("Tri-track @a/3")
            if o and ov and ov["arl0"]:
                xo.append(ov["arl0"])
                yo.append(o["mean_delay_censored"])
        ax.plot(xo, yo, "*-", color="#d62728", label="Tri-track OR @a/3")
        ax.plot(xs, ys, "o-", color="#1f77b4", label=f"Tri-track MEWMA (lam={r['lam_selected']})")
        ax.set_xscale("log")
        ax.set_title(scen, fontsize=9)
        ax.set_xlabel("measured ARL$_0$ (steps)")
        ax.set_ylabel("mean delay (cens. 200)")
        ax.grid(alpha=0.3, which="both")
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_mewma_vs_or.pdf"))
    fig.savefig(os.path.join(out_dir, "fig_mewma_vs_or.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
