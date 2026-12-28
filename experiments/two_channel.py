"""
experiments/two_channel.py
=========================
Hybrid fusion: OR over the three Tri-track EWMA-CUSUMs AND a long-memory
MEWMA over the three tracks (tritrack/mewma.py), with one shared false-alarm
budget.

  For a target ARL0 = L, a share beta of the budget goes to the Tri-track
  (each track at beta / (3L) alarms per step) and 1 - beta to the MEWMA
  ((1 - beta) / L). The four channels are OR-fused with the usual 10-step
  refractory period; the realised ARL0 is measured on independent streams.

  Diagnosis: if a Tri-track channel fires at the fused alarm, the original
  CausalFaultAttributor (v1 / v2 rules) labels it; if only the MEWMA fires,
  the MEWMA per-track diagnosis labels it.

Protocol (same as experiments/mewma_channel.py)
  (lambda, beta) are tuned on the separate tuning episodes (seeds 700000+),
  seven S1 transitions, ARL0 target 1000, criterion = mean censored delay.
  The test uses the same episodes as results/calibrated_detection/ and results/mewma_channel/.

Usage
  python -m experiments.two_channel --cache cache --output results/two_channel
  # wider tuning grids (revision of the first grid, whose selection sat at the edges)
  python -m experiments.two_channel --cache cache --output results/two_channel_wide_grid \
         --lam-grid 0.0005 0.001 0.002 0.005 0.01 0.02 0.05 --beta-grid 0.2 0.333 0.5 0.667 0.8 0.9
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from tritrack.baselines import (
    SCENARIO_TRUE_MULTILABEL, SCENARIO_TRUE_STRUCTURAL, CausalFaultAttributor,
    fit_attribution_h0_params,
)
from tritrack.mewma import batch_mewma, diagnose, fit_mewma, stack_tracks
from tritrack.calibration import (
    TRACE_FAULTS, arl0_from_alarms, batch_cusum, calibrate_thresholds, delay_metrics,
    emulated_trace_dataset, fuse_or, kappa_and_dev_stats, simulate_dataset,
)
from experiments.calibrated_detection import (
    CT, INTENSITY_GRID, S1_SCENARIOS, T_CHANGE, TRACE_CT, log, to_jsonable,
)

LAM_GRID = [0.002, 0.005, 0.01, 0.02, 0.05]
BETA_GRID = [0.5, 2.0 / 3.0, 0.8, 0.9]
TRACKS = ("stats", "ph", "spec")
TEST_SCENARIOS = list(S1_SCENARIOS.items()) + [("S2->S3", "S3_link_degradation")]


class HybridCalib:
    """Per-track kappas/thresholds and MEWMA model/thresholds for one regime."""

    def __init__(self, cal, lam, betas, Ls, n_sub=None):
        sub = {k: (v[:n_sub] if n_sub else v) for k, v in cal.items()}
        self.kappa = {f: kappa_and_dev_stats(sub[f])[0] for f in TRACKS}
        self.th, self.mth = {}, {}
        rates_tr = {(b, L): b / (3.0 * L) for b in betas for L in Ls}
        for f in TRACKS:
            res = calibrate_thresholds(sub[f], self.kappa[f], list(rates_tr.values()))
            for key, r in rates_tr.items():
                self.th[(f,) + key] = res[float(r)][0]
        X = stack_tracks(sub)
        self.model = fit_mewma(X, lam)
        rates_m = {(b, L): (1.0 - b) / L for b in betas for L in Ls}
        res = calibrate_thresholds(X, 22.0, list(rates_m.values()),
                                   runner=lambda X_, hs: batch_mewma(X_, self.model, hs))
        for key, r in rates_m.items():
            self.mth[key] = res[float(r)][0]

    def channels(self, data, keys):
        """{(beta, L): (track_alarms list, mewma_alarms)} with batched passes."""
        keys = list(keys)
        tr = {}
        for f in TRACKS:
            hs = [self.th[(f,) + k] for k in keys]
            a = batch_cusum(data[f], self.kappa[f], hs)
            for i, k in enumerate(keys):
                tr.setdefault(k, []).append(a[i])
        am = batch_mewma(stack_tracks(data), self.model, [self.mth[k] for k in keys])
        return {k: (tr[k], am[i]) for i, k in enumerate(keys)}


def hybrid_alarms(track_alarms, mewma_alarm):
    return fuse_or(list(track_alarms) + [mewma_alarm])


def _attr_job(job):
    s, sp, alarm_t, h0, ct = job
    att = CausalFaultAttributor(confirm_window=10, h0_params=h0)
    at = set(alarm_t)
    for t in range(s.shape[0]):
        f = t in at
        att.step(s[t], sp[t], t, alarm_fired=f,
                 extra_meta={"n_tracks": 1, "confirm_latency": None} if f else None)
    att.finalize()
    post = [ev for ev in att.events if ev["t"] >= ct]
    return None if not post else (post[0]["attribution"], list(post[0]["multilabel_v2"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--output", default="results/two_channel")
    ap.add_argument("--or-json", default="results/calibrated_detection/results.json")
    ap.add_argument("--mewma-json", default="results/mewma_channel/results.json")
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--lam-grid", type=float, nargs="+", default=LAM_GRID)
    ap.add_argument("--beta-grid", type=float, nargs="+", default=BETA_GRID)
    args = ap.parse_args()
    q = args.quick
    lam_grid, beta_grid = sorted(args.lam_grid), sorted(args.beta_grid)
    os.makedirs(args.output, exist_ok=True)
    t0 = time.time()
    kw = dict(topology="paper", M=32, procs=args.procs, cache_dir=args.cache)
    n_cal, T_cal = (40, 800) if q else (500, 2000)
    n_s2, T_s2 = (30, 800) if q else (300, 2000)
    n_ch = 30 if q else 200
    n_tune = 20 if q else 60
    L_grid = [200, 1000] if q else [100, 200, 500, 1000, 2000, 5000, 10000]
    int_L = [200, 1000] if q else [200, 10000]
    diag_L = [1000] if q else [1000, 10000]
    trace_L = [200] if q else [200, 1000]
    out = {"metadata": {"quick": q, "lam_grid": lam_grid, "beta_grid": beta_grid,
                        "tuning": f"{n_tune} episodes per S1 transition, seeds 700000+, ARL0 target 1000"}}

    cal = simulate_dataset("S1_nominal", "S1_nominal", 0, T_cal, n_cal, 200000, **kw)
    val = simulate_dataset("S1_nominal", "S1_nominal", 0, T_cal, n_cal, 220000, **kw)

    # ---------------- tuning ----------------
    log("tuning (lambda, beta)")
    tune = {scen: simulate_dataset("S1_nominal", r1, CT, T_CHANGE, n_tune, 700000 + 1000 * i, **kw)
            for i, (scen, r1) in enumerate(S1_SCENARIOS.items())}
    tuning = {}
    for lam in lam_grid:
        hc = HybridCalib(cal, lam, beta_grid, [1000], n_sub=min(200, n_cal))
        keys = [(b, 1000) for b in beta_grid]
        per = {b: {} for b in beta_grid}
        for scen, d in tune.items():
            ch = hc.channels(d, keys)
            for b in beta_grid:
                per[b][scen] = delay_metrics(hybrid_alarms(*ch[(b, 1000)]), CT)["mean_delay_censored"]
        for b in beta_grid:
            tuning[f"lam={lam}|beta={b:.3f}"] = {"lam": lam, "beta": b, "per_transition": per[b],
                                                 "mean": float(np.mean(list(per[b].values())))}
            log(f"  lam={lam} beta={b:.3f}: mean={tuning[f'lam={lam}|beta={b:.3f}']['mean']:.2f}")
    best = min(tuning.values(), key=lambda v: v["mean"])
    lam, beta = best["lam"], best["beta"]
    out["tuning"], out["selected"] = tuning, {
        "lam": lam, "beta": beta,
        "lam_at_grid_edge": lam in (lam_grid[0], lam_grid[-1]),
        "beta_at_grid_edge": beta in (beta_grid[0], beta_grid[-1])}
    log(f"selected lam={lam} beta={beta:.3f}")

    # ---------------- test ----------------
    Ls_all = sorted(set(L_grid) | set(int_L) | set(diag_L))
    hc1 = HybridCalib(cal, lam, [beta], Ls_all)
    ch = hc1.channels(val, [(beta, L) for L in L_grid])
    out["validation_S1"] = {L: arl0_from_alarms(hybrid_alarms(*ch[(beta, L)])) for L in L_grid}
    for L in L_grid:
        v = out["validation_S1"][L]
        log(f"  S1 ARL0 target {L}: {v['arl0']:.0f} {v['arl0_ci_garwood']}")
    del val
    cal2 = simulate_dataset("S2_churn", "S2_churn", 0, T_s2, n_s2, 240000, **kw)
    val2 = simulate_dataset("S2_churn", "S2_churn", 0, T_s2, n_s2, 260000, **kw)
    hc2 = HybridCalib(cal2, lam, [beta], sorted(set(L_grid) | set(diag_L)))
    ch = hc2.channels(val2, [(beta, L) for L in L_grid])
    out["validation_S2"] = {L: arl0_from_alarms(hybrid_alarms(*ch[(beta, L)])) for L in L_grid}
    h0_1 = fit_attribution_h0_params(list(cal["stats"][:200, :200]), list(cal["spec"][:200, :200]))
    h0_2 = fit_attribution_h0_params(list(cal2["stats"][:200, :200]), list(cal2["spec"][:200, :200]))
    del cal2, val2

    out["delays"], out["diagnosis"] = {}, {}
    for si, (scen, r1) in enumerate(TEST_SCENARIOS):
        r0 = "S2_churn" if scen == "S2->S3" else "S1_nominal"
        d = simulate_dataset(r0, r1, CT, T_CHANGE, n_ch, 300000 + 1000 * si, **kw)
        hc, h0 = (hc2, h0_2) if r0 == "S2_churn" else (hc1, h0_1)
        ch = hc.channels(d, [(beta, L) for L in sorted(set(L_grid) | set(diag_L))])
        out["delays"][scen] = {}
        for L in L_grid:
            met = delay_metrics(hybrid_alarms(*ch[(beta, L)]), CT)
            out["delays"][scen][L] = met
        out["diagnosis"][scen] = {}
        truth = set(SCENARIO_TRUE_MULTILABEL[scen])
        for L in diag_L:
            tr_al, m_al = ch[(beta, L)]
            hyb = hybrid_alarms(tr_al, m_al)
            any_tr = np.logical_or.reduce(tr_al)
            _, zs = batch_mewma(stack_tracks(d), hc.model, [hc.mth[(beta, L)]], keep_z=True)
            jobs = [(d["stats"][e], d["spec"][e], list(np.flatnonzero(hyb[e])), h0, CT)
                    for e in range(hyb.shape[0])]
            with Pool(args.procs) as pool:
                attr = pool.map(_attr_job, jobs, chunksize=8)
            src = {"tritrack": 0, "mewma_only": 0}
            ok_v1, ok_v2, n_det = 0, 0, 0
            mew_cls = {}
            for e in range(hyb.shape[0]):
                post = np.flatnonzero(hyb[e, CT:])
                if not len(post):
                    continue
                t = CT + int(post[0])
                n_det += 1
                if any_tr[e, t]:
                    src["tritrack"] += 1
                    a = attr[e]
                    ok_v1 += int(a is not None and a[0] == SCENARIO_TRUE_STRUCTURAL[scen])
                    ok_v2 += int(a is not None and set(a[1]) == truth)
                else:
                    src["mewma_only"] += 1
                    z = zs.get((e, t))
                    if z is None:  # MEWMA reset by an earlier alarm at the same step
                        continue
                    dg = diagnose(z, hc.model)
                    mew_cls[dg["fault_class"]] = mew_cls.get(dg["fault_class"], 0) + 1
                    hit = int(dg["fault_class"] in truth)
                    ok_v1 += hit
                    ok_v2 += hit
            out["diagnosis"][scen][L] = {
                "n_detected": n_det, "source_of_first_alarm": src,
                "accuracy_with_v1": ok_v1 / n_det if n_det else None,
                "accuracy_with_v2": ok_v2 / n_det if n_det else None,
                "mewma_only_predicted_class": mew_cls, "truth_multilabel": sorted(truth),
            }
        log(f"  {scen}: L=1000 delay={out['delays'][scen][1000]['mean_delay_censored']:.2f} "
            f"src={out['diagnosis'][scen][diag_L[0]]['source_of_first_alarm']}")

    out["intensity"] = {}
    for fi, (reg, levels) in enumerate(INTENSITY_GRID.items()):
        out["intensity"][reg] = {}
        for li, lev in enumerate(levels):
            if q and li % 2:
                continue
            d = simulate_dataset("S1_nominal", reg, CT, T_CHANGE, n_ch, 400000 + 10000 * fi + 1000 * li,
                                 intensity=lev, **kw)
            ch = hc1.channels(d, [(beta, L) for L in int_L])
            out["intensity"][reg][lev] = {L: delay_metrics(hybrid_alarms(*ch[(beta, L)]), CT) for L in int_L}
    log("intensity done")

    tc, _ = emulated_trace_dataset(*((10, 300) if q else (50, 400)), 600000, procs=args.procs)
    tv, _ = emulated_trace_dataset(*((10, 300) if q else (50, 400)), 610000, procs=args.procs)
    hct = HybridCalib(tc, lam, [beta], trace_L)
    ch = hct.channels(tv, [(beta, L) for L in trace_L])
    out["trace"] = {"validation": {L: arl0_from_alarms(hybrid_alarms(*ch[(beta, L)])) for L in trace_L},
                    "delays": {}}
    for fi, fault in enumerate(TRACE_FAULTS):
        d, _ = emulated_trace_dataset(15 if q else 60, 300, 620000 + 1000 * fi, fault=fault,
                                      t_fault=TRACE_CT, procs=args.procs)
        ch = hct.channels(d, [(beta, L) for L in trace_L])
        out["trace"]["delays"][fault] = {L: delay_metrics(hybrid_alarms(*ch[(beta, L)]), TRACE_CT)
                                         for L in trace_L}
    log("trace done")

    out["metadata"]["runtime_min"] = (time.time() - t0) / 60.0
    out = to_jsonable(out)
    with open(os.path.join(args.output, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    load = lambda p: json.load(open(p, encoding="utf-8")) if p and os.path.exists(p) else None
    write_summary(out, load(args.or_json), load(args.mewma_json), args.output)
    log(f"done in {(time.time()-t0)/60:.1f} min")


def _f(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def _cell(m):
    return "—" if m is None else f"{_f(m['mean_delay_censored'])} ({_f(100*m['miss_rate'],0)}%)"


def _arl(v):
    if v is None:
        return "—"
    c = v["arl0_ci_garwood"]
    return f"{_f(v['arl0'],0)} [{_f(c[0],0)}, {_f(c[1],0) if c[1] is not None else 'inf'}]"


def write_summary(r, orr, mw, out_dir):
    L_ = []
    p = L_.append
    s = r["selected"]
    p("# Hybrid fusion (Tri-track OR + long-memory MEWMA) — summary (generated)\n")
    p(f"Grids: lambda {r['metadata']['lam_grid']}, beta {[round(b, 3) for b in r['metadata']['beta_grid']]}. "
      f"Selected value at a grid edge: lambda {s.get('lam_at_grid_edge')}, beta {s.get('beta_at_grid_edge')}.\n")
    p(f"Selected on tuning episodes only: lambda = {s['lam']}, beta = {s['beta']:.3f} (share of the "
      "false-alarm budget given to the Tri-track). OR = Tri-track @a/3 (results/calibrated_detection), MEWMA = joint "
      "fusion alone (results/mewma_channel), same test episodes. Delays in steps, censored at 200.\n")
    p("## Tuning (mean censored delay, 7 S1 transitions, ARL0 target 1000)\n")
    p("| lambda | beta | " + " | ".join(next(iter(r["tuning"].values()))["per_transition"]) + " | mean |")
    p("|---|---|" + "---|" * 8)
    for v in r["tuning"].values():
        p(f"| {v['lam']} | {v['beta']:.3f} | " + " | ".join(_f(x) for x in v["per_transition"].values())
          + f" | {_f(v['mean'])} |")
    p("")
    p("## ARL0 validation (Garwood 95% CI)\n")
    p("| target | Hybrid S1 | OR S1 | MEWMA S1 | Hybrid S2 | OR S2 | MEWMA S2 |")
    p("|---|---|---|---|---|---|---|")
    for L in r["validation_S1"]:
        g = lambda d, *k: (d or {}).get(k[0], {}).get(k[1], {}).get(L, {}).get(k[2]) if d else None
        o1 = orr["arl"]["validation"]["S1_nominal"].get(L, {}).get("Tri-track @a/3") if orr else None
        o2 = orr["arl"]["validation"]["S2_churn"].get(L, {}).get("Tri-track @a/3") if orr else None
        m1 = mw["validation_S1"].get(L) if mw else None
        m2 = mw["validation_S2"].get(L) if mw else None
        p(f"| {L} | {_arl(r['validation_S1'][L])} | {_arl(o1)} | {_arl(m1)} | "
          f"{_arl(r['validation_S2'].get(L))} | {_arl(o2)} | {_arl(m2)} |")
    p("")
    p("## Mean delay (miss rate): Hybrid / OR / MEWMA\n")
    Ls = list(next(iter(r["delays"].values())))
    for L in Ls:
        p(f"### ARL0 target {L}\n")
        p("| transition | Hybrid | OR | MEWMA |")
        p("|---|---|---|---|")
        for scen, byL in r["delays"].items():
            o = orr["arl"]["delays"].get(scen, {}).get(L, {}).get("Tri-track @a/3") if orr else None
            m = mw["delays"].get(scen, {}).get(L) if mw else None
            p(f"| {scen} | {_cell(byL[L])} | {_cell(o)} | {_cell(m)} |")
        p("")
    p("## Graded intensity: Hybrid / OR / MEWMA\n")
    for reg, byLev in r["intensity"].items():
        Li = list(next(iter(byLev.values())))
        p(f"**{reg}**\n")
        p("| intensity | " + " | ".join(f"L={L} Hybrid | L={L} OR | L={L} MEWMA" for L in Li) + " |")
        p("|---|" + "---|" * (3 * len(Li)))
        for lev, byL in byLev.items():
            cells = []
            for L in Li:
                o = orr["intensity"]["delays"].get(reg, {}).get(lev, {}).get(L, {}).get("Tri-track @a/3") if orr else None
                m = mw["intensity"].get(reg, {}).get(lev, {}).get(L) if mw else None
                cells += [_cell(byL[L]), _cell(o), _cell(m)]
            p(f"| {lev} | " + " | ".join(cells) + " |")
        p("")
    p("## Emulated trace (fault at step 200, censored at 100)\n")
    for L, v in r["trace"]["validation"].items():
        o = orr["trace"]["validation"].get(L, {}).get("Tri-track @a/3") if orr else None
        m = mw["trace"]["validation"].get(L) if mw else None
        p(f"ARL0 target {L}: Hybrid {_arl(v)}; OR {_arl(o)}; MEWMA {_arl(m)}\n")
        p("| fault | Hybrid | OR | MEWMA |")
        p("|---|---|---|---|")
        for fault, byL in r["trace"]["delays"].items():
            o2 = orr["trace"]["delays"].get(fault, {}).get(L, {}).get("Tri-track @a/3") if orr else None
            m2 = mw["trace"]["delays"].get(fault, {}).get(L) if mw else None
            p(f"| {fault} | {_cell(byL[L])} | {_cell(o2)} | {_cell(m2)} |")
        p("")
    p("## Diagnosis of the first post-change alarm\n")
    p("Tri-track-sourced alarms are labelled by the original attributor (v1 or v2 rule); MEWMA-only "
      "alarms by the MEWMA per-track diagnosis. Accuracy: v1 = class equals the structural truth, "
      "v2 = exact multi-label match; MEWMA class counts as correct if it is in the true label set.\n")
    for L in next(iter(r["diagnosis"].values())):
        p(f"### ARL0 target {L}\n")
        p("| transition | truth | detected | first alarm from Tri-track / MEWMA only | accuracy (v1) | accuracy (v2) |")
        p("|---|---|---|---|---|---|")
        for scen, byL in r["diagnosis"].items():
            dg = byL[L]
            pct = lambda x: "—" if x is None else f"{100*x:.0f}%"
            p(f"| {scen} | {'+'.join(dg['truth_multilabel'])} | {dg['n_detected']} | "
              f"{dg['source_of_first_alarm']['tritrack']} / {dg['source_of_first_alarm']['mewma_only']} | "
              f"{pct(dg['accuracy_with_v1'])} | {pct(dg['accuracy_with_v2'])} |")
        p("")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L_))


if __name__ == "__main__":
    main()
