"""
experiments/mcusum_survival_heldout.py
==========================
Held-out diagnosis, survival view, matched false-alarm rates and MCUSUM. Paper topology, M = 32,
hybrid lambda 0.002, beta 0.2; same calibration, validation and test
episodes as results/baselines_management/ unless stated.

  heldout   The diagnosis rule retained in the paper (calibrated
            attribution v2, MEWMA group diagnosis when no calibrated test
            fires on a MEWMA alarm) was chosen after looking at the test
            episodes. It is re-scored here, unchanged, on 200 fresh episodes
            per transition (seeds 950000 + 1000 i) never used before, next
            to the rule of the paper, the OR and the MEWMA alone.
  survival  Detection delays are capped at the 200-step horizon, i.e.
            right-censored. Kaplan-Meier curves per method, median, share
            detected by 10 / 50 / 200 steps, restricted mean time to
            detection RMST(200) with bootstrap CI, and the paired RMST
            difference to the hybrid (paired bootstrap over episodes,
            Holm-corrected two-sided p-values per transition and target).
            With a common fixed horizon RMST(200) equals the mean capped
            delay; the KM view adds the time profile.
  matched   Delay against REALISED false-alarm rate: every method is
            calibrated at 7 targets (200 ... 20 000); its realised ARL0 is
            measured on the independent validation streams; delay and miss
            rate are interpolated (log scale) at realised ARL0 = 1 000 and
            10 000. Points outside a method's realised range are not
            extrapolated.
  mcusum    Crosier MCUSUM on the same 22-dim stacked vector, with the same
            adaptive EWMA reference and per-track scales as the MEWMA
            ("adaptive"), and with a fixed reference equal to the
            calibration mean ("fixed"). The reference value k is tuned on
            the tuning episodes (seeds 700000+, ARL0 1 000, mean censored
            delay over the S1 transitions), like lambda for the MEWMA.

Usage
  python -m experiments.mcusum_survival_heldout --cache cache --extra-cache cache_extra --output results/mcusum_survival_heldout
"""

import argparse
import json
import os
import time

import numpy as np

from tritrack.published_baselines import extra_dataset, train_gnn_paper
from tritrack.baselines import SCENARIO_TRUE_MULTILABEL, fit_attribution_h0_params
from tritrack.mewma import _residuals, batch_mewma
from tritrack.calibration import arl0_from_alarms, calibrate_thresholds, delay_metrics, simulate_dataset
from experiments.baselines_management import SCENARIOS, Detectors, attribute, censored, holm
from experiments.longrun_diagnosis_loop import channels, diag_metrics, predictions
from experiments.calibrated_detection import CT, S1_SCENARIOS, T_CHANGE, log, to_jsonable

LS_EXT = [200, 500, 1000, 2000, 5000, 10000, 20000]
MAIN_L = [1000, 10000]
K_GRID = [0.5, 1.5, 3.0, 5.0]
HORIZON = T_CHANGE - CT


# ------------------------------------------------------------------ MCUSUM
def fit_mcusum(Xcal, ref, k, scale, ridge=0.05, alpha=0.05, warmup=20):
    if ref == "adaptive":
        r = _residuals(Xcal, alpha, warmup, scale=scale).astype(np.float64)
        mu = None
    else:
        mu = Xcal.reshape(-1, Xcal.shape[2]).mean(0).astype(np.float32)
        r = ((Xcal[:, warmup:] - mu) / scale).reshape(-1, Xcal.shape[2]).astype(np.float64)
    S = np.cov(r, rowvar=False)
    d = S.shape[0]
    Sinv = np.linalg.inv(S + ridge * np.trace(S) / d * np.eye(d))
    return {"ref": ref, "k": float(k), "scale": scale, "Sinv": Sinv.astype(np.float32), "mu": mu, "alpha": alpha}


def batch_mcusum(X, model, thresholds, refractory=10, warmup=20):
    X = np.asarray(X, np.float32)
    N, T, d = X.shape
    th = np.atleast_1d(np.asarray(thresholds, np.float64))
    H = len(th)
    k = np.float32(model["k"])
    sc, Sinv = model["scale"], model["Sinv"]
    a, b = np.float32(model["alpha"]), np.float32(1 - model["alpha"])
    m = np.repeat(X[None, :, 0, :], H, axis=0)
    S = np.zeros((H, N, d), np.float32)
    last = np.full((H, N), -10**9)
    al = np.zeros((H, N, T), bool)
    thc = th[:, None]
    for t in range(1, T):
        x = X[None, :, t, :]
        r = (x - m) / sc if model["ref"] == "adaptive" else np.broadcast_to((x - model["mu"]) / sc, S.shape)
        V = S + r
        C = np.sqrt(np.maximum(np.einsum("hnd,de,hne->hn", V, Sinv, V), 0))
        S = np.where((C <= k)[..., None], 0.0, V * (1 - k / np.maximum(C, 1e-12))[..., None]).astype(np.float32)
        stat = np.sqrt(np.maximum(np.einsum("hnd,de,hne->hn", S, Sinv, S), 0))
        m = b * m + a * x
        if t >= warmup:
            f = (stat >= thc) & ((t - last) > refractory)
            if f.any():
                S[f] = 0.0
                m[f] = np.broadcast_to(x, m.shape)[f]
                last = np.where(f, t, last)
                al[:, :, t] = f
    return al


def mcusum_thresholds(Xcal, model, Ls):
    res = calibrate_thresholds(Xcal, 10.0, [1.0 / L for L in Ls], runner=lambda X_, hs: batch_mcusum(X_, model, hs))
    return {L: res[1.0 / L][0] for L in Ls}


# ---------------------------------------------------------------- survival
def km(delays, events, horizon):
    """Kaplan-Meier curve of 'not yet detected' on integer times 0..horizon."""
    S = np.ones(horizon + 1)
    s = 1.0
    for t in range(horizon + 1):
        at_risk = np.sum(delays >= t)
        d = np.sum((delays == t) & events)
        if at_risk:
            s *= 1 - d / at_risk
        S[t] = s
    return S


def survival_metrics(a, n_boot=2000, seed=0):
    N, T = a.shape
    cd = censored(a)  # capped delay: first alarm index from CT, HORIZON if none
    ev = cd < HORIZON
    S = km(cd.astype(int), ev, HORIZON)
    med = int(np.argmax(S <= 0.5)) if (S <= 0.5).any() else None
    rmst = float(S[:HORIZON].sum())
    rng = np.random.default_rng(seed)
    bi = rng.integers(0, N, size=(n_boot, N))
    boots = np.minimum(cd[bi], HORIZON).mean(1)
    return {"km_median": med, "detected_by": {str(t): float(1 - S[t]) for t in (10, 50, HORIZON - 1)},
            "rmst": rmst, "rmst_ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "mean_capped_delay": float(cd.mean()), "km_curve": S[::5].round(4).tolist()}


def paired_rmst(a_ref, a_other, n_boot=4000, seed=1):
    x, y = censored(a_ref), censored(a_other)
    dif = y - x
    rng = np.random.default_rng(seed)
    bi = rng.integers(0, len(x), size=(n_boot, len(x)))
    bd = dif[bi].mean(1)
    p = 2 * min((bd <= 0).mean(), (bd >= 0).mean())
    return {"rmst_diff_vs_hybrid": float(dif.mean()),
            "ci95": [float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))],
            "p_boot": float(min(1.0, max(p, 1.0 / n_boot)))}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--extra-cache", default="cache_extra")
    ap.add_argument("--output", default="results/mcusum_survival_heldout")
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    t0 = time.time()
    kw = dict(topology="paper", M=32, procs=args.procs, cache_dir=args.cache)
    gnn = train_gnn_paper(os.path.join(args.extra_cache, "gnn_paper_seed0.pt"))
    ekw = dict(gnn_path=gnn, procs=args.procs, cache_dir=args.extra_cache)
    out = {"metadata": {"L_grid": LS_EXT, "main_L": MAIN_L, "k_grid": K_GRID, "horizon": HORIZON,
                        "fresh_seeds": "950000 + 1000 i", "hybrid": "lambda 0.002, beta 0.2"}}
    path = os.path.join(args.output, "results.json")

    # ---------------- calibration ----------------
    det, h0, mc, val = {}, {}, {}, {}
    cal1 = simulate_dataset("S1_nominal", "S1_nominal", 0, 2000, 500, 200000, **kw)
    stack = lambda d: np.concatenate([d["stats"], d["ph"], d["spec"]], axis=2).astype(np.float32)

    # MCUSUM tuning of k on tuning episodes (S1 transitions, ARL0 1000)
    log("MCUSUM: tuning k")
    det1 = Detectors(cal1, extra_dataset("S1_nominal", "S1_nominal", 0, 2000, 500, 200000, **ekw), LS_EXT)
    scale = det1.f.mw["scale"]
    sub = stack({k: v[:200] for k, v in cal1.items()})
    tune = {scen: stack(simulate_dataset("S1_nominal", r1, CT, T_CHANGE, 60, 700000 + 1000 * i, **kw))
            for i, (scen, r1) in enumerate(S1_SCENARIOS.items())}
    tuning, best = {}, {}
    for ref in ("adaptive", "fixed"):
        for k in K_GRID:
            mdl = fit_mcusum(sub, ref, k, scale)
            h = mcusum_thresholds(sub, mdl, [1000])[1000]
            per = {s: delay_metrics(batch_mcusum(X, mdl, [h])[0], CT)["mean_delay_censored"] for s, X in tune.items()}
            tuning[f"{ref}|k={k}"] = {"per_transition": per, "mean": float(np.mean(list(per.values())))}
            log(f"  {ref} k={k}: mean {tuning[f'{ref}|k={k}']['mean']:.2f}")
        best[ref] = min(K_GRID, key=lambda k: tuning[f"{ref}|k={k}"]["mean"])
    out["mcusum_tuning"] = {"grid": tuning, "selected_k": best}
    del tune

    for reg, (n, T, sc, sv) in {"S1_nominal": (500, 2000, 200000, 220000),
                                "S2_churn": (300, 2000, 240000, 260000)}.items():
        log(f"{reg}: calibration")
        cal = cal1 if reg == "S1_nominal" else simulate_dataset(reg, reg, 0, T, n, sc, **kw)
        det[reg] = det1 if reg == "S1_nominal" else Detectors(cal, extra_dataset(reg, reg, 0, T, n, sc, **ekw), LS_EXT)
        h0[reg] = fit_attribution_h0_params(list(cal["stats"][:200, :200]), list(cal["spec"][:200, :200]))
        Xc = stack(cal)
        mc[reg] = {}
        for ref in ("adaptive", "fixed"):
            mdl = fit_mcusum(Xc, ref, best[ref], det[reg].f.mw["scale"])
            mc[reg][ref] = (mdl, mcusum_thresholds(Xc, mdl, LS_EXT))
        del cal, Xc
        v = simulate_dataset(reg, reg, 0, T, n, sv, **kw)
        ev = extra_dataset(reg, reg, 0, T, n, sv, **ekw)
        al = all_alarms(det[reg], mc[reg], v, ev)
        val[reg] = {L: {m: arl0_from_alarms(a) for m, a in al[L].items()} for L in LS_EXT}
        del v, ev, al
    out["validation"] = val
    del cal1
    json.dump(to_jsonable(out), open(path, "w"), indent=1)

    # ---------------- test episodes: survival + matched ----------------
    out["survival"], out["tests"], out["curves"], out["matched"] = {}, {}, {}, {}
    for si, (scen, r1) in enumerate(SCENARIOS):
        r0 = "S2_churn" if scen == "S2->S3" else "S1_nominal"
        seed = 300000 + 1000 * si
        d = simulate_dataset(r0, r1, CT, T_CHANGE, 200, seed, **kw)
        e = extra_dataset(r0, r1, CT, T_CHANGE, 200, seed, with_queue=True, **ekw)
        al = all_alarms(det[r0], mc[r0], d, e)
        meths = list(al[LS_EXT[0]])
        out["survival"][scen] = {L: {m: survival_metrics(al[L][m]) for m in meths} for L in MAIN_L}
        out["tests"][scen] = {}
        for L in MAIN_L:
            raw = {m: paired_rmst(al[L]["Hybrid"], al[L][m]) for m in meths if m != "Hybrid"}
            adj = holm({m: v["p_boot"] for m, v in raw.items()})
            out["tests"][scen][L] = {m: {**v, "p_holm": adj[m]} for m, v in raw.items()}
        out["curves"][scen] = {}
        out["matched"][scen] = {}
        for m in meths:
            pts = []
            for L in LS_EXT:
                r = val[r0][L][m]["arl0"]
                dm = delay_metrics(al[L][m], CT)
                pts.append({"target": L, "realised_arl0": r, "delay": dm["mean_delay_censored"],
                            "miss": dm["miss_rate"]})
            out["curves"][scen][m] = pts
            ok = [p for p in pts if p["realised_arl0"]]
            ok.sort(key=lambda p: p["realised_arl0"])
            xs = np.log([p["realised_arl0"] for p in ok])
            res = {}
            for tgt in MAIN_L:
                if len(ok) >= 2 and xs[0] <= np.log(tgt) <= xs[-1]:
                    res[tgt] = {"delay": float(np.interp(np.log(tgt), xs, [p["delay"] for p in ok])),
                                "miss": float(np.interp(np.log(tgt), xs, [p["miss"] for p in ok]))}
                else:
                    res[tgt] = None
            out["matched"][scen][m] = res
        log(f"  {scen}: matched@1e4 hybrid {out['matched'][scen]['Hybrid'][10000]} "
            f"MCUSUM-a {out['matched'][scen]['MCUSUM (adaptive)'][10000]}")
        del d, e, al
        json.dump(to_jsonable(out), open(path, "w"), indent=1)

    # ---------------- held-out diagnosis ----------------
    out["heldout"] = {}
    pooled = {}
    for si, (scen, r1) in enumerate(SCENARIOS):
        r0 = "S2_churn" if scen == "S2->S3" else "S1_nominal"
        d = simulate_dataset(r0, r1, CT, T_CHANGE, 200, 950000 + 1000 * si, **kw)
        D = det[r0]
        truth = set(SCENARIO_TRUE_MULTILABEL[scen])
        out["heldout"][scen] = {}
        for L in MAIN_L:
            own = D.f.alarms(d)[L]
            hch, zs = channels(D, d, "hyb", L)
            anytr = np.logical_or.reduce(hch[:3])
            _, zm = batch_mewma(D.f.stack(d), D.f.mw, [D.f.mth[("mewma", L)]], keep_z=True)
            ev_h = attribute(d, own["Hybrid"], h0[r0], args.procs)
            ev_o = attribute(d, own["OR"], h0[r0], args.procs)
            ev_m = attribute(d, own["MEWMA"], h0[r0], args.procs)
            preds = {
                "Hybrid (v2 + MEWMA fallback)": predictions(own["Hybrid"], ev_h, "fallback", zs, D.f.mw, anytr, hch[3]),
                "Hybrid (rule of the paper)": predictions(own["Hybrid"], ev_h, "paper", zs, D.f.mw, anytr, hch[3]),
                "Tri-track OR": predictions(own["OR"], ev_o, "strict"),
                "MEWMA (v2 + MEWMA fallback)": predictions(own["MEWMA"], ev_m, "fallback", zm, D.f.mw, None, own["MEWMA"]),
            }
            out["heldout"][scen][L] = {}
            for m, pr in preds.items():
                rows = [(truth, dd, p) for dd, p, _, _ in pr]
                met = diag_metrics(rows)
                conf = {}
                for dd, p, _, _ in pr:
                    k_ = "missed" if not dd else ("undetermined" if p is None else "+".join(sorted(p)))
                    conf[k_] = conf.get(k_, 0) + 1
                met["confusion"] = conf
                out["heldout"][scen][L][m] = met
                pooled.setdefault((L, m), []).extend(rows)
        log(f"  held-out {scen} done")
        del d
    out["heldout_pooled"] = {}
    for (L, m), rows in pooled.items():
        out["heldout_pooled"].setdefault(L, {})[m] = diag_metrics(rows)
    out["metadata"]["runtime_min"] = (time.time() - t0) / 60
    out = to_jsonable(out)
    json.dump(out, open(path, "w"), indent=1)
    write_summary(out, args.output)
    log(f"done in {(time.time()-t0)/60:.1f} min")


def all_alarms(D, mcr, d, e):
    al = D.alarms(d, e)
    X = np.concatenate([d["stats"], d["ph"], d["spec"]], axis=2).astype(np.float32)
    for ref, (mdl, th) in mcr.items():
        a = batch_mcusum(X, mdl, [th[L] for L in D.Ls])
        for i, L in enumerate(D.Ls):
            al[L][f"MCUSUM ({ref})"] = a[i]
    return al


def write_summary(r, out_dir):
    pc = lambda x: "-" if x is None else f"{100*x:.0f} %"
    f1 = lambda x: "-" if x is None else f"{x:.1f}"
    L_ = ["# Held-out diagnosis, survival, matched rates, MCUSUM (paper topology, hybrid lambda 0.002, beta 0.2)\n"]
    L_.append(f"MCUSUM reference value k selected on tuning episodes: {r['mcusum_tuning']['selected_k']}\n")
    L_.append("| MCUSUM config | mean censored delay on tuning (ARL0 1000) |\n|---|---|")
    for k, v in r["mcusum_tuning"]["grid"].items():
        L_.append(f"| {k} | {v['mean']:.2f} |")
    L_.append("\n## 1. Held-out diagnosis (fresh episodes, seeds 950000+)\n")
    for L, mm in r["heldout_pooled"].items():
        L_.append(f"\n### ARL0 target {L}, pooled over 8 transitions (1 600 episodes)\n")
        L_.append("| Rule | detected | exact given detection | exact and detected | partial | undetermined | macro-F1 det. | macro-F1 all |")
        L_.append("|---|---|---|---|---|---|---|---|")
        for m, v in mm.items():
            L_.append(f"| {m} | {pc(v['detection_rate'])} | {pc(v['exact_given_detection'])} | {pc(v['exact_and_detected'])} "
                      f"| {pc(v['partial_given_detection'])} | {pc(v['undetermined_given_detection'])} "
                      f"| {v['macro_f1_given_detection']:.2f} | {v['macro_f1_all_episodes']:.2f} |")
    L_.append("\n### Per transition, target 10000: exact given detection (held-out)\n")
    rules = list(next(iter(r["heldout"].values()))["10000"])
    L_.append("| Transition | " + " | ".join(rules) + " |")
    L_.append("|---" * (len(rules) + 1) + "|")
    for s, dd in r["heldout"].items():
        L_.append(f"| {s} | " + " | ".join(pc(dd["10000"][m]["exact_given_detection"]) for m in rules) + " |")
    meths = list(next(iter(r["survival"].values()))["10000"])
    for L in ("1000", "10000"):
        L_.append(f"\n## 2. Survival view of the delays, target {L}: RMST(200) [95 % CI], KM median, detected by 50 steps; "
                  "* = paired RMST difference to the hybrid with Holm p < 0.05\n")
        L_.append("| Transition | " + " | ".join(meths) + " |")
        L_.append("|---" * (len(meths) + 1) + "|")
        for s, dd in r["survival"].items():
            cells = []
            for m in meths:
                v = dd[L][m]
                t = r["tests"][s][L].get(m)
                star = "*" if t and t["p_holm"] is not None and t["p_holm"] < 0.05 else ""
                cells.append(f"{v['rmst']:.1f} [{v['rmst_ci95'][0]:.1f}; {v['rmst_ci95'][1]:.1f}]{star}, "
                             f"med {'>200' if v['km_median'] is None else v['km_median']}, {pc(v['detected_by']['50'])}")
            L_.append(f"| {s} | " + " | ".join(cells) + " |")
    for L in ("1000", "10000"):
        L_.append(f"\n## 3. Delay (miss %) interpolated at REALISED ARL0 = {L} (validation streams); '-' = outside the method's realised range\n")
        L_.append("| Transition | " + " | ".join(meths) + " |")
        L_.append("|---" * (len(meths) + 1) + "|")
        for s, dd in r["matched"].items():
            L_.append(f"| {s} | " + " | ".join("-" if dd[m][L] is None else f"{dd[m][L]['delay']:.1f} ({100*dd[m][L]['miss']:.0f})"
                                              for m in meths) + " |")
    L_.append("\n## Realised ARL0 on validation streams (targets 1000 / 10000)\n")
    L_.append("| Method | S1 @1000 | S1 @10000 | S2 @1000 | S2 @10000 |\n|---|---|---|---|---|")
    for m in meths:
        g = lambda reg, L: f1(r["validation"][reg][L][m]["arl0"])
        L_.append(f"| {m} | {g('S1_nominal','1000')} | {g('S1_nominal','10000')} | {g('S2_churn','1000')} | {g('S2_churn','10000')} |")
    open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8").write("\n".join(L_) + "\n")


if __name__ == "__main__":
    main()
