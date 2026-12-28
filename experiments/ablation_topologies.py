"""
experiments/ablation_topologies.py
==========================
Two follow-up experiments for the hybrid fusion (Tri-track OR + long-memory
MEWMA, lambda = 0.002, beta = 0.2 as tuned on the paper topology; not
re-tuned here).

  ablation    Role of Track 2 on the paper topology, on the
              same test episodes as results/calibrated_detection/: T2 = H0+H1 (reference),
              T2 = H0 only, no T2 (T1 + T3), T2 replaced by a telemetry-only
              track (cpu/mem/battery means). Each variant is reported as an
              OR fusion (alpha/k per track) and as a hybrid fusion.
  topologies  The same detectors on the tiered, geometric and scale-free
              families (calibration, ARL0 validation on S1 and S2, the eight
              transitions), next to CUSUM-T1, CUSUM-T3 and the MEWMA alone.

Usage
  python -m experiments.ablation_topologies --cache cache --output results/ablation_topologies
"""

import argparse
import json
import os
import time

import numpy as np

from tritrack.mewma import batch_mewma, fit_mewma
from tritrack.calibration import (
    arl0_from_alarms, batch_cusum, calibrate_thresholds, delay_metrics, fuse_or,
    kappa_and_dev_stats, simulate_dataset,
)
from experiments.calibrated_detection import CT, S1_SCENARIOS, T_CHANGE, log, to_jsonable

LAM, BETA = 0.002, 0.2
LS = [200, 1000, 10000]
SCENARIOS = list(S1_SCENARIOS.items()) + [("S2->S3", "S3_link_degradation")]

TRACKS = {
    "T1": lambda d: d["stats"],
    "T2": lambda d: d["ph"],
    "T2_H0": lambda d: d["ph"][..., :3],
    "Tel": lambda d: d["stats"][..., 3:6],
    "T3": lambda d: d["spec"],
}
VARIANTS = {
    "T1+T2(H0+H1)+T3 (reference)": ["T1", "T2", "T3"],
    "T1+T2(H0 only)+T3": ["T1", "T2_H0", "T3"],
    "T1+T3 (no Track 2)": ["T1", "T3"],
    "T1+Telemetry+T3": ["T1", "Tel", "T3"],
}


class Fusions:
    """Per-track CUSUMs (alpha, alpha/k, beta*alpha/k), MEWMA over the
    selected tracks (alpha and (1-beta)*alpha)."""

    def __init__(self, cal, tracks, Ls):
        self.tracks, self.Ls, k = list(tracks), list(Ls), len(tracks)
        self.kappa, self.th = {}, {}
        for tr in self.tracks:
            X = TRACKS[tr](cal)
            self.kappa[tr] = kappa_and_dev_stats(X)[0]
            targets = {(kind, L): r for L in Ls for kind, r in
                       (("single", 1.0 / L), ("or", 1.0 / (k * L)), ("hyb", BETA / (k * L)))}
            res = calibrate_thresholds(X, self.kappa[tr], list(targets.values()))
            for key, r in targets.items():
                self.th[(tr,) + key] = res[float(r)][0]
        Xc = self.stack(cal)
        sl, o = {}, 0
        for tr in self.tracks:
            w = TRACKS[tr](cal).shape[-1]
            sl[tr] = slice(o, o + w)
            o += w
        self.mw = fit_mewma(Xc, LAM, track_slices=sl)
        targets = {(kind, L): r for L in Ls for kind, r in (("mewma", 1.0 / L), ("hyb", (1 - BETA) / L))}
        res = calibrate_thresholds(Xc, float(Xc.shape[-1]), list(targets.values()),
                                   runner=lambda X_, hs: batch_mewma(X_, self.mw, hs))
        self.mth = {key: res[float(r)][0] for key, r in targets.items()}

    def stack(self, d):
        return np.concatenate([TRACKS[tr](d) for tr in self.tracks], axis=2).astype(np.float32)

    def alarms(self, d, singles=()):
        out = {L: {} for L in self.Ls}
        per = {}
        for tr in self.tracks:
            keys = [(kind, L) for L in self.Ls for kind in ("single", "or", "hyb")]
            a = batch_cusum(TRACKS[tr](d), self.kappa[tr], [self.th[(tr,) + k] for k in keys])
            for i, k in enumerate(keys):
                per[(tr,) + k] = a[i]
        keys = [(kind, L) for L in self.Ls for kind in ("mewma", "hyb")]
        am = batch_mewma(self.stack(d), self.mw, [self.mth[k] for k in keys])
        mw = {k: am[i] for i, k in enumerate(keys)}
        for L in self.Ls:
            out[L]["OR"] = fuse_or([per[(tr, "or", L)] for tr in self.tracks])
            out[L]["Hybrid"] = fuse_or([per[(tr, "hyb", L)] for tr in self.tracks] + [mw[("hyb", L)]])
            out[L]["MEWMA"] = mw[("mewma", L)]
            for tr in singles:
                out[L][f"CUSUM-{tr}"] = per[(tr, "single", L)]
        return out


def evaluate(fam, tracks, kw, sizes, singles=(), with_mewma=False):
    n_cal, T_cal, n_s2, T_s2, n_ch = sizes
    off = {"paper": 0, "tiered": 1, "geometric": 2, "scale_free": 3}[fam] * 1000000
    cal = simulate_dataset("S1_nominal", "S1_nominal", 0, T_cal, n_cal, 200000 + off, topology=fam, **kw)
    f1 = Fusions(cal, tracks, LS)
    del cal
    val = simulate_dataset("S1_nominal", "S1_nominal", 0, T_cal, n_cal, 220000 + off, topology=fam, **kw)
    keep = lambda dct: {m: x for m, x in dct.items() if with_mewma or m != "MEWMA"}
    al = f1.alarms(val, singles)
    res = {"validation_S1": {L: {m: arl0_from_alarms(x) for m, x in keep(al[L]).items()} for L in LS}}
    del val
    cal2 = simulate_dataset("S2_churn", "S2_churn", 0, T_s2, n_s2, 240000 + off, topology=fam, **kw)
    f2 = Fusions(cal2, tracks, LS)
    del cal2
    val2 = simulate_dataset("S2_churn", "S2_churn", 0, T_s2, n_s2, 260000 + off, topology=fam, **kw)
    al = f2.alarms(val2, singles)
    res["validation_S2"] = {L: {m: arl0_from_alarms(x) for m, x in keep(al[L]).items()} for L in LS}
    del val2
    res["delays"] = {}
    for si, (scen, r1) in enumerate(SCENARIOS):
        r0 = "S2_churn" if scen == "S2->S3" else "S1_nominal"
        d = simulate_dataset(r0, r1, CT, T_CHANGE, n_ch, 300000 + 1000 * si + off, topology=fam, **kw)
        al = (f2 if r0 == "S2_churn" else f1).alarms(d, singles)
        res["delays"][scen] = {L: {m: delay_metrics(x, CT) for m, x in keep(al[L]).items()} for L in LS}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--output", default="results/ablation_topologies")
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--experiments", nargs="+", default=["ablation", "topologies"])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    kw = dict(M=32, procs=args.procs, cache_dir=args.cache)
    sizes = (40, 800, 30, 800, 30) if args.quick else (500, 2000, 300, 2000, 200)
    out = {"metadata": {"lam": LAM, "beta": BETA, "L": LS, "sizes": sizes,
                        "note": "lambda and beta tuned on the paper topology, not re-tuned"}}
    path = os.path.join(args.output, "results.json")
    t0 = time.time()
    if "ablation" in args.experiments:
        out["ablation"] = {}
        for name, tracks in VARIANTS.items():
            log(f"ablation variant {name}")
            out["ablation"][name] = evaluate("paper", tracks, kw, sizes)
            json.dump(to_jsonable(out), open(path, "w", encoding="utf-8"), indent=1)
    if "topologies" in args.experiments:
        out["topologies"] = {}
        for fam in ("tiered", "geometric", "scale_free"):
            log(f"topology {fam}")
            out["topologies"][fam] = evaluate(fam, ["T1", "T2", "T3"], kw, sizes,
                                              singles=("T1", "T3"), with_mewma=True)
            json.dump(to_jsonable(out), open(path, "w", encoding="utf-8"), indent=1)
    out["metadata"]["runtime_min"] = (time.time() - t0) / 60
    out = to_jsonable(out)
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    write_summary(out, args.output)
    log(f"done in {(time.time()-t0)/60:.1f} min")


def write_summary(r, out_dir):
    f2 = lambda x, nd=2: "—" if x is None else f"{x:.{nd}f}"
    cell = lambda m: f"{f2(m['mean_delay_censored'])} ({f2(100*m['miss_rate'],0)}%)"

    def arl(v):
        c = v["arl0_ci_garwood"]
        return f"{f2(v['arl0'],0)} [{f2(c[0],0)}, {f2(c[1],0) if c[1] is not None else 'inf'}]"

    L_ = []
    p = L_.append
    p("# Track-2 ablation and other topologies (hybrid fusion) — summary (generated)\n")
    p("lambda = 0.002, beta = 0.2 (tuned on the paper topology, not re-tuned). Delays in steps, "
      "censored at 200 post-change steps; miss rate in brackets.\n")
    blocks = []
    if "ablation" in r:
        blocks.append(("## Track-2 ablation (paper topology)", r["ablation"]))
    if "topologies" in r:
        blocks.append(("## Other topology families", r["topologies"]))
    for title, group in blocks:
        p(title + "\n")
        for name, res in group.items():
            p(f"### {name}\n")
            meths = list(res["validation_S1"][str(LS[0])].keys())
            p("| ARL0 target | " + " | ".join(f"{m} S1" for m in meths) + " | " + " | ".join(f"{m} S2" for m in meths) + " |")
            p("|---|" + "---|" * (2 * len(meths)))
            for L in res["validation_S1"]:
                p(f"| {L} | " + " | ".join(arl(res["validation_S1"][L][m]) for m in meths) + " | "
                  + " | ".join(arl(res["validation_S2"][L][m]) for m in meths) + " |")
            p("")
            for L in res["validation_S1"]:
                p(f"Mean delay, ARL0 target {L}\n")
                p("| transition | " + " | ".join(meths) + " |")
                p("|---|" + "---|" * len(meths))
                for scen, byL in res["delays"].items():
                    p(f"| {scen} | " + " | ".join(cell(byL[L][m]) for m in meths) + " |")
                p("")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L_))


if __name__ == "__main__":
    main()
