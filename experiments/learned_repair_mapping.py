"""
experiments/learned_repair_mapping.py
===================
Closed management loop with a repair mapping learned on separate episodes
(follow-up of experiments/longrun_diagnosis_loop.py, where the mapping taken from the
paper's cost matrix sent node faults to the aggressive mode although the
Fog task queue serves them better in the conservative mode).

Protocol (fixed before running)
  * Tuning episodes, never used for testing: 60 per S1 transition (seeds
    700000 + 1000 i, the episodes already used to tune lambda and beta) and
    60 S2->S3 episodes (seed 790000).
  * For each detector with a diagnosis (hybrid, OR, MEWMA alone), each base
    regime (S1, S2) and each ARL0 target, the first determined diagnosis
    after the change is put in a bucket (node if the label set contains
    node_disruption, else reconfig, else link, else telemetry). For each
    bucket, the repair mode with the lowest mean post-change SLA violation
    on the tuning episodes is selected (repair applied from the diagnosis
    step). Buckets without tuning data keep the paper's mapping.
  * The oracle policies use, for each true regime, the mode that is best on
    the tuning episodes.
  * The test is the loop of experiments/longrun_diagnosis_loop.py on the same test
    episodes, with the learned mapping, against the same scalar policies;
    paired bootstrap CIs and Wilcoxon/Holm against the strongest scalar
    policy.

Usage
  python -m experiments.learned_repair_mapping --cache cache --extra-cache cache_extra --output results/learned_repair_mapping
"""

import argparse
import json
import os
import time

import numpy as np
from scipy.stats import wilcoxon

from tritrack.published_baselines import MODES, extra_dataset, train_gnn_paper
from tritrack.baselines import fit_attribution_h0_params
from tritrack.mewma import batch_mewma, diagnose
from tritrack.calibration import simulate_dataset
from experiments.baselines_management import LS, OPT_MODE, SCENARIOS, Detectors, attribute, ci, holm, mode_of
from experiments.longrun_diagnosis_loop import MGMT_LS, channels, run_policy
from experiments.calibrated_detection import CT, S1_SCENARIOS, T_CHANGE, log, to_jsonable

N_TUNE = 60
DETS = ["Hybrid", "Tri-track OR", "MEWMA"]


def bucket(lab):
    if "node_disruption" in lab:
        return "node"
    if "topology_reconfig" in lab:
        return "reconfig"
    if "link_degradation" in lab:
        return "link"
    return "telemetry"


PAPER = {"node": "aggressive", "reconfig": "aggressive", "link": "conservative", "telemetry": "conservative"}


def labels_per_alarm(D, d, alarms, evs, method, L):
    """{t: label set or None} per episode (attribution v2; MEWMA fallback for hybrid / MEWMA)."""
    zz, mch = None, None
    if method == "Hybrid":
        hch, zz = channels(D, d, "hyb", L)
        mch = hch[3]
    elif method == "MEWMA":
        _, zz = batch_mewma(D.f.stack(d), D.f.mw, [D.f.mth[("mewma", L)]], keep_z=True)
        mch = alarms
    out = []
    for ep in range(alarms.shape[0]):
        dct = {}
        for (te, _v1, _v2, strict, _h) in evs[ep]:
            lb = set(strict) if strict else None
            if lb is None and zz is not None and bool(mch[ep, te]) and (ep, te) in zz:
                lb = {diagnose(zz[(ep, te)], D.f.mw)["fault_class"]}
            dct[int(te)] = lb
        out.append(dct)
    return out


def det_alarms(D, d, method, L):
    own = D.f.alarms(d)[L]
    return {"Hybrid": own["Hybrid"], "Tri-track OR": own["OR"], "MEWMA": own["MEWMA"]}[method]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--extra-cache", default="cache_extra")
    ap.add_argument("--output", default="results/learned_repair_mapping")
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    t0 = time.time()
    kw = dict(topology="paper", M=32, procs=args.procs, cache_dir=args.cache)
    gnn = train_gnn_paper(os.path.join(args.extra_cache, "gnn_paper_seed0.pt"))
    ekw = dict(gnn_path=gnn, procs=args.procs, cache_dir=args.extra_cache)
    det, h0 = {}, {}
    for reg, (n, T, sc) in {"S1_nominal": (500, 2000, 200000), "S2_churn": (300, 2000, 240000)}.items():
        log(f"{reg}: calibration")
        cal = simulate_dataset(reg, reg, 0, T, n, sc, **kw)
        det[reg] = Detectors(cal, extra_dataset(reg, reg, 0, T, n, sc, **ekw), LS)
        h0[reg] = fit_attribution_h0_params(list(cal["stats"][:200, :200]), list(cal["spec"][:200, :200]))
        del cal

    # ---------------- tuning ----------------
    tune_sets = [(scen, "S1_nominal", r1, 700000 + 1000 * i) for i, (scen, r1) in enumerate(S1_SCENARIOS.items())]
    tune_sets.append(("S2->S3", "S2_churn", "S3_link_degradation", 790000))
    acc = {}       # (method, r0, L, bucket, mode) -> list of SLA
    best_true = {}  # r1 -> mean SLA per mode
    for scen, r0, r1, seed in tune_sets:
        log(f"tuning {scen}")
        d = simulate_dataset(r0, r1, CT, T_CHANGE, N_TUNE, seed, **kw)
        q = extra_dataset(r0, r1, CT, T_CHANGE, N_TUNE, seed, with_queue=True, **ekw)["queue"]
        best_true[r1] = {md: float(q[:, CT:, i, 0].mean()) for i, md in enumerate(MODES)}
        base = MODES.index(OPT_MODE[r0])
        D = det[r0]
        for L in MGMT_LS:
            for m in DETS:
                a = det_alarms(D, d, m, L)
                evs = attribute(d, a, h0[r0], args.procs)
                labs = labels_per_alarm(D, d, a, evs, m, L)
                for ep in range(N_TUNE):
                    post = sorted(t for t, lb in labs[ep].items() if t >= CT and lb)
                    if not post:
                        continue
                    t_dec = post[0]
                    b = bucket(labs[ep][t_dec])
                    for i, md in enumerate(MODES):
                        mode = np.full(q.shape[1], base)
                        mode[t_dec:] = i
                        acc.setdefault((m, r0, L, b, md), []).append(
                            float(q[ep, np.arange(q.shape[1]), mode, 0][CT:].mean()))
    mapping = {}
    for (m, r0, L, b, md), v in acc.items():
        mapping.setdefault((m, r0, L), {}).setdefault(b, {})[md] = (float(np.mean(v)), len(v))
    learned = {}
    for key, bk in mapping.items():
        learned[key] = {b: min(v, key=lambda md: v[md][0]) for b, v in bk.items()}
    oracle_mode = {r1: min(v, key=v.get) for r1, v in best_true.items()}
    log(f"oracle modes {oracle_mode}")

    # ---------------- test ----------------
    out = {"metadata": {"n_tune_per_transition": N_TUNE, "tuning_seeds": "700000+1000i (S1), 790000 (S2->S3)"},
           "learned_mapping": {f"{m}|{r0}|{L}": {b: {"mode": learned[(m, r0, L)][b],
                                                       "tuning_sla": {md: v[0] for md, v in mapping[(m, r0, L)][b].items()},
                                                       "n_tuning_episodes": next(iter(mapping[(m, r0, L)][b].values()))[1]}
                                                   for b in learned[(m, r0, L)]}
                               for (m, r0, L) in learned},
           "oracle_mode_per_regime": oracle_mode, "tuning_sla_per_regime_and_mode": best_true,
           "loop": {}, "loop_tests": {}}
    arrays = {}
    for si, (scen, r1) in enumerate(SCENARIOS):
        r0 = "S2_churn" if scen == "S2->S3" else "S1_nominal"
        seed = 300000 + 1000 * si
        d = simulate_dataset(r0, r1, CT, T_CHANGE, 200, seed, **kw)
        e = extra_dataset(r0, r1, CT, T_CHANGE, 200, seed, with_queue=True, **ekw)
        q = e["queue"]
        D = det[r0]
        al = D.alarms(d, e)
        need = oracle_mode[r1]
        out["loop"][scen] = {}
        for L in MGMT_LS:
            pol = {}
            for m in DETS:
                a = al[L][m]
                evs = attribute(d, a, h0[r0], args.procs)
                labs = labels_per_alarm(D, d, a, evs, m, L)
                lm = learned.get((m, r0, L), {})
                mapper = lambda lab, lm=lm: lm.get(bucket(set(lab)), PAPER[bucket(set(lab))])
                pol[f"{m} + diagnosis (learned mapping)"] = run_policy(q, r0, need, a, labs, mapper=mapper)
                if m == "Hybrid":
                    pol["Hybrid + diagnosis (paper mapping)"] = run_policy(q, r0, need, a, labs)
            for src in ("Hybrid", "CUSUM-T3"):
                for md in ("conservative", "aggressive"):
                    pol[f"Scalar-{md} ({src} alarms)"] = run_policy(q, r0, need, al[L][src], None, scalar_mode=md)
            pol["Hybrid alarms + oracle diagnosis"] = run_policy(q, r0, need, al[L]["Hybrid"], None, oracle_mode=need)
            res = {p: {"sla_post": float(s.mean()), "sla_post_ci95": ci(s), **mm} for p, (s, mm) in pol.items()}
            res["Static"] = {"sla_post": float(q[:, CT:, MODES.index(OPT_MODE[r0]), 0].mean())}
            res["Full oracle (best mode on tuning)"] = {"sla_post": float(q[:, CT:, MODES.index(need), 0].mean())}
            out["loop"][scen][L] = res
            arrays[(scen, L)] = {p: s for p, (s, _) in pol.items()}
        log(f"  {scen}: L=1e4 hybrid learned {out['loop'][scen][10000]['Hybrid + diagnosis (learned mapping)']['sla_post']:.3f} "
            f"scalar-cons {out['loop'][scen][10000]['Scalar-conservative (Hybrid alarms)']['sla_post']:.3f}")
    for L in MGMT_LS:
        scal = [p for p in arrays[(SCENARIOS[0][0], L)] if p.startswith("Scalar-")]
        best = min(scal, key=lambda p: np.mean([arrays[(s, L)][p].mean() for s, _ in SCENARIOS]))
        pv, rows = {}, {}
        for s, _ in SCENARIOS:
            a1, a2 = arrays[(s, L)]["Hybrid + diagnosis (learned mapping)"], arrays[(s, L)][best]
            dif = a1 - a2
            pv[s] = None if np.allclose(dif, 0) else float(wilcoxon(a1, a2).pvalue)
            rows[s] = {"mean_diff": float(dif.mean()), "ci95": ci(dif)}
        adj = holm(pv)
        out["loop_tests"][L] = {"strongest_scalar": best, "mean_over_transitions": {
            p: float(np.mean([arrays[(s, L)][p].mean() for s, _ in SCENARIOS])) for p in arrays[(SCENARIOS[0][0], L)]},
            "per_transition": {s: {**rows[s], "p_raw": pv[s], "p_holm": adj[s]} for s in rows}}
    out["metadata"]["runtime_min"] = (time.time() - t0) / 60
    out = to_jsonable(out)
    json.dump(out, open(os.path.join(args.output, "results.json"), "w"), indent=1)
    write_summary(out, args.output)
    log(f"done in {(time.time()-t0)/60:.1f} min")


def write_summary(r, out_dir):
    pc = lambda x: f"{100*x:.0f} %"
    L_ = ["# Closed loop with a repair mapping learned on separate episodes\n",
          f"Oracle mode per true regime (tuning episodes): {r['oracle_mode_per_regime']}\n",
          "## Learned mapping (bucket -> mode; tuning SLA per mode)\n"]
    for k, v in r["learned_mapping"].items():
        L_.append(f"- {k}: " + "; ".join(f"{b} -> {x['mode']} (n={x['n_tuning_episodes']}, "
                                         + ", ".join(f"{md} {s:.3f}" for md, s in x["tuning_sla"].items()) + ")"
                                         for b, x in v.items()))
    for L in ("1000", "10000"):
        t = r["loop_tests"][L]
        pols = list(r["loop"][next(iter(r["loop"]))][L])
        L_.append(f"\n## ARL0 target {L} — SLA violations after the change (strongest scalar: {t['strongest_scalar']})\n")
        L_.append("| Transition | " + " | ".join(pols) + " |")
        L_.append("|---" * (len(pols) + 1) + "|")
        for s, dd in r["loop"].items():
            L_.append(f"| {s} | " + " | ".join(f"{dd[L][p]['sla_post']:.3f}" for p in pols) + " |")
        L_.append("| mean | " + " | ".join(f"{t['mean_over_transitions'][p]:.3f}" if p in t["mean_over_transitions"] else "-"
                                         for p in pols) + " |")
        L_.append("\nHybrid + diagnosis (learned mapping) minus strongest scalar:\n")
        for s, v in t["per_transition"].items():
            ph = "-" if v["p_holm"] is None else f"{v['p_holm']:.3g}"
            L_.append(f"- {s}: {v['mean_diff']:+.3f} [{v['ci95'][0]:+.3f}; {v['ci95'][1]:+.3f}], Holm p = {ph}")
        L_.append("\nIncident indicators (mean over transitions): wrong first repair, unresolved, time to the right mode\n")
        for p in pols:
            vals = [r["loop"][s][L][p] for s in r["loop"]]
            if "wrong_first_repair_share" not in vals[0]:
                continue
            L_.append(f"- {p}: {pc(np.mean([v['wrong_first_repair_share'] for v in vals]))}, "
                      f"{pc(np.mean([v['unresolved_share'] for v in vals]))}, "
                      f"{np.mean([v['mean_time_to_right_mode'] for v in vals]):.1f} steps")
    open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8").write("\n".join(L_) + "\n")


if __name__ == "__main__":
    main()
