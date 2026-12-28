"""
experiments/baselines_management.py
===========================
Published baselines, management indicators and the diagnosis rule, in the
validated-ARL0 protocol of results/calibrated_detection / results/two_channel (paper
topology, M = 32, same calibration, validation and test episodes).

  baselines   SWORD, LAD, PCA-T2/SPE on node telemetry and a GNN encoder
              (EWMA-CUSUM on its latent), next to CUSUM-T1, CUSUM-T3, the
              Tri-track OR, the MEWMA and the hybrid (lambda 0.002, beta 0.2).
              All thresholds calibrated on S1 (and S2) streams, ARL0 checked
              on independent streams with Garwood CIs, delays with bootstrap
              CIs, paired Wilcoxon tests of the hybrid against every other
              method with Holm correction per (transition, L).
  diagnosis   First post-change alarm of the hybrid, three rules:
                original  Tri-track channel -> attribution v1, MEWMA only ->
                          MEWMA group diagnosis (results/two_channel)
                attr_v2   calibrated attribution v2 for every alarm
                confirmed attribution v2; "undetermined" when none of its
                          calibrated tests fires within the 10-step window
                confirmed_mewma_fallback  as confirmed, but an undetermined
                          alarm fired by the MEWMA channel takes the MEWMA
                          group diagnosis (used for the Hybrid and the MEWMA
                          in the management indicators)
  management  For every method at L = 1000 and 10000, one step = 1 minute:
              detection delay (MTTD), false alarms and incidents per day on
              S1 and S2 (alarms within 30 steps merged into one incident),
              share of first alarms whose diagnosis selects the right repair
              mode, operator time spent on false incidents (30 min each,
              fixed before the run), and SLA violations of the Fog task queue
              when the repair mode follows the diagnosis (attribution v2 for
              every method; "undetermined" keeps the current mode), against
              a static policy and an oracle.

Usage
  python -m experiments.baselines_management --cache cache --extra-cache cache_extra \
      --output results/baselines_management
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy.stats import wilcoxon

from tritrack.published_baselines import (
    MODES, PCATelemetry, extra_dataset, lad_score, score_runner, sword_runner, sword_score,
    train_gnn_paper,
)
from tritrack.baselines import (
    SCENARIO_TRUE_MULTILABEL, SCENARIO_TRUE_STRUCTURAL, SCHEDULER_COST_TABLE,
    CausalFaultAttributor, fit_attribution_h0_params,
)
from tritrack.mewma import batch_mewma, diagnose, fit_mewma
from tritrack.calibration import (
    arl0_from_alarms, batch_cusum, calibrate_thresholds, delay_metrics, kappa_and_dev_stats,
    simulate_dataset,
)
from experiments.ablation_topologies import Fusions
from experiments.calibrated_detection import CT, S1_SCENARIOS, T_CHANGE, log, to_jsonable

LS = [200, 1000, 10000]
MGMT_LS = [1000, 10000]
SCENARIOS = list(S1_SCENARIOS.items()) + [("S2->S3", "S3_link_degradation")]
STEP_MIN = 1.0          # one monitoring step = 1 minute
INCIDENT_MERGE = 30     # alarms closer than 30 steps form one incident
FA_COST_MIN = 30.0      # operator minutes per false incident
BASELINES = ["SWORD", "LAD", "PCA-T2/SPE (telemetry)", "GNN encoder"]
OWN = ["CUSUM-T1", "CUSUM-T3", "Tri-track OR", "MEWMA", "Hybrid"]
OPT_MODE = {r: min(c, key=c.get) for r, c in SCHEDULER_COST_TABLE.items()}


# ---------------------------------------------------------------------------
class Detectors:
    def __init__(self, cal, ecal, Ls):
        self.f = Fusions(cal, ["T1", "T2", "T3"], Ls)
        # same model with the per-group diagnostic quantiles (the default
        # three-track slices are those passed by Fusions)
        full = fit_mewma(self.f.stack(cal), self.f.mw["lam"])
        assert np.allclose(full["Sinv"], self.f.mw["Sinv"]) and np.allclose(full["scale"], self.f.mw["scale"])
        self.f.mw = full
        self.Ls = Ls
        tg = {L: 1.0 / L for L in Ls}
        self.pca = PCATelemetry(ecal["tel"])
        self.th = {}
        for name, sc in (("SWORD", sword_score(ecal["sword"])), ("LAD", lad_score(ecal["lad"])),
                         ("PCA-T2/SPE (telemetry)", self.pca.score(ecal["tel"]))):
            run = sword_runner(sc) if name == "SWORD" else score_runner(sc)
            scale = float(np.median(sc[np.isfinite(sc)]))
            res = calibrate_thresholds(sc, scale, list(tg.values()), runner=run)
            self.th[name] = {L: res[float(r)][0] for L, r in tg.items()}
        self.gk = kappa_and_dev_stats(ecal["gnn"])[0]
        res = calibrate_thresholds(ecal["gnn"], self.gk, list(tg.values()))
        self.th["GNN encoder"] = {L: res[float(r)][0] for L, r in tg.items()}

    def alarms(self, d, e):
        own = self.f.alarms(d, singles=("T1", "T3"))
        out = {L: {"CUSUM-T1": own[L]["CUSUM-T1"], "CUSUM-T3": own[L]["CUSUM-T3"],
                   "Tri-track OR": own[L]["OR"], "MEWMA": own[L]["MEWMA"],
                   "Hybrid": own[L]["Hybrid"]} for L in self.Ls}
        scores = {"SWORD": sword_score(e["sword"]), "LAD": lad_score(e["lad"]),
                  "PCA-T2/SPE (telemetry)": self.pca.score(e["tel"])}
        for name, sc in scores.items():
            run = sword_runner(sc) if name == "SWORD" else score_runner(sc)
            a = run(None, [self.th[name][L] for L in self.Ls])
            for i, L in enumerate(self.Ls):
                out[L][name] = a[i]
        a = batch_cusum(e["gnn"], self.gk, [self.th["GNN encoder"][L] for L in self.Ls])
        for i, L in enumerate(self.Ls):
            out[L]["GNN encoder"] = a[i]
        return out

    def hybrid_channels(self, d, L):
        """(any Tri-track channel fired (N,T), MEWMA channel alarms, z) for the hybrid."""
        f = self.f
        per = []
        for tr in f.tracks:
            from experiments.ablation_topologies import TRACKS
            per.append(batch_cusum(TRACKS[tr](d), f.kappa[tr], [f.th[(tr, "hyb", L)]])[0])
        am, zs = batch_mewma(f.stack(d), f.mw, [f.mth[("hyb", L)]], keep_z=True)
        return np.logical_or.reduce(per), am[0], zs


# ---------------------------------------------------------------------------
def strict_v2(att, ev):
    """Labels of attribution v2 from its calibrated tests only (no fallback)."""
    p = att.h0_params
    post = ev["_post_dens"]
    ref = ev["_ref_dens"]
    node_span = ev["_n_max"] - ev["_n_min"]
    drop, end_drop, rise = ref - np.mean(post), ref - post[-1], np.mean(post) - ref
    spec_dev = float(np.linalg.norm(np.mean(ev["_post_spec"], axis=0) - ev["_ref_spec"]))
    tel_dev = float(np.linalg.norm(np.mean(ev["_post_telem"], axis=0) - ev["_ref_telem"]))
    lab = []
    has_node = node_span > p["tau_node"]
    if has_node:
        lab.append("node_disruption")
    if not has_node:
        has_link = drop > p["tau_dens_drop"]
    else:
        has_link = (drop > p["tau_dens_drop"] and end_drop > max(2.5 * p["tau_dens_drop"], 0.30 * ref)
                    and (len(post) < 3 or post[-1] < post[0] - 0.005))
    if has_link:
        lab.append("link_degradation")
    has_reconf = rise > p["tau_dens_rise"] or (spec_dev > p["tau_spec"] and not has_link and not has_node)
    if has_reconf:
        lab.append("topology_reconfig")
    if not (has_node or has_link or has_reconf) and tel_dev > p["tau_telem"]:
        lab.append("telemetry_drift")
    return sorted(lab)


def mode_of(labels):
    if labels is None:
        return None
    if "node_disruption" in labels or "topology_reconfig" in labels:
        return "aggressive"
    return "conservative"


def _attr_episode(job):
    """Attribution of every alarm of one episode.

    Returns a list of (t, v1, v2, strict_v2, v2_history) per alarm."""
    s, sp, alarm_t, h0 = job
    att = CausalFaultAttributor(confirm_window=10, h0_params=h0)
    at = set(int(t) for t in alarm_t)
    for t in range(s.shape[0]):
        att.step(s[t], sp[t], t, alarm_fired=(t in at))
    att.finalize()
    return [(ev["t"], ev["attribution"], list(ev["multilabel_v2"]), strict_v2(att, ev),
             [(int(tu), list(l)) for tu, l in ev["multilabel_history"]]) for ev in att.events]


def attribute(d, alarms, h0, procs):
    jobs = [(d["stats"][e], d["spec"][e], np.flatnonzero(alarms[e]), h0) for e in range(alarms.shape[0])]
    with Pool(procs) as pool:
        return pool.map(_attr_episode, jobs, chunksize=8)


def censored(a, ct=CT):
    N, T = a.shape
    out = np.full(N, float(T - ct))
    for e in range(N):
        idx = np.flatnonzero(a[e, ct:])
        if len(idx):
            out[e] = idx[0]
    return out


def holm(pvals):
    keys = [k for k, v in pvals.items() if v is not None]
    order = sorted(keys, key=lambda k: pvals[k])
    m, adj, run = len(order), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        adj[k] = run
    return {k: adj.get(k) for k in pvals}


def incidents(a, merge=INCIDENT_MERGE, warmup=20):
    n = 0
    for e in range(a.shape[0]):
        idx = np.flatnonzero(a[e, warmup:])
        if len(idx):
            n += 1 + int(np.sum(np.diff(idx) > merge))
    return n


def per_day(count, steps):
    return float(count) / steps * (1440.0 / STEP_MIN)


def sla_policy(queue, r0, events_by_ep, ct=CT, fallback=None, latch=True):
    """Mean SLA-violation share (pre, post) when the repair mode follows the
    v2 diagnoses. latch=True: the first determined diagnosis sets the mode
    for the rest of the episode (one incident, one repair); latch=False:
    every alarm's diagnosis (and its updates) re-sets the mode."""
    N, T = queue.shape[:2]
    m0 = MODES.index(OPT_MODE[r0])
    pre, post = [], []
    for e in range(N):
        mode = np.full(T, m0)
        upd = []
        for (te, _v1, _v2, strict, hist) in events_by_ep[e]:
            if not strict and fallback and (e, te) in fallback:
                upd.append((te, mode_of(fallback[(e, te)])))
                continue
            for tu, lab in hist:
                upd.append((tu, mode_of(lab) if strict else None))
        upd = [(tu, md) for tu, md in sorted(upd) if md is not None]
        if latch and upd:
            upd = upd[:1]
        for tu, md in upd:
            mode[tu:] = MODES.index(md)
        v = queue[e, np.arange(T), mode, 0]
        pre.append(v[20:ct].mean())
        post.append(v[ct:].mean())
    return np.array(pre), np.array(post)


def ci(x, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(1)
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--extra-cache", default="cache_extra")
    ap.add_argument("--output", default="results/baselines_management")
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
    gnn = train_gnn_paper(os.path.join(args.extra_cache, "gnn_paper_seed0.pt"))
    ekw = dict(gnn_path=gnn, procs=args.procs, cache_dir=args.extra_cache)
    out = {"metadata": {"L": LS, "mgmt_L": MGMT_LS, "step_minutes": STEP_MIN,
                        "incident_merge_steps": INCIDENT_MERGE, "false_incident_cost_min": FA_COST_MIN,
                        "sizes": [n_cal, T_cal, n_s2, T_s2, n_ch],
                        "hybrid": "lambda 0.002, beta 0.2 (results/two_channel_wide_grid)"}}

    det, h0, val_alarms = {}, {}, {}
    for reg, (n, T, sc, sv) in {"S1_nominal": (n_cal, T_cal, 200000, 220000),
                                "S2_churn": (n_s2, T_s2, 240000, 260000)}.items():
        log(f"{reg}: calibration")
        cal = simulate_dataset(reg, reg, 0, T, n, sc, **kw)
        ecal = extra_dataset(reg, reg, 0, T, n, sc, **ekw)
        det[reg] = Detectors(cal, ecal, LS)
        h0[reg] = fit_attribution_h0_params(list(cal["stats"][:200, :200]), list(cal["spec"][:200, :200]))
        del cal, ecal
        log(f"{reg}: validation")
        val = simulate_dataset(reg, reg, 0, T, n, sv, **kw)
        evl = extra_dataset(reg, reg, 0, T, n, sv, **ekw)
        al = det[reg].alarms(val, evl)
        key = "validation_S1" if reg == "S1_nominal" else "validation_S2"
        out[key] = {L: {m: arl0_from_alarms(a) for m, a in al[L].items()} for L in LS}
        val_alarms[reg] = {L: {m: (int(a[:, 20:].sum()), incidents(a), a.shape[0] * (a.shape[1] - 20))
                               for m, a in al[L].items()} for L in MGMT_LS}
        for m in OWN + BASELINES:
            v = out[key][10000][m]
            log(f"   {m:24s} ARL0@1e4 {v['arl0']:.0f} {v['arl0_ci_garwood']}")
        del val, evl, al

    out["delays"], out["tests"], out["diagnosis"], out["management"] = {}, {}, {}, {}
    for si, (scen, r1) in enumerate(SCENARIOS):
        r0 = "S2_churn" if scen == "S2->S3" else "S1_nominal"
        seed = 300000 + 1000 * si
        d = simulate_dataset(r0, r1, CT, T_CHANGE, n_ch, seed, **kw)
        e = extra_dataset(r0, r1, CT, T_CHANGE, n_ch, seed, with_queue=True, **ekw)
        D = det[r0]
        al = D.alarms(d, e)
        out["delays"][scen] = {L: {m: delay_metrics(a, CT) for m, a in al[L].items()} for L in LS}
        out["tests"][scen] = {}
        for L in LS:
            ref = censored(al[L]["Hybrid"])
            pv = {}
            for m, a in al[L].items():
                if m == "Hybrid":
                    continue
                other = censored(a)
                diff = other - ref
                pv[m] = None if np.all(diff == 0) else float(wilcoxon(ref, other).pvalue)
            adj = holm(pv)
            out["tests"][scen][L] = {m: {"p_raw": pv[m], "p_holm": adj[m],
                                         "mean_diff_vs_hybrid": float((censored(al[L][m]) - ref).mean())}
                                     for m in pv}

        truth, truth1 = set(SCENARIO_TRUE_MULTILABEL[scen]), SCENARIO_TRUE_STRUCTURAL[scen]
        need = OPT_MODE[r1]
        out["diagnosis"][scen], out["management"][scen] = {}, {}
        for L in MGMT_LS:
            # ---- diagnosis rules for the hybrid's first post-change alarm ----
            anytr, am, zs = D.hybrid_channels(d, L)
            hyb = al[L]["Hybrid"]
            att = attribute(d, hyb, h0[r0], args.procs)
            rules = {k: {"n": 0, "class_ok": 0, "exact_ok": 0, "action_ok": 0, "undetermined": 0}
                     for k in ("original", "attr_v2", "confirmed", "confirmed_mewma_fallback")}
            src = {"tritrack": 0, "mewma_only": 0}
            for ep in range(hyb.shape[0]):
                post = np.flatnonzero(hyb[ep, CT:])
                if not len(post):
                    continue
                t = CT + int(post[0])
                ev = next((x for x in att[ep] if x[0] == t), None)
                if ev is None:
                    continue
                _, v1, v2, strict, _ = ev
                tr_fired = bool(anytr[ep, t])
                fb = strict if strict else ([diagnose(zs[(ep, t)], D.f.mw)["fault_class"]]
                                            if bool(am[ep, t]) and (ep, t) in zs else [])
                src["tritrack" if tr_fired else "mewma_only"] += 1
                if tr_fired or (ep, t) not in zs:
                    orig_cls, orig_set = v1, set(v2)
                else:
                    orig_cls = diagnose(zs[(ep, t)], D.f.mw)["fault_class"]
                    orig_set = {orig_cls}
                for k, (cls_ok, ex_ok, md, und) in {
                    "original": (orig_cls in truth, orig_set == truth,
                                 mode_of(list(orig_set)), False),
                    "attr_v2": (bool(set(v2) & truth), set(v2) == truth, mode_of(v2), False),
                    "confirmed": (bool(set(strict) & truth), set(strict) == truth,
                                  mode_of(strict) if strict else None, not strict),
                    "confirmed_mewma_fallback": (
                        bool(set(fb) & truth), set(fb) == truth, mode_of(fb) if fb else None, not fb),
                }.items():
                    r = rules[k]
                    r["n"] += 1
                    r["undetermined"] += int(und)
                    if not und:
                        r["class_ok"] += int(cls_ok)
                        r["exact_ok"] += int(ex_ok)
                        r["action_ok"] += int(md == need)
            for k, r in rules.items():
                n, det_n = r["n"], r["n"] - r["undetermined"]
                r.update({"class_acc": r["class_ok"] / n if n else None,
                          "action_acc": r["action_ok"] / n if n else None,
                          "undetermined_share": r["undetermined"] / n if n else None,
                          "action_precision_when_determined": r["action_ok"] / det_n if det_n else None})
            out["diagnosis"][scen][L] = {"source_of_first_alarm": src, "rules": rules,
                                         "truth": sorted(truth), "right_mode": need}

            # ---- management indicators for every method ----
            q_arr = e["queue"]
            static = q_arr[:, :, MODES.index(OPT_MODE[r0]), 0]
            oracle = np.concatenate([static[:, :CT], q_arr[:, CT:, MODES.index(need), 0]], axis=1)
            mg = {"_static": {"sla_post": float(static[:, CT:].mean()), "sla_pre": float(static[:, 20:CT].mean())},
                  "_oracle": {"sla_post": float(oracle[:, CT:].mean())}}
            fbs = {"Hybrid": {k: [diagnose(z, D.f.mw)["fault_class"]] for k, z in zs.items()}}
            _, zm = batch_mewma(D.f.stack(d), D.f.mw, [D.f.mth[("mewma", L)]], keep_z=True)
            fbs["MEWMA"] = {k: [diagnose(z, D.f.mw)["fault_class"]] for k, z in zm.items()}
            for m, a in al[L].items():
                evs = att if m == "Hybrid" else attribute(d, a, h0[r0], args.procs)
                fb_m = fbs.get(m)
                pre, post_ = sla_policy(q_arr, r0, evs, fallback=fb_m)
                _, post_re = sla_policy(q_arr, r0, evs, fallback=fb_m, latch=False)
                n_det, n_act, n_und = 0, 0, 0
                for ep in range(a.shape[0]):
                    p_ = np.flatnonzero(a[ep, CT:])
                    if not len(p_):
                        continue
                    t = CT + int(p_[0])
                    ev = next((x for x in evs[ep] if x[0] == t), None)
                    if ev is None:
                        continue
                    n_det += 1
                    lab = ev[3] if ev[3] else (fb_m or {}).get((ep, t))
                    if lab:
                        n_act += int(mode_of(lab) == need)
                    else:
                        n_und += 1
                c, inc, steps = val_alarms[r0][L][m]
                dm = out["delays"][scen][L][m]
                mg[m] = {
                    "mttd_min": dm["mean_delay_censored"] * STEP_MIN,
                    "mttd_ci95_min": [x * STEP_MIN for x in dm["mean_delay_censored_ci95"]],
                    "miss_rate": dm["miss_rate"],
                    "false_alarms_per_day": per_day(c, steps),
                    "false_incidents_per_day": per_day(inc, steps),
                    "operator_min_per_day_false_incidents": per_day(inc, steps) * FA_COST_MIN,
                    "right_repair_share_of_first_alarms": n_act / n_det if n_det else None,
                    "undetermined_share": n_und / n_det if n_det else None,
                    "sla_violation_post": float(post_.mean()), "sla_violation_post_ci95": ci(post_),
                    "sla_violation_pre": float(pre.mean()),
                    "sla_violation_post_redecide_each_alarm": float(post_re.mean()),
                }
            out["management"][scen][L] = mg
        log(f"  {scen}: L=1e4 hybrid {out['delays'][scen][10000]['Hybrid']['mean_delay_censored']:.1f} "
            f"| SWORD {out['delays'][scen][10000]['SWORD']['mean_delay_censored']:.1f} "
            f"| LAD {out['delays'][scen][10000]['LAD']['mean_delay_censored']:.1f} "
            f"| PCA {out['delays'][scen][10000]['PCA-T2/SPE (telemetry)']['mean_delay_censored']:.1f} "
            f"| GNN {out['delays'][scen][10000]['GNN encoder']['mean_delay_censored']:.1f}")
        json.dump(to_jsonable(out), open(os.path.join(args.output, "results.json"), "w"),
                  indent=1)
        del d, e, al

    out["metadata"]["runtime_min"] = (time.time() - t0) / 60
    out = to_jsonable(out)
    json.dump(out, open(os.path.join(args.output, "results.json"), "w"), indent=1)
    write_summary(out, args.output)
    log(f"done in {(time.time()-t0)/60:.1f} min")


def _f(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def write_summary(r, out_dir):
    meths = OWN + BASELINES
    L = []
    L.append("# Baselines, diagnosis and management indicators (validated-ARL0 protocol)\n")
    L.append("Paper topology, M = 32; one step = 1 minute. Hybrid: lambda 0.002, beta 0.2.\n")
    for key, title in (("validation_S1", "S1"), ("validation_S2", "S2 (churn)")):
        L.append(f"\n## Realised ARL0 on independent {title} streams (Garwood 95 % CI)\n")
        L.append("| Method | " + " | ".join(f"target {x}" for x in LS) + " |")
        L.append("|---" * (len(LS) + 1) + "|")
        for m in meths:
            cells = []
            for x in LS:
                v = r[key][str(x)][m]
                lo, hi = v["arl0_ci_garwood"]
                cells.append(f"{v['arl0']:.0f} [{_f(lo, 0)}; {_f(hi, 0)}]" if v["arl0"] else "-")
            L.append(f"| {m} | " + " | ".join(cells) + " |")
    for x in ("1000", "10000"):
        L.append(f"\n## Mean censored delay (miss %) at ARL0 target {x}; * = Holm-adjusted p < 0.05 vs Hybrid\n")
        L.append("| Transition | " + " | ".join(meths) + " |")
        L.append("|---" * (len(meths) + 1) + "|")
        for scen in r["delays"]:
            cells = []
            for m in meths:
                v = r["delays"][scen][x][m]
                t = r["tests"][scen][x].get(m)
                star = "*" if t and t["p_holm"] is not None and t["p_holm"] < 0.05 else ""
                cells.append(f"{v['mean_delay_censored']:.1f} ({100*v['miss_rate']:.0f}){star}")
            L.append(f"| {scen} | " + " | ".join(cells) + " |")
    L.append("\n## Diagnosis of the hybrid's first post-change alarm\n")
    L.append("action = diagnosis selects the right repair mode; undetermined = no calibrated test fired.\n")
    L.append("| Transition | L | first alarm from MEWMA only | original: class / action | attr v2: class / action | confirmed: action / undetermined / action when determined | confirmed + MEWMA fallback: class / action / undetermined |")
    L.append("|---|---|---|---|---|---|---|")
    for scen, dd in r["diagnosis"].items():
        for x, v in dd.items():
            s = v["source_of_first_alarm"]
            n = s["tritrack"] + s["mewma_only"]
            o, a, c = v["rules"]["original"], v["rules"]["attr_v2"], v["rules"]["confirmed"]
            f2 = v["rules"]["confirmed_mewma_fallback"]
            pc = lambda y: "-" if y is None else f"{100*y:.0f} %"
            L.append(f"| {scen} | {x} | {pc(s['mewma_only']/n if n else None)} | {pc(o['class_acc'])} / {pc(o['action_acc'])} "
                     f"| {pc(a['class_acc'])} / {pc(a['action_acc'])} | {pc(c['action_acc'])} / {pc(c['undetermined_share'])} "
                     f"/ {pc(c['action_precision_when_determined'])} | {pc(f2['class_acc'])} / {pc(f2['action_acc'])} / {pc(f2['undetermined_share'])} |")
    for x in ("1000", "10000"):
        L.append(f"\n## Management indicators at ARL0 target {x}\n")
        L.append("False alarms and incidents per day are measured on the S1 streams (S2 streams for S2->S3).\n")
        for scen, mm in r["management"].items():
            v0 = mm[x]
            L.append(f"\n### {scen} (SLA violations: static {v0['_static']['sla_post']:.3f}, oracle {v0['_oracle']['sla_post']:.3f})\n")
            L.append("| Method | MTTD (min) | miss % | false alarms/day | false incidents/day | operator min/day | right repair % | undetermined % | SLA viol. after change | same, re-decide at each alarm | SLA viol. before change |")
            L.append("|---|---|---|---|---|---|---|---|---|---|---|")
            for m in meths:
                g = v0[m]
                pc = lambda y: "-" if y is None else f"{100*y:.0f}"
                L.append(f"| {m} | {g['mttd_min']:.1f} | {100*g['miss_rate']:.0f} | {g['false_alarms_per_day']:.2f} "
                         f"| {g['false_incidents_per_day']:.2f} | {g['operator_min_per_day_false_incidents']:.1f} "
                         f"| {pc(g['right_repair_share_of_first_alarms'])} | {pc(g['undetermined_share'])} "
                         f"| {g['sla_violation_post']:.3f} | {g['sla_violation_post_redecide_each_alarm']:.3f} | {g['sla_violation_pre']:.3f} |")
    open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
