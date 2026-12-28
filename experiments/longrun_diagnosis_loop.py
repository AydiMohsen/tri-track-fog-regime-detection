"""
experiments/longrun_diagnosis_loop.py
==========================
Long-trajectory false alarms, uniform diagnosis scoring, closed loop and confirmation.
Paper topology, M = 32, same calibration and test episodes as
results/baselines_management/ (hybrid lambda 0.002, beta 0.2).

  arl          (R2-1, AE 1) Which false-alarm quantity is estimated.
               On 100 (S1) and 60 (S2) independent trajectories of 30 000
               steps, with the thresholds calibrated as in the paper:
                 * zero-state first passage: time from the end of warm-up
                   to the first false alarm (exponential MLE with
                   censoring, Kaplan-Meier median, share without alarm);
                 * long-run alarm intensity: active steps / alarms (the
                   estimator used in the paper), Garwood CI and a
                   trajectory-bootstrap CI that does not assume Poisson
                   counts;
                 * mean gap between consecutive alarms;
                 * probability of at least one false alarm within one day
                   (1 440 steps at one step per minute), from the zero
                   state and in steady state.
  diagnosis    (R2-6/7, AE 2) One scoring rule for every method and
               channel: predicted label set of the first post-change alarm
               (calibrated attribution v2; "undetermined" when no
               calibrated test fires; hybrid and MEWMA alone also with the
               MEWMA fallback and with the rule of the paper), exact-set
               accuracy, partial hit, per-class recall and precision,
               macro-F1, Hamming loss, conditional on detection and over
               all episodes (missed = empty prediction), confusion counts,
               diagnosis latency.
  loop         (R1-1/2/6, AE 3) Closed management loop on the Fog task
               queue for the change episodes. Policies: diagnosis-driven
               (hybrid, OR, MEWMA), scalar policies (any alarm -> one fixed
               mode, driven by the hybrid or by CUSUM-T3), hybrid alarms
               with oracle diagnosis, static, full oracle. Incidents:
               alarms merged within 30 steps; a pre-change incident is
               found false after 30 steps of investigation and the mode
               reverts; the first post-change incident keeps its repair.
               Unnecessary and wrong interventions, unresolved incidents,
               time to the right repair mode, SLA violations, paired
               bootstrap CIs and Wilcoxon/Holm against the strongest
               scalar policy (chosen on these data, which favours it).
  confirmation (R1-4) Number of distinct channels firing within 10 steps
               of a fused alarm, for false alarms (validation streams and
               pre-change) and true alarms (first post-change alarm).
  trace        (R2-3) Step-by-step internal state of the hybrid on one
               S1->S3 episode from a scalar re-implementation, checked
               alarm-for-alarm against the batched code
               (docs/state_machine.md).

Usage
  python -m experiments.longrun_diagnosis_loop --cache cache --extra-cache cache_extra --output results/longrun_diagnosis_loop
"""

import argparse
import json
import os
import time

import numpy as np
from scipy.stats import chi2, wilcoxon

from tritrack.published_baselines import MODES, extra_dataset, train_gnn_paper
from tritrack.baselines import SCENARIO_TRUE_MULTILABEL, fit_attribution_h0_params
from tritrack.mewma import batch_mewma, diagnose
from tritrack.calibration import arl0_from_alarms, batch_cusum, fuse_or, simulate_dataset
from experiments.ablation_topologies import TRACKS
from experiments.baselines_management import (
    LS, OPT_MODE, SCENARIOS, Detectors, attribute, ci, holm, mode_of,
)
from experiments.calibrated_detection import CT, T_CHANGE, log, to_jsonable

CLASSES = ["node_disruption", "link_degradation", "topology_reconfig", "telemetry_drift"]
DAY = 1440
INC_MERGE, INVESTIGATE = 30, 30
MGMT_LS = [1000, 10000]
ALL_METHODS = ["CUSUM-T1", "CUSUM-T3", "Tri-track OR", "MEWMA", "Hybrid", "SWORD", "LAD",
               "PCA-T2/SPE (telemetry)", "GNN encoder"]


# ---------------------------------------------------------------- channels
def channels(D, d, kind, L):
    """Per-channel alarm arrays of the OR ('or') or hybrid ('hyb') detector."""
    f = D.f
    out = [batch_cusum(TRACKS[tr](d), f.kappa[tr], [f.th[(tr, kind, L)]])[0] for tr in f.tracks]
    if kind == "hyb":
        am, zs = batch_mewma(f.stack(d), f.mw, [f.mth[("hyb", L)]], keep_z=True)
        out.append(am[0])
        return out, zs
    return out, {}


# --------------------------------------------------------------------- ARL
def first_passage(a, warmup=20):
    N, T = a.shape
    tau = np.full(N, np.nan)
    for e in range(N):
        idx = np.flatnonzero(a[e, warmup:])
        if len(idx):
            tau[e] = idx[0]
    return tau, T - warmup


def km_median(tau, horizon):
    t = np.where(np.isnan(tau), horizon, tau)
    ev = ~np.isnan(tau)
    order = np.argsort(t)
    t, ev = t[order], ev[order]
    S, n = 1.0, len(t)
    for i in range(len(t)):
        if ev[i]:
            S *= 1.0 - 1.0 / (n - i)
            if S <= 0.5:
                return float(t[i])
    return None


def arl_metrics(a, warmup=20, n_boot=2000, seed=0):
    N, T = a.shape
    tau, H = first_passage(a, warmup)
    ev = ~np.isnan(tau)
    exposure = float(np.where(ev, tau + 1, H).sum())
    k = int(ev.sum())
    fp = {"n_trajectories": int(N), "horizon": int(H), "events": k,
          "share_without_alarm": float(1 - ev.mean()),
          "mean_exponential_mle": exposure / k if k else None,
          "mean_ci95": ([exposure / (0.5 * chi2.ppf(0.975, 2 * k + 2)),
                         exposure / (0.5 * chi2.ppf(0.025, 2 * k))] if k else
                        [exposure / (0.5 * chi2.ppf(0.95, 2)), None]),
          "km_median": km_median(tau, H),
          "p_alarm_first_day": float(np.mean(ev & (np.nan_to_num(tau, nan=1e18) < DAY)))}
    lr = arl0_from_alarms(a, warmup)
    counts = a[:, warmup:].sum(1)
    rng = np.random.default_rng(seed)
    bi = rng.integers(0, N, size=(n_boot, N))
    rate = counts[bi].sum(1) / (N * H)
    lr["arl0_ci_trajectory_bootstrap"] = [float(1 / np.quantile(rate, 0.975)),
                                          float(1 / np.quantile(rate, 0.025)) if np.quantile(rate, 0.025) > 0 else None]
    gaps = []
    for e in range(N):
        idx = np.flatnonzero(a[e, warmup:])
        if len(idx) > 1:
            gaps.extend(np.diff(idx).tolist())
    lr["mean_gap_between_alarms"] = float(np.mean(gaps)) if gaps else None
    lr["n_gaps"] = len(gaps)
    win = []
    for e in range(N):
        for s in range(2000, T - DAY + 1, DAY):
            win.append(a[e, s:s + DAY].any())
    lr["p_alarm_per_day_steady_state"] = float(np.mean(win)) if win else None
    return {"first_passage": fp, "long_run": lr}


# --------------------------------------------------------------- diagnosis
def first_post(a, ct=CT):
    out = []
    for e in range(a.shape[0]):
        idx = np.flatnonzero(a[e, ct:])
        out.append(ct + int(idx[0]) if len(idx) else None)
    return out


def predictions(a, evs, rule, zs=None, mw=None, anytr=None, mewma_ch=None):
    """Per-episode (detected, label set or None for undetermined, alarm t, latency)."""
    res = []
    for ep, t in enumerate(first_post(a)):
        if t is None:
            res.append((False, set(), None, None))
            continue
        ev = next((x for x in evs[ep] if x[0] == t), None)
        if ev is None:
            res.append((True, None, t, None))
            continue
        _, v1, v2, strict, hist = ev
        lat = int(hist[-1][0] - t) if hist else 0
        lab = set(strict) if strict else None
        if rule in ("fallback", "paper") and zs is not None:
            mfire = mewma_ch is not None and bool(mewma_ch[ep, t]) and (ep, t) in zs
            if rule == "paper" and anytr is not None and not bool(anytr[ep, t]) and mfire:
                lab, lat = {diagnose(zs[(ep, t)], mw)["fault_class"]}, 0
            elif rule == "paper" and anytr is not None and bool(anytr[ep, t]):
                lab = set(v2)
            elif rule == "fallback" and lab is None and mfire:
                lab, lat = {diagnose(zs[(ep, t)], mw)["fault_class"]}, 0
        res.append((True, lab, t, lat))
    return res


def diag_metrics(rows):
    """rows: list of (truth set, detected, pred set or None)."""
    n = len(rows)
    det = [r for r in rows if r[1]]
    nd = len(det)
    exact = sum(1 for tr, d, p in det if p is not None and p == tr)
    partial = sum(1 for tr, d, p in det if p is not None and p & tr)
    und = sum(1 for tr, d, p in det if p is None)

    def prf(sub):
        out = {}
        for c in CLASSES:
            tp = sum(1 for tr, d, p in sub if p and c in p and c in tr)
            fp = sum(1 for tr, d, p in sub if p and c in p and c not in tr)
            fn = sum(1 for tr, d, p in sub if c in tr and not (p and c in p))
            pr = tp / (tp + fp) if tp + fp else None
            rc = tp / (tp + fn) if tp + fn else None
            f1 = 2 * pr * rc / (pr + rc) if pr and rc else (0.0 if (tp + fn) else None)
            out[c] = {"precision": pr, "recall": rc, "f1": f1, "support": tp + fn}
        f1s = [v["f1"] for v in out.values() if v["f1"] is not None]
        ham = np.mean([len((p or set()) ^ tr) / len(CLASSES) for tr, d, p in sub]) if sub else None
        return out, (float(np.mean(f1s)) if f1s else None), (float(ham) if ham is not None else None)

    pc_det, f1_det, ham_det = prf(det)
    pc_all, f1_all, ham_all = prf(rows)
    return {"n": n, "detected": nd, "detection_rate": nd / n if n else None,
            "exact_given_detection": exact / nd if nd else None,
            "exact_and_detected": exact / n if n else None,
            "partial_given_detection": partial / nd if nd else None,
            "undetermined_given_detection": und / nd if nd else None,
            "macro_f1_given_detection": f1_det, "macro_f1_all_episodes": f1_all,
            "hamming_given_detection": ham_det, "hamming_all_episodes": ham_all,
            "per_class_given_detection": pc_det, "per_class_all_episodes": pc_all}


# -------------------------------------------------------------------- loop
def schedule(alarm_t, labels, r0, need, T, ct=CT, oracle_mode=None, scalar_mode=None, mapper=None):
    """Mode index per step for one episode.

    alarm_t: sorted alarm steps; labels: dict t -> label set / None.
    Pre-change incidents revert after INVESTIGATE steps; the first
    post-change incident's first determined decision is kept."""
    base = MODES.index(OPT_MODE[r0])
    mode = np.full(T, base)
    stats = {"unnecessary": 0, "first_post_mode": None, "t_right": None}
    incidents, cur = [], []
    for t in alarm_t:
        if cur and t - cur[-1] > INC_MERGE:
            incidents.append(cur)
            cur = []
        cur.append(t)
    if cur:
        incidents.append(cur)

    def decide(t):
        if scalar_mode is not None:
            return scalar_mode
        if oracle_mode is not None:
            return oracle_mode if t >= ct else None
        lab = labels.get(t)
        return (mapper or mode_of)(sorted(lab)) if lab else None

    post_done = False
    for inc in incidents:
        md, t_dec = None, None
        for t in inc:
            md = decide(t)
            if md is not None:
                t_dec = t
                break
        if md is None:
            continue
        if t_dec < ct:
            end = min(inc[-1] + INVESTIGATE, T)
            if MODES.index(md) != base:
                stats["unnecessary"] += 1
            mode[t_dec:end] = MODES.index(md)
            mode[end:] = base
        elif not post_done:
            mode[t_dec:] = MODES.index(md)
            stats["first_post_mode"] = md
            post_done = True
    post = np.flatnonzero(mode[ct:] == MODES.index(need))
    stats["t_right"] = int(post[0]) if len(post) else None
    return mode, stats


def run_policy(queue, r0, need, alarms, labels_by_ep, **kw):
    N, T = queue.shape[:2]
    sla, unn, wrong, unres, tr = [], 0, 0, 0, []
    for e in range(N):
        at = list(np.flatnonzero(alarms[e])) if alarms is not None else []
        md, st = schedule(at, labels_by_ep[e] if labels_by_ep else {}, r0, need, T, **kw)
        sla.append(queue[e, np.arange(T), md, 0][CT:].mean())
        unn += st["unnecessary"]
        if st["first_post_mode"] is not None and st["first_post_mode"] != need:
            wrong += 1
        if st["t_right"] is None:
            unres += 1
        tr.append(T - CT if st["t_right"] is None else st["t_right"])
    return np.array(sla), {"unnecessary_interventions_per_episode": unn / N,
                           "wrong_first_repair_share": wrong / N, "unresolved_share": unres / N,
                           "mean_time_to_right_mode": float(np.mean(tr))}


# ------------------------------------------------------------------- trace
def trace_episode(D, d, ep, L, t_lo, t_hi):
    """Scalar re-implementation of the hybrid for one episode; returns rows and alarms."""
    f = D.f
    X = {tr: TRACKS[tr](d)[ep].astype(np.float32) for tr in f.tracks}
    T = X[f.tracks[0]].shape[0]
    a, b = np.float32(0.05), np.float32(0.95)
    st = {tr: {"mu": X[tr][0].copy(), "S": 0.0, "last": -10**9} for tr in f.tracks}
    xs = f.stack({k: v[ep:ep + 1] for k, v in d.items()})[0]
    mw = f.mw
    lam = np.float32(mw["lam"])
    m, Z, lastm = xs[0].copy(), np.zeros(xs.shape[1], np.float32), -10**9
    lastf = -10**9
    rows, fused = [], np.zeros(T, bool)
    for t in range(1, T):
        row = {"t": t}
        fired = []
        for tr in f.tracks:
            s = st[tr]
            x = X[tr][t]
            dist = float(np.sqrt(((x - s["mu"]) ** 2).sum()))
            s["S"] = max(0.0, s["S"] + dist - float(f.kappa[tr]))
            s["mu"] = b * s["mu"] + a * x
            al = t >= 20 and s["S"] >= f.th[(tr, "hyb", L)] and t - s["last"] > 10
            row[f"{tr}_dist"], row[f"{tr}_S"], row[f"{tr}_h"] = dist, s["S"], f.th[(tr, "hyb", L)]
            if al:
                s["S"], s["last"], s["mu"] = 0.0, t, x.copy()
                fired.append(tr)
            row[f"{tr}_alarm"] = al
        x = xs[t]
        Z = lam * ((x - m) / mw["scale"]) + (np.float32(1) - lam) * Z
        Q = float(Z @ mw["Sinv"] @ Z)
        m = b * m + a * x
        alm = t >= 20 and Q >= f.mth[("hyb", L)] and t - lastm > 10
        row["MEWMA_Q"], row["MEWMA_h"], row["MEWMA_alarm"] = Q, f.mth[("hyb", L)], alm
        if alm:
            row["MEWMA_group"] = diagnose(Z, mw)["group"]
            Z[:] = 0.0
            m, lastm = x.copy(), t
            fired.append("MEWMA")
        fz = bool(fired) and t - lastf > 10
        if fz:
            lastf = t
        fused[t] = fz
        row["fused_alarm"] = fz
        if t_lo <= t <= t_hi:
            rows.append(row)
    return rows, fused


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--extra-cache", default="cache_extra")
    ap.add_argument("--output", default="results/longrun_diagnosis_loop")
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--experiments", nargs="+", default=["arl", "diagnosis", "loop", "confirmation", "trace"])
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    t0 = time.time()
    kw = dict(topology="paper", M=32, procs=args.procs, cache_dir=args.cache)
    gnn = train_gnn_paper(os.path.join(args.extra_cache, "gnn_paper_seed0.pt"))
    ekw = dict(gnn_path=gnn, procs=args.procs, cache_dir=args.extra_cache)
    out = {"metadata": {"hybrid": "lambda 0.002, beta 0.2", "L": LS, "mgmt_L": MGMT_LS,
                        "incident_merge": INC_MERGE, "investigation_steps": INVESTIGATE, "day_steps": DAY}}
    path = os.path.join(args.output, "results.json")
    det, h0, val = {}, {}, {}
    for reg, (n, T, sc, sv) in {"S1_nominal": (500, 2000, 200000, 220000),
                                "S2_churn": (300, 2000, 240000, 260000)}.items():
        log(f"{reg}: calibration")
        cal = simulate_dataset(reg, reg, 0, T, n, sc, **kw)
        det[reg] = Detectors(cal, extra_dataset(reg, reg, 0, T, n, sc, **ekw), LS)
        h0[reg] = fit_attribution_h0_params(list(cal["stats"][:200, :200]), list(cal["spec"][:200, :200]))
        del cal
        val[reg] = simulate_dataset(reg, reg, 0, T, n, sv, **kw)

    if "arl" in args.experiments:
        out["arl"] = {}
        for reg, (n, seed) in {"S1_nominal": (100, 800000), "S2_churn": (60, 820000)}.items():
            log(f"arl: long trajectories {reg}")
            lt = simulate_dataset(reg, reg, 0, 30000, n, seed, **kw)
            al = det[reg].f.alarms(lt, singles=("T1", "T3"))
            sh = det[reg].f.alarms(val[reg], singles=("T1", "T3"))
            out["arl"][reg] = {}
            for L in MGMT_LS:
                out["arl"][reg][L] = {}
                for m, key in (("CUSUM-T1", "CUSUM-T1"), ("CUSUM-T3", "CUSUM-T3"), ("Tri-track OR", "OR"),
                               ("MEWMA", "MEWMA"), ("Hybrid", "Hybrid")):
                    r = arl_metrics(al[L][key])
                    r["short_streams_2000"] = arl_metrics(sh[L][key])
                    out["arl"][reg][L][m] = r
                v = out["arl"][reg][L]["Hybrid"]
                log(f"  {reg} L={L} hybrid: first-passage {v['first_passage']['mean_exponential_mle']} "
                    f"long-run {v['long_run']['arl0']}")
            del lt, al, sh
            json.dump(to_jsonable(out), open(path, "w"), indent=1)

    need_change = any(x in args.experiments for x in ("diagnosis", "loop", "confirmation", "trace"))
    if need_change:
        out.setdefault("diagnosis", {})
        out.setdefault("loop", {})
        out.setdefault("confirmation", {"false_alarms": {}, "true_alarms": {}})
        pooled = {}
        conf_true = {}
        for si, (scen, r1) in enumerate(SCENARIOS):
            r0 = "S2_churn" if scen == "S2->S3" else "S1_nominal"
            seed = 300000 + 1000 * si
            d = simulate_dataset(r0, r1, CT, T_CHANGE, 200, seed, **kw)
            e = extra_dataset(r0, r1, CT, T_CHANGE, 200, seed, with_queue=True, **ekw)
            D = det[r0]
            al = D.alarms(d, e)
            truth = set(SCENARIO_TRUE_MULTILABEL[scen])
            need = OPT_MODE[r1]
            out["diagnosis"][scen], out["loop"][scen] = {}, {}
            for L in MGMT_LS:
                hch, zs = channels(D, d, "hyb", L)
                och, _ = channels(D, d, "or", L)
                anytr = np.logical_or.reduce(hch[:3])
                _, zm = batch_mewma(D.f.stack(d), D.f.mw, [D.f.mth[("mewma", L)]], keep_z=True)
                mw_alone = al[L]["MEWMA"]
                evs = {m: attribute(d, al[L][m], h0[r0], args.procs) for m in ALL_METHODS}
                preds = {}
                for m in ALL_METHODS:
                    preds[m] = predictions(al[L][m], evs[m], "strict")
                preds["Hybrid (v2 + MEWMA fallback)"] = predictions(al[L]["Hybrid"], evs["Hybrid"], "fallback",
                                                                     zs, D.f.mw, anytr, hch[3])
                preds["Hybrid (rule of the paper)"] = predictions(al[L]["Hybrid"], evs["Hybrid"], "paper",
                                                                   zs, D.f.mw, anytr, hch[3])
                preds["MEWMA (v2 + MEWMA fallback)"] = predictions(mw_alone, evs["MEWMA"], "fallback",
                                                                    zm, D.f.mw, None, mw_alone)
                out["diagnosis"][scen][L] = {}
                for m, pr in preds.items():
                    rows = [(truth, dd, p) for dd, p, _, _ in pr]
                    met = diag_metrics(rows)
                    lats = [lt for dd, p, _, lt in pr if dd and lt is not None]
                    met["mean_diagnosis_latency"] = float(np.mean(lats)) if lats else None
                    conf = {}
                    for dd, p, _, _ in pr:
                        k = "missed" if not dd else ("undetermined" if p is None else "+".join(sorted(p)))
                        conf[k] = conf.get(k, 0) + 1
                    met["confusion"] = conf
                    out["diagnosis"][scen][L][m] = met
                    pooled.setdefault((L, m), []).extend(rows)

                # loop
                q = e["queue"]
                lab = lambda pr: [{t: p for dd, p, t, _ in [x]} if x[0] else {} for x in pr]
                # labels at every alarm for the diagnosis-driven policies
                def all_labels(m, rule, zz=None, anyt=None, mch=None):
                    res = []
                    for ep in range(q.shape[0]):
                        dct = {}
                        for (te, v1, v2, strict, hist) in evs[m][ep]:
                            lb = set(strict) if strict else None
                            if lb is None and rule == "fallback" and zz is not None and mch is not None \
                                    and bool(mch[ep, te]) and (ep, te) in zz:
                                lb = {diagnose(zz[(ep, te)], D.f.mw)["fault_class"]}
                            dct[int(te)] = lb
                        res.append(dct)
                    return res
                pol = {}
                pol["Hybrid + diagnosis"] = run_policy(q, r0, need, al[L]["Hybrid"],
                                                       all_labels("Hybrid", "fallback", zs, anytr, hch[3]))
                pol["Tri-track OR + diagnosis"] = run_policy(q, r0, need, al[L]["Tri-track OR"],
                                                             all_labels("Tri-track OR", "strict"))
                pol["MEWMA + diagnosis"] = run_policy(q, r0, need, mw_alone,
                                                      all_labels("MEWMA", "fallback", zm, None, mw_alone))
                for src in ("Hybrid", "CUSUM-T3"):
                    for md in ("conservative", "aggressive"):
                        pol[f"Scalar-{md} ({src} alarms)"] = run_policy(q, r0, need, al[L][src], None, scalar_mode=md)
                pol["Hybrid alarms + oracle diagnosis"] = run_policy(q, r0, need, al[L]["Hybrid"], None,
                                                                     oracle_mode=need)
                static = q[:, :, MODES.index(OPT_MODE[r0]), 0][:, CT:].mean(1)
                oracle = q[:, CT:, MODES.index(need), 0].mean(1)
                res = {p: {"sla_post": float(s.mean()), "sla_post_ci95": ci(s), **m_} for p, (s, m_) in pol.items()}
                res["Static"] = {"sla_post": float(static.mean())}
                res["Full oracle"] = {"sla_post": float(oracle.mean())}
                res["_sla_arrays"] = {p: s for p, (s, _) in pol.items()}
                out["loop"][scen][L] = res

                # confirmation: true alarms = first post-change fused alarm
                for kind, chs, fa in (("Hybrid", hch, al[L]["Hybrid"]), ("Tri-track OR", och, al[L]["Tri-track OR"])):
                    for ep, t in enumerate(first_post(fa)):
                        if t is None:
                            continue
                        C = sum(int(c[ep, t:t + 11].any()) for c in chs)
                        lat = [int(np.flatnonzero(c[ep, t:t + 11])[0]) for c in chs if c[ep, t:t + 11].any()]
                        conf_true.setdefault((L, kind), []).append((C, sorted(lat)[1] if len(lat) > 1 else None))
            log(f"  {scen} done")
            del d, e, al
            if "trace" in args.experiments and scen == "S1->S3":
                d = simulate_dataset(r0, r1, CT, T_CHANGE, 200, seed, **kw)
                hyb = det[r0].f.alarms(d)[1000]["Hybrid"]
                ep = next(i for i in range(200) if hyb[i, CT:].any())
                rows, fused = trace_episode(det[r0], d, ep, 1000, CT - 3, CT + int(np.flatnonzero(hyb[ep, CT:])[0]) + 12)
                out["trace"] = {"episode": int(ep), "L": 1000, "matches_batched_code":
                                bool(np.array_equal(fused, hyb[ep])), "rows": rows}
                write_state_machine_doc(out["trace"], det[r0], 1000)
                del d

        # pooled diagnosis metrics
        out["diagnosis_pooled"] = {}
        for (L, m), rows in pooled.items():
            out["diagnosis_pooled"].setdefault(L, {})[m] = diag_metrics(rows)
        # strongest scalar policy and paired tests
        out["loop_tests"] = {}
        for L in MGMT_LS:
            scal = [p for p in out["loop"][SCENARIOS[0][0]][L] if p.startswith("Scalar-")]
            best = min(scal, key=lambda p: np.mean([out["loop"][s][L][p]["sla_post"] for s, _ in SCENARIOS]))
            pv, rows = {}, {}
            for s, _ in SCENARIOS:
                a1 = out["loop"][s][L]["_sla_arrays"]["Hybrid + diagnosis"]
                a2 = out["loop"][s][L]["_sla_arrays"][best]
                dif = a1 - a2
                pv[s] = None if np.allclose(dif, 0) else float(wilcoxon(a1, a2).pvalue)
                rows[s] = {"mean_diff": float(dif.mean()), "ci95": ci(dif)}
            adj = holm(pv)
            out["loop_tests"][L] = {"strongest_scalar": best,
                                    "per_transition": {s: {**rows[s], "p_raw": pv[s], "p_holm": adj[s]} for s in rows}}
            for s, _ in SCENARIOS:
                out["loop"][s][L].pop("_sla_arrays")
        # confirmation on false alarms
        for L in MGMT_LS:
            for reg in ("S1_nominal", "S2_churn"):
                D = det[reg]
                for kind, k_ in (("Hybrid", "hyb"), ("Tri-track OR", "or")):
                    chs, _ = channels(D, val[reg], k_, L)
                    fa = fuse_or(chs)
                    Cs, lats = [], []
                    for ep, t in zip(*np.nonzero(fa[:, 20:])):
                        t = t + 20
                        Cs.append(sum(int(c[ep, t:t + 11].any()) for c in chs))
                        l_ = sorted(int(np.flatnonzero(c[ep, t:t + 11])[0]) for c in chs if c[ep, t:t + 11].any())
                        lats.append(l_[1] if len(l_) > 1 else None)
                    Cs = np.array(Cs)
                    steps = fa.shape[0] * (fa.shape[1] - 20)
                    out["confirmation"]["false_alarms"].setdefault(str(L), {}).setdefault(reg, {})[kind] = {
                        "n_alarms": int(len(Cs)), "p_C_ge_2": float((Cs >= 2).mean()) if len(Cs) else None,
                        "C_distribution": {int(c): int((Cs == c).sum()) for c in np.unique(Cs)} if len(Cs) else {},
                        "confirmed_false_alarms_per_day": float((Cs >= 2).sum() / steps * DAY),
                        "false_alarms_per_day": float(len(Cs) / steps * DAY)}
        for (L, kind), v in conf_true.items():
            Cs = np.array([c for c, _ in v])
            lat = [x for _, x in v if x is not None]
            out["confirmation"]["true_alarms"].setdefault(str(L), {})[kind] = {
                "n_alarms": int(len(Cs)), "p_C_ge_2": float((Cs >= 2).mean()),
                "C_distribution": {int(c): int((Cs == c).sum()) for c in np.unique(Cs)},
                "mean_confirmation_latency": float(np.mean(lat)) if lat else None}

    out["metadata"]["runtime_min"] = (time.time() - t0) / 60
    out = to_jsonable(out)
    json.dump(out, open(path, "w"), indent=1)
    write_summary(out, args.output)
    log(f"done in {(time.time()-t0)/60:.1f} min")


def write_state_machine_doc(tr, D, L):
    os.makedirs("docs", exist_ok=True)
    f = D.f
    lines = [
        "# Executable state machine of the hybrid detector (as implemented)",
        "",
        "Generated by `experiments/longrun_diagnosis_loop.py --experiments trace`. Source of truth:",
        "`revision_lib.batch_cusum`, `revision_lib.fuse_or`, `mewma_fusion.batch_mewma`,",
        "`run_ablation_topologies.Fusions`, `baselines_unified.CausalFaultAttributor`.",
        "",
        "## Channels and their state",
        "",
        "Four channels run in parallel and share nothing except the input stream:",
        "three EWMA-CUSUMs (T1, T2, T3) and one MEWMA over the 22-dim stacked vector.",
        "Each channel owns its EWMA reference, its statistic, its refractory clock and its reset.",
        "",
        "Initialisation (t = 0): every reference m := x_0; S := 0; Z := 0; last alarm := -inf.",
        "",
        "Update at each step t >= 1, in this order, for each CUSUM track k:",
        "1. d_t = || x_t^k - m_{t-1}^k ||_2 (previous reference);",
        "2. S_t^k = max(0, S_{t-1}^k + d_t - kappa_k);",
        "3. m_t^k = 0.95 m_{t-1}^k + 0.05 x_t^k;",
        "4. channel alarm if t >= 20 and S_t^k >= h_k and t - last_k > 10;",
        "5. on a channel alarm: S^k := 0, m^k := x_t^k (overrides step 3), last_k := t.",
        "",
        "MEWMA channel (same order):",
        "1. r_t = (x_t - m_{t-1}) / s (one scale per track);",
        "2. Z_t = lambda r_t + (1 - lambda) Z_{t-1}; Q_t = Z_t' S^-1 Z_t;",
        "3. m_t = 0.95 m_{t-1} + 0.05 x_t;",
        "4. channel alarm if t >= 20 and Q_t >= h_M and t - last_M > 10;",
        "5. on a channel alarm: the diagnostic vector Z_t is stored first, then Z := 0,",
        "   m := x_t, last_M := t.",
        "",
        "Fusion: an alarm is emitted at t if at least one channel fired at t and the last",
        "emitted alarm is more than 10 steps old. The fusion never resets a channel: a",
        "channel that fires during the fusion refractory period resets itself but emits",
        "nothing. MEWMA alone is the case beta = 0 (no CUSUM channel); the OR fusion is",
        "the three CUSUMs at alpha/3 without the MEWMA.",
        "",
        "Diagnosis (independent of the channel states): the attributor keeps the",
        "feature history; at an emitted alarm it compares the post-alarm window with",
        "the reference window [t-21, t-6) and updates its labels for 10 steps",
        "(calibrated tests of rule v2). If none of its tests fires and the MEWMA",
        "channel fired at t, the stored MEWMA vector names the class (group rule).",
        "",
        f"## Thresholds used in the example (ARL0 target {L}, beta = 0.2)",
        "",
    ]
    for t_ in f.tracks:
        lines.append(f"- {t_}: kappa = {f.kappa[t_]:.4g}, h = {f.th[(t_, 'hyb', L)]:.4g}")
    lines.append(f"- MEWMA: lambda = {f.mw['lam']}, h = {f.mth[('hyb', L)]:.4g}")
    lines += ["", f"## Example: S1->S3 episode {tr['episode']} (change at step {CT})", "",
              f"The scalar re-implementation reproduces the batched code alarm for alarm: "
              f"{'yes' if tr['matches_batched_code'] else 'NO'}.", "",
              "| t | T1 S | T2 S | T3 S | MEWMA Q | channels fired | emitted |", "|---|---|---|---|---|---|---|"]
    for r in tr["rows"]:
        fired = [k for k in ("T1", "T2", "T3") if r[f"{k}_alarm"]] + (["MEWMA"] if r["MEWMA_alarm"] else [])
        lines.append(f"| {r['t']} | {r['T1_S']:.3f} | {r['T2_S']:.3f} | {r['T3_S']:.3f} | {r['MEWMA_Q']:.2f} | "
                     f"{', '.join(fired) or '-'} | {'yes' if r['fused_alarm'] else '-'} |")
    open("docs/state_machine.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")


def write_summary(r, out_dir):
    pc = lambda x: "-" if x is None else f"{100*x:.0f} %"
    f0 = lambda x: "-" if x is None else f"{x:.0f}"
    f2 = lambda x: "-" if x is None else f"{x:.2f}"
    L_ = ["# Long-run false alarms, diagnosis, closed loop (paper topology, hybrid lambda 0.002, beta 0.2)\n"]
    if "arl" in r:
        L_.append("## 1. Which false-alarm quantity is estimated\n")
        L_.append("Long trajectories of 30 000 steps (100 on S1, 60 on S2), thresholds of the paper. "
                  "First passage = time from the end of warm-up to the first false alarm (exponential MLE "
                  "with censoring, 95 % CI); long run = active steps / alarms (the paper's estimator).\n")
        L_.append("| Regime | Target | Method | first passage mean [CI] | KM median | long run [Garwood] | long run trajectory bootstrap | mean gap | P(alarm in 1st day) | P(alarm per day, steady) | short streams (2 000) |")
        L_.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for reg, rr in r["arl"].items():
            for L, mm in rr.items():
                for m, v in mm.items():
                    fp, lr, sh = v["first_passage"], v["long_run"], v["short_streams_2000"]["long_run"]
                    L_.append(f"| {reg} | {L} | {m} | {f0(fp['mean_exponential_mle'])} [{f0(fp['mean_ci95'][0])}; {f0(fp['mean_ci95'][1])}] "
                              f"| {f0(fp['km_median'])} | {f0(lr['arl0'])} [{f0(lr['arl0_ci_garwood'][0])}; {f0(lr['arl0_ci_garwood'][1])}] "
                              f"| [{f0(lr['arl0_ci_trajectory_bootstrap'][0])}; {f0(lr['arl0_ci_trajectory_bootstrap'][1])}] "
                              f"| {f0(lr['mean_gap_between_alarms'])} | {pc(fp['p_alarm_first_day'])} | {pc(lr['p_alarm_per_day_steady_state'])} | {f0(sh['arl0'])} |")
    if "diagnosis_pooled" in r:
        L_.append("\n## 2. Diagnosis with one scoring rule (pooled over the 8 transitions, 1 600 episodes)\n")
        L_.append("Prediction = label set of the first post-change alarm; undetermined = empty set; "
                  "missed = empty set in the all-episode metrics.\n")
        for L, mm in r["diagnosis_pooled"].items():
            L_.append(f"\n### ARL0 target {L}\n")
            L_.append("| Method | detected | exact given detection | exact and detected | partial given detection | undetermined | macro-F1 given detection | macro-F1 all episodes | Hamming all |")
            L_.append("|---|---|---|---|---|---|---|---|---|")
            for m, v in mm.items():
                L_.append(f"| {m} | {pc(v['detection_rate'])} | {pc(v['exact_given_detection'])} | {pc(v['exact_and_detected'])} "
                          f"| {pc(v['partial_given_detection'])} | {pc(v['undetermined_given_detection'])} "
                          f"| {f2(v['macro_f1_given_detection'])} | {f2(v['macro_f1_all_episodes'])} | {f2(v['hamming_all_episodes'])} |")
        L_.append("\n### Per transition, ARL0 target 10000: exact given detection / exact and detected\n")
        meths = ["Tri-track OR", "MEWMA (v2 + MEWMA fallback)", "Hybrid (rule of the paper)",
                 "Hybrid (v2 + MEWMA fallback)", "LAD", "SWORD"]
        L_.append("| Transition | " + " | ".join(meths) + " |")
        L_.append("|---" * (len(meths) + 1) + "|")
        for s, dd in r["diagnosis"].items():
            v = dd["10000"]
            L_.append(f"| {s} | " + " | ".join(f"{pc(v[m]['exact_given_detection'])} / {pc(v[m]['exact_and_detected'])}" for m in meths) + " |")
        L_.append("\n### Confusion, ARL0 target 10000, Hybrid (v2 + MEWMA fallback)\n")
        for s, dd in r["diagnosis"].items():
            L_.append(f"- {s}: " + ", ".join(f"{k} {v}" for k, v in sorted(dd["10000"]["Hybrid (v2 + MEWMA fallback)"]["confusion"].items(), key=lambda x: -x[1])))
    if "loop" in r:
        L_.append("\n## 3. Closed management loop (Fog task queue)\n")
        for L in ("1000", "10000"):
            t = r["loop_tests"][L]
            L_.append(f"\n### ARL0 target {L} (strongest scalar policy on these data: {t['strongest_scalar']})\n")
            pols = [p for p in r["loop"][SCENARIOS[0][0]][L]]
            L_.append("| Transition | " + " | ".join(pols) + " |")
            L_.append("|---" * (len(pols) + 1) + "|")
            for s, _ in SCENARIOS:
                L_.append(f"| {s} | " + " | ".join(f"{r['loop'][s][L][p]['sla_post']:.3f}" for p in pols) + " |")
            L_.append("\nHybrid + diagnosis minus strongest scalar (SLA violations after the change; negative = better):\n")
            for s, v in t["per_transition"].items():
                ph = "-" if v["p_holm"] is None else f"{v['p_holm']:.3g}"
                L_.append(f"- {s}: {v['mean_diff']:+.3f} [{v['ci95'][0]:+.3f}; {v['ci95'][1]:+.3f}], Holm p = {ph}")
            L_.append("\nIncident indicators (pooled mean over transitions): unnecessary interventions per episode, "
                      "wrong first repair, unresolved, mean time to the right mode:\n")
            for p in pols:
                if p in ("Static", "Full oracle"):
                    continue
                vals = [r["loop"][s][L][p] for s, _ in SCENARIOS]
                L_.append(f"- {p}: {np.mean([v['unnecessary_interventions_per_episode'] for v in vals]):.3f}, "
                          f"{pc(np.mean([v['wrong_first_repair_share'] for v in vals]))}, "
                          f"{pc(np.mean([v['unresolved_share'] for v in vals]))}, "
                          f"{np.mean([v['mean_time_to_right_mode'] for v in vals]):.1f} steps")
    if "confirmation" in r:
        L_.append("\n## 4. Confirmation by two or more channels within 10 steps\n")
        L_.append("| Target | Detector | P(C>=2 | false alarm, S1) | P(C>=2 | false alarm, S2) | confirmed false alarms/day S1 | P(C>=2 | true alarm) | confirmation latency |")
        L_.append("|---|---|---|---|---|---|---|")
        for L in ("1000", "10000"):
            for kind in ("Hybrid", "Tri-track OR"):
                fa = r["confirmation"]["false_alarms"][L]
                ta = r["confirmation"]["true_alarms"][L][kind]
                L_.append(f"| {L} | {kind} | {pc(fa['S1_nominal'][kind]['p_C_ge_2'])} (n={fa['S1_nominal'][kind]['n_alarms']}) "
                          f"| {pc(fa['S2_churn'][kind]['p_C_ge_2'])} (n={fa['S2_churn'][kind]['n_alarms']}) "
                          f"| {fa['S1_nominal'][kind]['confirmed_false_alarms_per_day']:.3f} | {pc(ta['p_C_ge_2'])} (n={ta['n_alarms']}) | {f2(ta['mean_confirmation_latency'])} |")
    if "trace" in r:
        L_.append(f"\n## 5. State machine: see docs/state_machine.md (scalar re-implementation matches the batched code: "
                  f"{r['trace']['matches_batched_code']})\n")
    open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8").write("\n".join(L_) + "\n")


if __name__ == "__main__":
    main()
