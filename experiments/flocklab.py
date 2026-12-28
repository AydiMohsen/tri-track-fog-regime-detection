"""
experiments/flocklab.py
==========================
Evaluation on MEASURED link dynamics (FlockLab).

Data: "Wireless Link Quality Estimation on FlockLab - and Beyond" (ETH
Zurich, Zenodo record 3731498, v1.4.1, CC BY 4.0), the nine monthly
yyyy-mm_preprocessed_all.zip files (July 2019 - March 2020). In every test
each node sends 100 strobes in its own slot and every other node logs how
many it received (rcv_total). One test = one monitoring step. The protocol
below was fixed before any detector was run on these data.

Graph at step t (one test, one platform)
  * present nodes: nodes with at least one logged reception (as sender or
    receiver) in the test;
  * edge (u, v): both directions measured and PRR >= 0.5 in both;
  * node telemetry (the three T1 telemetry columns): mean incoming PRR,
    mean outgoing PRR, share of strong bidirectional links (PRR >= 0.9 both
    ways) among the other present nodes; M0 = number of distinct nodes.
  Platforms: TelosB "sky" (2.4 GHz, channel 26, 0 dBm), main; DPP-cc430
  (868 MHz, channel 5), replication.

Split (chronological): calibration = first half of the tests, test = second
half. Everything (kappas, thresholds, MEWMA model, attribution quantiles,
PCA) is fitted on the calibration half. Blocks of 60 steps (stride 5) are
used for calibration and validation; detectors restart at each block (20
warm-up steps). ARL0 targets 25, 50 and 100 steps.

A. Injected, dated faults on the real test half (60-step episodes starting
   every 5 steps, fault from step 30, applied to the measured PRRs):
     node_crash              15 % of the present nodes stop
     link_degradation        each link lost with probability 0.30 per step
     partition               random halves, cross links lost w.p. 0.80
     prr_attenuation         every PRR x 0.7 (interference)
     node_radio_degradation  15 % of the nodes: their PRRs x 0.5
   Milder versions (added after a first run in which every method found
   the strong faults within a few tests): one node stops; links lost w.p.
   0.10; PRR x 0.85; one node's PRRs x 0.5.
   Truth: node_crash -> node_disruption (repair mode aggressive), the
   others -> link_degradation (repair mode conservative).
B. Real node outages on the continuous test half (no injection): onset at
   step t for node i if i was present in each of the 10 previous tests and
   is absent in tests t, t+1, t+2. Hit = an alarm in [t, t+3). Chance = the
   same hit rule at every step within +/- 30 steps of each onset.

Detectors: CUSUM-T1, CUSUM-T3, Tri-track OR, MEWMA, Hybrid (lambda 0.002,
beta 0.2, not re-tuned), SWORD, LAD, PCA-T2/SPE on the node telemetry. The
GNN encoder is left out here: it was trained on the simulator's regimes.

Usage
  python -m experiments.flocklab --data-dir flocklab_zips --output results/flocklab
"""

import argparse
import glob
import json
import os
import time
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

from tritrack.published_baselines import (
    PCATelemetry, lad_score, lad_spectrum, score_runner, sword_moments, sword_runner,
    sword_score, tel_summary,
)
from tritrack.baselines import ATTRIBUTION_TO_MODE, fit_attribution_h0_params
from tritrack.mewma import batch_mewma, diagnose, fit_mewma
from tritrack.calibration import arl0_from_alarms, calibrate_thresholds, delay_metrics, extract_features
from experiments.ablation_topologies import TRACKS, Fusions
from experiments.baselines_management import attribute, censored, mode_of
from experiments.calibrated_detection import log, to_jsonable

LS = [25, 50, 100]
W, TF, STRIDE = 60, 30, 5
EDGE_PRR, STRONG_PRR = 0.5, 0.9
FAULTS = {
    "node_crash": "node_disruption",
    "link_degradation": "link_degradation",
    "partition": "link_degradation",
    "prr_attenuation": "link_degradation",
    "node_radio_degradation": "link_degradation",
    # milder versions, added after the first run showed that every method
    # detects the strong faults within a few tests
    "node_crash_1node": "node_disruption",
    "link_degradation_10pct": "link_degradation",
    "prr_attenuation_0.85": "link_degradation",
    "node_radio_degradation_1node": "link_degradation",
}
METHODS = ["CUSUM-T1", "CUSUM-T3", "Tri-track OR", "MEWMA", "Hybrid", "SWORD", "LAD", "PCA-T2/SPE (telemetry)"]


# --------------------------------------------------------------- loading
def load_platform(data_dir, platform):
    tag = "_sky.csv" if platform == "sky" else "_dpp-cc430.csv"
    frames = []
    for zp in sorted(glob.glob(os.path.join(data_dir, "*preprocessed_all.zip"))):
        z = zipfile.ZipFile(zp)
        for n in z.namelist():
            if n.endswith(tag):
                frames.append(pd.read_csv(z.open(n), usecols=["date_time", "test_number", "snd_id",
                                                              "rcv_id", "rcv_total"],
                                          on_bad_lines="skip", low_memory=False))
    df = pd.concat(frames, ignore_index=True)
    for c in ("test_number", "snd_id", "rcv_id", "rcv_total"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["test_number", "snd_id", "rcv_id"])
    df["date_time"] = pd.to_datetime(df["date_time"], utc=True, errors="coerce")
    tests = df.groupby("test_number")["date_time"].min().sort_values()
    nodes = sorted(set(df.snd_id.astype(int)) | set(df.rcv_id.astype(int)))
    ni = {n: i for i, n in enumerate(nodes)}
    ti = {t: i for i, t in enumerate(tests.index)}
    T, n = len(tests), len(nodes)
    P = np.full((T, n, n), np.nan, np.float32)
    d = df.dropna(subset=["rcv_total"])
    P[d.test_number.map(ti).values, d.snd_id.astype(int).map(ni).values,
      d.rcv_id.astype(int).map(ni).values] = np.clip(d.rcv_total.values / 100.0, 0, 1)
    hours = (tests.values - tests.values[0]) / np.timedelta64(1, "h")
    return P, np.asarray(hours, float), nodes


def present_of(P):
    ok = ~np.isnan(P)
    return ok.any(axis=2) | ok.any(axis=1)


# -------------------------------------------------------------- features
def graph_at(Pt, pres):
    idx = np.flatnonzero(pres)
    Q = Pt[np.ix_(idx, idx)]
    both = np.minimum(Q, Q.T)
    both = np.where(np.isnan(both), 0.0, both)
    np.fill_diagonal(both, 0.0)
    A = (both >= EDGE_PRR).astype(np.float32)
    m = len(idx)
    if m == 0:
        return np.zeros((0, 0), np.float32), np.zeros((0, 4), np.float32)
    with np.errstate(invalid="ignore"):
        Qn = Q.copy()
        np.fill_diagonal(Qn, np.nan)
        inc = np.nan_to_num(np.nanmean(Qn, axis=0), nan=0.0)
        out = np.nan_to_num(np.nanmean(Qn, axis=1), nan=0.0)
    strong = (both >= STRONG_PRR).sum(1) / max(m - 1, 1)
    X = np.stack([inc, out, strong, np.ones(m)], axis=1).astype(np.float32)
    return A, X


def segment_features(job):
    P, pres, M0, seed = job
    T = P.shape[0]
    rng = np.random.default_rng(seed)
    out = {"stats": np.zeros((T, 6), np.float32), "ph": np.zeros((T, 6), np.float32),
           "spec": np.zeros((T, 10), np.float32), "sword": np.zeros((T, 10), np.float32),
           "lad": np.zeros((T, 10), np.float32), "tel": np.zeros((T, 16), np.float32)}
    for t in range(T):
        A, X = graph_at(P[t], pres[t])
        s, p, sp = extract_features(A, X, M0)
        out["stats"][t], out["ph"][t], out["spec"][t] = s, p, sp
        out["sword"][t] = sword_moments(A, rng)
        out["lad"][t] = lad_spectrum(A)
        out["tel"][t] = tel_summary(X)
    return out


def inject(P, pres, fault, tf, seed):
    """Apply a dated fault from step tf onward to a copy of the measured PRRs."""
    rng = np.random.default_rng(seed)
    P, pres = P.copy(), pres.copy()
    T, n, _ = P.shape
    alive = np.flatnonzero(pres[tf])
    k = max(1, int(round(0.15 * len(alive))))
    if fault.endswith("_1node"):
        k, fault = 1, fault[:-len("_1node")]
    drop, att = 0.30, 0.7
    if fault == "link_degradation_10pct":
        drop, fault = 0.10, "link_degradation"
    if fault == "prr_attenuation_0.85":
        att, fault = 0.85, "prr_attenuation"
    if fault == "node_crash":
        dead = rng.choice(alive, size=k, replace=False)
        P[tf:, dead, :] = np.nan
        P[tf:, :, dead] = np.nan
        pres[tf:, dead] = False
    elif fault == "node_radio_degradation":
        bad = rng.choice(alive, size=k, replace=False)
        P[tf:, bad, :] *= 0.5
        P[tf:, :, bad] *= 0.5
    elif fault == "prr_attenuation":
        P[tf:] *= att
    elif fault in ("link_degradation", "partition"):
        iu, ju = np.triu_indices(n, 1)
        side = rng.random(n) < 0.5
        cross = side[iu] != side[ju]
        for t in range(tf, T):
            if fault == "link_degradation":
                cut = rng.random(len(iu)) < drop
            else:
                cut = cross & (rng.random(len(iu)) < 0.80)
            P[t, iu[cut], ju[cut]] = np.where(np.isnan(P[t, iu[cut], ju[cut]]), np.nan, 0.0)
            P[t, ju[cut], iu[cut]] = np.where(np.isnan(P[t, ju[cut], iu[cut]]), np.nan, 0.0)
    else:
        raise ValueError(fault)
    return P, pres


def featurize(segments, M0, procs):
    with Pool(procs) as pool:
        eps = pool.map(segment_features, [(P, pr, M0, sd) for P, pr, sd in segments], chunksize=4)
    return {k: np.stack([e[k] for e in eps]) for k in eps[0]}


# ------------------------------------------------------------- detectors
class Det:
    def __init__(self, cal, Ls):
        self.f = Fusions(cal, ["T1", "T2", "T3"], Ls)
        full = fit_mewma(self.f.stack(cal), self.f.mw["lam"])
        assert np.allclose(full["Sinv"], self.f.mw["Sinv"])
        self.f.mw = full
        self.Ls = Ls
        self.pca = PCATelemetry(cal["tel"])
        tg = {L: 1.0 / L for L in Ls}
        self.th = {}
        for name, sc in self._scores(cal).items():
            run = sword_runner(sc) if name == "SWORD" else score_runner(sc)
            res = calibrate_thresholds(sc, float(np.median(sc[np.isfinite(sc)])), list(tg.values()), runner=run)
            self.th[name] = {L: res[float(r)][0] for L, r in tg.items()}

    def _scores(self, d):
        return {"SWORD": sword_score(d["sword"]), "LAD": lad_score(d["lad"]),
                "PCA-T2/SPE (telemetry)": self.pca.score(d["tel"])}

    def alarms(self, d):
        own = self.f.alarms(d, singles=("T1", "T3"))
        out = {L: {"CUSUM-T1": own[L]["CUSUM-T1"], "CUSUM-T3": own[L]["CUSUM-T3"],
                   "Tri-track OR": own[L]["OR"], "MEWMA": own[L]["MEWMA"], "Hybrid": own[L]["Hybrid"]}
               for L in self.Ls}
        for name, sc in self._scores(d).items():
            run = sword_runner(sc) if name == "SWORD" else score_runner(sc)
            a = run(None, [self.th[name][L] for L in self.Ls])
            for i, L in enumerate(self.Ls):
                out[L][name] = a[i]
        return out

    def mewma_z(self, d, L):
        from tritrack.calibration import batch_cusum
        per = [batch_cusum(TRACKS[tr](d), self.f.kappa[tr], [self.f.th[(tr, "hyb", L)]])[0]
               for tr in self.f.tracks]
        am, zs = batch_mewma(self.f.stack(d), self.f.mw, [self.f.mth[("hyb", L)]], keep_z=True)
        return np.logical_or.reduce(per), am[0], zs


# ------------------------------------------------------------------ main
def run_platform(platform, args):
    P, hours, nodes = load_platform(args.data_dir, platform)
    pres = present_of(P)
    T = P.shape[0]
    M0 = len(nodes)
    half = T // 2
    res = {"n_tests": int(T), "n_nodes": int(M0), "calibration_tests": [0, half], "test_tests": [half, T],
           "days_total": float(hours[-1] / 24), "test_days": float((hours[-1] - hours[half]) / 24),
           "median_gap_hours_test": float(np.median(np.diff(hours[half:])))}
    log(f"{platform}: {T} tests, {M0} nodes, test half {res['test_days']:.0f} days")
    starts_cal = range(0, half - W + 1, STRIDE)
    starts_test = range(half, T - W + 1, STRIDE)
    cal = featurize([(P[s:s + W], pres[s:s + W], 17 + s) for s in starts_cal], M0, args.procs)
    det = Det(cal, LS)
    h0 = fit_attribution_h0_params(list(cal["stats"]), list(cal["spec"]), window=10, warmup=20)
    val = featurize([(P[s:s + W], pres[s:s + W], 17 + s) for s in starts_test], M0, args.procs)
    al = det.alarms(val)
    res["validation_blocks"] = {L: {m: arl0_from_alarms(a) for m, a in al[L].items()} for L in LS}
    res["n_blocks"] = {"calibration": int(cal["stats"].shape[0]), "test": int(val["stats"].shape[0])}

    # continuous test half: alarms per day, real node outages
    cont = featurize([(P[half:], pres[half:], 99)], M0, 1)
    ac = det.alarms(cont)
    days = res["test_days"]
    pr = pres[half:]
    Tt = pr.shape[0]
    onsets = [(t, i) for t in range(10, Tt - 3) for i in range(M0)
              if pr[t - 10:t, i].all() and not pr[t:t + 3, i].any()]
    on_t = sorted(set(t for t, _ in onsets))
    res["real_outages"] = {"n_onsets": len(onsets), "n_onset_steps": len(on_t), "methods": {}}
    res["continuous"] = {}
    for L in LS:
        res["continuous"][L], res["real_outages"]["methods"][L] = {}, {}
        for m, a in ac[L].items():
            x = a[0]
            res["continuous"][L][m] = {"alarms": int(x[20:].sum()), "alarms_per_day": float(x[20:].sum() / days)}
            cs = np.concatenate([[0], np.cumsum(x)])
            win = np.zeros(Tt, bool)
            win[:Tt - 3] = (cs[3:Tt] - cs[:Tt - 3]) > 0
            hit = float(np.mean([win[t] for t in on_t])) if on_t else None
            ch = [win[max(20, t - 30):min(Tt - 3, t + 30)].mean() for t in on_t]
            res["real_outages"]["methods"][L][m] = {"hit_within_3_tests": hit,
                                                     "chance_local": float(np.mean(ch)) if ch else None}

    # injected faults
    res["injected"], res["diagnosis"] = {}, {}
    for fi, (fault, truth) in enumerate(FAULTS.items()):
        segs, gaps = [], []
        for s in starts_test:
            Pi, pi = inject(P[s:s + W], pres[s:s + W], fault, TF, seed=1000 * fi + s)
            segs.append((Pi, pi, 17 + s))
            gaps.append(hours[s:s + W] - hours[s + TF])
        d = featurize(segs, M0, args.procs)
        a = det.alarms(d)
        gaps = np.array(gaps)
        res["injected"][fault] = {}
        for L in LS:
            res["injected"][fault][L] = {}
            for m, x in a[L].items():
                met = delay_metrics(x, TF)
                cd = censored(x, TF).astype(int)
                hrs = gaps[np.arange(len(cd)), np.minimum(TF + cd, W - 1)]
                met["mean_delay_hours_censored"] = float(hrs.mean())
                res["injected"][fault][L][m] = met
        need = ATTRIBUTION_TO_MODE[truth]
        res["diagnosis"][fault] = {}
        for L in (50, 100):
            anytr, am, zs = det.mewma_z(d, L)
            row = {}
            for m in METHODS:
                x = a[L][m]
                evs = attribute(d, x, h0, args.procs)
                n_det = n_ok = n_und = 0
                for ep in range(x.shape[0]):
                    p_ = np.flatnonzero(x[ep, TF:])
                    if not len(p_):
                        continue
                    t = TF + int(p_[0])
                    ev = next((e for e in evs[ep] if e[0] == t), None)
                    if ev is None:
                        continue
                    n_det += 1
                    lab = ev[3]
                    if not lab and m == "Hybrid" and bool(am[ep, t]) and (ep, t) in zs:
                        lab = [diagnose(zs[(ep, t)], det.f.mw)["fault_class"]]
                    if lab:
                        n_ok += int(mode_of(lab) == need)
                    else:
                        n_und += 1
                row[m] = {"n_detected": n_det, "right_repair_share": n_ok / n_det if n_det else None,
                          "undetermined_share": n_und / n_det if n_det else None}
            res["diagnosis"][fault][L] = row
        log(f"  {platform} {fault}: L=50 hybrid {res['injected'][fault][50]['Hybrid']['mean_delay_censored']:.1f} "
            f"OR {res['injected'][fault][50]['Tri-track OR']['mean_delay_censored']:.1f} "
            f"SWORD {res['injected'][fault][50]['SWORD']['mean_delay_censored']:.1f} "
            f"LAD {res['injected'][fault][50]['LAD']['mean_delay_censored']:.1f}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="flocklab_zips")
    ap.add_argument("--output", default="results/flocklab")
    ap.add_argument("--platforms", nargs="+", default=["sky", "dpp"])
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    t0 = time.time()
    out = {"metadata": {"L": LS, "block": W, "fault_step": TF, "stride": STRIDE, "edge_prr": EDGE_PRR,
                        "strong_prr": STRONG_PRR, "hybrid": "lambda 0.002, beta 0.2 (not re-tuned)",
                        "source": "FlockLab link quality, Zenodo 3731498 v1.4.1, CC BY 4.0"}}
    for p in args.platforms:
        out[p] = run_platform(p, args)
        json.dump(to_jsonable(out), open(os.path.join(args.output, "results.json"), "w"), indent=1)
    out["metadata"]["runtime_min"] = (time.time() - t0) / 60
    out = to_jsonable(out)
    json.dump(out, open(os.path.join(args.output, "results.json"), "w"), indent=1)
    write_summary(out, args.output, args.platforms)
    log(f"done in {(time.time()-t0)/60:.1f} min")


def write_summary(r, out_dir, platforms):
    pc = lambda x: "-" if x is None else f"{100*x:.0f} %"
    f1 = lambda x, nd=1: "-" if x is None else f"{x:.{nd}f}"
    L_ = ["# FlockLab measured-link evaluation (JNSM change 2)\n",
          f"Source: {r['metadata']['source']}. One step = one test. Calibration = first half, test = second half.\n"]
    for p in platforms:
        R = r[p]
        L_.append(f"\n## Platform {p}: {R['n_tests']} tests, {R['n_nodes']} nodes, test half {R['test_days']:.0f} days "
                  f"(median gap {R['median_gap_hours_test']:.1f} h)\n")
        L_.append("### Realised ARL0 on the real test half (blocks, Garwood 95 % CI) and alarms per day (continuous run)\n")
        L_.append("| Method | " + " | ".join(f"ARL0 target {x}" for x in LS) + " | " +
                  " | ".join(f"alarms/day @{x}" for x in LS) + " |")
        L_.append("|---" * (2 * len(LS) + 1) + "|")
        for m in METHODS:
            cells = []
            for x in LS:
                v = R["validation_blocks"][str(x)][m]
                lo, hi = v["arl0_ci_garwood"]
                cells.append("-" if v["arl0"] is None else f"{v['arl0']:.0f} [{f1(lo,0)}; {f1(hi,0)}]")
            cells += [f"{R['continuous'][str(x)][m]['alarms_per_day']:.2f}" for x in LS]
            L_.append(f"| {m} | " + " | ".join(cells) + " |")
        for x in ("50", "100"):
            L_.append(f"\n### Injected faults, ARL0 target {x}: mean censored delay in steps (hours) [miss %]\n")
            L_.append("| Fault | " + " | ".join(METHODS) + " |")
            L_.append("|---" * (len(METHODS) + 1) + "|")
            for fault, dd in R["injected"].items():
                cells = [f"{dd[x][m]['mean_delay_censored']:.1f} ({dd[x][m]['mean_delay_hours_censored']:.0f} h) "
                         f"[{100*dd[x][m]['miss_rate']:.0f}]" for m in METHODS]
                L_.append(f"| {fault} | " + " | ".join(cells) + " |")
            L_.append(f"\n### Right repair share of first alarms (undetermined), ARL0 target {x}\n")
            L_.append("| Fault | " + " | ".join(METHODS) + " |")
            L_.append("|---" * (len(METHODS) + 1) + "|")
            for fault, dd in R["diagnosis"].items():
                cells = [f"{pc(dd[x][m]['right_repair_share'])} ({pc(dd[x][m]['undetermined_share'])})" for m in METHODS]
                L_.append(f"| {fault} | " + " | ".join(cells) + " |")
        L_.append(f"\n### Real node outages ({R['real_outages']['n_onsets']} onsets at "
                  f"{R['real_outages']['n_onset_steps']} steps): hit within 3 tests vs local chance\n")
        L_.append("| Method | " + " | ".join(f"@{x}" for x in LS) + " |")
        L_.append("|---" * (len(LS) + 1) + "|")
        for m in METHODS:
            cells = [f"{pc(R['real_outages']['methods'][str(x)][m]['hit_within_3_tests'])} vs "
                     f"{pc(R['real_outages']['methods'][str(x)][m]['chance_local'])}" for x in LS]
            L_.append(f"| {m} | " + " | ".join(cells) + " |")
    open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8").write("\n".join(L_) + "\n")


if __name__ == "__main__":
    main()
