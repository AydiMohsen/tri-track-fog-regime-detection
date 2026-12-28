"""
experiments/calibrated_detection.py
===========================
Calibrated-ARL0 experiments on the Tri-track
manuscript. The v1/v2 scripts are untouched; this runner only adds results.

  arl        (M1, M2) Delay-vs-ARL0 curves from ARL0 = 10^2 to 10^4 steps on S1,
             independent ARL0 validation with Garwood 95 % CIs on S1 and S2,
             timeout-heartbeat baseline on every transition (M6).
  intensity  (M3) Detection delay as a function of graded fault intensity for
             node churn (S2), link degradation (S3), reconfiguration (S5),
             iso-density rewiring (S7) and telemetry drift (S8), incl. heartbeat.
  recal      (M5) S2->S3 without prior S2 calibration: offline S2 calibration
             (paper protocol, optimistic bound) vs S1 thresholds without
             re-calibration vs online re-calibration after each alarm.
  trace      (M4) Trace-driven evaluation through the RealTraceGraphStream CSV
             adapter: an independent random-waypoint wireless emulator (or any
             real step,u,v trace via --trace-csv) with injected, labelled faults.

Usage
  python -m experiments.calibrated_detection --preset quick  --output results_quick/calibrated_detection
  python -m experiments.calibrated_detection --preset full   --output results/calibrated_detection
  python -m experiments.calibrated_detection --experiments arl --L-grid 100 1000 10000 100000 \
         --s1-cal 2000 5000 --s1-val 2000 5000          # ARL0 up to 10^5
  python -m experiments.calibrated_detection --experiments trace --trace-csv edges.csv \
         [--trace-nodes-csv nodes.csv] --trace-block 200

Time scale: the simulator has no physical clock. Results are reported per
step; summary.md converts ARL0 to wall-clock time for an assumed step of
25 ms (40 Hz control loop) and of 1 s, as examples only.
"""

import argparse
import json
import os
import platform
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tritrack.simulator import HAS_TDA  # noqa: E402
from tritrack.calibration import (  # noqa: E402
    TRACE_FAULTS,
    apply_refractory,
    arl0_from_alarms,
    batch_cusum,
    calibrate_thresholds,
    delay_metrics,
    emulated_trace_dataset,
    fuse_or,
    heartbeat_raw,
    inject_fault,
    kappa_and_dev_stats,
    load_edge_trace,
    run_online_recal_many,
    simulate_dataset,
    trace_episode_features,
    emulate_mobile_fog_trace,
    write_trace_csv,
)

PRESETS = {
    "quick": dict(
        s1_cal=(40, 800), s1_val=(40, 800), s2_cal=(30, 800), s2_val=(30, 800),
        n_change=30, n_int=30, n_recal=30, recal_long=(10, 800),
        trace_cal=(10, 300), trace_val=(10, 300), n_trace_fault=15,
        L_grid=[100, 200, 500, 1000], int_L=[200, 1000], recal_L=[200, 1000],
        trace_L=[200], recal_windows=[40],
    ),
    "full": dict(
        s1_cal=(500, 2000), s1_val=(500, 2000), s2_cal=(300, 2000), s2_val=(300, 2000),
        n_change=200, n_int=200, n_recal=200, recal_long=(100, 2000),
        trace_cal=(50, 400), trace_val=(50, 400), n_trace_fault=60,
        L_grid=[100, 200, 500, 1000, 2000, 5000, 10000], int_L=[200, 10000],
        recal_L=[200, 1000, 10000], trace_L=[200, 1000], recal_windows=[20, 40, 80],
    ),
}

# method -> list of (feature, Bonferroni share k): each track runs at alpha/k
METHODS = {
    "CUSUM-T1": [("stats", 1)],
    "CUSUM-T2": [("ph", 1)],
    "CUSUM-T3 (Spec)": [("spec", 1)],
    "OR(T1,T3) @a/2": [("stats", 2), ("spec", 2)],
    "Tri-track @a/3": [("stats", 3), ("ph", 3), ("spec", 3)],
    "Concat-z(T1+T3)": [("c13z", 1)],
}
RECAL_METHODS = ["CUSUM-T1", "CUSUM-T3 (Spec)", "OR(T1,T3) @a/2", "Tri-track @a/3"]

S1_SCENARIOS = {
    "S1->S2": "S2_churn",
    "S1->S3": "S3_link_degradation",
    "S1->S4": "S4_cascading",
    "S1->S5": "S5_reconfig",
    "S1->S6": "S6_compound_churn_link",
    "S1->S7": "S7_isodensity_rewiring",
    "S1->S8": "S8_telemetry_drift",
}
NODE_FAULT_SCENARIOS = ("S1->S2", "S1->S4", "S1->S6")

INTENSITY_GRID = {
    "S2_churn": [0.005, 0.01, 0.02, 0.05, 0.10],
    "S3_link_degradation": [0.005, 0.01, 0.02, 0.04, 0.06],
    "S5_reconfig": [1.1, 1.25, 1.5, 1.75, 2.0],
    "S7_isodensity_rewiring": [0.02, 0.05, 0.10, 0.30, 0.60],
    "S8_telemetry_drift": [0.0025, 0.005, 0.01, 0.02, 0.04],
}
INTENSITY_LABEL = {
    "S2_churn": "nodes toggled per step (fraction)",
    "S3_link_degradation": "edge failure prob. per step",
    "S5_reconfig": "density multiplier",
    "S7_isodensity_rewiring": "cross-zone edges rewired per step",
    "S8_telemetry_drift": "telemetry drift per step",
}

CT, T_CHANGE = 60, 260          # 200 post-change steps (paper: ct=60, T=100)
RECAL_CT, RECAL_T = 150, 350
TRACE_CT, TRACE_T = 200, 300


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


# =========================================================================
# CALIBRATION / ALARM HELPERS
# =========================================================================

def add_c13z(data, z):
    mu, sd = z
    c = np.concatenate([data["stats"], data["spec"]], axis=2)
    data["c13z"] = ((c - mu) / sd).astype(np.float32)
    return data


def calibrate(cal, L_grid):
    """kappa and thresholds for every track and every (k, L)."""
    c = np.concatenate([cal["stats"], cal["spec"]], axis=2).reshape(-1, 16)
    z = (c.mean(axis=0).astype(np.float32), np.maximum(c.std(axis=0), 1e-2).astype(np.float32))
    add_c13z(cal, z)
    out = {"z": z, "kappa": {}, "dev": {}, "th": {}, "cal_rate": {}}
    needs = {}
    for meth, parts in METHODS.items():
        for feat, k in parts:
            needs.setdefault(feat, set()).add(k)
    for feat, ks in needs.items():
        kap, m, s = kappa_and_dev_stats(cal[feat])
        out["kappa"][feat], out["dev"][feat] = kap, (m, s)
        targets = {(k, L): 1.0 / (k * L) for k in ks for L in L_grid}
        res = calibrate_thresholds(cal[feat], kap, list(targets.values()))
        for key, r in targets.items():
            h, a, n = res[float(r)]
            out["th"][(feat, key[0], key[1])] = h
            out["cal_rate"][(feat, key[0], key[1])] = {"target": r, "achieved": a, "alarms": n}
        log(f"    calibrated {feat}: kappa={kap:.4g}")
    return out


def method_alarms(data, calib, L_list, methods=METHODS):
    """{L: {method: (N, T) fused alarms}} with one batched pass per track."""
    per_track = {}
    for meth in methods:
        for feat, k in METHODS[meth]:
            for L in L_list:
                per_track.setdefault(feat, []).append((k, L))
    al = {}
    for feat, keys in per_track.items():
        keys = sorted(set(keys))
        hs = [calib["th"][(feat, k, L)] for k, L in keys]
        a = batch_cusum(data[feat], calib["kappa"][feat], hs)
        for i, key in enumerate(keys):
            al[(feat, key[0], key[1])] = a[i]
    out = {}
    for L in L_list:
        out[L] = {}
        for meth in methods:
            parts = [al[(feat, k, L)] for feat, k in METHODS[meth]]
            out[L][meth] = fuse_or(parts) if len(parts) > 1 else parts[0]
    return out


HB_TAUS = list(range(1, 16))


def calibrate_heartbeat(cal_alive, L_grid, p_loss, seed):
    raw = heartbeat_raw(cal_alive, p_loss, HB_TAUS, seed)
    al = apply_refractory(raw)
    N, T = cal_alive.shape[0], cal_alive.shape[1]
    rates = al[:, :, 20:].sum(axis=(1, 2)) / (N * (T - 20))
    tau = {}
    for L in L_grid:
        ok = [t for t, r in zip(HB_TAUS, rates) if r <= 1.0 / L]
        tau[L] = ok[0] if ok else HB_TAUS[-1]
    return tau, {t: float(r) for t, r in zip(HB_TAUS, rates)}


def heartbeat_alarms(alive, taus_by_L, p_loss, seed):
    taus = sorted(set(taus_by_L.values()))
    al = apply_refractory(heartbeat_raw(alive, p_loss, taus, seed))
    return {L: al[taus.index(t)] for L, t in taus_by_L.items()}


# =========================================================================
# EXPERIMENTS
# =========================================================================

def get_s1(cfg, args):
    if "s1" not in cfg["_state"]:
        n, T = cfg["s1_cal"]
        log(f"S1 calibration streams {n}x{T}")
        cal = simulate_dataset("S1_nominal", "S1_nominal", 0, T, n, 200000, topology=args.topology,
                               M=args.M, procs=args.procs, cache_dir=args.cache)
        L_all = sorted(set(cfg["L_grid"]) | set(cfg["int_L"]) | set(cfg["recal_L"]))
        calib = calibrate(cal, L_all)
        hb_tau, hb_rates = calibrate_heartbeat(cal["alive"], L_all, args.p_loss, seed=1)
        cfg["_state"]["s1"] = (cal, calib, hb_tau, hb_rates, L_all)
    return cfg["_state"]["s1"]


def exp_arl(cfg, args):
    cal, calib, hb_tau, hb_rates, _ = get_s1(cfg, args)
    L_grid = cfg["L_grid"]
    res = {"L_grid": L_grid, "kappa_S1": calib["kappa"],
           "cal_rates_S1": {f"{a}|k={b}|L={c}": v for (a, b, c), v in calib["cal_rate"].items()},
           "heartbeat": {"p_loss": args.p_loss, "tau_by_L": hb_tau, "cal_rate_by_tau": hb_rates},
           "validation": {"S1_nominal": {}, "S2_churn": {}}, "delays": {}}

    n, T = cfg["s1_val"]
    log(f"S1 validation streams {n}x{T}")
    val = add_c13z(simulate_dataset("S1_nominal", "S1_nominal", 0, T, n, 220000, topology=args.topology,
                                    M=args.M, procs=args.procs, cache_dir=args.cache), calib["z"])
    al = method_alarms(val, calib, L_grid)
    hb = heartbeat_alarms(val["alive"], {L: hb_tau[L] for L in L_grid}, args.p_loss, seed=2)
    for L in L_grid:
        res["validation"]["S1_nominal"][L] = {m: arl0_from_alarms(al[L][m]) for m in METHODS}
        res["validation"]["S1_nominal"][L]["Heartbeat"] = arl0_from_alarms(hb[L])
        tr = res["validation"]["S1_nominal"][L]["Tri-track @a/3"]
        log(f"  S1 L={L}: Tri-track ARL0={tr['arl0']:.0f} CI={tr['arl0_ci_garwood']}")
    del val, al

    # S2 calibration + validation (operating point on the churn regime, M2)
    n, T = cfg["s2_cal"]
    log(f"S2 calibration streams {n}x{T}")
    cal2 = simulate_dataset("S2_churn", "S2_churn", 0, T, n, 240000, topology=args.topology,
                            M=args.M, procs=args.procs, cache_dir=args.cache)
    L2 = sorted(set(L_grid) | set(cfg["recal_L"]))
    calib2 = calibrate(cal2, L2)
    cfg["_state"]["s2"] = calib2
    n, T = cfg["s2_val"]
    log(f"S2 validation streams {n}x{T}")
    val2 = add_c13z(simulate_dataset("S2_churn", "S2_churn", 0, T, n, 260000, topology=args.topology,
                                     M=args.M, procs=args.procs, cache_dir=args.cache), calib2["z"])
    al2 = method_alarms(val2, calib2, L_grid)
    for L in L_grid:
        res["validation"]["S2_churn"][L] = {m: arl0_from_alarms(al2[L][m]) for m in METHODS}
    res["kappa_S2"] = calib2["kappa"]
    del val2, al2

    # Change episodes
    for si, (scen, r1) in enumerate(list(S1_SCENARIOS.items()) + [("S2->S3", "S3_link_degradation")]):
        r0 = "S2_churn" if scen == "S2->S3" else "S1_nominal"
        cb = calib2 if scen == "S2->S3" else calib
        log(f"  change episodes {scen} ({cfg['n_change']} eps)")
        d = add_c13z(simulate_dataset(r0, r1, CT, T_CHANGE, cfg["n_change"], 300000 + 1000 * si,
                                      topology=args.topology, M=args.M, procs=args.procs,
                                      cache_dir=args.cache), cb["z"])
        al = method_alarms(d, cb, L_grid)
        res["delays"][scen] = {L: {m: delay_metrics(al[L][m], CT) for m in METHODS} for L in L_grid}
        if r0 == "S1_nominal":
            hb = heartbeat_alarms(d["alive"], {L: hb_tau[L] for L in L_grid}, args.p_loss, seed=10 + si)
            for L in L_grid:
                res["delays"][scen][L]["Heartbeat"] = delay_metrics(hb[L], CT)
    return res


def exp_intensity(cfg, args):
    cal, calib, hb_tau, _, _ = get_s1(cfg, args)
    Ls = cfg["int_L"]
    res = {"L": Ls, "grid": INTENSITY_GRID, "labels": INTENSITY_LABEL, "delays": {}}
    for fi, (reg, levels) in enumerate(INTENSITY_GRID.items()):
        res["delays"][reg] = {}
        for li, lev in enumerate(levels):
            log(f"  intensity {reg} = {lev}")
            d = add_c13z(simulate_dataset("S1_nominal", reg, CT, T_CHANGE, cfg["n_int"],
                                          400000 + 10000 * fi + 1000 * li, topology=args.topology,
                                          M=args.M, intensity=lev, procs=args.procs,
                                          cache_dir=args.cache), calib["z"])
            al = method_alarms(d, calib, Ls)
            hb = heartbeat_alarms(d["alive"], {L: hb_tau[L] for L in Ls}, args.p_loss, seed=100 + fi * 10 + li)
            res["delays"][reg][lev] = {
                L: {**{m: delay_metrics(al[L][m], CT) for m in METHODS},
                    "Heartbeat": delay_metrics(hb[L], CT)} for L in Ls
            }
    return res


def _recal_alarm_array(results, N, T):
    a = np.zeros((N, T), bool)
    for e, (al, _) in enumerate(results):
        a[e, al] = True
    return a


def exp_recal(cfg, args):
    cal, calib1, _, _, _ = get_s1(cfg, args)
    if "s2" not in cfg["_state"]:
        n, T = cfg["s2_cal"]
        log(f"S2 calibration streams {n}x{T}")
        cal2 = simulate_dataset("S2_churn", "S2_churn", 0, T, n, 240000, topology=args.topology,
                                M=args.M, procs=args.procs, cache_dir=args.cache)
        cfg["_state"]["s2"] = calibrate(cal2, sorted(set(cfg["recal_L"])))
    calib2 = cfg["_state"]["s2"]
    Ls, Ws = cfg["recal_L"], cfg["recal_windows"]
    log(f"  S2->S3 episodes ct={RECAL_CT} T={RECAL_T} ({cfg['n_recal']} eps)")
    d = simulate_dataset("S2_churn", "S3_link_degradation", RECAL_CT, RECAL_T, cfg["n_recal"], 500000,
                         topology=args.topology, M=args.M, procs=args.procs, cache_dir=args.cache)
    nl, Tl = cfg["recal_long"]
    log(f"  long S2 streams for online ARL0 {nl}x{Tl}")
    dl = simulate_dataset("S2_churn", "S2_churn", 0, Tl, nl, 520000, topology=args.topology,
                          M=args.M, procs=args.procs, cache_dir=args.cache)
    res = {"ct": RECAL_CT, "T": RECAL_T, "L": Ls, "windows": Ws, "variants": {}}
    meths = RECAL_METHODS
    oracle = method_alarms(d, calib2, Ls, methods=meths)
    oracle_l = method_alarms(dl, calib2, Ls, methods=meths)
    s1only = method_alarms(d, calib1, Ls, methods=meths)
    s1only_l = method_alarms(dl, calib1, Ls, methods=meths)
    for L in Ls:
        res["variants"][L] = {}
        for m in meths:
            parts = METHODS[m]
            v = {
                "offline_S2_calibration": {"change": delay_metrics(oracle[L][m], RECAL_CT),
                                           "arl0_S2": arl0_from_alarms(oracle_l[L][m])},
                "S1_thresholds_no_recal": {"change": delay_metrics(s1only[L][m], RECAL_CT),
                                           "arl0_S2": arl0_from_alarms(s1only_l[L][m])},
            }
            for W in Ws:
                Xs = [d[f] for f, _ in parts]
                kap = [calib1["kappa"][f] for f, _ in parts]
                hs = [calib1["th"][(f, k, L)] for f, k in parts]
                sds = [calib1["dev"][f][1] for f, _ in parts]
                out = run_online_recal_many(Xs, kap, hs, sds, W, procs=args.procs)
                arr = _recal_alarm_array(out, d["stats"].shape[0], RECAL_T)
                first_end = [r[1][0] if r[1] else None for r in out]
                post_adapt_fa = []
                for (al, ends) in out:
                    if ends:
                        post_adapt_fa.append(sum(1 for a in al if ends[0] < a < RECAL_CT))
                ch = delay_metrics(arr, RECAL_CT)
                ch["first_adaptation_end_mean"] = (float(np.mean([f for f in first_end if f is not None]))
                                                   if any(f is not None for f in first_end) else None)
                ch["episodes_adapted_before_ct"] = int(sum(1 for f in first_end if f is not None and f < RECAL_CT))
                ch["pre_change_false_alarms_after_adaptation"] = int(sum(post_adapt_fa))
                ch["pre_change_far_after_adaptation"] = float(
                    sum(post_adapt_fa) / max(sum(RECAL_CT - 1 - r[1][0] for r in out if r[1] and r[1][0] < RECAL_CT), 1))
                # long-run ARL0 after the first adaptation
                outl = run_online_recal_many([dl[f] for f, _ in parts], kap, hs, sds, W, procs=args.procs)
                counts, steps, blind = [], [], []
                for (al, ends) in outl:
                    if not ends:
                        continue
                    counts.append(sum(1 for a in al if a > ends[0]))
                    steps.append(Tl - 1 - ends[0])
                    blind.append(W * counts[-1] / max(steps[-1], 1))
                if counts:
                    from tritrack.simulator import arl0_confidence_intervals
                    ci = arl0_confidence_intervals(counts, steps, n_boot=2000)
                    arl = {"alarms": ci["alarms"], "active_steps": ci["active_steps"], "arl0": ci["arl0"],
                           "arl0_ci_garwood": ci["arl0_ci_garwood"],
                           "blind_time_fraction": float(np.mean(blind))}
                else:
                    arl = None
                v[f"online_recal_W{W}"] = {"change": ch, "arl0_S2_after_adaptation": arl}
            res["variants"][L][m] = v
            o = v["offline_S2_calibration"]["change"]
            log(f"    L={L} {m}: offline delay={o['mean_delay_censored']:.2f} | "
                + " | ".join(f"W{W} delay={v[f'online_recal_W{W}']['change']['mean_delay_censored']:.2f}"
                             for W in Ws))
    return res


def exp_trace(cfg, args):
    Ls = cfg["trace_L"]
    res = {"L": Ls, "ct": TRACE_CT, "T": TRACE_T}
    if args.trace_csv:
        res["source"] = {"type": "user_csv", "edges_csv": os.path.basename(args.trace_csv),
                         "nodes_csv": os.path.basename(args.trace_nodes_csv) if args.trace_nodes_csv else None}
        edges, nodes = load_edge_trace(args.trace_csv, args.trace_nodes_csv)
        B = args.trace_block
        Tn = len(edges)
        n_cal = int(0.4 * Tn) // B
        n_val = int(0.2 * Tn) // B
        start_f = (n_cal + n_val) * B
        blocks = lambda a, b: [trace_episode_features(edges[i:i + B], None if nodes is None else nodes[i:i + B])
                               for i in range(a, b, B)]
        cal_eps = blocks(0, n_cal * B)
        val_eps = blocks(n_cal * B, (n_cal + n_val) * B)
        cal = {k: np.stack([e[k] for e in cal_eps]) for k in ("stats", "ph", "spec")}
        val = {k: np.stack([e[k] for e in val_eps]) for k in ("stats", "ph", "spec")}
        fault_sets = {}
        for fi, fault in enumerate(TRACE_FAULTS):
            if fault == "telemetry_drift" and nodes is None:
                continue
            eps = []
            for j, i in enumerate(range(start_f, Tn - 2 * B + 1, 2 * B)):
                e2, n2 = inject_fault(edges[i:i + 2 * B], None if nodes is None else nodes[i:i + 2 * B],
                                      fault, B, seed=1000 * fi + j)
                eps.append(trace_episode_features(e2, n2))
            if eps:
                fault_sets[fault] = {k: np.stack([e[k] for e in eps]) for k in ("stats", "ph", "spec")}
        ct = B
    else:
        res["source"] = {"type": "random_waypoint_emulator", "n_nodes": 40, "radio": 0.25, "link_rel": 0.9}
        n, T = cfg["trace_cal"]
        log(f"  emulated trace calibration {n}x{T}")
        cal, m0 = emulated_trace_dataset(n, T, 600000)
        n, T = cfg["trace_val"]
        log(f"  emulated trace validation {n}x{T}")
        val, m0v = emulated_trace_dataset(n, T, 610000)
        res["M0_values"] = sorted(set(m0 + m0v))
        fault_sets = {}
        for fi, fault in enumerate(TRACE_FAULTS):
            log(f"  emulated trace fault {fault}")
            fault_sets[fault], _ = emulated_trace_dataset(cfg["n_trace_fault"], TRACE_T, 620000 + 1000 * fi,
                                                          fault=fault, t_fault=TRACE_CT)
        ct = TRACE_CT
        os.makedirs(args.output, exist_ok=True)
        e, nd = emulate_mobile_fog_trace(T=TRACE_T, seed=620000)
        e, nd = inject_fault(e, nd, "partition", TRACE_CT, seed=620007)
        write_trace_csv(e, nd, os.path.join(args.output, "example_trace_edges.csv"),
                        os.path.join(args.output, "example_trace_nodes.csv"))
    calib = calibrate(cal, Ls)
    add_c13z(val, calib["z"])
    al = method_alarms(val, calib, Ls)
    res["validation"] = {L: {m: arl0_from_alarms(al[L][m]) for m in METHODS} for L in Ls}
    res["delays"] = {}
    for fault, d in fault_sets.items():
        add_c13z(d, calib["z"])
        al = method_alarms(d, calib, Ls)
        res["delays"][fault] = {L: {m: delay_metrics(al[L][m], ct) for m in METHODS} for L in Ls}
    res["fault_ct"] = ct
    return res


# =========================================================================
# FIGURES AND SUMMARY
# =========================================================================

STYLE = {
    "CUSUM-T1": ("#1f77b4", "o"), "CUSUM-T2": ("#9467bd", "v"), "CUSUM-T3 (Spec)": ("#2ca02c", "s"),
    "OR(T1,T3) @a/2": ("#ff7f0e", "D"), "Tri-track @a/3": ("#d62728", "*"),
    "Concat-z(T1+T3)": ("#7f7f7f", "x"), "Heartbeat": ("#000000", "^"),
}


def fig_arl(res, out):
    scens = list(res["delays"].keys())
    ncol = 4
    nrow = int(np.ceil(len(scens) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 3.0 * nrow), squeeze=False)
    for ax, scen in zip(axes.flat, scens):
        regime = "S2_churn" if scen == "S2->S3" else "S1_nominal"
        for m in list(METHODS) + ["Heartbeat"]:
            xs, ys = [], []
            for L in res["L_grid"]:
                dl = res["delays"][scen][str(L)].get(m)
                v = res["validation"][regime][str(L)].get(m)
                if dl is None or v is None or v["arl0"] is None:
                    continue
                xs.append(v["arl0"])
                ys.append(dl["mean_delay_censored"])
            if xs:
                c, mk = STYLE[m]
                ax.plot(xs, ys, marker=mk, color=c, lw=1.2, ms=4, label=m)
        ax.set_xscale("log")
        ax.set_title(scen + (" (offline S2 cal.)" if scen == "S2->S3" else ""), fontsize=9)
        ax.set_xlabel("measured ARL$_0$ (steps)")
        ax.set_ylabel("mean delay (steps, cens. 200)")
        ax.grid(alpha=0.3, which="both")
    for ax in list(axes.flat)[len(scens):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_delay_vs_arl0.pdf"))
    fig.savefig(os.path.join(out, "fig_delay_vs_arl0.png"), dpi=150)
    plt.close(fig)


def fig_intensity(res, out):
    regs = list(res["delays"].keys())
    Ls = res["L"]
    fig, axes = plt.subplots(len(Ls), len(regs), figsize=(3.0 * len(regs), 2.8 * len(Ls)), squeeze=False)
    for li, L in enumerate(Ls):
        for ri, reg in enumerate(regs):
            ax = axes[li, ri]
            levels = list(res["delays"][reg].keys())
            for m in list(METHODS) + ["Heartbeat"]:
                ys = [res["delays"][reg][lev][str(L)][m]["mean_delay_censored"] for lev in levels]
                c, mk = STYLE[m]
                ax.plot([float(x) for x in levels], ys, marker=mk, color=c, lw=1.2, ms=4, label=m)
            ax.set_xscale("log")
            ax.set_title(f"{reg}, ARL0 target {L}", fontsize=8)
            ax.set_xlabel(res["labels"][reg], fontsize=7)
            ax.set_ylabel("mean delay (cens. 200)", fontsize=7)
            ax.grid(alpha=0.3, which="both")
    axes[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_delay_vs_intensity.pdf"))
    fig.savefig(os.path.join(out, "fig_delay_vs_intensity.png"), dpi=150)
    plt.close(fig)


def fmt(x, nd=2):
    if x is None:
        return "—"
    if isinstance(x, float) and not np.isfinite(x):
        return "inf"
    return f"{x:.{nd}f}"


def fmt_ci(ci, nd=0):
    if ci is None:
        return "—"
    lo, hi = ci
    return f"[{fmt(lo, nd)}, {fmt(hi, nd) if hi is not None else 'inf'}]"


def write_summary(results, out, cfg):
    L_ = []
    p = L_.append
    meta = results["metadata"]
    p("# Revision experiments — summary (generated)\n")
    p(f"Preset `{meta['preset']}`, topology `{meta['topology']}`, M={meta['M']}, "
      f"heartbeat loss p={meta['p_loss']}. Numbers below are copied from results.json.\n")
    p("Reading notes: a detection is the first alarm at or after the change; `miss` = no alarm within the "
      "post-change horizon, counted at the horizon in the censored mean. Any alarm counts, including chance "
      "alarms: a detector with ARL0 = L raises at least one chance alarm within H steps with probability "
      "about 1 - exp(-H/L) (about 63 % for H = L = 200), so delays near the horizon with large miss rates "
      "mean that the fault is essentially not detected. The heartbeat detector only sees node liveness; "
      "its columns for link, reconfiguration, rewiring and drift faults are chance alarms. Track 1 reads "
      "ground-truth liveness (no heartbeat loss), which favours the graph detectors against the heartbeat "
      "baseline on node faults.\n")
    if "arl" in results:
        r = results["arl"]
        p("## M1/M2 — ARL0 validation (independent streams)\n")
        for reg in ("S1_nominal", "S2_churn"):
            p(f"### {reg}\n")
            p("| ARL0 target | " + " | ".join(r["validation"][reg][str(r["L_grid"][0])].keys()) + " |")
            p("|---|" + "---|" * len(r["validation"][reg][str(r["L_grid"][0])]))
            for L in r["L_grid"]:
                row = r["validation"][reg][str(L)]
                p(f"| {L} | " + " | ".join(f"{fmt(v['arl0'],0)} {fmt_ci(v['arl0_ci_garwood'])}"
                                            for v in row.values()) + " |")
            p("")
        p("Wall-clock equivalent of the Tri-track S1 ARL0 (examples, the step length is not fixed by the simulator):\n")
        p("| ARL0 target | measured ARL0 (steps) | at 25 ms/step | at 1 s/step |")
        p("|---|---|---|---|")
        for L in r["L_grid"]:
            a = r["validation"]["S1_nominal"][str(L)]["Tri-track @a/3"]["arl0"]
            if a is not None:
                p(f"| {L} | {a:.0f} | {a*0.025:.1f} s | {a/60:.1f} min |")
        p("")
        p("## M1 — Mean detection delay (steps, censored at 200 post-change steps) vs ARL0 target\n")
        for scen, byL in r["delays"].items():
            meths = list(byL[str(r["L_grid"][0])].keys())
            p(f"### {scen}\n")
            p("| ARL0 target | " + " | ".join(meths) + " |")
            p("|---|" + "---|" * len(meths))
            for L in r["L_grid"]:
                p(f"| {L} | " + " | ".join(
                    f"{fmt(byL[str(L)][m]['mean_delay_censored'])} (miss {fmt(100*byL[str(L)][m]['miss_rate'],0)}%)"
                    for m in meths) + " |")
            p("")
    if "intensity" in results:
        r = results["intensity"]
        p("## M3 — Mean delay vs fault intensity (steps, censored at 200)\n")
        for L in r["L"]:
            p(f"### ARL0 target {L}\n")
            for reg, byLev in r["delays"].items():
                meths = list(next(iter(byLev.values()))[str(L)].keys())
                p(f"**{reg}** ({r['labels'][reg]})\n")
                p("| intensity | " + " | ".join(meths) + " |")
                p("|---|" + "---|" * len(meths))
                for lev, byL in byLev.items():
                    p(f"| {lev} | " + " | ".join(
                        f"{fmt(byL[str(L)][m]['mean_delay_censored'])} (miss {fmt(100*byL[str(L)][m]['miss_rate'],0)}%)"
                        for m in meths) + " |")
                p("")
    if "recal" in results:
        r = results["recal"]
        p(f"## M5 — S2->S3 with online re-calibration (ct={r['ct']}, 200 post-change steps)\n")
        p("Offline S2 calibration = paper protocol (thresholds fitted on held-out S2 streams). "
          "S1 thresholds = no knowledge of S2. Online W = re-calibration after each alarm with a W-step blind window.\n")
        for L in r["L"]:
            p(f"### ARL0 target {L}\n")
            p("| method | variant | mean delay | miss | pre-change FA (after adaptation) | ARL0 on S2 [Garwood 95%] |")
            p("|---|---|---|---|---|---|")
            for m, vs in r["variants"][str(L)].items():
                for vn, v in vs.items():
                    ch = v["change"]
                    arl = v.get("arl0_S2") or v.get("arl0_S2_after_adaptation")
                    fa = ch.get("pre_change_false_alarms_after_adaptation", ch["pre_change_false_alarms"])
                    p(f"| {m} | {vn} | {fmt(ch['mean_delay_censored'])} | {fmt(100*ch['miss_rate'],0)}% | {fa} | "
                      + (f"no alarm in {arl['active_steps']} steps, > {fmt(arl['arl0_lower_bound_garwood'],0)} |"
                         if arl and arl.get("arl0_censored") else
                         f"{fmt(arl['arl0'],0) if arl else '—'} {fmt_ci(arl['arl0_ci_garwood']) if arl else ''} |"))
            p("")
    if "trace" in results:
        r = results["trace"]
        p(f"## M4 — Trace-driven evaluation ({r['source']['type']}; fault at step {r['fault_ct']}, "
          f"delays censored at {r['T'] - r['ct'] if r['source']['type'] != 'user_csv' else r['fault_ct']} steps)\n")
        for L in r["L"]:
            p(f"### ARL0 target {L}\n")
            p("| method | measured ARL0 [Garwood 95%] | " + " | ".join(r["delays"].keys()) + " |")
            p("|---|---|" + "---|" * len(r["delays"]))
            for m in METHODS:
                v = r["validation"][str(L)][m]
                p(f"| {m} | {fmt(v['arl0'],0)} {fmt_ci(v['arl0_ci_garwood'])} | " + " | ".join(
                    f"{fmt(r['delays'][f][str(L)][m]['mean_delay_censored'])} (miss {fmt(100*r['delays'][f][str(L)][m]['miss_rate'],0)}%)"
                    for f in r["delays"]) + " |")
            p("")
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L_))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default="full")
    ap.add_argument("--experiments", nargs="+", default=["arl", "intensity", "recal", "trace"],
                    choices=["arl", "intensity", "recal", "trace"])
    ap.add_argument("--output", default="results/calibrated_detection")
    ap.add_argument("--cache", default=None, help="directory for cached feature streams (.npz)")
    ap.add_argument("--topology", default="paper", choices=["paper", "tiered", "geometric", "scale_free"])
    ap.add_argument("--M", type=int, default=32)
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--p-loss", type=float, default=0.05, help="heartbeat message loss probability")
    ap.add_argument("--L-grid", type=int, nargs="+", default=None)
    ap.add_argument("--s1-cal", type=int, nargs=2, default=None, metavar=("N", "T"))
    ap.add_argument("--s1-val", type=int, nargs=2, default=None, metavar=("N", "T"))
    ap.add_argument("--trace-csv", default=None)
    ap.add_argument("--trace-nodes-csv", default=None)
    ap.add_argument("--trace-block", type=int, default=200)
    ap.add_argument("--from-json", default=None, help="only redraw figures and summary from a results JSON")
    args = ap.parse_args()

    if args.from_json:
        with open(args.from_json, "r", encoding="utf-8") as f:
            results = json.load(f)
        os.makedirs(args.output, exist_ok=True)
        if "arl" in results:
            fig_arl(results["arl"], args.output)
        if "intensity" in results:
            fig_intensity(results["intensity"], args.output)
        write_summary(results, args.output, None)
        return

    cfg = dict(PRESETS[args.preset])
    if args.L_grid:
        cfg["L_grid"] = sorted(args.L_grid)
    if args.s1_cal:
        cfg["s1_cal"] = tuple(args.s1_cal)
    if args.s1_val:
        cfg["s1_val"] = tuple(args.s1_val)
    cfg["_state"] = {}
    os.makedirs(args.output, exist_ok=True)
    t0 = time.time()
    results = {"metadata": {
        "preset": args.preset, "topology": args.topology, "M": args.M, "p_loss": args.p_loss,
        "platform": platform.platform(), "has_tda": HAS_TDA,
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "change_protocol": {"ct": CT, "T": T_CHANGE, "warmup": 20, "refractory": 10},
    }}
    fn = {"arl": exp_arl, "intensity": exp_intensity, "recal": exp_recal, "trace": exp_trace}
    for name in ["arl", "intensity", "recal", "trace"]:
        if name in args.experiments:
            log(f"=== experiment {name} ===")
            t1 = time.time()
            results[name] = fn[name](cfg, args)
            results["metadata"][f"runtime_{name}_min"] = (time.time() - t1) / 60.0
            with open(os.path.join(args.output, "results.json"), "w", encoding="utf-8") as f:
                json.dump(to_jsonable(results), f, indent=1)
    results["metadata"]["runtime_total_min"] = (time.time() - t0) / 60.0
    results = to_jsonable(results)
    with open(os.path.join(args.output, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    if "arl" in results:
        fig_arl(results["arl"], args.output)
    if "intensity" in results:
        fig_intensity(results["intensity"], args.output)
    write_summary(results, args.output, cfg)
    log(f"done in {(time.time()-t0)/60:.1f} min -> {args.output}")


if __name__ == "__main__":
    main()
