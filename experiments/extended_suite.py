"""
experiments/extended_suite.py
=============================
Extended suite (release v2): multi-topology validation integrating the best of
both experimental pipelines for:
  "Symmetric Tri-Track Structural Regime Detection and Fault Attribution for
   Non-Stationary Fog-Cloud-Edge Topologies in Industry 4.0"

What this unified script evaluates (without modifying any v1 *_clean.py files):
  1. High-Statistics Calibration & Independent ARL0 with 95% CIs on BOTH S1 and S2:
     - Default: n_cal=200 x 200 (36,000 active cal steps), n_val=100 x 1,000
       (98,000 active val steps) -> exact Garwood Poisson & episode-bootstrap CIs.
     - `--full-196k`: n_cal=600 x 200, n_val=200 x 1,000 (196,000 active steps
       per regime, matching ultra-tight ~700-990 alarm CIs).
  2. Four Topology Families:
     - `paper` (Erdos-Renyi), `tiered` (3-tier Cloud-Fog-Edge),
       `geometric` (2D spatial wireless Fog), `scale_free` (Barabasi-Albert).
  3. Full 12-Method Ablation:
     - Single tracks: CUSUM-T1, CUSUM-T2 (PH), CUSUM-T3 (Spec)
     - Pairwise OR:   OR(T1,T3) @a/2, OR(T1,T2) @a/2, OR(T2,T3) @a/2
     - Tri-track OR:  Tri-track @a/3, Tri-track skew (a/4,a/4,a/2)
     - Concatenation: Concat(T1+T3), Concat(T1+T2+T3),
                      Concat-z(T1+T3), Concat-z(T1+T2+T3)
     Includes multi-track confirmation rates (>= 2 tracks) & Bonferroni-corrected
     paired sign-flip permutation tests.
  4. Non-Trivially Separable Faults & H0-Calibrated 4-Class Multi-Label Attribution:
     - Core 5 transitions (S1->S2/S3/S4/S5, S2->S3) + 3 stress transitions
       (S1->S6 compound churn+link, S1->S7 iso-density rewiring, S1->S8 telemetry drift).
     - Compares v1 (3-way structural rule) vs v2 (H0-calibrated 4-class multi-label).
  5. Decoupled Attribution & Concrete Fog Task-Queue SLA Benchmark:
     - Attaches the exact same causal attributor to CUSUM-T1, CUSUM-T3 (Spec),
       OR(T1,T3) @a/2, and Tri-track @a/3 alongside Static / Scalar-Agg / Scalar-Con,
       measuring BOTH cost-matrix regret AND real Fog task-queue SLA violation rate (%).
  6. External Real-World CSV Trace Replay (`--trace-csv`):
     - Replays any public temporal edge CSV (`step,u,v`) directly through the
       tri-track pipeline.

Usage:
  Fast 4-topology verification (~2 min):
      python -m experiments.extended_suite --quick
  Standard publication run (all 4 families, 10 seeds x 10 reps):
      python -m experiments.extended_suite --output results/extended_suite
  Ultra-high-statistics 196k ARL0 run:
      python -m experiments.extended_suite --full-196k --output results_unified_196k
  External CSV trace replay:
      python -m experiments.extended_suite --trace-csv trace_edges.csv --trace-cal-steps 80
"""

import argparse
import json
import os
import platform
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tritrack.simulator import (
    HAS_TDA,
    TOPOLOGY_FAMILIES,
    FogGraphGenerator,
    RealTraceGraphStream,
    compute_graph_stats,
    compute_multilabel_metrics,
    compute_ph_signature,
    compute_spectral_signature,
    compute_worst_case,
    hierarchical_bootstrap_ci,
    metrics_from_alarms,
    paired_permutation_pvalue,
)
from tritrack.baselines import (
    MULTILABEL_CLASSES,
    SCENARIO_TRUE_MULTILABEL,
    SCENARIO_TRUE_STRUCTURAL,
    CUSUMDetector,
    ConcatCUSUMWrapper,
    MultiTrackFusion,
    calibrate_cusum_kappa,
    calibrate_threshold_empirical,
    estimate_wrapper_arl0_with_ci,
    evaluate_downstream_policies,
    fit_attribution_h0_params,
)


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


CORE_SCENARIOS = {
    "S1->S2": ("S1_nominal", "S2_churn", 60, 100),
    "S1->S3": ("S1_nominal", "S3_link_degradation", 60, 100),
    "S1->S4": ("S1_nominal", "S4_cascading", 60, 100),
    "S1->S5": ("S1_nominal", "S5_reconfig", 60, 100),
    "S2->S3": ("S2_churn", "S3_link_degradation", 60, 100),
}

STRESS_SCENARIOS = {
    "S1->S6": ("S1_nominal", "S6_compound_churn_link", 60, 100),
    "S1->S7": ("S1_nominal", "S7_isodensity_rewiring", 60, 100),
    "S1->S8": ("S1_nominal", "S8_telemetry_drift", 60, 100),
}

ALL_12_METHODS = [
    "CUSUM-T1",
    "CUSUM-T2",
    "CUSUM-T3 (Spec)",
    "OR(T1,T3) @a/2",
    "OR(T1,T2) @a/2",
    "OR(T2,T3) @a/2",
    "Tri-track @a/3",
    "Tri-track skew (a/4,a/4,a/2)",
    "Concat(T1+T3)",
    "Concat(T1+T2+T3)",
    "Concat-z(T1+T3)",
    "Concat-z(T1+T2+T3)",
]

OR_CONFIRM_METHODS = [
    "OR(T1,T3) @a/2",
    "OR(T1,T2) @a/2",
    "OR(T2,T3) @a/2",
    "Tri-track @a/3",
    "Tri-track skew (a/4,a/4,a/2)",
]

DECOUPLED_ATTR_METHODS = [
    "CUSUM-T1",
    "CUSUM-T3 (Spec)",
    "OR(T1,T3) @a/2",
    "Tri-track @a/3",
]

POLICY_NAMES = (
    ["Static-PreRegime", "Scalar-Aggressive", "Scalar-Conservative"]
    + [f"Attributed-{m}" for m in DECOUPLED_ATTR_METHODS]
)


# =========================================================================
# 1. STATIONARY STREAM PRECOMPUTATION & CALIBRATION
# =========================================================================

def burn_in_generator(gen, regime, burn_in=30):
    if regime != "S1_nominal" and burn_in > 0:
        for tb in range(burn_in):
            gen.step(regime, -burn_in + tb)


def generate_stationary_streams(
    regime, n_eps, T, M=32, topology_mode="paper", seed_base=50000, k_spec=10
):
    streams = {"stats": [], "ph": [], "spec": []}
    for ep in range(n_eps):
        gen = FogGraphGenerator(
            M, topology_mode=topology_mode, seed=seed_base + ep
        )
        burn_in_generator(gen, regime)
        s_seq, p_seq, sp_seq = [], [], []
        for t in range(T):
            A, X = gen.step(regime, t)
            s_seq.append(compute_graph_stats(A, X, M0=M))
            p_seq.append(compute_ph_signature(A, X, max_dim=1)["features"])
            sp_seq.append(
                compute_spectral_signature(A, k=k_spec, normalized=True)
            )
        streams["stats"].append(s_seq)
        streams["ph"].append(p_seq)
        streams["spec"].append(sp_seq)
    return streams


def _concat_stream_list(streams, tracks, mean_h0=None, std_h0=None):
    key_map = {"Track1": "stats", "Track2": "ph", "Track3": "spec"}
    n_eps = len(streams["stats"])
    out = []
    sd_safe = None if std_h0 is None else np.maximum(std_h0, 1e-2)
    for ep in range(n_eps):
        T = len(streams["stats"][ep])
        seq = []
        for t in range(T):
            vec = np.concatenate(
                [streams[key_map[k]][ep][t] for k in tracks]
            ).astype(np.float32)
            if mean_h0 is not None and sd_safe is not None:
                vec = (vec - mean_h0) / sd_safe
            seq.append(vec)
        out.append(seq)
    return out


def calibrate_family_regime(
    regime,
    n_cal,
    T_cal,
    M,
    target_alpha,
    topology_mode,
    seed_base,
    k_spec=10,
):
    """High-statistics calibration for all 12 ablation methods on one regime."""
    t0 = time.time()
    streams = generate_stationary_streams(
        regime,
        n_cal,
        T_cal,
        M=M,
        topology_mode=topology_mode,
        seed_base=seed_base,
        k_spec=k_spec,
    )

    k_t1 = calibrate_cusum_kappa(streams["stats"], alpha=0.05, warmup=10)
    k_t2 = calibrate_cusum_kappa(streams["ph"], alpha=0.05, warmup=10)
    k_t3 = calibrate_cusum_kappa(streams["spec"], alpha=0.05, warmup=10)
    h0_attr = fit_attribution_h0_params(
        streams["stats"], streams["spec"], window=10, warmup=25
    )

    # Raw & z-scored concatenation streams
    c13_raw = _concat_stream_list(streams, ("Track1", "Track3"))
    c123_raw = _concat_stream_list(streams, ("Track1", "Track2", "Track3"))

    flat13 = np.vstack([np.asarray(seq) for seq in c13_raw])
    mu13, sd13 = flat13.mean(axis=0).astype(np.float32), np.maximum(flat13.std(axis=0), 1e-2).astype(np.float32)
    flat123 = np.vstack([np.asarray(seq) for seq in c123_raw])
    mu123, sd123 = flat123.mean(axis=0).astype(np.float32), np.maximum(flat123.std(axis=0), 1e-2).astype(np.float32)

    c13_z = _concat_stream_list(streams, ("Track1", "Track3"), mu13, sd13)
    c123_z = _concat_stream_list(streams, ("Track1", "Track2", "Track3"), mu123, sd123)

    k_c13 = calibrate_cusum_kappa(c13_raw, alpha=0.05, warmup=10)
    k_c123 = calibrate_cusum_kappa(c123_raw, alpha=0.05, warmup=10)
    k_c13z = calibrate_cusum_kappa(c13_z, alpha=0.05, warmup=10)
    k_c123z = calibrate_cusum_kappa(c123_z, alpha=0.05, warmup=10)

    cfg = {
        "regime": regime,
        "topology_mode": topology_mode,
        "kappas": {
            "T1": k_t1,
            "T2": k_t2,
            "T3": k_t3,
            "C13": k_c13,
            "C123": k_c123,
            "C13z": k_c13z,
            "C123z": k_c123z,
        },
        "zstats": {
            "C13": (mu13, sd13),
            "C123": (mu123, sd123),
        },
        "h0_attr": h0_attr,
        "thresholds": {},
        "cal_alarms": {},
    }

    # Calibrate single-track thresholds at alpha, alpha/2, alpha/3, alpha/4
    specs = [
        ("T1_a1", streams["stats"], k_t1, 1e-3, 5.0, target_alpha),
        ("T2_a1", streams["ph"], k_t2, 1e-3, 25.0, target_alpha),
        ("T3_a1", streams["spec"], k_t3, 1e-3, 5.0, target_alpha),
        ("T1_a2", streams["stats"], k_t1, 1e-3, 5.0, target_alpha / 2.0),
        ("T2_a2", streams["ph"], k_t2, 1e-3, 25.0, target_alpha / 2.0),
        ("T3_a2", streams["spec"], k_t3, 1e-3, 5.0, target_alpha / 2.0),
        ("T1_a3", streams["stats"], k_t1, 1e-3, 5.0, target_alpha / 3.0),
        ("T2_a3", streams["ph"], k_t2, 1e-3, 25.0, target_alpha / 3.0),
        ("T3_a3", streams["spec"], k_t3, 1e-3, 5.0, target_alpha / 3.0),
        ("T1_a4", streams["stats"], k_t1, 1e-3, 5.0, target_alpha / 4.0),
        ("T2_a4", streams["ph"], k_t2, 1e-3, 25.0, target_alpha / 4.0),
        ("C13_a1", c13_raw, k_c13, 1e-3, 10.0, target_alpha),
        ("C123_a1", c123_raw, k_c123, 1e-3, 30.0, target_alpha),
        ("C13z_a1", c13_z, k_c13z, 1e-3, 20.0, target_alpha),
        ("C123z_a1", c123_z, k_c123z, 1e-3, 25.0, target_alpha),
    ]

    for key, s_list, kap, lo, hi, ta in specs:
        th, a_ach, k_obs, N_tot = calibrate_threshold_empirical(
            lambda h_, k_=kap: CUSUMDetector(kappa=k_, threshold=h_, alpha=0.05, warmup=20),
            s_list,
            target_alpha=ta,
            warmup=20,
            lo=lo,
            hi=hi,
            max_hi=1e4,
        )
        cfg["thresholds"][key] = th
        cfg["cal_alarms"][key] = {"alarms": k_obs, "active_steps": N_tot, "alpha": a_ach}

    print(
        f"  [Cal {topology_mode}:{regime}] {n_cal}x{T_cal} ({n_cal*(T_cal-20):,} active steps) "
        f"in {time.time()-t0:.1f}s | T1/T2/T3 @a/3 alarms="
        f"{cfg['cal_alarms']['T1_a3']['alarms']}/"
        f"{cfg['cal_alarms']['T2_a3']['alarms']}/"
        f"{cfg['cal_alarms']['T3_a3']['alarms']}"
    )
    return cfg


def build_all_12_models(cfg):
    th = cfg["thresholds"]
    kp = cfg["kappas"]
    mu13, sd13 = cfg["zstats"]["C13"]
    mu123, sd123 = cfg["zstats"]["C123"]
    h0 = cfg["h0_attr"]

    def _c(k, h):
        return CUSUMDetector(kappa=k, threshold=h, alpha=0.05, warmup=20)

    return {
        "CUSUM-T1": MultiTrackFusion({"Track1": _c(kp["T1"], th["T1_a1"])}, h0_attr_params=h0),
        "CUSUM-T2": MultiTrackFusion({"Track2": _c(kp["T2"], th["T2_a1"])}, h0_attr_params=h0),
        "CUSUM-T3 (Spec)": MultiTrackFusion({"Track3": _c(kp["T3"], th["T3_a1"])}, h0_attr_params=h0),
        "OR(T1,T3) @a/2": MultiTrackFusion(
            {"Track1": _c(kp["T1"], th["T1_a2"]), "Track3": _c(kp["T3"], th["T3_a2"])},
            h0_attr_params=h0,
        ),
        "OR(T1,T2) @a/2": MultiTrackFusion(
            {"Track1": _c(kp["T1"], th["T1_a2"]), "Track2": _c(kp["T2"], th["T2_a2"])},
            h0_attr_params=h0,
        ),
        "OR(T2,T3) @a/2": MultiTrackFusion(
            {"Track2": _c(kp["T2"], th["T2_a2"]), "Track3": _c(kp["T3"], th["T3_a2"])},
            h0_attr_params=h0,
        ),
        "Tri-track @a/3": MultiTrackFusion(
            {
                "Track1": _c(kp["T1"], th["T1_a3"]),
                "Track2": _c(kp["T2"], th["T2_a3"]),
                "Track3": _c(kp["T3"], th["T3_a3"]),
            },
            h0_attr_params=h0,
        ),
        "Tri-track skew (a/4,a/4,a/2)": MultiTrackFusion(
            {
                "Track1": _c(kp["T1"], th["T1_a4"]),
                "Track2": _c(kp["T2"], th["T2_a4"]),
                "Track3": _c(kp["T3"], th["T3_a2"]),
            },
            h0_attr_params=h0,
        ),
        "Concat(T1+T3)": ConcatCUSUMWrapper(
            ("Track1", "Track3"), kp["C13"], th["C13_a1"], h0_attr_params=h0
        ),
        "Concat(T1+T2+T3)": ConcatCUSUMWrapper(
            ("Track1", "Track2", "Track3"), kp["C123"], th["C123_a1"], h0_attr_params=h0
        ),
        "Concat-z(T1+T3)": ConcatCUSUMWrapper(
            ("Track1", "Track3"), kp["C13z"], th["C13z_a1"], mu13, sd13, h0_attr_params=h0
        ),
        "Concat-z(T1+T2+T3)": ConcatCUSUMWrapper(
            ("Track1", "Track2", "Track3"), kp["C123z"], th["C123z_a1"], mu123, sd123, h0_attr_params=h0
        ),
    }


# =========================================================================
# 2. EPISODE RUNNER & FAMILY EVALUATION
# =========================================================================

def run_episode(
    scen_name,
    r0,
    r1,
    ct,
    T,
    cfg,
    M=32,
    topology_mode="paper",
    seed=0,
    k_spec=10,
    run_queue_sim=True,
):
    gen = FogGraphGenerator(M, topology_mode=topology_mode, seed=seed)
    burn_in_generator(gen, r0)
    regime_at = [r0] * ct + [r1] * (T - ct)
    models = build_all_12_models(cfg)
    graph_seq = [] if run_queue_sim else None

    for t in range(T):
        A, X = gen.step(regime_at[t], t)
        if run_queue_sim:
            graph_seq.append((A, X))
        stats_vec = compute_graph_stats(A, X, M0=M)
        ph_vec = compute_ph_signature(A, X, max_dim=1)["features"]
        spec_vec = compute_spectral_signature(A, k=k_spec, normalized=True)
        for m in ALL_12_METHODS:
            models[m].step(stats_vec, ph_vec, spec_vec, t)

    for m in ALL_12_METHODS:
        models[m].finalize()

    alarms = {m: list(models[m].alarms) for m in ALL_12_METHODS}
    first_events = {}
    for m in ALL_12_METHODS:
        post = [ev for ev in models[m].events if ev["t"] >= ct]
        first_events[m] = post[0] if post else None

    sched = evaluate_downstream_policies(
        regime_at=regime_at,
        scalar_spec_alarms=alarms["CUSUM-T3 (Spec)"],
        attributed_models_events={m: models[m].events for m in DECOUPLED_ATTR_METHODS},
        graph_seq=graph_seq,
        queue_seed=seed + 9999,
        use_multilabel=False,
    )
    return {"alarms": alarms, "first_events": first_events, "sched": sched}


def evaluate_family(
    fam,
    M,
    n_seeds,
    n_reps,
    n_cal,
    T_cal,
    n_val,
    T_val,
    target_alpha,
    censor_mode,
    n_perm,
):
    print("\n" + "=" * 78)
    print(f"[FAMILY: {fam.upper()}] M={M} | seeds={n_seeds}x{n_reps} | censor={censor_mode}")
    print("=" * 78)

    fam_offset = TOPOLOGY_FAMILIES.index(fam) * 10000
    cfg_s1 = calibrate_family_regime(
        "S1_nominal", n_cal, T_cal, M, target_alpha, fam, seed_base=50000 + fam_offset
    )
    cfg_s2 = calibrate_family_regime(
        "S2_churn", n_cal, T_cal, M, target_alpha, fam, seed_base=60000 + fam_offset
    )

    # Independent ARL0 validation on BOTH S1_nominal and S2_churn
    cal_val = {"S1_nominal": {}, "S2_churn": {}}
    for reg_name, cfg_r, sbase in [
        ("S1_nominal", cfg_s1, 70000 + fam_offset),
        ("S2_churn", cfg_s2, 80000 + fam_offset),
    ]:
        val_streams = generate_stationary_streams(
            reg_name, n_val, T_val, M=M, topology_mode=fam, seed_base=sbase
        )
        print(f"  [Independent ARL0 Validation {fam}:{reg_name} ({n_val*(T_val-20):,} active steps)]")
        for m in ALL_12_METHODS:
            arl_r = estimate_wrapper_arl0_with_ci(
                lambda m_=m, c_=cfg_r: build_all_12_models(c_)[m_],
                val_streams,
                warmup=20,
            )
            cal_val[reg_name][m] = arl_r
            if m in ("CUSUM-T1", "CUSUM-T2", "CUSUM-T3 (Spec)", "OR(T1,T3) @a/2", "Tri-track @a/3", "Concat-z(T1+T3)"):
                g = arl_r["arl0_ci_garwood"]
                b = arl_r["arl0_ci_boot"]
                gs = f"[{g[0]:.1f}, {g[1]:.1f}]" if g[1] is not None else f"[{g[0]:.1f}, inf]"
                bs = f"[{b[0]:.1f}, {b[1]:.1f}]" if (b[0] is not None and b[1] is not None) else "[cens]"
                print(
                    f"    {m:<18} alarms={arl_r['alarms']:>4d} | ARL0={arl_r['arl0']:>6.1f} "
                    f"| Garwood95={gs} | Boot95={bs}"
                )

    all_scens = {}
    all_scens.update(CORE_SCENARIOS)
    all_scens.update(STRESS_SCENARIOS)

    fam_out = {
        "calibration_validation": cal_val,
        "h0_attr_params_s1": cfg_s1["h0_attr"],
        "scenarios": {},
        "confirmation": {},
        "attribution": {},
        "downstream": {},
        "core_5scen_mean_delay": {},
        "all_8scen_mean_delay": {},
        "core_5scen_mean_regret": {},
        "core_5scen_mean_sla": {},
        "significance_delay": {},
    }

    delays_flat_all = {s: {m: [] for m in ALL_12_METHODS} for s in all_scens}
    attr_records = {
        m: {"y_true_ml": [], "y_pred_ml": [], "y_pred_v1": []}
        for m in DECOUPLED_ATTR_METHODS
    }

    for scen, (r0, r1, ct, T) in all_scens.items():
        cfg = cfg_s1 if r0 == "S1_nominal" else cfg_s2
        censor_val = (T - ct) if censor_mode == "horizon" else T
        true_struct = SCENARIO_TRUE_STRUCTURAL[scen]
        true_ml = SCENARIO_TRUE_MULTILABEL[scen]

        delays_by_seed = {m: [] for m in ALL_12_METHODS}
        fa_by_seed = {m: [] for m in ALL_12_METHODS}
        act_by_seed = {m: [] for m in ALL_12_METHODS}
        mis_by_seed = {m: [] for m in ALL_12_METHODS}

        conf_tally = {m: {"n_total": 0, "n_confirmed": 0, "lats": []} for m in OR_CONFIRM_METHODS}
        scen_attr = {m: {"n": 0, "v1_correct": 0, "ml_exact": 0} for m in DECOUPLED_ATTR_METHODS}
        regret_by_seed = {p: [] for p in POLICY_NAMES}
        sla_by_seed = {p: [] for p in POLICY_NAMES}
        lat_by_seed = {p: [] for p in POLICY_NAMES}

        for s in range(n_seeds):
            s_del = {m: [] for m in ALL_12_METHODS}
            s_fa = {m: [] for m in ALL_12_METHODS}
            s_act = {m: [] for m in ALL_12_METHODS}
            s_mis = {m: [] for m in ALL_12_METHODS}
            s_reg = {p: [] for p in POLICY_NAMES}
            s_sla = {p: [] for p in POLICY_NAMES}
            s_lat = {p: [] for p in POLICY_NAMES}

            for r in range(n_reps):
                ep_seed = 1000 + s * 100 + r
                out = run_episode(
                    scen, r0, r1, ct, T, cfg, M=M, topology_mode=fam, seed=ep_seed
                )

                for m in ALL_12_METHODS:
                    met = metrics_from_alarms(
                        out["alarms"][m], ct, T, warmup=20, censor_mode=censor_mode
                    )
                    s_del[m].append(met["delay"])
                    s_fa[m].append(met["fa"])
                    s_act[m].append(met["active_pre_steps"])
                    s_mis[m].append(met["missed"])

                for m in OR_CONFIRM_METHODS:
                    ev = out["first_events"][m]
                    if ev is not None:
                        conf_tally[m]["n_total"] += 1
                        if ev.get("n_tracks", 1) >= 2:
                            conf_tally[m]["n_confirmed"] += 1
                            if ev.get("confirm_latency") is not None:
                                conf_tally[m]["lats"].append(ev["confirm_latency"])

                for m in DECOUPLED_ATTR_METHODS:
                    ev = out["first_events"][m]
                    if ev is not None:
                        scen_attr[m]["n"] += 1
                        if ev["attribution"] == true_struct:
                            scen_attr[m]["v1_correct"] += 1
                        if set(ev["multilabel_v2"]) == set(true_ml):
                            scen_attr[m]["ml_exact"] += 1
                        attr_records[m]["y_true_ml"].append(true_ml)
                        attr_records[m]["y_pred_ml"].append(ev["multilabel_v2"])
                        attr_records[m]["y_pred_v1"].append([ev["attribution"]])

                for p in POLICY_NAMES:
                    s_reg[p].append(out["sched"]["regret"][p])
                    s_sla[p].append(out["sched"]["sla_violation_rate"][p])
                    s_lat[p].append(out["sched"]["mean_latency_ms"][p])

            for m in ALL_12_METHODS:
                delays_by_seed[m].append(s_del[m])
                fa_by_seed[m].append(s_fa[m])
                act_by_seed[m].append(s_act[m])
                mis_by_seed[m].append(s_mis[m])
                delays_flat_all[scen][m].extend(s_del[m])
            for p in POLICY_NAMES:
                regret_by_seed[p].append(s_reg[p])
                sla_by_seed[p].append(s_sla[p])
                lat_by_seed[p].append(s_lat[p])

        fam_out["scenarios"][scen] = {}
        n_runs = n_seeds * n_reps
        for m in ALL_12_METHODS:
            sm = [float(np.mean(x)) for x in delays_by_seed[m]]
            fam_out["scenarios"][scen][m] = {
                "delay": float(np.mean(sm)),
                "std_delay": float(np.std(sm, ddof=1)) if len(sm) > 1 else 0.0,
                "delay_ci": list(hierarchical_bootstrap_ci(delays_by_seed[m])),
                "worst_case": compute_worst_case(delays_by_seed[m], censor_val),
                "miss": float(sum(sum(x) for x in mis_by_seed[m]) / max(n_runs, 1)),
                "pre_rate": float(
                    sum(sum(x) for x in fa_by_seed[m])
                    / max(sum(sum(x) for x in act_by_seed[m]), 1)
                ),
            }

        fam_out["confirmation"][scen] = {
            m: {
                "n_total": d["n_total"],
                "n_confirmed": d["n_confirmed"],
                "fraction_confirmed": float(d["n_confirmed"] / max(d["n_total"], 1)),
                "median_confirm_latency": float(np.median(d["lats"])) if d["lats"] else None,
            }
            for m, d in conf_tally.items()
        }

        fam_out["attribution"][scen] = {
            m: {
                "n": d["n"],
                "rule_v1_acc": float(d["v1_correct"] / max(d["n"], 1)),
                "multilabel_v2_exact": float(d["ml_exact"] / max(d["n"], 1)),
            }
            for m, d in scen_attr.items()
        }

        fam_out["downstream"][scen] = {"regret": {}, "sla_violation_rate": {}, "mean_latency_ms": {}}
        for p in POLICY_NAMES:
            for kname, st in [
                ("regret", regret_by_seed[p]),
                ("sla_violation_rate", sla_by_seed[p]),
                ("mean_latency_ms", lat_by_seed[p]),
            ]:
                sm = [float(np.mean(x)) for x in st]
                fam_out["downstream"][scen][kname][p] = {
                    "mean": float(np.mean(sm)),
                    "ci95_boot": list(hierarchical_bootstrap_ci(st)),
                }

        tri_reg = [v for sl in regret_by_seed["Attributed-Tri-track @a/3"] for v in sl]
        sp_reg = [v for sl in regret_by_seed["Attributed-CUSUM-T3 (Spec)"] for v in sl]
        t13_reg = [v for sl in regret_by_seed["Attributed-OR(T1,T3) @a/2"] for v in sl]
        fam_out["downstream"][scen]["p_regret_tri_vs_attr_spec"] = paired_permutation_pvalue(
            tri_reg, sp_reg, n_perm=n_perm, seed=42
        )
        fam_out["downstream"][scen]["p_regret_tri_vs_attr_t1t3"] = paired_permutation_pvalue(
            tri_reg, t13_reg, n_perm=n_perm, seed=43
        )

        sc_d = fam_out["scenarios"][scen]
        c_13 = 100.0 * fam_out["confirmation"][scen]["OR(T1,T3) @a/2"]["fraction_confirmed"]
        c_tr = 100.0 * fam_out["confirmation"][scen]["Tri-track @a/3"]["fraction_confirmed"]
        a_ml = 100.0 * fam_out["attribution"][scen]["Tri-track @a/3"]["multilabel_v2_exact"]
        print(
            f"  {scen:<6} | T1={sc_d['CUSUM-T1']['delay']:>5.2f} T2={sc_d['CUSUM-T2']['delay']:>5.2f} "
            f"T3={sc_d['CUSUM-T3 (Spec)']['delay']:>5.2f} | T1T3={sc_d['OR(T1,T3) @a/2']['delay']:>5.2f} "
            f"Tri={sc_d['Tri-track @a/3']['delay']:>5.2f} Cz13={sc_d['Concat-z(T1+T3)']['delay']:>5.2f} "
            f"| Conf(T1T3/Tri)={c_13:>4.0f}%/{c_tr:>4.0f}% | MLv2={a_ml:>4.0f}%"
        )

    core_keys = list(CORE_SCENARIOS.keys())
    all_keys = list(all_scens.keys())
    for m in ALL_12_METHODS:
        fam_out["core_5scen_mean_delay"][m] = float(
            np.mean([fam_out["scenarios"][s][m]["delay"] for s in core_keys])
        )
        fam_out["all_8scen_mean_delay"][m] = float(
            np.mean([fam_out["scenarios"][s][m]["delay"] for s in all_keys])
        )
    for p in POLICY_NAMES:
        fam_out["core_5scen_mean_regret"][p] = float(
            np.mean([fam_out["downstream"][s]["regret"][p]["mean"] for s in core_keys])
        )
        fam_out["core_5scen_mean_sla"][p] = float(
            np.mean([fam_out["downstream"][s]["sla_violation_rate"][p]["mean"] for s in core_keys])
        )

    fam_out["overall_multilabel_summary"] = {
        m: {
            "rule_v1": compute_multilabel_metrics(
                rec["y_true_ml"], rec["y_pred_v1"], MULTILABEL_CLASSES
            ),
            "calibrated_multilabel_v2": compute_multilabel_metrics(
                rec["y_true_ml"], rec["y_pred_ml"], MULTILABEL_CLASSES
            ),
        }
        for m, rec in attr_records.items()
    }

    # Bonferroni-corrected paired permutation tests (Tri-track @a/3 vs all 11 others)
    comp = [m for m in ALL_12_METHODS if m != "Tri-track @a/3"]
    n_tests = len(all_keys) * len(comp)
    for scen in all_keys:
        ref = delays_flat_all[scen]["Tri-track @a/3"]
        for m in comp:
            other = delays_flat_all[scen][m]
            p_raw = paired_permutation_pvalue(ref, other, n_perm=n_perm, seed=42)
            p_bonf = min(1.0, p_raw * n_tests)
            fam_out["significance_delay"][f"{scen}|{m}"] = {
                "p_raw": p_raw,
                "p_bonf": p_bonf,
                "significant": bool(p_bonf < 0.05),
                "diff_other_minus_tri": float(np.mean(other) - np.mean(ref)),
            }

    tri_ml = fam_out["overall_multilabel_summary"]["Tri-track @a/3"]["calibrated_multilabel_v2"]
    print(
        f"  => [{fam}] 5-Core Mean Delay: T3={fam_out['core_5scen_mean_delay']['CUSUM-T3 (Spec)']:.2f} | "
        f"OR(T1,T3)={fam_out['core_5scen_mean_delay']['OR(T1,T3) @a/2']:.2f} | "
        f"Tri={fam_out['core_5scen_mean_delay']['Tri-track @a/3']:.2f} | "
        f"Concat-z(123)={fam_out['core_5scen_mean_delay']['Concat-z(T1+T2+T3)']:.2f}"
    )
    print(
        f"  => [{fam}] 5-Core Regret / SLA: Attr-Spec={fam_out['core_5scen_mean_regret']['Attributed-CUSUM-T3 (Spec)']:.2f} "
        f"({fam_out['core_5scen_mean_sla']['Attributed-CUSUM-T3 (Spec)']*100:.1f}%) | "
        f"Attr-Tri={fam_out['core_5scen_mean_regret']['Attributed-Tri-track @a/3']:.2f} "
        f"({fam_out['core_5scen_mean_sla']['Attributed-Tri-track @a/3']*100:.1f}%) | "
        f"8-Scen ML-v2 Exact={tri_ml['exact_match']*100:.1f}%, Macro-F1={tri_ml['macro_f1']:.3f}"
    )
    return fam_out


# =========================================================================
# 3. EXTERNAL CSV TRACE REPLAY
# =========================================================================

def run_real_trace_replay(
    edges_csv, nodes_csv=None, cal_steps=80, target_alpha=0.005, out_dir="results/extended_suite"
):
    print("\n" + "=" * 76)
    print(f"[REAL TRACE REPLAY] {edges_csv}")
    print("=" * 76)
    stream = RealTraceGraphStream(edges_csv, nodes_csv=nodes_csv, max_nodes=128)
    stats_seq, ph_seq, spec_seq, step_ids = [], [], [], []
    for t_raw, A, X in stream:
        step_ids.append(t_raw)
        stats_seq.append(compute_graph_stats(A, X, M0=stream.M0))
        ph_seq.append(compute_ph_signature(A, X, max_dim=1)["features"])
        spec_seq.append(compute_spectral_signature(A, k=10, normalized=True))

    cal_n = min(int(cal_steps), max(30, len(stats_seq) // 2))
    cal_s = {"stats": [stats_seq[:cal_n]], "ph": [ph_seq[:cal_n]], "spec": [spec_seq[:cal_n]]}
    k1 = calibrate_cusum_kappa(cal_s["stats"], warmup=10)
    k2 = calibrate_cusum_kappa(cal_s["ph"], warmup=10)
    k3 = calibrate_cusum_kappa(cal_s["spec"], warmup=10)
    h0 = fit_attribution_h0_params(cal_s["stats"], cal_s["spec"], window=5, warmup=15)
    th1, _, _, _ = calibrate_threshold_empirical(
        lambda h: CUSUMDetector(k1, h, warmup=15), cal_s["stats"], target_alpha / 3.0, warmup=15
    )
    th2, _, _, _ = calibrate_threshold_empirical(
        lambda h: CUSUMDetector(k2, h, warmup=15), cal_s["ph"], target_alpha / 3.0, warmup=15
    )
    th3, _, _, _ = calibrate_threshold_empirical(
        lambda h: CUSUMDetector(k3, h, warmup=15), cal_s["spec"], target_alpha / 3.0, warmup=15
    )
    tri = MultiTrackFusion(
        {
            "Track1": CUSUMDetector(k1, th1, warmup=15),
            "Track2": CUSUMDetector(k2, th2, warmup=15),
            "Track3": CUSUMDetector(k3, th3, warmup=15),
        },
        h0_attr_params=h0,
    )
    for t in range(len(stats_seq)):
        tri.step(stats_seq[t], ph_seq[t], spec_seq[t], t)
    tri.finalize()

    post = [ev for ev in tri.events if ev["t"] >= cal_n]
    payload = {
        "edges_csv": edges_csv,
        "n_snapshots": len(stream),
        "M0": stream.M0,
        "cal_steps": cal_n,
        "n_post_cal_alarms": len(post),
        "events": [
            {
                "step_index": ev["t"],
                "raw_step": step_ids[ev["t"]],
                "triggers": ev["triggers"],
                "n_tracks": ev["n_tracks"],
                "attribution_v1": ev["attribution"],
                "multilabel_v2": ev["multilabel_v2"],
            }
            for ev in post
        ],
    }
    os.makedirs(out_dir, exist_ok=True)
    out_p = os.path.join(out_dir, "results_real_trace.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"  Saved {len(post)} post-cal events to {out_p}")
    return payload


# =========================================================================
# 4. VECTOR PDF SUMMARY FIGURES
# =========================================================================

def generate_unified_figures(results, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    fams = list(results["families"].keys())
    if not fams:
        return

    # Fig 1: 4-Topology 5-Core Mean Delay & S2->S3 Multi-Track Confirmation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.3))
    x = np.arange(len(fams))
    plot_m = [
        ("CUSUM-T2", "#00897b"),
        ("CUSUM-T3 (Spec)", "#2e7d32"),
        ("OR(T1,T3) @a/2", "#1565c0"),
        ("Concat-z(T1+T2+T3)", "#ef6c00"),
        ("Tri-track @a/3", "#c62828"),
    ]
    w = 0.16
    for i, (m, col) in enumerate(plot_m):
        vals = [results["families"][f]["core_5scen_mean_delay"][m] for f in fams]
        ax1.bar(x + (i - 2) * w, vals, w, label=m, color=col, edgecolor="white")
    ax1.set_xticks(x)
    ax1.set_xticklabels(fams)
    ax1.set_ylabel("5-scenario mean delay (steps)")
    ax1.grid(True, axis="y", alpha=0.25, linestyle=":")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=3, frameon=True)

    w2 = 0.34
    c13 = [100.0 * results["families"][f]["confirmation"]["S2->S3"]["OR(T1,T3) @a/2"]["fraction_confirmed"] for f in fams]
    ctr = [100.0 * results["families"][f]["confirmation"]["S2->S3"]["Tri-track @a/3"]["fraction_confirmed"] for f in fams]
    ax2.bar(x - w2 / 2, c13, w2, label="OR(T1,T3) (no PH)", color="#1565c0", edgecolor="white")
    ax2.bar(x + w2 / 2, ctr, w2, label="Tri-track (with PH)", color="#c62828", edgecolor="white")
    ax2.set_xticks(x)
    ax2.set_xticklabels(fams)
    ax2.set_ylabel("S2$\\rightarrow$S3 multi-track confirmation (%)")
    ax2.set_ylim(0, 112)
    ax2.grid(True, axis="y", alpha=0.25, linestyle=":")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.20), ncol=2, frameon=True)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_unified_topologies_confirmation.pdf"))
    plt.close(fig)

    # Fig 2: 4-Topology Decoupled Regret & Concrete Fog Task-Queue SLA
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.3))
    pols = [
        ("Scalar-Aggressive", "#ef6c00"),
        ("Scalar-Conservative", "#8e24aa"),
        ("Attributed-CUSUM-T3 (Spec)", "#2e7d32"),
        ("Attributed-OR(T1,T3) @a/2", "#1565c0"),
        ("Attributed-Tri-track @a/3", "#c62828"),
    ]
    w = 0.16
    for i, (p, col) in enumerate(pols):
        rv = [results["families"][f]["core_5scen_mean_regret"][p] for f in fams]
        sv = [100.0 * results["families"][f]["core_5scen_mean_sla"][p] for f in fams]
        ax1.bar(x + (i - 2) * w, rv, w, label=p, color=col, edgecolor="white")
        ax2.bar(x + (i - 2) * w, sv, w, label=p, color=col, edgecolor="white")
    for ax, ylab in [(ax1, "5-scenario mean regret"), (ax2, "5-scenario mean SLA violation (%)")]:
        ax.set_xticks(x)
        ax.set_xticklabels(fams)
        ax.set_ylabel(ylab)
        ax.grid(True, axis="y", alpha=0.25, linestyle=":")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=True, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_unified_downstream_sla.pdf"))
    plt.close(fig)


# =========================================================================
# 5. MAIN CLI
# =========================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Fast smoke test across all families")
    parser.add_argument("--full-196k", action="store_true", help="Ultra-high-stat ARL0 (n_cal=600, n_val=200 -> 196k active steps)")
    parser.add_argument("--families", nargs="+", choices=list(TOPOLOGY_FAMILIES), default=list(TOPOLOGY_FAMILIES))
    parser.add_argument("--M", type=int, default=32)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--n-cal", type=int, default=200)
    parser.add_argument("--T-cal", type=int, default=200)
    parser.add_argument("--n-val", type=int, default=100)
    parser.add_argument("--T-val", type=int, default=1000)
    parser.add_argument("--alpha", type=float, default=0.005)
    parser.add_argument("--censor-mode", choices=["horizon", "episode"], default="horizon")
    parser.add_argument("--n-perm", type=int, default=20000)
    parser.add_argument("--output", default="results/extended_suite")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--trace-csv", default=None)
    parser.add_argument("--trace-nodes-csv", default=None)
    parser.add_argument("--trace-cal-steps", type=int, default=80)
    args = parser.parse_args()

    if args.trace_csv is not None:
        run_real_trace_replay(
            args.trace_csv,
            nodes_csv=args.trace_nodes_csv,
            cal_steps=args.trace_cal_steps,
            target_alpha=args.alpha,
            out_dir=args.output,
        )
        return

    if args.quick:
        n_seeds, n_reps = 2, 3
        n_cal, T_cal = 12, 160
        n_val, T_val = 6, 300
        n_perm = 1000
    elif args.full_196k:
        n_seeds, n_reps = args.seeds, args.reps
        n_cal, T_cal = 600, 200
        n_val, T_val = 200, 1000
        n_perm = args.n_perm
    else:
        n_seeds, n_reps = args.seeds, args.reps
        n_cal, T_cal = args.n_cal, args.T_cal
        n_val, T_val = args.n_val, args.T_val
        n_perm = args.n_perm

    os.makedirs(args.output, exist_ok=True)
    t0 = time.time()
    print("=" * 78)
    print("Unified Reviewer Validation Suite (4 Topologies + 12 Methods + SLA + ML-v2)")
    print("=" * 78)
    print(
        f"Platform: {platform.platform()} | HAS_TDA={HAS_TDA} | families={args.families}\n"
        f"M={args.M} | seeds={n_seeds}x{n_reps} | cal={n_cal}x{T_cal} | val={n_val}x{T_val} "
        f"({n_val*(T_val-20):,} active steps) | censor={args.censor_mode}"
    )

    payload = {
        "metadata": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "has_tda": HAS_TDA,
            "families": args.families,
            "M": args.M,
            "n_seeds": n_seeds,
            "n_reps": n_reps,
            "n_cal": n_cal,
            "T_cal": T_cal,
            "n_val": n_val,
            "T_val": T_val,
            "target_alpha": args.alpha,
            "censor_mode": args.censor_mode,
            "n_perm": n_perm,
        },
        "families": {},
    }

    for fam in args.families:
        payload["families"][fam] = evaluate_family(
            fam=fam,
            M=args.M,
            n_seeds=n_seeds,
            n_reps=n_reps,
            n_cal=n_cal,
            T_cal=T_cal,
            n_val=n_val,
            T_val=T_val,
            target_alpha=args.alpha,
            censor_mode=args.censor_mode,
            n_perm=n_perm,
        )

    out_json = os.path.join(args.output, "results_unified_reviewer.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[OK] Saved unified JSON: {out_json} (total time: {(time.time()-t0)/60.0:.2f} min)")

    if not args.skip_plots:
        fig_dir = os.path.join(args.output, "figures")
        generate_unified_figures(payload, fig_dir)
        print(f"[OK] Saved figures to: {fig_dir}/")


if __name__ == "__main__":
    main()
