# Symmetric Tri-Track Structural Regime Detection and Fault Attribution for Non-Stationary Fog–Cloud–Edge Topologies

Official simulation, calibration, and benchmark codebase for:

> **Symmetric Tri-Track Structural Regime Detection and Fault Attribution for Non-Stationary Fog–Cloud–Edge Topologies in Industry 4.0**  
> Mohsen Aydi, Houssem Eddine Nouri, and Olfa Belkahla Driss  
> *LARIA, UR22ES01, ENSI, Université de la Manouba, Tunisia*

## Repository Structure

### Core Benchmark Suite (v1 — Paper Tables 2–8)
- `fog_sim_clean.py` — Stationary dynamic attributed Fog graph simulator (`S1`–`S5`), deterministic tri-track extractors (Track 1: normalized graph statistics; Track 2: clique-complex $H_0+H_1$ persistent homology; Track 3: normalized Laplacian spectrum), fair degree-augmented GNN encoder, and statistical utilities.
- `baselines_clean.py` — Empirically matched-FAR sequential detectors (`CUSUM`, `EWMA`, Adams & MacKay `BOCPD`, `MMD`, `SWORD`, `AE`, `Windowed-GLR`), symmetric OR-triggering `TriTrackFusion` with causal 3-way attribution, and timeout-free downstream scheduler regret evaluator.
- `run_benchmark_clean.py` — Full 10-seed × 10-replication benchmark at $M_0 = 32$ (`ARL0`, detection delay, per-track ablation, attribution Macro-F1, downstream regret, paired permutation tests, and per-step latency scaling).
- `run_robustness_scalability.py` — Extended scalability benchmark ($M_0 \in \{64, 128\}$) and telemetry packet-loss robustness benchmark ($`p_{\mathrm{loss}} \in \{0\%, 5\%, 10\%, 20\%\}`$ in zero-shot and site-calibrated modes).

### Unified Extended Validation Suite (v2 — Multi-Topology, High-Stat $\mathrm{ARL}_0$, 12-Method Ablation, SLA Queue & Trace Replay)
- `fog_sim_unified.py` — Four topology families (`paper` Erdos–Rényi, `tiered` 3-tier Cloud–Fog–Edge, `geometric` 2D wireless proximity, `scale_free` Barabási–Albert), eight operational regimes (`S1`–`S5` plus compound churn+link `S6`, exact iso-density bottleneck rewiring `S7`, and nodal telemetry drift `S8`), concrete Fog task-queue SLA simulator (`FogTaskQueueSimulator`), external CSV trace replay adapter (`RealTraceGraphStream`), and Garwood + episode-block bootstrap $\mathrm{ARL}_0$ 95% CIs.
- `baselines_unified.py` — 12-method ablation wrapper (single tracks, pairwise OR, symmetric `@a/3` & skewed `(a/4,a/4,a/2)` Tri-track, raw `Concat`, and $H_0$ z-scored `Concat-z`), decoupled causal attribution (`v1` 3-way structural rule + `v2` $H_0$-calibrated 4-class multi-label isolation), multi-track confirmation tracking, and 7-policy downstream regret + SLA evaluation.
- `run_unified_reviewer_suite.py` — End-to-end runner supporting all 4 topology families, dual `S1`/`S2` high-statistics $\mathrm{ARL}_0$ validation (up to `196,000` active steps via `--full-196k`), Bonferroni-corrected paired permutation tests, vector PDF figures, and external CSV trace replay (`--trace-csv`).

### Saved Results
- `results/` — Saved JSON outputs from the local 10-seed × 10-replication benchmarks reported in the paper.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the Experiments

**1. Core Benchmark ($M_0 = 32$, 10 seeds × 10 replications):**
```bash
python run_benchmark_clean.py --seeds 10 --reps 10 --output results_final
```

**2. Scalability ($M_0 \in \{64, 128\}$) and Telemetry Packet Loss ($0$–$20\%$):**
```bash
python run_robustness_scalability.py --seeds 10 --reps 10 --output results_extra
```

**3. Unified Multi-Topology & Reviewer Validation Suite (v2):**
```bash
# Fast smoke test across all 4 topology families (~2 min)
python run_unified_reviewer_suite.py --quick --output results_unified_quick

# Standard publication run (98,000 active ARL0 validation steps per regime)
python run_unified_reviewer_suite.py --seeds 10 --reps 10 --output results_unified

# Ultra-high-statistics ARL0 run (196,000 active validation steps on S1 and S2)
python run_unified_reviewer_suite.py --full-196k --seeds 10 --reps 10 --output results_unified_196k

# Replay an external real-world temporal edge CSV (columns: step,u,v)
python run_unified_reviewer_suite.py --trace-csv my_trace_edges.csv --trace-cal-steps 80 --output results_trace
```

## License

This project is released under the MIT License. See the [LICENSE](LICENSE) file for details.
