# Tri-Track: Two-Channel Structural Change Detection and Fault-Class Triage for Fault Management in Non-Stationary Fog–Cloud–Edge Networks

Code, results, and reproducibility package for the manuscript of the same title by Mohsen Aydi, Houssem Eddine Nouri, and Olfa Belkahla Driss (LARIA, UR22ES01, ENSI, Université de la Manouba, Tunisia), submitted to the *Journal of Network and Systems Management*.

## Layout

```
tritrack/        library
  simulator.py            graph simulator, regimes, fault injection, the three feature tracks
  baselines.py            adaptive EWMA-CUSUM, OR fusion, attribution rules, single-track baselines
  calibration.py          threshold calibration at a target ARL0, cached feature datasets, delay metrics
  mewma.py                MEWMA channel and two-channel (hybrid) detector
  published_baselines.py  SWORD, LAD, telemetry PCA, GNN encoder at validated ARL0
  legacy_v1_simulator.py, legacy_v1_baselines.py
                          core suite of release v1, kept unchanged so its tables reproduce exactly
experiments/     one script per group of results, run as  python -m experiments.<name>
results/<name>/  JSON outputs and a summary.md table for each script (same name)
docs/            reproducibility guide, data checksums, state machine of Algorithm 1
tests/           equivalence test of the shared detector code
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt          # exact versions used for the reported runs
python -m pytest -q tests                      # a few seconds
bash reproduce_all.sh --quick                  # pipeline check, a few minutes
bash reproduce_all.sh                          # every experiment, in dependency order (several hours)
```

## Which command produces which table or figure

Labels are those of the LaTeX sources of the paper (`main`) and the supplementary material (`Supp.`). Every command is `python -m experiments.<name>`; the exact arguments are in `reproduce_all.sh`.

| Paper item | Content | Command (from the repository root) | Output |
|---|---|---|---|
| Main, Table `tab:arl1e4` | Delays at ARL0 target 10,000, all detectors | `calibrated_detection`, `mewma_channel`, `two_channel`, `baselines_management`, `mcusum_survival_heldout` | `results/calibrated_detection`, `results/mewma_channel`, `results/two_channel`, `results/baselines_management`, `results/mcusum_survival_heldout` |
| Main, Table `tab:diag` | Diagnosis of the first alarm, one scoring rule, held-out check | `longrun_diagnosis_loop`, `mcusum_survival_heldout` | `results/longrun_diagnosis_loop`, `results/mcusum_survival_heldout` |
| Main, Table `tab:mgmt` | Closed management loop with learned repair mapping | `learned_repair_mapping` (paper mapping: `longrun_diagnosis_loop`) | `results/learned_repair_mapping` |
| Main, text on censoring and matched rates; MCUSUM | Survival view (RMST), equal-false-alarm comparison, MCUSUM | `mcusum_survival_heldout` | `results/mcusum_survival_heldout` |
| Main, text on the choice of (λ, ω) | Tuning grids of the two-channel detector | `two_channel` (three grids, see `reproduce_all.sh`) | `results/two_channel`, `results/two_channel_wide_grid`, `results/two_channel_budget_share` |
| Supp., `fig:S1delay`, `tab:S1`, `tab:S4`, `fig:T1`–`fig:T4`, `tab:S2`, `tab:main_delay`, `tab:ablation`, `tab:regret`, `fig:latency` | Core suite (release v1) | `core_suite` | `results/core_suite/all_results_clean.json` |
| Supp., `tab:S5`, `fig:T5`, `fig:T6`, `tab:scalability` | Core-suite scalability and telemetry loss | `core_scalability_telemetry_loss` | `results/core_scalability_telemetry_loss` |
| Supp., `tab:S3`, `fig:T7`, `tab:unified`, `fig:confirm`, `tab:sla` | Extended suite (release v2), four topologies | `extended_suite` | `results/extended_suite/results_unified_reviewer.json` |
| Supp., `fig:arl`, `fig:intensity`, `tab:recal`, `tab:trace` | Delay vs validated ARL0, fault intensity, S2→S3 recalibration, emulated traces | `calibrated_detection` | `results/calibrated_detection` |
| Supp., `fig:twoch`, `tab:diagold` | MEWMA channel and two-channel detector vs ARL0; earlier diagnosis rule | `mewma_channel`, `two_channel` | `results/mewma_channel`, `results/two_channel` |
| Supp., `tab:ablation2`, `tab:topo` | Track 2 ablation; other topology families | `ablation_topologies` | `results/ablation_topologies` |
| Supp., `tab:mgmtold`, `tab:diaglenient` | Published baselines, management indicators, original vs retained diagnosis rule | `baselines_management` | `results/baselines_management` |
| Supp., `tab:longfa` | False alarms on long trajectories | `longrun_diagnosis_loop` | `results/longrun_diagnosis_loop` |
| Supp., `tab:intel`, `tab:intelreal` | Intel Berkeley Lab trace | `intel_trace`, `intel_manifest` | `results/intel_trace` |
| Supp., `tab:flocklab` | FlockLab measured links | `flocklab` | `results/flocklab` |
| Supp., `tab:flockrecal` | FlockLab weekly recalibration | `flocklab_recalibration` | `results/flocklab_recalibration` |
| Supp., missing-node counter text | Simple counter on Intel and FlockLab | `missing_node_counter` | `results/missing_node_counter` |
| Supp., `tab:latency` | End-to-end latency and memory, 32–512 nodes | `latency` | `results/latency` |
| Supp., state machine | Executable description of Algorithm 1 | `longrun_diagnosis_loop` | `docs/state_machine.md` |

## Real data (not included)

- **Intel Berkeley Research Lab (2004):** download `data.txt`, `connectivity.txt`, and `mote_locs.txt` from https://db.csail.mit.edu/labdata/labdata.html into `intel_raw/`. The page grants permission to use or reproduce the data and asks for acknowledgement in published work.
- **FlockLab link quality (Zenodo record 3731498, v1.4.1, CC BY 4.0):** download the nine `yyyy-mm_preprocessed_all.zip` files from https://doi.org/10.5281/zenodo.3731498 into `flocklab_zips/`.
- Check the files against `docs/data_checksums.txt` (`sha256sum -c docs/data_checksums.txt`). The steps that need these data are skipped by `reproduce_all.sh` when the files are absent.

## Citation

See `CITATION.cff`. Please also cite the Intel Lab and FlockLab data sets when you use them.

## License

MIT, see `LICENSE`.
