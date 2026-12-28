#!/usr/bin/env bash
# Re-runs every experiment of the paper in dependency order, from the repository root.
#   bash reproduce_all.sh          full run (several hours; builds the feature cache in cache/)
#   bash reproduce_all.sh --quick  pipeline check in a few minutes (outputs in results_quick/)
# Real data: Intel files in intel_raw/, FlockLab zips in flocklab_zips/ (see README);
# the steps that need them are skipped when the files are absent.
set -euo pipefail
cd "$(dirname "$0")"
run() { echo ">> python -m experiments.$*"; python -m "experiments.$@"; }

if [ "${1:-}" = "--quick" ]; then
  run calibrated_detection --preset quick --output results_quick/calibrated_detection --cache cache_quick
  run latency --sizes 32 64 --output results_quick/latency
  for m in mewma_channel two_channel ablation_topologies baselines_management longrun_diagnosis_loop \
           learned_repair_mapping mcusum_survival_heldout intel_trace intel_manifest flocklab \
           flocklab_recalibration missing_node_counter core_suite core_scalability_telemetry_loss extended_suite; do
    python -m "experiments.$m" --help > /dev/null && echo "ok  experiments.$m"
  done
  exit 0
fi

# Release v1 core suite and release v2 extended suite (unchanged code)
run core_suite --seeds 10 --reps 10 --output results/core_suite
run core_scalability_telemetry_loss --seeds 10 --reps 10 --output results/core_scalability_telemetry_loss
run extended_suite --seeds 10 --reps 10 --output results/extended_suite

# Calibrated-ARL0 protocol (builds cache/ used by the later steps)
run calibrated_detection --preset full --output results/calibrated_detection --cache cache
run mewma_channel --cache cache --output results/mewma_channel
run two_channel --cache cache --output results/two_channel
run two_channel --cache cache --output results/two_channel_wide_grid \
  --lam-grid 0.0005 0.001 0.002 0.005 0.01 0.02 0.05 --beta-grid 0.2 0.333 0.5 0.667 0.8 0.9
run two_channel --cache cache --output results/two_channel_budget_share \
  --lam-grid 0.002 --beta-grid 0.02 0.05 0.1 0.15 0.2 0.25 0.33
run ablation_topologies --cache cache --output results/ablation_topologies
run baselines_management --cache cache --extra-cache cache_extra --output results/baselines_management
run longrun_diagnosis_loop --cache cache --extra-cache cache_extra --output results/longrun_diagnosis_loop
run learned_repair_mapping --cache cache --extra-cache cache_extra --output results/learned_repair_mapping
run mcusum_survival_heldout --cache cache --extra-cache cache_extra --output results/mcusum_survival_heldout

# Real data
if [ -f intel_raw/data.txt ]; then
  run intel_trace --data-dir intel_raw --output results/intel_trace
  run intel_manifest --data-dir intel_raw --output results/intel_trace
fi
if ls flocklab_zips/*.zip >/dev/null 2>&1; then
  run flocklab --data-dir flocklab_zips --output results/flocklab
  run flocklab_recalibration --data-dir flocklab_zips --output results/flocklab_recalibration
fi
if [ -f intel_raw/data.txt ] && ls flocklab_zips/*.zip >/dev/null 2>&1; then
  run missing_node_counter --intel-dir intel_raw --flocklab-dir flocklab_zips --output results/missing_node_counter
fi

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 run latency --output results/latency
