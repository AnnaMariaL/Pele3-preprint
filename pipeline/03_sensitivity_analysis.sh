#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# Step 3: Sobol' sensitivity analysis on the trained GPs (SALib).
# Base sample size n = 2^17 (basic, excision) and 2^18 (paramutation).
# Results used in the paper: results/sensitivity/<model>/
# Outputs are written to results_rerun/sensitivity/<model>/.
# -----------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."

run_sa () {  # run_sa <model dir> <--model-type> <checkpoint> <pow2>
  python scripts/run_sensitivity_analysis.py \
    --checkpoint  "models/$1/$3" \
    --train-data  "data/sims/$1/training_data.tsv.gz" \
    --out-dir     "results_rerun/sensitivity/$1" \
    --model-type  "$2" \
    --task-rank   1 \
    --sa-pow2     "$4" \
    --sa-single-gen 100 \
    --pred-batch-size 4096
}

run_sa basic        default               P-GP-29.pth 17
run_sa excision     excision              P-GP-27.pth 17
run_sa paramutation excision-paramutation P-GP-9.pth  18
