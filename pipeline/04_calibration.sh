#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# Step 4: calibrate the GPs against the hot and cold experimental evolution
# data: 10^7 LHS parameter combinations per model, scored by summed NRMSE.
# Seeds as used in the study. The full output (calibration_results.parquet,
# ~0.5 GB per model) is not in the repository; the files used for the figures
# (results/calibration/) were derived from it with tools/summarize_calibration.R.
# Outputs are written to results_rerun/calibration/<model>/.
# -----------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."

run_cal () {  # run_cal <model dir> <--model-type> <checkpoint> <seed>
  python scripts/run_calibration.py \
    --checkpoint  "models/$1/$3" \
    --train-data  "data/sims/$1/training_data.tsv.gz" \
    --emp-data    data/empirical/P-ele-invasions-emp.tsv \
    --out-dir     "results_rerun/calibration/$1" \
    --model-type  "$2" \
    --task-rank   1 \
    --n-samples   10000000 \
    --top-n       10000 \
    --seed        "$4" \
    --pred-batch-size 4096
}

run_cal basic        default               P-GP-29.pth 5689
run_cal excision     excision              P-GP-27.pth 16388
run_cal paramutation excision-paramutation P-GP-9.pth  11114
