#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# Step 5: GP predictions for the top-ranked parameter combinations (Fig. 5A).
# Parameter values (rounded to 3 decimals) are in pipeline/best_fit_params/.
# Rows with "neutral" in their ID were explored but are not used in the paper.
# This script is also the simplest example of how to use the trained GPs:
#   python scripts/run_predict_from_csv.py --model-type default --write-template my_params.csv
# Outputs are written to results_rerun/predictions/.
# -----------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."

run_pred () {  # run_pred <model dir> <--model-type> <checkpoint> <csv> <out>
  python scripts/run_predict_from_csv.py \
    --checkpoint  "models/$1/$3" \
    --train-data  "data/sims/$1/training_data.tsv.gz" \
    --input-csv   "pipeline/best_fit_params/$4" \
    --id-column   id \
    --out-dir     "results_rerun/predictions/$5" \
    --model-type  "$2" \
    --task-rank   1 \
    --pred-batch-size 4096
}

run_pred basic        default               P-GP-29.pth basic_hot.csv    basic/hot
run_pred basic        default               P-GP-29.pth basic_cold.csv   basic/cold
run_pred excision     excision              P-GP-27.pth excision.csv     excision
run_pred paramutation excision-paramutation P-GP-9.pth  paramutation.csv paramutation
