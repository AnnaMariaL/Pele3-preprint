#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# Step 2: train one multi-task GP surrogate per model variant.
#
# Settings as used in the study (NVIDIA L40S GPU, conda env environment/gp_gpu.yml).
# Training stops after 15 rounds without improvement in validation NRMSE; the
# checkpoint with the lowest validation NRMSE is used downstream:
#   basic: P-GP-29.pth   excision: P-GP-27.pth   paramutation: P-GP-9.pth
# GP training is not seeded, so a re-run gives a similar but not identical GP.
# The trained checkpoints used in the paper are in models/.
#
# The paramutation GP was trained with train_gp_batches.py, which is identical
# to train_gp.py except that validation/test predictions are computed in
# chunks to limit GPU memory (numerically identical results).
# Outputs are written to models_rerun/<model-type>/.
# -----------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."

COMMON=(--out-dir models_rerun --learning-rate 0.01 --iteration-count 50
        --training-rounds 100 --task-rank 1 --patience 15)

python scripts/train_gp.py --model-type default "${COMMON[@]}" \
  --train-data data/sims/basic/training_data.tsv.gz \
  --val-data   data/sims/basic/validation_data.tsv.gz \
  --test-data  data/sims/basic/test_data.tsv.gz

python scripts/train_gp.py --model-type excision "${COMMON[@]}" \
  --train-data data/sims/excision/training_data.tsv.gz \
  --val-data   data/sims/excision/validation_data.tsv.gz \
  --test-data  data/sims/excision/test_data.tsv.gz

python scripts/train_gp_batches.py --model-type excision-paramutation "${COMMON[@]}" \
  --pred-batch-size 2000 \
  --train-data data/sims/paramutation/training_data.tsv.gz \
  --val-data   data/sims/paramutation/validation_data.tsv.gz \
  --test-data  data/sims/paramutation/test_data.tsv.gz
