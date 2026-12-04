#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# Step 1: SLiM simulations for GP training, validation and test data.
#
# Each row of a parameter table in data/params/ is simulated 100 times; the
# replicates are summarised per generation (mean P-element copy number per
# haploid genome, etc.). The summarised tables are the files in data/sims/.
#
# In the study this was run on a SLURM cluster with the gwf workflow manager
# (scripts/simulation/workflow.py, conda env: environment/gwf_env.yml for gwf,
# environment/slim_env.yml for the jobs). The loop below shows the equivalent
# submissions; expect ~100 SLiM runs per parameter row.
#
# Note: the LHS designs in data/params/ were generated with
#   python scripts/generate_sim_param_samples.py -N <n> -S LHS -M <model> -O <file>
# which is not seeded; use the shipped .param files to reproduce the study.
# -----------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."

for model in basic excision paramutation; do
  for split in training validation test; do
    export PARAM_FILE="$PWD/data/params/${model}-${split}.param"
    export SLIM_SCRIPT="$PWD/slim/${model}.slim"
    export BASE_DIR="$PWD/sims_rerun/${model}/${split}"
    gwf -f scripts/simulation/workflow.py run
    # when all jobs have finished:
    # python scripts/simulation/merge_summary.py \
    #   --row_summaries_dir "$BASE_DIR/row_summaries" \
    #   --output "$BASE_DIR/${split}_data.tsv"
  done
done
