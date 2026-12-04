#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# Step 6: 100 SLiM replicates per top-ranked parameter combination, used for
# the error bars in Fig. 5A (2.5-97.5 percentile range).
# Requires SLiM 4.1 (environment/slim_env.yml).
# Results used in the paper: results/slim_best_fit/<model>_<regime>/
# Outputs are written to results_rerun/slim_best_fit/.
# -----------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."

run_slim () {  # run_slim <out name> <slim script> <-d definitions ...>
  local out="$PWD/results_rerun/slim_best_fit/$1" script="$2"; shift 2
  mkdir -p "$out"
  for i in $(seq 1 100); do
    slim "$@" -d ITER=$i -d "OUTDIR=\"$out\"" -d "OUTFILE=\"$out/sim_${i}.txt\"" "$script"
  done
}

run_slim basic_hot         slim/basic.slim        -d P_TRANS=0.297 -d SEL_ALPHA=0.440 -d SEL_BETA=10.096 -d P_IN_PI=0.018 -d P_HAS_TE=0.199
run_slim basic_cold        slim/basic.slim        -d P_TRANS=0.093 -d SEL_ALPHA=0.491 -d SEL_BETA=15.354 -d P_IN_PI=0.012 -d P_HAS_TE=0.495
run_slim excision_hot      slim/excision.slim     -d P_TRANS=0.393 -d SEL_ALPHA=0.472 -d SEL_BETA=10.305 -d P_IN_PI=0.010 -d P_HAS_TE=0.329 -d P_EXC=0.242
run_slim excision_cold     slim/excision.slim     -d P_TRANS=0.129 -d SEL_ALPHA=0.421 -d SEL_BETA=10.842 -d P_IN_PI=0.010 -d P_HAS_TE=0.360 -d P_EXC=0.214
run_slim paramutation_hot  slim/paramutation.slim -d P_TRANS=0.370 -d SEL_ALPHA=0.415 -d SEL_BETA=10.661 -d P_IN_PI=0.010 -d P_HAS_TE=0.308 -d P_EXC=0.233 -d P_PARA=0.020
run_slim paramutation_cold slim/paramutation.slim -d P_TRANS=0.088 -d SEL_ALPHA=0.265 -d SEL_BETA=14.176 -d P_IN_PI=0.010 -d P_HAS_TE=0.216 -d P_EXC=0.190 -d P_PARA=0.025
