#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# populate_from_labbook.sh
#
# Copies the data, trained models and results used in the preprint from the
# (private) lab-book folder into this clean repository.
#
# The lab-book folder is only READ: nothing in it is changed, moved or deleted.
# Files are copied with their timestamps preserved (cp -p).
#
# Usage (from the root of this repository):
#   bash tools/populate_from_labbook.sh /path/to/Pele3
#
# Large tables (simulations, GP test-set predictions) are stored gzip-compressed.
# The full calibration results (~1.5 GB of parquet files) are NOT copied; at the
# end, tools/summarize_calibration.R reduces them to the small files needed for
# the figures (requires Rscript with the arrow package).
# -----------------------------------------------------------------------------
set -euo pipefail

if [ $# -ne 1 ]; then
  echo "Usage: bash tools/populate_from_labbook.sh /path/to/Pele3" >&2
  exit 1
fi

SRC="$(cd "$1" && pwd)"
DST="$(cd "$(dirname "$0")/.." && pwd)"

if [ "$SRC" = "$DST" ]; then
  echo "ERROR: source and destination are the same folder." >&2
  exit 1
fi

missing=0
copy() {  # copy <path relative to lab book> <path relative to this repo>
  local from="$SRC/$1" to="$DST/$2"
  if [ ! -f "$from" ]; then
    echo "  MISSING: $1" >&2
    missing=$((missing + 1))
    return
  fi
  mkdir -p "$(dirname "$to")"
  cp -p "$from" "$to"
  echo "  $1  ->  $2"
}

copy_gz() {  # like copy(), but writes a gzip-compressed copy (<repo path>.gz)
  local from="$SRC/$1" to="$DST/$2.gz"
  if [ ! -f "$from" ]; then
    echo "  MISSING: $1" >&2
    missing=$((missing + 1))
    return
  fi
  mkdir -p "$(dirname "$to")"
  gzip -9 -n -c "$from" > "$to"
  echo "  $1  ->  $2.gz"
}

copy_sims() {  # copy_sims <lab-book dir> <repo dir>: SLiM replicate runs sim_*.txt
  local from="$SRC/$1" to="$DST/$2" n
  if [ ! -d "$from" ]; then
    echo "  MISSING: $1/" >&2
    missing=$((missing + 1))
    return
  fi
  mkdir -p "$to"
  n=$(find "$from" -maxdepth 1 -name 'sim_*.txt' | wc -l | tr -d ' ')
  find "$from" -maxdepth 1 -name 'sim_*.txt' -exec cp -p {} "$to"/ \;
  echo "  $1/sim_*.txt ($n files)  ->  $2/"
}

echo "Copying from: $SRC"
echo "Copying to:   $DST"
echo

echo "== Empirical data"
copy data/emp/P-ele-invasions-emp.tsv            data/empirical/P-ele-invasions-emp.tsv
copy data/Hill2016-FigS6.csv                     data/empirical/Hill2016-FigS6.csv

echo "== LHS parameter designs (input to SLiM)"
for split in training validation test; do
  copy data/params/default-$split.param          data/params/basic-$split.param
  copy data/params/excision-$split.param         data/params/excision-$split.param
  copy data/params/paramutation-$split.param     data/params/paramutation-$split.param
done

echo "== Summarised SLiM simulations (GP training / validation / test data)"
for split in training validation test; do
  copy_gz data/sims/default/$split/${split}_data.tsv data/sims/basic/${split}_data.tsv
  copy_gz data/sims/excision/${split}_data.tsv      data/sims/excision/${split}_data.tsv
  copy_gz data/sims/paramutations/${split}_data.tsv data/sims/paramutation/${split}_data.tsv
done

echo "== Trained GPs (selected checkpoint = lowest validation NRMSE)"
copy models/default/P-GP-29.pth                  models/basic/P-GP-29.pth
copy models/default/stats-GP.tsv                 models/basic/stats-GP.tsv
copy models/default/train_20260515_083249.log    models/basic/train.log
copy_gz models/default/P-GP-predict.tsv             models/basic/P-GP-predict.tsv
copy models/excision/P-GP-27.pth                 models/excision/P-GP-27.pth
copy models/excision/stats-GP.tsv                models/excision/stats-GP.tsv
copy models/excision/train_20260515_105849.log   models/excision/train.log
copy_gz models/excision/P-GP-predict.tsv            models/excision/P-GP-predict.tsv
copy models/excision-paramutation/P-GP-9.pth     models/paramutation/P-GP-9.pth
copy models/excision-paramutation/stats-GP.tsv   models/paramutation/stats-GP.tsv
copy models/excision-paramutation/train_20260515_132809.log models/paramutation/train.log
copy_gz models/excision-paramutation/P-GP-predict.tsv models/paramutation/P-GP-predict.tsv

echo "== Sobol' sensitivity analysis"
SA_BASIC=results/sensitivity/default/genomeDK_20260515_085035
SA_EXC=results/sensitivity/excision/genomeDK_20260515_142356
SA_PARA=results/sensitivity/paramutations/genomeDK_20260515_144355
for f in SA_all_gens.tsv SA_all_gens_second_order.tsv SA_single_gen100.tsv; do
  copy $SA_BASIC/$f                              results/sensitivity/basic/$f
  copy $SA_EXC/$f                                results/sensitivity/excision/$f
  copy $SA_PARA/$f                               results/sensitivity/paramutation/$f
done
copy $SA_BASIC/sa_run_20260515_085051.log        results/sensitivity/basic/sa_run.log
copy $SA_EXC/sa_run_20260515_142438.log          results/sensitivity/excision/sa_run.log
copy $SA_PARA/sa_run_20260515_144425.log         results/sensitivity/paramutation/sa_run.log

echo "== Calibration metadata and logs (results are summarised below)"
CAL_BASIC=results/calibration/default/genomeDK_20260525_090819
CAL_EXC=results/calibration/excision/genomeDK_20260525_092304
CAL_PARA=results/calibration/paramutations/genomeDK_20260525_093918
copy $CAL_BASIC/calibration_metadata.json        results/calibration/basic/calibration_metadata.json
copy $CAL_EXC/calibration_metadata.json          results/calibration/excision/calibration_metadata.json
copy $CAL_PARA/calibration_metadata.json         results/calibration/paramutation/calibration_metadata.json
copy $CAL_BASIC/calibration_run_20260525_090849.log results/calibration/basic/calibration_run.log
copy $CAL_EXC/calibration_run_20260525_092313.log   results/calibration/excision/calibration_run.log
copy $CAL_PARA/calibration_run_20260525_093927.log  results/calibration/paramutation/calibration_run.log

echo "== GP predictions for the top-ranked parameter combinations (Fig. 5A)"
copy results/predictions/default/genomeDK_20260731_133434/predictions_long.tsv   results/predictions/basic/hot/predictions_long.tsv
copy results/predictions/default/genomeDK_20260731_133434/predict_run_metadata.json results/predictions/basic/hot/predict_run_metadata.json
copy results/predictions/default/genomeDK_20260731_162236/predictions_long.tsv   results/predictions/basic/cold/predictions_long.tsv
copy results/predictions/default/genomeDK_20260731_162236/predict_run_metadata.json results/predictions/basic/cold/predict_run_metadata.json
copy results/predictions/excision/genomeDK_20260803_153926/predictions_long.tsv  results/predictions/excision/predictions_long.tsv
copy results/predictions/excision/genomeDK_20260803_153926/predict_run_metadata.json results/predictions/excision/predict_run_metadata.json
copy results/predictions/paramutations/genomeDK_20260803_161024/predictions_long.tsv results/predictions/paramutation/predictions_long.tsv
copy results/predictions/paramutations/genomeDK_20260803_161024/predict_run_metadata.json results/predictions/paramutation/predict_run_metadata.json

echo "== SLiM runs (100 replicates) for the top-ranked parameter combinations (Fig. 5A error bars)"
copy_sims results/misc-SLiM-runs/20260730/default_sel            results/slim_best_fit/basic_hot
copy_sims results/misc-SLiM-runs/20260731/default_sel            results/slim_best_fit/basic_cold
copy_sims results/misc-SLiM-runs/20260803/excision_sel_hot       results/slim_best_fit/excision_hot
copy_sims results/misc-SLiM-runs/20260803/excision_sel_cold      results/slim_best_fit/excision_cold
copy_sims results/misc-SLiM-runs/20260803/paramutations_sel_hot  results/slim_best_fit/paramutation_hot
copy_sims results/misc-SLiM-runs/20260803/paramutations_sel_cold results/slim_best_fit/paramutation_cold

echo
echo "== Summarising calibration results (10^7 combinations per model)"
if command -v Rscript >/dev/null 2>&1; then
  (cd "$DST" && Rscript tools/summarize_calibration.R "$SRC")
else
  echo "  Rscript not found - run later: Rscript tools/summarize_calibration.R $SRC" >&2
  missing=$((missing + 1))
fi

echo
if [ "$missing" -gt 0 ]; then
  echo "Done, but $missing file(s)/folder(s) were missing - see MISSING lines above." >&2
  exit 1
fi
echo "Done. Nothing in $SRC was changed."
