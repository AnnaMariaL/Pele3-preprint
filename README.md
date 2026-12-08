# Exploring P-element invasion dynamics in experimental *D. simulans* populations through variance-based sensitivity analysis

Code, trained models and results accompanying the preprint

> Langmüller AM. Exploring P-element invasion dynamics in experimental *D. simulans* populations through variance-based sensitivity analysis. *bioRxiv* (2026). doi: [https://doi.org/10.64898/2026.12.04.771372](https://doi.org/10.64898/2026.12.04.771372)

We simulate P-element invasions with an individual-based model in SLiM (three variants: **basic**, **excision**, **paramutation**), train Gaussian Process (GP) surrogate models on the simulations, run time-resolved Sobol' sensitivity analyses on the GPs, and calibrate the GPs against two experimental evolution studies (hot and cold temperature regimes).

## Repository structure

```
slim/                     Individual-based P-element invasion models (SLiM 4.1)
  basic.slim                copy-and-paste transposition, piRNA-cluster trap model
  excision.slim             + excision (cut-and-paste), parameter P_EXC
  paramutation.slim         + excision + paramutable loci, parameters P_EXC, P_PARA
scripts/
  estimate_NBD_params.R     variance of initial P-element copy number (Hill et al. 2016, Fig. S6)
  generate_sim_param_samples.py   Latin Hypercube designs for the SLiM simulations
  simulation/               run + summarise SLiM replicates (gwf workflow for SLURM)
  train_gp.py               train a multi-task GP surrogate (GPyTorch)
  train_gp_batches.py       same, with batched evaluation to limit GPU memory
  run_sensitivity_analysis.py   Sobol' indices on a trained GP (SALib)
  run_calibration.py        score 10^7 LHS parameter combinations against empirical data
  run_predict_from_csv.py   predict invasion curves for user-specified parameters
pipeline/                 Steps 01-06 with the exact settings used in the study
analysis/figures.Rmd      Fig. 2-5, Fig. S1-S3, Table 2 and statistical tests
environment/              conda environments
data/
  empirical/                observed P-element copy numbers (Kofler et al. 2018, 2022); Hill et al. 2016 Fig. S6
  params/                   LHS parameter designs used for the SLiM simulations
  sims/<model>/             summarised SLiM simulations: training, validation, test (gzip-compressed)
models/<model>/           selected GP checkpoint, training log, test-set predictions
results/
  sensitivity/<model>/      Sobol' indices (first-order, total, second-order) for generations 10-100
  calibration/<model>/      top-ranked calibration results (see "Calibration results" below)
  calibration/FigS*_*.tsv   pre-binned calibration results for Fig. S2 and Fig. S3
  predictions/<model>/      GP predictions for the top-ranked parameter combinations
  slim_best_fit/<model>_<regime>/   100 SLiM replicates for the top-ranked parameter combinations
figures/                  output of analysis/figures.Rmd
```

Naming: the *basic* model was called *default* earlier in the project. The Python scripts still use `--model-type default | excision | excision-paramutation`, and some IDs inside result files contain `default`.

## Model variants and selected GPs

| Model | SLiM script | `--model-type` | Parameters | Training / validation / test simulations | Selected GP |
|---|---|---|---|---|---|
| basic | `slim/basic.slim` | `default` | 5 | 1,500 / 3,000 / 5,000 | `models/basic/P-GP-29.pth` |
| excision | `slim/excision.slim` | `excision` | 6 | 2,000 / 4,000 / 7,000 | `models/excision/P-GP-27.pth` |
| paramutation | `slim/paramutation.slim` | `excision-paramutation` | 7 | 2,500 / 5,000 / 10,000 | `models/paramutation/P-GP-9.pth` |

Each parameter combination was simulated 100 times; the GPs are trained on the mean P-element copy number per haploid genome at generations 10, 20, …, 100.

## Reproducing the figures

Clone this repository and knit `analysis/figures.Rmd` (R ≥ 4.2; packages: dplyr, tidyr, ggplot2, patchwork, purrr, tibble). Everything it needs is in the repository; figures are written to `figures/`.

| Output | Inputs |
|---|---|
| Fig. 2, Fig. S1 | `models/<model>/P-GP-predict.tsv.gz` (GP test-set predictions vs. SLiM) |
| Fig. 3, Fig. 4 | `results/sensitivity/<model>/SA_all_gens*.tsv` |
| Fig. 5A | `data/empirical/`, `results/predictions/`, `results/slim_best_fit/` |
| Fig. 5B, Table 2, Wilcoxon tests | `results/calibration/<model>/calibration_top1000.tsv.gz` |
| Fig. S2, Fig. S3 | `results/calibration/FigS2_NRMSE_histogram.tsv`, `FigS3_paramutation_binned.tsv` |

## Re-running the analysis

The scripts in `pipeline/` document every step with the settings used in the study. They write to `*_rerun/` folders so that the shipped results are never overwritten.

| Step | Script | Hardware used | Environment |
|---|---|---|---|
| 1. SLiM simulations | `pipeline/01_simulate.sh` | SLURM cluster | `slim_env.yml`, `gwf_env.yml` |
| 2. GP training | `pipeline/02_train_gps.sh` | NVIDIA L40S GPU | `gp_gpu.yml` |
| 3. Sobol' sensitivity analysis | `pipeline/03_sensitivity_analysis.sh` | GPU | `gp_gpu.yml` |
| 4. Calibration | `pipeline/04_calibration.sh` | GPU | `gp_gpu.yml` |
| 5. GP predictions, top-ranked combinations | `pipeline/05_predict_best_fit.sh` | GPU or CPU | `gp_gpu.yml` |
| 6. SLiM runs, top-ranked combinations | `pipeline/06_slim_best_fit.sh` | any | `slim_env.yml` |

The LHS designs (`data/params/`) and GP training are not seeded, so use the shipped parameter files and checkpoints for exact reproduction. Calibration seeds are set in `pipeline/04_calibration.sh`.

The initial P-element copy-number distribution in the SLiM models is a negative binomial whose variance (`TE_VAR = 44.26287`) was estimated with `scripts/estimate_NBD_params.R`.

### Using the trained GPs

To predict P-element invasion curves for your own parameter combinations:

```bash
conda env create -f environment/gp_gpu.yml
conda activate pele3-gp

# 1. write a template CSV with the right columns
python scripts/run_predict_from_csv.py --model-type default \
  --train-data data/sims/basic/training_data.tsv.gz --write-template my_params.csv

# 2. fill in my_params.csv, then predict
python scripts/run_predict_from_csv.py --model-type default \
  --checkpoint models/basic/P-GP-29.pth \
  --train-data data/sims/basic/training_data.tsv.gz \
  --input-csv my_params.csv --out-dir my_predictions
```

`.tsv.gz` files can be passed directly to all scripts (pandas and R read them without unzipping). The training data are required because GP inputs are normalised by the parameter ranges in the training set. Predictions outside those ranges are extrapolations.

## Calibration results

The calibration scores 10^7 parameter combinations per model, which is ~1.5 GB of output and too large for GitHub. The repository therefore contains summaries made with `tools/summarize_calibration.R`:

- `results/calibration/<model>/calibration_top1000.tsv.gz`: the 1,000 best parameter combinations for the hot and for the cold regime (lowest `sum_NRMSE_hot` / `sum_NRMSE_cold`). Fig. 5B, Table 2 and the Wilcoxon tests use the top 100.
- `results/calibration/FigS2_NRMSE_histogram.tsv`: histogram (100 bins) of log10(NRMSE_sum) over all 10^7 combinations.
- `results/calibration/FigS3_paramutation_binned.tsv`: minimum NRMSE_sum per f_paramuts × α bin (25 quantile bins each), paramutation model.

The full results can be regenerated with `pipeline/04_calibration.sh`, which uses the seeds from the study.

## Data sources

The empirical P-element copy numbers are taken from Kofler et al. (2018) *Genome Research* 28:824–835 and Kofler et al. (2022) *Mol Biol Evol* 39:msac141 (Table S2).

## Use of AI assistance

This repository was assembled with the help of Claude (Anthropic), an AI assistant, from the author's larger project folder. Claude selected the scripts, data and results needed for the preprint, and wrote the README, the `pipeline/` and `tools/` scripts, and a cleaned copy of the figure script (`analysis/figures.Rmd`, with repository-relative paths). The analysis code itself (SLiM models, Python and R scripts) was written by the author and copied unchanged, except for configurable paths in `scripts/simulation/workflow.py` and `scripts/estimate_NBD_params.R`. The author reviewed the repository and is responsible for its content.

## License

GPL-3.0 (see `LICENSE`).
