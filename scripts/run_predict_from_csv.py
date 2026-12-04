#!/usr/bin/env python3
"""
CSV-Driven Prediction — Gaussian Process Surrogate (GenomeDK GPU edition)
============================================================================
Predicts P-element copy-number invasion curves for specific parameter
combinations supplied by the user in a CSV file, using the same multi-task
GP surrogate model trained in train-GPs.ipynb.

Each row of the input CSV is one parameter combination; the script predicts
the full invasion curve (all generations) for every row.

Usage
-----
  # Get a template CSV with the right columns for your model type:
  python run_predict_from_csv.py --model-type default --write-template params.csv

  # Fill in params.csv, then predict:
  python run_predict_from_csv.py \
      --checkpoint  /path/to/P-GP-32.pth \
      --train-data  /path/to/training_data.tsv \
      --out-dir     /path/to/output \
      --input-csv   params.csv

See --help for all options.
"""

import os
import sys
import json
import logging
import argparse
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import gpytorch
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe on cluster nodes
import matplotlib.pyplot as plt
import matplotlib.cm as cm

warnings.filterwarnings("ignore", category=gpytorch.utils.warnings.NumericalWarning)


# ── Logging ───────────────────────────────────────────────────────────────────

def setup_logging(log_path: str) -> logging.Logger:
    logger = logging.getLogger("PredictCSV")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s  %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


# ── GP model (must match the training architecture exactly) ───────────────────

class MultitaskGPModel(gpytorch.models.ExactGP):
    """Multi-output GP with correlated outputs via MultitaskKernel."""
    def __init__(self, train_x, train_y, likelihood,
                 num_tasks, num_input_dims, rank=1):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.MultitaskMean(
            gpytorch.means.ConstantMean(), num_tasks=num_tasks
        )
        self.covar_module = gpytorch.kernels.MultitaskKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=num_input_dims),
            num_tasks=num_tasks,
            rank=rank,
        )

    def forward(self, x):
        return gpytorch.distributions.MultitaskMultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )


# ── Checkpoint helpers ────────────────────────────────────────────────────────

def load_checkpoint(path, model, likelihood, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    likelihood.load_state_dict(ckpt["likelihood_state_dict"])
    model.to(device)
    likelihood.to(device)
    return model, likelihood, ckpt.get("metadata", {})


# ── Prediction helpers ────────────────────────────────────────────────────────

def gp_predict_batch(x_normalized, model, likelihood):
    """Return posterior mean for a single batch (already on device)."""
    model.eval()
    likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        preds = likelihood(model(x_normalized))
    return preds.mean


def gp_predict_large(x_normalized, model, likelihood, batch_size, device, logger):
    """
    Predict in mini-batches to avoid GPU OOM for large inputs.
    Returns posterior mean tensor of shape (N, num_tasks) on CPU.
    """
    N = x_normalized.shape[0]
    all_means = []
    n_batches = (N + batch_size - 1) // batch_size
    logger.info(f"  Running GP predictions in {n_batches} batches "
                f"(batch_size={batch_size:,}, N={N:,}) ...")
    for i in range(0, N, batch_size):
        batch = x_normalized[i: i + batch_size].to(device)
        mean_i = gp_predict_batch(batch, model, likelihood).cpu()
        all_means.append(mean_i)
        if (i // batch_size + 1) % max(1, n_batches // 5) == 0:
            logger.info(f"    batch {i // batch_size + 1}/{n_batches} done")
    logger.info("  GP predictions complete.")
    return torch.cat(all_means, dim=0)


# ── Training-data helpers (only used to get normalization bounds) ─────────────

def filter_data_by_GEN(data_path, values):
    df = pd.read_csv(data_path, sep="\t", header=0)
    df["GEN"] = df["GEN"] - 1          # 1-based SLiM → 0-based
    return df[df["GEN"].isin(values)]


def select_columns_by_names(df, column_names):
    gen0 = df[df["GEN"] == 0]
    if gen0.empty:
        raise ValueError(
            "No rows with GEN == 0 found. Check that TIME_POINTS[0] == 0 "
            "and that your data includes the ancestral generation."
        )
    missing_cols = [c for c in column_names if c not in gen0.columns]
    if missing_cols:
        raise ValueError(
            f"Column(s) not found in data: {missing_cols}. "
            f"Check INPUT_PARAMS matches your simulation output headers."
        )
    params = gen0[column_names].to_numpy(dtype="float", copy=True)
    return torch.from_numpy(params).float().contiguous()


def get_CN_for_GEN(df, gen):
    sub = df[df["GEN"] == gen]
    if sub.empty:
        return None
    return (torch.from_numpy(sub["CN_Hap_mean"]
                             .to_numpy(dtype="float", copy=True))
            .float().contiguous().flatten())


def prep_data(data_path, input_params, time_points):
    df  = filter_data_by_GEN(data_path=data_path, values=time_points)
    x   = select_columns_by_names(df=df, column_names=input_params)
    y_cols = [get_CN_for_GEN(df, gen) for gen in time_points[1:]]
    missing = [time_points[i + 1] for i, col in enumerate(y_cols) if col is None]
    if missing:
        raise ValueError(f"No data found for generation(s): {missing}")
    y = torch.stack(y_cols, dim=-1)
    return x, y


# ── CSV helpers ───────────────────────────────────────────────────────────────

def write_template_csv(path, input_params, midpoints, x_min, x_max):
    """Write a template CSV with the right columns for this model type."""
    rows = {
        "id": ["example_midpoint", "example_low", "example_high"],
    }
    for i, name in enumerate(input_params):
        rows[name] = [midpoints[name], float(x_min[i]), float(x_max[i])]
    pd.DataFrame(rows).to_csv(path, index=False)


def load_input_csv(csv_path, input_params, id_column):
    """
    Load and validate the user-supplied parameter-combination CSV.

    Returns
    -------
    df       : the raw input DataFrame
    ids      : list[str] — a label for every row (id column, or "row_N")
    id_source: str — where the ids came from, for logging
    """
    df = pd.read_csv(csv_path)

    missing = [c for c in input_params if c not in df.columns]
    if missing:
        raise ValueError(
            f"Input CSV is missing required parameter column(s): {missing}. "
            f"Required columns for this model type: {input_params}. "
            f"Run with --write-template to generate a correctly-formatted CSV."
        )

    extra = [c for c in df.columns if c not in input_params and c != id_column]
    if extra:
        print(f"Note: ignoring extra CSV column(s) not used for prediction: {extra}")

    nan_rows = df[input_params].isna().any(axis=1)
    if nan_rows.any():
        bad = df.index[nan_rows].tolist()
        raise ValueError(f"Missing/NaN parameter values in CSV row(s) (0-indexed): {bad}")

    if id_column and id_column in df.columns:
        ids = df[id_column].astype(str).tolist()
        id_source = f"'{id_column}' column"
    else:
        ids = [f"row_{i}" for i in range(len(df))]
        id_source = "row index (no id column found)"

    return df, ids, id_source


def check_extrapolation(df, input_params, x_min_cpu, x_max_cpu, logger):
    """Warn (but do not fail) if any requested value falls outside the
    training-data range for that parameter — the GP is extrapolating there."""
    any_flagged = False
    for i, name in enumerate(input_params):
        lo, hi = float(x_min_cpu[i]), float(x_max_cpu[i])
        out_of_range = df.index[(df[name] < lo) | (df[name] > hi)].tolist()
        if out_of_range:
            any_flagged = True
            logger.warning(
                f"  '{name}' is outside the training range [{lo:.6g}, {hi:.6g}] "
                f"for CSV row(s) {out_of_range} — GP predictions there are "
                f"extrapolations and may be unreliable."
            )
    if not any_flagged:
        logger.info("  All requested parameter values are within the training-data range.")
    return any_flagged


def build_long_df(ids, df_input, pred_mean, input_params, pred_gens):
    """Reshape (N, num_tasks) GP predictions into a tidy long-format DataFrame."""
    n, T = pred_mean.shape
    id_col = np.repeat(np.array(ids, dtype=object), T)
    gens = np.tile(np.asarray(pred_gens), n)
    cn = pred_mean.numpy().ravel()
    long_df = pd.DataFrame({"id": id_col, "generation": gens, "CN_pred": cn})
    # attach the input parameters (repeated per generation) for convenience
    for name in input_params:
        long_df[name] = np.repeat(df_input[name].to_numpy(), T)
    cols = ["id"] + input_params + ["generation", "CN_pred"]
    return long_df[cols]


def build_wide_df(ids, df_input, pred_mean, input_params, pred_gens):
    """One row per input combination, one column per generation."""
    wide_df = pd.DataFrame({"id": ids})
    for name in input_params:
        wide_df[name] = df_input[name].to_numpy()
    pred_np = pred_mean.numpy()
    for t, gen in enumerate(pred_gens):
        wide_df[f"CN_pred_gen{gen}"] = pred_np[:, t]
    return wide_df


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_curves(long_df, ids, pred_gens, out_dir, max_legend=15):
    """Predicted invasion curves, one line per input row."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    n = len(ids)

    if n <= max_legend:
        colors = cm.tab20(np.linspace(0, 1, n)) if n > 10 else cm.tab10(np.linspace(0, 1, n))
        for i, row_id in enumerate(ids):
            sub = long_df[long_df["id"] == row_id].sort_values("generation")
            ax.plot(sub["generation"], sub["CN_pred"],
                    marker="o", markersize=4, linewidth=1.8,
                    color=colors[i], label=str(row_id))
        ax.legend(fontsize=8, loc="best", ncol=1 if n <= 8 else 2)
    else:
        cmap = cm.viridis
        norm = plt.Normalize(vmin=0, vmax=n - 1)
        for i, row_id in enumerate(ids):
            sub = long_df[long_df["id"] == row_id].sort_values("generation")
            ax.plot(sub["generation"], sub["CN_pred"],
                    linewidth=1.2, alpha=0.75, color=cmap(norm(i)))
        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        fig.colorbar(sm, ax=ax, label="row index in input CSV")

    ax.set_xlabel("Generation", fontsize=11)
    ax.set_ylabel("Predicted CN (CN_Hap_mean)", fontsize=11)
    ax.set_xticks(pred_gens)
    ax.set_title("Predicted Invasion Curves for User-Supplied Parameter Combinations",
                fontsize=12)
    plt.tight_layout()
    path = os.path.join(out_dir, "predicted_invasion_curves.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Predict P-element invasion curves for user-supplied "
                    "parameter combinations from a GP surrogate model (GenomeDK GPU)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # paths
    p.add_argument("--checkpoint",  default=None,
                   help="Path to the .pth checkpoint from train-GPs.ipynb "
                        "(not needed with --write-template)")
    p.add_argument("--train-data",  default=None,
                   help="Path to training_data.tsv — used for input normalization "
                        "and for midpoints/bounds in --write-template "
                        "(not needed for prediction beyond that)")
    p.add_argument("--out-dir",     default="./predict_results",
                   help="Directory where all outputs will be written")
    p.add_argument("--input-csv",   default=None,
                   help="CSV of parameter combinations to predict. One row per "
                        "combination; columns must include every input parameter "
                        "for the chosen --model-type. An optional 'id' column "
                        "(or set via --id-column) labels each row in the outputs.")
    p.add_argument("--id-column",   default="id",
                   help="Name of the CSV column to use as a row label/id, "
                        "if present")

    # model
    p.add_argument("--model-type",  default="default",
                   choices=["default", "excision", "excision-paramutation"],
                   help="GP model type (must match the checkpoint)")
    p.add_argument("--task-rank",   type=int, default=1,
                   help="MultitaskKernel rank (must match training)")

    # convenience: generate an empty/example CSV and exit
    p.add_argument("--write-template", type=str, default=None, metavar="PATH",
                   help="Write a template input CSV with the correct columns "
                        "for --model-type to PATH and exit (requires --train-data "
                        "to fill in example values; no checkpoint needed).")

    # GPU / performance
    p.add_argument("--pred-batch-size", type=int, default=4096,
                   help="Mini-batch size for GP predictions (tune to GPU memory)")
    p.add_argument("--device", type=str, default="auto",
                   help="'cuda', 'cpu', or 'auto' (picks CUDA if available)")

    args = p.parse_args()

    if args.write_template is None:
        if not args.checkpoint or not args.train_data or not args.input_csv:
            p.error("--checkpoint, --train-data, and --input-csv are all required "
                    "unless --write-template is used.")
    else:
        if not args.train_data:
            p.error("--write-template requires --train-data (to compute example "
                    "midpoints/bounds).")

    return args


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── Model config (must match training / SA / grid scripts) ──────────────
    BASE_PARAMS  = ["trans_prob", "sel_alpha", "sel_beta", "p_in_PI", "p_te"]
    EXTRA_PARAMS = {
        "default":               [],
        "excision":              ["p_exc"],
        "excision-paramutation": ["p_exc", "p_para"],
    }
    INPUT_PARAMS = BASE_PARAMS + EXTRA_PARAMS[args.model_type]
    TIME_POINTS  = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    PRED_GENS    = TIME_POINTS[1:]
    NUM_TASKS    = len(PRED_GENS)

    # ── --write-template mode: no checkpoint / GPU needed ────────────────────
    if args.write_template is not None:
        train_x, _ = prep_data(args.train_data, INPUT_PARAMS, TIME_POINTS)
        x_min_cpu = train_x.min(dim=0).values
        x_max_cpu = train_x.max(dim=0).values
        midpoints = {name: float((x_min_cpu[i] + x_max_cpu[i]) / 2.0)
                     for i, name in enumerate(INPUT_PARAMS)}
        write_template_csv(args.write_template, INPUT_PARAMS, midpoints,
                           x_min_cpu, x_max_cpu)
        print(f"Template CSV written to: {args.write_template}")
        print(f"Columns: id, {', '.join(INPUT_PARAMS)}")
        print("Edit the rows (or add more) and re-run with --input-csv.")
        return

    # ── Normal prediction mode ────────────────────────────────────────────────
    os.makedirs(args.out_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path  = os.path.join(args.out_dir, f"predict_run_{timestamp}.log")
    logger    = setup_logging(log_path)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"Using device: {device}")
    if device.type == "cuda":
        logger.info(f"  GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    logger.info(f"Model type   : {args.model_type}")
    logger.info(f"Input params : {INPUT_PARAMS}")

    # ── Load training data → normalization bounds ────────────────────────────
    logger.info("Loading training data (for normalization bounds) ...")
    train_x, train_y = prep_data(args.train_data, INPUT_PARAMS, TIME_POINTS)
    x_min_cpu = train_x.min(dim=0).values
    x_max_cpu = train_x.max(dim=0).values

    x_min_dev = x_min_cpu.to(device)
    x_max_dev = x_max_cpu.to(device)

    def normalize(x: torch.Tensor) -> torch.Tensor:
        x_dev = x.to(device)
        return (x_dev - x_min_dev) / (x_max_dev - x_min_dev)

    train_x_n = normalize(train_x)
    train_y   = train_y.to(device)

    # ── Load & validate input CSV ─────────────────────────────────────────────
    logger.info(f"Loading input CSV: {args.input_csv}")
    df_input, ids, id_source = load_input_csv(args.input_csv, INPUT_PARAMS, args.id_column)
    logger.info(f"  {len(df_input)} parameter combination(s) loaded. Row labels from {id_source}.")
    check_extrapolation(df_input, INPUT_PARAMS, x_min_cpu, x_max_cpu, logger)

    # ── Build model & load checkpoint ────────────────────────────────────────
    logger.info("Building GP model ...")
    likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(
        num_tasks=NUM_TASKS).to(device)
    model = MultitaskGPModel(
        train_x_n, train_y, likelihood,
        num_tasks=NUM_TASKS,
        num_input_dims=len(INPUT_PARAMS),
        rank=args.task_rank,
    ).to(device)

    model, likelihood, ckpt_meta = load_checkpoint(
        args.checkpoint, model, likelihood, device
    )
    n_params = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)
    logger.info(f"Checkpoint loaded: {args.checkpoint}")
    logger.info(f"Trainable parameters: {n_params:,}")
    if ckpt_meta:
        logger.info(f"Checkpoint metadata: {ckpt_meta}")

    # ── Predict ────────────────────────────────────────────────────────────────
    logger.info("=== Running GP predictions ===")
    X = df_input[INPUT_PARAMS].to_numpy(dtype=float)
    x_raw = torch.from_numpy(X).float()
    x_n   = normalize(x_raw)

    pred_mean = gp_predict_large(x_n, model, likelihood, args.pred_batch_size,
                                 device, logger)
    logger.info(f"  Predicted CN: mean={pred_mean.mean():.3f}  "
                f"std={pred_mean.std():.3f}  "
                f"min={pred_mean.min():.3f}  max={pred_mean.max():.3f}")

    # ── Save results ──────────────────────────────────────────────────────────
    long_df = build_long_df(ids, df_input, pred_mean, INPUT_PARAMS, PRED_GENS)
    wide_df = build_wide_df(ids, df_input, pred_mean, INPUT_PARAMS, PRED_GENS)

    out_long = os.path.join(args.out_dir, "predictions_long.tsv")
    long_df.to_csv(out_long, sep="\t", index=False)
    logger.info(f"  Saved → {out_long}")

    out_wide = os.path.join(args.out_dir, "predictions_wide.tsv")
    wide_df.to_csv(out_wide, sep="\t", index=False)
    logger.info(f"  Saved → {out_wide}")

    metadata = {
        "model_type":   args.model_type,
        "input_params": INPUT_PARAMS,
        "pred_gens":    PRED_GENS,
        "checkpoint":   args.checkpoint,
        "train_data":   args.train_data,
        "input_csv":    args.input_csv,
        "id_source":    id_source,
        "n_combinations": len(df_input),
    }
    out_meta = os.path.join(args.out_dir, "predict_run_metadata.json")
    with open(out_meta, "w") as fh:
        json.dump(metadata, fh, indent=2)
    logger.info(f"  Saved → {out_meta}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    logger.info("=== Generating plot ===")
    path_curves = plot_curves(long_df, ids, PRED_GENS, args.out_dir)
    logger.info(f"  Saved → {path_curves}")

    # ── Final file listing ────────────────────────────────────────────────────
    logger.info(f"\nAll output files in: {args.out_dir}")
    for fname in sorted(os.listdir(args.out_dir)):
        fpath = os.path.join(args.out_dir, fname)
        size  = os.path.getsize(fpath)
        logger.info(f"  {fname:<50}  {size:>10,} bytes")

    logger.info("Done.")


if __name__ == "__main__":
    main()
