#!/usr/bin/env python3
"""
Variance-Based Sensitivity Analysis — Gaussian Process Surrogate (GenomeDK GPU edition)
========================================================================================
Runs Sobol' sensitivity analysis (Analyses A, B, C, and optional focused SA)
on a multi-task GP model that predicts P-element copy-number trajectories.

Usage
-----
  python run_sensitivity_analysis.py [OPTIONS]

See --help for all options.
"""

import os
import sys
import json
import logging
import argparse
import warnings
from copy import deepcopy
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import gpytorch
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe on cluster nodes
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol as sobol_analyze

warnings.filterwarnings("ignore", category=gpytorch.utils.warnings.NumericalWarning)


# ── Logging ───────────────────────────────────────────────────────────────────

def setup_logging(log_path: str) -> logging.Logger:
    logger = logging.getLogger("SA")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s  %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    # console
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    # file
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
    """
    Return posterior mean for a single batch (already on device).
    Shape: (N_batch, num_tasks)
    """
    model.eval()
    likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        preds = likelihood(model(x_normalized))
    return preds.mean


def gp_predict_large(x_normalized, model, likelihood, batch_size, device, logger):
    """
    Predict in mini-batches to avoid GPU OOM for large Sobol' samples.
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


# ── Data helpers ──────────────────────────────────────────────────────────────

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


# ── SA helpers ────────────────────────────────────────────────────────────────

def build_sa_problem(input_params, x_min_cpu, x_max_cpu,
                     param_bounds_override=None):
    """
    Build SALib problem dict.  Bounds default to the training-data min/max.
    Use param_bounds_override to restrict specific parameters for a focused SA.
    """
    bounds = [[float(lo), float(hi)]
              for lo, hi in zip(x_min_cpu.tolist(), x_max_cpu.tolist())]

    if param_bounds_override:
        for key, rng in param_bounds_override.items():
            if key not in input_params:
                print(f"Warning: '{key}' not a valid parameter — skipping.")
                continue
            idx = input_params.index(key)
            bounds[idx] = list(rng)

    # SALib requires lo < hi
    for i, (lo, hi) in enumerate(bounds):
        if lo >= hi:
            bounds[i][1] = lo + 1e-8

    return {"num_vars": len(input_params), "names": input_params, "bounds": bounds}


def run_sobol_sa(y_values, problem, calc_second_order=True):
    """
    Run Sobol' analysis and return tidy DataFrames for first/total and
    second-order indices.
    """
    sa = sobol_analyze.analyze(
        problem, y_values,
        print_to_console=False,
        calc_second_order=calc_second_order,
    )

    first_total_df = pd.DataFrame({
        "parameter": problem["names"],
        "S1":        sa["S1"],
        "S1_conf":   sa["S1_conf"],
        "ST":        sa["ST"],
        "ST_conf":   sa["ST_conf"],
    })

    second_order_records = []
    if calc_second_order and "S2" in sa:
        names = problem["names"]
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                second_order_records.append({
                    "parameter_1": names[i],
                    "parameter_2": names[j],
                    "S2":          sa["S2"][i, j],
                    "S2_conf":     sa["S2_conf"][i, j],
                })

    second_order_df = (
        pd.DataFrame(second_order_records)
        .sort_values("S2", ascending=False, na_position="last")
        .reset_index(drop=True)
    )
    return first_total_df, second_order_df


def sample_and_predict(problem, pow2_n, model, likelihood, normalize_fn,
                       device, pred_batch_size, logger, calc_second_order=True):
    """
    Draw a Sobol' quasi-random sample, normalize it, and run the GP in batches.

    Returns
    -------
    param_values : numpy array (N_samples, n_params)  — raw (unnormalized)
    pred_mean    : torch tensor (N_samples, num_tasks) — GP posterior mean (CPU)
    """
    param_values = sobol_sample.sample(
        problem, N=2**pow2_n, calc_second_order=calc_second_order
    )
    logger.info(f"  Sobol' sample size: {len(param_values):,} points")

    # NOTE: keep param_values on CPU for SALib; only send normalized version to GPU
    x_raw = torch.from_numpy(param_values).float()
    x_n   = normalize_fn(x_raw)     # normalize_fn handles device placement

    pred_mean = gp_predict_large(x_n, model, likelihood, pred_batch_size,
                                 device, logger)
    return param_values, pred_mean


# ── Plotting helpers ──────────────────────────────────────────────────────────

def plot_single_gen(sa_df, sa_single_gen, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, col, conf_col, label, color in [
        (axes[0], "S1", "S1_conf", "First-order (S1)", "steelblue"),
        (axes[1], "ST", "ST_conf", "Total effect (ST)", "coral"),
    ]:
        ax.barh(sa_df["parameter"], sa_df[col],
                xerr=sa_df[conf_col], color=color, alpha=0.85,
                capsize=4, edgecolor="white")
        ax.set_xlabel("Sobol' index", fontsize=11)
        ax.set_title(label, fontsize=12)
        ax.axvline(0, color="grey", linewidth=0.8, linestyle="--")
        ax.set_xlim(-0.5, 1.5)
    fig.suptitle(f"Sensitivity Analysis — Generation {sa_single_gen}",
                 fontsize=13, y=1.02)
    plt.tight_layout()
    path = os.path.join(out_dir, f"SA_single_gen{sa_single_gen}.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_timeseries(sa_b, input_params, pred_gens, out_dir):
    colors = cm.tab10(np.linspace(0, 1, len(input_params)))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    for ax, col, conf_col, title in [
        (axes[0], "S1", "S1_conf", "First-Order Index (S1)"),
        (axes[1], "ST", "ST_conf", "Total-Effect Index (ST)"),
    ]:
        for i, param in enumerate(input_params):
            sub = sa_b[sa_b["parameter"] == param].sort_values("time_point")
            ax.plot(sub["time_point"], sub[col],
                    marker="o", linewidth=1.8, markersize=5,
                    color=colors[i], label=param)
            ax.fill_between(
                sub["time_point"],
                sub[col] - sub[conf_col],
                sub[col] + sub[conf_col],
                color=colors[i], alpha=0.15
            )
        ax.set_xlabel("Generation", fontsize=11)
        ax.set_ylabel("Sobol' index", fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.set_xticks(pred_gens)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=9, loc="upper right")
        ax.axhline(0, color="grey", linewidth=0.7, linestyle="--")
    fig.suptitle("Sensitivity Indices Across the Invasion Trajectory",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    path = os.path.join(out_dir, "SA_timeseries_trajectories.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_heatmap(sa_b, input_params, num_tasks, pred_gens, out_dir):
    pivot_ST = sa_b.pivot(index="parameter", columns="time_point", values="ST")
    pivot_S1 = sa_b.pivot(index="parameter", columns="time_point", values="S1")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, pivot, title in [
        (axes[0], pivot_S1, "First-Order Index (S1)"),
        (axes[1], pivot_ST, "Total-Effect Index (ST)"),
    ]:
        im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd",
                       vmin=0, vmax=pivot_ST.values.max())
        ax.set_xticks(range(num_tasks))
        ax.set_xticklabels(pred_gens)
        ax.set_yticks(range(len(input_params)))
        ax.set_yticklabels(pivot.index)
        ax.set_xlabel("Generation", fontsize=11)
        ax.set_title(title, fontsize=12)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Sobol' Index Heatmap", fontsize=13, y=1.01)
    plt.tight_layout()
    path = os.path.join(out_dir, "SA_heatmap.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_aggregate(sa_c, input_params, out_dir):
    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(input_params))
    w = 0.35
    ax.bar(x - w/2, sa_c["S1"], w, yerr=sa_c["S1_conf"],
           label="S1 (first-order)", color="steelblue", alpha=0.85, capsize=4)
    ax.bar(x + w/2, sa_c["ST"], w, yerr=sa_c["ST_conf"],
           label="ST (total effect)", color="coral", alpha=0.85, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(input_params, rotation=30, ha="right")
    ax.set_ylabel("Sobol' index", fontsize=11)
    ax.set_title("Mean CN (all generations)", fontsize=12)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=9)
    ax.axhline(0, color="grey", linewidth=0.7, linestyle="--")
    fig.suptitle("Aggregate Sensitivity Analysis", fontsize=13, y=1.01)
    plt.tight_layout()
    path = os.path.join(out_dir, "SA_CN_mean.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Sobol' SA for P-element GP surrogate model (GenomeDK GPU)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # paths
    p.add_argument("--checkpoint",  required=True,
                   help="Path to the .pth checkpoint from train-GPs.ipynb")
    p.add_argument("--train-data",  required=True,
                   help="Path to training_data.tsv")
    p.add_argument("--out-dir",     default="./sa_results",
                   help="Directory where all outputs will be written")

    # model
    p.add_argument("--model-type",  default="default",
                   choices=["default", "excision", "excision-paramutation"],
                   help="GP model type (must match the checkpoint)")
    p.add_argument("--task-rank",   type=int, default=1,
                   help="MultitaskKernel rank (must match training)")

    # SA settings
    p.add_argument("--sa-pow2",     type=int, default=12,
                   help="Sobol' sample exponent: N = 2^sa_pow2 "
                        "(10 ≈ 12k evals, 12 ≈ 49k, 14 ≈ 196k)")
    p.add_argument("--sa-single-gen", type=int, default=100,
                   help="Generation for Analysis A (single time-point)")
    p.add_argument("--no-second-order", action="store_true",
                   help="Skip second-order Sobol' indices (faster, less memory)")

    # focused SA
    p.add_argument("--focused-bounds", type=str, default=None,
                   help="JSON string of parameter-bound overrides for focused SA, "
                        "e.g. '{\"trans_prob\":[0.15,0.20]}'")

    # GPU / performance
    p.add_argument("--pred-batch-size", type=int, default=4096,
                   help="Mini-batch size for GP predictions (tune to GPU memory)")
    p.add_argument("--device", type=str, default="auto",
                   help="'cuda', 'cpu', or 'auto' (picks CUDA if available)")

    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path  = os.path.join(args.out_dir, f"sa_run_{timestamp}.log")
    logger    = setup_logging(log_path)

    # ── Device ────────────────────────────────────────────────────────────────
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"Using device: {device}")
    if device.type == "cuda":
        logger.info(f"  GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ── Model config ──────────────────────────────────────────────────────────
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
    calc_s2      = not args.no_second_order

    logger.info(f"Model type   : {args.model_type}")
    logger.info(f"Input params : {INPUT_PARAMS}")
    logger.info(f"SA pow2      : {args.sa_pow2}  "
                f"→ {2**args.sa_pow2 * (2*len(INPUT_PARAMS)+2):,} model evals")
    logger.info(f"Second-order : {calc_s2}")

    assert args.sa_single_gen in PRED_GENS, \
        f"--sa-single-gen={args.sa_single_gen} is not in PRED_GENS={PRED_GENS}"

    # ── Load & normalize training data ────────────────────────────────────────
    logger.info("Loading training data ...")
    train_x, train_y = prep_data(args.train_data, INPUT_PARAMS, TIME_POINTS)
    x_min_cpu = train_x.min(dim=0).values   # stay on CPU for SALib bound extraction
    x_max_cpu = train_x.max(dim=0).values

    x_min_dev = x_min_cpu.to(device)
    x_max_dev = x_max_cpu.to(device)

    def normalize(x: torch.Tensor) -> torch.Tensor:
        """Normalize raw parameter tensor to [0,1].  Works on any device."""
        x_dev = x.to(device)
        return (x_dev - x_min_dev) / (x_max_dev - x_min_dev)

    train_x_n = normalize(train_x)
    train_y   = train_y.to(device)

    # ── Build model ──────────────────────────────────────────────────────────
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
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Checkpoint loaded: {args.checkpoint}")
    logger.info(f"Trainable parameters: {n_params:,}")
    if ckpt_meta:
        logger.info(f"Checkpoint metadata: {ckpt_meta}")

    # ── Build SA problem ─────────────────────────────────────────────────────
    problem = build_sa_problem(INPUT_PARAMS, x_min_cpu, x_max_cpu)
    print(problem)
    print(problem.keys())
    print(type(problem))

    # =========================================================================
    # Analysis A — Single time-point SA
    # =========================================================================
    logger.info(f"=== Analysis A: Single time-point SA (gen {args.sa_single_gen}) ===")
    param_values_A, pred_mean_A = sample_and_predict(
        problem, args.sa_pow2, model, likelihood, normalize,
        device, args.pred_batch_size, logger, calc_s2
    )

    task_idx_A = PRED_GENS.index(args.sa_single_gen)
    y_A = pred_mean_A[:, task_idx_A].numpy()
    logger.info(f"  Output stats gen {args.sa_single_gen}: "
                f"mean={y_A.mean():.3f}  std={y_A.std():.3f}  "
                f"min={y_A.min():.3f}  max={y_A.max():.3f}")

    sa_A, _ = run_sobol_sa(y_A, problem, calc_s2)
    sa_A.insert(0, "time_point", args.sa_single_gen)

    out_A = os.path.join(args.out_dir, f"SA_single_gen{args.sa_single_gen}.tsv")
    sa_A.to_csv(out_A, sep="\t", index=False)
    logger.info(f"  Saved → {out_A}")
    plot_single_gen(sa_A, args.sa_single_gen, args.out_dir)

    # =========================================================================
    # Analysis B — SA across all time points (reuse A's sample)
    # =========================================================================
    logger.info("=== Analysis B: SA for all time points ===")
    # Reuse the Sobol' sample from Analysis A — no extra GP calls needed.
    pred_mean_B    = pred_mean_A

    records_B       = []
    second_order_B  = []
    for task_idx, gen in enumerate(PRED_GENS):
        y_t = pred_mean_B[:, task_idx].numpy()
        sa_t, sa2_t = run_sobol_sa(y_t, problem, calc_s2)
        sa_t.insert(0,  "time_point", gen)
        sa2_t.insert(0, "time_point", gen)
        records_B.append(sa_t)
        second_order_B.append(sa2_t)
        top_s1 = sa_t.loc[sa_t["S1"].idxmax(), "parameter"]
        top_st = sa_t.loc[sa_t["ST"].idxmax(), "parameter"]
        logger.info(f"  gen {gen:>4}: "
                    f"top S1={top_s1} ({sa_t['S1'].max():.4f})  |  "
                    f"top ST={top_st} ({sa_t['ST'].max():.4f})")

    sa_B  = pd.concat(records_B,      ignore_index=True)
    sa2_B = pd.concat(second_order_B, ignore_index=True)

    out_B = os.path.join(args.out_dir, "SA_all_gens.tsv")
    sa_B.to_csv(out_B, sep="\t", index=False)
    logger.info(f"  Saved → {out_B}")

    out_B_s2 = os.path.join(args.out_dir, "SA_all_gens_second_order.tsv")
    sa2_B.to_csv(out_B_s2, sep="\t", index=False)
    logger.info(f"  Saved → {out_B_s2}")

    plot_timeseries(sa_B, INPUT_PARAMS, PRED_GENS, args.out_dir)
    plot_heatmap(sa_B, INPUT_PARAMS, NUM_TASKS, PRED_GENS, args.out_dir)

    # Top pairwise interactions (time-averaged)
    if calc_s2 and not sa2_B.empty:
        top_s2 = (
            sa2_B.groupby(["parameter_1", "parameter_2"])[["S2", "S2_conf"]]
            .mean().reset_index()
            .sort_values("S2", ascending=False)
        )
        out_top_s2 = os.path.join(args.out_dir, "SA_top_second_order.tsv")
        top_s2.to_csv(out_top_s2, sep="\t", index=False)
        logger.info(f"  Saved second-order summary → {out_top_s2}")

    # =========================================================================
    # Analysis C — Time-series aggregate (mean CN across all gens)
    # =========================================================================
    logger.info("=== Analysis C: Time-series aggregate SA ===")
    y_mean_CN = pred_mean_B.mean(dim=1).numpy()   # (N,)
    logger.info(f"  Mean CN: mean={y_mean_CN.mean():.3f}  std={y_mean_CN.std():.3f}")

    sa_C, _ = run_sobol_sa(y_mean_CN, problem, calc_s2)
    sa_C.insert(0, "aggregate", "mean_CN")

    out_C = os.path.join(args.out_dir, "SA_aggregate.tsv")
    sa_C.to_csv(out_C, sep="\t", index=False)
    logger.info(f"  Saved → {out_C}")
    plot_aggregate(sa_C, INPUT_PARAMS, args.out_dir)

    # =========================================================================
    # Results summary (time-averaged Sobol' indices from B)
    # =========================================================================
    summary = (
        sa_B.groupby("parameter")[["S1", "S1_conf", "ST", "ST_conf"]]
        .mean().reset_index()
        .rename(columns={"S1": "S1_mean", "S1_conf": "S1_conf_mean",
                         "ST": "ST_mean", "ST_conf": "ST_conf_mean"})
        .sort_values("ST_mean", ascending=False)
        .reset_index(drop=True)
    )
    summary.index = summary.index + 1
    summary.index.name = "rank"
    out_summary = os.path.join(args.out_dir, "SA_summary_ranked.tsv")
    summary.to_csv(out_summary, sep="\t")
    logger.info(f"  Saved summary → {out_summary}")
    logger.info("\n" + summary.round(4).to_string())

    # =========================================================================
    # (Optional) Focused SA with restricted parameter ranges
    # =========================================================================
    if args.focused_bounds:
        try:
            focused_bounds = json.loads(args.focused_bounds)
        except json.JSONDecodeError as e:
            logger.error(f"Could not parse --focused-bounds JSON: {e}")
            focused_bounds = None

        if focused_bounds:
            logger.info("=== Focused SA with restricted bounds ===")
            logger.info(f"  Active overrides: {focused_bounds}")
            problem_f = build_sa_problem(INPUT_PARAMS, x_min_cpu, x_max_cpu,
                                         param_bounds_override=focused_bounds)
            pv_f, pm_f = sample_and_predict(
                problem_f, args.sa_pow2, model, likelihood, normalize,
                device, args.pred_batch_size, logger, calc_s2
            )
            records_f      = []
            second_order_f = []
            for task_idx, gen in enumerate(PRED_GENS):
                y_t = pm_f[:, task_idx].numpy()
                sa_t, sa2_t = run_sobol_sa(y_t, problem_f, calc_s2)
                sa_t.insert(0,  "time_point", gen)
                sa2_t.insert(0, "time_point", gen)
                records_f.append(sa_t)
                second_order_f.append(sa2_t)

            sa_focused  = pd.concat(records_f,      ignore_index=True)
            sa2_focused = pd.concat(second_order_f, ignore_index=True)
            logger.info(f"  Focused SA DataFrame shape: {sa_focused.shape}")
            logger.info(f"  Second-order DataFrame shape: {sa2_focused.shape}")

            out_f = os.path.join(args.out_dir, "SA_all_gens_focused.tsv")
            sa_focused.to_csv(out_f, sep="\t", index=False)
            logger.info(f"  Saved → {out_f}")

            out2_f = os.path.join(args.out_dir, "SA_all_gens_second_order_focused.tsv")
            sa2_focused.to_csv(out2_f, sep="\t", index=False)
            logger.info(f"  Saved → {out2_f}")

    # =========================================================================
    # Final file listing
    # =========================================================================
    logger.info(f"\nAll output files in: {args.out_dir}")
    for fname in sorted(os.listdir(args.out_dir)):
        fpath = os.path.join(args.out_dir, fname)
        size  = os.path.getsize(fpath)
        logger.info(f"  {fname:<50}  {size:>10,} bytes")

    logger.info("Done.")


if __name__ == "__main__":
    main()
