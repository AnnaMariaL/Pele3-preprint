#!/usr/bin/env python3
"""
run_calibration.py — Model Calibration via LHS + GP Emulator
=============================================================================
Samples the parameter space with Latin Hypercube Sampling (LHS), evaluates
the trained GP emulator in GPU-accelerated mini-batches, and computes
goodness-of-fit to "hot" and "cold" empirical P-element invasion data.

Fit criterion: sum-of-NRMSE
---------------------------------------------------------------------------
For each experiment (hot / cold) and each relevant time point t:

    NRMSE_t = RMSE_t / mean_r(obs_{t,r})

where RMSE_t = sqrt( mean_r( (GP(θ,t) − obs_{t,r})² ) ) and r indexes the
R=3 biological replicates. Summing across time points gives a dimensionless,
magnitude-normalised scalar in which every generation receives equal weight.

    sum_NRMSE_hot  : Σ_t  NRMSE_t  for t ∈ {10, 20, 30, 40, 50, 60}
    sum_NRMSE_cold : Σ_t  NRMSE_t  for t ∈ {10, 20, …, 100}

Because hot (6 gens) and cold (10 gens) span different numbers of time
points, the raw sums are not directly comparable. A mean-NRMSE variant
(sum / n_t) is therefore also stored.  The combined calibration score uses
mean-NRMSE for each experiment:

    combined_score = mean_NRMSE_hot + mean_NRMSE_cold

NRMSE is computed fully vectorised — no Python loops over samples.

Expanding  MSE_t(θ) = mean_r[(p_t − obs_{t,r})²]  algebraically:
    MSE_t = p_t² − 2·p_t·μ_t + ⟨obs²⟩_t
where μ_t = mean_r(obs_{t,r}) and ⟨obs²⟩_t = mean_r(obs²_{t,r}).
This avoids a memory-expensive (N, T, R) broadcast.

Outputs
-------
calibration_results.parquet
    All N LHS samples: parameters + NRMSE scores (+ optionally predictions).
    Compact (~50–150 MB for 10 M samples). Read on macOS with:
        import pandas as pd;  df = pd.read_parquet("calibration_results.parquet")
    Requires: pip install pyarrow
calibration_top<K>_hot.tsv
    Top-K parameter sets by sum_NRMSE_hot (primary calibration target).
calibration_top<K>_cold.tsv
    Top-K parameter sets by sum_NRMSE_cold (independent validation).
calibration_top<K>_combined.tsv
    Top-K parameter sets by combined_score.
calibration_metadata.json
    Run config, empirical data summary, best-fit parameters, wall time.
calibration_run_<timestamp>.log
    Full run log.

Usage
-----
  python run_calibration.py --help
"""

import gc
import io
import json
import logging
import os
import sys
import time
import warnings
from datetime import datetime

import argparse
import numpy as np
import pandas as pd
import torch
import gpytorch
from scipy.stats import qmc

warnings.filterwarnings("ignore", category=gpytorch.utils.warnings.NumericalWarning)


# ── Logging ───────────────────────────────────────────────────────────────────

def setup_logging(log_path: str) -> logging.Logger:
    logger = logging.getLogger("CAL")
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


# ── GP model — must exactly match training architecture ───────────────────────

class MultitaskGPModel(gpytorch.models.ExactGP):
    """Multi-output GP with correlated outputs via MultitaskKernel."""

    def __init__(self, train_x, train_y, likelihood,
                 num_tasks: int, num_input_dims: int, rank: int = 1):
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


# ── Checkpoint ────────────────────────────────────────────────────────────────

def load_checkpoint(path, model, likelihood, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    likelihood.load_state_dict(ckpt["likelihood_state_dict"])
    model.to(device)
    likelihood.to(device)
    return model, likelihood, ckpt.get("metadata", {})


# ── GP prediction ─────────────────────────────────────────────────────────────

def _gp_predict_batch(x_norm_batch, model, likelihood):
    """Posterior mean for one batch already on the target device."""
    model.eval()
    likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        return likelihood(model(x_norm_batch)).mean   # (batch, num_tasks)


def gp_predict_large(x_norm_cpu: torch.Tensor,
                     model, likelihood,
                     batch_size: int,
                     device: torch.device,
                     logger: logging.Logger) -> np.ndarray:
    """
    Batched GP prediction.  Input stays on CPU; only one batch moves to GPU
    at a time → safe for very large N.

    Returns float32 numpy array of shape (N, num_tasks).
    """
    N = x_norm_cpu.shape[0]
    n_batches = (N + batch_size - 1) // batch_size
    log_every = max(1, n_batches // 10)
    t0 = time.time()
    logger.info(f"  GP prediction: {N:,} samples | {n_batches:,} batches "
                f"(batch_size={batch_size:,})")
    chunks = []
    for i in range(0, N, batch_size):
        batch = x_norm_cpu[i: i + batch_size].to(device)
        mean_i = _gp_predict_batch(batch, model, likelihood).cpu().numpy()
        chunks.append(mean_i)
        b = i // batch_size + 1
        if b % log_every == 0 or b == n_batches:
            elapsed = time.time() - t0
            pct = 100.0 * b / n_batches
            eta = elapsed / pct * (100 - pct) if pct > 0 else 0.0
            logger.info(f"    batch {b:>6}/{n_batches}  ({pct:5.1f}%)  "
                        f"elapsed={elapsed:.0f}s  ETA={eta:.0f}s")
    return np.concatenate(chunks, axis=0).astype("float32")  # (N, T)


# ── Training data ─────────────────────────────────────────────────────────────

def load_training_bounds(data_path, input_params, time_points, logger):
    """
    Load training_data.tsv → derive parameter min/max for [0,1] normalisation
    and build training tensors for GP initialisation.
    """
    logger.info(f"  Reading: {data_path}")
    df = pd.read_csv(data_path, sep="\t", header=0)
    df["GEN"] = df["GEN"] - 1          # 1-based SLiM → 0-based

    gen0 = df[df["GEN"] == 0]
    missing = [c for c in input_params if c not in gen0.columns]
    if missing:
        raise ValueError(f"Input parameter columns missing from training data: {missing}")

    x_np = gen0[input_params].to_numpy(dtype="float64", copy=True)
    x_min = x_np.min(axis=0)    # (n_params,)
    x_max = x_np.max(axis=0)

    train_x = torch.from_numpy(x_np).float()
    y_cols = []
    for gen in time_points[1:]:
        sub = df[df["GEN"] == gen]
        if sub.empty:
            raise ValueError(f"No training rows for GEN={gen}")
        y_cols.append(
            torch.from_numpy(sub["CN_Hap_mean"].to_numpy(dtype="float64", copy = True)).float()
        )
    train_y = torch.stack(y_cols, dim=-1)

    return train_x, train_y, x_min, x_max


# ── Empirical data ────────────────────────────────────────────────────────────

def load_empirical(emp_path, logger):
    """
    Load empirical invasion data.

    Returns
    -------
    hot_obs  : dict {gen: np.ndarray of replicate CN values}
    cold_obs : dict {gen: np.ndarray of replicate CN values}
    """
    logger.info(f"  Reading empirical data: {emp_path}")

    df = pd.read_csv(emp_path, sep="\t", header=0)

    # Clean column names / strings
    df.columns = df.columns.str.strip()
    df["TEMP"] = df["TEMP"].str.strip()

    # Type enforcement
    df["GEN"]    = df["GEN"].astype(int)
    df["REP"]    = df["REP"].astype(int)
    df["CN_Hap"] = df["CN_Hap"].astype(float)

    hot_obs, cold_obs = {}, {}

    for temp, target in [("hot", hot_obs), ("cold", cold_obs)]:
        sub = df[df["TEMP"] == temp]

        for gen in sorted(sub["GEN"].unique()):
            vals = sub.loc[sub["GEN"] == gen, "CN_Hap"].to_numpy(dtype="float64")
            target[int(gen)] = vals

    return hot_obs, cold_obs
    


# ── NRMSE (fully vectorised) ──────────────────────────────────────────────────

def compute_sum_nrmse(pred_mean: np.ndarray,
                      obs_by_gen: dict,
                      experiment_gens: list,
                      pred_gens: list,
                      logger: logging.Logger):
    """
    Vectorised sum-of-NRMSE and mean-of-NRMSE for all N LHS samples.

    Parameters
    ----------
    pred_mean       : float32 ndarray (N, T_all)  — GP posterior means
    obs_by_gen      : dict {gen: ndarray}          — empirical CN per generation
    experiment_gens : list[int]                    — gens to use for this experiment
    pred_gens       : list[int]                    — gens corresponding to pred_mean cols

    Returns
    -------
    sum_nrmse  : float32 ndarray (N,)
    mean_nrmse : float32 ndarray (N,)

    Derivation of the vectorised MSE:
        MSE_t(θ) = mean_r[(p_t − obs_{t,r})²]
                 = p_t² − 2·p_t·μ_t + ⟨obs²⟩_t
        where μ_t = mean_r(obs_{t,r}),  ⟨obs²⟩_t = mean_r(obs²_{t,r})
    This avoids a (N, T, R) tensor.
    """
    gen_to_col = {g: i for i, g in enumerate(pred_gens)}
    col_idx    = [gen_to_col[g] for g in experiment_gens]
    T          = len(experiment_gens)

    # Empirical statistics per time point — shape (T,)
    mu    = np.array([obs_by_gen[g].mean()         for g in experiment_gens], dtype="float64")
    mu_sq = np.array([(obs_by_gen[g]**2).mean()    for g in experiment_gens], dtype="float64")

    # Extract relevant GP predictions — (N, T)
    pred = pred_mean[:, col_idx].astype("float64")   # promote for numerical accuracy

    # Vectorised MSE → RMSE → NRMSE
    mse = pred**2 - 2.0 * pred * mu + mu_sq     # (N, T); broadcast (T,) over N
    np.maximum(mse, 0.0, out=mse)               # numerical guard against tiny negatives
    np.sqrt(mse, out=mse)                        # in-place RMSE
    mse /= mu                                    # in-place NRMSE

    # Log per-time-point statistics for sanity check
    for j, g in enumerate(experiment_gens):
        col_nrmse = mse[:, j]
        logger.info(f"    gen {g:>4}: NRMSE  min={col_nrmse.min():.4f}  "
                    f"median={np.median(col_nrmse):.4f}  "
                    f"max={col_nrmse.max():.4f}  "
                    f"(obs_mean={mu[j]:.3f})")

    sum_nrmse  = mse.sum(axis=1).astype("float32")    # (N,)
    mean_nrmse = (sum_nrmse / T)                       # (N,)
    return sum_nrmse, mean_nrmse


# ── LHS sampling ─────────────────────────────────────────────────────────────

def lhs_sample(x_min: np.ndarray, x_max: np.ndarray,
               n_samples: int, seed: int,
               logger: logging.Logger) -> np.ndarray:
    """
    Latin Hypercube Sample in [x_min, x_max].
    Uses scipy.stats.qmc.LatinHypercube (O(n·d) — handles 10 M samples).
    Returns float32 ndarray of shape (n_samples, n_params).
    """
    n_params = len(x_min)
    logger.info(f"  LHS: {n_samples:,} samples × {n_params} parameters  (seed={seed})")
    t0 = time.time()
    sampler = qmc.LatinHypercube(d=n_params, seed=seed)
    unit_samples = sampler.random(n=n_samples)                    # [0, 1]
    scaled = qmc.scale(unit_samples, x_min, x_max).astype("float32")
    logger.info(f"  LHS done in {time.time() - t0:.1f}s")
    return scaled


# ── Output ────────────────────────────────────────────────────────────────────

def build_result_df(candidates, sum_nrmse_hot, mean_nrmse_hot,
                    sum_nrmse_cold, mean_nrmse_cold,
                    input_params, pred_gens,
                    pred_mean=None, store_preds=False):
    """
    Assemble all results into a single DataFrame.
    pred_mean is only included when store_preds=True.
    """
    data = {p: candidates[:, i] for i, p in enumerate(input_params)}
    data["sum_NRMSE_hot"]   = sum_nrmse_hot
    data["mean_NRMSE_hot"]  = mean_nrmse_hot
    data["sum_NRMSE_cold"]  = sum_nrmse_cold
    data["mean_NRMSE_cold"] = mean_nrmse_cold
    data["combined_score"]  = mean_nrmse_hot + mean_nrmse_cold   # equal-weight mean-NRMSE
    if store_preds and pred_mean is not None:
        for j, gen in enumerate(pred_gens):
            data[f"pred_gen{gen:03d}"] = pred_mean[:, j].astype("float32")
    return pd.DataFrame(data)


def save_top_candidates(df: pd.DataFrame,
                        pred_mean: np.ndarray,
                        input_params: list,
                        pred_gens: list,
                        sort_col: str,
                        top_n: int,
                        out_path: str,
                        logger: logging.Logger):
    """
    Save top_n rows (ascending sort_col) as TSV, always including all
    predicted CN columns so the file is directly usable for plotting.
    """
    top_idx = np.argsort(df[sort_col].to_numpy())[:top_n]
    top_df  = df.iloc[top_idx].copy().reset_index(drop=True)

    # Append predicted CN columns if not already present in df
    if not any(c.startswith("pred_gen") for c in top_df.columns):
        for j, gen in enumerate(pred_gens):
            top_df[f"pred_gen{gen:03d}"] = pred_mean[top_idx, j].astype("float32")

    top_df.to_csv(out_path, sep="\t", index=False, float_format="%.6f")
    logger.info(f"  Saved top-{top_n} by {sort_col} → {out_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="P-element GP model calibration: LHS sampling + NRMSE fit",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Paths
    p.add_argument("--checkpoint",    required=True,
                   help="Path to trained GP checkpoint (.pth)")
    p.add_argument("--train-data",    required=True,
                   help="Path to training_data.tsv (used for normalisation bounds)")
    p.add_argument("--emp-data",      required=True,
                   help="Path to empirical data TSV (P-ele-invasions-emp.tsv)")
    p.add_argument("--out-dir",       default="./calibration_results",
                   help="Output directory")

    # Model
    p.add_argument("--model-type",    default="default",
                   choices=["default", "excision", "excision-paramutation"],
                   help="GP model type (must match checkpoint)")
    p.add_argument("--task-rank",     type=int, default=1,
                   help="MultitaskKernel rank (must match training)")

    # Sampling
    p.add_argument("--n-samples",     type=int, default=10_000_000,
                   help="Number of LHS samples")
    p.add_argument("--seed",          type=int, default=42,
                   help="Random seed for reproducible LHS")

    # Output
    p.add_argument("--top-n",         type=int, default=10_000,
                   help="Number of top candidates saved as TSV per criterion")
    p.add_argument("--store-preds",   action="store_true",
                   help="Include all 10 predicted CN columns in the parquet file "
                        "(adds ~400 MB at 10 M samples; predictions always "
                        "included in the top-N TSV files)")

    # GPU / performance
    p.add_argument("--pred-batch-size", type=int, default=4096,
                   help="Mini-batch size for GP inference "
                        "(A100 40 GB: 8192  |  V100/A10: 4096)")
    p.add_argument("--device",          type=str, default="auto",
                   help="'cuda', 'cpu', or 'auto'")

    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args    = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger  = setup_logging(os.path.join(args.out_dir, f"calibration_run_{ts}.log"))
    t_start = time.time()

    # ── Device ────────────────────────────────────────────────────────────────
    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    logger.info(f"Device: {device}")
    if device.type == "cuda":
        logger.info(f"  GPU : {torch.cuda.get_device_name(0)}")
        logger.info(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

    # ── Model config ──────────────────────────────────────────────────────────
    BASE_PARAMS  = ["trans_prob", "sel_alpha", "sel_beta", "p_in_PI", "p_te"]
    EXTRA_PARAMS = {
        "default":               [],
        "excision":              ["p_exc"],
        "excision-paramutation": ["p_exc", "p_para"],
    }
    INPUT_PARAMS = BASE_PARAMS + EXTRA_PARAMS[args.model_type]
    TIME_POINTS  = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    PRED_GENS    = TIME_POINTS[1:]   # [10, 20, …, 100]  — GP outputs
    NUM_TASKS    = len(PRED_GENS)    # 10

    # Experiment-specific generations
    HOT_GENS  = [g for g in PRED_GENS if g <= 60]   # [10, 20, 30, 40, 50, 60]
    COLD_GENS = list(PRED_GENS)                      # [10, 20, …, 100]

    logger.info(f"Model type   : {args.model_type}")
    logger.info(f"Input params : {INPUT_PARAMS}")
    logger.info(f"PRED_GENS    : {PRED_GENS}")
    logger.info(f"HOT_GENS     : {HOT_GENS}  (n={len(HOT_GENS)})")
    logger.info(f"COLD_GENS    : {COLD_GENS}  (n={len(COLD_GENS)})")
    logger.info(f"LHS samples  : {args.n_samples:,}")
    logger.info(f"Top-N output : {args.top_n:,}")
    logger.info(f"Store preds  : {args.store_preds}")

    # ── Training data (for normalisation bounds) ───────────────────────────────
    logger.info("\n=== Step 0: Load training data for normalisation ===")
    train_x, train_y, x_min, x_max = load_training_bounds(
        args.train_data, INPUT_PARAMS, TIME_POINTS, logger
    )
    logger.info(f"  Training simulations: {train_x.shape[0]:,}")
    for p, lo, hi in zip(INPUT_PARAMS, x_min, x_max):
        logger.info(f"    {p:<18}: [{lo:.6g}, {hi:.6g}]")

    # Tensors for GP normalisation (device)
    x_min_t  = torch.from_numpy(x_min).float().to(device)
    x_max_t  = torch.from_numpy(x_max).float().to(device)
    train_x_n = (train_x.to(device) - x_min_t) / (x_max_t - x_min_t)
    train_y   = train_y.to(device)

    # ── Build & load GP ───────────────────────────────────────────────────────
    logger.info("\n=== Step 1: Build GP model ===")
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
    n_gp_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  Checkpoint   : {args.checkpoint}")
    logger.info(f"  GP parameters: {n_gp_params:,}")
    if ckpt_meta:
        logger.info(f"  Metadata     : {ckpt_meta}")

    # ── Load empirical data ───────────────────────────────────────────────────
    logger.info("\n=== Step 2: Load empirical data ===")
    hot_obs, cold_obs = load_empirical(args.emp_data, logger)

    logger.info(f"  Hot  gens found : {sorted(hot_obs.keys())}")
    logger.info(f"  Cold gens found : {sorted(cold_obs.keys())}")

    for exp_label, obs, req_gens in [
        ("hot",  hot_obs,  HOT_GENS),
        ("cold", cold_obs, COLD_GENS),
    ]:
        missing = [g for g in req_gens if g not in obs]
        if missing:
            raise ValueError(
                f"Empirical data missing {exp_label} generation(s): {missing}. "
                f"Found: {sorted(obs.keys())}"
            )

    logger.info("  Hot  mean CN/hap: " +
                "  ".join(f"gen{g}={hot_obs[g].mean():.2f} (n={len(hot_obs[g])})"
                          for g in HOT_GENS))
    logger.info("  Cold mean CN/hap: " +
                "  ".join(f"gen{g}={cold_obs[g].mean():.2f} (n={len(cold_obs[g])})"
                          for g in COLD_GENS))

    # ── LHS sampling ──────────────────────────────────────────────────────────
    logger.info("\n=== Step 3: LHS sampling ===")
    candidates = lhs_sample(x_min, x_max, args.n_samples, args.seed, logger)
    # candidates: float32 (N, n_params)  in [x_min, x_max]

    # ── Normalise for GP ──────────────────────────────────────────────────────
    x_norm = ((candidates - x_min) / (x_max - x_min)).astype("float32")
    x_norm_t = torch.from_numpy(x_norm)   # CPU; batches sent to device inside loop
    del x_norm

    # ── GP prediction ─────────────────────────────────────────────────────────
    logger.info("\n=== Step 4: GP prediction ===")
    pred_mean = gp_predict_large(x_norm_t, model, likelihood,
                                 args.pred_batch_size, device, logger)
    # pred_mean: float32 (N, 10) — posterior mean for each PRED_GEN
    # Clip negative predictions (can arise from GP extrapolation)
    n_neg = int((pred_mean < 0).sum())
    if n_neg > 0:
        logger.warning(f"  Clipping {n_neg:,} negative GP predictions to 0 "
                       f"({100*n_neg/pred_mean.size:.2f}% of all values)")
    np.clip(pred_mean, 0.0, None, out=pred_mean)

    # Free GPU memory now that prediction is done
    del x_norm_t
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    # ── NRMSE ─────────────────────────────────────────────────────────────────
    logger.info("\n=== Step 5: Computing NRMSE ===")
    logger.info("  --- HOT experiment ---")
    sum_nrmse_hot, mean_nrmse_hot = compute_sum_nrmse(
        pred_mean, hot_obs, HOT_GENS, PRED_GENS, logger
    )
    logger.info("  --- COLD experiment ---")
    sum_nrmse_cold, mean_nrmse_cold = compute_sum_nrmse(
        pred_mean, cold_obs, COLD_GENS, PRED_GENS, logger
    )
    combined = mean_nrmse_hot + mean_nrmse_cold

    logger.info(f"\n  Summary:")
    logger.info(f"    sum_NRMSE_hot  : min={sum_nrmse_hot.min():.4f}  "
                f"median={np.median(sum_nrmse_hot):.4f}  "
                f"max={sum_nrmse_hot.max():.4f}")
    logger.info(f"    sum_NRMSE_cold : min={sum_nrmse_cold.min():.4f}  "
                f"median={np.median(sum_nrmse_cold):.4f}  "
                f"max={sum_nrmse_cold.max():.4f}")
    logger.info(f"    mean_NRMSE_hot : min={mean_nrmse_hot.min():.4f}  "
                f"median={np.median(mean_nrmse_hot):.4f}  "
                f"max={mean_nrmse_hot.max():.4f}")
    logger.info(f"    mean_NRMSE_cold: min={mean_nrmse_cold.min():.4f}  "
                f"median={np.median(mean_nrmse_cold):.4f}  "
                f"max={mean_nrmse_cold.max():.4f}")
    logger.info(f"    combined_score : min={combined.min():.4f}  "
                f"median={np.median(combined):.4f}  "
                f"max={combined.max():.4f}")

    # ── Assemble DataFrame ─────────────────────────────────────────────────────
    logger.info("\n=== Step 6: Saving results ===")
    df = build_result_df(
        candidates, sum_nrmse_hot, mean_nrmse_hot,
        sum_nrmse_cold, mean_nrmse_cold,
        INPUT_PARAMS, PRED_GENS,
        pred_mean=pred_mean, store_preds=args.store_preds,
    )

    # ── Full parquet ───────────────────────────────────────────────────────────
    parquet_path = os.path.join(args.out_dir, "calibration_results.parquet")
    logger.info(f"  Writing full results → {parquet_path}")
    t0 = time.time()
    df.to_parquet(parquet_path, index=False, compression="snappy")
    size_mb = os.path.getsize(parquet_path) / 1e6
    logger.info(f"  Parquet: {size_mb:.1f} MB  ({time.time()-t0:.1f}s)")
    logger.info(f"  DataFrame columns: {list(df.columns)}")

    # ── Top-N TSV files ────────────────────────────────────────────────────────
    for sort_col, tag in [
        ("sum_NRMSE_hot",   "hot"),
        ("sum_NRMSE_cold",  "cold"),
        ("combined_score",  "combined"),
    ]:
        out_path = os.path.join(args.out_dir, f"calibration_top{args.top_n}_{tag}.tsv")
        save_top_candidates(
            df, pred_mean, INPUT_PARAMS, PRED_GENS,
            sort_col, args.top_n, out_path, logger,
        )

    # ── Metadata JSON ─────────────────────────────────────────────────────────
    def best_params(score_arr):
        idx = int(score_arr.argmin())
        return {p: round(float(candidates[idx, i]), 6)
                for i, p in enumerate(INPUT_PARAMS)}

    meta = {
        "timestamp":      ts,
        "checkpoint":     args.checkpoint,
        "train_data":     args.train_data,
        "emp_data":       args.emp_data,
        "model_type":     args.model_type,
        "task_rank":      args.task_rank,
        "n_samples":      args.n_samples,
        "seed":           args.seed,
        "top_n":          args.top_n,
        "store_preds":    args.store_preds,
        "input_params":   INPUT_PARAMS,
        "pred_gens":      PRED_GENS,
        "hot_gens":       HOT_GENS,
        "cold_gens":      COLD_GENS,
        "param_bounds":   {p: [float(lo), float(hi)]
                           for p, lo, hi in zip(INPUT_PARAMS, x_min, x_max)},
        "emp_hot_mean_CN":  {int(g): round(float(hot_obs[g].mean()), 4)
                             for g in HOT_GENS},
        "emp_cold_mean_CN": {int(g): round(float(cold_obs[g].mean()), 4)
                             for g in COLD_GENS},
        "best_by_hot": {
            "sum_NRMSE_hot":  round(float(sum_nrmse_hot.min()), 6),
            "params":         best_params(sum_nrmse_hot),
        },
        "best_by_cold": {
            "sum_NRMSE_cold": round(float(sum_nrmse_cold.min()), 6),
            "params":         best_params(sum_nrmse_cold),
        },
        "best_by_combined": {
            "combined_score": round(float(combined.min()), 6),
            "params":         best_params(combined),
        },
        "wall_time_s":  round(time.time() - t_start, 1),
    }
    meta_path = os.path.join(args.out_dir, "calibration_metadata.json")
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)
    logger.info(f"  Metadata → {meta_path}")

    # ── Console summary ────────────────────────────────────────────────────────
    logger.info("\n=== Best-fit parameter sets ===")
    for label, col, score_arr in [
        ("Hot (primary)",   "sum_NRMSE_hot",  sum_nrmse_hot),
        ("Cold (validation)","sum_NRMSE_cold", sum_nrmse_cold),
        ("Combined",        "combined_score", combined),
    ]:
        idx = int(score_arr.argmin())
        row = df.iloc[idx]
        pstr = "  ".join(f"{p}={row[p]:.4f}" for p in INPUT_PARAMS)
        logger.info(f"  {label:<22}: {col}={row[col]:.4f}  | {pstr}")

    total = time.time() - t_start
    logger.info(f"\nTotal wall time: {total:.0f}s ({total/60:.1f} min)")
    logger.info("Done.")


if __name__ == "__main__":
    main()
