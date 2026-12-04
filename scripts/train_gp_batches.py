#!/usr/bin/env python3
"""
GP Training — TE Invasion Dynamics (GenomeDK GPU edition)
==========================================================
Trains a multi-output Gaussian Process (GPyTorch) to predict simulated
P-element copy-number trajectories for ONE model type per run.

Usage
-----
  python train_gp.py \\
      --model-type  default \\
      --train-data  data/sims/default/training/training_data.tsv \\
      --val-data    data/sims/default/validation/validation_data.tsv \\
      --test-data   data/sims/default/test/test_data.tsv \\
      --out-dir     models/

  Run `python train_gp.py --help` for all options.
"""

import os
import sys
import logging
import argparse
import warnings
from datetime import datetime

import gpytorch
import pandas as pd
import torch

warnings.filterwarnings("ignore", category=gpytorch.utils.warnings.NumericalWarning)


# ── Logging ───────────────────────────────────────────────────────────────────

def setup_logging(log_path: str) -> logging.Logger:
    logger = logging.getLogger("GP-Train")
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


# ── GP model ──────────────────────────────────────────────────────────────────

class MultitaskGPModel(gpytorch.models.ExactGP):
    """
    Multi-output GP with correlated outputs via the MultitaskKernel.

    Parameters
    ----------
    train_x        : (N, num_input_dims) input tensor
    train_y        : (N, num_tasks)      output tensor
    likelihood     : MultitaskGaussianLikelihood
    num_tasks      : number of output tasks (= number of predicted time points)
    num_input_dims : number of input parameters (varies by model type)
    rank           : rank of the task correlation matrix; rank=1 is a good
                     default. Higher rank captures richer inter-task structure
                     but adds (num_tasks × rank) parameters to optimise.
    """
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
        mean_x  = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultitaskMultivariateNormal(mean_x, covar_x)


# ── Data helpers ──────────────────────────────────────────────────────────────

def filter_data_by_GEN(data_path, values):
    """Read simulation output and retain only the requested 0-based generations."""
    df = pd.read_csv(data_path, sep="\t", header=0)
    df["GEN"] = df["GEN"] - 1          # 1-based SLiM → 0-based
    return df[df["GEN"].isin(values)]


def select_columns_by_names(df, column_names):
    gen0 = df[df["GEN"] == 0]
    if gen0.empty:
        raise ValueError(
            "No rows with GEN == 0 found. Check that your data includes the "
            "first sequenced generation and that TIME_POINTS[0] == 0."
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
    df = filter_data_by_GEN(data_path=data_path, values=time_points)
    x  = select_columns_by_names(df=df, column_names=input_params)

    y_cols = [get_CN_for_GEN(df, gen) for gen in time_points[1:]]
    missing = [time_points[i + 1] for i, col in enumerate(y_cols) if col is None]
    if missing:
        raise ValueError(f"No data found for generation(s): {missing}")

    y = torch.stack(y_cols, dim=-1)
    return x, y


# ── Metrics ───────────────────────────────────────────────────────────────────

def calculate_rmse(predictions, observations):
    sq_err = (predictions - observations) ** 2
    return torch.sqrt(sq_err.mean(dim=0)), torch.sqrt(sq_err.mean())


def calculate_nrmse(predictions, observations):
    sq_err       = (predictions - observations) ** 2
    rmse_per_tp  = torch.sqrt(sq_err.mean(dim=0))
    mean_per_tp  = observations.mean(dim=0).clamp(min=1e-8)
    nrmse_per_tp = rmse_per_tp / mean_per_tp
    return nrmse_per_tp, nrmse_per_tp.mean()


# ── GP helpers ────────────────────────────────────────────────────────────────

def trainGP(model, likelihood, mll, train_x, train_y, optimizer, iterationcount):
    """
    Run one training round of `iterationcount` gradient steps.

    The optimizer and mll are passed in (created once outside this function)
    so Adam's moment estimates persist across rounds.

    Returns
    -------
    loss_at_final_step : float  (nan if iterationcount == 0)
    """
    
    if iterationcount == 0:
        return float("nan")

    model.train()
    likelihood.train()

    for _ in range(iterationcount):
        optimizer.zero_grad()
        output = model(train_x)
        loss   = -mll(output, train_y)
        loss.backward()
        optimizer.step()

    model.eval()
    likelihood.eval()
    return loss.item()


def GPpredict(x, model, likelihood):
    """
    Return (lower_CI, mean, upper_CI) tensors for input x.
    """
    model.eval()
    likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        preds        = likelihood(model(x))
        lower, upper = preds.confidence_region()
    return lower, preds.mean, upper


def GPpredict_batched(x, model, likelihood, batch_size):
    """
    Same as GPpredict but processes `x` in chunks of `batch_size` rows,
    concatenating results on CPU.  Use this whenever N is large enough that
    the cross-covariance matmul K(X_test, X_train) would OOM the GPU.

    The per-chunk memory footprint scales with batch_size × N_train, so
    reducing batch_size directly reduces peak VRAM use.  Results are
    identical to a single GPpredict call — batching only affects memory,
    not numerics.

    Returns lower, mean, upper each of shape (N, num_tasks) on CPU.
    """
    lowers, means, uppers = [], [], []
    for start in range(0, x.shape[0], batch_size):
        chunk = x[start : start + batch_size]
        l, m, u = GPpredict(chunk, model, likelihood)
        lowers.append(l.cpu())
        means.append(m.cpu())
        uppers.append(u.cpu())
    return torch.cat(lowers, dim=0), torch.cat(means, dim=0), torch.cat(uppers, dim=0)


def save_checkpoint(path, model, likelihood, metadata=None):
    """
    Save model AND likelihood state dicts together with full metadata.
    """
    checkpoint = {
        "model_state_dict":      model.state_dict(),
        "likelihood_state_dict": likelihood.state_dict(),
    }
    if metadata:
        checkpoint["metadata"] = metadata
    torch.save(checkpoint, path)


def load_checkpoint(path, model, likelihood, device):
    """Load a checkpoint saved with save_checkpoint onto `device`."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    likelihood.load_state_dict(checkpoint["likelihood_state_dict"])
    model.to(device)
    likelihood.to(device)
    return model, likelihood, checkpoint.get("metadata", {})


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Train multi-task GP surrogate for P-element invasion (GenomeDK GPU)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # data paths
    p.add_argument("--train-data", required=True,
                   help="Path to training_data.tsv")
    p.add_argument("--val-data",   required=True,
                   help="Path to validation_data.tsv")
    p.add_argument("--test-data",  required=True,
                   help="Path to test_data.tsv")

    p.add_argument("--out-dir",    default="./models",
                   help="Root output directory. A <model_type>/ subdirectory "
                        "is created automatically.")

    # model
    p.add_argument("--model-type", default="default",
                   choices=["default", "excision", "excision-paramutation"],
                   help="GP model type (controls which input parameters are used)")
    p.add_argument("--task-rank",  type=int, default=1,
                   help="Rank of the inter-task correlation matrix")

    # training
    p.add_argument("--learning-rate",   type=float, default=0.01)
    p.add_argument("--iteration-count", type=int,   default=50,
                   help="Gradient steps per training round")
    p.add_argument("--training-rounds", type=int,   default=50,
                   help="Number of training rounds "
                        "(total steps = rounds × iteration-count)")

    # early stopping is opt-in; default=0 means disabled.
    p.add_argument("--patience", type=int, default=0,
                   help="Early-stopping patience: stop if val NRMSE has not "
                        "improved for this many consecutive rounds. "
                        "Default 0 = disabled (always runs full --training-rounds).")

    # Batched prediction — controls peak VRAM during evaluation only.
    # Reduce if GPpredict OOMs on val or test sets; has no effect on training.
    p.add_argument("--pred-batch-size", type=int, default=2000,
                   help="Chunk size for batched GP prediction on val/test sets. "
                        "Reduce if you get CUDA OOM during evaluation (default: 2000).")

    # device
    p.add_argument("--device", type=str, default="auto",
                   help="'cuda', 'cpu', or 'auto'")

    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── Output directory ──────────────────────────────────────────────────────
    model_out_dir = os.path.join(args.out_dir, args.model_type)
    os.makedirs(model_out_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path  = os.path.join(model_out_dir, f"train_{timestamp}.log")
    logger    = setup_logging(log_path)

    # ── Device ────────────────────────────────────────────────────────────────
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"Device      : {device}")
    if device.type == "cuda":
        logger.info(f"  GPU       : {torch.cuda.get_device_name(0)}")
        logger.info(f"  VRAM      : "
                    f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ── Model config ──────────────────────────────────────────────────────────
    BASE_PARAMS  = ["trans_prob", "sel_alpha", "sel_beta", "p_in_PI", "p_te"]
    EXTRA_PARAMS = {
        "default":               [],
        "excision":              ["p_exc"],
        "excision-paramutation": ["p_exc", "p_para"],
    }
    INPUT_PARAMS = BASE_PARAMS + EXTRA_PARAMS[args.model_type]
    TIME_POINTS  = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    NUM_TASKS    = len(TIME_POINTS) - 1

    logger.info(f"Model type  : {args.model_type}")
    logger.info(f"Input params: {INPUT_PARAMS}")
    logger.info(f"Num tasks   : {NUM_TASKS}")
    logger.info(f"Total steps : {args.training_rounds} rounds × "
                f"{args.iteration_count} steps = "
                f"{args.training_rounds * args.iteration_count:,}")
    if args.patience > 0:
        logger.info(f"Early stop  : patience={args.patience} rounds")
    else:
        logger.info("Early stop  : disabled")

    # ── Data ──────────────────────────────────────────────────────────────────
    logger.info("Loading data ...")
    train_x, train_y = prep_data(args.train_data, INPUT_PARAMS, TIME_POINTS)
    val_x,   val_y   = prep_data(args.val_data,   INPUT_PARAMS, TIME_POINTS)
    test_x,  test_y  = prep_data(args.test_data,  INPUT_PARAMS, TIME_POINTS)

    logger.info(f"  train : {train_x.shape[0]} simulations")
    logger.info(f"  val   : {val_x.shape[0]} simulations")
    logger.info(f"  test  : {test_x.shape[0]} simulations")

    # Normalise inputs to [0, 1] using training-set bounds only.
    # Done on CPU before .to(device) to avoid device-mismatch errors.
    x_min = train_x.min(dim=0).values
    x_max = train_x.max(dim=0).values

    def normalize(x):
        return (x - x_min) / (x_max - x_min)

    train_x_n = normalize(train_x).to(device)
    val_x_n   = normalize(val_x).to(device)
    test_x_n  = normalize(test_x).to(device)
    train_y   = train_y.to(device)
    val_y     = val_y.to(device)
    test_y    = test_y.to(device)

    logger.info(f"{'Tensor':<12} {'shape':<20} {'dtype':<14} device")
    logger.info("-" * 55)
    for name, t in [("train_x", train_x_n), ("train_y", train_y),
                    ("val_x",   val_x_n),   ("val_y",   val_y),
                    ("test_x",  test_x_n),  ("test_y",  test_y)]:
        logger.info(f"{name:<12} {str(t.shape):<20} {str(t.dtype):<14} {t.device}")

    # ── Model ─────────────────────────────────────────────────────────────────
    likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(
        num_tasks=NUM_TASKS).to(device)
    model = MultitaskGPModel(
        train_x_n, train_y, likelihood,
        num_tasks=NUM_TASKS,
        num_input_dims=len(INPUT_PARAMS),
        rank=args.task_rank,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Trainable parameters: {n_params:,}")

    # ── Training ──────────────────────────────────────────────────────────────
    # Optimizer and MLL created once and reused across all rounds so that
    # Adam's moment estimates accumulate correctly.
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    mll       = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    
    stats_path = os.path.join(model_out_dir, "stats-GP.tsv")
    with open(stats_path, "w") as f:
        f.write("model_type\tround\tlearning_rate\ttraining_loss\t"
                "training_rmse\ttraining_nrmse\t"
                "validation_rmse\tvalidation_nrmse\tneg_count_val\n")

    # Metadata stored in every checkpoint
    metadata_base = {
        "model_type":     args.model_type,
        "num_tasks":      NUM_TASKS,
        "num_input_dims": len(INPUT_PARAMS),
        "task_rank":      args.task_rank,
        "time_points":    TIME_POINTS,
        "input_params":   INPUT_PARAMS,
    }

    best_val_nrmse = float("inf")
    best_round     = -1
    no_improve     = 0
    last_round     = 0

    for i in range(args.training_rounds):
        last_round   = i
        current_lr   = optimizer.param_groups[0]["lr"]

        loss = trainGP(model, likelihood, mll,
                       train_x_n, train_y, optimizer, args.iteration_count)

        _, pred_train, _ = GPpredict(train_x_n, model, likelihood)
        _, rmse_train    = calculate_rmse(pred_train, train_y)
        _, nrmse_train   = calculate_nrmse(pred_train, train_y)

        _, pred_val, _   = GPpredict_batched(val_x_n, model, likelihood,
                                              args.pred_batch_size)
        pred_val = pred_val.to(device)   # metrics expect tensors on device
        _, rmse_val      = calculate_rmse(pred_val, val_y)
        _, nrmse_val     = calculate_nrmse(pred_val, val_y)
        neg_count        = (pred_val < 0).sum().item()

        val_nrmse_scalar = nrmse_val.item()
        is_best          = val_nrmse_scalar < best_val_nrmse

        logger.info(
            f"Round {i+1:>3}/{args.training_rounds}  "
            f"lr={current_lr:.5f}  loss={loss:.4f}  "
            f"train_nrmse={nrmse_train.item():.4f}  "
            f"val_nrmse={val_nrmse_scalar:.4f}  "
            f"neg={neg_count}"
            + ("  ✓ best" if is_best else "")
        )

        with open(stats_path, "a") as f:
            f.write(
                f"{args.model_type}\t{i}\t{current_lr:.6f}\t"
                f"{loss:.6f}\t{rmse_train.item():.6f}\t{nrmse_train.item():.6f}\t"
                f"{rmse_val.item():.6f}\t{val_nrmse_scalar:.6f}\t{neg_count}\n"
            )

        # Save every round's checkpoint (snapshots are small)
        ckpt_path = os.path.join(model_out_dir, f"P-GP-{i}.pth")
        save_checkpoint(ckpt_path, model, likelihood,
                        metadata={**metadata_base, "round": i,
                                  "val_nrmse": val_nrmse_scalar})

        if is_best:
            best_val_nrmse = val_nrmse_scalar
            best_round     = i
            no_improve     = 0
        else:
            no_improve += 1

        # Optional early stopping
        if args.patience > 0 and no_improve >= args.patience:
            logger.info(f"Early stopping triggered at round {i+1} "
                        f"(no improvement for {args.patience} rounds).")
            break

    logger.info(f"\nTraining complete. Ran {last_round + 1} rounds.")
    logger.info(f"Best checkpoint: round {best_round}  "
                f"(val_nrmse={best_val_nrmse:.4f})  "
                f"→ P-GP-{best_round}.pth")

    # ── Evaluation on best checkpoint ─────────────────────────────────────────
    logger.info("Loading best checkpoint for test-set evaluation ...")
    best_ckpt_path = os.path.join(model_out_dir, f"P-GP-{best_round}.pth")
    model, likelihood, _ = load_checkpoint(best_ckpt_path, model, likelihood, device)

    # Sanity check: recomputed val NRMSE should match stored value
    _, pred_val_check, _ = GPpredict_batched(val_x_n, model, likelihood,
                                             args.pred_batch_size)
    _, nrmse_val_check   = calculate_nrmse(pred_val_check.to(device), val_y)
    logger.info(f"  Stored val NRMSE  : {best_val_nrmse:.4f}")
    logger.info(f"  Reloaded val NRMSE: {nrmse_val_check.item():.4f}")

    logger.info(f"  Predicting on test set in batches of {args.pred_batch_size} ...")
    lower_test, pred_test, upper_test = GPpredict_batched(test_x_n, model, likelihood,
                                                          args.pred_batch_size)
    rmse_test_tp, rmse_test   = calculate_rmse(pred_test.to(device), test_y)
    nrmse_test_tp, nrmse_test = calculate_nrmse(pred_test.to(device), test_y)

    logger.info("\nTest RMSE per time point:")
    for tp, rmse in zip(TIME_POINTS[1:], rmse_test_tp.cpu().tolist()):
        logger.info(f"  gen {tp:>4}: {rmse:.4f}")
    logger.info(f"Overall test RMSE : {rmse_test.item():.4f}")

    logger.info("\nTest NRMSE per time point:")
    for tp, nrmse in zip(TIME_POINTS[1:], nrmse_test_tp.cpu().tolist()):
        logger.info(f"  gen {tp:>4}: {nrmse:.4f}")
    logger.info(f"Overall test NRMSE: {nrmse_test.item():.4f}")

    # ── Save test-set predictions ─────────────────────────────────────────────
    # GPpredict_batched already returns CPU tensors — no .cpu() needed.
    pred_cpu  = pred_test
    lower_cpu = lower_test
    upper_cpu = upper_test

    test_df = filter_data_by_GEN(data_path=args.test_data, values=TIME_POINTS)
    test_df["pred"]  = float("nan")
    test_df["lower"] = float("nan")
    test_df["upper"] = float("nan")

    for idx, gen in enumerate(TIME_POINTS[1:]):
        mask = test_df["GEN"] == gen
        test_df.loc[mask, "pred"]  = pred_cpu[:, idx].numpy()
        test_df.loc[mask, "lower"] = lower_cpu[:, idx].numpy()
        test_df.loc[mask, "upper"] = upper_cpu[:, idx].numpy()

    pred_path = os.path.join(model_out_dir, "P-GP-predict.tsv")
    test_df.to_csv(pred_path, sep="\t", index=False)
    logger.info(f"\nPredictions saved → {pred_path}")

    # ── File listing ──────────────────────────────────────────────────────────
    logger.info(f"\nAll outputs in: {model_out_dir}")
    for fname in sorted(os.listdir(model_out_dir)):
        fpath = os.path.join(model_out_dir, fname)
        size  = os.path.getsize(fpath)
        logger.info(f"  {fname:<45}  {size:>10,} bytes")

    logger.info("Done.")


if __name__ == "__main__":
    main()
