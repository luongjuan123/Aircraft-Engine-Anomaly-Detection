#!/usr/bin/env python3
"""
Train the unmodified GaussianMixtures model (gmm.py) strictly on Tail 674 X_train.

Training-Only Guarantees:
    - Uses ONLY GaussianMixtures from gmm.py (gmm.py is never modified).
    - Loads ONLY X_train and y_train from 674_gmm_splits.npz.
    - Performs ZERO validation and ZERO test evaluation.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gmm import GaussianMixtures

DEFAULT_SPLITS_PATH = (
    Path(__file__).resolve().parent / "Data" / "processed" / "tail_674" / "674_gmm_splits.npz"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "Output"


def compute_train_core_mask(
    X_train: np.ndarray,
    trim_pct: float = 98.0,
    reg: float = 1e-2,
) -> tuple[np.ndarray, float]:
    """
    Compute Mahalanobis core mask strictly inside X_train to exclude extreme tail rows
    that underflow float64 raw PDF division (0/0 = NaN) in unmodified gmm.py.
    """
    if trim_pct >= 100.0:
        return np.ones(len(X_train), dtype=bool), float("inf")

    mu0 = np.mean(X_train, axis=0)
    cov0 = np.cov(X_train, rowvar=False) + reg * np.eye(X_train.shape[1])
    L0 = np.linalg.cholesky(cov0)
    sol = np.linalg.solve(L0, (X_train - mu0).T)
    maha2 = np.sum(sol ** 2, axis=0)
    cutoff = float(np.percentile(maha2, trim_pct))
    return maha2 <= cutoff, cutoff


def train_gmm_only(
    splits_path: Path = DEFAULT_SPLITS_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    k: int = 16,
    max_iter: int = 50,
    eps: float = 1e-4,
    reg_cov: float = 0.1,
    trim_pct: float = 98.0,
    seed: int = 42,
) -> dict:
    """Load only X_train/y_train, fit unmodified GaussianMixtures, and save trained model."""
    t0 = time.time()
    data = np.load(splits_path)
    X_train = data["X_train"].astype(np.float64)
    y_train = data["y_train"].astype(np.int64)

    # Strict training-only purity assertion
    assert (y_train == 1).sum() == 0, "X_train must contain zero anomalies."
    assert np.all(y_train == 0), "y_train must be strictly 0."

    core_mask, maha_cutoff = compute_train_core_mask(X_train, trim_pct=trim_pct)
    X_fit = X_train[core_mask]

    print("=================================================================")
    print("  Training Unmodified GaussianMixtures (gmm.py) on Tail 674      ")
    print("=================================================================")
    print(f"Loaded X_train: shape={X_train.shape}, y_train==1: {(y_train == 1).sum()}")
    print(
        f"Train core trim: {trim_pct:.1f}% -> X_fit shape={X_fit.shape} "
        f"(excluded {(~core_mask).sum()} extreme normal-tail flights, maha2 <= {maha_cutoff:.2f})"
    )
    print(f"Hyperparameters: k={k}, max_iter={max_iter}, eps={eps}, reg_cov={reg_cov}, seed={seed}")

    model = GaussianMixtures(
        k=k,
        max_iter=max_iter,
        eps=eps,
        reg_cov=reg_cov,
        random_state=seed,
    )
    model.fit(X_fit)

    assert np.all(np.isfinite(model.mu)), "Trained mu contains NaN/Inf."
    assert np.all(np.isfinite(model.sigma)), "Trained sigma contains NaN/Inf."
    assert np.all(np.isfinite(model.phi)), "Trained phi contains NaN/Inf."
    assert np.all(np.isfinite(model.w)), "Trained responsibilities w contain NaN/Inf."

    p_fit = model.pred(X_fit)
    ll_fit = float(np.sum(np.log(p_fit + 1e-12)))
    elapsed = time.time() - t0

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "gmm_tail674_model.pkl"
    summary_path = output_dir / "gmm_tail674_train_summary.json"

    with open(model_path, "wb") as f:
        pickle.dump(
            {
                "model": model,
                "k": k,
                "max_iter": max_iter,
                "eps": eps,
                "reg_cov": reg_cov,
                "seed": seed,
                "trim_pct": trim_pct,
                "maha_cutoff": maha_cutoff,
                "n_train_total": int(len(X_train)),
                "n_train_fit": int(len(X_fit)),
                "n_features": int(X_fit.shape[1]),
            },
            f,
        )

    summary = {
        "splits_path": str(splits_path),
        "model_path": str(model_path),
        "evaluation_mode": "TRAIN_ONLY (no validation, no test)",
        "n_train_total": int(len(X_train)),
        "n_train_fit": int(len(X_fit)),
        "n_features": int(X_fit.shape[1]),
        "k": k,
        "max_iter": max_iter,
        "eps": eps,
        "reg_cov": reg_cov,
        "trim_pct": trim_pct,
        "maha_cutoff": maha_cutoff,
        "seed": seed,
        "train_fit_log_likelihood_clipped": ll_fit,
        "train_fit_pred_min": float(p_fit.min()),
        "train_fit_pred_median": float(np.median(p_fit)),
        "train_fit_pred_max": float(p_fit.max()),
        "phi_min": float(model.phi.min()),
        "phi_max": float(model.phi.max()),
        "phi_sum": float(model.phi.sum()),
        "runtime_sec": round(elapsed, 2),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"Training finished in {elapsed:.2f}s | "
        f"LL_clip={ll_fit:.2f} | phi in [{model.phi.min():.4f}, {model.phi.max():.4f}]"
    )
    print(f"Saved model:   {model_path}")
    print(f"Saved summary: {summary_path}")
    print("=================================================================\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train unmodified gmm.py on Tail 674 X_train only.")
    parser.add_argument("--splits-path", type=Path, default=DEFAULT_SPLITS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--eps", type=float, default=1e-4)
    parser.add_argument("--reg-cov", type=float, default=0.1)
    parser.add_argument("--trim-pct", type=float, default=98.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_gmm_only(
        splits_path=args.splits_path,
        output_dir=args.output_dir,
        k=args.k,
        max_iter=args.max_iter,
        eps=args.eps,
        reg_cov=args.reg_cov,
        trim_pct=args.trim_pct,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
