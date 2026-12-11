#!/usr/bin/env python3
"""
Train and evaluate the exact unmodified GaussianMixtures model (gmm.py) on ALL 105
preprocessed tabular flight features from preprocess.py (tabular/X_healthy & tabular/X).

Anomaly Detection Rule:
    p(x) = gmm.pred(x) = sum_j phi_j * N(x | mu_j, Sigma_j)
    If p(x) <= tau (density is very small in the 105D nominal mixture), mark as anomaly.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gmm import GaussianMixtures
from preprocess import CLASS_NAMES

K_CANDIDATES = [4, 8, 16, 32]
DEFAULT_TARGET_K = 32
DEFAULT_REG_COV = 0.1
DEFAULT_MAHA_TRIM_PCT = 98.0
DEFAULT_MAX_ITER = 30
DEFAULT_EPS = 1e-4
DEFAULT_SEED = 42
DEFAULT_ALPHA = 0.05


def load_tabular_split(h5_path: Path, healthy_only: bool = False) -> dict:
    """Load preprocessed 105D tabular features and flight metadata from HDF5."""
    with h5py.File(h5_path, "r") as f:
        x_key = "tabular/X_healthy" if healthy_only else "tabular/X"
        X = f[x_key][:].astype(np.float64)
        raw_names = f["tabular/feature_names"][:]
        feature_names = [
            n.decode("utf-8") if isinstance(n, (bytes, np.bytes_)) else str(n)
            for n in raw_names
        ]
        if healthy_only:
            hmask = f["metadata/healthy_mask"][:]
            y = f["y"][hmask]
            yb = f["y_binary"][hmask]
            rec = f["metadata/flight_record"][hmask]
            mech = f["metadata/known_mech_anomaly"][hmask]
        else:
            y = f["y"][:]
            yb = f["y_binary"][:]
            rec = f["metadata/flight_record"][:]
            mech = f["metadata/known_mech_anomaly"][:]

    return {
        "X": X,
        "feature_names": feature_names,
        "y": y.astype(np.int64),
        "y_binary": yb.astype(np.int64),
        "flight_record": rec.astype(np.int64),
        "known_mech_anomaly": mech.astype(np.int64),
    }


def load_sequence_split(h5_path: Path) -> dict:
    """Load standardized 3D flight time series (N, 160, 20) for physical profile plots."""
    with h5py.File(h5_path, "r") as f:
        return {
            "X_seq": f["X"][:],
            "y": f["y"][:].astype(np.int64),
            "y_binary": f["y_binary"][:].astype(np.int64),
            "flight_record": f["metadata/flight_record"][:].astype(np.int64),
        }


def compute_maha_trim_mask(
    X: np.ndarray,
    trim_pct: float = DEFAULT_MAHA_TRIM_PCT,
    reg: float = 1e-2,
) -> tuple[np.ndarray, float]:
    """
    Identify extreme multivariate outlier flights via empirical Mahalanobis distance.

    Unmodified gmm.py evaluates multivariate_normal.pdf directly in probability space
    (rather than log-space) and divides by sum(weighted_pdfs) in e_step. Removing the
    extreme top 2% healthy tail in 105D prevents float64 0/0 underflow in EM while
    preserving 98% of nominal training flights.
    """
    if trim_pct >= 100.0:
        return np.ones(len(X), dtype=bool), float("inf")
    mu0 = np.mean(X, axis=0)
    cov0 = np.cov(X, rowvar=False) + reg * np.eye(X.shape[1])
    L0 = np.linalg.cholesky(cov0)
    sol = np.linalg.solve(L0, (X - mu0).T)
    maha2 = np.sum(sol ** 2, axis=0)
    cutoff = float(np.percentile(maha2, trim_pct))
    return maha2 <= cutoff, cutoff


def compute_gmm_logpdf(gmm: GaussianMixtures, X: np.ndarray, batch_size: int = 20000) -> np.ndarray:
    """
    Evaluate exact log p(x) = log sum_j phi_j N(x | mu_j, Sigma_j) via Cholesky log-sum-exp.
    Used externally for Held-Out LL diagnostics and breaking ties when gmm.pred(x) < 5e-324.
    """
    n_samples, dim = X.shape
    log_norm_const = -0.5 * dim * np.log(2.0 * np.pi)
    chol_factors = []
    logdets = []
    log_phis = []
    for j in range(gmm.k):
        L = np.linalg.cholesky(gmm.sigma[j])
        chol_factors.append(L)
        logdets.append(2.0 * float(np.sum(np.log(np.diag(L)))))
        log_phis.append(float(np.log(max(gmm.phi[j], 1e-300))))

    out = np.empty(n_samples, dtype=np.float64)
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        xb = X[start:end]
        comp = np.empty((end - start, gmm.k), dtype=np.float64)
        for j in range(gmm.k):
            sol = np.linalg.solve(chol_factors[j], (xb - gmm.mu[j]).T)
            maha2 = np.sum(sol ** 2, axis=0)
            comp[:, j] = log_norm_const - 0.5 * (logdets[j] + maha2) + log_phis[j]
        m = np.max(comp, axis=1, keepdims=True)
        out[start:end] = m[:, 0] + np.log(np.sum(np.exp(comp - m), axis=1))
    return out


def fit_gmm_with_epoch_history(
    k: int,
    X_fit: np.ndarray,
    X_dev_nom: np.ndarray,
    reg_cov: float,
    max_iter: int,
    eps: float,
    seed: int,
) -> tuple[GaussianMixtures, list[dict]]:
    """
    Fit unmodified GaussianMixtures from gmm.py and record Train Fit & Dev Nominal
    NLL loss (-mean log p(x)) at every EM epoch without modifying gmm.py.
    Executes the exact initialization, e_step, m_step, and stopping rule of gmm.fit(X_fit).
    """
    gmm = GaussianMixtures(k=k, max_iter=max_iter, eps=eps, reg_cov=reg_cov, random_state=seed)
    m, n = X_fit.shape
    rng = np.random.default_rng(seed)
    random_idx = rng.choice(m, size=k, replace=False)
    gmm.mu = X_fit[random_idx].copy()
    gmm.sigma = np.tile(np.eye(n), (k, 1, 1))
    gmm.phi = np.full(k, 1.0 / k)

    history = []
    # Epoch 0 = initial spherical state before EM updates
    init_tr_ll = float(np.mean(compute_gmm_logpdf(gmm, X_fit)))
    init_dv_ll = float(np.mean(compute_gmm_logpdf(gmm, X_dev_nom)))
    history.append({
        "epoch": 0,
        "train_nll": -init_tr_ll,
        "dev_nom_nll": -init_dv_ll,
        "train_mean_ll": init_tr_ll,
        "dev_nom_mean_ll": init_dv_ll,
        "delta_nll": None,
    })

    prev_log_likelihood = -np.inf
    prev_tr_nll = -init_tr_ll

    for ep in range(1, max_iter + 1):
        gmm.w = gmm.e_step(X_fit)
        gmm.m_step(X_fit)

        if np.isnan(gmm.mu).any() or np.isnan(gmm.sigma).any() or np.isnan(gmm.phi).any():
            raise RuntimeError(f"EM produced NaN at epoch {ep} for k={k}, reg_cov={reg_cov}")

        current_log_likelihood = float(np.sum(np.log(gmm.pred(X_fit) + 1e-12)))
        tr_ll = float(np.mean(compute_gmm_logpdf(gmm, X_fit)))
        dv_ll = float(np.mean(compute_gmm_logpdf(gmm, X_dev_nom)))
        tr_nll = -tr_ll
        dv_nll = -dv_ll
        history.append({
            "epoch": ep,
            "train_nll": tr_nll,
            "dev_nom_nll": dv_nll,
            "train_mean_ll": tr_ll,
            "dev_nom_mean_ll": dv_ll,
            "delta_nll": float(prev_tr_nll - tr_nll),
        })
        prev_tr_nll = tr_nll

        if ep % 5 == 0 or ep == 1 or ep == max_iter:
            print(
                f"    [k={k} epoch {ep:2d}/{max_iter}] "
                f"Train NLL={tr_nll:.3f} | Dev0 NLL={dv_nll:.3f} | Gap={dv_nll - tr_nll:+.3f}",
                flush=True,
            )

        if abs(current_log_likelihood - prev_log_likelihood) < eps:
            break
        prev_log_likelihood = current_log_likelihood

    return gmm, history


def predict_flight_probabilities(
    gmm: GaussianMixtures,
    X: np.ndarray,
    tau_primary: float,
    ll_ref_sorted: np.ndarray,
    log_tau_primary: float | None = None,
) -> dict[str, np.ndarray]:
    """
    Predict per-flight density p(x) = gmm.pred(x) and derive anomaly flags and [0, 1] scores.
    Uses exact gmm.pred(X) directly from the user's unmodified GaussianMixtures class.
    """
    p_x = gmm.pred(X)
    log_p_x = compute_gmm_logpdf(gmm, X)

    if log_tau_primary is None:
        log_tau_primary = float(np.log(max(tau_primary, 1e-300)))
    delta = np.clip(log_p_x - log_tau_primary, -60.0, 60.0)
    p_belong_bayes = 1.0 / (1.0 + np.exp(-delta))

    ranks = np.searchsorted(ll_ref_sorted, log_p_x, side="right")
    p_belong_conformal = np.clip((ranks + 1.0) / (len(ll_ref_sorted) + 1.0), 0.0, 1.0)

    is_anomaly = (p_x <= tau_primary).astype(np.int64)
    return {
        "p_x": p_x,
        "log_p_x": log_p_x,
        "p_belong_bayes": p_belong_bayes,
        "p_not_belong_bayes": 1.0 - p_belong_bayes,
        "p_belong_conformal": p_belong_conformal,
        "is_anomaly": is_anomaly,
    }


def select_k_and_record_history(
    X_fit: np.ndarray,
    X_dev: np.ndarray,
    yb_dev: np.ndarray,
    ks: list[int],
    target_k: int | None,
    reg_cov: float,
    max_iter: int,
    eps: float,
    seed: int,
) -> tuple[int, GaussianMixtures, list[dict], list[dict]]:
    """
    Evaluate candidates in ks using unmodified gmm.py, record full per-epoch NLL history
    for the chosen model (target_k if specified, else highest Dev0 LL), and return (best_k, best_gmm, sweep, epoch_history).
    """
    dev_nom_mask = yb_dev == 0
    X_dev_nom = X_dev[dev_nom_mask]
    sweep = []
    fitted_models = {}
    epoch_histories = {}

    for k in ks:
        t0 = time.time()
        record_hist = (target_k is None) or (k == target_k)
        if record_hist:
            gmm, hist = fit_gmm_with_epoch_history(
                k=k, X_fit=X_fit, X_dev_nom=X_dev_nom,
                reg_cov=reg_cov, max_iter=max_iter, eps=eps, seed=seed,
            )
            epoch_histories[k] = hist
        else:
            gmm = GaussianMixtures(
                k=k, max_iter=max_iter, eps=eps, reg_cov=reg_cov, random_state=seed
            )
            gmm.fit(X_fit)
        dt = time.time() - t0

        if np.isnan(gmm.mu).any() or np.isnan(gmm.sigma).any() or np.isnan(gmm.phi).any():
            raise RuntimeError(f"gmm.fit produced NaN for k={k}, reg_cov={reg_cov}")

        ll_tr = compute_gmm_logpdf(gmm, X_fit)
        ll_dev = compute_gmm_logpdf(gmm, X_dev)
        p_dev = gmm.pred(X_dev)

        ll_tr_mean = float(np.mean(ll_tr))
        ll_dev_nom = ll_dev[dev_nom_mask]
        ll_dev_nom_mean = float(np.mean(ll_dev_nom))
        ll_dev_nom_se = float(np.std(ll_dev_nom, ddof=1) / np.sqrt(len(ll_dev_nom)))

        rec = {
            "k": int(k),
            "fit_time_s": float(dt),
            "train_mean_ll": ll_tr_mean,
            "dev_nom_mean_ll": ll_dev_nom_mean,
            "dev_nom_ll_se": ll_dev_nom_se,
            "gap_train_dev": float(ll_tr_mean - ll_dev_nom_mean),
            "dev_roc_auc_density": float(roc_auc_score(yb_dev, -p_dev)),
            "dev_roc_auc_logp": float(roc_auc_score(yb_dev, -ll_dev)),
            "dev_pr_auc": float(average_precision_score(yb_dev, -ll_dev)),
            "min_phi": float(np.min(gmm.phi)),
        }
        sweep.append(rec)
        fitted_models[k] = gmm
        print(
            f"  [k={k:2d}] time={dt:5.1f}s | train_ll={ll_tr_mean:+.2f} | "
            f"dev0_ll={ll_dev_nom_mean:+.2f} (±{ll_dev_nom_se:.2f}) | "
            f"gap={rec['gap_train_dev']:+.2f} | Dev AUC={rec['dev_roc_auc_logp']:.4f} | "
            f"PR={rec['dev_pr_auc']:.4f}",
            flush=True,
        )

    if target_k is not None and target_k in fitted_models:
        best_k = target_k
    else:
        best_rec = max(sweep, key=lambda r: r["dev_nom_mean_ll"])
        best_k = int(best_rec["k"])

    for r in sweep:
        r["selected"] = bool(r["k"] == best_k)

    return best_k, fitted_models[best_k], sweep, epoch_histories[best_k]


def compute_threshold_metrics(
    p_x: np.ndarray,
    log_p_x: np.ndarray,
    y_true_bin: np.ndarray,
    tau_p: float,
    log_tau: float | None = None,
) -> dict:
    """Compute detection performance at a density cutoff p(x) <= tau_p."""
    pred = (p_x <= tau_p).astype(np.int64)
    if log_tau is not None and tau_p == 0.0:
        pred = (log_p_x <= log_tau).astype(np.int64)
    cm = confusion_matrix(y_true_bin, pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    nom_mask = y_true_bin == 0
    return {
        "tau_p_x": float(tau_p),
        "log10_tau_p_x": float(log_tau / np.log(10.0)) if log_tau is not None else (
            float(np.log10(max(tau_p, 1e-300)))
        ),
        "flagged_count": int(pred.sum()),
        "flagged_fraction": float(pred.mean()),
        "nominal_fpr": float(pred[nom_mask].mean()),
        "specificity": float(1.0 - pred[nom_mask].mean()),
        "precision": float(precision_score(y_true_bin, pred, zero_division=0)),
        "recall": float(recall_score(y_true_bin, pred, zero_division=0)),
        "f1": float(f1_score(y_true_bin, pred, zero_division=0)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def evaluate_split(
    split_name: str,
    y: np.ndarray,
    yb: np.ndarray,
    probs: dict[str, np.ndarray],
    thresholds: dict[str, float],
    log_thresholds: dict[str, float],
    primary_name: str,
) -> dict:
    """Compute overall and per-class evaluation metrics for 105D flights."""
    p_x = probs["p_x"]
    log_p_x = probs["log_p_x"]
    roc_p = float(roc_auc_score(yb, -p_x))
    roc_logp = float(roc_auc_score(yb, -log_p_x))
    pr_auc = float(average_precision_score(yb, -log_p_x))

    by_threshold = {}
    for tname, tau_val in thresholds.items():
        by_threshold[tname] = compute_threshold_metrics(
            p_x, log_p_x, yb, tau_val, log_tau=log_thresholds.get(tname)
        )

    tau_prim = thresholds[primary_name]
    pred_prim = (p_x <= tau_prim).astype(np.int64)
    per_class = {}
    for cid, cname in enumerate(CLASS_NAMES):
        cmask = y == cid
        cp = p_x[cmask]
        cl = log_p_x[cmask]
        cpred = pred_prim[cmask]
        entry = {
            "count": int(cmask.sum()),
            "mean_density_p_x": float(np.mean(cp)),
            "median_density_p_x": float(np.median(cp)),
            "p05_density_p_x": float(np.percentile(cp, 5)),
            "mean_log_p_x": float(np.mean(cl)),
            "median_log_p_x": float(np.median(cl)),
            "mean_p_belong_bayes": float(np.mean(probs["p_belong_bayes"][cmask])),
            "mean_p_belong_conformal": float(np.mean(probs["p_belong_conformal"][cmask])),
            "flagged_fraction_primary": float(np.mean(cpred)),
        }
        if cid == 0:
            entry["specificity_primary"] = float(1.0 - np.mean(cpred))
            entry["roc_auc_vs_nominal"] = None
            entry["pr_auc_vs_nominal"] = None
        else:
            pair_mask = (y == 0) | (y == cid)
            pair_y = (y[pair_mask] == cid).astype(np.int64)
            entry["recall_primary"] = float(np.mean(cpred))
            entry["roc_auc_vs_nominal"] = float(roc_auc_score(pair_y, -log_p_x[pair_mask]))
            entry["pr_auc_vs_nominal"] = float(average_precision_score(pair_y, -log_p_x[pair_mask]))
        per_class[cname] = entry

    return {
        "split": split_name,
        "n_flights": int(len(y)),
        "n_nominal": int((yb == 0).sum()),
        "n_anomaly": int((yb == 1).sum()),
        "roc_auc_density": roc_p,
        "roc_auc": roc_logp,
        "pr_auc": pr_auc,
        "primary_threshold_name": primary_name,
        "at_primary": by_threshold[primary_name],
        "thresholds_comparison": by_threshold,
        "per_class": per_class,
    }


def compute_top_feature_attributions(
    X_flagged: np.ndarray,
    feature_names: list[str],
    top_k: int = 15,
) -> list[dict]:
    """Rank 105D tabular features by mean |z-score| on flights flagged as anomalies."""
    if len(X_flagged) == 0:
        return []
    mean_abs_z = np.mean(np.abs(X_flagged), axis=0)
    order = np.argsort(mean_abs_z)[::-1][:top_k]
    return [
        {"feature": feature_names[idx], "mean_abs_z": float(mean_abs_z[idx])}
        for idx in order
    ]


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index (PSI) between Dev Nominal and Test Nominal log p(x)."""
    quantiles = np.linspace(0.0, 100.0, bins + 1)
    edges = np.percentile(expected, quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    e_counts = np.histogram(expected, bins=edges)[0] / max(len(expected), 1)
    a_counts = np.histogram(actual, bins=edges)[0] / max(len(actual), 1)
    e_counts = np.clip(e_counts, 1e-6, None)
    a_counts = np.clip(a_counts, 1e-6, None)
    return float(np.sum((a_counts - e_counts) * np.log(a_counts / e_counts)))


def save_epoch_loss_plot(
    out_paths: list[Path],
    epoch_history: list[dict],
    k_val: int,
) -> None:
    """Plot a clean single-panel Epoch vs. Loss curve for Train and Dev."""
    epochs = np.array([r["epoch"] for r in epoch_history], dtype=int)
    tr_nll = np.array([r["train_nll"] for r in epoch_history], dtype=float)
    dv_nll = np.array([r["dev_nom_nll"] for r in epoch_history], dtype=float)

    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=220)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25, linestyle="--", linewidth=0.7)

    ax.plot(epochs, tr_nll, marker="o", ms=4.2, lw=2.2, color="#1d4ed8", label="Train")
    ax.plot(epochs, dv_nll, marker="s", ms=4.0, lw=2.2, color="#ea580c", label="Dev")

    ax.set_title(f"Loss vs. Epoch (k={k_val})", fontsize=11.0, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=10.0)
    ax.set_ylabel("Loss", fontsize=10.0)
    ax.legend(fontsize=9.2, loc="upper right", frameon=True, framealpha=0.92, edgecolor="#e2e8f0")

    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_diagnostics_plot(
    out_path: Path,
    k_sweep: list[dict],
    best_k: int,
    gmm: GaussianMixtures,
    y_test: np.ndarray,
    yb_test: np.ndarray,
    test_probs: dict[str, np.ndarray],
    thresholds: dict[str, float],
    primary_name: str,
) -> None:
    """Generate publication-quality 2x2 evaluation dashboard for the 105D GMM model."""
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6), dpi=220)
    plt.subplots_adjust(hspace=0.33, wspace=0.25)

    for ax in axes.ravel():
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.25, linestyle="--", linewidth=0.7)

    # Panel 1: Model Selection Curve (Train vs Dev0 Mean log p(x) with +/-1 SE ribbon)
    ax1 = axes[0, 0]
    ks = [r["k"] for r in k_sweep]
    tr_lls = np.array([r["train_mean_ll"] for r in k_sweep], dtype=float)
    dv_lls = np.array([r["dev_nom_mean_ll"] for r in k_sweep], dtype=float)
    dv_ses = np.array([r.get("dev_nom_ll_se", 0.0) for r in k_sweep], dtype=float)

    ax1.plot(ks, tr_lls, marker="o", ms=6.5, lw=2.2, color="#1d4ed8", label="Train Fit Healthy Mean log p(x)")
    ax1.plot(ks, dv_lls, marker="s", ms=6.5, lw=2.2, color="#ea580c", label="Dev Nominal Mean log p(x)")
    ax1.fill_between(ks, dv_lls - dv_ses, dv_lls + dv_ses, color="#ea580c", alpha=0.16, label="Dev0 +/- 1 SE")

    sel = [r for r in k_sweep if r["k"] == best_k][0]
    ax1.scatter([best_k], [sel["dev_nom_mean_ll"]], s=170, color="#dc2626", edgecolor="white", linewidth=1.2, zorder=5, label=f"Selected k*={best_k}")
    x_txt = ks[len(ks) // 2] if len(ks) >= 3 else best_k * 0.55
    ax1.annotate(
        f"k*={best_k} (Dev0={sel['dev_nom_mean_ll']:+.2f}, Gap={sel['gap_train_dev']:+.2f})",
        xy=(best_k, sel["dev_nom_mean_ll"]),
        xytext=(x_txt, sel["dev_nom_mean_ll"] - 7.5),
        fontsize=8.1,
        fontweight="bold",
        color="#991b1b",
        bbox={"boxstyle": "round,pad=0.32", "fc": "#fef2f2", "ec": "#fca5a5", "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.2, "connectionstyle": "arc3,rad=0.18"},
    )
    ax1.set_ylim(float(np.min(dv_lls - dv_ses)) - 3.0, float(np.max(tr_lls)) + 2.2)
    ax1.set_xticks(ks)
    ax1.set_title("105D Exact GaussianMixtures: Held-Out LL vs. k", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Number of Mixture Components (k)", fontsize=9.5)
    ax1.set_ylabel("Mean log p(x)", fontsize=9.5)
    ax1.legend(fontsize=8.2, loc="lower right", framealpha=0.94)

    # Panel 2: log10 p(x) distribution across Test classes with threshold lines & rejection zone
    ax2 = axes[0, 1]
    log10_p = test_probs["log_p_x"] / np.log(10.0)
    lo, hi = np.percentile(log10_p, [0.5, 99.8])
    bins = np.linspace(lo, hi, 60)
    palette = ["#1d4ed8", "#ea580c", "#15803d", "#dc2626"]
    for cid, cname in enumerate(CLASS_NAMES):
        cm = y_test == cid
        if cid == 0:
            ax2.hist(log10_p[cm], bins=bins, density=True, histtype="stepfilled", alpha=0.14, color=palette[cid])
        ax2.hist(log10_p[cm], bins=bins, density=True, histtype="step", lw=1.95, color=palette[cid], label=cname)

    if primary_name in thresholds:
        prim_10 = np.log10(max(thresholds[primary_name], 1e-300))
        ax2.axvspan(lo, prim_10, color="#dc2626", alpha=0.06, zorder=0)
    for tname, col, ls in [("tau_p02", "#6d28d9", ":"), ("tau_p05", "#0f172a", "--"), ("tau_f1", "#64748b", "-.")]:
        if tname in thresholds:
            t_log10 = np.log10(max(thresholds[tname], 1e-300))
            lbl = f"{tname} ({thresholds[tname]:.1e})"
            if tname == primary_name:
                lbl += " [ACTIVE]"
            ax2.axvline(t_log10, color=col, ls=ls, lw=1.8, label=lbl)
    ax2.set_xlim(lo, hi)
    ax2.set_title("Test log10 gmm.pred(x) Density & Thresholds", fontsize=11, fontweight="bold")
    ax2.set_xlabel("log10 p(x) in 105D", fontsize=9.5)
    ax2.set_ylabel("Probability Density", fontsize=9.5)
    ax2.legend(fontsize=7.6, loc="upper left", framealpha=0.94)

    # Panel 3: Per-class Test ROC curves
    ax3 = axes[1, 0]
    score = -test_probs["log_p_x"]
    fpr_all, tpr_all, _ = roc_curve(yb_test, score)
    auc_all = roc_auc_score(yb_test, score)
    ax3.plot(fpr_all, tpr_all, color="#0f172a", lw=2.4, label=f"All Anomalies (AUC={auc_all:.3f})")
    for cid, cname in enumerate(CLASS_NAMES[1:], start=1):
        pm = (y_test == 0) | (y_test == cid)
        py = (y_test[pm] == cid).astype(np.int64)
        fp, tp, _ = roc_curve(py, score[pm])
        cauc = roc_auc_score(py, score[pm])
        ax3.plot(fp, tp, lw=1.9, color=palette[cid], label=f"{cname} (AUC={cauc:.3f})")
    ax3.plot([0, 1], [0, 1], color="#94a3b8", ls="--", lw=1.1, label="Random Baseline")
    ax3.set_title("Held-Out Test ROC Curves (9,984 Flights, 105D)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("False Positive Rate (Nominal Flagged)", fontsize=9.5)
    ax3.set_ylabel("True Positive Rate (Anomaly Recall)", fontsize=9.5)
    ax3.legend(fontsize=8.3, loc="lower right", framealpha=0.94)

    # Panel 4: Learned Component Weights (sorted cleanly when k > 12 to avoid crowding)
    ax4 = axes[1, 1]
    phi_sorted = np.sort(gmm.phi)[::-1]
    comp_idx = np.arange(gmm.k)
    bar_cols = ["#1d4ed8" if idx < 3 else "#3b82f6" for idx in comp_idx]
    bars = ax4.bar(comp_idx, phi_sorted, width=0.70 if gmm.k > 12 else 0.56, color=bar_cols, alpha=0.90)
    if gmm.k <= 12:
        for b, w in zip(bars, phi_sorted):
            ax4.text(b.get_x() + b.get_width() / 2, w + 0.01, f"{w*100:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax4.set_xticks(comp_idx)
        ax4.set_xticklabels([f"C{j+1}" for j in comp_idx], fontsize=8.5)
    else:
        for idx in range(min(4, gmm.k)):
            w = phi_sorted[idx]
            ax4.text(idx, w + 0.008, f"{w*100:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1e293b")
        ticks = [0, 7, 15, 23, gmm.k - 1]
        ax4.set_xticks([t for t in ticks if t < gmm.k])
        ax4.set_xticklabels([f"#{t+1}" for t in ticks if t < gmm.k], fontsize=8.5)
    ax4.set_ylim(0, max(phi_sorted) * 1.24)
    ax4.set_title(f"Sorted Mixture Weights phi_j (k*={best_k}, phi_min={gmm.phi.min():.4f})", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Gaussian Component Rank (Largest -> Smallest)", fontsize=9.5)
    ax4.set_ylabel("Component Weight phi_j", fontsize=9.5)

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def replot_diagnostics_only() -> None:
    """Regenerate Output/gmm_diagnostics.png & epoch loss plot directly from saved model & metrics."""
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "Data" / "processed"
    out_dir = base_dir / "Output"
    root_figs_dir = base_dir.parent / "FIGS"
    with open(out_dir / "gmm_model.pkl", "rb") as f:
        bundle = pickle.load(f)
    with open(out_dir / "gmm_metrics.json", "r") as f:
        metrics = json.load(f)
    test_data = load_tabular_split(data_dir / "test.h5", healthy_only=False)
    test_probs = predict_flight_probabilities(
        bundle["gmm"],
        test_data["X"],
        bundle["tau_primary"],
        bundle["ll_train_ref_sorted"],
        bundle["log_tau_primary"],
    )
    diag_path = out_dir / "gmm_diagnostics.png"
    save_diagnostics_plot(
        diag_path,
        k_sweep=metrics["k_selection"],
        best_k=bundle["k"],
        gmm=bundle["gmm"],
        y_test=test_data["y"],
        yb_test=test_data["y_binary"],
        test_probs=test_probs,
        thresholds=metrics["thresholds"],
        primary_name=metrics["primary_threshold_name"],
    )
    print(f"Replotted diagnostics plot: {diag_path}")
    if "epoch_history" in metrics and metrics["epoch_history"]:
        epoch_paths = [
            out_dir / "gmm_epoch_loss.png",
            out_dir / "report_figs" / "fig_epoch_loss.png",
            root_figs_dir / "fig_epoch_loss.png",
        ]
        save_epoch_loss_plot(epoch_paths, metrics["epoch_history"], k_val=bundle["k"])
        print(f"Replotted epoch loss plot: {epoch_paths[0]}")


def run_pipeline(
    target_k: int = DEFAULT_TARGET_K,
    ks: list[int] | None = None,
    alpha: float = DEFAULT_ALPHA,
    custom_threshold: float | None = None,
    maha_trim_pct: float = DEFAULT_MAHA_TRIM_PCT,
    reg_cov: float = DEFAULT_REG_COV,
    max_iter: int = DEFAULT_MAX_ITER,
    seed: int = DEFAULT_SEED,
) -> None:
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "Data" / "processed"
    out_dir = base_dir / "Output"
    out_dir.mkdir(parents=True, exist_ok=True)
    root_figs_dir = base_dir.parent / "FIGS"

    if ks is None:
        ks = list(K_CANDIDATES)
    if target_k is not None and target_k not in ks:
        ks = sorted(set(ks + [target_k]))

    print("Loading 105D preprocessed tabular datasets (from preprocess.py)...")
    tr_healthy = load_tabular_split(data_dir / "train.h5", healthy_only=True)
    tr_all = load_tabular_split(data_dir / "train.h5", healthy_only=False)
    dev_data = load_tabular_split(data_dir / "dev.h5", healthy_only=False)
    test_data = load_tabular_split(data_dir / "test.h5", healthy_only=False)

    X_tr_healthy = tr_healthy["X"]
    feature_names = tr_healthy["feature_names"]
    dim = X_tr_healthy.shape[1]
    assert dim == 105, f"Expected 105 tabular features, got {dim}"
    print(f"Loaded shapes: train_healthy={X_tr_healthy.shape}, dev={dev_data['X'].shape}, test={test_data['X'].shape}")

    fit_mask, maha_cutoff = compute_maha_trim_mask(X_tr_healthy, trim_pct=maha_trim_pct)
    X_fit = X_tr_healthy[fit_mask]
    n_trimmed = int((~fit_mask).sum())
    print(
        f"Training matrix: {len(X_fit):,} healthy flights ({maha_trim_pct:.1f}% Mahalanobis core, "
        f"trimmed {n_trimmed:,} extreme tail flights with D^2 > {maha_cutoff:.1f})"
    )

    print(f"\nRunning exact unmodified gmm.py over k={ks} (target k*={target_k}, reg_cov={reg_cov}, max_iter={max_iter})...")
    best_k, best_gmm, k_sweep, epoch_history = select_k_and_record_history(
        X_fit=X_fit,
        X_dev=dev_data["X"],
        yb_dev=dev_data["y_binary"],
        ks=ks,
        target_k=target_k,
        reg_cov=reg_cov,
        max_iter=max_iter,
        eps=DEFAULT_EPS,
        seed=seed,
    )
    print(f"\nSelected model: GaussianMixtures(k*={best_k}, dim={dim})")

    # Calibrate density thresholds strictly on unseen Dev Nominal flights
    p_dev = best_gmm.pred(dev_data["X"])
    ll_dev = compute_gmm_logpdf(best_gmm, dev_data["X"])
    dev_nom_mask = dev_data["y_binary"] == 0
    p_dev_nom = p_dev[dev_nom_mask]
    ll_dev_nom = ll_dev[dev_nom_mask]
    ll_ref_sorted = np.sort(ll_dev_nom)
    p_ref_sorted = np.sort(p_dev_nom)

    prec_c, rec_c, thr_c = precision_recall_curve(dev_data["y_binary"], -ll_dev)
    f1_c = 2.0 * prec_c * rec_c / np.maximum(prec_c + rec_c, 1e-12)
    best_idx = int(np.argmax(f1_c[:-1]))
    log_tau_f1 = float(-thr_c[best_idx])
    tau_f1 = float(np.exp(log_tau_f1))

    tau_p05 = float(np.percentile(p_dev_nom, 5.0))
    log_tau_p05 = float(np.percentile(ll_dev_nom, 5.0))
    tau_p02 = float(np.percentile(p_dev_nom, 2.0))
    log_tau_p02 = float(np.percentile(ll_dev_nom, 2.0))
    tau_p01 = float(np.percentile(p_dev_nom, 1.0))
    log_tau_p01 = float(np.percentile(ll_dev_nom, 1.0))

    thresholds = {
        "tau_p01": tau_p01,
        "tau_p02": tau_p02,
        "tau_p05": tau_p05,
        "tau_f1": tau_f1,
    }
    log_thresholds = {
        "tau_p01": log_tau_p01,
        "tau_p02": log_tau_p02,
        "tau_p05": log_tau_p05,
        "tau_f1": log_tau_f1,
    }

    if custom_threshold is not None:
        primary_name = "custom"
        thresholds["custom"] = float(custom_threshold)
        log_thresholds["custom"] = float(np.log(max(custom_threshold, 1e-300)))
    elif abs(alpha - 0.05) < 1e-9:
        primary_name = "tau_p05"
    elif abs(alpha - 0.02) < 1e-9:
        primary_name = "tau_p02"
    elif abs(alpha - 0.01) < 1e-9:
        primary_name = "tau_p01"
    else:
        primary_name = f"tau_alpha_{alpha:.3f}"
        thresholds[primary_name] = float(np.percentile(p_dev_nom, 100.0 * alpha))
        log_thresholds[primary_name] = float(np.percentile(ll_dev_nom, 100.0 * alpha))

    tau_primary = thresholds[primary_name]
    log_tau_primary = log_thresholds[primary_name]
    print(
        f"Active anomaly rule: gmm.pred(x) <= {primary_name} = {tau_primary:.3e} "
        f"(log p(x) <= {log_tau_primary:.2f})"
    )

    train_probs = predict_flight_probabilities(
        best_gmm, tr_all["X"], tau_primary, ll_ref_sorted, log_tau_primary
    )
    dev_probs = predict_flight_probabilities(
        best_gmm, dev_data["X"], tau_primary, ll_ref_sorted, log_tau_primary
    )
    test_probs = predict_flight_probabilities(
        best_gmm, test_data["X"], tau_primary, ll_ref_sorted, log_tau_primary
    )

    ll_fit = compute_gmm_logpdf(best_gmm, X_fit)
    ll_dev_nom_vals = dev_probs["log_p_x"][dev_data["y_binary"] == 0]
    ll_test_nom_vals = test_probs["log_p_x"][test_data["y_binary"] == 0]

    tr_mean_ll = float(np.mean(ll_fit))
    dv_mean_ll = float(np.mean(ll_dev_nom_vals))
    dv_se_ll = float(np.std(ll_dev_nom_vals, ddof=1) / np.sqrt(len(ll_dev_nom_vals)))
    te_mean_ll = float(np.mean(ll_test_nom_vals))
    te_se_ll = float(np.std(ll_test_nom_vals, ddof=1) / np.sqrt(len(ll_test_nom_vals)))
    psi_dev_test = compute_psi(ll_dev_nom_vals, ll_test_nom_vals)

    dev_eval = evaluate_split(
        "dev", dev_data["y"], dev_data["y_binary"], dev_probs, thresholds, log_thresholds, primary_name
    )
    test_eval = evaluate_split(
        "test", test_data["y"], test_data["y_binary"], test_probs, thresholds, log_thresholds, primary_name
    )

    print(
        f"Held-out Nominal Mean LL: TrainFit={tr_mean_ll:+.2f} | "
        f"Dev0={dv_mean_ll:+.2f} (±{dv_se_ll:.2f}) | Test0={te_mean_ll:+.2f} (±{te_se_ll:.2f}) | "
        f"Gap(Tr->Te)={tr_mean_ll - te_mean_ll:+.2f} | PSI={psi_dev_test:.4f}"
    )
    ap = test_eval["at_primary"]
    print(
        f"Test Evaluation ({len(test_data['y']):,} flights, 105D, k*={best_k}): ROC-AUC={test_eval['roc_auc']:.4f} "
        f"(density={test_eval['roc_auc_density']:.4f}) | PR-AUC={test_eval['pr_auc']:.4f}"
    )
    print(
        f"At {primary_name}={tau_primary:.3e}: Flagged={ap['flagged_count']:,}/{len(test_data['y']):,} "
        f"({ap['flagged_fraction']*100:.2f}%) | Nominal FPR={ap['nominal_fpr']*100:.2f}% | "
        f"Precision={ap['precision']*100:.1f}% | Recall={ap['recall']*100:.2f}% | F1={ap['f1']:.4f}"
    )

    flagged_mask = test_probs["is_anomaly"] == 1
    top_features = compute_top_feature_attributions(
        test_data["X"][flagged_mask], feature_names, top_k=15
    )

    samples = []
    nom_idx = np.where((test_data["y"] == 0) & (test_probs["is_anomaly"] == 0))[0]
    if len(nom_idx) >= 2:
        med_pos = np.argsort(test_probs["log_p_x"][nom_idx])[len(nom_idx) // 2]
        hi_pos = np.argmax(test_probs["log_p_x"][nom_idx])
        chosen_nom = [int(nom_idx[hi_pos]), int(nom_idx[med_pos])]
    else:
        chosen_nom = [int(i) for i in nom_idx[:2]]

    sample_indices = list(chosen_nom)
    for cid in [1, 2, 3]:
        cm = np.where(test_data["y"] == cid)[0]
        if len(cm) > 0:
            order_c = cm[np.argsort(test_probs["log_p_x"][cm])]
            sample_indices.extend([int(order_c[0]), int(order_c[len(order_c) // 4])])

    for idx in sample_indices[:8]:
        is_anom = bool(test_probs["is_anomaly"][idx])
        samples.append({
            "flight_record": int(test_data["flight_record"][idx]),
            "true_class": CLASS_NAMES[int(test_data["y"][idx])],
            "density_p_x": float(test_probs["p_x"][idx]),
            "log_p_x": float(test_probs["log_p_x"][idx]),
            "p_belong_bayes": float(test_probs["p_belong_bayes"][idx]),
            "p_belong_conformal": float(test_probs["p_belong_conformal"][idx]),
            "is_anomaly": is_anom,
            "belongs_to_gmm": not is_anom,
        })

    csv_path = out_dir / "test_flight_probabilities.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "flight_record",
            "true_label",
            "true_class",
            "y_binary",
            "gmm_pred_p_x",
            "log_p_x",
            "p_belong_bayes",
            "p_belong_conformal",
            "is_anomaly_p05",
            "is_anomaly_p02",
            "is_anomaly_p01",
            "is_anomaly_f1",
            "is_anomaly_primary",
            "decision",
        ])
        for i in range(len(test_data["y"])):
            px_i = float(test_probs["p_x"][i])
            anom_prim = int(test_probs["is_anomaly"][i])
            writer.writerow([
                int(test_data["flight_record"][i]),
                int(test_data["y"][i]),
                CLASS_NAMES[int(test_data["y"][i])],
                int(test_data["y_binary"][i]),
                f"{px_i:.6e}",
                f"{float(test_probs['log_p_x'][i]):.4f}",
                f"{float(test_probs['p_belong_bayes'][i]):.6f}",
                f"{float(test_probs['p_belong_conformal'][i]):.6f}",
                int(px_i <= thresholds["tau_p05"]),
                int(px_i <= thresholds["tau_p02"]),
                int(px_i <= thresholds["tau_p01"]),
                int(px_i <= thresholds["tau_f1"]),
                anom_prim,
                "Anomaly" if anom_prim else "Normal",
            ])
    print(f"Saved CSV predictions: {csv_path}")

    model_bundle = {
        "gmm": best_gmm,
        "k": int(best_k),
        "dim": int(dim),
        "feature_names": feature_names,
        "thresholds": thresholds,
        "log_thresholds": log_thresholds,
        "primary_threshold_name": primary_name,
        "tau_primary": float(tau_primary),
        "log_tau_primary": float(log_tau_primary),
        "ll_train_ref_sorted": ll_ref_sorted,
        "p_train_ref_sorted": p_ref_sorted,
        "config": {
            "k_selected": int(best_k),
            "reg_cov": reg_cov,
            "maha_trim_pct": maha_trim_pct,
            "maha_cutoff": maha_cutoff,
            "max_iter": max_iter,
            "eps": DEFAULT_EPS,
            "seed": seed,
            "alpha": alpha,
            "custom_threshold": custom_threshold,
            "n_train_healthy_total": int(len(X_tr_healthy)),
            "n_train_fit": int(len(X_fit)),
            "n_trimmed_train": int(n_trimmed),
        },
    }
    pkl_path = out_dir / "gmm_model.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(model_bundle, f)
    print(f"Saved model bundle: {pkl_path}")

    metrics = {
        "model_class": "GaussianMixtures (unmodified gmm.py)",
        "representation": "105D tabular flight features from preprocess.py (tabular/X_healthy & tabular/X)",
        "config": model_bundle["config"],
        "thresholds": thresholds,
        "log_thresholds": log_thresholds,
        "primary_threshold_name": primary_name,
        "primary_tau": float(tau_primary),
        "k_selection": k_sweep,
        "epoch_history": epoch_history,
        "heldout_ll_evaluation": {
            "k": int(best_k),
            "dim": int(dim),
            "train_mean_ll": tr_mean_ll,
            "dev_nom_mean_ll": dv_mean_ll,
            "dev_nom_ll_se": dv_se_ll,
            "test_nom_mean_ll": te_mean_ll,
            "test_nom_ll_se": te_se_ll,
            "gap_train_dev": float(tr_mean_ll - dv_mean_ll),
            "gap_train_test": float(tr_mean_ll - te_mean_ll),
        },
        "drift": {
            "psi_dev_to_test_nominal": psi_dev_test,
        },
        "cluster_weights": [float(w) for w in best_gmm.phi],
        "dev_evaluation": dev_eval,
        "test_evaluation": test_eval,
        "top_deviating_features_flagged": top_features,
        "sample_test_predictions": samples,
    }
    metrics_path = out_dir / "gmm_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics JSON: {metrics_path}")

    epoch_paths = [
        out_dir / "gmm_epoch_loss.png",
        out_dir / "report_figs" / "fig_epoch_loss.png",
        root_figs_dir / "fig_epoch_loss.png",
    ]
    save_epoch_loss_plot(epoch_paths, epoch_history, k_val=best_k)
    print(f"Saved epoch loss plot: {epoch_paths[0]} (+ report_figs/ & FIGS/)")

    diag_path = out_dir / "gmm_diagnostics.png"
    save_diagnostics_plot(
        diag_path,
        k_sweep=k_sweep,
        best_k=best_k,
        gmm=best_gmm,
        y_test=test_data["y"],
        yb_test=test_data["y_binary"],
        test_probs=test_probs,
        thresholds=thresholds,
        primary_name=primary_name,
    )
    print(f"Saved diagnostics plot: {diag_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train exact 105D GaussianMixtures anomaly detector.")
    parser.add_argument("--k", type=int, default=DEFAULT_TARGET_K, help="Target component count (default: 32).")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Healthy tail quantile cutoff (default: 0.05 -> 5%% nominal FPR).")
    parser.add_argument("--threshold", type=float, default=None, help="Explicit density cutoff tau on gmm.pred(x) (overrides --alpha).")
    parser.add_argument("--trim-pct", type=float, default=DEFAULT_MAHA_TRIM_PCT, help="Mahalanobis quantile to retain for EM fitting (default: 98.0).")
    parser.add_argument("--reg-cov", type=float, default=DEFAULT_REG_COV, help="Diagonal covariance regularization passed to GaussianMixtures.")
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER, help="Maximum EM iterations per fit.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    parser.add_argument("--replot-only", action="store_true", help="Regenerate plots from saved Output/gmm_model.pkl.")
    args = parser.parse_args()
    if args.replot_only:
        replot_diagnostics_only()
    else:
        run_pipeline(
            target_k=args.k,
            alpha=args.alpha,
            custom_threshold=args.threshold,
            maha_trim_pct=args.trim_pct,
            reg_cov=args.reg_cov,
            max_iter=args.max_iter,
            seed=args.seed,
        )
