#!/usr/bin/env python3
"""
Exact CS229 (Andrew Ng, "Mixtures of Gaussians and the EM Algorithm") Evaluation Module
for the existing unmodified GaussianMixtures implementation (gmm.py).

Strict compliance constraints:
- Uses ONLY the existing unmodified GaussianMixtures class from gmm.py (NumPy + Matplotlib + h5py).
- ZERO scikit-learn imports; PCA for 2D visualization (Plot 7) uses pure NumPy eigh decomposition.
- NO AIC, BIC, Silhouette Score, or unrelated classification metrics.
- Preserves original 105D feature space for all density, responsibility, and likelihood evaluations.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gmm import GaussianMixtures


def load_h5_split(h5_path: Path, healthy_only: bool = False) -> dict:
    """Load preprocessed 105D tabular arrays preserving exact original dataset sample order."""
    with h5py.File(h5_path, "r") as f:
        key = "tabular/X_healthy" if healthy_only else "tabular/X"
        X = f[key][:].astype(np.float64)
        feature_names = [
            n.decode("utf-8") if isinstance(n, (bytes, np.bytes_)) else str(n)
            for n in f["tabular/feature_names"][:]
        ]
        if healthy_only:
            hmask = f["metadata/healthy_mask"][:]
            y_bin = f["y_binary"][hmask].astype(np.int64)
            flight_record = f["metadata/flight_record"][hmask].astype(np.int64)
        else:
            y_bin = f["y_binary"][:].astype(np.int64)
            flight_record = f["metadata/flight_record"][:].astype(np.int64)
    return {
        "X": X,
        "feature_names": feature_names,
        "y_binary": y_bin,
        "flight_record": flight_record,
    }


def maha_trim_mask_numpy(X: np.ndarray, trim_pct: float = 98.0, reg: float = 1e-2) -> np.ndarray:
    """Pure-NumPy Mahalanobis core mask reproducing training X_fit exactly without sklearn."""
    if trim_pct >= 100.0:
        return np.ones(len(X), dtype=bool)
    mu0 = np.mean(X, axis=0)
    xc = X - mu0
    cov0 = (xc.T @ xc) / (len(X) - 1) + reg * np.eye(X.shape[1])
    L0 = np.linalg.cholesky(cov0)
    sol = np.linalg.solve(L0, xc.T)
    maha2 = np.sum(sol ** 2, axis=0)
    return maha2 <= np.percentile(maha2, trim_pct)


def logsumexp_mixture_eval(
    gmm: GaussianMixtures,
    X: np.ndarray,
    batch_size: int = 20000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Numerically stable CS229 mixture likelihood and E-step responsibilities in exact 105D space:
        log p(x^(i)) = log sum_j phi_j * N(x^(i) | mu_j, Sigma_j)
        w_j^(i)      = phi_j * N(x^(i) | mu_j, Sigma_j) / sum_l phi_l * N(x^(i) | mu_l, Sigma_l)

    Returns:
        ll_i: (m,) per-sample exact mixture log-likelihood log p(x^(i))
        W:    (m, K) posterior responsibility matrix [w_j^(i)]
        max_comp_ll_i: (m,) log of max_j [phi_j * N(x^(i)|mu_j, Sigma_j)] for mixture vs single comparison
    """
    m, n = X.shape
    k = gmm.k
    log_norm_const = -0.5 * n * np.log(2.0 * np.pi)

    chol = []
    logdet = []
    log_phi = []
    for j in range(k):
        L = np.linalg.cholesky(gmm.sigma[j])
        chol.append(L)
        logdet.append(2.0 * float(np.sum(np.log(np.diag(L)))))
        log_phi.append(float(np.log(max(gmm.phi[j], 1e-300))))

    ll_i = np.empty(m, dtype=np.float64)
    max_comp_ll_i = np.empty(m, dtype=np.float64)
    W = np.empty((m, k), dtype=np.float64)

    for start in range(0, m, batch_size):
        end = min(start + batch_size, m)
        xb = X[start:end]
        log_joint = np.empty((end - start, k), dtype=np.float64)
        for j in range(k):
            sol = np.linalg.solve(chol[j], (xb - gmm.mu[j]).T)
            maha2 = np.sum(sol ** 2, axis=0)
            log_joint[:, j] = log_norm_const - 0.5 * (logdet[j] + maha2) + log_phi[j]

        row_max = np.max(log_joint, axis=1, keepdims=True)
        exp_shifted = np.exp(log_joint - row_max)
        sum_exp = np.sum(exp_shifted, axis=1, keepdims=True)
        ll_i[start:end] = row_max[:, 0] + np.log(sum_exp[:, 0])
        max_comp_ll_i[start:end] = row_max[:, 0]
        W[start:end] = exp_shifted / sum_exp

    return ll_i, W, max_comp_ll_i


def verify_cs229_mathematics(
    gmm: GaussianMixtures,
    X_fit: np.ndarray,
    datasets: dict[str, dict],
) -> dict:
    """
    Verify all 8 mathematical & implementation invariants from Section 3:
    1) phi_j >= 0, 2) sum(phi) == 1, 3) Sigma_j symmetric, 4) Sigma_j PSD/PD,
    5) w_j^(i) in [0, 1], 6) sum_j w_j^(i) == 1, 7) M-step matches CS229 equations,
    8) likelihood uses complete mixture rather than single component, plus raw gmm.py underflow checks.
    """
    k, n = gmm.k, X_fit.shape[1]

    # 1 & 2. Mixture weights
    phi_min = float(np.min(gmm.phi))
    phi_max = float(np.max(gmm.phi))
    phi_sum = float(np.sum(gmm.phi))
    phi_sum_err = float(abs(phi_sum - 1.0))

    # 3 & 4. Covariance symmetry, eigenvalues (PSD check), condition numbers
    sym_max_err = 0.0
    min_eig_all = np.inf
    max_eig_all = -np.inf
    max_cond = 0.0
    comp_conds = []
    comp_min_eigs = []
    for j in range(k):
        S = gmm.sigma[j]
        sym_err = float(np.max(np.abs(S - S.T)))
        sym_max_err = max(sym_max_err, sym_err)
        eigs = np.linalg.eigvalsh(0.5 * (S + S.T))
        lam_min = float(eigs[0])
        lam_max = float(eigs[-1])
        cond = float(lam_max / max(lam_min, 1e-300))
        min_eig_all = min(min_eig_all, lam_min)
        max_eig_all = max(max_eig_all, lam_max)
        max_cond = max(max_cond, cond)
        comp_min_eigs.append(lam_min)
        comp_conds.append(cond)

    # 5, 6, 8. Posterior responsibilities & raw gmm.py stability check across datasets
    split_checks = {}
    for sname, sdict in datasets.items():
        X = sdict["X"]
        ll_i, W_lse, max_comp_ll_i = logsumexp_mixture_eval(gmm, X)
        row_sums = np.sum(W_lse, axis=1)

        # Raw probability-space e_step / pred from unmodified gmm.py
        p_raw = gmm.pred(X)
        with np.errstate(divide="ignore", invalid="ignore"):
            W_raw = gmm.e_step(X)
        raw_zero_count = int(np.sum(p_raw == 0.0))
        raw_nan_rows = int(np.sum(np.any(~np.isfinite(W_raw), axis=1)))
        valid_raw = ~np.any(~np.isfinite(W_raw), axis=1)
        max_raw_vs_lse_w_diff = (
            float(np.max(np.abs(W_raw[valid_raw] - W_lse[valid_raw])))
            if np.any(valid_raw)
            else None
        )

        # Verify complete mixture log-likelihood >= single-component max log(phi_j p(x|z=j))
        total_ll = float(np.sum(ll_i))
        avg_ll = float(total_ll / len(X))
        total_single_max_ll = float(np.sum(max_comp_ll_i))
        max_w_per_row = np.max(W_lse, axis=1)
        hard_assign = np.argmax(W_lse, axis=1)
        hard_counts = np.bincount(hard_assign, minlength=k)
        mean_w_vec = np.mean(W_lse, axis=0)
        w_clip = np.clip(W_lse, 1e-300, 1.0)
        entropies = -np.sum(W_lse * np.log(w_clip), axis=1)

        split_checks[sname] = {
            "m": int(len(X)),
            "total_ll": total_ll,
            "avg_ll": avg_ll,
            "ll_min": float(np.min(ll_i)),
            "ll_p01": float(np.percentile(ll_i, 1)),
            "ll_p05": float(np.percentile(ll_i, 5)),
            "ll_median": float(np.median(ll_i)),
            "ll_p95": float(np.percentile(ll_i, 95)),
            "ll_max": float(np.max(ll_i)),
            "total_single_component_max_ll": total_single_max_ll,
            "mixture_minus_single_max_total_ll": float(total_ll - total_single_max_ll),
            "w_lse_min": float(np.min(W_lse)),
            "w_lse_max": float(np.max(W_lse)),
            "w_lse_max_row_sum_err": float(np.max(np.abs(row_sums - 1.0))),
            "raw_gmm_pred_zero_count": raw_zero_count,
            "raw_gmm_e_step_nan_rows": raw_nan_rows,
            "raw_vs_lse_max_w_diff_on_finite": max_raw_vs_lse_w_diff,
            "mean_max_responsibility": float(np.mean(max_w_per_row)),
            "frac_confident_ge_0_9": float(np.mean(max_w_per_row >= 0.9)),
            "frac_ambiguous_lt_0_8": float(np.mean(max_w_per_row < 0.8)),
            "mean_responsibility_entropy_nats": float(np.mean(entropies)),
            "unused_components_by_argmax": int(np.sum(hard_counts == 0)),
            "min_component_argmax_count": int(np.min(hard_counts)),
            "max_component_argmax_count": int(np.max(hard_counts)),
            "mean_responsibility_per_component": [float(v) for v in mean_w_vec],
            "argmax_counts_per_component": [int(v) for v in hard_counts],
        }

    # 7. Verify M-step equations on X_fit directly using W from unmodified gmm.e_step(X_fit)
    _, W_fit_lse, _ = logsumexp_mixture_eval(gmm, X_fit)
    # Also run exact one-step M-step check using gmm.w if available or E-step on current params
    w_sum = np.sum(W_fit_lse, axis=0)
    phi_cs229 = w_sum / len(X_fit)
    mu_cs229 = (W_fit_lse.T @ X_fit) / w_sum[:, None]
    diff = X_fit[:, None, :] - mu_cs229[None, :, :]
    weighted_cov = np.einsum("ij,ijp,ijq->jpq", W_fit_lse, diff, diff)
    sigma_cs229_unreg = weighted_cov / w_sum[:, None, None]
    sigma_cs229_reg = sigma_cs229_unreg + gmm.reg_cov * np.eye(n)

    # One exact M-step after E-step at converged fixed point should agree tightly with stored params
    mstep_check = {
        "fixed_point_phi_max_diff": float(np.max(np.abs(gmm.phi - phi_cs229))),
        "fixed_point_mu_max_diff": float(np.max(np.abs(gmm.mu - mu_cs229))),
        "fixed_point_sigma_vs_reg_max_diff": float(np.max(np.abs(gmm.sigma - sigma_cs229_reg))),
        "reg_cov_added_to_cs229_mstep": float(gmm.reg_cov),
        "exact_code_mstep_vs_cs229_note": (
            "gmm.py implements exact CS229 E-step and M-step equations except adding "
            "+ reg_cov * I (0.1 * I) to Sigma_j in m_step for 105D invertibility, "
            "and uses sum(log(pred(X) + 1e-12)) in fit() convergence check."
        ),
    }
    if hasattr(gmm, "w") and gmm.w is not None and np.shape(gmm.w) == W_fit_lse.shape:
        w_stored = np.asarray(gmm.w, dtype=np.float64)
        w_stored_sum = np.sum(w_stored, axis=0)
        phi_stored = w_stored_sum / len(X_fit)
        mu_stored = (w_stored.T @ X_fit) / w_stored_sum[:, None]
        diff_stored = X_fit[:, None, :] - mu_stored[None, :, :]
        sigma_stored_unreg = (
            np.einsum("ij,ijp,ijq->jpq", w_stored, diff_stored, diff_stored)
            / w_stored_sum[:, None, None]
        )
        sigma_stored_reg = sigma_stored_unreg + gmm.reg_cov * np.eye(n)
        mstep_check["stored_w_phi_max_diff"] = float(np.max(np.abs(gmm.phi - phi_stored)))
        mstep_check["stored_w_mu_max_diff"] = float(np.max(np.abs(gmm.mu - mu_stored)))
        mstep_check["stored_w_sigma_vs_reg_max_diff"] = float(np.max(np.abs(gmm.sigma - sigma_stored_reg)))
        mstep_check["stored_w_sigma_vs_unreg_max_diff"] = float(np.max(np.abs(gmm.sigma - sigma_stored_unreg)))

    return {
        "k": int(k),
        "dim": int(n),
        "weights": {
            "phi_all_nonneg": bool(phi_min >= 0.0),
            "phi_min": phi_min,
            "phi_max": phi_max,
            "phi_sum": phi_sum,
            "phi_sum_abs_err": phi_sum_err,
            "n_below_0_01": int(np.sum(gmm.phi < 0.01)),
            "n_below_0_005": int(np.sum(gmm.phi < 0.005)),
            "phi_values": [float(v) for v in gmm.phi],
        },
        "covariances": {
            "all_symmetric": bool(sym_max_err < 1e-10),
            "max_symmetry_abs_err": sym_max_err,
            "all_positive_definite": bool(min_eig_all > 0.0),
            "min_eigenvalue": float(min_eig_all),
            "max_eigenvalue": float(max_eig_all),
            "max_condition_number": float(max_cond),
            "per_component_min_eig": [float(v) for v in comp_min_eigs],
            "per_component_cond": [float(v) for v in comp_conds],
        },
        "mstep_verification": mstep_check,
        "dataset_checks": split_checks,
    }


def run_single_init_exact_em(
    X_fit: np.ndarray,
    X_dev: np.ndarray,
    X_test: np.ndarray,
    k: int,
    reg_cov: float,
    max_iter: int,
    eps: float,
    seed: int,
) -> dict:
    """
    Run unmodified GaussianMixtures from CS229 EM algorithm (e_step, m_step, pred)
    under a given random initialization seed, recording Total Log-Likelihood at every iteration.
    """
    m, n = X_fit.shape
    gmm = GaussianMixtures(k=k, max_iter=max_iter, eps=eps, reg_cov=reg_cov, random_state=seed)
    rng = np.random.default_rng(seed)
    random_idx = rng.choice(m, size=k, replace=False)
    gmm.mu = X_fit[random_idx].copy()
    gmm.sigma = np.tile(np.eye(n), (k, 1, 1))
    gmm.phi = np.full(k, 1.0 / k)

    iter_records = []
    t0 = time.time()

    ll0_tr, _, _ = logsumexp_mixture_eval(gmm, X_fit)
    ll0_dv, _, _ = logsumexp_mixture_eval(gmm, X_dev)
    iter_records.append({
        "iteration": 0,
        "train_total_ll": float(np.sum(ll0_tr)),
        "train_avg_ll": float(np.mean(ll0_tr)),
        "dev_total_ll": float(np.sum(ll0_dv)),
        "dev_avg_ll": float(np.mean(ll0_dv)),
    })

    prev_obj = -np.inf
    stopped_early = False
    for it in range(1, max_iter + 1):
        gmm.w = gmm.e_step(X_fit)
        gmm.m_step(X_fit)
        if np.isnan(gmm.mu).any() or np.isnan(gmm.sigma).any() or np.isnan(gmm.phi).any():
            raise RuntimeError(f"Seed {seed} produced NaN at EM iteration {it}")

        curr_obj = float(np.sum(np.log(gmm.pred(X_fit) + 1e-12)))
        ll_tr, _, _ = logsumexp_mixture_eval(gmm, X_fit)
        ll_dv, _, _ = logsumexp_mixture_eval(gmm, X_dev)
        iter_records.append({
            "iteration": it,
            "train_total_ll": float(np.sum(ll_tr)),
            "train_avg_ll": float(np.mean(ll_tr)),
            "dev_total_ll": float(np.sum(ll_dv)),
            "dev_avg_ll": float(np.mean(ll_dv)),
        })
        if abs(curr_obj - prev_obj) < eps:
            stopped_early = True
            break
        prev_obj = curr_obj

    dt = time.time() - t0
    ll_test, _, _ = logsumexp_mixture_eval(gmm, X_test)
    final_rec = iter_records[-1]
    print(
        f"  [seed={seed:2d}] time={dt:5.1f}s | iters={len(iter_records)-1} | "
        f"Train Total LL={final_rec['train_total_ll']:,.1f} (Avg {final_rec['train_avg_ll']:+.3f}) | "
        f"Dev Avg={final_rec['dev_avg_ll']:+.3f} | Test Avg={float(np.mean(ll_test)):+.3f} | "
        f"phi_min={gmm.phi.min():.5f}",
        flush=True,
    )
    return {
        "seed": int(seed),
        "fit_time_s": float(dt),
        "n_iterations_run": int(len(iter_records) - 1),
        "stopped_by_eps": bool(stopped_early),
        "final_train_total_ll": float(final_rec["train_total_ll"]),
        "final_train_avg_ll": float(final_rec["train_avg_ll"]),
        "final_dev_total_ll": float(final_rec["dev_total_ll"]),
        "final_dev_avg_ll": float(final_rec["dev_avg_ll"]),
        "final_test_total_ll": float(np.sum(ll_test)),
        "final_test_avg_ll": float(np.mean(ll_test)),
        "phi_min": float(np.min(gmm.phi)),
        "phi_max": float(np.max(gmm.phi)),
        "history": iter_records,
    }


def pure_numpy_pca_2d(X_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pure-NumPy 2D PCA projection (for Plot 7 visualization ONLY; zero sklearn).
    Returns (mean_vec, W_105x2, explained_variance_ratio_2).
    """
    mu = np.mean(X_ref, axis=0)
    xc = X_ref - mu
    cov = (xc.T @ xc) / (len(X_ref) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    W = eigvecs[:, :2]
    evr = eigvals[:2] / np.sum(eigvals)
    return mu, W, evr


def generate_all_plots(
    fig_dir: Path,
    gmm: GaussianMixtures,
    verification: dict,
    init_runs: list[dict],
    X_fit: np.ndarray,
    train_all: dict,
    dev_data: dict,
    test_data: dict,
) -> dict[str, str]:
    """Generate all 7 required CS229 evaluation figures + Multi-Initialization plot."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    # Compute exact sample log-likelihoods and responsibilities once in 105D
    ll_fit, W_fit, _ = logsumexp_mixture_eval(gmm, X_fit)
    ll_dev, W_dev, _ = logsumexp_mixture_eval(gmm, dev_data["X"])
    ll_test, W_test, _ = logsumexp_mixture_eval(gmm, test_data["X"])

    # --- Plot 1: Log-Likelihood vs. EM Iterations (Total Log-Likelihood across multiple runs) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8), dpi=220, gridspec_kw={"wspace": 0.26})
    seed_cols = ["#1d4ed8", "#ea580c", "#15803d", "#7c3aed", "#be123c"]
    for idx, run in enumerate(init_runs):
        iters = [r["iteration"] for r in run["history"]]
        tlls = [r["train_total_ll"] for r in run["history"]]
        col = seed_cols[idx % len(seed_cols)]
        lbl = f"seed={run['seed']} (final={tlls[-1]:,.0f})"
        axes[0].plot(iters, tlls, marker="o", ms=3.5, lw=2.0, color=col, label=lbl)
        axes[1].plot(iters[1:], tlls[1:], marker="o", ms=3.8, lw=2.0, color=col, label=lbl)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.25, linestyle="--", linewidth=0.7)
        ax.set_xlabel("EM Iteration", fontsize=9.5)
        ax.set_ylabel("Total Log-Likelihood ℓ(φ, μ, Σ)", fontsize=9.5)
    axes[0].set_title("Plot 1a: Total Log-Likelihood vs. EM Iteration (Full 0..30)", fontsize=10.5, fontweight="bold")
    axes[1].set_title("Plot 1b: Zoomed Convergence View (Iterations 1..30)", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8.0, loc="lower right", framealpha=0.94)
    axes[1].legend(fontsize=8.0, loc="lower right", framealpha=0.94)
    p1 = fig_dir / "plot1_total_ll_vs_iterations.png"
    fig.savefig(p1, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths["plot1_total_ll_vs_iterations"] = str(p1)

    # --- Plot 2: Average Log-Likelihood Comparison (Train vs Validation vs Test) ---
    dc = verification["dataset_checks"]
    split_keys = [
        ("train_fit", "Train Fit Core\n(m=61,506)"),
        ("train_healthy", "Train Healthy\n(m=62,762)"),
        ("train_full", "Train Full\n(m=69,885)"),
        ("dev_full", "Validation (Dev)\n(m=19,968)"),
        ("test_full", "Test\n(m=9,984)"),
    ]
    labels2 = [lbl for _, lbl in split_keys]
    vals2 = [dc[k]["avg_ll"] for k, _ in split_keys]
    cols2 = ["#1d4ed8", "#2563eb", "#60a5fa", "#ea580c", "#15803d"]

    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=220)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.7)
    bars = ax.bar(np.arange(len(labels2)), vals2, width=0.56, color=cols2, alpha=0.92)
    for b, v in zip(bars, vals2):
        ax.text(b.get_x() + b.get_width() / 2, v + 3.8, f"{v:.2f}", ha="center", va="bottom", color="white", fontsize=8.8, fontweight="bold")
    ax.set_xticks(np.arange(len(labels2)))
    ax.set_xticklabels(labels2, fontsize=8.8)
    ax.set_ylim(min(vals2) - 12.0, 0.0)
    ax.set_title("Plot 2: Average Log-Likelihood per Sample (ℓ / m) Across Datasets", fontsize=11.0, fontweight="bold")
    ax.set_ylabel("Average Log-Likelihood (ℓ / m)", fontsize=9.8)
    p2 = fig_dir / "plot2_avg_ll_comparison.png"
    fig.savefig(p2, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths["plot2_avg_ll_comparison"] = str(p2)

    # --- Plot 3: Per-Sample Log-Likelihood Distribution (LL_i histograms) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8), dpi=220, gridspec_kw={"wspace": 0.25})
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.25, linestyle="--", linewidth=0.7)

    lo_main = float(np.percentile(np.concatenate([ll_fit, ll_dev, ll_test]), 1.0))
    hi_main = float(max(np.max(ll_fit), np.max(ll_dev), np.max(ll_test)))
    bins_main = np.linspace(lo_main, hi_main, 65)
    for arr, lbl, col in [
        (ll_fit, f"Train Fit (m={len(ll_fit):,}, Avg={np.mean(ll_fit):.1f})", "#1d4ed8"),
        (ll_dev, f"Validation Dev (m={len(ll_dev):,}, Avg={np.mean(ll_dev):.1f})", "#ea580c"),
        (ll_test, f"Test (m={len(ll_test):,}, Avg={np.mean(ll_test):.1f})", "#15803d"),
    ]:
        axes[0].hist(np.clip(arr, lo_main, hi_main), bins=bins_main, density=True, histtype="step", lw=1.9, color=col, label=lbl)
    axes[0].set_title("Plot 3a: Per-Sample LL_i = log p(x^(i)) Main Body (1st–100th pct)", fontsize=10.2, fontweight="bold")
    axes[0].set_xlabel("Sample Log-Likelihood LL_i", fontsize=9.5)
    axes[0].set_ylabel("Probability Density", fontsize=9.5)
    axes[0].legend(fontsize=8.0, loc="upper left", framealpha=0.94)

    # Tail comparison (lowest 5% of each split)
    tail_lo = -600.0
    tail_hi = float(np.percentile(ll_test, 5.0))
    bins_tail = np.linspace(tail_lo, tail_hi, 45)
    for arr, lbl, col in [
        (ll_fit, f"Train Fit < {tail_hi:.0f}", "#1d4ed8"),
        (ll_dev, f"Validation Dev < {tail_hi:.0f}", "#ea580c"),
        (ll_test, f"Test < {tail_hi:.0f}", "#15803d"),
    ]:
        sub = arr[arr <= tail_hi]
        axes[1].hist(np.clip(sub, tail_lo, tail_hi), bins=bins_tail, density=False, histtype="step", lw=1.9, color=col, label=f"{lbl} (n={len(sub):,})")
    axes[1].set_title("Plot 3b: Extreme Low-Likelihood Left Tail (Clipped at -600)", fontsize=10.2, fontweight="bold")
    axes[1].set_xlabel("Sample Log-Likelihood LL_i", fontsize=9.5)
    axes[1].set_ylabel("Sample Count", fontsize=9.5)
    axes[1].legend(fontsize=8.0, loc="upper left", framealpha=0.94)

    p3 = fig_dir / "plot3_sample_ll_distribution.png"
    fig.savefig(p3, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths["plot3_sample_ll_distribution"] = str(p3)

    # --- Plot 4: Log-Likelihood vs. Sample Index (preserving exact original order) ---
    ll_train_full, _, _ = logsumexp_mixture_eval(gmm, train_all["X"])
    fig, axes = plt.subplots(3, 1, figsize=(13.2, 8.8), dpi=220, gridspec_kw={"hspace": 0.42})
    split_series = [
        (axes[0], ll_train_full, "Train Full Split (Original HDF5 Order, m=69,885)", "#1d4ed8"),
        (axes[1], ll_dev, "Validation Dev Split (Original HDF5 Order, m=19,968)", "#ea580c"),
        (axes[2], ll_test, "Test Split (Original HDF5 Order, m=9,984)", "#15803d"),
    ]
    for ax, arr, title, col in split_series:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.22, linestyle="--", linewidth=0.65)
        idx_arr = np.arange(len(arr))
        p01_cut = float(np.percentile(arr, 1.0))
        low_m = arr <= p01_cut
        ax.scatter(idx_arr[~low_m], arr[~low_m], s=3.5, c=col, alpha=0.28, edgecolors="none", label="Sample LL_i (> 1st pct)")
        ax.scatter(idx_arr[low_m], arr[low_m], s=11.0, c="#dc2626", alpha=0.80, edgecolors="none", label=f"Lowest 1% Tail (<= {p01_cut:.1f}, n={low_m.sum()})")
        ax.axhline(float(np.mean(arr)), color="#0f172a", ls="--", lw=1.1, label=f"Mean LL={np.mean(arr):.1f}")
        ax.set_ylim(max(float(np.percentile(arr, 0.05)) * 1.05, -2500.0), float(np.max(arr)) + 40.0)
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        ax.set_ylabel("LL_i = log p(x^(i))", fontsize=9.0)
        ax.legend(fontsize=7.6, loc="lower right", ncol=3, framealpha=0.92)
    axes[2].set_xlabel("Original Sample Index i", fontsize=9.5)
    p4 = fig_dir / "plot4_ll_vs_sample_index.png"
    fig.savefig(p4, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths["plot4_ll_vs_sample_index"] = str(p4)

    # --- Plot 5: Posterior Responsibilities Heatmap W = [w_j^(i)] ---
    # Curate representative rows per component + ambiguous overlapping rows + 10 lowest-LL rows
    hard_comp = np.argmax(W_test, axis=1)
    max_w_test = np.max(W_test, axis=1)
    rep_rows = []
    for comp in range(gmm.k):
        matches = np.where(hard_comp == comp)[0]
        if len(matches) > 0:
            top_m = matches[np.argsort(W_test[matches, comp])[::-1][:2]]
            rep_rows.extend(top_m.tolist())
    rep_set = set(rep_rows)
    ambig_pool = [int(i) for i in np.argsort(max_w_test) if (0.15 < max_w_test[i] < 0.75) and int(i) not in rep_set]
    ambig_rows = ambig_pool[:20]
    used_set = rep_set.union(ambig_rows)
    lowest_ll_idx = [int(i) for i in np.argsort(ll_test) if int(i) not in used_set][:10]
    sample_rows = rep_rows + ambig_rows + lowest_ll_idx
    W_sub = W_test[sample_rows]

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=220, gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.38})
    im = axes[0].imshow(W_sub, aspect="auto", cmap="Blues", vmin=0.0, vmax=1.0, interpolation="nearest")
    cbar = fig.colorbar(im, ax=axes[0], fraction=0.042, pad=0.03)
    cbar.set_label("Posterior Responsibility w_j^(i)", fontsize=9.0)
    b1 = len(rep_rows) - 0.5
    b2 = len(rep_rows) + len(ambig_rows) - 0.5
    axes[0].axhline(b1, color="#f59e0b", ls="--", lw=1.2)
    axes[0].axhline(b2, color="#dc2626", ls="--", lw=1.2)
    axes[0].text(gmm.k - 0.8, len(rep_rows) * 0.5, "Top Rep\nby Comp", ha="right", va="center", fontsize=7.5, color="#1e3a8a", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#93c5fd", alpha=0.85))
    axes[0].text(gmm.k - 0.8, len(rep_rows) + len(ambig_rows) * 0.5, "Overlapping\n(0.15<max w<0.75)", ha="right", va="center", fontsize=7.5, color="#92400e", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#fcd34d", alpha=0.88))
    axes[0].text(gmm.k - 0.8, len(rep_rows) + len(ambig_rows) + len(lowest_ll_idx) * 0.5, "Lowest 10\nLL_i Tail", ha="right", va="center", fontsize=7.5, color="#991b1b", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#fca5a5", alpha=0.88))
    axes[0].set_title(f"Plot 5a: E-step Responsibility Matrix W ({len(sample_rows)} Test Obs × {gmm.k} Comps)", fontsize=9.8, fontweight="bold")
    axes[0].set_xlabel("Gaussian Component j (C1..C32)", fontsize=9.2)
    axes[0].set_ylabel("Curated Test Observations (Rep | Overlapping | Low-LL)", fontsize=8.6)
    axes[0].set_xticks(np.arange(0, gmm.k, 4))
    axes[0].set_xticklabels([f"C{j+1}" for j in range(0, gmm.k, 4)], fontsize=8.0)

    # Panel 5b: Mean posterior responsibility (1/m sum_i w_j^(i)) across ALL 9,984 Test flights + hard-argmax counts
    mean_w_test = np.mean(W_test, axis=0)
    hard_counts = np.bincount(hard_comp, minlength=gmm.k)
    ax5b = axes[1]
    ax5b.spines["top"].set_visible(False)
    ax5b.spines["right"].set_visible(False)
    ax5b.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.7)
    ax5b.bar(np.arange(gmm.k), mean_w_test, width=0.72, color="#1d4ed8", alpha=0.88, label="Mean Test w_j")
    ax5b.set_title(f"Plot 5b: Mean Posterior Weight (min={(mean_w_test.min()):.4f}, unused={(hard_counts==0).sum()})", fontsize=9.8, fontweight="bold")
    ax5b.set_xlabel("Gaussian Component j (1..32)", fontsize=9.2)
    ax5b.set_ylabel("Mean Responsibility (1/m) Σ w_j^(i)", fontsize=9.2)
    ax5b.set_xticks(np.arange(0, gmm.k, 4))
    ax5b.set_xticklabels([f"C{j+1}" for j in range(0, gmm.k, 4)], fontsize=8.0)
    p5 = fig_dir / "plot5_responsibilities_heatmap.png"
    fig.savefig(p5, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths["plot5_responsibilities_heatmap"] = str(p5)

    # --- Plot 6: Mixture Weight Distribution (phi_1..phi_K) ---
    fig, ax = plt.subplots(figsize=(10.2, 4.6), dpi=220)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.7)
    comp_x = np.arange(gmm.k)
    bars = ax.bar(comp_x, gmm.phi, width=0.68, color="#2563eb", alpha=0.90)
    ax.axhline(1.0 / gmm.k, color="#dc2626", ls="--", lw=1.3, label=f"Uniform 1/K = {1.0/gmm.k:.4f}")
    for j in np.argsort(gmm.phi)[::-1][:4]:
        ax.text(j, gmm.phi[j] + 0.008, f"C{j+1}\n{gmm.phi[j]:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f172a")
    ax.set_xticks(np.arange(0, gmm.k, 2))
    ax.set_xticklabels([f"C{j+1}" for j in range(0, gmm.k, 2)], fontsize=8.0)
    ax.set_ylim(0, float(np.max(gmm.phi)) * 1.24)
    ax.set_title(f"Plot 6: Mixture Weights φ_1..φ_{gmm.k} (Sum = {np.sum(gmm.phi):.6f}, min={np.min(gmm.phi):.5f})", fontsize=10.8, fontweight="bold")
    ax.set_xlabel("Gaussian Component j", fontsize=9.5)
    ax.set_ylabel("Mixture Weight φ_j", fontsize=9.5)
    ax.legend(fontsize=8.5, loc="upper right", framealpha=0.94)
    p6 = fig_dir / "plot6_mixture_weights.png"
    fig.savefig(p6, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths["plot6_mixture_weights"] = str(p6)

    # --- Plot 7: Gaussian Components Visualization (Pure-NumPy 2D PCA projection ONLY) ---
    pca_mu, W_pca, evr = pure_numpy_pca_2d(X_fit)
    Z_test = (test_data["X"] - pca_mu) @ W_pca
    mu_2d = (gmm.mu - pca_mu) @ W_pca
    sigma_2d = np.empty((gmm.k, 2, 2), dtype=np.float64)
    for j in range(gmm.k):
        sigma_2d[j] = W_pca.T @ gmm.sigma[j] @ W_pca
        sigma_2d[j] = 0.5 * (sigma_2d[j] + sigma_2d[j].T)

    # Color observations by max posterior component or low-LL tail (pure density)
    argmax_z = np.argmax(W_test, axis=1)
    ll_p05 = float(np.percentile(ll_test, 5.0))
    tail_m = ll_test <= ll_p05

    fig, ax = plt.subplots(figsize=(9.2, 7.6), dpi=220)
    ax.grid(alpha=0.22, linestyle="--", linewidth=0.65)
    cmap_pts = plt.get_cmap("tab20")
    pt_cols = [cmap_pts(c % 20) for c in argmax_z[~tail_m]]
    ax.scatter(Z_test[~tail_m, 0], Z_test[~tail_m, 1], s=8, c=pt_cols, alpha=0.30, edgecolors="none", zorder=1, label="Test Obs (colored by argmax w_j)")
    ax.scatter(Z_test[tail_m, 0], Z_test[tail_m, 1], s=14, c="#dc2626", alpha=0.72, edgecolors="white", linewidths=0.3, zorder=2, label=f"Lowest 5% Test LL_i (<= {ll_p05:.1f})")

    # Draw 1-sigma projected covariance ellipses + component means
    for j in range(gmm.k):
        col = "#0f172a" if j == np.argmax(gmm.phi) else cmap_pts(j % 20)
        vals_e, vecs_e = np.linalg.eigh(sigma_2d[j])
        order_e = vals_e.argsort()[::-1]
        vals_e, vecs_e = vals_e[order_e], vecs_e[:, order_e]
        angle = np.degrees(np.arctan2(vecs_e[1, 0], vecs_e[0, 0]))
        w_e, h_e = 2.0 * np.sqrt(np.maximum(vals_e, 1e-9))  # 1-sigma ellipse (2*sqrt(eig))
        ell = Ellipse(xy=mu_2d[j], width=w_e, height=h_e, angle=angle, edgecolor=col, facecolor="none", lw=1.35, alpha=0.85, zorder=3)
        ax.add_patch(ell)
    ax.scatter(mu_2d[:, 0], mu_2d[:, 1], s=58, marker="X", c="#facc15", edgecolors="#0f172a", linewidths=0.8, zorder=4, label=f"Projected Means μ_j (K={gmm.k})")

    x_lo, x_hi = np.percentile(Z_test[:, 0], [0.2, 99.8])
    y_lo, y_hi = np.percentile(Z_test[:, 1], [0.2, 99.8])
    ax.set_xlim(x_lo - 1.0, x_hi + 1.0)
    ax.set_ylim(y_lo - 1.0, y_hi + 1.0)
    ax.set_title(
        f"Plot 7: 2D PCA Visualization of 105D Gaussian Components (K={gmm.k}, 1σ Ellipses)\n"
        f"[Note: PCA used ONLY for 2D projection; all LL & w_j computed in original 105D space]",
        fontsize=10.2,
        fontweight="bold",
    )
    ax.set_xlabel(f"PCA Axis 1 ({evr[0]*100:.1f}% var — Pure NumPy eigh)", fontsize=9.5)
    ax.set_ylabel(f"PCA Axis 2 ({evr[1]*100:.1f}% var — Pure NumPy eigh)", fontsize=9.5)
    ax.legend(fontsize=8.2, loc="upper right", framealpha=0.94)
    p7 = fig_dir / "plot7_gaussian_components_pca.png"
    fig.savefig(p7, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths["plot7_gaussian_components_pca"] = str(p7)

    # --- Plot 8: Multiple Initialization Final Log-Likelihood Comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=220, gridspec_kw={"wspace": 0.28})
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.7)

    seeds_lbl = [f"seed={r['seed']}" for r in init_runs]
    best_tr_idx = int(np.argmax([r["final_train_total_ll"] for r in init_runs]))
    tr_tots = [r["final_train_total_ll"] for r in init_runs]
    tr_avgs = [r["final_train_avg_ll"] for r in init_runs]
    dv_avgs = [r["final_dev_avg_ll"] for r in init_runs]
    te_avgs = [r["final_test_avg_ll"] for r in init_runs]

    xp = np.arange(len(init_runs))
    cols8 = ["#15803d" if i == best_tr_idx else "#3b82f6" for i in range(len(init_runs))]
    base_ll = min(tr_tots) - 12000.0
    heights8 = [v - base_ll for v in tr_tots]
    b8 = axes[0].bar(xp, heights8, bottom=base_ll, width=0.52, color=cols8, alpha=0.90)
    for i_b, (b, v) in enumerate(zip(b8, tr_tots)):
        tag = f"{v:,.0f}\n(BEST)" if i_b == best_tr_idx else f"{v:,.0f}"
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1800.0, tag, ha="center", va="bottom", color="#0f172a", fontsize=7.8, fontweight="bold")
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels(seeds_lbl, fontsize=9.0)
    axes[0].set_ylim(base_ll, max(tr_tots) + 12000.0)
    axes[0].set_title("Final Train Total LL Across Initializations (Higher = Better)", fontsize=10.2, fontweight="bold")
    axes[0].set_ylabel("Total Log-Likelihood ℓ (zoomed above -3.25M)", fontsize=9.0)

    w_b = 0.25
    avg_floor = min(te_avgs + dv_avgs) - 2.5
    b_t = axes[1].bar(xp - w_b, [v - avg_floor for v in tr_avgs], bottom=avg_floor, width=w_b, color="#1d4ed8", label="Train Avg LL")
    b_d = axes[1].bar(xp, [v - avg_floor for v in dv_avgs], bottom=avg_floor, width=w_b, color="#ea580c", label="Dev Avg LL")
    b_e = axes[1].bar(xp + w_b, [v - avg_floor for v in te_avgs], bottom=avg_floor, width=w_b, color="#15803d", label="Test Avg LL")
    for grp, vals_g in [(b_t, tr_avgs), (b_d, dv_avgs), (b_e, te_avgs)]:
        for bar, val in zip(grp, vals_g):
            axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.22, f"{val:.2f}", ha="center", va="bottom", fontsize=6.7, rotation=0, color="#0f172a")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(seeds_lbl, fontsize=9.0)
    axes[1].set_ylim(avg_floor, max(tr_avgs) + 2.8)
    axes[1].set_title("Average LL Comparison Across Initializations (Higher = Better)", fontsize=10.2, fontweight="bold")
    axes[1].set_ylabel("Average Log-Likelihood ℓ/m (zoomed)", fontsize=9.0)
    axes[1].legend(fontsize=8.0, loc="upper left", ncol=3, framealpha=0.94)

    p8 = fig_dir / "plot8_multi_init_comparison.png"
    fig.savefig(p8, dpi=220, bbox_inches="tight")
    plt.close(fig)
    paths["plot8_multi_init_comparison"] = str(p8)

    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="CS229 mathematical evaluation of unmodified gmm.py")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 7, 99], help="Initialization seeds to run.")
    parser.add_argument("--replot-only", action="store_true", help="Reuse cached multi-init results from JSON and only re-run verification + plots.")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "Data" / "processed"
    out_dir = base_dir / "Output"
    eval_dir = out_dir / "cs229_evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    json_path = eval_dir / "cs229_evaluation_metrics.json"

    # 1. Load existing trained GMM model bundle
    with open(out_dir / "gmm_model.pkl", "rb") as f:
        bundle = pickle.load(f)
    gmm: GaussianMixtures = bundle["gmm"]
    cfg = bundle["config"]
    print(f"Loaded existing GaussianMixtures(k={gmm.k}, dim={bundle['dim']}, reg_cov={gmm.reg_cov}, seed={cfg['seed']})")

    # 2. Load Train, Validation (Dev), and Test datasets in original order
    tr_healthy = load_h5_split(data_dir / "train.h5", healthy_only=True)
    tr_all = load_h5_split(data_dir / "train.h5", healthy_only=False)
    dev_data = load_h5_split(data_dir / "dev.h5", healthy_only=False)
    test_data = load_h5_split(data_dir / "test.h5", healthy_only=False)

    fit_mask = maha_trim_mask_numpy(tr_healthy["X"], trim_pct=cfg["maha_trim_pct"])
    X_fit = tr_healthy["X"][fit_mask]

    datasets = {
        "train_fit": {"X": X_fit},
        "train_healthy": {"X": tr_healthy["X"]},
        "train_full": {"X": tr_all["X"]},
        "dev_full": {"X": dev_data["X"]},
        "dev_nominal": {"X": dev_data["X"][dev_data["y_binary"] == 0]},
        "test_full": {"X": test_data["X"]},
        "test_nominal": {"X": test_data["X"][test_data["y_binary"] == 0]},
    }

    # 3. Verify all CS229 mathematical properties & numerical stability on existing model
    print("\nRunning Section 3 CS229 Mathematical & Implementation Verification...")
    verification = verify_cs229_mathematics(gmm, X_fit, datasets)
    print(f"  phi min={verification['weights']['phi_min']:.6f}, sum={verification['weights']['phi_sum']:.12f}")
    print(f"  Sigma min_eig={verification['covariances']['min_eigenvalue']:.6f}, max_cond={verification['covariances']['max_condition_number']:.2f}, sym_err={verification['covariances']['max_symmetry_abs_err']:.2e}")
    for sname, svals in verification["dataset_checks"].items():
        print(
            f"  [{sname:13s}] m={svals['m']:6,d} | Total LL={svals['total_ll']:+14,.2f} | "
            f"Avg LL={svals['avg_ll']:+7.3f} | raw pred==0: {svals['raw_gmm_pred_zero_count']:3d} | raw e_step NaN: {svals['raw_gmm_e_step_nan_rows']:3d}"
        )

    # 4. Multiple Initialization Analysis (Section 4) using unmodified gmm.py EM updates
    if args.replot_only:
        if not json_path.exists():
            raise FileNotFoundError(f"--replot-only requested but {json_path} does not exist.")
        with open(json_path, "r") as f:
            cached = json.load(f)
        init_runs = cached["multiple_initializations"]
        print(f"\nLoaded {len(init_runs)} cached initialization runs from {json_path}")
    else:
        print(f"\nRunning Section 4 Multiple Initialization Analysis over seeds={args.seeds} (k={gmm.k}, reg_cov={gmm.reg_cov})...")
        init_runs = []
        for seed in args.seeds:
            run_res = run_single_init_exact_em(
                X_fit=X_fit,
                X_dev=dev_data["X"],
                X_test=test_data["X"],
                k=gmm.k,
                reg_cov=gmm.reg_cov,
                max_iter=cfg["max_iter"],
                eps=cfg["eps"],
                seed=seed,
            )
            init_runs.append(run_res)

    best_run = max(init_runs, key=lambda r: r["final_train_total_ll"])
    print(f"Best training Total LL initialization: seed={best_run['seed']} (Total LL={best_run['final_train_total_ll']:,.2f}, Test Avg LL={best_run['final_test_avg_ll']:+.3f})")

    # 5. Generate all required visualizations
    print("\nGenerating all CS229 evaluation visualizations...")
    plot_paths = generate_all_plots(
        fig_dir=eval_dir,
        gmm=gmm,
        verification=verification,
        init_runs=init_runs,
        X_fit=X_fit,
        train_all=tr_all,
        dev_data=dev_data,
        test_data=test_data,
    )
    for k_p, v_p in plot_paths.items():
        print(f"  Saved {k_p}: {v_p}")

    # 6. Export structured results JSON
    summary_payload = {
        "framework": "Andrew Ng CS229 — Mixtures of Gaussians and the EM algorithm",
        "model_config": {
            "k": int(gmm.k),
            "dim": int(bundle["dim"]),
            "reg_cov": float(gmm.reg_cov),
            "max_iter": int(cfg["max_iter"]),
            "eps": float(cfg["eps"]),
            "maha_trim_pct": float(cfg["maha_trim_pct"]),
            "primary_seed": int(cfg["seed"]),
        },
        "verification": verification,
        "multiple_initializations": init_runs,
        "best_init_seed_by_train_total_ll": int(best_run["seed"]),
        "plot_paths": plot_paths,
    }
    with open(json_path, "w") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"Saved CS229 evaluation JSON: {json_path}")


if __name__ == "__main__":
    main()
