#!/usr/bin/env python3
"""
Project the trained 105D GaussianMixtures model and 9,984 held-out Test flights
into 2D PCA space, coloring Normal (p(x) > tau) vs. Anomaly (p(x) <= tau)
with exact analytically projected 2D marginal density contours and centroids.
"""

from __future__ import annotations

import argparse
import colorsys
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import multivariate_normal
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_gmm_anomaly import compute_gmm_logpdf, load_tabular_split


def project_gmm_to_pca(gmm, pca: PCA) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytically project 105D GMM components (mu, Sigma, phi) into 2D PCA coordinates."""
    W = pca.components_.T  # (105, 2)
    mu_mean = pca.mean_
    mu_2d = (gmm.mu - mu_mean[None, :]) @ W  # (k, 2)
    sigma_2d = np.empty((gmm.k, 2, 2), dtype=np.float64)
    for j in range(gmm.k):
        sigma_2d[j] = W.T @ gmm.sigma[j] @ W
        sigma_2d[j] = 0.5 * (sigma_2d[j] + sigma_2d[j].T) + 1e-6 * np.eye(2)
    return mu_2d, sigma_2d, gmm.phi


def evaluate_2d_gmm_grid(
    mu_2d: np.ndarray,
    sigma_2d: np.ndarray,
    phi: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
) -> np.ndarray:
    """Evaluate exact 2D projected GMM log10 density across meshgrid coordinates."""
    grid_pts = np.column_stack([xx.ravel(), yy.ravel()])
    pdf_2d = np.zeros(len(grid_pts), dtype=np.float64)
    for j in range(len(phi)):
        pdf_2d += phi[j] * multivariate_normal.pdf(grid_pts, mean=mu_2d[j], cov=sigma_2d[j])
    return np.log10(np.clip(pdf_2d, 1e-300, None)).reshape(xx.shape)


def project_gmm_to_feature_pair(gmm, feat_i: int, feat_j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract the exact 2D marginal GMM (mu, Sigma, phi) along coordinate pair (feat_i, feat_j)."""
    idx = [feat_i, feat_j]
    mu_2d = gmm.mu[:, idx].copy()
    sigma_2d = np.empty((gmm.k, 2, 2), dtype=np.float64)
    for c in range(gmm.k):
        sub = gmm.sigma[c][np.ix_(idx, idx)]
        sigma_2d[c] = 0.5 * (sub + sub.T) + 1e-6 * np.eye(2)
    return mu_2d, sigma_2d, gmm.phi


def _compute_plot_grid(
    Z_2d: np.ndarray,
    bounds_quantiles: tuple[float, float] = (0.2, 99.8),
    n_grid: int = 240,
) -> tuple[tuple[float, float], tuple[float, float], np.ndarray, np.ndarray]:
    """Compute robust plot bounds and 2D meshgrid for 2D contour evaluation."""
    x_lo, x_hi = np.percentile(Z_2d[:, 0], bounds_quantiles)
    y_lo, y_hi = np.percentile(Z_2d[:, 1], bounds_quantiles)
    if x_hi <= x_lo:
        x_lo, x_hi = float(np.min(Z_2d[:, 0])), float(np.max(Z_2d[:, 0]))
    if y_hi <= y_lo:
        y_lo, y_hi = float(np.min(Z_2d[:, 1])), float(np.max(Z_2d[:, 1]))

    pad_x = max(0.08 * (x_hi - x_lo), 0.25)
    pad_y = max(0.08 * (y_hi - y_lo), 0.25)
    xlim = (float(x_lo - pad_x), float(x_hi + pad_x))
    ylim = (float(y_lo - pad_y), float(y_hi + pad_y))
    gx = np.linspace(xlim[0], xlim[1], n_grid)
    gy = np.linspace(ylim[0], ylim[1], n_grid)
    xx, yy = np.meshgrid(gx, gy)
    return xlim, ylim, xx, yy


def build_distinct_palette(k: int) -> list[str]:
    """Build k high-contrast non-washed colors starting with black, blue, emerald, purple."""
    base = [
        "#111111", "#0044cc", "#059669", "#7c3aed",
        "#d97706", "#0891b2", "#be123c", "#4d7c0f",
    ]
    if k <= len(base):
        return base[:k]
    colors = list(base)
    vals = [0.58, 0.80, 0.70]
    sats = [0.92, 0.78]
    for idx in range(len(base), k):
        hue = ((idx - len(base)) * 0.618033988749895 + 0.08) % 1.0
        val = vals[(idx - len(base)) % len(vals)]
        sat = sats[((idx - len(base)) // len(vals)) % len(sats)]
        r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
        colors.append(f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}")
    return colors


def render_bare_gmm_contour_plot(
    Z_2d: np.ndarray,
    anom_mask: np.ndarray,
    mu_2d: np.ndarray,
    sigma_2d: np.ndarray,
    phi: np.ndarray,
    output_path: Path,
    bounds_quantiles: tuple[float, float] = (0.2, 99.8),
) -> Path:
    """
    Render clean square 2D GMM marginal contour scatter into FIGS/ or myfig1.png:
    soft greyscale density wash + black iso-contours, blue = Normal, red = Anomaly,
    no legend, no centroids, and no text labels.
    """
    xlim, ylim, xx, yy = _compute_plot_grid(Z_2d, bounds_quantiles)
    log10_z = evaluate_2d_gmm_grid(mu_2d, sigma_2d, phi, xx, yy)

    max_z = float(np.max(log10_z))
    p_low = float(np.percentile(log10_z, 5.0))
    span_lo = max(p_low, max_z - 6.5)
    if span_lo >= max_z - 0.5:
        span_lo = max_z - 4.0

    fill_levels = np.linspace(span_lo - 0.5, max_z + 0.05, 22)
    contour_levels = np.linspace(span_lo, max_z - 0.15, 9)

    fig, ax = plt.subplots(figsize=(8.6, 7.6), dpi=200)
    ax.contourf(xx, yy, log10_z, levels=fill_levels, cmap="Greys", alpha=0.14, extend="min", zorder=1)
    ax.contour(xx, yy, log10_z, levels=contour_levels, colors="#111111", linewidths=1.0, alpha=0.82, zorder=2)

    norm_mask = ~anom_mask
    ax.scatter(
        Z_2d[norm_mask, 0],
        Z_2d[norm_mask, 1],
        s=9,
        c="#1f77b4",
        alpha=0.38,
        edgecolors="none",
        zorder=3,
    )
    ax.scatter(
        Z_2d[anom_mask, 0],
        Z_2d[anom_mask, 1],
        s=14,
        c="#d62728",
        alpha=0.80,
        edgecolors="white",
        linewidths=0.32,
        zorder=4,
    )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(alpha=0.22, linestyle="--", linewidth=0.65)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def render_separate_components_contour_plot(
    Z_2d: np.ndarray,
    anom_mask: np.ndarray,
    mu_2d: np.ndarray,
    sigma_2d: np.ndarray,
    phi: np.ndarray,
    output_path: Path,
    bounds_quantiles: tuple[float, float] = (0.2, 99.8),
) -> Path:
    """
    Render each GMM component's own colored 1-sigma & 2-sigma contour ellipses plus
    matching colored centroid (largest weight = black, 2nd = blue, etc.) over Normal/Anomaly points.
    """
    xlim, ylim, xx, yy = _compute_plot_grid(Z_2d, bounds_quantiles)
    grid = np.column_stack([xx.ravel(), yy.ravel()])

    k = len(phi)
    palette = build_distinct_palette(k)
    # Assign colors by descending weight (rank 0=black, rank 1=blue, ...); draw smallest first
    rank_order = np.argsort(phi)[::-1]
    color_of = {int(comp_idx): palette[rank] for rank, comp_idx in enumerate(rank_order)}

    fig, ax = plt.subplots(figsize=(8.6, 7.6), dpi=200)
    norm_mask = ~anom_mask
    ax.scatter(Z_2d[norm_mask, 0], Z_2d[norm_mask, 1], s=7, c="#6495ed", alpha=0.24, edgecolors="none", zorder=1)
    ax.scatter(Z_2d[anom_mask, 0], Z_2d[anom_mask, 1], s=11, c="#ef4444", alpha=0.58, edgecolors="none", zorder=2)

    for comp_idx in rank_order[::-1]:
        comp_idx = int(comp_idx)
        col = color_of[comp_idx]
        diff = grid - mu_2d[comp_idx]
        inv_cov = np.linalg.inv(sigma_2d[comp_idx])
        maha2 = np.sum((diff @ inv_cov) * diff, axis=1).reshape(xx.shape)
        ax.contour(xx, yy, maha2, levels=[4.0], colors=[col], linewidths=0.75, linestyles="--", alpha=0.35, zorder=3)
        ax.contour(xx, yy, maha2, levels=[1.0], colors=[col], linewidths=1.55, linestyles="-", alpha=0.90, zorder=4)
        ax.scatter(
            mu_2d[comp_idx, 0],
            mu_2d[comp_idx, 1],
            s=80,
            marker="X",
            c=[col],
            edgecolors="white",
            linewidths=0.95,
            zorder=5,
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(alpha=0.20, linestyle="--", linewidth=0.6)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def render_pca_gmm_plot(
    threshold: float | None = None,
    alpha: float | None = None,
    out_path: Path | None = None,
) -> Path:
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "Data" / "processed"
    out_dir = base_dir / "Output"
    if out_path is None:
        out_path = out_dir / "pca_gmm_test_contours.png"

    with open(out_dir / "gmm_model.pkl", "rb") as f:
        bundle = pickle.load(f)
    gmm = bundle["gmm"]

    tr_healthy = load_tabular_split(data_dir / "train.h5", healthy_only=True)
    te_data = load_tabular_split(data_dir / "test.h5", healthy_only=False)

    # Fit 2D PCA strictly on 105D healthy training flights
    pca = PCA(n_components=2, random_state=bundle["config"]["seed"])
    pca.fit(tr_healthy["X"])
    Z_test = pca.transform(te_data["X"])
    evr = pca.explained_variance_ratio_ * 100.0

    # Score test flights strictly via unmodified gmm.pred(x) in 105D
    p_x = gmm.pred(te_data["X"])
    if threshold is not None:
        tau = float(threshold)
        rule_label = f"p(x) <= {tau:.2e}"
    elif alpha is not None:
        p_ref = bundle["p_train_ref_sorted"]
        tau = float(np.percentile(p_ref, 100.0 * alpha))
        rule_label = f"p(x) <= {tau:.2e} ({alpha*100:.0f}% healthy tail)"
    else:
        tau = float(bundle["tau_primary"])
        tname = bundle["primary_threshold_name"]
        rule_label = f"{tname} = {tau:.2e}"

    anom_mask = p_x <= tau
    norm_mask = ~anom_mask

    mu_2d, sigma_2d, phi = project_gmm_to_pca(gmm, pca)

    # Set clean field of view covering 99.6% of Test points
    x_lo, x_hi = np.percentile(Z_test[:, 0], [0.2, 99.8])
    y_lo, y_hi = np.percentile(Z_test[:, 1], [0.2, 99.8])
    pad_x = 0.08 * (x_hi - x_lo)
    pad_y = 0.08 * (y_hi - y_lo)
    xlim = (x_lo - pad_x, x_hi + pad_x)
    ylim = (y_lo - pad_y, y_hi + pad_y)

    gx = np.linspace(xlim[0], xlim[1], 240)
    gy = np.linspace(ylim[0], ylim[1], 240)
    xx, yy = np.meshgrid(gx, gy)
    log10_z = evaluate_2d_gmm_grid(mu_2d, sigma_2d, phi, xx, yy)

    fig, ax = plt.subplots(figsize=(9.6, 7.6), dpi=220)

    # Filled soft-blue density backdrop + crisp iso-density contours of projected 2D GMM
    max_z = float(np.max(log10_z))
    fill_levels = np.linspace(max_z - 6.5, max_z, 22)
    cf = ax.contourf(xx, yy, log10_z, levels=fill_levels, cmap="Blues", alpha=0.34, extend="min", zorder=1)
    cbar = fig.colorbar(cf, ax=ax, shrink=0.80, pad=0.02)
    cbar.set_label("Projected 2D Marginal log10 p(z)", fontsize=9.2)
    cbar.ax.tick_params(labelsize=8.0)

    contour_levels = np.linspace(max_z - 5.5, max_z - 0.15, 9)
    cs = ax.contour(xx, yy, log10_z, levels=contour_levels, colors="#1e293b", linewidths=0.95, linestyles="--", alpha=0.65, zorder=2)
    ax.clabel(cs, levels=contour_levels[::2], fmt="%.1f", fontsize=7.5, inline=True)

    # Scatter Normal flights underneath, flagged Anomaly flights crisply on top
    ax.scatter(
        Z_test[norm_mask, 0],
        Z_test[norm_mask, 1],
        s=9,
        c="#1d4ed8",
        alpha=0.34,
        edgecolors="none",
        label=f"Normal: p(x) > tau ({norm_mask.sum():,} flights, {norm_mask.mean()*100:.1f}%)",
        zorder=3,
    )
    ax.scatter(
        Z_test[anom_mask, 0],
        Z_test[anom_mask, 1],
        s=17,
        c="#dc2626",
        alpha=0.82,
        edgecolors="white",
        linewidths=0.38,
        label=f"Anomaly: p(x) <= tau ({anom_mask.sum():,} flights, {anom_mask.mean()*100:.1f}%)",
        zorder=4,
    )
    ax.scatter(
        mu_2d[:, 0],
        mu_2d[:, 1],
        s=62 if gmm.k > 12 else 95,
        marker="X",
        c="#facc15",
        edgecolors="#0f172a",
        linewidths=0.80 if gmm.k > 12 else 0.95,
        label=f"Projected GMM Centroids (k*={gmm.k})",
        zorder=5,
    )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_title(
        f"105D GaussianMixtures (k*={gmm.k}) — 2D PCA Test Projection & Contours\n"
        f"Threshold: {rule_label} | {anom_mask.sum():,}/{len(p_x):,} Test Flights Flagged ({anom_mask.mean()*100:.2f}%)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel(f"Principal Component 1 ({evr[0]:.1f}% variance, 105D Train Healthy)", fontsize=9.8)
    ax.set_ylabel(f"Principal Component 2 ({evr[1]:.1f}% variance, 105D Train Healthy)", fontsize=9.8)
    ax.grid(alpha=0.22, linestyle="--", linewidth=0.65)
    ax.legend(loc="upper right", fontsize=8.3, framealpha=0.95, edgecolor="#cbd5e1")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 105D PCA GMM contour plot ({anom_mask.sum()}/{len(p_x)} flagged): {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize 105D GMM Test flights in 2D PCA.")
    parser.add_argument("--threshold", type=float, default=None, help="Explicit gmm.pred(x) cutoff.")
    parser.add_argument("--alpha", type=float, default=None, help="Healthy quantile cutoff (e.g. 0.05 or 0.02).")
    args = parser.parse_args()
    render_pca_gmm_plot(threshold=args.threshold, alpha=args.alpha)
