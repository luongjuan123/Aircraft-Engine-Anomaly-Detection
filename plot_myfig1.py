#!/usr/bin/env python3
"""
Replot 2D PCA GMM contour with Normal and Anomaly points only.
No labels, no centroids, no legend.
Outputs myfig1.png.
"""

import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.decomposition import PCA

# Add DASHlink package directory to path
base_dir = Path(__file__).resolve().parent
dashlink_dir = base_dir / "Work on NASA_DASHlink"
sys.path.append(str(dashlink_dir))

from train_gmm_anomaly import load_all_features_split


def evaluate_2d_gmm_grid(
    mu_2d: np.ndarray,
    sigma_2d: np.ndarray,
    phi: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    grid_n: int = 300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact marginal log-density log p_2D(z1, z2) across a 2D meshgrid."""
    xs = np.linspace(xlim[0], xlim[1], grid_n)
    ys = np.linspace(ylim[0], ylim[1], grid_n)
    XX, YY = np.meshgrid(xs, ys)
    grid_pts = np.column_stack([XX.ravel(), YY.ravel()])

    k = len(phi)
    log_comps = np.column_stack([
        np.log(max(phi[j], 1e-300))
        + multivariate_normal.logpdf(grid_pts, mean=mu_2d[j], cov=sigma_2d[j])
        for j in range(k)
    ])
    log_Z = logsumexp(log_comps, axis=1).reshape(XX.shape)
    return XX, YY, log_Z


def main():
    data_dir = dashlink_dir / "Data" / "processed"
    output_dir = dashlink_dir / "Output"

    with open(output_dir / "gmm_model.pkl", "rb") as f:
        bundle = pickle.load(f)

    gmm = bundle["gmm"]
    m, s = bundle["scaler_mean"], bundle["scaler_std"]
    gates = bundle["gates"]

    tr = load_all_features_split(data_dir / "train.h5")
    te = load_all_features_split(data_dir / "test.h5")
    X_train = (tr["X"] - m) / s
    X_test = (te["X"] - m) / s

    pca = PCA(n_components=2, random_state=42)
    pca.fit(X_train)
    Z_test = pca.transform(X_test)

    p_test = gmm.pred(X_test)

    # Project GMM onto 2D PCA space
    W = pca.components_  # (2, 105)
    mu_2d = (gmm.mu - pca.mean_) @ W.T  # (k, 2)
    sigma_2d = np.einsum("ai,kij,bj->kab", W, gmm.sigma, W)  # (k, 2, 2)

    x_min, x_max = float(Z_test[:, 0].min()) - 0.8, float(Z_test[:, 0].max()) + 0.8
    y_min, y_max = float(Z_test[:, 1].min()) - 0.8, float(Z_test[:, 1].max()) + 0.8

    XX, YY, log_Z = evaluate_2d_gmm_grid(
        mu_2d, sigma_2d, gmm.phi, (x_min, x_max), (y_min, y_max), grid_n=300
    )

    z_peak = float(log_Z.max())
    contour_levels = np.linspace(z_peak - 24.0, z_peak - 0.5, 12)

    norm_mask = p_test > gates["p10_inspect"]
    anom_mask = p_test <= gates["p10_inspect"]

    fig, ax = plt.subplots(figsize=(8.5, 7.5), dpi=300)

    # Shaded contour background
    ax.contourf(
        XX,
        YY,
        np.clip(log_Z, contour_levels[0], z_peak),
        levels=24,
        cmap="Greys",
        alpha=0.15,
        zorder=0,
    )

    # Contour lines (no clabel)
    ax.contour(
        XX,
        YY,
        log_Z,
        levels=contour_levels,
        colors="black",
        linewidths=0.9,
        linestyles="-",
        alpha=0.8,
        zorder=4,
    )

    # Normal points (blue)
    ax.scatter(
        Z_test[norm_mask, 0],
        Z_test[norm_mask, 1],
        c="#1f77b4",
        s=10,
        alpha=0.28,
        edgecolors="none",
        zorder=2,
    )

    # Anomaly points (red)
    ax.scatter(
        Z_test[anom_mask, 0],
        Z_test[anom_mask, 1],
        c="#e31a1c",
        s=22,
        alpha=0.85,
        edgecolors="white",
        linewidths=0.35,
        zorder=3,
    )

    # Boundaries and grid (no labels, no title, no centroids, no legend)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    out_file = base_dir / "myfig1.png"
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"Successfully saved {out_file} (Normal: {norm_mask.sum():,}, Anomaly: {anom_mask.sum():,})")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
