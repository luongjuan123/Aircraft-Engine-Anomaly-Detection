#!/usr/bin/env python3
"""
Select 2 random feature dimensions from the 105D Tail 674 dataset, scatter all
Tail 674 Test points in a uniform color, and overlay each of the k=16 Gaussian
components' contours from the trained 105D GaussianMixtures model in a distinct
color. Keeps numeric x/y ticks and light grid only (no centroids, no legend,
no titles, no axis labels).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visualize_pca_gmm import (
    _compute_plot_grid,
    build_distinct_palette,
    project_gmm_to_feature_pair,
)
import pickle

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "Output" / "gmm_tail674_model.pkl"
DEFAULT_SPLITS_PATH = (
    Path(__file__).resolve().parent / "Data" / "processed" / "tail_674" / "674_gmm_splits.npz"
)
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "Output" / "tail674_random_2d_gaussians.png"


def plot_random_2d_gaussians(
    model_path: Path = DEFAULT_MODEL_PATH,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    seed: int = 42,
    dim_x: int | None = None,
    dim_y: int | None = None,
    split_mode: str = "test",
    bounds_quantiles: tuple[float, float] = (0.5, 99.5),
    show_contours: bool = True,
) -> tuple[Path, tuple[int, int], tuple[str, str]]:
    with open(model_path, "rb") as f:
        ckpt = pickle.load(f)
    gmm = ckpt["model"]

    splits = np.load(splits_path)
    feature_names = [str(x) for x in splits["feature_names"]]

    if split_mode == "all":
        X = np.vstack([splits["X_train"], splits["X_val"], splits["X_test"]])
    elif split_mode == "train":
        X = splits["X_train"]
    else:
        X = splits["X_test"]

    n_features = X.shape[1]
    if dim_x is None or dim_y is None:
        rng = np.random.default_rng(seed)
        valid_dims = np.where(np.std(splits["X_train"], axis=0) > 1e-6)[0]
        chosen = rng.choice(valid_dims, size=2, replace=False)
        dim_x, dim_y = int(chosen[0]), int(chosen[1])

    Z_2d = X[:, [dim_x, dim_y]]
    mu_2d, sigma_2d, phi = project_gmm_to_feature_pair(gmm, dim_x, dim_y)

    xlim, ylim, xx, yy = _compute_plot_grid(Z_2d, bounds_quantiles=bounds_quantiles, n_grid=320)
    grid = np.column_stack([xx.ravel(), yy.ravel()])

    k = len(phi)
    palette = build_distinct_palette(k)
    rank_order = np.argsort(phi)[::-1]
    color_of = {int(comp_idx): palette[rank] for rank, comp_idx in enumerate(rank_order)}

    fig, ax = plt.subplots(figsize=(8.6, 7.6), dpi=220)

    # Uniform point color (no normal vs anomaly color split, no centroids, no legend)
    ax.scatter(
        Z_2d[:, 0],
        Z_2d[:, 1],
        s=16,
        c="#52657a",
        alpha=0.50,
        edgecolors="none",
        zorder=1,
    )

    if show_contours:
        # Draw smallest-weight components first so major components stay crisp on top
        for comp_idx in rank_order[::-1]:
            comp_idx = int(comp_idx)
            col = color_of[comp_idx]
            diff = grid - mu_2d[comp_idx]
            inv_cov = np.linalg.inv(sigma_2d[comp_idx])
            maha2 = np.sum((diff @ inv_cov) * diff, axis=1).reshape(xx.shape)
            # 2-sigma (dashed) + 1-sigma (solid) contours, each Gaussian in its own color
            ax.contour(xx, yy, maha2, levels=[4.0], colors=[col], linewidths=0.85, linestyles="--", alpha=0.45, zorder=2)
            ax.contour(xx, yy, maha2, levels=[1.0], colors=[col], linewidths=1.70, linestyles="-", alpha=0.92, zorder=3)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(alpha=0.22, linestyle="--", linewidth=0.65)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    return output_path, (dim_x, dim_y), (feature_names[dim_x], feature_names[dim_y])


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot 2 random 105D dims with k=16 colored GMM contours.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dim-x", type=int, default=None)
    parser.add_argument("--dim-y", type=int, default=None)
    parser.add_argument("--split", choices=("test", "train", "all"), default="test")
    parser.add_argument("--q-low", type=float, default=0.5)
    parser.add_argument("--q-high", type=float, default=99.5)
    parser.add_argument("--no-contours", action="store_true", help="Plot data points only without Gaussian contours.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    out_path, dims, names = plot_random_2d_gaussians(
        seed=args.seed,
        dim_x=args.dim_x,
        dim_y=args.dim_y,
        split_mode=args.split,
        bounds_quantiles=(args.q_low, args.q_high),
        show_contours=not args.no_contours,
        output_path=args.output,
    )
    print(f"Saved: {out_path}")
    print(f"Dims:  {dims[0]} ({names[0]}) vs {dims[1]} ({names[1]})")


if __name__ == "__main__":
    main()
