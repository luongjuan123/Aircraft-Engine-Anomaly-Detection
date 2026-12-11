#!/usr/bin/env python3
"""
Generate the 2D PCA GMM contour plot plus 20 unique random 2-feature GMM marginal
contour plots from the 105-feature model into FIGS/ (or FIGS2/ with --separate-components).
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from sklearn.decomposition import PCA

base_dir = Path(__file__).resolve().parent
dashlink_dir = base_dir / "Work on NASA_DASHlink"
sys.path.insert(0, str(dashlink_dir))

from train_gmm_anomaly import load_tabular_split
from visualize_pca_gmm import (
    project_gmm_to_feature_pair,
    project_gmm_to_pca,
    render_bare_gmm_contour_plot,
    render_separate_components_contour_plot,
)


def sample_unique_feature_pairs(n_features: int, count: int, seed: int) -> list[tuple[int, int]]:
    """Sample unique unordered feature pairs (i < j) without replacement."""
    all_pairs = [(i, j) for i in range(n_features) for j in range(i + 1, n_features)]
    if count > len(all_pairs):
        raise ValueError(f"Requested {count} pairs but only {len(all_pairs)} unique pairs exist.")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(all_pairs), size=count, replace=False)
    selected = [all_pairs[int(k)] for k in idx]
    assert len(set(selected)) == count
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PCA + 20 unique 2-feature 105D GMM contour plots.")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for distinct feature-pair sampling.")
    parser.add_argument("--n-pairs", type=int, default=20, help="Number of distinct random 2-feature plots.")
    parser.add_argument("--threshold", type=float, default=None, help="Optional custom gmm.pred(x) cutoff.")
    parser.add_argument("--alpha", type=float, default=None, help="Optional healthy quantile cutoff (e.g. 0.05, 0.02).")
    parser.add_argument("--output-dir", type=str, default="FIGS", help="Target output directory (default: FIGS).")
    parser.add_argument(
        "--separate-components",
        action="store_true",
        help="Plot each GMM component's contour and centroid in its own distinct color.",
    )
    args = parser.parse_args()

    figs_dir = base_dir / args.output_dir
    figs_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale numbered pair figures before regenerating cleanly (preserve fig_epoch_loss.png if present)
    for old_png in figs_dir.glob("fig_[0-9][0-9]*.png"):
        old_png.unlink()

    with open(dashlink_dir / "Output" / "gmm_model.pkl", "rb") as f:
        bundle = pickle.load(f)

    gmm = bundle["gmm"]
    feature_names = bundle["feature_names"]
    render_fn = (
        render_separate_components_contour_plot
        if args.separate_components
        else render_bare_gmm_contour_plot
    )

    tr_healthy = load_tabular_split(dashlink_dir / "Data" / "processed" / "train.h5", healthy_only=True)
    te_data = load_tabular_split(dashlink_dir / "Data" / "processed" / "test.h5", healthy_only=False)
    X_test = te_data["X"]

    p_x = gmm.pred(X_test)
    if args.threshold is not None:
        tau = float(args.threshold)
    elif args.alpha is not None:
        tau = float(np.percentile(bundle["p_train_ref_sorted"], 100.0 * args.alpha))
    else:
        tau = float(bundle["tau_primary"])
    anom_mask = p_x <= tau
    mode_tag = "separate-components" if args.separate_components else "mixture"
    print(f"Scoring all {len(X_test):,} Test flights (105D, {mode_tag} -> {figs_dir.name}/): {anom_mask.sum():,} anomalies (p(x) <= {tau:.2e})")

    # 1. Save 2D PCA projection figure (fig_00_pca.png)
    pca_2d = PCA(n_components=2, random_state=bundle["config"]["seed"]).fit(tr_healthy["X"])
    Z_pca_2d = pca_2d.transform(X_test)
    mu_pca_2d, sigma_pca_2d, phi = project_gmm_to_pca(gmm, pca_2d)
    pca_path = figs_dir / "fig_00_pca.png"
    render_fn(
        Z_pca_2d,
        anom_mask,
        mu_pca_2d,
        sigma_pca_2d,
        phi,
        output_path=pca_path,
    )
    print(f"[00] Saved {figs_dir.name}/{pca_path.name} (2D PCA of 105D Test flights)")

    # 2. Sample 20 unique pairs across all 105 features and plot identically
    selected_pairs = sample_unique_feature_pairs(len(feature_names), args.n_pairs, args.seed)
    for fig_idx, (feat_i, feat_j) in enumerate(selected_pairs, start=1):
        name_i = feature_names[feat_i].lower()
        name_j = feature_names[feat_j].lower()
        out_path = figs_dir / f"fig_{fig_idx:02d}_{name_i}_vs_{name_j}.png"

        Z_pair_2d = X_test[:, [feat_i, feat_j]]
        mu_pair_2d, sigma_pair_2d, phi_pair = project_gmm_to_feature_pair(gmm, feat_i, feat_j)
        render_fn(
            Z_pair_2d,
            anom_mask,
            mu_pair_2d,
            sigma_pair_2d,
            phi_pair,
            output_path=out_path,
            bounds_quantiles=(0.2, 99.8),
        )
        print(f"[{fig_idx:02d}] Saved {figs_dir.name}/{out_path.name} ({feature_names[feat_i]} vs {feature_names[feat_j]})")


if __name__ == "__main__":
    main()
