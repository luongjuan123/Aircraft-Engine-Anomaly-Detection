#!/usr/bin/env python3
"""
Replot 2D PCA GMM contour with Normal (blue) and Anomaly (red) points only.
Single figure, no legend, no centroids, no labels.
Outputs myfig1.png from the active 105-feature GMM bundle (tau_p05 threshold).
"""

from __future__ import annotations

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
from visualize_pca_gmm import project_gmm_to_pca, render_bare_gmm_contour_plot


def main() -> None:
    data_dir = dashlink_dir / "Data" / "processed"
    output_dir = dashlink_dir / "Output"

    with open(output_dir / "gmm_model.pkl", "rb") as f:
        bundle = pickle.load(f)

    gmm = bundle["gmm"]
    tr_healthy = load_tabular_split(data_dir / "train.h5", healthy_only=True)
    te_data = load_tabular_split(data_dir / "test.h5", healthy_only=False)
    X_test = te_data["X"]

    p_x = gmm.pred(X_test)
    anom_mask = p_x <= float(bundle["tau_primary"])

    pca_2d = PCA(n_components=2, random_state=bundle["config"]["seed"]).fit(tr_healthy["X"])
    Z_test_2d = pca_2d.transform(X_test)
    mu_2d, sigma_2d, phi = project_gmm_to_pca(gmm, pca_2d)

    out_file = base_dir / "myfig1.png"
    render_bare_gmm_contour_plot(
        Z_test_2d,
        anom_mask,
        mu_2d,
        sigma_2d,
        phi,
        output_path=out_file,
    )
    anom_n = int(anom_mask.sum())
    norm_n = len(X_test) - anom_n
    print(f"Successfully saved {out_file} (Normal: {norm_n:,}, Anomaly: {anom_n:,})")


if __name__ == "__main__":
    main()
