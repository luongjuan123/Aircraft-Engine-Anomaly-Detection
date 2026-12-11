#!/usr/bin/env python3
"""
V2 Flight-Safety GMM Pipeline (spd26 = 24 Speed/Energy/Pitch/AoA + 2 Flap features)
using strictly unmodified GaussianMixtures (gmm.py) on Tail 674.

Workflow:
    1. Build 26 per-flight spd26 features from raw 674data.h5.
    2. Fit StandardScaler, 99% train core trim, and GaussianMixtures(k=1, reg_cov=0.002)
       strictly on X_train (zero anomalies).
    3. Freeze operating thresholds on Dev (X_val, y_val) ONLY.
    4. Evaluate once on held-out Test (X_test, y_test) using frozen Dev thresholds.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gmm import GaussianMixtures
from tune_gmm_dev_tail674 import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RAW_H5,
    DEFAULT_SPLITS_PATH,
    compute_train_core_mask,
    evaluate_threshold,
)

SPD26_FEATURE_NAMES = (
    [f"{ch}_{seg}_mean" for seg in ("0_32s", "32_64s", "64_96s", "96_128s", "128_160s")
     for ch in ("COMPUTED_AIRSPEED", "CORE_SPEED_AVG", "PITCH_ANGLE", "ANGLE_OF_ATTACK")]
    + [
        "airspeed_late_110_160s_min",
        "airspeed_late_110_160s_max",
        "airspeed_early_0_60s_max",
        "airspeed_delta",
        "flap_deploy_time_frac",
        "te_flap_110_150s_mean",
    ]
)


def build_spd26_features(X_seq: np.ndarray) -> np.ndarray:
    """
    Extract 26 per-flight approach-speed, core-speed, attitude, and flap-timing
    features from raw (N, 160, 20) sequences (zero cross-flight leakage).
    """
    flaps = X_seq[:, :, 8]
    fmax = np.maximum(flaps.max(axis=1, keepdims=True), 1e-6)
    deploy_idx = np.argmax(flaps >= 0.9 * fmax, axis=1).astype(np.float64)
    flap_frac = np.where(flaps.max(axis=1) < 1.0, 1.0, deploy_idx / float(X_seq.shape[1]))[:, None]

    segs = ((0, 32), (32, 64), (64, 96), (96, 128), (128, 160))
    parts = [X_seq[:, a:b, [4, 12, 14, 2]].mean(axis=1) for a, b in segs]
    parts.extend([
        X_seq[:, 110:160, 4].min(axis=1, keepdims=True),
        X_seq[:, 110:160, 4].max(axis=1, keepdims=True),
        X_seq[:, 0:60, 4].max(axis=1, keepdims=True),
        (X_seq[:, -1, 4] - X_seq[:, 0, 4])[:, None],
        flap_frac,
        X_seq[:, 110:150, 8].mean(axis=1, keepdims=True),
    ])
    X_out = np.hstack(parts).astype(np.float64)
    assert X_out.shape[1] == len(SPD26_FEATURE_NAMES)
    return X_out


def save_v2_test_plot(
    p_test: np.ndarray,
    y_test: np.ndarray,
    tau_fn3: float,
    tau_fn1: float,
    metrics_primary: dict,
    roc_auc: float,
    pr_auc: float,
    out_path: Path,
) -> None:
    """Plot V2 Test density separation, ROC/PR curves, and confusion matrix."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=140)

    logp_norm = np.log10(np.clip(p_test[y_test == 0], 1e-12, None))
    logp_anom = np.log10(np.clip(p_test[y_test == 1], 1e-12, None))
    bins = np.linspace(min(logp_norm.min(), logp_anom.min()) - 0.5, max(logp_norm.max(), logp_anom.max()) + 0.5, 40)
    axes[0].hist(logp_norm, bins=bins, alpha=0.65, density=True, color="#2b6cb0", label=f"Test Normal (n={(y_test == 0).sum()})")
    axes[0].hist(logp_anom, bins=bins, alpha=0.65, density=True, color="#c53030", label=f"Test Anomaly (n={(y_test == 1).sum()})")
    axes[0].axvline(np.log10(tau_fn3), color="#2f855a", linewidth=2.2, label=f"Frozen Dev FN<=3 tau ({tau_fn3:.2e})")
    axes[0].axvline(np.log10(tau_fn1), color="#d69e2e", linestyle="--", linewidth=1.8, label=f"Frozen Dev FN<=1 tau ({tau_fn1:.2e})")
    axes[0].set_xlabel(r"$\log_{10} p(x)$ from unmodified gmm.pred(x)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("V2 Test Density Separation (spd26, k=1, reg=0.002)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    fpr, tpr, _ = roc_curve(y_test, -p_test)
    prec, rec, _ = precision_recall_curve(y_test, -p_test)
    axes[1].plot(fpr, tpr, color="#2b6cb0", linewidth=2.0, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    axes[1].plot(rec, prec, color="#c53030", linewidth=2.0, label=f"PR Curve (AP = {pr_auc:.4f})")
    axes[1].scatter([metrics_primary["false_alarm_rate"]], [metrics_primary["recall"]], color="#2f855a", s=65, zorder=5,
                    label=f"Frozen FN<=3 (R={metrics_primary['recall']:.3f}, FAR={metrics_primary['false_alarm_rate']:.3f})")
    axes[1].set_xlabel("FPR (ROC) / Recall (PR)")
    axes[1].set_ylabel("TPR (ROC) / Precision (PR)")
    axes[1].set_title("V2 Held-Out Test ROC & PR Curves")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    cm = np.array([
        [metrics_primary["tn"], metrics_primary["fp"]],
        [metrics_primary["fn"], metrics_primary["tp"]],
    ])
    im = axes[2].imshow(cm, cmap="Blues")
    axes[2].set_xticks([0, 1])
    axes[2].set_yticks([0, 1])
    axes[2].set_xticklabels(["Pred Normal (0)", "Pred Anomaly (1)"])
    axes[2].set_yticklabels(["True Normal (0)", "True Anomaly (1)"])
    axes[2].set_title(
        f"V2 Test Confusion Matrix (Frozen Dev FN<=3)\nRecall={metrics_primary['recall']:.4f}, Acc={metrics_primary['accuracy']:.4f}"
    )
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            axes[2].text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                         color="white" if cm[i, j] > thresh else "black", fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def run_v2_pipeline(
    raw_h5: Path = DEFAULT_RAW_H5,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    k: int = 1,
    reg_cov: float = 0.002,
    trim_pct: float = 99.0,
    seed: int = 42,
) -> dict:
    """Fit on Train, freeze thresholds on Dev, and evaluate once on Test."""
    splits = np.load(splits_path)
    idx_train = splits["idx_train"].astype(np.int64)
    y_train = splits["y_train"].astype(np.int64)
    idx_val = splits["idx_val"].astype(np.int64)
    y_val = splits["y_val"].astype(np.int64)
    idx_test = splits["idx_test"].astype(np.int64)
    y_test = splits["y_test"].astype(np.int64)

    assert (y_train == 1).sum() == 0
    tr_s, va_s, te_s = set(idx_train.tolist()), set(idx_val.tolist()), set(idx_test.tolist())
    assert tr_s.isdisjoint(va_s) and tr_s.isdisjoint(te_s) and va_s.isdisjoint(te_s)

    with h5py.File(raw_h5, "r") as f:
        X_seq = f["X"][:]
        y_raw = f["y"][:].astype(np.int64)
        flight_records = f["metadata/flight_record"][:]

    assert np.array_equal(y_raw[idx_train], y_train)
    assert np.array_equal(y_raw[idx_val], y_val)
    assert np.array_equal(y_raw[idx_test], y_test)

    X_spd_all = build_spd26_features(X_seq)
    del X_seq

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_spd_all[idx_train])
    X_va = scaler.transform(X_spd_all[idx_val])
    X_te = scaler.transform(X_spd_all[idx_test])
    del X_spd_all

    core_mask, maha_cutoff = compute_train_core_mask(X_tr, trim_pct=trim_pct)
    X_fit = X_tr[core_mask]

    model = GaussianMixtures(k=k, max_iter=80, eps=1e-4, reg_cov=reg_cov, random_state=seed).fit(X_fit)
    assert np.all(np.isfinite(model.mu)) and np.all(np.isfinite(model.sigma))

    # --- Step 1: Dev Freeze (never using Test) ---
    p_val = model.pred(X_va)
    dev_roc = float(roc_auc_score(y_val, -p_val))
    dev_pr = float(average_precision_score(y_val, -p_val))

    anom_val_desc = np.sort(p_val[y_val == 1])[::-1]
    best_f2_dev = None
    for t in np.unique(p_val):
        m_t = evaluate_threshold(p_val, y_val, float(t))
        if best_f2_dev is None or m_t["f2"] > best_f2_dev["f2"]:
            best_f2_dev = m_t

    dev_ops = {
        "fn0_exact": evaluate_threshold(p_val, y_val, float(anom_val_desc[0])),
        "fn1_allow1": evaluate_threshold(p_val, y_val, float(anom_val_desc[1])),
        "fn3_allow3": evaluate_threshold(p_val, y_val, float(anom_val_desc[3])),
        "fn5_allow5": evaluate_threshold(p_val, y_val, float(anom_val_desc[5])),
        "max_f2": best_f2_dev,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "gmm_tail674_v2_spd26_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(
            {
                "model": model,
                "scaler": scaler,
                "feature_mode": "spd26",
                "feature_names": SPD26_FEATURE_NAMES,
                "k": k,
                "reg_cov": reg_cov,
                "trim_pct": trim_pct,
                "maha_cutoff": maha_cutoff,
                "seed": seed,
                "dev_operating_points": dev_ops,
            },
            f,
        )

    # --- Step 2: Frozen Held-Out Test Evaluation ---
    p_test = model.pred(X_te)
    assert np.all(np.isfinite(p_test))
    test_roc = float(roc_auc_score(y_test, -p_test))
    test_pr = float(average_precision_score(y_test, -p_test))

    test_ops = {
        op_name: evaluate_threshold(p_test, y_test, float(op_info["tau"]))
        for op_name, op_info in dev_ops.items()
    }

    primary_fn3 = test_ops["fn3_allow3"]
    tau_fn3 = float(dev_ops["fn3_allow3"]["tau"])
    tau_fn1 = float(dev_ops["fn1_allow1"]["tau"])

    missed_fn3 = [
        {
            "test_pos": int(pos),
            "row_674data": int(idx_test[pos]),
            "flight_record": int(flight_records[idx_test[pos]]),
            "p_x": float(p_test[pos]),
        }
        for pos in np.where((y_test == 1) & (p_test > tau_fn3))[0]
    ]

    preds_csv = output_dir / "gmm_tail674_v2_test_predictions.csv"
    with open(preds_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test_pos", "row_674data", "flight_record", "y_true", "p_x", "pred_fn1", "pred_fn3", "pred_max_f2"])
        tau_f2 = float(dev_ops["max_f2"]["tau"])
        for i in range(len(y_test)):
            w.writerow([
                i,
                int(idx_test[i]),
                int(flight_records[idx_test[i]]),
                int(y_test[i]),
                f"{p_test[i]:.10e}",
                int(p_test[i] <= tau_fn1),
                int(p_test[i] <= tau_fn3),
                int(p_test[i] <= tau_f2),
            ])

    plot_path = output_dir / "gmm_tail674_v2_test_evaluation.png"
    save_v2_test_plot(
        p_test=p_test,
        y_test=y_test,
        tau_fn3=tau_fn3,
        tau_fn1=tau_fn1,
        metrics_primary=primary_fn3,
        roc_auc=test_roc,
        pr_auc=test_pr,
        out_path=plot_path,
    )

    results_json = output_dir / "gmm_tail674_v2_test_results.json"
    report = {
        "evaluation_note": "V2 (spd26, k=1, reg_cov=0.002) tuned on Dev after V1 Test evaluation; thresholds frozen strictly on Dev",
        "model_config": {
            "feature_mode": "spd26",
            "num_features": len(SPD26_FEATURE_NAMES),
            "k": k,
            "reg_cov": reg_cov,
            "trim_pct": trim_pct,
            "n_fit": int(len(X_fit)),
            "seed": seed,
        },
        "dev_summary": {
            "roc_auc": dev_roc,
            "pr_auc": dev_pr,
            "operating_points": dev_ops,
        },
        "test_summary": {
            "n_test": int(len(y_test)),
            "normal_0": int((y_test == 0).sum()),
            "anomaly_1": int((y_test == 1).sum()),
            "roc_auc": test_roc,
            "pr_auc": test_pr,
            "operating_points": test_ops,
            "missed_at_fn3_threshold": missed_fn3,
        },
        "artifacts": {
            "model_path": str(model_path),
            "results_json": str(results_json),
            "predictions_csv": str(preds_csv),
            "plot_path": str(plot_path),
        },
    }
    with open(results_json, "w") as f:
        json.dump(report, f, indent=2)

    print("=================================================================")
    print("  V2 FINAL RESULTS: spd26 + Unmodified gmm.py (k=1, reg=0.002)   ")
    print("=================================================================")
    print(f"DEV  (632 flights): ROC-AUC = {dev_roc:.4f} | PR-AUC = {dev_pr:.4f}")
    print(f"TEST (633 flights): ROC-AUC = {test_roc:.4f} | PR-AUC = {test_pr:.4f}")
    print("\nFrozen Dev Operating Points Evaluated on Held-Out Test:")
    for op_name, m in test_ops.items():
        print(
            f"  {op_name:12s} | tau={m['tau']:.3e} | "
            f"Recall={m['recall']:.4f} (TP={m['tp']:3d}, FN={m['fn']:2d}) | "
            f"Acc={m['accuracy']:.4f} | TN={m['tn']:3d}, FP={m['fp']:3d} | "
            f"Prec={m['precision']:.4f} | F1={m['f1']:.4f} | F2={m['f2']:.4f}"
        )
    print(f"\nMissed Test anomalies at fn3_allow3: {len(missed_fn3)}")
    for mr in missed_fn3:
        print(f"  - {mr}")
    print(f"\nSaved JSON: {results_json}")
    print(f"Saved CSV:  {preds_csv}")
    print(f"Saved Plot: {plot_path}")
    print("=================================================================\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V2 spd26 Dev-freeze and Test evaluation.")
    parser.add_argument("--raw-h5", type=Path, default=DEFAULT_RAW_H5)
    parser.add_argument("--splits-path", type=Path, default=DEFAULT_SPLITS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    run_v2_pipeline(raw_h5=args.raw_h5, splits_path=args.splits_path, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
