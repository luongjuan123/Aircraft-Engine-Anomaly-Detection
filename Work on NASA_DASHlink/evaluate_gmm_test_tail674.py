#!/usr/bin/env python3
"""
Final one-shot held-out Test evaluation of the frozen Dev-tuned GaussianMixtures
model (gmm.py) on Tail 674 Test set (X_test, y_test).

Zero-Leakage Guarantees:
    - Loads frozen model, scaler, and Dev thresholds from gmm_tail674_dev_tuned_model.pkl.
    - Performs ZERO refitting, ZERO re-scaling, and ZERO threshold tuning on Test.
    - Uses ONLY unmodified GaussianMixtures from gmm.py for inference (model.pred).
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_gmm_dev_tail674 import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RAW_H5,
    DEFAULT_SPLITS_PATH,
    build_phase32_features,
    evaluate_threshold,
)


def save_test_evaluation_plot(
    p_test: np.ndarray,
    y_test: np.ndarray,
    tau_safe: float,
    metrics_safe: dict,
    roc_auc: float,
    pr_auc: float,
    out_path: Path,
) -> None:
    """Generate held-out Test density histogram, confusion matrix, and ROC/PR curves."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=140)

    # Panel 1: Density distribution on Test
    logp_norm = np.log10(np.clip(p_test[y_test == 0], 1e-12, None))
    logp_anom = np.log10(np.clip(p_test[y_test == 1], 1e-12, None))
    bins = np.linspace(min(logp_norm.min(), logp_anom.min()) - 0.5, max(logp_norm.max(), logp_anom.max()) + 0.5, 40)
    axes[0].hist(logp_norm, bins=bins, alpha=0.65, density=True, color="#2b6cb0", label=f"Test Normal (n={(y_test == 0).sum()})")
    axes[0].hist(logp_anom, bins=bins, alpha=0.65, density=True, color="#c53030", label=f"Test Anomaly (n={(y_test == 1).sum()})")
    axes[0].axvline(np.log10(tau_safe), color="#2f855a", linewidth=2.2, label=f"Frozen Dev tau_safe ({tau_safe:.2e})")
    axes[0].set_xlabel(r"$\log_{10} p(x)$ from unmodified gmm.pred(x)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Test Set Density Separation")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    # Panel 2: ROC & PR curves
    fpr, tpr, _ = roc_curve(y_test, -p_test)
    prec, rec, _ = precision_recall_curve(y_test, -p_test)
    axes[1].plot(fpr, tpr, color="#2b6cb0", linewidth=2.0, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    axes[1].plot(rec, prec, color="#c53030", linewidth=2.0, label=f"PR Curve (AP = {pr_auc:.4f})")
    axes[1].scatter([metrics_safe["false_alarm_rate"]], [metrics_safe["recall"]], color="#2f855a", s=65, zorder=5,
                    label=f"Frozen tau_safe (R={metrics_safe['recall']:.3f}, FAR={metrics_safe['false_alarm_rate']:.3f})")
    axes[1].set_xlabel("FPR (ROC) / Recall (PR)")
    axes[1].set_ylabel("TPR (ROC) / Precision (PR)")
    axes[1].set_title("Held-Out Test ROC & PR Curves")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    # Panel 3: Confusion matrix at frozen tau_safe
    cm = np.array([
        [metrics_safe["tn"], metrics_safe["fp"]],
        [metrics_safe["fn"], metrics_safe["tp"]],
    ])
    im = axes[2].imshow(cm, cmap="Blues")
    axes[2].set_xticks([0, 1])
    axes[2].set_yticks([0, 1])
    axes[2].set_xticklabels(["Pred Normal (0)", "Pred Anomaly (1)"])
    axes[2].set_yticklabels(["True Normal (0)", "True Anomaly (1)"])
    axes[2].set_title(
        f"Test Confusion Matrix (tau_safe)\nRecall={metrics_safe['recall']:.4f}, Acc={metrics_safe['accuracy']:.4f}"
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


def evaluate_on_test(
    raw_h5: Path = DEFAULT_RAW_H5,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict:
    """Evaluate frozen Dev-tuned model once on held-out Test set."""
    model_path = output_dir / "gmm_tail674_dev_tuned_model.pkl"
    with open(model_path, "rb") as f:
        ckpt = pickle.load(f)

    model = ckpt["model"]
    scaler = ckpt["scaler"]
    dev_ops = ckpt["dev_operating_points"]

    splits = np.load(splits_path)
    idx_train = splits["idx_train"].astype(np.int64)
    idx_val = splits["idx_val"].astype(np.int64)
    idx_test = splits["idx_test"].astype(np.int64)
    y_test = splits["y_test"].astype(np.int64)

    assert set(idx_test.tolist()).isdisjoint(set(idx_train.tolist())), "Test/Train overlap!"
    assert set(idx_test.tolist()).isdisjoint(set(idx_val.tolist())), "Test/Val overlap!"
    assert set(np.unique(y_test)) == {0, 1}, "Test must contain both classes."

    with h5py.File(raw_h5, "r") as f:
        X_seq = f["X"][:]
        y_raw = f["y"][:].astype(np.int64)
        flight_records = f["metadata/flight_record"][:]

    assert np.array_equal(y_raw[idx_test], y_test)

    X_test_phase = build_phase32_features(X_seq[idx_test])
    X_test_scaled = scaler.transform(X_test_phase)
    p_test = model.pred(X_test_scaled)
    assert np.all(np.isfinite(p_test)), "Non-finite densities in p_test."

    roc_auc = float(roc_auc_score(y_test, -p_test))
    pr_auc = float(average_precision_score(y_test, -p_test))

    test_results_by_frozen_op = {}
    for op_name, op_info in dev_ops.items():
        test_results_by_frozen_op[op_name] = evaluate_threshold(p_test, y_test, float(op_info["tau"]))

    primary = test_results_by_frozen_op["fn0_safe_margin_110pct"]
    tau_safe = float(ckpt["tau_safe"])

    # Log any missed anomalies (if any) at primary safety threshold
    missed_mask = (y_test == 1) & (p_test > tau_safe)
    missed_records = [
        {
            "test_pos": int(pos),
            "data_row_674": int(idx_test[pos]),
            "flight_record": int(flight_records[idx_test[pos]]),
            "p_x": float(p_test[pos]),
        }
        for pos in np.where(missed_mask)[0]
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    results_json = output_dir / "gmm_tail674_test_results.json"
    preds_csv = output_dir / "gmm_tail674_test_predictions.csv"
    plot_path = output_dir / "gmm_tail674_test_evaluation.png"

    with open(preds_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test_pos", "row_674data", "flight_record", "y_true", "p_x", "pred_safe", "pred_max_f2"])
        tau_f2 = float(dev_ops["max_f2"]["tau"])
        for i in range(len(y_test)):
            writer.writerow([
                i,
                int(idx_test[i]),
                int(flight_records[idx_test[i]]),
                int(y_test[i]),
                f"{p_test[i]:.10e}",
                int(p_test[i] <= tau_safe),
                int(p_test[i] <= tau_f2),
            ])

    save_test_evaluation_plot(
        p_test=p_test,
        y_test=y_test,
        tau_safe=tau_safe,
        metrics_safe=primary,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        out_path=plot_path,
    )

    payload = {
        "evaluation_mode": "FINAL_HELD_OUT_TEST (frozen Dev model & thresholds, zero refit/retune)",
        "model_checkpoint": str(model_path),
        "model_config": {
            "feature_mode": ckpt["feature_mode"],
            "k": ckpt["k"],
            "reg_cov": ckpt["reg_cov"],
            "trim_pct": ckpt["trim_pct"],
            "seed": ckpt["seed"],
        },
        "test_samples": {
            "total": int(len(y_test)),
            "normal_0": int((y_test == 0).sum()),
            "anomaly_1": int((y_test == 1).sum()),
        },
        "ranking_metrics_test": {
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
        },
        "frozen_operating_points_test": test_results_by_frozen_op,
        "missed_anomalies_at_tau_safe": missed_records,
        "artifacts": {
            "results_json": str(results_json),
            "predictions_csv": str(preds_csv),
            "plot_path": str(plot_path),
        },
    }
    with open(results_json, "w") as f:
        json.dump(payload, f, indent=2)

    print("=================================================================")
    print("  FINAL HELD-OUT TEST EVALUATION (Tail 674, Frozen Dev Model)    ")
    print("=================================================================")
    print(f"Test samples: {len(y_test)} (Normal={(y_test == 0).sum()}, Anomaly={(y_test == 1).sum()})")
    print(f"Ranking:      ROC-AUC = {roc_auc:.4f} | PR-AUC = {pr_auc:.4f}")
    print("\nFrozen Dev Operating Points Evaluated on Test:")
    for op_name, m in test_results_by_frozen_op.items():
        print(
            f"  {op_name:23s} | tau={m['tau']:.3e} | "
            f"Recall={m['recall']:.4f} (TP={m['tp']}, FN={m['fn']}) | "
            f"Acc={m['accuracy']:.4f} | Spec={m['specificity']:.4f} (FP={m['fp']}) | "
            f"Prec={m['precision']:.4f} | F1={m['f1']:.4f} | F2={m['f2']:.4f}"
        )
    print(f"\nMissed anomalies at primary tau_safe: {len(missed_records)}")
    for mr in missed_records:
        print(f"  - {mr}")
    print(f"\nSaved JSON: {results_json}")
    print(f"Saved CSV:  {preds_csv}")
    print(f"Saved Plot: {plot_path}")
    print("=================================================================\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Final held-out Test evaluation of frozen Dev GMM.")
    parser.add_argument("--raw-h5", type=Path, default=DEFAULT_RAW_H5)
    parser.add_argument("--splits-path", type=Path, default=DEFAULT_SPLITS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    evaluate_on_test(raw_h5=args.raw_h5, splits_path=args.splits_path, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
