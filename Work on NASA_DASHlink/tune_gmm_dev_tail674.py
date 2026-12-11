#!/usr/bin/env python3
"""
Tune unmodified GaussianMixtures (gmm.py) on Tail 674 Dev set (X_val, y_val) ONLY
for flight-safety anomaly detection (zero missed anomalies priority + high accuracy).

Guarantees:
    - Uses ONLY GaussianMixtures from gmm.py (gmm.py is never modified).
    - NEVER accesses idx_test or y_test (zero test leakage).
    - Fits StandardScaler, PCA/trimming, and GMM strictly on idx_train (100% normal).
    - Tunes (k, reg_cov, trim_pct) and freezes the safety threshold on Dev only.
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
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gmm import GaussianMixtures

DEFAULT_RAW_H5 = (
    Path(__file__).resolve().parent / "Data" / "processed" / "tail_674" / "674data.h5"
)
DEFAULT_SPLITS_PATH = (
    Path(__file__).resolve().parent / "Data" / "processed" / "tail_674" / "674_gmm_splits.npz"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "Output"


PHASE32_FEATURE_NAMES = (
    [f"{ch}_{seg}_mean" for seg in ("early_0_55s", "mid_55_110s", "final_110_160s")
     for ch in ("COMPUTED_AIRSPEED", "TE_FLAP_POSITION", "GLIDESLOPE_DEVIATION",
                "CORE_SPEED_AVG", "PITCH_ANGLE", "ANGLE_OF_ATTACK")]
    + [f"{ch}_late_80_160s_std" for ch in ("COMPUTED_AIRSPEED", "TE_FLAP_POSITION",
                                           "GLIDESLOPE_DEVIATION", "CORE_SPEED_AVG")]
    + [
        "glideslope_rms_all",
        "glideslope_rms_late",
        "airspeed_final_min",
        "airspeed_final_max",
        "airspeed_delta",
        "flap_deploy_time_frac",
        "flap_final_min",
        "baro_alt_drop",
        "baro_alt_final_mean",
        "core_speed_range",
    ]
)


def build_phase32_features(X_seq: np.ndarray) -> np.ndarray:
    """
    Extract 32 per-flight approach-phase features from raw (N, 160, 20) telemetry.
    Purely deterministic per-flight transform (zero cross-flight leakage).
    """
    chs = [4, 8, 9, 12, 14, 2]  # airspeed, te_flap, glideslope, core_speed, pitch, aoa
    parts = [X_seq[:, a:b, chs].mean(axis=1) for a, b in ((0, 55), (55, 110), (110, 160))]
    parts.append(X_seq[:, 80:160, [4, 8, 9, 12]].std(axis=1))

    gs_rms_all = np.sqrt(np.mean(X_seq[:, :, 9] ** 2, axis=1, keepdims=True))
    gs_rms_end = np.sqrt(np.mean(X_seq[:, 80:160, 9] ** 2, axis=1, keepdims=True))
    spd_end_min = X_seq[:, 110:160, 4].min(axis=1, keepdims=True)
    spd_end_max = X_seq[:, 110:160, 4].max(axis=1, keepdims=True)
    spd_delta = (X_seq[:, -1, 4] - X_seq[:, 0, 4])[:, None]

    flaps = X_seq[:, :, 8]
    fmax = np.maximum(flaps.max(axis=1, keepdims=True), 1e-6)
    deploy_idx = np.argmax(flaps >= 0.9 * fmax, axis=1).astype(np.float64)
    flap_frac = np.where(flaps.max(axis=1) < 1.0, 1.0, deploy_idx / float(X_seq.shape[1]))[:, None]
    flap_end_min = X_seq[:, 120:160, 8].min(axis=1, keepdims=True)

    alt_drop = (X_seq[:, 0, 3] - X_seq[:, -1, 3])[:, None]
    alt_end = X_seq[:, 120:160, 3].mean(axis=1, keepdims=True)
    core_range = (X_seq[:, :, 12].max(axis=1) - X_seq[:, :, 12].min(axis=1))[:, None]

    parts.extend([
        gs_rms_all, gs_rms_end, spd_end_min, spd_end_max, spd_delta,
        flap_frac, flap_end_min, alt_drop, alt_end, core_range,
    ])
    X_out = np.hstack(parts).astype(np.float64)
    assert X_out.shape[1] == len(PHASE32_FEATURE_NAMES)
    return X_out


def compute_train_core_mask(X_train: np.ndarray, trim_pct: float, reg: float = 1e-2) -> tuple[np.ndarray, float]:
    """Compute Mahalanobis core mask strictly inside X_train."""
    if trim_pct >= 100.0:
        return np.ones(len(X_train), dtype=bool), float("inf")
    mu0 = np.mean(X_train, axis=0)
    cov0 = np.cov(X_train, rowvar=False) + reg * np.eye(X_train.shape[1])
    L0 = np.linalg.cholesky(cov0)
    maha2 = np.sum(np.linalg.solve(L0, (X_train - mu0).T) ** 2, axis=0)
    cutoff = float(np.percentile(maha2, trim_pct))
    return maha2 <= cutoff, cutoff


def evaluate_threshold(p_scores: np.ndarray, y_true: np.ndarray, tau: float) -> dict:
    """Compute binary confusion matrix and classification metrics for flag p(x) <= tau."""
    y_pred = (p_scores <= tau).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "tau": float(tau),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "accuracy": float((tp + tn) / len(y_true)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / max(tn + fp, 1)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "false_alarm_rate": float(fp / max(tn + fp, 1)),
    }


def save_dev_safety_plot(
    p_val: np.ndarray,
    y_val: np.ndarray,
    tau_r100: float,
    tau_safe: float,
    k: int,
    reg_cov: float,
    out_path: Path,
) -> None:
    """Plot Dev density distributions and Recall vs Accuracy trade-off curve."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=140)

    # Panel 1: log10 p(x) histogram for Dev Normal vs Dev Anomaly
    eps_floor = 1e-12
    logp_norm = np.log10(np.clip(p_val[y_val == 0], eps_floor, None))
    logp_anom = np.log10(np.clip(p_val[y_val == 1], eps_floor, None))
    bins = np.linspace(min(logp_norm.min(), logp_anom.min()) - 0.5, max(logp_norm.max(), logp_anom.max()) + 0.5, 45)
    axes[0].hist(logp_norm, bins=bins, alpha=0.65, density=True, color="#2b6cb0", label=f"Dev Normal (n={(y_val == 0).sum()})")
    axes[0].hist(logp_anom, bins=bins, alpha=0.65, density=True, color="#c53030", label=f"Dev Anomaly (n={(y_val == 1).sum()})")
    axes[0].axvline(np.log10(tau_r100), color="#d69e2e", linestyle="--", linewidth=2.0, label=f"FN=0 exact tau ({tau_r100:.2e})")
    axes[0].axvline(np.log10(tau_safe), color="#2f855a", linestyle="-", linewidth=2.0, label=f"1.10x safety tau ({tau_safe:.2e})")
    axes[0].set_xlabel(r"$\log_{10} p(x)$ from unmodified gmm.pred(x)")
    axes[0].set_ylabel("Density")
    axes[0].set_title(f"Dev Density Separation (Phase32, k={k}, reg={reg_cov})")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    # Panel 2: Recall vs Accuracy across candidate thresholds on Dev
    anom_desc = np.sort(p_val[y_val == 1])[::-1]
    taus = np.unique(np.concatenate([anom_desc, np.quantile(p_val, np.linspace(0.01, 0.99, 120))]))
    recalls, accs, specs = [], [], []
    for t in taus:
        m = evaluate_threshold(p_val, y_val, float(t))
        recalls.append(m["recall"])
        accs.append(m["accuracy"])
        specs.append(m["specificity"])
    axes[1].plot(recalls, accs, color="#2b6cb0", linewidth=2.0, label="Dev Accuracy")
    axes[1].plot(recalls, specs, color="#718096", linewidth=1.6, linestyle="--", label="Dev Specificity (Normal Acc)")
    m_safe = evaluate_threshold(p_val, y_val, tau_safe)
    axes[1].scatter([m_safe["recall"]], [m_safe["accuracy"]], color="#2f855a", s=70, zorder=5,
                    label=f"Selected (R=1.00, Acc={m_safe['accuracy']:.3f})")
    axes[1].set_xlabel("Anomaly Recall (Safety Target = 1.00)")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Dev Safety Recall vs Accuracy Curve")
    axes[1].set_xlim(0.75, 1.01)
    axes[1].set_ylim(0.35, 1.02)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def tune_on_dev(
    raw_h5: Path = DEFAULT_RAW_H5,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    safety_margin: float = 1.10,
    seed: int = 42,
) -> dict:
    """Tune GMM on Dev set (X_val, y_val) strictly without touching Test."""
    t_start = time.time()
    splits = np.load(splits_path)
    idx_train = splits["idx_train"].astype(np.int64)
    y_train = splits["y_train"].astype(np.int64)
    idx_val = splits["idx_val"].astype(np.int64)
    y_val = splits["y_val"].astype(np.int64)

    assert (y_train == 1).sum() == 0, "X_train must contain zero anomalies."
    assert set(np.unique(y_val)) == {0, 1}, "Dev set must contain both classes."
    assert set(idx_train.tolist()).isdisjoint(set(idx_val.tolist())), "Train/Dev index overlap!"

    with h5py.File(raw_h5, "r") as f:
        X_seq = f["X"][:]
        y_raw = f["y"][:].astype(np.int64)

    assert np.array_equal(y_raw[idx_train], y_train)
    assert np.array_equal(y_raw[idx_val], y_val)

    X_phase_all = build_phase32_features(X_seq)
    del X_seq

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_phase_all[idx_train])
    X_va = scaler.transform(X_phase_all[idx_val])
    del X_phase_all

    print("=================================================================")
    print("  Dev-Only Safety Tuning of Unmodified gmm.py (Zero Test Touch)  ")
    print("=================================================================")
    print(f"Train normal: {X_tr.shape} | Dev mixed: {X_va.shape} (Normal={(y_val == 0).sum()}, Anomaly={(y_val == 1).sum()})")

    grid_results = []
    best_record = None
    best_model = None

    for trim_pct in (98.0, 99.0):
        core_mask, maha_cutoff = compute_train_core_mask(X_tr, trim_pct=trim_pct)
        X_fit = X_tr[core_mask]
        for k in (1, 2, 3, 4, 6):
            regs = (0.005, 0.01) if k == 1 else (0.003, 0.005, 0.01, 0.02)
            for reg_cov in regs:
                model = GaussianMixtures(
                    k=k,
                    max_iter=80,
                    eps=1e-4,
                    reg_cov=reg_cov,
                    random_state=seed,
                ).fit(X_fit)
                if np.isnan(model.mu).any() or np.isnan(model.sigma).any():
                    continue

                p_val = model.pred(X_va)
                if np.isnan(p_val).any():
                    continue

                roc_auc = float(roc_auc_score(y_val, -p_val))
                pr_auc = float(average_precision_score(y_val, -p_val))

                tau_r100 = float(np.max(p_val[y_val == 1]))
                tau_safe = float(tau_r100 * safety_margin)
                m_r100 = evaluate_threshold(p_val, y_val, tau_r100)
                m_safe = evaluate_threshold(p_val, y_val, tau_safe)

                # Also record 1-miss and max-F2 points for context on Dev
                anom_desc = np.sort(p_val[y_val == 1])[::-1]
                m_fn1 = evaluate_threshold(p_val, y_val, float(anom_desc[1]))

                rec = {
                    "trim_pct": trim_pct,
                    "n_fit": int(len(X_fit)),
                    "maha_cutoff": maha_cutoff,
                    "k": k,
                    "reg_cov": reg_cov,
                    "roc_auc": roc_auc,
                    "pr_auc": pr_auc,
                    "phi_min": float(model.phi.min()),
                    "phi_max": float(model.phi.max()),
                    "fn0_exact": m_r100,
                    "fn0_safe_margin": m_safe,
                    "fn1": m_fn1,
                }
                grid_results.append(rec)

                # Selection criterion: highest accuracy at 100% recall (safety margin), tie-break PR-AUC
                score_key = (m_safe["recall"], m_safe["accuracy"], pr_auc, roc_auc)
                if best_record is None or score_key > best_record["_key"]:
                    best_record = {**rec, "_key": score_key}
                    best_model = (model, p_val, X_fit)

    assert best_record is not None and best_model is not None
    best_record.pop("_key")
    model, p_val, X_fit = best_model

    # Compute additional Dev operating points for the chosen model
    anom_desc = np.sort(p_val[y_val == 1])[::-1]
    best_f2 = None
    for t in np.unique(p_val):
        m_t = evaluate_threshold(p_val, y_val, float(t))
        if best_f2 is None or m_t["f2"] > best_f2["f2"]:
            best_f2 = m_t

    tau_r100 = best_record["fn0_exact"]["tau"]
    tau_safe = best_record["fn0_safe_margin"]["tau"]
    operating_points = {
        "fn0_safe_margin_110pct": best_record["fn0_safe_margin"],
        "fn0_exact": best_record["fn0_exact"],
        "fn1_allow1": evaluate_threshold(p_val, y_val, float(anom_desc[1])),
        "fn3_allow3": evaluate_threshold(p_val, y_val, float(anom_desc[3])),
        "max_f2": best_f2,
    }

    grid_sorted = sorted(
        grid_results,
        key=lambda r: (r["fn0_safe_margin"]["accuracy"], r["pr_auc"]),
        reverse=True,
    )
    print("\nTop 8 Dev Configurations (ranked by Safety-Margin 100%-Recall Accuracy):")
    for r in grid_sorted[:8]:
        ms = r["fn0_safe_margin"]
        me = r["fn0_exact"]
        print(
            f"  trim={r['trim_pct']:4.1f}% k={r['k']} reg={r['reg_cov']:.3f} | "
            f"ROC={r['roc_auc']:.4f} PR={r['pr_auc']:.4f} | "
            f"FN=0 Acc={me['accuracy']:.4f} (FP={me['fp']:3d}) | "
            f"Safe(1.10x) Acc={ms['accuracy']:.4f} (FP={ms['fp']:3d}, FN={ms['fn']})"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "gmm_tail674_dev_tuned_model.pkl"
    report_path = output_dir / "gmm_tail674_dev_tuning.json"
    plot_path = output_dir / "gmm_tail674_dev_safety_curve.png"

    with open(model_path, "wb") as f:
        pickle.dump(
            {
                "model": model,
                "scaler": scaler,
                "feature_mode": "phase32",
                "feature_names": PHASE32_FEATURE_NAMES,
                "k": best_record["k"],
                "reg_cov": best_record["reg_cov"],
                "trim_pct": best_record["trim_pct"],
                "maha_cutoff": best_record["maha_cutoff"],
                "seed": seed,
                "tau_r100": tau_r100,
                "tau_safe": tau_safe,
                "safety_margin": safety_margin,
                "dev_operating_points": operating_points,
            },
            f,
        )

    save_dev_safety_plot(
        p_val,
        y_val,
        tau_r100=tau_r100,
        tau_safe=tau_safe,
        k=best_record["k"],
        reg_cov=best_record["reg_cov"],
        out_path=plot_path,
    )

    report = {
        "evaluation_mode": "DEV_TUNING_ONLY (zero test access)",
        "feature_mode": "phase32",
        "num_features": len(PHASE32_FEATURE_NAMES),
        "safety_margin": safety_margin,
        "selected_config": {
            "k": best_record["k"],
            "reg_cov": best_record["reg_cov"],
            "trim_pct": best_record["trim_pct"],
            "n_fit": best_record["n_fit"],
            "seed": seed,
            "roc_auc": best_record["roc_auc"],
            "pr_auc": best_record["pr_auc"],
            "phi_min": best_record["phi_min"],
            "phi_max": best_record["phi_max"],
        },
        "operating_points_dev": operating_points,
        "top_10_configs": grid_sorted[:10],
        "runtime_sec": round(time.time() - t_start, 2),
        "artifacts": {
            "model_path": str(model_path),
            "plot_path": str(plot_path),
        },
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nSelected Model: phase32, k={best_record['k']}, reg_cov={best_record['reg_cov']}, trim={best_record['trim_pct']}%")
    print(f"Selected Safety Threshold (1.10x tau): tau_safe = {tau_safe:.6e}")
    print(
        f"Dev Safety Result: Recall={operating_points['fn0_safe_margin_110pct']['recall']:.4f}, "
        f"FN={operating_points['fn0_safe_margin_110pct']['fn']}, "
        f"FP={operating_points['fn0_safe_margin_110pct']['fp']}, "
        f"Accuracy={operating_points['fn0_safe_margin_110pct']['accuracy']:.4f}, "
        f"ROC-AUC={best_record['roc_auc']:.4f}, PR-AUC={best_record['pr_auc']:.4f}"
    )
    print(f"Saved tuned model: {model_path}")
    print(f"Saved Dev report:  {report_path}")
    print(f"Saved Dev plot:    {plot_path}")
    print("=================================================================\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Dev-only safety tuning of unmodified gmm.py on Tail 674.")
    parser.add_argument("--raw-h5", type=Path, default=DEFAULT_RAW_H5)
    parser.add_argument("--splits-path", type=Path, default=DEFAULT_SPLITS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--safety-margin", type=float, default=1.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tune_on_dev(
        raw_h5=args.raw_h5,
        splits_path=args.splits_path,
        output_dir=args.output_dir,
        safety_margin=args.safety_margin,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
