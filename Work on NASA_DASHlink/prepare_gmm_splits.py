#!/usr/bin/env python3
"""
Load, preprocess, and split Tail 674 NASA DASHlink data (674data.h5) — or a generic
tabular CSV — for Gaussian Mixture Model (GMM) Anomaly Detection (Novelty Detection).

Strict Split Policy:
    - Train (`X_train`): 70% of normal (`0`) samples only (zero anomalies), stratified
      across operational/time regimes (`YYYYQn`) so all normal behaviors are covered.
    - Validation (`X_val`, `y_val`): remaining 15% of normal + 50% of anomaly (`1`),
      stratified by anomaly subtype (`y` in {1, 2, 3}), shuffled with `random_state=42`.
    - Test (`X_test`, `y_test`): remaining 15% of normal + 50% of anomaly (`1`),
      stratified by anomaly subtype, shuffled with `random_state=42`.
    - Scaling: `StandardScaler` fit strictly on `X_train` and applied to `X_val`/`X_test`.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import compute_tabular_features

RANDOM_STATE = 42

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parent / "Data" / "processed" / "tail_674" / "674data.h5"
)
DEFAULT_OUTPUT_DIR = DEFAULT_DATASET_PATH.parent

DEFAULT_LABEL_COL = "y_binary"
DEFAULT_SUBTYPE_COL = "y"
DEFAULT_REGIME_COL = "regime"

NON_FEATURE_COLUMNS = [
    "data_instance",
    "flight_record",
    "tail",
    "date",
    "datetime",
    "dep_airport",
    "dep_runway",
    "arr_airport",
    "arr_runway",
    "known_mech_anomaly",
    "y",
    "y_binary",
    "regime",
]


def _decode_str(arr: np.ndarray) -> list[str]:
    """Decode HDF5 UTF-8 string values into Python strings."""
    return [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr]


def load_dataset_dataframe(
    dataset_path: Path,
    label_col: str = DEFAULT_LABEL_COL,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Load dataset into a tabular DataFrame alongside explicit non-feature metadata columns.

    Supports both the Tail 674 HDF5 archive (extracting the 105 flight/engine summary
    features from raw `(N, 160, 20)` sequences) and standard tabular `.csv` files.
    """
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    suffix = dataset_path.suffix.lower()
    if suffix in (".h5", ".hdf5"):
        with h5py.File(dataset_path, "r") as f:
            X_seq = f["X"][:]
            y_multi = f["y"][:].astype(np.int64)
            y_bin = f["y_binary"][:].astype(np.int64)
            dt_series = pd.Series(pd.to_datetime(_decode_str(f["metadata/datetime"][:])))

            X_tab, tab_names = compute_tabular_features(X_seq)
            df = pd.DataFrame(X_tab, columns=tab_names)
            df["data_instance"] = f["metadata/data_instance"][:].astype(np.int64)
            df["flight_record"] = f["metadata/flight_record"][:].astype(np.int64)
            df["tail"] = _decode_str(f["metadata/tail"][:])
            df["date"] = _decode_str(f["metadata/date"][:])
            df["datetime"] = dt_series.dt.strftime("%Y-%m-%dT%H:%M:%S")
            df["dep_airport"] = _decode_str(f["metadata/dep_airport"][:])
            df["dep_runway"] = _decode_str(f["metadata/dep_runway"][:])
            df["arr_airport"] = _decode_str(f["metadata/arr_airport"][:])
            df["arr_runway"] = _decode_str(f["metadata/arr_runway"][:])
            df["known_mech_anomaly"] = f["metadata/known_mech_anomaly"][:].astype(bool)
            df["y"] = y_multi
            df["y_binary"] = y_bin
            df["regime"] = dt_series.dt.to_period("Q").astype(str)
            return df, tab_names

    if suffix == ".csv":
        df = pd.read_csv(dataset_path)
        if label_col not in df.columns:
            raise ValueError(f"Label column '{label_col}' not found in {dataset_path}")
        return df, []

    raise ValueError(f"Unsupported dataset format: {dataset_path.suffix}")


def _valid_stratify_col(series: pd.Series | None, min_count: int = 2) -> pd.Series | None:
    """Return series for sklearn stratify if every stratum has >= min_count samples."""
    if series is None or series.isna().any():
        return None
    counts = series.value_counts()
    if len(counts) < 2 or (counts < min_count).any():
        return None
    return series


def split_novelty_detection_data(
    df: pd.DataFrame,
    label_col: str = DEFAULT_LABEL_COL,
    regime_col: str | None = DEFAULT_REGIME_COL,
    subtype_col: str | None = DEFAULT_SUBTYPE_COL,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split `df` into normal-only `train_df` (70% normal) and mixed `val_df` / `test_df`
    (each 15% normal + 50% anomaly, shuffled reproducibly).
    """
    labels = df[label_col].astype(int)
    if not set(labels.unique()).issuperset({0, 1}):
        raise ValueError(f"Expected both classes 0 and 1 in '{label_col}', found {sorted(labels.unique())}.")

    normal_df = df[labels == 0].copy()
    anomaly_df = df[labels == 1].copy()

    # 1. Split normal data: 70% train / 30% holdout (stratified across time regimes)
    norm_strat = _valid_stratify_col(
        normal_df[regime_col] if regime_col and regime_col in normal_df.columns else None,
        min_count=4,
    )
    train_df, normal_rem_df = train_test_split(
        normal_df,
        test_size=0.30,
        stratify=norm_strat,
        random_state=random_state,
    )

    # 2. Split remaining 30% normal equally into 15% val / 15% test
    rem_strat = _valid_stratify_col(
        normal_rem_df[regime_col] if regime_col and regime_col in normal_rem_df.columns else None,
        min_count=2,
    )
    val_norm_df, test_norm_df = train_test_split(
        normal_rem_df,
        test_size=0.50,
        stratify=rem_strat,
        random_state=random_state,
    )

    # 3. Split anomaly data equally (50% val / 50% test), stratified by anomaly subtype
    anom_strat = _valid_stratify_col(
        anomaly_df[subtype_col] if subtype_col and subtype_col in anomaly_df.columns else None,
        min_count=2,
    )
    val_anom_df, test_anom_df = train_test_split(
        anomaly_df,
        test_size=0.50,
        stratify=anom_strat,
        random_state=random_state,
    )

    # 4. Combine & shuffle validation and test splits
    val_df = pd.concat([val_norm_df, val_anom_df], axis=0).sample(
        frac=1.0, random_state=random_state
    )
    test_df = pd.concat([test_norm_df, test_anom_df], axis=0).sample(
        frac=1.0, random_state=random_state
    )
    return train_df, val_df, test_df


def extract_and_scale_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_col: str = DEFAULT_LABEL_COL,
    drop_cols: list[str] | None = None,
) -> dict:
    """Drop non-feature columns, fit StandardScaler strictly on X_train, and transform splits."""
    cols_to_drop = set(drop_cols or NON_FEATURE_COLUMNS) | {label_col}
    feature_cols = [c for c in train_df.columns if c not in cols_to_drop]
    if not feature_cols:
        raise ValueError("No feature columns left after dropping non-feature columns.")

    non_numeric = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(train_df[c])]
    if non_numeric:
        raise ValueError(f"Non-numeric feature columns remaining: {non_numeric}")

    X_train_raw = train_df[feature_cols].to_numpy(dtype=np.float64)
    X_val_raw = val_df[feature_cols].to_numpy(dtype=np.float64)
    X_test_raw = test_df[feature_cols].to_numpy(dtype=np.float64)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)
    X_test = scaler.transform(X_test_raw)

    return {
        "X_train": X_train,
        "y_train": train_df[label_col].to_numpy(dtype=np.int64),
        "X_val": X_val,
        "y_val": val_df[label_col].to_numpy(dtype=np.int64),
        "X_test": X_test,
        "y_test": test_df[label_col].to_numpy(dtype=np.int64),
        "feature_names": feature_cols,
        "scaler": scaler,
    }


def verify_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    arrays: dict,
) -> None:
    """Run strict assertions for zero contamination, class presence, disjointness, and scaling."""
    y_train = arrays["y_train"]
    y_val = arrays["y_val"]
    y_test = arrays["y_test"]
    X_train, X_val, X_test = arrays["X_train"], arrays["X_val"], arrays["X_test"]

    # 1. Zero anomalies in training set
    assert (y_train == 1).sum() == 0, f"Training set contaminated with {(y_train == 1).sum()} anomalies!"
    assert np.all(y_train == 0), "Training labels must be strictly 0."

    # 2. Both classes present in validation and test sets
    assert set(np.unique(y_val)) == {0, 1}, f"Validation set missing classes: {np.unique(y_val)}"
    assert set(np.unique(y_test)) == {0, 1}, f"Test set missing classes: {np.unique(y_test)}"

    # 3. Zero index overlap across Train, Validation, and Test
    idx_train = set(train_df.index.tolist())
    idx_val = set(val_df.index.tolist())
    idx_test = set(test_df.index.tolist())
    assert idx_train.isdisjoint(idx_val), "Index overlap between train and val!"
    assert idx_train.isdisjoint(idx_test), "Index overlap between train and test!"
    assert idx_val.isdisjoint(idx_test), "Index overlap between val and test!"

    if "data_instance" in train_df.columns:
        inst_tr = set(train_df["data_instance"].tolist())
        inst_va = set(val_df["data_instance"].tolist())
        inst_te = set(test_df["data_instance"].tolist())
        assert inst_tr.isdisjoint(inst_va) and inst_tr.isdisjoint(inst_te) and inst_va.isdisjoint(inst_te)

    # 4. Shape, finiteness, and train-only StandardScaler verification
    assert X_train.ndim == 2 and X_val.ndim == 2 and X_test.ndim == 2
    assert X_train.shape[1] == X_val.shape[1] == X_test.shape[1]
    assert np.all(np.isfinite(X_train)) and np.all(np.isfinite(X_val)) and np.all(np.isfinite(X_test))
    assert np.max(np.abs(X_train.mean(axis=0))) < 1e-10, "X_train is not zero-mean."
    assert np.allclose(X_train.std(axis=0), 1.0, atol=1e-10), "X_train is not unit-variance."


def print_split_summary(arrays: dict) -> None:
    """Print formatted summary table of sample counts, dimensions, and normal/anomaly ratios."""
    splits = [
        ("Train", arrays["X_train"], arrays["y_train"]),
        ("Validation", arrays["X_val"], arrays["y_val"]),
        ("Test", arrays["X_test"], arrays["y_test"]),
    ]
    print("\n===============================================================================")
    print("               GMM Novelty Detection Dataset Split Summary                     ")
    print("===============================================================================")
    header = f"{'Split':<12} | {'Samples':>8} | {'Features':>8} | {'Normal (0)':>10} | {'Anomaly (1)':>11} | {'Norm : Anom':>13}"
    print(header)
    print("-" * len(header))
    for name, X, y in splits:
        n_total = len(y)
        n_feat = X.shape[1]
        n_norm = int((y == 0).sum())
        n_anom = int((y == 1).sum())
        ratio = f"{n_norm / n_total * 100:5.1f}% : {n_anom / n_total * 100:4.1f}%"
        print(f"{name:<12} | {n_total:>8,} | {n_feat:>8d} | {n_norm:>10,} | {n_anom:>11,} | {ratio:>13}")
    print("===============================================================================\n")


def save_gmm_artifacts(
    output_dir: Path,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    arrays: dict,
) -> tuple[Path, Path]:
    """Persist split arrays (.npz) and fitted StandardScaler (.pkl) to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    splits_path = output_dir / "674_gmm_splits.npz"
    scaler_path = output_dir / "674_gmm_scaler.pkl"

    payload = {
        "X_train": arrays["X_train"],
        "y_train": arrays["y_train"],
        "X_val": arrays["X_val"],
        "y_val": arrays["y_val"],
        "X_test": arrays["X_test"],
        "y_test": arrays["y_test"],
        "idx_train": train_df.index.to_numpy(dtype=np.int64),
        "idx_val": val_df.index.to_numpy(dtype=np.int64),
        "idx_test": test_df.index.to_numpy(dtype=np.int64),
        "feature_names": np.asarray(arrays["feature_names"]),
    }

    np.savez_compressed(splits_path, **payload)
    with open(scaler_path, "wb") as f:
        pickle.dump(arrays["scaler"], f)

    return splits_path, scaler_path


def prepare_gmm_dataset(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    label_col: str = DEFAULT_LABEL_COL,
    drop_cols: list[str] | None = None,
    output_dir: Path | None = DEFAULT_OUTPUT_DIR,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    End-to-end pipeline returning `(X_train, X_val, y_val, X_test, y_test)` ready for
    `GaussianMixtures.fit(X_train)` and `GaussianMixtures.pred(X)`.
    """
    df, _ = load_dataset_dataframe(dataset_path=dataset_path, label_col=label_col)
    train_df, val_df, test_df = split_novelty_detection_data(
        df=df,
        label_col=label_col,
        random_state=random_state,
    )
    arrays = extract_and_scale_features(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        label_col=label_col,
        drop_cols=drop_cols,
    )
    verify_splits(train_df=train_df, val_df=val_df, test_df=test_df, arrays=arrays)
    print_split_summary(arrays)

    if output_dir is not None:
        splits_path, scaler_path = save_gmm_artifacts(
            output_dir=output_dir,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            arrays=arrays,
        )
        print(f"Saved splits to: {splits_path}")
        print(f"Saved scaler to: {scaler_path}")

    return (
        arrays["X_train"],
        arrays["X_val"],
        arrays["y_val"],
        arrays["X_test"],
        arrays["y_test"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare leakage-free GMM novelty detection splits.")
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--label-col", type=str, default=DEFAULT_LABEL_COL)
    parser.add_argument("--drop-cols", nargs="*", default=None, help="Non-feature columns to drop")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    prepare_gmm_dataset(
        dataset_path=args.dataset_path,
        label_col=args.label_col,
        drop_cols=args.drop_cols,
        output_dir=args.output_dir,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
