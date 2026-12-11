#!/usr/bin/env python3
"""
Build single-aircraft dataset 674data.h5 (Tail 674 from NASA DASHlink Project 85)
in raw physical units, then split it chronologically at day boundaries into
80% / 15% / 5% (8 : 1.5 : 0.5) leakage-free HDF5 files:
    - 674data.h5        (raw unscaled 3D sequences, labels, metadata)
    - 674data_train.h5  (earliest ~80%, standardized strictly on train healthy)
    - 674data_dev.h5    (middle ~15%, standardized using train healthy scaler)
    - 674data_test.h5   (latest ~5%, standardized using train healthy scaler)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import (
    CLASS_NAMES,
    FEATURE_NAMES,
    KNOWN_ENGINE_ANOMALY_RECORDS,
    PROPULSION_AERO_INDICES,
    compute_tabular_features,
    fit_standard_scaler,
    save_split_h5,
    standardize_to_float32,
    verify_split_files,
    write_utf8_dataset,
)


def _decode_str_array(values: np.ndarray) -> list[str]:
    """Decode HDF5 UTF-8 byte/object string datasets into Python strings."""
    return [v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in values]


def _compression_kwargs(compression: str | None) -> tuple[str | None, dict]:
    """Normalize HDF5 compression arguments matching preprocess.py."""
    comp = None if compression in (None, "none") else compression
    kwargs = {"compression": comp} if comp else {}
    if comp == "gzip":
        kwargs["compression_opts"] = 1
    return comp, kwargs


def _snap_day_boundary(dates: np.ndarray, target_idx: int) -> int:
    """Snap an integer split index to the closest chronological YYYYMMDD day boundary."""
    boundary_date = dates[target_idx]
    before_idx = int(np.searchsorted(dates, boundary_date, side="left"))
    after_idx = int(np.searchsorted(dates, boundary_date, side="right"))

    candidates = [idx for idx in (before_idx, after_idx) if 0 < idx < len(dates)]
    if not candidates:
        raise ValueError(f"Cannot find valid day boundary near index {target_idx}.")
    return min(candidates, key=lambda idx: abs(idx - target_idx))


def compute_chronological_day_splits(
    dates: np.ndarray,
    train_ratio: float = 0.80,
    dev_ratio: float = 0.15,
    test_ratio: float = 0.05,
) -> dict[str, np.ndarray]:
    """
    Split chronologically ordered flights into train / dev / test snapped to day boundaries
    so no same-day flights from the aircraft are shared across splits.
    """
    if not np.isclose(train_ratio + dev_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("Split ratios must sum to 1.0.")

    n = len(dates)
    cut1 = _snap_day_boundary(dates, int(round(train_ratio * n)))
    cut2 = _snap_day_boundary(dates, int(round((train_ratio + dev_ratio) * n)))
    if not (0 < cut1 < cut2 < n):
        raise ValueError(f"Invalid day boundaries: cut1={cut1}, cut2={cut2}, n={n}")

    return {
        "train": np.arange(0, cut1, dtype=np.int32),
        "dev": np.arange(cut1, cut2, dtype=np.int32),
        "test": np.arange(cut2, n, dtype=np.int32),
    }


def build_raw_tail_h5(
    tail: str,
    data_dir: Path,
    raw_h5_path: Path,
    compression: str | None = "gzip",
) -> Path:
    """Extract all flights for one aircraft tail, sort chronologically, and save raw HDF5."""
    npz_path = data_dir / "DASHlink_full_fourclass_raw_comp.npz"
    meta_path = data_dir / "metadata" / "DASHlink_full_fourclass_raw_meta.csv"

    npz = np.load(npz_path)
    X_all = npz["data"]
    y_all = npz["label"].astype(np.int32)
    meta_df = pd.read_csv(meta_path)

    assert len(X_all) == len(y_all) == len(meta_df), "Length mismatch between NPZ and metadata CSV."
    assert np.array_equal(y_all, meta_df["label"].values), "Label mismatch between NPZ and metadata CSV."

    fr_str = meta_df["flight_record"].astype(str)
    meta_df["tail"] = fr_str.str[:3]
    meta_df["date"] = fr_str.str[3:11]
    meta_df["dt"] = pd.to_datetime(fr_str.str[3:], format="%Y%m%d%H%M")

    tail_df = meta_df[meta_df["tail"] == tail].sort_values(
        ["dt", "data_instance"], kind="mergesort"
    ).reset_index(drop=True)
    if tail_df.empty:
        raise ValueError(f"No records found for tail '{tail}'.")

    sel_idx = tail_df["data_instance"].to_numpy(dtype=np.int64)
    X_tail = X_all[sel_idx]
    # Merge raw anomaly classes {1, 2, 3} into binary label 1 (0 = Nominal, 1 = Anomaly)
    y_tail = (y_all[sel_idx] > 0).astype(np.int32)
    del X_all, npz

    assert np.all(np.isfinite(X_tail)), f"Tail {tail} telemetry contains NaN or Inf."
    known_mech = tail_df["flight_record"].isin(KNOWN_ENGINE_ANOMALY_RECORDS).to_numpy(dtype=bool)
    dt_iso = tail_df["dt"].dt.strftime("%Y-%m-%dT%H:%M:%S").tolist()

    raw_h5_path.parent.mkdir(parents=True, exist_ok=True)
    _, comp_kwargs = _compression_kwargs(compression)

    with h5py.File(raw_h5_path, "w") as f:
        f.attrs["dataset"] = f"NASA DASHlink Project 85 - Tail {tail} (BAe 146 / Avro RJ85)"
        f.attrs["tail"] = tail
        f.attrs["num_flights"] = len(tail_df)
        f.attrs["timesteps"] = X_tail.shape[1]
        f.attrs["num_channels"] = X_tail.shape[2]
        f.attrs["class_names"] = ["Nominal", "Anomaly"]
        f.attrs["label_policy"] = "Binary: 0 = Nominal, 1 = Anomaly (raw classes 1, 2, 3 merged)"
        f.attrs["ordering"] = "Chronological by flight_record timestamp (YYYYMMDDHHMM)"
        f.attrs["date_range"] = f"{dt_iso[0]} to {dt_iso[-1]}"
        f.attrs["scaling_policy"] = "None (raw physical units from DASHlink_full_fourclass_raw_comp.npz)"

        seq_chunk = (min(128, len(X_tail)), X_tail.shape[1], X_tail.shape[2])
        f.create_dataset("X", data=X_tail, dtype=np.float64, chunks=seq_chunk, **comp_kwargs)
        f.create_dataset("y", data=y_tail, dtype=np.int32)
        f.create_dataset("y_binary", data=y_tail, dtype=np.int32)
        f.create_dataset("propulsion_aero_indices", data=PROPULSION_AERO_INDICES, dtype=np.int32)
        write_utf8_dataset(f, "feature_names", FEATURE_NAMES)

        meta_grp = f.create_group("metadata")
        meta_grp.create_dataset("data_instance", data=tail_df["data_instance"].to_numpy(dtype=np.int32))
        meta_grp.create_dataset("flight_record", data=tail_df["flight_record"].to_numpy(dtype=np.int64))
        meta_grp.create_dataset("known_mech_anomaly", data=known_mech, dtype=bool)
        write_utf8_dataset(meta_grp, "tail", tail_df["tail"].astype(str).tolist())
        write_utf8_dataset(meta_grp, "date", tail_df["date"].astype(str).tolist())
        write_utf8_dataset(meta_grp, "datetime", dt_iso)
        write_utf8_dataset(meta_grp, "dep_airport", tail_df["departure_airport"].astype(str).tolist())
        write_utf8_dataset(meta_grp, "dep_runway", tail_df["departure_runway"].astype(str).tolist())
        write_utf8_dataset(meta_grp, "arr_airport", tail_df["arrival_airport"].astype(str).tolist())
        write_utf8_dataset(meta_grp, "arr_runway", tail_df["arrival_runway"].astype(str).tolist())

    return raw_h5_path


def _load_raw_tail_h5(raw_h5_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Load raw sequences, labels, known anomaly mask, and metadata table from 674data.h5."""
    with h5py.File(raw_h5_path, "r") as f:
        X_raw = f["X"][:]
        y_raw = f["y"][:].astype(np.int32)
        known_mech = f["metadata/known_mech_anomaly"][:].astype(bool)
        meta_df = pd.DataFrame({
            "data_instance": f["metadata/data_instance"][:].astype(np.int32),
            "flight_record": f["metadata/flight_record"][:].astype(np.int64),
            "tail": _decode_str_array(f["metadata/tail"][:]),
            "date": _decode_str_array(f["metadata/date"][:]),
            "datetime": _decode_str_array(f["metadata/datetime"][:]),
            "departure_airport": _decode_str_array(f["metadata/dep_airport"][:]),
            "departure_runway": _decode_str_array(f["metadata/dep_runway"][:]),
            "arrival_airport": _decode_str_array(f["metadata/arr_airport"][:]),
            "arrival_runway": _decode_str_array(f["metadata/arr_runway"][:]),
        })
    return X_raw, y_raw, known_mech, meta_df


def _augment_split_h5(
    split_path: Path,
    tail: str,
    raw_filename: str,
    split_desc: str,
    meta_sub: pd.DataFrame,
) -> None:
    """Update root split metadata attributes and preserve extra runway/date fields."""
    with h5py.File(split_path, "a") as f:
        f.attrs["dataset"] = f"NASA DASHlink Project 85 - Tail {tail} (BAe 146 / Avro RJ85)"
        f.attrs["tail"] = tail
        f.attrs["split_ratios"] = split_desc
        f.attrs["source_file"] = raw_filename
        f.attrs["date_range"] = f"{meta_sub['datetime'].iloc[0]} to {meta_sub['datetime'].iloc[-1]}"

        meta_grp = f["metadata"]
        write_utf8_dataset(meta_grp, "date", meta_sub["date"].tolist())
        write_utf8_dataset(meta_grp, "datetime", meta_sub["datetime"].tolist())
        write_utf8_dataset(meta_grp, "dep_runway", meta_sub["departure_runway"].tolist())
        write_utf8_dataset(meta_grp, "arr_runway", meta_sub["arrival_runway"].tolist())


def verify_tail_outputs(
    raw_h5_path: Path,
    split_paths: dict[str, Path],
    expected_counts: dict[str, int],
    tail: str,
) -> None:
    """Validate raw HDF5, preprocess.py QA gates, chronological day separation, and round-trip scaling."""
    verify_split_files(split_paths, expected_counts)

    with h5py.File(raw_h5_path, "r") as fr:
        X_raw = fr["X"][:]
        raw_instances = fr["metadata/data_instance"][:]
        raw_tails = set(_decode_str_array(fr["metadata/tail"][:]))
        raw_dt = _decode_str_array(fr["metadata/datetime"][:])
        assert raw_tails == {tail}, f"Unexpected tails in {raw_h5_path}: {raw_tails}"
        assert raw_dt == sorted(raw_dt), "674data.h5 is not chronologically ordered."

    raw_pos_by_instance = {int(inst): pos for pos, inst in enumerate(raw_instances)}
    split_dates: dict[str, list[str]] = {}

    for split_name, path in split_paths.items():
        with h5py.File(path, "r") as fs:
            tails = set(_decode_str_array(fs["metadata/tail"][:]))
            assert tails == {tail}, f"Unexpected tails in {path.name}: {tails}"

            dates = _decode_str_array(fs["metadata/date"][:])
            assert dates == sorted(dates), f"{path.name} dates are not non-decreasing."
            split_dates[split_name] = dates

            insts = fs["metadata/data_instance"][:].tolist()
            raw_rows = np.array([raw_pos_by_instance[int(i)] for i in insts], dtype=np.int64)

            seq_mean = fs["scaler/mean"][:]
            seq_std = fs["scaler/std"][:]
            X_unscaled = fs["X"][:].astype(np.float64) * seq_std + seq_mean
            max_err = float(np.max(np.abs(X_unscaled - X_raw[raw_rows])))
            assert max_err < 1e-2, f"Unscaled round-trip drift in {path.name}: {max_err}"

    assert max(split_dates["train"]) < min(split_dates["dev"]), "Train/dev day boundary overlap."
    assert max(split_dates["dev"]) < min(split_dates["test"]), "Dev/test day boundary overlap."


def run_tail_pipeline(
    tail: str,
    data_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.80,
    dev_ratio: float = 0.15,
    test_ratio: float = 0.05,
    compression: str | None = "gzip",
    raw_only: bool = True,
) -> None:
    """Create binary <tail>data.h5 and optionally split chronologically into train/dev/test HDF5 files."""
    t_start = time.time()
    raw_h5_path = output_dir / f"{tail}data.h5"

    print("=================================================================")
    print(f"  Building Tail {tail} Binary Raw Dataset (0=Nominal, 1=Anomaly) ")
    print("=================================================================")
    build_raw_tail_h5(tail=tail, data_dir=data_dir, raw_h5_path=raw_h5_path, compression=compression)
    raw_mb = raw_h5_path.stat().st_size / (1024 * 1024)
    print(f"Wrote raw dataset: {raw_h5_path} ({raw_mb:.2f} MB)")

    X_raw, y_raw, known_mech, meta_df = _load_raw_tail_h5(raw_h5_path)
    counts_all = np.bincount(y_raw, minlength=2)
    print(f"Total flights: {len(y_raw):,} | Nominal (0): {counts_all[0]:,} | Anomaly (1): {counts_all[1]:,}")
    if raw_only:
        print(f"Completed in {time.time() - t_start:.2f}s.\n=================================================================\n")
        return
    split_idx = compute_chronological_day_splits(
        meta_df["date"].to_numpy(),
        train_ratio=train_ratio,
        dev_ratio=dev_ratio,
        test_ratio=test_ratio,
    )
    idx_tr, idx_dv, idx_te = split_idx["train"], split_idx["dev"], split_idx["test"]

    labels = {"train": y_raw[idx_tr], "dev": y_raw[idx_dv], "test": y_raw[idx_te]}
    healthy_mask_tr = (labels["train"] == 0) & (~known_mech[idx_tr])

    print("\n[Chronological Day-Boundary Split Summary]")
    for name in ("train", "dev", "test"):
        idx = split_idx[name]
        sub_meta = meta_df.iloc[idx]
        counts = np.bincount(labels[name], minlength=4)
        pct = len(idx) / len(X_raw) * 100.0
        print(
            f"  {name:5s}: {len(idx):4d} flights ({pct:5.2f}%) | "
            f"{sub_meta['date'].iloc[0]}..{sub_meta['date'].iloc[-1]} | "
            f"Class counts (0..3): {counts.tolist()}"
        )

    X_tab_raw, tab_feature_names = compute_tabular_features(X_raw)
    tab_tr_raw, tab_dv_raw, tab_te_raw = X_tab_raw[idx_tr], X_tab_raw[idx_dv], X_tab_raw[idx_te]
    tab_mean, tab_std = fit_standard_scaler(tab_tr_raw[healthy_mask_tr], reduce_axes=(0,))
    tab_splits = {
        "train": standardize_to_float32(tab_tr_raw, tab_mean, tab_std),
        "dev": standardize_to_float32(tab_dv_raw, tab_mean, tab_std),
        "test": standardize_to_float32(tab_te_raw, tab_mean, tab_std),
    }

    X_tr_raw, X_dv_raw, X_te_raw = X_raw[idx_tr], X_raw[idx_dv], X_raw[idx_te]
    seq_mean, seq_std = fit_standard_scaler(X_tr_raw[healthy_mask_tr], reduce_axes=(0, 1))
    seq_splits = {
        "train": standardize_to_float32(X_tr_raw, seq_mean, seq_std),
        "dev": standardize_to_float32(X_dv_raw, seq_mean, seq_std),
        "test": standardize_to_float32(X_te_raw, seq_mean, seq_std),
    }

    scaler_params = {
        "seq_mean": seq_mean,
        "seq_std": seq_std,
        "tab_mean": tab_mean,
        "tab_std": tab_std,
        "tabular_feature_names": tab_feature_names,
    }

    comp, comp_kwargs = _compression_kwargs(compression)
    comp_opts = comp_kwargs.get("compression_opts")
    split_paths = {s: output_dir / f"{tail}data_{s}.h5" for s in ("train", "dev", "test")}
    split_desc = f"{train_ratio*100:.0f}% train / {dev_ratio*100:.0f}% dev / {test_ratio*100:.0f}% test (chronological day-boundary)"

    print(f"\nWriting split HDF5 files to {output_dir} (compression={comp})...")
    for s in ("train", "dev", "test"):
        idx = split_idx[s]
        meta_sub = meta_df.iloc[idx]
        save_split_h5(
            output_path=split_paths[s],
            split_name=s,
            X_seq=seq_splits[s],
            X_tab=tab_splits[s],
            y=labels[s],
            meta_sub=meta_sub,
            indices=meta_sub["data_instance"].to_numpy(dtype=np.int32),
            known_mech_sub=known_mech[idx],
            scaler_params=scaler_params,
            X_seq_healthy=seq_splits["train"][healthy_mask_tr] if s == "train" else None,
            X_tab_healthy=tab_splits["train"][healthy_mask_tr] if s == "train" else None,
            healthy_mask=healthy_mask_tr if s == "train" else None,
            compression=comp,
            compression_opts=comp_opts,
            seed=42,
        )
        _augment_split_h5(
            split_path=split_paths[s],
            tail=tail,
            raw_filename=raw_h5_path.name,
            split_desc=split_desc,
            meta_sub=meta_sub,
        )
        mb = split_paths[s].stat().st_size / (1024 * 1024)
        print(f"  - {split_paths[s].name:18s}: {mb:6.2f} MB")

    verify_tail_outputs(
        raw_h5_path=raw_h5_path,
        split_paths=split_paths,
        expected_counts={
            "train": len(idx_tr),
            "dev": len(idx_dv),
            "test": len(idx_te),
            "train_healthy": int(healthy_mask_tr.sum()),
        },
        tail=tail,
    )
    print(f"\nAll QA checks PASSED in {time.time() - t_start:.2f}s.")
    print("=================================================================\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build single-tail raw HDF5 and 8/1.5/0.5 chronological splits.")
    parser.add_argument("--tail", type=str, default="674", help="3-digit aircraft tail ID (default: 674)")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory with raw DASHlink NPZ and metadata/")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for tail HDF5 files")
    parser.add_argument("--train-ratio", type=float, default=0.80, help="Train split ratio (default: 0.80)")
    parser.add_argument("--dev-ratio", type=float, default=0.15, help="Dev split ratio (default: 0.15)")
    parser.add_argument("--test-ratio", type=float, default=0.05, help="Test split ratio (default: 0.05)")
    parser.add_argument("--compression", type=str, default="gzip", choices=["gzip", "lzf", "none"])
    parser.add_argument("--with-splits", action="store_true", help="Also write 8/1.5/0.5 chronological HDF5 splits")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    data_dir = Path(args.data_dir) if args.data_dir else base_dir / "Data"
    output_dir = Path(args.output_dir) if args.output_dir else data_dir / "processed" / f"tail_{args.tail}"

    run_tail_pipeline(
        tail=args.tail,
        data_dir=data_dir,
        output_dir=output_dir,
        train_ratio=args.train_ratio,
        dev_ratio=args.dev_ratio,
        test_ratio=args.test_ratio,
        compression=args.compression,
        raw_only=not args.with_splits,
    )


if __name__ == "__main__":
    main()
