#!/usr/bin/env python3
"""
Preprocess NASA DASHlink Project 85 (Commercial Regional Jet BAe 146 / Avro RJ85)
4-class approach telemetry into a leakage-free, stratified 70/20/10 HDF5 dataset.

Workflow:
1. Load raw (99837, 160, 20) telemetry array, labels, and flight metadata CSV.
2. Stratify into 70% train (69,885), 20% dev (19,968), and 10% test (9,984) splits.
3. Exclude confirmed mechanical engine failures (Known_Anomalies.pdf) from the
   healthy nominal training pool (Class 0).
4. Compute 3D sequence StandardScaler statistics strictly on healthy training flights
   and transform train, dev, and test splits into float32 tensors.
5. Extract 105 domain-engineered 2D tabular summary features per flight (mean, std,
   min, max, temporal slope + glideslope/localizer RMS, airspeed delta, flap timing,
   throttle range) and standardize strictly on healthy training flights.
6. Export everything with metadata, class mappings, and scaler parameters to an HDF5 file.
"""

import argparse
from pathlib import Path
import time
import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


FEATURE_NAMES = [
    "AILERON_LH",            # 0: Left Aileron Position (deg)
    "AILERON_RH",            # 1: Right Aileron Position (deg)
    "ANGLE_OF_ATTACK",       # 2: Corrected Angle of Attack (deg)
    "BARO_ALTITUDE",         # 3: Baro Correct Altitude LSP (ft)
    "COMPUTED_AIRSPEED",     # 4: Computed Airspeed LSP (kts)
    "SELECTED_COURSE",       # 5: Selected Course (deg)
    "DRIFT_ANGLE",           # 6: Drift Angle (deg)
    "ELEVATOR_LEFT",         # 7: Elevator Position Left (deg)
    "TE_FLAP_POSITION",      # 8: Trailing Edge Flap Position (discrete)
    "GLIDESLOPE_DEVIATION",  # 9: Glideslope Deviation (%)
    "SELECTED_HEADING",      # 10: Selected Heading (deg)
    "LOCALIZER_DEVIATION",   # 11: Localizer Deviation (%)
    "CORE_SPEED_AVG",        # 12: Core Speed Avg LP Compressor (% of max)
    "TOTAL_PRESSURE",        # 13: Total Pressure LSP (mbar)
    "PITCH_ANGLE",           # 14: Pitch Angle LSP (deg)
    "ROLL_ANGLE",            # 15: Roll Angle LSP (deg)
    "RUDDER_POSITION",       # 16: Rudder Position (deg)
    "TRUE_HEADING",          # 17: True Heading LSP (deg)
    "VERT_ACCELERATION",     # 18: Vertical Acceleration (g)
    "WIND_SPEED",            # 19: Wind Speed (kts)
]

CLASS_NAMES = ["Nominal", "Speed High", "Path High", "Flaps Late"]

# Core engine & aerodynamic power subset indices (excludes secondary navigation angles)
PROPULSION_AERO_INDICES = np.array([2, 3, 4, 8, 9, 12, 13, 14, 18, 19], dtype=np.int32)

# Verified mechanical engine failures documented in Known_Anomalies.pdf
KNOWN_ENGINE_ANOMALY_RECORDS = {
    660200204172034, 661200205310644, 661200207170742,
    668200205300414, 670200303221115, 670200312232037,
    681200303120524, 656200206031558, 658200204081423,
}


def compute_stratified_splits(
    labels: np.ndarray,
    train_ratio: float = 0.70,
    dev_ratio: float = 0.20,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Return stratified index arrays for train, dev, and test splits."""
    if not np.isclose(train_ratio + dev_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("Split ratios must sum to 1.0.")

    indices = np.arange(len(labels), dtype=np.int32)
    holdout_ratio = dev_ratio + test_ratio
    idx_train, idx_temp, _, y_temp = train_test_split(
        indices, labels, test_size=holdout_ratio, stratify=labels, random_state=seed
    )

    test_fraction_of_temp = test_ratio / holdout_ratio
    idx_dev, idx_test = train_test_split(
        idx_temp, test_size=test_fraction_of_temp, stratify=y_temp, random_state=seed
    )

    return {
        "train": np.sort(idx_train),
        "dev": np.sort(idx_dev),
        "test": np.sort(idx_test),
    }


def compute_tabular_features(X: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """
    Extract 105 statistical and domain-specific flight/engine features from (N, 160, 20).
    Computed in float64 from raw physical units prior to healthy-fit standardization.
    """
    n_steps = X.shape[1]
    t = np.arange(n_steps, dtype=np.float64)
    t_centered = t - t.mean()
    slope_weights = t_centered / np.sum(t_centered ** 2)

    feat_mean = X.mean(axis=1)
    feat_std = X.std(axis=1)
    feat_min = X.min(axis=1)
    feat_max = X.max(axis=1)
    feat_slope = np.tensordot(X, slope_weights, axes=([1], [0]))

    # Domain-engineered features targeting operational & propulsion behavior
    glideslope_rms = np.sqrt(np.mean(X[:, :, 9] ** 2, axis=1, keepdims=True))
    localizer_rms = np.sqrt(np.mean(X[:, :, 11] ** 2, axis=1, keepdims=True))
    airspeed_delta = (X[:, -1, 4] - X[:, 0, 4])[:, None]

    # Normalized point in time when flaps reach >= 90% of flight's maximum extension
    flaps = X[:, :, 8]
    raw_flap_max = flaps.max(axis=1, keepdims=True)
    flap_max = np.maximum(raw_flap_max, 1e-6)
    deploy_idx = np.argmax(flaps >= 0.9 * flap_max, axis=1).astype(np.float64)
    flap_deploy_time_frac = np.where(
        raw_flap_max[:, 0] < 1.0, 1.0, deploy_idx / float(n_steps)
    )[:, None]

    core_speed_range = (X[:, :, 12].max(axis=1) - X[:, :, 12].min(axis=1))[:, None]

    tabular = np.hstack([
        feat_mean,
        feat_std,
        feat_min,
        feat_max,
        feat_slope,
        glideslope_rms,
        localizer_rms,
        airspeed_delta,
        flap_deploy_time_frac,
        core_speed_range,
    ])

    names = (
        [f"{name}_mean" for name in FEATURE_NAMES]
        + [f"{name}_std" for name in FEATURE_NAMES]
        + [f"{name}_min" for name in FEATURE_NAMES]
        + [f"{name}_max" for name in FEATURE_NAMES]
        + [f"{name}_slope" for name in FEATURE_NAMES]
        + [
            "glideslope_rms",
            "localizer_rms",
            "airspeed_delta",
            "flap_deploy_time_frac",
            "core_speed_range",
        ]
    )
    return tabular, names


def fit_standard_scaler(X_healthy: np.ndarray, reduce_axes: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Fit mean and std strictly on healthy nominal training data."""
    mean = np.mean(X_healthy, axis=reduce_axes, dtype=np.float64)
    std = np.std(X_healthy, axis=reduce_axes, dtype=np.float64)
    std = np.where(std < 1e-6, 1.0, std)
    return mean, std


def standardize_to_float32(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply standard scaling and cast to float32."""
    return ((X - mean) / std).astype(np.float32)


def write_utf8_dataset(group: h5py.Group, name: str, values: list[str] | np.ndarray) -> None:
    """Write a variable-length UTF-8 string dataset into an HDF5 group."""
    dt = h5py.string_dtype(encoding="utf-8")
    arr = np.asarray(values, dtype=object)
    group.create_dataset(name, data=arr, dtype=dt)


def save_split_h5(
    output_path: Path,
    split_name: str,
    X_seq: np.ndarray,
    X_tab: np.ndarray,
    y: np.ndarray,
    meta_sub: pd.DataFrame,
    indices: np.ndarray,
    known_mech_sub: np.ndarray,
    scaler_params: dict[str, np.ndarray | list[str]],
    X_seq_healthy: np.ndarray | None = None,
    X_tab_healthy: np.ndarray | None = None,
    healthy_mask: np.ndarray | None = None,
    compression: str | None = "gzip",
    compression_opts: int | None = 1,
    seed: int = 42,
) -> None:
    """Serialize one dataset split (train, dev, or test) into a self-contained HDF5 file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    comp_kwargs = {"compression": compression} if compression else {}
    if compression == "gzip" and compression_opts is not None:
        comp_kwargs["compression_opts"] = compression_opts

    with h5py.File(output_path, "w") as f:
        f.attrs["dataset"] = "NASA DASHlink Project 85 (BAe 146 / Avro RJ85 Commercial Regional Jet)"
        f.attrs["split"] = split_name
        f.attrs["split_ratios"] = "70% train / 20% dev / 10% test (stratified)"
        f.attrs["seed"] = seed
        f.attrs["timesteps"] = 160
        f.attrs["num_channels"] = 20
        f.attrs["class_names"] = CLASS_NAMES
        f.attrs["scaling_policy"] = (
            "StandardScaler fit strictly on Class 0 nominal train flights (excluding known mechanical failures)"
        )

        seq_chunk = (128, 160, 20)
        f.create_dataset("X", data=X_seq, chunks=seq_chunk, **comp_kwargs)
        f.create_dataset("y", data=y, dtype=np.int32)
        f.create_dataset("y_binary", data=(y > 0).astype(np.int32), dtype=np.int32)
        if X_seq_healthy is not None:
            f.create_dataset("X_healthy", data=X_seq_healthy, chunks=seq_chunk, **comp_kwargs)

        tab_grp = f.create_group("tabular")
        tab_grp.create_dataset("X", data=X_tab, dtype=np.float32, **comp_kwargs)
        if X_tab_healthy is not None:
            tab_grp.create_dataset("X_healthy", data=X_tab_healthy, dtype=np.float32, **comp_kwargs)
        write_utf8_dataset(tab_grp, "feature_names", scaler_params["tabular_feature_names"])

        sc_grp = f.create_group("scaler")
        sc_grp.create_dataset("mean", data=scaler_params["seq_mean"], dtype=np.float64)
        sc_grp.create_dataset("std", data=scaler_params["seq_std"], dtype=np.float64)
        sc_grp.create_dataset("propulsion_aero_indices", data=PROPULSION_AERO_INDICES, dtype=np.int32)
        sc_grp.create_dataset("tabular_mean", data=scaler_params["tab_mean"], dtype=np.float64)
        sc_grp.create_dataset("tabular_std", data=scaler_params["tab_std"], dtype=np.float64)
        write_utf8_dataset(sc_grp, "feature_names", FEATURE_NAMES)

        meta_grp = f.create_group("metadata")
        meta_grp.create_dataset("data_instance", data=indices, dtype=np.int32)
        meta_grp.create_dataset("flight_record", data=meta_sub["flight_record"].values, dtype=np.int64)
        meta_grp.create_dataset("known_mech_anomaly", data=known_mech_sub, dtype=bool)
        if healthy_mask is not None:
            meta_grp.create_dataset("healthy_mask", data=healthy_mask, dtype=bool)
        tails = meta_sub["flight_record"].astype(str).str[:3].tolist()
        write_utf8_dataset(meta_grp, "tail", tails)
        write_utf8_dataset(meta_grp, "dep_airport", meta_sub["departure_airport"].astype(str).tolist())
        write_utf8_dataset(meta_grp, "arr_airport", meta_sub["arrival_airport"].astype(str).tolist())


def verify_split_files(
    split_paths: dict[str, Path],
    expected_counts: dict[str, int],
) -> None:
    """Run automated QA validation gates across train.h5, dev.h5, and test.h5."""
    seen_indices: dict[str, set[int]] = {}
    for split, path in split_paths.items():
        with h5py.File(path, "r") as f:
            n_expected = expected_counts[split]
            assert f["X"].shape == (n_expected, 160, 20), f"{split} X shape mismatch"
            assert len(f["y"]) == n_expected and len(f["y_binary"]) == n_expected
            assert f["tabular/X"].shape == (n_expected, 105)

            # Check finiteness chunk-by-chunk for memory safety
            ds_x = f["X"]
            for start in range(0, ds_x.shape[0], 10000):
                assert np.all(np.isfinite(ds_x[start : start + 10000])), f"Non-finite in {split}/X"

            t_arr = f["tabular/X"][:]
            assert np.all(np.isfinite(t_arr)), f"Non-finite in {split}/tabular/X"

            if split == "train":
                arr_h = f["X_healthy"][:]
                assert arr_h.shape == (expected_counts["train_healthy"], 160, 20)
                assert np.all(np.isfinite(arr_h)), "Non-finite in train/X_healthy"
                h_mean = np.max(np.abs(arr_h.mean(axis=(0, 1), dtype=np.float64)))
                h_stds = arr_h.std(axis=(0, 1), dtype=np.float64)
                assert h_mean < 1e-6, f"Healthy mean drift: {h_mean}"
                assert np.all((h_stds > 0.9999) & (h_stds < 1.0001)), (
                    f"Healthy std outside tolerance: [{h_stds.min()}, {h_stds.max()}]"
                )

                t_h = f["tabular/X_healthy"][:]
                assert t_h.shape == (expected_counts["train_healthy"], 105)
                assert np.all(np.isfinite(t_h))
                th_mean = np.max(np.abs(t_h.mean(axis=0, dtype=np.float64)))
                th_stds = t_h.std(axis=0, dtype=np.float64)
                assert th_mean < 1e-5, f"Tabular healthy mean drift: {th_mean}"
                assert np.all((th_stds > 0.999) & (th_stds < 1.001)), (
                    f"Tabular healthy std outside tolerance: [{th_stds.min()}, {th_stds.max()}]"
                )

            seen_indices[split] = set(f["metadata/data_instance"][:].tolist())

    # Split disjointness verification across the 3 files
    tr, dv, te = seen_indices["train"], seen_indices["dev"], seen_indices["test"]
    assert tr.isdisjoint(dv) and tr.isdisjoint(te) and dv.isdisjoint(te)
    assert len(tr) + len(dv) + len(te) == (
        expected_counts["train"] + expected_counts["dev"] + expected_counts["test"]
    )


def run_preprocessing(
    data_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.70,
    dev_ratio: float = 0.20,
    test_ratio: float = 0.10,
    compression: str | None = "gzip",
    seed: int = 42,
) -> None:
    """Execute end-to-end NASA DASHlink preprocessing and write train.h5, dev.h5, test.h5."""
    t_start = time.time()
    npz_path = data_dir / "DASHlink_full_fourclass_raw_comp.npz"
    meta_path = data_dir / "metadata" / "DASHlink_full_fourclass_raw_meta.csv"

    print("=================================================================")
    print("  Preprocessing NASA DASHlink Project 85 (3-File 70/20/10 HDF5) ")
    print("=================================================================")
    print(f"Loading telemetry archive: {npz_path}")
    npz = np.load(npz_path)
    X_raw = npz["data"]
    y_raw = npz["label"].astype(np.int32)
    meta_df = pd.read_csv(meta_path)

    assert len(X_raw) == len(y_raw) == len(meta_df), "Length mismatch between data, labels, and metadata!"
    assert np.array_equal(y_raw, meta_df["label"].values), "Label mismatch between NPZ and metadata CSV!"
    assert np.all(np.isfinite(X_raw)), "Raw data contains NaN or Inf values!"

    print(f"Loaded {len(X_raw):,} flights with shape {X_raw.shape} in {time.time() - t_start:.2f}s.")

    known_mech_mask = meta_df["flight_record"].isin(KNOWN_ENGINE_ANOMALY_RECORDS).values
    print(f"Identified {known_mech_mask.sum()} verified mechanical engine incident flight(s) from Known_Anomalies.pdf.")

    split_idx = compute_stratified_splits(y_raw, train_ratio, dev_ratio, test_ratio, seed=seed)
    idx_tr, idx_dv, idx_te = split_idx["train"], split_idx["dev"], split_idx["test"]

    labels = {"train": y_raw[idx_tr], "dev": y_raw[idx_dv], "test": y_raw[idx_te]}
    healthy_mask_tr = (labels["train"] == 0) & (~known_mech_mask[idx_tr])

    print("\n[Split & Stratification Summary]")
    for name in ["train", "dev", "test"]:
        idx = split_idx[name]
        y_split = labels[name]
        counts = np.bincount(y_split, minlength=4)
        pct = len(idx) / len(X_raw) * 100
        print(f"  {name.capitalize():5s}: {len(idx):6,} flights ({pct:5.2f}%) | Class counts (0..3): {counts.tolist()}")
    print(f"  Train Healthy (clean Class 0): {healthy_mask_tr.sum():,} flights "
          f"(excluded {(labels['train'] == 0).sum() - healthy_mask_tr.sum()} known engine anomaly)")

    # Extract 2D tabular features in raw units first
    t_tab = time.time()
    X_tab_raw, tab_feature_names = compute_tabular_features(X_raw)
    tab_tr_raw, tab_dv_raw, tab_te_raw = X_tab_raw[idx_tr], X_tab_raw[idx_dv], X_tab_raw[idx_te]
    del X_tab_raw

    tab_mean, tab_std = fit_standard_scaler(tab_tr_raw[healthy_mask_tr], reduce_axes=(0,))
    tab_splits = {
        "train": standardize_to_float32(tab_tr_raw, tab_mean, tab_std),
        "dev": standardize_to_float32(tab_dv_raw, tab_mean, tab_std),
        "test": standardize_to_float32(tab_te_raw, tab_mean, tab_std),
    }
    tab_train_healthy = tab_splits["train"][healthy_mask_tr]
    print(f"\nExtracted & standardized 105 tabular features in {time.time() - t_tab:.2f}s.")

    # Sequence splitting & healthy-fit standardization
    t_seq = time.time()
    X_tr_raw = X_raw[idx_tr]
    X_dv_raw = X_raw[idx_dv]
    X_te_raw = X_raw[idx_te]
    del X_raw, npz

    seq_mean, seq_std = fit_standard_scaler(X_tr_raw[healthy_mask_tr], reduce_axes=(0, 1))
    seq_splits = {
        "train": standardize_to_float32(X_tr_raw, seq_mean, seq_std),
        "dev": standardize_to_float32(X_dv_raw, seq_mean, seq_std),
        "test": standardize_to_float32(X_te_raw, seq_mean, seq_std),
    }
    del X_tr_raw, X_dv_raw, X_te_raw
    seq_train_healthy = seq_splits["train"][healthy_mask_tr]
    print(f"Standardized 3D sequences (fit strictly on healthy train) in {time.time() - t_seq:.2f}s.")

    scaler_params = {
        "seq_mean": seq_mean,
        "seq_std": seq_std,
        "tab_mean": tab_mean,
        "tab_std": tab_std,
        "tabular_feature_names": tab_feature_names,
    }

    comp = None if compression == "none" else compression
    comp_opts = 1 if comp == "gzip" else None
    split_paths = {s: output_dir / f"{s}.h5" for s in ["train", "dev", "test"]}

    print(f"\nWriting 3 HDF5 files to {output_dir} (compression={comp})...")
    for s in ["train", "dev", "test"]:
        t_file = time.time()
        idx = split_idx[s]
        save_split_h5(
            output_path=split_paths[s],
            split_name=s,
            X_seq=seq_splits[s],
            X_tab=tab_splits[s],
            y=labels[s],
            meta_sub=meta_df.iloc[idx],
            indices=idx,
            known_mech_sub=known_mech_mask[idx],
            scaler_params=scaler_params,
            X_seq_healthy=seq_train_healthy if s == "train" else None,
            X_tab_healthy=tab_train_healthy if s == "train" else None,
            healthy_mask=healthy_mask_tr if s == "train" else None,
            compression=comp,
            compression_opts=comp_opts,
            seed=seed,
        )
        mb = split_paths[s].stat().st_size / (1024 * 1024)
        print(f"  - {split_paths[s].name:8s}: {mb:6.1f} MB ({time.time() - t_file:.2f}s)")

    del seq_splits, tab_splits, seq_train_healthy, tab_train_healthy

    print("\n[Running Automated QA Verification Gates on train.h5, dev.h5, test.h5]")
    verify_split_files(
        split_paths,
        expected_counts={
            "train": len(idx_tr),
            "dev": len(idx_dv),
            "test": len(idx_te),
            "train_healthy": int(healthy_mask_tr.sum()),
        },
    )
    print("All QA checks PASSED (shapes, finiteness, zero-leakage mean=0/std=1, disjoint splits).")
    print(f"Total pipeline runtime: {time.time() - t_start:.2f}s.")
    print("=================================================================\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess NASA DASHlink dataset into 3 HDF5 files (70/20/10).")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory with raw DASHlink NPZ and metadata/")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for train.h5, dev.h5, test.h5")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Train split fraction (default: 0.70)")
    parser.add_argument("--dev-ratio", type=float, default=0.20, help="Dev split fraction (default: 0.20)")
    parser.add_argument("--test-ratio", type=float, default=0.10, help="Test split fraction (default: 0.10)")
    parser.add_argument("--compression", type=str, default="gzip", choices=["gzip", "lzf", "none"], help="HDF5 compression")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    data_dir = Path(args.data_dir) if args.data_dir else base_dir / "Data"
    output_dir = Path(args.output_dir) if args.output_dir else data_dir / "processed"

    run_preprocessing(
        data_dir=data_dir,
        output_dir=output_dir,
        train_ratio=args.train_ratio,
        dev_ratio=args.dev_ratio,
        test_ratio=args.test_ratio,
        compression=args.compression,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
