# Project notes

## Environment
- System Python 3.14 lacks h5py/sklearn/pandas. Use the project venv (gitignored):
  `uv venv .venv --python 3.14 && uv pip install --python .venv/bin/python h5py numpy scikit-learn pandas matplotlib seaborn`
- Run scripts with `.venv/bin/python` from the project root using absolute/relative paths (not `../.venv`, which triggers sys.prefix warnings).

## Dataset 6 (C-MAPSS) preprocessing
- `.venv/bin/python "Work on 6.+Turbofan+Engine+Degradation+Simulation+Data+Set/preprocess.py"`
- Inputs `Data/train.csv, dev.csv, test.csv`; outputs `.npy` arrays + `pipeline.pkl` into `Data/processed/`.
- `pca_analysis.py --data-dir Data` reads CSVs from `Data/` and arrays from `Data/processed/`.
- `processed/*_scaled_15d.npy` are legacy arrays not produced or used by current code.

## Dataset 17 (N-CMAPSS) preprocessing
- `.venv/bin/python "Work on 17.+Turbofan+Engine+Degradation+Simulation+Data+Set+2/preprocess.py"` (~2 s, ~2.2 GB RAM)
- Default input `Data/N-CMAPSS_DS02-006.h5`; outputs `X_train_healthy, X_dev/y_dev/A_dev/Y_dev, X_test/y_test/A_test/Y_test .npy` + `pipeline.pkl` into `Data/processed/` (raw .h5 files stay in `Data/`). `pca_analysis.py` reads from `Data/processed/`.
- Dev/test keep all hs=1 rows + a random 2% of hs=0 rows (`--degraded-fraction`, default 0.02; 1.0 = keep all).
- Output is deterministic (seed 42).
- All training code/models (train_anomaly_detection.py, gmm.py, engine_anomaly/, Output/gmm_model.pkl etc.) were deleted on 2026-10-31 for both datasets; modelling restarts from the preprocessed arrays.
- Preprocessing write-up: `Work on 17.../DS17_Preprocessing_Report.docx`.

## NASA DASHlink (Commercial Regional Jet BAe 146 / Avro RJ85) preprocessing
- Active primary dataset going forward: `.venv/bin/python "Work on NASA_DASHlink/preprocess.py"`
- Inputs `data/NASA_DASHlink/DASHlink_full_fourclass_raw_comp.npz` (99,837 flights x 160 s x 20 ch) + `metadata/DASHlink_full_fourclass_raw_meta.csv`.
- Output HDF5 splits: `data/NASA_DASHlink/processed/train.h5`, `dev.h5`, `test.h5` (also accessible via `Work on NASA_DASHlink/Data/processed/`).
- Stratified 70/20/10 split (seed 42): 69,885 train / 19,968 dev / 9,984 test across 4 classes (0: Nominal, 1: Speed High, 2: Path High, 3: Flaps Late).
- Each split `.h5` is self-contained with standardized 3D float32 sequences (`X`), labels (`y`, `y_binary`), 105-feature standardized 2D summaries (`/tabular/X`), `/scaler/*`, and `/metadata/*`; `train.h5` also provides `X_healthy` and `tabular/X_healthy` (62,762 flights, excluding 1 verified mechanical incident in train).
