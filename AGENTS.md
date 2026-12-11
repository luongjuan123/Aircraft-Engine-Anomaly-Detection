# Project notes

## Environment
- System Python 3.14 lacks h5py/sklearn/pandas. Use the project venv (gitignored):
  `uv venv .venv --python 3.14 && uv pip install --python .venv/bin/python h5py numpy scikit-learn pandas matplotlib seaborn`
- Run scripts with `.venv/bin/python` from the project root using absolute/relative paths (not `../.venv`, which triggers sys.prefix warnings).

## NASA DASHlink Tail 674 (GMM Anomaly Detection)
- Model definition: `Work on NASA_DASHlink/gmm.py` (`GaussianMixtures`, unmodified).
- Preprocessed Tail 674 inputs (gitignored via `Data/`):
  - `Work on NASA_DASHlink/Data/processed/tail_674/674data.h5`
  - `Work on NASA_DASHlink/Data/processed/tail_674/674_gmm_splits.npz`
- Active scripts:
  - `.venv/bin/python "Work on NASA_DASHlink/train_gmm_tail674.py"` — trains `GaussianMixtures` on `X_train` only.
  - `.venv/bin/python "Work on NASA_DASHlink/tune_gmm_dev_tail674.py"` — tunes hyperparameters and safety thresholds on Dev (`X_val`, `y_val`) only.
  - `.venv/bin/python "Work on NASA_DASHlink/evaluate_gmm_test_tail674.py"` — one-shot held-out Test evaluation (`X_test`, `y_test`) using the frozen Dev model.
  - `.venv/bin/python "Work on NASA_DASHlink/run_v2_spd26_tail674.py"` — V2 `spd26` training, Dev threshold freezing, and held-out Test evaluation.
- Outputs (checkpoints, metrics JSON/CSV, evaluation plots) are saved in `Work on NASA_DASHlink/Output/`.
