# CS229 Evaluation of `GaussianMixtures` on NASA DASHlink (105D Flight Data)

**Mathematical Framework**: Andrew Ng, Stanford CS229 Lecture Notes — *"Mixtures of Gaussians and the EM Algorithm"*  
**Evaluated Implementation**: [`gmm.py`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/gmm.py) (`GaussianMixtures`, unmodified)  
**Evaluation Module**: [`evaluate_gmm_cs229.py`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/evaluate_gmm_cs229.py) (pure NumPy / SciPy via unmodified `gmm.py` / Matplotlib / h5py; zero `sklearn`)  
**Saved Metrics JSON**: [`cs229_evaluation_metrics.json`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/Output/cs229_evaluation/cs229_evaluation_metrics.json)  
**Trained Model Artifact**: [`gmm_model.pkl`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/Output/gmm_model.pkl)

---

## 1. Model Description

The evaluated model is the existing unmodified `GaussianMixtures` class defined in [`gmm.py`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/gmm.py). It implements a generative latent-variable finite Gaussian Mixture Model (GMM) over $x^{(i)} \in \mathbb{R}^d$ ($d = 105$):

1. A latent discrete component variable $z^{(i)} \in \{1, \dots, K\}$ ($K = 32$) is drawn from a multinomial (categorical) distribution parameterized by mixture weights $\phi \in \mathbb{R}^K$, where $P(z^{(i)} = j) = \phi_j \ge 0$ and $\sum_{j=1}^K \phi_j = 1$.
2. Conditional on $z^{(i)} = j$, the observed vector $x^{(i)}$ is drawn from a component-specific full-covariance multivariate normal distribution $x^{(i)} \mid z^{(i)} = j \sim \mathcal{N}(\mu_j, \Sigma_j)$, where each component $j \in \{1, \dots, 32\}$ maintains an independent mean vector $\mu_j \in \mathbb{R}^{105}$ and full covariance matrix $\Sigma_j \in \mathbb{R}^{105 \times 105}$.

Unlike constrained diagonal or tied-covariance approximations, every component estimates a full $(105 \times 105)$ covariance structure, yielding $(105 \times 106)/2 = 5{,}565$ unique covariance entries and $105$ mean entries per Gaussian component, plus $31$ free mixture-weight degrees of freedom — totaling **181,471** free continuous parameters across $K=32$ components.

---

## 2. Mathematical Formulations Used

Strictly following the notation and equations in the provided CS229 lecture notes (*"Mixtures of Gaussians and the EM Algorithm"*):

### Marginal Mixture Density

$$p(x; \phi, \mu, \Sigma) = \sum_{j=1}^{K} \phi_j \, p(x \mid z=j; \mu, \Sigma) = \sum_{j=1}^{K} \phi_j \, \frac{1}{(2\pi)^{d/2} |\Sigma_j|^{1/2}} \exp\!\left(-\frac{1}{2}(x - \mu_j)^\top \Sigma_j^{-1}(x - \mu_j)\right)$$

### Log-Likelihood Objective (Primary Evaluation Metric)

$$\ell(\phi, \mu, \Sigma) = \sum_{i=1}^{m} \log p(x^{(i)}; \phi, \mu, \Sigma) = \sum_{i=1}^{m} \log \sum_{j=1}^{K} \phi_j \, p(x^{(i)} \mid z^{(i)}=j; \mu, \Sigma)$$

Normalized per observation across dataset splits of differing size $m$:

$$\text{Average\_LL} = \frac{\ell(\phi, \mu, \Sigma)}{m}$$

For numerical stability in $d = 105$ dimensions without altering the mathematical objective $\ell(\phi, \mu, \Sigma)$, evaluation computes component log-joints $a_j^{(i)} = \log \phi_j + \log p(x^{(i)} \mid z^{(i)}=j; \mu, \Sigma)$ via Cholesky solves and evaluates the mixture sum via log-sum-exp:

$$\log p(x^{(i)}; \phi, \mu, \Sigma) = M^{(i)} + \log \sum_{j=1}^{K} \exp\!\left(a_j^{(i)} - M^{(i)}\right), \qquad M^{(i)} = \max_{1 \le l \le K} a_l^{(i)}$$

### E-step (Posterior Responsibilities via Bayes' Rule)

$$w_j^{(i)} = P(z^{(i)} = j \mid x^{(i)}; \phi, \mu, \Sigma) = \frac{\phi_j \, p(x^{(i)} \mid z^{(i)}=j; \mu, \Sigma)}{\sum_{l=1}^{K} \phi_l \, p(x^{(i)} \mid z^{(i)}=l; \mu, \Sigma)} = \frac{\exp(a_j^{(i)} - M^{(i)})}{\sum_{l=1}^{K} \exp(a_l^{(i)} - M^{(i)})}$$

### M-step (Parameter Updates)

$$\phi_j = \frac{1}{m}\sum_{i=1}^{m} w_j^{(i)}, \qquad \mu_j = \frac{\sum_{i=1}^{m} w_j^{(i)} x^{(i)}}{\sum_{i=1}^{m} w_j^{(i)}}, \qquad \Sigma_j^{\text{CS229}} = \frac{\sum_{i=1}^{m} w_j^{(i)} (x^{(i)} - \mu_j)(x^{(i)} - \mu_j)^\top}{\sum_{i=1}^{m} w_j^{(i)}}$$

*(In [`gmm.py`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/gmm.py#L40-L43), the unmodified `m_step` adds isotropic covariance regularization `reg_cov * I = 0.1 * I_105` to $\Sigma_j^{\text{CS229}}$ to prevent singularity in $d=105$ dimensions.)*

---

## 3. Dataset Description

All evaluations are preserved in the **original 105-dimensional standardized feature space** (`tabular/X` and `tabular/X_healthy`) across the three HDF5 splits generated from the NASA DASHlink dataset:

| Split File | Evaluation Subset | Samples ($m$) | Nominal ($y_b=0$) | Non-Nominal ($y_b=1$) | Description & Role |
| :--- | :--- | ---: | ---: | ---: | :--- |
| [`train.h5`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/Data/processed/train.h5) | `train_fit` (`X_fit`) | **61,506** | 61,506 | 0 | 98.0% Mahalanobis core of `X_healthy` (1,256 extreme tail flights trimmed; `maha_cutoff = 341.31`); actual EM training set |
| [`train.h5`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/Data/processed/train.h5) | `train_healthy` (`X_healthy`) | **62,762** | 62,762 | 0 | All healthy training flights (excluding 1 verified mechanical incident in `train.h5`) |
| [`train.h5`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/Data/processed/train.h5) | `train_full` | **69,885** | 62,763 | 7,122 | Complete training split including non-nominal flights (classes `0: 62,763`, `1: 4,909`, `2: 1,545`, `3: 668`) |
| [`dev.h5`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/Data/processed/dev.h5) | `dev_full` | **19,968** | 17,933 | 2,035 | Unseen validation split (`0: 17,933`, `1: 1,403`, `2: 441`, `3: 191`); evaluated without refitting |
| [`dev.h5`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/Data/processed/dev.h5) | `dev_nominal` | **17,933** | 17,933 | 0 | Unseen nominal-only validation flights |
| [`test.h5`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/Data/processed/test.h5) | `test_full` | **9,984** | 8,967 | 1,017 | Held-out test split (`0: 8,967`, `1: 701`, `2: 221`, `3: 95`); evaluated without refitting |
| [`test.h5`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/Data/processed/test.h5) | `test_nominal` | **8,967** | 8,967 | 0 | Held-out nominal-only test flights |

**Original Sample Ordering Property**: Each HDF5 split preserves a class-blocked sample layout where the first 90% of indices are predominantly nominal (`first 90% anom rate = 0.0020–0.0021`) while the final 10% of indices consist entirely of non-nominal flights (`last 10% anom rate = 1.0`).

---

## 4. GMM Parameter Configuration

The evaluated primary model stored in [`gmm_model.pkl`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/Output/gmm_model.pkl) uses the following configuration:

- **Number of Gaussian Components ($K$)**: `32`
- **Original Feature Dimension ($d$)**: `105` (no dimensionality reduction during fitting or scoring)
- **Covariance Regularization (`reg_cov`)**: `0.1` (`Sigma_j += 0.1 * I_105` in every M-step)
- **EM Stopping Controls**: `max_iter = 30`, `eps = 1e-4`
- **Training Outlier Trim (`maha_trim_pct`)**: `98.0%` (`62,762 -> 61,506` training rows)
- **Initialization Scheme** ([`gmm.py`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/gmm.py#L47-L52)): Random sampling without replacement from `X_fit` using `numpy.random.default_rng(seed)` (`seed = 42` for the primary model; compared against `seed = 0, 7, 99` in Section 4 multi-init analysis), identity initial covariances $\Sigma_j^{(0)} = I_{105}$, and uniform initial weights $\phi_j^{(0)} = 1/32$.

---

## 5. EM Convergence Analysis & Multiple Initialization Comparison

To examine EM convergence and non-convex local-optima sensitivity under CS229, unmodified [`GaussianMixtures`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/gmm.py) EM updates (`e_step`, `m_step`, `pred`) were executed for `30` iterations across four independent random initializations (`seed in {42, 0, 7, 99}`), recording exact log-sum-exp Total Log-Likelihood $\ell(\phi, \mu, \Sigma)$ after every iteration on `train_fit` and held-out `dev_full`:

| Seed | Runtime (s) | Stopped by `eps`? | Iter 0 Train Total $\ell$ | Iter 1 Train Total $\ell$ | Iter 5 Train Total $\ell$ | Iter 10 Train Total $\ell$ | Iter 20 Train Total $\ell$ | Iter 30 Train Total $\ell$ | Final Train Avg LL | Final Dev Avg LL | Final Test Avg LL |
| :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `42` (Saved) | 719.43 | `False` | -8,889,521.72 | -4,070,552.10 | -3,301,581.95 | -3,242,169.59 | -3,230,878.22 | -3,225,591.63 | -52.444 | -60.126 | -59.078 |
| `0` | 706.57 | `False` | -8,878,148.54 | -4,108,707.60 | -3,314,010.17 | -3,258,560.81 | -3,244,962.33 | -3,237,494.06 | -52.637 | -60.668 | -59.146 |
| `7` | 701.35 | `False` | -8,860,371.49 | -4,062,074.21 | -3,297,124.20 | -3,259,380.78 | -3,237,475.80 | -3,234,458.05 | -52.588 | -60.229 | -59.211 |
| **`99` (Best)** | 715.58 | `False` | -8,972,518.83 | -4,094,944.71 | -3,306,496.28 | -3,237,756.81 | -3,216,078.12 | **-3,209,643.00** | **-52.184** | **-59.941** | **-58.712** |

### Key Convergence Findings

1. **Rapid Initial Ascent Followed by Asymptotic Plateau**: Across all four initializations, 98%+ of the total log-likelihood improvement occurs in Iterations `0 -> 5` (e.g., `seed=42` climbs from `-8.890M` to `-3.302M`), followed by slower progressive component refinement through Iteration `30`.
2. **Continuous Slow Climb & Early Cap (`max_iter=30`)**: Every run reached the `max_iter = 30` iteration budget without triggering the `eps = 1e-4` stopping criterion (`stopped_by_eps = False`). For `seed=42`, between Iterations `29 -> 30` Total LL still improved by `+214.75` nats (`-3,225,806.38 -> -3,225,591.63`), and one further E+M step past Iteration `30` shifts $\max |\Delta \phi_j| = 6.52 \times 10^{-4}$, $\max |\Delta \mu_j| = 0.0355$, and $\max |\Delta \Sigma_j| = 0.2490$. Thus EM has entered a flat asymptotic regime near a local optimum rather than reaching machine-precision stationarity.
3. **Seed `99` Outperforms the Saved `seed=42` Local Optimum**: Because EM only guarantees monotonic ascent to a *local* maximum of $\ell(\phi, \mu, \Sigma)$, random initialization matters: `seed=99` began with the lowest Iter-0 LL (`-8.973M`) yet surpassed `seed=42` by **`+15,948.63` nats** on training Total LL (`-3,209,643.00` vs `-3,225,591.63`) and **`+27,851.06` nats** over `seed=0`, while also improving held-out Test Average LL by **`+0.3653`** (`-58.7122` vs `-59.0775`).
4. **Minor Regularized-EM Non-Monotonic Blip in `seed=7`**: On `seed=7` between Iterations `23 -> 24`, regularized M-step updates (`+ 0.1 * I`) produced a tiny transient dip of `-27.23` nats (`-3,237,245.73 -> -3,237,272.96`) before resuming ascent to `-3,234,458.05`; under strictly unregularized exact ML EM, CS229 guarantees monotonic non-decreasing $\ell$.

---

## 6. Total and Average Log-Likelihood Across Datasets

Evaluating the learned parameters ($\phi, \mu, \Sigma$ from `seed=42`, `gmm_model.pkl`) without refitting across all seven evaluation subsets yields:

| Dataset Split | $m$ | Total LL $\ell(\phi,\mu,\Sigma)$ | Average LL ($\ell / m$) | $LL_i$ Min | $LL_i$ 1st Pct | $LL_i$ 5th Pct | $LL_i$ Median | $LL_i$ 95th Pct | $LL_i$ Max | Single-Comp Max Total LL | Mixture Gain $\Delta \ell$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_fit` | 61,506 | -3,225,591.63 | **-52.444** | -215.50 | -98.62 | -82.89 | -48.94 | -34.73 | -28.36 | -3,227,700.77 | +2,109.14 |
| `train_healthy` | 62,762 | -3,542,808.65 | **-56.448** | -6,889.58 | -119.52 | -86.96 | -49.36 | -34.77 | -28.36 | -3,544,941.70 | +2,133.04 |
| `train_full` | 69,885 | -4,209,109.91 | **-60.229** | -7,412.86 | -150.02 | -95.04 | -50.81 | -34.99 | -28.36 | -4,211,555.94 | +2,446.03 |
| `dev_full` | 19,968 | -1,200,594.52 | **-60.126** | -7,383.94 | -146.52 | -99.46 | -50.88 | -35.01 | -28.55 | -1,201,463.03 | +868.51 |
| `dev_nominal` | 17,933 | -1,013,351.58 | **-56.508** | -5,225.44 | -127.41 | -92.15 | -49.44 | -34.84 | -28.55 | -1,014,122.86 | +771.27 |
| `test_full` | 9,984 | -589,829.92 | **-59.078** | -6,047.62 | -147.93 | -100.20 | -50.90 | -34.93 | -28.71 | -590,270.40 | +440.48 |
| `test_nominal` | 8,967 | -504,624.78 | **-56.276** | -6,047.62 | -125.04 | -91.06 | -49.52 | -34.73 | -28.71 | -505,015.24 | +390.46 |

**Complete Mixture Verification**: Across every single split, evaluating the complete CS229 mixture $\sum_{j=1}^{32} \phi_j p(x^{(i)} \mid z=j)$ strictly exceeds the best single-component approximation $\max_j [\phi_j p(x^{(i)} \mid z=j)]$ (`+2,109.14` nats on `train_fit`, `+868.51` nats on `dev_full`, `+440.48` nats on `test_full`).

---

## 7. Training vs. Validation vs. Test Generalization Comparison

Comparing held-out likelihoods against training likelihoods cleanly separates two distinct effects:

1. **Out-of-Sample Generalization on Nominal Flights (Minimal Overfitting)**: When matching healthy distributions without outlier trimming, Average Log-Likelihood stays virtually invariant across splits: **`-56.448`** (`train_healthy`) vs **`-56.508`** (`dev_nominal`, difference `-0.059` nats) vs **`-56.276`** (`test_nominal`, `+0.173` nats), and median per-sample LL matches almost identically (**`-49.36`**, **`-49.44`**, **`-49.52`**). Despite fitting `181,471` free parameters, training sample density (`61,506` flights) plus covariance regularization (`reg_cov = 0.1`) prevents severe overfitting.
2. **Why `train_fit` (`-52.444`) Differs from `dev_full` (`-60.126`) and `test_full` (`-59.078`)**: Two factors drive this gap — both physical rather than overfitting:
   - The `2%` Mahalanobis trim removes `1,256` extreme healthy flights from `train_fit` (`ll_min = -215.50` inside `train_fit` vs `ll_min = -6,889.58` inside `train_healthy`, shifting Average LL by `4.005` nats from `-52.444` to `-56.448`).
   - Full splits (`train_full`, `dev_full`, `test_full`) also contain ~10.2% non-nominal flights (Speed High, Path High, Flaps Late), whose heavy negative left tails (`ll_min` down to `-7,412.86`) pull `dev_full` and `test_full` Average LL down to `-60.126` and `-59.078` (closely tracking `train_full` at `-60.229`).

---

## 8. Posterior Responsibility Analysis ($W = [w_j^{(i)}]$)

Across all splits evaluated under stable log-sum-exp E-step responsibilities:

| Dataset Split | $w_j^{(i)}$ Min | $w_j^{(i)}$ Max | Max Row-Sum Err $\|\sum_j w_j^{(i)} - 1\|$ | Mean $\max_j w_j^{(i)}$ | Confident ($\max w_j \ge 0.9$) | Ambiguous ($\max w_j < 0.8$) | Mean Entropy $H(w^{(i)})$ (nats) | Unused Components (Argmax = 0) | Min / Max Argmax Count |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train_fit` | 0.000 | 1.000 | `5.55e-16` | 0.9712 | 91.29% | 5.49% | 0.0739 | **0** | 135 / 19,928 |
| `train_healthy` | 0.000 | 1.000 | `5.55e-16` | 0.9715 | 91.37% | 5.44% | 0.0731 | **0** | 148 / 19,929 |
| `train_full` | 0.000 | 1.000 | `5.55e-16` | 0.9706 | 91.08% | 5.63% | 0.0750 | **0** | 153 / 21,476 |
| `dev_full` | 0.000 | 1.000 | `5.55e-16` | 0.9637 | 88.80% | 6.96% | 0.0916 | **0** | 23 / 6,214 |
| `dev_nominal` | 0.000 | 1.000 | `5.55e-16` | 0.9640 | 88.88% | 6.90% | 0.0906 | **0** | 21 / 5,754 |
| `test_full` | 0.000 | 1.000 | `4.44e-16` | 0.9634 | 88.83% | 7.17% | 0.0912 | **0** | 13 / 3,162 |
| `test_nominal` | 0.000 | 1.000 | `4.44e-16` | 0.9639 | 89.05% | 7.08% | 0.0898 | **0** | 13 / 2,916 |

Key observations:
- **High Assignment Confidence in 105D**: Roughly **88.8%–91.4%** of observations receive $\max_j w_j^{(i)} \ge 0.90$ (mean $\max_j w_j^{(i)} \approx 0.963\text{--}0.971$), which is expected in $d=105$ where squared Mahalanobis differences scale with dimensionality.
- **No Dead Components**: All `32` components receive hard-argmax assignments on every split (lowest component usage is `C19` with `135` rows on `train_fit`, `23` on `dev_full`, and `13` on `test_full`).
- **Focused Component Overlap**: Roughly `5.5%–7.2%` of observations lie in transition regions ($\max_j w_j^{(i)} < 0.80$), sharing mass mainly among the major central components (`C3`, `C14`, `C24`, `C25`, `C31`), as illustrated directly in Plot 5a.

---

## 9. Mixture Weight Distribution Analysis ($\phi_1, \dots, \phi_{32}$)

All `32` mixture weights satisfy $\phi_j \ge 0$ (`phi_min = 0.002203`) and normalize to unity within machine epsilon (`phi_sum = 0.9999999999999871`, absolute error `1.29e-14`), but capacity utilization is **heavily skewed**:

- **Top 5 Components Account for 65.30% of Total Mass (`0.653049`)**:
  - `C14`: **0.323558** (32.36%, nearly one-third of all fitted flights)
  - `C24`: **0.151824** (15.18%)
  - `C23`: **0.085400** (8.54%)
  - `C31`: **0.049585** (4.96%)
  - `C25`: **0.042682** (4.27%)
- **15 Small Components (`< 0.01`) & 3 Micro-Components (`< 0.005`)**: Nearly half the mixture (`15 / 32`) carries less than 1% weight each, with the smallest five being `C5` (`0.005889`), `C8` (`0.005821`), `C15` (`0.003680`), `C11` (`0.002649`), and `C19` (`0.002203`, ~135 flights). Thus, the effective number of high-mass modes is modest relative to $K=32$, while smaller components capture localized flight-profile sub-regimes.

---

## 10. Covariance Matrix Diagnostics & Mathematical Verification

All eight Section 3 checks were executed explicitly against `gmm.py` and the trained `seed=42` parameters:

| Section 3 Check | Observed Result | Status & Interpretation |
| :--- | :--- | :--- |
| 1. Mixture weights non-negative ($\phi_j \ge 0$) | `phi_min = 0.00220292`, all $\ge 0$ | **PASS** |
| 2. Mixture weights sum to 1 ($\sum_{j=1}^{32} \phi_j = 1$) | `sum = 0.9999999999999871`, abs err `1.29e-14` | **PASS** |
| 3. Covariance matrices symmetric ($\Sigma_j = \Sigma_j^\top$) | `max |\Sigma_j - \Sigma_j^\top| = 5.33e-15` | **PASS** |
| 4. Covariance matrices PSD / PD | `all_positive_definite = True`; `min_eig = 0.100000`, `max_eig = 94.9960` | **PASS** (floored cleanly at `reg_cov = 0.1`) |
| 5. Responsibilities bounded ($0 \le w_j^{(i)} \le 1$) | `w_min = 0.0`, `w_max = 1.0` across all 7 splits | **PASS** |
| 6. Responsibility row sums ($\sum_j w_j^{(i)} \approx 1$) | Max row-sum err `5.55e-16` (`train/dev`), `4.44e-16` (`test`) under log-sum-exp | **PASS** (stable evaluator) / **FAIL on extreme tails in raw `gmm.e_step`** (see below) |
| 7. M-step follows CS229 equations | Recomputing $\phi_j, \mu_j, \Sigma_j$ from stored `gmm.w` (`61506 x 32`) gives **`0.0` float max diff** against `gmm.phi`, `gmm.mu`, and `gmm.sigma - 0.1 * I` | **PASS** (exact CS229 match up to `reg_cov * I`) |
| 8. Likelihood uses complete mixture | Complete mixture beats single-component max by `+2,109.14` (`train_fit`) and `+440.48` (`test_full`) nats | **PASS** |

### Condition Numbers & Covariance Conditioning

Across all `32` components, every covariance eigenvalue is bounded below by `0.100000` (`reg_cov`), completely eliminating singular matrices even for micro-components like `C19` (`135` rows vs `105` dimensions — which would have near-rank-deficient sample covariance without `reg_cov = 0.1`). Condition numbers $\kappa(\Sigma_j) = \lambda_{\max}(\Sigma_j)/\lambda_{\min}(\Sigma_j)$ span **`82.48` (`C14`, best conditioned)** through **`245.75` (median)** and **`304.66` (p75)** up to **`949.96` (`C9`, highest anisotropy)**. Notice that the regularization floor imposes a minimum marginal variance of `0.1`, which softly inflates tight directions while preventing numerical blow-up.

### Critical Implementation Numerical Instability in Unmodified `gmm.py`

Inspecting unmodified [`gmm.py`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/gmm.py) against log-sum-exp exposes an important IEEE float64 underflow hazard in `d = 105`:

- **Why `gmm.e_step(X)` produces `NaN` on extreme outliers**: `gmm._weighted_pdfs(X)` calls `scipy.stats.multivariate_normal.pdf(...)` in raw density space rather than log-density space. Whenever an observation has $\log p(x^{(i)}; \phi, \mu, \Sigma) \lesssim -745$ in 105D, all $K=32$ component densities underflow to `0.0` in float64, causing `0.0 / 0.0 = NaN` inside `weighted_pdfs / total_prob` ([`gmm.py`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/gmm.py#L29)).
- **Observed Raw-PDF Underflow Counts**:
  - `train_fit`: **0 / 61,506** (`raw vs LSE max diff = 1.00e-13`) — training converged cleanly *only* because Mahalanobis 98% trimming excluded extreme tail points from `X_fit`.
  - `train_healthy`: **44 / 62,762** rows underflow to `pred == 0` and produce `NaN` in raw `gmm.e_step`.
  - `train_full`: **73 / 69,885** rows underflow to `0 / NaN`.
  - `dev_full`: **22 / 19,968** rows (`dev_nominal`: **12 / 17,933**).
  - `test_full`: **7 / 9,984** rows (`test_nominal`: **3 / 8,967**).
- **Training Objective Saturation in `gmm.fit()`**: Line 60 of [`gmm.py`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/gmm.py#L60) checks convergence via `np.sum(np.log(self.pred(X) + 1e-12))`, which clips per-sample densities below $10^{-12}$ (capping $LL_i$ near `-27.63`, though on `X_fit` almost all samples stay well above `log(1e-12)` once past Iter 1). Evaluating exact $\ell(\phi, \mu, \Sigma)$ via log-sum-exp agrees with `gmm.e_step` to `<= 3.54e-13` on every finite sample while resolving all `0 / 0` `NaN`s on unseen splits.

---

## 11. Visualizations

All eight CS229 figures are saved under [`Output/cs229_evaluation/`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/Output/cs229_evaluation/):

1. **Plot 1 — Total Log-Likelihood vs. EM Iterations** ([`plot1_total_ll_vs_iterations.png`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/Output/cs229_evaluation/plot1_total_ll_vs_iterations.png))  
   Full `0..30` trajectory (left) and zoomed `1..30` view (right) for `seed in {42, 0, 7, 99}`, showing steep gains in Iterations `0..5`, stable convergence curves without catastrophic updates, and `seed=99` overtaking all other initializations from Iteration `10` onward.
2. **Plot 2 — Average Log-Likelihood Comparison** ([`plot2_avg_ll_comparison.png`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/Output/cs229_evaluation/plot2_avg_ll_comparison.png))  
   Bar comparison of $\ell/m$ across `Train Fit Core (-52.44)`, `Train Healthy (-56.45)`, `Train Full (-60.23)`, `Validation Dev (-60.13)`, and `Test (-59.08)`.
3. **Plot 3 — Per-Sample Log-Likelihood Distribution** ([`plot3_sample_ll_distribution.png`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/Output/cs229_evaluation/plot3_sample_ll_distribution.png))  
   Left panel overlays probability densities for the main body (`-130` to `-28`), showing tight Train Fit / Dev / Test alignment around the `-40` mode; right panel zooms into the low-likelihood left tail (`LL_i < -100`, clipped at `-600`), revealing elevated tail counts in `dev_full` (`n=969`) and `test_full` (`n=500`) relative to trimmed `train_fit` (`n=516`).
4. **Plot 4 — Log-Likelihood vs. Original Sample Index** ([`plot4_ll_vs_sample_index.png`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/Output/cs229_evaluation/plot4_ll_vs_sample_index.png))  
   Preserves original HDF5 sample ordering across `Train Full`, `Validation Dev`, and `Test`. Exposes dense clustering of extreme low-likelihood points (`LL_i <= 1st pct`) in the trailing 10% of each split (`~63k..69.8k`, `~18k..19.9k`, `~9k..9.9k`), directly reflecting the class-blocked ordering of non-nominal flights at the end of each split alongside isolated nominal tail flights earlier in the sequence.
5. **Plot 5 — Posterior Responsibilities Heatmap $W = [w_j^{(i)}]$** ([`plot5_responsibilities_heatmap.png`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/Output/cs229_evaluation/plot5_responsibilities_heatmap.png))  
   Left panel displays `94` curated Test rows (`64` top-2 representative observations across all `32` components forming a full block diagonal + `20` ambiguous overlapping observations `0.15 < max w_j < 0.75` sharing responsibility primarily across `C3`, `C14`, `C24`, `C25`, `C31` + `10` lowest-`LL_i` extreme tail points). Right panel plots mean Test posterior weights ($\min = 0.0013$, `unused = 0`).
6. **Plot 6 — Mixture Weight Distribution ($\phi_1 \dots \phi_{32}$)** ([`plot6_mixture_weights.png`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/Output/cs229_evaluation/plot6_mixture_weights.png))  
   Bar chart highlighting extreme skew relative to uniform $1/32 = 0.03125$, dominated by `C14 (0.324)`, `C24 (0.152)`, `C23 (0.085)`, and `C31 (0.050)`.
7. **Plot 7 — 2D PCA Visualization of 105D Gaussian Components** ([`plot7_gaussian_components_pca.png`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/Output/cs229_evaluation/plot7_gaussian_components_pca.png))  
   Pure-NumPy `eigh` 2D PCA projection (`PC1 = 14.7%`, `PC2 = 8.2%`, `22.9%` cumulative variance; **used strictly for visualization, while all density/responsibility math stays in 105D**). Shows `32` projected means ($\mu_j$), `1\sigma` projected covariance ellipses clustering around the central healthy manifold, and lowest-5% Test $LL_i$ points (`<= -100.2`) drifting outward into negative `PC1` / positive `PC2` regions.
8. **Plot 8 — Multiple Initialization Final Log-Likelihood Comparison** ([`plot8_multi_init_comparison.png`](file:///home/juan/Work%20Space/Aircraft-Engine-Anomaly-Detection/Work%20on%20NASA_DASHlink/Output/cs229_evaluation/plot8_multi_init_comparison.png))  
   Side-by-side comparison of final Train Total LL (left, `seed=99` highest at `-3,209,643`) and Train / Dev / Test Average LL (right, `seed=99` winning every split: `-52.18 / -59.94 / -58.71`).

---

## 12. Scientific Interpretation, Limitations & Research Answers

### Answers to Section 5 Questions

1. **How well does the GMM represent the underlying data distribution?**  
   On the nominal operating manifold (`8,967` unseen Test nominal flights), the `K=32` 105D GMM captures the multi-modal distribution well: main-body probability densities in Plot 3a align tightly across Train, Dev, and Test (`median LL_i` `-49.36` vs `-49.44` vs `-49.52`), and the complete mixture adds `+2,109.14` nats over single-component max likelihood on `train_fit`. However, heavy left tails exist both on extreme nominal flights (`test_nominal ll_min = -6,047.62`) and on unmodeled off-nominal flights in `dev_full`/`test_full`, because thin-tailed Gaussian densities assign tiny probabilities to far-field departures.
2. **Has the EM algorithm converged?**  
   Substantially in macro terms (98%+ of LL gain finishes by Iter `5`, plateauing smoothly through Iter `30`), **but not strictly to the stopping threshold `eps = 1e-4`**: all four seeds exited at `max_iter = 30` with `stopped_by_eps = False`, and `seed=42` still gains `+214.75` nats between Iterations `29 -> 30` with post-Iter-30 E+M parameter deltas of `|\Delta \mu|_{\max} = 0.0355`. Furthermore, `seed=42` converged to an inferior local optimum compared to `seed=99` (`-15,948.63` nats lower).
3. **Does the model generalize to unseen data?**  
   **Yes.** Nominal Average LL on completely unseen `dev_nominal` (`-56.508`) and `test_nominal` (`-56.276`) nearly matches `train_healthy` (`-56.448`), and `dev_full` (`-60.126`) / `test_full` (`-59.078`) match `train_full` (`-60.229`), confirming strong out-of-sample generalization without memorization.
4. **Are all Gaussian components contributing meaningfully?**  
   Every component receives non-zero assignments (`unused = 0` everywhere), **but contributions are highly uneven**: top 5 components carry `65.3%` of total weight (`C14` alone carries `32.36%`), while 15 components carry `< 1%` each and 3 carry `< 0.5%` (`C19` = `0.22%`, `23` Dev rows / `13` Test rows). Several small components likely fit minor peripheral pockets rather than broad modes.
5. **Are the posterior responsibilities reasonable?**  
   **Yes, under log-sum-exp evaluation.** Responsibilities obey $w_j^{(i)} \in [0, 1]$ and row-sum `1.0` to `1e-16`, assign `~89%` of Test flights crisply ($\ge 0.90$), and exhibit sensible multi-component soft overlap in boundary flights (Plot 5a). **In raw `gmm.e_step`**, however, `0/0 = NaN` occurs on extreme outlier rows whose raw float64 PDFs underflow.
6. **Are there signs of numerical instability?**  
   **Covariance matrices themselves are numerically well-behaved** (`sym_err = 5.33e-15`, `min_eig = 0.100000`, `max_cond = 949.96`), strictly thanks to `reg_cov = 0.1`. **The primary numerical instability lies in `gmm.py`'s density computation**, where raw `multivariate_normal.pdf` underflows to `0.0` below $\log p \approx -745$ (`44` rows on `train_healthy`, `73` on `train_full`, `22` on `dev_full`, `7` on `test_full`), causing `NaN` in `e_step` and `+ 1e-12` saturation in `fit()`.
7. **Does the model appear to suffer from overfitting?**  
   **No.** There is virtually no generalization gap on nominal flights (`train_healthy = -56.45` vs `dev_nominal = -56.51` vs `test_nominal = -56.28`). Micro-components like `C19` (`135` train points for `105` dimensions) would overfit severely *without* regularization, but `reg_cov = 0.1` bounds their minimum eigenvalue away from zero.
8. **What are the limitations of the current model?**  
   - **High Dimensionality & Parameter Count**: Modeling `32` full $105 \times 105$ covariances requires `181,471` parameters and forces an isotropic ridge `reg_cov = 0.1` that blurs narrow variance directions.
   - **Underflow in Raw Probability Arithmetic**: `gmm.py` operates in raw density space instead of log-sum-exp space, failing with `0 / 0 = NaN` on far-tail observations.
   - **Gaussian Tail Sensitivity**: Heavy-tailed flight deviations collapse sharply in log-likelihood (`-6,000` to `-7,400` nats).
   - **Initialization Local Optima & `max_iter = 30` Cap**: `seed=42` settles `+15,948.63` nats below `seed=99`, and `max_iter = 30` stops EM before full convergence.
   - **Uniform Random Centroid Seeding Skew**: Nearly half of the `32` random initial centers absorb under 1% probability mass while `C14` absorbs 32.4%.

### Central Research Conclusion

According to the CS229 maximum likelihood framework, the existing `K = 32`, `105D` `GaussianMixtures` implementation estimates the **bulk nominal flight distribution effectively** — reproducing CS229 E-step and regularized M-step equations accurately (`0.0` float discrepancy vs stored `gmm.w`), achieving consistent held-out nominal average log-likelihood (`-56.28` Test vs `-56.45` Train Healthy with minimal overfitting), and utilizing the full mixture over single-component modes (`+2,109` nats on `train_fit`). Its principal mathematical and practical weaknesses are (1) raw float64 PDF underflow (`NaN` responsibilities on ~`0.07%–0.11%` extreme tail samples outside trimmed `X_fit`), (2) stopping at `max_iter = 30` in an inferior local optimum relative to `seed=99` (`-15,949` nats Train gap, `-0.37` Test Avg LL gap), and (3) skewed capacity allocation leaving 15 components below 1% mixture weight while forcing an isotropic `reg_cov = 0.1` floor across all 105 dimensions.
