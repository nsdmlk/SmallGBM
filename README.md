# SmallGBM

<p align="center">
  <b>Gradient boosting for small tabular data.</b><br>
  <sub>C backend · Outperforms XGBoost · Beats LightGBM · 2–3× faster training</sub>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-1.5.0-blue" alt="version">
  <img src="https://img.shields.io/badge/python-3.8+-green" alt="python">
  <img src="https://img.shields.io/badge/license-MIT-brightgreen" alt="license">
  <img src="https://img.shields.io/badge/pip%20install-smallgbm-orange" alt="pip">
  <a href="https://github.com/YDX-2147483647/best-of-bits">
    <img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/YDX-2147483647/best-of-bits/main/config/badge/v1.json" alt="best of BITs">
  </a>
</p>


---

## What is SmallGBM?

SmallGBM is a gradient boosting library designed for **small datasets** (n < 1000). It combines robust leaf weight estimation with stochastic split selection to outperform XGBoost and LightGBM — with lower variance, no hyperparameter tuning, and a native C core.

**New in 1.5.0:** the decision tree is now implemented in C (histogram-based split search, 256 quantile bins) and called from Python via `ctypes`. Same algorithm, **2–3× faster training** and **~2× faster inference** compared to the pure-Python 1.4.x line.

---

## Benchmark

**22 datasets (15 synthetic + 7 real-world) · 5-fold cross-validation · mean ROC-AUC · same default hyperparameters for all models**

| Model              | AUC              | Fit (ms)       | Predict (ms)   |
| ------------------ | ---------------- | -------------- | -------------- |
| **SmallGBM** | **0.9101** | **13.4** | **0.29** |
| XGBoost            | 0.9036           | 36.5           | 0.46           |
| RandomForest       | 0.9007           | 28.8           | 1.57           |
| LightGBM           | 0.8958           | 34.3           | 0.57           |

> SmallGBM **outperforms XGBoost by +0.65%**, RandomForest by +0.94%, LightGBM by +1.43% — while training **2.7× faster** and predicting **1.6–5× faster**.

---

## Why Robust Leaf Weights?

Standard gradient boosting uses the **mean** of residuals per leaf. On small data, one outlier can destroy the estimate.

SmallGBM uses:

- **Median** for leaves with n ≤ 30
- **Inverse-distance weighted mean** for larger leaves
- **Signal-adaptive shrinkage** toward the parent node

This makes predictions robust to outliers and label noise — the main enemies of small-sample learning.

---

## Why Stochastic Split Selection?

Full enumeration of all possible split thresholds overfits on small data. SmallGBM uses **5 random thresholds per feature** (via the histogram) — less overfitting, faster training, and better generalization.

---

## Limitations

- **Regression is not supported.** `SmallGBMRegressor` exists in the API but
  is **not validated** and **not recommended**. Regression benchmarks show
  normalized MAE of 0.61 vs 0.39 for XGBoost on 26 small datasets
  (mean rank 4.46 vs 2.31). The robust leaf regularization, tuned for
  classification, does not transfer to regression.

---

## When NOT to use SmallGBM

SmallGBM is designed for **small datasets (n < 1000)**. On larger data,
use XGBoost or LightGBM — they are optimized for scale and will train
orders of magnitude faster.

| n    | SmallGBM AUC | XGBoost AUC | SmallGBM fit | XGBoost fit |
| ---- | ------------ | ----------- | ------------ | ----------- |
| 10k  | 0.875        | 0.912       | 2.4s         | 0.13s       |
| 50k  | 0.863        | 0.903       | 26.4s        | 0.43s       |
| 200k | 0.884        | 0.923       | 69.0s        | 0.71s       |

On n > 1000, SmallGBM loses on both accuracy and speed. This is
expected: robust leaf regularization is a small-sample technique.

---

## Architecture

smallgbm/
	├── smallgbm.py       # boosting logic (classifier + regressor)
	├── tree.py           # ctypes wrapper around libtree
	└── _c/
		├── tree.c        # histogram-based decision tree in C
		└── tree.h


The C library is compiled automatically on `pip install`. On macOS it produces `libtree.dylib`, on Linux `libtree.so`, on Windows `tree.dll`. No manual compilation needed.

---

## Relationship to the Paper

This library is the reference implementation of **SmallGBM** evaluated in the paper *"Small Data Machine Learning: The Trilemma of Low-Sample Tabular Regimes"*. The paper formalizes why mean-based second-order Taylor approximations fail on small data and benchmarks SmallGBM against XGBoost, LightGBM, and TabPFN under strict zero-tuning conditions.

- **Paper (arXiv):** [2611.30118](https://arxiv.org/abs/2611.30118)
- **DOI:** [10.48550/arXiv.2611.30118](https://doi.org/10.48550/arXiv.2611.30118)
- **Manuscript and benchmarks:** [nsdmlk/SmallData-Trilemma](https://github.com/nsdmlk/SmallData-Trilemma)

## Installation

```bash
pip install smallgbm
```

Requires a C compiler (`cc`, `clang`, or `gcc`) available on `PATH`. On macOS install Xcode Command Line Tools (`xcode-select --install`).

---

## Quickstart

```python
from smallgbm import SmallGBMClassifier

model = SmallGBMClassifier()
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)
```

---

## Parameters

| Parameter            | Default | Description               |
| -------------------- | ------- | ------------------------- |
| `n_estimators`     | 50      | Boosting rounds           |
| `max_depth`        | 3       | Max tree depth            |
| `min_samples_leaf` | 3       | Min samples per leaf      |
| `learning_rate`    | 0.1     | Shrinkage                 |
| `sigma_prior`      | 0.5     | Regularization strength   |
| `colsample_bytree` | 0.5     | Feature fraction per tree |
| `random_state`     | None    | Reproducibility           |
| `auto_scale`       | False   | RobustScaler internally   |

---

## Features

- **C core** — histogram-based tree with 256 quantile bins per feature
- **Robust leaf weights** — median + adaptive shrinkage
- **Stochastic split selection** — 5 random thresholds per feature
- **Column subsampling** — fights overfitting in high-dimensional small data
- **Uncertainty estimates** — `predict_with_uncertainty()`
- **scikit-learn compatible** — `fit`, `predict`, `predict_proba`
- **Auto-compiled on install** — no separate build step

---

## Reproducing the benchmark

```bash
# from the repository root
clang -O3 -march=native -flto -shared -fPIC smallgbm/_c/tree.c \
      -o smallgbm/_c/libtree.dylib -lm
python -m Tests.test
```

---

## Citation

```bibtex
@software{emelyanov2026smallgbm,
  author = {Emelyanov, Ilya},
  title = {SmallGBM: Gradient Boosting with Robust Leaf Regularization for Small-Sample Tabular Data},
  year = {2026},
  doi = {10.5281/zenodo.21934674},
  url = {https://github.com/nsdmlk/SmallGBM}
}
```

---

## License

MIT © [Emelyanov Ilya](https://github.com/nsdmlk), 2026
