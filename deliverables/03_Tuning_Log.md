# 03 — Hyperparameter Tuning Log (`Random Forest`)

**Project:** Cued — Music Genre Classification for a Streaming App (Case Study No. 25)  
**Course Outcomes Covered:**  
- **MLB-CO3:** Analyze and compare multiple ML algorithms using macro-averaged F1, confusion matrices, and RandomizedSearchCV hyperparameter tuning.  
- **MLB-CO4:** Evaluate models using stratified cross-validation, held-out test splits, and bias-variance checks to prevent data leakage and ensure generalization.  

---

## 1. Ensemble Selection by Training-Set Cross-Validation

All three baseline classifiers were evaluated using identical **5-fold StratifiedKFold (5-fold)** splits on the training partition (`n = 800` clips) with **macro F1** as the primary metric.

| Model | Scaling | Mean CV Macro F1 | Std | Mean CV Accuracy |
|---|---:|---:|---:|---:|
| Random Forest (default) | Unscaled | 0.6990 | 0.0252 | 0.7025 |
| XGBoost (default) | Unscaled | 0.6968 | 0.0466 | 0.7013 |
| Feedforward MLP (default) | StandardScaler | 0.7120 | 0.0249 | 0.7125 |

**Selected Ensemble for Tuning:** **Random Forest** (`random_forest`), chosen strictly from training-set CV macro F1 (`0.6990`) without touching the held-out test split (`n = 200`).

> **Why the held-out test set stays outside tuning:** If hyperparameter candidates were compared using held-out test scores, the search would implicitly overfit to the test split's specific 200 tracks, inflating reported accuracy and hiding generalization error. Holding those 200 tracks out until tuning completes gives an unbiased final benchmark.

---

## 2. Search Configuration & Budget

- **Search Method:** `RandomizedSearchCV` (chosen over exhaustive `GridSearchCV` so continuous/multi-parameter spaces across depth, learning rate/features, and subsampling can be explored efficiently within a fixed compute budget)
- **Primary Scoring Metric:** `f1_macro` (equal weight across all 10 GTZAN genres)
- **Random Seed:** `42`
- **Search Budget:** `25` sampled configurations × `5` CV folds = `125` model fits

### RandomizedSearchCV Search Space

| Hyperparameter | Candidate Values |
|---|---|
| `n_estimators` | `[100, 200, 300, 500]` |
| `max_depth` | `[None, 10, 15, 20, 30]` |
| `min_samples_split` | `[2, 4, 6, 10]` |
| `min_samples_leaf` | `[1, 2, 4]` |
| `max_features` | `['sqrt', 'log2', 0.3, 0.5]` |

---

## 3. Best Parameters

| Hyperparameter | Tuned Value |
|---|---|
| `n_estimators` | `200` |
| `min_samples_split` | `2` |
| `min_samples_leaf` | `1` |
| `max_features` | `0.5` |
| `max_depth` | `30` |

- **Default Random Forest CV Macro F1:** `0.6990`
- **Tuned Random Forest CV Macro F1:** `0.7099` (+1.09 percentage points)

### Sampled Configurations (by CV Macro F1 Rank)

| Rank | Trial | Mean CV Macro F1 (± Std) | Fold 1–5 Macro F1 | Parameters |
|---:|---:|---:|---|---|
| 1 | 21 | 0.7099 ± 0.0225 | 0.6955, 0.6870, 0.6924, 0.7400, 0.7343 | `n_estimators=200, min_samples_split=2, min_samples_leaf=1, max_features=0.5, max_depth=30` |
| 2 | 25 | 0.7060 ± 0.0195 | 0.6964, 0.6845, 0.7100, 0.7416, 0.6976 | `n_estimators=100, min_samples_split=2, min_samples_leaf=1, max_features=0.5, max_depth=20` |
| 3 | 11 | 0.6991 ± 0.0251 | 0.6828, 0.6787, 0.6791, 0.7425, 0.7124 | `n_estimators=100, min_samples_split=2, min_samples_leaf=1, max_features=sqrt, max_depth=20` |
| 4 | 24 | 0.6980 ± 0.0297 | 0.6751, 0.6663, 0.6833, 0.7443, 0.7209 | `n_estimators=300, min_samples_split=4, min_samples_leaf=1, max_features=0.5, max_depth=10` |
| 5 | 15 | 0.6971 ± 0.0319 | 0.6798, 0.6661, 0.6697, 0.7452, 0.7246 | `n_estimators=300, min_samples_split=4, min_samples_leaf=1, max_features=sqrt, max_depth=20` |
| 6 | 10 | 0.6962 ± 0.0235 | 0.6872, 0.6732, 0.6724, 0.7287, 0.7194 | `n_estimators=300, min_samples_split=10, min_samples_leaf=1, max_features=0.3, max_depth=30` |
| 7 | 13 | 0.6947 ± 0.0278 | 0.6776, 0.6780, 0.6627, 0.7349, 0.7203 | `n_estimators=300, min_samples_split=6, min_samples_leaf=2, max_features=sqrt, max_depth=10` |
| 8 | 1 | 0.6936 ± 0.0209 | 0.7067, 0.6542, 0.6914, 0.7125, 0.7034 | `n_estimators=100, min_samples_split=4, min_samples_leaf=2, max_features=log2, max_depth=30` |
| 9 | 7 | 0.6929 ± 0.0242 | 0.6951, 0.6754, 0.6568, 0.7180, 0.7190 | `n_estimators=500, min_samples_split=4, min_samples_leaf=2, max_features=sqrt, max_depth=10` |
| 10 | 5 | 0.6921 ± 0.0294 | 0.6700, 0.6662, 0.6693, 0.7361, 0.7190 | `n_estimators=500, min_samples_split=6, min_samples_leaf=1, max_features=0.5, max_depth=30` |
| 11 | 17 | 0.6917 ± 0.0192 | 0.6997, 0.6726, 0.6677, 0.6991, 0.7196 | `n_estimators=300, min_samples_split=10, min_samples_leaf=2, max_features=sqrt, max_depth=None` |
| 12 | 9 | 0.6900 ± 0.0261 | 0.6588, 0.6859, 0.6658, 0.7258, 0.7137 | `n_estimators=300, min_samples_split=4, min_samples_leaf=4, max_features=log2, max_depth=None` |
| 13 | 3 | 0.6883 ± 0.0211 | 0.6773, 0.6627, 0.6792, 0.7240, 0.6982 | `n_estimators=300, min_samples_split=10, min_samples_leaf=1, max_features=0.5, max_depth=10` |
| 14 | 23 | 0.6880 ± 0.0308 | 0.6671, 0.6549, 0.6765, 0.7425, 0.6988 | `n_estimators=100, min_samples_split=2, min_samples_leaf=2, max_features=0.5, max_depth=20` |
| 15 | 6 | 0.6871 ± 0.0156 | 0.6755, 0.6622, 0.6967, 0.7015, 0.6996 | `n_estimators=200, min_samples_split=4, min_samples_leaf=2, max_features=log2, max_depth=10` |
| 16 | 14 | 0.6864 ± 0.0294 | 0.6801, 0.6578, 0.6528, 0.7220, 0.7192 | `n_estimators=500, min_samples_split=6, min_samples_leaf=4, max_features=0.5, max_depth=30` |
| 17 | 16 | 0.6862 ± 0.0256 | 0.6747, 0.6633, 0.6635, 0.7302, 0.6993 | `n_estimators=300, min_samples_split=10, min_samples_leaf=1, max_features=0.5, max_depth=15` |
| 18 | 12 | 0.6838 ± 0.0282 | 0.6729, 0.6532, 0.6614, 0.7295, 0.7019 | `n_estimators=500, min_samples_split=2, min_samples_leaf=2, max_features=log2, max_depth=None` |
| 19 | 22 | 0.6828 ± 0.0268 | 0.6798, 0.6472, 0.6677, 0.7278, 0.6913 | `n_estimators=100, min_samples_split=6, min_samples_leaf=2, max_features=0.3, max_depth=None` |
| 20 | 19 | 0.6816 ± 0.0339 | 0.6521, 0.6497, 0.6621, 0.7321, 0.7119 | `n_estimators=200, min_samples_split=2, min_samples_leaf=2, max_features=sqrt, max_depth=30` |
| 21 | 18 | 0.6801 ± 0.0148 | 0.6594, 0.6722, 0.6783, 0.7035, 0.6869 | `n_estimators=100, min_samples_split=2, min_samples_leaf=4, max_features=log2, max_depth=15` |
| 22 | 4 | 0.6774 ± 0.0370 | 0.6694, 0.6192, 0.6662, 0.7044, 0.7278 | `n_estimators=200, min_samples_split=10, min_samples_leaf=2, max_features=0.3, max_depth=30` |
| 23 | 20 | 0.6767 ± 0.0207 | 0.6703, 0.6531, 0.6590, 0.7076, 0.6935 | `n_estimators=100, min_samples_split=10, min_samples_leaf=4, max_features=0.3, max_depth=30` |
| 24 | 8 | 0.6751 ± 0.0302 | 0.6662, 0.6212, 0.6856, 0.7081, 0.6946 | `n_estimators=300, min_samples_split=10, min_samples_leaf=4, max_features=0.3, max_depth=10` |
| 25 | 2 | 0.6736 ± 0.0217 | 0.6786, 0.6345, 0.6742, 0.6800, 0.7010 | `n_estimators=200, min_samples_split=10, min_samples_leaf=4, max_features=log2, max_depth=15` |

---

## 4. Held-Out Test Comparison: Default vs Tuned Random Forest

Evaluated once on the locked held-out test split (`n = 200`, 20 tracks per genre):

| Metric | Default Random Forest | Tuned Random Forest | Change |
|---|---:|---:|---:|
| **Held-Out Macro F1** | **0.6925** | **0.6910** | **-0.14 pp** |
| Held-Out Macro Precision | 0.6938 | 0.6937 | -0.01 pp |
| Held-Out Macro Recall | 0.7000 | 0.7000 | +0.00 pp |
| Held-Out Accuracy | 0.7000 | 0.7000 | +0.00 pp |

### Interpretation of Observed Change

Although tuning improved or matched cross-validation macro F1 (+1.09 pp), held-out test macro F1 changed by -0.14 percentage points on these 200 test tracks. On a 1,000-clip dataset (200 held-out clips, where a single track flip changes overall accuracy by 0.50 pp), small differences between CV gains and test deltas reflect finite-sample variance rather than a pipeline bug—and reporting the exact unadjusted delta preserves experimental honesty.
