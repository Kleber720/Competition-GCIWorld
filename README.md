# Home Credit Default Risk — GCI Global 2026

**Author:** Kleber Amaro (`KleberAmaro`)  
**Competition:** In-Class Competition — Home Credit Default Risk (GCI Global 2026)  
**Task:** Binary Classification — Predict customer loan default probability (`TARGET = 1`)  
**Evaluation Metric:** **ROC-AUC** (*Area Under the Receiver Operating Characteristic Curve*)

---

## Overview

This repository contains an end-to-end, fully reproducible Machine Learning pipeline built for the **Home Credit Default Risk** in-class competition (**GCI Global 2026**). Using exclusively the official tabular dataset provided by the competition (`171,202` training records and `61,500` test records across `32` base features), the solution implements exploratory data analysis, domain-driven credit risk feature engineering, leak-free nested out-of-fold target encoding, Optuna hyperparameter optimization, 5-fold stratified GBDT modeling (`LightGBM`, `XGBoost`, and `CatBoost`), and probability ensembling.

---

## Validation & Ensemble Results (5-Fold Stratified CV, `SEED = 42`)

All models were trained and evaluated on identical **5-Fold Stratified Cross-Validation** splits (`SEED = 42`), with zero data leakage between training and validation/test sets:

| Rank | Model / Candidate | Type | Fold Mean AUC (± Std) | Overall OOF ROC-AUC | Gain vs. Best Single |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **Simplex Weighted Blend** (`0.14 LGB + 0.50 XGB + 0.36 CAT`) | **Ensemble** | — | **0.76171** | **+0.00090** |
| 2 | OOF Logistic Stacking (Log-Odds Meta-Learner) | Ensemble | — | 0.7616 | +0.0008 |
| 3 | Equal-Weight Probability Average | Ensemble | — | 0.7616 | +0.0008 |
| 4 | XGBoost (`tree_method="hist"`) | Single GBDT | `0.76083 ± 0.00359` | 0.76081 | Baseline Best |
| 5 | CatBoost (Symmetric Trees + Native Categoricals) | Single GBDT | `0.75972 ± 0.00318` | 0.75966 | -0.00115 |
| 6 | LightGBM (Optuna TPE Tuned, 12 Trials) | Single GBDT | `0.75960 ± 0.00300` | 0.75953 | -0.00128 |

`Simplex_Weighted_Blend` achieved the highest Out-of-Fold ROC-AUC (**`0.76171`**) and was automatically selected to generate `output/submission.csv`.

---

## Pipeline Architecture

1. **Setup & Reproducibility**
   - Deterministic seed fixation (`SEED = 42`) across Python, NumPy, Scikit-Learn, Optuna (`TPESampler`), LightGBM, XGBoost, and CatBoost.
   - Hybrid Local & Google Colab path resolution (`resolve_project_dir`) and safe numeric memory downcasting (`reduce_mem_usage` via `pd.to_numeric`).

2. **Loading & Exploratory Data Analysis (EDA)**
   - Cross-referenced data dictionary (`HomeCredit_columns_description.xlsx`) across 6 semantic feature groups.
   - Missing value and sentinel code audit:
     - `DAYS_EMPLOYED == 365243` (`18.05%` train / `17.18%` test) matching `ORGANIZATION_TYPE == "XNA"` 1-to-1 (`5.42%` default rate vs. `8.66%` active).
     - `OWN_CAR_AGE >= 60` artificial outliers (`1,826` train / `673` test).
     - `AMT_REQ_CREDIT_BUREAU_QRT > 50` extreme outlier (`261` in train) and `"XNA"` / `"Unknown"` categorical tokens.

3. **Leak-Free Preprocessing & Feature Engineering (`187` Features per Fold)**
   - **Missingness & Anomaly Flags:** `EXT_SOURCE_NAN_COUNT`, `HAS_CAR_FLAG`, `OWN_CAR_AGE_OUTLIER_FLAG`, `DAYS_EMPLOYED_ANOM`, `HAS_BUREAU_INFO_FLAG`.
   - **Financial & Credit Ratios:** Debt-to-income (`CREDIT_TO_INCOME_RATIO`), annuity burden (`ANNUITY_TO_INCOME_RATIO`), implied loan duration (`CREDIT_TERM_YEARS`), loan-to-goods markup (`CREDIT_TO_GOODS_RATIO`, `CREDIT_MINUS_GOODS`), disposable income, and household per-capita ratios.
   - **Temporal Stability Ratios:** Positive year conversions (`AGE_YEARS`, `EMPLOYED_YEARS`, etc.) and ratios of career tenure, car age, registration, ID renewal, and phone change relative to client age.
   - **External Score Interactions (`EXT_SOURCE_1/2/3`):** Row-wise aggregations (`mean`, `std`, `min`, `max`, `sum`, `range`), pairwise products and differences, and cross-domain interactions with age and credit leverage.
   - **Train-Only Group Aggregations & Categorical Encodings:** Peer-group `mean`/`std`/diff/ratio across `NAME_INCOME_TYPE`, `NAME_EDUCATION_TYPE`, `OCCUPATION_TYPE`, and `ORGANIZATION_TYPE` fitted strictly on `train`, alongside frequency encoding, sanitized one-hot encoding, non-negative ordinal encoding (`0..K`), and **nested 5-fold Out-of-Fold Smoothed Target Encoding (`m = 20.0`)** computed strictly inside each outer training split.

4. **Validation, Optuna Tuning & Multi-GBDT Training**
   - 5-Fold Stratified Cross-Validation (`StratifiedKFold`).
   - Deterministic Optuna TPE hyperparameter search for `LightGBM` (`12` trials), followed by full 5-fold training of `LightGBM`, `XGBoost`, and `CatBoost` with early stopping.

5. **Probability Ensembling & Diagnostics**
   - Comparison of Equal-Weight Averaging, Simplex Grid Search (`step = 0.02`), and 5-Fold Out-of-Fold Logistic Stacking over base model log-odds.
   - Calibration verification comparing Train OOF and Test probability distributions.

6. **Submission Validation & Automated `.zip` Packaging**
   - Strict schema assertions (`61,500` rows, `SK_ID_CURR,TARGET`, zero `NaN`/`±inf`, `[0, 1]` bounds) exported to `output/submission.csv`.
   - Automated compression and integrity verification (`zipfile.ZipFile.testzip()`) generating `tutorial.zip` (containing the executed `tutorial.ipynb`).

---

## Repository Structure

```text
├── input/
│   ├── train.csv                           # Official training dataset (171,202 × 34)
│   ├── test.csv                            # Official test dataset (61,500 × 33)
│   └── sample_submission.csv               # Official submission template (61,500 × 2)
├── output/
│   ├── submission.csv                      # Final validated test predictions
│   └── tutorial.zip                        # Copy of packaged reproducible notebook
├── HomeCredit_columns_description.xlsx     # Official feature dictionary
├── README.ipynb                            # Official competition instructions notebook
├── tutorial.ipynb                          # Final executed reproducible notebook
├── solution.ipynb                          # Synchronized copy of final executed notebook
├── tutorial.zip                            # Final ZIP archive for Honors/Outstanding submission
└── README.md                               # Project documentation
```

---

## How to Reproduce

### 1. Local Execution

```bash
pip install numpy pandas matplotlib seaborn openpyxl scikit-learn lightgbm xgboost catboost optuna jupyter
```

Open `tutorial.ipynb` (or `solution.ipynb`) in Jupyter / VS Code and run all cells from top to bottom. The pipeline will automatically reproduce `output/submission.csv` and `tutorial.zip`.

### 2. Google Colab Execution

Upload the repository folder to Google Drive (default path `/content/drive/MyDrive/competition`, configurable via `COLAB_PROJECT_PATH` in Section 1.3), open `tutorial.ipynb` in Google Colab, and select **Runtime → Run all**. Missing packages (`catboost`, `optuna`, etc.) are automatically installed in Section 4.1.

---

## Competition Rules Compliance

- **No External Data:** Relies strictly on `input/train.csv` and `input/test.csv`.
- **No Hand-Labeling:** 100% of test probabilities are produced automatically by the trained ensemble model without manual post-processing overrides.
- **Reproducibility:** Fixed `SEED = 42` across every split, encoder, optimizer, and model.
- **Source Attribution:** Official course starter conventions from `tutorial.ipynb` are explicitly cited in code and markdown cells.
