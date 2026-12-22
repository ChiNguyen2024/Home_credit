# Home Credit Default Risk

![Python](https://img.shields.io/badge/Python-3.12-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-gradient%20boosting-brightgreen)
![Optuna](https://img.shields.io/badge/Optuna-hyperparameter%20tuning-blueviolet)
![SHAP](https://img.shields.io/badge/SHAP-explainability-orange)
![ROC-AUC](https://img.shields.io/badge/CV%20ROC--AUC-0.7788-success)

A binary classification project that predicts which loan applicants will default, using the application form and aggregated credit history from three supporting tables. The focus is on ranking applicants by risk on an imbalanced dataset (about 8% defaulters) and on measuring honestly how much each source of data improves that ranking.

## Business Problem

Home Credit lends to people with little or no credit history, so approval decisions cannot rely on classic bureau data alone. The challenge is asymmetric: approving a borrower who defaults means direct financial loss, while rejecting a reliable borrower means a lost customer. This project builds a model that ranks applicants by default risk so that manual review and approval thresholds can be set where the trade-off suits the lender. Accuracy was deliberately avoided as a metric, since a model that predicts "repays" for everyone is already 92% accurate; ROC-AUC measures the quality of the ranking instead.

## Data

The [Home Credit Default Risk dataset](https://www.kaggle.com/competitions/home-credit-default-risk/data) contains 307,511 training applicants and 48,744 test applicants.

* `application_train` / `application_test` — main table, one row per loan application (122 columns), with the target `TARGET` (0 = repaid, 1 = default) in the training file
* `bureau` — previous credits reported by other financial institutions
* `installments_payments` — repayment history of previous Home Credit loans (13.6M rows)
* `previous_application` — previous applications at Home Credit (1.67M rows)

The tables `POS_CASH_balance`, `credit_card_balance` and `bureau_balance` were not used.

The dataset is not included in this repository due to size. Download it from Kaggle and extract the files into a `data/` folder in the project root.

## Workflow

1. EDA — inspected table size, data types and missing values; found building-related columns that are 66-70% empty and a placeholder value (365243) in `DAYS_EMPLOYED`, replaced with NaN
2. Baseline — compared a dummy classifier (ROC-AUC 0.50) with a LightGBM model using native categorical handling, evaluated with stratified 5-fold cross-validation
3. Interpretability — SHAP analysis to identify the strongest drivers of predicted default risk
4. Feature engineering — tested ratio features (credit to income, annuity to income, employment to age), which added no signal; aggregated `bureau`, `installments_payments` and `previous_application` to one row per applicant and left-joined them to the main table (120 to 151 features)
5. Hyperparameter tuning — Optuna search (20 trials, fixed seed, 100,000-row sample, 3-fold CV), followed by a final model with 1,000 trees and a lower learning rate, confirmed with the full 5-fold CV
6. Submission — final model trained on all data, predictions submitted to Kaggle as a late submission

| Step | ROC-AUC (5-fold CV) |
|---|---|
| Dummy classifier | 0.5000 ± 0.0000 |
| Baseline LightGBM, `application_train` | 0.7580 ± 0.0043 |
| + ratio features | 0.7578 ± 0.0046 |
| + `bureau` | 0.7612 ± 0.0042 |
| + `installments_payments` | 0.7677 ± 0.0028 |
| + `previous_application` | 0.7756 ± 0.0036 |
| + Optuna tuning (final model) | **0.7788 ± 0.0031** |

## Key Findings

* Final cross-validated ROC-AUC = 0.7788 ± 0.0031, meaning the model ranks a random defaulter above a random repayer in about 78% of pairs, which supports prioritizing manual review rather than fully automated decisions
* Credit history added far more than feature tricks: ratio features gave no gain, while the three history tables raised the score by 0.0176; `previous_application` (+0.0079) and `installments_payments` (+0.0065) contributed the most, and the `bureau` gain (+0.0032) is within fold-to-fold noise
* SHAP identified the external scores (`EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3`) as the dominant drivers, followed by `AMT_GOODS_PRICE`, `AMT_CREDIT` and `DAYS_EMPLOYED`; higher external scores lower predicted risk, while larger credit amounts raise it
* Hyperparameter tuning added +0.0032, about one fold standard deviation, so the main improvement came from the data and not from the model settings
* A Kaggle late submission, made with an earlier tuning run whose parameters differed slightly, scored 0.776 on the public and 0.77 on the private leaderboard; the private score is about 0.009 below the CV estimate because the Kaggle test split is not random and the features and hyperparameters were selected on the same folds
* Next steps: aggregate the remaining tables, compare XGBoost and CatBoost with a blend, and serve the final model as an API (FastAPI and Docker)

![SHAP summary](shap_summary.png)

## Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `LightGBM` · `Optuna` · `SHAP` · `matplotlib` · `seaborn`

## Repository Structure

```
Home_credit/
├── home_credit.ipynb    # main notebook (EDA → baseline → SHAP → feature engineering → tuning → submission)
├── shap_summary.png     # SHAP summary plot of the baseline model
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run

```
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
.venv\Scripts\activate         # Windows
pip install -r requirements.txt
```

Download the dataset from Kaggle into a `data/` folder in the project root, then run the notebook top to bottom. The Optuna search and the cross-validation cells are the slowest.
