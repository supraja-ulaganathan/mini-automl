# Mini AutoML Platform

Upload a CSV, pick a target column, and get a cleaned dataset, a cross-validated comparison of several models against a baseline, SHAP explanations, and a downloadable report and trained model.

**Live demo:** coming soon 
*(Free hosting, so the first load may take a minute if the app has been asleep.)*

![App screenshot]soon..

## Problem statement

Many people have tabular data but no machine learning expertise, and the usual notebook workflow (clean, encode, train, compare, explain) is easy to get subtly wrong. This app automates that workflow with safe defaults, so a user gets a trustworthy baseline and an explanation of what drives it in a few minutes.

## Features

- **Data profiling:** rows, columns, duplicates, missing values and column types.
- **Automatic task detection:** classification or regression, chosen from the target column.
- **Warnings:** flags ID-like columns, constant columns, columns that are mostly empty, tiny datasets and imbalanced classes.
- **Automatic cleaning:** drops unusable columns, converts number-like text (for example `"29.85"`) to numbers, imputes missing values, scales numbers and one-hot encodes categories.
- **Fair model comparison:** 4 models plus a baseline, same split and same preprocessing, 5-fold cross-validation.
  - Classification: Logistic Regression, Random Forest, XGBoost, LightGBM, majority-class baseline
  - Regression: Ridge, Random Forest, XGBoost, LightGBM, mean baseline
- **Honest final score:** the best model is scored once on a 20% hold-out set that was never used for model selection.
- **Explainability:** SHAP bar and beeswarm plots for the best model.
- **Downloads:** an HTML report and the trained pipeline (`.joblib`).
- **Input safety:** 20 MB file limit, clear errors for bad CSVs, too few rows, or targets with more than 20 classes. Files are processed in memory and not stored.

## How it works

```
CSV upload -> validation -> profiling and warnings -> cleaning
-> scikit-learn Pipeline (preprocessing + model) -> 5-fold CV on training split
-> pick best by F1 (classification) or RMSE (regression)
-> score once on hold-out set -> SHAP -> report + model download
```

**Why preprocessing lives inside the Pipeline:** cross-validation refits the whole pipeline on every training fold, so imputation and scaling statistics are learned only from training rows. Preprocessing the full dataset first would leak test-set information and inflate scores.

## Results

Measured by running the app on the datasets below. CV = 5-fold cross-validation on the 80% training split. Hold-out = the 20% test split, scored once.

| Dataset | Target | Task | Baseline (CV) | Best model | Best (CV) | Hold-out |
|---|---|---|---|---|---|---|
| Titanic (891 rows) | `Survived` | Binary classification | F1 0.381 | LightGBM | F1 0.800 | Acc 0.788, F1 0.775 |
| Telco customers, trimmed (7,043 rows) | `OnlineSecurity` | 3-class classification | F1 0.221 | Logistic Regression | F1 0.782 | Acc 0.782, F1 0.788 |
| Telco customers, trimmed (7,043 rows) | `tenure` | Regression | n/a | Ridge Regression | n/a | RMSE 20.9, MAE 17.9, R² 0.31 |

Notes on these results:

- On Titanic the top four models are within about 2 points of each other, and the cross-validation standard deviation (about 0.02) is as large as the gaps, so "best model" is only a slight edge there.
- On the Telco file a simple Logistic Regression beat the boosted trees. That is common on small, mostly categorical data, and it is why the app compares several models.
- The Telco file used here was a trimmed copy (10 columns, no contract or charges columns), so the `tenure` model is weak (R² 0.31). That reflects the data, not the pipeline.

## Run locally

```bash
git clone https://github.com/YOUR_USERNAME/mini-automl.git
cd mini-automl
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Run the tests:

```bash
python -m pytest -q -W ignore
```

Docker (optional):

```bash
docker build -t mini-automl .
docker run -p 7860:7860 mini-automl
```

## Project structure

```
mini-automl/
├── app.py               # Streamlit interface
├── src/
│   ├── profiling.py     # profiling, task detection, warnings
│   ├── preprocessing.py # cleaning and the preprocessing recipe
│   ├── trainer.py       # model comparison, cross-validation, hold-out score
│   ├── explain.py       # SHAP plots
│   └── report.py        # HTML report
├── tests/               # unit and end-to-end tests
├── Dockerfile
├── packages.txt         # system library for LightGBM on Streamlit Cloud
└── requirements.txt
```

## Limitations

- Tabular data only: no text columns, images or time series (rows are treated as independent).
- No hyperparameter tuning; models use sensible fixed settings.
- For multiclass targets, SHAP explains a single class (the last one alphabetically).
- One-hot encoding splits a yes/no column into two near-identical SHAP bars.
- Task detection is a heuristic (for example, an integer target with 15 or fewer values is treated as classification), so check the detected task before running.
- SHAP plots are written to a shared `reports/` folder, so two simultaneous users could overwrite each other's images.
- Uploads are limited to 20 MB, and the free host has about 1 GB of memory.
- SHAP shows what the model relies on, not what causes the outcome.

## Possible next steps

- Hyperparameter tuning (Optuna) for the top models
- Target-leakage and data-drift checks
- Let the user choose which class SHAP explains
- Benchmark against PyCaret or AutoGluon on public OpenML datasets
- Unique temporary files per session for plots

## Tech stack

Python, pandas, scikit-learn, XGBoost, LightGBM, SHAP, matplotlib, Streamlit, joblib, pytest, Docker