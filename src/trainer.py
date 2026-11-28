import time
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import (train_test_split, cross_validate,
                                     StratifiedKFold, KFold)
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import (accuracy_score, f1_score, mean_squared_error,
                             r2_score, mean_absolute_error)
from .preprocessing import build_preprocessor
# Baseline (dummy) model: always predicts the majority class. Any real model must beat it, or it has learned nothing.
# 5-fold cross-validation: the training data is split 5 ways, and each model is trained and scored 5 times. This is more trustworthy than one lucky split.
# Hold-out test set (20%): touched only once, at the end, to give an honest final score.

SEED = 42


def get_models(task):
    if task == "classification":
        return {
            "Baseline (majority)": DummyClassifier(strategy="most_frequent"),
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
            "XGBoost": XGBClassifier(n_estimators=200, random_state=SEED, verbosity=0),
            "LightGBM": LGBMClassifier(n_estimators=200, random_state=SEED, verbose=-1),
        }
    return {
        "Baseline (mean)": DummyRegressor(),
        "Ridge Regression": Ridge(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
        "XGBoost": XGBRegressor(n_estimators=200, random_state=SEED, verbosity=0),
        "LightGBM": LGBMRegressor(n_estimators=200, random_state=SEED, verbose=-1),
    }


def run_experiment(X, y, task):
    label_encoder = None
    if task == "classification":
        label_encoder = LabelEncoder()
        y = pd.Series(label_encoder.fit_transform(y), index=y.index)
        n_classes = y.nunique()
        scoring = {"accuracy": "accuracy", "f1_macro": "f1_macro",
                   "roc_auc": "roc_auc" if n_classes == 2 else "roc_auc_ovr"}
        primary, higher_is_better = "f1_macro", True
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        strat = y
    else:
        scoring = {"rmse": "neg_root_mean_squared_error",
                   "mae": "neg_mean_absolute_error", "r2": "r2"}
        primary, higher_is_better = "rmse", False
        cv = KFold(5, shuffle=True, random_state=SEED)
        strat = None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=strat)

    rows, fitted = [], {}
    for name, model in get_models(task).items():
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("model", model)])
        start = time.time()
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        row = {"model": name}
        for m in scoring:
            vals = cv_res[f"test_{m}"]
            if m in ("rmse", "mae"):
                vals = -vals          # sklearn reports errors as negatives
            row[f"{m}_mean"] = round(vals.mean(), 4)
            row[f"{m}_std"] = round(vals.std(), 4)
        row["train_time_s"] = round(time.time() - start, 2)
        rows.append(row)
        fitted[name] = pipe

    results = pd.DataFrame(rows).sort_values(f"{primary}_mean",
                                             ascending=not higher_is_better)
    best_name = results.iloc[0]["model"]
    best_pipe = fitted[best_name].fit(X_train, y_train)

    # Final honest score on data never used for model selection
    pred = best_pipe.predict(X_test)
    if task == "classification":
        test = {"accuracy": accuracy_score(y_test, pred),
                "f1_macro": f1_score(y_test, pred, average="macro")}
    else:
        test = {"rmse": mean_squared_error(y_test, pred) ** 0.5,
                "mae": mean_absolute_error(y_test, pred),
                "r2": r2_score(y_test, pred)}

    return {"results": results, "best_name": best_name, "best_pipe": best_pipe,
            "test_scores": {k: round(float(v), 4) for k, v in test.items()},
            "X_test": X_test, "label_encoder": label_encoder, "primary": primary}