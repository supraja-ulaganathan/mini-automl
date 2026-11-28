import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression

from src.preprocessing import build_preprocessor, clean
from src.profiling import detect_task, get_warnings, profile
from src.trainer import run_experiment


# ---------- task detection ----------
def test_detect_text_target_is_classification():
    assert detect_task(pd.Series(["a", "b", "c", "a"] * 10)) == "classification"


def test_detect_binary_ints_is_classification():
    assert detect_task(pd.Series([0, 1] * 20)) == "classification"


def test_detect_continuous_is_regression():
    assert detect_task(pd.Series(np.random.rand(100) * 1000)) == "regression"


# ---------- profiling and warnings ----------
def test_profile_counts():
    df = pd.DataFrame({"a": [1, 2, 2], "b": ["x", "y", "y"]})
    p = profile(df)
    assert p["rows"] == 3 and p["cols"] == 2


def test_warns_on_id_and_imbalance():
    df = pd.DataFrame({"id": range(100),
                       "x": np.random.rand(100),
                       "y": [0] * 95 + [1] * 5})
    warns = get_warnings(df, "y", "classification")
    assert any("ID" in w for w in warns)
    assert any("Imbalanced" in w for w in warns)


# ---------- cleaning ----------
def test_clean_drops_id_and_constant_columns():
    df = pd.DataFrame({"id": range(50), "const": 1,
                       "x": np.random.rand(50), "y": [0, 1] * 25})
    X, y, dropped = clean(df, "y")
    assert "id" in dropped and "const" in dropped
    assert list(X.columns) == ["x"]


def test_clean_converts_number_text_columns():
    values = ["1.5", "2.5", "3.5"] * 34 + [" "]          # one blank like TotalCharges
    df = pd.DataFrame({"charges": values,
                       "x": np.random.rand(103),
                       "y": [0, 1] * 51 + [0]})
    X, y, dropped = clean(df, "y")
    assert pd.api.types.is_numeric_dtype(X["charges"])


def test_preprocessor_leaves_no_missing_values():
    X = pd.DataFrame({"a": [1, np.nan, 3, 4], "b": ["x", None, "y", "x"]})
    out = build_preprocessor(X).fit_transform(X)
    assert not np.isnan(out).any()


# ---------- end to end ----------
def test_classification_beats_baseline():
    Xa, ya = make_classification(n_samples=300, n_features=8,
                                 n_informative=5, random_state=0)
    X = pd.DataFrame(Xa, columns=[f"f{i}" for i in range(8)])
    exp = run_experiment(X, pd.Series(ya), "classification")
    assert len(exp["results"]) == 5
    assert "Baseline" not in exp["best_name"]
    assert exp["test_scores"]["accuracy"] > 0.6


def test_regression_runs_and_reports_r2():
    Xa, ya = make_regression(n_samples=300, n_features=6, noise=10, random_state=0)
    X = pd.DataFrame(Xa, columns=[f"f{i}" for i in range(6)])
    exp = run_experiment(X, pd.Series(ya), "regression")
    assert "r2" in exp["test_scores"]
    assert exp["test_scores"]["r2"] > 0.5