import io
import os
import warnings

import joblib
import pandas as pd
import streamlit as st

from src.explain import shap_plots
from src.preprocessing import clean
from src.profiling import detect_task, get_warnings, profile
from src.report import build_report
from src.trainer import run_experiment

warnings.filterwarnings("ignore")
os.makedirs("reports", exist_ok=True)
MAX_MB = 20

st.set_page_config(page_title="Mini AutoML", layout="wide")
st.title("Mini AutoML Platform")
st.caption("Upload a CSV, pick a target column, and get a model comparison with "
           "explanations. Your file is processed in memory and not stored.")

file = st.file_uploader("Upload a CSV file", type="csv")

if file:
    if file.size > MAX_MB * 1024 * 1024:
        st.error(f"File too large (limit {MAX_MB} MB).")
        st.stop()
    try:
        df = pd.read_csv(file)
    except Exception as e:
        st.error(f"Could not read this file as CSV: {e}")
        st.stop()
    if df.shape[1] < 2 or len(df) < 30:
        st.error("Need at least 2 columns and 30 rows.")
        st.stop()

    st.subheader("Preview")
    st.dataframe(df.head())

    target = st.selectbox("Target column (what do you want to predict?)", df.columns)
    task = detect_task(df[target])
    st.info(f"Detected task: **{task}**")

    if task == "classification" and df[target].nunique() > 20:
        st.error("This target has more than 20 classes. Please pick another column.")
        st.stop()

    prof = profile(df)
    warns = get_warnings(df, target, task)
    for w in warns:
        st.warning(w)

    if st.button("Run AutoML"):
        with st.spinner("Cleaning, training and comparing models..."):
            X, y, dropped = clean(df, target)
            exp = run_experiment(X, y, task)
            try:
                shap_paths = shap_plots(exp["best_pipe"], exp["X_test"])
            except Exception as e:
                shap_paths = None
                

        st.subheader("Model comparison (5-fold cross-validation)")
        st.dataframe(exp["results"], use_container_width=True)
        scores_text = " | ".join(f"{k}: {v}" for k, v in exp["test_scores"].items())
        st.success(f"Best model: {exp['best_name']} | Hold-out test: {scores_text}")

        if shap_paths:
            st.subheader("What drives predictions (SHAP)")
            c1, c2 = st.columns(2)
            c1.image(shap_paths["bar"])
            c2.image(shap_paths["beeswarm"])
        else:
            st.info("SHAP explanation not available for this model.")

        report = build_report(file.name, target, task, prof, warns, dropped, exp, shap_paths)
        st.download_button("Download report (HTML)", report,
                           "automl_report.html", "text/html")
        buf = io.BytesIO()
        joblib.dump(exp["best_pipe"], buf)
        st.download_button("Download trained model (.joblib)",
                           buf.getvalue(), "best_model.joblib")