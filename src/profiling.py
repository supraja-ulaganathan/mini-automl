import pandas as pd

#profile counts rows, columns, duplicate rows, missing-value percentages and column types.
def profile(df: pd.DataFrame) -> dict:
    """Basic summary of the uploaded data."""
    return {
        "rows": len(df),
        "cols": df.shape[1],
        "duplicates": int(df.duplicated().sum()),
        "missing_pct": (df.isna().mean() * 100).round(1).to_dict(),
        "dtypes": df.dtypes.astype(str).to_dict(),
    }

#detect_task looks at the target column. Text, true/false, or a few distinct whole numbers (like 0/1) means classification. Many different numbers (like house prices) means regression.
def detect_task(y: pd.Series) -> str:
    """Decide classification vs regression from the target column."""
    if y.dtype == "object" or y.dtype.name in ("category", "bool"):
        return "classification"
    if pd.api.types.is_integer_dtype(y) and y.nunique() <= 15:
        return "classification"
    if y.nunique() <= 2:
        return "classification"
    return "regression"

#get_warnings flags problems: too few rows, columns that are mostly empty, ID-like columns (every value unique, which would make the model memorize instead of learn), constant columns, and imbalanced classes.
def get_warnings(df: pd.DataFrame, target: str, task: str) -> list[str]:
    """Return a list of human-readable problems found in the data."""
    warns = []
    if len(df) < 100:
        warns.append(f"Only {len(df)} rows: results will be unreliable.")
    if df[target].isna().any():
        warns.append("Target has missing values; those rows will be dropped.")
    for col in df.columns.drop(target):
        miss = df[col].isna().mean()
        if miss > 0.5:
            warns.append(f"'{col}' is {miss:.0%} missing and will be dropped.")
        if df[col].nunique() == len(df):
            warns.append(f"'{col}' looks like an ID (all unique) and will be dropped.")
        if df[col].nunique() <= 1:
            warns.append(f"'{col}' is constant and will be dropped.")
    if task == "classification":
        share = df[target].value_counts(normalize=True)
        if share.min() < 0.1:
            warns.append(
                f"Imbalanced target: smallest class is {share.min():.1%}. "
                "Use F1/ROC-AUC, not accuracy."
            )
    return warns