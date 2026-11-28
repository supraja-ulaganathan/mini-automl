import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

#clean removes rows with no target value and duplicate rows. It drops columns that are more than 50% empty, constant, or ID-like. It also converts number-looking text (very common in the Telco churn file's TotalCharges) into real numbers.
def clean(df: pd.DataFrame, target: str):
    """Drop unusable rows/columns. Returns X, y and a list of dropped columns."""
    df = df.dropna(subset=[target]).drop_duplicates()
    y = df[target]
    X = df.drop(columns=[target])

    dropped = []
    for col in X.columns:
        mostly_missing = X[col].isna().mean() > 0.5
        constant = X[col].nunique() <= 1
        id_like = X[col].nunique() == len(X) and not pd.api.types.is_float_dtype(X[col])
        if mostly_missing or constant or id_like:
            dropped.append(col)
    X = X.drop(columns=dropped)

    # Text columns that are really numbers (e.g. "29.85") become numeric
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]) and not pd.api.types.is_bool_dtype(X[col]):
            converted = pd.to_numeric(X[col], errors="coerce")
            if converted.notna().mean() > 0.95:
                X[col] = converted
    return X, y, dropped


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Recipe: fill missing values, scale numbers, one-hot encode categories."""
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
     #Numeric pipeline: fills missing values with the median (robust to outliers), then scales so no column dominates just because its numbers are bigger.
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
     # Categorical pipeline: fills missing values with the most common value, then one-hot encodes, turning Sex = male/female into 0/1 columns
      # min_frequency=0.01 groups very rare categories into one bucket, so a column like Ticket doesn't explode into hundreds of columns.
      # handle_unknown="ignore" stops the app from crashing if a new category appears at prediction time.
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore",
                                 min_frequency=0.01,
                                 sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])