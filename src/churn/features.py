import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
SERVICES = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def make_preprocessor(cat_cols: list[str], num_cols: list[str] | None = None) -> ColumnTransformer:
    num_cols = NUM if num_cols is None else num_cols
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)])


def add_features(
    df: pd.DataFrame, is_new: bool = False, n_services: bool = False, drop_total: bool = False
) -> pd.DataFrame:
    """Row-wise feature engineering. It uses no statistics from other rows, so it cannot leak."""
    out = df.copy()
    if is_new:
        out["is_new"] = (out["tenure"] < 6).astype(int)
    if n_services:
        out["n_services"] = (out[SERVICES] == "Yes").sum(axis=1)
    if drop_total:
        out = out.drop(columns=["TotalCharges"])
    return out
