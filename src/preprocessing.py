"""Preprocessing inside a scikit-learn ColumnTransformer.

Fitted inside a Pipeline, so imputation/scaling/encoding statistics are learned
ONLY from training folds (no data leakage).
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def build_preprocessor(X, scale=True, log_absences=False):
    # Robust to pandas 2 ('object') and pandas 3 ('str') text dtypes:
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    # 'absences' is right-skewed -> optional separate log1p branch (only that column)
    log_cols = ["absences"] if (log_absences and "absences" in num_cols) else []
    plain_num = [c for c in num_cols if c not in log_cols]

    def num_pipe(log=False):
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if log:
            steps.append(("log", FunctionTransformer(np.log1p)))
        if scale:
            steps.append(("scaler", StandardScaler()))
        return Pipeline(steps)

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
    ])

    transformers = [("num", num_pipe(), plain_num), ("cat", cat_pipe, cat_cols)]
    if log_cols:
        transformers.insert(1, ("num_log", num_pipe(log=True), log_cols))
    return ColumnTransformer(transformers)
