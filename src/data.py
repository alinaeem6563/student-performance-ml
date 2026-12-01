"""Loading data and splitting it into features (X) and target (y)."""
import pandas as pd
from src.config import RAW_DIR, SUBJECT_FILES, DEFAULT_SUBJECT, TARGET, DROP_COLS


def load_data(subject=DEFAULT_SUBJECT):
    """Read a UCI CSV. NOTE: the files use ';' (semicolon) as separator."""
    return pd.read_csv(RAW_DIR / SUBJECT_FILES[subject], sep=";")


def split_xy(df, drop_cols=DROP_COLS, target=TARGET):
    """X = predictors (without target and without leakage columns), y = target."""
    X = df.drop(columns=[target] + list(drop_cols))
    y = df[target]
    return X, y
