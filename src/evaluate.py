"""Training, tuning, cross-validation and test-set evaluation."""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, RepeatedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.config import CV_REPEATS, CV_SPLITS, RANDOM_STATE
from src.preprocessing import build_preprocessor


def run_regression(models, X_train, X_test, y_train, y_test, log_absences=False):
    """Tune each model with GridSearchCV on TRAIN only, estimate performance with
    repeated CV on TRAIN, and touch the TEST set once at the end.
    Returns (results DataFrame, dict of fitted pipelines)."""
    cv = RepeatedKFold(n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=RANDOM_STATE)
    rows, fitted = [], {}
    for name, (model, grid) in models.items():
        scale = name != "Random Forest"      # trees do not need scaling
        pipe = Pipeline([("prep", build_preprocessor(X_train, scale=scale,
                                                     log_absences=log_absences)),
                         ("model", model)])
        if grid:
            search = GridSearchCV(pipe, grid, cv=5, scoring="neg_mean_absolute_error",
                                  n_jobs=-1)
            search.fit(X_train, y_train)
            best, params = search.best_estimator_, search.best_params_
        else:
            best, params = pipe.fit(X_train, y_train), {}

        cvres = cross_validate(best, X_train, y_train, cv=cv,
                               scoring=("neg_mean_absolute_error",
                                        "neg_root_mean_squared_error", "r2"))
        pred = best.predict(X_test)
        rows.append({
            "Model": name,
            "CV MAE": -cvres["test_neg_mean_absolute_error"].mean(),
            "CV MAE sd": cvres["test_neg_mean_absolute_error"].std(),
            "CV RMSE": -cvres["test_neg_root_mean_squared_error"].mean(),
            "CV R2": cvres["test_r2"].mean(),
            "Test MAE": mean_absolute_error(y_test, pred),
            "Test RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "Test R2": r2_score(y_test, pred),
            "Best params": params,
        })
        fitted[name] = best
        print(f"  done: {name}")
    return pd.DataFrame(rows).round(3), fitted


def importance_table(fitted_model, X_test, y_test, scoring="neg_mean_absolute_error"):
    """Permutation importance on ORIGINAL columns (before one-hot encoding)."""
    r = permutation_importance(fitted_model, X_test, y_test, n_repeats=30,
                               random_state=RANDOM_STATE, scoring=scoring)
    return (pd.DataFrame({"feature": X_test.columns,
                          "importance_mean": r.importances_mean,
                          "importance_sd": r.importances_std})
            .sort_values("importance_mean", ascending=False).reset_index(drop=True))


def ridge_coefficients(fitted_ridge):
    """Coefficients of the fitted Ridge pipeline, with readable feature names."""
    names = fitted_ridge.named_steps["prep"].get_feature_names_out()
    coefs = fitted_ridge.named_steps["model"].coef_
    return (pd.DataFrame({"feature": names, "coef": coefs})
            .assign(abs_coef=lambda d: d.coef.abs())
            .sort_values("abs_coef", ascending=False).drop(columns="abs_coef")
            .reset_index(drop=True))
