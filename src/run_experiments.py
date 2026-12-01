"""MAIN experiment: regression on G3 without G1/G2.
Run: python -m src.run_experiments [--subject por|mat] [--log-absences]
Outputs: reports/tables/*.csv and reports/figures/fig4-7*.png"""
import argparse
from sklearn.model_selection import train_test_split

from src import plots
from src.config import DROP_COLS, FIG_DIR, RANDOM_STATE, TAB_DIR, TEST_SIZE, DEFAULT_SUBJECT
from src.data import load_data, split_xy
from src.evaluate import importance_table, ridge_coefficients, run_regression
from src.models import get_models


def run(subject=DEFAULT_SUBJECT, drop_cols=DROP_COLS, drop_zeros=False,
        log_absences=False, tag="main", make_figures=True):
    df = load_data(subject)
    if drop_zeros:
        df = df[df["G3"] > 0]
    X, y = split_xy(df, drop_cols=drop_cols)
    print(f"[{tag}] subject={subject} n={len(df)} features={X.shape[1]}")

    # Hold out a final test set; used ONCE, after tuning.
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE,
                                              random_state=RANDOM_STATE)
    results, fitted = run_regression(get_models(), X_tr, X_te, y_tr, y_te, log_absences)
    results.to_csv(TAB_DIR / f"model_comparison_{tag}_{subject}.csv", index=False)
    print(results.drop(columns="Best params").to_string(index=False))

    if make_figures:
        s = f"{tag}_{subject}"
        best_name = results.loc[results["CV MAE"][1:].idxmin(), "Model"]  # skip baseline
        pred = fitted[best_name].predict(X_te)
        plots.model_comparison_plot(results, FIG_DIR / f"fig4_model_comparison_{s}.png")
        plots.pred_vs_actual(y_te, pred, best_name, FIG_DIR / f"fig5_pred_vs_actual_{s}.png")
        plots.residual_plot(y_te, pred, best_name, FIG_DIR / f"fig6_residuals_{s}.png")
        imp = importance_table(fitted["Random Forest"], X_te, y_te)
        imp.to_csv(TAB_DIR / f"permutation_importance_{s}.csv", index=False)
        plots.importance_plot(imp, FIG_DIR / f"fig7a_permutation_importance_{s}.png")
        coefs = ridge_coefficients(fitted["Ridge"])
        coefs.to_csv(TAB_DIR / f"ridge_coefficients_{s}.csv", index=False)
        plots.coef_plot(coefs, FIG_DIR / f"fig7b_ridge_coefficients_{s}.png")
        print(f"Best non-baseline model by CV MAE: {best_name}")
        print("Top 10 permutation importances:\n", imp.head(10).round(3).to_string(index=False))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default=DEFAULT_SUBJECT, choices=["por", "mat"])
    ap.add_argument("--log-absences", action="store_true")
    a = ap.parse_args()
    run(a.subject, log_absences=a.log_absences)
