"""Exploratory data analysis -> figures 1-3 + summary tables.
Run: python -m src.eda [--subject por|mat]"""
import argparse
import pandas as pd
from src import plots
from src.config import FIG_DIR, TAB_DIR, DEFAULT_SUBJECT
from src.data import load_data


def main(subject):
    df = load_data(subject)
    print("Shape:", df.shape)
    print("Missing values:", int(df.isna().sum().sum()), "| duplicates:", int(df.duplicated().sum()))
    print(df.dtypes.value_counts(), "\n")
    print(df["G3"].describe(), "\n")
    n0 = int((df["G3"] == 0).sum())
    print(f"G3 == 0: {n0} students ({n0 / len(df):.1%})")
    print("\nSpearman correlation with G3 (leakage evidence):")
    print(df[["G1", "G2", "G3"]].corr(method="spearman").round(3))

    df.describe().T.round(2).to_csv(TAB_DIR / f"eda_numeric_summary_{subject}.csv")
    for c in ["failures", "studytime", "higher", "school"]:
        print(f"\nMean G3 by {c}:\n", df.groupby(c)["G3"].agg(["count", "mean"]).round(2))

    plots.target_distribution(df, FIG_DIR / f"fig1_target_distribution_{subject}.png")
    plots.leakage_scatter(df, FIG_DIR / f"fig2_g1_g2_vs_g3_{subject}.png")
    plots.correlation_heatmap(df, FIG_DIR / f"fig3_correlation_heatmap_{subject}.png")
    plots.g3_by_feature(df, ["studytime", "failures", "higher", "school"],
                        FIG_DIR / f"fig_g3_by_features_{subject}.png")
    print("\nFigures saved to", FIG_DIR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--subject", default=DEFAULT_SUBJECT)
    main(ap.parse_args().subject)
