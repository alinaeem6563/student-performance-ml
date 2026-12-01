"""Figures: labelled, colour-blind friendly, 300 dpi."""
import matplotlib
matplotlib.use("Agg")                    # no display needed
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

PAL = sns.color_palette("colorblind")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def target_distribution(df, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(df["G3"], bins=21, binrange=(-0.5, 20.5), color=PAL[0], ax=ax)
    ax.set_xlabel("Final grade (G3, 0-20)"); ax.set_ylabel("Number of students")
    ax.set_title(f"Distribution of final grade (zeros: {(df['G3'] == 0).sum()})")
    _save(fig, path)


def leakage_scatter(df, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, col, c in zip(axes, ["G1", "G2"], PAL[1:3]):
        rho = df[[col, "G3"]].corr(method="spearman").iloc[0, 1]
        ax.scatter(df[col], df["G3"], alpha=0.5, color=c)
        ax.set_xlabel(f"{col} (grade, 0-20)"); ax.set_title(f"{col} vs G3 (Spearman = {rho:.2f})")
    axes[0].set_ylabel("Final grade (G3)")
    _save(fig, path)


def correlation_heatmap(df, path):
    num = df.select_dtypes(include=np.number)
    corr = num.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, cmap="vlag", center=0, square=True, linewidths=.3,
                cbar_kws={"label": "Spearman correlation"}, ax=ax)
    ax.set_title("Spearman correlation of numeric/ordinal variables")
    _save(fig, path)


def g3_by_feature(df, features, path):
    fig, axes = plt.subplots(1, len(features), figsize=(4 * len(features), 4), sharey=True)
    for ax, f in zip(np.atleast_1d(axes), features):
        sns.boxplot(data=df, x=f, y="G3", color=PAL[0], ax=ax)
        ax.set_xlabel(f); ax.set_ylabel("Final grade (G3)")
    _save(fig, path)


def model_comparison_plot(results, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(results["Model"], results["CV MAE"], yerr=results["CV MAE sd"],
           capsize=4, color=PAL[: len(results)])
    ax.set_ylabel("Mean absolute error (grade points)")
    ax.set_title("Cross-validated MAE by model (lower is better)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    _save(fig, path)


def pred_vs_actual(y_true, y_pred, name, path):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, alpha=0.6, color=PAL[0])
    ax.plot([0, 20], [0, 20], "--", color="gray")
    ax.set_xlabel("Actual final grade (G3)"); ax.set_ylabel("Predicted final grade")
    ax.set_title(f"{name}: predicted vs actual (test set)")
    _save(fig, path)


def residual_plot(y_true, y_pred, name, path):
    res = np.asarray(y_true) - np.asarray(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].scatter(y_pred, res, alpha=0.6, color=PAL[0]); axes[0].axhline(0, ls="--", color="gray")
    axes[0].set_xlabel("Predicted grade"); axes[0].set_ylabel("Residual (actual - predicted)")
    sns.histplot(res, bins=20, color=PAL[2], ax=axes[1])
    axes[1].set_xlabel("Residual (grade points)"); axes[1].set_ylabel("Number of students")
    fig.suptitle(f"{name}: residuals (test set)")
    _save(fig, path)


def importance_plot(imp_df, path, top=10):
    d = imp_df.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(d["feature"], d["importance_mean"], xerr=d["importance_sd"], color=PAL[0], capsize=3)
    ax.set_xlabel("Increase in MAE when feature is shuffled (grade points)")
    ax.set_title("Permutation importance (Random Forest, test set)")
    _save(fig, path)


def coef_plot(coef_df, path, top=12):
    d = coef_df.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh(d["feature"], d["coef"], color=[PAL[3] if c < 0 else PAL[0] for c in d["coef"]])
    ax.axvline(0, color="gray")
    ax.set_xlabel("Ridge coefficient (grade points per 1 SD for scaled features)")
    ax.set_title("Largest Ridge coefficients")
    _save(fig, path)


def confusion_plot(cm, labels, name, path):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels,
                yticklabels=labels, cbar=False, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"{name}: confusion matrix")
    _save(fig, path)
