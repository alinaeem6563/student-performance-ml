"""Optional pass/fail classification (G3 >= 10), no G1/G2.
Run: python -m src.classification"""
import argparse
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src import plots
from src.config import (DEFAULT_SUBJECT, FIG_DIR, PASS_THRESHOLD, RANDOM_STATE,
                        TAB_DIR, TEST_SIZE)
from src.data import load_data, split_xy
from src.models import get_classifiers
from src.preprocessing import build_preprocessor


def main(subject):
    df = load_data(subject)
    X, y = split_xy(df)
    y = (y >= PASS_THRESHOLD).astype(int)
    print(f"Pass rate: {y.mean():.1%} (class imbalance -> accuracy alone is misleading)")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE,
                                              stratify=y, random_state=RANDOM_STATE)
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, (model, grid) in get_classifiers().items():
        pipe = Pipeline([("prep", build_preprocessor(X_tr, scale=name != "Random Forest")),
                         ("model", model)])
        if grid:
            s = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1).fit(X_tr, y_tr)
            best = s.best_estimator_
        else:
            best = pipe.fit(X_tr, y_tr)
        p = best.predict(X_te)
        rows.append({"Model": name, "Accuracy": accuracy_score(y_te, p),
                     "Precision (pass)": precision_score(y_te, p, zero_division=0),
                     "Recall (pass)": recall_score(y_te, p, zero_division=0),
                     "Macro F1": f1_score(y_te, p, average="macro")})
        plots.confusion_plot(confusion_matrix(y_te, p), ["Fail", "Pass"], name,
                             FIG_DIR / f"fig8_confusion_{name.split()[0].lower()}_{subject}.png")
    res = pd.DataFrame(rows).round(3)
    res.to_csv(TAB_DIR / f"classification_results_{subject}.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--subject", default=DEFAULT_SUBJECT)
    main(ap.parse_args().subject)
