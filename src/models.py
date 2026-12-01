"""Models and hyperparameter grids (simple -> complex)."""
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC, SVR
from src.config import RANDOM_STATE

# Grid keys start with "model__" because the estimator is the step named "model"
# inside the Pipeline.


def get_models():
    """Regression models."""
    return {
        "Baseline (mean)": (DummyRegressor(strategy="mean"), {}),
        "Ridge": (Ridge(), {"model__alpha": [0.1, 1, 10, 100]}),
        "Random Forest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {"model__n_estimators": [200, 500],
             "model__max_depth": [None, 5, 10],
             "model__min_samples_leaf": [1, 3, 5]},
        ),
        "SVR (RBF)": (
            SVR(kernel="rbf"),
            {"model__C": [0.1, 1, 10],
             "model__gamma": ["scale", 0.01, 0.1],
             "model__epsilon": [0.1, 0.5]},
        ),
    }


def get_classifiers():
    """Classification models (optional pass/fail task)."""
    return {
        "Baseline (majority)": (DummyClassifier(strategy="most_frequent"), {}),
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            {"model__C": [0.01, 0.1, 1, 10]}),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1,
                                   class_weight="balanced"),
            {"model__n_estimators": [200, 500],
             "model__max_depth": [None, 5, 10],
             "model__min_samples_leaf": [1, 3, 5]}),
        "SVC (RBF)": (
            SVC(kernel="rbf", class_weight="balanced"),
            {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01, 0.1]}),
    }
