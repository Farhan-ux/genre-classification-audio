from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

import numpy as np
import config as cfg


def build_classifiers() -> dict:
    """Return {name: sklearn Pipeline} for every model."""
    params = cfg.MODEL_PARAMS
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(**params["Logistic Regression"])),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(**params["Random Forest"])),
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(**params["Gradient Boosting"])),
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(**params["SVM (RBF)"], probability=True)),
        ]),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(**params["KNN"])),
        ]),
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(**params["MLP"])),
        ]),
    }


def train_and_evaluate(classifiers: dict, X, y):
    """Fit, cross-validate, and predict for every classifier.

    Returns
    -------
    results : list[dict]   – per-model metrics
    best_name : str        – name of the best model by CV accuracy
    best_model : Pipeline  – fitted best model
    """
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.TEST_SIZE, random_state=cfg.RANDOM_SEED, stratify=y,
    )

    results = []
    best_acc = 0.0
    best_name = ""
    best_model = None

    for name, pipe in classifiers.items():
        pipe.fit(X_train, y_train)

        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cfg.CV_FOLDS, n_jobs=-1)
        test_acc = pipe.score(X_test, y_test)
        y_pred = pipe.predict(X_test)

        result = {
            "name": name,
            "cv_mean": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
            "test_accuracy": float(test_acc),
            "y_test": y_test,
            "y_pred": y_pred,
            "model": pipe,
            "X_train": X_train,
            "y_train": y_train,
        }
        results.append(result)

        if cv_scores.mean() > best_acc:
            best_acc = cv_scores.mean()
            best_name = name
            best_model = pipe

    # Attach best info to every result for convenience
    for r in results:
        r["best_name"] = best_name

    return results, best_name, best_model


def get_learning_curves(model, X, y, name: str):
    """Return (train_sizes, train_scores, val_scores) for a model."""
    sizes, train_scores, val_scores = learning_curve(
        model, X, y,
        train_sizes=np.linspace(0.2, 1.0, 5),
        cv=3, n_jobs=-1,
    )
    return name, sizes, train_scores, val_scores
