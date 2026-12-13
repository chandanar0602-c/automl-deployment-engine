import json
from pathlib import Path
import joblib
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score
)

from src.automl.selector import select_best_model
from src.mlops.mlflow_tracking import log_experiment

ARTIFACT_DIR = Path("artifacts")


def _build_preprocessor(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical))
    return ColumnTransformer(transformers)


def train_models(data, save=True, log_mlflow=True):
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test, task = data["y_train"], data["y_test"], data["task"]
    preprocessor = _build_preprocessor(X_train)

    if task == "classification":
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Random Forest": RandomForestClassifier(n_estimators=80, random_state=42),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
        }
    else:
        models = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(n_estimators=80, random_state=42),
            "Decision Tree": DecisionTreeRegressor(random_state=42),
        }

    results, trained = [], {}
    for name, estimator in models.items():
        model = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("model", estimator),
        ])
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        if task == "classification":
            metrics = {
                "accuracy": float(accuracy_score(y_test, predictions)),
                "precision": float(precision_score(y_test, predictions, average="weighted", zero_division=0)),
                "recall": float(recall_score(y_test, predictions, average="weighted", zero_division=0)),
                "f1": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
            }
        else:
            metrics = {
                "mae": float(mean_absolute_error(y_test, predictions)),
                "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
                "r2": float(r2_score(y_test, predictions)),
            }

        results.append({"model": name, **metrics})
        trained[name] = model
        if log_mlflow:
            try:
                log_experiment(name, model, metrics, {"task": task})
            except Exception as exc:
                print(f"MLflow logging warning: {exc}")

    best = select_best_model(results, task)
    best_model = trained[best["model"]]

    if save:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, ARTIFACT_DIR / "best_model.pkl")
        metadata = {
            "model_name": best["model"],
            "task": task,
            "target": data.get("target"),
            "feature_columns": data["columns"],
            "metrics": best,
            "version": "1",
        }
        (ARTIFACT_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))

    return {
        "best_model": best["model"],
        "metrics": best,
        "results": results,
        "task": task,
    }
