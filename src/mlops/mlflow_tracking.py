import json
import pickle
from pathlib import Path

import mlflow
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def train_models(df, target_column):

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found.")

    df = df.dropna(subset=[target_column]).copy()

    if df.empty:
        raise ValueError("No rows remain after removing missing targets.")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    if X.empty:
        raise ValueError("Dataset must contain at least one feature.")

    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []

    if numeric_cols:
        transformers.append(("numeric", numeric_pipeline, numeric_cols))

    if categorical_cols:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_cols)
        )

    preprocessor = ColumnTransformer(transformers)

    is_classification = (
        y.dtype == "object"
        or y.dtype.name == "category"
        or y.nunique() <= 20
    )

    if is_classification:
        task_type = "classification"

        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Random Forest": RandomForestClassifier(
                n_estimators=100, random_state=42
            ),
            "Decision Tree": DecisionTreeClassifier(random_state=42)
        }

        stratify = y if y.value_counts().min() >= 2 else None

    else:
        task_type = "regression"

        models = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(
                n_estimators=100, random_state=42
            ),
            "Decision Tree": DecisionTreeRegressor(random_state=42)
        }

        stratify = None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify
    )

    results = {}
    best_model = None
    best_model_name = None
    best_score = float("-inf")

    for model_name, estimator in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator)
        ])

        try:
            with mlflow.start_run(run_name=model_name):

                pipeline.fit(X_train, y_train)
                predictions = pipeline.predict(X_test)

                if task_type == "classification":
                    accuracy = accuracy_score(y_test, predictions)
                    f1 = f1_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    )

                    metrics = {
                        "accuracy": float(accuracy),
                        "f1_score": float(f1)
                    }

                    score = accuracy

                else:
                    mse = mean_squared_error(y_test, predictions)
                    r2 = r2_score(y_test, predictions)

                    metrics = {
                        "mse": float(mse),
                        "r2_score": float(r2)
                    }

                    score = r2

                mlflow.log_param("model_name", model_name)
                mlflow.log_param("task_type", task_type)
                mlflow.log_metrics(metrics)

                results[model_name] = metrics

                if score > best_score:
                    best_score = score
                    best_model = pipeline
                    best_model_name = model_name

        except Exception as error:
            print(f"Model {model_name} failed: {error}")

    if best_model is None:
        raise RuntimeError("All model training attempts failed.")

    model_path = ARTIFACT_DIR / "best_model.pkl"

    with open(model_path, "wb") as file:
        pickle.dump(best_model, file)

    metadata = {
        "best_model": best_model_name,
        "task_type": task_type,
        "results": results
    }

    with open(ARTIFACT_DIR / "model_metadata.json", "w") as file:
        json.dump(metadata, file, indent=4)

    return {
        "best_model": best_model_name,
        "results": results,
        "task_type": task_type
    }