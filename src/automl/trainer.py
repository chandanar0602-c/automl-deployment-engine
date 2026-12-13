
import os
import json
import joblib
import pandas as pd
import mlflow

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    r2_score,
    mean_absolute_error
)

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression
)

from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)

from src.mlops.mlflow_tracking import log_experiment


# Create artifact directory
os.makedirs("artifacts", exist_ok=True)


def train_models(df, target_column):

    if df is None or df.empty:
        raise ValueError("Dataset is empty. Please upload a CSV file.")

    if target_column not in df.columns:
        raise ValueError("Target column does not exist in dataset.")

    # Separate features and target
    X = df.drop(columns=[target_column]).copy()
    y = df[target_column].copy()

    # Remove rows with missing target
    valid_rows = y.notna()
    X = X.loc[valid_rows]
    y = y.loc[valid_rows]

    if X.empty:
        raise ValueError("No valid training data found.")

    # Convert categorical features
    X = pd.get_dummies(X, drop_first=False)

    # Determine task type
    is_classification = (
        y.dtype == "object"
        or y.nunique() <= 20
    )

    if is_classification:
        encoder = LabelEncoder()
        y = encoder.fit_transform(y.astype(str))

        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                random_state=42
            ),
            "Decision Tree": DecisionTreeClassifier(
                random_state=42
            )
        }
    else:
        y = pd.to_numeric(y)

        models = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(
                n_estimators=100,
                random_state=42
            ),
            "Decision Tree": DecisionTreeRegressor(
                random_state=42
            )
        }

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y if is_classification else None
    )

    results = []
    trained_models = {}

    print("\nStarting AutoML Training...\n")

    for model_name, model in models.items():

        print(f"Training {model_name}...")

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        if is_classification:
            metrics = {
                "accuracy": float(
                    accuracy_score(y_test, predictions)
                ),
                "precision": float(
                    precision_score(
                        y_test, predictions,
                        average="weighted",
                        zero_division=0
                    )
                ),
                "recall": float(
                    recall_score(
                        y_test, predictions,
                        average="weighted",
                        zero_division=0
                    )
                ),
                "f1_score": float(
                    f1_score(
                        y_test, predictions,
                        average="weighted",
                        zero_division=0
                    )
                )
            }

            score = metrics["accuracy"]

        else:
            metrics = {
                "r2_score": float(
                    r2_score(y_test, predictions)
                ),
                "mean_absolute_error": float(
                    mean_absolute_error(y_test, predictions)
                )
            }

            score = metrics["r2_score"]

        # Log every model to MLflow
        with mlflow.start_run(run_name=model_name):

            mlflow.log_param("model_name", model_name)
            mlflow.log_param("task_type", "classification" if is_classification else "regression")
            mlflow.log_param("target_column", target_column)

            mlflow.log_metrics(metrics)

        # Keep model results
        results.append({
            "model": model_name,
            **metrics
        })

        trained_models[model_name] = pipeline

        print(f"{model_name} completed: {metrics}")

    # Select best model
    best_result = max(
        results,
        key=lambda item: (
            item["accuracy"] if is_classification
            else item["r2_score"]
        )
    )

    best_model_name = best_result["model"]
    best_model = trained_models[best_model_name]

    # Save best model
    joblib.dump(best_model, "artifacts/best_model.pkl")

    # Save metadata
    metadata = {
        "model_name": best_model_name,
        "target_column": target_column,
        "task_type": (
            "classification"
            if is_classification
            else "regression"
        ),
        "features": list(X.columns),
        "results": results
    }

    with open("artifacts/model_metadata.json", "w") as file:
        json.dump(metadata, file, indent=4)

    print("\nMODEL COMPARISON")
    for result in results:
        print(result)

    print(f"\nBEST MODEL: {best_model_name}")
    print("Model saved successfully.")

    return {
        "best_model": best_model_name,
        "results": results,
        "task_type": metadata["task_type"]
    }


if __name__ == "__main__":
    from datasets.create_dataset import *

    dataset_path = "datasets/iris.csv"
    df = pd.read_csv(dataset_path)

    train_models(df, "target")
