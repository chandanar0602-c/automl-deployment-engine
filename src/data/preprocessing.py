import pandas as pd
from sklearn.model_selection import train_test_split
from src.data.validation import validate_dataset


def infer_task(y: pd.Series) -> str:
    # Practical heuristic for a short AutoML demo. Users should verify the task.
    if y.dtype == "object" or str(y.dtype) == "category" or y.dtype == "bool":
        return "classification"
    unique = y.nunique()
    if unique <= 20 and unique / max(len(y), 1) < 0.2:
        return "classification"
    return "regression"


def preprocess_data(df: pd.DataFrame, target: str) -> dict:
    validate_dataset(df)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' was not found.")

    clean = df.drop_duplicates().copy()
    clean = clean.dropna(subset=[target])
    if clean.empty:
        raise ValueError("No rows remain after removing rows with missing target values.")

    X = clean.drop(columns=[target])
    y = clean[target]
    if X.shape[1] == 0:
        raise ValueError("At least one feature column is required.")
    if y.nunique() < 2:
        raise ValueError("Target must contain at least two distinct values.")

    task = infer_task(y)
    stratify = None
    if task == "classification":
        counts = y.value_counts()
        if counts.min() < 2:
            raise ValueError("Each target class needs at least two rows.")
        stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    return {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "task": task, "target": target,
        "columns": X.columns.tolist(),
        "reference_features": X.copy(),
    }
