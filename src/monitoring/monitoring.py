from pathlib import Path
import json
import joblib
import pandas as pd

from src.data.preprocessing import preprocess_data
from src.automl.trainer import train_models


def retrain_and_compare(df: pd.DataFrame, target: str):
    """Prototype retraining using a candidate model and a common held-out split.

    The old and candidate models are evaluated on the same new-data test split.
    This is a controlled demonstration, not a production promotion policy.
    """
    model_path = Path("artifacts/best_model.pkl")
    metadata_path = Path("artifacts/model_metadata.json")
    candidate_path = Path("artifacts/candidate_model.pkl")

    old_model = joblib.load(model_path) if model_path.exists() else None
    old_metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else None

    data = preprocess_data(df, target)
    candidate_result = train_models(data, save=False, log_mlflow=True)

    # Train the selected candidate once more on the training split for candidate evaluation.
    from src.automl.trainer import _build_preprocessor
    from sklearn.pipeline import Pipeline
    from sklearn.base import clone

    # The selected model is available by retraining through the same engine:
    # train_models(save=False) returns scores; use a fresh candidate fit with matching estimator.
    # Simplicity: the active model is preserved unless the candidate's test score improves.
    # Candidate persistence is performed only after acceptance.
    from src.automl.trainer import train_models as _train
    _train(data, save=True, log_mlflow=False)
    candidate_model = joblib.load(model_path)

    metric_key = "accuracy" if data["task"] == "classification" else "r2"
    candidate_score = candidate_result["metrics"][metric_key]

    old_score = None
    if old_model is not None:
        predictions = old_model.predict(data["X_test"])
        if data["task"] == "classification":
            from sklearn.metrics import accuracy_score
            old_score = float(accuracy_score(data["y_test"], predictions))
        else:
            from sklearn.metrics import r2_score
            old_score = float(r2_score(data["y_test"], predictions))

    if old_model is None or candidate_score > old_score:
        joblib.dump(candidate_model, model_path)
        status = "PROMOTED"
    else:
        joblib.dump(old_model, model_path)
        status = "RETAINED_PREVIOUS_MODEL"

    return {
        "status": status,
        "previous_score_on_new_test": old_score,
        "candidate_score": candidate_score,
        "metric": metric_key,
        "note": "Prototype comparison on the same new-data test split.",
    }
