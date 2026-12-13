import os
from pathlib import Path

import mlflow

# Find the main project directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Create MLflow tracking directory
MLRUNS_DIR = PROJECT_ROOT / "mlruns"
MLRUNS_DIR.mkdir(parents=True, exist_ok=True)

# Use an explicitly configured tracking server if provided.
# Otherwise, use local file-based tracking.
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")

if not TRACKING_URI:
    TRACKING_URI = MLRUNS_DIR.as_uri()

# Configure MLflow
mlflow.set_tracking_uri(TRACKING_URI)

EXPERIMENT_NAME = "AutoML Deployment Engine"


def get_experiment():
    """Create or retrieve the MLflow experiment."""
    return mlflow.set_experiment(EXPERIMENT_NAME)


def log_experiment(model_name, params=None, metrics=None):

    try:
        get_experiment()

        with mlflow.start_run(run_name=model_name):

            # Log model name
            mlflow.log_param("model_name", model_name)

            # Log hyperparameters
            if params:
                mlflow.log_params(params)

            # Log evaluation metrics
            if metrics:
                mlflow.log_metrics(metrics)

            print(
                f"Successfully logged {model_name} to MLflow"
            )

    except Exception as error:
        print(f"MLflow tracking error: {error}")
        raise