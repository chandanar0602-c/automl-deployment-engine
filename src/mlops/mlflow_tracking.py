import os
import mlflow

# Get MLflow tracking server address
TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://localhost:5001"
)

# Connect to MLflow server
mlflow.set_tracking_uri(TRACKING_URI)

# Create or select experiment
mlflow.set_experiment("AutoML Deployment Engine")


def log_experiment(model_name, params, metrics):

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