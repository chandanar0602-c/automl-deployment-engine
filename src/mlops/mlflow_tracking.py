from pathlib import Path
import mlflow

MLFLOW_DIR = Path("mlruns").resolve()
MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
mlflow.set_tracking_uri(MLFLOW_DIR.as_uri())
mlflow.set_experiment("AutoML Deployment Engine")


def log_experiment(name, model, metrics, params):
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")
        mlflow.set_tag("project", "AutoML Deployment Engine")
        return mlflow.active_run().info.run_id
