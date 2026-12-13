import sys
from pathlib import Path

# Add the project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from src.data.validation import validate_dataset
from src.data.preprocessing import preprocess_data
from src.automl.trainer import train_models
from src.monitoring.drift import detect_drift
from src.monitoring.monitoring import retrain_and_compare


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="AutoML Deployment Engine",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AutoML Deployment Engine")

st.caption(
    "Automated model selection | Experiment tracking | "
    "Prediction | Monitoring"
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "uploaded_df": None,
    "reference": None,
    "target": None,
    "trained": False,
    "training_result": None,
    "monitoring_data": None,
    "drift_report": None,
    "prediction_result": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Dataset & Training",
        "Prediction",
        "Monitoring",
        "Experiment Tracking"
    ]
)


# ==================================================
# PAGE 1: OVERVIEW
# ==================================================

if page == "Overview":

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Algorithms", "3")

    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=3
        )
        api_status = (
            "Connected" if response.ok else "Unavailable"
        )
    except requests.RequestException:
        api_status = "Unavailable"

    col2.metric("Prediction API", api_status)

    model_exists = Path(
        "artifacts/best_model.pkl"
    ).exists()

    col3.metric(
        "Model Status",
        "Trained" if model_exists else "Not trained"
    )

    st.divider()

    st.subheader("Project Workflow")

    st.markdown("""
    1. Upload a CSV dataset.
    2. Validate and preprocess the data.
    3. Train multiple machine learning models.
    4. Select the best-performing model.
    5. Track experiments using MLflow.
    6. Deploy the model using FastAPI and Docker.
    7. Monitor incoming data for drift.
    """)

    st.info(
        "Start from Dataset & Training to upload your dataset "
        "and train the AutoML engine."
    )


# ==================================================
# PAGE 2: DATASET AND TRAINING
# ==================================================

elif page == "Dataset & Training":

    st.header("Dataset Upload and AutoML Training")

    uploaded = st.file_uploader(
        "Upload your CSV dataset",
        type=["csv"],
        key="training_upload"
    )

    if uploaded is not None:

        try:
            df = pd.read_csv(uploaded)

            st.session_state.uploaded_df = df

            st.success("Dataset uploaded successfully!")

        except Exception as exc:
            st.error(f"Unable to read CSV: {exc}")

    df = st.session_state.uploaded_df

    if df is not None:

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        try:

            info = validate_dataset(df)

            col1, col2, col3 = st.columns(3)

            col1.metric("Rows", info["rows"])
            col2.metric("Columns", info["columns"])
            col3.metric(
                "Missing Values",
                info["missing_values"]
            )

            with st.expander("Dataset Information"):
                st.json(info)

        except Exception as exc:
            st.error(f"Dataset validation failed: {exc}")

        target = st.selectbox(
            "Select target column",
            df.columns,
            key="target_selector"
        )

        if st.button(
            "Start AutoML Training",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Training machine learning models..."
                ):

                    data = preprocess_data(
                        df,
                        target
                    )

                    result = train_models(data)

                st.session_state.training_result = result

                st.session_state.reference = (
                    df.drop(columns=[target]).copy()
                )

                st.session_state.target = target

                st.session_state.trained = True

                st.success(
                    f"Training completed! Best model: "
                    f"{result['best_model']}"
                )

                st.write(
                    "Detected task:",
                    result["task"]
                )

                results_df = pd.DataFrame(
                    result["results"]
                )

                st.subheader("Model Comparison")

                st.dataframe(
                    results_df,
                    use_container_width=True
                )

                metric = (
                    "accuracy"
                    if result["task"] == "classification"
                    else "r2"
                )

                if metric in results_df.columns:

                    fig = px.bar(
                        results_df,
                        x="model",
                        y=metric,
                        title=f"Model Comparison - {metric}"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

            except Exception as exc:

                st.error(
                    f"Training failed: {exc}"
                )

    else:

        st.info("Please upload a CSV dataset first.")


# ==================================================
# PAGE 3: PREDICTION
# ==================================================

elif page == "Prediction":

    st.header("Prediction API")

    try:

        response = requests.get(
            f"{API_URL}/health",
            timeout=3
        )

        if response.ok:
            st.success("Prediction API is running!")
        else:
            st.warning("API returned an error.")

    except requests.RequestException:

        st.error(
            "API is unavailable. Check whether the API container is running."
        )

    metadata_path = Path(
        "artifacts/model_metadata.json"
    )

    if metadata_path.exists():

        try:

            metadata = json.loads(
                metadata_path.read_text()
            )

            st.subheader("Active Model")

            st.write(
                metadata.get("model_name", "Unknown")
            )

            features = metadata.get(
                "feature_columns", []
            )

            st.write("Expected features:")

            st.json(features)

            st.info(
                "Enter feature values using the exact feature names shown above."
            )

            raw = st.text_area(
                "Enter feature values as JSON",
                value="{}"
            )

            if st.button("Predict"):

                try:

                    payload = {
                        "features": json.loads(raw)
                    }

                    response = requests.post(
                        f"{API_URL}/predict",
                        json=payload,
                        timeout=10
                    )

                    response.raise_for_status()

                    result = response.json()

                    st.session_state.prediction_result = result

                    st.success("Prediction completed!")

                    st.json(result)

                except Exception as exc:

                    st.error(
                        f"Prediction failed: {exc}"
                    )

            if st.session_state.prediction_result:

                st.subheader("Previous Prediction")

                st.json(
                    st.session_state.prediction_result
                )

        except Exception as exc:

            st.error(
                f"Unable to read model metadata: {exc}"
            )

    else:

        st.info(
            "Train a model first before using the Prediction API."
        )


# ==================================================
# PAGE 4: MONITORING
# ==================================================

elif page == "Monitoring":

    st.header("Data Drift Monitoring")

    st.write(
        "Compare incoming data against the reference dataset "
        "used during model training."
    )

    if st.session_state.reference is None:

        st.warning(
            "Please train a model first. "
            "The reference dataset is created during training."
        )

    else:

        current_file = st.file_uploader(
            "Upload incoming feature data CSV",
            type=["csv"],
            key="monitoring_upload"
        )

        if current_file is not None:

            try:

                current = pd.read_csv(current_file)

                st.session_state.monitoring_data = current

                st.success(
                    "Incoming dataset uploaded successfully!"
                )

            except Exception as exc:

                st.error(
                    f"Unable to read uploaded CSV: {exc}"
                )

        current = st.session_state.monitoring_data

        if current is not None:

            st.subheader("Uploaded Incoming Data")

            st.dataframe(
                current.head(10),
                use_container_width=True
            )

            reference = st.session_state.reference

            common = [
                col for col in reference.columns
                if col in current.columns
            ]

            if not common:

                st.error(
                    "No matching feature columns found."
                )

            else:

                st.write(
                    "Features being compared:",
                    common
                )

                if st.button(
                    "Check Data Drift",
                    type="primary"
                ):

                    try:

                        report = detect_drift(
                            reference[common],
                            current[common]
                        )

                        st.session_state.drift_report = report

                    except Exception as exc:

                        st.error(
                            f"Drift detection failed: {exc}"
                        )

                report = st.session_state.drift_report

                if report is not None:

                    st.divider()

                    st.subheader(
                        "Drift Detection Results"
                    )

                    st.json(report)

                    if report.get("drift_detected"):

                        st.warning(
                            "Potential data drift detected!"
                        )

                        st.write(
                            "The incoming data distribution "
                            "differs from the reference data."
                        )

                    else:

                        st.success(
                            "No significant data drift detected."
                        )

                    st.caption(
                        "This is a statistical demonstration, "
                        "not continuous production monitoring."
                    )

                    st.download_button(
                        "Download Drift Report",
                        data=json.dumps(
                            report,
                            indent=4,
                            default=str
                        ),
                        file_name="drift_report.json",
                        mime="application/json"
                    )

        else:

            st.info(
                "Upload an incoming CSV dataset to begin monitoring."
            )


# ==================================================
# PAGE 5: EXPERIMENT TRACKING
# ==================================================

elif page == "Experiment Tracking":

    st.header("MLflow Experiment Tracking")

    st.write(
        "MLflow records machine learning experiments, "
        "parameters, evaluation metrics and model runs."
    )

    st.subheader("Experiment Details")

    st.write(
        "Experiment Name: AutoML Deployment Engine"
    )

    st.write(
        "Tracking Database: mlflow.db"
    )

    st.write(
        "Tracking Directory: mlruns/"
    )

    st.info(
        "Open the MLflow dashboard to inspect recorded experiments."
    )

    st.code(
        "mlflow server --backend-store-uri sqlite:///mlflow.db "
        "--default-artifact-root ./mlruns "
        "--host 0.0.0.0 --port 5001",
        language="bash"
    )

    st.markdown(
        "**MLflow Dashboard:** http://localhost:5001"
    )

    if st.session_state.training_result is not None:

        st.subheader("Latest Training Results")

        st.json(
            st.session_state.training_result
        )

    else:

        st.info(
            "Train a model first to see training results here."
        )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "AutoML Deployment Engine | MLOps Project"
)
