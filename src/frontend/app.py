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

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="AutoML Deployment Engine", page_icon="🤖", layout="wide")
st.title("🤖 AutoML Deployment Engine")
st.caption("Automated model selection • Experiment tracking • Prediction • Monitoring")

if "reference" not in st.session_state:
    st.session_state.reference = None
if "target" not in st.session_state:
    st.session_state.target = None
if "trained" not in st.session_state:
    st.session_state.trained = False

page = st.sidebar.radio("Navigation", [
    "Overview", "Dataset & Training", "Prediction", "Monitoring", "Experiment Tracking"
])

if page == "Overview":
    st.subheader("Project overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Algorithms", "3")
    try:
        api_ok = requests.get(f"{API_URL}/health", timeout=2).ok
    except requests.RequestException:
        api_ok = False
    c2.metric("Prediction API", "Connected" if api_ok else "Unavailable")
    c3.metric("Model status", "Trained" if Path("artifacts/best_model.pkl").exists() else "Not trained")
    st.info("Upload a CSV, select its target column, train models, then use the prediction and monitoring pages.")
    st.markdown("**Workflow:** CSV → Validation → Preprocessing → AutoML → MLflow → FastAPI → Monitoring")

elif page == "Dataset & Training":
    st.subheader("Upload and train")
    uploaded = st.file_uploader("Upload a CSV dataset", type=["csv"])
    if uploaded:
        try:
            df = pd.read_csv(uploaded)
            st.session_state["uploaded_df"] = df
            info = validate_dataset(df)
            st.success("Dataset passed basic validation.")
            a, b, c = st.columns(3)
            a.metric("Rows", info["rows"])
            b.metric("Columns", info["columns"])
            c.metric("Missing values", info["missing_values"])
            st.dataframe(df.head(10), use_container_width=True)
            with st.expander("Column details"):
                st.json(info)
        except Exception as exc:
            st.error(str(exc))

    df = st.session_state.get("uploaded_df")
    if df is not None:
        target = st.selectbox("Select target column", df.columns)
        if st.button("Start AutoML training", type="primary"):
            try:
                with st.spinner("Validating, preprocessing and training three algorithms..."):
                    data = preprocess_data(df, target)
                    result = train_models(data)
                st.session_state["training_result"] = result
                st.session_state["reference"] = df.drop(columns=[target]).copy()
                st.session_state["target"] = target
                st.session_state["trained"] = True
                st.success(f"Training complete. Best model: {result['best_model']}")
                st.write(f"Detected task: **{result['task']}**")
                results_df = pd.DataFrame(result["results"])
                st.dataframe(results_df, use_container_width=True)
                metric = "accuracy" if result["task"] == "classification" else "r2"
                st.plotly_chart(px.bar(results_df, x="model", y=metric, title=f"Model comparison ({metric})"),
                                use_container_width=True)
            except Exception as exc:
                st.error(f"Training failed: {exc}")

elif page == "Prediction":
    st.subheader("Prediction API")
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        st.success(f"API status: {response.json()['status']}")
    except requests.RequestException:
        st.warning("API is unavailable. Start FastAPI or check API_URL.")
    metadata_path = Path("artifacts/model_metadata.json")
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        st.write("Active model:", metadata["model_name"])
        st.write("Expected features:", metadata.get("feature_columns", []))
        raw = st.text_area("Enter feature values as JSON", value="{}")
        if st.button("Predict"):
            try:
                payload = {"features": json.loads(raw)}
                result = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
                result.raise_for_status()
                st.success("Prediction returned")
                st.json(result.json())
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
    else:
        st.info("Train a model first. Then enter a JSON object using the exact feature names.")

elif page == "Monitoring":
    st.subheader("Data drift monitoring")
    if st.session_state.reference is None:
        st.info("Train a model first so the app has reference feature data.")
    else:
        current_file = st.file_uploader("Upload incoming feature data CSV", type=["csv"], key="monitor_csv")
        if current_file:
            current = pd.read_csv(current_file)
            reference = st.session_state.reference
            common = [col for col in reference.columns if col in current.columns]
            if not common:
                st.error("No matching feature columns found.")
            else:
                report = detect_drift(reference[common], current[common])
                st.json(report)
                if report["drift_detected"]:
                    st.warning("Potential drift detected. This is a statistical demonstration, not continuous production monitoring.")
                    if st.button("Trigger controlled retraining"):
                        try:
                            result = retrain_and_compare(
                                pd.concat([current[common], st.session_state.get("uploaded_df")[[st.session_state.target]]],
                                          axis=1).dropna(),
                                st.session_state.target
                            )
                            st.json(result)
                        except Exception as exc:
                            st.error(f"Retraining failed: {exc}")
                else:
                    st.success("No drift detected using the configured mean-change threshold.")

elif page == "Experiment Tracking":
    st.subheader("MLflow experiments")
    st.write("Experiment name: AutoML Deployment Engine")
    st.write("Tracking directory: `mlruns/`")
    st.code("mlflow ui --backend-store-uri ./mlruns --host 0.0.0.0 --port 5001")
    st.markdown("Open the MLflow UI at `http://localhost:5001` after starting it.")
