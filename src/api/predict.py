from pathlib import Path
import joblib
import pandas as pd

MODEL_PATH = Path("artifacts/best_model.pkl")


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("No trained model found. Upload a dataset and train a model first.")
    return joblib.load(MODEL_PATH)


def make_prediction(features: dict):
    model = load_model()
    frame = pd.DataFrame([features])
    prediction = model.predict(frame)
    return prediction.tolist()
