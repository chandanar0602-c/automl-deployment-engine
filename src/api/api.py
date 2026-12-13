from typing import Any
from pathlib import Path
import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.api.predict import make_prediction

app = FastAPI(
    title="AutoML Deployment Engine API",
    description="Dataset-trained machine learning prediction service",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    features: dict[str, Any]


@app.get("/health")
def health():
    return {"status": "running", "application": "AutoML Deployment Engine"}


@app.get("/model-info")
def model_info():
    path = Path("artifacts/model_metadata.json")
    if not path.exists():
        raise HTTPException(status_code=404, detail="No trained model available.")
    return json.loads(path.read_text())


@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        result = make_prediction(request.features)
        return {"prediction": result}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
