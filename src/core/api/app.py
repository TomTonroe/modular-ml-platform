from __future__ import annotations
from fastapi import FastAPI, Depends, HTTPException, APIRouter
from pydantic import BaseModel
import pandas as pd
import time
from datetime import datetime
from sqlalchemy.orm import Session
from typing import Any, Dict, List, Union
from core.config.settings import get_settings
from core.ml.model import load_model, list_available_models
from core.database import get_db, Prediction

settings = get_settings()
app = FastAPI(title=settings.app_name, version="1.0.0")

# API v1 router
v1_router = APIRouter(prefix="/api/v1", tags=["v1"])


class PredictRequest(BaseModel):
    # Flexible features that can handle different data types
    features: Dict[str, Union[str, int, float, bool]]
    model_name: str  # Required - no default fallback
    model_stage: str = "Production"  # MLflow stage


class PredictResponse(BaseModel):
    prediction: Union[float, int, str, List]  # Support different prediction types
    model_name: str
    model_version: str
    model_stage: str
    prediction_time_ms: float
    features_used: Dict[str, Any]


class SummarizeRequest(BaseModel):
    text: str


class SummarizeResponse(BaseModel):
    task: str
    output: str


@app.get("/health")
async def health():
    return {"status": "ok", "env": settings.env, "version": "1.0.0"}


@v1_router.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest, db: Session = Depends(get_db)):
    start_time = time.time()

    try:
        # Use the specified model name (required in request)
        model_name = req.model_name
        model_stage = req.model_stage

        # Load model from MLflow
        model_info = load_model(model_name=model_name, stage=model_stage)
        model = model_info["model"]
        model_metadata = model_info["metadata"]

        # Prepare features for prediction
        df = pd.DataFrame([req.features])

        # Make prediction
        prediction_raw = model.predict(df)

        # Handle different prediction types
        if hasattr(prediction_raw, "tolist"):
            prediction = (
                prediction_raw.tolist()[0] if len(prediction_raw) == 1 else prediction_raw.tolist()
            )
        else:
            prediction = (
                float(prediction_raw[0])
                if hasattr(prediction_raw, "__getitem__")
                else float(prediction_raw)
            )

        prediction_time_ms = (time.time() - start_time) * 1000

        # Log prediction to database
        try:
            prediction_log = Prediction(
                features=req.features,
                prediction=(
                    float(prediction) if isinstance(prediction, (int, float)) else str(prediction)
                ),
                model_name=model_metadata["name"],
                model_version=model_metadata["version"],
                prediction_time_ms=prediction_time_ms,
                created_at=datetime.utcnow(),
            )
            db.add(prediction_log)
            db.commit()
        except Exception as e:
            print(f"Warning: Failed to log prediction to database: {e}")
            db.rollback()

        return PredictResponse(
            prediction=prediction,
            model_name=model_metadata["name"],
            model_version=model_metadata["version"],
            model_stage=model_metadata["stage"],
            prediction_time_ms=prediction_time_ms,
            features_used=req.features,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@v1_router.get("/models")
async def get_models():
    """List all available models from MLflow registry."""
    try:
        models = list_available_models()
        return {"models": models, "count": len(models)}
    except Exception as e:
        return {"models": [], "count": 0, "error": str(e)}


@v1_router.get("/models/{model_name}/features")
async def get_model_features(model_name: str, stage: str = "Production"):
    """Get required feature names for a specific model from MLflow metadata."""
    try:
        from core.ml.model import get_model_feature_schema
        
        feature_names = get_model_feature_schema(model_name, stage)
        
        return {
            "model_name": model_name,
            "stage": stage,
            "feature_names": feature_names
        }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get features for {model_name}: {str(e)}")


@v1_router.get("/models/{model_name}/metrics")
async def get_model_metrics(model_name: str, stage: str = "Production"):
    """Get model metrics from MLflow run data."""
    try:
        from core.ml.model import get_model_metrics_from_mlflow
        
        metrics = get_model_metrics_from_mlflow(model_name, stage)
        
        return {
            "model_name": model_name,
            "stage": stage,
            "metrics": metrics
        }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get metrics for {model_name}: {str(e)}")


# Register the v1 router
app.include_router(v1_router)
