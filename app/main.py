"""FastAPI inference service for California Housing price prediction."""

from contextlib import asynccontextmanager
from typing import Any, Dict, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.config import MODEL_PATH

ml_artifacts: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the serialized scikit-learn pipeline once on startup."""
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model artifact not found at {MODEL_PATH}. Run 'python -m src.train' first."
        )
    ml_artifacts["pipeline"] = joblib.load(MODEL_PATH)
    yield
    ml_artifacts.clear()


app = FastAPI(
    title="California Housing Price Prediction API",
    description="Production inference endpoint backed by a scikit-learn Pipeline.",
    version="1.0.0",
    lifespan=lifespan,
)


class HouseFeatures(BaseModel):
    """Input schema matching OpenML dataset 43939 raw feature columns."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "longitude": -122.23,
                "latitude": 37.88,
                "housing_median_age": 41.0,
                "total_rooms": 880.0,
                "total_bedrooms": 129.0,
                "population": 322.0,
                "households": 126.0,
                "median_income": 8.3252,
                "ocean_proximity": "NEAR BAY",
            }
        }
    )

    longitude: float = Field(..., description="Block group longitude")
    latitude: float = Field(..., description="Block group latitude")
    housing_median_age: float = Field(..., ge=0, description="Median age of houses in block")
    total_rooms: float = Field(..., gt=0, description="Total rooms in block")
    total_bedrooms: float | None = Field(
        default=None, ge=0, description="Total bedrooms in block (nullable; imputed by pipeline)"
    )
    population: float = Field(..., gt=0, description="Block population")
    households: float = Field(..., gt=0, description="Number of households in block")
    median_income: float = Field(..., gt=0, description="Median income in tens of thousands USD")
    ocean_proximity: Literal[
        "NEAR BAY", "<1H OCEAN", "INLAND", "NEAR OCEAN", "ISLAND"
    ] = Field(..., description="Proximity of block to the ocean")


class PredictionResponse(BaseModel):
    """Response schema for predicted median house value."""

    predicted_price: float


@app.get("/health", tags=["Operations"])
def health_check() -> Dict[str, str]:
    """Liveness and readiness check verifying model load state."""
    if "pipeline" not in ml_artifacts:
        raise HTTPException(status_code=503, detail="Model pipeline is not loaded.")
    return {"status": "healthy", "model_path": str(MODEL_PATH.name)}


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_price(features: HouseFeatures) -> PredictionResponse:
    """Predict house price from raw input features."""
    pipeline = ml_artifacts.get("pipeline")
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model pipeline is not loaded.")

    # Convert validated Pydantic model into a single-row DataFrame matching training columns
    input_df = pd.DataFrame([features.model_dump()])

    try:
        prediction = pipeline.predict(input_df)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failure: {exc}") from exc

    return PredictionResponse(predicted_price=float(prediction[0]))