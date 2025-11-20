# api.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any

from airbnb_predict import predict_price, normalize_city_name, artifacts


app = FastAPI(
    title="Airbnb Price Prediction API",
    description="STA160 Team 12 Airbnb model",
    version="1.0.0",
)

# -------- CORS: allow browser requests (IMPORTANT) --------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # ok for class demo; can restrict later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    city: str
    features: Dict[str, Any]


class PredictResponse(BaseModel):
    city: str
    city_key: str
    prediction: float


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest):
    city_key = normalize_city_name(req.city)

    if city_key not in artifacts["city_models"]:
        raise HTTPException(status_code=400, detail=f"Unsupported city: {city_key}")

    try:
        price = predict_price(req.city, req.features)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    return PredictResponse(
        city=req.city,
        city_key=city_key,
        prediction=price,
    )
