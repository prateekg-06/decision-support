"""
FastAPI REST API for California Housing Valuation & Investment Intelligence.

Exposes:
- GET  /health               -> Service & model status
- POST /predict/property     -> Individual property valuation + deal recommendation
- POST /predict/census       -> 1990 block-group valuation + caution flags
- POST /investment/analyze   -> NOI, yields, cap rate, mortgage, and cash flow
"""
from functools import lru_cache
from typing import Any, Dict, List
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import (
    CALIFORNIA_LAT_MAX,
    CALIFORNIA_LAT_MIN,
    CALIFORNIA_LON_MAX,
    CALIFORNIA_LON_MIN,
    MODEL_PATH,
    VALID_OCEAN_PROXIMITIES,
)
from src.investment import analyze_investment
from src.property_train import PROPERTY_MODEL_PATH
from src.rules import caution_flags, classify_deal, price_difference, recommendation_text

app = FastAPI(
    title="California Housing Decision Support API",
    description="REST API for property valuation, deal classification, and investment analytics.",
    version="2.0.0",
)


@lru_cache(maxsize=1)
def get_census_model() -> Any:
    """Load and cache the 1990 census block-group pipeline."""
    m = joblib.load(MODEL_PATH)
    if hasattr(m, "named_steps") and "model" in m.named_steps and hasattr(m.named_steps["model"], "n_jobs"):
        m.named_steps["model"].n_jobs = 1
    return m


@lru_cache(maxsize=1)
def get_property_model() -> Any:
    """Load and cache the Phase 2 individual property valuation pipeline."""
    m = joblib.load(PROPERTY_MODEL_PATH)
    if hasattr(m, "named_steps") and "model" in m.named_steps and hasattr(m.named_steps["model"], "n_jobs"):
        m.named_steps["model"].n_jobs = 1
    return m


class PropertyRequest(BaseModel):
    city: str = Field(..., examples=["San Diego, CA"])
    bed: int = Field(..., ge=1, le=20, examples=[3])
    bath: float = Field(..., ge=1.0, le=20.0, examples=[2.0])
    sqft: float = Field(..., gt=100.0, le=50000.0, examples=[1800.0])
    asking_price: float = Field(..., gt=0.0, examples=[650000.0])


class CensusRequest(BaseModel):
    longitude: float = Field(..., ge=CALIFORNIA_LON_MIN, le=CALIFORNIA_LON_MAX, examples=[-122.42])
    latitude: float = Field(..., ge=CALIFORNIA_LAT_MIN, le=CALIFORNIA_LAT_MAX, examples=[37.77])
    housing_median_age: float = Field(..., ge=1.0, examples=[28.0])
    total_rooms: float = Field(..., ge=1.0, examples=[2600.0])
    total_bedrooms: float = Field(..., ge=0.0, examples=[530.0])
    population: float = Field(..., ge=1.0, examples=[1400.0])
    households: float = Field(..., ge=1.0, examples=[500.0])
    median_income: float = Field(..., gt=0.0, examples=[5.0])
    ocean_proximity: str = Field(..., examples=["NEAR BAY"])
    asking_price: float = Field(..., gt=0.0, examples=[280000.0])


class InvestmentRequest(BaseModel):
    purchase_price: float = Field(..., gt=0.0, examples=[350000.0])
    down_payment: float = Field(..., ge=0.0, examples=[70000.0])
    monthly_rent: float = Field(..., ge=0.0, examples=[2600.0])
    monthly_maintenance: float = Field(200.0, ge=0.0)
    monthly_property_tax: float = Field(300.0, ge=0.0)
    monthly_insurance: float = Field(120.0, ge=0.0)
    annual_interest_rate_pct: float = Field(6.5, ge=0.0, le=25.0)
    loan_term_years: int = Field(30, ge=1, le=40)


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Verify API readiness and model artifact availability."""
    return {
        "status": "ok",
        "census_model_loaded": MODEL_PATH.exists(),
        "property_model_loaded": PROPERTY_MODEL_PATH.exists(),
    }


@app.post("/predict/property")
def predict_property(req: PropertyRequest) -> Dict[str, Any]:
    """Predict fair value for an individual property and return deal recommendation."""
    model = get_property_model()
    df = pd.DataFrame([{"citi": req.city, "bed": float(req.bed), "bath": float(req.bath), "sqft": float(req.sqft)}])
    predicted = float(model.predict(df)[0])
    diff_dollars, diff_pct = price_difference(req.asking_price, predicted)
    return {
        "predicted_price": round(predicted, 2),
        "asking_price": req.asking_price,
        "price_per_sqft": round(predicted / req.sqft, 2),
        "category": classify_deal(req.asking_price, predicted),
        "difference_dollars": round(diff_dollars, 2),
        "difference_pct": round(diff_pct, 2),
        "recommendation": recommendation_text(req.asking_price, predicted),
    }


@app.post("/predict/census")
def predict_census(req: CensusRequest) -> Dict[str, Any]:
    """Predict 1990 census block-group median value and return deal + caution flags."""
    if req.ocean_proximity not in VALID_OCEAN_PROXIMITIES:
        raise HTTPException(
            status_code=422,
            detail=f"ocean_proximity must be one of {VALID_OCEAN_PROXIMITIES}",
        )
    if req.total_bedrooms > req.total_rooms:
        raise HTTPException(status_code=422, detail="total_bedrooms cannot exceed total_rooms")

    model = get_census_model()
    row = req.model_dump(exclude={"asking_price"})
    predicted = float(model.predict(pd.DataFrame([row]))[0])
    diff_dollars, diff_pct = price_difference(req.asking_price, predicted)
    flags: List[str] = caution_flags(predicted, input_row=row)

    return {
        "predicted_price": round(predicted, 2),
        "asking_price": req.asking_price,
        "category": classify_deal(req.asking_price, predicted),
        "difference_dollars": round(diff_dollars, 2),
        "difference_pct": round(diff_pct, 2),
        "recommendation": recommendation_text(req.asking_price, predicted),
        "caution_flags": flags,
    }


@app.post("/investment/analyze")
def investment_analysis(req: InvestmentRequest) -> Dict[str, float]:
    """Calculate rental yields, NOI, cap rate, mortgage, and cash-on-cash ROI."""
    if req.down_payment > req.purchase_price:
        raise HTTPException(status_code=422, detail="down_payment cannot exceed purchase_price")
    return analyze_investment(**req.model_dump())
