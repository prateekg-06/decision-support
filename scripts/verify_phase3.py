"""
Verification script for Phase 3: FastAPI REST API (src/api.py).
Tests /health, /predict/property, /predict/census, /investment/analyze,
and 422 validation errors using FastAPI TestClient.
"""
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE))

from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)


def run_checks() -> None:
    # 1. Health check
    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["census_model_loaded"] is True
    assert body["property_model_loaded"] is True
    print("PASS: GET /health verified.")

    # 2. Property prediction
    r_prop = client.post(
        "/predict/property",
        json={"city": "San Diego, CA", "bed": 3, "bath": 2.0, "sqft": 1800.0, "asking_price": 650000.0},
    )
    assert r_prop.status_code == 200, r_prop.text
    prop_data = r_prop.json()
    assert prop_data["predicted_price"] > 0
    assert prop_data["category"] in {"Good deal", "Fair price", "Slightly overpriced", "Overpriced"}
    print(f"PASS: POST /predict/property verified (${prop_data['predicted_price']:,.0f}, {prop_data['category']}).")

    # 3. Census prediction + validation
    r_census = client.post(
        "/predict/census",
        json={
            "longitude": -122.42, "latitude": 37.77, "housing_median_age": 28.0,
            "total_rooms": 2600.0, "total_bedrooms": 530.0, "population": 1400.0,
            "households": 500.0, "median_income": 5.0, "ocean_proximity": "NEAR BAY",
            "asking_price": 280000.0,
        },
    )
    assert r_census.status_code == 200, r_census.text
    assert r_census.json()["predicted_price"] > 0
    print(f"PASS: POST /predict/census verified (${r_census.json()['predicted_price']:,.0f}).")

    # Bad ocean_proximity -> 422
    r_bad = client.post(
        "/predict/census",
        json={
            "longitude": -122.42, "latitude": 37.77, "housing_median_age": 28.0,
            "total_rooms": 2600.0, "total_bedrooms": 530.0, "population": 1400.0,
            "households": 500.0, "median_income": 5.0, "ocean_proximity": "MARS",
            "asking_price": 280000.0,
        },
    )
    assert r_bad.status_code == 422
    print("PASS: Invalid input correctly rejected with HTTP 422.")

    # 4. Investment analysis
    r_inv = client.post(
        "/investment/analyze",
        json={
            "purchase_price": 300000.0, "down_payment": 60000.0, "monthly_rent": 2500.0,
            "monthly_maintenance": 200.0, "monthly_property_tax": 250.0, "monthly_insurance": 100.0,
        },
    )
    assert r_inv.status_code == 200, r_inv.text
    assert r_inv.json()["annual_noi"] == 23400.0
    print("PASS: POST /investment/analyze verified (NOI: $23,400).")

    print("\n=== ALL PHASE 3 CHECKS PASSED SUCCESSFULLY! ===")


if __name__ == "__main__":
    run_checks()
