"""
Verification script for Phase 1 Enhancements:
1. Investment Return Calculator & Property Comparison (src/investment.py)
2. Contemporary Zillow CA Market Trends (src/market_data.py)
3. Per-prediction SHAP Explanations (src/explain.py)
4. 5-Tab Streamlit Dashboard via AppTest (app.py)
"""
import sys
from pathlib import Path
import joblib
import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE))

from streamlit.testing.v1 import AppTest
from src.config import MODEL_PATH
from src.explain import explain_prediction
from src.investment import analyze_investment, compare_properties
from src.market_data import compute_region_summary, load_market_trends


def test_investment_and_comparison() -> None:
    # Example from enhancement roadmap: $300k, $60k down, $2,500 rent, $550 opex -> NOI $23,400, Gross 10%, Net 7.8%
    res = analyze_investment(
        purchase_price=300_000.0,
        down_payment=60_000.0,
        monthly_rent=2_500.0,
        monthly_maintenance=200.0,
        monthly_property_tax=250.0,
        monthly_insurance=100.0,
        annual_interest_rate_pct=6.5,
        loan_term_years=30,
    )
    assert res["monthly_opex"] == 550.0
    assert res["annual_noi"] == 23_400.0
    assert res["gross_rental_yield_pct"] == 10.0
    assert res["net_rental_yield_pct"] == 7.8
    assert res["loan_amount"] == 240_000.0
    assert res["monthly_mortgage"] > 0

    comp_df, winners = compare_properties([
        {"name": "Prop A", "price": 300_000, "bedrooms": 2, "area_sqft": 1200, "monthly_rent": 2000, "monthly_opex": 400},
        {"name": "Prop B", "price": 350_000, "bedrooms": 3, "area_sqft": 1500, "monthly_rent": 2500, "monthly_opex": 400},
        {"name": "Prop C", "price": 280_000, "bedrooms": 2, "area_sqft": 1100, "monthly_rent": 1900, "monthly_opex": 350},
    ])
    assert len(comp_df) == 3
    assert winners["most_affordable"] == "Prop C"
    assert winners["highest_net_yield"] == "Prop B"
    print("PASS: Investment calculator & property comparison verified.")


def test_market_trends() -> None:
    df = load_market_trends()
    assert not df.empty
    summary = compute_region_summary(df, "San Francisco, CA")
    assert summary["latest_home_value"] > 0
    assert summary["yoy_appreciation_pct"] is not None
    print(f"PASS: Zillow CA market trends verified (SF latest: ${summary['latest_home_value']:,.0f}, YoY: {summary['yoy_appreciation_pct']}%).")


def test_shap_explanation() -> None:
    model = joblib.load(MODEL_PATH)
    model.named_steps["model"].n_jobs = 1
    row = pd.DataFrame([{
        "longitude": -122.42, "latitude": 37.77, "housing_median_age": 28.0,
        "total_rooms": 2600.0, "total_bedrooms": 530.0, "population": 1400.0,
        "households": 500.0, "median_income": 5.0, "ocean_proximity": "NEAR BAY",
    }])
    pred = float(model.predict(row)[0])
    base_val, contrib_df = explain_prediction(model, row)
    assert len(contrib_df) == 17
    reconstructed = base_val + contrib_df["Contribution ($)"].sum()
    assert abs(reconstructed - pred) < 50.0, f"SHAP sum {reconstructed} != pred {pred}"
    print(f"PASS: SHAP explanation verified (Pred: ${pred:,.0f}, Base+SHAP: ${reconstructed:,.0f}).")


def test_streamlit_app() -> None:
    at = AppTest.from_file(str(WORKSPACE / "app.py"), default_timeout=90)
    at.run()
    assert not at.exception, f"App raised exception: {at.exception}"
    assert len(at.tabs) == 5, f"Expected 5 tabs, got {len(at.tabs)}"
    assert len(at.error) == 0, f"Unexpected errors: {[e.value for e in at.error]}"

    # Test bad input validation
    at.sidebar.number_input[0].set_value(-1000.0)
    at.run()
    assert not at.exception
    assert any("Asking price" in e.value for e in at.error)
    print("PASS: 5-tab Streamlit AppTest verified (default + bad inputs).")


def run_all() -> None:
    test_investment_and_comparison()
    test_market_trends()
    test_shap_explanation()
    test_streamlit_app()
    print("\n=== ALL PHASE 1 CHECKS PASSED SUCCESSFULLY! ===")


if __name__ == "__main__":
    run_all()
