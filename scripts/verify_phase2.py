"""
Verification script for Phase 2: Individual Property Valuation.
Tests:
1. Fresh load of model/property_model.pkl predicting on raw 1-row dict.
2. SHAP explanation on property_model.pkl (Base + SHAP == Prediction).
3. Streamlit AppTest across both Valuation Modes (Individual Property & 1990 Census).
"""
import sys
from pathlib import Path
import joblib
import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE))

from streamlit.testing.v1 import AppTest
from src.explain import explain_prediction
from src.property_train import PROPERTY_MODEL_PATH


def test_property_model_and_shap() -> None:
    model = joblib.load(PROPERTY_MODEL_PATH)
    model.named_steps["model"].n_jobs = 1
    row = pd.DataFrame([{"citi": "San Diego, CA", "bed": 3.0, "bath": 2.0, "sqft": 1800.0}])
    pred = float(model.predict(row)[0])
    assert pred > 0

    base_val, contrib_df = explain_prediction(model, row)
    assert len(contrib_df) == 7  # 3 raw numeric + 3 engineered + 1 target-encoded city
    reconstructed = base_val + contrib_df["Contribution ($)"].sum()
    assert abs(reconstructed - pred) < 50.0, f"SHAP sum {reconstructed} != pred {pred}"
    print(f"PASS: Property model + SHAP verified (San Diego 3bd/2ba 1800sqft -> ${pred:,.0f}).")


def test_streamlit_both_modes() -> None:
    at = AppTest.from_file(str(WORKSPACE / "app.py"), default_timeout=90)
    at.run()
    assert not at.exception, f"App raised exception: {at.exception}"
    metric_labels = [m.label for m in at.metric]
    assert "Predicted Property Value" in metric_labels
    assert "Est. Fair $/sq ft" in metric_labels
    assert len(at.error) == 0, f"Unexpected errors: {[e.value for e in at.error]}"

    # Switch to 1990 Census mode and test bad sidebar input
    at.radio[0].set_value("Neighborhood Block Group (1990 CA Census)")
    at.sidebar.number_input[0].set_value(-1000.0)
    at.run()
    assert not at.exception
    assert any("Asking price" in e.value for e in at.error)
    print("PASS: Streamlit AppTest verified both Individual Property and 1990 Census modes.")


if __name__ == "__main__":
    test_property_model_and_shap()
    test_streamlit_both_modes()
    print("\n=== ALL PHASE 2 CHECKS PASSED SUCCESSFULLY! ===")
