"""
Verification script for Task 7: Streamlit Dashboard (app.py).
Uses Streamlit's AppTest to verify:
1. App loads cleanly with zero exceptions.
2. Default inputs produce a predicted fair value and deal category.
3. Bad inputs (e.g., bedrooms > rooms, negative asking price) show friendly st.error messages.
"""
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE))

from streamlit.testing.v1 import AppTest


def run_checks() -> None:
    print("=== Test 1: Load app.py with Default Inputs ===")
    at = AppTest.from_file(str(WORKSPACE / "app.py"), default_timeout=60)
    at.run()

    assert not at.exception, f"App raised unexpected exception: {at.exception}"
    assert len(at.tabs) == 4, f"Expected 4 tabs, got {len(at.tabs)}"

    metric_labels = [m.label for m in at.metric]
    metric_values = {m.label: m.value for m in at.metric}
    print(f"Metrics rendered: {metric_values}")
    assert "Predicted Fair Value" in metric_labels
    assert "Asking Price" in metric_labels
    assert "Test R²" in metric_labels
    assert len(at.error) == 0, f"Unexpected errors on default inputs: {[e.value for e in at.error]}"
    print("PASS: Default inputs loaded cleanly and produced prediction + KPIs.\n")

    print("=== Test 2: Bad Inputs Show Friendly Errors (No Stack Trace) ===")
    # Set Asking Price <= 0 and Total Bedrooms > Total Rooms
    at.sidebar.number_input[0].set_value(-5000.0)
    at.sidebar.number_input[4].set_value(5000.0)  # bedrooms > default 2600 rooms
    at.run()

    assert not at.exception, f"App raised exception on bad input: {at.exception}"
    err_msgs = [e.value for e in at.error]
    print(f"Friendly error messages displayed: {err_msgs}")
    assert any("Asking price" in msg for msg in err_msgs)
    assert any("bedrooms" in msg.lower() for msg in err_msgs)
    print("PASS: Bad inputs displayed friendly errors without any stack trace.\n")

    print("=== ALL TASK 7 CHECKS PASSED SUCCESSFULLY! ===")


if __name__ == "__main__":
    run_checks()
