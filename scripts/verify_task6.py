"""
Unit tests for Task 6: Business Rules Layer (src/rules.py).
Verifies every deal classification boundary (0.90, 1.10, 1.25),
the $480k caution flag, out-of-range input flags, and tercile value tiers.
"""
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE))

from src.rules import (
    caution_flags,
    classify_deal,
    compute_value_tiers,
    price_difference,
    recommendation_text,
    value_tier,
)


def test_classify_deal_boundaries() -> None:
    predicted = 100_000.0

    # Boundary 0.90: <= 0.90 is Good deal, just above is Fair price
    assert classify_deal(85_000.0, predicted) == "Good deal"
    assert classify_deal(90_000.0, predicted) == "Good deal"
    assert classify_deal(90_001.0, predicted) == "Fair price"

    # Boundary 1.10: <= 1.10 is Fair price, just above is Slightly overpriced
    assert classify_deal(100_000.0, predicted) == "Fair price"
    assert classify_deal(110_000.0, predicted) == "Fair price"
    assert classify_deal(110_001.0, predicted) == "Slightly overpriced"

    # Boundary 1.25: <= 1.25 is Slightly overpriced, > 1.25 is Overpriced
    assert classify_deal(125_000.0, predicted) == "Slightly overpriced"
    assert classify_deal(125_001.0, predicted) == "Overpriced"
    assert classify_deal(150_000.0, predicted) == "Overpriced"


def test_price_difference_and_recommendation() -> None:
    diff_dollars, diff_pct = price_difference(90_000.0, 100_000.0)
    assert diff_dollars == -10_000.0
    assert abs(diff_pct - (-10.0)) < 1e-9

    msg = recommendation_text(90_000.0, 100_000.0)
    assert "Good deal" in msg
    assert "$10,000" in msg
    assert "10.0%" in msg
    assert "below" in msg


def test_caution_flags() -> None:
    # Below 480k -> no cap flag
    assert caution_flags(479_999.0) == []

    # At or above 480k -> cap caution flag triggered
    flags_at_480k = caution_flags(480_000.0)
    assert len(flags_at_480k) == 1
    assert "500,001" in flags_at_480k[0]

    flags_above = caution_flags(500_001.0)
    assert len(flags_above) == 1

    # Out-of-bounds input + training range check
    ranges = {"median_income": (0.5, 15.0)}
    oob_flags = caution_flags(
        250_000.0,
        input_row={"latitude": 45.0, "longitude": -122.0, "median_income": 20.0},
        feature_ranges=ranges,
    )
    assert len(oob_flags) == 2
    assert any("Latitude" in f for f in oob_flags)
    assert any("median_income" in f for f in oob_flags)


def test_value_tiers() -> None:
    assert value_tier(100_000.0, 150_000.0, 250_000.0) == "Low"
    assert value_tier(150_000.0, 150_000.0, 250_000.0) == "Mid"
    assert value_tier(250_000.0, 150_000.0, 250_000.0) == "Mid"
    assert value_tier(300_000.0, 150_000.0, 250_000.0) == "High"

    tiers, (low_c, high_c) = compute_value_tiers([100_000, 150_000, 200_000, 250_000, 300_000, 400_000])
    assert low_c < high_c
    assert set(tiers) == {"Low", "Mid", "High"}


def run_all() -> None:
    test_classify_deal_boundaries()
    print("PASS: test_classify_deal_boundaries (0.90, 1.10, 1.25)")
    test_price_difference_and_recommendation()
    print("PASS: test_price_difference_and_recommendation")
    test_caution_flags()
    print("PASS: test_caution_flags (480k cap + out-of-range checks)")
    test_value_tiers()
    print("PASS: test_value_tiers (Low / Mid / High terciles)")
    print("\n=== ALL TASK 6 TESTS PASSED SUCCESSFULLY! ===")


if __name__ == "__main__":
    run_all()
