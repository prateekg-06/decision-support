"""
Pure business-rule layer for turning model predictions into actionable decisions.

All functions here are pure and unit-testable so both the Streamlit dashboard
and automated tests share the exact same decision logic.
"""
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.config import (
    CALIFORNIA_LAT_MAX,
    CALIFORNIA_LAT_MIN,
    CALIFORNIA_LON_MAX,
    CALIFORNIA_LON_MIN,
    CAUTION_PRICE_THRESHOLD,
    RATIO_FAIR_PRICE_MAX,
    RATIO_GOOD_DEAL_MAX,
    RATIO_SLIGHTLY_OVERPRICED_MAX,
)


def classify_deal(asking_price: float, predicted_price: float) -> str:
    """Classify an asking price against the model's fair-value estimate."""
    if predicted_price <= 0:
        raise ValueError(f"predicted_price must be positive, got {predicted_price}")
    if asking_price < 0:
        raise ValueError(f"asking_price cannot be negative, got {asking_price}")

    ratio = asking_price / predicted_price
    if ratio <= RATIO_GOOD_DEAL_MAX:
        return "Good deal"
    if ratio <= RATIO_FAIR_PRICE_MAX:
        return "Fair price"
    if ratio <= RATIO_SLIGHTLY_OVERPRICED_MAX:
        return "Slightly overpriced"
    return "Overpriced"


def price_difference(asking_price: float, predicted_price: float) -> Tuple[float, float]:
    """Return (dollar_difference, percent_difference) of asking vs predicted price."""
    if predicted_price <= 0:
        raise ValueError(f"predicted_price must be positive, got {predicted_price}")
    diff_dollars = asking_price - predicted_price
    diff_pct = (diff_dollars / predicted_price) * 100.0
    return float(diff_dollars), float(diff_pct)


def recommendation_text(asking_price: float, predicted_price: float) -> str:
    """Generate a plain-language business recommendation for the given prices."""
    category = classify_deal(asking_price, predicted_price)
    diff_dollars, diff_pct = price_difference(asking_price, predicted_price)

    direction = "above" if diff_dollars >= 0 else "below"
    abs_dollars = abs(diff_dollars)
    abs_pct = abs(diff_pct)

    advice_map = {
        "Good deal": "Strong buy candidate: asking price is well below estimated fair value.",
        "Fair price": "Reasonable listing: asking price aligns closely with estimated fair value.",
        "Slightly overpriced": "Consider negotiating: asking price sits moderately above fair value.",
        "Overpriced": "Proceed with caution or pass: asking price is significantly above fair value.",
    }
    return (
        f"{category} — Asking price is ${abs_dollars:,.0f} ({abs_pct:.1f}%) "
        f"{direction} the estimated fair value of ${predicted_price:,.0f}. "
        f"{advice_map[category]}"
    )


def value_tier(predicted_price: float, low_cutoff: float, high_cutoff: float) -> str:
    """Classify a single predicted price into Low, Mid, or High using tercile cutoffs."""
    if low_cutoff > high_cutoff:
        raise ValueError("low_cutoff cannot exceed high_cutoff")
    if predicted_price < low_cutoff:
        return "Low"
    if predicted_price <= high_cutoff:
        return "Mid"
    return "High"


def compute_value_tiers(
    predicted_prices: Sequence[float],
) -> Tuple[List[str], Tuple[float, float]]:
    """Compute tercile cutoffs from predicted prices and label each as Low, Mid, or High."""
    arr = np.asarray(predicted_prices, dtype=float)
    if arr.size == 0:
        raise ValueError("predicted_prices cannot be empty")
    low_cutoff, high_cutoff = np.quantile(arr, [1.0 / 3.0, 2.0 / 3.0])
    tiers = [value_tier(float(p), float(low_cutoff), float(high_cutoff)) for p in arr]
    return tiers, (float(low_cutoff), float(high_cutoff))


def caution_flags(
    predicted_price: float,
    input_row: Optional[Dict[str, Any]] = None,
    feature_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
) -> List[str]:
    """Return warning messages when prediction nears the $500k cap or inputs leave training bounds."""
    flags: List[str] = []

    # Predictions near the 1990 census cap ($500,001) cannot reflect higher true market values
    if predicted_price >= CAUTION_PRICE_THRESHOLD:
        flags.append(
            f"Estimate (${predicted_price:,.0f}) is near the $500,001 dataset cap; "
            "true market value may be higher and less reliable."
        )

    if input_row is None:
        return flags

    lat = input_row.get("latitude")
    lon = input_row.get("longitude")
    if lat is not None and not (CALIFORNIA_LAT_MIN <= float(lat) <= CALIFORNIA_LAT_MAX):
        flags.append(f"Latitude {lat} is outside California bounds [{CALIFORNIA_LAT_MIN}, {CALIFORNIA_LAT_MAX}].")
    if lon is not None and not (CALIFORNIA_LON_MIN <= float(lon) <= CALIFORNIA_LON_MAX):
        flags.append(f"Longitude {lon} is outside California bounds [{CALIFORNIA_LON_MIN}, {CALIFORNIA_LON_MAX}].")

    if feature_ranges:
        for col, (min_val, max_val) in feature_ranges.items():
            val = input_row.get(col)
            if val is not None and not (min_val <= float(val) <= max_val):
                flags.append(
                    f"Input '{col}' ({val}) is outside training range [{min_val:.2f}, {max_val:.2f}]."
                )

    return flags
