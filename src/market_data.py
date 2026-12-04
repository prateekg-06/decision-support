"""
Contemporary California market trends loader and appreciation metrics.

Reads Zillow Research ZHVI (home values) and ZORI (monthly rents) for California
metros from data/ca_market_trends.csv and computes YoY and 5-year appreciation.
"""
from pathlib import Path
from typing import Any, Dict, Optional
import pandas as pd

from src.config import DATA_DIR

MARKET_TRENDS_PATH: Path = DATA_DIR / "ca_market_trends.csv"


def load_market_trends(filepath: Optional[Path] = None) -> pd.DataFrame:
    """Load contemporary California metro home-value and rent time-series data."""
    path = filepath or MARKET_TRENDS_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Market trends data not found at {path}. Run `python scripts/fetch_zillow_data.py` first."
        )
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values(["region", "date"]).reset_index(drop=True)


def _pct_change_over_months(series_df: pd.DataFrame, months: int) -> Optional[float]:
    """Compute percentage home-value change looking back `months` from the latest date."""
    if len(series_df) < 2:
        return None
    latest_row = series_df.iloc[-1]
    target_date = latest_row["date"] - pd.DateOffset(months=months)
    past = series_df[series_df["date"] <= target_date]
    if past.empty:
        return None
    past_val = float(past.iloc[-1]["home_value"])
    if past_val <= 0:
        return None
    return round(((float(latest_row["home_value"]) - past_val) / past_val) * 100.0, 2)


def compute_region_summary(df: pd.DataFrame, region: str) -> Dict[str, Any]:
    """Return latest home value, rent, 1Y/5Y appreciation, and market direction for a metro."""
    sub = df[df["region"] == region].sort_values("date")
    if sub.empty:
        raise ValueError(f"Region '{region}' not found in market trends dataset.")

    latest = sub.iloc[-1]
    yoy_pct = _pct_change_over_months(sub, 12)
    five_yr_pct = _pct_change_over_months(sub, 60)

    if yoy_pct is None:
        direction = "Insufficient history"
    elif yoy_pct > 1.0:
        direction = "Increasing"
    elif yoy_pct < -1.0:
        direction = "Declining"
    else:
        direction = "Flat"

    latest_rent = float(latest["monthly_rent"]) if pd.notna(latest["monthly_rent"]) else None
    return {
        "region": region,
        "latest_date": str(latest["date"].date()),
        "latest_home_value": round(float(latest["home_value"]), 0),
        "latest_monthly_rent": round(latest_rent, 0) if latest_rent is not None else None,
        "yoy_appreciation_pct": yoy_pct,
        "five_year_appreciation_pct": five_yr_pct,
        "market_direction": direction,
    }
