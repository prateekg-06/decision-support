"""
Pure financial & property-comparison calculations for real estate investment analysis.

All functions are pure and unit-testable so the Streamlit UI and automated tests
share the exact same financial formulas.
"""
from typing import Any, Dict, List, Tuple
import pandas as pd


def calculate_mortgage_payment(
    loan_amount: float,
    annual_interest_rate_pct: float,
    loan_term_years: int = 30,
) -> float:
    """Calculate fixed monthly principal-and-interest mortgage payment ($)."""
    if loan_amount < 0:
        raise ValueError("loan_amount cannot be negative")
    if annual_interest_rate_pct < 0:
        raise ValueError("annual_interest_rate_pct cannot be negative")
    if loan_term_years <= 0:
        raise ValueError("loan_term_years must be positive")
    if loan_amount == 0:
        return 0.0

    n_months = loan_term_years * 12
    monthly_rate = (annual_interest_rate_pct / 100.0) / 12.0
    if monthly_rate == 0:
        return float(loan_amount / n_months)

    factor = (1.0 + monthly_rate) ** n_months
    return float(loan_amount * (monthly_rate * factor) / (factor - 1.0))


def analyze_investment(
    purchase_price: float,
    down_payment: float,
    monthly_rent: float,
    monthly_maintenance: float,
    monthly_property_tax: float,
    monthly_insurance: float,
    annual_interest_rate_pct: float = 6.5,
    loan_term_years: int = 30,
) -> Dict[str, float]:
    """Compute NOI, gross/net rental yield, cap rate, mortgage, cash flow, and CoC return."""
    if purchase_price <= 0:
        raise ValueError("purchase_price must be positive")
    if not (0 <= down_payment <= purchase_price):
        raise ValueError("down_payment must be between 0 and purchase_price")
    if monthly_rent < 0 or monthly_maintenance < 0 or monthly_property_tax < 0 or monthly_insurance < 0:
        raise ValueError("Rent and expense inputs cannot be negative")

    monthly_opex = monthly_maintenance + monthly_property_tax + monthly_insurance
    annual_noi = (monthly_rent - monthly_opex) * 12.0
    gross_yield_pct = ((monthly_rent * 12.0) / purchase_price) * 100.0
    net_yield_pct = (annual_noi / purchase_price) * 100.0  # Also equals Cap Rate

    loan_amount = purchase_price - down_payment
    monthly_mortgage = calculate_mortgage_payment(loan_amount, annual_interest_rate_pct, loan_term_years)
    annual_cash_flow = annual_noi - (monthly_mortgage * 12.0)

    coc_return_pct = (annual_cash_flow / down_payment) * 100.0 if down_payment > 0 else 0.0
    break_even_rent = monthly_opex + monthly_mortgage

    return {
        "monthly_opex": round(float(monthly_opex), 2),
        "annual_noi": round(float(annual_noi), 2),
        "gross_rental_yield_pct": round(float(gross_yield_pct), 2),
        "net_rental_yield_pct": round(float(net_yield_pct), 2),
        "cap_rate_pct": round(float(net_yield_pct), 2),
        "loan_amount": round(float(loan_amount), 2),
        "monthly_mortgage": round(float(monthly_mortgage), 2),
        "annual_cash_flow": round(float(annual_cash_flow), 2),
        "cash_on_cash_return_pct": round(float(coc_return_pct), 2),
        "break_even_monthly_rent": round(float(break_even_rent), 2),
    }


def compare_properties(properties: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Compare multiple properties side-by-side and identify top picks by key metrics."""
    if not properties:
        raise ValueError("At least one property is required for comparison")

    rows = []
    for prop in properties:
        price = float(prop["price"])
        area = float(prop["area_sqft"])
        rent = float(prop["monthly_rent"])
        opex = float(prop.get("monthly_opex", 0.0))
        if price <= 0 or area <= 0:
            raise ValueError(f"Property '{prop['name']}' must have positive price and area_sqft")

        price_per_sqft = price / area
        annual_noi = (rent - opex) * 12.0
        net_yield_pct = (annual_noi / price) * 100.0
        rows.append(
            {
                "Property": str(prop["name"]),
                "Price ($)": round(price, 0),
                "Bedrooms": int(prop["bedrooms"]),
                "Area (sq ft)": round(area, 0),
                "Price / sq ft ($)": round(price_per_sqft, 2),
                "Monthly Rent ($)": round(rent, 0),
                "Net Yield (%)": round(net_yield_pct, 2),
            }
        )

    df = pd.DataFrame(rows)
    winners = {
        "lowest_price_per_sqft": str(df.loc[df["Price / sq ft ($)"].idxmin(), "Property"]),
        "highest_net_yield": str(df.loc[df["Net Yield (%)"].idxmax(), "Property"]),
        "most_affordable": str(df.loc[df["Price ($)"].idxmin(), "Property"]),
    }
    return df, winners
