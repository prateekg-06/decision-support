"""
Streamlit Decision Support Dashboard for California Housing Valuation & Investment Intelligence.

Integrates:
1. Persisted scikit-learn pipeline (model/model.pkl) + SHAP explanations (src/explain.py)
2. Pure business rules (src/rules.py)
3. Contemporary Zillow CA metro market trends (src/market_data.py)
4. Investment return calculator & property comparison (src/investment.py)
"""
import json
from typing import Any, Dict, List, Tuple
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    CALIFORNIA_LAT_MAX,
    CALIFORNIA_LAT_MIN,
    CALIFORNIA_LON_MAX,
    CALIFORNIA_LON_MIN,
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    TARGET_CAP_VALUE,
    TARGET_COL,
    VALID_OCEAN_PROXIMITIES,
)
from src.data import load_housing
from src.explain import explain_prediction
from src.investment import analyze_investment, compare_properties
from src.market_data import compute_region_summary, load_market_trends
from src.property_train import PROPERTY_METRICS_PATH, PROPERTY_MODEL_PATH
from src.rules import (
    caution_flags,
    classify_deal,
    compute_value_tiers,
    price_difference,
    recommendation_text,
)

st.set_page_config(
    page_title="CA Housing Decision Support",
    page_icon="🏠",
    layout="wide",
)


@st.cache_resource
def load_model() -> Any:
    """Load the persisted full scikit-learn pipeline once per session."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact missing at {MODEL_PATH}. Run `python -m src.train` first.")
    pipeline = joblib.load(MODEL_PATH)
    # Use single-threaded prediction in Streamlit to avoid worker-process overhead/hangs on Windows
    if hasattr(pipeline, "named_steps") and "model" in pipeline.named_steps:
        if hasattr(pipeline.named_steps["model"], "n_jobs"):
            pipeline.named_steps["model"].n_jobs = 1
    return pipeline


@st.cache_data
def load_data() -> pd.DataFrame:
    """Load and cache the California housing dataset."""
    return load_housing()


@st.cache_data
def load_metrics() -> Dict[str, Any]:
    """Load saved CV and test evaluation metrics from model/metrics.json."""
    if not METRICS_PATH.exists():
        raise FileNotFoundError(f"Metrics file missing at {METRICS_PATH}. Run `python -m src.train` first.")
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_zillow_data() -> pd.DataFrame:
    """Load and cache contemporary Zillow CA metro home-value and rent trends."""
    return load_market_trends()


@st.cache_resource
def load_property_model() -> Any:
    """Load the persisted individual property valuation pipeline."""
    if not PROPERTY_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Property model missing at {PROPERTY_MODEL_PATH}. Run `python -m src.property_train` first."
        )
    pipeline = joblib.load(PROPERTY_MODEL_PATH)
    if hasattr(pipeline, "named_steps") and "model" in pipeline.named_steps:
        if hasattr(pipeline.named_steps["model"], "n_jobs"):
            pipeline.named_steps["model"].n_jobs = 1
    return pipeline


@st.cache_data
def load_property_metrics() -> Dict[str, Any]:
    """Load saved evaluation metrics and city list for the property valuation model."""
    with open(PROPERTY_METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def get_scored_data(_model: Any, df: pd.DataFrame) -> Tuple[pd.DataFrame, Tuple[float, float]]:
    """Score all block groups with the saved model and assign Low/Mid/High value tiers."""
    scored = df.copy()
    features = scored.drop(columns=[TARGET_COL])
    scored["predicted_value"] = _model.predict(features)
    tiers, cutoffs = compute_value_tiers(scored["predicted_value"].tolist())
    scored["value_tier"] = tiers
    return scored, cutoffs


def get_training_ranges(df: pd.DataFrame) -> Dict[str, Tuple[float, float]]:
    """Compute min/max ranges of numeric features for out-of-range caution flags."""
    return {col: (float(df[col].min()), float(df[col].max())) for col in NUMERIC_FEATURES}


def validate_user_inputs(row: Dict[str, Any], asking_price: float) -> List[str]:
    """Return friendly validation errors for invalid user inputs (never raise stack traces)."""
    errors: List[str] = []
    if asking_price <= 0:
        errors.append("Asking price must be greater than $0.")
    if row["median_income"] <= 0:
        errors.append("Median income must be greater than 0 (in $10,000s).")
    if row["housing_median_age"] <= 0:
        errors.append("Housing median age must be at least 1 year.")
    if row["total_rooms"] < 1:
        errors.append("Total rooms must be at least 1.")
    if row["total_bedrooms"] < 0:
        errors.append("Total bedrooms cannot be negative.")
    if row["total_bedrooms"] > row["total_rooms"]:
        errors.append("Total bedrooms cannot exceed total rooms.")
    if row["population"] < 1:
        errors.append("Population must be at least 1.")
    if row["households"] < 1:
        errors.append("Households must be at least 1.")
    if not (CALIFORNIA_LAT_MIN <= row["latitude"] <= CALIFORNIA_LAT_MAX):
        errors.append(f"Latitude must be within California [{CALIFORNIA_LAT_MIN}, {CALIFORNIA_LAT_MAX}].")
    if not (CALIFORNIA_LON_MIN <= row["longitude"] <= CALIFORNIA_LON_MAX):
        errors.append(f"Longitude must be within California [{CALIFORNIA_LON_MIN}, {CALIFORNIA_LON_MAX}].")
    return errors


def render_sidebar_inputs() -> Tuple[Dict[str, Any], float]:
    """Render property and asking-price inputs in the sidebar with sensible defaults."""
    st.sidebar.header("Property & Listing Inputs")
    asking_price = st.sidebar.number_input("Asking Price ($)", value=280000.0, step=5000.0, format="%.0f")
    median_income = st.sidebar.number_input("Median Income ($10,000s)", value=5.0, step=0.25, format="%.2f")
    housing_median_age = st.sidebar.number_input("Housing Median Age (years)", value=28.0, step=1.0, format="%.0f")
    total_rooms = st.sidebar.number_input("Total Rooms (block group)", value=2600.0, step=50.0, format="%.0f")
    total_bedrooms = st.sidebar.number_input("Total Bedrooms (block group)", value=530.0, step=10.0, format="%.0f")
    population = st.sidebar.number_input("Population (block group)", value=1400.0, step=50.0, format="%.0f")
    households = st.sidebar.number_input("Households (block group)", value=500.0, step=10.0, format="%.0f")
    latitude = st.sidebar.number_input("Latitude", value=37.77, step=0.05, format="%.4f")
    longitude = st.sidebar.number_input("Longitude", value=-122.42, step=0.05, format="%.4f")
    ocean_proximity = st.sidebar.selectbox("Ocean Proximity", options=VALID_OCEAN_PROXIMITIES, index=3)

    row = {
        "longitude": float(longitude),
        "latitude": float(latitude),
        "housing_median_age": float(housing_median_age),
        "total_rooms": float(total_rooms),
        "total_bedrooms": float(total_bedrooms),
        "population": float(population),
        "households": float(households),
        "median_income": float(median_income),
        "ocean_proximity": str(ocean_proximity),
    }
    return row, float(asking_price)


def render_individual_property_valuation(prop_model: Any, prop_metrics: Dict[str, Any]) -> None:
    """Render Individual Property Valuation (Phase 2) using property-level features."""
    cities = prop_metrics.get("cities", ["San Diego, CA", "Los Angeles, CA"])
    default_city_idx = cities.index("San Diego, CA") if "San Diego, CA" in cities else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    city = c1.selectbox("City", options=cities, index=default_city_idx)
    bed = c2.number_input("Bedrooms", min_value=1, max_value=12, value=3, step=1)
    bath = c3.number_input("Bathrooms", min_value=1.0, max_value=12.0, value=2.0, step=0.5)
    sqft = c4.number_input("Built-up Area (sq ft)", min_value=200.0, max_value=20000.0, value=1800.0, step=50.0)
    asking = c5.number_input("Property Asking Price ($)", min_value=10000.0, value=650000.0, step=10000.0)

    input_df = pd.DataFrame([{"citi": city, "bed": float(bed), "bath": float(bath), "sqft": float(sqft)}])
    predicted_price = float(prop_model.predict(input_df)[0])
    category = classify_deal(asking, predicted_price)
    diff_dollars, diff_pct = price_difference(asking, predicted_price)
    rec_msg = recommendation_text(asking, predicted_price)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted Property Value", f"${predicted_price:,.0f}")
    m2.metric("Asking Price", f"${asking:,.0f}", delta=f"{diff_pct:+.1f}% vs fair value", delta_color="inverse")
    m3.metric("Price Difference", f"${diff_dollars:+,.0f}")
    m4.metric("Est. Fair $/sq ft", f"${predicted_price / sqft:,.0f}")

    badge_fn = {
        "Good deal": st.success,
        "Fair price": st.info,
        "Slightly overpriced": st.warning,
        "Overpriced": st.error,
    }.get(category, st.info)
    badge_fn(rec_msg)

    st.caption(
        f"Model: **{prop_metrics['best_model']}** trained on {prop_metrics['train_rows']:,} SoCal listings "
        f"({prop_metrics['num_cities']} cities) | Test R²: {prop_metrics['test_metrics']['r2']:.4f} | "
        f"Test MAE: ${prop_metrics['test_metrics']['mae']:,.0f}"
    )

    if st.checkbox("Show SHAP explanation for this property", value=True, key="prop_shap"):
        base_val, contrib_df = explain_prediction(prop_model, input_df)
        top_contrib = contrib_df.iloc[::-1]
        colors = ["#2ca02c" if v >= 0 else "#d62728" for v in top_contrib["Contribution ($)"]]
        fig = go.Figure(
            go.Bar(
                x=top_contrib["Contribution ($)"],
                y=top_contrib["Feature"],
                orientation="h",
                marker_color=colors,
            )
        )
        fig.update_layout(
            title=f"Property SHAP Contributions vs. Base Value (${base_val:,.0f})",
            xaxis_title="Impact on Predicted Value ($)",
            yaxis_title="Feature",
            height=320,
        )
        st.plotly_chart(fig, width="stretch")


def render_predict_tab(
    model: Any,
    prop_model: Any,
    prop_metrics: Dict[str, Any],
    metrics: Dict[str, Any],
    feature_ranges: Dict[str, Tuple[float, float]],
    input_row: Dict[str, Any],
    asking_price: float,
) -> None:
    """Render Tab 1: switch cleanly between Individual Property (Phase 2) and 1990 Census models."""
    mode = st.radio(
        "Valuation Mode",
        options=["Individual Property (Modern SoCal Listings)", "Neighborhood Block Group (1990 CA Census)"],
        horizontal=True,
    )
    if mode.startswith("Individual Property"):
        st.subheader("Individual Property Valuation & Deal Recommendation")
        render_individual_property_valuation(prop_model, prop_metrics)
        return

    st.subheader("Neighborhood Block-Group Valuation (1990 Census)")
    errors = validate_user_inputs(input_row, asking_price)
    if errors:
        for err in errors:
            st.error(err)
        return

    input_df = pd.DataFrame([input_row])
    predicted_price = float(model.predict(input_df)[0])
    category = classify_deal(asking_price, predicted_price)
    diff_dollars, diff_pct = price_difference(asking_price, predicted_price)
    rec_msg = recommendation_text(asking_price, predicted_price)

    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Fair Value", f"${predicted_price:,.0f}")
    col2.metric("Asking Price", f"${asking_price:,.0f}", delta=f"{diff_pct:+.1f}% vs fair value", delta_color="inverse")
    col3.metric("Price Difference", f"${diff_dollars:+,.0f}")

    badge_fn = {
        "Good deal": st.success,
        "Fair price": st.info,
        "Slightly overpriced": st.warning,
        "Overpriced": st.error,
    }.get(category, st.info)
    badge_fn(rec_msg)

    for flag in caution_flags(predicted_price, input_row=input_row, feature_ranges=feature_ranges):
        st.warning(f"Caution: {flag}")

    st.markdown("### Why This Valuation? (SHAP Feature Contributions)")
    if st.checkbox("Show per-prediction SHAP explanation", value=True):
        base_val, contrib_df = explain_prediction(model, input_df)
        top_contrib = contrib_df.head(8).iloc[::-1]
        colors = ["#2ca02c" if v >= 0 else "#d62728" for v in top_contrib["Contribution ($)"]]
        fig = go.Figure(
            go.Bar(
                x=top_contrib["Contribution ($)"],
                y=top_contrib["Feature"],
                orientation="h",
                marker_color=colors,
            )
        )
        fig.update_layout(
            title=f"Top SHAP Contributions vs. Base Value (${base_val:,.0f})",
            xaxis_title="Impact on Predicted Value ($)",
            yaxis_title="Feature",
            height=360,
        )
        st.plotly_chart(fig, width="stretch")


def render_market_trends_tab(df: pd.DataFrame, zillow_df: pd.DataFrame) -> None:
    """Render Tab 2: contemporary Zillow CA metro trends (Plotly) + 1990 Census exploration."""
    st.subheader("Contemporary California Market Trends (Zillow Research)")
    regions = sorted(zillow_df["region"].unique().tolist())
    default_idx = regions.index("San Francisco, CA") if "San Francisco, CA" in regions else 0
    selected_region = st.selectbox("Select California Metro", options=regions, index=default_idx)

    summary = compute_region_summary(zillow_df, selected_region)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Typical Home Value", f"${summary['latest_home_value']:,.0f}", help=f"As of {summary['latest_date']}")
    rent_str = f"${summary['latest_monthly_rent']:,.0f}/mo" if summary["latest_monthly_rent"] else "N/A"
    m2.metric("Typical Monthly Rent", rent_str)
    yoy_str = f"{summary['yoy_appreciation_pct']:+.2f}%" if summary["yoy_appreciation_pct"] is not None else "N/A"
    m3.metric("1-Year Appreciation", yoy_str, delta=summary["market_direction"])
    five_yr_str = f"{summary['five_year_appreciation_pct']:+.2f}%" if summary["five_year_appreciation_pct"] is not None else "N/A"
    m4.metric("5-Year Appreciation", five_yr_str)

    region_series = zillow_df[zillow_df["region"] == selected_region]
    fig_val = px.line(
        region_series,
        x="date",
        y="home_value",
        title=f"{selected_region} — Typical Home Value (2018–2026)",
        labels={"date": "Date", "home_value": "Home Value ($)"},
    )
    st.plotly_chart(fig_val, width="stretch")

    st.divider()
    st.subheader("1990 Census Spatial & Income Explorer")
    col_f1, col_f2 = st.columns(2)
    selected_ocean = col_f1.multiselect("Filter by Ocean Proximity", options=VALID_OCEAN_PROXIMITIES, default=VALID_OCEAN_PROXIMITIES)
    inc_min, inc_max = float(df["median_income"].min()), float(df["median_income"].max())
    income_range = col_f2.slider("Median Income Range ($10,000s)", inc_min, inc_max, (inc_min, inc_max))

    filtered = df[df["ocean_proximity"].isin(selected_ocean) & df["median_income"].between(income_range[0], income_range[1])]
    if filtered.empty:
        st.info("No block groups match the selected filters.")
        return

    c1, c2 = st.columns(2)
    with c1:
        ocean_avg = filtered.groupby("ocean_proximity")["median_house_value"].median().sort_values(ascending=False)
        st.bar_chart(ocean_avg)
    with c2:
        map_df = filtered[["latitude", "longitude"]].rename(columns={"longitude": "lon", "latitude": "lat"})
        st.map(map_df.sample(min(2500, len(map_df)), random_state=42))


def render_investment_tab() -> None:
    """Render Tab 3: Investment Return Calculator & Side-by-Side Property Comparison."""
    st.subheader("Investment Return Calculator")
    c1, c2, c3, c4 = st.columns(4)
    purchase_price = c1.number_input("Purchase Price ($)", min_value=10000.0, value=350000.0, step=10000.0)
    down_payment = c2.number_input("Down Payment ($)", min_value=0.0, max_value=float(purchase_price), value=70000.0, step=5000.0)
    monthly_rent = c3.number_input("Monthly Rental Income ($)", min_value=0.0, value=2600.0, step=100.0)
    interest_rate = c4.number_input("Mortgage Rate (%)", min_value=0.0, max_value=20.0, value=6.5, step=0.25)

    e1, e2, e3, e4 = st.columns(4)
    maint = e1.number_input("Monthly Maintenance ($)", min_value=0.0, value=200.0, step=25.0)
    tax = e2.number_input("Monthly Property Tax ($)", min_value=0.0, value=300.0, step=25.0)
    ins = e3.number_input("Monthly Insurance ($)", min_value=0.0, value=120.0, step=20.0)
    term_years = int(e4.number_input("Loan Term (years)", min_value=5, max_value=40, value=30, step=5))

    res = analyze_investment(purchase_price, down_payment, monthly_rent, maint, tax, ins, interest_rate, term_years)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Annual NOI", f"${res['annual_noi']:,.0f}")
    k2.metric("Gross Yield", f"{res['gross_rental_yield_pct']:.2f}%")
    k3.metric("Net Yield / Cap Rate", f"{res['net_rental_yield_pct']:.2f}%")
    k4.metric("Annual Cash Flow", f"${res['annual_cash_flow']:+,.0f}")
    k5.metric("Cash-on-Cash ROI", f"{res['cash_on_cash_return_pct']:+.2f}%")
    st.caption(
        f"Monthly Mortgage (P&I): **${res['monthly_mortgage']:,.0f}** | "
        f"Monthly Operating Expenses: **${res['monthly_opex']:,.0f}** | "
        f"Break-Even Monthly Rent: **${res['break_even_monthly_rent']:,.0f}**"
    )

    st.divider()
    st.subheader("Side-by-Side Property Comparison")
    default_props = pd.DataFrame([
        {"name": "Property A (Bay Condo)", "price": 450000, "bedrooms": 2, "area_sqft": 1100, "monthly_rent": 3100, "monthly_opex": 650},
        {"name": "Property B (Sacramento SFH)", "price": 340000, "bedrooms": 3, "area_sqft": 1550, "monthly_rent": 2450, "monthly_opex": 520},
        {"name": "Property C (Fresno Duplex)", "price": 290000, "bedrooms": 3, "area_sqft": 1400, "monthly_rent": 2300, "monthly_opex": 480},
    ])
    edited_df = st.data_editor(default_props, num_rows="dynamic", width="stretch")
    if not edited_df.empty:
        try:
            comp_df, winners = compare_properties(edited_df.to_dict(orient="records"))
            st.dataframe(comp_df, width="stretch", hide_index=True)
            w1, w2, w3 = st.columns(3)
            w1.success(f"Lowest $/sq ft: **{winners['lowest_price_per_sqft']}**")
            w2.success(f"Highest Net Yield: **{winners['highest_net_yield']}**")
            w3.info(f"Most Affordable: **{winners['most_affordable']}**")
        except ValueError as exc:
            st.error(str(exc))


def render_kpis_tab(scored_df: pd.DataFrame, cutoffs: Tuple[float, float], metrics: Dict[str, Any]) -> None:
    """Render Tab 4: portfolio KPIs, tercile value tiers, test metrics, and CV comparison."""
    st.subheader("Business KPIs & Model Performance")
    preds = scored_df["predicted_value"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Avg Predicted Value", f"${preds.mean():,.0f}")
    k2.metric("Median Predicted Value", f"${preds.median():,.0f}")
    k3.metric("Test RMSE", f"${metrics['test_metrics']['rmse']:,.0f}")
    k4.metric("Test R²", f"{metrics['test_metrics']['r2']:.4f}")

    st.markdown(f"**Block Group Value Tiers** (Tercile cutoffs: Low < ${cutoffs[0]:,.0f}, High > ${cutoffs[1]:,.0f})")
    tier_counts = scored_df["value_tier"].value_counts().reindex(["Low", "Mid", "High"]).fillna(0)
    tier_pct = (tier_counts / len(scored_df) * 100).round(1)
    tier_df = pd.DataFrame({"Block Groups": tier_counts.astype(int), "Share (%)": tier_pct})

    c1, c2 = st.columns([1, 2])
    c1.dataframe(tier_df, width="stretch")
    c2.bar_chart(tier_df["Share (%)"])

    st.markdown("### 5-Fold Cross-Validation Model Comparison")
    cv_df = pd.DataFrame(metrics["cv_results"])
    cv_display = pd.DataFrame({
        "Model": cv_df["model"],
        "MAE ($)": cv_df.apply(lambda r: f"${r['mae_mean']:,.0f} ± ${r['mae_std']:,.0f}", axis=1),
        "RMSE ($)": cv_df.apply(lambda r: f"${r['rmse_mean']:,.0f} ± ${r['rmse_std']:,.0f}", axis=1),
        "R²": cv_df.apply(lambda r: f"{r['r2_mean']:.4f} ± {r['r2_std']:.4f}", axis=1),
    })
    st.dataframe(cv_display, width="stretch", hide_index=True)


def render_model_data_tab(metrics: Dict[str, Any]) -> None:
    """Render Tab 5: saved diagnostic plots, data caveats, and decision-support limitations."""
    st.subheader("Model Diagnostics & Data Caveats")
    c1, c2 = st.columns(2)
    for col, fname, caption in [
        (c1, "feature_importance.png", "Random Forest Feature Importances"),
        (c2, "predicted_vs_actual.png", "Predicted vs. Actual (Test Set)"),
    ]:
        fpath = FIGURES_DIR / fname
        if fpath.exists():
            col.image(str(fpath), caption=caption, width="stretch")

    c3, c4 = st.columns(2)
    for col, fname, caption in [
        (c3, "residual_plot.png", "Residual Plot (Test Set)"),
        (c4, "correlation_heatmap.png", "Feature Correlation Heatmap"),
    ]:
        fpath = FIGURES_DIR / fname
        if fpath.exists():
            col.image(str(fpath), caption=caption, width="stretch")

    st.markdown("### Key Data Caveats & Limitations")
    st.info(
        f"- **Target Cap (${TARGET_CAP_VALUE:,.0f}):** 965 block groups (~4.7%) are capped at $500,001, "
        "so predictions near or above $480,000 may underestimate true market value.\n"
        "- **Historical 1990 Census Data (ML Model) vs. Contemporary Zillow Data (Market Trends):** "
        "The ML valuation model predicts 1990 census block-group medians, while the Market Trends tab uses 2018–2026 Zillow metro indices.\n"
        "- **Associational, Not Causal:** SHAP and feature importances show predictive contribution, not causal impact."
    )
    st.caption(f"Active model: **{metrics['best_model']}** | Trained: {metrics['training_date'][:10]} | Test MAE: ${metrics['test_metrics']['mae']:,.0f}")


def main() -> None:
    """Entry point for the Streamlit dashboard."""
    st.title("California Housing Decision Support & Investment Platform")
    st.caption("Fair-value estimation, SHAP explainability, Zillow market trends, and investment ROI analytics.")

    try:
        model = load_model()
        prop_model = load_property_model()
        prop_metrics = load_property_metrics()
        df = load_data()
        metrics = load_metrics()
        zillow_df = load_zillow_data()
        scored_df, cutoffs = get_scored_data(model, df)
        feature_ranges = get_training_ranges(df)
    except Exception as exc:
        st.error(f"Startup error: {exc}")
        return

    input_row, asking_price = render_sidebar_inputs()
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Predict & Explain", "Market Trends", "Investment & Compare", "Business KPIs", "Model & Data"]
    )

    with tab1:
        render_predict_tab(model, prop_model, prop_metrics, metrics, feature_ranges, input_row, asking_price)
    with tab2:
        render_market_trends_tab(df, zillow_df)
    with tab3:
        render_investment_tab()
    with tab4:
        render_kpis_tab(scored_df, cutoffs, metrics)
    with tab5:
        render_model_data_tab(metrics)


if __name__ == "__main__":
    main()
