"""
Streamlit Decision Support Dashboard for California Housing Valuation.

Integrates the saved scikit-learn pipeline (model/model.pkl), evaluation metrics
(model/metrics.json), and pure business rules (src/rules.py) into 4 interactive tabs.
"""
import json
from typing import Any, Dict, List, Tuple
import joblib
import matplotlib.pyplot as plt
import pandas as pd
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


def render_predict_tab(
    model: Any,
    metrics: Dict[str, Any],
    feature_ranges: Dict[str, Tuple[float, float]],
    input_row: Dict[str, Any],
    asking_price: float,
) -> None:
    """Render Tab 1: live prediction, deal classification, caution flags, and top drivers."""
    st.subheader("Property Valuation & Deal Recommendation")
    errors = validate_user_inputs(input_row, asking_price)
    if errors:
        for err in errors:
            st.error(err)
        return

    predicted_price = float(model.predict(pd.DataFrame([input_row]))[0])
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

    st.markdown("### Top Global Price Drivers")
    imp_dict = metrics.get("feature_importances", {})
    top_df = pd.DataFrame(
        list(imp_dict.items())[:8], columns=["Feature", "Importance"]
    ).sort_values("Importance", ascending=True)
    st.bar_chart(top_df.set_index("Feature"))


def render_market_trends_tab(df: pd.DataFrame) -> None:
    """Render Tab 2: interactive filters, price by ocean proximity, income scatter, and map."""
    st.subheader("California Housing Market Trends (1990 Census)")
    col_f1, col_f2 = st.columns(2)
    selected_ocean = col_f1.multiselect(
        "Filter by Ocean Proximity",
        options=VALID_OCEAN_PROXIMITIES,
        default=VALID_OCEAN_PROXIMITIES,
    )
    inc_min, inc_max = float(df["median_income"].min()), float(df["median_income"].max())
    income_range = col_f2.slider("Median Income Range ($10,000s)", inc_min, inc_max, (inc_min, inc_max))

    filtered = df[
        df["ocean_proximity"].isin(selected_ocean)
        & df["median_income"].between(income_range[0], income_range[1])
    ]
    if filtered.empty:
        st.info("No block groups match the selected filters.")
        return

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Median House Value by Ocean Proximity**")
        ocean_avg = filtered.groupby("ocean_proximity")["median_house_value"].median().sort_values(ascending=False)
        st.bar_chart(ocean_avg)
    with c2:
        st.markdown("**House Value vs. Median Income (Sampled)**")
        sample = filtered.sample(min(2000, len(filtered)), random_state=42)
        st.scatter_chart(sample, x="median_income", y="median_house_value", color="ocean_proximity")

    st.markdown("**Geographic Distribution of Filtered Block Groups**")
    map_df = filtered[["latitude", "longitude"]].rename(columns={"longitude": "lon", "latitude": "lat"})
    st.map(map_df.sample(min(3000, len(map_df)), random_state=42))


def render_kpis_tab(scored_df: pd.DataFrame, cutoffs: Tuple[float, float], metrics: Dict[str, Any]) -> None:
    """Render Tab 3: portfolio KPIs, tercile value tiers, test metrics, and CV comparison."""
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
    """Render Tab 4: saved diagnostic plots, data caveats, and decision-support limitations."""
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
        "- **Historical 1990 Census Data:** Dollar amounts reflect 1990 California block-group averages, "
        "not individual modern property appraisals.\n"
        "- **Associational, Not Causal:** Feature importances show predictive association, not causal impact."
    )
    st.caption(
        f"Active model: **{metrics['best_model']}** | Trained: {metrics['training_date'][:10]} | "
        f"Test MAE: ${metrics['test_metrics']['mae']:,.0f}"
    )


def main() -> None:
    """Entry point for the Streamlit dashboard."""
    st.title("California Housing Decision Support System")
    st.caption("Fair-value estimation, deal classification, and market analytics powered by scikit-learn.")

    try:
        model = load_model()
        df = load_data()
        metrics = load_metrics()
        scored_df, cutoffs = get_scored_data(model, df)
        feature_ranges = get_training_ranges(df)
    except Exception as exc:
        st.error(f"Startup error: {exc}")
        return

    input_row, asking_price = render_sidebar_inputs()
    tab1, tab2, tab3, tab4 = st.tabs(["Predict", "Market trends", "Business KPIs", "Model & data"])

    with tab1:
        render_predict_tab(model, metrics, feature_ranges, input_row, asking_price)
    with tab2:
        render_market_trends_tab(df)
    with tab3:
        render_kpis_tab(scored_df, cutoffs, metrics)
    with tab4:
        render_model_data_tab(metrics)


if __name__ == "__main__":
    main()
