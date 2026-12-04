# California Housing ML Decision Support System

End-to-end machine learning decision support system built on the California Housing dataset. It combines strict schema validation, leakage-free `scikit-learn` feature engineering pipelines, 5-fold cross-validation model selection, a pure business-rule engine, and an interactive 4-tab Streamlit dashboard.

> **Live Dashboard:** [decision-support-ngpjp3vdbu2aahkgh7umk8.streamlit.app](https://decision-support-ngpjp3vdbu2aahkgh7umk8.streamlit.app/)

---

## 1. Problem Statement

Real estate analysts and buyers need more than a raw price prediction—they need an actionable decision: **Is a listed asking price a good deal, fair, or overpriced, and how reliable is that estimate?**

This system:
1. Validates raw property/block-group inputs and enriches them with geographic distance to major California economic hubs.
2. Predicts fair market value using a persisted `scikit-learn` pipeline (`model/model.pkl`).
3. Applies transparent business rules (`src/rules.py`) to classify the listing (`Good deal`, `Fair price`, `Slightly overpriced`, `Overpriced`), generate a plain-language recommendation, and surface caution flags near the dataset's census cap.

---

## 2. Dataset & Multi-Source Integration

- **Primary Source (`data/housing.csv`):** 1990 California census block groups (`20,640` rows, `10` columns; `207` missing values in `total_bedrooms`).
  - Target: `median_house_value` (artificially capped at **$500,001** for `965` block groups / `4.68%` of data).
  - Features: `longitude`, `latitude`, `housing_median_age`, `total_rooms`, `total_bedrooms`, `population`, `households`, `median_income` (in `$10,000s`), and `ocean_proximity` (5 categories).
- **Secondary Reference Source (`data/city_reference.csv`):** Static coordinates for 8 major California cities (Los Angeles, San Diego, San Jose, San Francisco, Fresno, Sacramento, Long Beach, Oakland), used to engineer `dist_to_nearest_major_city` via vectorized Haversine distance without target leakage.

---

## 3. System & Pipeline Architecture

```
Raw Input (CSV or 1-row dict)
   │
   ▼
[src/data.py] Schema & Bounds Validation (CA lat/lon, dtypes, positive target)
   │
   ▼
[80/20 Train/Test Split (random_state=42)]  ──▶ Test Set held out until final eval
   │
   ▼
[scikit-learn Pipeline (fit on train folds only)]
   ├── FeatureEngineer: rooms_per_household, bedrooms_per_room,
   │                    population_per_household, dist_to_nearest_major_city
   └── ColumnTransformer:
         ├── Numeric (12): SimpleImputer(median) → StandardScaler
         └── Categorical (1): SimpleImputer(most_frequent) → OneHotEncoder
   │
   ▼
[Model Selection via 5-Fold CV] → RandomForestRegressor (n_estimators=100)
   │
   ▼
[model/model.pkl] ──▶ [src/rules.py] ──▶ [app.py (4-Tab Streamlit Dashboard)]
```

---

## 4. Model Comparison & Final Results

All three candidate models were evaluated inside full preprocessing pipelines using **5-fold cross-validation** on the `16,512`-row training split (`random_state=42`).

### 5-Fold Cross-Validation (Training Set)

| Model | MAE ($) | RMSE ($) | $R^2$ |
|---|---|---|---|
| **Random Forest** | **32,302 ± 521** | **49,576 ± 986** | **0.8161 ± 0.0045** |
| Gradient Boosting | 36,305 ± 652 | 52,458 ± 1,095 | 0.7941 ± 0.0060 |
| Linear Regression | 48,896 ± 958 | 67,704 ± 1,309 | 0.6568 ± 0.0142 |

**Why Random Forest Won:** Random Forest achieved the lowest CV RMSE (`$49,576` vs. `$52,458` for Gradient Boosting and `$67,704` for Linear Regression) and highest $R^2$ (`0.8161`). Real estate pricing depends heavily on non-linear spatial interactions (coastal pockets, Bay Area / LA clusters) that linear models cannot capture.

### Final Held-Out Test Set Evaluation (`4,128` rows)

| Metric | Random Forest (Test Set) |
|---|---|
| **MAE** | **\$31,144.79** |
| **RMSE** | **\$48,808.18** |
| **$R^2$** | **0.8182** |

---

## 5. Business Rule Layer (`src/rules.py`)

Given a user's `asking_price` and the model's `predicted_price`, the rule engine computes `ratio = asking_price / predicted_price`:

| Ratio | Category | Actionable Guidance |
|---|---|---|
| $\le 0.90$ | **Good deal** | Strong buy candidate; well below estimated fair value |
| $0.90 - 1.10$ | **Fair price** | Reasonable listing; aligns closely with fair value |
| $1.10 - 1.25$ | **Slightly overpriced** | Consider negotiating |
| $> 1.25$ | **Overpriced** | Proceed with caution or pass |

- **Caution Flags:** Automatically warns users when `predicted_price >= $480,000` (approaching the `$500,001` census cap) or when inputs fall outside California bounds / training ranges.
- **Value Tiers:** Segments all `20,640` block groups into `Low`, `Mid`, and `High` terciles for portfolio KPI tracking (Portfolio Avg Predicted Value: **\$207,239**, Median: **\$184,375**).

---

## 6. Key Visuals & Diagnostics

| Spatial Price Distribution | Feature Importances |
|---|---|
| ![California Housing Geo](reports/figures/california_housing_geo.png) | ![Feature Importance](reports/figures/feature_importance.png) |

| Predicted vs. Actual (Test Set) | Residual Plot (Test Set) |
|---|---|
| ![Predicted vs Actual](reports/figures/predicted_vs_actual.png) | ![Residual Plot](reports/figures/residual_plot.png) |

---

## 7. Decision-Support Insights & Limitations

### Key Recommendations for Stakeholders
- **Income & Coastal Proximity Dominate Value:** `median_income` (`0.4789` importance) and `ocean_proximity_INLAND` (`0.1374`) are the top two drivers, followed by `population_per_household` (`0.1188`) and geographic coordinates/city distance.
- **Use for Screening & Negotiation:** Use the **Predict** tab to flag listings priced $>10\%$ above fair value for negotiation, and prioritize **Good deal** candidates ($\le 0.90\times$ fair value) in coastal/high-income corridors.

### Limitations
- **1990 Census Data:** Dollar amounts reflect 1990 California block-group medians, not modern individual home appraisals.
- **Target Cap (\$500,001):** Because `4.68%` of training targets are capped at `$500,001`, luxury properties near or above `$480,000` are systematically underpredicted.
- **Block-Group Granularity:** Inputs represent neighborhood block-group aggregates rather than parcel-level attributes (e.g., lot size, renovation quality).
- **Associational, Not Causal:** Feature importances measure predictive contribution, not causal effects.

---

## 8. Repository Layout

```
decision-support/
├── data/
│   ├── housing.csv               # Primary California housing dataset (20,640 rows)
│   └── city_reference.csv        # Reference coordinates for 8 major CA cities
├── notebooks/
│   └── analysis.ipynb            # Executed EDA notebook + takeaways
├── src/
│   ├── config.py                 # Paths, random seed, bounds, business thresholds
│   ├── data.py                   # Data loaders & strict schema validation
│   ├── features.py               # FeatureEngineer (Haversine + ratios) & ColumnTransformer
│   ├── train.py                  # 5-fold CV, test evaluation, plots, artifact saving
│   └── rules.py                  # Pure business-rule functions
├── model/
│   ├── model.pkl                 # Persisted full scikit-learn pipeline (Joblib)
│   └── metrics.json              # CV & test metrics, feature importances, versions
├── reports/figures/              # Saved EDA & model diagnostic PNGs
├── scripts/                      # Verification & utility scripts
├── app.py                        # 4-tab Streamlit dashboard
├── requirements.txt              # Pinned Python dependencies
└── AGENTS.md  SPEC.md  TASKS.md
```

---

## 9. How to Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/prateekg-06/decision-support.git
cd decision-support

# 2. Create and activate virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train, evaluate, and generate model.pkl + metrics.json + figures
python -m src.train

# 5. Launch the Streamlit dashboard
streamlit run app.py

# 6. (Optional) Launch the FastAPI REST API
uvicorn src.api:app --reload
```

---

## 10. Platform Upgrades (Phases 1–3)

- **Individual Property Valuation (`src/property_train.py`, `model/property_model.pkl`):** Dedicated Random Forest + `TargetEncoder` pipeline trained on `15,474` contemporary SoCal listings across `415` cities (`bed`, `bath`, `sqft`, `citi`; Test $R^2$: **0.6543**, MAE: **\$149,045.16**).
- **Explainable AI (`src/explain.py`):** Per-prediction `TreeExplainer` SHAP contributions rendered interactively with Plotly.
- **Contemporary Market Trends (`src/market_data.py`, `data/ca_market_trends.csv`):** Zillow Research ZHVI & ZORI (`2018–2026`, `34` CA metros) with 1Y/5Y appreciation and market direction.
- **Investment & Comparison (`src/investment.py`):** Annual NOI, Gross/Net Yield, Cap Rate, Mortgage P&I, Cash-on-Cash ROI, Break-Even Rent, and side-by-side property comparison.
- **REST API & CI/CD (`src/api.py`, `.github/workflows/`):** FastAPI endpoints (`/health`, `/predict/property`, `/predict/census`, `/investment/analyze`), automated CI test & leakage suite (`ci.yml`), and weekly Zillow data refresh (`refresh_market_data.yml`).

---

## 10. Deploying to Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with your GitHub account.
2. Click **New app**, select repository `prateekg-06/decision-support`, branch `main`, and main file path `app.py`.
3. Click **Deploy!** Once live, paste your `https://*.streamlit.app` URL at the top of this README.
