# SPEC.md — Requirements (derived from Cognetix Handbook, Level 6 Project 1)

## 1. Objective (handbook)
Design and develop an end-to-end ML system that supports data-driven business decisions by integrating
data pipelines, predictive models, business rules, and actionable dashboards.

Handbook flow: Load & integrate multi-source data → automated preprocessing pipeline → EDA →
feature engineering & selection → train & validate models → evaluate & select → prediction service
deployment → business rule integration → dashboard & report generation → decision support insights.

## 2. Data
**Primary:** `data/housing.csv` — Kaggle `camnugent/california-housing-prices` (1990 census block groups).
Expected columns (agent must verify on load, not assume):
`longitude, latitude, housing_median_age, total_rooms, total_bedrooms, population, households,
median_income, median_house_value, ocean_proximity`.
Known characteristics to confirm in EDA: ~20,640 rows; `total_bedrooms` has a few hundred nulls;
`ocean_proximity` is categorical (<1H OCEAN, INLAND, NEAR OCEAN, NEAR BAY, ISLAND);
`median_house_value` (target) capped at 500,001; `median_income` is in tens of thousands of USD.

**Second source (handbook asks for "multiple sources"):** `data/city_reference.csv` with columns
`city, latitude, longitude` for ~6-8 major CA cities (LA, SF, San Diego, San Jose, Sacramento, Fresno…).
Used to engineer `dist_to_nearest_major_city`. It is static reference data, so it creates no target leakage.

**Schema validation (`src/data.py`):** required columns present, numeric dtypes correct, lat/long in CA
bounds, target > 0, report null counts and duplicates; raise a clear error (don't silently continue).

## 3. Preprocessing pipeline (`src/features.py`)
- Numeric: `SimpleImputer(strategy="median")` → `StandardScaler`.
- Categorical (`ocean_proximity`): `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore")`.
- Wrap in `ColumnTransformer`; combine with the model in one `Pipeline`.
- Derived features (custom transformer or a function applied before the pipeline, same code at train and
  serve time): `rooms_per_household`, `bedrooms_per_room` (or `bedrooms_per_household`),
  `population_per_household`, `dist_to_nearest_major_city`.
- Feature selection evidence: correlation with target + model feature importances; document what was
  kept/dropped and why.

## 4. Models and evaluation (`src/train.py`)
Train and compare: **Linear Regression, Random Forest Regressor, Gradient Boosting Regressor**
(Ridge or HistGradientBoosting optional extras).
- 80/20 train/test split, `random_state=42`.
- 5-fold CV on train: report MAE, RMSE, R² (mean ± std) per model in a comparison table.
- Optional: `RandomizedSearchCV` on the best model (handbook ML track mentions hyperparameter tuning).
- Select best by CV RMSE; fit on full train; report final **test** MAE, RMSE, R².
- Save: `joblib.dump(pipeline, "model/model.pkl")` plus `model/metrics.json` (metrics, feature names,
  training date, library versions).
- Figures to `reports/figures/`: feature importance, predicted vs actual, residual plot, correlation heatmap.

## 5. Business rule layer (`src/rules.py`)
The dataset has no asking price, so the app takes an **asking price** from the user and compares it to
the model's fair-value estimate. Define in `config.py` (editable thresholds):

| ratio = asking / predicted | Category |
|---|---|
| ≤ 0.90 | "Good deal" |
| 0.90 – 1.10 | "Fair price" |
| 1.10 – 1.25 | "Slightly overpriced" |
| > 1.25 | "Overpriced" |

Also produce: price difference in $, a plain-language recommendation sentence, and a **caution flag**
when the predicted value is ≥ 480,000 (near the dataset cap, estimate less reliable) or inputs fall
outside the training range. Segment-level rule (for KPI tab): classify block groups into
Low / Mid / High value tiers using predicted-value terciles.

## 6. Streamlit app (`app.py`)
Tabs:
1. **Predict** — sidebar/form inputs (income, house age, rooms, bedrooms, population, households,
   lat/long, ocean proximity, asking price). Shows predicted fair price, category badge, recommendation,
   and the top drivers (global feature importances; per-prediction explanation optional).
2. **Market trends** — price by ocean_proximity, price vs median income, map of lat/long coloured by value
   (`st.map` or scatter), filters.
3. **Business KPIs** — avg/median predicted value, share of block groups per value tier, model metrics
   (MAE/RMSE/R²), model comparison table.
4. **Model & data** — feature importance chart, predicted-vs-actual, data caveats (cap, 1990 data).
Use `@st.cache_resource` for the model and `@st.cache_data` for the dataframe. Validate inputs; show friendly
errors, never a stack trace.

## 7. Decision-support insights (handbook step 10)
README/app section turning results into recommendations for leadership/operations, e.g. which regions and
price tiers drive value, which features matter most, how to use the tool, and **limitations**
(1990 data, capped target, block-group averages not individual houses, no causal claims).

## 8. Deliverables checklist (handbook "What Interns Must Build")
- [ ] Jupyter notebook(s) for analysis (`notebooks/analysis.ipynb`)
- [ ] Preprocessing & training scripts (`src/`)
- [ ] Deployed dashboard / API (`app.py`; deploy on Streamlit Community Cloud)
- [ ] Business predictions + evaluation metrics (`model/metrics.json`, README table)
- [ ] Feature importance plot, prediction dashboard, KPI charts
- [ ] Saved model `model/model.pkl`
- [ ] README with problem, data, method, results, screenshots, limitations, run instructions, live link

## 9. Internship submission requirements (handbook general rules)
GitHub repo with regular commits; GitHub link + short report submitted for the task; LinkedIn progress post;
daily progress updates. (Human tasks — agents should only draft the report/post text if asked.)

## 10. Acceptance criteria
- Fresh clone + `pip install -r requirements.txt` + `python -m src.train` produces model.pkl and metrics.
- App runs and returns a prediction for default inputs in < 2 s after load.
- No leakage: grep shows no `fit`/`fit_transform` outside the pipeline/training function on train data.
- Rule functions have simple tests (or asserted examples) covering each category boundary.
- Test R² is reported honestly; README states which model won and why.
