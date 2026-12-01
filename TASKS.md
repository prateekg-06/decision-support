# TASKS.md — Build order (maps to handbook Steps 1-8). Tick each box when verified.

Rule: finish a task, run its check, commit (`task-N: ...`), then move on.

## Task 0 — Setup
- [x] Create folder layout from AGENTS.md, `git init`, `.gitignore` (.venv, __pycache__, .ipynb_checkpoints)
- [x] `requirements.txt` pinned, venv works, `python -c "import sklearn, streamlit"` passes
- [x] Download dataset to `data/housing.csv`; create `data/city_reference.csv`
**Check:** `python -c "import pandas as pd; print(pd.read_csv('data/housing.csv').shape)"` → (20640, 10)

## Task 1 — Load & validate data (Handbook Step 1)
- [x] `src/config.py` (paths, seed, thresholds), `src/data.py` with `load_housing()` + `validate_schema()`
- [x] Merge second source into engineered features later (just load it here)
**Check:** validation passes on real file; fails with a clear message when a column is removed.

## Task 2 — EDA notebook (Handbook Step 3)
- [x] `notebooks/analysis.ipynb`: shape, dtypes, nulls, distributions, target cap, correlation heatmap,
      price by ocean_proximity, geo scatter of lat/long coloured by price
- [x] Written takeaways (markdown cells) listing key price drivers
- [x] Save heatmap + 2 other figures to `reports/figures/`
**Check:** notebook runs top-to-bottom after "Restart & Run All".

## Task 3 — Feature engineering + preprocessing pipeline (Handbook Steps 2 & 4)
- [x] `src/features.py`: derived features, `dist_to_nearest_major_city` (haversine), `build_preprocessor()`
- [x] Feature selection note (correlation + importance) in notebook
**Check:** pipeline fit on train only; transforms a raw 1-row DataFrame without error; no NaNs after transform.

## Task 4 — Train & cross-validate (Handbook Step 5)
- [x] `src/train.py`: split, 3 models in pipelines, 5-fold CV, comparison table (MAE/RMSE/R², mean±std)
- [ ] Optional: RandomizedSearchCV on best model
**Check:** table printed; best model chosen by CV RMSE; seeds fixed so rerun gives same numbers.

## Task 5 — Evaluate & save (Handbook Steps 6 & 7a)
- [ ] Final test MAE/RMSE/R², predicted-vs-actual + residual + feature-importance plots
- [ ] `joblib.dump` full pipeline → `model/model.pkl`; write `model/metrics.json`
**Check:** `joblib.load` in a fresh Python process predicts on a raw dict input.

## Task 6 — Business rules (Handbook functional req. 8 & 10)
- [ ] `src/rules.py`: `classify_deal(asking, predicted)`, `recommendation_text(...)`, `value_tier(...)`,
      `caution_flags(...)`; thresholds from `config.py`
- [ ] Small tests/asserted examples for each boundary (0.90, 1.10, 1.25) and the 480k caution flag
**Check:** tests pass.

## Task 7 — Streamlit dashboard (Handbook Steps 7b & 8)
- [ ] `app.py` with 4 tabs per SPEC.md §6, cached model/data, input validation
- [ ] Charts use saved model outputs; KPI tab shows real metrics from `metrics.json`
**Check:** `streamlit run app.py` loads; default inputs give a prediction + category; bad input shows friendly error.

## Task 8 — Docs, deploy, polish (Handbook deliverables & submission)
- [ ] README: problem, dataset, pipeline diagram, results table, screenshots, limitations, run instructions
- [ ] Deploy on Streamlit Community Cloud; add live link to README
- [ ] Final fresh-clone test of both commands
- [ ] (Human) submit GitHub link + report, post LinkedIn update

## Stretch (only after all above)
SHAP explanations per prediction, Ridge/HistGradientBoosting comparison, FastAPI `/predict` endpoint,
GitHub Actions running tests.
