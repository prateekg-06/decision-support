# AGENTS.md — ML Decision Support System

Instructions for any AI coding agent (GitHub Copilot, Claude Code, Codex, Antigravity, etc.).
Read this file first, then `SPEC.md` (what to build) and `TASKS.md` (the order to build it in).

## Project in one paragraph
End-to-end ML system on the California Housing dataset: load + validate data, build a reusable
scikit-learn preprocessing pipeline, compare regression models with cross-validation, save the best
model with Joblib, and serve it through a Streamlit dashboard that turns a predicted price into a
business recommendation ("good deal" / "fair" / "overpriced"). Source: Cognetix ML Internship
Handbook, Level 6, Project 1 (portfolio idea #16).

## Who you are helping
A beginner learning ML who must be able to **explain every line in an interview**.
- Work in small steps; finish and verify one task before starting the next.
- Add short comments explaining *why*, not just what.
- After each task, give a 2-3 sentence plain-English summary of what was done and what to learn from it.
- Do not add libraries, frameworks or architecture beyond SPEC.md without asking.

## Stack
Python 3.10+ (3.12 fine), numpy, pandas, matplotlib, seaborn, scikit-learn, joblib, streamlit.
Optional only if asked: Flask/FastAPI, pytest. Pin versions in `requirements.txt`.

## Repository layout (keep exactly; handbook-required items marked *)
```
ml-decision-support-system/
├── data/
│   ├── housing.csv*              # Kaggle: camnugent/california-housing-prices
│   └── city_reference.csv        # small second source (see SPEC.md §2)
├── notebooks/
│   └── analysis.ipynb*           # EDA + experiments
├── src/
│   ├── data.py                   # load + schema validation
│   ├── features.py               # feature engineering + pipeline builder
│   ├── train.py                  # train, cross-validate, evaluate, save model
│   ├── rules.py                  # business-rule layer (pure functions)
│   └── config.py                 # paths, constants, thresholds
├── model/
│   └── model.pkl*                # saved by train.py (Joblib)
├── reports/figures/              # saved plots (png)
├── app.py*                       # Streamlit dashboard (handbook allows app.py/dashboard.py)
├── requirements.txt
├── README.md*
├── AGENTS.md  SPEC.md  TASKS.md
```

## Commands
```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.train          # trains, prints metrics, writes model/model.pkl + reports/figures/*
streamlit run app.py         # launches dashboard
```
Both commands must work from a fresh clone with only `data/housing.csv` present.

## Hard rules (these prevent the common ML mistakes)
1. **No data leakage.** Split train/test FIRST (`random_state=42`). All imputers/scalers/encoders live
   inside a scikit-learn `Pipeline`/`ColumnTransformer` and are fit on training folds only.
   Never call `fit`/`fit_transform` on the full dataset or on test data.
2. **Same pipeline for training and serving.** The saved artifact is the full pipeline (preprocessing +
   model), so the app passes raw user inputs straight to `predict`.
3. **Cross-validation (5-fold) on the training set** for model comparison; the test set is touched once,
   for the final report of the chosen model.
4. **Report MAE, RMSE, R²** for every model (CV mean ± std, plus final test metrics). RMSE = sqrt(MSE).
5. **Know the data caveat:** `median_house_value` is capped at 500,001. Document it; do not hide it.
6. **Business rules live in `src/rules.py` only** as pure, unit-testable functions; the app imports them.
7. Reproducibility: fixed seeds, no absolute paths (use `pathlib` + `config.py`), no secrets in code.
8. Never commit `.venv/`. Commit `data/housing.csv` only if Kaggle's licence allows; otherwise
   document the download step in README.
9. Do not claim a metric in README/comments that you did not actually compute and print.

## Code style
Type hints on public functions, docstrings (one line is fine), functions < ~40 lines, no notebooks-only
logic (anything the app needs must exist in `src/`). Plots: label axes, titles, save to `reports/figures/`.

## Git workflow
One commit per completed task in `TASKS.md`, message format `task-N: short description`.

## Definition of done
All boxes in `TASKS.md` ticked, the two commands above run clean on a fresh clone, README filled in
with real numbers and screenshots, and every handbook deliverable in `SPEC.md §8` exists.
