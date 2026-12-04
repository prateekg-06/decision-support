"""
Individual Property Valuation training pipeline (Phase 2).

Uses contemporary Southern California property listings (data/ca_properties.csv)
with property-level features: city, bedrooms, bathrooms, and square footage.
Kept strictly separate from the 1990 census block-group model (model/model.pkl).
"""
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

from src.config import CV_FOLDS, DATA_DIR, MODEL_DIR, RANDOM_STATE, TEST_SIZE
from src.features import PropertyFeatureEngineer

PROPERTY_DATA_PATH: Path = DATA_DIR / "ca_properties.csv"
PROPERTY_MODEL_PATH: Path = MODEL_DIR / "property_model.pkl"
PROPERTY_METRICS_PATH: Path = MODEL_DIR / "property_metrics.json"

PROPERTY_RAW_NUMERIC: List[str] = ["bed", "bath", "sqft"]
PROPERTY_ENGINEERED_NUMERIC: List[str] = ["sqft_per_bed", "bath_per_bed", "total_rooms_est"]
PROPERTY_ALL_NUMERIC: List[str] = PROPERTY_RAW_NUMERIC + PROPERTY_ENGINEERED_NUMERIC
PROPERTY_CATEGORICAL: List[str] = ["citi"]


def load_property_data(filepath: Optional[Path] = None) -> pd.DataFrame:
    """Load and validate individual property listings dataset."""
    path = filepath or PROPERTY_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"Property dataset not found at {path}")
    df = pd.read_csv(path)
    required = {"citi", "bed", "bath", "sqft", "price"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required property columns: {sorted(list(missing))}")
    if (df["price"] <= 0).any() or (df["sqft"] <= 0).any():
        raise ValueError("Property price and sqft must be strictly positive.")
    return df


def build_property_preprocessor() -> Pipeline:
    """Build leakage-free preprocessing pipeline for individual property features."""
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    # TargetEncoder encodes 415 cities using internal KFold on training folds only (no leakage)
    inner_cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("target_enc", TargetEncoder(target_type="continuous", smooth="auto", cv=inner_cv)),
        ]
    )
    col_trans = ColumnTransformer(
        transformers=[
            ("num", num_pipe, PROPERTY_ALL_NUMERIC),
            ("cat", cat_pipe, PROPERTY_CATEGORICAL),
        ],
        remainder="drop",
    )
    return Pipeline([("feature_engineer", PropertyFeatureEngineer()), ("preprocessor", col_trans)])


def get_property_candidates() -> Dict[str, BaseEstimator]:
    """Return candidate regression models for individual property valuation."""
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=16, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=200, random_state=RANDOM_STATE
        ),
    }


def train_property_model() -> None:
    """Split, 5-fold cross-validate, evaluate winner on test set, and save artifacts."""
    df = load_property_data()
    X = df[["citi", "bed", "bath", "sqft"]]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Loaded {len(df)} properties across {df['citi'].nunique()} CA cities.")
    print(f"Split: X_train={X_train.shape}, X_test={X_test.shape}")

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}
    cv_results = []

    for name, est in get_property_candidates().items():
        print(f"Running {CV_FOLDS}-fold CV for {name}...")
        pipe = Pipeline([("preprocessor", build_property_preprocessor()), ("model", est)])
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        cv_results.append(
            {
                "model": name,
                "mae_mean": float((-scores["test_mae"]).mean()),
                "mae_std": float((-scores["test_mae"]).std()),
                "rmse_mean": float((-scores["test_rmse"]).mean()),
                "rmse_std": float((-scores["test_rmse"]).std()),
                "r2_mean": float(scores["test_r2"].mean()),
                "r2_std": float(scores["test_r2"].std()),
            }
        )

    cv_df = pd.DataFrame(cv_results).sort_values("rmse_mean", ascending=True).reset_index(drop=True)
    best_name = str(cv_df.loc[0, "model"])
    print("\n=== Property Valuation 5-Fold CV Results ===")
    print(cv_df.to_string(index=False))
    print(f"\nWinner: {best_name}")

    final_pipe = Pipeline(
        [("preprocessor", build_property_preprocessor()), ("model", get_property_candidates()[best_name])]
    )
    final_pipe.fit(X_train, y_train)
    y_pred = final_pipe.predict(X_test)
    test_metrics = {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(root_mean_squared_error(y_test, y_pred)),
        "r2": float(r2_score(y_test, y_pred)),
    }
    print(f"\nTest MAE: ${test_metrics['mae']:,.2f} | RMSE: ${test_metrics['rmse']:,.2f} | R2: {test_metrics['r2']:.4f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, PROPERTY_MODEL_PATH, compress=3)

    top_cities = df["citi"].value_counts().index.tolist()
    payload = {
        "best_model": best_name,
        "cv_results": cv_results,
        "test_metrics": test_metrics,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "num_cities": len(top_cities),
        "cities": sorted(top_cities),
        "training_date": datetime.now(timezone.utc).isoformat(),
    }
    with open(PROPERTY_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved {PROPERTY_MODEL_PATH} and {PROPERTY_METRICS_PATH}")


if __name__ == "__main__":
    train_property_model()
