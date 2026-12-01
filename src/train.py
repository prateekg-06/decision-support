"""
Model training and 5-fold cross-validation comparison module.

Splits data first to prevent leakage, wraps preprocessing and each candidate
model inside a single scikit-learn Pipeline, and compares models using 5-fold CV
on the training set only.
"""
from typing import Any, Dict, Tuple
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src.config import CV_FOLDS, RANDOM_STATE, TARGET_COL, TEST_SIZE
from src.data import load_city_reference, load_housing, validate_schema
from src.features import build_preprocessor


def load_and_split_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load, validate, and split housing data BEFORE any preprocessing to avoid leakage."""
    df = load_housing()
    validate_schema(df, require_target=True)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    # Split 80/20 with a fixed seed so the test set stays untouched during model selection
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


def get_candidate_models() -> Dict[str, BaseEstimator]:
    """Return the 3 candidate regression models with fixed random seeds."""
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def evaluate_model_cv(
    name: str,
    model: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    city_ref_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Run 5-fold CV on a full preprocessing + model pipeline and return MAE/RMSE/R2 stats."""
    # Each fold fits its own preprocessor so validation folds never leak into scaling/imputation
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(city_ref_df=city_ref_df)),
            ("model", model),
        ]
    )

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)

    # Negate MAE/RMSE because scikit-learn returns negative losses by convention
    mae_scores = -scores["test_mae"]
    rmse_scores = -scores["test_rmse"]
    r2_scores = scores["test_r2"]

    return {
        "model": name,
        "mae_mean": float(mae_scores.mean()),
        "mae_std": float(mae_scores.std()),
        "rmse_mean": float(rmse_scores.mean()),
        "rmse_std": float(rmse_scores.std()),
        "r2_mean": float(r2_scores.mean()),
        "r2_std": float(r2_scores.std()),
    }


def compare_models(
    X_train: pd.DataFrame, y_train: pd.Series
) -> Tuple[pd.DataFrame, str]:
    """Cross-validate all candidate models, print comparison table, and pick best by CV RMSE."""
    city_ref_df = load_city_reference()
    models = get_candidate_models()
    results = []

    for name, model in models.items():
        print(f"Running {CV_FOLDS}-fold CV for {name}...")
        metrics = evaluate_model_cv(name, model, X_train, y_train, city_ref_df)
        results.append(metrics)

    results_df = pd.DataFrame(results).sort_values("rmse_mean", ascending=True).reset_index(drop=True)
    best_model_name = str(results_df.loc[0, "model"])
    return results_df, best_model_name


def print_comparison_table(results_df: pd.DataFrame) -> None:
    """Print a clean, readable 5-fold CV comparison table (mean +/- std)."""
    print("\n=== 5-Fold Cross-Validation Comparison (Training Set) ===")
    header = f"{'Model':<22} | {'MAE ($)':<20} | {'RMSE ($)':<20} | {'R2':<16}"
    print(header)
    print("-" * len(header))
    for _, row in results_df.iterrows():
        mae_str = f"{row['mae_mean']:,.0f} +/- {row['mae_std']:,.0f}"
        rmse_str = f"{row['rmse_mean']:,.0f} +/- {row['rmse_std']:,.0f}"
        r2_str = f"{row['r2_mean']:.4f} +/- {row['r2_std']:.4f}"
        print(f"{row['model']:<22} | {mae_str:<20} | {rmse_str:<20} | {r2_str:<16}")


def main() -> None:
    """Execute training CV pipeline and report the winning model."""
    X_train, _, y_train, _ = load_and_split_data()
    print(f"Loaded and split data: X_train={X_train.shape} (test set held out).")

    results_df, best_model_name = compare_models(X_train, y_train)
    print_comparison_table(results_df)
    print(f"\nBest model selected by lowest CV RMSE: {best_model_name}")


if __name__ == "__main__":
    main()
