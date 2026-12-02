"""
Model training, 5-fold cross-validation, final test evaluation, and artifact saving.

Splits data first to prevent leakage, wraps preprocessing and each candidate
model inside a single scikit-learn Pipeline, compares models via 5-fold CV on
training data only, evaluates the winner once on the test set, and saves
model/model.pkl, model/metrics.json, and diagnostic plots.
"""
from datetime import datetime, timezone
import json
import platform
from typing import Any, Dict, List, Tuple
import joblib
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend so script runs headlessly
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    CV_FOLDS,
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_PATH,
    RANDOM_STATE,
    TARGET_CAP_VALUE,
    TARGET_COL,
    TEST_SIZE,
)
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
    X_train: pd.DataFrame, y_train: pd.Series, city_ref_df: pd.DataFrame
) -> Tuple[pd.DataFrame, str]:
    """Cross-validate all candidate models, return comparison table, and pick best by CV RMSE."""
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


def evaluate_on_test(
    pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Evaluate the fitted winning pipeline once on the held-out test set."""
    y_pred = pipeline.predict(X_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(root_mean_squared_error(y_test, y_pred)),
        "r2": float(r2_score(y_test, y_pred)),
    }
    return y_pred, metrics


def get_feature_names(pipeline: Pipeline) -> List[str]:
    """Extract clean output feature names from the ColumnTransformer inside the pipeline."""
    col_transformer = pipeline.named_steps["preprocessor"].named_steps["preprocessor"]
    raw_names = col_transformer.get_feature_names_out()
    # Strip 'num__' / 'cat__' prefixes for cleaner plots and JSON metadata
    return [name.split("__", 1)[-1] for name in raw_names]


def save_diagnostic_plots(
    pipeline: Pipeline,
    y_test: pd.Series,
    y_pred: np.ndarray,
    feature_names: List[str],
) -> None:
    """Generate and save predicted-vs-actual, residual, and feature-importance plots."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Predicted vs Actual
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, y_pred, alpha=0.25, color="steelblue", edgecolor="none")
    lims = [0, max(float(y_test.max()), float(y_pred.max())) * 1.05]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction (y = x)")
    ax.axvline(TARGET_CAP_VALUE, color="gray", linestyle=":", label="Census cap ($500,001)")
    ax.set_xlabel("Actual Median House Value ($)")
    ax.set_ylabel("Predicted Median House Value ($)")
    ax.set_title("Predicted vs. Actual House Values (Test Set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "predicted_vs_actual.png", dpi=200)
    plt.close(fig)

    # 2. Residual Plot
    residuals = y_test.to_numpy() - y_pred
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_pred, residuals, alpha=0.25, color="teal", edgecolor="none")
    ax.axhline(0.0, color="crimson", linestyle="--", linewidth=1.5, label="Zero residual")
    ax.set_xlabel("Predicted Median House Value ($)")
    ax.set_ylabel("Residual (Actual - Predicted) ($)")
    ax.set_title("Residual Plot (Test Set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "residual_plot.png", dpi=200)
    plt.close(fig)

    # 3. Feature Importance (tree models expose feature_importances_; linear uses |coef_|)
    estimator = pipeline.named_steps["model"]
    importances = (
        estimator.feature_importances_
        if hasattr(estimator, "feature_importances_")
        else np.abs(estimator.coef_)
    )
    sorted_idx = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh([feature_names[i] for i in sorted_idx], importances[sorted_idx], color="royalblue")
    ax.set_xlabel("Relative Importance")
    ax.set_ylabel("Feature")
    ax.set_title("Model Feature Importances")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=200)
    plt.close(fig)


def save_artifacts(
    pipeline: Pipeline,
    cv_results_df: pd.DataFrame,
    best_model_name: str,
    test_metrics: Dict[str, float],
    feature_names: List[str],
    train_rows: int,
    test_rows: int,
) -> None:
    """Persist the full fitted pipeline with Joblib and write model/metrics.json."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    # compress=3 keeps Random Forest artifact well under GitHub's 100 MB limit
    joblib.dump(pipeline, MODEL_PATH, compress=3)

    estimator = pipeline.named_steps["model"]
    importances = (
        estimator.feature_importances_
        if hasattr(estimator, "feature_importances_")
        else np.abs(estimator.coef_)
    )
    importance_map = {
        name: round(float(val), 6)
        for name, val in sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
    }

    payload = {
        "best_model": best_model_name,
        "cv_results": cv_results_df.to_dict(orient="records"),
        "test_metrics": test_metrics,
        "feature_names": feature_names,
        "feature_importances": importance_map,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "random_state": RANDOM_STATE,
        "training_date": datetime.now(timezone.utc).isoformat(),
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    """Execute CV model selection, final test evaluation, plot generation, and saving."""
    X_train, X_test, y_train, y_test = load_and_split_data()
    city_ref_df = load_city_reference()
    print(f"Loaded and split data: X_train={X_train.shape}, X_test={X_test.shape}")

    results_df, best_model_name = compare_models(X_train, y_train, city_ref_df)
    print_comparison_table(results_df)
    print(f"\nBest model selected by lowest CV RMSE: {best_model_name}")

    # Fit winning pipeline on the full training set, then evaluate once on held-out test set
    best_estimator = get_candidate_models()[best_model_name]
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(city_ref_df=city_ref_df)),
            ("model", best_estimator),
        ]
    )
    final_pipeline.fit(X_train, y_train)

    y_pred, test_metrics = evaluate_on_test(final_pipeline, X_test, y_test)
    print("\n=== Final Test Set Evaluation ===")
    print(f"MAE:  ${test_metrics['mae']:,.2f}")
    print(f"RMSE: ${test_metrics['rmse']:,.2f}")
    print(f"R2:   {test_metrics['r2']:.4f}")

    feature_names = get_feature_names(final_pipeline)
    save_diagnostic_plots(final_pipeline, y_test, y_pred, feature_names)
    save_artifacts(
        final_pipeline,
        results_df,
        best_model_name,
        test_metrics,
        feature_names,
        train_rows=len(X_train),
        test_rows=len(X_test),
    )
    print(f"\nSaved pipeline to {MODEL_PATH}")
    print(f"Saved metrics to  {METRICS_PATH}")
    print(f"Saved figures to  {FIGURES_DIR}")


if __name__ == "__main__":
    main()
