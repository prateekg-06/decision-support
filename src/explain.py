"""
Explainable AI (SHAP) module for per-prediction feature attributions.

Computes exact TreeSHAP contributions for single-row predictions using the
fitted preprocessing + Random Forest pipeline.
"""
from typing import Any, Tuple
import numpy as np
import pandas as pd
import shap

from src.train import get_feature_names


def explain_prediction(
    pipeline: Any, input_df: pd.DataFrame
) -> Tuple[float, pd.DataFrame]:
    """Compute base value and per-feature SHAP dollar contributions for a 1-row DataFrame."""
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]

    X_transformed = preprocessor.transform(input_df)
    feature_names = get_feature_names(pipeline)

    explainer = shap.TreeExplainer(estimator)
    shap_vals = explainer.shap_values(X_transformed)

    # Handle both 2D (1, n_features) and 1D outputs across SHAP versions
    row_shap = np.asarray(shap_vals)[0].ravel()
    expected = explainer.expected_value
    base_value = float(np.asarray(expected).ravel()[0])

    contrib_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Contribution ($)": [round(float(v), 2) for v in row_shap],
        }
    )
    contrib_df["Abs Impact"] = contrib_df["Contribution ($)"].abs()
    contrib_df = (
        contrib_df.sort_values("Abs Impact", ascending=False)
        .drop(columns=["Abs Impact"])
        .reset_index(drop=True)
    )
    return base_value, contrib_df
