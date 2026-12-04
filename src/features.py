"""
Feature engineering and preprocessing pipeline module.

Constructs reusable scikit-learn transformers and pipelines to ensure
zero data leakage (fit on training folds only) and identical transformations
at training and serving time.
"""
from typing import List, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.data import load_city_reference

# Derived feature names created by the FeatureEngineer transformer
ENGINEERED_NUMERIC_FEATURES: List[str] = [
    "rooms_per_household",
    "bedrooms_per_room",
    "population_per_household",
    "dist_to_nearest_major_city",
]

# Complete set of numeric features after feature engineering
ALL_NUMERIC_FEATURES: List[str] = NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES


def calculate_haversine_distance(
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    reference_coords: np.ndarray,
) -> np.ndarray:
    """
    Calculate minimum great-circle distance (km) from each coordinate to reference cities.
    Vectorized using Haversine formula to support both batch arrays and 1-row inputs.
    """
    earth_radius_km = 6371.0

    # Convert coordinates to radians with broadcasting: (N, 1) vs (1, M)
    lat_rad = np.radians(latitudes)[:, np.newaxis]
    lon_rad = np.radians(longitudes)[:, np.newaxis]
    ref_lat = np.radians(reference_coords[:, 0])[np.newaxis, :]
    ref_lon = np.radians(reference_coords[:, 1])[np.newaxis, :]

    dlat = ref_lat - lat_rad
    dlon = ref_lon - lon_rad

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat_rad) * np.cos(ref_lat) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    distances = earth_radius_km * c

    return np.min(distances, axis=1)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom scikit-learn transformer that derives domain-specific features:
    1. rooms_per_household: average home size in block group
    2. bedrooms_per_room: proportion of rooms that are bedrooms (layout/density)
    3. population_per_household: family / occupancy crowding
    4. dist_to_nearest_major_city: distance (km) to nearest urban economic center
    """

    def __init__(self, city_reference_df: Optional[pd.DataFrame] = None) -> None:
        self.city_reference_df = city_reference_df

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "FeatureEngineer":
        ref_df = self.city_reference_df if self.city_reference_df is not None else load_city_reference()
        self.city_coords_ = ref_df[["latitude", "longitude"]].to_numpy(dtype=np.float64)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()

        # Safe divisions handling edge cases (zero denominators become NaN, resolved by imputer)
        households = X_out["households"].replace(0, np.nan)
        total_rooms = X_out["total_rooms"].replace(0, np.nan)

        X_out["rooms_per_household"] = X_out["total_rooms"] / households
        X_out["bedrooms_per_room"] = X_out["total_bedrooms"] / total_rooms
        X_out["population_per_household"] = X_out["population"] / households

        # Vectorized Haversine distance to nearest major California city
        lats = X_out["latitude"].to_numpy(dtype=np.float64)
        lons = X_out["longitude"].to_numpy(dtype=np.float64)
        X_out["dist_to_nearest_major_city"] = calculate_haversine_distance(lats, lons, self.city_coords_)

        return X_out

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> np.ndarray:
        features = list(input_features) if input_features is not None else NUMERIC_FEATURES + CATEGORICAL_FEATURES
        return np.array(features + ENGINEERED_NUMERIC_FEATURES)


class PropertyFeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive per-property layout ratios inside the Phase 2 pipeline (zero serving skew)."""

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "PropertyFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        beds = X_out["bed"].replace(0, np.nan)
        X_out["sqft_per_bed"] = X_out["sqft"] / beds
        X_out["bath_per_bed"] = X_out["bath"] / beds
        X_out["total_rooms_est"] = X_out["bed"] + X_out["bath"]
        return X_out


def build_preprocessor(city_ref_df: Optional[pd.DataFrame] = None) -> Pipeline:
    """
    Construct the complete preprocessing pipeline.
    Combines feature engineering, median imputation, scaling, and one-hot encoding.
    Ensures zero data leakage when fit inside cross-validation or on training split.
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    column_preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, ALL_NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("feature_engineer", FeatureEngineer(city_reference_df=city_ref_df)),
            ("preprocessor", column_preprocessor),
        ]
    )
