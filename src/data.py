"""
Data loading and schema validation module.

Ensures incoming data strictly matches expected schemas, types, geographic
boundaries, and value constraints before any downstream processing or model training.
"""
from pathlib import Path
from typing import Any, Dict, Optional
import pandas as pd

from src.config import (
    CALIFORNIA_LAT_MAX,
    CALIFORNIA_LAT_MIN,
    CALIFORNIA_LON_MAX,
    CALIFORNIA_LON_MIN,
    CATEGORICAL_FEATURES,
    CITY_REFERENCE_PATH,
    HOUSING_DATA_PATH,
    INFERENCE_REQUIRED_COLUMNS,
    NUMERIC_FEATURES,
    REQUIRED_COLUMNS,
    TARGET_COL,
    VALID_OCEAN_PROXIMITIES,
)


def load_housing(filepath: Optional[Path] = None) -> pd.DataFrame:
    """Load the primary California housing dataset from CSV."""
    path = filepath or HOUSING_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"Housing data not found at expected path: {path}")
    return pd.read_csv(path)


def load_city_reference(filepath: Optional[Path] = None) -> pd.DataFrame:
    """Load the reference dataset of major California cities."""
    path = filepath or CITY_REFERENCE_PATH
    if not path.exists():
        raise FileNotFoundError(f"City reference data not found at: {path}")
    df = pd.read_csv(path)
    required = {"city", "latitude", "longitude"}
    if not required.issubset(df.columns):
        raise ValueError(f"City reference must contain {required}, found {set(df.columns)}")
    return df


def _check_columns_and_types(df: pd.DataFrame, require_target: bool) -> None:
    """Verify presence of all expected columns and numeric data types."""
    expected = REQUIRED_COLUMNS if require_target else INFERENCE_REQUIRED_COLUMNS
    missing = set(expected) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(list(missing))}")

    for col in NUMERIC_FEATURES:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Column '{col}' must be numeric, got {df[col].dtype}")

    for col in CATEGORICAL_FEATURES:
        invalid_cats = set(df[col].dropna().unique()) - set(VALID_OCEAN_PROXIMITIES)
        if invalid_cats:
            raise ValueError(f"Invalid categories in '{col}': {sorted(list(invalid_cats))}")


def _check_value_boundaries(df: pd.DataFrame, require_target: bool) -> None:
    """Verify geographic bounds (California box) and target validity."""
    lat_min, lat_max = df["latitude"].min(), df["latitude"].max()
    if lat_min < CALIFORNIA_LAT_MIN or lat_max > CALIFORNIA_LAT_MAX:
        raise ValueError(
            f"Latitude out of California bounds [{CALIFORNIA_LAT_MIN}, {CALIFORNIA_LAT_MAX}]: "
            f"found min={lat_min}, max={lat_max}"
        )

    lon_min, lon_max = df["longitude"].min(), df["longitude"].max()
    if lon_min < CALIFORNIA_LON_MIN or lon_max > CALIFORNIA_LON_MAX:
        raise ValueError(
            f"Longitude out of California bounds [{CALIFORNIA_LON_MIN}, {CALIFORNIA_LON_MAX}]: "
            f"found min={lon_min}, max={lon_max}"
        )

    if require_target and TARGET_COL in df.columns:
        if (df[TARGET_COL] <= 0).any():
            raise ValueError(f"Target column '{TARGET_COL}' must have strictly positive values.")


def validate_schema(df: pd.DataFrame, require_target: bool = True) -> Dict[str, Any]:
    """Validate DataFrame schema, dtypes, and value ranges; return data health report."""
    _check_columns_and_types(df, require_target=require_target)
    _check_value_boundaries(df, require_target=require_target)

    # Health metrics: missing counts and duplicate rows
    null_counts = {col: int(cnt) for col, cnt in df.isnull().sum().items() if cnt > 0}
    duplicates = int(df.duplicated().sum())

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "null_counts": null_counts,
        "duplicates": duplicates,
        "valid": True,
    }
