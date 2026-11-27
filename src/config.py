"""
Central configuration module for the ML Decision Support System.

Defines all paths, reproducibility seeds, dataset schema definitions,
geographic boundary constraints, and business-rule thresholds.
Centralizing constants here prevents magic numbers and hardcoded paths.
"""
from pathlib import Path
from typing import Final, List

# ---------------------------------------------------------------------------
# Project Paths (Relative to project root for portability across OSes)
# ---------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent

# Data paths
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
HOUSING_DATA_PATH: Final[Path] = DATA_DIR / "housing.csv"
CITY_REFERENCE_PATH: Final[Path] = DATA_DIR / "city_reference.csv"

# Model and artifact paths
MODEL_DIR: Final[Path] = PROJECT_ROOT / "model"
MODEL_PATH: Final[Path] = MODEL_DIR / "model.pkl"
METRICS_PATH: Final[Path] = MODEL_DIR / "metrics.json"

# Reporting and figure paths
REPORTS_DIR: Final[Path] = PROJECT_ROOT / "reports"
FIGURES_DIR: Final[Path] = REPORTS_DIR / "figures"

# ---------------------------------------------------------------------------
# Reproducibility & Splitting
# ---------------------------------------------------------------------------
# Fixed seed for data splits and model training across all modules
RANDOM_STATE: Final[int] = 42

# Train / Test split ratio (80% train, 20% test per SPEC.md)
TEST_SIZE: Final[float] = 0.2

# Cross-validation folds
CV_FOLDS: Final[int] = 5

# ---------------------------------------------------------------------------
# Dataset Schema Definitions
# ---------------------------------------------------------------------------
TARGET_COL: Final[str] = "median_house_value"

NUMERIC_FEATURES: Final[List[str]] = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]

CATEGORICAL_FEATURES: Final[List[str]] = [
    "ocean_proximity",
]

# Valid category values defined by California census data
VALID_OCEAN_PROXIMITIES: Final[List[str]] = [
    "<1H OCEAN",
    "INLAND",
    "NEAR OCEAN",
    "NEAR BAY",
    "ISLAND",
]

# All columns required in raw dataset
REQUIRED_COLUMNS: Final[List[str]] = NUMERIC_FEATURES + [TARGET_COL] + CATEGORICAL_FEATURES

# Features required for inference (serving time, without target)
INFERENCE_REQUIRED_COLUMNS: Final[List[str]] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ---------------------------------------------------------------------------
# Geographic Boundaries (California Bounding Box)
# ---------------------------------------------------------------------------
# Sanity check ranges: ensures input coordinates lie within California
CALIFORNIA_LAT_MIN: Final[float] = 32.5
CALIFORNIA_LAT_MAX: Final[float] = 42.0
CALIFORNIA_LON_MIN: Final[float] = -124.5
CALIFORNIA_LON_MAX: Final[float] = -114.0

# ---------------------------------------------------------------------------
# Target Characteristics & Caution Flags
# ---------------------------------------------------------------------------
# In 1990 census, median_house_value was capped at $500,001
TARGET_CAP_VALUE: Final[float] = 500001.0

# When predictions approach the cap, the true market value is likely higher;
# flag this to users so they know the estimate is constrained by the data cap.
CAUTION_PRICE_THRESHOLD: Final[float] = 480000.0

# ---------------------------------------------------------------------------
# Business Rule Thresholds (ratio = asking_price / predicted_price)
# ---------------------------------------------------------------------------
# Classifies deals per SPEC.md §5
RATIO_GOOD_DEAL_MAX: Final[float] = 0.90          # <= 0.90 is "Good deal"
RATIO_FAIR_PRICE_MAX: Final[float] = 1.10         # 0.90 - 1.10 is "Fair price"
RATIO_SLIGHTLY_OVERPRICED_MAX: Final[float] = 1.25 # 1.10 - 1.25 is "Slightly overpriced"
# > 1.25 is "Overpriced"
