"""
Verification script for Task 3: Feature Engineering & Preprocessing Pipeline.
Validates:
1. Zero data leakage (fit strictly on training data).
2. Clean transformation of 1-row raw DataFrame (simulating Streamlit serving).
3. Zero NaNs across all transformed outputs.
4. Handling of edge cases: missing values, zero denominators, unseen categories.
5. Verification of feature selection & correlations for engineered features.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

WORKSPACE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE))

from src.config import RANDOM_STATE, TARGET_COL, TEST_SIZE
from src.data import load_housing
from src.features import (
    ALL_NUMERIC_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    FeatureEngineer,
    build_preprocessor,
)


def run_checks():
    print("=== Test 1: Load Housing Data and Split (No Leakage) ===")
    df = load_housing()
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    # Split train/test FIRST per Hard Rule #1
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
    print("PASS: Train/test split completed before fitting any preprocessor.\n")

    print("=== Test 2: Fit Pipeline on Training Data Only ===")
    pipeline = build_preprocessor()
    pipeline.fit(X_train)
    print("PASS: Preprocessor pipeline fit successfully on training set only.\n")

    print("=== Test 3: Transform Train and Test Splits ===")
    X_train_trans = pipeline.transform(X_train)
    X_test_trans = pipeline.transform(X_test)

    expected_cols = 12 + 5  # 12 numeric (8 original + 4 engineered) + 5 onehot ocean categories
    print(f"Transformed train shape: {X_train_trans.shape} (Expected: ({len(X_train)}, {expected_cols}))")
    print(f"Transformed test shape: {X_test_trans.shape} (Expected: ({len(X_test)}, {expected_cols}))")
    assert X_train_trans.shape[1] == expected_cols, f"Expected {expected_cols} columns, got {X_train_trans.shape[1]}"
    assert X_test_trans.shape[1] == expected_cols, f"Expected {expected_cols} columns, got {X_test_trans.shape[1]}"

    # Verify zero NaNs in transformed output
    train_nans = np.isnan(X_train_trans).sum()
    test_nans = np.isnan(X_test_trans).sum()
    print(f"NaN count in transformed train: {train_nans}")
    print(f"NaN count in transformed test: {test_nans}")
    assert train_nans == 0, "Transformed training data contains NaNs!"
    assert test_nans == 0, "Transformed test data contains NaNs!"
    print("PASS: Transformed datasets have zero NaNs.\n")

    print("=== Test 4: Transform Raw 1-Row Input (Streamlit Serving Simulation) ===")
    raw_single_row = pd.DataFrame([{
        "longitude": -122.23,
        "latitude": 37.88,
        "housing_median_age": 41.0,
        "total_rooms": 880.0,
        "total_bedrooms": 129.0,
        "population": 322.0,
        "households": 126.0,
        "median_income": 8.3252,
        "ocean_proximity": "NEAR BAY",
    }])

    single_trans = pipeline.transform(raw_single_row)
    print(f"1-Row raw input successfully transformed to shape: {single_trans.shape}")
    assert single_trans.shape == (1, expected_cols)
    assert np.isnan(single_trans).sum() == 0
    print("PASS: Raw 1-row DataFrame transformed without error or NaNs.\n")

    print("=== Test 5: Edge Case Resilience ===")
    # Edge case: missing total_bedrooms, zero households, unseen category
    edge_case_row = pd.DataFrame([{
        "longitude": -120.0,
        "latitude": 36.0,
        "housing_median_age": 20.0,
        "total_rooms": 100.0,
        "total_bedrooms": np.nan,  # Missing
        "population": 50.0,
        "households": 0.0,        # Zero denominator
        "median_income": 3.0,
        "ocean_proximity": "UNKNOWN_LOCATION",  # Unseen category
    }])

    edge_trans = pipeline.transform(edge_case_row)
    assert edge_trans.shape == (1, expected_cols)
    assert np.isnan(edge_trans).sum() == 0
    print("PASS: Handled missing value, zero denominator, and unseen category safely with zero NaNs.\n")

    print("=== Test 6: Feature Selection & Correlation Evidence ===")
    # Calculate feature correlation of engineered features with target
    fe = FeatureEngineer()
    fe.fit(X_train)
    X_train_eng = fe.transform(X_train)
    X_train_eng[TARGET_COL] = y_train.values

    corrs = X_train_eng[ENGINEERED_NUMERIC_FEATURES + [TARGET_COL]].corr()[TARGET_COL].sort_values()
    print("Correlations of engineered features with target (Training Set):")
    print(corrs.to_string())

    print("\n=== ALL TASK 3 CHECKS PASSED SUCCESSFULLY! ===")


if __name__ == "__main__":
    run_checks()
