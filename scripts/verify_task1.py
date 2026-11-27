"""
Verification script for Task 1: Data Loading & Schema Validation.
Tests both passing and failure cases.
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_housing, load_city_reference, validate_schema


def run_checks():
    print("=== Test 1: Load Housing & Validate Real Dataset ===")
    df = load_housing()
    report = validate_schema(df)
    print(f"Validation successful! Report: {report}")
    assert report["valid"] is True
    assert report["rows"] == 20640
    assert report["columns"] == 10
    assert "total_bedrooms" in report["null_counts"]
    print(f"Nulls detected in total_bedrooms: {report['null_counts']['total_bedrooms']} (expected ~207)")
    print("PASS: Real dataset validation passed.\n")

    print("=== Test 2: Load City Reference Dataset ===")
    city_df = load_city_reference()
    print(f"Loaded {len(city_df)} reference cities:")
    print(city_df.head(3))
    assert len(city_df) >= 6
    print("PASS: City reference dataset loaded correctly.\n")

    print("=== Test 3: Failure on Missing Required Column ===")
    corrupted_df = df.drop(columns=["median_income"])
    try:
        validate_schema(corrupted_df)
        print("FAIL: Expected ValueError was not raised!")
        sys.exit(1)
    except ValueError as e:
        print(f"PASS: Caught expected ValueError: {e}\n")

    print("=== Test 4: Failure on Geographic Out-of-Bounds ===")
    out_of_bounds_df = df.copy()
    out_of_bounds_df.loc[0, "latitude"] = 55.0  # Outside CA
    try:
        validate_schema(out_of_bounds_df)
        print("FAIL: Expected ValueError was not raised!")
        sys.exit(1)
    except ValueError as e:
        print(f"PASS: Caught expected ValueError: {e}\n")

    print("=== Test 5: Failure on Invalid Target Value ===")
    negative_target_df = df.copy()
    negative_target_df.loc[0, "median_house_value"] = -100.0
    try:
        validate_schema(negative_target_df)
        print("FAIL: Expected ValueError was not raised!")
        sys.exit(1)
    except ValueError as e:
        print(f"PASS: Caught expected ValueError: {e}\n")

    print("=== ALL TASK 1 CHECKS PASSED SUCCESSFULLY! ===")


if __name__ == "__main__":
    run_checks()
