"""
Download script for the California Housing dataset.
Dataset source: 1990 California census block groups (Kaggle camnugent/california-housing-prices).
"""
import urllib.request
import sys
from pathlib import Path

DATA_URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
DEST_PATH = Path("data/housing.csv")

def download_data():
    DEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset from {DATA_URL} to {DEST_PATH}...")
    urllib.request.urlretrieve(DATA_URL, DEST_PATH)
    print(f"Downloaded successfully: {DEST_PATH.stat().st_size} bytes")

if __name__ == "__main__":
    download_data()
