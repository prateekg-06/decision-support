"""
Fetches contemporary California metro home values (ZHVI) and rents (ZORI)
from Zillow Research public CSVs and saves a clean, compact dataset to
data/ca_market_trends.csv.
"""
from pathlib import Path
import pandas as pd

ZHVI_URL = "https://files.zillowstatic.com/research/public_csvs/zhvi/Metro_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"
ZORI_URL = "https://files.zillowstatic.com/research/public_csvs/zori/Metro_zori_uc_sfrcondomfr_sm_month.csv"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "ca_market_trends.csv"


def _melt_ca_series(url: str, value_col: str, min_date: str = "2018-01-01") -> pd.DataFrame:
    """Download a Zillow wide-format CSV, filter to CA metros, and melt to long format."""
    df = pd.read_csv(url)
    ca_df = df[df["StateName"] == "CA"].copy()
    date_cols = [c for c in ca_df.columns if len(c) == 10 and c[4] == "-" and c >= min_date]

    melted = ca_df.melt(
        id_vars=["RegionID", "RegionName", "StateName"],
        value_vars=date_cols,
        var_name="date",
        value_name=value_col,
    )
    melted = melted.rename(columns={"RegionName": "region", "StateName": "state"})
    return melted[["RegionID", "region", "state", "date", value_col]]


def fetch_and_save() -> None:
    """Merge Zillow ZHVI and ZORI for California metros and save to CSV."""
    print("Downloading Zillow ZHVI (home values)...")
    zhvi = _melt_ca_series(ZHVI_URL, "home_value")
    print("Downloading Zillow ZORI (monthly rents)...")
    zori = _melt_ca_series(ZORI_URL, "monthly_rent")

    merged = pd.merge(
        zhvi,
        zori[["RegionID", "date", "monthly_rent"]],
        on=["RegionID", "date"],
        how="left",
    )
    merged = merged.drop(columns=["RegionID"]).dropna(subset=["home_value"])
    merged["date"] = pd.to_datetime(merged["date"])
    merged = merged.sort_values(["region", "date"]).reset_index(drop=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(merged)} rows across {merged['region'].nunique()} CA metros to {OUT_PATH}")
    print(f"Date range: {merged['date'].min().date()} to {merged['date'].max().date()}")


if __name__ == "__main__":
    fetch_and_save()
