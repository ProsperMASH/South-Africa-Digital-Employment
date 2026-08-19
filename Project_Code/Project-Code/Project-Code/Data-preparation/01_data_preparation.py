"""
01_data_preparation.py
=======================
NDTA 631 - Data Analysis and Visualisation Group Assignment
Topic   : Internet Access and Unemployment in South Africa, 2007-2017
Datasets:
    1) IMF World Economic Outlook - Unemployment Rate (IMF_WEO_LUR)
       https://data360.worldbank.org/en/indicator/IMF_WEO_LUR
    2) WEF Global Competitiveness Index (Historical) - Individuals Using
       the Internet, % of population (WEF_GCIHH_NETUSERPCT)
       https://data360.worldbank.org/en/indicator/WEF_GCIHH_NETUSERPCT

This script loads both raw World Bank Data360 CSV exports, cleans them,
handles missing values, and writes analysis-ready CSVs to data/.
"""

import os
import pandas as pd
import numpy as np

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
OUT_DIR = RAW_DIR  # keep everything in data/ for this project
os.makedirs(OUT_DIR, exist_ok=True)


def load_csv_safely(path):
    """Load a Data360 CSV export with basic error handling."""
    try:
        df = pd.read_csv(path, low_memory=False)
        print(f"Loaded {os.path.basename(path)}: {df.shape[0]:,} rows, {df.shape[1]} columns")
        return df
    except FileNotFoundError:
        raise SystemExit(f"ERROR: could not find {path}. Check the data/ folder.")
    except pd.errors.ParserError as e:
        raise SystemExit(f"ERROR: could not parse {path}: {e}")


# ---------------------------------------------------------------------------
# 1. LOAD RAW DATA
# ---------------------------------------------------------------------------
print("=" * 70)
print("STEP 1: LOADING RAW DATA")
print("=" * 70)

lur_raw = load_csv_safely(os.path.join(RAW_DIR, "IMF_WEO_LUR.csv"))
net_raw = load_csv_safely(os.path.join(RAW_DIR, "WEF_GCIHH_NETUSERPCT.csv"))

# ---------------------------------------------------------------------------
# 2. CLEAN: UNEMPLOYMENT RATE (IMF_WEO_LUR)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 2: CLEANING UNEMPLOYMENT DATA")
print("=" * 70)

lur = lur_raw[["REF_AREA", "REF_AREA_LABEL", "TIME_PERIOD", "OBS_VALUE", "OBS_STATUS_LABEL"]].copy()
lur.columns = ["country_code", "country", "year", "unemployment_rate", "obs_status"]

before = len(lur)
lur = lur.dropna(subset=["unemployment_rate"])
print(f"Dropped {before - len(lur):,} rows with a missing unemployment_rate "
      f"({(before - len(lur)) / before:.1%} of raw rows) - these are country/year "
      f"combinations the IMF simply never published a figure for.")

lur["year"] = lur["year"].astype(int)
lur["unemployment_rate"] = lur["unemployment_rate"].astype(float)
lur["is_forecast"] = lur["obs_status"].str.contains("Forecast", na=False)

lur_clean = lur.copy()
lur_clean.to_csv(f"{OUT_DIR}/unemployment_clean.csv", index=False)

sa_unemployment = lur[lur.country_code == "ZAF"].sort_values("year").reset_index(drop=True)
sa_unemployment.to_csv(f"{OUT_DIR}/unemployment_sa.csv", index=False)
print(f"South Africa unemployment series: {len(sa_unemployment)} years "
      f"({sa_unemployment.year.min()}-{sa_unemployment.year.max()})")

# ---------------------------------------------------------------------------
# 3. CLEAN: INDIVIDUALS USING THE INTERNET (WEF_GCIHH_NETUSERPCT)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 3: CLEANING INTERNET-USE DATA")
print("=" * 70)

# This indicator carries two different UNIT_MEASURE rows per country-year:
#   PT_POP -> the actual percentage of the population online (what we want)
#   RANK   -> that country's global competitiveness RANK for this indicator
# Mixing these together would be meaningless, so only PT_POP is kept.
net = net_raw[net_raw["UNIT_MEASURE"] == "PT_POP"][
    ["REF_AREA", "REF_AREA_LABEL", "TIME_PERIOD", "OBS_VALUE", "OBS_STATUS_LABEL"]
].copy()
net.columns = ["country_code", "country", "year", "internet_use_pct", "obs_status"]

before = len(net)
net = net.dropna(subset=["internet_use_pct"])
print(f"Dropped {before - len(net):,} rows with a missing internet_use_pct "
      f"({(before - len(net)) / max(before,1):.1%} of the PT_POP rows) - none, "
      f"in fact, so this indicator has complete coverage for the years it reports.")

net["year"] = net["year"].astype(int)
net["internet_use_pct"] = net["internet_use_pct"].astype(float)
# Guard against duplicate rows for the same country-year (safety net, not expected)
before_dupes = len(net)
net = net.drop_duplicates(subset=["country_code", "year"])
if before_dupes != len(net):
    print(f"Dropped {before_dupes - len(net)} duplicate country-year rows")

net_clean = net.sort_values(["country", "year"]).reset_index(drop=True)
net_clean.to_csv(f"{OUT_DIR}/internet_use_clean.csv", index=False)
print(f"Internet-use dataset: {len(net_clean):,} rows, {net_clean.country.nunique()} countries, "
      f"{net_clean.year.min()}-{net_clean.year.max()}")

sa_internet = net[net.country_code == "ZAF"].sort_values("year").reset_index(drop=True)
sa_internet.to_csv(f"{OUT_DIR}/internet_use_sa.csv", index=False)
print(f"South Africa internet-use series: {len(sa_internet)} years "
      f"({sa_internet.year.min()}-{sa_internet.year.max()})")

# ---------------------------------------------------------------------------
# 4. BUILD THE TWO COMPARISON TABLES THE STORY NEEDS
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 4: BUILDING COMPARISON TABLES")
print("=" * 70)

# 4a. South Africa, both indicators, matched by year (2007-2017 overlap)
sa_combined = pd.merge(
    sa_unemployment[["year", "unemployment_rate", "is_forecast"]],
    sa_internet[["year", "internet_use_pct"]],
    on="year", how="inner"
).sort_values("year").reset_index(drop=True)
sa_combined.to_csv(f"{OUT_DIR}/sa_combined_timeseries.csv", index=False)
print(f"South Africa combined time series (both indicators): {len(sa_combined)} years "
      f"({sa_combined.year.min()}-{sa_combined.year.max()})")

# 4b. Cross-country snapshot for the most recent year both datasets share (2017)
latest_common_year = 2017
lur_2017 = lur_clean[lur_clean.year == latest_common_year][["country_code", "country", "unemployment_rate"]]
net_2017 = net_clean[net_clean.year == latest_common_year][["country_code", "country", "internet_use_pct"]]
cross = pd.merge(lur_2017, net_2017, on=["country_code", "country"], how="inner").dropna()
cross.to_csv(f"{OUT_DIR}/cross_country_2017.csv", index=False)
print(f"Countries with BOTH a {latest_common_year} unemployment rate AND internet-use figure: {len(cross)}")

# ---------------------------------------------------------------------------
# 5. DESCRIPTIVE STATISTICS & INSIGHTS
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 5: DESCRIPTIVE STATISTICS")
print("=" * 70)

print("\n--- South Africa unemployment, 1980-2029, summary ---")
print(sa_unemployment["unemployment_rate"].describe().round(2))

print("\n--- South Africa internet use, 2007-2017, summary ---")
print(sa_internet["internet_use_pct"].describe().round(2))

print("\n--- Cross-country 2017 summary ---")
print(cross[["unemployment_rate", "internet_use_pct"]].describe().round(2))

first_year = sa_combined.iloc[0]
last_year = sa_combined.iloc[-1]
print(f"\nSouth Africa {int(first_year.year)}: unemployment = {first_year.unemployment_rate:.1f}%, "
      f"internet use = {first_year.internet_use_pct:.1f}%")
print(f"South Africa {int(last_year.year)}: unemployment = {last_year.unemployment_rate:.1f}%, "
      f"internet use = {last_year.internet_use_pct:.1f}%")
print(f"Over these {len(sa_combined)} years, internet use rose "
      f"{last_year.internet_use_pct - first_year.internet_use_pct:.1f} percentage points, while "
      f"unemployment rose {last_year.unemployment_rate - first_year.unemployment_rate:.1f} "
      f"percentage points at the same time.")

print("\nData preparation complete. Clean CSVs written to:", OUT_DIR)
print(" - unemployment_clean.csv        (Dataset 1: full, all countries/years)")
print(" - unemployment_sa.csv           (Dataset 1, South Africa only, 1980-2029)")
print(" - internet_use_clean.csv        (Dataset 2: full, all countries, 2007-2017)")
print(" - internet_use_sa.csv           (Dataset 2, South Africa only, 2007-2017)")
print(" - sa_combined_timeseries.csv    (both datasets, South Africa, matched by year)")
print(" - cross_country_2017.csv        (both datasets merged, all countries, 2017)")
