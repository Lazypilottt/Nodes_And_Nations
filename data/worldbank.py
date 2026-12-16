"""data.worldbank

World Bank API access shared by the pipeline steps: one indicator at a time,
all countries, retried on network errors, cached one CSV per indicator in
data/raw/cache/worldbank/.
"""
from __future__ import annotations

import time

import pandas as pd
import requests

from data.loader import CACHE_DIR

API_TIMEOUT = 60
WB_CACHE = CACHE_DIR / "worldbank"


def fetch_indicator(code: str, name: str, date: str = "1985:2025", source: int | None = None) -> pd.DataFrame:
    """
    Download one indicator for every country as (iso3, year, <name>).

    `source` selects a World Bank database other than WDI, e.g. 40 for the
    Population estimates and projections (which run to 2050).
    """
    records = []
    page = 1
    while True:
        url = (
            f"https://api.worldbank.org/v2/country/all/indicator/{code}"
            f"?format=json&date={date}&per_page=5000&page={page}"
            + (f"&source={source}" if source else "")
        )
        data = None
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=API_TIMEOUT)
                r.raise_for_status()
                data = r.json()
                break
            except Exception as e:
                print(f"    WB API note ({code} page {page}, attempt {attempt + 1}): {e}")
                time.sleep(2 * (attempt + 1))
        if data is None:
            # A partial download would silently bias the analysis; fail loudly instead.
            raise RuntimeError(f"World Bank download failed for {code}")

        if len(data) < 2 or not data[1]:
            break
        for item in data[1]:
            if item.get("value") is not None and item.get("countryiso3code"):
                records.append({
                    "iso3": item["countryiso3code"],
                    "year": int(item["date"]),
                    name: float(item["value"]),
                })
        if page >= data[0].get("pages", 1):
            break
        page += 1

    return pd.DataFrame(records, columns=["iso3", "year", name])


def cached_indicator(name: str, code: str, date: str = "1985:2025", source: int | None = None) -> pd.DataFrame:
    """fetch_indicator, read from / written to data/raw/cache/worldbank/<name>.csv."""
    path = WB_CACHE / f"{name}.csv"
    if path.exists():
        return pd.read_csv(path)
    print(f"  Downloading {name} ({code}{f', source {source}' if source else ''})...")
    df = fetch_indicator(code, name, date, source)
    if df.empty:
        raise RuntimeError(f"World Bank returned no data for {code}")
    WB_CACHE.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def latest_value(df: pd.DataFrame, name: str, since: int, until: int = 2100) -> pd.Series:
    """Most recent value per country within [since, until], indexed by iso3."""
    d = df[df["year"].between(since, until)].dropna(subset=[name]).sort_values("year")
    return d.groupby("iso3")[name].last()
