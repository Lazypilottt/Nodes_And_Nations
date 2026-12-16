"""
Phase 13: Data Catalog & Quality Report
========================================
Nodes and Nations: A Complex Network Study of Global Migration

Every number in the dashboard comes from one of the sources below. This step
records, for each source, who publishes it, how reliable it is, its licence,
which variables it feeds, and how complete those variables are by year, so
users can judge how far to trust a result.

Reliability tiers:
  official    official statistics from UN agencies and the World Bank
  research    peer-reviewed or specialist research datasets
  index       commercial or composite indices
  modelled    approximations built for this project (not measured)
  derived     outputs of this project's models

Inputs:  data/processed/factors_panel.csv, data/processed/migration_long.csv,
         data/processed/migration_flows.csv, cache files under data/raw/
Outputs: data/exports/data_catalog.json
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT_DIR = str(Path(__file__).resolve().parents[1])
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data.loader import paths

ROOT = Path(paths["ROOT"])
EXPORTS_DIR = paths["EXPORTS_DIR"]

SOURCES = [
    {
        "id": "undesa", "name": "International Migrant Stock 2024", "provider": "UN DESA Population Division",
        "url": "https://www.un.org/development/desa/pd/content/international-migrant-stock",
        "licence": "See provider's terms", "tier": "official",
        "description": "Bilateral migrant stock (people living outside their country of birth), both sexes, 1990–2024. 2025 is extrapolated by this project.",
        "files": ["data/raw/undesa_pd_2024_ims_stock_by_sex_destination_and_origin.xlsx"],
        "variables": ["migrant_stock"],
    },
    {
        "id": "abel", "name": "Bilateral international migration flow estimates", "provider": "Abel & Cohen (figshare, 2025 release)",
        "url": "https://figshare.com/articles/dataset/7731233", "licence": "CC BY 4.0", "tier": "research",
        "description": "Five-year bilateral migration flows 1990–2020, estimated from successive UN DESA stock tables (pseudo-Bayesian closed demographic accounting).",
        "files": ["data/processed/migration_flows.csv"], "variables": ["flow"],
    },
    {
        "id": "unhcr", "name": "Refugee Data Finder", "provider": "UNHCR",
        "url": "https://www.unhcr.org/refugee-statistics/", "licence": "See provider's terms", "tier": "official",
        "description": "Refugees, asylum seekers, other people in need of international protection and IDPs, by origin and host, 1990–2024.",
        "files": ["data/raw/cache/unhcr_population.csv", "data/raw/cache/unhcr_bilateral.csv"],
        "variables": ["refugees_abroad_per_1k", "refugees_hosted_per_1k", "idps_per_1k"],
    },
    {
        "id": "wdi", "name": "World Development Indicators", "provider": "World Bank",
        "url": "https://databank.worldbank.org/source/world-development-indicators", "licence": "CC BY 4.0", "tier": "official",
        "description": "Income, growth, prices, labour, demography, urbanisation, connectivity and homicide, 1985–2025.",
        "files": ["data/raw/cache/worldbank/"],
        "variables": ["gdp_per_capita", "gdp_pc_ppp", "gdp_growth", "inflation", "unemployment", "remittances_gdp",
                      "trade_openness", "resource_rents", "agri_employment", "female_labour_participation", "gini",
                      "population", "pop_density", "urban_pct", "youth_share", "elderly_share", "fertility_rate",
                      "life_expectancy", "internet_users", "mobile_subscriptions", "tourism_per_capita", "homicide_rate"],
    },
    {
        "id": "wgi", "name": "Worldwide Governance Indicators", "provider": "World Bank",
        "url": "https://www.worldbank.org/en/publication/worldwide-governance-indicators", "licence": "CC BY 4.0", "tier": "research",
        "description": "Composite estimates of political stability, government effectiveness, voice & accountability and rule of law, 1996 onward.",
        "files": ["data/raw/cache/worldbank/"],
        "variables": ["political_stability", "government_effectiveness", "voice_accountability", "rule_of_law"],
    },
    {
        "id": "ucdp", "name": "UCDP organized violence", "provider": "Uppsala Conflict Data Program (via Our World in Data)",
        "url": "https://ucdp.uu.se/", "licence": "CC BY 4.0", "tier": "research",
        "description": "Deaths in state-based, non-state and one-sided violence by country, 1989 onward. The latest year is preliminary.",
        "files": ["data/raw/cache/owid/deaths-in-armed-conflicts-by-type.csv"],
        "variables": ["conflict_deaths_per_100k", "conflict_intensity"],
    },
    {
        "id": "idmc", "name": "Global Internal Displacement Database", "provider": "IDMC (via World Bank and Our World in Data)",
        "url": "https://www.internal-displacement.org/database", "licence": "See provider's terms", "tier": "research",
        "description": "New internal displacements by conflict and by disasters (2008–2023) and people living in internal displacement (2019 onward).",
        "files": ["data/raw/cache/worldbank/idp_new_conflict.csv", "data/raw/cache/worldbank/idp_new_disaster.csv",
                  "data/raw/cache/owid/internal-displacement.csv"],
        "variables": ["idp_new_conflict_per_1k", "idp_new_disaster_per_1k", "idp_stock_idmc_per_1k"],
    },
    {
        "id": "pew", "name": "Religious Composition by Country, 2010–2020", "provider": "Pew Research Center (via Our World in Data)",
        "url": "https://www.pewresearch.org/religion/feature/religious-composition-by-country-2010-2020/",
        "licence": "See provider's terms", "tier": "research",
        "description": "Most common religion in each country in 2010 and 2020. Replaces the modelled dominant religion wherever available.",
        "files": ["data/raw/cache/owid/most-common-religion.csv"], "variables": ["dominant_religion"],
    },
    {
        "id": "cepii", "name": "GeoDist", "provider": "CEPII (Mayer & Zignago, 2011)",
        "url": "https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=6", "licence": "See provider's terms", "tier": "research",
        "description": "Distance, shared borders, common language and colonial ties for every country pair; landlocked status and area.",
        "files": ["data/raw/cepii_dyadic.csv", "data/raw/cepii_country.csv"], "variables": ["landlocked", "area_km2"],
    },
    {
        "id": "undp", "name": "Human Development Report composite indices", "provider": "UNDP",
        "url": "https://hdr.undp.org/data-center", "licence": "See provider's terms", "tier": "official",
        "description": "Mean years of schooling.", "files": ["data/raw/cache/undp_education.csv"], "variables": ["education_index"],
    },
    {
        "id": "ndgain", "name": "ND-GAIN Country Index", "provider": "University of Notre Dame",
        "url": "https://gain.nd.edu/our-work/country-index/", "licence": "See provider's terms", "tier": "research",
        "description": "Vulnerability to climate change.", "files": ["data/raw/ndgain_country_index.csv"], "variables": ["climate_vulnerability"],
    },
    {
        "id": "wb_projections", "name": "Population estimates and projections", "provider": "World Bank (source 40, based on UN World Population Prospects)",
        "url": "https://databank.worldbank.org/source/population-estimates-and-projections", "licence": "CC BY 4.0", "tier": "official",
        "description": "Working-age population (15–64) and old-age dependency, projected to 2050. Drives the labour-need and labour-supply indices.",
        "files": ["data/raw/cache/worldbank/working_age_projection.csv", "data/raw/cache/worldbank/old_age_dependency_projection.csv"],
        "variables": [],
    },
    {
        "id": "wb_remittances", "name": "Remittance flows and prices", "provider": "World Bank (WDI; Remittance Prices Worldwide)",
        "url": "https://remittanceprices.worldbank.org/", "licence": "CC BY 4.0", "tier": "official",
        "description": "Personal remittances received and paid (US$), and the average cost of sending $200 to and from each country (2016–2023). Corridor volumes are allocated by this project.",
        "files": ["data/raw/cache/worldbank/remittances_received_usd.csv", "data/raw/cache/worldbank/remittances_paid_usd.csv",
                  "data/raw/cache/worldbank/remittance_cost_to_country.csv", "data/raw/cache/worldbank/remittance_cost_from_country.csv"],
        "variables": [],
    },
    {
        "id": "wb_health", "name": "Health workforce and service coverage", "provider": "World Bank (WDI; Health Nutrition and Population, from WHO)",
        "url": "https://www.who.int/data/gho", "licence": "See provider's terms", "tier": "official",
        "description": "Physicians, nurses and midwives per 1,000 people and the UHC service coverage index, used to apply WHO's health-worker safeguard criteria.",
        "files": ["data/raw/cache/worldbank/physicians_per_1k.csv", "data/raw/cache/worldbank/nurses_midwives_per_1k.csv",
                  "data/raw/cache/worldbank/uhc_service_coverage.csv"],
        "variables": [],
    },
    {
        "id": "passport", "name": "Passport Index dataset", "provider": "ilyankou/passport-index-dataset (from Passport Index)",
        "url": "https://github.com/ilyankou/passport-index-dataset", "licence": "MIT", "tier": "index",
        "description": "Short-stay visa requirement for every passport and destination (visa-free, visa on arrival, e-visa, visa required). A proxy for openness between countries, not a right to work.",
        "files": ["data/raw/cache/passport_index.csv"], "variables": [],
    },
    {
        "id": "henley", "name": "Henley Passport Index", "provider": "Henley & Partners",
        "url": "https://www.henleyglobal.com/passport-index", "licence": "See provider's terms", "tier": "index",
        "description": "Number of destinations a passport holder can visit without a prior visa.",
        "files": ["data/raw/henley_passport_index.csv"], "variables": ["visa_openness_index"],
    },
    {
        "id": "modelled", "name": "Cultural & integration indices", "provider": "This project (data/raw/generate_cultural_datasets.py)",
        "url": "", "licence": "MIT", "tier": "modelled",
        "description": "MIPEX-style integration scores, cultural openness and religious composition from regional archetypes. Not measured data; excluded from the served prediction models.",
        "files": ["data/raw/cultural_integration_index.csv", "data/raw/world_religions_demographics.csv"],
        "variables": ["integration_policy_index", "cultural_openness_index", "religious_fractionalization"],
    },
    {
        "id": "derived", "name": "Forecasts and estimates", "provider": "This project (notebooks 06–12)",
        "url": "", "licence": "MIT", "tier": "derived",
        "description": "Corridor-size model, PPML gravity, corridor gaps, displacement destination forecast, early warning, labour-partnership scores and corridor remittance estimates. Validation results are shown next to each.",
        "files": ["data/exports/displacement_shares.csv", "data/exports/early_warning_forecast.csv",
                  "data/exports/corridor_potential.csv", "data/exports/labour_pairs.csv",
                  "data/exports/diaspora_markets.csv", "models/edge_weight_predictor.joblib"],
        "variables": [],
    },
]


def file_info(rel: str) -> dict:
    p = ROOT / rel
    if p.is_dir():
        files = [f for f in p.iterdir() if f.is_file()]
        if not files:
            return {"path": rel, "exists": False}
        latest = max(f.stat().st_mtime for f in files)
        return {"path": rel, "exists": True, "files": len(files),
                "updated": datetime.fromtimestamp(latest, timezone.utc).date().isoformat()}
    if not p.exists():
        return {"path": rel, "exists": False}
    return {"path": rel, "exists": True, "size_kb": round(p.stat().st_size / 1024),
            "updated": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).date().isoformat()}


def main():
    print("=" * 70)
    print("PHASE 13: DATA CATALOG")
    print("=" * 70)

    factors = pd.read_csv(os.path.join(paths["PROCESSED_DIR"], "factors_panel.csv"))
    migration = pd.read_csv(os.path.join(paths["PROCESSED_DIR"], "migration_long.csv"))
    countries = set(migration["origin_iso3"]) | set(migration["dest_iso3"])
    factors = factors[factors["iso3"].isin(countries)]
    years = sorted(factors["year"].unique())

    coverage = {}
    for src in SOURCES:
        for var in src["variables"]:
            if var in factors.columns:
                by_year = factors.groupby("year")[var].apply(lambda s: s.notna().mean())
                coverage[var] = {"source": src["id"], "by_year": {int(y): round(float(by_year.get(y, 0)), 3) for y in years}}

    if "religion_source" in factors.columns:
        latest = factors[factors["year"] == years[-1]]
        pew_share = float((latest["religion_source"] == "Pew Research Center").mean())
    else:
        pew_share = 0.0

    catalog = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "countries": len(countries),
        "snapshot_years": [int(y) for y in years],
        "tiers": {
            "official": "Official statistics from UN agencies and the World Bank",
            "research": "Peer-reviewed or specialist research datasets",
            "index": "Commercial or composite index",
            "modelled": "Approximation built for this project, not measured",
            "derived": "Output of this project's models, with back-tests",
        },
        "sources": [{**s, "files": [file_info(f) for f in s["files"]]} for s in SOURCES],
        "coverage": coverage,
        "notes": {
            "religion_measured_share": round(pew_share, 3),
        },
    }
    with open(os.path.join(EXPORTS_DIR, "data_catalog.json"), "w") as f:
        json.dump(catalog, f, indent=2)

    by_tier = pd.Series([s["tier"] for s in SOURCES]).value_counts().to_dict()
    print(f"  ✓ data_catalog.json: {len(SOURCES)} sources {by_tier}, {len(coverage)} variables with coverage")
    print(f"  Dominant religion measured (Pew) for {pew_share:.0%} of countries in {years[-1]}")
    low = {k: v["by_year"][int(years[-2])] for k, v in coverage.items() if v["by_year"].get(int(years[-2]), 0) < 0.6}
    if low:
        print(f"  Variables under 60% coverage in {years[-2]}: {low}")

    print("\n" + "=" * 70)
    print("PHASE 13 COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
