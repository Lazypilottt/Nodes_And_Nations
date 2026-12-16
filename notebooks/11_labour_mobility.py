"""
Phase 11: Labour Mobility Partnerships
=======================================
Nodes and Nations: A Complex Network Study of Global Migration

Ageing countries are running short of workers while young countries struggle
to create enough jobs. Governments answer with labour-mobility agreements
(Germany–India, Japan's Specified Skilled Worker programme, Korea's EPS), and
employers recruit abroad. Both need to know which partner countries are a
good fit, and which recruitment would harm the partner.

This step builds the evidence for that decision:

  1. Labour outlook per country: projected change in the working-age
     population (15–64) to 2035 and 2050, old-age dependency, unemployment
     and youth unemployment, combined into a labour-need index and a
     labour-supply index (percentile ranks, 0–100), a labour-demand index that
     also counts how much an economy already runs on migrant workers (the Gulf
     states' demand is structural, not demographic), plus a partner-readiness
     index (government effectiveness, political stability, schooling) and an
     active-conflict flag (UCDP), because a fast-growing workforce in a war
     zone is not a realistic labour-mobility partner.
  2. Health-worker safeguard flag: whether a country meets the criteria WHO
     uses for its Health Workforce Support and Safeguards List (doctors,
     nurses and midwives below 49 per 10,000, and a UHC service coverage
     index below 55), computed from World Bank data. It approximates the
     official list; WHO advises against active recruitment of health workers
     from those countries.
  3. Pair feasibility for every country pair: existing diaspora, short-stay
     visa access (Passport Index), common language, distance, the income gap,
     and whether the corridor is smaller than the gravity model expects
     (step 09). The dashboard combines these with adjustable weights.
  4. Validation: how well the pair signals rank the origins of actual
     2015–2020 migration flows (Abel & Cohen) to each destination. The
     existing diaspora is by far the strongest signal of a working corridor;
     visa access and the income gap do not improve the prediction on their own,
     so they carry small default weights and matter mainly for spotting new
     corridors.

Inputs:  World Bank Population estimates and projections (source 40) and WDI,
         Passport Index dataset (github.com/ilyankou/passport-index-dataset),
         data/raw/cache/undesa_parsed.csv (2024 stocks), data/raw/cepii_dyadic.csv,
         data/exports/corridor_potential.csv, data/processed/migration_flows.csv
Outputs: data/exports/labour_outlook.csv
         data/exports/labour_projection_series.csv
         data/exports/labour_pairs.csv
         data/exports/labour_top_pairs.csv
         data/exports/labour_meta.json
"""

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import stats

warnings.filterwarnings("ignore")

ROOT_DIR = str(Path(__file__).resolve().parents[1])
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data.loader import paths, load_conflict_deaths, load_geography_dyadic
from data.worldbank import cached_indicator, latest_value

CACHE_DIR = paths["CACHE_DIR"]
EXPORTS_DIR = paths["EXPORTS_DIR"]
PROCESSED_DIR = paths["PROCESSED_DIR"]

BASE_YEAR, MID_YEAR, LONG_YEAR = 2025, 2035, 2050
PASSPORT_URL = "https://raw.githubusercontent.com/ilyankou/passport-index-dataset/master/passport-index-tidy-iso3.csv"

# WHO Health Workforce Support and Safeguards List criteria (2023 edition)
SAFEGUARD_DENSITY = 49.0     # doctors + nurses + midwives per 10,000 people
SAFEGUARD_UHC = 55.0         # UHC service coverage index

# Active armed conflict: UCDP deaths per 100,000 residents in the latest year
CONFLICT_THRESHOLD = 10.0

# Default weights for the partnership score (the dashboard lets users change them)
DEFAULT_WEIGHTS = {"network": 0.35, "supply": 0.20, "readiness": 0.20, "access": 0.10, "incentive": 0.05, "untapped": 0.10}

# Default eligibility of a partner country (also switchable in the dashboard): labour to
# spare, no active war, institutions able to run an agreement, and a real income gap
DEFAULT_FILTERS = {"min_supply": 50, "min_readiness": 20, "exclude_conflict": True, "min_wage_ratio": 1.5}

# Short-stay visa access for the origin's passport at the destination. This is
# a proxy for openness between two countries, not a right to work.
VISA_SCORE = {"visa_free": 1.0, "on_arrival": 0.75, "eta": 0.75, "e_visa": 0.5, "required": 0.0, "no_admission": 0.0}


# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA
# ══════════════════════════════════════════════════════════════════════════════

def countries() -> list[str]:
    stock = pd.read_csv(os.path.join(CACHE_DIR, "undesa_parsed.csv"))
    return sorted(set(stock["origin_iso3"]) | set(stock["dest_iso3"]))


def stocks_2024() -> pd.DataFrame:
    s = pd.read_csv(os.path.join(CACHE_DIR, "undesa_parsed.csv"))
    s = s[s["origin_iso3"] != s["dest_iso3"]]
    return s.groupby(["origin_iso3", "dest_iso3"], as_index=False)["2024"].sum().rename(columns={"2024": "diaspora_2024"})


def passport_index() -> pd.DataFrame:
    """Visa requirement for each (passport, destination) pair, as a category."""
    path = os.path.join(CACHE_DIR, "passport_index.csv")
    if not os.path.exists(path):
        print("  Downloading Passport Index dataset...")
        r = requests.get(PASSPORT_URL, timeout=120)
        r.raise_for_status()
        with open(path, "w") as f:
            f.write(r.text)
    d = pd.read_csv(path).rename(columns={"Passport": "origin_iso3", "Destination": "dest_iso3", "Requirement": "raw"})
    raw = d["raw"].astype(str).str.strip().str.lower()
    days = pd.to_numeric(raw, errors="coerce")
    d["visa"] = np.select(
        [days > 0, raw == "visa free", raw == "visa on arrival", raw == "eta", raw == "e-visa",
         raw == "visa required", raw == "no admission"],
        ["visa_free", "visa_free", "on_arrival", "eta", "e_visa", "required", "no_admission"],
        default="",
    )
    d["visa_free_days"] = days.where(days > 0)
    d = d[d["visa"] != ""]
    return d[["origin_iso3", "dest_iso3", "visa", "visa_free_days"]]


def safeguard_status(density: pd.Series, uhc: pd.Series) -> np.ndarray:
    """
    'meets_criteria' when both WHO criteria hold (health-worker density and UHC
    coverage below their thresholds), 'below_criteria' when known and not met,
    'unknown' when either input is missing.
    """
    known = density.notna() & uhc.notna()
    meets = (density < SAFEGUARD_DENSITY) & (uhc < SAFEGUARD_UHC)
    return np.where(known, np.where(meets, "meets_criteria", "below_criteria"), "unknown")


def pct_rank(s: pd.Series) -> pd.Series:
    """Percentile rank 0–100 among non-missing values."""
    return s.rank(pct=True) * 100


# ══════════════════════════════════════════════════════════════════════════════
# 2. LABOUR OUTLOOK
# ══════════════════════════════════════════════════════════════════════════════

def labour_outlook(iso: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    wa = cached_indicator("working_age_projection", "SP.POP.1564.TO", "2000:2050", source=40)
    oadr = cached_indicator("old_age_dependency_projection", "SP.POP.DPND.OL", "2000:2050", source=40)
    youth = cached_indicator("youth_unemployment", "SL.UEM.1524.ZS", "2000:2025")
    phys = cached_indicator("physicians_per_1k", "SH.MED.PHYS.ZS", "2000:2025")
    nurses = cached_indicator("nurses_midwives_per_1k", "SH.MED.NUMW.P3", "2000:2025")
    # The UHC index moved out of WDI into Health Nutrition and Population Statistics (source 16)
    uhc = cached_indicator("uhc_service_coverage", "SH.UHC.SRVS.CV.XD", "2000:2025", source=16)
    wb_cache = os.path.join(CACHE_DIR, "worldbank")
    unemployment = pd.read_csv(os.path.join(wb_cache, "unemployment.csv"))
    gdp = pd.read_csv(os.path.join(wb_cache, "gdp_pc_ppp.csv"))
    population = pd.read_csv(os.path.join(wb_cache, "population.csv"))
    stability = pd.read_csv(os.path.join(wb_cache, "political_stability.csv"))
    effectiveness = pd.read_csv(os.path.join(wb_cache, "government_effectiveness.csv"))
    schooling = pd.read_csv(os.path.join(CACHE_DIR, "undp_education.csv"))

    wa = wa[wa["iso3"].isin(iso)]
    w = wa.pivot(index="iso3", columns="year", values="working_age_projection")
    o = oadr[oadr["iso3"].isin(iso)].pivot(index="iso3", columns="year", values="old_age_dependency_projection")

    out = pd.DataFrame(index=w.index)
    out[f"working_age_{BASE_YEAR}"] = w[BASE_YEAR]
    out[f"working_age_{MID_YEAR}"] = w[MID_YEAR]
    out[f"working_age_{LONG_YEAR}"] = w[LONG_YEAR]
    out["wa_change_2035"] = w[MID_YEAR] - w[BASE_YEAR]
    out["wa_change_2035_pct"] = out["wa_change_2035"] / w[BASE_YEAR] * 100
    out["wa_change_2050_pct"] = (w[LONG_YEAR] - w[BASE_YEAR]) / w[BASE_YEAR] * 100
    out[f"old_age_dependency_{BASE_YEAR}"] = o.get(BASE_YEAR)
    out[f"old_age_dependency_{MID_YEAR}"] = o.get(MID_YEAR)
    out["unemployment"] = latest_value(unemployment, "unemployment", 2019, 2025)
    out["youth_unemployment"] = latest_value(youth, "youth_unemployment", 2019, 2025)
    out["gdp_pc_ppp"] = latest_value(gdp, "gdp_pc_ppp", 2019, 2025)
    out["political_stability"] = latest_value(stability, "political_stability", 2019, 2025)
    out["government_effectiveness"] = latest_value(effectiveness, "government_effectiveness", 2019, 2025)
    out["mean_years_schooling"] = latest_value(schooling, "education_index", 2015, 2024)
    deaths = load_conflict_deaths()
    deaths = deaths[deaths["year"] <= 2024]
    latest_deaths = deaths[deaths["year"] == deaths["year"].max()].set_index("iso3")["conflict_deaths"]

    # Emigration propensity: people born here living abroad (UN DESA 2024)
    s = stocks_2024()
    emigrants = s.groupby("origin_iso3")["diaspora_2024"].sum()
    pop = latest_value(population, "population", 2022, 2025)
    out["emigrants_2024"] = emigrants.reindex(out.index)
    immigrants = s.groupby("dest_iso3")["diaspora_2024"].sum()
    out["immigrant_share"] = immigrants.reindex(out.index) / pop.reindex(out.index) * 100
    out["emigrant_rate"] = out["emigrants_2024"] / (pop.reindex(out.index) + out["emigrants_2024"]) * 100
    out["conflict_deaths_per_100k"] = latest_deaths.reindex(out.index).fillna(0) / pop.reindex(out.index) * 1e5
    out["active_conflict"] = out["conflict_deaths_per_100k"] >= CONFLICT_THRESHOLD

    # Health workforce: density per 10,000 and UHC coverage, latest since 2013 / 2015
    density = (latest_value(phys, "physicians_per_1k", 2013) + latest_value(nurses, "nurses_midwives_per_1k", 2013)) * 10
    out["health_workers_per_10k"] = density.reindex(out.index)
    out["uhc_index"] = latest_value(uhc, "uhc_service_coverage", 2015).reindex(out.index)
    out["health_safeguard"] = safeguard_status(out["health_workers_per_10k"], out["uhc_index"])

    # Labour need: shrinking working-age population, ageing, tight labour market
    out["need_index"] = (
        0.5 * pct_rank(-out["wa_change_2035_pct"])
        + 0.3 * pct_rank(out[f"old_age_dependency_{MID_YEAR}"])
        + 0.2 * pct_rank(-out["unemployment"]).fillna(50)
    )
    # Labour demand as seen by workers looking abroad: demographic need plus an economy's
    # existing reliance on migrant workers
    out["demand_index"] = 0.6 * out["need_index"] + 0.4 * pct_rank(out["immigrant_share"]).fillna(50)
    # Labour supply: growing working-age population, in absolute and relative terms, and idle youth
    growth_abs = np.log1p(out["wa_change_2035"].clip(lower=0))
    out["supply_index"] = (
        0.4 * pct_rank(out["wa_change_2035_pct"])
        + 0.3 * pct_rank(growth_abs)
        + 0.3 * pct_rank(out["youth_unemployment"]).fillna(50)
    )
    # Partner readiness: institutions able to run a recruitment agreement, and schooling
    out["readiness_index"] = (
        0.35 * pct_rank(out["government_effectiveness"]).fillna(50)
        + 0.35 * pct_rank(out["political_stability"]).fillna(50)
        + 0.30 * pct_rank(out["mean_years_schooling"]).fillna(50)
    )
    out["workforce_trend"] = np.select(
        [out["wa_change_2035_pct"] < 0, out["wa_change_2035_pct"] >= 10],
        ["shrinking", "fast_growing"],
        default="stable_or_slow",
    )
    out = out.reset_index().rename(columns={"index": "iso3"})

    series = wa[wa["year"].isin(range(2000, 2051, 5))].rename(columns={"working_age_projection": "working_age"})
    return out, series


# ══════════════════════════════════════════════════════════════════════════════
# 3. PAIR FEASIBILITY
# ══════════════════════════════════════════════════════════════════════════════

def pair_table(outlook: pd.DataFrame) -> pd.DataFrame:
    iso = outlook["iso3"].tolist()
    pairs = pd.MultiIndex.from_product([iso, iso], names=["dest_iso3", "origin_iso3"]).to_frame(index=False)
    pairs = pairs[pairs["dest_iso3"] != pairs["origin_iso3"]]

    pairs = pairs.merge(stocks_2024(), on=["origin_iso3", "dest_iso3"], how="left")
    pairs["diaspora_2024"] = pairs["diaspora_2024"].fillna(0)

    geo = load_geography_dyadic()[["origin_iso3", "dest_iso3", "dist_km", "contig", "comlang_off", "comlang_ethno", "colony"]]
    pairs = pairs.merge(geo, on=["origin_iso3", "dest_iso3"], how="left")

    pairs = pairs.merge(passport_index(), on=["origin_iso3", "dest_iso3"], how="left")

    gdp = outlook.set_index("iso3")["gdp_pc_ppp"]
    pairs["wage_ratio"] = pairs["dest_iso3"].map(gdp) / pairs["origin_iso3"].map(gdp)

    gaps = pd.read_csv(os.path.join(EXPORTS_DIR, "corridor_potential.csv"))[["origin_iso3", "dest_iso3", "ratio", "expected"]]
    pairs = pairs.merge(gaps, on=["origin_iso3", "dest_iso3"], how="left")

    flows = pd.read_csv(os.path.join(PROCESSED_DIR, "migration_flows.csv"))
    last = flows[flows["period_start"] == flows["period_start"].max()]
    pairs = pairs.merge(last[["origin_iso3", "dest_iso3", "flow"]].rename(columns={"flow": "flow_2015_20"}),
                        on=["origin_iso3", "dest_iso3"], how="left")
    pairs["flow_2015_20"] = pairs["flow_2015_20"].fillna(0)

    # Components on a 0–1 scale
    pairs["network"] = (np.log1p(pairs["diaspora_2024"]) / np.log1p(1_000_000)).clip(0, 1)
    dist_score = ((np.log(15_000) - np.log(pairs["dist_km"].clip(lower=1))) / (np.log(15_000) - np.log(300))).clip(0, 1)
    language = pairs[["comlang_off", "comlang_ethno"]].max(axis=1).fillna(0)
    visa_score = pairs["visa"].map(VISA_SCORE)
    pairs["access"] = (0.5 * visa_score.fillna(0.25) + 0.25 * language + 0.25 * dist_score.fillna(0)).clip(0, 1)
    pairs["incentive"] = (np.log(pairs["wage_ratio"]) / np.log(8)).clip(0, 1).fillna(0)
    pairs["untapped"] = (1 - pairs["ratio"]).clip(0, 1).fillna(0)
    return pairs


def validate(pairs: pd.DataFrame) -> dict:
    """
    Rank each destination's origins by the pair signals and compare with where
    people actually came from in 2015–2020. Destinations with at least 15
    origin countries recorded in the flow data are scored.
    """
    pairs = pairs.copy()
    pairs["feasibility"] = pairs[["network", "access", "incentive"]].mean(axis=1)
    rows = []
    has_score = "score" in pairs.columns
    for d, g in pairs.groupby("dest_iso3"):
        if (g["flow_2015_20"] > 0).sum() < 15:
            continue
        actual = g["flow_2015_20"].to_numpy()
        top_actual = set(np.argsort(-actual)[:10])
        rec = {"dest": d}
        signals = [("feasibility", "feasibility"), ("network_only", "network"), ("access_only", "access")]
        if has_score:
            signals.append(("default_score", "score"))
        for name, col in signals:
            score = g[col].to_numpy()
            rec[f"rho_{name}"] = stats.spearmanr(score, actual).correlation
            rec[f"top10_{name}"] = len(top_actual & set(np.argsort(-score)[:10])) / 10
        rows.append(rec)
    v = pd.DataFrame(rows)
    return {
        "destinations": int(len(v)),
        **{c: float(v[c].median()) for c in v.columns if c != "dest"},
    }


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("PHASE 11: LABOUR MOBILITY PARTNERSHIPS")
    print("=" * 70)

    print("\n[1/4] Labour outlook (World Bank projections to 2050)...")
    outlook, series = labour_outlook(countries())
    outlook.round(4).to_csv(os.path.join(EXPORTS_DIR, "labour_outlook.csv"), index=False)
    series.to_csv(os.path.join(EXPORTS_DIR, "labour_projection_series.csv"), index=False)
    shrink = outlook[outlook["wa_change_2035"] < 0]
    grow = outlook[outlook["wa_change_2035"] > 0]
    print(f"  {len(outlook)} countries; {len(shrink)} with a shrinking working-age population by 2035 "
          f"({shrink['wa_change_2035'].sum() / 1e6:+.1f}M), {len(grow)} growing ({grow['wa_change_2035'].sum() / 1e6:+.1f}M)")
    cols = ["iso3", "wa_change_2035_pct", f"old_age_dependency_{MID_YEAR}", "need_index", "supply_index"]
    print("  Highest labour need:\n" + outlook.nlargest(8, "need_index")[cols].round(1).to_string(index=False))
    print("  Highest labour supply:\n" + outlook.nlargest(8, "supply_index")[cols].round(1).to_string(index=False))
    n_safe = int((outlook["health_safeguard"] == "meets_criteria").sum())
    print(f"  Health-worker safeguard criteria met by {n_safe} countries "
          f"({int((outlook['health_safeguard'] == 'unknown').sum())} unknown); WHO's 2023 list has 55")

    print("\n[2/4] Pair feasibility for every country pair...")
    pairs = pair_table(outlook)
    out = pairs[["dest_iso3", "origin_iso3", "visa"]].copy()
    # Whole numbers and two-decimal scores keep this 46k-row table small
    for col in ("diaspora_2024", "flow_2015_20", "dist_km", "visa_free_days"):
        out[col] = pairs[col].round(0).astype("Int64")
    out["contig"] = pairs["contig"].fillna(0).astype(int)
    out["comlang"] = pairs[["comlang_off", "comlang_ethno"]].max(axis=1).fillna(0).astype(int)
    out["colony"] = pairs["colony"].fillna(0).astype(int)
    for col in ("wage_ratio", "ratio", "network", "access", "incentive", "untapped"):
        out[col] = pairs[col].round(2)
    out.to_csv(os.path.join(EXPORTS_DIR, "labour_pairs.csv"), index=False)
    print(f"  ✓ labour_pairs.csv: {len(out):,} pairs; visa data for {out['visa'].notna().mean():.0%}")

    print("\n[3/4] Default partnership score and validation against 2015–2020 flows...")
    o = outlook.set_index("iso3")
    pairs["need"] = pairs["dest_iso3"].map(o["need_index"]) / 100
    pairs["supply"] = pairs["origin_iso3"].map(o["supply_index"]) / 100
    pairs["readiness"] = pairs["origin_iso3"].map(o["readiness_index"]) / 100
    weights = DEFAULT_WEIGHTS
    pairs["score"] = sum(pairs[k].fillna(0) * w for k, w in weights.items()) * 100
    v = validate(pairs)
    print(f"  {v['destinations']} destinations. Median rank correlation with actual origins: "
          f"existing diaspora {v['rho_network_only']:.2f}, access {v['rho_access_only']:.2f}, "
          f"diaspora+access+income {v['rho_feasibility']:.2f}, default score {v['rho_default_score']:.2f}; "
          f"top-10 overlap (default) {v['top10_default_score']:.0%}")

    print("\n[4/4] Highest-potential partnerships (default weights and eligibility)...")
    f = DEFAULT_FILTERS
    pairs["origin_conflict"] = pairs["origin_iso3"].map(o["active_conflict"]).fillna(False)
    eligible = (
        (pairs["supply"] * 100 >= f["min_supply"])
        & (pairs["readiness"] * 100 >= f["min_readiness"])
        & ~(pairs["origin_conflict"] & f["exclude_conflict"])
        & (pairs["wage_ratio"] >= f["min_wage_ratio"])
    )
    top = pairs[eligible & (pairs["need"] >= 0.7)].copy()
    top["origin_safeguard"] = top["origin_iso3"].map(o["health_safeguard"])
    top = top.sort_values("score", ascending=False).groupby("dest_iso3").head(5)
    top = top.sort_values(["need", "score"], ascending=False).head(120)
    top[["dest_iso3", "origin_iso3", "score", "need", "supply", "readiness", "network", "access", "incentive",
         "untapped", "diaspora_2024", "visa", "origin_safeguard"]].round(3).to_csv(
        os.path.join(EXPORTS_DIR, "labour_top_pairs.csv"), index=False)
    for d in ["DEU", "JPN", "KOR", "ITA", "CAN", "GBR", "SAU"]:
        sub = pairs[(pairs["dest_iso3"] == d) & eligible].nlargest(6, "score")
        print(f"  {d}: " + ", ".join(f"{r.origin_iso3} {r.score:.0f}" for r in sub.itertuples()))

    meta = {
        "base_year": BASE_YEAR, "mid_year": MID_YEAR, "long_year": LONG_YEAR,
        "countries": int(len(outlook)),
        "shrinking": {"countries": int(len(shrink)), "change": float(shrink["wa_change_2035"].sum())},
        "growing": {"countries": int(len(grow)), "change": float(grow["wa_change_2035"].sum())},
        "health_safeguard": {"meets_criteria": n_safe, "density_threshold": SAFEGUARD_DENSITY,
                             "uhc_threshold": SAFEGUARD_UHC, "official_2023_count": 55},
        "active_conflict": {"threshold_deaths_per_100k": CONFLICT_THRESHOLD,
                            "countries": int(outlook["active_conflict"].sum())},
        "default_weights": weights,
        "default_filters": DEFAULT_FILTERS,
        "validation": v,
        "visa_source": "Passport Index dataset (ilyankou/passport-index-dataset, MIT)",
    }
    with open(os.path.join(EXPORTS_DIR, "labour_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 70)
    print("PHASE 11 COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
