"""
Phase 10: Displacement Early Warning
=====================================
Nodes and Nations: A Complex Network Study of Global Migration

How many people will be newly displaced across borders from each country next
year, and which host countries will receive them?

The first question is the one the Danish Refugee Council's Foresight model
answers for humanitarian planning. This step builds an open, back-tested
equivalent for cross-border displacement and chains it with the destination
model from step 08, so a forecast of *how many* becomes a forecast of *where*.

Target:   new cross-border displacement from origin o in year t+1,
          max(0, D[o,t+1] − D[o,t]), where D is UNHCR refugees + asylum seekers
          + others in need of international protection abroad.
Features (known at the end of year t):
          displacement level and trend; UCDP conflict deaths, their change and
          deaths in neighbouring countries; IDMC new internal displacement by
          conflict and by disasters; political stability, government
          effectiveness, GDP growth, inflation, income, population, youth share.
Models:   volume = average of a gradient-boosting model with Poisson loss and
          persistence ("same as last year"); persistence is a strong forecast
          of next year's volume, and the blend ranks origins better than either
          alone. Surge = gradient-boosting classifier for ≥ 50,000 newly
          displaced, which is where the indicators add most.
Back-test: rolling origin. For each year T from 2012 to 2023 the models are
          trained on targets up to T and forecast T+1, compared with
          persistence.

Inputs:  data/raw/cache/unhcr_bilateral.csv (step 08), data/raw/cache/worldbank/,
         data/raw/cache/owid/ (UCDP), data/raw/cepii_dyadic.csv,
         data/exports/displacement_shares.csv (step 08)
Outputs: data/exports/early_warning_forecast.csv   next-year forecast per origin
         data/exports/early_warning_history.csv    displacement history for the watchlist
         data/exports/early_warning_backtest.csv   accuracy by year, model vs persistence
         data/exports/early_warning_importance.csv
         data/exports/host_outlook.csv             expected new arrivals per host
         data/exports/early_warning_meta.json
"""

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT_DIR = str(Path(__file__).resolve().parents[1])
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data.loader import paths, load_conflict_deaths, load_geography_dyadic, load_migration_long

CACHE_DIR = paths["CACHE_DIR"]
EXPORTS_DIR = paths["EXPORTS_DIR"]

FIRST_YEAR, LAST_YEAR = 2000, 2024          # UNHCR origin × host coverage
BACKTEST_YEARS = list(range(2012, 2024))     # forecast years are T+1 = 2013 … 2024
SURGE = 50_000
REG_PARAMS = dict(learning_rate=0.05, max_iter=400, max_leaf_nodes=15, min_samples_leaf=20,
                  l2_regularization=1.0, random_state=42)
CLF_PARAMS = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=20,
                  l2_regularization=1.0, random_state=42)

FEATURES = {
    "log_displaced": "Displaced abroad (log)",
    "log_new": "Newly displaced this year (log)",
    "displaced_growth": "Growth in displaced abroad",
    "displaced_per_1k": "Displaced abroad per 1,000",
    "log_deaths": "Conflict deaths (log)",
    "deaths_change": "Change in conflict deaths (log)",
    "deaths_per_100k": "Conflict deaths per 100,000",
    "log_neighbour_deaths": "Conflict deaths in neighbouring countries (log)",
    "log_idp_conflict": "New internal displacement, conflict (log)",
    "log_idp_disaster": "New internal displacement, disasters (log)",
    "political_stability": "Political stability",
    "government_effectiveness": "Government effectiveness",
    "gdp_growth": "GDP growth",
    "log_inflation": "Inflation (log)",
    "log_gdp_ppp": "GDP per capita, PPP (log)",
    "log_pop": "Population (log)",
    "youth_share": "Population under 15",
}
WB_SERIES = ["population", "political_stability", "government_effectiveness", "gdp_growth", "inflation",
             "gdp_pc_ppp", "youth_share", "idp_new_conflict", "idp_new_disaster"]


# ══════════════════════════════════════════════════════════════════════════════
# 1. PANEL
# ══════════════════════════════════════════════════════════════════════════════

def build_panel() -> pd.DataFrame:
    migration = load_migration_long()
    countries = sorted(set(migration["origin_iso3"]) | set(migration["dest_iso3"]))
    years = range(FIRST_YEAR - 2, LAST_YEAR + 1)
    grid = pd.MultiIndex.from_product([countries, years], names=["iso3", "year"])

    unhcr = pd.read_csv(os.path.join(CACHE_DIR, "unhcr_bilateral.csv"))
    displaced = unhcr.groupby(["origin_iso3", "year"])["displaced"].sum()
    displaced.index.names = ["iso3", "year"]
    p = pd.DataFrame(index=grid)
    p["displaced"] = displaced.reindex(grid).fillna(0.0)
    p.loc[p.index.get_level_values("year") < FIRST_YEAR, "displaced"] = np.nan

    for name in WB_SERIES:
        s = pd.read_csv(os.path.join(CACHE_DIR, "worldbank", f"{name}.csv")).set_index(["iso3", "year"])[name]
        p[name] = s.reindex(grid)
    p = p.reset_index().sort_values(["iso3", "year"])
    # Slow-moving series are carried forward over gaps; IDMC's latest year (2023)
    # is carried into 2024 so the final forecast has current information.
    for c in ["population", "political_stability", "government_effectiveness", "gdp_pc_ppp", "youth_share"]:
        p[c] = p.groupby("iso3")[c].transform(lambda x: x.ffill().bfill())
    for c in ["idp_new_conflict", "idp_new_disaster"]:
        p[c] = p.groupby("iso3")[c].transform(lambda x: x.ffill(limit=1))
        # IDMC lists countries with recorded displacement; from 2009 on, absence means none
        p.loc[(p["year"] >= 2009) & p[c].isna(), c] = 0.0

    deaths = load_conflict_deaths().set_index(["iso3", "year"])["conflict_deaths"]
    p["deaths"] = deaths.reindex(pd.MultiIndex.from_frame(p[["iso3", "year"]])).fillna(0.0).to_numpy()

    # Conflict in countries sharing a land border
    geo = load_geography_dyadic()
    nb = geo[geo["contig"] == 1][["origin_iso3", "dest_iso3"]].rename(columns={"origin_iso3": "iso3", "dest_iso3": "nb"})
    nd = nb.merge(p[["iso3", "year", "deaths"]].rename(columns={"iso3": "nb", "deaths": "nb_deaths"}), on="nb")
    nd = nd.groupby(["iso3", "year"])["nb_deaths"].sum()
    p["neighbour_deaths"] = nd.reindex(pd.MultiIndex.from_frame(p[["iso3", "year"]])).fillna(0.0).to_numpy()

    g = p.groupby("iso3")
    p["displaced_prev"] = g["displaced"].shift(1)
    p["new"] = (p["displaced"] - p["displaced_prev"]).clip(lower=0)
    p["deaths_prev"] = g["deaths"].shift(1)
    p["target_new"] = g["new"].shift(-1)            # new displacement next year

    p["log_displaced"] = np.log1p(p["displaced"])
    p["log_new"] = np.log1p(p["new"])
    p["displaced_growth"] = np.log1p(p["displaced"]) - np.log1p(p["displaced_prev"])
    p["displaced_per_1k"] = p["displaced"] / p["population"] * 1000
    p["log_deaths"] = np.log1p(p["deaths"])
    p["deaths_change"] = np.log1p(p["deaths"]) - np.log1p(p["deaths_prev"])
    p["deaths_per_100k"] = p["deaths"] / p["population"] * 1e5
    p["log_neighbour_deaths"] = np.log1p(p["neighbour_deaths"])
    p["log_idp_conflict"] = np.log1p(p["idp_new_conflict"])
    p["log_idp_disaster"] = np.log1p(p["idp_new_disaster"])
    p["log_inflation"] = np.sign(p["inflation"]) * np.log1p(p["inflation"].abs())
    p["log_gdp_ppp"] = np.log(p["gdp_pc_ppp"])
    p["log_pop"] = np.log(p["population"])

    p = p[(p["year"] >= FIRST_YEAR + 1) & p["population"].notna()]
    return p


# ══════════════════════════════════════════════════════════════════════════════
# 2. MODELS AND BACK-TEST
# ══════════════════════════════════════════════════════════════════════════════

def fit(train: pd.DataFrame):
    X = train[list(FEATURES)]
    # Poisson loss predicts the expected count, so totals stay on the right scale
    reg = HistGradientBoostingRegressor(loss="poisson", **REG_PARAMS).fit(X, train["target_new"])
    clf = HistGradientBoostingClassifier(**CLF_PARAMS).fit(X, (train["target_new"] >= SURGE).astype(int))
    return reg, clf


def forecast_volume(reg, frame: pd.DataFrame) -> np.ndarray:
    """Average of the model and persistence (this year's new displacement)."""
    model = reg.predict(frame[list(FEATURES)]).clip(min=0)
    return 0.5 * model + 0.5 * frame["new"].fillna(0).to_numpy()


def top_k_recall(actual: np.ndarray, pred: np.ndarray, k: int = 10) -> float:
    top_a = set(np.argsort(-actual)[:k])
    top_p = set(np.argsort(-pred)[:k])
    return len(top_a & top_p) / k


def backtest(panel: pd.DataFrame):
    rows, detail = [], []
    probs, outcomes, current = [], [], []
    watch_hits = {"model": 0, "persistence": 0}
    n_onsets = 0
    for T in BACKTEST_YEARS:
        train = panel[(panel["year"] < T) & panel["target_new"].notna()]
        test = panel[(panel["year"] == T) & panel["target_new"].notna()]
        reg, clf = fit(train)
        pred = forecast_volume(reg, test)
        prob = clf.predict_proba(test[list(FEATURES)])[:, 1]
        actual = test["target_new"].to_numpy()
        persist = test["new"].fillna(0).to_numpy()
        # Surges that start from calm: the cases an early warning exists for
        onset = np.where((actual >= SURGE) & (persist < SURGE))[0]
        n_onsets += len(onset)
        for name, score in (("model", prob), ("persistence", persist)):
            watch = set(np.argsort(-score)[:15])
            watch_hits[name] += sum(i in watch for i in onset)
        for method, p in (("model", pred), ("persistence", persist)):
            rows.append({
                "forecast_year": T + 1,
                "method": method,
                "spearman": stats.spearmanr(p, actual).correlation,
                "top10_recall": top_k_recall(actual, p),
                "total_predicted": float(p.sum()),
                "total_actual": float(actual.sum()),
            })
        probs.extend(prob)
        outcomes.extend((actual >= SURGE).astype(int))
        current.extend(persist)
        top = np.argsort(-np.maximum(actual, pred))[:12]
        for i in top:
            detail.append({"forecast_year": T + 1, "iso3": test["iso3"].iloc[i], "actual": actual[i],
                           "predicted": pred[i], "surge_probability": prob[i]})
        print(f"  {T + 1}: top-10 recall {rows[-2]['top10_recall']:.0%} (persistence {rows[-1]['top10_recall']:.0%}), "
              f"rank ρ {rows[-2]['spearman']:.2f}, total {actual.sum() / 1e6:.2f}M actual vs {pred.sum() / 1e6:.2f}M forecast")
    bt = pd.DataFrame(rows)
    probs, outcomes, current = map(np.array, (probs, outcomes, current))
    calm = current < SURGE
    surge = {
        "auc_model": float(roc_auc_score(outcomes, probs)),
        "auc_persistence": float(roc_auc_score(outcomes, current)),
        "auc_model_from_calm": float(roc_auc_score(outcomes[calm], probs[calm])),
        "auc_persistence_from_calm": float(roc_auc_score(outcomes[calm], current[calm])),
        "onset_surges": int(n_onsets),
        "onsets_in_top15_model": int(watch_hits["model"]),
        "onsets_in_top15_persistence": int(watch_hits["persistence"]),
    }
    return bt, pd.DataFrame(detail), surge


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("PHASE 10: DISPLACEMENT EARLY WARNING")
    print("=" * 70)

    print("\n[1/4] Building origin-year panel...")
    panel = build_panel()
    trainable = panel[panel["target_new"].notna()]
    print(f"  {len(trainable):,} origin-years with a known next-year outcome, "
          f"{int((trainable['target_new'] >= SURGE).sum())} surges (≥ {SURGE:,})")

    print("\n[2/4] Rolling back-test...")
    bt, detail, surge = backtest(panel)
    bt.to_csv(os.path.join(EXPORTS_DIR, "early_warning_backtest.csv"), index=False)
    detail.to_csv(os.path.join(EXPORTS_DIR, "early_warning_backtest_detail.csv"), index=False)
    summary = bt.groupby("method")[["spearman", "top10_recall"]].mean()
    print(summary.round(3).to_string())
    print(f"  Surge AUC: model {surge['auc_model']:.3f} vs persistence {surge['auc_persistence']:.3f}; "
          f"from calm {surge['auc_model_from_calm']:.3f} vs {surge['auc_persistence_from_calm']:.3f}")
    print(f"  Onset surges in a 15-country watchlist: model {surge['onsets_in_top15_model']}/{surge['onset_surges']}, "
          f"persistence {surge['onsets_in_top15_persistence']}/{surge['onset_surges']}")

    print("\n[3/4] Fitting on all years and forecasting the next year...")
    reg, clf = fit(trainable)
    latest = panel[panel["year"] == LAST_YEAR].copy()
    latest["predicted_new"] = forecast_volume(reg, latest)
    latest["surge_probability"] = clf.predict_proba(latest[list(FEATURES)])[:, 1]
    fc = latest[["iso3", "displaced", "new", "deaths", "deaths_prev", "neighbour_deaths", "idp_new_conflict",
                 "idp_new_disaster", "political_stability", "population", "predicted_new", "surge_probability"]]
    fc = fc.rename(columns={"displaced": f"displaced_{LAST_YEAR}", "new": f"new_{LAST_YEAR}",
                            "deaths": f"deaths_{LAST_YEAR}", "deaths_prev": f"deaths_{LAST_YEAR - 1}"})
    fc = fc.sort_values("predicted_new", ascending=False)
    fc.to_csv(os.path.join(EXPORTS_DIR, "early_warning_forecast.csv"), index=False)
    print(fc.head(12)[["iso3", f"displaced_{LAST_YEAR}", f"new_{LAST_YEAR}", "predicted_new", "surge_probability"]]
          .round(2).to_string(index=False))

    watch = fc.head(40)["iso3"]
    hist = panel[panel["iso3"].isin(watch) & (panel["year"] >= LAST_YEAR - 14)][["iso3", "year", "displaced", "deaths"]]
    hist.to_csv(os.path.join(EXPORTS_DIR, "early_warning_history.csv"), index=False)

    sample = trainable.sample(min(3000, len(trainable)), random_state=42)
    # Importance for the surge classifier: the part of the system the indicators drive
    pi = permutation_importance(clf, sample[list(FEATURES)], (sample["target_new"] >= SURGE).astype(int),
                                scoring="roc_auc", n_repeats=5, random_state=42, n_jobs=4)
    imp = pd.DataFrame({"feature": list(FEATURES), "label": list(FEATURES.values()), "importance": pi.importances_mean})
    imp.sort_values("importance", ascending=False).to_csv(os.path.join(EXPORTS_DIR, "early_warning_importance.csv"), index=False)

    print("\n[4/4] Host outlook: forecast new displacement × destination shares (step 08)...")
    shares = pd.read_csv(os.path.join(EXPORTS_DIR, "displacement_shares.csv"))
    flows = shares.merge(fc[["iso3", "predicted_new"]].rename(columns={"iso3": "origin_iso3"}), on="origin_iso3")
    flows["arrivals"] = flows["share"] * flows["predicted_new"]
    flows = flows[flows["arrivals"] >= 1]
    host = flows.groupby("dest_iso3").agg(expected_arrivals=("arrivals", "sum"), population=("dest_population", "first"))
    host["per_1k"] = host["expected_arrivals"] / host["population"] * 1000
    top_origins = (flows.sort_values("arrivals", ascending=False).groupby("dest_iso3")
                   .apply(lambda g: ";".join(f"{o}:{a:.0f}" for o, a in zip(g["origin_iso3"].head(3), g["arrivals"].head(3)))))
    host["main_origins"] = top_origins
    host = host.reset_index().sort_values("expected_arrivals", ascending=False)
    host = host[host["expected_arrivals"] >= 100]
    host.round(3).to_csv(os.path.join(EXPORTS_DIR, "host_outlook.csv"), index=False)
    print(host.head(10)[["dest_iso3", "expected_arrivals", "per_1k", "main_origins"]].round(2).to_string(index=False))

    meta = {
        "forecast_year": LAST_YEAR + 1,
        "trained_on": f"targets {FIRST_YEAR + 2}–{LAST_YEAR}",
        "surge_threshold": SURGE,
        "backtest_years": f"{BACKTEST_YEARS[0] + 1}–{BACKTEST_YEARS[-1] + 1}",
        "backtest_mean": summary.reset_index().to_dict(orient="records"),
        "surge": surge,
        "total_forecast": float(fc["predicted_new"].sum()),
        "features": FEATURES,
        "target": "new cross-border displacement: increase in UNHCR refugees + asylum seekers + others in need of international protection abroad",
    }
    with open(os.path.join(EXPORTS_DIR, "early_warning_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 70)
    print("PHASE 10 COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
