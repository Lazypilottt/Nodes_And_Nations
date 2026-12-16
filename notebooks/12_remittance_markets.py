"""
Phase 12: Remittance & Diaspora Markets
========================================
Nodes and Nations: A Complex Network Study of Global Migration

Migrants send more money home than all foreign aid combined, and a slice of
every transfer goes to fees. The UN target (SDG 10.c) is to cut the cost of a
remittance to 3% by 2030. Regulators need to know where fees hurt most;
remittance companies and banks need to know where the market is and how fast
the diaspora behind it is growing.

For every corridor (host country → home country) this step estimates:

  * annual remittances: each home country's reported inflow (World Bank,
    latest year) split across the countries where its emigrants live, in
    proportion to the number of migrants × the host's income per head (PPP),
    the allocation method behind the World Bank / KNOMAD bilateral matrix
    (Ratha & Shaw, 2007);
  * the cost of sending: World Bank average cost of sending money *to* the
    home country and *from* the host country (Remittance Prices Worldwide,
    2021–2023), averaged where both exist;
  * fees paid, and the savings if the cost fell to the 3% target. Because the
    country averages in WDI are lower than the World Bank's headline global
    average for a $200 transfer (6.49% in Q1 2025), totals are also reported
    at that benchmark and at the $500 benchmark (4.3%), as a range;
  * the diaspora behind it: migrants in 2015, 2020 and 2024 (UN DESA) and
    their growth.

Validation: the implied total paid out by each host country is compared with
the outflows it reports to the World Bank.

All corridor values are estimates; corridor-level prices vary by provider and
channel (cash, bank, mobile) and are not published openly.

Inputs:  World Bank WDI (BX.TRF.PWKR.CD.DT, BM.TRF.PWKR.CD.DT, SI.RMT.COST.IB.ZS,
         SI.RMT.COST.OB.ZS, NY.GDP.PCAP.PP.KD), data/raw/cache/undesa_parsed.csv
Outputs: data/exports/diaspora_markets.csv      corridor-level market table
         data/exports/remittance_countries.csv  country-level totals
         data/exports/remittance_meta.json
"""

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

ROOT_DIR = str(Path(__file__).resolve().parents[1])
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data.loader import paths
from data.worldbank import cached_indicator, latest_value

CACHE_DIR = paths["CACHE_DIR"]
EXPORTS_DIR = paths["EXPORTS_DIR"]

SDG_TARGET = 3.0              # % cost of a remittance, SDG 10.c
# Benchmarks for the fee range: RPW global average for a $200 transfer (Q1 2025,
# remittanceprices.worldbank.org) and the $500 average reported by the FSB for 2025
BENCHMARKS = {"usd200_global_average": 6.49, "usd500_global_average": 4.3}
COST_YEARS = (2021, 2023)     # average the latest published years of country-level cost
MIN_MIGRANTS = 500            # corridors kept in the market table


def allocate(stocks: pd.DataFrame, received: pd.Series, host_income: pd.Series) -> pd.DataFrame:
    """
    Split each home country's remittance inflow across host countries in
    proportion to migrants × host income per head. Returns the stock frame
    with `remit_usd` added; home countries without a reported inflow get NaN.
    """
    s = stocks.copy()
    income = s["host_iso3"].map(host_income)
    s["weight"] = s["migrants_2024"] * income.fillna(income.median())
    total = s.groupby("home_iso3")["weight"].transform("sum")
    s["remit_usd"] = s["weight"] / total * s["home_iso3"].map(received)
    return s.drop(columns="weight")


def corridor_cost(home: pd.Series, host: pd.Series, cost_to: pd.Series, cost_from: pd.Series, fallback: float):
    """Average of the cost of sending to the home country and from the host country, where known."""
    to = home.map(cost_to)
    frm = host.map(cost_from)
    cost = pd.concat([to, frm], axis=1).mean(axis=1)
    basis = np.select(
        [to.notna() & frm.notna(), to.notna(), frm.notna()],
        ["both", "receiving", "sending"],
        default="global",
    )
    return cost.fillna(fallback), basis


def main():
    print("=" * 70)
    print("PHASE 12: REMITTANCE & DIASPORA MARKETS")
    print("=" * 70)

    print("\n[1/4] Loading World Bank remittance and cost data...")
    received_raw = cached_indicator("remittances_received_usd", "BX.TRF.PWKR.CD.DT", "2000:2025")
    paid_raw = cached_indicator("remittances_paid_usd", "BM.TRF.PWKR.CD.DT", "2000:2025")
    cost_to_raw = cached_indicator("remittance_cost_to_country", "SI.RMT.COST.IB.ZS", "2011:2025")
    cost_from_raw = cached_indicator("remittance_cost_from_country", "SI.RMT.COST.OB.ZS", "2011:2025")
    gdp = pd.read_csv(os.path.join(CACHE_DIR, "worldbank", "gdp_pc_ppp.csv"))
    remit_gdp = pd.read_csv(os.path.join(CACHE_DIR, "worldbank", "remittances_gdp.csv"))

    stock = pd.read_csv(os.path.join(CACHE_DIR, "undesa_parsed.csv"))
    stock = stock[stock["origin_iso3"] != stock["dest_iso3"]]
    stock = (stock.groupby(["origin_iso3", "dest_iso3"], as_index=False)[["2015", "2020", "2024"]].sum()
             .rename(columns={"origin_iso3": "home_iso3", "dest_iso3": "host_iso3",
                              "2015": "migrants_2015", "2020": "migrants_2020", "2024": "migrants_2024"}))
    stock = stock[stock["migrants_2024"] > 0]
    countries = set(stock["home_iso3"]) | set(stock["host_iso3"])

    received = latest_value(received_raw, "remittances_received_usd", 2021, 2024)
    received = received[received.index.isin(countries)]
    paid = latest_value(paid_raw, "remittances_paid_usd", 2021, 2024)
    paid = paid[paid.index.isin(countries)]
    year_used = int(received_raw[received_raw["iso3"].isin(countries) & received_raw["year"].le(2024)]["year"].max())

    def mean_cost(df, name):
        d = df[df["year"].between(*COST_YEARS) & df["iso3"].isin(countries)]
        # Negative or near-zero averages (e.g. Malawi −49.7% in 2023) come from
        # exchange-rate gaps, not real prices: treat them as missing
        d = d[d[name].between(0.5, 30)]
        return d.groupby("iso3")[name].mean()

    cost_to = mean_cost(cost_to_raw, "remittance_cost_to_country")
    cost_from = mean_cost(cost_from_raw, "remittance_cost_from_country")
    fallback = float(cost_to.median())
    print(f"  Inflows for {len(received)} countries ({year_used}), outflows for {len(paid)}; "
          f"cost to {len(cost_to)} and from {len(cost_from)} countries (median {fallback:.1f}%)")

    print("\n[2/4] Allocating inflows to corridors...")
    income = latest_value(gdp, "gdp_pc_ppp", 2019, 2025)
    m = allocate(stock, received, income)
    m["cost_pct"], m["cost_basis"] = corridor_cost(m["home_iso3"], m["host_iso3"], cost_to, cost_from, fallback)
    m["fees_usd"] = m["remit_usd"] * m["cost_pct"] / 100
    m["savings_3pct_usd"] = m["remit_usd"] * (m["cost_pct"] - SDG_TARGET).clip(lower=0) / 100
    m["per_migrant_usd"] = m["remit_usd"] / m["migrants_2024"]
    meta_c = pd.read_csv(os.path.join(EXPORTS_DIR, "country_metadata.csv")).set_index("iso3")
    m["home_income_group"] = m["home_iso3"].map(meta_c["income_group"])
    m["cagr_2015_24"] = np.where(m["migrants_2015"] > 0,
                                 (m["migrants_2024"] / m["migrants_2015"].where(m["migrants_2015"] > 0)) ** (1 / 9) - 1,
                                 np.nan)
    m["growth_2015_24"] = m["migrants_2024"] - m["migrants_2015"]

    print("\n[3/4] Validation: implied outflows vs reported outflows by host country...")
    implied_paid = m.groupby("host_iso3")["remit_usd"].sum()
    both = pd.concat([implied_paid.rename("implied"), paid.rename("reported")], axis=1).dropna()
    both = both[(both["implied"] > 1e7) & (both["reported"] > 1e7)]
    r_log = float(np.corrcoef(np.log(both["implied"]), np.log(both["reported"]))[0, 1])
    rho = float(stats.spearmanr(both["implied"], both["reported"]).correlation)
    print(f"  {len(both)} host countries: log-log correlation {r_log:.2f}, rank correlation {rho:.2f}")
    print(f"  Totals: implied ${both['implied'].sum() / 1e9:.0f}bn vs reported ${both['reported'].sum() / 1e9:.0f}bn "
          f"(reported outflows are known to understate)")

    print("\n[4/4] Writing market tables...")
    keep = m[(m["migrants_2024"] >= MIN_MIGRANTS) | (m["remit_usd"] >= 1e6)].copy()
    cols = ["home_iso3", "host_iso3", "home_income_group", "migrants_2015", "migrants_2020", "migrants_2024",
            "growth_2015_24", "cagr_2015_24", "remit_usd", "per_migrant_usd", "cost_pct", "cost_basis", "fees_usd",
            "savings_3pct_usd"]
    keep = keep[cols].sort_values("remit_usd", ascending=False)
    for c in ("migrants_2015", "migrants_2020", "migrants_2024", "growth_2015_24", "remit_usd", "fees_usd",
              "savings_3pct_usd", "per_migrant_usd"):
        keep[c] = keep[c].round(0).astype("Int64")
    keep["cagr_2015_24"] = keep["cagr_2015_24"].round(4)
    keep["cost_pct"] = keep["cost_pct"].round(2)
    keep.to_csv(os.path.join(EXPORTS_DIR, "diaspora_markets.csv"), index=False)

    c = pd.DataFrame(index=sorted(countries))
    c["received_usd"] = received
    c["paid_usd"] = paid
    c["paid_implied_usd"] = implied_paid
    c["cost_to_pct"] = cost_to
    c["cost_from_pct"] = cost_from
    c["fees_on_inflows_usd"] = m.groupby("home_iso3")["fees_usd"].sum()
    c["savings_on_inflows_usd"] = m.groupby("home_iso3")["savings_3pct_usd"].sum()
    c["remittances_gdp_pct"] = latest_value(remit_gdp, "remittances_gdp", 2019, 2025)
    c["emigrants_2024"] = stock.groupby("home_iso3")["migrants_2024"].sum()
    c["immigrants_2024"] = stock.groupby("host_iso3")["migrants_2024"].sum()
    c.index.name = "iso3"
    c.reset_index().round(4).to_csv(os.path.join(EXPORTS_DIR, "remittance_countries.csv"), index=False)

    valid = m["remit_usd"].notna()
    lmic = valid & m["home_income_group"].ne("High income")
    total_all = float(m.loc[valid, "remit_usd"].sum())
    total = float(m.loc[lmic, "remit_usd"].sum())
    fees = float(m.loc[lmic, "fees_usd"].sum())
    savings = float(m.loc[lmic, "savings_3pct_usd"].sum())
    basis_share = m[lmic].groupby("cost_basis")["remit_usd"].sum() / total
    scenarios = {"country_averages": {"cost_pct": fees / total * 100, "fees_usd": fees, "savings_usd": savings}}
    for name, pct in BENCHMARKS.items():
        scenarios[name] = {"cost_pct": pct, "fees_usd": total * pct / 100,
                           "savings_usd": total * max(pct - SDG_TARGET, 0) / 100}
    print(f"  ✓ diaspora_markets.csv: {len(keep):,} corridors")
    print(f"  Remittances allocated: ${total_all / 1e9:.0f}bn in total, ${total / 1e9:.0f}bn to low- and middle-income countries")
    for name, sc in scenarios.items():
        print(f"    {name:<24} cost {sc['cost_pct']:.2f}% → fees ${sc['fees_usd'] / 1e9:.1f}bn, "
              f"savings at {SDG_TARGET:.0f}% ${sc['savings_usd'] / 1e9:.1f}bn a year")
    print(f"  Cost basis by value: {basis_share.round(3).to_dict()}")
    show = keep.head(10)[["host_iso3", "home_iso3", "migrants_2024", "remit_usd", "cost_pct", "fees_usd"]]
    print(show.to_string(index=False))
    print("  Largest savings potential (low- and middle-income receivers):")
    print(keep[keep["home_income_group"].ne("High income")].nlargest(8, "savings_3pct_usd")[
        ["host_iso3", "home_iso3", "remit_usd", "cost_pct", "savings_3pct_usd"]].to_string(index=False))

    meta = {
        "year": year_used,
        "sdg_target_pct": SDG_TARGET,
        "cost_years": list(COST_YEARS),
        "fallback_cost_pct": fallback,
        "total_remittances_all_usd": total_all,
        "total_remittances_lmic_usd": total,
        "scenarios_lmic": scenarios,
        "benchmarks_pct": BENCHMARKS,
        "cost_basis_share": basis_share.to_dict(),
        "validation": {"hosts": int(len(both)), "log_correlation": r_log, "rank_correlation": rho,
                       "implied_total_usd": float(both["implied"].sum()), "reported_total_usd": float(both["reported"].sum())},
        "method": "Inflows split by migrants × host income per head (PPP), after Ratha & Shaw (2007)",
    }
    with open(os.path.join(EXPORTS_DIR, "remittance_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 70)
    print("PHASE 12 COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
