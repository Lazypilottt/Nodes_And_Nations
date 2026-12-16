"""Remittance allocation and labour-partnership helpers (notebooks 11 and 12)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "notebooks" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


remit = _load("12_remittance_markets")
labour = _load("11_labour_mobility")


def _stocks():
    return pd.DataFrame([
        {"home_iso3": "AAA", "host_iso3": "XXX", "migrants_2024": 1000},
        {"home_iso3": "AAA", "host_iso3": "YYY", "migrants_2024": 1000},
        {"home_iso3": "BBB", "host_iso3": "XXX", "migrants_2024": 500},
        {"home_iso3": "CCC", "host_iso3": "XXX", "migrants_2024": 200},
    ])


def test_allocation_adds_up_to_reported_inflows():
    received = pd.Series({"AAA": 1e9, "BBB": 2e8})
    income = pd.Series({"XXX": 60_000, "YYY": 20_000})
    out = remit.allocate(_stocks(), received, income)
    by_home = out.groupby("home_iso3")["remit_usd"].sum()
    np.testing.assert_allclose(by_home["AAA"], 1e9)
    np.testing.assert_allclose(by_home["BBB"], 2e8)
    # Same number of migrants, three times the income: three times the share
    a = out[out["home_iso3"] == "AAA"].set_index("host_iso3")["remit_usd"]
    np.testing.assert_allclose(a["XXX"] / a["YYY"], 3.0)
    # No reported inflow: no allocation
    assert out.loc[out["home_iso3"] == "CCC", "remit_usd"].isna().all()


def test_corridor_cost_basis():
    home = pd.Series(["AAA", "AAA", "BBB", "CCC"])
    host = pd.Series(["XXX", "ZZZ", "ZZZ", "XXX"])
    cost_to = pd.Series({"AAA": 4.0, "BBB": 6.0})
    cost_from = pd.Series({"XXX": 2.0})
    cost, basis = remit.corridor_cost(home, host, cost_to, cost_from, fallback=5.0)
    np.testing.assert_allclose(cost.to_numpy(), [3.0, 4.0, 6.0, 2.0])
    assert list(basis) == ["both", "receiving", "receiving", "sending"]
    cost, basis = remit.corridor_cost(pd.Series(["DDD"]), pd.Series(["ZZZ"]), cost_to, cost_from, fallback=5.0)
    assert cost.iloc[0] == 5.0 and basis[0] == "global"


def test_health_safeguard_needs_both_criteria():
    density = pd.Series([20.0, 20.0, 80.0, np.nan])
    uhc = pd.Series([40.0, 70.0, 40.0, 40.0])
    assert list(labour.safeguard_status(density, uhc)) == ["meets_criteria", "below_criteria", "below_criteria", "unknown"]
