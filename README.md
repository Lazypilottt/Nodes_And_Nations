<p align="center">
  <img src="docs/banner.svg" alt="Nodes &amp; Nations: migration intelligence for decisions" width="100%">
</p>

**Migration intelligence for decisions: plan for refugee arrivals, see next
year's displacement risks, find labour-mobility partners, cut the cost of
sending money home and size diaspora markets, with open data and published
back-tests.**

[![CI](https://github.com/Lazypilottt/Nodes_And_Nations/actions/workflows/ci.yml/badge.svg)](https://github.com/Lazypilottt/Nodes_And_Nations/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## What it is for

| Who | Question | Where |
| --- | --- | --- |
| Humanitarian agencies, host governments, donors | A crisis has started. Where will displaced people go, and which countries will be under the most pressure? What changes if a neighbour closes its border? | **Displacement planner**: a forecast fitted on 25 years of UNHCR data and back-tested on seven real crises |
| The same teams, a year ahead | Which countries are likely to see a surge of people fleeing across borders next year, and which hosts should prepare? | **Early warning**: an open, back-tested counterpart to the Danish Refugee Council's Foresight model, chained to the destination forecast |
| Labour ministries, employers, recruiters | We need workers, or we have them: which partner countries fit best, and where would recruiting harm the partner's health system? | **Labour partners**: workforce projections to 2050, diaspora, visa access and governance, with adjustable weights and WHO safeguard flags |
| Regulators, remittance firms, banks, consumer brands | What does sending money home cost, where do fees bite hardest, and how big and fast-growing is each diaspora market? | **Remittances & markets**: corridor-level remittance and fee estimates, a cost calculator and a diaspora market sizer |
| Labour-mobility, diaspora and consular policy teams | Which corridors are far smaller than geography and ties predict, and which are far larger? | **Flows & gaps** |
| Analysts, journalists, students | What does migration look like for one country, and how exposed is it to displacement, labour and remittance pressures? | **Country brief**, with shareable links and CSV / PDF export |
| Anyone checking the numbers | Where does each number come from, how reliable is it, and how complete? | **Data & sources**: provider, reliability tier, licence, freshness and coverage, plus downloads |

<p align="center">
  <img src="Graphs/21_labour_outlook.png" alt="Largest declines and gains in working-age population, 2025–2035" width="49%">
  <img src="Graphs/22_remittance_fees.png" alt="Largest remittance corridors by estimated fees" width="49%">
</p>
<p align="center">
  <img src="Graphs/18_displacement_backtest.png" alt="Back-test of the displacement forecast on seven crises" width="49%">
  <img src="Graphs/20_early_warning.png" alt="Early-warning forecast of new cross-border displacement" width="49%">
</p>

## How it works

Nodes & Nations treats the world's countries as nodes and bilateral migrant
stock as weighted, directed edges. Using 35 years of UN DESA data, it builds
eight network snapshots, measures which countries act as hubs and bridges,
detects regional migration blocs and how they shift over time, and asks what
high-immigration and high-emigration countries have in common across 34
measured factors. On top of that analysis sit the decision tools: a PPML
destination-choice model fitted on UNHCR data, an early-warning model of next
year's displacement, labour-partnership scores built from World Bank
projections and partner-country signals, and corridor-level remittance and fee
estimates. An interactive dashboard puts all of it in front of the people who
have to decide.

---

## Key findings

### Labour markets

- **74 countries lose 101 million working-age people by 2035; 140 add 523
  million** (World Bank projections). China (−58M), Japan, Germany, Korea and
  Italy shrink most; India (+90M), Nigeria, Pakistan, Ethiopia and DR Congo grow
  most.
- **The partner rankings resemble real programmes.** With the default weights
  and eligibility (spare labour, no active war, workable institutions, a real
  income gap), Japan's top partners are India, Indonesia, Uzbekistan and the
  Philippines, close to its Specified Skilled Worker partner list; Korea's are
  the Philippines, Uzbekistan, Mongolia, Nepal and Indonesia, largely its
  Employment Permit System partners; Germany's are India, Kazakhstan, Morocco
  and Turkey.
- **The existing diaspora is the best predictor of a working corridor.** For
  194 destinations, the diaspora alone ranks the origins of actual 2015–2020
  arrivals with a median rank correlation of 0.70; visa access and the income
  gap add nothing on their own. The default score (0.52, with 60% of the actual
  top ten in its top ten) deliberately also rewards labour supply and
  readiness, which past flows do not reflect.
- **52 countries meet WHO's health-worker safeguard criteria** when they are
  applied to World Bank data (WHO's official 2023 list has 55). The tool flags
  them and can exclude them for health-worker recruitment.

### Remittances and diaspora markets

- **Migrants sent about $680 billion to low- and middle-income countries in
  2024**, in line with the World Bank's reported total. Allocated to 5,116
  corridors, the largest are United States → Mexico ($67bn), United States →
  India ($30bn) and UAE → India ($28bn).
- **Families lose $21–44 billion a year to fees**: $21bn at the World Bank's
  country-average costs (about 3%), $44bn at the global average for a $200
  transfer (6.49% in Q1 2025). Bringing costs down to the UN target of 3% would
  save them $2–24 billion a year.
- **The biggest savings are in expensive corridors**, not the largest ones:
  Russia → Tajikistan (5.2%), Saudi Arabia → Bangladesh, United States →
  Nigeria and Saudi Arabia → Egypt.
- **The corridor estimates are consistent with what countries report**: the
  implied total each host country pays out matches its reported outflows with
  a log correlation of 0.80 across 152 countries.

### Displacement forecasting

- **The forecast beats the obvious rules of thumb.** Trained only on years
  before each crisis began, the model assigns on average **52%** of displaced
  people to the right destination countries (3.9 of the actual top five),
  against 45% for "people follow the existing diaspora" and 23% for "people go
  to the nearest countries". It does best for Afghanistan (74%), Sudan (64%)
  and Ukraine (57%), and worst for Syria (37%): Turkey's open-door policy drew
  half of all Syrian refugees, but few Syrians lived there before 2012, so the
  forecast gave it 4%. Policy shifts like that are what the planner's
  closed/open border controls are for.
- **Borders and networks decide where refugees go; wealth barely does.** In
  the main model a shared border roughly triples a country's share, each
  doubling of the existing diaspora adds about 38%, and countries already
  hosting refugees attract more. A destination's income has no significant
  effect (p = 0.70); it matters only modestly once a crisis is under way and
  earlier destinations are known (p = 0.03).

### Early warning

- **Surges are predictable; exact volumes much less so.** In a rolling
  back-test (forecasting each year 2013–2024 from earlier data only), the
  surge classifier separates countries that will see 50,000+ newly displaced
  from those that will not with an AUC of **0.95**, against 0.88 for "same as
  last year". For countries not already in a surge the gap is wider (0.93 vs
  0.79). Next year's *volume* is harder: the forecast ranks origins better
  than persistence (Spearman 0.60 vs 0.55) but picks the ten largest
  increases no better (50% vs 52%). A 15-country watchlist caught 18 of 48
  surges that started from calm; persistence caught 19.
- **For 2025** the model forecasts about 2.6 million people newly displaced
  across borders, led by Sudan (~1 million), Venezuela, DR Congo, Burkina Faso,
  Somalia and Mali. Routed through the destination model, Chad, South Sudan,
  Egypt and Uganda face the largest expected arrivals relative to their size.

### Corridor gaps

- The largest corridors **beyond** what geography predicts are labour-recruitment
  and guest-worker channels (Bangladesh and Pakistan → Saudi Arabia, Turkey →
  Germany), ethnic return (Kazakhstan → Germany), free movement (Poland → UK)
  and refugee flows (Afghanistan → Pakistan, Venezuela → Peru).
- The largest **shortfalls** sit behind closed or costly borders (Palestine →
  Israel, Iraq → Saudi Arabia, India → Bangladesh).

### The network

| | 1990 | 2025* |
| --- | --- | --- |
| Bilateral migrant stock | 140.8 M | 293.2 M |
| Active corridors | 8,006 | 9,042 |
| Louvain modularity *Q* | 0.604 | 0.544 |

<sub>*2025 is extrapolated from the 2020→2024 UN DESA trend.</sub>

- **The network is becoming more integrated.** Modularity declines steadily
  from 0.604 (1990) to 0.544 (2025): migration is less confined to regional
  blocs than it used to be. Louvain and Leiden agree closely in every year.
- **Most countries keep their bloc.** After tracking communities across years,
  only five countries (Aruba, Venezuela, Colombia, Eritrea, Marshall Islands)
  switch community in at least four of the seven transitions.
- **Size and income dominate.** In pooled OLS with country-clustered standard
  errors, log population and log GDP per capita are the strongest predictors of
  immigrant stock, and climate vulnerability has a significant negative effect.
  With measured UCDP conflict deaths, conflict is linked to larger emigrant
  stocks (p < 0.001) and, more weakly, larger immigrant stocks (p = 0.03),
  which is consistent with refugees hosted next door. Population, GDP and
  conflict alone explain R² ≈ 0.70 of immigrant stock and 0.76 of emigrant
  stock.
- **Modelled cultural indices add little.** Adding the integration-policy and
  cultural-openness indices does not significantly improve the inflow model
  (see the [data caveats](#data-sources--licensing)).
- **The largest corridor** in 2025 is Mexico → United States (≈11.3 M),
  followed by Afghanistan → Iran, Syria → Türkiye and Russia ↔ Ukraine.

### What drives migration

Results from [`notebooks/07_migration_drivers.py`](notebooks/07_migration_drivers.py).
Correlations are for 2020 across the roughly 150 countries with at least
1 million residents (fewer for sparse indicators), holding income (GDP per capita, PPP) and population
fixed. They describe what goes together, not what causes what.

- **Distance has not lost its grip.** In a PPML gravity model with origin and
  destination fixed effects, a 1% increase in distance lowers migrant stock by
  about 1.45% in 1990 and 1.50% in 2020. OLS on log stock, which drops the
  zero corridors, understates this at about 1.1–1.2.
- **Colonial ties are fading, language is not.** A former colonial link raised
  migrant stock by +655% in 1990 but only +326% in 2020. A shared language
  and a shared border (each ≈ +130% in 2020) held steady.
- **High-immigration countries** are rich and urban, with few jobs in
  agriculture. Beyond income, they also have younger populations and higher
  internet use.
- **High-emigration countries** are small, with older populations and lower
  fertility, partly because the departure of young adults itself ages a
  population. They have more schooling (+0.22), fewer natural-resource rents
  (−0.30) and slightly weaker governance (≈ −0.17).
- **Surprises.** Once income is held fixed, unemployment, inequality, homicide
  and armed-conflict intensity show no significant link to emigration rates.
  The most climate-vulnerable countries have *lower* emigration (−0.26), which
  is consistent with the "trapped populations" argument: those most exposed
  often lack the means to move.
- **No clear migration hump.** Emigration is lowest in the poorest countries
  and higher at middle incomes, but the inverted-U is not statistically
  significant (p = 0.28). Within countries over time the curve is, if anything,
  U-shaped. Both match the open debate between
  [Clemens (2020)](https://docs.iza.org/dp13614.pdf) and his critics.
- **Better data, better predictions.** Adding CEPII geography and the World
  Bank, governance and UNHCR indicators lifts the corridor model's held-out R²
  from 0.73 to 0.83, and it no longer uses any modelled index. Eight classic
  gravity variables alone (0.75) beat the original 31 features.

<p align="center">
  <img src="Graphs/19_corridor_gaps.png" alt="Corridors far larger or smaller than a gravity model predicts" width="60%">
</p>
<p align="center">
  <img src="Graphs/05_corridor_map_2025.png" alt="Map of the 30 largest migration corridors in 2025" width="85%">
</p>
<p align="center">
  <img src="Graphs/01_global_migrant_stock.png" alt="Global migrant stock 1990–2025" width="49%">
  <img src="Graphs/08_modularity_over_time.png" alt="Network modularity 1990–2025" width="49%">
</p>
<p align="center">
  <img src="Graphs/15_gravity_ties.png" alt="Effect of colonial, language and border ties on migrant stock, 1990–2025" width="49%">
  <img src="Graphs/14_migration_hump.png" alt="Emigration rate against GDP per capita" width="49%">
</p>
<p align="center">
  <img src="Graphs/13_migration_drivers.png" alt="Correlates of immigration and emigration rates" width="70%">
</p>

All figures live in [`Graphs/`](Graphs/) and are regenerated from the
pipeline outputs with `python scripts/make_figures.py`.

---

## Repository layout

```
api/            FastAPI service for the corridor-size model
dashboard/      Next.js dashboard (see dashboard/README.md)
data/
  raw/          Source datasets (UN DESA, CEPII GeoDist, ND-GAIN, Henley, modelled indices) and API caches
    build_geography.py  Converts CEPII GeoDist to the UN DESA country codes
  processed/    Cleaned migration stock and flow tables, country-year factors panel
  exports/      Analysis outputs consumed by the dashboard
  loader.py     Shared paths and loaders
  worldbank.py  World Bank API access with retries and caching
  features.py   Dyad feature engineering shared by training and the API
  gravity.py    PPML and OLS gravity estimators with fixed effects
models/         Trained edge-weight model
notebooks/      Pipeline steps 01–13 (plain Python scripts)
scripts/
  build_pipeline.py   Runs every pipeline step in order
  make_figures.py     Regenerates the figures in Graphs/
Graphs/         Static figures (PNG) generated from the exports
docs/           Project report
tests/          Unit tests (python -m pytest)
```

## Quick start

Requirements: Python 3.9+ (3.11 recommended) and Node.js 18.17+.

```bash
git clone https://github.com/Lazypilottt/Nodes_And_Nations.git
cd Nodes_And_Nations

python -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Optional: the exports are committed, so this is only needed after changes
python scripts/build_pipeline.py
python scripts/make_figures.py

cd dashboard
npm install
npm run dev                           # http://localhost:3000
```

## The pipeline

Each step is a standalone script in `notebooks/` and can be run on its own.
`scripts/build_pipeline.py` runs them in order (`--skip-graph` skips 02,
`--skip-train` skips 06).

| Step | Script | What it does |
| --- | --- | --- |
| 01 | `01_data_collection_cleaning.py` | Parses the UN DESA origin–destination matrix (both sexes), extrapolates 2025, and builds a country-year panel of covariates: 28 World Bank indicators (economy, demography, connectivity, safety, the Worldwide Governance Indicators and IDMC internal displacement), UNHCR refugee and IDP stocks, UCDP conflict deaths, Pew's most common religion, IDMC's displaced population, UNDP education, Henley visa openness, ND-GAIN climate vulnerability, CEPII landlocked status and area, and the modelled integration indices. Also writes Abel & Cohen's five-year bilateral flows. Each snapshot takes that year's value, or the mean of values within ±2 years. API responses are cached in `data/raw/cache/`. |
| 02 | `02_network_construction_centrality.py` | Builds one weighted directed graph per snapshot year and computes degree, strength, betweenness and weighted PageRank, plus network-level summaries. |
| 03 | `03_community_detection.py` | Runs Louvain, Leiden and Girvan–Newman, compares them (NMI/ARI), aligns communities across years with Hungarian matching, and measures temporal drift (Jaccard) and boundary nodes. |
| 04 | `04_regression_analysis.py` | Fits baseline, full, cultural-gravity and development OLS models for log immigrant and emigrant stock (pooled with country-clustered SEs, and year by year), with VIF diagnostics. |
| 05 | `05_export_finalization.py` | Writes `nodes_master.csv` (country-year) and `migration_full_flat.csv` (corridor-level), plus metadata, community labels and summary statistics. |
| 06 | `06_edge_weight_predictor.py` | Trains a gradient-boosting model of log corridor stock on all corridors, with a train/test split grouped by corridor, an ablation over feature groups and a 1990–2015 → 2020 forecast check. |
| 07 | `07_migration_drivers.py` | Correlates 34 factors with immigration and emigration rates (raw and holding income and size fixed, with bootstrap CIs), profiles the top and bottom fifth of countries, tests the migration hump, and estimates PPML gravity for every snapshot. |
| 08 | `08_displacement_forecast.py` | Downloads UNHCR origin × host displacement data (2000–2024), fits two PPML destination-choice models with origin × year fixed effects (geography, diaspora and host attributes; plus last year's destinations) and averages them, back-tests on seven crises against two baselines, and writes forecast shares for every origin. |
| 09 | `09_corridor_potential.py` | Fits PPML gravity with origin and destination fixed effects to all country pairs in 2020 and flags corridors at least 4× larger or smaller than expected. |
| 10 | `10_displacement_early_warning.py` | Forecasts next year's new cross-border displacement per origin (volume: Poisson gradient boosting averaged with persistence; surge ≥ 50,000: classifier) from UCDP, IDMC, governance, economic and displacement-history features; rolling back-test 2013–2024; host outlook via step 08's shares. |
| 11 | `11_labour_mobility.py` | Builds each country's labour outlook from World Bank projections to 2050 (labour need, demand, supply and partner readiness; WHO health-worker safeguard criteria; active conflict) and partnership signals for every country pair (diaspora, short-stay visa access, language, distance, income gap, untapped corridor), validated against 2015–2020 flows. |
| 12 | `12_remittance_markets.py` | Allocates each country's reported remittance inflow to corridors (migrants × host income per head), estimates the cost of sending, fees paid and savings at the 3% target, and records diaspora size and growth; validated against reported outflows. |
| 13 | `13_data_catalog.py` | Writes `data_catalog.json`: every source's provider, reliability tier, licence, files, freshness and coverage by variable and year. |

### Main outputs (`data/exports/`)

| File | Grain | Contents |
| --- | --- | --- |
| `nodes_master.csv` | country × year | Centrality, community, boundary score, socio-economic and cultural covariates |
| `migration_full_flat.csv` | corridor × year (top 500/year) | Corridor weight with origin and destination attributes and dyadic indicators |
| `network_edges.csv` | corridor × year (top 500/year) | Origin, destination, weight |
| `modularity_scores.csv` | year × algorithm | Modularity, community count, NMI/ARI agreement |
| `boundary_nodes.csv` | country | Community switches across the seven transitions |
| `regression_*.csv`, `vif_analysis.csv` | model × predictor | Coefficients, standard errors, fit statistics |
| `edge_model_metrics.json` | — | Held-out performance of the corridor model |
| `edge_model_ablation.csv` | feature set | Held-out R² as each data source is added |
| `drivers_correlations.csv`, `drivers_profile.csv` | outcome × factor | Correlates of immigration and emigration rates; top/bottom-fifth medians |
| `country_migration_profile.csv` | country × year | Immigrant share, emigrant rate, GDP per capita (PPP) |
| `migration_hump.csv`, `migration_hump_curve.csv` | specification | Emigration–income regressions and plotting curve |
| `gravity_ppml.csv`, `gravity_fit.csv` | estimator × year × term | PPML and OLS gravity coefficients and fit |
| `displacement_shares.csv` | origin × destination | Forecast share of a crisis's displaced population going to each of the top 60 destinations |
| `displacement_backtest.csv`, `displacement_backtest_shares.csv` | crisis × method | Back-test accuracy (model vs diaspora-only vs nearest-country) and predicted vs actual shares |
| `displacement_model.csv`, `displacement_meta.json` | model × term | Destination-choice coefficients and run metadata |
| `corridor_potential.csv` | corridor | Actual vs expected 2020 stock, ratio and gap |
| `early_warning_forecast.csv`, `early_warning_history.csv` | origin | Next-year forecast (volume, surge probability) and recent history |
| `early_warning_backtest.csv`, `early_warning_importance.csv`, `early_warning_meta.json` | year × method | Rolling back-test vs persistence, surge AUC, leading indicators |
| `host_outlook.csv` | destination | Expected new arrivals, per 1,000 residents, main origins |
| `labour_outlook.csv`, `labour_projection_series.csv` | country | Working-age projections, need, demand, supply and readiness indices, safeguard and conflict flags |
| `labour_pairs.csv`, `labour_top_pairs.csv`, `labour_meta.json` | country pair | Partnership signals for every pair, top partnerships and validation |
| `diaspora_markets.csv` | corridor | Migrants 2015/2020/2024, growth, estimated remittances, cost, fees and savings at 3% |
| `remittance_countries.csv`, `remittance_meta.json` | country | Remittances received and paid, costs, fees; totals, fee range and validation |
| `data_catalog.json` | source | Provenance, reliability tier, licence and coverage |

The complete corridor table (all ~9,000 corridors per year) is
`data/processed/migration_long.csv`; five-year flows (Abel & Cohen) are in
`data/processed/migration_flows.csv`.

## Corridor-size prediction API

```bash
python -m uvicorn api.predict:app --reload --port 8001
```

```bash
curl -X POST localhost:8001/predict \
  -H 'Content-Type: application/json' \
  -d '{"origin_iso3": "IND", "dest_iso3": "USA", "year": 2020}'
```

Returns the predicted `log1p` stock, the predicted stock, and any input
features that were missing for that pair. You can also pass a precomputed
`features` object. `GET /health` reports whether the model is loaded. Interactive
docs are at `http://localhost:8001/docs`.

The model is a histogram gradient-boosting regressor over 83 origin,
destination and dyadic features: size and income, CEPII distance and ties,
development, governance and displacement indicators, and each endpoint's
diaspora in the previous snapshot. On corridors it never saw during training it
reaches **R² ≈ 0.83** on log stock, up from 0.73 for the first version; trained
on 1990–2015 it predicts 2020 with R² ≈ 0.86 (see
`data/exports/edge_model_metrics.json` and `edge_model_ablation.csv`). Because
the split is grouped by corridor, this measures generalisation to new country
pairs rather than interpolation between years of known ones. The served model
uses measured data only.

## Dashboard

See [dashboard/README.md](dashboard/README.md). It opens on the problems it
solves, with the decision tools up front: **displacement planner**, **early
warning**, **labour partners**, **remittances & markets** and **country
briefs**. The research views (migration map, flows & gaps, drivers, network,
distributions, comparison, data & sources) sit under *Explore*. Light and dark
themes follow the system setting, the URL records the view, year and country
so any screen can be shared, and motion is reduced when the operating system
asks for it.

## Data sources & licensing

| Data | Source | Notes |
| --- | --- | --- |
| Bilateral migrant stock | [UN DESA, International Migrant Stock 2024](https://www.un.org/development/desa/pd/content/international-migrant-stock) | Both sexes, mid-year, 1990–2024. 2025 extrapolated. |
| Five-year bilateral migration flows | [Abel & Cohen](https://figshare.com/articles/dataset/7731233) (figshare, 2025 release) | CC BY 4.0. Estimated from successive UN DESA stocks; pseudo-Bayesian closed demographic accounting (`da_pb_closed`). |
| GDP, population, labour, demography, connectivity, homicide (23 indicators) | [World Bank WDI](https://data.worldbank.org/) (API) | CC BY 4.0. Codes listed in `WB_INDICATORS` in step 01. |
| Working-age population and old-age dependency to 2050 | [World Bank Population estimates and projections](https://databank.worldbank.org/source/population-estimates-and-projections) (API, source 40) | CC BY 4.0. Based on UN World Population Prospects. |
| Remittances received and paid; average cost of sending $200 | [World Bank WDI](https://data.worldbank.org/) and [Remittance Prices Worldwide](https://remittanceprices.worldbank.org/) | CC BY 4.0. Country-level costs 2016–2023; corridor volumes and fees are estimated by this project. |
| Physicians, nurses and midwives; UHC service coverage index | World Bank WDI and Health Nutrition and Population Statistics (from [WHO](https://www.who.int/data/gho)) | Used to apply WHO's health-worker safeguard criteria. |
| Short-stay visa requirements | [Passport Index dataset](https://github.com/ilyankou/passport-index-dataset) | MIT. A proxy for openness between countries, not a right to work. |
| Political stability, government effectiveness, voice & accountability, rule of law | [Worldwide Governance Indicators](https://www.worldbank.org/en/publication/worldwide-governance-indicators) (World Bank API) | 1996 onward; back-filled to 1990 and 1995. |
| Refugees, asylum seekers, internally displaced | [UNHCR Refugee Data Finder](https://www.unhcr.org/refugee-statistics/) (API) | By country of origin and of asylum, and origin × host pairs for 2000–2024 (refugees + asylum seekers + others in need of international protection). |
| Internal displacement | [IDMC](https://www.internal-displacement.org/database) via the World Bank API and [Our World in Data](https://ourworldindata.org/grapher/internal-displacement) | New displacements by conflict and by disasters (2008–2023); people living in displacement (2019 onward). |
| Conflict deaths | [UCDP](https://ucdp.uu.se/) via [Our World in Data](https://ourworldindata.org/grapher/deaths-in-armed-conflicts-by-type) | Deaths in state-based, non-state and one-sided violence, 1989 onward (latest year preliminary). `conflict_intensity` = log(1 + deaths per 100,000). |
| Most common religion | [Pew Research Center](https://www.pewresearch.org/religion/feature/religious-composition-by-country-2010-2020/) via [Our World in Data](https://ourworldindata.org/grapher/most-common-religion) | 2010 and 2020. Measured for 89% of countries; the rest fall back to the modelled profile and are marked `religion_source = modelled`. |
| Distance, contiguity, common language, colonial ties, landlocked, area | [CEPII GeoDist](https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=6) (Mayer & Zignago, 2011) | 2004 vintage, mapped to current codes by `data/raw/build_geography.py`. |
| Education index | UNDP Human Development Reports | |
| Visa openness | Henley Passport Index | |
| Climate vulnerability | ND-GAIN Country Index | |
| Religion shares (Christian %, Muslim %, …) and diversity | **Modelled** — `data/raw/generate_cultural_datasets.py` | Regional baselines with exact figures for about 30 countries. Only the most common religion is measured (Pew, above). |
| Integration & cultural-openness indices | **Modelled** — `data/raw/generate_cultural_datasets.py` | MIPEX-*style* scores from regional archetypes plus a linear time trend. Not official MIPEX data. |

> **Caveat.** The integration, cultural-openness and religion-share indices are
> synthetic approximations built for this project, not measured data. The
> served prediction models and the decision tools do not use them, and the
> Data & sources view marks them as modelled. Treat any result that depends on
> them (cultural-gravity regressions, the religion/integration breakdowns, the
> kinship and integration options in the planner's what-if engine) as
> illustrative. Replacing them with sourced data is the most valuable
> contribution you could make; see [CONTRIBUTING.md](CONTRIBUTING.md).

The source code is released under the [MIT License](LICENSE). Third-party
datasets in `data/raw/` remain subject to their providers' terms; cite the
original sources when reusing them.

## Limitations

- Migrant **stock** is not **flow**: a corridor's value counts people living
  abroad at a point in time, not movements in a period. Five-year flows are
  estimates derived from those stocks.
- 2025 values are a one-year geometric extrapolation from 2024 and are marked
  `is_extrapolated` in `migration_long.csv`.
- Girvan–Newman runs on a reduced subgraph (edges covering 80% of total
  weight) for tractability, so its modularity is not comparable to
  Louvain/Leiden.
- The displacement forecast learns from where refugees and asylum seekers are
  *recorded*, so destinations with weak registration (and people who move
  without claiming protection) are under-represented. It cannot anticipate a
  border closure or a destination that is itself the threat: the planner's
  "closed borders" control exists for that (for example, closing China in a
  Taiwan scenario).
- The early warning forecasts *cross-border* displacement only; internal
  displacement enters as a warning signal, not a target. Volumes are hard to
  forecast a year ahead and "same as last year" remains a strong benchmark;
  treat the surge probability as the main signal.
- The labour-partnership scores are decision support, not a verdict. They work
  at country level (no occupations or skills), visa access is for short stays
  rather than work, and the health-worker flag applies WHO's published
  criteria to World Bank data; check WHO's current official list before
  recruiting health workers.
- Corridor remittances and fees are estimates. The allocation follows the
  World Bank/KNOMAD method and matches reported outflows well, but corridor
  prices are not published openly: the World Bank's country-average costs are
  lower than its headline global average, so fees are shown as a range.
  Inflows to high-income countries also include cross-border workers' wages,
  so headline figures cover low- and middle-income receivers.
- The "what-if scenario" engine in the planner is hand-tuned and not
  validated; its borders, languages and colonial ties are measured (CEPII) and
  weighted by the PPML estimates, but the scenario weights are not.
- Corridor gaps compare 2020 stock with a gravity model that knows geography
  and history but not policy, so a "gap" is a prompt for investigation, not
  proof of a barrier or of untapped demand.
- The driver analysis is cross-sectional and correlational. Some factors
  (remittances, refugee counts, an older population) are partly consequences
  of migration; they are flagged in the outputs.
- CEPII GeoDist dates from 2004. Successor states inherit their predecessor's
  ties, and nine small territories it omits were added by hand.

## Related work

This project sits next to a substantial literature and a few public tools:

- **Migration as a network.** [Fagiolo & Mastrorillo (2012)](https://www.lem.sssup.it/WPLem/2012-23.html)
  describe the International Migration Network's small-world, modular
  structure and show a gravity model reproduces most of it.
  [*Structure and Dynamic of Global Population Migration Network*](https://arxiv.org/abs/2006.02208)
  follows communities and core–periphery structure from 1960 to 2015. Most of this work uses the World
  Bank 1960–2000 matrices; this project uses UN DESA 1990–2024.
- **Flows rather than stocks.** [Abel & Cohen](https://figshare.com/articles/dataset/7731233)
  estimate bilateral *flows* from successive stock tables (updated in 2025 for
  the 2024 UN DESA release). This project includes them alongside stocks.
- **Displacement forecasting.** The Danish Refugee Council's
  [Foresight model](https://centre.humdata.org/reviewing-the-danish-refugee-councils-foresight-model/)
  forecasts total forced displacement one to three years ahead for about 27
  countries and informs its annual Global Displacement Forecast. This
  project's early warning is smaller in scope (cross-border only, one year
  ahead) but open, back-tested in public, covers every origin, and adds where
  people are likely to go and which hosts should prepare.
- **Remittance prices and flows.** The World Bank's
  [Remittance Prices Worldwide](https://remittanceprices.worldbank.org/)
  tracks provider prices by corridor, and the World Bank/KNOMAD bilateral
  remittance matrix allocates inflows across corridors with the method used
  here. This project combines the two into corridor-level fee estimates with a
  public validation.
- **Ethical recruitment.** WHO's
  [Health Workforce Support and Safeguards List](https://www.who.int/publications/i/item/9789240069787)
  names countries from which health workers should not be actively recruited;
  the labour tool applies its criteria.
- **Gravity models of migration.** PPML with origin and destination fixed
  effects is the standard estimator
  ([Beine, Bertoli & Fernández-Huertas Moraga, 2016](https://e-archivo.uc3m.es/entities/publication/c38a573d-2fb4-42f4-8cfe-c91119769c76));
  `data/gravity.py` implements it without dummy matrices and is tested
  against statsmodels.
- **Data portals.** The IOM [Migration Data Portal](https://www.migrationdataportal.org/),
  UNHCR's Refugee Data Finder and IDMC's
  [Global Internal Displacement Database](https://www.internal-displacement.org/database)
  publish country-level statistics, several of which feed this project. What
  it adds is a decision layer on top: forecasts and partnership scores shown
  next to their back-tests, corridor-level remittance estimates, and the
  network analysis behind them, in one open pipeline.

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) and
the [Code of Conduct](CODE_OF_CONDUCT.md). Report security issues privately as
described in [SECURITY.md](SECURITY.md).

## Citation

If you use this project, please cite it using [CITATION.cff](CITATION.cff)
(GitHub shows a "Cite this repository" button) and cite UN DESA for the
underlying migration data.

## License

[MIT](LICENSE) © Lazypilottt
