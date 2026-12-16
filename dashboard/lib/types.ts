export type Year = 1990 | 1995 | 2000 | 2005 | 2010 | 2015 | 2020 | 2025;
export const SNAPSHOT_YEARS: Year[] = [1990, 1995, 2000, 2005, 2010, 2015, 2020, 2025];

export type View =
  | 'home' | 'planner' | 'warning' | 'labour' | 'markets' | 'brief'
  | 'overview' | 'flows' | 'drivers' | 'topology' | 'distributions' | 'comparator' | 'data';
export const VIEWS: View[] = [
  'home', 'planner', 'warning', 'labour', 'markets', 'brief',
  'overview', 'flows', 'drivers', 'topology', 'distributions', 'comparator', 'data',
];
/** Views that depend on the snapshot year selector */
export const YEAR_VIEWS: View[] = ['overview', 'flows', 'drivers', 'topology', 'distributions', 'comparator', 'brief'];
export type MapMode = 'corridors' | 'centrality' | 'communities' | 'religion' | 'simulation' | 'risk';

export interface NodeRow {
  iso3: string;
  year: number;
  country_name: string | null;
  continent: string | null;
  un_region: string | null;
  income_group: string | null;
  in_strength: number | null;
  out_strength: number | null;
  pagerank: number | null;
  betweenness_centrality: number | null;
  louvain_community: number | null;
  community_label: string | null;
  boundary_score: number | null;
  is_boundary_node: boolean | null;
  gdp_per_capita: number | null;
  population: number | null;
  unemployment: number | null;
  conflict_intensity: number | null;
  climate_vulnerability: number | null;
  visa_openness_index: number | null;
  dominant_religion: string | null;
  integration_policy_index: number | null;
  cultural_openness_index: number | null;
  gdp_pc_ppp: number | null;
  political_stability: number | null;
  urban_pct: number | null;
  youth_share: number | null;
  internet_users: number | null;
  remittances_gdp: number | null;
  life_expectancy: number | null;
  homicide_rate: number | null;
  refugees_hosted_per_1k: number | null;
  refugees_abroad_per_1k: number | null;
  conflict_deaths: number | null;
  conflict_deaths_per_100k: number | null;
  idp_stock_idmc: number | null;
  religion_source: string | null;
}

export interface EdgeRow {
  origin_iso3: string;
  dest_iso3: string;
  year: number;
  weight: number;
  same_continent: number | null;
}

export interface Share {
  label: string;
  value: number;
}

export interface YearDistribution {
  total_stock: number;
  intra_continental_share: number;
  high_income_share: number;
  continent: Share[];
  income: Share[];
  religion: Share[];
  mipex: Share[];
  community: Share[];
}

export interface DriverCorrelation {
  outcome: 'immigrant_share' | 'emigrant_rate';
  factor: string;
  label: string;
  category: string;
  note: string | null;
  n: number;
  rho: number;
  p_value: number;
  rho_partial: number;
  p_partial: number;
  ci_low: number;
  ci_high: number;
}

export interface DriverProfile {
  outcome: 'immigrant_share' | 'emigrant_rate';
  factor: string;
  label: string;
  category: string;
  median_top: number | null;
  median_bottom: number | null;
  median_all: number | null;
}

export interface CountryProfile {
  iso3: string;
  country_name: string | null;
  continent: string | null;
  year: number;
  immigrant_share: number | null;
  emigrant_rate: number | null;
  gdp_pc_ppp: number | null;
}

export interface GravityTerm {
  estimator: 'ppml' | 'ols_log';
  year: number;
  term: string;
  label: string;
  coefficient: number;
  std_error: number;
  p_value: number;
  ci_lower_95: number;
  ci_upper_95: number;
  pct_effect: number | null;
}

export interface Drivers {
  correlations: DriverCorrelation[];
  profile: DriverProfile[];
  countries: CountryProfile[];
  hump: Record<string, any>[];
  hump_curve: { kind: 'fit' | 'bin_median'; gdp_pc_ppp: number; emigrant_rate: number }[];
  gravity: GravityTerm[];
  gravity_fit: Record<string, any>[];
  model_ablation: { feature_set: string; n_features: number; r2: number; rmse_log: number }[];
}

export interface RegionFlows {
  labels: string[];
  matrix: number[][];
}

export interface BacktestRow {
  origin_iso3: string;
  crisis: string;
  onset: number;
  eval_year: number;
  displaced_eval_year: number;
  method: 'model' | 'diaspora_only' | 'distance_only';
  overlap: number;
  top5_hits: number;
  train_years: string;
}

export interface BacktestShare {
  origin_iso3: string;
  crisis: string;
  dest_iso3: string;
  actual_share: number;
  model_share: number;
  diaspora_share: number;
}

export interface Displacement {
  backtest: BacktestRow[];
  backtest_shares: BacktestShare[];
  model: Record<string, any>[];
  meta: Record<string, any> | null;
}

export interface WarningRow {
  iso3: string;
  displaced: number;
  new_latest: number;
  deaths_latest: number;
  deaths_prev: number;
  neighbour_deaths: number;
  idp_new_conflict: number | null;
  idp_new_disaster: number | null;
  political_stability: number | null;
  population: number;
  predicted_new: number;
  surge_probability: number;
}

export interface HostOutlookRow {
  dest_iso3: string;
  expected_arrivals: number;
  population: number;
  per_1k: number;
  main_origins: string;
}

export interface EarlyWarning {
  forecast: WarningRow[];
  history: { iso3: string; year: number; displaced: number; deaths: number }[];
  backtest: { forecast_year: number; method: 'model' | 'persistence'; spearman: number; top10_recall: number; total_predicted: number; total_actual: number }[];
  importance: { feature: string; label: string; importance: number }[];
  hosts: HostOutlookRow[];
  meta: Record<string, any> | null;
}

export interface CatalogSource {
  id: string;
  name: string;
  provider: string;
  url: string;
  licence: string;
  tier: 'official' | 'research' | 'index' | 'modelled' | 'derived';
  description: string;
  variables: string[];
  files: { path: string; exists: boolean; updated?: string; size_kb?: number; files?: number }[];
}

export interface Catalog {
  generated_at: string;
  countries: number;
  snapshot_years: number[];
  tiers: Record<string, string>;
  sources: CatalogSource[];
  coverage: Record<string, { source: string; by_year: Record<string, number> }>;
  notes: Record<string, number>;
}

export interface LabourOutlookRow {
  iso3: string;
  working_age_2025: number | null;
  working_age_2035: number | null;
  working_age_2050: number | null;
  wa_change_2035: number | null;
  wa_change_2035_pct: number | null;
  wa_change_2050_pct: number | null;
  old_age_dependency_2025: number | null;
  old_age_dependency_2035: number | null;
  unemployment: number | null;
  youth_unemployment: number | null;
  gdp_pc_ppp: number | null;
  emigrant_rate: number | null;
  health_workers_per_10k: number | null;
  uhc_index: number | null;
  health_safeguard: 'meets_criteria' | 'below_criteria' | 'unknown';
  need_index: number | null;
  /** Need plus existing reliance on migrant workers (used when looking for destinations) */
  demand_index: number | null;
  immigrant_share: number | null;
  supply_index: number | null;
  readiness_index: number | null;
  active_conflict: boolean;
  workforce_trend: 'shrinking' | 'stable_or_slow' | 'fast_growing';
}

export interface Labour {
  outlook: LabourOutlookRow[];
  top_pairs: Record<string, any>[];
  meta: Record<string, any> | null;
}

export interface MarketRow {
  home_iso3: string;
  host_iso3: string;
  home_income_group: string | null;
  migrants_2015: number | null;
  migrants_2020: number | null;
  migrants_2024: number;
  growth_2015_24: number | null;
  cagr_2015_24: number | null;
  remit_usd: number | null;
  per_migrant_usd: number | null;
  cost_pct: number;
  cost_basis: 'both' | 'receiving' | 'sending' | 'global';
  fees_usd: number | null;
  savings_3pct_usd: number | null;
}

export interface RemittanceCountry {
  iso3: string;
  received_usd: number | null;
  paid_usd: number | null;
  paid_implied_usd: number | null;
  cost_to_pct: number | null;
  cost_from_pct: number | null;
  fees_on_inflows_usd: number | null;
  savings_on_inflows_usd: number | null;
  remittances_gdp_pct: number | null;
  emigrants_2024: number | null;
  immigrants_2024: number | null;
}

export interface Remittance {
  countries: RemittanceCountry[];
  top_savings: MarketRow[];
  meta: Record<string, any> | null;
}

export interface Dataset {
  nodes: NodeRow[];
  edges: EdgeRow[];
  network_summary: Record<string, any>[];
  modularity_scores: Record<string, any>[];
  boundary_nodes: Record<string, any>[];
  regression_coefficients: Record<string, any>[];
  regression_comparison: Record<string, any>[];
  distributions: Record<number, YearDistribution>;
  model_metrics: Record<string, any> | null;
  drivers: Drivers;
  region_flows: Record<number, { continent: RegionFlows; region: RegionFlows }>;
  /** Five-year flows (Abel & Cohen), keyed by the period's first year */
  region_flows_5y: Record<number, { continent: RegionFlows; region: RegionFlows }>;
  displacement: Displacement;
  early_warning: EarlyWarning;
  labour: Labour;
  remittance: Remittance;
  catalog: Catalog | null;
}
