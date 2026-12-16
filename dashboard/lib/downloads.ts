/** Files that may be downloaded, relative to data/. Anything else is refused. */
export const DOWNLOADS: Record<string, { file: string; label: string }> = {
  'early_warning_forecast.csv': { file: 'exports/early_warning_forecast.csv', label: 'Early-warning forecast by origin' },
  'host_outlook.csv': { file: 'exports/host_outlook.csv', label: 'Expected new arrivals by host country' },
  'displacement_shares.csv': { file: 'exports/displacement_shares.csv', label: 'Displacement destination shares by origin' },
  'displacement_backtest.csv': { file: 'exports/displacement_backtest.csv', label: 'Destination-model back-tests' },
  'corridor_potential.csv': { file: 'exports/corridor_potential.csv', label: 'Corridor gaps (actual vs expected stock)' },
  'labour_outlook.csv': { file: 'exports/labour_outlook.csv', label: 'Workforce outlook, labour need and supply by country' },
  'labour_pairs.csv': { file: 'exports/labour_pairs.csv', label: 'Labour-partnership signals for every country pair' },
  'diaspora_markets.csv': { file: 'exports/diaspora_markets.csv', label: 'Diaspora markets: migrants, growth, remittances and fees by corridor' },
  'remittance_countries.csv': { file: 'exports/remittance_countries.csv', label: 'Remittances received, paid and cost by country' },
  'nodes_master.csv': { file: 'exports/nodes_master.csv', label: 'Country-year panel with all indicators' },
  'migration_long.csv': { file: 'processed/migration_long.csv', label: 'Bilateral migrant stock, all corridors' },
  'migration_flows.csv': { file: 'processed/migration_flows.csv', label: 'Five-year bilateral flows (Abel & Cohen)' },
  'drivers_correlations.csv': { file: 'exports/drivers_correlations.csv', label: 'Correlates of immigration and emigration' },
  'gravity_ppml.csv': { file: 'exports/gravity_ppml.csv', label: 'PPML gravity coefficients by year' },
  'data_catalog.json': { file: 'exports/data_catalog.json', label: 'Data catalog and coverage report' },
};
