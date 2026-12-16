import type { NextApiRequest, NextApiResponse } from 'next';
import { COUNTRY_GEO_MAP } from '../../lib/countryGeo';
import { marketRows, remittanceCountries, remittanceMeta } from '../../lib/server/data';
import type { MarketRow } from '../../lib/types';

/**
 * GET /api/markets?host=USA            diaspora communities living in a country
 * GET /api/markets?home=IND            where a country's diaspora lives
 * GET /api/markets?host=USA&home=MEX   one corridor (for the fee calculator)
 *
 * Volumes and costs are estimates from notebooks/12_remittance_markets.py.
 */
export default function handler(req: NextApiRequest, res: NextApiResponse) {
  const host = typeof req.query.host === 'string' ? req.query.host.toUpperCase() : null;
  const home = typeof req.query.home === 'string' ? req.query.home.toUpperCase() : null;
  if (!host && !home) return res.status(400).json({ error: 'Give host and/or home (ISO3 codes)' });
  for (const iso of [host, home]) {
    if (iso && !COUNTRY_GEO_MAP[iso]) return res.status(400).json({ error: `Unknown country '${iso}'` });
  }

  const all = marketRows();
  if (all.length === 0) return res.status(404).json({ error: 'Run notebooks/12_remittance_markets.py first' });
  const meta = remittanceMeta();
  const countries = new Map(remittanceCountries().map((c) => [c.iso3, c]));

  if (host && home) {
    const corridor = all.find((r) => r.host_iso3 === host && r.home_iso3 === home) ?? null;
    // Corridors below the table's size threshold still get a cost estimate
    const to = countries.get(home)?.cost_to_pct ?? null;
    const from = countries.get(host)?.cost_from_pct ?? null;
    const known = [to, from].filter((v): v is number => v != null);
    const cost = corridor?.cost_pct ?? (known.length ? known.reduce((a, b) => a + b, 0) / known.length : meta?.fallback_cost_pct ?? 6);
    const basis = corridor?.cost_basis ?? (to != null && from != null ? 'both' : to != null ? 'receiving' : from != null ? 'sending' : 'global');
    return res.status(200).json({
      corridor,
      cost_estimate: { pct: cost, basis },
      host_country: countries.get(host) ?? null,
      home_country: countries.get(home) ?? null,
      sdg_target_pct: meta?.sdg_target_pct ?? 3,
      benchmarks_pct: meta?.benchmarks_pct ?? null,
    });
  }

  const rows: MarketRow[] = all.filter((r) => (host ? r.host_iso3 === host : r.home_iso3 === home));
  const sum = (k: keyof MarketRow) => rows.reduce((a, r) => a + (Number(r[k]) || 0), 0);
  res.setHeader('Cache-Control', 'public, max-age=300');
  return res.status(200).json({
    perspective: host ? 'host' : 'home',
    country: host ?? home,
    totals: {
      corridors: rows.length,
      migrants_2024: sum('migrants_2024'),
      migrants_2015: sum('migrants_2015'),
      remit_usd: sum('remit_usd'),
      fees_usd: sum('fees_usd'),
      savings_3pct_usd: sum('savings_3pct_usd'),
    },
    country_info: countries.get((host ?? home)!) ?? null,
    rows: rows.slice().sort((a, b) => b.migrants_2024 - a.migrants_2024).slice(0, 80),
  });
}
