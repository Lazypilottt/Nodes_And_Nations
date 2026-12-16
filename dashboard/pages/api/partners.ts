import type { NextApiRequest, NextApiResponse } from 'next';
import { readDataCSV } from '../../lib/csv';
import { labourOutlook, readJSON } from '../../lib/server/data';
import type { LabourOutlookRow } from '../../lib/types';

/** Components of the partnership score, each on a 0–1 scale. */
export const COMPONENTS = ['network', 'match', 'readiness', 'access', 'incentive', 'untapped'] as const;
export type Component = (typeof COMPONENTS)[number];

interface PairRow {
  dest_iso3: string;
  origin_iso3: string;
  visa: string | null;
  diaspora_2024: number | null;
  flow_2015_20: number | null;
  dist_km: number | null;
  visa_free_days: number | null;
  contig: number;
  comlang: number;
  colony: number;
  wage_ratio: number | null;
  ratio: number | null;
  network: number | null;
  access: number | null;
  incentive: number | null;
  untapped: number | null;
}

const DEFAULT_WEIGHTS: Record<Component, number> = {
  network: 0.35, match: 0.2, readiness: 0.2, access: 0.1, incentive: 0.05, untapped: 0.1,
};

function num(v: unknown, fallback: number): number {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

/**
 * GET /api/partners?country=DEU&mode=dest
 *
 * mode=dest   the country needs workers: rank partner countries of origin
 * mode=origin the country has workers: rank destinations with labour need
 *
 * Weights (w_network, w_match, w_readiness, w_access, w_incentive, w_untapped)
 * and eligibility filters (min_match, min_readiness, exclude_conflict,
 * min_wage_ratio, exclude_safeguard) are optional; defaults come from
 * notebooks/11_labour_mobility.py. "match" is the candidate's labour supply
 * in dest mode and its labour demand in origin mode.
 */
export default function handler(req: NextApiRequest, res: NextApiResponse) {
  const country = String(req.query.country ?? '').toUpperCase();
  const mode = req.query.mode === 'origin' ? 'origin' : 'dest';
  const outlook = labourOutlook();
  const byIso = new Map<string, LabourOutlookRow>(outlook.map((r) => [r.iso3, r]));
  const self = byIso.get(country);
  if (!self) return res.status(404).json({ error: `No labour outlook for '${country}'` });

  const meta = readJSON('exports/labour_meta.json');
  const defaults = meta?.default_filters ?? { min_supply: 50, min_readiness: 20, exclude_conflict: true, min_wage_ratio: 1.5 };
  const weights = Object.fromEntries(
    COMPONENTS.map((c) => [c, Math.max(0, num(req.query[`w_${c}`], DEFAULT_WEIGHTS[c]))])
  ) as Record<Component, number>;
  const wSum = Object.values(weights).reduce((a, b) => a + b, 0) || 1;
  const filters = {
    min_match: num(req.query.min_match, mode === 'dest' ? defaults.min_supply : 50),
    min_readiness: num(req.query.min_readiness, mode === 'dest' ? defaults.min_readiness : 0),
    exclude_conflict: req.query.exclude_conflict === undefined ? true : req.query.exclude_conflict === '1',
    min_wage_ratio: num(req.query.min_wage_ratio, defaults.min_wage_ratio),
    exclude_safeguard: req.query.exclude_safeguard === '1',
  };
  const limit = Math.min(60, Math.max(5, num(req.query.limit, 25)));

  const pairs = (readDataCSV('exports/labour_pairs.csv') as unknown as PairRow[]).filter((p) =>
    mode === 'dest' ? p.dest_iso3 === country : p.origin_iso3 === country
  );

  const excluded = { match: 0, readiness: 0, conflict: 0, wage: 0, safeguard: 0 };
  const scored = [];
  for (const p of pairs) {
    const iso = mode === 'dest' ? p.origin_iso3 : p.dest_iso3;
    const c = byIso.get(iso);
    if (!c) continue;
    // Partner countries are judged on labour supply; destinations on labour demand
    // (demographic need plus existing reliance on migrant workers)
    const matchIndex = (mode === 'dest' ? c.supply_index : c.demand_index) ?? 0;
    const readinessIndex = c.readiness_index ?? 0;
    // Wage ratio is always destination income ÷ origin income
    const wage = p.wage_ratio ?? 0;
    if (matchIndex < filters.min_match) { excluded.match++; continue; }
    if (readinessIndex < filters.min_readiness) { excluded.readiness++; continue; }
    if (filters.exclude_conflict && c.active_conflict) { excluded.conflict++; continue; }
    if (wage < filters.min_wage_ratio) { excluded.wage++; continue; }
    if (filters.exclude_safeguard && mode === 'dest' && c.health_safeguard === 'meets_criteria') { excluded.safeguard++; continue; }

    const components: Record<Component, number> = {
      network: p.network ?? 0,
      match: matchIndex / 100,
      readiness: readinessIndex / 100,
      access: p.access ?? 0,
      incentive: p.incentive ?? 0,
      untapped: p.untapped ?? 0,
    };
    const contributions = Object.fromEntries(
      COMPONENTS.map((k) => [k, (components[k] * weights[k] / wSum) * 100])
    ) as Record<Component, number>;
    scored.push({
      iso3: iso,
      score: Object.values(contributions).reduce((a, b) => a + b, 0),
      components,
      contributions,
      diaspora_2024: p.diaspora_2024 ?? 0,
      flow_2015_20: p.flow_2015_20 ?? 0,
      visa: p.visa,
      visa_free_days: p.visa_free_days,
      comlang: p.comlang === 1,
      colony: p.colony === 1,
      contig: p.contig === 1,
      dist_km: p.dist_km,
      wage_ratio: p.wage_ratio,
      gap_ratio: p.ratio,
      health_safeguard: c.health_safeguard,
      workforce_change_pct: c.wa_change_2035_pct,
      match_index: matchIndex,
      readiness_index: readinessIndex,
    });
  }
  scored.sort((a, b) => b.score - a.score);

  const series = readDataCSV('exports/labour_projection_series.csv')
    .filter((r) => r.iso3 === country)
    .map((r) => ({ year: Number(r.year), working_age: Number(r.working_age) }))
    .sort((a, b) => a.year - b.year);

  res.setHeader('Cache-Control', 'public, max-age=120');
  return res.status(200).json({
    country,
    mode,
    context: self,
    series,
    weights,
    filters,
    candidates: pairs.length,
    eligible: scored.length,
    excluded,
    results: scored.slice(0, limit),
    validation: meta?.validation ?? null,
  });
}
