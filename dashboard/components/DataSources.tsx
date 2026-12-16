import { motion } from 'framer-motion';
import React, { useMemo, useState } from 'react';
import { DOWNLOADS } from '../lib/downloads';
import type { CatalogSource, Dataset } from '../lib/types';
import { Card, Empty, Segmented } from './ui';

const TIER_STYLE: Record<CatalogSource['tier'], { label: string; color: string }> = {
  official: { label: 'Official statistics', color: '#059669' },
  research: { label: 'Research data', color: '#2563eb' },
  index: { label: 'Commercial index', color: '#d97706' },
  modelled: { label: 'Modelled (not measured)', color: '#dc2626' },
  derived: { label: 'Model output', color: '#7c3aed' },
};

const VAR_LABELS: Record<string, string> = {
  migrant_stock: 'Migrant stock',
  flow: 'Five-year flows',
  conflict_deaths_per_100k: 'Conflict deaths per 100k',
  conflict_intensity: 'Conflict intensity (log)',
  idp_new_conflict_per_1k: 'New IDPs, conflict',
  idp_new_disaster_per_1k: 'New IDPs, disasters',
  idp_stock_idmc_per_1k: 'People internally displaced',
  dominant_religion: 'Most common religion',
  refugees_abroad_per_1k: 'Refugees abroad',
  refugees_hosted_per_1k: 'Refugees hosted',
  idps_per_1k: 'IDPs (UNHCR)',
  gdp_pc_ppp: 'GDP per capita (PPP)',
  political_stability: 'Political stability',
  government_effectiveness: 'Government effectiveness',
  voice_accountability: 'Voice & accountability',
  rule_of_law: 'Rule of law',
  integration_policy_index: 'Integration policy (modelled)',
  cultural_openness_index: 'Cultural openness (modelled)',
  religious_fractionalization: 'Religious diversity (modelled)',
  climate_vulnerability: 'Climate vulnerability',
  visa_openness_index: 'Passport strength',
  education_index: 'Mean years of schooling',
};

function label(v: string) {
  return VAR_LABELS[v] ?? v.replace(/_/g, ' ').replace(/\b\w/, (c) => c.toUpperCase());
}

function TierBadge({ tier }: { tier: CatalogSource['tier'] }) {
  const t = TIER_STYLE[tier];
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-[10px] font-medium" style={{ backgroundColor: `${t.color}1a`, color: t.color }}>
      <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: t.color }} />
      {t.label}
    </span>
  );
}

export default function DataSources({ data }: { data: Dataset }) {
  const cat = data.catalog;
  const [tier, setTier] = useState<'all' | CatalogSource['tier']>('all');
  if (!cat) return <Card><Empty>Run notebooks/11_data_catalog.py to build the data catalog.</Empty></Card>;

  const sources = cat.sources.filter((s) => tier === 'all' || s.tier === tier);
  const counts = cat.sources.reduce<Record<string, number>>((a, s) => ({ ...a, [s.tier]: (a[s.tier] ?? 0) + 1 }), {});

  return (
    <div className="space-y-6">
      <motion.div
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        className="rounded-xl border border-emerald-500/20 bg-gradient-to-r from-emerald-500/[0.07] via-transparent to-blue-500/[0.06] px-5 py-4"
      >
        <h1 className="text-base font-semibold text-zinc-900">Where every number comes from</h1>
        <p className="mt-1 max-w-3xl text-sm text-zinc-600">
          {cat.sources.length} sources covering {cat.countries} countries and territories. Each is tagged by how far you can trust it:
          official statistics, research datasets, commercial indices, approximations built for this project, and this project’s own
          model outputs (always shown next to their back-tests). The most common religion is now measured by Pew for{' '}
          {Math.round((cat.notes.religion_measured_share ?? 0) * 100)}% of countries; modelled indices are excluded from the prediction
          models. Catalog generated {cat.generated_at.slice(0, 10)}.
        </p>
      </motion.div>

      <div className="flex flex-wrap items-center gap-2">
        <Segmented
          size="xs"
          ariaLabel="Reliability tier"
          value={tier}
          onChange={setTier}
          options={[
            { value: 'all', label: `All (${cat.sources.length})` },
            ...(Object.keys(TIER_STYLE) as CatalogSource['tier'][]).map((t) => ({ value: t, label: `${TIER_STYLE[t].label} (${counts[t] ?? 0})` })),
          ]}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
        {sources.map((s, i) => (
          <motion.article
            key={s.id}
            layout
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: i * 0.03, duration: 0.35 }}
            className="flex flex-col rounded-xl border border-zinc-200 bg-white p-4 transition-shadow hover:shadow-[0_4px_24px_-8px_rgb(0_0_0/0.12)]"
          >
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <h3 className="text-sm font-semibold text-zinc-900">{s.name}</h3>
                <p className="text-[11px] text-zinc-500">{s.provider}</p>
              </div>
              <TierBadge tier={s.tier} />
            </div>
            <p className="mt-2 flex-1 text-xs leading-relaxed text-zinc-600">{s.description}</p>
            {s.variables.length > 0 && (
              <div className="mt-3 flex flex-wrap gap-1">
                {s.variables.slice(0, 8).map((v) => (
                  <span key={v} className="rounded bg-zinc-100 px-1.5 py-0.5 text-[10px] text-zinc-600">{label(v)}</span>
                ))}
                {s.variables.length > 8 && <span className="text-[10px] text-zinc-400">+{s.variables.length - 8} more</span>}
              </div>
            )}
            <div className="mt-3 flex items-center justify-between gap-2 border-t border-zinc-100 pt-2 text-[10px] text-zinc-500">
              <span>
                {s.files.some((f) => f.updated) ? `Updated ${s.files.map((f) => f.updated).filter(Boolean).sort().slice(-1)[0]}` : 'Not downloaded'}
                {' · '}
                {s.licence}
              </span>
              {s.url && (
                <a href={s.url} target="_blank" rel="noreferrer" className="shrink-0 text-blue-600 hover:underline dark:text-blue-400">
                  Source ↗
                </a>
              )}
            </div>
          </motion.article>
        ))}
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <CoverageHeatmap data={data} className="lg:col-span-2" />
        <Card title="Downloads" subtitle="Open data behind every view (CSV or JSON)" delay={0.05}>
          <ul className="divide-y divide-zinc-100">
            {Object.entries(DOWNLOADS).map(([name, d]) => (
              <li key={name} className="flex items-center justify-between gap-3 py-2 text-xs">
                <span className="min-w-0">
                  <span className="block truncate text-zinc-800">{d.label}</span>
                  <span className="block truncate font-mono text-[10px] text-zinc-400">{name}</span>
                </span>
                <a
                  href={`/api/download?file=${encodeURIComponent(name)}`}
                  className="shrink-0 rounded-md border border-zinc-200 px-2 py-1 text-[11px] text-zinc-700 hover:bg-zinc-100"
                >
                  Download
                </a>
              </li>
            ))}
          </ul>
        </Card>
      </div>
    </div>
  );
}

function CoverageHeatmap({ data, className = '' }: { data: Dataset; className?: string }) {
  const cat = data.catalog!;
  const years = cat.snapshot_years;
  const rows = useMemo(
    () =>
      Object.entries(cat.coverage)
        .map(([v, c]) => ({ v, source: c.source, by: c.by_year }))
        .sort((a, b) => a.source.localeCompare(b.source)),
    [cat]
  );
  const tierOf = new Map(cat.sources.map((s) => [s.id, s.tier]));

  return (
    <Card
      className={className}
      title="Coverage by variable and year"
      subtitle="Share of countries with a value. Gaps are left empty in the models rather than filled with guesses."
      delay={0.05}
    >
      <div className="overflow-x-auto">
        <table className="w-full text-[11px]">
          <thead>
            <tr>
              <th className="px-2 py-1 text-left font-medium text-zinc-500">Variable</th>
              {years.map((y) => (
                <th key={y} className="px-1 py-1 text-center font-medium tabular-nums text-zinc-500">{y}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <motion.tr key={r.v} initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: i * 0.015 }}>
                <td className="whitespace-nowrap px-2 py-0.5 text-zinc-700">
                  <span className="mr-1.5 inline-block h-1.5 w-1.5 rounded-full" style={{ backgroundColor: TIER_STYLE[(tierOf.get(r.source) ?? 'research') as CatalogSource['tier']].color }} />
                  {label(r.v)}
                </td>
                {years.map((y) => {
                  const c = r.by[String(y)] ?? 0;
                  return (
                    <td key={y} className="px-0.5 py-0.5">
                      <div
                        title={`${label(r.v)}, ${y}: ${Math.round(c * 100)}% of countries`}
                        className="flex h-5 items-center justify-center rounded text-[9px] tabular-nums"
                        style={{
                          backgroundColor: c > 0 ? `rgb(37 99 235 / ${0.12 + 0.8 * c})` : 'rgb(var(--zinc-100))',
                          color: c > 0.55 ? '#fff' : 'rgb(var(--zinc-600))',
                        }}
                      >
                        {c > 0 ? Math.round(c * 100) : ''}
                      </div>
                    </td>
                  );
                })}
              </motion.tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
