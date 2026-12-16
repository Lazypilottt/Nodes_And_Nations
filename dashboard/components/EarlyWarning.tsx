import { motion } from 'framer-motion';
import React, { useMemo, useState } from 'react';
import { Line } from 'react-chartjs-2';
import { lineGrid } from '../lib/charts';
import { getCountryGeo } from '../lib/countryGeo';
import { ACCENT, fmtCompact, fmtInt, fmtPct, riskColor } from '../lib/theme';
import { useChartKey } from '../lib/themeContext';
import type { Dataset, NodeRow, WarningRow } from '../lib/types';
import { Card, CountUp, Empty, Segmented, Stat, Table, td, th } from './ui';
import WorldMap from './WorldMap';

const EASE = [0.22, 1, 0.36, 1] as const;

function Sparkline({ values, color = '#ef4444' }: { values: number[]; color?: string }) {
  if (values.length < 2) return null;
  const w = 84;
  const h = 22;
  const max = Math.max(...values, 1);
  const pts = values.map((v, i) => `${(i / (values.length - 1)) * w},${h - (v / max) * (h - 2) - 1}`);
  return (
    <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} aria-hidden className="overflow-visible">
      <motion.polyline
        points={pts.join(' ')}
        fill="none"
        stroke={color}
        strokeWidth={1.5}
        strokeLinejoin="round"
        initial={{ pathLength: 0 }}
        animate={{ pathLength: 1 }}
        transition={{ duration: 0.9, ease: 'easeOut' }}
      />
      <circle cx={w} cy={h - (values[values.length - 1] / max) * (h - 2) - 1} r={2} fill={color} />
    </svg>
  );
}

export default function EarlyWarning({
  data,
  nodesByIso,
  onPlan,
}: {
  data: Dataset;
  nodesByIso: Record<string, NodeRow>;
  onPlan: (iso3: string, displaced: number) => void;
}) {
  const ew = data.early_warning;
  const [layer, setLayer] = useState<'surge' | 'volume'>('surge');
  const meta = ew.meta;

  const risk = useMemo(() => {
    const values: Record<string, number> = {};
    if (layer === 'surge') {
      for (const r of ew.forecast) values[r.iso3] = r.surge_probability;
      return { values, label: 'Surge probability', format: (v: number) => fmtPct(v) };
    }
    // Volume on a log scale so mid-sized crises remain visible next to Sudan
    const byIso = new Map(ew.forecast.map((r) => [r.iso3, r.predicted_new]));
    const max = Math.log1p(Math.max(...ew.forecast.map((r) => r.predicted_new), 1));
    for (const r of ew.forecast) values[r.iso3] = Math.log1p(r.predicted_new) / max;
    return { values, label: 'Forecast new displacement', format: (_: number, iso3: string) => fmtCompact(byIso.get(iso3) ?? 0) };
  }, [ew.forecast, layer]);

  const history = useMemo(() => {
    const m = new Map<string, number[]>();
    for (const h of [...ew.history].sort((a, b) => a.year - b.year)) {
      const arr = m.get(h.iso3) ?? [];
      arr.push(Number(h.displaced) || 0);
      m.set(h.iso3, arr);
    }
    return m;
  }, [ew.history]);

  if (ew.forecast.length === 0) {
    return <Card><Empty>Run notebooks/10_displacement_early_warning.py to generate the forecast.</Empty></Card>;
  }

  const watch = ew.forecast.slice(0, 12);
  const total = ew.forecast.reduce((a, r) => a + r.predicted_new, 0);
  const atRisk = ew.forecast.filter((r) => r.surge_probability >= 0.5).length;
  const forecastYear = meta?.forecast_year ?? '';
  const latest = Number(forecastYear) - 1;

  return (
    <div className="space-y-6">
      <motion.div
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        className="rounded-xl border border-red-500/20 bg-gradient-to-r from-red-500/[0.07] via-transparent to-amber-500/[0.06] px-5 py-4"
      >
        <h1 className="text-base font-semibold text-zinc-900">Which crises will push people across borders in {forecastYear}, and where will they arrive?</h1>
        <p className="mt-1 max-w-3xl text-sm text-zinc-600">
          An open, back-tested early warning in the spirit of the Danish Refugee Council’s Foresight model. It combines conflict deaths
          (UCDP), internal displacement (IDMC), governance and the economy with each country’s displacement history, then routes the
          forecast through the destination model to show which host countries should prepare.
        </p>
      </motion.div>

      <Card>
        <div className="grid grid-cols-2 gap-x-4 gap-y-5 sm:grid-cols-4">
          <Stat label={`Forecast new displacement, ${forecastYear}`} value={<CountUp value={total} format={(n) => fmtCompact(n, 2)} />} hint="across borders, all origins" tone="danger" />
          <Stat label="Origins at surge risk" value={<CountUp value={atRisk} format={(n) => fmtInt(n)} />} hint={`≥ 50% chance of ${fmtCompact(meta?.surge_threshold ?? 50000)}+ newly displaced`} />
          <Stat
            label="Most exposed host"
            value={ew.hosts[0] ? `${getCountryGeo(ew.hosts[0].dest_iso3).flag} ${getCountryGeo(ew.hosts[0].dest_iso3).name}` : '—'}
            hint={ew.hosts[0] ? `${fmtCompact(Number(ew.hosts[0].expected_arrivals))} expected arrivals` : undefined}
            tone="accent"
          />
          <Stat
            label="Surge detection (back-test)"
            value={meta?.surge ? `AUC ${Number(meta.surge.auc_model).toFixed(2)}` : '—'}
            hint={meta?.surge ? `vs ${Number(meta.surge.auc_persistence).toFixed(2)} for “same as last year”` : undefined}
          />
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <Card
          className="lg:col-span-7"
          title="Risk map"
          subtitle={layer === 'surge' ? 'Probability that 50,000+ people are newly displaced across borders next year' : 'Forecast new cross-border displacement (log scale)'}
          actions={
            <Segmented
              size="xs"
              ariaLabel="Map layer"
              value={layer}
              onChange={setLayer}
              options={[
                { value: 'surge', label: 'Surge risk' },
                { value: 'volume', label: 'Volume' },
              ]}
            />
          }
          bodyClassName="p-3"
        >
          <WorldMap mode="risk" nodes={nodesByIso} arcs={[]} risk={risk} className="h-[320px] sm:h-[420px]" />
        </Card>

        <Card className="lg:col-span-5" title="Watchlist" subtitle={`Largest forecast new displacement in ${forecastYear}. Line: people displaced abroad, last 15 years.`} bodyClassName="px-2 pb-2" delay={0.05}>
          <Table>
            <thead>
              <tr>
                <th className={th}>Origin</th>
                <th className={th}>Trend</th>
                <th className={`${th} text-right`}>Forecast</th>
                <th className={th}>Surge</th>
                <th className={th} />
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-100">
              {watch.map((r, i) => (
                <WatchRow key={r.iso3} r={r} i={i} spark={history.get(r.iso3) ?? []} latest={latest} onPlan={onPlan} />
              ))}
            </tbody>
          </Table>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <HostOutlook data={data} />
        <BacktestCard data={data} />
      </div>
    </div>
  );
}

function WatchRow({
  r,
  i,
  spark,
  latest,
  onPlan,
}: {
  r: WarningRow;
  i: number;
  spark: number[];
  latest: number;
  onPlan: (iso3: string, displaced: number) => void;
}) {
  const geo = getCountryGeo(r.iso3);
  const deathsUp = r.deaths_latest > r.deaths_prev * 1.2 && r.deaths_latest > 100;
  return (
    <motion.tr
      initial={{ opacity: 0, x: -6 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ delay: i * 0.03, duration: 0.3 }}
      className="hover:bg-zinc-50"
    >
      <td className={`${td} max-w-[150px]`}>
        <div className="truncate text-xs font-medium text-zinc-900">{geo.flag} {geo.name}</div>
        <div className="truncate text-[10px] text-zinc-400">
          {fmtCompact(r.new_latest)} new in {latest}
          {deathsUp && <span className="ml-1 text-red-500">· conflict deaths ↑</span>}
        </div>
      </td>
      <td className={td}><Sparkline values={spark} /></td>
      <td className={`${td} text-right text-xs font-semibold tabular-nums text-zinc-900`}>{fmtCompact(r.predicted_new)}</td>
      <td className={td}>
        <div className="flex items-center gap-1.5">
          <div className="h-1.5 w-12 overflow-hidden rounded-full bg-zinc-100">
            <motion.div
              className="h-full rounded-full"
              style={{ backgroundColor: riskColor(r.surge_probability) }}
              initial={{ width: 0 }}
              animate={{ width: `${r.surge_probability * 100}%` }}
              transition={{ duration: 0.6, ease: EASE, delay: i * 0.03 }}
            />
          </div>
          <span className="w-8 text-[11px] tabular-nums text-zinc-600">{fmtPct(r.surge_probability)}</span>
        </div>
      </td>
      <td className={td}>
        <button
          onClick={() => onPlan(r.iso3, Math.max(50_000, Math.round(r.predicted_new / 50_000) * 50_000))}
          className="rounded-md px-2 py-0.5 text-[11px] font-medium text-blue-600 hover:bg-blue-600/10 dark:text-blue-400"
          title="Open the displacement planner for this origin"
        >
          Plan →
        </button>
      </td>
    </motion.tr>
  );
}

function HostOutlook({ data }: { data: Dataset }) {
  const hosts = data.early_warning.hosts.slice(0, 12);
  const max = Math.max(...hosts.map((h) => Number(h.expected_arrivals)), 1);
  return (
    <Card
      title="Host outlook: where new arrivals are expected"
      subtitle="Forecast new displacement from every origin × each origin’s destination shares. Pressure is arrivals per 1,000 residents."
      delay={0.05}
    >
      {hosts.length === 0 ? (
        <Empty>No host outlook</Empty>
      ) : (
        <ul className="space-y-2.5">
          {hosts.map((h, i) => {
            const geo = getCountryGeo(h.dest_iso3);
            const origins = String(h.main_origins || '')
              .split(';')
              .filter(Boolean)
              .map((x) => x.split(':')[0])
              .map((iso) => getCountryGeo(iso).name)
              .join(', ');
            return (
              <li key={h.dest_iso3} className="text-xs">
                <div className="mb-1 flex items-baseline justify-between gap-3">
                  <span className="min-w-0 truncate text-zinc-800">
                    {geo.flag} {geo.name} <span className="text-zinc-400">· from {origins}</span>
                  </span>
                  <span className="shrink-0 tabular-nums">
                    <span className="font-semibold text-zinc-900">{fmtCompact(Number(h.expected_arrivals))}</span>
                    <span className="ml-1.5 text-zinc-500">{Number(h.per_1k).toFixed(1)}/1k</span>
                  </span>
                </div>
                <div className="h-1.5 overflow-hidden rounded-full bg-zinc-100">
                  <motion.div
                    className="h-full rounded-full bg-gradient-to-r from-amber-500 to-red-500"
                    initial={{ width: 0 }}
                    animate={{ width: `${(Number(h.expected_arrivals) / max) * 100}%` }}
                    transition={{ duration: 0.7, ease: EASE, delay: i * 0.04 }}
                  />
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </Card>
  );
}

function BacktestCard({ data }: { data: Dataset }) {
  const chartKey = useChartKey();
  const ew = data.early_warning;
  const meta = ew.meta;
  const [metric, setMetric] = useState<'spearman' | 'top10_recall'>('spearman');
  const years = Array.from(new Set(ew.backtest.map((b) => Number(b.forecast_year)))).sort();
  const series = (m: 'model' | 'persistence') =>
    years.map((y) => {
      const r = ew.backtest.find((b) => Number(b.forecast_year) === y && b.method === m);
      return r ? Number(r[metric]) : null;
    });
  const mean = (m: 'model' | 'persistence') => {
    const v = series(m).filter((x): x is number => x != null);
    return v.reduce((a, b) => a + b, 0) / Math.max(1, v.length);
  };
  const chart = {
    labels: years,
    datasets: [
      { label: 'Early-warning model', data: series('model'), borderColor: ACCENT, backgroundColor: ACCENT, tension: 0.3, pointRadius: 3 },
      { label: 'Same as last year', data: series('persistence'), borderColor: '#a1a1aa', backgroundColor: '#a1a1aa', borderDash: [4, 4], tension: 0.3, pointRadius: 2.5 },
    ],
  };
  const options: any = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: { legend: { position: 'top', align: 'end' } },
    scales: {
      x: { grid: { display: false } },
      y: {
        grid: lineGrid,
        min: 0,
        max: 1,
        ticks: { callback: (v: number) => (metric === 'top10_recall' ? `${Math.round(v * 100)}%` : v.toFixed(1)) },
      },
    },
  };
  const s = meta?.surge;
  const top = ew.importance.slice(0, 6);
  const maxImp = Math.max(...top.map((t) => Number(t.importance)), 1e-6);

  return (
    <Card
      title="How good is the early warning?"
      subtitle={`Rolling back-test ${meta?.backtest_years ?? ''}: each year forecast using only earlier data.`}
      actions={
        <Segmented
          size="xs"
          ariaLabel="Metric"
          value={metric}
          onChange={setMetric}
          options={[
            { value: 'spearman', label: 'Ranking' },
            { value: 'top10_recall', label: 'Top-10 hits' },
          ]}
        />
      }
      delay={0.1}
    >
      <div className="h-44">
        <Line key={`${chartKey}-${metric}`} data={chart} options={options} />
      </div>
      <p className="mt-3 text-[11px] leading-relaxed text-zinc-600">
        {metric === 'spearman'
          ? `Rank correlation between forecast and actual new displacement across origins: model ${mean('model').toFixed(2)} vs ${mean('persistence').toFixed(2)} for “same as last year”.`
          : `Share of the ten largest actual increases that were in the forecast top ten: model ${fmtPct(mean('model'))} vs ${fmtPct(mean('persistence'))}. Next year’s volume is hard to beat by persistence; the model’s value is in spotting surges.`}
        {s &&
          ` Surge detection: AUC ${Number(s.auc_model).toFixed(2)} vs ${Number(s.auc_persistence).toFixed(2)}, and ${Number(s.auc_model_from_calm).toFixed(2)} vs ${Number(s.auc_persistence_from_calm).toFixed(2)} for countries not already in a surge. A 15-country watchlist caught ${s.onsets_in_top15_model} of ${s.onset_surges} surges that started from calm (persistence: ${s.onsets_in_top15_persistence}).`}
      </p>
      <h3 className="mb-2 mt-4 text-xs font-medium uppercase tracking-wide text-zinc-500">What raises the alarm</h3>
      <ul className="space-y-1.5">
        {top.map((t, i) => (
          <li key={t.feature} className="grid grid-cols-[minmax(0,13rem)_1fr] items-center gap-3 text-xs">
            <span className="truncate text-zinc-700">{t.label}</span>
            <span className="h-1.5 overflow-hidden rounded-full bg-zinc-100">
              <motion.span
                className="block h-full rounded-full bg-blue-600 dark:bg-blue-400"
                initial={{ width: 0 }}
                animate={{ width: `${Math.max(0, Number(t.importance) / maxImp) * 100}%` }}
                transition={{ duration: 0.6, delay: i * 0.05 }}
              />
            </span>
          </li>
        ))}
      </ul>
    </Card>
  );
}
