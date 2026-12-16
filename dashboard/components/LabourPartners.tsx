import { AnimatePresence, motion } from 'framer-motion';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Line } from 'react-chartjs-2';
import { lineGrid } from '../lib/charts';
import { COUNTRY_LIST, getCountryGeo } from '../lib/countryGeo';
import { ACCENT, categorical, fmtCompact, fmtNum } from '../lib/theme';
import { useChartKey } from '../lib/themeContext';
import type { Dataset, LabourOutlookRow, NodeRow } from '../lib/types';
import { Card, CountUp, Empty, Segmented, Stat, selectClass } from './ui';
import WorldMap from './WorldMap';

type Mode = 'dest' | 'origin';
type Component = 'network' | 'match' | 'readiness' | 'access' | 'incentive' | 'untapped';
const COMPONENTS: Component[] = ['network', 'match', 'readiness', 'access', 'incentive', 'untapped'];

const INFO: Record<Component, { label: (m: Mode) => string; hint: (m: Mode) => string; color: string }> = {
  network: {
    label: () => 'Existing diaspora',
    hint: () => 'People from the origin already living in the destination (UN DESA 2024). The strongest sign of a corridor that works.',
    color: categorical(0),
  },
  match: {
    label: (m) => (m === 'dest' ? 'Labour supply' : 'Labour demand'),
    hint: (m) =>
      m === 'dest'
        ? 'Partner’s working-age population growth to 2035 and youth unemployment.'
        : 'Destination’s shrinking, ageing workforce to 2035, low unemployment and existing reliance on migrant workers.',
    color: categorical(2),
  },
  readiness: {
    label: () => 'Partner readiness',
    hint: () => 'Government effectiveness, political stability and schooling of the partner country.',
    color: categorical(1),
  },
  access: { label: () => 'Access', hint: () => 'Short-stay visa access, a common language and distance.', color: categorical(4) },
  incentive: { label: () => 'Income gap', hint: () => 'Destination income per head relative to the origin (PPP).', color: categorical(3) },
  untapped: {
    label: () => 'Untapped corridor',
    hint: () => 'How far the corridor falls short of what distance, language and history predict (gravity model).',
    color: categorical(5),
  },
};

const PRESETS: Record<Mode, string[]> = {
  dest: ['DEU', 'JPN', 'KOR', 'CAN', 'GBR', 'ITA', 'SAU'],
  origin: ['IND', 'PHL', 'NPL', 'KEN', 'MAR', 'BGD', 'UZB'],
};

const VISA_LABEL: Record<string, { text: string; tone: string }> = {
  visa_free: { text: 'Visa-free', tone: 'bg-emerald-500/10 text-emerald-700 dark:text-emerald-300' },
  on_arrival: { text: 'Visa on arrival', tone: 'bg-emerald-500/10 text-emerald-700 dark:text-emerald-300' },
  eta: { text: 'eTA', tone: 'bg-emerald-500/10 text-emerald-700 dark:text-emerald-300' },
  e_visa: { text: 'e-Visa', tone: 'bg-amber-500/10 text-amber-700 dark:text-amber-300' },
  required: { text: 'Visa required', tone: 'bg-zinc-100 text-zinc-600' },
  no_admission: { text: 'No admission', tone: 'bg-red-500/10 text-red-700 dark:text-red-300' },
};

interface Result {
  iso3: string;
  score: number;
  components: Record<Component, number>;
  contributions: Record<Component, number>;
  diaspora_2024: number;
  flow_2015_20: number;
  visa: string | null;
  comlang: boolean;
  colony: boolean;
  contig: boolean;
  wage_ratio: number | null;
  health_safeguard: LabourOutlookRow['health_safeguard'];
  workforce_change_pct: number | null;
}

interface Response {
  country: string;
  mode: Mode;
  context: LabourOutlookRow;
  series: { year: number; working_age: number }[];
  candidates: number;
  eligible: number;
  excluded: Record<'match' | 'readiness' | 'conflict' | 'wage' | 'safeguard', number>;
  results: Result[];
  validation: Record<string, number> | null;
}

function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const id = setTimeout(() => setV(value), ms);
    return () => clearTimeout(id);
  }, [value, ms]);
  return v;
}

export default function LabourPartners({ data, nodesByIso }: { data: Dataset; nodesByIso: Record<string, NodeRow> }) {
  const meta = data.labour.meta;
  const defaults = useMemo(() => {
    const w = meta?.default_weights ?? {};
    return {
      network: Math.round((w.network ?? 0.35) * 100),
      match: Math.round((w.supply ?? 0.2) * 100),
      readiness: Math.round((w.readiness ?? 0.2) * 100),
      access: Math.round((w.access ?? 0.1) * 100),
      incentive: Math.round((w.incentive ?? 0.05) * 100),
      untapped: Math.round((w.untapped ?? 0.1) * 100),
    } as Record<Component, number>;
  }, [meta]);
  const f = meta?.default_filters ?? { min_supply: 50, min_readiness: 20, exclude_conflict: true, min_wage_ratio: 1.5 };

  const [mode, setMode] = useState<Mode>('dest');
  const [country, setCountry] = useState('DEU');
  const [weights, setWeights] = useState<Record<Component, number>>(defaults);
  const [minMatch, setMinMatch] = useState<number>(f.min_supply);
  const [minReadiness, setMinReadiness] = useState<number>(f.min_readiness);
  const [excludeConflict, setExcludeConflict] = useState<boolean>(f.exclude_conflict);
  const [minWage, setMinWage] = useState<number>(f.min_wage_ratio);
  const [excludeSafeguard, setExcludeSafeguard] = useState(false);
  const [result, setResult] = useState<Response | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const chartKey = useChartKey();
  const abortRef = useRef<AbortController | null>(null);

  const query = useDebounced(
    { mode, country, weights, minMatch, minReadiness, excludeConflict, minWage, excludeSafeguard },
    250
  );

  useEffect(() => {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    const q = new URLSearchParams({
      country: query.country,
      mode: query.mode,
      min_match: String(query.minMatch),
      min_readiness: String(query.minReadiness),
      exclude_conflict: query.excludeConflict ? '1' : '0',
      min_wage_ratio: String(query.minWage),
      exclude_safeguard: query.excludeSafeguard ? '1' : '0',
      limit: '25',
    });
    for (const c of COMPONENTS) q.set(`w_${c}`, String(query.weights[c] / 100));
    setLoading(true);
    setError(null);
    fetch(`/api/partners?${q}`, { signal: ctrl.signal })
      .then(async (r) => {
        const body = await r.json();
        if (!r.ok) throw new Error(body?.error ?? 'Request failed');
        setResult(body);
      })
      .catch((e) => {
        if (e?.name !== 'AbortError') setError(e.message);
      })
      .finally(() => {
        if (abortRef.current === ctrl) setLoading(false);
      });
    return () => ctrl.abort();
  }, [query]);

  const switchMode = (m: Mode) => {
    setMode(m);
    setCountry(PRESETS[m][0]);
    setMinMatch(m === 'dest' ? f.min_supply : 50);
    setMinReadiness(m === 'dest' ? f.min_readiness : 0);
  };

  const outlookByIso = useMemo(() => new Map(data.labour.outlook.map((r) => [r.iso3, r])), [data.labour.outlook]);
  const risk = useMemo(() => {
    const values: Record<string, number> = {};
    for (const r of data.labour.outlook) {
      if (r.wa_change_2035_pct != null) values[r.iso3] = Math.max(-1, Math.min(1, r.wa_change_2035_pct / 25));
    }
    return {
      values,
      label: 'Working-age change to 2035',
      palette: 'diverging' as const,
      legendLow: '−25%',
      legendHigh: '+25%',
      format: (_: number, iso3: string) => {
        const r = outlookByIso.get(iso3);
        return r?.wa_change_2035_pct != null ? `${r.wa_change_2035_pct > 0 ? '+' : ''}${r.wa_change_2035_pct.toFixed(1)}%` : '—';
      },
    };
  }, [data.labour.outlook, outlookByIso]);

  const shrinking = meta?.shrinking;
  const growing = meta?.growing;
  const ctx = result?.context ?? outlookByIso.get(country);
  const geo = getCountryGeo(country);

  return (
    <div className="space-y-6">
      <motion.div
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        className="rounded-xl border border-orange-500/20 bg-gradient-to-r from-blue-600/[0.07] via-transparent to-orange-500/[0.07] px-5 py-4"
      >
        <h1 className="text-base font-semibold text-zinc-900">Labour shortages here, idle workers there: who should partner with whom?</h1>
        <p className="mt-1 max-w-3xl text-sm text-zinc-600">
          By 2035, {shrinking?.countries ?? '…'} countries will lose {fmtCompact(Math.abs(shrinking?.change ?? 0))} working-age people
          while {growing?.countries ?? '…'} others add {fmtCompact(growing?.change ?? 0)}. This tool ranks partner countries for labour-mobility
          agreements and international recruitment, using demographic projections, existing diasporas, visa access and governance, and flags
          where recruiting health workers would harm the partner.
        </p>
      </motion.div>

      <Card>
        <div className="flex flex-wrap items-end gap-4">
          <div>
            <div className="mb-1.5 text-xs font-medium text-zinc-600">I want to…</div>
            <Segmented
              ariaLabel="Mode"
              value={mode}
              onChange={switchMode}
              options={[
                { value: 'dest', label: 'Find partner countries (we need workers)' },
                { value: 'origin', label: 'Find destinations (we have workers)' },
              ]}
            />
          </div>
          <label className="block min-w-[14rem]">
            <span className="mb-1.5 block text-xs font-medium text-zinc-600">{mode === 'dest' ? 'Country that needs workers' : 'Country of origin'}</span>
            <select className={selectClass} value={country} onChange={(e) => setCountry(e.target.value)}>
              {COUNTRY_LIST.filter((c) => outlookByIso.has(c.iso3)).map((c) => (
                <option key={c.iso3} value={c.iso3}>{c.flag} {c.name}</option>
              ))}
            </select>
          </label>
          <div className="flex flex-wrap gap-1.5">
            {PRESETS[mode].map((iso) => (
              <motion.button
                key={iso}
                whileTap={{ scale: 0.95 }}
                onClick={() => setCountry(iso)}
                className={`rounded-full border px-3 py-1 text-xs transition-colors ${
                  country === iso
                    ? 'border-blue-600 bg-blue-600/10 text-blue-700 dark:text-blue-300'
                    : 'border-zinc-200 text-zinc-600 hover:border-zinc-300 hover:text-zinc-900'
                }`}
              >
                {getCountryGeo(iso).flag} {getCountryGeo(iso).name}
              </motion.button>
            ))}
          </div>
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <WorkforceCard ctx={ctx ?? null} series={result?.series ?? []} name={geo.name} chartKey={chartKey} />
        <Card
          className="lg:col-span-7"
          title="Where workforces shrink and grow, 2025–2035"
          subtitle="Change in the working-age population (15–64), World Bank projections. Click a country to select it."
          bodyClassName="p-3"
          delay={0.05}
        >
          <WorldMap
            mode="risk"
            nodes={nodesByIso}
            arcs={(result?.results ?? []).slice(0, 10).map((r) => ({
              origin: mode === 'dest' ? r.iso3 : country,
              dest: mode === 'dest' ? country : r.iso3,
              value: Math.max(1, r.score),
              color: ACCENT,
            }))}
            risk={risk}
            selected={country}
            onSelect={(iso) => iso && outlookByIso.has(iso) && setCountry(iso)}
            className="h-[300px] sm:h-[380px]"
          />
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <Card
          className="lg:col-span-8"
          title={mode === 'dest' ? `Best partner countries for ${geo.name}` : `Best destinations for workers from ${geo.name}`}
          subtitle={
            result
              ? `${result.eligible} of ${result.candidates} countries eligible under the current filters. Bars show how each signal contributes to the score.`
              : 'Ranking…'
          }
          actions={
            <AnimatePresence>
              {loading && (
                <motion.span initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="flex items-center gap-1.5 text-[11px] text-zinc-500">
                  <span className="h-3 w-3 animate-spin rounded-full border-2 border-zinc-300 border-t-blue-600" />
                  Ranking
                </motion.span>
              )}
            </AnimatePresence>
          }
          bodyClassName="px-3 pb-3 pt-2"
          delay={0.05}
        >
          {error ? (
            <Empty>{error}</Empty>
          ) : !result ? (
            <div className="h-80 animate-pulse rounded-lg bg-zinc-100" />
          ) : result.results.length === 0 ? (
            <Empty>No country passes the current filters. Loosen them on the right.</Empty>
          ) : (
            <Ranking rows={result.results} mode={mode} />
          )}
          {result && (
            <p className="mt-3 px-2 text-[11px] text-zinc-500">
              Excluded: {result.excluded.match} below the {mode === 'dest' ? 'labour-supply' : 'labour-demand'} threshold,{' '}
              {result.excluded.readiness} below the readiness threshold, {result.excluded.conflict} in active armed conflict,{' '}
              {result.excluded.wage} with too small an income gap{mode === 'dest' ? `, ${result.excluded.safeguard} meeting WHO safeguard criteria` : ''}.
            </p>
          )}
        </Card>

        <div className="space-y-6 lg:col-span-4">
          <Card
            title="Weights"
            subtitle="Set what matters for your decision"
            actions={
              <button onClick={() => setWeights(defaults)} className="rounded-md px-2 py-1 text-[11px] text-zinc-500 hover:bg-zinc-100 hover:text-zinc-800">
                Reset
              </button>
            }
            delay={0.1}
          >
            <div className="space-y-3">
              {COMPONENTS.map((c) => {
                const total = Object.values(weights).reduce((a, b) => a + b, 0) || 1;
                return (
                  <label key={c} className="block" title={INFO[c].hint(mode)}>
                    <span className="mb-1 flex items-center justify-between text-xs">
                      <span className="flex items-center gap-1.5 text-zinc-700">
                        <span className="h-2 w-2 rounded-full" style={{ backgroundColor: INFO[c].color }} />
                        {INFO[c].label(mode)}
                      </span>
                      <span className="tabular-nums text-zinc-500">{Math.round((weights[c] / total) * 100)}%</span>
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      step={5}
                      value={weights[c]}
                      onChange={(e) => setWeights((w) => ({ ...w, [c]: Number(e.target.value) }))}
                      className="w-full"
                      style={{ accentColor: INFO[c].color }}
                      aria-label={`${INFO[c].label(mode)} weight`}
                    />
                  </label>
                );
              })}
            </div>
            <p className="mt-3 text-[11px] leading-relaxed text-zinc-500">
              A government opening a new channel might weight readiness and untapped corridors; an employer recruiting quickly might weight
              the existing diaspora and access.
            </p>
          </Card>

          <Card title="Eligibility" subtitle="Which partner countries to consider" delay={0.15}>
            <div className="space-y-4 text-xs">
              <Slider
                label={mode === 'dest' ? 'Minimum labour supply' : 'Minimum labour demand'}
                value={minMatch}
                onChange={setMinMatch}
                min={0}
                max={90}
                step={5}
                format={(v) => `${v} / 100`}
              />
              <Slider label="Minimum partner readiness" value={minReadiness} onChange={setMinReadiness} min={0} max={80} step={5} format={(v) => `${v} / 100`} />
              <Slider label="Minimum income gap" value={minWage} onChange={setMinWage} min={0} max={5} step={0.25} format={(v) => `${v.toFixed(2)}×`} />
              <Toggle checked={excludeConflict} onChange={setExcludeConflict} label="Exclude countries in active armed conflict (UCDP ≥ 10 deaths per 100k)" />
              {mode === 'dest' && (
                <Toggle
                  checked={excludeSafeguard}
                  onChange={setExcludeSafeguard}
                  label="Recruiting health workers: exclude countries meeting WHO’s safeguard criteria"
                />
              )}
            </div>
          </Card>

          {result?.validation && (
            <Card title="How reliable is the ranking?" delay={0.2}>
              <p className="text-xs leading-relaxed text-zinc-600">
                Checked against where migrants actually came from in 2015–2020 (Abel &amp; Cohen) for {result.validation.destinations}{' '}
                destinations: the existing diaspora alone ranks origins with a median correlation of{' '}
                <b>{Number(result.validation.rho_network_only).toFixed(2)}</b>; the default score{' '}
                <b>{Number(result.validation.rho_default_score).toFixed(2)}</b>, with{' '}
                {Math.round(Number(result.validation.top10_default_score) * 100)}% of the actual top ten in its top ten. Visa access and income
                gaps do not predict flows on their own; they matter for spotting new corridors. The score deliberately also rewards supply and
                readiness, which past flows do not reflect.
              </p>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}

function WorkforceCard({
  ctx,
  series,
  name,
  chartKey,
}: {
  ctx: LabourOutlookRow | null;
  series: { year: number; working_age: number }[];
  name: string;
  chartKey: string;
}) {
  const observed = series.map((s) => (s.year <= 2025 ? s.working_age : null));
  const projected = series.map((s) => (s.year >= 2025 ? s.working_age : null));
  const chart = {
    labels: series.map((s) => s.year),
    datasets: [
      { label: 'Estimated', data: observed, borderColor: ACCENT, backgroundColor: 'rgba(37,99,235,0.1)', fill: true, tension: 0.3, pointRadius: 2 },
      { label: 'Projected', data: projected, borderColor: ACCENT, borderDash: [5, 4], tension: 0.3, pointRadius: 2 },
    ],
  };
  const options: any = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: { position: 'top', align: 'end' },
      tooltip: { callbacks: { label: (c: any) => ` ${c.dataset.label}: ${fmtCompact(c.raw)}` } },
    },
    scales: { x: { grid: { display: false } }, y: { grid: lineGrid, ticks: { callback: (v: number) => fmtCompact(v, 0) } } },
  };
  const change = ctx?.wa_change_2035_pct;
  const safeguard = ctx?.health_safeguard;
  return (
    <Card className="lg:col-span-5" title={`${name}: workforce outlook`} subtitle="People aged 15–64, 2000–2050" delay={0.05}>
      <div className="grid grid-cols-2 gap-x-4 gap-y-4">
        <Stat
          label="Change to 2035"
          value={<CountUp value={change} format={(n) => `${n > 0 ? '+' : ''}${n.toFixed(1)}%`} />}
          hint={ctx?.wa_change_2035 != null ? `${ctx.wa_change_2035 > 0 ? '+' : ''}${fmtCompact(ctx.wa_change_2035)} people` : undefined}
          tone={change != null && change < 0 ? 'accent' : 'default'}
        />
        <Stat
          label="Old-age dependency"
          value={ctx?.old_age_dependency_2035 != null ? `${fmtNum(ctx.old_age_dependency_2025, 0)} → ${fmtNum(ctx.old_age_dependency_2035, 0)}` : '—'}
          hint="people 65+ per 100 of working age, 2025 → 2035"
        />
        <Stat
          label="Unemployment"
          value={ctx?.unemployment != null ? `${fmtNum(ctx.unemployment, 1)}%` : '—'}
          hint={ctx?.youth_unemployment != null ? `youth ${fmtNum(ctx.youth_unemployment, 1)}%` : undefined}
        />
        <Stat
          label="Need / supply index"
          value={`${fmtNum(ctx?.need_index, 0)} / ${fmtNum(ctx?.supply_index, 0)}`}
          hint={ctx?.active_conflict ? 'in active armed conflict' : `readiness ${fmtNum(ctx?.readiness_index, 0)}`}
          tone={ctx?.active_conflict ? 'danger' : 'default'}
        />
      </div>
      <div className="mt-4 h-40">
        {series.length ? <Line key={`${chartKey}-${name}`} data={chart} options={options} /> : <div className="h-full animate-pulse rounded-lg bg-zinc-100" />}
      </div>
      {safeguard === 'meets_criteria' && (
        <p className="mt-3 rounded-lg bg-amber-500/10 px-3 py-2 text-[11px] text-amber-800 dark:text-amber-200">
          {name} meets WHO’s health-worker safeguard criteria ({fmtNum(ctx?.health_workers_per_10k, 0)} doctors, nurses and midwives per
          10,000; UHC index {fmtNum(ctx?.uhc_index, 0)}). WHO advises against actively recruiting its health workers.
        </p>
      )}
    </Card>
  );
}

function Ranking({ rows, mode }: { rows: Result[]; mode: Mode }) {
  const max = Math.max(...rows.map((r) => r.score), 1);
  return (
    <ol className="divide-y divide-zinc-100">
      <AnimatePresence initial={false}>
        {rows.map((r, i) => {
          const geo = getCountryGeo(r.iso3);
          const visa = r.visa ? VISA_LABEL[r.visa] : null;
          return (
            <motion.li
              key={r.iso3}
              layout
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.3, delay: Math.min(i * 0.02, 0.3) }}
              className="grid grid-cols-[1.75rem_minmax(0,1fr)] gap-2 px-2 py-2.5 sm:grid-cols-[1.75rem_minmax(0,14rem)_1fr_7rem]"
            >
              <span className="pt-0.5 text-xs tabular-nums text-zinc-400">{i + 1}</span>
              <div className="min-w-0">
                <div className="truncate text-sm font-medium text-zinc-900">{geo.flag} {geo.name}</div>
                <div className="mt-1 flex flex-wrap gap-1 text-[10px]">
                  {visa && <span className={`rounded px-1.5 py-0.5 ${visa.tone}`}>{visa.text}</span>}
                  {r.comlang && <span className="rounded bg-zinc-100 px-1.5 py-0.5 text-zinc-600">Common language</span>}
                  {r.colony && <span className="rounded bg-zinc-100 px-1.5 py-0.5 text-zinc-600">Colonial tie</span>}
                  {r.contig && <span className="rounded bg-zinc-100 px-1.5 py-0.5 text-zinc-600">Shared border</span>}
                  {mode === 'dest' && r.health_safeguard === 'meets_criteria' && (
                    <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-amber-700 dark:text-amber-300" title="Meets WHO health-worker safeguard criteria: avoid actively recruiting health workers">
                      ⚠ Health-worker safeguard
                    </span>
                  )}
                </div>
              </div>
              <div className="col-span-2 sm:col-span-1">
                <div className="flex h-3 overflow-hidden rounded-full bg-zinc-100" title={COMPONENTS.map((c) => `${INFO[c].label(mode)}: ${r.contributions[c].toFixed(1)}`).join('\n')}>
                  {COMPONENTS.map((c) => (
                    <motion.span
                      key={c}
                      className="h-full"
                      style={{ backgroundColor: INFO[c].color }}
                      initial={{ width: 0 }}
                      animate={{ width: `${(r.contributions[c] / max) * 100}%` }}
                      transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
                    />
                  ))}
                </div>
                <div className="mt-1 flex flex-wrap gap-x-3 text-[10px] text-zinc-500">
                  <span>Diaspora {fmtCompact(r.diaspora_2024)}</span>
                  <span>Arrivals 2015–20 {fmtCompact(r.flow_2015_20)}</span>
                  {r.workforce_change_pct != null && <span>Workforce {r.workforce_change_pct > 0 ? '+' : ''}{r.workforce_change_pct.toFixed(0)}% to 2035</span>}
                  {r.wage_ratio != null && <span>Income gap {r.wage_ratio.toFixed(1)}×</span>}
                </div>
              </div>
              <div className="hidden text-right sm:block">
                <span className="text-lg font-semibold tabular-nums text-zinc-900">{r.score.toFixed(0)}</span>
                <span className="text-[10px] text-zinc-400"> / 100</span>
              </div>
            </motion.li>
          );
        })}
      </AnimatePresence>
    </ol>
  );
}

function Slider({
  label,
  value,
  onChange,
  min,
  max,
  step,
  format,
}: {
  label: string;
  value: number;
  onChange: (v: number) => void;
  min: number;
  max: number;
  step: number;
  format: (v: number) => string;
}) {
  return (
    <label className="block">
      <span className="mb-1 flex justify-between text-zinc-600">
        <span>{label}</span>
        <span className="tabular-nums text-zinc-900">{format(value)}</span>
      </span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} className="w-full accent-blue-600" />
    </label>
  );
}

function Toggle({ checked, onChange, label }: { checked: boolean; onChange: (v: boolean) => void; label: string }) {
  return (
    <label className="flex cursor-pointer items-start gap-2.5">
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={`relative mt-0.5 h-4 w-7 shrink-0 rounded-full transition-colors ${checked ? 'bg-blue-600' : 'bg-zinc-300'}`}
      >
        <motion.span
          layout
          transition={{ type: 'spring', stiffness: 600, damping: 35 }}
          style={{ backgroundColor: '#fff' }}
          className={`absolute top-0.5 h-3 w-3 rounded-full shadow ${checked ? 'left-3.5' : 'left-0.5'}`}
        />
      </button>
      <span className="text-zinc-600">{label}</span>
    </label>
  );
}
