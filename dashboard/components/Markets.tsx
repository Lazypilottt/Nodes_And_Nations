import { AnimatePresence, motion } from 'framer-motion';
import React, { useMemo, useState } from 'react';
import useSWR from 'swr';
import { COUNTRY_LIST, getCountryGeo } from '../lib/countryGeo';
import { fetcher } from '../lib/fetcher';
import { fmtCompact, fmtInt } from '../lib/theme';
import type { Dataset, MarketRow, NodeRow, RemittanceCountry } from '../lib/types';
import { Card, CountUp, Empty, Segmented, Stat, Table, selectClass, td, th } from './ui';
import WorldMap from './WorldMap';

const EASE = [0.22, 1, 0.36, 1] as const;

const usd = (n: number | null | undefined, digits = 1) => (n == null ? '—' : `$${fmtCompact(n, digits)}`);
const money = (n: number) => `$${n.toLocaleString(undefined, { maximumFractionDigits: n < 100 ? 2 : 0 })}`;

const BASIS_TEXT: Record<string, string> = {
  both: 'average of the cost of sending to the home country and from the host country',
  receiving: 'average cost of sending to the home country',
  sending: 'average cost of sending from the host country',
  global: 'median of all countries (no country data)',
};

const CORRIDOR_PRESETS: [string, string][] = [
  ['USA', 'MEX'], ['ARE', 'IND'], ['SAU', 'PAK'], ['USA', 'NGA'], ['RUS', 'TJK'], ['GBR', 'IND'], ['USA', 'PHL'],
];

interface CorridorResponse {
  corridor: MarketRow | null;
  cost_estimate: { pct: number; basis: string };
  host_country: RemittanceCountry | null;
  home_country: RemittanceCountry | null;
  sdg_target_pct: number;
  benchmarks_pct: Record<string, number> | null;
}

interface MarketResponse {
  perspective: 'host' | 'home';
  country: string;
  totals: { corridors: number; migrants_2024: number; migrants_2015: number; remit_usd: number; fees_usd: number; savings_3pct_usd: number };
  country_info: RemittanceCountry | null;
  rows: MarketRow[];
}

export default function Markets({ data, nodesByIso }: { data: Dataset; nodesByIso: Record<string, NodeRow> }) {
  const meta = data.remittance.meta;
  const sc = meta?.scenarios_lmic ?? {};
  const low = sc.country_averages;
  const high = sc.usd200_global_average;

  const remitByIso = useMemo(() => new Map(data.remittance.countries.map((c) => [c.iso3, c])), [data.remittance.countries]);
  const risk = useMemo(() => {
    const values: Record<string, number> = {};
    for (const c of data.remittance.countries) {
      if (c.remittances_gdp_pct != null && c.remittances_gdp_pct > 0) values[c.iso3] = Math.min(1, c.remittances_gdp_pct / 25);
    }
    return {
      values,
      label: 'Remittances, % of GDP',
      palette: 'sequential' as const,
      legendLow: '0%',
      legendHigh: '25%+',
      format: (_: number, iso3: string) => {
        const c = remitByIso.get(iso3);
        return c?.remittances_gdp_pct != null ? `${c.remittances_gdp_pct.toFixed(1)}% of GDP · ${usd(c.received_usd)} received` : '—';
      },
    };
  }, [data.remittance.countries, remitByIso]);

  return (
    <div className="space-y-6">
      <motion.div
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        className="rounded-xl border border-emerald-500/20 bg-gradient-to-r from-emerald-500/[0.08] via-transparent to-blue-600/[0.06] px-5 py-4"
      >
        <h1 className="text-base font-semibold text-zinc-900">How much do migrants lose to fees, and where are the markets?</h1>
        <p className="mt-1 max-w-3xl text-sm text-zinc-600">
          Migrants sent an estimated {usd(meta?.total_remittances_lmic_usd, 0)} to low- and middle-income countries in {meta?.year ?? '2024'}.
          The UN target is to cut the cost of a remittance to {meta?.sdg_target_pct ?? 3}% by 2030. Use this to check what a transfer costs,
          find the corridors where fees bite hardest, and size diaspora communities for financial and consumer services.
        </p>
      </motion.div>

      <Card>
        <div className="grid grid-cols-2 gap-x-4 gap-y-5 lg:grid-cols-4">
          <Stat label={`Remittances to LMICs, ${meta?.year ?? ''}`} value={<CountUp value={meta?.total_remittances_lmic_usd} format={(n) => usd(n, 0)} />} hint="World Bank, allocated to corridors" tone="accent" />
          <Stat
            label="Lost to fees each year"
            value={low && high ? `${usd(low.fees_usd, 0)}–${usd(high.fees_usd, 0)}` : '—'}
            hint={low && high ? `at ${low.cost_pct.toFixed(1)}%–${high.cost_pct.toFixed(1)}% average cost` : undefined}
            tone="danger"
          />
          <Stat
            label={`Saved at the ${meta?.sdg_target_pct ?? 3}% target`}
            value={low && high ? `${usd(low.savings_usd, 0)}–${usd(high.savings_usd, 0)}` : '—'}
            hint="per year, for migrants’ families"
          />
          <Stat
            label="Allocation check"
            value={meta?.validation ? `r = ${Number(meta.validation.log_correlation).toFixed(2)}` : '—'}
            hint={meta?.validation ? `implied vs reported outflows, ${meta.validation.hosts} countries` : undefined}
          />
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <Calculator data={data} />
        <Card
          className="lg:col-span-7"
          title="Where remittances matter most"
          subtitle="Remittances received as a share of GDP (World Bank). Hover for the amount received."
          bodyClassName="p-3"
          delay={0.05}
        >
          <WorldMap mode="risk" nodes={nodesByIso} arcs={[]} risk={risk} className="h-[300px] sm:h-[360px]" />
        </Card>
      </div>

      <DiasporaExplorer />

      <SavingsCard rows={data.remittance.top_savings} />

      <Card title="Method and caveats" delay={0.1}>
        <ul className="list-disc space-y-1.5 pl-5 text-xs leading-relaxed text-zinc-600">
          <li>
            Corridor volumes split each country’s reported inflow (World Bank, {meta?.year}) across the countries where its emigrants live, in
            proportion to migrants × host income per head, the method behind the World Bank/KNOMAD bilateral matrix. Implied outflows match what
            host countries report with a log correlation of {meta?.validation ? Number(meta.validation.log_correlation).toFixed(2) : '—'}.
          </li>
          <li>
            Costs are World Bank averages for sending $200 to and from each country ({meta?.cost_years?.join('–')}). Corridor prices are not
            published openly and vary by provider and channel, so fees are shown as a range up to the global average of{' '}
            {meta?.benchmarks_pct?.usd200_global_average}% (Remittance Prices Worldwide, Q1 2025).
          </li>
          <li>Migrant numbers are UN DESA 2024 estimates; growth compares 2015 and 2024.</li>
        </ul>
      </Card>
    </div>
  );
}

function Calculator({ data }: { data: Dataset }) {
  const [host, setHost] = useState('USA');
  const [home, setHome] = useState('MEX');
  const [amount, setAmount] = useState(200);
  const [perYear, setPerYear] = useState(12);
  const { data: c } = useSWR<CorridorResponse>(`/api/markets?host=${host}&home=${home}`, fetcher, { keepPreviousData: true });

  const cost = c?.cost_estimate.pct ?? 0;
  const target = c?.sdg_target_pct ?? 3;
  const benchmark = c?.benchmarks_pct?.usd200_global_average;
  const fee = (amount * cost) / 100;
  const feeTarget = (amount * target) / 100;
  const yearly = fee * perYear;
  const yearlySaving = Math.max(0, fee - feeTarget) * perYear;
  const corridor = c?.corridor;
  const hosts = useMemo(() => COUNTRY_LIST, []);

  return (
    <Card className="lg:col-span-5" title="Transfer cost calculator" subtitle="Estimated cost of sending money home on a corridor" delay={0.05}>
      <div className="mb-3 flex flex-wrap gap-1.5">
        {CORRIDOR_PRESETS.map(([h, o]) => (
          <motion.button
            key={`${h}-${o}`}
            whileTap={{ scale: 0.95 }}
            onClick={() => {
              setHost(h);
              setHome(o);
            }}
            className={`rounded-full border px-2.5 py-0.5 text-[11px] transition-colors ${
              host === h && home === o
                ? 'border-emerald-600 bg-emerald-600/10 text-emerald-700 dark:text-emerald-300'
                : 'border-zinc-200 text-zinc-600 hover:border-zinc-300'
            }`}
          >
            {getCountryGeo(h).flag} → {getCountryGeo(o).flag}
          </motion.button>
        ))}
      </div>
      <div className="grid grid-cols-2 gap-3">
        <label className="block text-xs">
          <span className="mb-1 block font-medium text-zinc-600">From (where the migrant lives)</span>
          <select className={selectClass} value={host} onChange={(e) => setHost(e.target.value)}>
            {hosts.map((x) => (
              <option key={x.iso3} value={x.iso3}>{x.flag} {x.name}</option>
            ))}
          </select>
        </label>
        <label className="block text-xs">
          <span className="mb-1 block font-medium text-zinc-600">To (home country)</span>
          <select className={selectClass} value={home} onChange={(e) => setHome(e.target.value)}>
            {hosts.map((x) => (
              <option key={x.iso3} value={x.iso3}>{x.flag} {x.name}</option>
            ))}
          </select>
        </label>
        <label className="block text-xs">
          <span className="mb-1 flex justify-between font-medium text-zinc-600">
            <span>Amount per transfer</span>
            <span className="tabular-nums text-zinc-900">{money(amount)}</span>
          </span>
          <input type="range" min={50} max={2000} step={50} value={amount} onChange={(e) => setAmount(Number(e.target.value))} className="w-full accent-emerald-600" />
        </label>
        <label className="block text-xs">
          <span className="mb-1 flex justify-between font-medium text-zinc-600">
            <span>Transfers per year</span>
            <span className="tabular-nums text-zinc-900">{perYear}</span>
          </span>
          <input type="range" min={1} max={52} step={1} value={perYear} onChange={(e) => setPerYear(Number(e.target.value))} className="w-full accent-emerald-600" />
        </label>
      </div>

      <AnimatePresence mode="wait">
        <motion.div
          key={`${host}-${home}`}
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.25, ease: EASE }}
          className="mt-4 rounded-lg bg-zinc-50 p-4"
        >
          <div className="grid grid-cols-3 gap-3">
            <Stat label="Estimated cost" value={`${cost.toFixed(1)}%`} hint={`${money(fee)} per transfer`} tone={cost > target ? 'danger' : 'default'} />
            <Stat label="Fees per year" value={money(yearly)} hint={`${perYear} × ${money(amount)}`} />
            <Stat label={`Saved at ${target}%`} value={money(yearlySaving)} hint="per year" tone="accent" />
          </div>
          <p className="mt-3 text-[11px] leading-relaxed text-zinc-500">
            Cost estimate: {BASIS_TEXT[c?.cost_estimate.basis ?? 'global']}.{benchmark ? ` The global average for a $200 transfer is ${benchmark}%;` : ''}{' '}
            digital providers are usually cheaper than banks and cash agents. Compare providers on{' '}
            <a href="https://remittanceprices.worldbank.org/" target="_blank" rel="noreferrer" className="text-blue-600 hover:underline dark:text-blue-400">
              Remittance Prices Worldwide
            </a>
            .
          </p>
          {corridor && (
            <div className="mt-3 grid grid-cols-3 gap-3 border-t border-zinc-200 pt-3 text-xs">
              <div>
                <div className="text-zinc-500">Migrants</div>
                <div className="font-semibold tabular-nums text-zinc-900">{fmtCompact(corridor.migrants_2024)}</div>
              </div>
              <div>
                <div className="text-zinc-500">Sent home / year</div>
                <div className="font-semibold tabular-nums text-zinc-900">{usd(corridor.remit_usd)}</div>
              </div>
              <div>
                <div className="text-zinc-500">Corridor fees / year</div>
                <div className="font-semibold tabular-nums text-zinc-900">{usd(corridor.fees_usd)}</div>
              </div>
            </div>
          )}
        </motion.div>
      </AnimatePresence>
    </Card>
  );
}

type SortKey = 'migrants_2024' | 'growth_2015_24' | 'cagr_2015_24' | 'remit_usd' | 'per_migrant_usd' | 'cost_pct' | 'fees_usd';

function DiasporaExplorer() {
  const [perspective, setPerspective] = useState<'host' | 'home'>('host');
  const [country, setCountry] = useState('GBR');
  const [sort, setSort] = useState<SortKey>('migrants_2024');
  const { data: m, error } = useSWR<MarketResponse>(`/api/markets?${perspective}=${country}`, fetcher, { keepPreviousData: true });

  const switchPerspective = (p: 'host' | 'home') => {
    setPerspective(p);
    setCountry(p === 'host' ? 'GBR' : 'IND');
  };

  const rows = useMemo(
    () => (m?.rows ?? []).slice().sort((a, b) => (Number(b[sort]) || 0) - (Number(a[sort]) || 0)).slice(0, 25),
    [m, sort]
  );
  const t = m?.totals;
  const growth = t && t.migrants_2015 > 0 ? t.migrants_2024 / t.migrants_2015 - 1 : null;
  const name = getCountryGeo(country).name;

  const download = () => {
    if (!m) return;
    const header = ['home', 'host', 'migrants_2015', 'migrants_2024', 'growth_2015_24', 'annual_growth', 'remittances_usd', 'per_migrant_usd', 'cost_pct', 'fees_usd'];
    const lines = m.rows.map((r) =>
      [getCountryGeo(r.home_iso3).name, getCountryGeo(r.host_iso3).name, r.migrants_2015, r.migrants_2024, r.growth_2015_24, r.cagr_2015_24,
        r.remit_usd, r.per_migrant_usd, r.cost_pct, r.fees_usd].map((v) => `"${v ?? ''}"`).join(',')
    );
    const url = URL.createObjectURL(new Blob([[header.join(','), ...lines].join('\n')], { type: 'text/csv' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = `diaspora-markets_${perspective}_${country}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const head = (key: SortKey, label: string) => (
    <th className={`${th} cursor-pointer select-none text-right hover:text-zinc-800`} onClick={() => setSort(key)} aria-sort={sort === key ? 'descending' : undefined}>
      {label}
      {sort === key ? ' ↓' : ''}
    </th>
  );

  return (
    <Card
      title="Diaspora market sizer"
      subtitle={
        perspective === 'host'
          ? `Communities living in ${name}: size, growth and what they send home. For banks, remittance firms, telecoms, airlines and consumer brands.`
          : `Where people from ${name} live: size, growth and what they send home. For diaspora outreach, investment and consular planning.`
      }
      actions={
        <div className="flex flex-wrap items-center gap-2">
          <Segmented
            size="xs"
            ariaLabel="Perspective"
            value={perspective}
            onChange={switchPerspective}
            options={[
              { value: 'host', label: 'Communities in a country' },
              { value: 'home', label: 'A country’s diaspora' },
            ]}
          />
          <select className={`${selectClass} w-48 py-1.5 text-xs`} value={country} onChange={(e) => setCountry(e.target.value)} aria-label="Country">
            {COUNTRY_LIST.map((c) => (
              <option key={c.iso3} value={c.iso3}>{c.flag} {c.name}</option>
            ))}
          </select>
          <button onClick={download} className="rounded-lg border border-zinc-200 px-2.5 py-1.5 text-xs text-zinc-700 hover:bg-zinc-100">
            CSV
          </button>
        </div>
      }
      bodyClassName="px-3 pb-3 pt-3"
      delay={0.05}
    >
      {error ? (
        <Empty>Could not load diaspora markets.</Empty>
      ) : (
        <>
          <div className="mb-4 grid grid-cols-2 gap-x-4 gap-y-4 px-2 sm:grid-cols-4">
            <Stat label={perspective === 'host' ? 'Foreign-born residents' : 'Living abroad'} value={<CountUp value={t?.migrants_2024} format={(n) => fmtCompact(n)} />} hint="2024" />
            <Stat label="Growth since 2015" value={growth != null ? `${growth >= 0 ? '+' : ''}${(growth * 100).toFixed(0)}%` : '—'} />
            <Stat label={perspective === 'host' ? 'Sent home per year' : 'Received per year'} value={<CountUp value={t?.remit_usd} format={(n) => usd(n)} />} tone="accent" />
            <Stat label="Fees per year" value={<CountUp value={t?.fees_usd} format={(n) => usd(n)} />} hint={t ? `${usd(t.savings_3pct_usd)} saved at 3%` : undefined} />
          </div>
          <Table>
            <thead>
              <tr>
                <th className={th}>{perspective === 'host' ? 'Community from' : 'Living in'}</th>
                {head('migrants_2024', 'People 2024')}
                {head('cagr_2015_24', 'Growth / yr')}
                {head('remit_usd', 'Sent home / yr')}
                {head('per_migrant_usd', 'Per person')}
                {head('cost_pct', 'Cost')}
                {head('fees_usd', 'Fees / yr')}
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-100">
              {rows.map((r, i) => {
                const other = perspective === 'host' ? r.home_iso3 : r.host_iso3;
                const g = r.cagr_2015_24;
                return (
                  <motion.tr key={other} initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: Math.min(i * 0.015, 0.3) }} className="hover:bg-zinc-50">
                    <td className={`${td} max-w-[180px] truncate text-xs`}>{getCountryGeo(other).flag} {getCountryGeo(other).name}</td>
                    <td className={`${td} text-right text-xs font-medium tabular-nums text-zinc-900`}>{fmtInt(r.migrants_2024)}</td>
                    <td className={`${td} text-right text-xs tabular-nums ${g != null && g > 0.05 ? 'text-emerald-600 dark:text-emerald-400' : g != null && g < 0 ? 'text-zinc-400' : ''}`}>
                      {g != null ? `${g >= 0 ? '+' : ''}${(g * 100).toFixed(1)}%` : '—'}
                    </td>
                    <td className={`${td} text-right text-xs tabular-nums`}>{usd(r.remit_usd)}</td>
                    <td className={`${td} text-right text-xs tabular-nums`}>{r.per_migrant_usd != null ? `$${fmtInt(r.per_migrant_usd)}` : '—'}</td>
                    <td className={`${td} text-right text-xs tabular-nums`} title={BASIS_TEXT[r.cost_basis]}>{Number(r.cost_pct).toFixed(1)}%</td>
                    <td className={`${td} text-right text-xs tabular-nums`}>{usd(r.fees_usd)}</td>
                  </motion.tr>
                );
              })}
            </tbody>
          </Table>
          {m && m.rows.length === 0 && <Empty>No corridors with at least 500 people.</Empty>}
        </>
      )}
    </Card>
  );
}

function SavingsCard({ rows }: { rows: MarketRow[] }) {
  const max = Math.max(...rows.map((r) => r.savings_3pct_usd ?? 0), 1);
  return (
    <Card
      title="Where cutting fees would help most"
      subtitle="Yearly savings for families in low- and middle-income countries if the corridor cost fell to 3% (country-average costs)"
      delay={0.1}
    >
      {rows.length === 0 ? (
        <Empty>No data</Empty>
      ) : (
        <ul className="grid grid-cols-1 gap-x-8 gap-y-2.5 md:grid-cols-2">
          {rows.map((r, i) => (
            <li key={`${r.host_iso3}-${r.home_iso3}`} className="text-xs">
              <div className="mb-1 flex items-baseline justify-between gap-3">
                <span className="truncate text-zinc-800">
                  {getCountryGeo(r.host_iso3).flag} {getCountryGeo(r.host_iso3).name} → {getCountryGeo(r.home_iso3).flag} {getCountryGeo(r.home_iso3).name}
                </span>
                <span className="shrink-0 tabular-nums">
                  <span className="font-semibold text-zinc-900">{usd(r.savings_3pct_usd)}</span>
                  <span className="ml-1.5 text-zinc-500">{Number(r.cost_pct).toFixed(1)}% on {usd(r.remit_usd, 0)}</span>
                </span>
              </div>
              <div className="h-1.5 overflow-hidden rounded-full bg-zinc-100">
                <motion.div
                  className="h-full rounded-full bg-gradient-to-r from-emerald-500 to-blue-600"
                  initial={{ width: 0 }}
                  animate={{ width: `${((r.savings_3pct_usd ?? 0) / max) * 100}%` }}
                  transition={{ duration: 0.7, ease: EASE, delay: i * 0.03 }}
                />
              </div>
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}
