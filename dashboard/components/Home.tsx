import { motion } from 'framer-motion';
import React from 'react';
import { fmtCompact } from '../lib/theme';
import type { Dataset, View } from '../lib/types';
import { CountUp } from './ui';

const EASE = [0.22, 1, 0.36, 1] as const;

interface Tool {
  view: View;
  title: string;
  who: string;
  question: string;
  evidence: string;
  accent: string;
  icon: React.ReactNode;
}

const icon = (d: string) => (
  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
    <path d={d} />
  </svg>
);

export default function Home({ data, onNavigate }: { data: Dataset; onNavigate: (v: View) => void }) {
  const ew = data.early_warning.meta;
  const lab = data.labour.meta;
  const rem = data.remittance.meta;
  const bt = data.displacement.backtest.filter((r) => r.method === 'model');
  const btMean = bt.length ? bt.reduce((a, r) => a + Number(r.overlap), 0) / bt.length : null;
  const sc = rem?.scenarios_lmic ?? {};
  const cat = data.catalog;

  const tools: Tool[] = [
    {
      view: 'planner',
      title: 'Displacement planner',
      who: 'Humanitarian agencies · host governments · donors',
      question: 'A crisis has started. Where will people go, which countries will be under pressure, and what changes if a border closes?',
      evidence: btMean != null ? `${Math.round(btMean * 100)}% of refugees routed to the right countries across ${bt.length} back-tested crises` : 'Back-tested on past crises',
      accent: '#dc2626',
      icon: icon('M12 21s-7-5.5-7-11a7 7 0 0 1 14 0c0 5.5-7 11-7 11Z M12 10.5a2 2 0 1 0 0-.01'),
    },
    {
      view: 'warning',
      title: 'Early warning',
      who: 'Same teams, a year ahead',
      question: 'Which countries are likely to see a surge of people fleeing across borders next year, and which hosts should prepare?',
      evidence: ew?.surge ? `Surge detection AUC ${Number(ew.surge.auc_model).toFixed(2)} vs ${Number(ew.surge.auc_persistence).toFixed(2)} for “same as last year”` : 'Rolling back-test',
      accent: '#d97706',
      icon: icon('M12 3 2 20h20L12 3Z M12 10v4 M12 17h.01'),
    },
    {
      view: 'labour',
      title: 'Labour partners',
      who: 'Labour ministries · employers · recruiters',
      question: 'We need workers, or we have them: which partner countries fit best, and where would recruiting harm the partner’s health system?',
      evidence: lab?.validation ? `Diaspora signal tracks actual 2015–20 arrivals (median ρ ${Number(lab.validation.rho_network_only).toFixed(2)})` : 'Validated against flows',
      accent: '#2563eb',
      icon: icon('M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2 M9 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8 M22 21v-2a4 4 0 0 0-3-3.87 M16 3.13a4 4 0 0 1 0 7.75'),
    },
    {
      view: 'markets',
      title: 'Remittances & markets',
      who: 'Regulators · remittance firms · banks · consumer brands',
      question: 'What does sending money home cost, where do fees bite hardest, and how big and fast-growing is each diaspora market?',
      evidence: rem?.validation ? `Corridor estimates match reported outflows (r ${Number(rem.validation.log_correlation).toFixed(2)})` : 'World Bank data',
      accent: '#059669',
      icon: icon('M12 2v20 M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6'),
    },
    {
      view: 'brief',
      title: 'Country brief',
      who: 'Analysts · journalists · ministries',
      question: 'Everything about one country’s migration on one page: corridors, flows, risks, labour outlook and diaspora gaps.',
      evidence: 'Shareable link, CSV and PDF export',
      accent: '#7c3aed',
      icon: icon('M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z M14 2v6h6 M8 13h8 M8 17h5'),
    },
  ];

  const facts = [
    {
      value: ew?.total_forecast,
      format: (n: number) => fmtCompact(n, 1),
      text: `people forecast to be newly displaced across borders in ${ew?.forecast_year ?? ''}`,
      view: 'warning' as View,
    },
    {
      value: lab?.shrinking?.countries,
      format: (n: number) => String(Math.round(n)),
      text: `countries lose ${fmtCompact(Math.abs(lab?.shrinking?.change ?? 0))} working-age people by 2035`,
      view: 'labour' as View,
    },
    {
      value: sc.country_averages?.fees_usd,
      format: (n: number) => `$${fmtCompact(n, 0)}–${fmtCompact(sc.usd200_global_average?.fees_usd ?? n, 0)}`,
      text: 'lost to remittance fees every year by families in low- and middle-income countries',
      view: 'markets' as View,
    },
    {
      value: rem?.total_remittances_lmic_usd,
      format: (n: number) => `$${fmtCompact(n, 0)}`,
      text: `sent home by migrants in ${rem?.year ?? ''}, mapped to individual corridors`,
      view: 'markets' as View,
    },
  ];

  return (
    <div className="space-y-8">
      <section className="relative overflow-hidden rounded-2xl border border-zinc-200 bg-white px-6 py-8 sm:px-10 sm:py-10">
        <motion.div
          aria-hidden
          className="pointer-events-none absolute -right-24 -top-24 h-72 w-72 rounded-full bg-blue-500/10 blur-3xl"
          animate={{ scale: [1, 1.15, 1], opacity: [0.6, 0.9, 0.6] }}
          transition={{ duration: 8, repeat: Infinity, ease: 'easeInOut' }}
        />
        <motion.div
          aria-hidden
          className="pointer-events-none absolute -bottom-24 left-1/3 h-64 w-64 rounded-full bg-emerald-500/10 blur-3xl"
          animate={{ scale: [1.1, 1, 1.1], opacity: [0.5, 0.8, 0.5] }}
          transition={{ duration: 9, repeat: Infinity, ease: 'easeInOut' }}
        />
        <motion.h1
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, ease: EASE }}
          className="relative max-w-3xl text-2xl font-semibold tracking-tight text-zinc-900 sm:text-3xl"
        >
          Decisions about people on the move, backed by open data
        </motion.h1>
        <motion.p
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, ease: EASE, delay: 0.08 }}
          className="relative mt-3 max-w-2xl text-sm leading-relaxed text-zinc-600"
        >
          Plan for refugee arrivals, see next year’s displacement risks, find labour-mobility partners, cut the cost of sending money home and
          size diaspora markets. Every model is shown next to its back-test, and every number links to its source.
        </motion.p>

        <div className="relative mt-8 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {facts.map((f, i) => (
            <motion.button
              key={f.text}
              onClick={() => onNavigate(f.view)}
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5, ease: EASE, delay: 0.15 + i * 0.07 }}
              whileHover={{ y: -2 }}
              className="rounded-xl border border-zinc-200 bg-zinc-50/60 p-4 text-left transition-colors hover:border-zinc-300"
            >
              <div className="text-2xl font-semibold tabular-nums text-zinc-900">
                <CountUp value={f.value} format={f.format} />
              </div>
              <div className="mt-1 text-xs leading-snug text-zinc-600">{f.text}</div>
            </motion.button>
          ))}
        </div>
      </section>

      <section>
        <h2 className="mb-3 text-xs font-medium uppercase tracking-wide text-zinc-500">What do you need to do?</h2>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {tools.map((t, i) => (
            <motion.button
              key={t.view}
              onClick={() => onNavigate(t.view)}
              initial={{ opacity: 0, y: 14 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.45, ease: EASE, delay: 0.1 + i * 0.06 }}
              whileHover={{ y: -3 }}
              className="group flex flex-col rounded-xl border border-zinc-200 bg-white p-5 text-left shadow-[0_1px_2px_rgb(0_0_0/0.03)] transition-shadow hover:shadow-[0_8px_30px_-12px_rgb(0_0_0/0.18)]"
            >
              <div className="flex items-center gap-3">
                <span className="flex h-9 w-9 items-center justify-center rounded-lg" style={{ backgroundColor: `${t.accent}1a`, color: t.accent }}>
                  {t.icon}
                </span>
                <div>
                  <div className="text-sm font-semibold text-zinc-900">{t.title}</div>
                  <div className="text-[11px] text-zinc-500">{t.who}</div>
                </div>
              </div>
              <p className="mt-3 flex-1 text-sm leading-relaxed text-zinc-700">{t.question}</p>
              <div className="mt-4 flex items-center justify-between gap-3 border-t border-zinc-100 pt-3">
                <span className="text-[11px] text-zinc-500">{t.evidence}</span>
                <span className="shrink-0 text-xs font-medium transition-transform group-hover:translate-x-0.5" style={{ color: t.accent }}>
                  Open →
                </span>
              </div>
            </motion.button>
          ))}
          <motion.div
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.45, ease: EASE, delay: 0.1 + tools.length * 0.06 }}
            className="flex flex-col rounded-xl border border-dashed border-zinc-300 p-5"
          >
            <div className="text-sm font-semibold text-zinc-900">Explore the research</div>
            <p className="mt-1 text-xs text-zinc-500">The analysis the tools are built on.</p>
            <div className="mt-3 flex flex-wrap gap-1.5">
              {([
                ['overview', 'Migration map'],
                ['flows', 'Flows & corridor gaps'],
                ['drivers', 'What drives migration'],
                ['topology', 'Network structure'],
                ['distributions', 'Distributions'],
                ['comparator', 'Compare two countries'],
                ['data', 'Data & sources'],
              ] as [View, string][]).map(([v, label]) => (
                <button
                  key={v}
                  onClick={() => onNavigate(v)}
                  className="rounded-full border border-zinc-200 px-2.5 py-1 text-xs text-zinc-700 transition-colors hover:border-zinc-300 hover:bg-zinc-100"
                >
                  {label}
                </button>
              ))}
            </div>
          </motion.div>
        </div>
      </section>

      {cat && (
        <motion.button
          onClick={() => onNavigate('data')}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.5 }}
          className="flex w-full flex-wrap items-center justify-between gap-3 rounded-xl border border-zinc-200 bg-white px-5 py-3 text-left text-xs text-zinc-600 hover:border-zinc-300"
        >
          <span>
            Built on {cat.sources.length} sources: UN DESA, UNHCR, World Bank, IDMC, UCDP, Pew, CEPII, Abel &amp; Cohen and more. Coverage, licences
            and downloads are on the Data &amp; sources page.
          </span>
          <span className="font-medium text-blue-600 dark:text-blue-400">See the data →</span>
        </motion.button>
      )}
    </div>
  );
}
