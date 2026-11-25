import { motion } from 'framer-motion';
import {
  ArrowDownRight,
  ArrowRight,
  CheckCircle2,
  ShieldCheck,
  Sparkles,
  Target,
} from 'lucide-react';
import type { ActiveSignalsResponse, ClvValidationResponse, SportFilter } from '../types';
import { formatGameSchedule } from '../utils/timeFormat';
import { CountUp } from './CountUp';
import { PillarDots } from './PillarDots';
import { TeamLogo } from './TeamLogo';

interface HeroMetricsProps {
  clv: ClvValidationResponse | null;
  active: ActiveSignalsResponse | null;
  sportFilter: SportFilter;
  nowMs: number;
}

const SPRING = { type: 'spring' as const, stiffness: 300, damping: 30 };

function formatLineValue(val: number, isTotals: boolean): string {
  if (isTotals) return val.toFixed(1);
  return val > 0 ? `+${val.toFixed(1)}` : val.toFixed(1);
}

export function HeroMetrics({ clv, active, sportFilter, nowMs }: HeroMetricsProps) {
  const bucket =
    sportFilter === 'NFL'
      ? clv?.by_sport.NFL
      : sportFilter === 'NBA'
        ? clv?.by_sport.NBA
        : clv?.overall;

  const avgClv = bucket?.avg_clv_points ?? 0;
  const posClvPct = bucket?.positive_clv_pct ?? 0;
  const winRate = bucket?.win_rate_pct ?? 0;
  const roi = bucket?.roi_pct ?? 0;
  const netUnits = bucket?.net_units ?? 0;
  const sampleCount = bucket?.count ?? 0;
  const minSample = clv?.targets.min_sample_size ?? 150;
  const samplePct = Math.min(100, Math.round((sampleCount / Math.max(1, minSample)) * 100));

  const pickCount = active?.summary.pick_count ?? 0;
  const maybeCount = active?.summary.maybe_count ?? 0;
  const skipCount = active?.summary.skip_count ?? 0;
  const totalToday = active?.count ?? 0;

  const statsOnly = clv?.breakdown.stats_only;
  const statsMarket = clv?.breakdown.stats_plus_market;

  const topSignal =
    active?.signals.find((s) => !s.injury_shock && s.verdict === 'PICK') ??
    active?.signals.find((s) => !s.injury_shock && s.verdict === 'MAYBE') ??
    active?.signals.find((s) => !s.injury_shock && s.stat_edge > 0) ??
    active?.signals[0] ??
    null;

  const scopeLabel = sportFilter === 'ALL' ? 'NFL + NBA' : sportFilter;

  return (
    <section aria-labelledby="hero-metrics-heading" className="pt-5 pb-8 sm:pt-10 sm:pb-12">
      <div className="grid grid-cols-1 gap-4 sm:gap-6 lg:grid-cols-12 lg:gap-8">
        {/* Left Card: Plain-language product pitch + verified track record */}
        <motion.article
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={SPRING}
          className="elevated-card relative flex flex-col justify-between overflow-hidden rounded-2xl p-4 sm:rounded-3xl sm:p-9 lg:col-span-7"
        >
          <header className="flex flex-wrap items-center justify-between gap-2">
            <span className="mono-nums inline-flex items-center gap-1.5 rounded-full border border-[#C8F135]/30 bg-[#C8F135]/10 px-2.5 py-1 text-[11px] font-semibold tracking-wider text-[#C8F135] uppercase sm:px-3">
              <Sparkles className="h-3 w-3" aria-hidden="true" />
              {scopeLabel} · Analítica en vivo
            </span>
            <span className="mono-nums inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-white/[0.03] px-2.5 py-1 text-[11px] text-[#9CA3AF] sm:px-3">
              <ShieldCheck className="h-3.5 w-3.5 text-[#C8F135]" aria-hidden="true" />
              <span>
                {sampleCount} / {minSample} picks auditados ({samplePct}%)
              </span>
            </span>
          </header>

          <div className="mt-5 sm:mt-6">
            <h2
              id="hero-metrics-heading"
              className="text-2xl leading-[1.15] font-bold tracking-tight text-[#F3F4F6] sm:text-4xl sm:leading-[1.12]"
            >
              Encuentra líneas mal puestas{' '}
              <span className="text-[#C8F135]">antes que las casas.</span>
            </h2>
            <p className="mt-2.5 max-w-xl text-sm leading-relaxed text-[#9CA3AF] sm:mt-3 sm:text-[15px]">
              Comparamos el nivel real de cada equipo, bajas confirmadas y hacia dónde entra el dinero
              profesional para decirte de forma clara en qué partidos hay valor real y en cuáles pasar.
            </p>

            {/* 3 Consumer-friendly Track Record KPIs with explicit n=sampleCount */}
            <div className="mt-5 grid grid-cols-1 gap-2.5 border-t border-white/[0.08] pt-4 sm:mt-7 sm:grid-cols-3 sm:gap-5 sm:pt-6">
              <div className="flex items-center justify-between gap-3 rounded-2xl border border-white/[0.08] bg-[#090A0D]/55 px-3.5 py-3 sm:block sm:p-3.5">
                <div className="min-w-0">
                  <p className="text-xs font-medium text-[#D1D5DB]">
                    Picks acertados <span className="mono-nums text-[#9CA3AF]">· n={sampleCount}</span>
                  </p>
                  <p className="mt-0.5 text-xs text-[#9CA3AF] sm:hidden">Meta rentable: &gt;52.4%</p>
                </div>
                <p
                  className={`mono-nums shrink-0 text-2xl font-bold sm:mt-1 sm:text-3xl ${
                    winRate > 52.4 ? 'text-emerald-400' : 'text-[#F3F4F6]'
                  }`}
                >
                  <CountUp to={winRate} decimals={1} suffix="%" />
                </p>
                <p className="mt-1 hidden text-xs text-[#9CA3AF] sm:block">Meta rentable: &gt;52.4%</p>
              </div>

              <div className="flex items-center justify-between gap-3 rounded-2xl border border-white/[0.08] bg-[#090A0D]/55 px-3.5 py-3 sm:block sm:p-3.5">
                <div className="min-w-0">
                  <p className="text-xs font-medium text-[#D1D5DB]">
                    Retorno acumulado <span className="mono-nums text-[#9CA3AF]">· n={sampleCount}</span>
                  </p>
                  <p className="mono-nums mt-0.5 text-xs text-[#9CA3AF] sm:hidden">
                    {netUnits >= 0 ? `+${netUnits.toFixed(2)}u` : `${netUnits.toFixed(2)}u`} netas
                  </p>
                </div>
                <p
                  className={`mono-nums shrink-0 text-2xl font-bold sm:mt-1 sm:text-3xl ${
                    roi > 0 ? 'text-emerald-400' : roi < 0 ? 'text-rose-400' : 'text-[#F3F4F6]'
                  }`}
                >
                  <CountUp to={roi} decimals={1} showSign suffix="%" />
                </p>
                <p className="mono-nums mt-1 hidden text-xs text-[#9CA3AF] sm:block">
                  {netUnits >= 0 ? `+${netUnits.toFixed(2)}u` : `${netUnits.toFixed(2)}u`} netas
                </p>
              </div>

              <div className="flex items-center justify-between gap-3 rounded-2xl border border-white/[0.08] bg-[#090A0D]/55 px-3.5 py-3 sm:block sm:p-3.5">
                <div className="min-w-0">
                  <p className="text-xs font-medium text-[#D1D5DB]">
                    Mejor que el cierre <span className="mono-nums text-[#9CA3AF]">· n={sampleCount}</span>
                  </p>
                  <p className="mono-nums mt-0.5 text-xs text-[#9CA3AF] sm:hidden">
                    CLV promedio {avgClv >= 0 ? `+${avgClv.toFixed(2)}` : avgClv.toFixed(2)} pts
                  </p>
                </div>
                <p
                  className={`mono-nums shrink-0 text-2xl font-bold sm:mt-1 sm:text-3xl ${
                    posClvPct >= 55 ? 'text-emerald-400' : 'text-[#F3F4F6]'
                  }`}
                >
                  <CountUp to={posClvPct} decimals={1} suffix="%" />
                </p>
                <p className="mono-nums mt-1 hidden text-xs text-[#9CA3AF] sm:block">
                  CLV promedio {avgClv >= 0 ? `+${avgClv.toFixed(2)}` : avgClv.toFixed(2)} pts
                </p>
              </div>
            </div>
          </div>

          <footer className="mt-5 flex flex-wrap items-center gap-2.5 pt-1 sm:mt-6 sm:gap-3 sm:pt-2">
            <a
              href="#active-signals-heading"
              className="inline-flex min-h-[44px] flex-1 items-center justify-center gap-2 rounded-full bg-[#C8F135] px-4 py-2 text-xs font-bold text-[#090A0D] transition-opacity hover:opacity-90 sm:flex-none sm:px-5"
            >
              <span>Ver partidos de hoy</span>
              <ArrowDownRight className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            </a>
            <a
              href="#clv-audit-heading"
              className="inline-flex min-h-[44px] flex-1 items-center justify-center gap-1.5 rounded-full border border-white/[0.12] bg-white/[0.03] px-4 py-2 text-xs font-semibold text-[#D1D5DB] transition-colors hover:border-white/25 hover:text-[#F3F4F6] sm:flex-none"
            >
              <span>Ver historial auditado</span>
              <ArrowRight className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            </a>
          </footer>
        </motion.article>

        {/* Right Card: Today's actionable radar + 3-step explanation + collapsible quant details */}
        <motion.article
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ ...SPRING, delay: 0.06 }}
          className="elevated-card flex flex-col justify-between rounded-2xl p-4 sm:rounded-3xl sm:p-8 lg:col-span-5"
        >
          <div>
            <header className="flex flex-wrap items-center justify-between gap-2">
              <span className="mono-nums inline-flex items-center gap-2 text-xs font-semibold tracking-[0.14em] text-[#9CA3AF] uppercase">
                <Target className="h-3.5 w-3.5 text-[#8B5CF6]" aria-hidden="true" />
                Radar de hoy
              </span>
              <span className="mono-nums text-[11px] text-[#9CA3AF]">
                {totalToday} {totalToday === 1 ? 'partido activo' : 'partidos activos'}
              </span>
            </header>

            {/* Today's Traffic-Light Summary */}
            <div className="mt-3.5 grid grid-cols-3 gap-2 sm:mt-4 sm:gap-2.5">
              <div className="rounded-2xl border border-[#C8F135]/25 bg-[#C8F135]/[0.07] px-2 py-2.5 text-center sm:px-3">
                <p className="mono-nums text-xl font-bold text-[#C8F135]">{pickCount}</p>
                <p className="mt-0.5 text-[11px] font-semibold text-[#F3F4F6]">PICK</p>
                <p className="text-[10px] leading-tight text-[#9CA3AF]">Alta / Muy Alta</p>
              </div>
              <div className="rounded-2xl border border-amber-300/25 bg-amber-400/[0.07] px-2 py-2.5 text-center sm:px-3">
                <p className="mono-nums text-xl font-bold text-amber-200">{maybeCount}</p>
                <p className="mt-0.5 text-[11px] font-semibold text-[#F3F4F6]">VALOR 0.5u</p>
                <p className="text-[10px] leading-tight text-[#9CA3AF]">Media unidad</p>
              </div>
              <div className="rounded-2xl border border-white/[0.07] bg-white/[0.02] px-2 py-2.5 text-center sm:px-3">
                <p className="mono-nums text-xl font-bold text-[#9CA3AF]">{skipCount}</p>
                <p className="mt-0.5 text-[11px] font-semibold text-[#D1D5DB]">SKIP</p>
                <p className="text-[10px] leading-tight text-[#6B7280]">Mejor pasar</p>
              </div>
            </div>

            {/* Best Opportunity Spotlight */}
            {topSignal && (() => {
              const sched = formatGameSchedule(topSignal.commence_time, nowMs);
              const stakeLabel =
                topSignal.stake_units > 0
                  ? `Stake ${topSignal.stake_units % 1 === 0 ? topSignal.stake_units.toFixed(1) : topSignal.stake_units}u`
                  : 'Sin apuesta';
              return (
                <div className="mt-3.5 rounded-2xl border border-white/[0.08] bg-[#090A0D]/60 p-3 sm:mt-4 sm:p-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <span className="text-xs font-semibold text-[#D1D5DB]">
                      Mayor ventaja ahora
                    </span>
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span
                        className={`mono-nums rounded-full px-2.5 py-0.5 text-xs font-bold ${
                          topSignal.verdict === 'PICK'
                            ? 'bg-[#C8F135] text-[#090A0D]'
                            : topSignal.verdict === 'MAYBE'
                              ? 'border border-amber-300/40 bg-amber-400/14 text-amber-200'
                              : 'border border-white/15 bg-white/[0.05] text-[#D1D5DB]'
                        }`}
                      >
                        {topSignal.verdict === 'PICK'
                          ? 'Pick'
                          : topSignal.verdict === 'MAYBE'
                            ? 'Valor'
                            : 'Skip'}
                      </span>
                      <PillarDots
                        pillars={topSignal.confluence_pillars}
                        score={topSignal.confluence_score}
                        compact
                      />
                    </div>
                  </div>
                  <div className="mt-2.5 flex items-center justify-between gap-3">
                    <div className="flex min-w-0 items-center gap-2.5">
                      {topSignal.market === 'spreads' && (
                        <TeamLogo
                          sport={topSignal.sport}
                          team={topSignal.recommended_team}
                          size={30}
                          framed
                        />
                      )}
                      <div className="min-w-0">
                        <p className="truncate text-sm font-bold text-[#F3F4F6]">
                          {topSignal.recommended_side}
                        </p>
                        <p className="mono-nums text-xs text-[#9CA3AF]">
                          {stakeLabel} · {sched.fullLabel}
                        </p>
                        <p className="mono-nums text-xs text-[#9CA3AF]">
                          Modelo {formatLineValue(topSignal.side_fair_line, topSignal.market === 'totals')} vs casa{' '}
                          {formatLineValue(topSignal.side_market_line, topSignal.market === 'totals')}
                        </p>
                      </div>
                    </div>
                    <span className="mono-nums shrink-0 text-lg font-bold text-emerald-400">
                      {topSignal.stat_edge >= 0 ? `+${topSignal.stat_edge.toFixed(1)}` : topSignal.stat_edge.toFixed(1)} pts
                    </span>
                  </div>
                </div>
              );
            })()}

            {/* Simple 3-Step Explainer */}
            <ul className="mt-4 space-y-2 text-xs text-[#9CA3AF]">
              <li className="flex items-start gap-2">
                <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#C8F135]" aria-hidden="true" />
                <span>
                  <strong className="text-[#F3F4F6]">1. Línea Real:</strong> estima el marcador justo con estadísticas y lesiones.
                </span>
              </li>
              <li className="flex items-start gap-2">
                <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#8B5CF6]" aria-hidden="true" />
                <span>
                  <strong className="text-[#F3F4F6]">2. Dinero profesional:</strong> detecta movimientos de línea contra el público.
                </span>
              </li>
              <li className="flex items-start gap-2">
                <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#C8F135]" aria-hidden="true" />
                <span>
                  <strong className="text-[#F3F4F6]">3. Nivel de confianza:</strong> marca <strong className="text-[#C8F135]">PICK</strong> desde 2/3 pilares (<strong className="text-[#F3F4F6]">Confianza Alta</strong>) y <strong className="text-[#C8F135]">Muy Alta · EV+</strong> cuando coinciden los 3.
                </span>
              </li>
            </ul>
          </div>

          {/* Secondary Quant Metrics tucked cleanly into native <details> */}
          <details className="clv-guide-details mt-5 rounded-2xl border border-white/[0.07] bg-white/[0.02] px-3.5 py-2.5">
            <summary className="mono-nums text-[11px] font-semibold text-[#9CA3AF] select-none hover:text-[#F3F4F6]">
              Métricas técnicas (CLV Lift y MAE)
            </summary>
            <div className="mt-3 space-y-2.5 border-t border-white/[0.06] pt-3 text-xs">
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[#9CA3AF]">
                    Stats + RLM / Sharp ({statsMarket?.count ?? 0})
                  </span>
                  <span className="mono-nums font-semibold text-[#C8F135]">
                    {statsMarket
                      ? `${statsMarket.avg_clv_points >= 0 ? '+' : ''}${statsMarket.avg_clv_points.toFixed(2)} pts · ${statsMarket.positive_clv_pct.toFixed(0)}%`
                      : '—'}
                  </span>
                </div>
                <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-white/[0.06]">
                  <div
                    className="h-full rounded-full bg-[#C8F135]"
                    style={{
                      width: `${Math.min(100, Math.max(8, statsMarket?.positive_clv_pct ?? 0))}%`,
                    }}
                  />
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[#9CA3AF]">
                    Solo Estadísticas ({statsOnly?.count ?? 0})
                  </span>
                  <span className="mono-nums font-medium text-[#F3F4F6]">
                    {statsOnly
                      ? `${statsOnly.avg_clv_points >= 0 ? '+' : ''}${statsOnly.avg_clv_points.toFixed(2)} pts · ${statsOnly.positive_clv_pct.toFixed(0)}%`
                      : '—'}
                  </span>
                </div>
                <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-white/[0.06]">
                  <div
                    className="h-full rounded-full bg-[#6B7280]"
                    style={{
                      width: `${Math.min(100, Math.max(8, statsOnly?.positive_clv_pct ?? 0))}%`,
                    }}
                  />
                </div>
              </div>

              {bucket && bucket.count > 0 && bucket.mae_vs_closing !== undefined && (
                <p className="mono-nums border-t border-white/[0.06] pt-2 text-[11px] text-[#9CA3AF]">
                  Error medio (MAE): Señal {bucket.mae_vs_opening?.toFixed(2)} → Cierre{' '}
                  <strong className="text-[#F3F4F6]">{bucket.mae_vs_closing.toFixed(2)} pts</strong>
                </p>
              )}
            </div>
          </details>
        </motion.article>
      </div>
    </section>
  );
}
