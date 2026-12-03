import { useState } from 'react';
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import { ArrowRight, CheckCircle2, ChevronDown, HelpCircle } from 'lucide-react';
import type {
  ActiveSignal,
  ClvValidationResponse,
  MarketFilter,
  PeriodFilter,
  SportFilter,
} from '../types';
import { AnimatedNumber } from './AnimatedNumber';
import { TopFiveCarousel } from './TopFiveCarousel';

interface HeroMetricsProps {
  clv: ClvValidationResponse | null;
  clv1h?: ClvValidationResponse | null;
  periodFilter?: PeriodFilter;
  marketFilter?: MarketFilter;
  topFiveSignals: ActiveSignal[];
  totalGamesCount: number;
  pickCount: number;
  valueCount: number;
  sportFilter: SportFilter;
  topFiveHeading?: string;
  nowMs: number;
  lastUpdatedAt?: string | null;
  apiBaseUrl: string;
  staticMode?: boolean;
  trackedIds: Set<string>;
  oneUnitMxn?: number;
  currentBankrollMxn?: number;
  onToggleTrack: (signal: ActiveSignal) => void;
  onOpenAudit: () => void;
  onOpenHowItWorks?: () => void;
  hasActiveFilters?: boolean;
  onResetFilters?: () => void;
  motionPaused?: boolean;
}

export function HeroMetrics({
  clv,
  clv1h = null,
  periodFilter = 'full',
  marketFilter = 'spreads',
  topFiveSignals,
  totalGamesCount,
  pickCount,
  valueCount,
  sportFilter,
  topFiveHeading = 'TOP 5 DE HOY',
  nowMs,
  lastUpdatedAt,
  apiBaseUrl,
  staticMode,
  trackedIds,
  oneUnitMxn = 0,
  currentBankrollMxn = 0,
  onToggleTrack,
  onOpenAudit,
  onOpenHowItWorks,
  hasActiveFilters = false,
  onResetFilters,
  motionPaused = false,
}: HeroMetricsProps) {
  const prefersReducedMotion = useReducedMotion();
  const [trustExpanded, setTrustExpanded] = useState(false);

  const activeClvRoot = periodFilter === '1h' ? clv1h : clv;
  const isSpreadsMarket = marketFilter === 'spreads' || marketFilter === 'spreads_1h';
  const activeClv =
    activeClvRoot?.by_market?.[marketFilter] ?? (isSpreadsMarket ? activeClvRoot : null);
  const bucket =
    sportFilter === 'NFL'
      ? activeClv?.by_sport.NFL
      : sportFilter === 'NBA'
        ? activeClv?.by_sport.NBA
        : sportFilter === 'NHL'
          ? activeClv?.by_sport.NHL
          : activeClv?.overall;

  const marketBadge =
    marketFilter === 'totals'
      ? 'O/U'
      : marketFilter === 'totals_1h'
        ? 'O/U 1H'
        : marketFilter === 'moneyline'
          ? 'ML'
          : marketFilter === 'spreads_1h'
            ? '1H'
            : null;
  const marketEmptyText =
    marketFilter === 'totals'
      ? 'Auditoría O/U activa · se registra al cierre'
      : marketFilter === 'totals_1h'
        ? 'Auditoría O/U 1H activa · se registra al cierre'
        : marketFilter === 'moneyline'
          ? 'Auditoría ML activa · se registra al cierre'
          : 'Auditoría 1H en curso · se registra al cierre';

  const winRate = bucket?.win_rate_pct ?? 0;
  const roi = bucket?.roi_pct ?? 0;
  const posClvPct = bucket?.positive_clv_pct ?? 0;
  const sampleCount = bucket?.count ?? 0;

  return (
    <section aria-label="Resumen del día" className="space-y-3 pt-2.5 pb-1 sm:space-y-4 sm:pt-3.5 sm:pb-2">
      <h1 className="visually-hidden">
        ODDSLOCK — Líneas deportivas con ventaja antes del cierre auditadas con CLV
      </h1>

      {/* Compact Collapsible Verified Trust Pill (keeps Pick #1 immediately above the fold on 390px mobile!) */}
      <div className="trust-pill-shell overflow-hidden rounded-xl border border-teal-400/30 bg-teal-500/[0.07] sm:rounded-2xl">
        <div className="flex items-center justify-between gap-2 px-3 py-1.5 sm:px-4 sm:py-2">
          <button
            type="button"
            onClick={() => setTrustExpanded((prev) => !prev)}
            aria-expanded={trustExpanded}
            aria-label="Ver detalles de verificación histórica y metodología"
            className="mono-nums flex min-h-[36px] min-w-0 flex-1 items-center gap-2 text-left text-[11px] sm:text-xs"
          >
            <span
              aria-hidden="true"
              className={`live-halo-dot shrink-0 ${!motionPaused ? 'live-halo-dot-active' : ''}`}
            />

            {sampleCount === 0 && marketBadge ? (
              <span className="flex min-w-0 items-center gap-1.5 truncate text-[#CBD5E1]">
                <span className="shrink-0 rounded-full border border-sky-400/45 bg-sky-500/14 px-1.5 py-0.5 text-[10px] font-bold text-sky-300">
                  {marketBadge}
                </span>
                <span className="truncate">{marketEmptyText}</span>
              </span>
            ) : (
              <span className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5 text-[#CBD5E1]">
                <span className="hidden items-center gap-1 font-bold text-teal-300 md:inline-flex">
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span>VERIFICADO OOS</span>
                </span>
                {marketBadge && (
                  <span className="shrink-0 rounded-full border border-sky-400/45 bg-sky-500/14 px-1.5 py-0.5 text-[10px] font-bold text-sky-300">
                    {marketBadge}
                  </span>
                )}
                <span className="whitespace-nowrap">
                  <strong className={winRate > 52.4 ? 'text-teal-300' : 'text-[#F8FAFC]'}>
                    {winRate.toFixed(1)}%
                  </strong>{' '}
                  <span className="text-[#8B9BB8]">Acierto</span>
                </span>
                <span className="text-white/20" aria-hidden="true">
                  ·
                </span>
                <span className="whitespace-nowrap">
                  <strong
                    className={
                      roi > 0 ? 'text-[#C8F135]' : roi < 0 ? 'text-rose-400' : 'text-[#F8FAFC]'
                    }
                  >
                    <AnimatedNumber
                      value={roi}
                      format={(v) => (v >= 0 ? `+${v.toFixed(1)}%` : `${v.toFixed(1)}%`)}
                      durationMs={220}
                    />
                  </strong>{' '}
                  <span className="text-[#8B9BB8]">ROI</span>
                </span>
                <span className="hidden text-white/20 sm:inline" aria-hidden="true">
                  ·
                </span>
                <span className="hidden whitespace-nowrap sm:inline">
                  <strong className={posClvPct >= 55 ? 'text-teal-300' : 'text-[#F8FAFC]'}>
                    {posClvPct.toFixed(1)}%
                  </strong>{' '}
                  <span className="text-[#8B9BB8]">CLV+</span>
                </span>
                <span className="text-white/20" aria-hidden="true">
                  ·
                </span>
                <span className="font-semibold text-[#CBD5E1]">n={sampleCount}</span>
              </span>
            )}

            <ChevronDown
              className={`ml-auto h-3.5 w-3.5 shrink-0 text-[#8B9BB8] transition-transform ${
                trustExpanded ? 'rotate-180 text-[#C8F135]' : ''
              }`}
              aria-hidden="true"
            />
          </button>

          <button
            type="button"
            onClick={onOpenAudit}
            className="hidden min-h-[36px] shrink-0 items-center gap-1 rounded-full border border-white/[0.12] bg-white/[0.04] px-3 text-[11px] font-semibold text-[#C8F135] transition-colors hover:border-[#C8F135]/50 sm:inline-flex"
          >
            <span>Auditoría</span>
            <ArrowRight className="h-3 w-3" aria-hidden="true" />
          </button>
        </div>

        <AnimatePresence initial={false}>
          {trustExpanded && (
            <motion.div
              initial={prefersReducedMotion ? false : { opacity: 0, height: 0 }}
              animate={{
                opacity: 1,
                height: 'auto',
                transition: prefersReducedMotion
                  ? { duration: 0 }
                  : { duration: 0.22, ease: [0.16, 1, 0.3, 1] },
              }}
              exit={
                prefersReducedMotion
                  ? { opacity: 0, transition: { duration: 0 } }
                  : {
                      opacity: 0,
                      height: 0,
                      transition: { duration: 0.11, ease: [0.7, 0, 0.84, 0] },
                    }
              }
              className="overflow-hidden border-t border-white/[0.08]"
            >
              <div className="navy-inset space-y-2.5 border-0 px-3.5 py-3 sm:px-5 sm:py-3.5">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <p className="font-display-condensed text-xl font-extrabold tracking-wide text-[#F8FAFC] sm:text-2xl">
                    LÍNEAS CON VENTAJA{' '}
                    <span className="text-[#C8F135]">ANTES DEL CIERRE.</span>
                  </p>
                  <span className="mono-nums text-[11px] text-[#8B9BB8]">
                    {sportFilter === 'ALL' ? 'NFL · NBA · NHL' : sportFilter} · {totalGamesCount}{' '}
                    {totalGamesCount === 1 ? 'partido' : 'partidos'} ·{' '}
                    <strong className="text-[#C8F135]">{pickCount} picks</strong> · {valueCount}{' '}
                    valor
                  </span>
                </div>

                <p className="max-w-[68ch] text-xs leading-relaxed text-[#CBD5E1]">
                  Comparamos el modelo estadístico, bajas confirmadas y dinero profesional frente al
                  mercado para detectar picks auditados fuera de muestra (OOS) con valor de cierre
                  (CLV+ {posClvPct.toFixed(1)}%).
                </p>

                <div className="flex flex-wrap items-center gap-2 pt-0.5">
                  <button
                    type="button"
                    onClick={onOpenAudit}
                    className="inline-flex min-h-[38px] items-center gap-1.5 rounded-full bg-[#C8F135] px-3.5 text-xs font-bold text-[#080C18] transition-opacity hover:opacity-90"
                  >
                    <span>Ver auditoría CLV</span>
                    <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                  {onOpenHowItWorks && (
                    <button
                      type="button"
                      onClick={onOpenHowItWorks}
                      className="inline-flex min-h-[38px] items-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.04] px-3.5 text-xs font-semibold text-[#CBD5E1] transition-colors hover:border-[#C8F135]/45 hover:text-[#C8F135]"
                    >
                      <HelpCircle className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Cómo funciona el modelo</span>
                    </button>
                  )}
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {/* Top 5 Multi-Market Horizontal Scroll-Snap Carousel */}
      <TopFiveCarousel
        signals={topFiveSignals}
        heading={topFiveHeading}
        totalGamesCount={totalGamesCount}
        pickCount={pickCount}
        valueCount={valueCount}
        nowMs={nowMs}
        lastUpdatedAt={lastUpdatedAt}
        apiBaseUrl={apiBaseUrl}
        staticMode={staticMode}
        trackedIds={trackedIds}
        oneUnitMxn={oneUnitMxn}
        currentBankrollMxn={currentBankrollMxn}
        onToggleTrack={onToggleTrack}
        hasActiveFilters={hasActiveFilters}
        onResetFilters={onResetFilters}
      />
    </section>
  );
}
