import { ArrowRight, CheckCircle2, HelpCircle } from 'lucide-react';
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
    <section aria-label="Resumen del día" className="space-y-3 pt-2.5 pb-1 sm:space-y-4 sm:pt-4 sm:pb-2">
      {/* Bold Editorial Desktop Headline + Audited OOS Bar (compact on 360px mobile so Pick #1 stays high) */}
      <div className="space-y-2.5">
        <div className="hidden items-end justify-between gap-4 sm:flex">
          <div>
            <h1 className="font-display-condensed text-3xl leading-[0.95] font-extrabold tracking-tight text-[#F8FAFC] lg:text-4xl">
              LÍNEAS CON VENTAJA{' '}
              <span className="text-[#C8F135]">ANTES DEL CIERRE.</span>
            </h1>
            <p className="mt-1 text-xs text-[#8B9BB8]">
              Modelo estadístico, bajas confirmadas y dinero sharp auditados contra la línea de cierre (CLV).
            </p>
          </div>
          {onOpenHowItWorks && (
            <button
              type="button"
              onClick={onOpenHowItWorks}
              className="inline-flex min-h-[36px] shrink-0 items-center gap-1.5 rounded-full border border-white/[0.12] bg-white/[0.04] px-3 text-[11px] font-semibold text-[#CBD5E1] transition-colors hover:border-[#C8F135]/45 hover:text-[#C8F135]"
            >
              <HelpCircle className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Cómo funciona</span>
            </button>
          )}
        </div>

        <h1 className="visually-hidden sm:hidden">
          ODDSLOCK — Líneas deportivas con ventaja antes del cierre auditadas con CLV
        </h1>

        <div className="trust-pill-shell overflow-hidden rounded-xl border border-teal-400/30 bg-teal-500/[0.07] sm:rounded-2xl">
          <div className="flex items-center justify-between gap-2 px-3 py-2 sm:px-4">
            <div className="mono-nums flex min-w-0 flex-1 items-center gap-2 text-[11px] sm:text-xs">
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
            </div>

            <button
              type="button"
              onClick={onOpenAudit}
              className="inline-flex min-h-[36px] shrink-0 items-center gap-1 rounded-full border border-white/[0.12] bg-white/[0.04] px-3 text-[11px] font-semibold text-[#C8F135] transition-colors hover:border-[#C8F135]/50"
            >
              <span>Auditoría</span>
              <ArrowRight className="h-3 w-3" aria-hidden="true" />
            </button>
          </div>
        </div>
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
