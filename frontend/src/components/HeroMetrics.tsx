import { Hourglass } from 'lucide-react';
import type {
  ActiveSignal,
  ClvValidationResponse,
  MarketFilter,
  PeriodFilter,
  SportFilter,
} from '../types';
import type { BankrollConfig, TrackedPick } from '../utils/trackedPicks';
import { TopFiveCarousel } from './TopFiveCarousel';

interface HeroMetricsProps {
  clv: ClvValidationResponse | null;
  clv1h?: ClvValidationResponse | null;
  periodFilter?: PeriodFilter;
  marketFilter?: MarketFilter;
  topFiveSignals: ActiveSignal[];
  totalGamesCount: number;
  actionableCount: number;
  sportFilter: SportFilter;
  topFiveHeading?: string;
  nowMs: number;
  lastUpdatedAt?: string | null;
  apiBaseUrl: string;
  staticMode?: boolean;
  trackedIds: Set<string>;
  trackedPicksById?: Map<string, TrackedPick>;
  bankroll: BankrollConfig;
  currentBankrollMxn?: number;
  oneUnitMxn?: number;
  onToggleTrack: (signal: ActiveSignal, chosenUnits?: number) => void;
  onUpdateTrackedUnits?: (signal: ActiveSignal, units: number) => void;
  hasActiveFilters?: boolean;
  onResetFilters?: () => void;
  motionPaused?: boolean;
  /** True while the first exports are still loading. */
  loading?: boolean;
  /** True mientras no se sabe cómo queda el Top 5 (pool o índice de meta.json); por defecto, `loading`. */
  topFiveLoading?: boolean;
}

/** Placeholder sized in `ch` so the loading strip wraps exactly like the final text (no layout shift). */
function AuditSkeleton({ ch }: { ch: number }) {
  return (
    <span
      aria-hidden="true"
      className="skeleton-line inline-block h-[0.9em] rounded-full align-[-0.12em]"
      style={{ width: `${ch}ch` }}
    />
  );
}

export function HeroMetrics({
  clv,
  clv1h = null,
  periodFilter = 'full',
  marketFilter = 'spreads',
  topFiveSignals,
  totalGamesCount,
  actionableCount,
  sportFilter,
  topFiveHeading = 'TOP 5 DE HOY',
  nowMs,
  lastUpdatedAt,
  apiBaseUrl,
  staticMode,
  trackedIds,
  trackedPicksById,
  bankroll,
  currentBankrollMxn = 0,
  oneUnitMxn = 0,
  onToggleTrack,
  onUpdateTrackedUnits,
  hasActiveFilters = false,
  onResetFilters,
  motionPaused = false,
  loading = false,
  topFiveLoading,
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
          ? 'Auditoría Moneyline activa · se registra al cierre'
          : 'Auditoría 1H en curso · se registra al cierre';

  const winRate = bucket?.win_rate_pct ?? 0;
  const roi = bucket?.roi_pct ?? 0;
  const posClvPct = bucket?.positive_clv_pct ?? 0;
  const sampleCount = bucket?.count ?? 0;
  const sampleTarget = activeClv?.targets?.min_sample_size ?? 150;
  const sampleComplete = sampleCount >= sampleTarget;
  const auditPending = loading && !activeClvRoot;

  return (
    <section aria-label="Resumen del día" className="space-y-2 pt-1.5 pb-1 sm:space-y-4 sm:pt-4 sm:pb-2">
      {/* Single balanced hero row on desktop: bold headline left + compact verified OOS strip right */}
      <div className="stage-dimmable flex flex-col gap-2.5 lg:flex-row lg:items-center lg:justify-between lg:gap-4">
        <h1 className="font-display-condensed hidden text-display leading-[0.95] font-extrabold tracking-tight text-[#F8FAFC] sm:block">
          LÍNEAS CON VENTAJA{' '}
          <span className="text-[#C8F135]">ANTES DEL CIERRE.</span>
        </h1>

        <h1 className="visually-hidden sm:hidden">
          ODDSLOCK — Líneas deportivas con ventaja antes del cierre auditadas al cierre del mercado
        </h1>

        <div className="trust-pill-shell overflow-hidden rounded-xl border border-teal-400/30 bg-teal-500/[0.07] sm:rounded-full lg:min-w-[46rem] lg:shrink-0">
          <div className="mono-nums flex items-center gap-2 px-3 py-1.5 text-caption sm:px-4 sm:py-2 sm:text-small">
            <span
              aria-hidden="true"
              className={`live-halo-dot shrink-0 ${!motionPaused ? 'live-halo-dot-active' : ''}`}
            />

            {sampleCount === 0 && marketBadge && !auditPending ? (              <span className="flex min-w-0 items-center gap-1.5 truncate text-[#CBD5E1]">
                <span className="shrink-0 rounded-full border border-sky-400/45 bg-sky-500/14 px-1.5 py-0.5 text-caption font-bold text-sky-300">
                  {marketBadge}
                </span>
                <span className="truncate">{marketEmptyText}</span>
              </span>
            ) : (
              <span className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5 text-[#CBD5E1]">
                <span className="inline-flex items-center gap-1 font-bold whitespace-nowrap text-teal-300">
                  <Hourglass className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span>{sampleComplete ? 'Auditoría completa' : 'En auditoría'}</span>
                </span>
                {auditPending && <span className="visually-hidden">Cargando auditoría</span>}
                <span className="font-semibold whitespace-nowrap text-[#CBD5E1]">
                  {auditPending ? (
                    <>
                      <AuditSkeleton ch={7} /> picks auditados
                    </>
                  ) : sampleComplete ? (
                    `${sampleCount} picks auditados`
                  ) : (
                    `${sampleCount} de ${sampleTarget} picks auditados`
                  )}
                </span>
                <span className="hidden text-white/20 lg:inline" aria-hidden="true">
                  ·
                </span>
                {/* 640–1023 px: corte fijo tras «picks auditados» para que la franja mida siempre 2 líneas
                    (sin depender de la fuente o de las cifras: evita saltos de layout) */}
                <span aria-hidden="true" className="hidden basis-full sm:block lg:hidden" />
                {marketBadge && (
                  <span className="shrink-0 rounded-full border border-sky-400/45 bg-sky-500/14 px-1.5 py-0.5 text-caption font-bold text-sky-300">
                    {marketBadge}
                  </span>
                )}
                <span className="whitespace-nowrap">
                  {auditPending ? (
                    <AuditSkeleton ch={4.5} />
                  ) : (
                    <strong className={`num ${winRate > 52.4 ? 'text-teal-300' : 'text-[#F8FAFC]'}`}>
                      {winRate.toFixed(1)}%
                    </strong>
                  )}{' '}
                  <span className="text-[#8B9BB8]">Acierto</span>
                </span>
                <span className="text-white/20" aria-hidden="true">
                  ·
                </span>
                <span className="whitespace-nowrap">
                  {auditPending ? (
                    <AuditSkeleton ch={4.5} />
                  ) : (
                    <strong
                      className={`num ${
                        roi > 0 ? 'text-[#C8F135]' : roi < 0 ? 'text-rose-400' : 'text-[#F8FAFC]'
                      }`}
                    >
                      {roi >= 0 ? `+${roi.toFixed(1)}%` : `${roi.toFixed(1)}%`}
                    </strong>
                  )}{' '}
                  <span className="text-[#8B9BB8]">Rendimiento</span>
                </span>
                <span className="hidden text-white/20 sm:inline" aria-hidden="true">
                  ·
                </span>
                <span className="hidden whitespace-nowrap sm:inline">
                  {auditPending ? (
                    <AuditSkeleton ch={4.5} />
                  ) : (
                    <strong className={`num ${posClvPct >= 55 ? 'text-teal-300' : 'text-[#F8FAFC]'}`}>
                      {posClvPct.toFixed(1)}%
                    </strong>
                  )}{' '}
                  <span className="text-[#8B9BB8]">Ganan al cierre</span>
                </span>
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Top 5 Multi-Market Horizontal Scroll-Snap Carousel */}
      <TopFiveCarousel
        signals={topFiveSignals}
        heading={topFiveHeading}
        totalGamesCount={totalGamesCount}
        actionableCount={actionableCount}
        nowMs={nowMs}
        lastUpdatedAt={lastUpdatedAt}
        apiBaseUrl={apiBaseUrl}
        staticMode={staticMode}
        trackedIds={trackedIds}
        trackedPicksById={trackedPicksById}
        bankroll={bankroll}
        currentBankrollMxn={currentBankrollMxn}
        oneUnitMxn={oneUnitMxn}
        onToggleTrack={onToggleTrack}
        onUpdateTrackedUnits={onUpdateTrackedUnits}
        hasActiveFilters={hasActiveFilters}
        onResetFilters={onResetFilters}
        loading={topFiveLoading ?? loading}
      />
    </section>
  );
}
