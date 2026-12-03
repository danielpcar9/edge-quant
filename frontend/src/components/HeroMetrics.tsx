import { useState } from 'react';
import { ArrowRight, X } from 'lucide-react';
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
  nowMs: number;
  lastUpdatedAt?: string | null;
  apiBaseUrl: string;
  staticMode?: boolean;
  trackedIds: Set<string>;
  onToggleTrack: (signal: ActiveSignal) => void;
  onOpenAudit: () => void;
  onOpenHowItWorks?: () => void;
  hasActiveFilters?: boolean;
  onResetFilters?: () => void;
  motionPaused?: boolean;
}

const WELCOME_STORAGE_KEY = 'edge_quant_welcome_dismissed_v2';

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
  nowMs,
  lastUpdatedAt,
  apiBaseUrl,
  staticMode,
  trackedIds,
  onToggleTrack,
  onOpenAudit,
  onOpenHowItWorks,
  hasActiveFilters = false,
  onResetFilters,
  motionPaused = false,
}: HeroMetricsProps) {
  const [welcomeDismissed, setWelcomeDismissed] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    try {
      return window.localStorage.getItem(WELCOME_STORAGE_KEY) === '1';
    } catch {
      return false;
    }
  });

  const handleDismissWelcome = () => {
    setWelcomeDismissed(true);
    try {
      window.localStorage.setItem(WELCOME_STORAGE_KEY, '1');
    } catch {
      // Ignore storage errors
    }
  };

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
      ? 'Auditoría Over / Under activa · se registra al cierre de los próximos partidos'
      : marketFilter === 'totals_1h'
        ? 'Auditoría Over / Under 1H activa · se registra al concluir cada primera mitad'
        : marketFilter === 'moneyline'
          ? 'Auditoría Moneyline activa · se registra al cierre de los próximos partidos'
          : 'Auditoría 1H en curso · se registra al concluir cada primera mitad';

  const winRate = bucket?.win_rate_pct ?? 0;
  const roi = bucket?.roi_pct ?? 0;
  const posClvPct = bucket?.positive_clv_pct ?? 0;
  const sampleCount = bucket?.count ?? 0;

  return (
    <section aria-label="Resumen del día" className="space-y-4 pt-3 pb-2 sm:pt-4 sm:pb-3">
      {/* Grounded mid-plane Hero Stage with huge clear headline & real KPI bar */}
      <div className="hero-depth-stage rounded-2xl px-3.5 py-3.5 sm:px-6 sm:py-5">
        <div className="hero-stagger-1 mono-nums flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] font-medium text-[#CBD5E1] sm:text-xs">
          <span
            aria-hidden="true"
            className={`live-halo-dot ${!motionPaused ? 'live-halo-dot-active' : ''}`}
          />
          <span className="font-bold tracking-wide text-[#F8FAFC]">
            {sportFilter === 'ALL' ? 'NFL · NBA · NHL' : sportFilter}
          </span>
          <span className="hidden text-white/20 sm:inline" aria-hidden="true">
            ·
          </span>
          <span className="basis-full text-[#8B9BB8] sm:basis-auto">
            {totalGamesCount} {totalGamesCount === 1 ? 'partido' : 'partidos'} ·{' '}
            <strong className={pickCount > 0 ? 'text-[#C8F135]' : 'text-[#F8FAFC]'}>
              {pickCount} {pickCount === 1 ? 'pick' : 'picks'}
            </strong>{' '}
            · {valueCount} valor
          </span>
        </div>

        <h1 className="hero-landing-title hero-stagger-2 mt-2 text-[#F8FAFC]">
          <span>LÍNEAS CON VENTAJA </span>
          <span className="text-[#C8F135]">ANTES DEL CIERRE.</span>
        </h1>

        {!welcomeDismissed && (
          <div
            role="region"
            aria-label="Bienvenida"
            className="hero-stagger-2 mt-2 flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between"
          >
            <p className="max-w-[58ch] text-xs leading-relaxed text-[#CBD5E1] sm:text-sm">
              Comparamos el modelo estadístico, bajas confirmadas y dinero profesional frente al
              mercado para detectar picks auditados con CLV.{' '}
              {onOpenHowItWorks && (
                <button
                  type="button"
                  onClick={onOpenHowItWorks}
                  className="font-semibold text-[#C8F135] underline-offset-2 hover:underline"
                >
                  Cómo funciona →
                </button>
              )}
            </p>
            <button
              type="button"
              onClick={handleDismissWelcome}
              aria-label="Cerrar mensaje de bienvenida"
              className="inline-flex min-h-[40px] shrink-0 items-center gap-1 self-start rounded-full border border-white/[0.14] bg-white/[0.05] px-3.5 py-1.5 text-xs font-medium text-[#CBD5E1] transition-colors hover:border-[#C8F135]/50 hover:text-[#C8F135] sm:min-h-[36px] sm:self-auto"
            >
              <span>Entendido</span>
              <X className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        )}

        {/* Audited KPI inset bar */}
        <div
          aria-label="Métricas históricas auditadas"
          className="hero-kpi-bar hero-stagger-3 mt-3 flex flex-wrap items-center justify-between gap-x-4 gap-y-1 rounded-xl px-3 py-1.5 text-xs sm:px-4 sm:py-2"
        >
          {sampleCount === 0 && marketBadge ? (
            <div className="mono-nums flex flex-wrap items-center gap-2 text-[#8B9BB8]">
              <span className="rounded-full border border-sky-400/45 bg-sky-500/14 px-2 py-0.5 text-[11px] font-bold text-sky-300">
                {marketBadge}
              </span>
              <span>{marketEmptyText}</span>
            </div>
          ) : (
            <div className="mono-nums flex flex-wrap items-center gap-x-2.5 gap-y-1">
              {marketBadge && (
                <span className="rounded-full border border-sky-400/45 bg-sky-500/14 px-2 py-0.5 text-[11px] font-bold text-sky-300">
                  {marketBadge}
                </span>
              )}
              <span>
                <span className="text-[#8B9BB8]">Acierto </span>
                <strong className={winRate > 52.4 ? 'text-teal-300' : 'text-[#F8FAFC]'}>
                  {winRate.toFixed(1)}%
                </strong>
              </span>
              <span className="text-white/20" aria-hidden="true">·</span>
              <span>
                <span className="text-[#8B9BB8]">Retorno </span>
                <strong className={roi > 0 ? 'text-[#C8F135]' : roi < 0 ? 'text-rose-400' : 'text-[#F8FAFC]'}>
                  <AnimatedNumber
                    value={roi}
                    format={(v) => (v >= 0 ? `+${v.toFixed(1)}%` : `${v.toFixed(1)}%`)}
                    durationMs={240}
                  />
                </strong>
              </span>
              <span className="text-white/20" aria-hidden="true">·</span>
              <span>
                <span className="text-[#8B9BB8]">CLV+ </span>
                <strong className={posClvPct >= 55 ? 'text-teal-300' : 'text-[#F8FAFC]'}>
                  {posClvPct.toFixed(1)}%
                </strong>
              </span>
              <span className="text-white/20" aria-hidden="true">·</span>
              <span className="font-semibold text-[#CBD5E1]">n={sampleCount}</span>
            </div>
          )}

          <button
            type="button"
            onClick={onOpenAudit}
            className="inline-flex min-h-[44px] items-center gap-1 text-xs font-semibold text-[#C8F135] underline-offset-4 hover:underline sm:min-h-[34px]"
          >
            <span>Ver auditoría</span>
            <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      </div>

      {/* 2. Top 5 Multi-Market Horizontal Scroll-Snap Carousel */}
      <TopFiveCarousel
        signals={topFiveSignals}
        totalGamesCount={totalGamesCount}
        pickCount={pickCount}
        valueCount={valueCount}
        nowMs={nowMs}
        lastUpdatedAt={lastUpdatedAt}
        apiBaseUrl={apiBaseUrl}
        staticMode={staticMode}
        trackedIds={trackedIds}
        onToggleTrack={onToggleTrack}
        hasActiveFilters={hasActiveFilters}
        onResetFilters={onResetFilters}
      />
    </section>
  );
}
