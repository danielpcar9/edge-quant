import { useState } from 'react';
import { ArrowRight, CheckCircle2, X } from 'lucide-react';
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
    <section aria-label="Resumen del día" className="space-y-3 pt-3 pb-2 sm:pt-4 sm:pb-3">
      {/* First-visit dismissible welcome banner (remembered in localStorage) */}
      {!welcomeDismissed && (
        <div
          role="region"
          aria-label="Bienvenida"
          className="flex items-start justify-between gap-3 rounded-2xl border border-white/[0.10] bg-[#10192E]/90 px-3.5 py-2.5 text-xs text-[#CBD5E1] sm:items-center sm:px-4"
        >
          <p className="leading-snug">
            <strong className="text-[#F8FAFC]">ODDSLOCK</strong> compara el nivel real de cada equipo,
            bajas confirmadas y dinero profesional para detectar líneas mal ajustadas antes del cierre.
          </p>
          <button
            type="button"
            onClick={handleDismissWelcome}
            aria-label="Cerrar mensaje de bienvenida"
            className="inline-flex min-h-[44px] shrink-0 items-center gap-1 rounded-full border border-white/[0.14] bg-white/[0.05] px-3.5 py-2 text-xs font-medium text-[#CBD5E1] transition-colors hover:border-[#C8F135]/50 hover:text-[#C8F135]"
          >
            <span>Entendido</span>
            <X className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      )}

      {/* 1. Slim one-line audited KPI strip */}
      <div
        aria-label="Métricas históricas auditadas"
        className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 px-0.5 text-xs"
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
          className="inline-flex min-h-[44px] items-center gap-1 text-xs font-semibold text-[#C8F135] underline-offset-4 hover:underline"
        >
          <span>Ver auditoría</span>
          <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
        </button>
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
      />
    </section>
  );
}

interface HowItWorksSectionProps {
  clv: ClvValidationResponse | null;
  sportFilter: SportFilter;
}

/**
 * Collapsed "¿Cómo funciona?" section placed at the bottom of the page after Audit.
 */
export function HowItWorksSection({ clv, sportFilter }: HowItWorksSectionProps) {
  const bucket =
    sportFilter === 'NFL'
      ? clv?.by_sport.NFL
      : sportFilter === 'NBA'
        ? clv?.by_sport.NBA
        : clv?.overall;
  const statsOnly = clv?.breakdown.stats_only;
  const statsMarket = clv?.breakdown.stats_plus_market;

  return (
    <section aria-label="Cómo funciona" className="mt-6 sm:mt-8">
      <details className="clv-guide-details elevated-card rounded-2xl px-4 py-2 sm:px-5 sm:py-3">
        <summary className="min-h-[44px] text-sm font-semibold text-[#F8FAFC] select-none hover:text-[#C8F135]">
          ¿Cómo funciona ODDSLOCK?
        </summary>
        <div className="mt-3 space-y-4 border-t border-white/[0.08] pt-4 text-xs leading-relaxed text-[#CBD5E1]">
          <ul className="grid grid-cols-1 gap-3 md:grid-cols-3">
            <li className="flex items-start gap-2">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-teal-400" aria-hidden="true" />
              <span>
                <strong className="text-[#F8FAFC]">1. Modelo y edge (pts):</strong> estima el spread y total justos con métricas ajustadas por rival, descanso y bajas, y mide la ventaja en puntos frente al momio actual.
              </span>
            </li>
            <li className="flex items-start gap-2">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#A78BFA]" aria-hidden="true" />
              <span>
                <strong className="text-[#F8FAFC]">2. Dinero profesional:</strong> cruza discrepancias sharp (≥55% dinero con ≤50% tickets) y movimiento inverso de línea (RLM).
              </span>
            </li>
            <li className="flex items-start gap-2">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-teal-400" aria-hidden="true" />
              <span>
                <strong className="text-[#F8FAFC]">3. Selección disciplinada:</strong> clasifica en Pick (2–3 señales), Valor (1 señal estadística) o Skip cuando no hay ventaja clara.
              </span>
            </li>
          </ul>

          <div className="grid grid-cols-1 gap-3 border-t border-white/[0.08] pt-3 sm:grid-cols-2">
            <div>
              <div className="flex items-center justify-between">
                <span className="text-[#8B9BB8]">
                  Stats + RLM / Sharp (n={statsMarket?.count ?? 0})
                </span>
                <span className="mono-nums font-semibold text-teal-300">
                  {statsMarket
                    ? `${statsMarket.avg_clv_points >= 0 ? '+' : ''}${statsMarket.avg_clv_points.toFixed(2)} pts · ${statsMarket.positive_clv_pct.toFixed(0)}% CLV+`
                    : '—'}
                </span>
              </div>
              <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]">
                <div
                  className="h-full rounded-full bg-teal-400"
                  style={{
                    width: `${Math.min(100, Math.max(8, statsMarket?.positive_clv_pct ?? 0))}%`,
                  }}
                />
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between">
                <span className="text-[#8B9BB8]">
                  Solo estadísticas (n={statsOnly?.count ?? 0})
                </span>
                <span className="mono-nums font-medium text-[#F8FAFC]">
                  {statsOnly
                    ? `${statsOnly.avg_clv_points >= 0 ? '+' : ''}${statsOnly.avg_clv_points.toFixed(2)} pts · ${statsOnly.positive_clv_pct.toFixed(0)}% CLV+`
                    : '—'}
                </span>
              </div>
              <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]">
                <div
                  className="h-full rounded-full bg-[#9CA3AF]"
                  style={{
                    width: `${Math.min(100, Math.max(8, statsOnly?.positive_clv_pct ?? 0))}%`,
                  }}
                />
              </div>
            </div>
          </div>

          {bucket && bucket.count > 0 && bucket.mae_vs_closing !== undefined && (
            <p className="mono-nums border-t border-white/[0.08] pt-2.5 text-xs text-[#8B9BB8]">
              Error medio (MAE, n={bucket.count}): apertura {bucket.mae_vs_opening?.toFixed(2)} → cierre{' '}
              <strong className="text-[#F8FAFC]">{bucket.mae_vs_closing.toFixed(2)} pts</strong>
            </p>
          )}
        </div>
      </details>
    </section>
  );
}
