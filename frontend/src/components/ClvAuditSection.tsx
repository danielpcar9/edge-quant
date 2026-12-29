import { auditRecord } from '../utils/auditRecord';
import { displayBookName } from '../utils/signalSummary';
import { useState } from 'react';
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  Flame,
  MinusCircle,
  TrendingDown,
  TrendingUp,
  XCircle,
} from 'lucide-react';
import type {
  AuditedSignalRow,
  BaseMarketFilter,
  ClvMarketReport,
  ClvValidationResponse,
  MarketFilter,
  PeriodFilter,
  SportFilter,
} from '../types';
import { CumulativeClvChart } from './CumulativeClvChart';
import { DashedTeaserCard } from './DashedTeaserCard';
import { MatchupLogos, TeamLogo } from './TeamLogo';

interface ClvAuditSectionProps {
  clvData: ClvValidationResponse | null;
  clv1hData?: ClvValidationResponse | null;
  sportFilter: SportFilter;
  initialMarket?: BaseMarketFilter;
  initialPeriod?: PeriodFilter;
  onOpenHowItWorks?: () => void;
}

type RowFilter = 'all' | 'clv_pos' | 'win' | 'loss';
type ConfirmFilter = 'all' | 'sharp' | 'rlm' | 'stats_only';

function formatSpread(val: number, decimals = 1): string {
  return val > 0 ? `+${val.toFixed(decimals)}` : val.toFixed(decimals);
}

function formatAuditValue(val: number, market: MarketFilter, decimals = 1): string {
  if (market === 'moneyline') {
    return `${val.toFixed(decimals)}%`;
  }
  if (market === 'totals' || market === 'totals_1h') {
    return val.toFixed(decimals);
  }
  return formatSpread(val, decimals);
}

function getMarketLabelEs(market: MarketFilter): string {
  if (market === 'moneyline') return 'Moneyline';
  if (market === 'totals') return 'Over / Under';
  if (market === 'totals_1h') return 'Over / Under 1H';
  if (market === 'spreads_1h') return 'Spreads 1H';
  return 'Spreads';
}

function extractTeamFromMlSide(recommendedSide: string): string {
  return recommendedSide.replace(/\s+ML(?:\s*\([^)]*\))?$/i, '').trim();
}

function parseMatchupTeams(matchup: string): [string, string] | null {
  const parts = matchup.split(' @ ');
  if (parts.length !== 2) return null;
  return [parts[0].trim(), parts[1].trim()];
}

function formatShortDate(iso: string | null): string {
  if (!iso) return '';
  try {
    return new Date(iso).toLocaleDateString('es-MX', {
      day: '2-digit',
      month: 'short',
    });
  } catch {
    return '';
  }
}

function shortMatchup(matchup: string): string {
  const parts = matchup.split(' @ ');
  if (parts.length !== 2) return matchup;
  const away = parts[0].split(' ').slice(-1)[0];
  const home = parts[1].split(' ').slice(-1)[0];
  return `${away} @ ${home}`;
}

function getModelHealthSummary(
  clvData: ClvMarketReport | null,
  sportFilter: SportFilter,
  market: MarketFilter
) {
  const bucket =
    sportFilter === 'NFL'
      ? clvData?.by_sport.NFL
      : sportFilter === 'NBA'
        ? clvData?.by_sport.NBA
        : sportFilter === 'NHL'
          ? clvData?.by_sport.NHL
          : clvData?.overall;
  const targets = clvData?.targets;
  if (!bucket || !targets || bucket.count === 0) {
    return null;
  }

  const isMoneyline = market === 'moneyline';
  // NHL puck-line CLV is graded in no-vig probability points (pp), like Moneyline
  const unitSuffix = isMoneyline || bucket.clv_unit === 'pp' ? '%' : ' pts';
  const maeUnitSuffix = isMoneyline ? '%' : ' pts';
  const avgTarget = isMoneyline
    ? 1.0
    : sportFilter === 'NFL'
      ? targets.nfl_avg_clv_target
      : sportFilter === 'NBA'
        ? targets.nba_avg_clv_target
        : sportFilter === 'NHL'
          ? (targets.nhl_avg_clv_target ?? 0.15)
          : 0.5;
  const minSample = targets.min_sample_size;
  const remaining = Math.max(0, minSample - bucket.count);
  const samplePct = Math.min(100, Math.round((bucket.count / minSample) * 100));

  const beatsClvPct = bucket.positive_clv_pct >= targets.positive_clv_pct_target;
  const beatsAvgClv = bucket.avg_clv_points >= avgTarget;
  const clvStatus: 'good' | 'mixed' | 'bad' =
    beatsClvPct && beatsAvgClv ? 'good' : beatsClvPct || beatsAvgClv ? 'mixed' : 'bad';

  const maeOpen = bucket.mae_vs_opening ?? 0;
  const maeClose = bucket.mae_vs_closing ?? 0;
  const maeConverges = maeOpen > 0 && maeClose < maeOpen;
  const atsProfitable = isMoneyline
    ? bucket.net_units > 0
    : bucket.win_rate_pct > 52.4 && bucket.net_units > 0;

  const posCount = Math.round((bucket.positive_clv_pct / 100) * bucket.count);
  let verdictTone: 'good' | 'early' | 'warn';
  let verdictTitle: string;
  let verdictText: string;

  if (clvStatus === 'good' && bucket.count >= minSample) {
    verdictTone = 'good';
    verdictTitle = 'Modelo validado';
    verdictText = `El modelo le gana al cierre en ${posCount} de ${bucket.count} picks (${bucket.positive_clv_pct.toFixed(1)}%, promedio ${formatSpread(bucket.avg_clv_points, 2)}${unitSuffix}) con muestra completa.`;
  } else if (clvStatus === 'good') {
    verdictTone = 'early';
    verdictTitle = 'Señales tempranas positivas';
    verdictText = `El modelo le gana al cierre en ${posCount} de ${bucket.count} picks (${bucket.positive_clv_pct.toFixed(1)}%, promedio ${formatSpread(bucket.avg_clv_points, 2)}${unitSuffix}). Faltan ${remaining} picks para completar la muestra mínima de ${minSample}.`;
  } else if (clvStatus === 'mixed') {
    verdictTone = 'early';
    verdictTitle = 'Desempeño mixto';
    verdictText = `El modelo le gana al cierre en ${posCount} de ${bucket.count} picks (${bucket.positive_clv_pct.toFixed(1)}%, promedio ${formatSpread(bucket.avg_clv_points, 2)}${unitSuffix}). Conviene acumular más muestra antes de ajustar pesos.`;
  } else {
    verdictTone = 'warn';
    verdictTitle = 'Debajo de meta de mercado';
    verdictText = `El modelo le gana al cierre en ${posCount} de ${bucket.count} picks (${bucket.positive_clv_pct.toFixed(1)}%, promedio ${formatSpread(bucket.avg_clv_points, 2)}${unitSuffix}), por debajo de la meta objetivo.`;
  }

  return {
    bucket,
    posCount,
    avgTarget,
    unitSuffix,
    maeUnitSuffix,
    isMoneyline,
    minSample,
    remaining,
    samplePct,
    clvStatus,
    maeOpen,
    maeClose,
    maeConverges,
    atsProfitable,
    verdictTone,
    verdictTitle,
    verdictText,
  };
}

const OUTCOME_ES = { win: 'Ganada', loss: 'Perdida', push: 'Empate' } as const;
const OUTCOME_TEXT = { win: 'text-teal-300', loss: 'text-rose-400', push: 'text-[#D1D5DB]' } as const;

/** Cómo llegó al inicio la primera señal: evita leer «Perdida» como si fuera el pick que mostraba la tarjeta. */
function AtStartLine({ row }: { row: AuditedSignalRow }) {
  const at = row.at_start;
  if (!at) return null;
  return (
    <p className="mt-0.5 text-small text-[#9CA3AF]">
      Al inicio:{' '}
      {at.state === 'skip' ? (
        'ya estaba en Skip'
      ) : at.state === 'same' && at.side === row.recommended_side ? (
        'seguía activa'
      ) : (
        <>
          {at.state === 'same' && 'seguía activa en '}
          <span className="font-semibold text-[#F3F4F6]">{at.side}</span>
          {at.outcome && <span className={OUTCOME_TEXT[at.outcome]}> · {OUTCOME_ES[at.outcome]}</span>}
        </>
      )}
    </p>
  );
}

function OutcomeBadge({
  row,
  isFirstHalf = false,
  isTotals = false,
}: {
  row: AuditedSignalRow;
  isFirstHalf?: boolean;
  isTotals?: boolean;
}) {
  const hasScore = row.away_score !== null && row.home_score !== null;
  const totalScore = hasScore ? (row.away_score ?? 0) + (row.home_score ?? 0) : null;
  const scoreLabel = hasScore ? `${row.away_score}–${row.home_score}` : null;
  const scoreDisplay = hasScore
    ? isTotals
      ? `Total ${totalScore} (${scoreLabel})`
      : `${isFirstHalf ? 'Final 1H' : 'Final'} ${scoreLabel}`
    : null;
  const unitsLabel =
    row.profit_units > 0
      ? `+${row.profit_units.toFixed(2)}u`
      : row.profit_units < 0
        ? `${row.profit_units.toFixed(2)}u`
        : '0.00u';

  if (row.outcome === 'win') {
    return (
      <div className="flex flex-col items-end">
        <span className="mono-nums inline-flex items-center gap-1 rounded-full border border-teal-400/45 bg-teal-500/15 px-2.5 py-0.5 text-small font-semibold text-teal-300">
          <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
          Ganada · {unitsLabel}
        </span>
        {scoreDisplay && (
          <span
            className="mono-nums mt-0.5 text-small text-[#9CA3AF]"
            title={`Marcador ${isFirstHalf ? 'al medio tiempo' : 'final'} (${row.matchup}): ${scoreLabel}`}
          >
            {scoreDisplay}
          </span>
        )}
      </div>
    );
  }

  if (row.outcome === 'loss') {
    return (
      <div className="flex flex-col items-end">
        <span className="mono-nums inline-flex items-center gap-1 rounded-full border border-rose-400/40 bg-rose-500/12 px-2.5 py-0.5 text-small font-semibold text-rose-200">
          <XCircle className="h-3.5 w-3.5" aria-hidden="true" />
          Perdida · {unitsLabel}
        </span>
        {scoreDisplay && (
          <span
            className="mono-nums mt-0.5 text-small text-[#9CA3AF]"
            title={`Marcador ${isFirstHalf ? 'al medio tiempo' : 'final'} (${row.matchup}): ${scoreLabel}`}
          >
            {scoreDisplay}
          </span>
        )}
      </div>
    );
  }

  if (row.outcome === 'push') {
    return (
      <div className="flex flex-col items-end">
        <span className="mono-nums inline-flex items-center gap-1 rounded-full border border-white/15 bg-white/[0.06] px-2.5 py-0.5 text-small font-semibold text-[#D1D5DB]">
          <MinusCircle className="h-3.5 w-3.5" aria-hidden="true" />
          Empate · 0.00u
        </span>
        {scoreDisplay && (
          <span className="mono-nums mt-0.5 text-small text-[#9CA3AF]">
            {scoreDisplay}
          </span>
        )}
      </div>
    );
  }

  return (
    <span className="mono-nums text-small text-[#9CA3AF]">
      {isFirstHalf ? 'Sin marcador 1H' : 'Sin marcador final'}
    </span>
  );
}

export function ClvAuditSection({
  clvData,
  clv1hData = null,
  sportFilter,
  initialMarket = 'spreads',
  initialPeriod = 'full',
  onOpenHowItWorks,
}: ClvAuditSectionProps) {
  const [auditPeriod, setAuditPeriod] = useState<PeriodFilter>(initialPeriod);
  const [auditMarket, setAuditMarket] = useState<BaseMarketFilter>(initialMarket);
  const [leagueOverride, setLeagueOverride] = useState<SportFilter | null>(null);
  const [confirmFilter, setConfirmFilter] = useState<ConfirmFilter>('all');
  const [rowFilter, setRowFilter] = useState<RowFilter>('all');
  const [showAll, setShowAll] = useState(false);
  const [lastMode, setLastMode] = useState(false);

  const isFirstHalf = auditPeriod === '1h';
  const effectiveAuditMarket: BaseMarketFilter =
    isFirstHalf && auditMarket === 'moneyline' ? 'spreads' : auditMarket;
  const resolvedMarketKey: MarketFilter = isFirstHalf
    ? effectiveAuditMarket === 'totals'
      ? 'totals_1h'
      : 'spreads_1h'
    : effectiveAuditMarket;

  const isMoneyline = resolvedMarketKey === 'moneyline';
  const isTotals = resolvedMarketKey === 'totals' || resolvedMarketKey === 'totals_1h';
  const clvUnit: 'pts' | '%' = isMoneyline ? '%' : 'pts';
  const clvUnitSuffix = isMoneyline ? '%' : ' pts';
  const marketLabelEs = getMarketLabelEs(resolvedMarketKey);

  // Resolve per-market buckets (gracefully supporting older clv.json without by_market)
  const fullSpreadsReport: ClvMarketReport | null = clvData?.by_market?.spreads ?? clvData;
  const fullTotalsReport: ClvMarketReport | null = clvData?.by_market?.totals ?? null;
  const fullMlReport: ClvMarketReport | null = clvData?.by_market?.moneyline ?? null;
  const halfSpreadsReport: ClvMarketReport | null = clv1hData?.by_market?.spreads_1h ?? clv1hData;
  const halfTotalsReport: ClvMarketReport | null = clv1hData?.by_market?.totals_1h ?? null;

  const activeClvData: ClvMarketReport | null = isFirstHalf
    ? resolvedMarketKey === 'totals_1h'
      ? halfTotalsReport
      : halfSpreadsReport
    : resolvedMarketKey === 'totals'
      ? fullTotalsReport
      : resolvedMarketKey === 'moneyline'
        ? fullMlReport
        : fullSpreadsReport;

  const lastSignals = activeClvData?.last_signals;
  const isLast = lastMode && Boolean(lastSignals);
  const countOf = (report: ClvMarketReport | null) =>
    (isLast ? report?.last_signals?.record.ALL.count : report?.overall.count) ?? 0;

  const fullCount =
    (countOf(fullSpreadsReport)) +
    (countOf(fullTotalsReport)) +
    (countOf(fullMlReport));
  const halfCount =
    (countOf(halfSpreadsReport)) +
    (countOf(halfTotalsReport));

  const marketTabs = isFirstHalf
    ? ([
        {
          id: 'spreads' as const,
          label: `Spreads (${countOf(halfSpreadsReport)})`,
          mobileLabel: `Spreads (${countOf(halfSpreadsReport)})`,
        },
        {
          id: 'totals' as const,
          label: `Over / Under (${countOf(halfTotalsReport)})`,
          mobileLabel: `O/U (${countOf(halfTotalsReport)})`,
        },
      ] as const)
    : ([
        {
          id: 'spreads' as const,
          label: `Spreads (${countOf(fullSpreadsReport)})`,
          mobileLabel: `Spreads (${countOf(fullSpreadsReport)})`,
        },
        {
          id: 'totals' as const,
          label: `Over / Under (${countOf(fullTotalsReport)})`,
          mobileLabel: `O/U (${countOf(fullTotalsReport)})`,
        },
        {
          id: 'moneyline' as const,
          label: `ML (${countOf(fullMlReport)})`,
          mobileLabel: `ML (${countOf(fullMlReport)})`,
        },
      ] as const);

  const activeLeague: SportFilter = leagueOverride ?? sportFilter;
  const health = isLast ? null : getModelHealthSummary(activeClvData, activeLeague, resolvedMarketKey);

  // La última señal no tiene cierre ni ventaja: se tomó minutos antes del inicio
  const baseRows: AuditedSignalRow[] =
    isLast && lastSignals
      ? lastSignals.rows.map((r, i) => ({ ...r, id: -i, closing_line: 0, clv_points: 0 }))
      : [...(activeClvData?.recent_signals ?? [])];
  const allRows = baseRows.sort((a, b) => {
    const ta = new Date(a.commence_time ?? a.timestamp).getTime();
    const tb = new Date(b.commence_time ?? b.timestamp).getTime();
    return tb - ta || b.id - a.id;
  });
  const sportRows = allRows.filter((r) =>
    activeLeague === 'ALL' ? true : r.sport === activeLeague
  );

  const confirmRows = sportRows.filter((r) => {
    if (confirmFilter === 'sharp') return r.sharp_money_detected;
    if (confirmFilter === 'rlm') return r.rlm_detected;
    if (confirmFilter === 'stats_only') return !r.sharp_money_detected && !r.rlm_detected;
    return true;
  });

  // Mismas filas que la tabla: el récord sigue a la liga y a la confirmación elegidas
  const lastRecord = auditRecord(confirmRows);

  const filteredRows = confirmRows.filter((r) => {
    if (rowFilter === 'clv_pos') return r.clv_points > 0;
    if (rowFilter === 'win') return r.outcome === 'win';
    if (rowFilter === 'loss') return r.outcome === 'loss';
    return true;
  });

  const visibleRows = showAll ? filteredRows : filteredRows.slice(0, 12);

  const filterCounts = {
    all: confirmRows.length,
    clv_pos: confirmRows.filter((r) => r.clv_points > 0).length,
    win: confirmRows.filter((r) => r.outcome === 'win').length,
    loss: confirmRows.filter((r) => r.outcome === 'loss').length,
  };

  const confirmCounts = {
    all: sportRows.length,
    sharp: sportRows.filter((r) => r.sharp_money_detected).length,
    rlm: sportRows.filter((r) => r.rlm_detected).length,
    stats_only: sportRows.filter((r) => !r.sharp_money_detected && !r.rlm_detected).length,
  };

  // Never chart probability points (NHL puck line) and points together: pp rows only chart on their own
  const allConfirmRowsPp =
    confirmRows.length > 0 && confirmRows.every((r) => r.clv_unit === 'pp');
  const chartUnit: 'pts' | '%' = isMoneyline || allConfirmRowsPp ? '%' : clvUnit;
  const chartRows =
    chartUnit === '%' ? confirmRows : confirmRows.filter((r) => r.clv_unit !== 'pp');

  const nflBucket = activeClvData?.by_sport.NFL ?? null;
  const nbaBucket = activeClvData?.by_sport.NBA ?? null;
  const nhlBucket = activeClvData?.by_sport.NHL ?? null;

  return (
    <section aria-labelledby="clv-audit-heading" className="mt-4 sm:mt-6">
      <div className="mb-5 flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="mono-nums text-small font-semibold tracking-[0.14em] text-[#9CA3AF] uppercase">
            Auditoría al cierre · {marketLabelEs}
          </p>
          <h2
            id="clv-audit-heading"
            className="font-display-condensed mt-1 text-display font-extrabold text-[#F8FAFC]"
          >
            Auditoría al cierre del mercado
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {/* Market selector: Spreads / Over / Under / ML */}
          <div
            role="group"
            aria-label="Seleccionar mercado de auditoría"
            className="seg-tray inline-flex items-center gap-1 rounded-full p-1"
          >
            {marketTabs.map((tab) => {
              const active = effectiveAuditMarket === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => {
                    setAuditMarket(tab.id);
                    setShowAll(false);
                  }}
                  className={`mono-nums inline-flex min-h-[44px] items-center rounded-full px-3 text-small font-semibold transition-colors sm:px-3.5 ${
                    active ? 'seg-pill-active seg-btn-active' : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
                  }`}
                >
                  <span className="sm:hidden">{tab.mobileLabel}</span>
                  <span className="hidden sm:inline">{tab.label}</span>
                </button>
              );
            })}
          </div>

          {/* Period selector: Completo / 1H */}
          <div
            role="group"
            aria-label="Seleccionar periodo de auditoría"
            className="seg-tray inline-flex items-center gap-1 rounded-full p-1"
          >
            {(
              [
                { id: 'full', label: `Completo (${fullCount})` },
                { id: '1h', label: `1H (${halfCount})` },
              ] as const
            ).map((tab) => {
              const active = auditPeriod === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => {
                    setAuditPeriod(tab.id);
                    setShowAll(false);
                  }}
                  className={`mono-nums inline-flex min-h-[44px] shrink-0 items-center whitespace-nowrap rounded-full px-3.5 text-small font-semibold transition-colors ${
                    active ? 'seg-pill-active seg-btn-active' : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>

          <span className="mono-nums hidden items-center gap-1.5 text-small text-[#9CA3AF] xl:inline-flex">
            <Activity className="h-3.5 w-3.5 text-teal-400" aria-hidden="true" />
            {isLast
              ? 'Se registra aparte y no mide ventaja al cierre'
              : isMoneyline
              ? 'Ventaja al cierre = prob. al cierre − prob. cuando lo tomamos'
              : isTotals
                ? 'Ventaja al cierre = total tomado vs total al cierre'
                : 'Ventaja al cierre = línea tomada − línea al cierre'}
          </span>
        </div>
      </div>

      {lastSignals && (
        <div className="mb-5">
          <div
            role="group"
            aria-label="Elegir qué señal auditar"
            className="seg-tray inline-flex items-center gap-1 rounded-full p-1"
          >
            {['Primera señal', 'Última al inicio'].map((label, i) => (
              <button
                key={label}
                type="button"
                aria-pressed={isLast === Boolean(i)}
                onClick={() => {
                  setLastMode(Boolean(i));
                  setRowFilter('all');
                  setShowAll(false);
                }}
                className={`inline-flex min-h-[44px] items-center whitespace-nowrap rounded-full px-3.5 text-small font-semibold transition-colors ${
                  isLast === Boolean(i) ? 'seg-pill-active seg-btn-active' : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
          <p className="mt-2 text-small text-[#9CA3AF]">
            {isLast
              ? 'El Pick o Solo modelo que mostraba la tarjeta justo antes de empezar.'
              : 'La primera señal que salió de cada partido. No cambia aunque la tarjeta cambie después.'}
          </p>
        </div>
      )}

      {/* Model Health Diagnostic Strip + Per-League CLV */}
      {isLast ? (
        lastRecord.count > 0 ? (
          <div className="elevated-card mb-5 rounded-2xl p-4 sm:rounded-3xl sm:p-6">
            <div className="grid grid-cols-3 gap-2.5">
              {[
                ['Récord', `${lastRecord.wins}-${lastRecord.losses}${lastRecord.pushes ? `-${lastRecord.pushes}` : ''}`],
                ['Unidades', `${formatSpread(lastRecord.net_units, 2)}u`],
                ['Retorno', `${formatSpread(lastRecord.roi_pct)}%`],
              ].map(([label, value]) => (
                <div key={label} className="navy-inset rounded-xl p-2.5 sm:p-3">
                  <p className="text-caption font-medium text-[#8B9BB8]">{label}</p>
                  <p className="num mt-1 text-body font-bold whitespace-nowrap text-[#F3F4F6] sm:text-title">{value}</p>
                </div>
              ))}
            </div>
            <p className="mt-3 text-small text-[#9CA3AF]">
              Récord aparte: no se suma al de la primera señal. Con menos de 150 picks influye mucho la suerte.
            </p>
          </div>
        ) : null
      ) : health ? (
        <div className="elevated-card mb-5 rounded-2xl p-4 sm:rounded-3xl sm:p-6">
          <div className="flex flex-wrap items-start justify-between gap-3 border-b border-white/[0.08] pb-4">
            <div>
              <span
                className={`mono-nums inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-small font-bold ${
                  health.verdictTone === 'good'
                    ? 'border border-teal-400/45 bg-teal-500/15 text-teal-300'
                    : health.verdictTone === 'early'
                      ? 'border border-amber-300/40 bg-amber-400/14 text-amber-200'
                      : 'border border-rose-400/35 bg-rose-500/12 text-rose-200'
                }`}
              >
                {health.verdictTitle}
              </span>
              <p className="mt-2 text-body text-[#E5E7EB]">{health.verdictText}</p>
            </div>
          </div>

          {/* Rejilla de resumen (bento §6.4): número primero, misma celda que Mis picks */}
          <div className="mt-4 grid grid-cols-2 gap-2.5 lg:grid-cols-4">
            {/* 1. Sample size */}
            <div className="navy-inset flex flex-col rounded-xl p-3">
              <p className="text-caption font-medium text-[#8B9BB8]">
                Muestra auditada
              </p>
              <p className="mono-nums mt-1 text-title font-bold text-[#F3F4F6]">
                {health.bucket.count} / {health.minSample}
              </p>
              <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-white/[0.10]">
                <div
                  className="h-full rounded-full bg-teal-400"
                  style={{ width: `${Math.max(4, health.samplePct)}%` }}
                />
              </div>
              <p className="mt-1.5 text-caption text-[#8B9BB8]">
                {health.remaining > 0
                  ? `Faltan ${health.remaining} para concluir sin sesgo`
                  : 'Muestra mínima alcanzada'}
              </p>
            </div>

            {/* 2. Beating the closing line */}
            <div className="navy-inset flex flex-col rounded-xl p-3">
              <p className="text-caption font-medium text-[#8B9BB8]">
                Le ganaron al cierre
              </p>
              <p
                className={`num mt-1 text-title font-bold ${
                  health.clvStatus === 'good'
                    ? 'text-teal-300'
                    : health.clvStatus === 'mixed'
                      ? 'text-amber-200'
                      : 'text-rose-400'
                }`}
              >
                {health.bucket.positive_clv_pct.toFixed(1)}%
              </p>
              <p className="text-small text-[#CBD5E1]">
                <span className="num font-semibold text-[#E5E7EB]">
                  {formatSpread(health.bucket.avg_clv_points, 2)}{health.unitSuffix}
                </span>{' '}
                promedio
              </p>
              <p className="mt-1.5 text-caption text-[#8B9BB8]">
                Meta: más de 55% ganándole al cierre y &gt;+{health.avgTarget.toFixed(2)}{health.unitSuffix}
              </p>
            </div>

            {/* 3. Market convergence (MAE) */}
            <div className="navy-inset flex flex-col rounded-xl p-3">
              <p className="text-caption font-medium text-[#8B9BB8]">
                Dirección del mercado
              </p>
              <p
                className={`mono-nums mt-1 text-title font-bold ${
                  health.maeConverges ? 'text-teal-300' : 'text-[#F3F4F6]'
                }`}
              >
                {health.maeOpen.toFixed(2)}→{health.maeClose.toFixed(2)}
              </p>
              <p className="text-small text-[#CBD5E1]">
                Error en {health.maeUnitSuffix.trim()}: apertura → cierre
              </p>
              <p className="mt-1.5 text-caption text-[#8B9BB8]">
                {health.maeConverges
                  ? 'El cierre converge hacia el precio del modelo'
                  : 'El cierre no converge hacia el precio del modelo'}
              </p>
            </div>

            {/* 4. Real outcome */}
            <div className="navy-inset flex flex-col rounded-xl p-3">
              <p className="text-caption font-medium text-[#8B9BB8]">
                Acierto y retorno
              </p>
              <p
                className={`mono-nums mt-1 text-title font-bold ${
                  health.atsProfitable ? 'text-teal-300' : 'text-[#F3F4F6]'
                }`}
              >
                {health.bucket.win_rate_pct.toFixed(1)}%
              </p>
              <p className="mono-nums text-small font-semibold text-[#E5E7EB]">
                {`${health.bucket.net_units >= 0 ? '+' : '−'}${Math.abs(health.bucket.net_units).toFixed(2)}u`} · ROI{' '}
                {`${health.bucket.roi_pct >= 0 ? '+' : '−'}${Math.abs(health.bucket.roi_pct).toFixed(1)}%`}
              </p>
              <p className="mt-1.5 text-caption text-[#8B9BB8]">
                {health.isMoneyline ? 'Momio tomado exacto' : 'Punto de equilibrio 52.4%'}
              </p>
            </div>
          </div>

          {/* CLV breakdown by league (NFL vs NBA vs NHL) with honest empty states, separated by hairline */}
          <p className="mt-4 border-t border-white/[0.08] pt-4 text-caption font-medium text-[#8B9BB8]">
            Ventaja al cierre por liga
          </p>
          <div className="mt-2 grid grid-cols-1 gap-3 sm:grid-cols-3">
            {(
              [
                { sport: 'NFL' as const, bucket: nflBucket },
                { sport: 'NBA' as const, bucket: nbaBucket },
                { sport: 'NHL' as const, bucket: nhlBucket },
              ]
            ).map(({ sport, bucket }) => (
              <div
                key={sport}
                className="flex flex-wrap items-center justify-between gap-2 border-l-2 border-white/[0.12] pl-3 py-0.5"
              >
                <div className="flex items-center gap-2">
                  <span className="mono-nums text-small font-bold text-[#F3F4F6]">
                    {sport}
                  </span>
                  {bucket && bucket.count > 0 && (
                    <span className="mono-nums text-small text-[#9CA3AF]">· {bucket.count} picks</span>
                  )}
                </div>
                {bucket && bucket.count > 0 ? (
                  <div className="mono-nums flex flex-wrap items-center gap-2 text-small">
                    <span
                      className={`font-bold ${
                        bucket.avg_clv_points >= 0 ? 'text-teal-300' : 'text-rose-400'
                      }`}
                    >
                      {formatSpread(bucket.avg_clv_points, 2)}
                      {bucket.clv_unit === 'pp' ? '%' : clvUnitSuffix}
                    </span>
                    <span className="text-[#9CA3AF]">·</span>
                    <span className="text-[#E5E7EB]">{bucket.positive_clv_pct.toFixed(1)}% le ganó al cierre</span>
                    <span className="text-[#9CA3AF]">·</span>
                    <span className="text-[#D1D5DB]">{bucket.win_rate_pct.toFixed(1)}% acierto</span>
                  </div>
                ) : (
                  <span className="text-small text-[#9CA3AF]">
                    Sin picks {sport} auditados todavía
                  </span>
                )}
              </div>
            ))}
          </div>

          {/* Cumulative CLV SVG Chart + Median + % Positive CLV */}
          <CumulativeClvChart rows={chartRows} unit={chartUnit} />
        </div>
      ) : (
        <DashedTeaserCard
          className="mb-5"
          compact
          previewVariant="audit"
          eyebrow={`Auditoría al cierre · ${marketLabelEs}`}
          title={
            activeLeague === 'ALL'
              ? `Sin cierres registrados en ${marketLabelEs} todavía.`
              : `Sin cierres de ${activeLeague} en ${marketLabelEs} todavía.`
          }
          description={
            isFirstHalf
              ? `En cuanto concluyan las primeras mitades de los próximos partidos, el sistema guardará automáticamente la línea de apertura/toma frente al cierre en ${marketLabelEs}.`
              : `Las señales de ${marketLabelEs} se congelan antes del inicio y se califican automáticamente contra la línea de cierre.`
          }
          primaryAction={
            activeLeague !== 'ALL'
              ? {
                  label: 'Ver todas las ligas',
                  onClick: () => setLeagueOverride('ALL'),
                  variant: 'secondary',
                }
              : onOpenHowItWorks
                ? {
                    label: 'Ver cómo funciona la auditoría',
                    onClick: onOpenHowItWorks,
                    variant: 'secondary',
                  }
                : undefined
          }
        />
      )}

      {/* Collapsible Plain-Language Guide using native <details> (flat dividers, no nested boxes) */}
      <details hidden={isLast} className="clv-guide-details elevated-card mb-5 rounded-2xl px-4 py-1.5 sm:px-5 sm:py-2.5">
        <summary className="min-h-[44px] text-small font-semibold text-[#F3F4F6] select-none hover:text-[#C8F135]">
          ¿Cómo leer esta tabla?
        </summary>
        <div className="mt-3 grid grid-cols-1 gap-4 border-t border-white/[0.08] pt-3.5 pb-2 text-small leading-relaxed text-[#D1D5DB] md:grid-cols-3">
          <div>
            <p className="font-semibold text-[#F3F4F6]">1. Qué es ganarle al cierre</p>
            <p className="mt-1">
              {isMoneyline ? (
                <>
                  Compara la probabilidad que daba el momio cuando tomamos el pick contra la del cierre del mercado. Si entraste en{' '}
                  <strong className="text-teal-300">42.5%</strong> y cerró en{' '}
                  <strong className="text-[#F3F4F6]">46.0%</strong>, tu ventaja al cierre es{' '}
                  <strong className="text-teal-300">+3.50%</strong>.
                </>
              ) : isTotals ? (
                <>
                  Compara el total que tomamos contra el total al cierre. En un <strong className="text-[#F3F4F6]">UNDER 48.5</strong> que cierra en{' '}
                  <strong className="text-[#F3F4F6]">46.5</strong>, ganaste{' '}
                  <strong className="text-teal-300">+2.00 pts</strong> de valor al cierre.
                </>
              ) : (
                <>
                  Compara la línea que tomamos contra la línea final justo antes del inicio. Si la entrada fue{' '}
                  <strong className="text-teal-300">+12.5</strong> y cerró en{' '}
                  <strong className="text-[#F3F4F6]">+8.1</strong>, la ventaja al cierre es{' '}
                  <strong className="text-teal-300">+4.4 pts</strong>.
                </>
              )}
            </p>
          </div>
          <div className="border-t border-white/[0.08] pt-3 md:border-t-0 md:border-l md:pt-0 md:pl-4">
            <p className="font-semibold text-[#F3F4F6]">2. Modelo vs tomada y cierre</p>
            <p className="mt-1">
              Cuando la línea se mueve desde la entrada hacia el{' '}
              <strong className="text-[#F3F4F6]">modelo</strong>, indica que el precio inicial estaba mal ajustado.
            </p>
          </div>
          <div className="border-t border-white/[0.08] pt-3 md:border-t-0 md:border-l md:pt-0 md:pl-4">
            <p className="font-semibold text-[#F3F4F6]">3. Ventaja al cierre vs resultado</p>
            <p className="mt-1">
              En un solo partido influye mucho la suerte. El modelo demuestra ventaja real si supera{' '}
              <strong className="text-teal-300">55% de picks ganándole al cierre</strong> tras{' '}
              <strong className="text-[#F3F4F6]">150 picks</strong>.
            </p>
          </div>
        </div>
      </details>

      {/* Audit Filters: League + Confirmation + Outcome in ONE horizontally scrollable row (>= 44px targets) */}
      <div className="mb-3 space-y-2">
        <div
          className="audit-filter-scroll w-full overflow-x-auto overscroll-x-contain pb-1"
          aria-label="Filtros de auditoría"
          role="toolbar"
        >
          <div className="flex w-max flex-nowrap items-center gap-2">
          {/* League filter */}
          <div
            role="group"
            aria-label="Filtrar auditoría por liga"
            className="seg-tray inline-flex shrink-0 flex-nowrap items-center gap-1 rounded-full p-1"
          >
            {(
              [
                { id: 'ALL', label: `Todas (${allRows.length})` },
                { id: 'NFL', label: `NFL (${allRows.filter((r) => r.sport === 'NFL').length})` },
                { id: 'NBA', label: `NBA (${allRows.filter((r) => r.sport === 'NBA').length})` },
                { id: 'NHL', label: `NHL (${allRows.filter((r) => r.sport === 'NHL').length})` },
              ] as const
            ).map((tab) => {
              const active = activeLeague === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => {
                    setLeagueOverride(tab.id);
                    setShowAll(false);
                  }}
                  className={`mono-nums inline-flex min-h-[44px] shrink-0 items-center whitespace-nowrap rounded-full px-3.5 text-small font-semibold transition-colors ${
                    active ? 'seg-pill-active seg-btn-active' : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>

          {/* Confirmation filter */}
          <div
            role="group"
            aria-label="Filtrar auditoría por confirmación"
            className="seg-tray inline-flex shrink-0 flex-nowrap items-center gap-1 rounded-full p-1"
          >
            {(
              [
                { id: 'all', label: `Cualquier señal (${confirmCounts.all})` },
                { id: 'sharp', label: `Dinero pro (${confirmCounts.sharp})` },
                { id: 'rlm', label: `Línea a favor (${confirmCounts.rlm})` },
                { id: 'stats_only', label: `Solo stats (${confirmCounts.stats_only})` },
              ] as const
            ).map((tab) => {
              const active = confirmFilter === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => {
                    setConfirmFilter(tab.id);
                    setShowAll(false);
                  }}
                  className={`mono-nums inline-flex min-h-[44px] shrink-0 items-center whitespace-nowrap rounded-full px-3.5 text-small font-semibold transition-colors ${
                    active ? 'seg-pill-active seg-btn-active' : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>

          <div
            role="group"
            aria-label="Filtrar historial por resultado"
            className="seg-tray inline-flex shrink-0 flex-nowrap items-center gap-1 rounded-full p-1"
          >
            {(
              [
                { id: 'all', label: `Todas (${filterCounts.all})` },
                { id: 'clv_pos', label: `Ganó al cierre (${filterCounts.clv_pos})` },
                { id: 'win', label: `Ganadas (${filterCounts.win})` },
                { id: 'loss', label: `Perdidas (${filterCounts.loss})` },
              ] as const
            ).filter((tab) => !isLast || tab.id !== 'clv_pos').map((tab) => {
              const active = rowFilter === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setRowFilter(tab.id)}
                  className={`mono-nums inline-flex min-h-[44px] shrink-0 items-center whitespace-nowrap rounded-full px-3.5 text-small font-semibold transition-colors ${
                    active
                      ? 'seg-pill-active seg-btn-active'
                      : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>
          </div>
        </div>

        <p className="mono-nums text-small text-[#9CA3AF]">
          Mostrando {visibleRows.length} de {filteredRows.length} señales únicas
        </p>
      </div>

      {/* Responsive Semantic Table */}
      {visibleRows.length > 0 ? (
        <div
          tabIndex={0}
          role="region"
          aria-labelledby="clv-audit-table-caption"
          className="clv-table-wrapper elevated-card rounded-2xl sm:rounded-3xl"
        >
          <table data-last={isLast || undefined} className="clv-table text-left text-body">
            <caption id="clv-audit-table-caption" className="visually-hidden">
              Historial de señales auditadas comparando modelo, línea tomada, cierre, ventaja al cierre y resultado
              real contra el spread
            </caption>
            <thead>
              <tr className="text-small font-semibold text-[#D1D5DB]">
                <th scope="col" className="px-5 py-3.5">
                  Pick y partido
                </th>
                <th scope="col" className="px-4 py-3.5">
                  Confirmación
                </th>
                <th scope="col" className="px-4 py-3.5 text-right">
                  Modelo
                </th>
                <th scope="col" className="px-4 py-3.5 text-right">
                  {isLast ? 'Línea y momio' : 'Tomada → cierre'}
                </th>
                {!isLast && (
                <th scope="col" className="px-4 py-3.5 text-right">
                  Ventaja al cierre
                </th>
                )}
                <th scope="col" className="px-5 py-3.5 text-right">
                  {isMoneyline ? 'Resultado' : isTotals ? 'Resultado O/U' : 'Resultado spread'}
                </th>
              </tr>
            </thead>
            <tbody>
              {visibleRows.map((row) => {
                const clvPos = row.clv_points > 0;
                const clvFlat = Math.abs(row.clv_points) < 0.01;
                const dateLabel = formatShortDate(row.commence_time ?? row.timestamp);
                const matchupTeams = isTotals ? parseMatchupTeams(row.matchup) : null;
                const rowClvUnit = isMoneyline || row.clv_unit === 'pp'
                  ? '%'
                  : isTotals && row.sport === 'NHL'
                    ? ' g'
                    : ' pts';

                return (
                  <tr key={row.id} className="transition-colors">
                    <th scope="row" className="px-5 py-3.5">
                      <div className="flex items-center gap-3">
                        {isTotals && matchupTeams ? (
                          <MatchupLogos
                            sport={row.sport}
                            awayTeam={matchupTeams[0]}
                            homeTeam={matchupTeams[1]}
                            size={24}
                          />
                        ) : (
                          <TeamLogo
                            sport={row.sport}
                            team={isMoneyline ? extractTeamFromMlSide(row.recommended_side) : row.recommended_side}
                            size={30}
                            lazy
                          />
                        )}
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-semibold text-[#F3F4F6]">{row.recommended_side}</span>
                            <span className="mono-nums rounded border border-white/15 bg-white/[0.05] px-1.5 py-0.5 text-small font-semibold text-[#D1D5DB]">
                              {row.sport}
                            </span>
                            <span className="mono-nums text-small text-[#9CA3AF]">
                              {row.stake_units.toFixed(1)}u
                            </span>
                          </div>
                          <p className="mt-0.5 text-small text-[#9CA3AF]" title={row.matchup}>
                            {shortMatchup(row.matchup)}
                            {dateLabel ? ` · ${dateLabel}` : ''}
                          </p>
                          <AtStartLine row={row} />
                        </div>
                      </div>
                    </th>

                    <td className="px-4 py-3.5">
                      <div className="flex flex-wrap items-center justify-end gap-1.5 md:justify-start">
                        {row.rlm_detected && (
                          <span className="mono-nums inline-flex items-center gap-1 rounded-md bg-teal-500/15 px-2 py-0.5 text-small font-semibold text-teal-300">
                            <TrendingUp className="h-3 w-3" aria-hidden="true" />
                            Línea a favor
                          </span>
                        )}
                        {row.sharp_money_detected && (
                          <span className="mono-nums inline-flex items-center gap-1 rounded-md bg-[#8B5CF6]/20 px-2 py-0.5 text-small font-semibold text-[#C4B5FD]">
                            <Flame className="h-3 w-3 text-[#A78BFA]" aria-hidden="true" />
                            Dinero pro
                          </span>
                        )}
                        {!row.rlm_detected && !row.sharp_money_detected && (
                          <span className="text-small text-[#9CA3AF]">Solo stats</span>
                        )}
                      </div>
                    </td>

                    {/* Neutral color for Línea real column per single-meaning color rule */}
                    <td className="num px-4 py-3.5 text-right text-small font-semibold text-[#E5E7EB]">
                      {formatAuditValue(row.fair_line, resolvedMarketKey, 1)}
                    </td>

                    <td className="mono-nums px-4 py-3.5 text-right text-small">
                      <div className="flex flex-col items-end">
                        <div className="inline-flex items-center justify-end gap-1.5">
                          <span className="font-semibold text-[#F3F4F6]">
                            {formatAuditValue(row.market_line_at_signal, resolvedMarketKey, 1)}
                          </span>
                          {isLast ? (
                            <span className="text-[#D1D5DB]">
                              {row.side_odds ? `(${formatSpread(row.side_odds, 0)})` : '(sin momio)'}
                            </span>
                          ) : (
                            <>
                              <ArrowRight className="h-3 w-3 text-[#9CA3AF]" aria-hidden="true" />
                              <span className="text-[#D1D5DB]">
                                {formatAuditValue(row.closing_line, resolvedMarketKey, isMoneyline ? 1 : 2)}
                              </span>
                            </>
                          )}
                        </div>
                        <span className="mt-0.5 text-small text-[#9CA3AF]">
                          {displayBookName(row.bookmaker)}
                          {row.minutes_before !== undefined &&
                            ` · ${row.minutes_before < 90 ? `${row.minutes_before} min` : `${Math.round(row.minutes_before / 60)} h`} antes`}
                        </span>
                      </div>
                    </td>

                    {!isLast && (
                    <td className="mono-nums px-4 py-3.5 text-right">
                      <div className="flex flex-col items-end">
                        <span
                          className={`inline-flex items-center gap-1 text-small font-bold ${
                            clvPos ? 'text-teal-300' : clvFlat ? 'text-[#9CA3AF]' : 'text-rose-400'
                          }`}
                        >
                          {clvPos ? (
                            <TrendingUp className="h-3.5 w-3.5" aria-hidden="true" />
                          ) : !clvFlat ? (
                            <TrendingDown className="h-3.5 w-3.5" aria-hidden="true" />
                          ) : null}
                          {row.clv_points > 0
                            ? `+${row.clv_points.toFixed(2)}`
                            : row.clv_points < 0
                              ? `−${Math.abs(row.clv_points).toFixed(2)}`
                              : '0.00'}
                          {rowClvUnit}
                        </span>
                        <span
                          className={`mt-0.5 text-small ${
                            clvPos ? 'text-teal-200/90' : clvFlat ? 'text-[#9CA3AF]' : 'text-rose-300/90'
                          }`}
                        >
                          {clvPos ? 'Ganó al cierre' : clvFlat ? 'Igual al cierre' : 'Peor que cierre'}
                        </span>
                      </div>
                    </td>
                    )}

                    <td className="px-5 py-3.5 text-right">
                      <OutcomeBadge row={row} isFirstHalf={isFirstHalf} isTotals={isTotals} />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : (
        <DashedTeaserCard
          previewVariant={isLast ? undefined : 'audit'}
          eyebrow={`Tabla de auditoría · ${marketLabelEs}`}
          title={
            sportRows.length === 0 && activeLeague !== 'ALL'
              ? `Sin picks ${activeLeague} de ${marketLabelEs} auditados todavía.`
              : allRows.length === 0
                ? `Aún no hay picks de ${marketLabelEs} auditados.`
                : 'No hay señales auditadas con este filtro.'
          }
          description={
            isLast
              ? 'Se guarda lo que muestra la tarjeta en la última actualización antes de empezar. Aparece aquí cuando termina el partido.'
              : 'Cada fila compara el precio tomado frente al cierre del mercado para medir ventaja real a largo plazo.'
          }
          primaryAction={
            confirmFilter !== 'all' || rowFilter !== 'all' || activeLeague !== 'ALL'
              ? {
                  label: 'Restablecer filtros de auditoría',
                  onClick: () => {
                    setConfirmFilter('all');
                    setRowFilter('all');
                    setLeagueOverride('ALL');
                  },
                  variant: 'secondary',
                }
              : onOpenHowItWorks
                ? {
                    label: 'Cómo auditamos',
                    onClick: onOpenHowItWorks,
                    variant: 'secondary',
                  }
                : undefined
          }
        />
      )}

      {filteredRows.length > 12 && (
        <div className="mt-3 text-center">
          <button
            type="button"
            onClick={() => setShowAll((prev) => !prev)}
            className="mono-nums inline-flex min-h-[44px] items-center rounded-full border border-white/[0.12] bg-[#12141A] px-4 py-2 text-small font-medium text-[#D1D5DB] transition-colors hover:border-[#C8F135]/40 hover:text-[#C8F135]"
          >
            {showAll
              ? 'Mostrar solo las 12 más recientes'
              : `Ver todas las ${filteredRows.length} señales auditadas`}
          </button>
        </div>
      )}
    </section>
  );
}
