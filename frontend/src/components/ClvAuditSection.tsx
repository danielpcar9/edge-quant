import { auditRecord } from '../utils/auditRecord';
import { displayBookName } from '../utils/signalSummary';
import { useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import type {
  AuditedSignalRow,
  BaseMarketFilter,
  ClvMarketReport,
  ClvValidationResponse,
  MarketFilter,
  PeriodFilter,
  SportFilter,
} from '../types';
import { EASE_STANDARD } from '../utils/motion';
import { pickShortName, summarizeClvBars, type ClvBarsSummary } from '../utils/clvBars';
import { ClvPickBars } from './ClvPickBars';
import { DashedTeaserCard } from './DashedTeaserCard';
import { EdgeAxis } from './EdgeAxis';
import { FilterMenu } from './FilterMenu';
import { MatchupLogos, TeamLogo } from './TeamLogo';
import { ToggleGroup, ToggleGroupItem } from './ui/toggle-group';

interface ClvAuditSectionProps {
  clvData: ClvValidationResponse | null;
  clv1hData?: ClvValidationResponse | null;
  sportFilter: SportFilter;
  initialMarket?: BaseMarketFilter;
  initialPeriod?: PeriodFilter;
  onOpenHowItWorks?: () => void;
}

const PAGE = 10;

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

  const maeOpen = bucket.mae_vs_opening ?? 0;
  const maeClose = bucket.mae_vs_closing ?? 0;
  const maeConverges = maeOpen > 0 && maeClose < maeOpen;

  return { bucket, avgTarget, minSample, remaining, samplePct, maeOpen, maeClose, maeConverges, maeUnitSuffix };
}

const OUTCOME_ES = { win: 'Ganada', loss: 'Perdida', push: 'Empate' } as const;
const OUTCOME_TEXT = { win: 'text-teal-300', loss: 'text-rose-400', push: 'text-[#D1D5DB]' } as const;

/** Cómo llegó al inicio la primera señal: evita leer «Perdida» como si fuera el pick que mostraba la tarjeta. */
function AtStartLine({ row }: { row: AuditedSignalRow }) {
  const at = row.at_start;
  if (!at) return null;
  return (
    <span className="block text-small text-[var(--text-muted)]">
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
    </span>
  );
}

function Outcome({ row, isFirstHalf, isTotals }: { row: AuditedSignalRow; isFirstHalf: boolean; isTotals: boolean }) {
  const hasScore = row.away_score !== null && row.home_score !== null;
  const score = hasScore ? `${row.away_score}–${row.home_score}` : null;
  if (!row.outcome) {
    return <span className="text-[var(--text-muted)]">{isFirstHalf ? 'Sin marcador 1H' : 'Sin marcador'}</span>;
  }
  const units = row.profit_units;
  return (
    <span
      className="flex flex-col items-end"
      title={score ? `Marcador ${isFirstHalf ? 'al medio tiempo' : 'final'} (${row.matchup}): ${score}` : undefined}
    >
      <strong className={OUTCOME_TEXT[row.outcome]}>
        {OUTCOME_ES[row.outcome]}{' '}
        <span className="num">{row.odds_missing ? 'sin momio' : `${units < 0 ? '−' : '+'}${Math.abs(units).toFixed(2)}u`}</span>
      </strong>
      {score && (
        <span className="num text-caption text-[var(--text-muted)]">
          {isTotals ? `Total ${(row.away_score ?? 0) + (row.home_score ?? 0)} (${score})` : score}
        </span>
      )}
    </span>
  );
}

const COUNT_ES = ['', 'uno', 'dos', 'tres'];
const signedTxt = (v: number, digits = 2) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;

/** La conclusión, escrita desde los datos: nunca una frase fija. */
function auditVerdict(
  bars: ClvBarsSummary<AuditedSignalRow>,
  suffix: string,
  remaining: number,
  minSample: number,
  league: SportFilter
): { lead: string; body: string } {
  const n = bars.rows.length;
  const share = `${bars.wins} de ${n} ${n === 1 ? 'pick' : 'picks'}`;
  const k = bars.carriers.length;
  const model = league === 'ALL' ? 'El modelo' : `En ${league}, el modelo`;
  const lead =
    bars.wins === 0
      ? `${model} todavía no le gana al cierre en ningún pick.`
      : k > 0
        ? `${model} le gana al cierre en ${share}, pero ${COUNT_ES[k]} de ellos ${k === 1 ? 'explica' : 'explican'} toda la ventaja.`
        : bars.total > 0
          ? `${model} le gana al cierre en ${share}.`
          : bars.wins * 2 > n
            ? `${model} le gana al cierre en ${share}, pero en conjunto pierde contra el mercado.`
            : `${model} solo le gana al cierre en ${share} y en conjunto pierde contra el mercado.`;
  const parts: string[] = [];
  if (k > 0) {
    const names = bars.carriers.map((r) => pickShortName(r.recommended_side));
    const sum = bars.carriers.reduce((a, r) => a + r.clv_points, 0);
    const list = k === 1 ? names[0] : `${names.slice(0, -1).join(', ')} y ${names[k - 1]}`;
    parts.push(`${list} ${k === 1 ? 'suma' : 'suman'} ${signedTxt(sum)}${suffix}; el total es ${signedTxt(bars.total)}${suffix}.`);
  } else {
    parts.push(`En total suma ${signedTxt(bars.total)}${suffix}.`);
  }
  parts.push(
    Math.abs(bars.median) < 0.005
      ? 'Un pick típico queda igual que el cierre.'
      : bars.median > 0
        ? `Un pick típico gana ${signedTxt(bars.median)}${suffix}.`
        : `Un pick típico pierde ${Math.abs(bars.median).toFixed(2)}${suffix}.`
  );
  parts.push(
    remaining > 0
      ? `Es pronto para concluir: ${remaining === 1 ? 'falta 1 pick' : `faltan ${remaining} picks`}.`
      : `Ya se cumplió la muestra mínima de ${minSample}.`
  );
  return { lead, body: parts.join(' ') };
}

export function ClvAuditSection({
  clvData,
  clv1hData = null,
  sportFilter,
  initialMarket = 'spreads',
  initialPeriod = 'full',
  onOpenHowItWorks,
}: ClvAuditSectionProps) {
  const prefersReducedMotion = useReducedMotion();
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

  const marketTabs: { id: BaseMarketFilter; label: string; short: string; count: number }[] = [
    { id: 'spreads', label: 'Spreads', short: 'Spreads', count: countOf(isFirstHalf ? halfSpreadsReport : fullSpreadsReport) },
    { id: 'totals', label: 'Over / Under', short: 'O/U', count: countOf(isFirstHalf ? halfTotalsReport : fullTotalsReport) },
    ...(isFirstHalf ? [] : [{ id: 'moneyline' as const, label: 'Moneyline', short: 'ML', count: countOf(fullMlReport) }]),
  ];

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

  const visibleRows = showAll ? filteredRows : filteredRows.slice(0, PAGE);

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

  // Los puntos porcentuales (puck line NHL) nunca se grafican junto con puntos: solo cuando van solos.
  const onlyPp = sportRows.length > 0 && sportRows.every((r) => r.clv_unit === 'pp');
  const chartRows = isMoneyline || onlyPp ? sportRows : sportRows.filter((r) => r.clv_unit !== 'pp');
  const onlyGoals = isTotals && chartRows.length > 0 && chartRows.every((r) => r.sport === 'NHL');
  const chartUnit = isMoneyline || onlyPp ? '%' : onlyGoals ? 'g' : 'pts';
  const bars = summarizeClvBars(chartRows);
  const ppAside = sportRows.length - chartRows.length;
  const record = auditRecord(sportRows);
  const verdict =
    !isLast && health && chartRows.length > 0
      ? auditVerdict(bars, chartUnit === '%' ? '%' : ` ${chartUnit}`, health.remaining, health.minSample, activeLeague)
      : null;
  const inSignalFilter = (r: AuditedSignalRow) =>
    confirmFilter === 'sharp'
      ? r.sharp_money_detected
      : confirmFilter === 'rlm'
        ? r.rlm_detected
        : confirmFilter === 'stats_only'
          ? !r.sharp_money_detected && !r.rlm_detected
          : true;

  const targets = activeClvData?.targets;
  const leagues = (['NBA', 'NFL', 'NHL'] as const).map((sport) => {
    const rows = allRows.filter((r) => r.sport === sport);
    const target = isMoneyline
      ? 1
      : sport === 'NFL'
        ? targets?.nfl_avg_clv_target
        : sport === 'NBA'
          ? targets?.nba_avg_clv_target
          : (targets?.nhl_avg_clv_target ?? 0.15);
    return { sport, bucket: activeClvData?.by_sport[sport] ?? null, target: target ?? 0.5, record: auditRecord(rows) };
  });

  return (
    <section aria-labelledby="clv-audit-heading" className="flat-screen mt-4 sm:mt-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 id="clv-audit-heading" className="font-display-condensed text-display font-extrabold text-[var(--text-primary)]">
          Auditoría al cierre
        </h2>
        <div className="flex flex-wrap items-center gap-2">
          <ToggleGroup
            aria-label="Mercado de la auditoría"
            value={effectiveAuditMarket}
            onValueChange={(v) => {
              setAuditMarket(v as BaseMarketFilter);
              setShowAll(false);
            }}
          >
            {marketTabs.map((tab) => (
              <ToggleGroupItem key={tab.id} value={tab.id} aria-label={`${tab.label} (${tab.count})`}>
                {effectiveAuditMarket === tab.id && (
                  <motion.span
                    layoutId="auditMarketPill"
                    aria-hidden="true"
                    transition={prefersReducedMotion ? { duration: 0 } : { duration: 0.24, ease: EASE_STANDARD }}
                    className="filter-option-pill"
                  />
                )}
                <span className="sm:hidden">{tab.short}</span>
                <span className="hidden sm:inline">{tab.label}</span>
                <span className="filter-option-count">{tab.count}</span>
              </ToggleGroupItem>
            ))}
          </ToggleGroup>
          <ToggleGroup
            variant="plain"
            aria-label="Periodo de la auditoría"
            value={auditPeriod}
            onValueChange={(v) => {
              setAuditPeriod(v as PeriodFilter);
              setShowAll(false);
            }}
          >
            <ToggleGroupItem value="full" aria-label={`Partido completo (${fullCount})`}>
              Partido
            </ToggleGroupItem>
            <ToggleGroupItem value="1h" aria-label={`Primera mitad (${halfCount})`}>
              1H
            </ToggleGroupItem>
          </ToggleGroup>
          <ToggleGroup
            variant="plain"
            aria-label="Liga de la auditoría"
            className="max-sm:w-full"
            value={activeLeague}
            onValueChange={(v) => {
              setLeagueOverride(v as SportFilter);
              setShowAll(false);
            }}
          >
            {(['ALL', 'NBA', 'NFL', 'NHL'] as const).map((id) => (
              <ToggleGroupItem
                key={id}
                value={id}
                className="max-sm:flex-1"
                aria-label={`${id === 'ALL' ? 'Todas las ligas' : id} (${id === 'ALL' ? allRows.length : allRows.filter((r) => r.sport === id).length})`}
              >
                {id === 'ALL' ? 'Todas' : id}
              </ToggleGroupItem>
            ))}
          </ToggleGroup>
        </div>
      </div>

      {lastSignals && (
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <ToggleGroup
            variant="plain"
            aria-label="Qué señal auditar"
            value={isLast ? 'last' : 'first'}
            onValueChange={(v) => {
              setLastMode(v === 'last');
              setRowFilter('all');
              setShowAll(false);
            }}
          >
            <ToggleGroupItem value="first">Primera señal</ToggleGroupItem>
            <ToggleGroupItem value="last">Última al inicio</ToggleGroupItem>
          </ToggleGroup>
          <p className="min-w-0 flex-1 basis-64 text-small text-[var(--text-muted)]">
            {isLast
              ? 'El Pick o Solo modelo que mostraba la tarjeta justo antes de empezar. Se registra aparte y no mide ventaja al cierre.'
              : 'La primera señal que salió de cada partido. No cambia aunque la tarjeta cambie después.'}
          </p>
        </div>
      )}

      {isLast ? (
        lastRecord.count > 0 ? (
          <div className="space-y-3">
            <dl className="grid grid-cols-3 gap-3 sm:gap-4">
              {[
                ['Récord', `${lastRecord.wins}-${lastRecord.losses}${lastRecord.pushes ? `-${lastRecord.pushes}` : ''}`],
                ['Unidades', `${signedTxt(lastRecord.net_units)}u`],
                ['Rendimiento', `${signedTxt(lastRecord.roi_pct, 1)}%`],
              ].map(([label, value]) => (
                <div key={label} className="audit-block audit-block--navy flex flex-col-reverse">
                  <dt>{label}</dt>
                  <dd className="audit-figure whitespace-nowrap">{value}</dd>
                </div>
              ))}
            </dl>
            <p className="text-small text-[var(--text-muted)]">
              No se suma al récord de la primera señal. Con menos de 150 picks influye mucho la suerte.
            </p>
          </div>
        ) : null
      ) : health ? (
        <>
          {verdict && (
            <div className="grid gap-x-12 gap-y-2 lg:grid-cols-2">
              <p className="text-title leading-[1.3] font-semibold text-balance text-[var(--text-primary)]">{verdict.lead}</p>
              <p className="text-body text-[var(--text-secondary)]">
                {verdict.body}
                {ppAside > 0 &&
                  ` ${ppAside === 1 ? 'El pick' : `Los ${ppAside} picks`} de NHL se ${ppAside === 1 ? 'mide' : 'miden'} en probabilidad y no ${ppAside === 1 ? 'entra' : 'entran'} en esta cuenta.`}
              </p>
            </div>
          )}

          <div className="audit-mosaic">
            {chartRows.length > 0 && (
              <ClvPickBars
                key={`${resolvedMarketKey}-${activeLeague}`}
                summary={bars}
                unit={chartUnit}
                isHighlighted={inSignalFilter}
                dateLabel={formatShortDate}
              />
            )}
            <div className="audit-side">
              <p className="audit-block audit-block--paper">
                <strong className="audit-figure">{record.wins + record.losses > 0 ? `${health.bucket.win_rate_pct.toFixed(1)}%` : '—'}</strong>
                <span>
                  {record.wins + record.losses > 0
                    ? `de acierto: ${record.wins} de ${record.wins + record.losses} terminados`
                    : 'de acierto: sin resultados aún'}
                </span>
              </p>
              <p className="audit-block audit-block--roi" data-negative={health.bucket.roi_pct < 0 || undefined}>
                <strong className="audit-figure">
                  {record.wins + record.losses > 0 ? `${signedTxt(health.bucket.roi_pct, 1)}%` : '—'}
                </strong>
                <span>
                  {record.wins + record.losses > 0
                    ? `de rendimiento: ${signedTxt(health.bucket.net_units)} unidades`
                    : 'de rendimiento: sin resultados aún'}
                </span>
              </p>
              <div className="audit-block audit-block--navy audit-block--wide">
                <div className="flex items-baseline justify-between gap-3">
                  <strong className="audit-figure">
                    {health.bucket.count} de {health.minSample}
                  </strong>
                  <span className="text-[var(--text-muted)]">Muestra mínima</span>
                </div>
                <div className="audit-progress" aria-hidden="true">
                  <span style={{ width: `${Math.max(2, health.samplePct)}%` }} />
                </div>
                <p className="text-[var(--text-secondary)]">
                  {health.remaining > 0
                    ? `Hasta llegar a ${health.minSample}, el acierto y el rendimiento todavía pueden cambiar mucho.`
                    : 'La muestra ya alcanza para sacar conclusiones.'}
                </p>
              </div>
            </div>
          </div>

          <div>
            <h3 className="flat-title">Por liga</h3>
            <table className="flat-table flat-table--leagues">
              <caption className="visually-hidden">Ventaja al cierre promedio, picks que le ganaron al cierre y acierto por liga</caption>
              <thead>
                <tr>
                  <th scope="col">Liga</th>
                  <th scope="col">Ventaja promedio; la marca es la meta</th>
                  <th scope="col" className="text-right">Promedio</th>
                  <th scope="col" className="text-right">Le ganaron al cierre</th>
                  <th scope="col" className="text-right">Acierto</th>
                </tr>
              </thead>
              <tbody>
                {leagues.map(({ sport, bucket, target, record: rec }) => {
                  const has = bucket !== null && bucket.count > 0;
                  const unit = isMoneyline || bucket?.clv_unit === 'pp' ? '%' : isTotals && sport === 'NHL' ? ' g' : ' pts';
                  const decided = rec.wins + rec.losses;
                  return (
                    <tr key={sport}>
                      <th scope="row" data-cell="main">
                        <span className="text-body font-bold">{sport}</span>
                      </th>
                      <td data-cell="axis">{has && <EdgeAxis value={bucket.avg_clv_points} scale={target * 2} target={target} />}</td>
                      <td data-cell="value" className="num text-right">
                        {has ? (
                          <strong className={bucket.avg_clv_points >= 0 ? 'text-teal-300' : 'text-rose-400'}>
                            {signedTxt(bucket.avg_clv_points)}
                            {unit}
                          </strong>
                        ) : (
                          '—'
                        )}
                      </td>
                      <td data-cell="extra" className="text-right">
                        {has ? (
                          <>
                            {Math.round((bucket.positive_clv_pct / 100) * bucket.count)} de {bucket.count}
                            <span className="sm:hidden"> al cierre</span>
                          </>
                        ) : (
                          <span className="text-[var(--text-muted)]">Sin picks aún</span>
                        )}
                      </td>
                      <td data-cell="sub" className="text-right">
                        {!has ? null : decided > 0 ? (
                          <>
                            <span className="sm:hidden">Acertó </span>
                            {rec.wins} de {decided}{' '}
                            <span className="text-[var(--text-muted)]">{Math.round((rec.wins / decided) * 100)}%</span>
                          </>
                        ) : (
                          <span className="text-[var(--text-muted)]">Sin resultados aún</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      ) : (
        <DashedTeaserCard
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

      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 id="clv-audit-table-caption" className="flat-title">
            Picks auditados
          </h3>
          <div className="flex w-full flex-wrap items-center gap-2 sm:w-auto">
            <FilterMenu
              label="Señal"
              className="max-sm:flex-1"
              value={confirmFilter}
              onChange={(v) => {
                setConfirmFilter(v);
                setShowAll(false);
              }}
              options={[
                { id: 'all', label: 'Todas', count: confirmCounts.all },
                { id: 'sharp', label: 'Dinero pro', count: confirmCounts.sharp },
                { id: 'rlm', label: 'Línea a favor', count: confirmCounts.rlm },
                { id: 'stats_only', label: 'Solo modelo', count: confirmCounts.stats_only },
              ]}
            />
            <FilterMenu
              label="Resultado"
              className="max-sm:flex-1"
              value={rowFilter}
              onChange={setRowFilter}
              options={[
                { id: 'all', label: 'Todos', count: filterCounts.all },
                ...(isLast ? [] : [{ id: 'clv_pos' as const, label: 'Le ganó al cierre', count: filterCounts.clv_pos }]),
                { id: 'win', label: 'Ganadas', count: filterCounts.win },
                { id: 'loss', label: 'Perdidas', count: filterCounts.loss },
              ]}
            />
          </div>
        </div>

        {visibleRows.length > 0 ? (
          <table aria-labelledby="clv-audit-table-caption" data-last={isLast || undefined} className="flat-table flat-table--picks">
            <thead>
              <tr>
                <th scope="col">Pick</th>
                <th scope="col" className="text-right">{isLast ? 'Línea y momio' : 'Tomada y cierre'}</th>
                {!isLast && <th scope="col" className="whitespace-nowrap">Ventaja al cierre</th>}
                {!isLast && (
                  <th scope="col" className="text-right">
                    <span className="visually-hidden">Ventaja en cifras</span>
                  </th>
                )}
                <th scope="col" className="text-right">Resultado</th>
              </tr>
            </thead>
            <tbody>
              {visibleRows.map((row) => {
                const teams = isTotals ? parseMatchupTeams(row.matchup) : null;
                const unit = isMoneyline || row.clv_unit === 'pp' ? '%' : isTotals && row.sport === 'NHL' ? ' g' : ' pts';
                const flat = Math.abs(row.clv_points) < 0.005;
                const sameUnit = chartRows.filter((r) => (r.clv_unit === 'pp') === (row.clv_unit === 'pp'));
                const scale = Math.max(1, ...(sameUnit.length ? sameUnit : [row]).map((r) => Math.abs(r.clv_points)));
                const book = displayBookName(row.bookmaker);
                return (
                  <tr key={row.id}>
                    <th scope="row" data-cell="main">
                      <span className="flex min-w-0 items-center gap-2.5">
                        {teams ? (
                          <MatchupLogos sport={row.sport} awayTeam={teams[0]} homeTeam={teams[1]} size={24} />
                        ) : (
                          <TeamLogo
                            sport={row.sport}
                            team={isMoneyline ? extractTeamFromMlSide(row.recommended_side) : row.recommended_side}
                            size={28}
                            lazy
                          />
                        )}
                        <span className="min-w-0">
                          <span className="text-body font-semibold">{row.recommended_side}</span>
                          <span className="block text-small text-balance text-[var(--text-muted)]" title={row.matchup}>
                            {shortMatchup(row.matchup)}, {formatShortDate(row.commence_time ?? row.timestamp)}, {row.stake_units.toFixed(1)}u
                            {row.sharp_money_detected && <span className="font-semibold text-[#C4B5FD]"> · Dinero pro</span>}
                            {row.rlm_detected && <span className="font-semibold text-teal-300"> · Línea a favor</span>}
                          </span>
                          <AtStartLine row={row} />
                        </span>
                      </span>
                    </th>
                    <td data-cell="line" className="text-right">
                      <span className="num whitespace-nowrap">
                        {formatAuditValue(row.market_line_at_signal, resolvedMarketKey, 1)}
                        {isLast
                          ? ` ${row.side_odds ? `(${formatSpread(row.side_odds, 0)})` : '(sin momio)'}`
                          : ` → ${formatAuditValue(row.closing_line, resolvedMarketKey, isMoneyline ? 1 : 2)}`}
                      </span>
                      <span className="block text-caption text-[var(--text-muted)]">
                        {isLast && row.minutes_before !== undefined
                          ? `${book}, ${row.minutes_before < 90 ? `${row.minutes_before} min` : `${Math.round(row.minutes_before / 60)} h`} antes`
                          : `Modelo ${formatAuditValue(row.fair_line, resolvedMarketKey, 1)}, ${book}`}
                      </span>
                    </td>
                    {!isLast && (
                      <td data-cell="axis">
                        <EdgeAxis value={row.clv_points} scale={scale} />
                      </td>
                    )}
                    {!isLast && (
                      <td data-cell="value" className="num text-right">
                        <strong className={flat ? 'text-[var(--text-muted)]' : row.clv_points > 0 ? 'text-teal-300' : 'text-rose-400'}>
                          {flat ? '0.00' : signedTxt(row.clv_points)}
                          {unit}
                        </strong>
                      </td>
                    )}
                    <td data-cell="extra" className="text-right">
                      <Outcome row={row} isFirstHalf={isFirstHalf} isTotals={isTotals} />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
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

        {filteredRows.length > PAGE && (
          <button type="button" onClick={() => setShowAll((prev) => !prev)} className="flat-btn max-sm:w-full">
            {showAll ? `Ver solo los ${PAGE} más recientes` : `Ver los ${filteredRows.length} picks`}
          </button>
        )}
      </div>

      {!isLast && (
        <details className="clv-guide-details border-t border-[var(--line-1)] pt-1">
          <summary className="min-h-[44px] text-small font-semibold text-[var(--text-primary)] select-none hover:text-[var(--accent-ink)]">
            Cómo leer estos números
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
          {health && health.maeOpen > 0 && (
            <p className="mt-2 pb-2 text-small text-[var(--text-secondary)]">
              Dirección del mercado: el modelo quedaba a <span className="num">{health.maeOpen.toFixed(2)}{health.maeUnitSuffix}</span> de la
              apertura y a <span className="num">{health.maeClose.toFixed(2)}{health.maeUnitSuffix}</span> del cierre.{' '}
              {health.maeConverges ? 'El cierre se acerca al precio del modelo.' : 'El cierre no se acerca al precio del modelo.'}
            </p>
          )}
        </details>
      )}
    </section>
  );
}
