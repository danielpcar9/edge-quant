import { Fragment, useEffect, useId, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import { ArrowDownUp, Bookmark, BookmarkCheck, Calculator, ChevronDown, Clock } from 'lucide-react';
import type { ActiveSignal, EdgeUnit, MarketFilter } from '../types';
import {
  formatCondensedPickHeadline,
  formatGapPp,
  formatMarketLine,
  formatOdds,
  getEdgeUnit,
  getShortTeamMascot,
  getSignalAxisValues,
  computeProbabilityBridgeMetrics,
} from '../utils/signalSummary';
import { getTeamBranding } from '../utils/teamLogos';
import { formatGameSchedule } from '../utils/timeFormat';
import { formatMxn, pickStorageId, roundMoney } from '../utils/trackedPicks';
import { DashedTeaserCard } from './DashedTeaserCard';
import { PillarDots } from './PillarDots';
import { ShareSignalButton } from './ShareSignalButton';
import { SignalDetailsPanel, type DetailTabId } from './SignalDetailsPanel';
import { MatchupLogos } from './TeamLogo';

interface ProjectionsTableProps {
  signals: ActiveSignal[];
  marketFilter: MarketFilter;
  nowMs: number;
  lastUpdatedAt?: string | null;
  apiBaseUrl: string;
  staticMode?: boolean;
  trackedIds: Set<string>;
  oneUnitMxn?: number;
  newlySyncedPickIds?: Set<string>;
  onToggleTrack: (signal: ActiveSignal) => void;
  hasActiveFilters?: boolean;
  onResetFilters?: () => void;
}

type SortKey = 'edge' | 'matchup' | 'model' | 'market' | 'ev' | 'time';
type SortDir = 'asc' | 'desc';
type EdgeHeatTier = 'strong' | 'mid' | 'low' | 'none' | 'neg';

function formatStakeUnits(units: number): string {
  return units % 1 === 0 ? `${units.toFixed(1)}u` : `${units}u`;
}

function formatEdgeDisplayParts(
  val: number,
  unit: EdgeUnit
): { number: string; unitCompact: string; unitDesktop: string } {
  const sign = val >= 0 ? '+' : '−';
  const abs = Math.abs(val);
  if (unit === 'prob_pct') {
    return {
      number: `${sign}${abs.toFixed(1)}`,
      unitCompact: '%',
      unitDesktop: '% prob',
    };
  }
  if (unit === 'goals') {
    return {
      number: `${sign}${abs.toFixed(2).replace(/0$/, '')}`,
      unitCompact: 'g',
      unitDesktop: 'g',
    };
  }
  return {
    number: `${sign}${abs.toFixed(1)}`,
    unitCompact: 'pts',
    unitDesktop: 'pts',
  };
}

function getSkipReason(signal: ActiveSignal): string {
  if (signal.injury_shock) return 'Injury shock';
  const rlmOpposes =
    signal.rlm_detected && signal.rlm_side !== null && signal.rlm_side !== signal.side_key;
  const sharpOpposes =
    signal.sharp_money_detected &&
    signal.sharp_side !== null &&
    signal.sharp_side !== signal.side_key;
  if (sharpOpposes && rlmOpposes) return 'Sharp + RLM en contra';
  if (sharpOpposes) return 'Sharp en contra';
  if (rlmOpposes) return 'Línea en contra (RLM)';
  if (signal.confluence_score === 1) return '1/3 señales';
  if (signal.stat_edge <= 0) return 'Sin ventaja';
  return '0/3 señales';
}

function getEdgeHeatTier(signal: ActiveSignal): EdgeHeatTier {
  const unit = getEdgeUnit(signal);
  const edge = signal.stat_edge;
  if (edge < -0.05) return 'neg';
  if (edge <= 0.05) return 'none';

  const isTotals = signal.market === 'totals' || signal.market === 'totals_1h';
  const is1H = signal.market === 'spreads_1h' || signal.market === 'totals_1h';
  const strongThreshold =
    unit === 'prob_pct'
      ? 5.0
      : unit === 'goals'
        ? 0.35
        : isTotals
          ? is1H
            ? 2.0
            : 3.5
          : is1H
            ? 1.5
            : 2.5;

  if (edge >= strongThreshold) return 'strong';
  if (signal.confluence_pillars.fair_line) return 'mid';
  return 'low';
}

function getEdgeHeatClass(tier: EdgeHeatTier): string {
  if (tier === 'strong') return 'edge-heat-cell edge-heat-strong';
  if (tier === 'mid') return 'edge-heat-cell edge-heat-mid';
  if (tier === 'low') return 'edge-heat-cell edge-heat-low';
  if (tier === 'neg') return 'edge-heat-cell edge-heat-neg';
  return 'edge-heat-cell edge-heat-none';
}

function formatModelAndMarketCell(signal: ActiveSignal, compact = false): {
  modelText: string;
  marketText: string;
  marketSub?: string;
  sideCompact: string;
  sideFull: string;
} {
  const unit = getEdgeUnit(signal);
  const isMoneyline = signal.market === 'moneyline';
  const isTotals = signal.market === 'totals' || signal.market === 'totals_1h';
  const axis = getSignalAxisValues(signal);

  const sideCompact = isTotals
    ? `${signal.side_key === 'over' ? 'Over' : 'Under'} ${signal.side_market_line.toFixed(1)}`
    : isMoneyline
      ? `${getShortTeamMascot(signal.recommended_team)} ML`
      : `${getShortTeamMascot(signal.recommended_team)} ${formatMarketLine(signal.side_market_line, false, false)}`;

  const sideFull = signal.recommended_side;

  if (unit === 'prob_pct') {
    const modelText = `${axis.modelVal.toFixed(1)}%`;
    const marketText = `${axis.currentVal.toFixed(1)}%`;
    const oddsStr = formatOdds(signal.side_odds);
    return {
      modelText,
      marketText: compact ? marketText : oddsStr,
      marketSub: compact ? oddsStr : marketText,
      sideCompact,
      sideFull,
    };
  }

  const fmtVal = (val: number) =>
    signal.sport === 'NHL' && isTotals
      ? val.toFixed(2).replace(/0$/, '')
      : formatMarketLine(val, isTotals, false);

  return {
    modelText: fmtVal(signal.side_fair_line),
    marketText: fmtVal(signal.side_market_line),
    marketSub: formatOdds(signal.side_odds),
    sideCompact,
    sideFull,
  };
}

export function ProjectionsTable({
  signals,
  marketFilter,
  nowMs,
  lastUpdatedAt = null,
  apiBaseUrl,
  staticMode = false,
  trackedIds,
  oneUnitMxn = 0,
  newlySyncedPickIds,
  onToggleTrack,
  hasActiveFilters = false,
  onResetFilters,
}: ProjectionsTableProps) {
  const headingId = useId();
  const prefersReducedMotion = useReducedMotion();
  const [sortKey, setSortKey] = useState<SortKey>('edge');
  const [sortDir, setSortDir] = useState<SortDir>('desc');
  const [valueOnly, setValueOnly] = useState(false);
  const [sortAnnouncement, setSortAnnouncement] = useState('');
  const [expandedGameId, setExpandedGameId] = useState<string | null>(null);
  const [selectedDesktopKey, setSelectedDesktopKey] = useState<string | null>(null);
  const [inspectorTab, setInspectorTab] = useState<DetailTabId>('resumen');
  const [inspectorTabNonce, setInspectorTabNonce] = useState<number>(0);
  const [poppingFollowId, setPoppingFollowId] = useState<string | null>(null);
  const followPopTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (followPopTimerRef.current !== null) {
        window.clearTimeout(followPopTimerRef.current);
      }
    };
  }, []);

  const collator = useMemo(
    () => new Intl.Collator('es', { numeric: true, sensitivity: 'base' }),
    []
  );

  const actionableCount = useMemo(
    () => signals.filter((s) => s.verdict !== 'SKIP').length,
    [signals]
  );

  const visibleSignals = useMemo(
    () => (valueOnly ? signals.filter((s) => s.verdict !== 'SKIP') : signals),
    [signals, valueOnly]
  );

  const sortedSignals = useMemo(() => {
    const dir = sortDir === 'asc' ? 1 : -1;
    return [...visibleSignals].sort((a, b) => {
      let cmp = 0;
      if (sortKey === 'matchup') {
        cmp = collator.compare(
          `${a.away_team} @ ${a.home_team}`,
          `${b.away_team} @ ${b.home_team}`
        );
      } else if (sortKey === 'time') {
        cmp = new Date(a.commence_time).getTime() - new Date(b.commence_time).getTime();
      } else if (sortKey === 'model') {
        cmp = getSignalAxisValues(a).modelVal - getSignalAxisValues(b).modelVal;
      } else if (sortKey === 'market') {
        cmp = getSignalAxisValues(a).currentVal - getSignalAxisValues(b).currentVal;
      } else if (sortKey === 'ev') {
        cmp = a.ev_pct - b.ev_pct;
      } else {
        cmp = a.stat_edge - b.stat_edge;
      }

      if (Math.abs(cmp) > 1e-6) return cmp * dir;
      if (Math.abs(b.ev_pct - a.ev_pct) > 1e-6) return b.ev_pct - a.ev_pct;
      return new Date(a.commence_time).getTime() - new Date(b.commence_time).getTime();
    });
  }, [visibleSignals, sortKey, sortDir, collator]);

  const inspectedSignal = useMemo(() => {
    if (sortedSignals.length === 0) return null;
    if (selectedDesktopKey) {
      const match = sortedSignals.find(
        (s) => `${s.market}:${s.game_id}` === selectedDesktopKey
      );
      if (match) return match;
    }
    return sortedSignals[0];
  }, [sortedSignals, selectedDesktopKey]);

  const handleSort = (key: SortKey, label: string) => {
    const nextDir: SortDir =
      sortKey === key
        ? sortDir === 'desc'
          ? 'asc'
          : 'desc'
        : key === 'matchup' || key === 'time'
          ? 'asc'
          : 'desc';
    setSortKey(key);
    setSortDir(nextDir);
    setSortAnnouncement(
      `Ordenado por ${label}, ${nextDir === 'desc' ? 'descendente' : 'ascendente'}, ${visibleSignals.length} filas`
    );
  };

  const handleFollowClick = (signal: ActiveSignal) => {
    const id = pickStorageId(signal);
    if (!trackedIds.has(id) && !prefersReducedMotion) {
      if (followPopTimerRef.current !== null) {
        window.clearTimeout(followPopTimerRef.current);
      }
      setPoppingFollowId(id);
      followPopTimerRef.current = window.setTimeout(() => {
        setPoppingFollowId(null);
        followPopTimerRef.current = null;
      }, 260);
    }
    onToggleTrack(signal);
  };

  const marketBaseLabel =
    marketFilter === 'moneyline'
      ? 'Moneyline'
      : marketFilter === 'totals'
        ? 'Over / Under'
        : marketFilter === 'totals_1h'
          ? 'Over / Under 1H'
          : marketFilter === 'spreads_1h'
            ? 'Spread 1H'
            : 'Spreads y Puck Line';

  const marketSortSummary =
    sortKey === 'time'
      ? `ordenado por hora de inicio (${sortDir === 'asc' ? 'más cercanos' : 'más lejanos'}).`
      : 'ordenado de mayor a menor ventaja (Edge).';

  const marketSubtitle = `${marketBaseLabel} · ${marketSortSummary}`;

  const controlsBar = signals.length > 0 && (
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div
        role="group"
        aria-label="Filtrar filas por valor"
        className="seg-tray inline-flex rounded-full p-0.5"
      >
        <button
          type="button"
          onClick={() => setValueOnly(false)}
          aria-pressed={!valueOnly}
          className={`inline-flex min-h-[36px] items-center rounded-full px-3 text-xs font-bold transition-colors ${
            !valueOnly
              ? 'seg-pill-active seg-btn-active'
              : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
          }`}
        >
          Todos ({signals.length})
        </button>
        <button
          type="button"
          onClick={() => setValueOnly(true)}
          aria-pressed={valueOnly}
          className={`inline-flex min-h-[36px] items-center rounded-full px-3 text-xs font-bold transition-colors ${
            valueOnly
              ? 'seg-pill-active seg-btn-active'
              : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
          }`}
        >
          Con valor ({actionableCount})
        </button>
      </div>

      <button
        type="button"
        onClick={() => handleSort('time', 'Hora de inicio')}
        aria-pressed={sortKey === 'time'}
        className={`inline-flex min-h-[36px] items-center gap-1.5 rounded-full px-3 text-xs font-bold transition-colors ${
          sortKey === 'time' ? 'filter-chip-active' : 'filter-chip-secondary'
        }`}
      >
        <Clock className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
        <span>Hora</span>
        {sortKey === 'time' && (
          <span className="mono-nums text-[11px]" aria-hidden="true">
            {sortDir === 'asc' ? '↑' : '↓'}
          </span>
        )}
      </button>
    </div>
  );

  if (signals.length === 0) {
    return (
      <DashedTeaserCard
        previewVariant="table"
        eyebrow="Tabla Modelo vs Mercado"
        title="No hay filas activas para esta combinación de filtros."
        description="Aquí comparamos el número justo del modelo frente al mercado y resaltamos únicamente la celda de Edge para detectar valor al instante."
        primaryAction={
          hasActiveFilters && onResetFilters
            ? {
                label: 'Mostrar todos los partidos',
                onClick: onResetFilters,
                variant: 'primary',
              }
            : undefined
        }
      />
    );
  }

  if (sortedSignals.length === 0) {
    return (
      <div className="space-y-2.5">
        {controlsBar}
        <DashedTeaserCard
          previewVariant="table"
          eyebrow="Tabla Modelo vs Mercado"
          title="Sin Picks ni jugadas de Valor para este filtro."
          description="Puedes ver todos los partidos proyectados del mercado para comparar modelo vs mercado, revisar señales o compartir cualquier encuentro."
          primaryAction={{
            label: `Ver los ${signals.length} partidos`,
            onClick: () => setValueOnly(false),
            variant: 'primary',
          }}
        />
      </div>
    );
  }

  const inspectedKey = inspectedSignal
    ? `${inspectedSignal.market}:${inspectedSignal.game_id}`
    : null;

  const handleRowSelect = (rowKey: string, openCalc = false) => {
    setSelectedDesktopKey(rowKey);
    if (openCalc) {
      setInspectorTab('calc');
      setInspectorTabNonce((n) => n + 1);
    }
    setExpandedGameId((prev) => (prev === rowKey ? null : rowKey));
  };

  return (
    <div className="space-y-2.5">
      <div className="space-y-2">
        <h3 id={headingId} className="visually-hidden">
          Comparativa Modelo vs Mercado ordenada por Edge
        </h3>
        {controlsBar}
        <p className="text-xs text-[#8B9BB8]">
          {marketSubtitle}{' '}
          <span className="hidden sm:inline">
            Solo la celda del Edge usa color de calor; haz clic en cualquier partido para abrirlo en el Inspector lateral y Calc. MX.
          </span>
        </p>
      </div>

      {/* Live region for screen readers when sort order changes (never aria-live on <table>) */}
      <p role="status" className="visually-hidden">
        {sortAnnouncement}
      </p>

      {/* Split Workspace on Desktop (lg+): Table Left + Sticky Inspector & Calc. MX Right */}
      <div className="lg:grid lg:grid-cols-[minmax(0,1fr)_405px] lg:items-start lg:gap-4 xl:grid-cols-[minmax(0,1fr)_435px]">
        <div className="min-w-0 space-y-2">
          <div
            tabIndex={0}
            role="region"
            aria-labelledby={headingId}
            className="projections-table-wrapper rounded-2xl"
          >
            <table className="projections-table w-full table-fixed border-collapse text-left text-xs sm:table-auto">
              <caption className="visually-hidden">
                Comparativa de proyecciones del modelo frente al mercado ordenada por Edge
              </caption>
              <thead>
                <tr className="text-[11px] font-semibold text-[#8B9BB8]">
                  <th
                    scope="col"
                    aria-sort={
                      sortKey === 'matchup'
                        ? sortDir === 'asc'
                          ? 'ascending'
                          : 'descending'
                        : undefined
                    }
                    className="w-[42%] sm:w-auto sm:min-w-[165px]"
                  >
                    <button
                      type="button"
                      aria-description="Ordenable"
                      onClick={() => handleSort('matchup', 'Partido')}
                      className="flex min-h-[42px] w-full items-center gap-1 px-2.5 py-2 text-left transition-colors hover:text-[#F8FAFC] sm:px-3"
                    >
                      <span>Partido</span>
                      <ArrowDownUp className="sort-indicator h-3 w-3 shrink-0" aria-hidden="true" />
                    </button>
                  </th>

                  <th scope="col" className="hidden px-2 py-2.5 sm:table-cell lg:px-2.5">
                    Lado
                  </th>

                  <th
                    scope="col"
                    aria-sort={
                      sortKey === 'model'
                        ? sortDir === 'asc'
                          ? 'ascending'
                          : 'descending'
                        : undefined
                    }
                    className="w-[17%] text-right sm:w-auto"
                  >
                    <button
                      type="button"
                      aria-description="Ordenable"
                      onClick={() => handleSort('model', 'Modelo')}
                      className="flex min-h-[42px] w-full items-center justify-end gap-1 px-1.5 py-2 text-right transition-colors hover:text-[#F8FAFC] sm:px-2 lg:px-2.5"
                    >
                      <span className="sm:hidden">Mod.</span>
                      <span className="hidden sm:inline">Modelo</span>
                      <ArrowDownUp className="sort-indicator h-3 w-3 shrink-0" aria-hidden="true" />
                    </button>
                  </th>

                  <th
                    scope="col"
                    aria-sort={
                      sortKey === 'market'
                        ? sortDir === 'asc'
                          ? 'ascending'
                          : 'descending'
                        : undefined
                    }
                    className="w-[17%] text-right sm:w-auto"
                  >
                    <button
                      type="button"
                      aria-description="Ordenable"
                      onClick={() => handleSort('market', 'Mercado')}
                      className="flex min-h-[42px] w-full items-center justify-end gap-1 px-1.5 py-2 text-right transition-colors hover:text-[#F8FAFC] sm:px-2 lg:px-2.5"
                    >
                      <span className="sm:hidden">Mkt.</span>
                      <span className="hidden sm:inline">Mercado</span>
                      <ArrowDownUp className="sort-indicator h-3 w-3 shrink-0" aria-hidden="true" />
                    </button>
                  </th>

                  <th
                    scope="col"
                    aria-sort={
                      sortKey === 'edge'
                        ? sortDir === 'asc'
                          ? 'ascending'
                          : 'descending'
                        : undefined
                    }
                    className="w-[24%] text-right sm:w-auto"
                  >
                    <button
                      type="button"
                      aria-description="Ordenable"
                      onClick={() => handleSort('edge', 'Edge')}
                      className="flex min-h-[42px] w-full items-center justify-end gap-1 px-2 py-2 text-right transition-colors hover:text-[#F8FAFC] sm:px-2.5"
                    >
                      <span>Edge</span>
                      <ArrowDownUp className="sort-indicator h-3 w-3 shrink-0" aria-hidden="true" />
                    </button>
                  </th>

                  <th
                    scope="col"
                    aria-sort={
                      sortKey === 'ev'
                        ? sortDir === 'asc'
                          ? 'ascending'
                          : 'descending'
                        : undefined
                    }
                    className="hidden whitespace-nowrap text-right md:table-cell lg:hidden"
                  >
                    <button
                      type="button"
                      aria-description="Ordenable"
                      onClick={() => handleSort('ev', 'EV est.')}
                      className="flex min-h-[42px] w-full items-center justify-end gap-1 whitespace-nowrap px-2 py-2 text-right transition-colors hover:text-[#F8FAFC]"
                    >
                      <span>EV est.</span>
                      <ArrowDownUp className="sort-indicator h-3 w-3 shrink-0" aria-hidden="true" />
                    </button>
                  </th>

                  <th scope="col" className="hidden px-2 py-2.5 text-right 2xl:table-cell">
                    <span className="visually-hidden">Estado y acción</span>
                  </th>
                </tr>
              </thead>

              <tbody>
                {sortedSignals.map((signal) => {
                  const rowKey = `${signal.market}:${signal.game_id}`;
                  const isExpanded = expandedGameId === rowKey;
                  const isDesktopSelected = inspectedKey === rowKey;
                  const sched = formatGameSchedule(signal.commence_time, nowMs);
                  const unit = getEdgeUnit(signal);
                  const edgeParts = formatEdgeDisplayParts(signal.stat_edge, unit);
                  const heatTier = getEdgeHeatTier(signal);
                  const heatClass = getEdgeHeatClass(heatTier);
                  const formatted = formatModelAndMarketCell(signal);
                  const formattedCompact = formatModelAndMarketCell(signal, true);
                  const bridge = computeProbabilityBridgeMetrics({
                    modelProbPct: signal.cover_prob_pct,
                    impliedProbPct: signal.implied_prob_pct,
                    pushProbPct: signal.push_prob_pct,
                    sideOdds: signal.side_odds,
                  });
                  const awayAbbr =
                    getTeamBranding(signal.sport, signal.away_team)?.abbr ??
                    getShortTeamMascot(signal.away_team).slice(0, 3);
                  const homeAbbr =
                    getTeamBranding(signal.sport, signal.home_team)?.abbr ??
                    getShortTeamMascot(signal.home_team).slice(0, 3);
                  const id = pickStorageId(signal);
                  const isTracked = trackedIds.has(id);
                  const isSkip = signal.verdict === 'SKIP';
                  const isPick = signal.verdict === 'PICK';
                  const skipReason = isSkip ? getSkipReason(signal) : null;
                  const isFirstHalf =
                    signal.market === 'spreads_1h' || signal.market === 'totals_1h';
                  const stakeStr =
                    !isSkip && signal.stake_units > 0
                      ? formatStakeUnits(signal.stake_units)
                      : null;
                  const isNewlySynced = newlySyncedPickIds?.has(id) ?? false;

                  return (
                    <Fragment key={rowKey}>
                      <motion.tr
                        layout={prefersReducedMotion ? false : 'position'}
                        transition={
                          prefersReducedMotion
                            ? { duration: 0 }
                            : { layout: { duration: 0.24, ease: [0.16, 1, 0.3, 1] } }
                        }
                        onClick={() => handleRowSelect(rowKey)}
                        aria-selected={isDesktopSelected}
                        className={`proj-data-row proj-row-reveal cursor-pointer transition-colors ${
                          isExpanded ? 'bg-white/[0.04]' : ''
                        } ${
                          isDesktopSelected
                            ? 'lg:bg-[#C8F135]/[0.07] lg:shadow-[inset_3px_0_0_0_#C8F135]'
                            : ''
                        } ${isNewlySynced ? 'pick-row-pop-in' : ''}`}
                      >
                        <th scope="row" className="px-2.5 py-2.5 sm:px-3">
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              handleRowSelect(rowKey);
                            }}
                            aria-expanded={isExpanded}
                            className="flex min-h-[40px] w-full items-center justify-between gap-1.5 text-left"
                          >
                            <div className="proj-row-shift sm:max-w-[215px] lg:max-w-[190px] xl:max-w-[215px]">
                              <span className="hidden shrink-0 sm:inline-flex">
                                <MatchupLogos
                                  sport={signal.sport}
                                  awayTeam={signal.away_team}
                                  homeTeam={signal.home_team}
                                  size={20}
                                />
                              </span>
                              <div className="min-w-0">
                                <p className="flex items-center gap-1.5 truncate text-xs font-semibold text-[#F8FAFC] sm:text-[13px]">
                                  <span className="truncate sm:hidden">
                                    {awayAbbr} @ {homeAbbr}
                                  </span>
                                  <span className="hidden truncate sm:inline">
                                    {signal.away_team} @ {signal.home_team}
                                  </span>
                                  {!isSkip && (
                                    <span
                                      className={`mono-nums shrink-0 rounded px-1 py-0.5 text-[8.5px] font-bold sm:text-[9px] ${
                                        isPick
                                          ? 'bg-[#C8F135]/16 text-[#C8F135] border border-[#C8F135]/40'
                                          : 'border border-teal-400/35 bg-teal-500/12 text-teal-300'
                                      }`}
                                    >
                                      {isPick ? 'PICK' : 'VALOR'}
                                    </span>
                                  )}
                                </p>
                                <p className="mono-nums truncate text-[10px] font-medium text-[#CBD5E1] sm:hidden">
                                  {formattedCompact.sideCompact}
                                  {skipReason && (
                                    <span className="ml-1.5 text-[#8B9BB8]">· {skipReason}</span>
                                  )}
                                </p>
                                <p
                                  className={`mono-nums truncate text-[10px] font-normal ${
                                    sched.isLive ? 'text-amber-300' : 'text-[#8B9BB8]'
                                  }`}
                                >
                                  {signal.sport}
                                  {isFirstHalf ? ' · 1H' : ''} ·{' '}
                                  {sched.isLive
                                    ? `${sched.dayTag} · en curso`
                                    : sched.relativeDay === 'today'
                                      ? sched.timeLabel
                                      : `${sched.dayTag} ${sched.timeLabel}`}
                                </p>
                              </div>
                            </div>
                            <ChevronDown
                              className={`h-3.5 w-3.5 shrink-0 text-[#8B9BB8] transition-transform lg:hidden ${
                                isExpanded ? 'rotate-180 text-[#F8FAFC]' : ''
                              }`}
                              aria-hidden="true"
                            />
                          </button>
                        </th>

                        {/* Recommended side + explicit SKIP micro-tag (desktop/tablet) */}
                        <td className="hidden whitespace-nowrap px-2 py-2.5 text-xs font-semibold text-[#CBD5E1] sm:table-cell lg:px-2.5">
                          <span className={`block ${isDesktopSelected ? 'lg:text-[#C8F135]' : ''}`}>
                            {formatted.sideCompact}
                          </span>
                          {skipReason ? (
                            <span
                              title={`SKIP: ${skipReason}`}
                              className="mono-nums mt-0.5 inline-block rounded-full border border-white/[0.12] bg-white/[0.04] px-1.5 py-0.5 text-[9.5px] font-medium text-[#8B9BB8]"
                            >
                              {skipReason}
                            </span>
                          ) : isTracked ? (
                            <span className="mono-nums mt-0.5 inline-block rounded-full border border-[#C8F135]/45 bg-[#C8F135]/12 px-1.5 py-0.5 text-[9.5px] font-bold text-[#C8F135]">
                              ✓ Siguiendo
                            </span>
                          ) : null}
                        </td>

                        {/* Model column (strictly neutral) */}
                        <td className="mono-nums whitespace-nowrap px-1.5 py-2.5 text-right text-xs font-bold text-[#F8FAFC] sm:px-2 sm:text-[13px] lg:px-2.5">
                          {formatted.modelText}
                        </td>

                        {/* Market column (strictly neutral) */}
                        <td className="mono-nums whitespace-nowrap px-1.5 py-2.5 text-right text-xs text-[#CBD5E1] sm:px-2 sm:text-[13px] lg:px-2.5">
                          <span className="block sm:hidden">{formattedCompact.marketText}</span>
                          <span className="hidden sm:block">{formatted.marketText}</span>
                          {formatted.marketSub && (
                            <span className="hidden text-[10px] font-normal text-[#8B9BB8] sm:block">
                              {formatted.marketSub}
                            </span>
                          )}
                        </td>

                        {/* Edge column (ONLY cell with discrete heat tint + condensed giant readout) */}
                        <td
                          className={`mono-nums whitespace-nowrap px-2 py-2 text-right sm:px-2.5 sm:py-2.5 ${heatClass}`}
                        >
                          <span className="inline-flex items-baseline justify-end gap-0.5 sm:gap-1">
                            {heatTier === 'strong' && (
                              <span aria-hidden="true" className="self-center text-[9px] leading-none">
                                ▲
                              </span>
                            )}
                            <span className="edge-giant-num">{edgeParts.number}</span>
                            <span className="edge-giant-unit sm:hidden">{edgeParts.unitCompact}</span>
                            <span className="edge-giant-unit hidden sm:inline">
                              {edgeParts.unitDesktop}
                            </span>
                          </span>
                          <span className="mt-0.5 hidden text-[10px] font-medium opacity-85 sm:block">
                            {formatGapPp(bridge.gapPp)} vs eq.
                          </span>
                        </td>

                        {/* EV est. column (md tablet only; on lg+ full EV & Calc. MX live in sticky Inspector) */}
                        <td className="mono-nums hidden whitespace-nowrap px-2 py-2.5 text-right text-xs font-semibold text-[#CBD5E1] md:table-cell lg:hidden">
                          {signal.ev_pct >= 0
                            ? `+${signal.ev_pct.toFixed(1)}%`
                            : `−${Math.abs(signal.ev_pct).toFixed(1)}%`}
                        </td>

                        {/* Quick action column (ultra-wide 2xl+ only; lg/xl uses sticky Inspector CTA) */}
                        <td className="hidden whitespace-nowrap px-2 py-2.5 text-right 2xl:table-cell">
                          {!isSkip ? (
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                handleFollowClick(signal);
                              }}
                              aria-pressed={isTracked}
                              aria-label={
                                isTracked
                                  ? `Dejar de seguir ${signal.recommended_side}`
                                  : `Seguir ${signal.recommended_side}`
                              }
                              data-always-visible="true"
                              className={`btn-overshoot inline-flex min-h-[32px] items-center justify-center gap-1 rounded-full px-2.5 text-[11px] font-bold transition-colors ${
                                poppingFollowId === id ? 'btn-overshoot-pop' : ''
                              } ${
                                isTracked
                                  ? 'border border-[#C8F135]/60 bg-[#C8F135]/15 text-[#C8F135]'
                                  : 'cta-close-shadow bg-[#C8F135] text-[#080C18] hover:opacity-90'
                              }`}
                            >
                              {isTracked ? (
                                <BookmarkCheck className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                              ) : (
                                <Bookmark className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                              )}
                              <span>{isTracked ? 'Siguiendo' : 'Seguir'}</span>
                            </button>
                          ) : (
                            <span
                              title={`SKIP: ${skipReason ?? 'Sin valor'}`}
                              className="mono-nums inline-flex max-w-[125px] items-center truncate rounded-full border border-white/[0.12] bg-white/[0.04] px-2 py-0.5 text-[10px] font-medium text-[#8B9BB8]"
                            >
                              {skipReason}
                            </span>
                          )}
                        </td>
                      </motion.tr>

                      {/* Mobile & Tablet (< lg) inline accordion details (Fast closing: 220ms open, 110ms close) */}
                      <AnimatePresence initial={false}>
                        {isExpanded && (
                          <tr className="bg-[#0B1224] lg:hidden">
                            <td colSpan={7} className="p-0">
                              <motion.div
                                initial={
                                  prefersReducedMotion ? false : { opacity: 0, height: 0 }
                                }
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
                                className="overflow-hidden"
                              >
                                <div className="max-w-[calc(100vw-26px)] space-y-3 border-b border-white/[0.08] px-2.5 py-3 sm:max-w-none sm:px-5 sm:py-4">
                                  <div className="navy-inset rounded-xl p-2.5 sm:p-3.5">
                                    <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                                      <div className="min-w-0 flex-1 space-y-2">
                                        <div className="flex flex-wrap items-center gap-1.5">
                                          <span
                                            className={`inline-flex items-center rounded-full px-2 py-0.5 text-[10px] font-bold tracking-wide uppercase ${
                                              isPick
                                                ? 'bg-[#C8F135] text-[#080C18]'
                                                : isSkip
                                                  ? 'border border-white/[0.14] bg-white/[0.05] text-[#8B9BB8]'
                                                  : 'border border-teal-400/40 bg-teal-500/15 text-teal-300'
                                            }`}
                                          >
                                            {isPick ? 'Pick' : isSkip ? 'Sin valor' : 'Valor'}
                                          </span>
                                          {isFirstHalf && (
                                            <span className="inline-flex items-center rounded-full border border-sky-400/45 bg-sky-500/14 px-1.5 py-0.5 text-[10px] font-bold text-sky-300">
                                              1H
                                            </span>
                                          )}
                                          <span className="mono-nums min-w-0 break-words text-xs font-semibold text-[#F8FAFC] sm:text-sm">
                                            {signal.recommended_side}
                                          </span>
                                          <span className="mono-nums text-xs text-[#8B9BB8]">
                                            · {signal.bookmaker} ({formatOdds(signal.side_odds)})
                                          </span>
                                        </div>

                                        <div className="flex flex-wrap items-center gap-2 text-xs">
                                          {stakeStr ? (
                                            <span className="mono-nums inline-flex items-center rounded-full border border-[#C8F135]/40 bg-[#C8F135]/12 px-2.5 py-0.5 text-xs font-bold text-[#C8F135]">
                                              Stake {stakeStr}
                                              {oneUnitMxn > 0
                                                ? ` (${formatMxn(roundMoney(oneUnitMxn * signal.stake_units))})`
                                                : ''}
                                            </span>
                                          ) : isSkip ? (
                                            <span className="inline-flex items-center rounded-full border border-white/[0.12] bg-white/[0.04] px-2.5 py-0.5 text-xs font-medium text-[#CBD5E1]">
                                              {skipReason}
                                            </span>
                                          ) : null}

                                          <PillarDots
                                            pillars={signal.confluence_pillars}
                                            score={signal.confluence_score}
                                            compact
                                          />

                                          <span
                                            className={`mono-nums inline-flex items-center gap-1 text-xs ${
                                              sched.isLive
                                                ? 'font-semibold text-amber-300'
                                                : 'text-[#CBD5E1]'
                                            }`}
                                          >
                                            <Clock
                                              className="h-3.5 w-3.5 shrink-0 opacity-80"
                                              aria-hidden="true"
                                            />
                                            <time dateTime={signal.commence_time}>
                                              {sched.fullLabel}
                                            </time>
                                          </span>
                                        </div>
                                      </div>

                                      <div className="flex shrink-0 flex-wrap items-center gap-2">
                                        {!isSkip && (
                                          <button
                                            type="button"
                                            onClick={() => handleFollowClick(signal)}
                                            aria-pressed={isTracked}
                                            className={`btn-overshoot inline-flex min-h-[44px] items-center gap-1.5 rounded-full px-3.5 text-xs font-bold transition-colors ${
                                              poppingFollowId === id ? 'btn-overshoot-pop' : ''
                                            } ${
                                              isTracked
                                                ? 'border border-[#C8F135]/60 bg-[#C8F135]/15 text-[#C8F135]'
                                                : 'bg-[#C8F135] text-[#080C18] hover:opacity-90'
                                            }`}
                                          >
                                            {isTracked ? (
                                              <BookmarkCheck
                                                className="h-3.5 w-3.5"
                                                aria-hidden="true"
                                              />
                                            ) : (
                                              <Bookmark
                                                className="h-3.5 w-3.5"
                                                aria-hidden="true"
                                              />
                                            )}
                                            <span>{isTracked ? 'Siguiendo' : 'Seguir'}</span>
                                          </button>
                                        )}
                                        <ShareSignalButton signal={signal} compact />
                                      </div>
                                    </div>
                                  </div>

                                  <SignalDetailsPanel
                                    signal={signal}
                                    apiBaseUrl={apiBaseUrl}
                                    staticMode={staticMode}
                                    nowMs={nowMs}
                                    lastUpdatedAt={lastUpdatedAt}
                                  />
                                </div>
                              </motion.div>
                            </td>
                          </tr>
                        )}
                      </AnimatePresence>
                    </Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>

          <p className="mono-nums text-[11px] text-[#8B9BB8]">
            <span className="lg:hidden">
              Toca cualquier partido para ver stake, señales, compartir, Puente de Probabilidad y Calc. MX.
            </span>
            <span className="hidden lg:inline">
              Haz clic en cualquier fila para inspeccionarla a la derecha con Puente de Probabilidad, bajas y Calc. MX.
            </span>
          </p>
        </div>

        {/* Sticky Desktop Slide-Over Inspector & Embedded Calc. MX (lg+) */}
        {inspectedSignal && (() => {
          const inspId = pickStorageId(inspectedSignal);
          const inspTracked = trackedIds.has(inspId);
          const inspSkip = inspectedSignal.verdict === 'SKIP';
          const inspPick = inspectedSignal.verdict === 'PICK';
          const inspHeadline = formatCondensedPickHeadline(inspectedSignal);
          const inspUnits = inspectedSignal.stake_units > 0 ? inspectedSignal.stake_units : 0.5;
          const inspMxn = oneUnitMxn > 0 ? roundMoney(oneUnitMxn * inspUnits) : 0;
          const inspStakeTxt =
            inspMxn > 0
              ? `${formatStakeUnits(inspUnits)} (${formatMxn(inspMxn)})`
              : formatStakeUnits(inspUnits);
          const inspAwayAbbr =
            getTeamBranding(inspectedSignal.sport, inspectedSignal.away_team)?.abbr ??
            getShortTeamMascot(inspectedSignal.away_team).slice(0, 3);
          const inspHomeAbbr =
            getTeamBranding(inspectedSignal.sport, inspectedSignal.home_team)?.abbr ??
            getShortTeamMascot(inspectedSignal.home_team).slice(0, 3);
          const inspSched = formatGameSchedule(inspectedSignal.commence_time, nowMs);

          return (
            <aside
              aria-label="Inspector del partido y Calc. MX"
              className="elevated-card hidden rounded-2xl p-4 ring-1 ring-[#C8F135]/25 lg:sticky lg:top-[7.25rem] lg:block"
            >
              {/* Inspector Header */}
              <div className="space-y-2.5 border-b border-white/[0.08] pb-3">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="mono-nums flex flex-wrap items-center gap-1.5 text-[10.5px] font-bold">
                      <span className="text-[#C8F135]">
                        INSPECTOR · {inspAwayAbbr} @ {inspHomeAbbr}
                      </span>
                      <span className="text-white/25" aria-hidden="true">
                        ·
                      </span>
                      <span className="font-normal text-[#8B9BB8]">
                        {inspectedSignal.sport} · {inspSched.fullLabel}
                      </span>
                    </div>
                    <h3 className="font-display-condensed mt-1 text-2xl font-extrabold text-[#F8FAFC]">
                      <span className={inspPick ? 'text-[#C8F135]' : inspSkip ? 'text-[#CBD5E1]' : 'text-teal-300'}>
                        {inspHeadline.accent}
                      </span>{' '}
                      <span>{inspHeadline.suffix}</span>
                    </h3>
                  </div>

                  <span
                    className={`mono-nums shrink-0 rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${
                      inspPick
                        ? 'bg-[#C8F135] text-[#080C18]'
                        : inspSkip
                          ? 'border border-white/[0.14] bg-white/[0.05] text-[#8B9BB8]'
                          : 'border border-teal-400/45 bg-teal-500/15 text-teal-300'
                    }`}
                  >
                    {inspPick ? '● PICK' : inspSkip ? 'SKIP' : '◐ VALOR'}
                  </span>
                </div>

                {/* Quick Status + Direct Calc. MX + Follow CTA */}
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <PillarDots
                      pillars={inspectedSignal.confluence_pillars}
                      score={inspectedSignal.confluence_score}
                      compact
                    />
                    {inspSkip && (
                      <span className="mono-nums rounded-full border border-white/[0.12] bg-white/[0.04] px-2 py-0.5 text-[10px] font-medium text-[#CBD5E1]">
                        {getSkipReason(inspectedSignal)}
                      </span>
                    )}
                  </div>

                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => {
                        setInspectorTab('calc');
                        setInspectorTabNonce((n) => n + 1);
                      }}
                      className="mono-nums inline-flex min-h-[34px] items-center gap-1 rounded-full border border-[#C8F135]/40 bg-[#C8F135]/10 px-2.5 text-[11px] font-bold text-[#C8F135] transition-colors hover:bg-[#C8F135]/20"
                    >
                      <Calculator className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                      <span>Calc. MX</span>
                    </button>
                    <ShareSignalButton signal={inspectedSignal} compact />
                  </div>
                </div>

                {!inspSkip && (
                  <button
                    type="button"
                    onClick={() => handleFollowClick(inspectedSignal)}
                    aria-pressed={inspTracked}
                    className={`btn-overshoot mono-nums inline-flex min-h-[40px] w-full items-center justify-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-bold transition-colors ${
                      poppingFollowId === inspId ? 'btn-overshoot-pop' : ''
                    } ${
                      inspTracked
                        ? 'border border-[#C8F135]/60 bg-[#C8F135]/15 text-[#C8F135]'
                        : 'cta-close-shadow bg-[#C8F135] text-[#080C18] hover:opacity-90'
                    }`}
                  >
                    {inspTracked ? (
                      <BookmarkCheck className="h-4 w-4 shrink-0" aria-hidden="true" />
                    ) : (
                      <Bookmark className="h-4 w-4 shrink-0" aria-hidden="true" />
                    )}
                    <span>
                      {inspTracked
                        ? `Siguiendo · ${inspStakeTxt}`
                        : `Seguir en Mis picks · ${inspStakeTxt}`}
                    </span>
                  </button>
                )}
              </div>

              {/* Scrollable Embedded SignalDetailsPanel (Resumen + Mercado + Bajas + Calc. MX) */}
              <div className="mt-3 max-h-[calc(100dvh-18rem)] overflow-y-auto pr-0.5">
                <SignalDetailsPanel
                  key={inspectedKey ?? 'empty'}
                  signal={inspectedSignal}
                  apiBaseUrl={apiBaseUrl}
                  staticMode={staticMode}
                  nowMs={nowMs}
                  lastUpdatedAt={lastUpdatedAt}
                  initialTab={inspectorTab}
                  tabRequestNonce={inspectorTabNonce}
                />
              </div>
            </aside>
          );
        })()}
      </div>
    </div>
  );
}
