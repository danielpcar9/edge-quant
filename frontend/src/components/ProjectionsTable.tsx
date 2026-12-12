import { Fragment, useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import { ArrowDownUp, Bookmark, BookmarkCheck, ChevronDown, Clock, X } from 'lucide-react';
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
  isActionableSignal,
  displayBookName,
} from '../utils/signalSummary';
import {
  DRAWER_CLOSE_S,
  DRAWER_OPEN_S,
  EASE_STANDARD,
  PANEL_CLOSE_S,
  PANEL_OPEN_S,
  SCRIM_CLOSE_S,
  SCRIM_OPEN_S,
  rowStaggerDelay,
} from '../utils/motion';
import { getTeamBranding } from '../utils/teamLogos';
import { formatGameSchedule } from '../utils/timeFormat';
import { peekMotionIntensity, primeSuccessPulse } from '../utils/motionFrequency';
import { followButtonLabel } from '../utils/followLabel';
import {
  formatMxn,
  pickStorageId,
  roundMoney,
  type BankrollConfig,
  type TrackedPick,
} from '../utils/trackedPicks';
import { DashedTeaserCard } from './DashedTeaserCard';
import { MorphIcon } from './MorphIcon';
import { PillarDots } from './PillarDots';
import { ShareSignalButton } from './ShareSignalButton';
import { SignalDetailsPanel, type DetailTabId } from './SignalDetailsPanel';
import { RubberScroll } from './RubberScroll';
import { MatchupLogos } from './TeamLogo';

interface ProjectionsTableProps {
  signals: ActiveSignal[];
  marketFilter: MarketFilter;
  nowMs: number;
  lastUpdatedAt?: string | null;
  apiBaseUrl: string;
  staticMode?: boolean;
  trackedIds: Set<string>;
  trackedPicksById?: Map<string, TrackedPick>;
  bankroll?: BankrollConfig;
  currentBankrollMxn?: number;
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
  if (sharpOpposes && rlmOpposes) return 'Dinero pro + línea en contra';
  if (sharpOpposes) return 'Dinero pro en contra';
  if (rlmOpposes) return 'Línea en contra';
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

/**
 * Resalta solo las diferencias: el fondo de color se reserva para las jugadas
 * accionables (PICK/VALOR) con ventaja fuerte o confirmada por la línea justa.
 * SKIP, ventajas bajas y negativas quedan sin fondo, para que el ojo vaya directo
 * a lo que cambia entre opciones y no a cada fila.
 */
function getEdgeHeatClass(tier: EdgeHeatTier, isSkip: boolean): string {
  if (isSkip) return 'edge-heat-cell edge-heat-plain';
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
  trackedPicksById,
  bankroll,
  currentBankrollMxn = 0,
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
  const [openRowKey, setOpenRowKey] = useState<string | null>(null);
  const [isDesktop, setIsDesktop] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.matchMedia('(min-width: 1024px)').matches : true
  );
  const [inspectorTab, setInspectorTab] = useState<DetailTabId>('lectura');
  const [inspectorTabNonce, setInspectorTabNonce] = useState<number>(0);
  const [poppingFollowId, setPoppingFollowId] = useState<string | null>(null);
  const followPopTimerRef = useRef<number | null>(null);

  const closeDetails = useCallback(() => {
    setOpenRowKey(null);
  }, []);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const mq = window.matchMedia('(min-width: 1024px)');
    const onChange = (e: MediaQueryListEvent) => setIsDesktop(e.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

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
    () => signals.filter(isActionableSignal).length,
    [signals]
  );

  const visibleSignals = useMemo(
    () => (valueOnly ? signals.filter(isActionableSignal) : signals),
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

  const activeSignal = useMemo(() => {
    if (!openRowKey || sortedSignals.length === 0) return null;
    return sortedSignals.find((s) => `${s.market}:${s.game_id}` === openRowKey) ?? null;
  }, [sortedSignals, openRowKey]);

  const inspectedSignal = isDesktop ? activeSignal : null;

  // Close details on Escape (desktop + mobile) and lock background scroll only for desktop drawer
  useEffect(() => {
    if (!activeSignal || typeof window === 'undefined') return;
    const prevOverflow = document.body.style.overflow;
    if (isDesktop) {
      document.body.style.overflow = 'hidden';
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        closeDetails();
      }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.body.style.overflow = prevOverflow;
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [activeSignal, isDesktop, closeDetails]);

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
      primeSuccessPulse('follow');
      setPoppingFollowId(id);
      followPopTimerRef.current = window.setTimeout(() => {
        setPoppingFollowId(null);
        followPopTimerRef.current = null;
      }, 340);
    }
    // Optimista: el estado local cambia en este mismo tick; el sync con Firebase va después.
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
      : 'ordenado de mayor a menor ventaja.';

  const marketSubtitle = `${marketBaseLabel} · ${marketSortSummary}`;

  const controlsBar = signals.length > 0 && (
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div
        role="group"
        aria-label="Filtrar filas accionables"
        className="seg-tray inline-flex rounded-full p-0.5"
      >
        <button
          type="button"
          onClick={() => setValueOnly(false)}
          aria-pressed={!valueOnly}
          className={`inline-flex min-h-[44px] items-center rounded-full px-3 text-small font-bold transition-colors ${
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
          className={`inline-flex min-h-[44px] items-center rounded-full px-3 text-small font-bold transition-colors ${
            valueOnly
              ? 'seg-pill-active seg-btn-active'
              : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
          }`}
        >
          Accionables ({actionableCount})
        </button>
      </div>

      <button
        type="button"
        onClick={() => handleSort('time', 'Hora de inicio')}
        aria-pressed={sortKey === 'time'}
        className={`inline-flex min-h-[44px] items-center gap-1.5 rounded-full px-3 text-small font-bold transition-colors ${
          sortKey === 'time' ? 'filter-chip-active' : 'filter-chip-secondary'
        }`}
      >
        <Clock className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
        <span>Hora</span>
        {sortKey === 'time' && (
          <span className="mono-nums text-caption" aria-hidden="true">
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
        description="Aquí comparamos el número justo del modelo frente al mercado y resaltamos con color solo la ventaja para que veas el valor al instante."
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
    if (openCalc) {
      setOpenRowKey(rowKey);
      setInspectorTab('calc');
      setInspectorTabNonce((n) => n + 1);
      return;
    }
    setInspectorTab('lectura');
    setInspectorTabNonce((n) => n + 1);
    setOpenRowKey((prev) => (prev === rowKey ? null : rowKey));
  };

  return (
    <div className="space-y-2.5">
      <div className="stage-dimmable space-y-2">
        <h3 id={headingId} className="visually-hidden">
          Comparativa modelo vs mercado ordenada por ventaja
        </h3>
        {controlsBar}
        <p className="text-small text-[#8B9BB8]">
          {marketSubtitle}{' '}
          <span className="hidden sm:inline">
            Solo se colorea la ventaja de las jugadas accionables; haz clic en cualquier partido para abrir el Detalle de la tabla y Calc. MX.
          </span>
        </p>
      </div>

      {/* Live region for screen readers when sort order changes (never aria-live on <table>) */}
      <p role="status" className="visually-hidden">
        {sortAnnouncement}
      </p>

      {/* Full-Width Modelo vs Mercado Table (on-demand slide-over drawer opens on row click in Desktop lg+) */}
      <div className="min-w-0 space-y-2">
          <div
            tabIndex={0}
            role="region"
            aria-labelledby={headingId}
            className="projections-table-wrapper rounded-2xl"
          >
            <table className="projections-table w-full table-fixed border-collapse text-left text-small sm:table-auto">
              <caption className="visually-hidden">
                Comparativa de proyecciones del modelo frente al mercado ordenada por ventaja
              </caption>
              <thead className="stage-dimmable">
                <tr className="text-caption font-semibold text-[#8B9BB8]">
                  <th
                    scope="col"
                    aria-sort={
                      sortKey === 'matchup'
                        ? sortDir === 'asc'
                          ? 'ascending'
                          : 'descending'
                        : undefined
                    }
                    className="w-[42%] sm:w-auto sm:min-w-[200px]"
                  >
                    <button
                      type="button"
                      aria-description="Ordenable"
                      onClick={() => handleSort('matchup', 'Partido')}
                      className="flex min-h-[44px] w-full items-center gap-1 px-2.5 py-2 text-left transition-colors hover:text-[#F8FAFC] sm:px-3.5"
                    >
                      <span>Partido</span>
                      <ArrowDownUp className="sort-indicator h-3 w-3 shrink-0" aria-hidden="true" />
                    </button>
                  </th>

                  <th scope="col" className="hidden px-2.5 py-2.5 sm:table-cell lg:px-3">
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
                      className="flex min-h-[44px] w-full items-center justify-end gap-1 px-1.5 py-2 text-right transition-colors hover:text-[#F8FAFC] sm:px-2.5 lg:px-3"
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
                      className="flex min-h-[44px] w-full items-center justify-end gap-1 px-1.5 py-2 text-right transition-colors hover:text-[#F8FAFC] sm:px-2.5 lg:px-3"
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
                      onClick={() => handleSort('edge', 'Ventaja')}
                      className="flex min-h-[44px] w-full items-center justify-end gap-1 px-2 py-2 text-right transition-colors hover:text-[#F8FAFC] sm:px-3"
                    >
                      <span>Ventaja</span>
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
                    className="hidden whitespace-nowrap text-right md:table-cell"
                  >
                    <button
                      type="button"
                      aria-description="Ordenable"
                      onClick={() => handleSort('ev', 'Valor est.')}
                      className="flex min-h-[44px] w-full items-center justify-end gap-1 whitespace-nowrap px-2.5 py-2 text-right transition-colors hover:text-[#F8FAFC] lg:px-3"
                    >
                      <span>Valor est.</span>
                      <ArrowDownUp className="sort-indicator h-3 w-3 shrink-0" aria-hidden="true" />
                    </button>
                  </th>

                  <th scope="col" className="hidden px-2.5 py-2.5 text-right lg:table-cell lg:px-3.5">
                    <span className="visually-hidden">Acción</span>
                  </th>
                </tr>
              </thead>

              <tbody>
                {sortedSignals.map((signal, idx) => {
                  const rowKey = `${signal.market}:${signal.game_id}`;
                  const isExpanded = !isDesktop && activeSignal !== null && openRowKey === rowKey;
                  const isDesktopSelected = isDesktop && inspectedKey === rowKey;
                  const sched = formatGameSchedule(signal.commence_time, nowMs);
                  const unit = getEdgeUnit(signal);
                  const edgeParts = formatEdgeDisplayParts(signal.stat_edge, unit);
                  const heatTier = getEdgeHeatTier(signal);
                  const heatClass = getEdgeHeatClass(heatTier, signal.verdict === 'SKIP');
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
                        initial={prefersReducedMotion ? false : { opacity: 0, y: 8 }}
                        animate={{ opacity: 1, y: 0 }}
                        transition={
                          prefersReducedMotion
                            ? { duration: 0 }
                            : {
                                duration: 0.2,
                                delay: rowStaggerDelay(idx),
                                ease: EASE_STANDARD,
                                layout: { duration: 0.22, ease: EASE_STANDARD },
                              }
                        }
                        onClick={() => handleRowSelect(rowKey)}
                        aria-selected={isDesktopSelected}
                        data-stage-source={isExpanded || undefined}
                        className={`stage-dimmable proj-data-row cursor-pointer transition-colors ${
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
                            className="flex min-h-[44px] w-full items-center justify-between gap-1.5 text-left"
                          >
                            <div className="proj-row-shift sm:max-w-[265px] lg:max-w-[315px]">
                              <span className="hidden shrink-0 sm:inline-flex">
                                <MatchupLogos
                                  sport={signal.sport}
                                  awayTeam={signal.away_team}
                                  homeTeam={signal.home_team}
                                  size={20}
                                />
                              </span>
                              <div className="min-w-0">
                                <p className="flex items-center gap-1.5 truncate text-small font-semibold text-[#F8FAFC]">
                                  <span className="truncate sm:hidden">
                                    {awayAbbr} @ {homeAbbr}
                                  </span>
                                  <span className="hidden truncate sm:inline">
                                    {signal.away_team} @ {signal.home_team}
                                  </span>
                                  {!isSkip && (
                                    <span
                                      className={`mono-nums shrink-0 rounded px-1 py-0.5 text-caption font-bold ${
                                        isPick
                                          ? 'bg-[#C8F135]/16 text-[#C8F135] border border-[#C8F135]/40'
                                          : 'border border-teal-400/35 bg-teal-500/12 text-teal-300'
                                      }`}
                                    >
                                      {isPick ? 'PICK' : 'VALOR'}
                                    </span>
                                  )}
                                </p>
                                <p className="mono-nums truncate text-caption font-medium text-[#CBD5E1] sm:hidden">
                                  {formattedCompact.sideCompact}
                                  {skipReason && (
                                    <span className="ml-1.5 text-[#8B9BB8]">· {skipReason}</span>
                                  )}
                                </p>
                                <p
                                  className={`mono-nums truncate text-caption font-normal ${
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
                        <td className="hidden whitespace-nowrap px-2 py-2.5 text-small font-semibold text-[#CBD5E1] sm:table-cell lg:px-2.5">
                          <span className={`block ${isDesktopSelected ? 'lg:text-[#C8F135]' : ''}`}>
                            {formatted.sideCompact}
                          </span>
                          {skipReason ? (
                            <span
                              title={`SKIP: ${skipReason}`}
                              className="mono-nums mt-0.5 inline-block rounded-full border border-white/[0.12] bg-white/[0.04] px-1.5 py-0.5 text-caption font-medium text-[#8B9BB8]"
                            >
                              {skipReason}
                            </span>
                          ) : isTracked ? (
                            <span className="mono-nums mt-0.5 inline-block rounded-full border border-[#C8F135]/45 bg-[#C8F135]/12 px-1.5 py-0.5 text-caption font-bold text-[#C8F135]">
                              ✓ Siguiendo
                            </span>
                          ) : null}
                        </td>

                        {/* Model column (strictly neutral) */}
                        <td className="num whitespace-nowrap px-1.5 py-2.5 text-right text-small font-bold text-[#F8FAFC] sm:px-2 lg:px-2.5">
                          {formatted.modelText}
                        </td>

                        {/* Market column (strictly neutral) */}
                        <td className="num whitespace-nowrap px-1.5 py-2.5 text-right text-small text-[#CBD5E1] sm:px-2 lg:px-2.5">
                          <span className="block sm:hidden">{formattedCompact.marketText}</span>
                          <span className="hidden sm:block">{formatted.marketText}</span>
                          {formatted.marketSub && (
                            <span className="hidden text-caption font-normal text-[#8B9BB8] sm:block">
                              {formatted.marketSub}
                            </span>
                          )}
                        </td>

                        {/* Edge column (ONLY cell with discrete heat tint + condensed giant readout) */}
                        <td
                          className={`mono-nums whitespace-nowrap px-2 py-2 text-right sm:px-2.5 sm:py-2.5 ${heatClass}`}
                        >
                          <span className="inline-flex items-baseline justify-end gap-0.5 sm:gap-1">
                            {heatTier === 'strong' && signal.verdict !== 'SKIP' && (
                              <span aria-hidden="true" className="self-center text-caption leading-none">
                                ▲
                              </span>
                            )}
                            <span className="edge-giant-num">{edgeParts.number}</span>
                            <span className="edge-giant-unit sm:hidden">{edgeParts.unitCompact}</span>
                            <span className="edge-giant-unit hidden sm:inline">
                              {edgeParts.unitDesktop}
                            </span>
                          </span>
                          <span className="mt-0.5 hidden text-caption font-medium opacity-85 sm:block">
                            {formatGapPp(bridge.gapPp)} vs momio
                          </span>
                        </td>

                        {/* EV est. column (visible on md+ full-width table) */}
                        <td className="num hidden whitespace-nowrap px-2.5 py-2.5 text-right text-small font-semibold text-[#CBD5E1] md:table-cell lg:px-3">
                          {signal.ev_pct >= 0
                            ? `+${signal.ev_pct.toFixed(1)}%`
                            : `−${Math.abs(signal.ev_pct).toFixed(1)}%`}
                        </td>

                        {/* Quick action column (full-width desktop lg+: Seguir for PICK/VALOR, Detalle → for SKIP) */}
                        <td className="hidden whitespace-nowrap px-2.5 py-2.5 text-right lg:table-cell lg:px-3.5">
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
                              className={`btn-overshoot inline-flex min-h-[44px] items-center justify-center gap-1 rounded-full px-3 text-caption font-bold transition-colors ${
                                poppingFollowId === id ? 'btn-overshoot-pop' : ''
                              } ${
                                isTracked
                                  ? 'border border-[#C8F135]/60 bg-[#C8F135]/15 text-[#C8F135]'
                                  : 'cta-close-shadow bg-[#C8F135] text-[#080C18] hover:opacity-90'
                              }`}
                            >
                              <MorphIcon stateKey={isTracked ? 'on' : 'off'} intensity={peekMotionIntensity('follow')}>
                                {isTracked ? (
                                  <BookmarkCheck className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                                ) : (
                                  <Bookmark className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                                )}
                              </MorphIcon>
                              <span>{followButtonLabel(signal, isTracked)}</span>
                            </button>
                          ) : (
                            <span className="mono-nums inline-flex items-center gap-1 text-caption font-semibold text-[#8B9BB8]">
                              Ver detalle →
                            </span>
                          )}
                        </td>
                      </motion.tr>

                      {/* Mobile & Tablet (< lg) inline accordion details (Fast closing: 220ms open, 110ms close) */}
                      <AnimatePresence initial={false}>
                        {isExpanded && (
                          <tr key={`exp-${rowKey}`} className="stage-focus bg-[#0B1224] lg:hidden">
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
                                    : { duration: PANEL_OPEN_S, ease: EASE_STANDARD },
                                }}
                                exit={
                                  prefersReducedMotion
                                    ? { opacity: 0, transition: { duration: 0 } }
                                    : {
                                        opacity: 0,
                                        height: 0,
                                        transition: { duration: PANEL_CLOSE_S, ease: EASE_STANDARD },
                                      }
                                }
                                className="overflow-hidden"
                              >
                                <div className="mi-reveal max-w-[calc(100vw-26px)] space-y-3 border-b border-white/[0.08] px-2.5 py-3 sm:max-w-none sm:px-5 sm:py-4">
                                  <div className="navy-inset cc-1 cc-detail-row">
                                    <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                                      <div className="min-w-0 flex-1 space-y-2">
                                        <div className="flex flex-wrap items-center gap-1.5">
                                          <span
                                            className={`inline-flex items-center rounded-full px-2 py-0.5 text-caption font-bold tracking-wide uppercase ${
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
                                            <span className="inline-flex items-center rounded-full border border-sky-400/45 bg-sky-500/14 px-1.5 py-0.5 text-caption font-bold text-sky-300">
                                              1H
                                            </span>
                                          )}
                                          <span className="mono-nums min-w-0 break-words text-small font-semibold text-[#F8FAFC] sm:text-body">
                                            {signal.recommended_side}
                                          </span>
                                          <span className="mono-nums text-small text-[#8B9BB8]">
                                            · {displayBookName(signal.bookmaker)} ({formatOdds(signal.side_odds)})
                                          </span>
                                        </div>

                                        <div className="flex flex-wrap items-center gap-2 text-small">
                                          {stakeStr ? (
                                            <span className="mono-nums inline-flex items-center rounded-full border border-[#C8F135]/40 bg-[#C8F135]/12 px-2.5 py-0.5 text-small font-bold text-[#C8F135]">
                                              Stake {stakeStr}
                                              {oneUnitMxn > 0
                                                ? ` (${formatMxn(roundMoney(oneUnitMxn * signal.stake_units))})`
                                                : ''}
                                            </span>
                                          ) : isSkip ? (
                                            <span className="inline-flex items-center rounded-full border border-white/[0.12] bg-white/[0.04] px-2.5 py-0.5 text-small font-medium text-[#CBD5E1]">
                                              {skipReason}
                                            </span>
                                          ) : null}

                                          <PillarDots
                                            pillars={signal.confluence_pillars}
                                            score={signal.confluence_score}
                                            compact
                                          />

                                          <span
                                            className={`mono-nums inline-flex items-center gap-1 text-small ${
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

                                      <div className="flex w-full shrink-0 items-center gap-2 sm:w-auto sm:flex-wrap">
                                        {!isSkip && (
                                          <button
                                            type="button"
                                            onClick={() => handleFollowClick(signal)}
                                            aria-pressed={isTracked}
                                            className={`btn-overshoot mi-thumb-cta inline-flex min-h-[44px] flex-1 items-center justify-center gap-1.5 rounded-full px-3.5 text-small font-bold sm:flex-none transition-colors ${
                                              poppingFollowId === id ? 'btn-overshoot-pop' : ''
                                            } ${
                                              isTracked
                                                ? 'border border-[#C8F135]/60 bg-[#C8F135]/15 text-[#C8F135]'
                                                : 'bg-[#C8F135] text-[#080C18] hover:opacity-90'
                                            }`}
                                          >
                                            <MorphIcon stateKey={isTracked ? 'on' : 'off'} intensity={peekMotionIntensity('follow')}>
                                              {isTracked ? (
                                                <BookmarkCheck className="h-4 w-4" aria-hidden="true" />
                                              ) : (
                                                <Bookmark className="h-4 w-4" aria-hidden="true" />
                                              )}
                                            </MorphIcon>
                                            <span>{followButtonLabel(signal, isTracked)}</span>
                                          </button>
                                        )}
                                        <ShareSignalButton
                                          signal={signal}
                                          compact
                                          trackedIds={trackedIds}
                                          trackedPicksById={trackedPicksById}
                                          bankroll={bankroll}
                                          currentBankrollMxn={currentBankrollMxn}
                                          oneUnitMxn={oneUnitMxn}
                                          nowMs={nowMs}
                                        />
                                      </div>
                                    </div>
                                  </div>

                                  <SignalDetailsPanel
                                    signal={signal}
                                    apiBaseUrl={apiBaseUrl}
                                    staticMode={staticMode}
                                    nowMs={nowMs}
                                    lastUpdatedAt={lastUpdatedAt}
                                    trackedIds={trackedIds}
                                    onToggleTrack={onToggleTrack}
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

          <p className="stage-dimmable mono-nums text-caption text-[#8B9BB8]">
            <span className="lg:hidden">
              Toca cualquier partido para ver el monto sugerido, las señales, compartir y Calc. MX.
            </span>
            <span className="hidden lg:inline">
              Haz clic en cualquier fila para abrir el Detalle de la tabla con Puente de Probabilidad, bajas y Calc. MX.
            </span>
          </p>
      </div>

      {/* On-Demand Desktop Slide-Over Drawer ("DETALLE DE LA TABLA", opens ONLY on row click in lg+) */}
      {typeof document !== 'undefined' &&
        createPortal(
          <AnimatePresence>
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

              return (
                <div key="desktop-inspector" className="stage-modal-open fixed inset-0 z-50 hidden lg:block">
                  {/* Dark Scrim (ui-principles #10: 68% opacity for dark UI, fast-closing) */}
                  <motion.div
                    aria-hidden="true"
                    onClick={closeDetails}
                    initial={prefersReducedMotion ? false : { opacity: 0 }}
                    animate={{
                      opacity: 1,
                      transition: prefersReducedMotion
                        ? { duration: 0 }
                        : { duration: SCRIM_OPEN_S, ease: EASE_STANDARD },
                    }}
                    exit={{
                      opacity: 0,
                      transition: prefersReducedMotion
                        ? { duration: 0 }
                        : { duration: SCRIM_CLOSE_S, ease: EASE_STANDARD },
                    }}
                    className="fixed inset-0 bg-[#020617]/70 backdrop-blur-[2px]"
                  />

                  {/* Slide-Over Panel */}
                  <motion.aside
                    role="dialog"
                    aria-modal="true"
                    aria-label="Detalle de la tabla y Calc. MX"
                    initial={
                      prefersReducedMotion
                        ? false
                        : { x: 48, clipPath: 'inset(0% 0% 0% 100%)' }
                    }
                    animate={{
                      x: 0,
                      clipPath: 'inset(0% 0% 0% 0%)',
                      transition: prefersReducedMotion
                        ? { duration: 0 }
                        : { duration: DRAWER_OPEN_S, ease: EASE_STANDARD },
                      transitionEnd: { clipPath: 'none' },
                    }}
                    exit={
                      prefersReducedMotion
                        ? { opacity: 0, transition: { duration: 0 } }
                        : {
                            x: '100%',
                            transition: { duration: DRAWER_CLOSE_S, ease: EASE_STANDARD },
                          }
                    }
                    className="elevated-card depth-raised sheet-dvh fixed inset-y-0 right-0 flex w-full max-w-[500px] flex-col border-l border-white/[0.12] p-5 shadow-2xl"
                  >
                    {/* Drawer Header */}
                    <div className="space-y-2.5 border-b border-white/[0.08] pb-3.5">
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="mono-nums flex flex-wrap items-center gap-1.5 text-caption font-bold">
                            <span className="text-[#C8F135]">
                              DETALLE DE LA TABLA · {inspAwayAbbr} @ {inspHomeAbbr}
                            </span>
                          </div>
                          <h3 className="font-display-condensed mt-1 text-display font-extrabold text-[#F8FAFC]">
                            <span
                              className={
                                inspPick
                                  ? 'text-[#C8F135]'
                                  : inspSkip
                                    ? 'text-[#CBD5E1]'
                                    : 'text-teal-300'
                              }
                            >
                              {inspHeadline.accent}
                            </span>{' '}
                            <span>{inspHeadline.suffix}</span>
                          </h3>
                        </div>

                        <div className="flex shrink-0 items-center gap-1.5">
                          <span
                            className={`mono-nums rounded-full px-2 py-0.5 text-caption font-bold uppercase ${
                              inspPick
                                ? 'bg-[#C8F135] text-[#080C18]'
                                : inspSkip
                                  ? 'border border-white/[0.14] bg-white/[0.05] text-[#8B9BB8]'
                                  : 'border border-teal-400/45 bg-teal-500/15 text-teal-300'
                            }`}
                          >
                            {inspPick ? '● PICK' : inspSkip ? 'SKIP' : '◐ VALOR'}
                          </span>
                          <button
                            type="button"
                            onClick={closeDetails}
                            aria-label="Cerrar detalle de la tabla"
                            className="inline-flex h-9 w-9 items-center justify-center rounded-full border border-white/[0.14] bg-white/[0.04] text-[#CBD5E1] transition-colors hover:border-white/30 hover:text-[#F8FAFC]"
                          >
                            <X className="h-4 w-4" aria-hidden="true" />
                          </button>
                        </div>
                      </div>

                      {/* Quick Status + Share (Calc. MX vive como tab del panel: una sola ruta) */}
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <PillarDots
                            pillars={inspectedSignal.confluence_pillars}
                            score={inspectedSignal.confluence_score}
                            compact
                          />
                          {inspSkip && (
                            <span className="mono-nums rounded-full border border-white/[0.12] bg-white/[0.04] px-2 py-0.5 text-caption font-medium text-[#CBD5E1]">
                              {getSkipReason(inspectedSignal)}
                            </span>
                          )}
                        </div>

                        <div className="flex items-center gap-1.5">
                          <ShareSignalButton
                            signal={inspectedSignal}
                            compact
                            trackedIds={trackedIds}
                            trackedPicksById={trackedPicksById}
                            bankroll={bankroll}
                            currentBankrollMxn={currentBankrollMxn}
                            oneUnitMxn={oneUnitMxn}
                            nowMs={nowMs}
                          />
                        </div>
                      </div>

                      {!inspSkip && (
                        <button
                          type="button"
                          onClick={() => handleFollowClick(inspectedSignal)}
                          aria-pressed={inspTracked}
                          className={`btn-overshoot mono-nums inline-flex min-h-[48px] w-full items-center justify-center gap-1.5 rounded-xl px-3.5 py-2 text-small font-bold transition-colors ${
                            poppingFollowId === inspId ? 'btn-overshoot-pop' : ''
                          } ${
                            inspTracked
                              ? 'border border-[#C8F135]/60 bg-[#C8F135]/15 text-[#C8F135]'
                              : 'cta-close-shadow bg-[#C8F135] text-[#080C18] hover:opacity-90'
                          }`}
                        >
                          <MorphIcon stateKey={inspTracked ? 'on' : 'off'} intensity={peekMotionIntensity('follow')}>
                            {inspTracked ? (
                              <BookmarkCheck className="h-4 w-4 shrink-0" aria-hidden="true" />
                            ) : (
                              <Bookmark className="h-4 w-4 shrink-0" aria-hidden="true" />
                            )}
                          </MorphIcon>
                          <span>
                            {`${followButtonLabel(inspectedSignal, inspTracked)} · ${inspStakeTxt}`}
                          </span>
                        </button>
                      )}
                    </div>

                    {/* Scrollable Embedded SignalDetailsPanel */}
                    <RubberScroll axis="y" className="mt-3 min-h-0 flex-1 overflow-y-auto pr-1">
                      <SignalDetailsPanel
                        key={inspectedKey ?? 'empty'}
                        signal={inspectedSignal}
                        apiBaseUrl={apiBaseUrl}
                        staticMode={staticMode}
                        nowMs={nowMs}
                        lastUpdatedAt={lastUpdatedAt}
                        stackedLayout
                        initialTab={inspectorTab}
                        tabRequestNonce={inspectorTabNonce}
                        trackedIds={trackedIds}
                        onToggleTrack={onToggleTrack}
                      />
                    </RubberScroll>
                  </motion.aside>
                </div>
              );
            })()}
          </AnimatePresence>,
          document.body
        )}
    </div>
  );
}
