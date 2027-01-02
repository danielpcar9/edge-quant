import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { ArrowDownUp, Bookmark, BookmarkCheck, Clock } from 'lucide-react';
import type { ActiveSignal, EdgeUnit } from '../types';
import {
  formatCompactEdgeValue,
  formatCondensedPickHeadline,
  formatMarketLine,
  formatOdds,
  getEdgeUnit,
  getSignalAxisValues,
  isActionableSignal,
  isMarketOnlyPick,
  displayBookName,
} from '../utils/signalSummary';
import { EASE_STANDARD, rowStaggerDelay } from '../utils/motion';
import { buildReason, teamName } from '../utils/pickReason';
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
import { DetailSheet } from './DetailSheet';
import { EdgeAxis } from './EdgeAxis';
import { MatchupLogos, TeamLogo } from './TeamLogo';
import { ToggleGroup, ToggleGroupItem } from './ui/toggle-group';

interface ProjectionsTableProps {
  /** Título del tablero: fila propia bajo 1024 px y, desde ahí, en la misma fila que los controles. */
  heading?: React.ReactNode;
  signals: ActiveSignal[];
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

function formatStakeUnits(units: number): string {
  return units % 1 === 0 ? `${units.toFixed(1)}u` : `${units}u`;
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

/** Motivos que cambian la lectura de la fila; «0/3 señales» no aporta nada y no se escribe. */
function informativeSkipReason(signal: ActiveSignal): string | null {
  const reason = getSkipReason(signal);
  return /^\d\/3/.test(reason) || reason === 'Sin ventaja' ? null : reason;
}

function formatModelAndMarket(signal: ActiveSignal): { model: string; market: string } {
  const isTotals = signal.market === 'totals' || signal.market === 'totals_1h';
  const axis = getSignalAxisValues(signal);
  if (getEdgeUnit(signal) === 'prob_pct') {
    return { model: `${axis.modelVal.toFixed(1)}%`, market: `${axis.currentVal.toFixed(1)}%` };
  }
  const fmt = (val: number) =>
    signal.sport === 'NHL' && isTotals ? val.toFixed(2).replace(/0$/, '') : formatMarketLine(val, isTotals, false);
  return { model: fmt(signal.side_fair_line), market: fmt(signal.side_market_line) };
}

function sideLabel(signal: ActiveSignal): string {
  if (signal.market === 'totals' || signal.market === 'totals_1h') {
    return `${signal.side_key === 'over' ? 'Over' : 'Under'} ${signal.side_market_line.toFixed(1)}`;
  }
  const team = teamName(signal.recommended_team);
  return signal.market === 'moneyline'
    ? `${team} ML`
    : `${team} ${formatMarketLine(signal.side_market_line, false, false)}`;
}

const formatEv = (ev: number) => `${ev >= 0 ? '+' : '−'}${Math.abs(ev).toFixed(1)}%`;

const UNIT_TEXT: Record<EdgeUnit, string> = {
  pts: 'en puntos',
  goals: 'en goles',
  prob_pct: 'en probabilidad',
};
const LEAGUES = ['NBA', 'NFL', 'NHL'] as const;

export function ProjectionsTable({
  heading,
  signals,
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
  const [sortAnnouncement, setSortAnnouncement] = useState('');
  const [openRowKey, setOpenRowKey] = useState<string | null>(null);
  const [inspectorTab, setInspectorTab] = useState<DetailTabId>('lectura');
  const [inspectorTabNonce, setInspectorTabNonce] = useState<number>(0);
  const [poppingFollowId, setPoppingFollowId] = useState<string | null>(null);
  const followPopTimerRef = useRef<number | null>(null);

  const closeDetails = useCallback(() => {
    setOpenRowKey(null);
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

  const sortedSignals = useMemo(() => {
    const dir = sortDir === 'asc' ? 1 : -1;
    return [...signals].sort((a, b) => {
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
  }, [signals, sortKey, sortDir, collator]);

  const activeSignal = useMemo(() => {
    if (!openRowKey || sortedSignals.length === 0) return null;
    return sortedSignals.find((s) => `${s.market}:${s.game_id}` === openRowKey) ?? null;
  }, [sortedSignals, openRowKey]);

  const announceSort = (label: string, dir: SortDir) =>
    setSortAnnouncement(
      `Ordenado por ${label}, ${dir === 'desc' ? 'descendente' : 'ascendente'}, ${signals.length} partidos`
    );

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
    announceSort(label, nextDir);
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

  if (signals.length === 0) {
    return (
      <div className="space-y-3">
      {heading}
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
      </div>
    );
  }

  const handleRowSelect = (rowKey: string) => {
    setInspectorTab('lectura');
    setInspectorTabNonce((n) => n + 1);
    setOpenRowKey((prev) => (prev === rowKey ? null : rowKey));
  };

  const actionable = sortedSignals.filter(isActionableSignal);
  const rest = sortedSignals.filter((s) => !isActionableSignal(s));
  // Una sola escala por liga y unidad: la barra de una tarjeta y la de una fila se pueden comparar.
  const edgeRange = (sport: string, unit: EdgeUnit) => {
    const edges = signals.filter((s) => s.sport === sport && getEdgeUnit(s) === unit).map((s) => s.stat_edge);
    return { pos: Math.max(0.1, ...edges), neg: Math.max(0, ...edges.map((e) => -e)) };
  };

  const startLabel = (signal: ActiveSignal) => {
    const sched = formatGameSchedule(signal.commence_time, nowMs);
    const day = sched.isLive || sched.relativeDay === 'today' ? null : sched.dayTag;
    const time = sched.isLive ? 'En curso' : sched.timeLabel;
    return { isLive: sched.isLive, day, time, text: day ? `${day} ${time}` : time };
  };

  const sortHeader = (key: SortKey, label: string, numeric: boolean, className = '') => (
    <th
      scope="col"
      aria-sort={sortKey === key ? (sortDir === 'asc' ? 'ascending' : 'descending') : undefined}
      className={`${numeric ? 'text-right' : ''} ${className}`}
    >
      <button
        type="button"
        aria-description="Ordenable"
        onClick={() => handleSort(key, label)}
        className={`inline-flex min-h-[44px] items-center gap-1 hover:text-[var(--text-primary)] ${numeric ? 'justify-end' : ''}`}
      >
        <span>{label}</span>
        <ArrowDownUp className="sort-indicator h-3 w-3 shrink-0" aria-hidden="true" />
      </button>
    </th>
  );

  return (
    <div className="flat-screen">
      <div className="stage-dimmable flex flex-wrap items-center justify-between gap-3">
        {heading}
        <ToggleGroup
          variant="plain"
          aria-label="Orden de los partidos"
          value={sortKey === 'edge' || sortKey === 'time' ? sortKey : ''}
          onValueChange={(v) => {
            const byTime = v === 'time';
            setSortKey(byTime ? 'time' : 'edge');
            setSortDir(byTime ? 'asc' : 'desc');
            announceSort(byTime ? 'Hora de inicio' : 'Ventaja', byTime ? 'asc' : 'desc');
          }}
        >
          <ToggleGroupItem value="edge">Por ventaja</ToggleGroupItem>
          <ToggleGroupItem value="time">Por hora</ToggleGroupItem>
        </ToggleGroup>
      </div>

      {/* Región viva para el cambio de orden (nunca aria-live en la tabla). */}
      <p role="status" className="visually-hidden">
        {sortAnnouncement}
      </p>

      <section aria-labelledby={headingId} className="space-y-3">
        <div className="stage-dimmable flex flex-wrap items-baseline gap-x-3 gap-y-1">
          <h3 id={headingId} className="flat-title">
            Accionables
          </h3>
          <p className="text-small text-[var(--text-muted)]">
            {actionable.length > 0
              ? `${actionable.length} de ${signals.length} ${signals.length === 1 ? 'partido' : 'partidos'}`
              : `Ninguno de los ${signals.length} partidos de este filtro tiene jugada.`}
          </p>
        </div>

        {actionable.length > 0 && (
          <ul className="stage-dimmable grid gap-4 lg:grid-cols-2">
            {actionable.map((signal, idx) => {
              const rowKey = `${signal.market}:${signal.game_id}`;
              const id = pickStorageId(signal);
              const isTracked = trackedIds.has(id);
              const isOpen = activeSignal !== null && openRowKey === rowKey;
              const isTotals = signal.market === 'totals' || signal.market === 'totals_1h';
              const unit = getEdgeUnit(signal);
              const range = edgeRange(signal.sport, unit);
              const headline = formatCondensedPickHeadline(signal);
              const values = formatModelAndMarket(signal);
              const inFavor = signal.stat_edge >= 0;
              const span = (Math.abs(signal.stat_edge) / Math.max(range.pos, range.neg)) * 100;
              const start = startLabel(signal);
              const is1H = signal.market === 'spreads_1h' || signal.market === 'totals_1h';
              const kind = signal.verdict !== 'PICK' ? 'Solo modelo' : isMarketOnlyPick(signal) ? 'Solo mercado' : 'Pick';
              const marks = [
                <span key="market" data-mark="market">
                  Mercado <strong className="num">{values.market}</strong>
                </span>,
                <span key="model" data-mark="model">
                  Modelo <strong className="num">{values.model}</strong>
                </span>,
              ];
              return (
                <motion.li
                  key={rowKey}
                  layout={prefersReducedMotion ? false : 'position'}
                  initial={prefersReducedMotion ? false : { opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={
                    prefersReducedMotion
                      ? { duration: 0 }
                      : { duration: 0.2, delay: rowStaggerDelay(idx), ease: EASE_STANDARD }
                  }
                  className={`gap-card ${newlySyncedPickIds?.has(id) ? 'pick-row-pop-in' : ''}`}
                >
                  <div className="flex items-center justify-between gap-3">
                    <div className="flex min-w-0 items-center gap-2.5">
                      {isTotals ? (
                        <MatchupLogos sport={signal.sport} awayTeam={signal.away_team} homeTeam={signal.home_team} size={28} />
                      ) : (
                        <TeamLogo sport={signal.sport} team={signal.recommended_team} size={32} />
                      )}
                      <h4 className="font-display-condensed min-w-0 text-title leading-none font-extrabold sm:text-display lg:text-title xl:text-display text-[var(--text-primary)]">
                        {headline.accent}
                        {is1H && ' 1H'}
                      </h4>
                    </div>
                    <p
                      className={`font-display-condensed shrink-0 text-title leading-none font-extrabold sm:text-display lg:text-title xl:text-display whitespace-nowrap ${
                        inFavor ? 'text-[var(--accent-ink)]' : 'text-rose-300'
                      }`}
                    >
                      <span className="visually-hidden">Ventaja </span>
                      {formatCompactEdgeValue(signal.stat_edge, unit)}
                    </p>
                  </div>

                  <div className="gapline" data-against={!inFavor || undefined}>
                    <div className="gapline-key">{inFavor ? marks : [...marks].reverse()}</div>
                    <div className="gapline-track" aria-hidden="true">
                      <i style={{ width: `${span}%` }} />
                      <u data-mark={inFavor ? 'market' : 'model'} style={{ left: 0 }} />
                      <u data-mark={inFavor ? 'model' : 'market'} style={{ left: `${span}%` }} />
                    </div>
                  </div>

                  <p className="text-small text-[var(--text-secondary)]">
                    <strong className="text-[var(--text-primary)]">{kind}.</strong> {buildReason(signal)}
                  </p>

                  <div className="mt-auto flex flex-wrap items-center justify-between gap-x-4 gap-y-3">
                    <p className="text-small text-[var(--text-muted)]">
                      {teamName(signal.away_team)} @ {teamName(signal.home_team)},{' '}
                      <span className={start.isLive ? 'text-amber-300' : undefined}>{start.text}</span>
                      <br />
                      {displayBookName(signal.bookmaker) === 'promedio' ? 'Momio promedio' : displayBookName(signal.bookmaker)}{' '}
                      {formatOdds(signal.side_odds)}, valor {formatEv(signal.ev_pct)}
                    </p>
                    <div className="flex gap-2 max-sm:w-full">
                      <button
                        type="button"
                        aria-haspopup="dialog"
                        aria-expanded={isOpen}
                        aria-label={`Detalle de ${signal.recommended_side}`}
                        onClick={() => handleRowSelect(rowKey)}
                        className="flat-btn"
                      >
                        Detalle
                      </button>
                      <button
                        type="button"
                        onClick={() => handleFollowClick(signal)}
                        aria-pressed={isTracked}
                        aria-label={`${isTracked ? 'Dejar de seguir' : 'Seguir'} ${signal.recommended_side}`}
                        className={`flat-btn max-sm:flex-1 ${isTracked || !inFavor ? '' : 'flat-btn--primary'} ${
                          poppingFollowId === id ? 'btn-overshoot-pop' : ''
                        }`}
                      >
                        <MorphIcon stateKey={isTracked ? 'on' : 'off'} intensity={peekMotionIntensity('follow')}>
                          {isTracked ? (
                            <BookmarkCheck className="h-4 w-4 shrink-0" aria-hidden="true" />
                          ) : (
                            <Bookmark className="h-4 w-4 shrink-0" aria-hidden="true" />
                          )}
                        </MorphIcon>
                        <span>{followButtonLabel(signal, isTracked)}</span>
                      </button>
                    </div>
                  </div>
                </motion.li>
              );
            })}
          </ul>
        )}
      </section>

      {LEAGUES.map((sport) => {
        const rows = rest.filter((s) => s.sport === sport);
        if (rows.length === 0) return null;
        const unit = getEdgeUnit(rows[0]);
        const range = edgeRange(sport, unit);
        // El cero solo se corre a la derecha si alguna fila de esta tabla está en contra.
        const rowsNeg = Math.max(0, ...rows.map((s) => -s.stat_edge));
        const zero = (rowsNeg / (rowsNeg + range.pos)) * 100;
        const captionId = `${headingId}-${sport}`;
        return (
          <section key={sport} aria-labelledby={captionId} className="stage-dimmable">
            <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
              <h3 id={captionId} className="flat-title">
                {sport}
              </h3>
              <p className="text-small text-[var(--text-muted)]">
                {rows.length} {rows.length === 1 ? 'partido' : 'partidos'} sin jugada, {UNIT_TEXT[unit]}
              </p>
            </div>
            <table aria-labelledby={captionId} className="flat-table flat-table--games">
              <thead>
                <tr>
                  {sortHeader('matchup', 'Partido', false)}
                  {sortHeader('time', 'Hora', true)}
                  <th scope="col">Lado</th>
                  {sortHeader('model', 'Modelo', true)}
                  {sortHeader('market', 'Mercado', true)}
                  {sortHeader('edge', 'Ventaja', false)}
                  <th scope="col">
                    <span className="visually-hidden">Ventaja en cifras</span>
                  </th>
                  {sortHeader('ev', 'Valor est.', true, 'games-ev')}
                </tr>
              </thead>
              <tbody>
                {rows.map((signal) => {
                  const rowKey = `${signal.market}:${signal.game_id}`;
                  const id = pickStorageId(signal);
                  const isOpen = activeSignal !== null && openRowKey === rowKey;
                  const values = formatModelAndMarket(signal);
                  const start = startLabel(signal);
                  const reason = informativeSkipReason(signal);
                  return (
                    <motion.tr
                      key={rowKey}
                      layout={prefersReducedMotion ? false : 'position'}
                      transition={{ layout: { duration: 0.22, ease: EASE_STANDARD } }}
                      onClick={() => handleRowSelect(rowKey)}
                      data-open={isOpen || undefined}
                      className={newlySyncedPickIds?.has(id) ? 'pick-row-pop-in' : undefined}
                    >
                      <th scope="row" data-cell="main">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            handleRowSelect(rowKey);
                          }}
                          aria-haspopup="dialog"
                          aria-expanded={isOpen}
                          className="flex min-h-[44px] w-full min-w-0 items-center gap-2.5 text-left text-small font-semibold"
                        >
                          <MatchupLogos sport={signal.sport} awayTeam={signal.away_team} homeTeam={signal.home_team} size={24} />
                          <span className="min-w-0">
                            {teamName(signal.away_team)} @ {teamName(signal.home_team)}
                          </span>
                        </button>
                      </th>
                      <td data-cell="time" className={`num text-right ${start.isLive ? 'text-amber-300' : 'text-[var(--text-muted)]'}`}>
                        {/* El día va en su propia línea: «Mañana 18:00» no cabe en la columna. */}
                        {start.day && <span className="block font-display text-caption">{start.day}</span>}
                        {start.time}
                      </td>
                      <td data-cell="side">
                        {sideLabel(signal)}
                        {trackedIds.has(id) && <span className="font-semibold text-[var(--accent-ink)]"> Siguiendo</span>}
                        {reason && <span className="block text-caption text-[var(--text-muted)]">{reason}</span>}
                      </td>
                      <td data-cell="model" className="num text-right">
                        <span className="games-key">Modelo </span>
                        {values.model}
                      </td>
                      <td data-cell="market" className="num text-right">
                        <span className="games-key">Mercado </span>
                        {values.market}
                      </td>
                      <td data-cell="axis">
                        <EdgeAxis
                          value={signal.stat_edge}
                          scale={signal.stat_edge >= 0 ? range.pos : rowsNeg}
                          zero={zero}
                          tone="neutral"
                        />
                      </td>
                      <td data-cell="value" className="num text-right font-bold">
                        {formatCompactEdgeValue(signal.stat_edge, unit).replace(/ pts$/, '')}
                      </td>
                      <td data-cell="ev" className="games-ev num text-right text-[var(--text-secondary)]">
                        {formatEv(signal.ev_pct)}
                      </td>
                    </motion.tr>
                  );
                })}
              </tbody>
            </table>
          </section>
        );
      })}

      {rest.length > 0 && (
        <p className="stage-dimmable text-small text-[var(--text-muted)]">
          Toca un partido para ver sus señales, las bajas y el monto sugerido.
        </p>
      )}

      {/* Detalle: la misma hoja que el Top 5 (inferior en móvil, lateral en >= 1024 px). */}
      <DetailSheet
        open={activeSignal !== null}
        onClose={closeDetails}
        title={activeSignal ? `Detalles · ${activeSignal.recommended_side}` : ''}
        subtitle={activeSignal ? `${activeSignal.away_team} @ ${activeSignal.home_team}` : undefined}
      >
        {activeSignal && (() => {
          const s = activeSignal;
          const sId = pickStorageId(s);
          const sTracked = trackedIds.has(sId);
          const sSkip = s.verdict === 'SKIP';
          const sPick = s.verdict === 'PICK';
          const sMarketOnly = isMarketOnlyPick(s);
          const sFirstHalf = s.market === 'spreads_1h' || s.market === 'totals_1h';
          const sSched = formatGameSchedule(s.commence_time, nowMs);
          const sUnits = s.stake_units > 0 ? s.stake_units : 0.5;
          const sMxn = oneUnitMxn > 0 ? roundMoney(oneUnitMxn * sUnits) : 0;
          const sStakeTxt =
            sMxn > 0 ? `${formatStakeUnits(sUnits)} (${formatMxn(sMxn)})` : formatStakeUnits(sUnits);
          return (
            <div className="space-y-3">
              <div className="navy-inset cc-1 space-y-2.5 p-3">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span
                    className={`inline-flex items-center rounded-full px-2 py-0.5 text-caption font-bold tracking-wide uppercase ${
                      sPick
                        ? 'bg-[#C8F135] text-[#080C18]'
                        : sSkip
                          ? 'border border-white/[0.14] bg-white/[0.05] text-[#8B9BB8]'
                          : 'border border-teal-400/40 bg-teal-500/15 text-teal-300'
                    }`}
                  >
                    {sPick ? (sMarketOnly ? 'Solo mercado' : 'Pick') : sSkip ? 'Sin valor' : 'Solo modelo'}
                  </span>
                  {sFirstHalf && (
                    <span className="inline-flex items-center rounded-full border border-sky-400/45 bg-sky-500/14 px-1.5 py-0.5 text-caption font-bold text-sky-300">
                      1H
                    </span>
                  )}
                  <span className="mono-nums text-small text-[#CBD5E1]">
                    {displayBookName(s.bookmaker)} ({formatOdds(s.side_odds)})
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-2 text-small">
                  {sSkip && (
                    <span className="inline-flex items-center rounded-full border border-white/[0.12] bg-white/[0.04] px-2.5 py-0.5 text-small font-medium text-[#CBD5E1]">
                      {getSkipReason(s)}
                    </span>
                  )}
                  <PillarDots pillars={s.confluence_pillars} score={s.confluence_score} compact />
                  <span
                    className={`mono-nums inline-flex items-center gap-1 text-small ${
                      sSched.isLive ? 'font-semibold text-amber-300' : 'text-[#CBD5E1]'
                    }`}
                  >
                    <Clock className="h-3.5 w-3.5 shrink-0 opacity-80" aria-hidden="true" />
                    <time dateTime={s.commence_time}>{sSched.fullLabel}</time>
                  </span>
                </div>

                <div className="flex items-center gap-2">
                  {!sSkip && (
                    <button
                      type="button"
                      onClick={() => handleFollowClick(s)}
                      aria-pressed={sTracked}
                      className={`btn-overshoot mono-nums inline-flex min-h-[44px] flex-1 items-center justify-center gap-1.5 rounded-full px-3.5 text-small font-bold transition-colors ${
                        poppingFollowId === sId ? 'btn-overshoot-pop' : ''
                      } ${
                        sTracked
                          ? 'border border-[#C8F135]/60 bg-[#C8F135]/15 text-[#C8F135]'
                          : 'cta-close-shadow bg-[#C8F135] text-[#080C18] hover:opacity-90'
                      }`}
                    >
                      <MorphIcon stateKey={sTracked ? 'on' : 'off'} intensity={peekMotionIntensity('follow')}>
                        {sTracked ? (
                          <BookmarkCheck className="h-4 w-4 shrink-0" aria-hidden="true" />
                        ) : (
                          <Bookmark className="h-4 w-4 shrink-0" aria-hidden="true" />
                        )}
                      </MorphIcon>
                      <span>{`${followButtonLabel(s, sTracked)} · ${sStakeTxt}`}</span>
                    </button>
                  )}
                  <ShareSignalButton
                    signal={s}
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

              <SignalDetailsPanel
                key={openRowKey ?? 'empty'}
                signal={s}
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
            </div>
          );
        })()}
      </DetailSheet>
    </div>
  );
}
