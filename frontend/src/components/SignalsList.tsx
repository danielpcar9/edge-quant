import { Fragment, useEffect, useId, useRef, useState } from 'react';
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import {
  ArrowDown,
  Bookmark,
  BookmarkCheck,
  ChevronDown,
  HelpCircle,
} from 'lucide-react';
import type { ActiveSignal } from '../types';
import { formatEdgeValue, getEdgeUnit } from '../utils/signalSummary';
import { formatGameSchedule } from '../utils/timeFormat';
import { pickStorageId } from '../utils/trackedPicks';
import { PillarDots } from './PillarDots';
import { ShareSignalButton } from './ShareSignalButton';
import { SignalDetailsPanel } from './SignalDetailsPanel';
import { MatchupLogos, TeamLogo } from './TeamLogo';

export type SortField = 'edge' | 'time' | 'ev';
export type SortDirection = 'asc' | 'desc';

const GROUP_ORDER_TOOLTIP =
  'El orden es primero por señales confirmadas y luego por edge. Más edge no siempre es más confianza.';

interface SignalsListProps {
  signals: ActiveSignal[];
  excludeId?: string | null;
  newlySyncedPickIds?: Set<string>;
  apiBaseUrl: string;
  staticMode?: boolean;
  nowMs: number;
  lastUpdatedAt?: string | null;
  trackedIds: Set<string>;
  onToggleTrack: (signal: ActiveSignal) => void;
}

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
  if (sharpOpposes && rlmOpposes) return 'Sharp + RLM en contra';
  if (sharpOpposes) return 'Sharp en contra';
  if (rlmOpposes) return 'Línea en contra (RLM)';
  if (signal.confluence_score === 1) return '1/3 señales';
  if (signal.stat_edge <= 0) return 'Sin ventaja';
  return '0/3 señales';
}

function sortSignals(
  list: ActiveSignal[],
  field: SortField,
  direction: SortDirection
): ActiveSignal[] {
  const factor = direction === 'asc' ? 1 : -1;
  return [...list].sort((a, b) => {
    let cmp = 0;
    if (field === 'edge') {
      cmp = a.stat_edge - b.stat_edge;
    } else if (field === 'ev') {
      cmp = a.ev_pct - b.ev_pct;
    } else {
      cmp = new Date(a.commence_time).getTime() - new Date(b.commence_time).getTime();
    }
    if (cmp !== 0) return factor * cmp;
    return b.stat_edge - a.stat_edge;
  });
}

interface GroupHeaderProps {
  badgeText: string;
  badgeClass: string;
  description: string;
  count: number;
}

function GroupHeader({ badgeText, badgeClass, description, count }: GroupHeaderProps) {
  const [showTip, setShowTip] = useState(false);
  const tipId = useId();

  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
          <span className={`shrink-0 rounded-full px-2.5 py-0.5 text-xs font-bold ${badgeClass}`}>
            {badgeText}
          </span>
          <p className="text-xs font-medium text-[#D1D5DB] sm:text-sm">
            {description}
            <span className="mono-nums ml-1.5 text-xs text-[#9CA3AF]">({count})</span>
          </p>
        </div>

        <button
          type="button"
          onClick={() => setShowTip((v) => !v)}
          title={GROUP_ORDER_TOOLTIP}
          aria-expanded={showTip}
          aria-controls={tipId}
          aria-label={`Cómo se ordena el grupo ${badgeText}`}
          className="inline-flex min-h-[44px] min-w-[44px] shrink-0 items-center justify-center gap-1 rounded-full border border-white/[0.12] bg-white/[0.04] px-2.5 text-xs text-[#D1D5DB] transition-colors hover:border-[#C8F135]/50 hover:text-[#C8F135]"
        >
          <HelpCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span className="hidden sm:inline">Orden</span>
        </button>
      </div>

      {showTip && (
        <p
          id={tipId}
          className="rounded-xl border border-white/[0.10] bg-[#12141A] px-3 py-2 text-xs text-[#D1D5DB]"
        >
          {GROUP_ORDER_TOOLTIP}
        </p>
      )}
    </div>
  );
}

interface SignalsGroupViewProps {
  signals: ActiveSignal[];
  caption: string;
  isSkipGroup?: boolean;
  newlySyncedPickIds?: Set<string>;
  sortField: SortField;
  sortDirection: SortDirection;
  onSort: (field: SortField) => void;
  expandedIds: Set<string>;
  onToggleExpand: (id: string) => void;
  trackedIds: Set<string>;
  onToggleTrack: (signal: ActiveSignal) => void;
  apiBaseUrl: string;
  staticMode?: boolean;
  nowMs: number;
  lastUpdatedAt?: string | null;
}

function SignalsGroupView({
  signals,
  caption,
  isSkipGroup = false,
  newlySyncedPickIds,
  sortField,
  sortDirection,
  onSort,
  expandedIds,
  onToggleExpand,
  trackedIds,
  onToggleTrack,
  apiBaseUrl,
  staticMode,
  nowMs,
  lastUpdatedAt,
}: SignalsGroupViewProps) {
  const prefersReducedMotion = useReducedMotion();
  const [poppingFollowId, setPoppingFollowId] = useState<string | null>(null);
  const followPopTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (followPopTimerRef.current !== null) {
        window.clearTimeout(followPopTimerRef.current);
      }
    };
  }, []);

  const handleToggleFollow = (signal: ActiveSignal, rowId: string, isTracked: boolean) => {
    if (!isTracked && !prefersReducedMotion) {
      if (followPopTimerRef.current !== null) {
        window.clearTimeout(followPopTimerRef.current);
      }
      setPoppingFollowId(rowId);
      followPopTimerRef.current = window.setTimeout(() => {
        setPoppingFollowId(null);
        followPopTimerRef.current = null;
      }, 260);
    }
    onToggleTrack(signal);
  };

  const detailsTransition = prefersReducedMotion
    ? { duration: 0 }
    : { duration: 0.22, ease: [0.22, 1, 0.36, 1] as const };
  const iconSpring = prefersReducedMotion
    ? { duration: 0 }
    : { type: 'spring' as const, stiffness: 460, damping: 22 };

  const renderSortIcon = () => (
    <span className="sort-indicator" aria-hidden="true">
      <ArrowDown className="h-3.5 w-3.5" />
    </span>
  );

  return (
    <>
      {/* Desktop (>= 768px): Sortable semantic table — fits comfortably without clipping Compartir */}
      <div className="hidden overflow-x-auto rounded-2xl border border-white/[0.08] bg-[#12141A]/85 md:block">
        <table className="w-full border-collapse text-left">
          <caption className="visually-hidden">{caption}</caption>
          <thead>
            <tr className="border-b border-white/[0.08] text-xs font-semibold text-[#D1D5DB]">
              <th scope="col" className="px-3.5 py-3">
                Pick y partido
              </th>
              <th
                scope="col"
                aria-sort={sortField === 'edge' ? (sortDirection === 'asc' ? 'ascending' : 'descending') : undefined}
                className="p-0 text-right"
              >
                <button
                  type="button"
                  onClick={() => onSort('edge')}
                  className="inline-flex min-h-[44px] w-full items-center justify-end gap-1.5 px-2.5 py-2.5 text-xs font-semibold text-[#D1D5DB] hover:text-[#F3F4F6]"
                >
                  <span>Edge</span>
                  {renderSortIcon()}
                </button>
              </th>
              <th scope="col" className="px-2.5 py-3 text-right">
                Stake
              </th>
              <th
                scope="col"
                aria-sort={
                  !isSkipGroup && sortField === 'ev'
                    ? sortDirection === 'asc'
                      ? 'ascending'
                      : 'descending'
                    : undefined
                }
                className={isSkipGroup ? 'px-2.5 py-3 text-left' : 'p-0 text-right'}
              >
                {isSkipGroup ? (
                  'Motivo'
                ) : (
                  <button
                    type="button"
                    onClick={() => onSort('ev')}
                    className="inline-flex min-h-[44px] w-full items-center justify-end gap-1.5 px-2.5 py-2.5 text-xs font-semibold text-[#D1D5DB] hover:text-[#F3F4F6]"
                  >
                    <span>EV (est.)</span>
                    {renderSortIcon()}
                  </button>
                )}
              </th>
              <th
                scope="col"
                aria-sort={sortField === 'time' ? (sortDirection === 'asc' ? 'ascending' : 'descending') : undefined}
                className="p-0 text-left"
              >
                <button
                  type="button"
                  onClick={() => onSort('time')}
                  className="inline-flex min-h-[44px] w-full items-center gap-1.5 px-2.5 py-2.5 text-xs font-semibold text-[#D1D5DB] hover:text-[#F3F4F6]"
                >
                  <span>Hora</span>
                  {renderSortIcon()}
                </button>
              </th>
              <th scope="col" className="px-2.5 py-3 text-center">
                Señales
              </th>
              <th scope="col" className="px-3.5 py-3 text-right">
                Acciones
              </th>
            </tr>
          </thead>

          <tbody className="divide-y divide-white/[0.08]">
            {signals.map((signal) => {
              const rowId = pickStorageId(signal);
              const isExpanded = expandedIds.has(rowId);
              const isTracked = trackedIds.has(rowId);
              const isSkip = signal.verdict === 'SKIP';
              const isTotals = signal.market === 'totals' || signal.market === 'totals_1h';
              const isFirstHalf = signal.market === 'spreads_1h' || signal.market === 'totals_1h';
              const sched = formatGameSchedule(signal.commence_time, nowMs);
              const stakeStr = signal.stake_units > 0 ? formatStakeUnits(signal.stake_units) : null;
              const isNewPick = Boolean(newlySyncedPickIds?.has(rowId));

              return (
                <Fragment key={rowId}>
                  <tr
                    className={`transition-colors hover:bg-white/[0.03] ${
                      isNewPick ? 'pick-row-pop-in' : ''
                    }`}
                  >
                    {/* Pick + Matchup */}
                    <td className="px-3.5 py-3">
                      <div className="flex items-center gap-3">
                        {!isTotals ? (
                          <TeamLogo
                            sport={signal.sport}
                            team={signal.recommended_team}
                            size={34}
                          />
                        ) : (
                          <MatchupLogos
                            sport={signal.sport}
                            awayTeam={signal.away_team}
                            homeTeam={signal.home_team}
                            size={28}
                          />
                        )}
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span
                              className={`text-sm font-bold ${
                                isSkip ? 'text-[#D1D5DB]' : 'text-[#F3F4F6]'
                              }`}
                            >
                              {signal.recommended_side}
                            </span>
                            <span
                              className={`rounded-full px-2 py-0.5 text-xs font-semibold ${
                                signal.verdict === 'PICK'
                                  ? 'bg-[#C8F135] text-[#090A0D]'
                                  : signal.verdict === 'MAYBE'
                                    ? 'border border-amber-300/45 bg-amber-400/14 text-amber-200'
                                    : 'border border-white/15 bg-white/[0.05] text-[#D1D5DB]'
                              }`}
                            >
                              {signal.verdict === 'PICK'
                                ? 'Pick'
                                : signal.verdict === 'MAYBE'
                                  ? 'Valor'
                                  : 'Skip'}
                            </span>
                            {isFirstHalf && (
                              <span className="mono-nums rounded-full border border-sky-400/45 bg-sky-500/14 px-2 py-0.5 text-[11px] font-bold text-sky-300">
                                1H
                              </span>
                            )}
                            {sched.relativeDay !== 'today' && (
                              <span
                                className={`mono-nums rounded-full border px-2 py-0.5 text-[11px] font-semibold ${
                                  sched.relativeDay === 'tomorrow'
                                    ? 'border-[#8B5CF6]/45 bg-[#8B5CF6]/18 text-[#DDD6FE]'
                                    : 'border-white/15 bg-white/[0.05] text-[#D1D5DB]'
                                }`}
                              >
                                {sched.dayTag}
                              </span>
                            )}
                            <span className="mono-nums text-xs text-[#9CA3AF]">{signal.sport}</span>
                          </div>
                          <p className="mt-0.5 text-xs text-[#9CA3AF]">
                            {signal.away_team} @ {signal.home_team}
                          </p>
                        </div>
                      </div>
                    </td>

                    {/* Edge (Primary hero figure in cool positive teal, distinct from brand lime) */}
                    <td className="mono-nums whitespace-nowrap px-2.5 py-3 text-right">
                      <span
                        className={`text-base font-bold ${
                          isSkip
                            ? 'text-[#9CA3AF]'
                            : signal.stat_edge > 0
                              ? 'text-teal-300'
                              : signal.stat_edge < 0
                                ? 'text-rose-400'
                                : 'text-[#F3F4F6]'
                        }`}
                      >
                        {formatEdgeValue(signal.stat_edge, getEdgeUnit(signal))}
                      </span>
                    </td>

                    {/* Single large Stake */}
                    <td className="mono-nums whitespace-nowrap px-2.5 py-3 text-right">
                      {!isSkip && stakeStr ? (
                        <span className="text-base font-bold text-[#F3F4F6]">{stakeStr}</span>
                      ) : (
                        <span className="text-xs text-[#9CA3AF]">—</span>
                      )}
                    </td>

                    {/* EV (or Skip reason) */}
                    <td className={`px-2.5 py-3 ${isSkipGroup ? 'text-left' : 'mono-nums whitespace-nowrap text-right'}`}>
                      {isSkip ? (
                        <span className="text-xs text-[#D1D5DB]">{getSkipReason(signal)}</span>
                      ) : (
                        <div>
                          <span
                            className={`text-xs font-semibold ${
                              signal.ev_pct > 0
                                ? signal.verdict === 'PICK'
                                  ? 'text-[#C8F135]'
                                  : 'text-teal-300'
                                : signal.ev_pct < 0
                                  ? 'text-rose-400'
                                  : 'text-[#D1D5DB]'
                            }`}
                          >
                            {signal.ev_pct >= 0
                              ? `+${signal.ev_pct.toFixed(1)}%`
                              : `−${Math.abs(signal.ev_pct).toFixed(1)}%`}
                          </span>
                          <p className="text-xs text-[#9CA3AF]">
                            Prob. {signal.cover_prob_pct.toFixed(0)}%
                          </p>
                        </div>
                      )}
                    </td>

                    {/* Full date + live countdown (compact 2-line layout so table fits 1024px+ cleanly) */}
                    <td className="mono-nums whitespace-nowrap px-2.5 py-3 text-xs">
                      <time dateTime={signal.commence_time} className="block leading-snug">
                        <span className="block text-[#D1D5DB]">{sched.dateLabel}</span>
                        <span
                          className={`block ${
                            sched.isLive ? 'font-semibold text-amber-200' : 'text-[#9CA3AF]'
                          }`}
                        >
                          {sched.countdownLabel}
                        </span>
                      </time>
                    </td>

                    {/* 3 Pillar dots */}
                    <td className="px-2.5 py-3 text-center">
                      <PillarDots
                        pillars={signal.confluence_pillars}
                        score={signal.confluence_score}
                        compact
                      />
                    </td>

                    {/* Actions (always visible on desktop, >= 44px touch height) */}
                    <td className="px-3.5 py-3 text-right">
                      <div className="inline-flex items-center justify-end gap-1.5 whitespace-nowrap">
                        {!isSkip && (
                          <button
                            type="button"
                            onClick={() => handleToggleFollow(signal, rowId, isTracked)}
                            aria-pressed={isTracked}
                            className={`btn-overshoot inline-flex min-h-[44px] items-center gap-1 rounded-full border px-3 py-2 text-xs font-medium transition-colors ${
                              poppingFollowId === rowId ? 'btn-overshoot-pop' : ''
                            } ${
                              isTracked
                                ? 'border-[#C8F135]/60 bg-[#C8F135]/15 text-[#C8F135]'
                                : 'border-white/[0.14] bg-white/[0.04] text-[#E5E7EB] hover:border-[#C8F135]/50 hover:text-[#C8F135]'
                            }`}
                          >
                            <motion.span
                              key={isTracked ? 'tracked' : 'untracked'}
                              initial={prefersReducedMotion ? false : { scale: 0.75 }}
                              animate={{ scale: 1 }}
                              transition={iconSpring}
                              className="inline-flex items-center"
                            >
                              {isTracked ? (
                                <BookmarkCheck className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                              ) : (
                                <Bookmark className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                              )}
                            </motion.span>
                            <span>{isTracked ? 'Siguiendo' : 'Seguir'}</span>
                          </button>
                        )}
                        {!isSkip && <ShareSignalButton signal={signal} compact />}
                        <button
                          type="button"
                          onClick={() => onToggleExpand(rowId)}
                          aria-expanded={isExpanded}
                          className="inline-flex min-h-[44px] items-center gap-1 rounded-full border border-white/[0.14] bg-white/[0.04] px-3 py-2 text-xs font-medium text-[#E5E7EB] transition-colors hover:border-white/30 hover:text-[#F3F4F6]"
                        >
                          <span>{isExpanded ? 'Ocultar' : 'Detalles'}</span>
                          <ChevronDown
                            className={`h-3.5 w-3.5 shrink-0 transition-transform ${isExpanded ? 'rotate-180' : ''}`}
                            aria-hidden="true"
                          />
                        </button>
                      </div>
                    </td>
                  </tr>

                  <AnimatePresence initial={false}>
                    {isExpanded && (
                      <tr className="bg-[#090A0D]/55">
                        <td colSpan={7} className="p-0">
                          <motion.div
                            initial={{ opacity: 0, height: 0 }}
                            animate={{ opacity: 1, height: 'auto' }}
                            exit={{ opacity: 0, height: 0 }}
                            transition={detailsTransition}
                            className="overflow-hidden"
                          >
                            <div className="px-5 pb-5">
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

      {/* Mobile (< 768px): Compact 2-line cards with 44px touch targets */}
      <div className="space-y-3 md:hidden">
        {signals.map((signal) => {
          const rowId = pickStorageId(signal);
          const isExpanded = expandedIds.has(rowId);
          const isTracked = trackedIds.has(rowId);
          const isSkip = signal.verdict === 'SKIP';
          const isTotals = signal.market === 'totals' || signal.market === 'totals_1h';
          const isFirstHalf = signal.market === 'spreads_1h' || signal.market === 'totals_1h';
          const sched = formatGameSchedule(signal.commence_time, nowMs);
          const stakeStr = signal.stake_units > 0 ? formatStakeUnits(signal.stake_units) : null;
          const isNewPick = Boolean(newlySyncedPickIds?.has(rowId));

          return (
            <article
              key={rowId}
              className={`signal-card elevated-card rounded-2xl p-3.5 ${
                signal.verdict === 'PICK' ? 'ring-1 ring-[#C8F135]/30' : ''
              } ${isNewPick ? 'pick-pop-in' : ''}`}
            >
              {/* Line 1: Pick + Edge + Stake */}
              <div className="flex items-start justify-between gap-2.5">
                <div className="flex min-w-0 items-center gap-3">
                  {!isTotals ? (
                    <TeamLogo
                      sport={signal.sport}
                      team={signal.recommended_team}
                      size={38}
                    />
                  ) : (
                    <MatchupLogos
                      sport={signal.sport}
                      awayTeam={signal.away_team}
                      homeTeam={signal.home_team}
                      size={30}
                    />
                  )}
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span
                        className={`rounded-full px-2 py-0.5 text-xs font-semibold ${
                          signal.verdict === 'PICK'
                            ? 'bg-[#C8F135] text-[#090A0D]'
                            : signal.verdict === 'MAYBE'
                              ? 'border border-amber-300/45 bg-amber-400/14 text-amber-200'
                              : 'border border-white/15 bg-white/[0.05] text-[#D1D5DB]'
                        }`}
                      >
                        {signal.verdict === 'PICK'
                          ? 'Pick'
                          : signal.verdict === 'MAYBE'
                            ? 'Valor'
                            : 'Skip'}
                      </span>
                      {isFirstHalf && (
                        <span className="mono-nums rounded-full border border-sky-400/45 bg-sky-500/14 px-2 py-0.5 text-[11px] font-bold text-sky-300">
                          1H
                        </span>
                      )}
                      {sched.relativeDay !== 'today' && (
                        <span
                          className={`mono-nums rounded-full border px-2 py-0.5 text-[11px] font-semibold ${
                            sched.relativeDay === 'tomorrow'
                              ? 'border-[#8B5CF6]/45 bg-[#8B5CF6]/18 text-[#DDD6FE]'
                              : 'border-white/15 bg-white/[0.05] text-[#D1D5DB]'
                          }`}
                        >
                          {sched.dayTag}
                        </span>
                      )}
                      <span className="mono-nums text-xs text-[#9CA3AF]">{signal.sport}</span>
                    </div>
                    <h3
                      className={`mt-1 text-base leading-tight font-bold ${
                        isSkip ? 'text-[#D1D5DB]' : 'text-[#F3F4F6]'
                      }`}
                    >
                      {signal.recommended_side}
                    </h3>
                    <p className="mt-0.5 text-xs text-[#9CA3AF]">
                      {signal.away_team} @ {signal.home_team}
                    </p>
                  </div>
                </div>

                <div className="mono-nums shrink-0 text-right">
                  <p
                    className={`text-lg leading-tight font-bold ${
                      isSkip
                        ? 'text-[#9CA3AF]'
                        : signal.stat_edge > 0
                          ? 'text-teal-300'
                          : signal.stat_edge < 0
                            ? 'text-rose-400'
                            : 'text-[#F3F4F6]'
                    }`}
                  >
                    {formatEdgeValue(signal.stat_edge, getEdgeUnit(signal))}
                  </p>
                  {!isSkip && stakeStr ? (
                    <p className="mt-0.5 text-sm font-bold text-[#F3F4F6]">Stake {stakeStr}</p>
                  ) : (
                    <p className="mt-0.5 text-xs text-[#D1D5DB]">{getSkipReason(signal)}</p>
                  )}
                </div>
              </div>

              {/* Line 2: Date/countdown + 3 Pillar dots */}
              <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.08] pt-2.5">
                <time
                  dateTime={signal.commence_time}
                  className={`mono-nums text-xs ${
                    sched.isLive ? 'font-semibold text-amber-200' : 'text-[#D1D5DB]'
                  }`}
                >
                  {sched.fullLabel}
                </time>
                <PillarDots
                  pillars={signal.confluence_pillars}
                  score={signal.confluence_score}
                  compact
                />
              </div>

              {/* Action row: Detalles + Seguir pick + Compartir (all >= 44px touch targets) */}
              <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.08] pt-2.5">
                <button
                  type="button"
                  onClick={() => onToggleExpand(rowId)}
                  aria-expanded={isExpanded}
                  className="inline-flex min-h-[44px] items-center gap-1 rounded-full border border-white/[0.14] bg-white/[0.04] px-3.5 py-2 text-xs font-medium text-[#E5E7EB]"
                >
                  <span>{isExpanded ? 'Ocultar detalles' : 'Detalles'}</span>
                  <ChevronDown
                    className={`h-3.5 w-3.5 transition-transform ${isExpanded ? 'rotate-180' : ''}`}
                    aria-hidden="true"
                  />
                </button>

                {!isSkip && (
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => handleToggleFollow(signal, rowId, isTracked)}
                      aria-pressed={isTracked}
                      className={`btn-overshoot inline-flex min-h-[44px] items-center gap-1 rounded-full border px-3.5 py-2 text-xs font-medium transition-colors ${
                        poppingFollowId === rowId ? 'btn-overshoot-pop' : ''
                      } ${
                        isTracked
                          ? 'border-[#C8F135]/60 bg-[#C8F135]/15 text-[#C8F135]'
                          : 'border-white/[0.14] bg-white/[0.04] text-[#E5E7EB]'
                      }`}
                    >
                      <motion.span
                        key={isTracked ? 'tracked' : 'untracked'}
                        initial={prefersReducedMotion ? false : { scale: 0.75 }}
                        animate={{ scale: 1 }}
                        transition={iconSpring}
                        className="inline-flex items-center"
                      >
                        {isTracked ? (
                          <BookmarkCheck className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                        ) : (
                          <Bookmark className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                        )}
                      </motion.span>
                      <span>{isTracked ? 'Siguiendo' : 'Seguir pick'}</span>
                    </button>
                    <ShareSignalButton signal={signal} compact />
                  </div>
                )}
              </div>

              {/* Expanded Details Panel with smooth height/opacity reveal */}
              <AnimatePresence initial={false}>
                {isExpanded && (
                  <motion.div
                    initial={{ opacity: 0, height: 0 }}
                    animate={{ opacity: 1, height: 'auto' }}
                    exit={{ opacity: 0, height: 0 }}
                    transition={detailsTransition}
                    className="overflow-hidden"
                  >
                    <div className="mt-3 border-t border-white/[0.08]">
                      <SignalDetailsPanel
                        signal={signal}
                        apiBaseUrl={apiBaseUrl}
                        staticMode={staticMode}
                        nowMs={nowMs}
                        lastUpdatedAt={lastUpdatedAt}
                      />
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </article>
          );
        })}
      </div>
    </>
  );
}

export function SignalsList({
  signals,
  excludeId = null,
  newlySyncedPickIds,
  apiBaseUrl,
  staticMode = false,
  nowMs,
  lastUpdatedAt = null,
  trackedIds,
  onToggleTrack,
}: SignalsListProps) {
  const [sortField, setSortField] = useState<SortField>('edge');
  const [sortDirection, setSortDirection] = useState<SortDirection>('desc');
  const [sortAnnouncement, setSortAnnouncement] = useState('');
  const [expandedIds, setExpandedIds] = useState<Set<string>>(() => new Set());

  const handleSort = (field: SortField) => {
    let nextDir: SortDirection;
    if (sortField === field) {
      nextDir = sortDirection === 'asc' ? 'desc' : 'asc';
    } else {
      nextDir = field === 'time' ? 'asc' : 'desc';
    }
    setSortField(field);
    setSortDirection(nextDir);
    const labelMap: Record<SortField, string> = {
      edge: 'edge',
      time: 'hora',
      ev: 'EV',
    };
    setSortAnnouncement(
      `Lista ordenada por ${labelMap[field]}, ${nextDir === 'asc' ? 'ascendente' : 'descendente'}`
    );
  };

  const handleToggleExpand = (id: string) => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  // Strict group order: remaining PICKs (not already shown in Hero) -> VALOR -> collapsed SKIP
  const remainingPicks = sortSignals(
    signals.filter((s) => s.verdict === 'PICK' && (!excludeId || pickStorageId(s) !== excludeId)),
    sortField,
    sortDirection
  );
  const valorSignals = sortSignals(
    signals.filter((s) => s.verdict === 'MAYBE' && (!excludeId || pickStorageId(s) !== excludeId)),
    sortField,
    sortDirection
  );
  const skipSignals = sortSignals(
    signals.filter((s) => s.verdict === 'SKIP'),
    sortField,
    sortDirection
  );

  const actionableCount = remainingPicks.length + valorSignals.length;

  return (
    <div className="space-y-4">
      {/* Screen-reader announcement for sort changes (per sortable-table guide) */}
      <div role="status" aria-live="polite" className="visually-hidden">
        {sortAnnouncement}
      </div>

      {/* Mobile sort bar */}
      {actionableCount > 1 && (
        <div className="flex flex-wrap items-center justify-between gap-2 md:hidden">
          <span className="text-xs font-medium text-[#9CA3AF]">Ordenar por:</span>
          <div
            role="group"
            aria-label="Ordenar señales"
            className="seg-tray inline-flex rounded-full p-0.5"
          >
            {(
              [
                { id: 'edge', label: 'Edge' },
                { id: 'time', label: 'Hora' },
                { id: 'ev', label: 'EV' },
              ] as const
            ).map((opt) => {
              const active = sortField === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => handleSort(opt.id)}
                  className={`inline-flex min-h-[44px] min-w-[44px] items-center justify-center gap-1 rounded-full px-3.5 text-xs font-semibold transition-colors ${
                    active ? 'seg-pill-active seg-btn-active' : 'text-[#CBD5E1]'
                  }`}
                >
                  <span>{opt.label}</span>
                  {active && (
                    <span aria-hidden="true">{sortDirection === 'asc' ? '↑' : '↓'}</span>
                  )}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Group 1: Additional PICKs (only when 2+ Picks exist; #1 is in Pick destacado above) */}
      {remainingPicks.length > 0 && (
        <div className="space-y-2.5">
          <GroupHeader
            badgeText={excludeId ? 'Más picks' : 'Pick'}
            badgeClass="bg-[#C8F135] text-[#090A0D]"
            description="2 o 3 señales confirmadas"
            count={remainingPicks.length}
          />
          <SignalsGroupView
            signals={remainingPicks}
            caption="Picks confirmados adicionales (2 o 3 señales)"
            newlySyncedPickIds={newlySyncedPickIds}
            sortField={sortField}
            sortDirection={sortDirection}
            onSort={handleSort}
            expandedIds={expandedIds}
            onToggleExpand={handleToggleExpand}
            trackedIds={trackedIds}
            onToggleTrack={onToggleTrack}
            apiBaseUrl={apiBaseUrl}
            staticMode={staticMode}
            nowMs={nowMs}
            lastUpdatedAt={lastUpdatedAt}
          />
        </div>
      )}

      {/* Group 2: VALOR (High edge, fewer confirmed pillars than a Pick) */}
      {valorSignals.length > 0 && (
        <div className="space-y-2.5">
          <GroupHeader
            badgeText="Valor"
            badgeClass="border border-amber-300/45 bg-amber-400/14 text-amber-200"
            description="Edge alto, pero con menos señales confirmadas que un Pick. Stake menor."
            count={valorSignals.length}
          />
          <SignalsGroupView
            signals={valorSignals}
            caption="Jugadas de valor (edge alto con menos señales confirmadas)"
            sortField={sortField}
            sortDirection={sortDirection}
            onSort={handleSort}
            expandedIds={expandedIds}
            onToggleExpand={handleToggleExpand}
            trackedIds={trackedIds}
            onToggleTrack={onToggleTrack}
            apiBaseUrl={apiBaseUrl}
            staticMode={staticMode}
            nowMs={nowMs}
            lastUpdatedAt={lastUpdatedAt}
          />
        </div>
      )}

      {/* Collapsed SKIP section ("Ver N partidos sin valor") */}
      {skipSignals.length > 0 && (
        <details className="clv-guide-details rounded-2xl border border-white/[0.08] bg-[#12141A]/60 px-4 py-2">
          <summary className="min-h-[44px] text-sm font-semibold text-[#D1D5DB] select-none hover:text-[#F3F4F6]">
            Ver {skipSignals.length} {skipSignals.length === 1 ? 'partido sin valor' : 'partidos sin valor'}
          </summary>
          <div className="mt-2 pb-2">
            <SignalsGroupView
              signals={skipSignals}
              caption="Partidos sin valor (Skip)"
              isSkipGroup
              sortField={sortField}
              sortDirection={sortDirection}
              onSort={handleSort}
              expandedIds={expandedIds}
              onToggleExpand={handleToggleExpand}
              trackedIds={trackedIds}
              onToggleTrack={onToggleTrack}
              apiBaseUrl={apiBaseUrl}
              staticMode={staticMode}
              nowMs={nowMs}
              lastUpdatedAt={lastUpdatedAt}
            />
          </div>
        </details>
      )}
    </div>
  );
}
