import { Fragment, useId, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import {
  ArrowDown,
  Bookmark,
  BookmarkCheck,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  HelpCircle,
  X,
} from 'lucide-react';
import type { ActiveSignal } from '../types';
import { getTeamBranding } from '../utils/teamLogos';
import { formatGameSchedule } from '../utils/timeFormat';
import { pickStorageId } from '../utils/trackedPicks';
import { PillarDots } from './PillarDots';
import { ShareSignalButton } from './ShareSignalButton';
import { SignalDetailsPanel } from './SignalDetailsPanel';
import { MatchupLogos, TeamLogo } from './TeamLogo';

export type SortField = 'edge' | 'time' | 'ev';
export type SortDirection = 'asc' | 'desc';

const GROUP_ORDER_TOOLTIP =
  'El orden es primero por pilares confirmados y luego por edge. Más edge no siempre es más confianza.';

interface SignalsListProps {
  signals: ActiveSignal[];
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

function getLocalDayKey(date: Date): string {
  const y = date.getFullYear();
  const m = String(date.getMonth() + 1).padStart(2, '0');
  const d = String(date.getDate()).padStart(2, '0');
  return `${y}-${m}-${d}`;
}

function formatDayPillLabel(dayKey: string, date: Date, todayKey: string, tomorrowKey: string): string {
  const shortDay = date
    .toLocaleDateString('es-MX', { weekday: 'short', day: 'numeric' })
    .replace(/\./g, '')
    .toLowerCase();
  if (dayKey === todayKey) return `Hoy · ${shortDay}`;
  if (dayKey === tomorrowKey) return `Mañana · ${shortDay}`;
  const withMonth = date
    .toLocaleDateString('es-MX', { weekday: 'short', day: 'numeric', month: 'short' })
    .replace(/\./g, '')
    .toLowerCase();
  return withMonth;
}

function getSkipReason(signal: ActiveSignal): string {
  if (signal.injury_shock) return 'Injury shock';
  const rlmOpposes =
    signal.rlm_detected && signal.rlm_side !== null && signal.rlm_side !== signal.side_key;
  const sharpOpposes =
    signal.sharp_money_detected &&
    signal.sharp_side !== null &&
    signal.sharp_side !== signal.side_key;
  if (rlmOpposes || sharpOpposes) return 'Dinero en contra';
  if (signal.confluence_score === 1) return '1/3 pilares';
  if (signal.stat_edge <= 0) return 'Sin ventaja';
  return '0/3 pilares';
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
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className={`rounded-full px-2.5 py-0.5 text-xs font-bold ${badgeClass}`}>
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
          className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center gap-1 rounded-full border border-white/[0.12] bg-white/[0.04] px-2.5 text-xs text-[#D1D5DB] transition-colors hover:border-[#C8F135]/50 hover:text-[#C8F135]"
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
                Pilares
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
              const isTotals = signal.market === 'totals';
              const sched = formatGameSchedule(signal.commence_time, nowMs);
              const stakeStr = signal.stake_units > 0 ? formatStakeUnits(signal.stake_units) : null;

              return (
                <Fragment key={rowId}>
                  <tr className="transition-colors hover:bg-white/[0.03]">
                    {/* Pick + Matchup */}
                    <td className="px-3.5 py-3">
                      <div className="flex items-center gap-2.5">
                        {!isTotals ? (
                          <TeamLogo
                            sport={signal.sport}
                            team={signal.recommended_team}
                            size={26}
                            framed
                          />
                        ) : (
                          <MatchupLogos
                            sport={signal.sport}
                            awayTeam={signal.away_team}
                            homeTeam={signal.home_team}
                            size={24}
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
                        {signal.stat_edge >= 0 ? `+${signal.stat_edge.toFixed(1)}` : `−${Math.abs(signal.stat_edge).toFixed(1)}`} pts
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
                                ? 'text-teal-300'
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
                            onClick={() => onToggleTrack(signal)}
                            aria-pressed={isTracked}
                            className={`inline-flex min-h-[44px] items-center gap-1 rounded-full border px-3 py-2 text-xs font-medium transition-colors ${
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
          const isTotals = signal.market === 'totals';
          const sched = formatGameSchedule(signal.commence_time, nowMs);
          const stakeStr = signal.stake_units > 0 ? formatStakeUnits(signal.stake_units) : null;

          return (
            <article
              key={rowId}
              className={`signal-card elevated-card rounded-2xl p-3.5 ${
                signal.verdict === 'PICK' ? 'ring-1 ring-[#C8F135]/30' : ''
              }`}
            >
              {/* Line 1: Pick + Edge + Stake */}
              <div className="flex items-start justify-between gap-2.5">
                <div className="flex min-w-0 items-center gap-2.5">
                  {!isTotals ? (
                    <TeamLogo
                      sport={signal.sport}
                      team={signal.recommended_team}
                      size={28}
                      framed
                    />
                  ) : (
                    <MatchupLogos
                      sport={signal.sport}
                      awayTeam={signal.away_team}
                      homeTeam={signal.home_team}
                      size={26}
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
                      <span className="mono-nums text-xs text-[#9CA3AF]">{signal.sport}</span>
                    </div>
                    <h3
                      className={`mt-1 text-base leading-tight font-bold ${
                        isSkip ? 'text-[#D1D5DB]' : 'text-[#F3F4F6]'
                      }`}
                    >
                      {signal.recommended_side}
                    </h3>
                    {isTotals && (
                      <p className="mt-0.5 text-xs text-[#9CA3AF]">
                        {signal.away_team} @ {signal.home_team}
                      </p>
                    )}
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
                    {signal.stat_edge >= 0 ? `+${signal.stat_edge.toFixed(1)}` : `−${Math.abs(signal.stat_edge).toFixed(1)}`} pts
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
                      onClick={() => onToggleTrack(signal)}
                      aria-pressed={isTracked}
                      className={`inline-flex min-h-[44px] items-center gap-1 rounded-full border px-3.5 py-2 text-xs font-medium transition-colors ${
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
  const [selectedDayKey, setSelectedDayKey] = useState<string | null>(null);
  const [selectedGameId, setSelectedGameId] = useState<string | null>(null);
  const chipScrollerRef = useRef<HTMLDivElement>(null);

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

  // Build chronological local-timezone day filter pills (Hoy / Mañana / Dom 29 nov)
  const dayOptions = useMemo(() => {
    const now = new Date(nowMs);
    const todayKey = getLocalDayKey(now);
    const tomorrow = new Date(now);
    tomorrow.setDate(tomorrow.getDate() + 1);
    const tomorrowKey = getLocalDayKey(tomorrow);

    const map = new Map<string, { key: string; date: Date; count: number; hasPick: boolean }>();
    for (const s of signals) {
      const dt = new Date(s.commence_time);
      if (Number.isNaN(dt.getTime())) continue;
      const key = getLocalDayKey(dt);
      const existing = map.get(key);
      if (existing) {
        existing.count += 1;
        if (s.verdict === 'PICK') existing.hasPick = true;
      } else {
        map.set(key, { key, date: dt, count: 1, hasPick: s.verdict === 'PICK' });
      }
    }

    return Array.from(map.values())
      .sort((a, b) => a.key.localeCompare(b.key))
      .map((entry) => ({
        key: entry.key,
        label: formatDayPillLabel(entry.key, entry.date, todayKey, tomorrowKey),
        count: entry.count,
        hasPick: entry.hasPick,
      }));
  }, [nowMs, signals]);

  const activeDayKey =
    selectedDayKey && dayOptions.some((d) => d.key === selectedDayKey)
      ? selectedDayKey
      : null;

  const dayFilteredSignals = useMemo(() => {
    if (!activeDayKey) return signals;
    return signals.filter((s) => {
      const dt = new Date(s.commence_time);
      return !Number.isNaN(dt.getTime()) && getLocalDayKey(dt) === activeDayKey;
    });
  }, [activeDayKey, signals]);

  // Keep selectedGameId valid across day/league/market switches without needing an effect
  const activeGameId =
    selectedGameId && dayFilteredSignals.some((s) => s.game_id === selectedGameId)
      ? selectedGameId
      : null;

  // Ordered matchup chips: PICK -> VALOR -> SKIP, then highest edge first
  const gameChips = useMemo(() => {
    const verdictRank: Record<ActiveSignal['verdict'], number> = {
      PICK: 0,
      MAYBE: 1,
      SKIP: 2,
    };
    return [...dayFilteredSignals]
      .sort((a, b) => {
        const vr = verdictRank[a.verdict] - verdictRank[b.verdict];
        if (vr !== 0) return vr;
        return b.stat_edge - a.stat_edge;
      })
      .map((s) => {
        const awayAbbr =
          getTeamBranding(s.sport, s.away_team)?.abbr ?? s.away_team.slice(0, 3).toUpperCase();
        const homeAbbr =
          getTeamBranding(s.sport, s.home_team)?.abbr ?? s.home_team.slice(0, 3).toUpperCase();
        return {
          gameId: s.game_id,
          rowId: pickStorageId(s),
          label: `${awayAbbr} @ ${homeAbbr}`,
          fullMatchup: `${s.away_team} @ ${s.home_team}`,
          verdict: s.verdict,
          sport: s.sport,
        };
      });
  }, [dayFilteredSignals]);

  const handleSelectGameChip = (gameId: string | null, rowId?: string) => {
    if (gameId === null || gameId === activeGameId) {
      setSelectedGameId(null);
      return;
    }
    setSelectedGameId(gameId);
    if (rowId) {
      setExpandedIds((prev) => {
        const next = new Set(prev);
        next.add(rowId);
        return next;
      });
    }
  };

  const scrollChipsBy = (delta: number) => {
    chipScrollerRef.current?.scrollBy({ left: delta, behavior: 'smooth' });
  };

  // Strict group order: PICK -> VALOR -> SKIP (sorted within each group!)
  const pickSignals = sortSignals(
    dayFilteredSignals.filter((s) => s.verdict === 'PICK'),
    sortField,
    sortDirection
  );
  const valorSignals = sortSignals(
    dayFilteredSignals.filter((s) => s.verdict === 'MAYBE'),
    sortField,
    sortDirection
  );
  const skipSignals = sortSignals(
    dayFilteredSignals.filter((s) => s.verdict === 'SKIP'),
    sortField,
    sortDirection
  );

  const selectedSignal = activeGameId
    ? dayFilteredSignals.find((s) => s.game_id === activeGameId) ?? null
    : null;

  const actionableCount = pickSignals.length + valorSignals.length;
  const sortLabelMap: Record<SortField, string> = {
    edge: 'edge',
    time: 'hora',
    ev: 'EV',
  };

  return (
    <div className="space-y-4">
      {/* Screen-reader announcement for sort changes (per sortable-table guide) */}
      <div role="status" aria-live="polite" className="visually-hidden">
        {sortAnnouncement}
      </div>

      {/* Day filter bar (Todos · Hoy · Mañana · Dom 29 nov) — only when games span multiple days */}
      {dayOptions.length > 1 && (
        <div
          role="group"
          aria-label="Filtrar partidos por día"
          className="game-chips-scroller -mx-1 px-1 py-0.5"
        >
          <button
            type="button"
            aria-pressed={activeDayKey === null}
            onClick={() => {
              setSelectedDayKey(null);
              setSelectedGameId(null);
            }}
            className={`mono-nums inline-flex min-h-[44px] items-center gap-1.5 rounded-xl border px-3.5 text-xs font-semibold transition-colors ${
              activeDayKey === null
                ? 'border-[#C8F135] bg-[#C8F135]/15 text-[#C8F135]'
                : 'border-white/[0.10] bg-[#12141A] text-[#D1D5DB] hover:border-white/25 hover:text-[#F3F4F6]'
            }`}
          >
            <span>Todos los días ({signals.length})</span>
          </button>

          {dayOptions.map((day) => {
            const active = activeDayKey === day.key;
            return (
              <button
                key={day.key}
                type="button"
                aria-pressed={active}
                onClick={(e) => {
                  setSelectedDayKey(active ? null : day.key);
                  setSelectedGameId(null);
                  e.currentTarget.scrollIntoView({ block: 'nearest', inline: 'nearest' });
                }}
                className={`mono-nums inline-flex min-h-[44px] items-center gap-1.5 rounded-xl border px-3.5 text-xs font-semibold transition-colors ${
                  active
                    ? 'border-[#C8F135] bg-[#C8F135]/15 text-[#C8F135]'
                    : 'border-white/[0.10] bg-[#12141A] text-[#D1D5DB] hover:border-white/25 hover:text-[#F3F4F6]'
                }`}
              >
                {day.hasPick && (
                  <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#C8F135]" aria-hidden="true" />
                )}
                <span>{day.label}</span>
                <span className={active ? 'text-[#C8F135]/80' : 'text-[#9CA3AF]'}>
                  ({day.count})
                </span>
              </button>
            );
          })}
        </div>
      )}

      {/* Compact Insights-style list header: total counts + active sort + desktop chip arrows */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="mono-nums text-xs text-[#9CA3AF]">
          <strong className="text-[#E5E7EB]">{dayFilteredSignals.length}</strong>{' '}
          {dayFilteredSignals.length === 1 ? 'partido' : 'partidos'} ·{' '}
          <strong className="text-teal-300">
            {pickSignals.length} {pickSignals.length === 1 ? 'Pick' : 'Picks'}
          </strong>{' '}
          ·{' '}
          <strong className="text-amber-200">{valorSignals.length} Valor</strong> · ordenado por{' '}
          <span className="text-[#D1D5DB]">{sortLabelMap[sortField]}</span>
        </p>

        {gameChips.length > 3 && (
          <div className="hidden items-center gap-1 md:inline-flex">
            <button
              type="button"
              onClick={() => scrollChipsBy(-280)}
              aria-label="Desplazar partidos a la izquierda"
              className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-full border border-white/[0.12] bg-[#12141A] text-[#D1D5DB] transition-colors hover:border-[#C8F135]/50 hover:text-[#C8F135]"
            >
              <ChevronLeft className="h-4 w-4" aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={() => scrollChipsBy(280)}
              aria-label="Desplazar partidos a la derecha"
              className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-full border border-white/[0.12] bg-[#12141A] text-[#D1D5DB] transition-colors hover:border-[#C8F135]/50 hover:text-[#C8F135]"
            >
              <ChevronRight className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        )}
      </div>

      {/* Swipeable horizontal matchup chips strip (mobile thumb swipe + desktop arrows) */}
      {gameChips.length > 1 && (
        <div
          ref={chipScrollerRef}
          role="group"
          aria-label="Filtrar por partido"
          className="game-chips-scroller -mx-1 px-1 py-0.5"
        >
          <button
            type="button"
            aria-pressed={activeGameId === null}
            onClick={() => handleSelectGameChip(null)}
            className={`mono-nums inline-flex min-h-[44px] items-center gap-1.5 rounded-full border px-3.5 text-xs font-semibold transition-colors ${
              activeGameId === null
                ? 'border-[#C8F135] bg-[#C8F135] text-[#090A0D]'
                : 'border-white/[0.12] bg-[#12141A] text-[#D1D5DB] hover:border-white/25 hover:text-[#F3F4F6]'
            }`}
          >
            <span>Todos ({dayFilteredSignals.length})</span>
          </button>

          {gameChips.map((chip) => {
            const isSelected = activeGameId === chip.gameId;
            const dotClass =
              chip.verdict === 'PICK'
                ? isSelected
                  ? 'bg-[#090A0D]'
                  : 'bg-[#C8F135]'
                : chip.verdict === 'MAYBE'
                  ? isSelected
                    ? 'bg-[#090A0D]'
                    : 'bg-amber-300'
                  : isSelected
                    ? 'bg-[#090A0D]/60'
                    : 'bg-white/30';

            return (
              <button
                key={chip.gameId}
                type="button"
                aria-pressed={isSelected}
                title={chip.fullMatchup}
                onClick={(e) => {
                  handleSelectGameChip(chip.gameId, chip.rowId);
                  e.currentTarget.scrollIntoView({ block: 'nearest', inline: 'nearest' });
                }}
                className={`mono-nums inline-flex min-h-[44px] items-center gap-1.5 rounded-full border px-3.5 text-xs font-semibold transition-colors ${
                  isSelected
                    ? 'border-[#C8F135] bg-[#C8F135] text-[#090A0D]'
                    : 'border-white/[0.10] bg-[#12141A]/90 text-[#D1D5DB] hover:border-white/25 hover:text-[#F3F4F6]'
                }`}
              >
                <span className={`h-2 w-2 shrink-0 rounded-full ${dotClass}`} aria-hidden="true" />
                <span>{chip.label}</span>
              </button>
            );
          })}
        </div>
      )}

      {/* Single-game focused view when a matchup chip is active */}
      {selectedSignal ? (
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-xs font-medium text-[#D1D5DB]">
              Mostrando partido seleccionado:{' '}
              <strong className="text-[#F3F4F6]">
                {selectedSignal.away_team} @ {selectedSignal.home_team}
              </strong>
            </p>
            <button
              type="button"
              onClick={() => handleSelectGameChip(null)}
              className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.04] px-3.5 text-xs font-medium text-[#E5E7EB] transition-colors hover:border-[#C8F135]/50 hover:text-[#C8F135]"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Ver todos los partidos</span>
            </button>
          </div>
          <SignalsGroupView
            signals={[selectedSignal]}
            caption={`Detalle de ${selectedSignal.away_team} @ ${selectedSignal.home_team}`}
            isSkipGroup={selectedSignal.verdict === 'SKIP'}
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
      ) : (
        <>
          {/* Mobile sort bar */}
          {actionableCount > 1 && (
            <div className="flex flex-wrap items-center justify-between gap-2 md:hidden">
              <span className="text-xs font-medium text-[#9CA3AF]">Ordenar por:</span>
              <div
                role="group"
                aria-label="Ordenar señales"
                className="inline-flex rounded-full border border-white/[0.10] bg-[#12141A] p-0.5"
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
                        active ? 'bg-[#C8F135] text-[#090A0D]' : 'text-[#D1D5DB]'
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

          {/* Group 1: PICK (2 or 3 confirmed pillars) */}
          {pickSignals.length > 0 && (
            <div className="space-y-2.5">
              <GroupHeader
                badgeText="Pick"
                badgeClass="bg-[#C8F135] text-[#090A0D]"
                description="2 o 3 pilares confirmados"
                count={pickSignals.length}
              />
              <SignalsGroupView
                signals={pickSignals}
                caption="Picks confirmados (2 o 3 pilares)"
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
                description="Edge alto, pero con menos pilares confirmados que un Pick. Stake menor."
                count={valorSignals.length}
              />
              <SignalsGroupView
                signals={valorSignals}
                caption="Señales de valor (edge alto con menos pilares confirmados)"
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

          {actionableCount === 0 && (
            <div className="elevated-card rounded-2xl p-6 text-center text-sm text-[#D1D5DB]">
              No hay picks ni señales de valor para este filtro en este momento.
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
        </>
      )}
    </div>
  );
}
