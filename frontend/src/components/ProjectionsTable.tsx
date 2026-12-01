import { Fragment, useEffect, useId, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import { Bookmark, BookmarkCheck, ChevronDown } from 'lucide-react';
import type { ActiveSignal, PeriodFilter, Sport } from '../types';
import { formatSpread, getShortTeamMascot } from '../utils/signalSummary';
import { formatGameSchedule } from '../utils/timeFormat';
import { pickStorageId } from '../utils/trackedPicks';
import { SignalDetailsPanel } from './SignalDetailsPanel';
import { MatchupLogos } from './TeamLogo';

interface ProjectionsTableProps {
  spreadSignals: ActiveSignal[];
  totalSignals: ActiveSignal[];
  periodFilter: PeriodFilter;
  nowMs: number;
  lastUpdatedAt?: string | null;
  apiBaseUrl: string;
  staticMode?: boolean;
  trackedIds: Set<string>;
  onToggleTrack: (signal: ActiveSignal) => void;
}

interface ProjectionRow {
  gameId: string;
  sport: Sport;
  awayTeam: string;
  homeTeam: string;
  commenceTime: string;
  spreadSignal: ActiveSignal | null;
  totalSignal: ActiveSignal | null;
  ourSpread: number | null;
  marketSpread: number | null;
  ourTotal: number | null;
  marketTotal: number | null;
  hasPick: boolean;
  hasValue: boolean;
}

function formatTotalNum(val: number, sport: Sport): string {
  return sport === 'NHL' ? val.toFixed(2).replace(/0$/, '') : val.toFixed(1);
}

export function ProjectionsTable({
  spreadSignals,
  totalSignals,
  periodFilter,
  nowMs,
  lastUpdatedAt = null,
  apiBaseUrl,
  staticMode = false,
  trackedIds,
  onToggleTrack,
}: ProjectionsTableProps) {
  const headingId = useId();
  const prefersReducedMotion = useReducedMotion();
  const [expandedGameId, setExpandedGameId] = useState<string | null>(null);
  const [activeMarketByGame, setActiveMarketByGame] = useState<
    Record<string, 'spread' | 'total'>
  >({});
  const [poppingFollowId, setPoppingFollowId] = useState<string | null>(null);
  const followPopTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (followPopTimerRef.current !== null) {
        window.clearTimeout(followPopTimerRef.current);
      }
    };
  }, []);

  const rows = useMemo<ProjectionRow[]>(() => {
    const map = new Map<
      string,
      { spread: ActiveSignal | null; total: ActiveSignal | null }
    >();

    for (const s of spreadSignals) {
      const existing = map.get(s.game_id);
      if (existing) existing.spread = s;
      else map.set(s.game_id, { spread: s, total: null });
    }
    for (const t of totalSignals) {
      const existing = map.get(t.game_id);
      if (existing) existing.total = t;
      else map.set(t.game_id, { spread: null, total: t });
    }

    const out: ProjectionRow[] = [];
    for (const [gameId, pair] of map.entries()) {
      const ref = pair.spread ?? pair.total;
      if (!ref) continue;
      const ourSpread = pair.spread ? pair.spread.fair_line : null;
      const marketSpread = pair.spread ? pair.spread.current_line : null;
      const ourTotal = pair.total
        ? pair.total.fair_line
        : pair.spread?.fair_total ?? null;
      const marketTotal = pair.total ? pair.total.current_line : null;

      const hasPick =
        pair.spread?.verdict === 'PICK' || pair.total?.verdict === 'PICK';
      const hasValue =
        pair.spread?.verdict === 'MAYBE' || pair.total?.verdict === 'MAYBE';

      out.push({
        gameId,
        sport: ref.sport,
        awayTeam: ref.away_team,
        homeTeam: ref.home_team,
        commenceTime: ref.commence_time,
        spreadSignal: pair.spread,
        totalSignal: pair.total,
        ourSpread,
        marketSpread,
        ourTotal,
        marketTotal,
        hasPick,
        hasValue,
      });
    }

    return out.sort((a, b) => {
      if (a.hasPick !== b.hasPick) return a.hasPick ? -1 : 1;
      if (a.hasValue !== b.hasValue) return a.hasValue ? -1 : 1;
      return (
        new Date(a.commenceTime).getTime() - new Date(b.commenceTime).getTime()
      );
    });
  }, [spreadSignals, totalSignals]);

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

  const detailsTransition = prefersReducedMotion
    ? { duration: 0 }
    : { duration: 0.22, ease: [0.22, 1, 0.36, 1] as const };

  if (rows.length === 0) {
    return (
      <div className="elevated-card rounded-2xl p-6 text-center text-sm text-[#CBD5E1]">
        No hay proyecciones activas de Spread o Totales para este filtro todavía.
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <div>
        <h3
          id={headingId}
          className="font-display-condensed text-2xl font-extrabold text-[#F8FAFC] sm:text-3xl"
        >
          MODELO VS MERCADO{periodFilter === '1h' ? ' · 1H' : ''}
        </h3>
        <p className="mt-0.5 text-xs text-[#8B9BB8]">
          El número justo de nuestro modelo para cada partido frente a la línea actual del mercado.
        </p>
      </div>

      <div
        tabIndex={0}
        role="region"
        aria-labelledby={headingId}
        className="projections-table-wrapper rounded-2xl"
      >
        <table className="projections-table w-full min-w-[440px] border-collapse text-left text-xs">
          <caption className="visually-hidden">
            Comparativa de proyecciones del modelo frente al mercado para spreads y totales
          </caption>
          <thead>
            <tr className="text-[11px] font-semibold text-[#8B9BB8]">
              <th scope="col" className="min-w-[152px] px-3 py-2.5 sm:min-w-[240px] sm:px-4">
                Partido
              </th>
              <th scope="col" className="px-2.5 py-2.5 text-right sm:px-3.5">
                Nuestro spread
              </th>
              <th scope="col" className="px-2.5 py-2.5 text-right sm:px-3.5">
                Mercado
              </th>
              <th scope="col" className="px-2.5 py-2.5 text-right sm:px-3.5">
                Nuestro total
              </th>
              <th scope="col" className="px-3 py-2.5 text-right sm:px-4">
                Mercado
              </th>
            </tr>
          </thead>

          <tbody>
            {rows.map((row) => {
              const isExpanded = expandedGameId === row.gameId;
              const sched = formatGameSchedule(row.commenceTime, nowMs);
              const spreadPick = row.spreadSignal?.verdict === 'PICK';
              const spreadValue = row.spreadSignal?.verdict === 'MAYBE';
              const totalPick = row.totalSignal?.verdict === 'PICK';
              const totalValue = row.totalSignal?.verdict === 'MAYBE';

              const defaultTab: 'spread' | 'total' =
                row.totalSignal && !row.spreadSignal
                  ? 'total'
                  : totalPick && !spreadPick
                    ? 'total'
                    : 'spread';
              const selectedTab = activeMarketByGame[row.gameId] ?? defaultTab;
              const activeSignal =
                selectedTab === 'total'
                  ? row.totalSignal ?? row.spreadSignal
                  : row.spreadSignal ?? row.totalSignal;
              const activeId = activeSignal ? pickStorageId(activeSignal) : null;
              const isTracked = activeId ? trackedIds.has(activeId) : false;

              return (
                <Fragment key={row.gameId}>
                  <tr
                    onClick={() =>
                      setExpandedGameId((prev) =>
                        prev === row.gameId ? null : row.gameId
                      )
                    }
                    className={`proj-data-row cursor-pointer transition-colors ${
                      isExpanded ? 'bg-white/[0.04]' : ''
                    }`}
                  >
                    <th
                      scope="row"
                      className="min-w-[152px] px-3 py-2.5 sm:min-w-[240px] sm:px-4"
                    >
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          setExpandedGameId((prev) =>
                            prev === row.gameId ? null : row.gameId
                          );
                        }}
                        aria-expanded={isExpanded}
                        className="flex min-h-[38px] w-full items-center justify-between gap-2 text-left"
                      >
                        <div className="flex min-w-0 items-center gap-2">
                          <span className="hidden shrink-0 sm:inline-flex">
                            <MatchupLogos
                              sport={row.sport}
                              awayTeam={row.awayTeam}
                              homeTeam={row.homeTeam}
                              size={22}
                            />
                          </span>
                          <div className="min-w-0">
                            <p className="flex items-center gap-1.5 truncate text-xs font-semibold text-[#F8FAFC] sm:text-sm">
                              {row.hasPick && (
                                <span
                                  aria-label="Tiene Pick"
                                  className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#C8F135]"
                                />
                              )}
                              <span className="truncate sm:hidden">
                                {getShortTeamMascot(row.awayTeam)} @{' '}
                                {getShortTeamMascot(row.homeTeam)}
                              </span>
                              <span className="hidden truncate sm:inline">
                                {row.awayTeam} @ {row.homeTeam}
                              </span>
                            </p>
                            <p className="mono-nums text-[10px] font-normal text-[#8B9BB8]">
                              {row.sport} · {sched.fullLabel}
                            </p>
                          </div>
                        </div>
                        <ChevronDown
                          className={`h-3.5 w-3.5 shrink-0 text-[#8B9BB8] transition-transform ${
                            isExpanded ? 'rotate-180 text-[#C8F135]' : ''
                          }`}
                          aria-hidden="true"
                        />
                      </button>
                    </th>

                    <td
                      className={`mono-nums whitespace-nowrap px-2.5 py-2.5 text-right text-sm font-bold sm:px-3.5 ${
                        spreadPick
                          ? 'text-[#C8F135]'
                          : spreadValue
                            ? 'text-teal-300'
                            : 'text-[#F8FAFC]'
                      }`}
                    >
                      {row.ourSpread !== null ? formatSpread(row.ourSpread) : '—'}
                    </td>

                    <td className="mono-nums whitespace-nowrap px-2.5 py-2.5 text-right text-sm text-[#8B9BB8] sm:px-3.5">
                      {row.marketSpread !== null ? formatSpread(row.marketSpread) : '—'}
                    </td>

                    <td
                      className={`mono-nums whitespace-nowrap px-2.5 py-2.5 text-right text-sm font-bold sm:px-3.5 ${
                        totalPick
                          ? 'text-[#C8F135]'
                          : totalValue
                            ? 'text-teal-300'
                            : 'text-[#F8FAFC]'
                      }`}
                    >
                      {row.ourTotal !== null ? formatTotalNum(row.ourTotal, row.sport) : '—'}
                    </td>

                    <td className="mono-nums whitespace-nowrap px-3 py-2.5 text-right text-sm text-[#8B9BB8] sm:px-4">
                      {row.marketTotal !== null
                        ? formatTotalNum(row.marketTotal, row.sport)
                        : '—'}
                    </td>
                  </tr>

                  <AnimatePresence initial={false}>
                    {isExpanded && activeSignal && (
                      <tr className="bg-[#0B1224]">
                        <td colSpan={5} className="p-0">
                          <motion.div
                            initial={
                              prefersReducedMotion ? false : { opacity: 0, height: 0 }
                            }
                            animate={{ opacity: 1, height: 'auto' }}
                            exit={
                              prefersReducedMotion
                                ? { opacity: 0 }
                                : { opacity: 0, height: 0 }
                            }
                            transition={detailsTransition}
                            className="overflow-hidden"
                          >
                            <div className="space-y-3 border-b border-white/[0.08] px-3 py-3.5 sm:px-5 sm:py-4">
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                {row.spreadSignal && row.totalSignal ? (
                                  <div
                                    role="group"
                                    aria-label="Elegir mercado del partido"
                                    className="seg-tray inline-flex rounded-full p-0.5"
                                  >
                                    <button
                                      type="button"
                                      aria-pressed={selectedTab === 'spread'}
                                      onClick={() =>
                                        setActiveMarketByGame((prev) => ({
                                          ...prev,
                                          [row.gameId]: 'spread',
                                        }))
                                      }
                                      className={`min-h-[36px] rounded-full px-3 text-xs font-semibold transition-colors ${
                                        selectedTab === 'spread'
                                          ? 'seg-pill-active seg-btn-active'
                                          : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
                                      }`}
                                    >
                                      {row.sport === 'NHL' ? 'Puck line' : 'Spread'}
                                    </button>
                                    <button
                                      type="button"
                                      aria-pressed={selectedTab === 'total'}
                                      onClick={() =>
                                        setActiveMarketByGame((prev) => ({
                                          ...prev,
                                          [row.gameId]: 'total',
                                        }))
                                      }
                                      className={`min-h-[36px] rounded-full px-3 text-xs font-semibold transition-colors ${
                                        selectedTab === 'total'
                                          ? 'seg-pill-active seg-btn-active'
                                          : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
                                      }`}
                                    >
                                      Over / Under
                                    </button>
                                  </div>
                                ) : (
                                  <span className="mono-nums text-xs font-semibold text-[#F8FAFC]">
                                    {activeSignal.recommended_side}
                                  </span>
                                )}

                                {activeSignal.verdict !== 'SKIP' && activeId && (
                                  <button
                                    type="button"
                                    onClick={() => handleFollowClick(activeSignal)}
                                    aria-pressed={isTracked}
                                    className={`btn-overshoot inline-flex min-h-[38px] items-center gap-1.5 rounded-full px-3.5 text-xs font-bold transition-colors ${
                                      poppingFollowId === activeId
                                        ? 'btn-overshoot-pop'
                                        : ''
                                    } ${
                                      isTracked
                                        ? 'border border-[#C8F135]/60 bg-[#C8F135]/15 text-[#C8F135]'
                                        : 'bg-[#C8F135] text-[#080C18] hover:opacity-90'
                                    }`}
                                  >
                                    {isTracked ? (
                                      <BookmarkCheck className="h-3.5 w-3.5" aria-hidden="true" />
                                    ) : (
                                      <Bookmark className="h-3.5 w-3.5" aria-hidden="true" />
                                    )}
                                    <span>{isTracked ? 'Siguiendo' : 'Seguir'}</span>
                                  </button>
                                )}
                              </div>

                              <SignalDetailsPanel
                                signal={activeSignal}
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
        Spreads referidos al equipo local · Toca cualquier partido para ver detalles, bajas y Calc. MX.
      </p>
    </div>
  );
}
