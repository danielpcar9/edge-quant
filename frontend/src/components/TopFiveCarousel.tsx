import { useCallback, useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import {
  Bookmark,
  BookmarkCheck,
  Calculator,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Minus,
  Plus,
  ShieldCheck,
  TrendingUp,
  X,
} from 'lucide-react';
import type { ActiveSignal } from '../types';
import {
  buildTopFiveProofLines,
  computeProbabilityBridgeMetrics,
  formatCondensedPickHeadline,
  formatGapPp,
  getEdgeUnit,
  getShortTeamMascot,
  getSignalAxisValues,
  buildL10Series,
} from '../utils/signalSummary';
import { getTeamBranding } from '../utils/teamLogos';
import { formatGameSchedule } from '../utils/timeFormat';
import {
  formatMxn,
  getDefaultKellyUnitPreset,
  pickStorageId,
  roundMoney,
  roundUnits,
  type BankrollConfig,
  type TrackedPick,
} from '../utils/trackedPicks';
import { AnimatedNumber } from './AnimatedNumber';
import { DashedTeaserCard } from './DashedTeaserCard';
import { LineAxis } from './LineAxis';
import { MiniL10Bars } from './MiniL10Bars';
import { PillarDots } from './PillarDots';
import { ShareSignalButton } from './ShareSignalButton';
import { SignalDetailsPanel, type DetailTabId } from './SignalDetailsPanel';
import { MatchupLogos, TeamLogo } from './TeamLogo';

interface TopFiveCarouselProps {
  signals: ActiveSignal[];
  heading?: string;
  totalGamesCount: number;
  actionableCount: number;
  nowMs: number;
  lastUpdatedAt?: string | null;
  apiBaseUrl: string;
  staticMode?: boolean;
  trackedIds: Set<string>;
  trackedPicksById?: Map<string, TrackedPick>;
  bankroll: BankrollConfig;
  currentBankrollMxn?: number;
  oneUnitMxn?: number;
  onToggleTrack: (signal: ActiveSignal, chosenUnits?: number) => void;
  onUpdateTrackedUnits?: (signal: ActiveSignal, units: number) => void;
  hasActiveFilters?: boolean;
  onResetFilters?: () => void;
}

function formatUnitPresetLabel(units: number): string {
  const rounded = Math.round(units * 100) / 100;
  return `${rounded}u`;
}

export function TopFiveCarousel({
  signals,
  heading = 'TOP 5 DE HOY',
  totalGamesCount,
  actionableCount,
  nowMs,
  lastUpdatedAt = null,
  apiBaseUrl,
  staticMode = false,
  trackedIds,
  trackedPicksById,
  bankroll,
  currentBankrollMxn = 0,
  oneUnitMxn = 0,
  onToggleTrack,
  onUpdateTrackedUnits,
  hasActiveFilters = false,
  onResetFilters,
}: TopFiveCarouselProps) {
  const prefersReducedMotion = useReducedMotion();
  const trackRef = useRef<HTMLDivElement>(null);
  const slideRefs = useRef<(HTMLElement | null)[]>([]);
  const heroRectRef = useRef<DOMRect | null>(null);
  const lastSweepAtRef = useRef(0);
  const followPopTimerRef = useRef<number | null>(null);
  const scrollRafRef = useRef<number | null>(null);
  const scrollEndDebounceRef = useRef<number | null>(null);
  const userInteractedRef = useRef(false);
  const pendingIdxRef = useRef<number | null>(null);
  const lastAnnouncedIdxRef = useRef(0);

  const [activeIdx, setActiveIdx] = useState(0);
  const [liveStatus, setLiveStatus] = useState('');
  const [expandedSignalId, setExpandedSignalId] = useState<string | null>(null);
  const [expandedTab, setExpandedTab] = useState<DetailTabId>('resumen');
  const [expandedTabNonce, setExpandedTabNonce] = useState(0);
  const [hoverSweepCount, setHoverSweepCount] = useState(0);
  const [poppingFollowId, setPoppingFollowId] = useState<string | null>(null);
  const [unitDraftById, setUnitDraftById] = useState<Record<string, string>>({});

  const leadSignal = signals[0] ?? null;
  const leadId = leadSignal ? pickStorageId(leadSignal) : null;

  const [trackedLead, setTrackedLead] = useState<{
    current: string | null;
    hadPrevious: boolean;
  }>({ current: leadId, hadPrevious: false });
  if (trackedLead.current !== leadId) {
    setTrackedLead({
      current: leadId,
      hadPrevious: trackedLead.current !== null || trackedLead.hadPrevious,
    });
  }
  const isLeadChanged = trackedLead.hadPrevious;

  const expandedSignal =
    signals.find((s) => pickStorageId(s) === expandedSignalId) ?? null;

  useEffect(() => {
    if (!leadId || prefersReducedMotion) return;
    lastSweepAtRef.current = Date.now();
  }, [leadId, prefersReducedMotion]);

  useEffect(() => {
    return () => {
      if (followPopTimerRef.current !== null) {
        window.clearTimeout(followPopTimerRef.current);
      }
      if (scrollRafRef.current !== null) {
        window.cancelAnimationFrame(scrollRafRef.current);
      }
      if (scrollEndDebounceRef.current !== null) {
        window.clearTimeout(scrollEndDebounceRef.current);
      }
    };
  }, []);

  useEffect(() => {
    const el = slideRefs.current[0];
    if (!el || typeof ResizeObserver === 'undefined') return;
    const updateRect = () => {
      heroRectRef.current = el.getBoundingClientRect();
    };
    updateRect();
    const ro = new ResizeObserver(updateRect);
    ro.observe(el);
    window.addEventListener('scroll', updateRect, { passive: true });
    return () => {
      ro.disconnect();
      window.removeEventListener('scroll', updateRect);
    };
  }, [leadId, signals.length]);

  const computeNearestSlideIdx = useCallback((): number => {
    const track = trackRef.current;
    if (!track || signals.length === 0) return 0;
    const trackRect = track.getBoundingClientRect();
    const trackCenter = trackRect.left + trackRect.width / 2;
    let bestIdx = 0;
    let bestDist = Number.POSITIVE_INFINITY;
    for (let i = 0; i < signals.length; i += 1) {
      const slide = slideRefs.current[i];
      if (!slide) continue;
      const r = slide.getBoundingClientRect();
      const center = r.left + r.width / 2;
      const dist = Math.abs(center - trackCenter);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = i;
      }
    }
    return bestIdx;
  }, [signals.length]);

  useEffect(() => {
    const track = trackRef.current;
    if (!track || signals.length <= 1) return;
    const supportsScrollEnd = 'onscrollend' in track;

    const handleSettled = () => {
      pendingIdxRef.current = null;
      const idx = computeNearestSlideIdx();
      setActiveIdx(idx);
      if (userInteractedRef.current && idx !== lastAnnouncedIdxRef.current) {
        lastAnnouncedIdxRef.current = idx;
        setLiveStatus(`Jugada ${idx + 1} de ${signals.length}`);
      }
    };

    const onScroll = () => {
      userInteractedRef.current = true;
      if (pendingIdxRef.current === null) {
        if (scrollRafRef.current !== null) {
          window.cancelAnimationFrame(scrollRafRef.current);
        }
        scrollRafRef.current = window.requestAnimationFrame(() => {
          scrollRafRef.current = null;
          const nearest = computeNearestSlideIdx();
          setActiveIdx((prev) => (prev === nearest ? prev : nearest));
        });
      }
      if (!supportsScrollEnd) {
        if (scrollEndDebounceRef.current !== null) {
          window.clearTimeout(scrollEndDebounceRef.current);
        }
        scrollEndDebounceRef.current = window.setTimeout(handleSettled, 130);
      }
    };

    track.addEventListener('scroll', onScroll, { passive: true });
    if (supportsScrollEnd) {
      track.addEventListener('scrollend', handleSettled);
    }
    return () => {
      track.removeEventListener('scroll', onScroll);
      if (supportsScrollEnd) {
        track.removeEventListener('scrollend', handleSettled);
      }
    };
  }, [computeNearestSlideIdx, signals.length]);

  const scrollToSlide = (targetIdx: number) => {
    const track = trackRef.current;
    const slide = slideRefs.current[targetIdx];
    if (!track || !slide) return;
    userInteractedRef.current = true;
    pendingIdxRef.current = targetIdx;
    setActiveIdx(targetIdx);
    lastAnnouncedIdxRef.current = targetIdx;
    setLiveStatus(`Jugada ${targetIdx + 1} de ${signals.length}`);

    const trackRect = track.getBoundingClientRect();
    const slideRect = slide.getBoundingClientRect();
    const targetLeft =
      track.scrollLeft +
      (slideRect.left - trackRect.left) -
      (trackRect.width - slideRect.width) / 2;

    track.scrollTo({
      left: Math.max(0, targetLeft),
      behavior: prefersReducedMotion ? 'auto' : 'smooth',
    });
  };

  const handlePrev = () => {
    if (signals.length <= 1) return;
    const current = pendingIdxRef.current ?? activeIdx;
    const next = current <= 0 ? signals.length - 1 : current - 1;
    scrollToSlide(next);
  };

  const handleNext = () => {
    if (signals.length <= 1) return;
    const current = pendingIdxRef.current ?? activeIdx;
    const next = current >= signals.length - 1 ? 0 : current + 1;
    scrollToSlide(next);
  };

  const handleLeadPointerEnter = (e: React.PointerEvent<HTMLElement>) => {
    if (e.pointerType !== 'mouse' || prefersReducedMotion) return;
    const now = Date.now();
    if (now - lastSweepAtRef.current > 650) {
      lastSweepAtRef.current = now;
      setHoverSweepCount((c) => c + 1);
    }
  };

  const handleLeadPointerMove = (e: React.PointerEvent<HTMLElement>) => {
    if (e.pointerType !== 'mouse') return;
    const el = slideRefs.current[0];
    if (!el) return;
    const rect = heroRectRef.current ?? el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = ((e.clientX - rect.left) / rect.width) * 100;
    const y = ((e.clientY - rect.top) / rect.height) * 100;
    el.style.setProperty('--mouse-x', `${x.toFixed(1)}%`);
    el.style.setProperty('--mouse-y', `${y.toFixed(1)}%`);
  };

  const handleFollowClick = (signal: ActiveSignal, chosenUnits: number) => {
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
    onToggleTrack(signal, chosenUnits);
  };

  return (
    <section
      aria-roledescription="carousel"
      aria-label="Top 5 jugadas de hoy"
      className="space-y-3"
    >
      {/* Header: Condensed title + honest counts + desktop carousel controls */}
      <div className="flex flex-wrap items-end justify-between gap-2">
        <div>
          <h2 className="font-display-condensed text-display font-extrabold text-[#F8FAFC]">
            {heading}
          </h2>
          <p className="mono-nums mt-0.5 text-small text-[#8B9BB8]">
            {totalGamesCount} {totalGamesCount === 1 ? 'partido' : 'partidos'} ·{' '}
            <strong className={actionableCount > 0 ? 'text-[#C8F135]' : 'text-[#CBD5E1]'}>
              {actionableCount} {actionableCount === 1 ? 'accionable' : 'accionables'}
            </strong>
          </p>
        </div>

        {signals.length > 1 && (
          <div className="hidden items-center gap-1.5 sm:inline-flex">
            <button
              type="button"
              onClick={handlePrev}
              aria-label="Jugada anterior del Top 5"
              className="inline-flex h-10 w-10 items-center justify-center rounded-full border border-white/[0.14] bg-[#10192E] text-[#CBD5E1] transition-colors hover:border-white/30 hover:text-[#F8FAFC]"
            >
              <ChevronLeft className="h-4 w-4" aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={handleNext}
              aria-label="Siguiente jugada del Top 5"
              className="inline-flex h-10 w-10 items-center justify-center rounded-full border border-white/[0.14] bg-[#10192E] text-[#CBD5E1] transition-colors hover:border-white/30 hover:text-[#F8FAFC]"
            >
              <ChevronRight className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        )}
      </div>

      {signals.length === 0 ? (
        <DashedTeaserCard
          previewVariant="top5"
          eyebrow="Top 5 · Filtro actual"
          title="Hoy no hay pick en este filtro. No apostar también es resultado."
          description="No hay jugadas PICK ni VALOR activas en esta combinación de liga, periodo y día."
          compact
          primaryAction={
            hasActiveFilters && onResetFilters
              ? {
                  label: 'Ver todas las ligas y días',
                  onClick: onResetFilters,
                  variant: 'primary',
                }
              : undefined
          }
        />
      ) : (
        <>
          <div
            ref={trackRef}
            tabIndex={0}
            role="group"
            aria-label="Tarjetas del Top 5"
            className="top5-carousel-track -mx-1 px-1 py-0.5"
          >
            {signals.map((signal, idx) => {
              const id = pickStorageId(signal);
              const isLeadPick = idx === 0 && signal.verdict === 'PICK';
              const isPick = signal.verdict === 'PICK';
              const isTracked = trackedIds.has(id);
              const isExpanded = expandedSignalId === id;
              const isSpreadOrMl =
                signal.market === 'spreads' ||
                signal.market === 'spreads_1h' ||
                signal.market === 'moneyline';
              const sched = formatGameSchedule(signal.commence_time, nowMs);
              const kellyDefault = getDefaultKellyUnitPreset(
                signal,
                bankroll,
                currentBankrollMxn,
                oneUnitMxn
              );
              const kellyUnitsVal = roundUnits(
                kellyDefault.kellyRawUnits > 0 ? kellyDefault.kellyRawUnits : 0.5
              );
              const trackedPick = trackedPicksById?.get(id);
              const fallbackUnits =
                isTracked && trackedPick ? roundUnits(trackedPick.stake_units) : kellyUnitsVal;
              const rawDraft = unitDraftById[id];
              const parsedDraft =
                rawDraft !== undefined ? Number.parseFloat(rawDraft.replace(',', '.')) : Number.NaN;
              const hasValidDraft =
                rawDraft !== undefined && Number.isFinite(parsedDraft) && parsedDraft > 0;
              const chosenUnits = hasValidDraft ? roundUnits(parsedDraft) : fallbackUnits;
              const inputDisplayVal = rawDraft !== undefined ? rawDraft : String(fallbackUnits);
              const differsFromKelly = Math.abs(chosenUnits - kellyUnitsVal) >= 0.01;
              const stakeStr = formatUnitPresetLabel(chosenUnits);
              const stakeMxnPreview =
                !hasValidDraft && isTracked && trackedPick && typeof trackedPick.risk_mxn === 'number'
                  ? trackedPick.risk_mxn
                  : oneUnitMxn > 0
                    ? roundMoney(oneUnitMxn * chosenUnits)
                    : 0;
              const ctaStakeLabel =
                stakeMxnPreview > 0
                  ? `${stakeStr} (${formatMxn(stakeMxnPreview)})`
                  : stakeStr;

              const commitUnitsValue = (nextVal: number) => {
                const clamped = roundUnits(Math.min(100, Math.max(0.05, nextVal)));
                setUnitDraftById((prev) => ({ ...prev, [id]: String(clamped) }));
                if (isTracked && onUpdateTrackedUnits) {
                  onUpdateTrackedUnits(signal, clamped);
                }
              };
              const headline = formatCondensedPickHeadline(signal);
              const edgeUnit = getEdgeUnit(signal);
              const axis = getSignalAxisValues(signal);
              // Keep ONLY non-model insight bullets (RLM / Sharp / Injury / Goalie) so we never repeat prob/edge!
              const contextProof =
                buildTopFiveProofLines(signal).find((p) => p.kind !== 'model') ?? null;
              const probBridge = computeProbabilityBridgeMetrics({
                modelProbPct: signal.cover_prob_pct,
                impliedProbPct: signal.implied_prob_pct,
                pushProbPct: signal.push_prob_pct,
                sideOdds: signal.side_odds,
              });
              const rlmConfirms =
                signal.rlm_detected &&
                signal.rlm_side !== null &&
                signal.rlm_side === signal.side_key;
              const sharpConfirms =
                signal.sharp_money_detected &&
                signal.sharp_side !== null &&
                signal.sharp_side === signal.side_key;
              const confluenceSubLabel =
                rlmConfirms && sharpConfirms
                  ? 'RLM + Sharp'
                  : rlmConfirms
                    ? 'RLM a favor'
                    : sharpConfirms
                      ? 'Dinero Sharp'
                      : `${signal.confluence_score}/3 pilares`;
              const awayAbbr =
                getTeamBranding(signal.sport, signal.away_team)?.abbr ??
                getShortTeamMascot(signal.away_team).slice(0, 3).toUpperCase();
              const homeAbbr =
                getTeamBranding(signal.sport, signal.home_team)?.abbr ??
                getShortTeamMascot(signal.home_team).slice(0, 3).toUpperCase();
              const hasL10 = (buildL10Series(signal)?.bars.length ?? 0) >= 3;
              const awayColor =
                getTeamBranding(signal.sport, signal.away_team)?.color ?? '#38BDF8';
              const homeColor =
                getTeamBranding(signal.sport, signal.home_team)?.color ?? '#C8F135';
              const cardContent = (
                <>
                  {/* Dual-team subtle ambient glow on #1 featured card */}
                  {isLeadPick && (
                    <>
                      <div
                        aria-hidden="true"
                        className="pointer-events-none absolute inset-0 -z-10 opacity-90"
                        style={{
                          backgroundImage: `radial-gradient(ellipse 52% 65% at 6% 0%, ${awayColor}26, transparent 70%), radial-gradient(ellipse 52% 65% at 94% 0%, ${homeColor}26, transparent 70%)`,
                        }}
                      />
                      <div className="hero-spotlight-ring" aria-hidden="true" />
                      {!prefersReducedMotion && leadId && (
                        <div
                          key={`${leadId}-${hoverSweepCount}`}
                          className="hero-light-sweep hero-light-sweep-run"
                          aria-hidden="true"
                        />
                      )}
                    </>
                  )}

                  {/* Top row: Logo + Matchup + Badges + Rank # */}
                  <div className="flex items-start justify-between gap-2.5">
                    <div className="flex min-w-0 items-center gap-2.5">
                      {isSpreadOrMl ? (
                        <TeamLogo
                          sport={signal.sport}
                          team={signal.recommended_team}
                          size={38}
                          priority={idx === 0 ? 'high' : undefined}
                        />
                      ) : (
                        <MatchupLogos
                          sport={signal.sport}
                          awayTeam={signal.away_team}
                          homeTeam={signal.home_team}
                          size={30}
                          priority={idx === 0 ? 'high' : undefined}
                        />
                      )}
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span
                            className={`rounded-full px-2 py-0.5 text-caption font-bold whitespace-nowrap ${
                              isPick
                                ? 'bg-[#C8F135] text-[#080C18]'
                                : 'border border-amber-300/45 bg-amber-400/14 text-amber-200'
                            }`}
                          >
                            {isPick ? (
                              idx === 0 ? (
                                <>
                                  Pick<span className="hidden sm:inline"> destacado</span>
                                </>
                              ) : (
                                'Pick'
                              )
                            ) : (
                              'Valor'
                            )}
                          </span>
                          <span className="mono-nums rounded-full border border-white/[0.14] bg-white/[0.04] px-2 py-0.5 text-caption font-semibold whitespace-nowrap text-[#CBD5E1]">
                            {signal.sport} · {headline.marketBadge}
                          </span>
                          {sched.relativeDay !== 'today' && (
                            <span
                              className={`mono-nums rounded-full border px-2 py-0.5 text-caption font-semibold whitespace-nowrap ${
                                sched.relativeDay === 'tomorrow'
                                  ? 'border-[#8B5CF6]/45 bg-[#8B5CF6]/18 text-[#DDD6FE]'
                                  : 'border-white/15 bg-white/[0.05] text-[#CBD5E1]'
                              }`}
                            >
                              {sched.dayTag}
                            </span>
                          )}
                        </div>
                        <p className="mono-nums mt-1 truncate text-caption text-[#8B9BB8]">
                          <span className="sm:hidden">
                            {awayAbbr} @ {homeAbbr} ·{' '}
                            <span className={sched.isLive ? 'font-semibold text-amber-200' : ''}>
                              {sched.isLive ? sched.countdownLabel : sched.timeLabel}
                            </span>
                          </span>
                          <span className="hidden sm:inline">
                            {signal.away_team} @ {signal.home_team} ·{' '}
                            <span className={sched.isLive ? 'font-semibold text-amber-200' : ''}>
                              {sched.fullLabel}
                            </span>
                          </span>
                        </p>
                      </div>
                    </div>

                    <span
                      aria-hidden="true"
                      className="font-display-condensed shrink-0 text-display font-extrabold text-[#8B9BB8]/60"
                    >
                      {idx + 1}
                    </span>
                  </div>

                  {/* Condensed bi-color sportsbook pick headline */}
                  <h3 className="font-display-condensed mt-1.5 text-display sm:mt-2 font-extrabold">
                    <span className={isPick ? 'text-[#C8F135]' : 'text-teal-300'}>
                      {headline.accent}
                    </span>{' '}
                    <span className="text-[#F8FAFC]">{headline.suffix}</span>
                  </h3>

                  {/* Single non-redundant 3-cell Decision Strip (Prob. Modelo · EV+ · Señales) */}
                  <div className="mt-1.5 grid grid-cols-3 gap-1.5 sm:mt-2 sm:gap-2">
                    <div className="navy-inset min-w-0 rounded-xl px-2 py-1 sm:px-2.5 sm:py-2">
                      <p className="text-caption font-medium text-[#8B9BB8] whitespace-nowrap">
                        Prob.<span className="hidden sm:inline"> modelo</span>
                      </p>
                      <p className="num mt-0.5 truncate text-small font-bold text-[#F8FAFC] sm:text-body">
                        {signal.cover_prob_pct.toFixed(1)}%
                      </p>
                      <p className="mono-nums mt-0.5 truncate text-caption text-[#8B9BB8]">
                        {formatGapPp(probBridge.gapPp)}
                        <span className="hidden sm:inline"> vs imp.</span>
                      </p>
                    </div>

                    <div className="navy-inset min-w-0 rounded-xl px-2 py-1 sm:px-2.5 sm:py-2">
                      <p className="text-caption font-medium text-[#8B9BB8]">Valor EV+</p>
                      <p
                        className={`num mt-0.5 truncate text-small font-bold sm:text-body ${
                          signal.ev_pct > 0
                            ? 'text-[#C8F135]'
                            : signal.ev_pct < 0
                              ? 'text-rose-400'
                              : 'text-[#F8FAFC]'
                        }`}
                      >
                        {idx === 0 ? (
                          <AnimatedNumber
                            value={signal.ev_pct}
                            format={(v) =>
                              v >= 0 ? `+${v.toFixed(1)}%` : `−${Math.abs(v).toFixed(1)}%`
                            }
                            durationMs={220}
                          />
                        ) : signal.ev_pct >= 0 ? (
                          `+${signal.ev_pct.toFixed(1)}%`
                        ) : (
                          `−${Math.abs(signal.ev_pct).toFixed(1)}%`
                        )}
                      </p>
                      <p className="mono-nums mt-0.5 truncate text-caption text-[#8B9BB8]">
                        {signal.bookmaker}
                      </p>
                    </div>

                    <div className="navy-inset flex min-w-0 flex-col justify-between rounded-xl px-2 py-1 sm:px-2.5 sm:py-2">
                      <p className="text-caption font-medium text-[#8B9BB8]">Señales</p>
                      <div className="mt-0.5">
                        <PillarDots
                          pillars={signal.confluence_pillars}
                          score={signal.confluence_score}
                          compact
                          dense
                        />
                      </div>
                      <p className="mt-0.5 truncate text-caption text-[#CBD5E1]" title={confluenceSubLabel}>
                        {confluenceSubLabel}
                      </p>
                    </div>
                  </div>

                  {/* Visual 3-marker LineAxis (hideCallout avoids repeating edge/prob!) + MiniL10 */}
                  <div className="navy-inset mt-1.5 space-y-2 rounded-xl p-2 sm:mt-2 sm:p-3">
                    <LineAxis
                      compact
                      hideCallout
                      accentTone={isPick ? 'lime' : 'teal'}
                      openingLine={axis.openingVal}
                      currentLine={axis.currentVal}
                      modelLine={axis.modelVal}
                      edgePts={signal.stat_edge}
                      edgeUnit={edgeUnit}
                      bookmaker={signal.bookmaker}
                      market={signal.market}
                      sideLabel={signal.recommended_side}
                      handicapLine={
                        signal.sport === 'NHL' && signal.market === 'spreads'
                          ? signal.side_market_line
                          : null
                      }
                      openingOdds={signal.side_opening_odds ?? null}
                      currentOdds={signal.side_odds}
                    />
                    {/* Empty L10 teaser is desktop-only so the Seguir CTA clears the 360px bottom nav */}
                    <div
                      className={`border-t border-white/[0.08] pt-2 ${hasL10 ? '' : 'hidden sm:block'}`}
                    >
                      <MiniL10Bars signal={signal} compact />
                    </div>
                  </div>

                  {/* Single non-redundant context/market insight (only when RLM/Sharp/Injury exists) */}
                  {contextProof && (
                    <p className="mt-1.5 flex items-start gap-1.5 text-caption sm:mt-2 leading-snug text-[#CBD5E1]">
                      {contextProof.kind === 'market' ? (
                        <TrendingUp
                          className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#A78BFA]"
                          aria-hidden="true"
                        />
                      ) : (
                        <ShieldCheck
                          className="mt-0.5 h-3.5 w-3.5 shrink-0 text-teal-300"
                          aria-hidden="true"
                        />
                      )}
                      <span className="min-w-0 line-clamp-2">{contextProof.text}</span>
                    </p>
                  )}

                  {/* Free-entry unit input (Kelly default) + Seguir CTA + Detalles / Calc. MX */}
                  <div className="mt-1.5 space-y-2 sm:mt-2.5">
                    <div className="navy-inset flex flex-wrap items-center justify-between gap-2 rounded-xl px-2.5 py-1.5">
                      <div className="flex items-center gap-1.5">
                        <label
                          htmlFor={`top5-units-${id}`}
                          className="text-caption font-semibold text-[#8B9BB8]"
                        >
                          Unidades
                        </label>
                        <div className="inline-flex items-center rounded-lg border border-white/[0.14] bg-[#090A0D]/75">
                          <button
                            type="button"
                            onClick={() => commitUnitsValue(chosenUnits - 0.25)}
                            aria-label={`Restar 0.25 unidades a ${signal.recommended_side}`}
                            className="inline-flex h-9 w-8 items-center justify-center text-[#CBD5E1] transition-colors hover:text-[#C8F135]"
                          >
                            <Minus className="h-3.5 w-3.5" aria-hidden="true" />
                          </button>
                          <div className="relative flex items-center">
                            <input
                              id={`top5-units-${id}`}
                              type="number"
                              inputMode="decimal"
                              min="0.05"
                              max="100"
                              step="0.25"
                              aria-label={`Unidades a apostar en ${signal.recommended_side}`}
                              value={inputDisplayVal}
                              onChange={(e) => {
                                const raw = e.target.value;
                                setUnitDraftById((prev) => ({ ...prev, [id]: raw }));
                                const parsed = Number.parseFloat(raw.replace(',', '.'));
                                if (
                                  isTracked &&
                                  onUpdateTrackedUnits &&
                                  Number.isFinite(parsed) &&
                                  parsed > 0 &&
                                  parsed <= 100
                                ) {
                                  onUpdateTrackedUnits(signal, roundUnits(parsed));
                                }
                              }}
                              onBlur={() => {
                                const parsed = Number.parseFloat(inputDisplayVal.replace(',', '.'));
                                if (!Number.isFinite(parsed) || parsed <= 0) {
                                  setUnitDraftById((prev) => {
                                    const next = { ...prev };
                                    delete next[id];
                                    return next;
                                  });
                                } else {
                                  const clamped = roundUnits(Math.min(100, Math.max(0.05, parsed)));
                                  setUnitDraftById((prev) => ({ ...prev, [id]: String(clamped) }));
                                }
                              }}
                              className="num w-14 [appearance:textfield] bg-transparent py-1 pr-4 pl-1 text-center text-base font-bold text-[#F8FAFC] focus:outline-none sm:text-small [&::-webkit-inner-spin-button]:appearance-none [&::-webkit-outer-spin-button]:appearance-none"
                            />
                            <span
                              aria-hidden="true"
                              className="num pointer-events-none absolute right-1.5 text-caption font-semibold text-[#8B9BB8]"
                            >
                              u
                            </span>
                          </div>
                          <button
                            type="button"
                            onClick={() => commitUnitsValue(chosenUnits + 0.25)}
                            aria-label={`Sumar 0.25 unidades a ${signal.recommended_side}`}
                            className="inline-flex h-9 w-8 items-center justify-center text-[#CBD5E1] transition-colors hover:text-[#C8F135]"
                          >
                            <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                          </button>
                        </div>
                      </div>

                      {differsFromKelly ? (
                        <button
                          type="button"
                          onClick={() => commitUnitsValue(kellyUnitsVal)}
                          className="num inline-flex min-h-[34px] items-center rounded-full border border-[#C8F135]/40 bg-[#C8F135]/10 px-2.5 text-caption font-bold text-[#C8F135] transition-colors hover:bg-[#C8F135]/20"
                        >
                          Usar Kelly ({formatUnitPresetLabel(kellyUnitsVal)})
                        </button>
                      ) : (
                        <span className="text-caption text-[#8B9BB8]">
                          Kelly:{' '}
                          <strong className="num text-[#C8F135]">
                            {formatUnitPresetLabel(kellyUnitsVal)}
                          </strong>
                        </span>
                      )}
                    </div>
                    <button
                      type="button"
                      onClick={() => handleFollowClick(signal, chosenUnits)}
                      aria-pressed={isTracked}
                      className={`btn-overshoot mono-nums inline-flex min-h-[44px] w-full items-center justify-center gap-1.5 rounded-xl px-3.5 py-2 text-small font-bold transition-colors ${
                        poppingFollowId === id ? 'btn-overshoot-pop' : ''
                      } ${
                        isTracked
                          ? 'border border-[#C8F135]/60 bg-[#C8F135]/15 text-[#C8F135]'
                          : isLeadPick
                            ? 'cta-close-shadow bg-[#C8F135] text-[#080C18] hover:opacity-90'
                            : 'top5-cta-secondary'
                      }`}
                    >
                      <motion.span
                        key={isTracked ? 'tracked' : 'untracked'}
                        initial={prefersReducedMotion ? false : { scale: 0.75 }}
                        animate={{ scale: 1 }}
                        transition={
                          prefersReducedMotion
                            ? { duration: 0 }
                            : { type: 'spring', stiffness: 460, damping: 22 }
                        }
                        className="inline-flex items-center"
                      >
                        {isTracked ? (
                          <BookmarkCheck className="h-4 w-4 shrink-0" aria-hidden="true" />
                        ) : (
                          <Bookmark className="h-4 w-4 shrink-0" aria-hidden="true" />
                        )}
                      </motion.span>
                      <span className="truncate">
                        {isTracked ? `Siguiendo · ${ctaStakeLabel}` : `Seguir · ${ctaStakeLabel}`}
                      </span>
                    </button>

                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => {
                          if (isExpanded && expandedTab === 'resumen') {
                            setExpandedSignalId(null);
                          } else {
                            setExpandedSignalId(id);
                            setExpandedTab('resumen');
                            setExpandedTabNonce((n) => n + 1);
                          }
                        }}
                        aria-expanded={isExpanded && expandedTab === 'resumen'}
                        className={`inline-flex min-h-[44px] flex-1 items-center justify-center gap-1 rounded-xl border px-2.5 py-1.5 text-small font-semibold transition-colors ${
                          isExpanded && expandedTab !== 'calc'
                            ? 'border-[#C8F135]/55 bg-[#C8F135]/12 text-[#C8F135]'
                            : 'border-white/[0.14] bg-white/[0.04] text-[#CBD5E1] hover:border-white/25 hover:text-[#F8FAFC]'
                        }`}
                      >
                        <span>{isExpanded && expandedTab !== 'calc' ? 'Ocultar' : 'Detalles'}</span>
                        <ChevronDown
                          className={`h-3.5 w-3.5 transition-transform ${
                            isExpanded && expandedTab !== 'calc' ? 'rotate-180' : ''
                          }`}
                          aria-hidden="true"
                        />
                      </button>

                      <button
                        type="button"
                        onClick={() => {
                          if (isExpanded && expandedTab === 'calc') {
                            setExpandedSignalId(null);
                          } else {
                            setExpandedSignalId(id);
                            setExpandedTab('calc');
                            setExpandedTabNonce((n) => n + 1);
                          }
                        }}
                        aria-expanded={isExpanded && expandedTab === 'calc'}
                        className={`mono-nums inline-flex min-h-[44px] items-center justify-center gap-1 rounded-xl border px-3 py-1.5 text-small font-semibold transition-colors ${
                          isExpanded && expandedTab === 'calc'
                            ? 'border-[#C8F135]/55 bg-[#C8F135]/12 text-[#C8F135]'
                            : 'border-white/[0.14] bg-white/[0.04] text-[#CBD5E1] hover:border-[#C8F135]/45 hover:text-[#C8F135]'
                        }`}
                      >
                        <Calculator className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                        <span className="whitespace-nowrap">Calc. MX</span>
                      </button>

                      <ShareSignalButton signal={signal} compact iconOnlyMobile rank={idx + 1} />
                    </div>
                  </div>
                </>
              );

              if (idx === 0) {
                return (
                  <motion.article
                    key={id}
                    ref={(el) => {
                      slideRefs.current[idx] = el;
                    }}
                    role="group"
                    aria-roledescription="slide"
                    aria-label={`${idx + 1} de ${signals.length}: ${signal.recommended_side}`}
                    onPointerEnter={isLeadPick ? handleLeadPointerEnter : undefined}
                    onPointerMove={isLeadPick ? handleLeadPointerMove : undefined}
                    initial={
                      isLeadChanged && !prefersReducedMotion
                        ? { opacity: 0, y: 6, scale: 0.985 }
                        : false
                    }
                    animate={{ opacity: 1, y: 0, scale: 1 }}
                    transition={
                      prefersReducedMotion
                        ? { duration: 0 }
                        : { duration: 0.22, ease: [0.22, 1, 0.36, 1] }
                    }
                    className={`top5-slide elevated-card elevated-card-lift relative flex flex-col justify-between overflow-hidden rounded-2xl px-3.5 pt-3 pb-3.5 sm:p-4 ${
                      isLeadPick
                        ? 'elevated-card-close hero-spotlight-card ring-1 ring-[#C8F135]/35'
                        : isPick
                          ? 'ring-1 ring-[#C8F135]/30'
                          : ''
                    }`}
                  >
                    {cardContent}
                  </motion.article>
                );
              }

              return (
                <article
                  key={id}
                  ref={(el) => {
                    slideRefs.current[idx] = el;
                  }}
                  role="group"
                  aria-roledescription="slide"
                  aria-label={`${idx + 1} de ${signals.length}: ${signal.recommended_side}`}
                  className={`top5-slide elevated-card elevated-card-lift relative flex flex-col justify-between overflow-hidden rounded-2xl px-3.5 pt-3 pb-3.5 sm:p-4 ${
                    isPick ? 'ring-1 ring-[#C8F135]/28' : ''
                  }`}
                >
                  {cardContent}
                </article>
              );
            })}
          </div>

          <p className="visually-hidden" role="status" aria-live="polite">
            {liveStatus}
          </p>

          {/* Accessible pagination dots (>= 24x24px target size, width + color affordance) */}
          {signals.length > 1 && (
            <nav
              aria-label="Seleccionar jugada del Top 5"
              className="flex items-center justify-center gap-1"
            >
              {signals.map((sig, i) => {
                const isActive = activeIdx === i;
                return (
                  <button
                    key={pickStorageId(sig)}
                    type="button"
                    onClick={() => scrollToSlide(i)}
                    aria-current={isActive ? 'true' : undefined}
                    aria-label={`Ir a jugada ${i + 1} de ${signals.length}: ${sig.recommended_side}`}
                    className="top5-dot-btn"
                  >
                    <span className="top5-dot-indicator" aria-hidden="true" />
                  </button>
                );
              })}
            </nav>
          )}

          {/* Full-width expanded Details / Calc. MX panel (Fast closing: 220ms ease-out open, 110ms ease-in close) */}
          <AnimatePresence initial={false}>
            {expandedSignal && (
              <motion.div
                key={`top5-details-${pickStorageId(expandedSignal)}`}
                initial={prefersReducedMotion ? false : { opacity: 0, height: 0 }}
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
                <div className="elevated-card rounded-2xl p-3.5 sm:p-5">
                  <div className="mb-2 flex items-center justify-between gap-2 border-b border-white/[0.08] pb-2">
                    <p className="mono-nums text-small font-semibold text-[#F8FAFC]">
                      Detalles · {expandedSignal.recommended_side}{' '}
                      <span className="font-normal text-[#8B9BB8]">
                        ({expandedSignal.away_team} @ {expandedSignal.home_team})
                      </span>
                    </p>
                    <button
                      type="button"
                      onClick={() => setExpandedSignalId(null)}
                      aria-label="Cerrar panel de detalles"
                      className="inline-flex min-h-[44px] items-center gap-1 rounded-full border border-white/[0.14] px-2.5 text-small font-medium text-[#CBD5E1] hover:text-[#F8FAFC]"
                    >
                      <X className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Cerrar</span>
                    </button>
                  </div>
                  <SignalDetailsPanel
                    signal={expandedSignal}
                    apiBaseUrl={apiBaseUrl}
                    staticMode={staticMode}
                    nowMs={nowMs}
                    lastUpdatedAt={lastUpdatedAt}
                    initialTab={expandedTab}
                    tabRequestNonce={expandedTabNonce}
                  />
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </>
      )}
    </section>
  );
}
