import { useCallback, useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  X,
} from 'lucide-react';
import type { ActiveSignal } from '../types';
import { useRubberBand } from '../hooks/useRubberBand';
import { useEdgeFade } from '../hooks/useEdgeFade';
import { primeSuccessPulse } from '../utils/motionFrequency';
import { EASE_STANDARD, PANEL_CLOSE_S, PANEL_OPEN_S } from '../utils/motion';
import {
  pickStorageId,
  type BankrollConfig,
  type TrackedPick,
} from '../utils/trackedPicks';
import { DashedTeaserCard } from './DashedTeaserCard';
import { ShareSignalButton } from './ShareSignalButton';
import { SignalDetailsPanel, type DetailTabId } from './SignalDetailsPanel';
import { TopFiveCard } from './TopFiveCard';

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
  /** True while the first signals export is still loading: show skeletons, never zeros or the empty state. */
  loading?: boolean;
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
  loading = false,
}: TopFiveCarouselProps) {
  const prefersReducedMotion = useReducedMotion();
  const trackRef = useRef<HTMLDivElement>(null);
  useRubberBand(trackRef, { axis: 'x' });
  useEdgeFade(trackRef, [signals.length]);
  const slideRefs = useRef<(HTMLElement | null)[]>([]);
  const detailsPanelRef = useRef<HTMLDivElement>(null);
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
  const [expandedTab, setExpandedTab] = useState<DetailTabId>('lectura');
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
    if (!expandedSignal || typeof document === 'undefined') return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setExpandedSignalId(null);
      }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => document.removeEventListener('keydown', onKeyDown);
  }, [expandedSignal]);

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
      primeSuccessPulse('follow');
      setPoppingFollowId(id);
      followPopTimerRef.current = window.setTimeout(() => {
        setPoppingFollowId(null);
        followPopTimerRef.current = null;
      }, 340);
    }
    // Optimista: el estado local cambia en este mismo tick; el sync con Firebase va después.
    onToggleTrack(signal, chosenUnits);
  };

  return (
    <section
      aria-roledescription="carousel"
      aria-label="Top 5 jugadas de hoy"
      className="space-y-3"
    >
      {/* Header: Condensed title + honest counts + desktop carousel controls */}
      <div className="stage-dimmable flex flex-wrap items-end justify-between gap-2">
        <div>
          <h2 className="font-display-condensed text-display font-extrabold text-[#F8FAFC]">
            {heading}
          </h2>
          {loading ? (
            <p className="mt-0.5 text-small text-[#8B9BB8]">
              <span className="visually-hidden">Cargando partidos</span>
              <span aria-hidden="true" className="skeleton-line inline-block h-3 w-40 rounded-full align-middle" />
            </p>
          ) : (
            <p className="mono-nums mt-0.5 text-small text-[#8B9BB8]">
              {totalGamesCount} {totalGamesCount === 1 ? 'partido' : 'partidos'} ·{' '}
              <strong className={actionableCount > 0 ? 'text-[#C8F135]' : 'text-[#CBD5E1]'}>
                {actionableCount} {actionableCount === 1 ? 'accionable' : 'accionables'}
              </strong>
            </p>
          )}
        </div>

        {signals.length > 1 && (
          <div className="hidden items-center gap-1.5 sm:inline-flex">
            <button
              type="button"
              onClick={handlePrev}
              aria-label="Jugada anterior del Top 5"
              className="inline-flex h-11 w-11 items-center justify-center rounded-full border border-white/[0.14] bg-[#10192E] text-[#CBD5E1] transition-colors hover:border-white/30 hover:text-[#F8FAFC]"
            >
              <ChevronLeft className="h-4 w-4" aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={handleNext}
              aria-label="Siguiente jugada del Top 5"
              className="inline-flex h-11 w-11 items-center justify-center rounded-full border border-white/[0.14] bg-[#10192E] text-[#CBD5E1] transition-colors hover:border-white/30 hover:text-[#F8FAFC]"
            >
              <ChevronRight className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        )}
      </div>

      {loading && signals.length === 0 ? (
        <div
          role="status"
          aria-label="Cargando el Top 5"
          className="elevated-card cc-1 h-[26rem] animate-pulse rounded-[var(--cc-r)] sm:h-[30rem]"
        />
      ) : signals.length === 0 ? (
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
            data-count={signals.length}
            className="top5-carousel-track edge-fade -mx-1 px-1 py-0.5"
            onFocus={(e) => {
              // Foco visible: si el control enfocado vive en una tarjeta cortada, trae
              // esa tarjeta completa a la vista (scroll-snap no lo hace por sí solo).
              const slide = (e.target as HTMLElement).closest<HTMLElement>('.top5-slide');
              const track = trackRef.current;
              if (!slide || !track) return;
              const sr = slide.getBoundingClientRect();
              const tr = track.getBoundingClientRect();
              if (sr.left < tr.left - 1 || sr.right > tr.right + 1) {
                track.scrollTo({
                  left: track.scrollLeft + (sr.left - tr.left) - 4,
                  behavior: prefersReducedMotion ? 'auto' : 'smooth',
                });
              }
            }}
          >
            {signals.map((signal, idx) => {
              const id = pickStorageId(signal);
              const isExpanded = expandedSignalId === id;

              return (
                <TopFiveCard
                  key={id}
                  signal={signal}
                  rank={idx + 1}
                  totalSlides={signals.length}
                  nowMs={nowMs}
                  trackedIds={trackedIds}
                  trackedPicksById={trackedPicksById}
                  bankroll={bankroll}
                  currentBankrollMxn={currentBankrollMxn}
                  oneUnitMxn={oneUnitMxn}
                  unitDraft={unitDraftById[id]}
                  onUnitDraftChange={(raw) => {
                    setUnitDraftById((prev) => ({ ...prev, [id]: raw }));
                  }}
                  onUnitDraftBlur={(clampedOrNull) => {
                    if (clampedOrNull === null) {
                      setUnitDraftById((prev) => {
                        const next = { ...prev };
                        delete next[id];
                        return next;
                      });
                    } else {
                      setUnitDraftById((prev) => ({ ...prev, [id]: String(clampedOrNull) }));
                    }
                  }}
                  onCommitUnits={(nextVal) => {
                    setUnitDraftById((prev) => ({ ...prev, [id]: String(nextVal) }));
                    if (trackedIds.has(id) && onUpdateTrackedUnits) {
                      onUpdateTrackedUnits(signal, nextVal);
                    }
                  }}
                  onFollowClick={handleFollowClick}
                  onUpdateTrackedUnits={onUpdateTrackedUnits}
                  isPoppingFollow={poppingFollowId === id}
                  isLead={idx === 0}
                  isLeadChanged={isLeadChanged}
                  hoverSweepCount={hoverSweepCount}
                  onLeadPointerEnter={handleLeadPointerEnter}
                  onLeadPointerMove={handleLeadPointerMove}
                  cardRef={(el) => {
                    slideRefs.current[idx] = el;
                  }}
                  utilityActions={
                    <>
                      <button
                        type="button"
                        onClick={() => {
                          if (isExpanded) {
                            setExpandedSignalId(null);
                          } else {
                            setExpandedSignalId(id);
                            setExpandedTab('lectura');
                            setExpandedTabNonce((n) => n + 1);
                          }
                        }}
                        aria-expanded={isExpanded}
                        data-details-toggle=""
                        className={`inline-flex min-h-[44px] flex-1 items-center justify-center gap-1 rounded-xl border px-2.5 py-1.5 text-small font-semibold transition-colors ${
                          isExpanded
                            ? 'border-[#C8F135]/55 bg-[#C8F135]/12 text-[#C8F135]'
                            : 'border-white/[0.14] bg-white/[0.04] text-[#CBD5E1] hover:border-white/25 hover:text-[#F8FAFC]'
                        }`}
                      >
                        <span>{isExpanded ? 'Ocultar detalles' : 'Ver detalles'}</span>
                        <ChevronDown
                          className={`h-3.5 w-3.5 transition-transform ${
                            isExpanded ? 'rotate-180' : ''
                          }`}
                          aria-hidden="true"
                        />
                      </button>

                      <ShareSignalButton
                        signal={signal}
                        compact
                        iconOnlyMobile
                        rank={idx + 1}
                        getCardNode={() => slideRefs.current[idx]}
                      />
                    </>
                  }
                />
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
              className="stage-dimmable flex items-center justify-center gap-1"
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
                className="stage-focus scroll-mt-20 overflow-hidden md:scroll-mt-40"
                onAnimationComplete={(def) => {
                  // Figura-fondo: si el detalle abre fuera de la vista, se trae a ella.
                  if (typeof def !== 'object' || def === null || !('height' in def)) return;
                  if ((def as { height?: unknown }).height !== 'auto') return;
                  const el = detailsPanelRef.current;
                  if (!el) return;
                  const top = el.getBoundingClientRect().top;
                  if (top > window.innerHeight * 0.6) {
                    el.scrollIntoView({ block: 'start', behavior: prefersReducedMotion ? 'auto' : 'smooth' });
                  }
                }}
                ref={detailsPanelRef}
              >
                <div className="mi-reveal elevated-card cc-1 cc-detail">
                  <div className="mb-2 flex items-start justify-between gap-2 border-b border-white/[0.08] pb-2">
                    <p className="mono-nums min-w-0 flex-1 pt-[13px] text-small font-semibold text-[#F8FAFC]">
                      Detalles · {expandedSignal.recommended_side}{' '}
                      <span className="font-normal text-[#8B9BB8]">
                        ({expandedSignal.away_team} @ {expandedSignal.home_team})
                      </span>
                    </p>
                    <button
                      type="button"
                      onClick={() => setExpandedSignalId(null)}
                      aria-label="Cerrar panel de detalles"
                      className="inline-flex min-h-[44px] shrink-0 items-center gap-1 whitespace-nowrap rounded-full border border-white/[0.14] px-2.5 text-small font-medium text-[#CBD5E1] hover:text-[#F8FAFC]"
                    >
                      <X className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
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
                    trackedIds={trackedIds}
                    onToggleTrack={onToggleTrack}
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
