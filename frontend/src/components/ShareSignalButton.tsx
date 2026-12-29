import { type CSSProperties, useCallback, useEffect, useId, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Check, ChevronDown, FileText, LayoutTemplate, Loader2, Share2 } from 'lucide-react';
import { primeSuccessPulse } from '../utils/motionFrequency';
import { MorphIcon } from './MorphIcon';
import type { ActiveSignal } from '../types';
import { type ShareCardMode, shareOrDownloadSignalCard } from '../utils/shareSignalCard';
import type { BankrollConfig, TrackedPick } from '../utils/trackedPicks';
import { TopFiveCard } from './TopFiveCard';

const EMPTY_TRACKED_IDS = new Set<string>();
const DEFAULT_BANKROLL: BankrollConfig = {
  bankrollMxn: 10000,
  unitPct: 1,
  unitMode: 'pct',
};

interface ShareSignalButtonProps {
  signal: ActiveSignal;
  compact?: boolean;
  /** Idle label collapses to icon-only below `sm` (aria-label still names the action). */
  iconOnlyMobile?: boolean;
  /** Sin borde ni fondo: acción secundaria dentro de la tarjeta del Top 5. */
  plain?: boolean;
  rank?: number;
  getCardNode?: () => HTMLElement | null;
  trackedIds?: Set<string>;
  trackedPicksById?: Map<string, TrackedPick>;
  bankroll?: BankrollConfig;
  currentBankrollMxn?: number;
  oneUnitMxn?: number;
  nowMs?: number;
  /** Idle label (defaults to "Compartir"). */
  label?: string;
  /** Stretch to the container width with a rounded-xl block shape. */
  fullWidth?: boolean;
}

type AnchorCSSProperties = CSSProperties & {
  anchorName?: string;
  positionAnchor?: string;
};

type ShareButtonState =
  | 'idle'
  | 'generating'
  | 'shared'
  | 'copied'
  | 'downloaded'
  | 'error';

function supportsNativePopover(): boolean {
  return typeof HTMLElement !== 'undefined' && Object.hasOwn(HTMLElement.prototype, 'popover');
}

function supportsAnchorPositionArea(): boolean {
  return typeof CSS !== 'undefined' && CSS.supports('position-area: block-end');
}

function positionPopoverNearTrigger(trigger: HTMLElement, popover: HTMLElement): void {
  const rect = trigger.getBoundingClientRect();
  const popRect = popover.getBoundingClientRect();
  const popW = popRect.width > 0 ? popRect.width : 252;
  const popH = popRect.height > 0 ? popRect.height : 148;
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const margin = 12;
  const gap = 6;

  const left = Math.max(margin, Math.min(vw - margin - popW, rect.right - popW));
  let top = rect.bottom + gap;
  if (top + popH > vh - margin && rect.top - gap - popH >= margin) {
    top = rect.top - gap - popH;
  } else {
    top = Math.max(margin, Math.min(vh - margin - popH, top));
  }

  popover.style.left = `${Math.round(left)}px`;
  popover.style.top = `${Math.round(top)}px`;
}

export function ShareSignalButton({
  signal,
  compact = false,
  iconOnlyMobile = false,
  plain = false,
  rank,
  getCardNode,
  trackedIds,
  trackedPicksById,
  bankroll,
  currentBankrollMxn = 0,
  oneUnitMxn = 0,
  nowMs,
  label = 'Compartir',
  fullWidth = false,
}: ShareSignalButtonProps) {
  const [state, setState] = useState<ShareButtonState>('idle');
  const [activeMode, setActiveMode] = useState<ShareCardMode>('card');
  const [isOpen, setIsOpen] = useState(false);
  const [offscreenCapture, setOffscreenCapture] = useState<{
    active: boolean;
    width: number;
    nowMs: number;
  }>({ active: false, width: 480, nowMs: 0 });

  const rawId = useId();
  const safeId = rawId.replace(/[^a-zA-Z0-9_-]/g, '');
  const popoverId = `share-options-${safeId}`;
  const anchorName = `--share-anchor-${safeId}`;

  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const timerRef = useRef<number | null>(null);
  const offscreenResolverRef = useRef<((node: HTMLElement | null) => void) | null>(null);
  const offscreenTimerRef = useRef<number | null>(null);
  const hasNativePopover = supportsNativePopover();

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
      if (offscreenTimerRef.current !== null) window.clearTimeout(offscreenTimerRef.current);
      offscreenResolverRef.current?.(null);
      offscreenResolverRef.current = null;
    };
  }, []);

  const handleOffscreenRef = useCallback((el: HTMLElement | null) => {
    if (!el || !offscreenResolverRef.current) return;
    const resolve = offscreenResolverRef.current;
    offscreenResolverRef.current = null;
    if (offscreenTimerRef.current !== null) {
      window.clearTimeout(offscreenTimerRef.current);
      offscreenTimerRef.current = null;
    }
    window.requestAnimationFrame(() => resolve(el));
  }, []);

  // Sync native Popover API open/close state and run viewport-clamped fallback positioning when needed
  useEffect(() => {
    const popoverEl = popoverRef.current;
    if (!hasNativePopover || !popoverEl) return;

    const handleToggle = (event: Event) => {
      const toggleEvent = event as ToggleEvent;
      const opening = toggleEvent.newState === 'open';
      setIsOpen(opening);
      if (opening && !supportsAnchorPositionArea() && triggerRef.current) {
        positionPopoverNearTrigger(triggerRef.current, popoverEl);
      }
    };

    popoverEl.addEventListener('toggle', handleToggle);
    return () => {
      popoverEl.removeEventListener('toggle', handleToggle);
    };
  }, [hasNativePopover]);

  // Fallback for pre-Popover browsers: position near trigger + Escape / outside click dismiss
  useEffect(() => {
    if (hasNativePopover || !isOpen) return;
    const popoverEl = popoverRef.current;
    const triggerEl = triggerRef.current;
    if (popoverEl && triggerEl) {
      positionPopoverNearTrigger(triggerEl, popoverEl);
    }

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setIsOpen(false);
        triggerRef.current?.focus();
      }
    };
    const handlePointerDown = (event: PointerEvent) => {
      const target = event.target as Node | null;
      if (
        target &&
        !triggerRef.current?.contains(target) &&
        !popoverRef.current?.contains(target)
      ) {
        setIsOpen(false);
      }
    };

    document.addEventListener('keydown', handleKeyDown);
    document.addEventListener('pointerdown', handlePointerDown);
    return () => {
      document.removeEventListener('keydown', handleKeyDown);
      document.removeEventListener('pointerdown', handlePointerDown);
    };
  }, [hasNativePopover, isOpen]);

  const closePopover = useCallback(() => {
    if (hasNativePopover) {
      const popoverEl = popoverRef.current;
      if (popoverEl && popoverEl.matches(':popover-open')) {
        popoverEl.hidePopover();
      }
    } else {
      setIsOpen(false);
    }
  }, [hasNativePopover]);

  const handleSelectMode = async (mode: ShareCardMode) => {
    closePopover();
    if (state === 'generating') return;
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    setActiveMode(mode);
    setState('generating');

    const resolveCardNode = (): HTMLElement | null | Promise<HTMLElement | null> => {
      if (getCardNode) {
        return getCardNode();
      }
      const captureWidth =
        typeof window !== 'undefined' && window.innerWidth < 640
          ? Math.min(340, Math.max(296, Math.round(window.innerWidth * 0.88)))
          : 480;
      const captureNowMs = nowMs ?? Date.now();
      return new Promise<HTMLElement | null>((resolve) => {
        offscreenResolverRef.current = resolve;
        setOffscreenCapture({ active: true, width: captureWidth, nowMs: captureNowMs });
        offscreenTimerRef.current = window.setTimeout(() => {
          if (offscreenResolverRef.current) {
            offscreenResolverRef.current(null);
            offscreenResolverRef.current = null;
          }
        }, 2000);
      });
    };

    try {
      const outcome = await shareOrDownloadSignalCard(signal, {
        mode,
        rank,
        getCardNode: mode === 'card' ? resolveCardNode : undefined,
      });
      if (outcome === 'cancelled') {
        setState('idle');
        return;
      }
      primeSuccessPulse('share');
      setState(outcome === 'shared' ? 'shared' : outcome === 'copied' ? 'copied' : 'downloaded');
      timerRef.current = window.setTimeout(() => setState('idle'), 2200);
    } catch {
      setState('error');
      timerRef.current = window.setTimeout(() => setState('idle'), 2200);
    } finally {
      if (offscreenTimerRef.current !== null) {
        window.clearTimeout(offscreenTimerRef.current);
        offscreenTimerRef.current = null;
      }
      offscreenResolverRef.current = null;
      setOffscreenCapture((prev) => (prev.active ? { ...prev, active: false } : prev));
    }
  };

  const isSuccess = state === 'shared' || state === 'copied' || state === 'downloaded';

  const popoverBody = (
    <>
      <p className="share-popover-caption px-2.5 pt-1.5 pb-1 text-caption font-semibold tracking-wider uppercase">
        Compartir como PNG
      </p>
      <div className="space-y-1">
        <button
          type="button"
          onClick={() => handleSelectMode('card')}
          className="share-popover-item flex min-h-[44px] w-full items-center gap-2.5 rounded-xl border border-transparent px-2.5 py-2 text-left"
        >
          <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[#C8F135]/40 bg-[#C8F135]/14 text-[#C8F135]">
            <LayoutTemplate className="h-4 w-4" aria-hidden="true" />
          </span>
          <span className="min-w-0">
            <span className="block text-small font-bold">Compartir tarjeta</span>
            <span className="share-popover-sub block text-caption leading-tight">
              Captura exacta de la tarjeta Top 5
            </span>
          </span>
        </button>

        <button
          type="button"
          onClick={() => handleSelectMode('full')}
          className="share-popover-item flex min-h-[44px] w-full items-center gap-2.5 rounded-xl border border-transparent px-2.5 py-2 text-left"
        >
          <span className="share-popover-icon-neutral flex h-8 w-8 shrink-0 items-center justify-center rounded-lg">
            <FileText className="h-4 w-4" aria-hidden="true" />
          </span>
          <span className="min-w-0">
            <span className="block text-small font-bold">Compartir completo</span>
            <span className="share-popover-sub block text-caption leading-tight">
              Eje, 3 razones y comparativa
            </span>
          </span>
        </button>
      </div>
    </>
  );

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        popoverTarget={hasNativePopover ? popoverId : undefined}
        onClick={
          hasNativePopover
            ? undefined
            : () => {
                if (state !== 'generating') setIsOpen((prev) => !prev);
              }
        }
        disabled={state === 'generating'}
        aria-expanded={isOpen}
        aria-controls={popoverId}
        aria-label={`Opciones para compartir ${signal.recommended_side}`}
        style={{ anchorName } as AnchorCSSProperties}
        className={`${isSuccess ? 'mi-pulse-rare' : ''} inline-flex min-h-[44px] min-w-[44px] items-center justify-center gap-1.5 border text-small font-medium transition-colors disabled:cursor-wait disabled:opacity-70 ${
          fullWidth ? 'w-full rounded-xl font-semibold' : 'rounded-full'
        } ${
          plain ? 'px-1' : compact ? 'px-3 py-2' : 'px-3.5 py-2'
        } ${
          isSuccess
            ? 'border-teal-400/50 bg-teal-500/15 text-teal-300'
            : state === 'error'
              ? 'border-rose-400/40 bg-rose-500/12 text-rose-200'
              : isOpen
                ? 'border-[#C8F135]/55 bg-[#C8F135]/12 text-[#C8F135]'
                : plain
                  ? 'border-transparent font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                  : 'border-white/[0.14] bg-white/[0.04] text-[#E5E7EB] hover:border-[#C8F135]/50 hover:text-[#C8F135]'
        }`}
      >
        <MorphIcon stateKey={state === 'generating' ? 'gen' : isSuccess ? 'ok' : 'idle'}>
          {state === 'generating' ? (
            <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[#C8F135]" aria-hidden="true" />
          ) : isSuccess ? (
            <Check className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          ) : (
            <Share2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          )}
        </MorphIcon>
        <span className={iconOnlyMobile && state === 'idle' ? 'hidden sm:inline' : undefined}>
          {state === 'generating'
            ? activeMode === 'card'
              ? 'Creando tarjeta...'
              : 'Creando PNG...'
            : state === 'copied'
              ? activeMode === 'card'
                ? 'Tarjeta copiada'
                : 'Imagen copiada'
              : state === 'shared'
                ? 'Compartida'
                : state === 'downloaded'
                  ? 'PNG guardado'
                  : state === 'error'
                    ? 'Reintentar'
                    : label}
        </span>
        {state === 'idle' && (
          <ChevronDown
            className={`h-3 w-3 shrink-0 opacity-75 transition-transform duration-[180ms] ${
              isOpen ? 'rotate-180' : ''
            }`}
            aria-hidden="true"
          />
        )}
      </button>

      {hasNativePopover ? (
        <div
          id={popoverId}
          ref={popoverRef}
          popover="auto"
          style={{ positionAnchor: anchorName } as AnchorCSSProperties}
          className="share-popover mi-reveal w-[252px] max-w-[calc(100vw-24px)] rounded-2xl p-1.5"
        >
          {popoverBody}
        </div>
      ) : (
        isOpen &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            id={popoverId}
            ref={popoverRef}
            className="share-popover mi-reveal fixed w-[252px] max-w-[calc(100vw-24px)] rounded-2xl p-1.5"
          >
            {popoverBody}
          </div>,
          document.body
        )
      )}

      {offscreenCapture.active &&
        !getCardNode &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            aria-hidden="true"
            style={{
              position: 'fixed',
              left: '-10000px',
              top: 0,
              pointerEvents: 'none',
              zIndex: -1,
              width: `${offscreenCapture.width}px`,
            }}
          >
            <TopFiveCard
              staticRender
              signal={signal}
              rank={rank}
              nowMs={offscreenCapture.nowMs}
              trackedIds={trackedIds ?? EMPTY_TRACKED_IDS}
              trackedPicksById={trackedPicksById}
              bankroll={bankroll ?? DEFAULT_BANKROLL}
              currentBankrollMxn={currentBankrollMxn}
              oneUnitMxn={oneUnitMxn}
              cardRef={handleOffscreenRef}
            />
          </div>,
          document.body
        )}
    </>
  );
}
