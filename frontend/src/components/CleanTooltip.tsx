// From Uiverse.io by mahiatlinux - https://uiverse.io/mahiatlinux/honest-emu-97
// MIT License, Copyright (c) PriyanshuGupta28 (Priyanshu Gupta), mahiatlinux (Maheswar Kumar)

import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  computeTooltipPosition,
  readTooltipAnchorRect,
  type TooltipAnchorRect,
  type TooltipPlacement,
} from '../utils/tooltipPosition';

export interface CleanTooltipSurfaceProps {
  id: string;
  open: boolean;
  anchorRect: TooltipAnchorRect | null;
  width?: number;
  maxWidth?: number;
  estimatedHeight?: number;
  onSurfacePointerEnter?: () => void;
  onSurfacePointerLeave?: () => void;
  surfaceRef?: React.RefObject<HTMLDivElement | null>;
  className?: string;
  children: React.ReactNode;
}

/**
 * Portal-mounted floating surface for ODDSLOCK's adapted "Dark clean tooltip" pattern:
 * elevated surface token in Dark/Light, rising fade animation (opacity/visibility/transform
 * ~0.3s ease, disabled under prefers-reduced-motion), viewport-clamped at 360px.
 */
export function CleanTooltipSurface({
  id,
  open,
  anchorRect,
  width,
  maxWidth = 260,
  estimatedHeight = 72,
  onSurfacePointerEnter,
  onSurfacePointerLeave,
  surfaceRef: externalRef,
  className = '',
  children,
}: CleanTooltipSurfaceProps) {
  const internalRef = useRef<HTMLDivElement | null>(null);
  const surfaceRef = externalRef ?? internalRef;
  const [measured, setMeasured] = useState<{ width: number; height: number } | null>(null);

  useLayoutEffect(() => {
    const el = surfaceRef.current;
    if (!el || !open) return;
    const rect = el.getBoundingClientRect();
    if (rect.width > 0 || rect.height > 0) {
      setMeasured((prev) =>
        prev &&
        Math.abs(prev.width - rect.width) < 1 &&
        Math.abs(prev.height - rect.height) < 1
          ? prev
          : { width: rect.width, height: rect.height }
      );
    }
  }, [open, anchorRect, children, surfaceRef]);

  if (typeof document === 'undefined') return null;

  const viewport =
    typeof window !== 'undefined'
      ? { width: window.innerWidth, height: window.innerHeight }
      : { width: 360, height: 800 };

  const size = {
    width: width ?? measured?.width ?? Math.min(maxWidth, 210),
    height: measured?.height ?? estimatedHeight,
  };

  const pos: TooltipPlacement | null = anchorRect
    ? computeTooltipPosition(anchorRect, size, viewport, {
        preferredMaxWidth: maxWidth,
        minTopClearance: Math.max(88, estimatedHeight + 20),
      })
    : null;

  const portalStyle: React.CSSProperties = pos
    ? {
        left: pos.left,
        top: pos.anchorY,
        maxWidth: pos.maxWidth,
        ...(width ? { width: Math.min(width, pos.maxWidth) } : {}),
      }
    : {
        left: 0,
        top: 0,
        maxWidth: Math.min(maxWidth, viewport.width - 20),
      };

  const placement = pos?.placement ?? 'top';
  const isVisible = open && pos !== null;

  return createPortal(
    <div className="od-tooltip-portal" data-placement={placement} style={portalStyle}>
      <div
        ref={surfaceRef}
        id={id}
        role="tooltip"
        data-open={isVisible ? 'true' : 'false'}
        data-od-tooltip-open={isVisible ? 'true' : undefined}
        data-placement={placement}
        onPointerEnter={onSurfacePointerEnter}
        onPointerLeave={onSurfacePointerLeave}
        className={`od-tooltip-surface ${className}`.trim()}
      >
        {children}
      </div>
    </div>,
    document.body
  );
}

export interface CleanTooltipProps {
  content: React.ReactNode;
  children: React.ReactNode;
  ariaLabel: string;
  triggerClassName?: string;
  disabled?: boolean;
  width?: number;
  maxWidth?: number;
  estimatedHeight?: number;
  surfaceClassName?: string;
}

/**
 * Self-contained single-trigger tooltip button:
 * - Touch/mobile: tap toggles open; outside tap, blur, scroll, resize or Esc closes.
 * - Desktop: hover opens (with hoverable grace bridge) and focus opens; leave/blur/Esc closes.
 * - Never blocks adjacent taps or CTAs.
 */
export function CleanTooltip({
  content,
  children,
  ariaLabel,
  triggerClassName = '',
  disabled = false,
  width,
  maxWidth = 248,
  estimatedHeight = 68,
  surfaceClassName,
}: CleanTooltipProps) {
  const rawId = useId();
  const tooltipId = `od-tip-${rawId.replace(/:/g, '')}`;
  const triggerElRef = useRef<HTMLButtonElement | null>(null);
  const surfaceRef = useRef<HTMLDivElement | null>(null);
  const closeTimerRef = useRef<number | null>(null);
  const lastPointerTypeRef = useRef<string>('');
  const openSourceRef = useRef<'hover' | 'focus' | 'click' | null>(null);
  const [open, setOpen] = useState(false);
  const [anchorRect, setAnchorRect] = useState<TooltipAnchorRect | null>(null);

  const clearCloseTimer = useCallback(() => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }, []);

  const dismiss = useCallback(() => {
    clearCloseTimer();
    openSourceRef.current = null;
    setOpen(false);
  }, [clearCloseTimer]);

  const scheduleHoverClose = useCallback(() => {
    if (openSourceRef.current !== 'hover') return;
    clearCloseTimer();
    closeTimerRef.current = window.setTimeout(() => {
      openSourceRef.current = null;
      setOpen(false);
      closeTimerRef.current = null;
    }, 90);
  }, [clearCloseTimer]);

  const openFromElement = useCallback(
    (el: HTMLElement | null, source: 'hover' | 'focus' | 'click') => {
      if (disabled || !el) return;
      clearCloseTimer();
      openSourceRef.current = source;
      setAnchorRect(readTooltipAnchorRect(el));
      setOpen(true);
    },
    [clearCloseTimer, disabled]
  );

  useEffect(() => clearCloseTimer, [clearCloseTimer]);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (
        target &&
        (triggerElRef.current?.contains(target) || surfaceRef.current?.contains(target))
      ) {
        return;
      }
      dismiss();
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        dismiss();
      }
    };
    window.addEventListener('pointerdown', onPointerDown, true);
    window.addEventListener('keydown', onKeyDown, true);
    window.addEventListener('scroll', dismiss, { passive: true, capture: true });
    window.addEventListener('resize', dismiss, { passive: true });
    return () => {
      window.removeEventListener('pointerdown', onPointerDown, true);
      window.removeEventListener('keydown', onKeyDown, true);
      window.removeEventListener('scroll', dismiss, { capture: true });
      window.removeEventListener('resize', dismiss);
    };
  }, [open, dismiss]);

  return (
    <>
      <button
        ref={triggerElRef}
        type="button"
        aria-label={ariaLabel}
        aria-describedby={disabled ? undefined : tooltipId}
        onPointerDown={(e) => {
          lastPointerTypeRef.current = e.pointerType;
        }}
        onPointerCancel={() => {
          lastPointerTypeRef.current = '';
        }}
        onPointerEnter={(e) => {
          if (e.pointerType !== 'touch') {
            openFromElement(
              e.currentTarget,
              open && openSourceRef.current === 'click' ? 'click' : 'hover'
            );
          }
        }}
        onPointerLeave={(e) => {
          if (e.pointerType !== 'touch') {
            scheduleHoverClose();
          }
        }}
        onFocus={(e) => {
          if (lastPointerTypeRef.current === 'touch') return;
          openFromElement(e.currentTarget, 'focus');
        }}
        onBlur={(e) => {
          lastPointerTypeRef.current = '';
          const next = e.relatedTarget as Node | null;
          if (next && surfaceRef.current?.contains(next)) return;
          dismiss();
        }}
        onClick={(e) => {
          if (disabled) return;
          e.stopPropagation();
          const el = e.currentTarget;
          lastPointerTypeRef.current = '';
          if (open && openSourceRef.current === 'hover') {
            openSourceRef.current = 'click';
            return;
          }
          if (open) {
            dismiss();
          } else {
            openFromElement(el, 'click');
          }
        }}
        className={triggerClassName}
      >
        {children}
      </button>
      {!disabled && (
        <CleanTooltipSurface
          id={tooltipId}
          open={open}
          anchorRect={anchorRect}
          width={width}
          maxWidth={maxWidth}
          estimatedHeight={estimatedHeight}
          surfaceRef={surfaceRef}
          onSurfacePointerEnter={clearCloseTimer}
          onSurfacePointerLeave={scheduleHoverClose}
          className={surfaceClassName}
        >
          {content}
        </CleanTooltipSurface>
      )}
    </>
  );
}
