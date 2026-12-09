import { useLayoutEffect, useRef } from 'react';
import { useReducedMotion } from 'framer-motion';

interface AnimatedNumberProps {
  value: number;
  format: (n: number) => string;
  durationMs?: number;
  fromZeroOnMount?: boolean;
  className?: string;
}

function easeInOutCubic(t: number): number {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

export function AnimatedNumber({
  value,
  format,
  durationMs = 240,
  fromZeroOnMount = true,
  className,
}: AnimatedNumberProps) {
  const prefersReducedMotion = useReducedMotion();
  const spanRef = useRef<HTMLSpanElement>(null);
  const displayedRef = useRef<number>(value);
  const hasMountedRef = useRef(false);
  const formatRef = useRef(format);

  useLayoutEffect(() => {
    formatRef.current = format;
  });

  useLayoutEffect(() => {
    const el = spanRef.current;
    const safeTarget = Number.isFinite(value) ? (Math.abs(value) < 1e-9 ? 0 : value) : 0;

    if (prefersReducedMotion || !Number.isFinite(value)) {
      displayedRef.current = safeTarget;
      hasMountedRef.current = true;
      if (el) {
        el.textContent = formatRef.current(safeTarget);
      }
      return;
    }

    const start = hasMountedRef.current
      ? displayedRef.current
      : fromZeroOnMount
        ? 0
        : safeTarget;
    hasMountedRef.current = true;

    if (Math.abs(safeTarget - start) < 1e-9) {
      displayedRef.current = safeTarget;
      if (el) {
        el.textContent = formatRef.current(safeTarget);
      }
      return;
    }

    const clampedDuration = Math.min(280, Math.max(80, durationMs));
    if (el) {
      el.textContent = formatRef.current(start);
    }

    let rafId = 0;
    let startTs: number | null = null;

    const step = (now: number) => {
      if (startTs === null) startTs = now;
      const elapsed = now - startTs;
      const progress = Math.min(1, elapsed / clampedDuration);
      const eased = easeInOutCubic(progress);
      const current = start + (safeTarget - start) * eased;
      displayedRef.current = progress >= 1 ? safeTarget : current;

      if (spanRef.current) {
        spanRef.current.textContent = formatRef.current(
          progress >= 1 ? safeTarget : current
        );
      }

      if (progress < 1) {
        rafId = window.requestAnimationFrame(step);
      }
    };

    rafId = window.requestAnimationFrame(step);
    return () => {
      if (rafId !== 0) {
        window.cancelAnimationFrame(rafId);
      }
    };
  }, [value, durationMs, fromZeroOnMount, prefersReducedMotion]);

  return (
    <span
      ref={spanRef}
      className={className ? `tabular-nums ${className}` : 'tabular-nums'}
    >
      {format(value)}
    </span>
  );
}
