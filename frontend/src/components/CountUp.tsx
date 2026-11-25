import { useEffect, useRef } from 'react';
import { useInView, useMotionValue, useReducedMotion, useSpring } from 'framer-motion';

interface CountUpProps {
  to: number;
  from?: number;
  decimals?: number;
  prefix?: string;
  suffix?: string;
  showSign?: boolean;
  className?: string;
  stiffness?: number;
  damping?: number;
}

/**
 * React Bits-style spring CountUp component (TypeScript + Tailwind + Framer Motion).
 * Immediately renders the final target value when prefers-reduced-motion is active.
 */
export function CountUp({
  to,
  from = 0,
  decimals = 2,
  prefix = '',
  suffix = '',
  showSign = false,
  className = '',
  stiffness = 110,
  damping = 24,
}: CountUpProps) {
  const ref = useRef<HTMLSpanElement>(null);
  const prefersReducedMotion = useReducedMotion();
  const isInView = useInView(ref, { once: true, margin: '0px' });

  const motionValue = useMotionValue(prefersReducedMotion ? to : from);
  const springValue = useSpring(motionValue, { stiffness, damping, mass: 0.9 });

  const formatNumber = (val: number) => {
    const safeVal = Object.is(val, -0) ? 0 : val;
    const sign = showSign && safeVal > 0 ? '+' : '';
    return `${prefix}${sign}${safeVal.toFixed(decimals)}${suffix}`;
  };

  useEffect(() => {
    if (prefersReducedMotion) {
      motionValue.jump(to);
      if (ref.current) {
        ref.current.textContent = formatNumber(to);
      }
      return;
    }
    if (isInView) {
      motionValue.set(to);
    }
  }, [isInView, motionValue, prefersReducedMotion, to]);

  useEffect(() => {
    if (prefersReducedMotion) {
      if (ref.current) {
        ref.current.textContent = formatNumber(to);
      }
      return;
    }
    const unsubscribe = springValue.on('change', (latest) => {
      if (ref.current) {
        ref.current.textContent = formatNumber(latest);
      }
    });
    return unsubscribe;
  }, [springValue, prefersReducedMotion, to, decimals, prefix, suffix, showSign]);

  return (
    <span ref={ref} className={`tabular-nums ${className}`}>
      {formatNumber(prefersReducedMotion ? to : from)}
    </span>
  );
}
