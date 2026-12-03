import { motion, useReducedMotion } from 'framer-motion';

interface AmbientGridProps {
  paused: boolean;
}

/**
 * Far-plane atmospheric backdrop: single overhead spotlight cone + masked architectural grid +
 * lightweight compositor radial glows (zero heavy CSS blur filters for 60fps mobile scrolling).
 * Strictly honors prefers-reduced-motion AND manual pause state (WCAG 2.2.2).
 */
export function AmbientGrid({ paused }: AmbientGridProps) {
  const prefersReducedMotion = useReducedMotion();
  const shouldAnimate = !prefersReducedMotion && !paused;

  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 -z-10 overflow-hidden"
      style={{ backgroundColor: 'var(--bg-canvas)' }}
    >
      {/* Single coherent overhead light cone (Trick 5 + 6) */}
      <div
        className="absolute inset-0"
        style={{
          background: 'var(--ambient-overhead-cone)',
        }}
      />

      {/* Far-plane architectural dot grid with horizon mask + optional native scroll parallax */}
      <div className={`absolute -inset-8 ${shouldAnimate ? 'ambient-parallax-far' : ''}`}>
        <div
          className={`h-full w-full ambient-dot-grid opacity-60 ${
            shouldAnimate ? 'ambient-drift-active' : ''
          }`}
        />
      </div>

      {/* Lightweight Electric Lime radial mist (pure gradient, compositor-only) */}
      <motion.div
        className="absolute -top-56 -left-36 h-[680px] w-[680px] rounded-full"
        style={{
          background: 'var(--ambient-lime-mist)',
        }}
        animate={
          shouldAnimate
            ? {
                x: [0, 32, -12, 0],
                y: [0, 20, -14, 0],
                opacity: [0.65, 0.92, 0.65],
              }
            : { x: 0, y: 0, opacity: 0.55 }
        }
        transition={
          shouldAnimate
            ? { duration: 18, repeat: Infinity, ease: 'easeInOut' }
            : { duration: 0 }
        }
      />

      {/* Lightweight Cool Sky/Blue radial mist (pure gradient, compositor-only) */}
      <motion.div
        className="absolute top-12 -right-44 h-[640px] w-[640px] rounded-full"
        style={{
          background: 'var(--ambient-violet-mist)',
        }}
        animate={
          shouldAnimate
            ? {
                x: [0, -24, 14, 0],
                y: [0, -16, 20, 0],
                opacity: [0.6, 0.85, 0.6],
              }
            : { x: 0, y: 0, opacity: 0.5 }
        }
        transition={
          shouldAnimate
            ? { duration: 22, repeat: Infinity, ease: 'easeInOut' }
            : { duration: 0 }
        }
      />

      {/* Edge vignette so mid/close surfaces stay grounded and high-contrast */}
      <div
        className="absolute inset-0"
        style={{
          background: 'var(--ambient-vignette)',
        }}
      />
    </div>
  );
}
