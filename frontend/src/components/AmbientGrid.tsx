import { motion, useReducedMotion } from 'framer-motion';

interface AmbientGridProps {
  paused: boolean;
}

/**
 * React Bits-style subtle elevated dark ambient background (dot grid + restrained aurora glow).
 * Strictly honors prefers-reduced-motion AND manual pause state (WCAG 2.2.2).
 * Built purely with Framer Motion + CSS (no GSAP, no Vanta).
 */
export function AmbientGrid({ paused }: AmbientGridProps) {
  const prefersReducedMotion = useReducedMotion();
  const shouldAnimate = !prefersReducedMotion && !paused;

  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 -z-10 overflow-hidden bg-[#090A0D]"
    >
      {/* Subtle architectural dot grid */}
      <div
        className={`absolute -inset-8 ambient-dot-grid opacity-55 ${
          shouldAnimate ? 'ambient-drift-active' : ''
        }`}
      />

      {/* Restrained Electric Lime radial mist (top-left) */}
      <motion.div
        className="absolute -top-48 -left-32 h-[520px] w-[520px] rounded-full blur-[140px]"
        style={{
          background:
            'radial-gradient(circle, rgba(200,241,53,0.09) 0%, rgba(200,241,53,0.02) 45%, transparent 72%)',
        }}
        animate={
          shouldAnimate
            ? {
                x: [0, 36, -12, 0],
                y: [0, 22, -16, 0],
                opacity: [0.65, 0.9, 0.65],
              }
            : { x: 0, y: 0, opacity: 0.55 }
        }
        transition={
          shouldAnimate
            ? { duration: 18, repeat: Infinity, ease: 'easeInOut' }
            : { duration: 0 }
        }
      />

      {/* Restrained Intense Violet radial mist (top-right) */}
      <motion.div
        className="absolute top-24 -right-40 h-[480px] w-[480px] rounded-full blur-[150px]"
        style={{
          background:
            'radial-gradient(circle, rgba(139,92,246,0.10) 0%, rgba(139,92,246,0.02) 45%, transparent 72%)',
        }}
        animate={
          shouldAnimate
            ? {
                x: [0, -28, 16, 0],
                y: [0, -20, 24, 0],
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

      {/* Edge vignette so cards stay crisp and high-contrast */}
      <div
        className="absolute inset-0"
        style={{
          background:
            'radial-gradient(ellipse at 50% 0%, transparent 25%, rgba(9, 10, 13, 0.82) 100%)',
        }}
      />
    </div>
  );
}
