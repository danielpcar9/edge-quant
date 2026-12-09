import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import type { ReactNode } from 'react';

interface MorphIconProps {
  /** Cambia cuando el ícono cambia de estado (p. ej. 'on' / 'off'). */
  stateKey: string;
  children: ReactNode;
  className?: string;
  /** 0..1: las acciones frecuentes pasan una intensidad menor (morph más corto y sutil). */
  intensity?: number;
}

/**
 * Principio 2: el ícono se transforma con crossfade + blur, nunca con un corte brusco.
 * Ambos estados se superponen en la misma celda de grid (.mi-morph) mientras dura el
 * cruce (≤ 220 ms). Con prefers-reduced-motion solo hay crossfade de opacidad.
 */
export function MorphIcon({ stateKey, children, className = '', intensity = 1 }: MorphIconProps) {
  const reduce = useReducedMotion();
  const k = Math.max(0.3, Math.min(1, intensity));
  const blurPx = 4 * k;
  const fromScale = 1 - 0.35 * k;
  const duration = 0.1 + 0.12 * k;

  return (
    <span className={`mi-morph ${className}`} aria-hidden="true">
      <AnimatePresence initial={false}>
        <motion.span
          key={stateKey}
          className="inline-flex items-center justify-center"
          initial={
            reduce
              ? { opacity: 0 }
              : { opacity: 0, scale: fromScale, filter: `blur(${blurPx}px)` }
          }
          animate={
            reduce
              ? { opacity: 1, transition: { duration: 0.12 } }
              : {
                  opacity: 1,
                  scale: 1,
                  filter: 'blur(0px)',
                  transition: { duration, ease: [0.22, 1, 0.36, 1] },
                  transitionEnd: { filter: 'none' },
                }
          }
          exit={
            reduce
              ? { opacity: 0, transition: { duration: 0.08 } }
              : {
                  opacity: 0,
                  scale: fromScale,
                  filter: `blur(${blurPx}px)`,
                  transition: { duration: duration * 0.8, ease: [0.4, 0, 1, 1] },
                }
          }
        >
          {children}
        </motion.span>
      </AnimatePresence>
    </span>
  );
}
