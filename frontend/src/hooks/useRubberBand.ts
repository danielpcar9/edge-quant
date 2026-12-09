import { useEffect, type RefObject } from 'react';

type Axis = 'x' | 'y';

interface RubberBandOptions {
  axis: Axis;
  /** Desplazamiento máximo visual en px (por defecto 56). */
  max?: number;
  enabled?: boolean;
}

/** Resistencia tipo iOS: crece rápido al principio y se satura en `max`. */
export function rubberBandDistance(overscroll: number, dimension: number, max: number): number {
  const sign = Math.sign(overscroll);
  const d = Math.abs(overscroll);
  const c = 0.55;
  const dim = Math.max(1, Math.min(dimension, max * 4));
  const out = (1 - 1 / ((d * c) / dim + 1)) * dim;
  return sign * Math.min(max, out);
}

function prefersReducedMotion(): boolean {
  return typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
}

/**
 * Principio 3: al llegar al borde de un contenedor con scroll (tabs, carrusel,
 * cajón de detalle) el contenido sigue el dedo/trackpad con resistencia y rebota
 * suave al soltar, en lugar de detenerse en seco. Mueve los hijos directos con la
 * propiedad CSS `translate` (independiente de `transform`, así no pisa Framer
 * Motion) y desactiva el overscroll nativo del eje para que no haya doble rebote.
 * Sin efecto con prefers-reduced-motion.
 */
export function useRubberBand(ref: RefObject<HTMLElement | null>, options: RubberBandOptions): void {
  const { axis, max = 56, enabled = true } = options;

  useEffect(() => {
    const el = ref.current;
    if (!el || !enabled || prefersReducedMotion()) return;

    const overscrollProp = axis === 'x' ? 'overscrollBehaviorX' : 'overscrollBehaviorY';
    const prevOverscroll = el.style[overscrollProp];
    el.style[overscrollProp] = 'none';

    let offset = 0; // overscroll acumulado (px de gesto, sin resistencia)
    let releaseTimer: number | null = null;
    let raf = 0;

    const scrollPos = () => (axis === 'x' ? el.scrollLeft : el.scrollTop);
    const maxScroll = () =>
      axis === 'x' ? el.scrollWidth - el.clientWidth : el.scrollHeight - el.clientHeight;
    const dimension = () => (axis === 'x' ? el.clientWidth : el.clientHeight);
    const atStart = () => scrollPos() <= 0.5;
    const atEnd = () => scrollPos() >= maxScroll() - 0.5;

    const paint = (px: number) => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        const value = axis === 'x' ? `${px.toFixed(2)}px 0` : `0 ${px.toFixed(2)}px`;
        for (const child of Array.from(el.children) as HTMLElement[]) {
          child.style.translate = px === 0 ? '' : value;
        }
      });
    };

    const apply = () => {
      el.classList.remove('mi-rubber-release');
      paint(rubberBandDistance(offset, dimension(), max));
    };

    const release = () => {
      if (releaseTimer !== null) {
        window.clearTimeout(releaseTimer);
        releaseTimer = null;
      }
      if (offset === 0) return;
      offset = 0;
      el.classList.add('mi-rubber-release');
      paint(0);
    };

    // ---- Trackpad / rueda (escritorio) ----
    const onWheel = (e: WheelEvent) => {
      const primary = axis === 'x' ? e.deltaX : e.deltaY;
      const cross = axis === 'x' ? e.deltaY : e.deltaX;
      if (Math.abs(primary) < Math.abs(cross) || primary === 0) return;
      if (maxScroll() <= 0) return;
      const pushingPastStart = primary < 0 && atStart();
      const pushingPastEnd = primary > 0 && atEnd();
      if (!pushingPastStart && !pushingPastEnd && offset === 0) return;
      // El contenido se desplaza en sentido contrario al empuje: en el inicio baja/derecha.
      offset = Math.max(-max * 6, Math.min(max * 6, offset - primary * 0.6));
      if ((pushingPastStart && offset < 0) || (pushingPastEnd && offset > 0)) offset = 0;
      apply();
      if (releaseTimer !== null) window.clearTimeout(releaseTimer);
      releaseTimer = window.setTimeout(release, 110);
    };

    // ---- Táctil ----
    let startMain = 0;
    let startCross = 0;
    let lastMain = 0;
    let decided: 'mine' | 'other' | null = null;
    let anchor: number | null = null;

    const onTouchStart = (e: TouchEvent) => {
      if (e.touches.length !== 1) return;
      const t = e.touches[0];
      startMain = axis === 'x' ? t.clientX : t.clientY;
      startCross = axis === 'x' ? t.clientY : t.clientX;
      lastMain = startMain;
      decided = null;
      anchor = null;
      if (releaseTimer !== null) window.clearTimeout(releaseTimer);
    };

    const onTouchMove = (e: TouchEvent) => {
      if (e.touches.length !== 1 || decided === 'other') return;
      const t = e.touches[0];
      const main = axis === 'x' ? t.clientX : t.clientY;
      const cross = axis === 'x' ? t.clientY : t.clientX;
      if (decided === null) {
        const dm = Math.abs(main - startMain);
        const dc = Math.abs(cross - startCross);
        if (dm < 6 && dc < 6) return;
        decided = dm >= dc ? 'mine' : 'other';
        if (decided === 'other') return;
      }
      const movingTowardStart = main > lastMain; // el dedo arrastra contenido hacia el inicio
      lastMain = main;
      if (anchor === null) {
        if ((movingTowardStart && atStart()) || (!movingTowardStart && atEnd())) {
          if (maxScroll() > 0 || axis === 'y') anchor = main;
        }
        if (anchor === null) return;
      }
      offset = main - anchor;
      // Si el usuario regresa más allá del ancla, vuelve el scroll normal.
      if ((atStart() && offset < 0 && !atEnd()) || (atEnd() && offset > 0 && !atStart())) {
        offset = 0;
        anchor = null;
        paint(0);
        return;
      }
      apply();
    };

    const onTouchEnd = () => {
      decided = null;
      anchor = null;
      release();
    };

    el.addEventListener('wheel', onWheel, { passive: true });
    el.addEventListener('touchstart', onTouchStart, { passive: true });
    el.addEventListener('touchmove', onTouchMove, { passive: true });
    el.addEventListener('touchend', onTouchEnd, { passive: true });
    el.addEventListener('touchcancel', onTouchEnd, { passive: true });

    return () => {
      el.removeEventListener('wheel', onWheel);
      el.removeEventListener('touchstart', onTouchStart);
      el.removeEventListener('touchmove', onTouchMove);
      el.removeEventListener('touchend', onTouchEnd);
      el.removeEventListener('touchcancel', onTouchEnd);
      if (releaseTimer !== null) window.clearTimeout(releaseTimer);
      cancelAnimationFrame(raf);
      el.classList.remove('mi-rubber-release');
      for (const child of Array.from(el.children) as HTMLElement[]) child.style.translate = '';
      el.style[overscrollProp] = prevOverscroll;
    };
  }, [ref, axis, max, enabled]);
}
