import { useEffect, type DependencyList, type RefObject } from 'react';

/** Tolerancia en px para considerar que el scroll llegó al borde. */
const EDGE_EPSILON = 8;

/**
 * Calcula qué bordes de un scroller horizontal tienen contenido oculto.
 * Exportado para pruebas: no toca el DOM.
 */
export function edgeFadeState(scrollLeft: number, clientWidth: number, scrollWidth: number) {
  const max = Math.max(0, scrollWidth - clientWidth);
  if (max <= EDGE_EPSILON) return { start: false, end: false };
  // RTL o rubber band pueden dar valores negativos o > max: se normaliza.
  const x = Math.min(max, Math.max(0, Math.abs(scrollLeft)));
  return { start: x > EDGE_EPSILON, end: x < max - EDGE_EPSILON };
}

/**
 * Truco 5: bordes difuminados en scrollers horizontales (Top 5, tabs del detalle).
 * Marca `data-fade-start` / `data-fade-end` en el elemento; la clase `.edge-fade`
 * aplica una máscara que se desvanece solo del lado donde aún hay contenido,
 * en lugar de un corte brusco. Sin dependencia de movimiento: la máscara es estática.
 * `deps`: valores que montan o cambian el scroller (p. ej. el número de tarjetas).
 */
export function useEdgeFade(ref: RefObject<HTMLElement | null>, deps: DependencyList = []) {
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    let frame = 0;
    const update = () => {
      frame = 0;
      const { start, end } = edgeFadeState(el.scrollLeft, el.clientWidth, el.scrollWidth);
      el.dataset.fadeStart = String(start);
      el.dataset.fadeEnd = String(end);
    };
    const schedule = () => {
      if (!frame) frame = requestAnimationFrame(update);
    };
    update();
    el.addEventListener('scroll', schedule, { passive: true });
    const ro = new ResizeObserver(schedule);
    ro.observe(el);
    Array.from(el.children).forEach((c) => ro.observe(c));
    return () => {
      el.removeEventListener('scroll', schedule);
      ro.disconnect();
      if (frame) cancelAnimationFrame(frame);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ref, ...deps]);
}
