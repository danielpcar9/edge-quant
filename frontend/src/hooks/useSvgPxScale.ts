import { useEffect, useState } from 'react';

/**
 * SVG text inside a responsive `viewBox` scales with the chart, so a fixed
 * `fontSize="11"` renders at ~7px on a 360px phone and ~18px on desktop.
 * Returns the viewBox units per CSS pixel (so `fontSize={11 * scale}` renders
 * at a true 11px) plus a callback ref to attach to the `<svg>`. A callback ref
 * is used so charts that mount their SVG later are still measured.
 */
export function useSvgPxScale(
  viewBoxWidth: number
): [number, (el: SVGSVGElement | null) => void] {
  const [el, setEl] = useState<SVGSVGElement | null>(null);
  const [scale, setScale] = useState(1);

  useEffect(() => {
    if (!el) return;
    const update = () => {
      const rendered = el.getBoundingClientRect().width;
      if (rendered > 0) setScale(viewBoxWidth / rendered);
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, [el, viewBoxWidth]);

  return [scale, setEl];
}
