/**
 * shadcn/ui Chart (MIT, https://ui.shadcn.com/docs/components/chart) sobre Recharts.
 *
 * Se trae solo la parte que usa ODDSLOCK: `ChartContainer` (Recharts `ResponsiveContainer`
 * + variables `--color-<clave>` por gráfica) y `ChartStyle`. El tooltip y la leyenda de shadcn
 * no se traen: en las tarjetas del Top 5 las cifras y la leyenda son HTML que se lee primero.
 *
 * Adaptado a nuestros tokens: Dark es el tema por defecto (`:root`) y Light va con
 * `:root[data-theme="light"]` (no `.dark`), texto `text-caption` (no `text-xs`) y sin `dark:`.
 */
import {
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type ComponentProps,
  type ReactNode,
} from 'react';
import { ResponsiveContainer } from 'recharts';
import { cn } from './utils';

const THEMES = { dark: '', light: ':root[data-theme="light"]' } as const;

export type ChartConfig = {
  [k in string]: {
    label?: ReactNode;
  } & (
    | { color?: string; theme?: never }
    | { color?: never; theme: Record<keyof typeof THEMES, string> }
  );
};

type ChartSize = { width: number; height: number };

function measure(el: HTMLElement): ChartSize | null {
  const { width, height } = el.getBoundingClientRect();
  const w = Math.round(width);
  const h = Math.round(height);
  return w > 0 && h > 0 ? { width: w, height: h } : null;
}

/**
 * Tamaño real del contenedor, medido antes del paint. `ResponsiveContainer` nace por defecto
 * con `initialDimension` -1×-1 y avisa en consola en su primer render; aquí solo se monta
 * cuando ya hay ancho y alto > 0, y se le pasa ese tamaño como inicial. Si el contenedor
 * llega a 0×0 (oculto), la gráfica se desmonta en vez de dibujarse sin tamaño.
 */
function useMeasuredSize<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [size, setSize] = useState<ChartSize | null>(null);

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const update = () =>
      setSize((prev) => {
        const next = measure(el);
        if (prev && next && prev.width === next.width && prev.height === next.height) return prev;
        return next;
      });
    update();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(update);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  return [ref, size] as const;
}

export function ChartContainer({
  id,
  className,
  children,
  config,
  ...props
}: ComponentProps<'div'> & {
  config: ChartConfig;
  children: ComponentProps<typeof ResponsiveContainer>['children'];
}) {
  const uniqueId = useId();
  const chartId = `chart-${id || uniqueId.replace(/:/g, '')}`;
  const [ref, size] = useMeasuredSize<HTMLDivElement>();

  return (
    <div
      ref={ref}
      data-slot="chart"
      data-chart={chartId}
      className={cn(
        'flex justify-center text-caption [&_.recharts-layer]:outline-hidden [&_.recharts-surface]:outline-hidden',
        className
      )}
      {...props}
    >
      <ChartStyle id={chartId} config={config} />
      {size && <ResponsiveContainer initialDimension={size}>{children}</ResponsiveContainer>}
    </div>
  );
}

export function ChartStyle({ id, config }: { id: string; config: ChartConfig }) {
  const colorConfig = Object.entries(config).filter(([, item]) => item.theme || item.color);

  if (!colorConfig.length) {
    return null;
  }

  return (
    <style
      dangerouslySetInnerHTML={{
        __html: Object.entries(THEMES)
          .map(
            ([theme, prefix]) => `
${prefix} [data-chart=${id}] {
${colorConfig
  .map(([key, itemConfig]) => {
    const color = itemConfig.theme?.[theme as keyof typeof itemConfig.theme] || itemConfig.color;
    return color ? `  --color-${key}: ${color};` : null;
  })
  .filter(Boolean)
  .join('\n')}
}
`
          )
          .join('\n'),
      }}
    />
  );
}
