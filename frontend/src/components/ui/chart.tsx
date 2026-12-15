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
import { useId, type ComponentProps, type ReactNode } from 'react';
import { ResponsiveContainer } from 'recharts';

const THEMES = { dark: '', light: ':root[data-theme="light"]' } as const;

export type ChartConfig = {
  [k in string]: {
    label?: ReactNode;
  } & (
    | { color?: string; theme?: never }
    | { color?: never; theme: Record<keyof typeof THEMES, string> }
  );
};

function cn(...classes: Array<string | false | null | undefined>) {
  return classes.filter(Boolean).join(' ');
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

  return (
    <div
      data-slot="chart"
      data-chart={chartId}
      className={cn(
        'flex justify-center text-caption [&_.recharts-layer]:outline-hidden [&_.recharts-surface]:outline-hidden',
        className
      )}
      {...props}
    >
      <ChartStyle id={chartId} config={config} />
      <ResponsiveContainer>{children}</ResponsiveContainer>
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
