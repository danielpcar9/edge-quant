import { useId, type ReactNode } from 'react';

// Dark is the default ODDSLOCK theme (:root); Light overrides via :root[data-theme="light"].
const THEMES = {
  dark: '',
  light: ':root[data-theme="light"]',
} as const;

export type ChartConfig = Record<
  string,
  {
    label: ReactNode;
  } & (
    | { color?: string; theme?: never }
    | { color?: never; theme: Record<keyof typeof THEMES, string> }
  )
>;

export interface ChartContainerProps {
  id?: string;
  config: ChartConfig;
  className?: string;
  children: ReactNode;
}

/**
 * Lightweight zero-dependency chart container modeled on shadcn Chart (MIT).
 * Injects per-chart CSS custom properties (`--color-<key>`) scoped by Dark/Light
 * `[data-theme]` without pulling Recharts into the frontend bundle.
 */
export function ChartContainer({ id, config, className = '', children }: ChartContainerProps) {
  const reactId = useId();
  const chartId = `chart-${id ?? reactId.replace(/:/g, '')}`;

  return (
    <figure data-slot="chart" data-chart={chartId} className={`m-0 ${className}`.trim()}>
      <ChartStyle id={chartId} config={config} />
      {children}
    </figure>
  );
}

export function ChartStyle({ id, config }: { id: string; config: ChartConfig }) {
  const colorEntries = Object.entries(config).filter(
    ([, item]) => Boolean(item.theme || item.color)
  );
  if (colorEntries.length === 0) return null;

  const css = (Object.entries(THEMES) as Array<[keyof typeof THEMES, string]>)
    .map(([themeName, selectorPrefix]) => {
      const scope = selectorPrefix
        ? `${selectorPrefix} [data-chart="${id}"]`
        : `[data-chart="${id}"]`;
      const vars = colorEntries
        .map(([key, item]) => {
          const val = item.theme?.[themeName] ?? item.color;
          return val ? `  --color-${key}: ${val};` : null;
        })
        .filter(Boolean)
        .join('\n');
      return vars ? `${scope} {\n${vars}\n}` : '';
    })
    .filter(Boolean)
    .join('\n');

  return <style dangerouslySetInnerHTML={{ __html: css }} />;
}
