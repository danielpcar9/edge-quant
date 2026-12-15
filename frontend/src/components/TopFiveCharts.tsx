import { useId } from 'react';
import type { EdgeUnit, MarketFilter } from '../types';
import {
  computeLineChartGeometry,
  computeProbChartGeometry,
  computeValueChartGeometry,
} from '../utils/topFiveCharts';
import { displayBookName } from '../utils/signalSummary';
import { ChartContainer, type ChartConfig } from './ui/chart';
import {
  Bar,
  BarChart,
  ReferenceArea,
  ReferenceDot,
  ReferenceLine,
  Scatter,
  ScatterChart,
  XAxis,
  YAxis,
} from 'recharts';

/**
 * Rayado de los tramos negativos (no depender solo del color). Va en un SVG oculto de tamaño 0:
 * los `url(#id)` del gráfico de Recharts lo encuentran en el mismo documento.
 */
function HatchDefs({ id }: { id: string }) {
  return (
    <svg aria-hidden="true" focusable="false" width="0" height="0" className="absolute">
      <defs>
        <pattern
          id={id}
          width="4"
          height="4"
          patternUnits="userSpaceOnUse"
          patternTransform="rotate(45)"
        >
          <rect width="4" height="4" fill="var(--top5-chart-neg-soft)" />
          <line x1="0" y1="0" x2="0" y2="4" stroke="var(--top5-chart-neg)" strokeWidth="1.5" />
        </pattern>
      </defs>
    </svg>
  );
}

/** Marcador de rombo (Modelo) para `ReferenceDot` y `Scatter`. */
function diamondShape(fill: string, half: number) {
  return function Diamond(props: { cx?: number; cy?: number }) {
    const cx = props.cx ?? 0;
    const cy = props.cy ?? 0;
    return (
      <polygon
        points={`${cx},${cy - half} ${cx + half},${cy} ${cx},${cy + half} ${cx - half},${cy}`}
        fill={fill}
        stroke="var(--top5-chart-marker-stroke)"
        strokeWidth={half > 4 ? 1.5 : 0.8}
      />
    );
  };
}

export interface TopFiveProbChartProps {
  modelProbPct: number;
  equilibriumProbPct: number;
  gapPp: number;
  pushProbPct?: number;
  accentTone?: 'lime' | 'teal';
  isSkip?: boolean;
}

/**
 * Compact shadcn-pattern SVG bar chart comparing model probability vs market equilibrium
 * inside the Top 5 Prob. cell. Numbers render above; chart visualizes gap and 50% mark
 * without delaying data or relying solely on color.
 */
export function TopFiveProbChart({
  modelProbPct,
  equilibriumProbPct,
  gapPp,
  pushProbPct = 0,
  accentTone = 'teal',
  isSkip = false,
}: TopFiveProbChartProps) {
  const uid = useId().replace(/:/g, '');
  const hatchId = `prob-neg-hatch-${uid}`;
  const geo = computeProbChartGeometry({
    modelProbPct,
    equilibriumProbPct,
    gapPp,
    pushProbPct,
  });

  const posVar =
    !isSkip && accentTone === 'lime'
      ? 'var(--top5-chart-pick)'
      : 'var(--top5-chart-teal)';
  const chartColor =
    geo.tone === 'positive'
      ? posVar
      : geo.tone === 'negative'
        ? 'var(--top5-chart-neg)'
        : 'var(--top5-chart-neutral)';

  const config: ChartConfig = {
    prob: {
      label: 'Probabilidad modelo',
      color: chartColor,
    },
  };

  const data = [{ row: 'p', base: geo.baseWidthPct, gap: geo.gapWidthPct }];

  return (
    <figure className="m-0 mt-0.5 w-full sm:mt-1">
      <figcaption className="visually-hidden">{geo.srText}</figcaption>
      {geo.tone === 'negative' && <HatchDefs id={hatchId} />}
      <ChartContainer config={config} aria-hidden="true" className="h-3 w-full">
        <BarChart
          data={data}
          layout="vertical"
          margin={{ top: 0, right: 3, bottom: 0, left: 3 }}
          barCategoryGap={0}
          accessibilityLayer={false}
        >
          <XAxis type="number" domain={[0, 100]} hide />
          <YAxis type="category" dataKey="row" hide />
          <Bar
            dataKey="base"
            stackId="p"
            fill="var(--top5-chart-base-fill)"
            background={{ fill: 'var(--top5-chart-track)' }}
            barSize={6}
            isAnimationActive={false}
          />
          <Bar
            dataKey="gap"
            stackId="p"
            fill={geo.tone === 'negative' ? `url(#${hatchId})` : 'var(--color-prob)'}
            stroke="var(--color-prob)"
            strokeWidth={geo.tone === 'negative' ? 1 : 0}
            barSize={6}
            isAnimationActive={false}
          />
          <ReferenceLine
            x={50}
            stroke="var(--top5-chart-grid)"
            strokeDasharray="1.5 1.5"
            ifOverflow="visible"
          />
          <ReferenceLine
            x={geo.eqPct}
            stroke="var(--top5-chart-marker-curr)"
            strokeWidth={2}
            ifOverflow="visible"
          />
          <ReferenceDot
            x={geo.modelPct}
            y="p"
            r={4}
            ifOverflow="visible"
            shape={diamondShape('var(--color-prob)', 3)}
          />
        </BarChart>
      </ChartContainer>
    </figure>
  );
}

export interface TopFiveValueChartProps {
  evPct: number;
  bookmaker: string;
  accentTone?: 'lime' | 'teal';
  isSkip?: boolean;
}

/**
 * Compact zero-centered diverging EV bar chart (-15% .. 0% .. +15%)
 * inside the Top 5 Valor cell. Positive extends right; negative extends left with hatch pattern.
 */
export function TopFiveValueChart({
  evPct,
  bookmaker,
  accentTone = 'teal',
  isSkip = false,
}: TopFiveValueChartProps) {
  const uid = useId().replace(/:/g, '');
  const hatchId = `ev-neg-hatch-${uid}`;
  const geo = computeValueChartGeometry({ evPct, bookmaker });

  const posVar =
    !isSkip && accentTone === 'lime'
      ? 'var(--top5-chart-pick)'
      : 'var(--top5-chart-teal)';
  const chartColor =
    geo.direction === 'positive'
      ? posVar
      : geo.direction === 'negative'
        ? 'var(--top5-chart-neg)'
        : 'var(--top5-chart-neutral)';

  const config: ChartConfig = {
    value: {
      label: 'Valor esperado',
      color: chartColor,
    },
  };

  const data = [{ row: 'v', offset: geo.barLeftPct, bar: geo.barWidthPct }];

  return (
    <figure className="m-0 mt-0.5 w-full sm:mt-1">
      <figcaption className="visually-hidden">{geo.srText}</figcaption>
      {geo.direction === 'negative' && <HatchDefs id={hatchId} />}
      <ChartContainer config={config} aria-hidden="true" className="h-3 w-full">
        <BarChart
          data={data}
          layout="vertical"
          margin={{ top: 0, right: 3, bottom: 0, left: 3 }}
          barCategoryGap={0}
          accessibilityLayer={false}
        >
          <XAxis type="number" domain={[0, 100]} hide />
          <YAxis type="category" dataKey="row" hide />
          <Bar
            dataKey="offset"
            stackId="v"
            fill="transparent"
            background={{ fill: 'var(--top5-chart-track)' }}
            barSize={6}
            isAnimationActive={false}
          />
          <Bar
            dataKey="bar"
            stackId="v"
            fill={geo.direction === 'negative' ? `url(#${hatchId})` : 'var(--color-value)'}
            stroke="var(--color-value)"
            strokeWidth={geo.direction === 'negative' ? 1 : 0}
            barSize={6}
            isAnimationActive={false}
          />
          {[16.67, 83.33].map((x) => (
            <ReferenceLine key={x} x={x} stroke="var(--top5-chart-grid)" ifOverflow="visible" />
          ))}
          {geo.barWidthPct > 0 && (
            <ReferenceLine
              x={geo.tipPct}
              stroke="var(--color-value)"
              strokeWidth={2.5}
              ifOverflow="visible"
            />
          )}
          <ReferenceLine
            x={geo.zeroPct}
            stroke="var(--top5-chart-marker-curr)"
            strokeWidth={2}
            ifOverflow="visible"
          />
        </BarChart>
      </ChartContainer>
    </figure>
  );
}

export interface TopFiveLineChartProps {
  openingLine: number;
  currentLine: number;
  modelLine: number;
  edgePts: number;
  edgeUnit?: EdgeUnit;
  currentIsNoVig?: boolean;
  bookmaker: string;
  market: MarketFilter;
  sideLabel: string;
  handicapLine?: number | null;
  openingOdds?: number | null;
  currentOdds?: number | null;
  isSkip?: boolean;
  accentTone?: 'teal' | 'lime';
}

/**
 * Top 5 shadcn-pattern line/probability trajectory chart:
 * Apertura (hollow square) -> Momio actual (solid circle) -> Modelo (filled diamond),
 * with shaded/hatched model-vs-market edge band, subtle vertical gridlines, and
 * a 3-column HTML legend (>= 11px) safe at 360px.
 */
export function TopFiveLineChart({
  openingLine,
  currentLine,
  modelLine,
  edgePts,
  edgeUnit = 'pts',
  currentIsNoVig = true,
  bookmaker,
  market,
  sideLabel,
  handicapLine = null,
  openingOdds = null,
  currentOdds = null,
  isSkip = false,
  accentTone = 'teal',
}: TopFiveLineChartProps) {
  const uid = useId().replace(/:/g, '');
  const hatchId = `line-neg-hatch-${uid}`;
  const geo = computeLineChartGeometry({
    openingLine,
    currentLine,
    modelLine,
    edgePts,
    edgeUnit,
    currentIsNoVig,
    bookmaker,
    market,
    sideLabel,
    handicapLine,
    openingOdds,
    currentOdds,
    isSkip,
  });

  const useLime = geo.edgeTone === 'positive' && accentTone === 'lime';
  const modelToken =
    geo.edgeTone === 'positive'
      ? useLime
        ? 'var(--top5-chart-pick)'
        : 'var(--top5-chart-teal)'
      : geo.edgeTone === 'negative'
        ? 'var(--top5-chart-neg)'
        : 'var(--top5-chart-neutral)';

  const edgeSoftToken =
    geo.edgeTone === 'positive'
      ? useLime
        ? 'var(--top5-chart-pick-soft)'
        : 'var(--top5-chart-teal-soft)'
      : geo.edgeTone === 'negative'
        ? 'var(--top5-chart-neg-soft)'
        : 'var(--top5-chart-track)';

  const edgeTextClass =
    geo.edgeTone === 'positive'
      ? useLime
        ? 'top5-chart-tone-pick'
        : 'top5-chart-tone-teal'
      : geo.edgeTone === 'negative'
        ? 'top5-chart-tone-neg'
        : 'top5-chart-tone-neutral';

  const edgeBadgeClass =
    geo.edgeTone === 'positive'
      ? useLime
        ? 'top5-chart-badge-pick'
        : 'top5-chart-badge-teal'
      : geo.edgeTone === 'negative'
        ? 'top5-chart-badge-neg'
        : 'top5-chart-badge-neutral';

  const config: ChartConfig = {
    model: { label: 'Modelo', color: modelToken },
    edge: { label: 'Brecha', color: edgeSoftToken },
  };

  const edgeRight = Math.min(100, geo.edgeLeftPct + Math.max(1.5, geo.edgeWidthPct));

  return (
    <figure className="m-0 space-y-1 sm:space-y-1.5">
      <figcaption className="visually-hidden">{geo.srText}</figcaption>

      {/* Compact single-line axis title + directional edge pill */}
      <div className="flex items-center justify-between gap-2 text-caption">
        <span className="truncate font-medium text-[var(--text-muted)]">
          {geo.axisTitle} · {displayBookName(bookmaker)}
        </span>
        <span
          className={`mono-nums inline-flex shrink-0 items-center gap-1 rounded-full border px-2 py-0.5 text-caption leading-none font-bold ${edgeBadgeClass}`}
        >
          <span aria-hidden="true">{geo.edgeGlyph}</span>
          <span>{geo.edgeLabel}</span>
        </span>
      </div>

      {geo.edgeTone === 'negative' && <HatchDefs id={hatchId} />}
      {/* Trayectoria Apertura → Actual → Modelo (Recharts, sin texto: las cifras van en HTML) */}
      <ChartContainer config={config} aria-hidden="true" className="h-6 w-full">
        <ScatterChart margin={{ top: 0, right: 8, bottom: 0, left: 8 }} accessibilityLayer={false}>
          <XAxis type="number" dataKey="x" domain={[0, 100]} hide />
          <YAxis type="number" dataKey="y" domain={[-1, 1]} hide />
          {[6, 28, 50, 72, 94].map((x) => (
            <ReferenceLine
              key={x}
              x={x}
              stroke="var(--top5-chart-grid)"
              strokeDasharray="2 3"
              ifOverflow="visible"
            />
          ))}
          <ReferenceArea
            x1={0}
            x2={100}
            y1={-0.17}
            y2={0.17}
            fill="var(--top5-chart-track)"
            fillOpacity={1}
            ifOverflow="visible"
          />
          {geo.driftWidthPct > 0.7 && (
            <ReferenceLine
              segment={[
                { x: geo.driftLeftPct, y: 0 },
                { x: geo.driftLeftPct + geo.driftWidthPct, y: 0 },
              ]}
              stroke="var(--top5-chart-marker-open)"
              strokeWidth={1.75}
              strokeDasharray="3 2.5"
              ifOverflow="visible"
            />
          )}
          <ReferenceArea
            x1={geo.edgeLeftPct}
            x2={edgeRight}
            y1={-0.34}
            y2={0.34}
            fill={geo.edgeTone === 'negative' ? `url(#${hatchId})` : 'var(--color-edge)'}
            fillOpacity={1}
            stroke="var(--color-model)"
            strokeWidth={1.25}
            ifOverflow="visible"
          />
          <Scatter
            data={[{ x: geo.openPct, y: 0 }]}
            shape="square"
            fill="var(--card-inset)"
            stroke="var(--top5-chart-marker-open)"
            strokeWidth={2}
            isAnimationActive={false}
          />
          <Scatter
            data={[{ x: geo.currPct, y: 0 }]}
            shape="circle"
            fill="var(--top5-chart-marker-curr)"
            stroke="var(--top5-chart-marker-stroke)"
            strokeWidth={1.75}
            isAnimationActive={false}
          />
          <Scatter
            data={[{ x: geo.modelPct, y: 0 }]}
            shape={diamondShape('var(--color-model)', 6.5)}
            isAnimationActive={false}
          />
        </ScatterChart>
      </ChartContainer>

      {/* Non-overlapping 3-column HTML legend with matching shape swatches */}
      <dl className="mono-nums grid grid-cols-3 gap-1.5 text-caption sm:gap-2 sm:text-small">
        <div className="min-w-0">
          <dt className="flex items-center gap-1.5 text-[var(--text-muted)]">
            <span
              className="top5-chart-swatch-open inline-block h-2 w-2 shrink-0 rounded-[2px]"
              aria-hidden="true"
            />
            <span>Apertura</span>
          </dt>
          <dd className="font-semibold sm:mt-0.5 text-[var(--text-secondary)]">
            <span className="num block whitespace-nowrap">{geo.openDisplay.primary}</span>
            {geo.openDisplay.secondary && (
              <span className="num block text-caption font-normal text-[var(--text-muted)]">
                <span className="whitespace-nowrap">{geo.openDisplay.secondary}</span>
                {geo.openDisplay.secondaryTag && (
                  <span className="block whitespace-nowrap sm:inline">
                    <span className="hidden sm:inline"> </span>
                    {geo.openDisplay.secondaryTag}
                  </span>
                )}
              </span>
            )}
          </dd>
        </div>

        <div className="min-w-0">
          <dt className="flex items-center gap-1.5 whitespace-nowrap text-[var(--text-muted)]">
            <span
              className="top5-chart-swatch-curr inline-block h-2 w-2 shrink-0 rounded-full"
              aria-hidden="true"
            />
            <span className="sm:hidden">Actual</span>
            <span className="hidden sm:inline">Momio actual</span>
          </dt>
          <dd className="font-semibold sm:mt-0.5 text-[var(--text-primary)]">
            <span className="num block whitespace-nowrap">{geo.currDisplay.primary}</span>
            {geo.currDisplay.secondary && (
              <span className="num block text-caption font-normal text-[var(--text-muted)]">
                <span className="whitespace-nowrap">{geo.currDisplay.secondary}</span>
                {geo.currDisplay.secondaryTag && (
                  <span className="block whitespace-nowrap sm:inline">
                    <span className="hidden sm:inline"> </span>
                    {geo.currDisplay.secondaryTag}
                  </span>
                )}
              </span>
            )}
          </dd>
        </div>

        <div className="min-w-0 text-right">
          <dt className="flex items-center justify-end gap-1.5 whitespace-nowrap text-[var(--text-muted)]">
            <span
              className="top5-chart-swatch-model inline-block h-2 w-2 shrink-0 rotate-45 rounded-[1px]"
              style={{ backgroundColor: modelToken }}
              aria-hidden="true"
            />
            <span>{geo.isProbAxis ? 'Precio justo' : 'Modelo'}</span>
          </dt>
          <dd className={`font-semibold sm:mt-0.5 ${edgeTextClass}`}>
            <span className="num block whitespace-nowrap">{geo.modelDisplay.primary}</span>
            {geo.modelDisplay.secondary && (
              <span className="num block text-caption font-normal text-[var(--text-muted)]">
                <span className="whitespace-nowrap">{geo.modelDisplay.secondary}</span>
                {geo.modelDisplay.secondaryTag && (
                  <span className="block whitespace-nowrap sm:inline">
                    <span className="hidden sm:inline"> </span>
                    {geo.modelDisplay.secondaryTag}
                  </span>
                )}
              </span>
            )}
          </dd>
        </div>
      </dl>
    </figure>
  );
}
