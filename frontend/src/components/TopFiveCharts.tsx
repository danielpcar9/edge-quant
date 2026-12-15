import { useId } from 'react';
import type { EdgeUnit, MarketFilter } from '../types';
import {
  computeLineChartGeometry,
  computeProbChartGeometry,
  computeValueChartGeometry,
} from '../utils/topFiveCharts';
import { displayBookName } from '../utils/signalSummary';
import { ChartContainer, type ChartConfig } from './ui/chart';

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

  // Scale 0..100% into viewBox width 120 (safe padding 2..118 for crisp markers)
  const toX = (pct: number) => 2 + (pct / 100) * 116;
  const baseW = Math.max(0, (geo.baseWidthPct / 100) * 116);
  const gapX = toX(geo.gapLeftPct);
  const gapW = (geo.gapWidthPct / 100) * 116;
  const eqX = toX(geo.eqPct);
  const modelX = toX(geo.modelPct);

  return (
    <ChartContainer config={config} className="mt-0.5 w-full sm:mt-1">
      <figcaption className="visually-hidden">{geo.srText}</figcaption>
      <svg
        aria-hidden="true"
        focusable="false"
        viewBox="0 0 120 12"
        className="block h-3 w-full"
      >
        <defs>
          <pattern
            id={hatchId}
            width="4"
            height="4"
            patternUnits="userSpaceOnUse"
            patternTransform="rotate(45)"
          >
            <line
              x1="0"
              y1="0"
              x2="0"
              y2="4"
              stroke="var(--top5-chart-marker-stroke)"
              strokeWidth="1.5"
              strokeOpacity="0.65"
            />
          </pattern>
        </defs>

        {/* Full 0..100% track */}
        <rect
          x="2"
          y="3"
          width="116"
          height="6"
          rx="3"
          fill="var(--top5-chart-track)"
        />

        {/* 50% benchmark tick */}
        <line
          x1="60"
          y1="1"
          x2="60"
          y2="11"
          stroke="var(--top5-chart-grid)"
          strokeWidth="1"
          strokeDasharray="1.5 1.5"
        />

        {/* Shared base fill up to min(model, equilibrium) */}
        {baseW > 0 && (
          <rect
            x="2"
            y="3"
            width={baseW}
            height="6"
            rx="2"
            fill="var(--top5-chart-base-fill)"
          />
        )}

        {/* Highlighted edge gap between equilibrium and model */}
        {gapW > 0 && (
          <>
            <rect
              x={gapX}
              y="2.5"
              width={gapW}
              height="7"
              rx="2"
              fill="var(--color-prob)"
            />
            {geo.tone === 'negative' && (
              <rect
                x={gapX}
                y="2.5"
                width={gapW}
                height="7"
                rx="2"
                fill={`url(#${hatchId})`}
              />
            )}
          </>
        )}

        {/* Equilibrium tick marker (distinct vertical bar) */}
        <rect
          x={eqX - 0.9}
          y="1"
          width="1.8"
          height="10"
          rx="0.9"
          fill="var(--top5-chart-marker-curr)"
          stroke="var(--top5-chart-marker-stroke)"
          strokeWidth="0.6"
        />

        {/* Model endpoint diamond marker */}
        <polygon
          points={`${modelX},1.5 ${modelX + 2.8},6 ${modelX},10.5 ${modelX - 2.8},6`}
          fill="var(--color-prob)"
          stroke="var(--top5-chart-marker-stroke)"
          strokeWidth="0.8"
        />
      </svg>
    </ChartContainer>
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

  const toX = (pct: number) => 2 + (pct / 100) * 116;
  const zeroX = toX(geo.zeroPct);
  const barX = toX(geo.barLeftPct);
  const barW = (geo.barWidthPct / 100) * 116;
  const tipX = toX(geo.tipPct);

  return (
    <ChartContainer config={config} className="mt-0.5 w-full sm:mt-1">
      <figcaption className="visually-hidden">{geo.srText}</figcaption>
      <svg
        aria-hidden="true"
        focusable="false"
        viewBox="0 0 120 12"
        className="block h-3 w-full"
      >
        <defs>
          <pattern
            id={hatchId}
            width="4"
            height="4"
            patternUnits="userSpaceOnUse"
            patternTransform="rotate(45)"
          >
            <line
              x1="0"
              y1="0"
              x2="0"
              y2="4"
              stroke="var(--top5-chart-marker-stroke)"
              strokeWidth="1.5"
              strokeOpacity="0.65"
            />
          </pattern>
        </defs>

        {/* Full -15%..+15% track */}
        <rect
          x="2"
          y="3"
          width="116"
          height="6"
          rx="3"
          fill="var(--top5-chart-track)"
        />

        {/* -10% and +10% grid ticks */}
        <line
          x1={toX(16.67)}
          y1="2"
          x2={toX(16.67)}
          y2="10"
          stroke="var(--top5-chart-grid)"
          strokeWidth="0.9"
        />
        <line
          x1={toX(83.33)}
          y1="2"
          x2={toX(83.33)}
          y2="10"
          stroke="var(--top5-chart-grid)"
          strokeWidth="0.9"
        />

        {/* Diverging EV bar from 0% */}
        {barW > 0 && (
          <>
            <rect
              x={barX}
              y="2.5"
              width={barW}
              height="7"
              rx="2"
              fill="var(--color-value)"
            />
            {geo.direction === 'negative' && (
              <rect
                x={barX}
                y="2.5"
                width={barW}
                height="7"
                rx="2"
                fill={`url(#${hatchId})`}
              />
            )}
            <rect
              x={tipX - 1.1}
              y="1.5"
              width="2.2"
              height="9"
              rx="1.1"
              fill="var(--color-value)"
              stroke="var(--top5-chart-marker-stroke)"
              strokeWidth="0.6"
            />
          </>
        )}

        {/* Central 0% neutral zero-axis */}
        <rect
          x={zeroX - 0.9}
          y="0.5"
          width="1.8"
          height="11"
          rx="0.9"
          fill="var(--top5-chart-marker-curr)"
          stroke="var(--top5-chart-marker-stroke)"
          strokeWidth="0.5"
        />
      </svg>
    </ChartContainer>
  );
}

export interface TopFiveLineChartProps {
  openingLine: number;
  currentLine: number;
  modelLine: number;
  edgePts: number;
  edgeUnit?: EdgeUnit;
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

  // Map 0..100% into SVG viewBox 280x26
  const toX = (pct: number) => (pct / 100) * 280;
  const openX = toX(geo.openPct);
  const currX = toX(geo.currPct);
  const modelX = toX(geo.modelPct);
  const driftX = toX(geo.driftLeftPct);
  const driftW = (geo.driftWidthPct / 100) * 280;
  const edgeX = toX(geo.edgeLeftPct);
  const edgeW = Math.max(4, (geo.edgeWidthPct / 100) * 280);

  return (
    <ChartContainer config={config} className="space-y-1 sm:space-y-1.5">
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

      {/* Trajectory dumbbell SVG (zero <text>, all text in crisp HTML below) */}
      <svg
        aria-hidden="true"
        focusable="false"
        viewBox="0 0 280 24"
        className="block h-6 w-full"
      >
        <defs>
          <pattern
            id={hatchId}
            width="5"
            height="5"
            patternUnits="userSpaceOnUse"
            patternTransform="rotate(45)"
          >
            <line
              x1="0"
              y1="0"
              x2="0"
              y2="5"
              stroke="var(--top5-chart-neg)"
              strokeWidth="1.4"
              strokeOpacity="0.65"
            />
          </pattern>
        </defs>

        {/* Subtle Cartesian vertical gridlines */}
        {[17, 78, 140, 202, 263].map((gx) => (
          <line
            key={gx}
            x1={gx}
            y1="2"
            x2={gx}
            y2="22"
            stroke="var(--top5-chart-grid)"
            strokeWidth="1"
            strokeDasharray="2 3"
          />
        ))}

        {/* Base rail */}
        <rect
          x="10"
          y="10"
          width="260"
          height="4"
          rx="2"
          fill="var(--top5-chart-track)"
        />

        {/* Market movement dashed line: Apertura -> Momio actual */}
        {driftW > 2 && (
          <line
            x1={driftX}
            y1="12"
            x2={driftX + driftW}
            y2="12"
            stroke="var(--top5-chart-marker-open)"
            strokeWidth="1.75"
            strokeDasharray="3 2.5"
          />
        )}

        {/* Shaded model edge band: Momio actual -> Modelo */}
        <rect
          x={edgeX}
          y="8"
          width={edgeW}
          height="8"
          rx="4"
          fill="var(--color-edge)"
          stroke="var(--color-model)"
          strokeWidth="1.25"
        />
        {geo.edgeTone === 'negative' && (
          <rect
            x={edgeX}
            y="8"
            width={edgeW}
            height="8"
            rx="4"
            fill={`url(#${hatchId})`}
          />
        )}

        {/* Marker 1: Apertura (hollow square) */}
        <rect
          x={openX - 4}
          y="8"
          width="8"
          height="8"
          rx="1.5"
          fill="var(--card-inset)"
          stroke="var(--top5-chart-marker-open)"
          strokeWidth="2"
        />

        {/* Marker 2: Momio actual (solid circle) */}
        <circle
          cx={currX}
          cy="12"
          r="4.5"
          fill="var(--top5-chart-marker-curr)"
          stroke="var(--top5-chart-marker-stroke)"
          strokeWidth="1.75"
        />

        {/* Marker 3: Modelo (filled diamond) */}
        <polygon
          points={`${modelX},5.5 ${modelX + 6.5},12 ${modelX},18.5 ${modelX - 6.5},12`}
          fill="var(--color-model)"
          stroke="var(--top5-chart-marker-stroke)"
          strokeWidth="1.5"
        />
      </svg>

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
                {geo.openDisplay.secondary}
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
                {geo.currDisplay.secondary}
              </span>
            )}
          </dd>
        </div>

        <div className="min-w-0 text-right">
          <dt className="flex items-center justify-end gap-1.5 text-[var(--text-muted)]">
            <span
              className="top5-chart-swatch-model inline-block h-2 w-2 shrink-0 rotate-45 rounded-[1px]"
              style={{ backgroundColor: modelToken }}
              aria-hidden="true"
            />
            <span>Modelo</span>
          </dt>
          <dd className={`font-semibold sm:mt-0.5 ${edgeTextClass}`}>
            <span className="num block whitespace-nowrap">{geo.modelDisplay.primary}</span>
            {geo.modelDisplay.secondary && (
              <span className="num block text-caption font-normal text-[var(--text-muted)]">
                {geo.modelDisplay.secondary}
              </span>
            )}
          </dd>
        </div>
      </dl>
    </ChartContainer>
  );
}
