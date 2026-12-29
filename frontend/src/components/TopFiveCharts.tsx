import type { CSSProperties } from 'react';
import type { EdgeUnit, MarketFilter } from '../types';
import {
  computeLineChartGeometry,
  computeProbChartGeometry,
  computeValueChartGeometry,
  type ChartTone,
} from '../utils/topFiveCharts';

/**
 * Gráficas de la tarjeta del Top 5 en HTML y CSS (`.t5-*` en index.css), sin librería.
 * Cada una es un renglón: cifras en HTML arriba y una pista de 0 a 100 % abajo. Lo visible va
 * `aria-hidden`; el `figcaption` lee la gráfica completa. Lo negativo lleva rayado además de color.
 */
type T5Tone = 'pick' | 'teal' | 'neg' | 'neutral';

function toneOf(tone: ChartTone, accentTone: 'lime' | 'teal', isSkip = false): T5Tone {
  if (tone === 'negative') return 'neg';
  // SKIP nunca se pinta a favor: no hay que insinuar que vale la pena.
  if (tone === 'neutral' || isSkip) return 'neutral';
  return accentTone === 'lime' ? 'pick' : 'teal';
}

const at = (left: number, width?: number): CSSProperties =>
  width === undefined ? { left: `${left}%` } : { left: `${left}%`, width: `${width}%` };

export interface TopFiveProbChartProps {
  modelProbPct: number;
  equilibriumProbPct: number;
  gapPp: number;
  pushProbPct?: number;
  accentTone?: 'lime' | 'teal';
  isSkip?: boolean;
}

/** Probabilidad del modelo contra la que pide el momio (la raya), de 0 a 100 %. */
export function TopFiveProbChart({
  modelProbPct,
  equilibriumProbPct,
  gapPp,
  pushProbPct = 0,
  accentTone = 'teal',
  isSkip = false,
}: TopFiveProbChartProps) {
  const geo = computeProbChartGeometry({ modelProbPct, equilibriumProbPct, gapPp, pushProbPct });

  return (
    <figure className="m-0" data-t5-tone={toneOf(geo.tone, accentTone, isSkip)}>
      <figcaption className="visually-hidden">{geo.srText}</figcaption>
      <div aria-hidden="true">
        <div className="t5-row">
          <span className="whitespace-nowrap">
            <span className="t5-figure">{modelProbPct.toFixed(1)}%</span> de ganar
          </span>
          <span className="whitespace-nowrap">
            necesitas <span className="num text-[var(--text-secondary)]">{equilibriumProbPct.toFixed(1)}%</span>
          </span>
        </div>
        <span className="t5-plot">
          <i className="t5-rail" />
          <i className="t5-base" style={{ width: `${geo.baseWidthPct}%` }} />
          <i className="t5-band" style={at(geo.gapLeftPct, geo.gapWidthPct)} />
          <i className="t5-tick" style={at(geo.eqPct)} />
        </span>
      </div>
    </figure>
  );
}

export interface TopFiveValueChartProps {
  evPct: number;
  bookmaker: string;
  accentTone?: 'lime' | 'teal';
  isSkip?: boolean;
}

/** Valor esperado centrado en cero, de −25 % a +25 %; una punta marca lo que se sale. */
export function TopFiveValueChart({
  evPct,
  bookmaker,
  accentTone = 'teal',
  isSkip = false,
}: TopFiveValueChartProps) {
  const geo = computeValueChartGeometry({ evPct, bookmaker });
  const sign = evPct < 0 ? '−' : '+';
  const abs = Math.abs(evPct);

  return (
    <figure className="m-0" data-t5-tone={toneOf(geo.direction, accentTone, isSkip)}>
      <figcaption className="visually-hidden">{geo.srText}</figcaption>
      <div aria-hidden="true">
        <div className="t5-row">
          <span className="whitespace-nowrap">
            <span className="t5-figure t5-ink">{`${sign}${abs.toFixed(1)}%`}</span> de valor
          </span>
          <span className="whitespace-nowrap">
            <span className="num text-[var(--text-secondary)]">{`${sign}$${abs.toFixed(2)}`}</span> por cada
            $100
          </span>
        </div>
        <span className="t5-plot">
          <i className="t5-rail" />
          <i className="t5-band" style={at(geo.barLeftPct, geo.barWidthPct)} />
          {geo.capped && (
            <i className="t5-over" data-side={geo.direction === 'negative' ? 'left' : 'right'} />
          )}
          <i className="t5-tick" style={at(geo.zeroPct)} />
        </span>
      </div>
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
 * Abrió (cuadro) → Momio actual (círculo) → Modelo (rombo): una fila de tres columnas del mismo
 * tamaño y, abajo, el recorrido. Hacia la derecha siempre es a favor.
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
  const columns = [
    { key: 'open', label: 'Abrió', cell: geo.openCell },
    {
      key: 'curr',
      label: (
        <>
          <span className="sm:hidden">Actual</span>
          <span className="hidden sm:inline">Momio actual</span>
        </>
      ),
      cell: geo.currCell,
    },
    { key: 'model', label: geo.isProbAxis ? 'Precio justo' : 'Modelo', cell: geo.modelCell },
  ];

  return (
    <figure className="t5-line m-0" data-t5-tone={toneOf(geo.edgeTone, accentTone, isSkip)}>
      <figcaption className="visually-hidden">{geo.srText}</figcaption>
      <div aria-hidden="true">
        <div className="grid grid-cols-3 gap-2">
          {columns.map(({ key, label, cell }) => (
            <div key={key} data-t5-col={key} className="min-w-0">
              <p className="flex items-center gap-1.5 text-caption whitespace-nowrap text-[var(--text-secondary)]">
                <span className="t5-key" />
                {label}
              </p>
              <p className="flex items-baseline gap-1 whitespace-nowrap sm:gap-1.5">
                <span className="t5-price">{cell.value}</span>
                {cell.sub && (
                  <span className="num text-caption text-[var(--text-muted)]">{cell.sub}</span>
                )}
              </p>
            </div>
          ))}
        </div>
        <span className="t5-plot mt-1">
          <i className="t5-rail" />
          {geo.driftWidthPct > 0.7 && (
            <i className="t5-drift" style={at(geo.driftLeftPct, geo.driftWidthPct)} />
          )}
          <i className="t5-band" style={at(geo.edgeLeftPct, geo.edgeWidthPct)} />
          <i className="t5-open" style={at(geo.openPct)} />
          <i className="t5-curr" style={at(geo.currPct)} />
          <i className="t5-model" style={at(geo.modelPct)} />
        </span>
        <div className="mt-1 flex items-baseline justify-between gap-2 text-caption">
          <span className="truncate text-[var(--text-muted)]">{geo.footLabel}</span>
          <strong className="t5-ink shrink-0 font-bold">{geo.edgeText}</strong>
        </div>
      </div>
    </figure>
  );
}
