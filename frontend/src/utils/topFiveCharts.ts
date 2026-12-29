import type { EdgeUnit, MarketFilter } from '../types';
import {
  displayBookName,
  formatAxisEdgeLabel,
  formatAxisMarker,
  formatAxisMarkerSecondary,
  formatCompactEdgeValue,
  formatGapPp,
  type AxisMarkerDisplay,
} from './signalSummary';

export type ChartTone = 'positive' | 'negative' | 'neutral';

export interface ProbChartGeometry {
  modelPct: number;
  eqPct: number;
  baseWidthPct: number;
  gapLeftPct: number;
  gapWidthPct: number;
  tone: ChartTone;
  srText: string;
}

export interface ValueChartGeometry {
  zeroPct: number;
  barLeftPct: number;
  barWidthPct: number;
  tipPct: number;
  direction: ChartTone;
  capped: boolean;
  srText: string;
}

/** Cifra grande + dato chico de una columna (Abrió · Momio actual · Modelo). */
export interface LineChartCell {
  value: string;
  sub: string;
}

export interface LineChartGeometry {
  axisTitle: string;
  isProbAxis: boolean;
  isPuckLine: boolean;
  openPct: number;
  currPct: number;
  modelPct: number;
  driftLeftPct: number;
  driftWidthPct: number;
  edgeLeftPct: number;
  edgeWidthPct: number;
  edgeTone: ChartTone;
  edgeGlyph: '▲' | '▼' | '●';
  edgeLabel: string;
  openDisplay: AxisMarkerDisplay;
  currDisplay: AxisMarkerDisplay;
  modelDisplay: AxisMarkerDisplay;
  openCell: LineChartCell;
  currCell: LineChartCell;
  modelCell: LineChartCell;
  /** Brecha en palabras: «+8.5 pts a favor», «−4.0 pts en contra». */
  edgeText: string;
  /** Pie de la gráfica: de quién es el momio y qué son los porcentajes. */
  footLabel: string;
  srText: string;
}

const EV_SCALE_MAX = 25;

/**
 * Separa «-13.5 (-114)» en cifra y momio. En puck line las tres columnas comparten hándicap
 * (ya va en el título), así que la cifra es el momio y el dato chico, su probabilidad.
 */
function toCell(disp: AxisMarkerDisplay): LineChartCell {
  const match = /^(\S+) \((\S+)\)$/.exec(disp.primary);
  const cell = match
    ? disp.secondary
      ? { value: match[2], sub: disp.secondary }
      : { value: match[1], sub: match[2] }
    : { value: disp.primary, sub: disp.secondary ?? '' };
  return { value: cell.value.replace(/^-/, '−'), sub: cell.sub.replace(/^-/, '−') };
}

function clampPct(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return Math.min(100, Math.max(0, v));
}

export function computeProbChartGeometry(params: {
  modelProbPct: number;
  equilibriumProbPct: number;
  gapPp: number;
  pushProbPct?: number;
}): ProbChartGeometry {
  const { modelProbPct, equilibriumProbPct, gapPp, pushProbPct = 0 } = params;
  const modelPct = clampPct(modelProbPct);
  const eqPct = clampPct(equilibriumProbPct);
  const baseWidthPct = Math.min(modelPct, eqPct);
  const diff = Math.abs(modelPct - eqPct);
  const tone: ChartTone =
    gapPp > 0.05 ? 'positive' : gapPp < -0.05 ? 'negative' : 'neutral';
  const gapLeftPct = baseWidthPct;
  const gapWidthPct = tone === 'neutral' && diff < 0.05 ? 0 : Math.max(1.8, diff);

  const relation =
    tone === 'positive'
      ? 'ventaja a favor del modelo'
      : tone === 'negative'
        ? 'modelo por debajo del equilibrio'
        : 'sin brecha frente al equilibrio';
  const pushNote = pushProbPct >= 0.05 ? ` con ${pushProbPct.toFixed(1)}% de empate` : '';
  const srText =
    `Gráfica de probabilidad: modelo en ${modelProbPct.toFixed(1)}% frente a equilibrio del momio ` +
    `en ${equilibriumProbPct.toFixed(1)}% (${formatGapPp(gapPp)}, ${relation}${pushNote}).`;

  return {
    modelPct,
    eqPct,
    baseWidthPct,
    gapLeftPct,
    gapWidthPct,
    tone,
    srText,
  };
}

export function computeValueChartGeometry(params: {
  evPct: number;
  bookmaker: string;
}): ValueChartGeometry {
  const { evPct, bookmaker } = params;
  const direction: ChartTone =
    evPct > 0.05 ? 'positive' : evPct < -0.05 ? 'negative' : 'neutral';
  const absEv = Number.isFinite(evPct) ? Math.abs(evPct) : 0;
  const capped = absEv > EV_SCALE_MAX;
  const rawHalfWidth = (Math.min(EV_SCALE_MAX, absEv) / EV_SCALE_MAX) * 50;
  const barWidthPct = direction === 'neutral' ? 0 : Math.max(3, rawHalfWidth);
  const zeroPct = 50;
  const barLeftPct = direction === 'negative' ? zeroPct - barWidthPct : zeroPct;
  const tipPct = direction === 'negative' ? barLeftPct : zeroPct + barWidthPct;

  const evFormatted =
    evPct >= 0 ? `+${evPct.toFixed(1)}%` : `−${Math.abs(evPct).toFixed(1)}%`;
  const bookLabel = displayBookName(bookmaker);
  const dirDesc =
    direction === 'positive'
      ? 'positivo a la derecha del cero'
      : direction === 'negative'
        ? 'negativo a la izquierda del cero'
        : 'neutral en cero';
  const capNote = capped ? ` (escala acotada a ±${EV_SCALE_MAX}%)` : '';
  const srText = `Gráfica de valor esperado: ${evFormatted} en ${bookLabel}, ${dirDesc}${capNote}.`;

  return {
    zeroPct,
    barLeftPct,
    barWidthPct,
    tipPct,
    direction,
    capped,
    srText,
  };
}

export function computeLineChartGeometry(params: {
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
}): LineChartGeometry {
  const {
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
  } = params;

  const isProbAxis = edgeUnit === 'prob_pct' || market === 'moneyline';
  const isTotals = market === 'totals' || market === 'totals_1h';
  const isFirstHalf = market === 'spreads_1h' || market === 'totals_1h';
  const isPuckLine = isProbAxis && market !== 'moneyline' && handicapLine !== null;

  const openDisplay = formatAxisMarker({
    val: openingLine,
    isProbAxis,
    isTotals,
    handicapLine: isPuckLine ? handicapLine : null,
    explicitOdds: openingOdds,
    probKind: isProbAxis ? 'no_vig' : undefined,
  });
  const currDisplay = formatAxisMarker({
    val: currentLine,
    isProbAxis,
    isTotals,
    handicapLine: isPuckLine ? handicapLine : null,
    explicitOdds: currentOdds,
    probKind: isProbAxis ? (currentIsNoVig ? 'no_vig' : 'implied') : undefined,
  });
  const modelDisplay = formatAxisMarker({
    val: modelLine,
    isProbAxis,
    isTotals,
    handicapLine: isPuckLine ? handicapLine : null,
    probKind: isProbAxis ? 'model' : undefined,
  });

  const values = [openingLine, currentLine, modelLine];
  const rawMin = Math.min(...values);
  const rawMax = Math.max(...values);
  const minSpan = isProbAxis ? 8.0 : edgeUnit === 'goals' ? 1.0 : 2.0;
  const rawSpan = Math.max(minSpan, rawMax - rawMin);
  const pad = rawSpan * 0.16;
  const minVal = rawMin - pad;
  const maxVal = rawMax + pad;
  const totalSpan = Math.max(0.1, maxVal - minVal);

  // Hacia la derecha siempre es a favor: si la ventaja cae del otro lado, el eje se voltea.
  const modelDelta = modelLine - currentLine;
  const flip =
    Math.abs(edgePts) > 0.05 && Math.abs(modelDelta) > 1e-6
      ? modelDelta * edgePts < 0
      : !isProbAxis && !isTotals;
  const toPct = (val: number) => {
    const pct = ((val - minVal) / totalSpan) * 100;
    return Math.min(94, Math.max(6, flip ? 100 - pct : pct));
  };

  const openPct = toPct(openingLine);
  const currPct = toPct(currentLine);
  const modelPct = toPct(modelLine);

  const driftLeftPct = Math.min(openPct, currPct);
  const driftWidthPct = Math.abs(currPct - openPct);
  const edgeLeftPct = Math.min(currPct, modelPct);
  const edgeWidthPct = Math.max(2, Math.abs(modelPct - currPct));

  const edgeTone: ChartTone =
    !isSkip && edgePts > 0.05
      ? 'positive'
      : !isSkip && edgePts < -0.05
        ? 'negative'
        : 'neutral';
  const edgeGlyph = edgeTone === 'positive' ? '▲' : edgeTone === 'negative' ? '▼' : '●';
  const edgeLabel = formatAxisEdgeLabel(edgePts, edgeUnit, currentIsNoVig);

  const axisTitle =
    market === 'moneyline'
      ? 'Moneyline'
      : isPuckLine
        ? 'Puck line'
        : isProbAxis
          ? 'Probabilidad'
          : isFirstHalf
            ? 'Línea 1H'
            : 'Línea';

  const edgeText = isSkip
    ? edgeLabel
    : Math.abs(edgePts) <= 0.05
      ? 'Sin ventaja'
      : `${formatCompactEdgeValue(edgePts, edgeUnit)} ${edgePts > 0 ? 'a favor' : 'en contra'}`;
  const oddsLabel = `Momio ${displayBookName(bookmaker)}`;
  const footLabel = isProbAxis
    ? `${oddsLabel} · % ${currentIsNoVig ? 'sin vig' : 'impl.'}`
    : oddsLabel;

  const fmtSr = (d: AxisMarkerDisplay) => {
    const sec = formatAxisMarkerSecondary(d);
    return sec ? `${d.primary} (${sec})` : d.primary;
  };
  const srText =
    `${axisTitle} para ${sideLabel}: apertura ${fmtSr(openDisplay)}, momio actual ` +
    `(${displayBookName(bookmaker)}) ${fmtSr(currDisplay)}, ${isProbAxis ? 'precio justo del modelo' : 'modelo'} ${fmtSr(modelDisplay)}. ` +
    `Brecha: ${edgeLabel}.`;

  return {
    axisTitle,
    isProbAxis,
    isPuckLine,
    openPct,
    currPct,
    modelPct,
    driftLeftPct,
    driftWidthPct,
    edgeLeftPct,
    edgeWidthPct,
    edgeTone,
    edgeGlyph,
    edgeLabel,
    openDisplay,
    currDisplay,
    modelDisplay,
    openCell: toCell(openDisplay),
    currCell: toCell(currDisplay),
    modelCell: toCell(modelDisplay),
    edgeText,
    footLabel,
    srText,
  };
}
