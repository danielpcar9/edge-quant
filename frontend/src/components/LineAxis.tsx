import type { EdgeUnit, MarketFilter } from '../types';
import {
  displayBookName,
  formatAxisEdgeLabel,
  formatAxisMarker,
  formatAxisMarkerSecondary,
} from '../utils/signalSummary';

interface LineAxisProps {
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
  compact?: boolean;
  hideCallout?: boolean;
  accentTone?: 'teal' | 'lime';
}

/**
 * Horizontal 3-marker line/probability comparison axis (Apertura, Momio actual, Modelo)
 * shading the gap between current market price and model fair projection.
 * Works across Moneyline, Spreads/Puck Line, and Over/Under with a full screen-reader text alternative.
 */
export function LineAxis({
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
  compact = false,
  hideCallout = false,
  accentTone = 'teal',
}: LineAxisProps) {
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

  const openSecondary = formatAxisMarkerSecondary(openDisplay);
  const currSecondary = formatAxisMarkerSecondary(currDisplay);
  const modelSecondary = formatAxisMarkerSecondary(modelDisplay);

  const fmtSr = (d: { primary: string; secondary?: string; secondaryTag?: string }) => {
    const sec = formatAxisMarkerSecondary(d);
    return sec ? `${d.primary} (${sec})` : d.primary;
  };

  const values = [openingLine, currentLine, modelLine];
  const rawMin = Math.min(...values);
  const rawMax = Math.max(...values);
  const minSpan = isProbAxis ? 8.0 : edgeUnit === 'goals' ? 1.0 : 2.0;
  const rawSpan = Math.max(minSpan, rawMax - rawMin);
  const pad = rawSpan * 0.16;
  const minVal = rawMin - pad;
  const maxVal = rawMax + pad;
  const totalSpan = Math.max(0.1, maxVal - minVal);

  const toPct = (val: number) =>
    Math.min(96, Math.max(4, ((val - minVal) / totalSpan) * 100));

  const openPct = toPct(openingLine);
  const currPct = toPct(currentLine);
  const modelPct = toPct(modelLine);

  const gapLeft = Math.min(currPct, modelPct);
  const gapWidth = Math.max(1.5, Math.abs(modelPct - currPct));
  const gapCenter = gapLeft + gapWidth / 2;

  const isPositive = edgePts > 0.05 && !isSkip;
  const isNegative = edgePts < -0.05 && !isSkip;
  const useLime = isPositive && accentTone === 'lime';

  const gapBarClass = useLime
    ? 'bg-[#C8F135]/70'
    : isPositive
      ? 'bg-teal-400/60'
      : isNegative
        ? 'bg-rose-400/55'
        : 'bg-white/25';

  const gapBadgeClass = useLime
    ? 'border-[#C8F135]/50 bg-[#C8F135]/15 text-[#C8F135]'
    : isPositive
      ? 'border-teal-400/45 bg-teal-500/15 text-teal-300'
      : isNegative
        ? 'border-rose-400/45 bg-rose-500/15 text-rose-200'
        : 'border-white/15 bg-white/[0.06] text-[#D1D5DB]';

  const modelDotClass = useLime
    ? 'bg-[#C8F135] ring-2 ring-[#C8F135]/40'
    : isPositive
      ? 'bg-teal-400 ring-2 ring-teal-400/35'
      : isNegative
        ? 'bg-rose-400 ring-2 ring-rose-400/35'
        : 'bg-[#D1D5DB] ring-2 ring-white/20';

  const edgeLabel = formatAxisEdgeLabel(edgePts, edgeUnit, currentIsNoVig);
  const compactCallout = isProbAxis
    ? `${edgePts >= 0 ? '+' : '−'}${Math.abs(edgePts).toFixed(1)}%`
    : `${edgePts >= 0 ? '+' : '−'}${Math.abs(edgePts).toFixed(edgeUnit === 'goals' ? 2 : 1)}`;
  const axisTitle =
    market === 'moneyline'
      ? 'Moneyline: apertura, momio actual y modelo'
      : isPuckLine
        ? 'Puck line: apertura, momio actual y modelo'
        : isProbAxis
          ? 'Probabilidad: apertura, actual y modelo'
          : isFirstHalf
            ? 'Línea 1H: apertura, momio actual y modelo'
            : 'Línea: apertura, momio actual y modelo';
  const modelColLabel = isProbAxis ? 'Precio justo' : 'Modelo';
  const srSummary = `${axisTitle} para ${sideLabel}: apertura ${fmtSr(openDisplay)}, momio actual (${displayBookName(bookmaker)}) ${fmtSr(currDisplay)}, ${isProbAxis ? 'precio justo del modelo' : 'modelo'} ${fmtSr(modelDisplay)}. Brecha: ${edgeLabel}.`;

  return (
    <div className={compact ? 'space-y-1.5' : 'space-y-2.5'}>
      {!compact && (
        <div className="flex flex-wrap items-center justify-between gap-2 text-small">
          <span className="font-semibold text-[#D1D5DB]">{axisTitle}</span>
          <span className={`mono-nums rounded-full border px-2 py-0.5 text-small font-bold ${gapBadgeClass}`}>
            {edgeLabel}
          </span>
        </div>
      )}

      {/* Screen-reader accessible text alternative */}
      <p className="visually-hidden">{srSummary}</p>

      {/* Visual horizontal 3-marker axis */}
      <div
        aria-hidden="true"
        className={
          hideCallout
            ? 'relative py-1.5'
            : compact
              ? 'relative pt-2.5 pb-1'
              : 'relative pt-3 pb-2'
        }
      >
        {/* Base track */}
        <div className="relative h-2 w-full rounded-full bg-white/[0.10]">
          {/* Shaded gap between Momio actual and Modelo */}
          <div
            className={`absolute top-0 h-full rounded-full ${gapBarClass}`}
            style={{ left: `${gapLeft}%`, width: `${gapWidth}%` }}
          />

          {/* Marker 1: Apertura */}
          <span
            className="absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-[#9CA3AF] bg-[#090A0D]"
            style={{ left: `${openPct}%` }}
          />

          {/* Marker 2: Momio actual */}
          <span
            className="absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-[#090A0D] bg-[#F3F4F6]"
            style={{ left: `${currPct}%` }}
          />

          {/* Marker 3: Modelo */}
          <span
            className={`absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-[#090A0D] ${modelDotClass}`}
            style={{ left: `${modelPct}%` }}
          />
        </div>

        {/* Floating gap callout centered above the shaded gap */}
        {!hideCallout && (
          <span
            className={`mono-nums pointer-events-none absolute -top-1.5 -translate-x-1/2 text-small font-semibold ${
              useLime
                ? 'text-[#C8F135]'
                : isPositive
                  ? 'text-teal-300'
                  : isNegative
                    ? 'text-rose-300'
                    : 'text-[#D1D5DB]'
            }`}
            style={{
              left: `${Math.min(compact && isProbAxis ? 74 : 82, Math.max(compact && isProbAxis ? 26 : 18, gapCenter))}%`,
            }}
          >
            {compact ? edgeLabel : compactCallout}
          </span>
        )}
      </div>

      {/* Clean non-overlapping marker legend underneath (safe at 360px) */}
      <dl className="mono-nums grid grid-cols-3 gap-2 text-small">
        <div className="min-w-0">
          <dt className="flex items-center gap-1.5 text-[#9CA3AF]">
            <span className="h-2 w-2 shrink-0 rounded-full border border-[#9CA3AF] bg-[#090A0D]" aria-hidden="true" />
            <span>Apertura</span>
          </dt>
          <dd className="mt-0.5 font-semibold text-[#D1D5DB]">
            <span className="num block whitespace-nowrap">{openDisplay.primary}</span>
            {openSecondary && (
              <span className="num block whitespace-nowrap text-caption font-normal text-[#9CA3AF]">
                {openSecondary}
              </span>
            )}
          </dd>
        </div>

        <div className="min-w-0">
          <dt className="flex items-center gap-1.5 whitespace-nowrap text-[#9CA3AF]">
            <span className="h-2 w-2 shrink-0 rounded-full bg-[#F3F4F6]" aria-hidden="true" />
            <span className={compact ? 'sm:hidden' : 'hidden'}>Actual</span>
            <span className={compact ? 'hidden sm:inline' : ''}>Momio actual</span>
          </dt>
          <dd className="mt-0.5 font-semibold text-[#F3F4F6]">
            <span className="num block whitespace-nowrap">
              {currDisplay.primary}
              {!compact && <span className="hidden font-display font-normal text-[#9CA3AF] sm:inline"> ({displayBookName(bookmaker)})</span>}
            </span>
            {currSecondary && (
              <span className="num block whitespace-nowrap text-caption font-normal text-[#9CA3AF]">
                {currSecondary}
              </span>
            )}
          </dd>
        </div>

        <div className="min-w-0 text-right">
          <dt className="flex items-center justify-end gap-1.5 whitespace-nowrap text-[#9CA3AF]">
            <span
              className={`h-2 w-2 shrink-0 rounded-full ${
                useLime
                  ? 'bg-[#C8F135]'
                  : isPositive
                    ? 'bg-teal-400'
                    : isNegative
                      ? 'bg-rose-400'
                      : 'bg-[#D1D5DB]'
              }`}
              aria-hidden="true"
            />
            <span>{modelColLabel}</span>
          </dt>
          <dd
            className={`mt-0.5 font-semibold ${
              useLime
                ? 'text-[#C8F135]'
                : isPositive
                  ? 'text-teal-300'
                  : isNegative
                    ? 'text-rose-400'
                    : 'text-[#F3F4F6]'
            }`}
          >
            <span className="num block whitespace-nowrap">{modelDisplay.primary}</span>
            {modelSecondary && (
              <span className="num block whitespace-nowrap text-caption font-normal text-[#9CA3AF]">
                {modelSecondary}
              </span>
            )}
          </dd>
        </div>
      </dl>
    </div>
  );
}
