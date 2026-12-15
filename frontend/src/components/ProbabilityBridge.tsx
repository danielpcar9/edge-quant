import {
  computeProbabilityBridgeMetrics,
  formatGapPp,
  formatOdds,
  formatProbabilityBridgeGapBadge,
  displayBookName,
} from '../utils/signalSummary';

interface ProbabilityBridgeProps {
  modelProbPct: number;
  impliedProbPct: number;
  pushProbPct?: number;
  sideOdds: number;
  sideLabel: string;
  bookLabel?: string;
  consensusNoVigProbPct?: number | null;
  isSkip?: boolean;
  title?: string;
}

/**
 * Horizontal probability axis comparing:
 *   1. Equilibrio del momio (white marker; push-adjusted when pushProbPct > 0)
 *   2. Probabilidad del modelo (lime marker, or rose if <= equilibrium)
 *   3. Shaded bridge between equilibrium and model
 *   4. Red dashed threshold ("Límite sin valor") where EV drops to 0%
 * Accessible across Dark, Light, Forced Colors, and 360px mobile viewports.
 */
export function ProbabilityBridge({
  modelProbPct,
  impliedProbPct,
  pushProbPct = 0,
  sideOdds,
  sideLabel,
  bookLabel,
  consensusNoVigProbPct = null,
  isSkip = false,
  title = 'Puente de probabilidad',
}: ProbabilityBridgeProps) {
  const metrics = computeProbabilityBridgeMetrics({
    modelProbPct,
    impliedProbPct,
    pushProbPct,
    sideOdds,
    consensusNoVigProbPct,
  });

  const {
    equilibriumProbPct,
    gapPp,
    noValueLimitProbPct,
    noValueLimitOdds,
    isNoValue,
  } = metrics;

  const vals = [equilibriumProbPct, modelProbPct, noValueLimitProbPct];
  if (consensusNoVigProbPct !== null && Number.isFinite(consensusNoVigProbPct)) {
    vals.push(consensusNoVigProbPct);
  }
  const rawMin = Math.min(...vals);
  const rawMax = Math.max(...vals);
  const rawSpan = Math.max(16, rawMax - rawMin);
  const pad = rawSpan * 0.22;
  const minVal = Math.max(2, rawMin - pad);
  const maxVal = Math.min(98, rawMax + pad);
  const span = Math.max(1, maxVal - minVal);

  const toPct = (val: number) =>
    Math.min(94, Math.max(6, ((val - minVal) / span) * 100));

  const eqPct = toPct(equilibriumProbPct);
  const modelPct = toPct(modelProbPct);
  const limitPct = toPct(noValueLimitProbPct);
  const consPct =
    consensusNoVigProbPct !== null && Number.isFinite(consensusNoVigProbPct)
      ? toPct(consensusNoVigProbPct)
      : null;

  const gapLeft = Math.min(eqPct, modelPct);
  const gapWidth = Math.max(1.5, Math.abs(modelPct - eqPct));
  const gapCenter = Math.min(84, Math.max(16, gapLeft + gapWidth / 2));

  // Separate the red dashed no-value gate slightly if it sits directly on top of the model dot (when pPush === 0)
  const overlapsModel = Math.abs(limitPct - modelPct) < 1.2;
  const limitShiftPx = overlapsModel ? (gapPp > 0 ? 7 : -7) : 0;

  const hasPush = pushProbPct >= 0.05;
  const gapText = formatGapPp(gapPp);
  const absEqGapText = formatProbabilityBridgeGapBadge(gapPp, pushProbPct);

  const badgeClass = isNoValue
    ? 'border-rose-400/45 bg-rose-500/15 text-rose-200'
    : isSkip
      ? 'border-[#C8F135]/40 bg-[#C8F135]/10 text-[#C8F135]'
      : 'border-[#C8F135]/50 bg-[#C8F135]/15 text-[#C8F135]';

  const bridgeBarClass = isNoValue
    ? 'bg-rose-400/55'
    : 'bg-[#C8F135]/70';

  const srSummary =
    `${title} para ${sideLabel}: equilibrio${hasPush ? '' : ' (implícito)'} del momio ${formatOdds(sideOdds)} en ${equilibriumProbPct.toFixed(1)}%` +
    `${hasPush ? ` (ajustado por ${pushProbPct.toFixed(1)}% de empate)` : ''}, ` +
    `probabilidad del modelo ${modelProbPct.toFixed(1)}%, brecha ${absEqGapText}, ` +
    `precio justo (0% EV) en ${noValueLimitOdds ? `${noValueLimitOdds.american} (${noValueLimitOdds.decimal})` : `${noValueLimitProbPct.toFixed(1)}%`}` +
    `${consensusNoVigProbPct !== null ? `, probabilidad sin vig del mercado ${consensusNoVigProbPct.toFixed(1)}%` : ''}.`;

  return (
    <div className="space-y-2 pt-1.5">
      {/* Header + compact gap pill */}
      <div className="flex flex-wrap items-center justify-between gap-1.5 text-small">
        <span className="font-semibold text-[#D1D5DB]">
          {title}
          {bookLabel && !title.includes(bookLabel) && (
            <span className="font-normal text-[#9CA3AF]"> ({displayBookName(bookLabel)})</span>
          )}
        </span>
        <span
          className={`mono-nums rounded-full border px-2 py-0.5 text-caption font-bold leading-tight ${badgeClass}`}
        >
          {absEqGapText}
        </span>
      </div>

      {/* Screen-reader full text alternative */}
      <p className="visually-hidden">{srSummary}</p>

      {/* Horizontal visual bridge track */}
      <div aria-hidden="true" className="relative pt-3.5 pb-1.5">
        <div className="relative h-2 w-full rounded-full bg-white/[0.10]">
          {/* Subtle no-value zone strictly past the red dashed gate */}
          <div
            className="prob-bridge-danger-zone absolute top-0 right-0 bottom-0 rounded-r-full"
            style={{ left: `${limitPct}%` }}
          />

          {/* Shaded bridge connecting Equilibrium <-> Model */}
          <div
            className={`absolute top-0 h-full rounded-full ${bridgeBarClass}`}
            style={{ left: `${gapLeft}%`, width: `${gapWidth}%` }}
          />

          {/* Optional subtle consensus no-vig tick */}
          {consPct !== null && (
            <span
              className="prob-bridge-cons-tick absolute top-1/2 h-3 -translate-x-1/2 -translate-y-1/2"
              style={{ left: `${consPct}%` }}
            />
          )}

          {/* Marker: Límite sin valor (Red dashed vertical gate) */}
          <span
            className="prob-bridge-limit-line absolute top-1/2 h-6 -translate-x-1/2 -translate-y-1/2"
            style={{ left: `${limitPct}%`, marginLeft: `${limitShiftPx}px` }}
          />

          {/* Marker: Equilibrio del momio (White dot) */}
          <span
            className="prob-bridge-eq-dot absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full"
            style={{ left: `${eqPct}%` }}
          />

          {/* Marker: Probabilidad del modelo (Lime / Rose dot) */}
          <span
            className={`absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full ${
              isNoValue ? 'prob-bridge-model-dot-neg' : 'prob-bridge-model-dot-pos'
            }`}
            style={{ left: `${modelPct}%` }}
          />
        </div>

        {/* Floating gap label centered above the shaded bridge */}
        <span
          className={`mono-nums pointer-events-none absolute -top-1 -translate-x-1/2 text-caption font-bold ${
            isNoValue ? 'text-rose-300' : 'text-[#C8F135]'
          }`}
          style={{ left: `${gapCenter}%` }}
        >
          {gapText}
        </span>
      </div>

      {/* 3-column non-overlapping legend (360px safe) */}
      <dl className="mono-nums grid grid-cols-3 gap-1 text-caption sm:gap-1.5 sm:text-small">
        <div className="min-w-0">
          <dt className="flex items-center gap-1 text-[#9CA3AF]">
            <span className="prob-bridge-eq-dot inline-block h-2 w-2 shrink-0 rounded-full" aria-hidden="true" />
            <span className="whitespace-nowrap">Equilibrio</span>
          </dt>
          <dd className="mt-0.5 font-semibold text-[#F3F4F6]">
            <span className="block">{equilibriumProbPct.toFixed(1)}%</span>
            <span className="block whitespace-nowrap text-caption font-normal text-[#9CA3AF]">
              {hasPush
                ? `${formatOdds(sideOdds)} · aj. emp.`
                : `impl. ${formatOdds(sideOdds)}`}
            </span>
          </dd>
        </div>

        <div className="min-w-0 text-center">
          <dt className="flex items-center justify-center gap-1.5 text-[#9CA3AF]">
            <span
              className={`inline-block h-2 w-2 shrink-0 rounded-full ${
                isNoValue ? 'bg-rose-400' : 'bg-[#C8F135]'
              }`}
              aria-hidden="true"
            />
            <span className="truncate">Modelo</span>
          </dt>
          <dd
            className={`mt-0.5 font-semibold ${
              isNoValue ? 'text-rose-300' : 'text-[#C8F135]'
            }`}
          >
            <span className="block">{modelProbPct.toFixed(1)}%</span>
            <span className="block whitespace-nowrap text-caption font-normal text-[#9CA3AF]">
              {hasPush
                ? `empate ${pushProbPct.toFixed(1)}%`
                : consensusNoVigProbPct !== null
                  ? `sin vig ${consensusNoVigProbPct.toFixed(1)}%`
                  : gapText}
            </span>
          </dd>
        </div>

        <div className="min-w-0 text-right">
          <dt className="flex items-center justify-end gap-1.5 text-[#9CA3AF]">
            <span
              className="prob-bridge-limit-swatch inline-block h-2.5 shrink-0"
              aria-hidden="true"
            />
            <span className="truncate">Precio justo</span>
          </dt>
          <dd className="mt-0.5 font-semibold text-rose-300">
            <span className="block">
              {noValueLimitOdds
                ? noValueLimitOdds.american
                : `${noValueLimitProbPct.toFixed(1)}%`}
            </span>
            <span className="block whitespace-nowrap text-caption font-normal text-[#9CA3AF]">
              {noValueLimitOdds
                ? `(${noValueLimitOdds.decimal}) · 0% EV`
                : 'límite 0% EV'}
            </span>
          </dd>
        </div>
      </dl>
    </div>
  );
}
