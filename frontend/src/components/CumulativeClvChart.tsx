import { useCallback, useId, useRef, useState } from 'react';
import { CheckCircle2, MinusCircle, XCircle } from 'lucide-react';
import type { AuditedSignalRow } from '../types';
import { useSvgPxScale } from '../hooks/useSvgPxScale';

/** viewBox width; labels are rescaled so they render at a true 11px. */
const CHART_WIDTH = 480;

interface CumulativeClvChartProps {
  rows: AuditedSignalRow[];
  unit?: 'pts' | '%';
}

function computeMedian(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function formatPickDate(iso: string | null | undefined): string {
  if (!iso) return '';
  try {
    const dt = new Date(iso);
    if (Number.isNaN(dt.getTime())) return '';
    return dt.toLocaleDateString('es-MX', { day: 'numeric', month: 'short' }).replace(/\.$/, '');
  } catch {
    return '';
  }
}

/**
 * Pure SVG interactive cumulative CLV chart (zero chart dependencies)
 * supporting mouse hover, touch tap/scrub, and keyboard ArrowLeft/ArrowRight navigation.
 */
export function CumulativeClvChart({ rows, unit = 'pts' }: CumulativeClvChartProps) {
  const unitSuffix = unit === '%' ? '%' : ' pts';
  const unitWord = unit === '%' ? 'puntos porcentuales' : 'puntos';
  const titleId = useId();
  const descId = useId();
  const svgRef = useRef<SVGSVGElement>(null);
  const [pxScale, measureSvg] = useSvgPxScale(CHART_WIDTH);
  const attachSvg = useCallback(
    (el: SVGSVGElement | null) => {
      svgRef.current = el;
      measureSvg(el);
    },
    [measureSvg]
  );
  const [activeIdx, setActiveIdx] = useState<number | null>(null);

  if (rows.length === 0) {
    return null;
  }

  // `recent_signals` arrives newest-first; sort chronologically for cumulative trajectory
  const chronological = [...rows].sort((a, b) => {
    const ta = new Date(a.commence_time ?? a.timestamp).getTime();
    const tb = new Date(b.commence_time ?? b.timestamp).getTime();
    return ta - tb || a.id - b.id;
  });

  const clvValues = chronological.map((r) => r.clv_points);
  const positiveCount = clvValues.filter((v) => v > 0).length;
  const positivePct = (positiveCount / clvValues.length) * 100;
  const medianClv = computeMedian(clvValues);

  let running = 0;
  const series = [0];
  for (const val of clvValues) {
    running = Number((running + val).toFixed(2));
    series.push(running);
  }
  const finalCumulative = series[series.length - 1];

  const width = CHART_WIDTH;
  const height = 152;
  const padLeft = 36;
  const padRight = 14;
  const padTop = 14;
  const padBottom = 22;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const minY = Math.min(0, ...series);
  const maxY = Math.max(0.5, ...series);
  const spanY = Math.max(1, maxY - minY);

  const toX = (idx: number) =>
    padLeft + (series.length > 1 ? (idx / (series.length - 1)) * plotW : plotW / 2);
  const toY = (val: number) => padTop + ((maxY - val) / spanY) * plotH;

  const zeroY = toY(0);
  const points = series.map((v, idx) => `${toX(idx).toFixed(1)},${toY(v).toFixed(1)}`).join(' ');
  const areaPath = [
    `M ${toX(0).toFixed(1)},${zeroY.toFixed(1)}`,
    ...series.map((v, idx) => `L ${toX(idx).toFixed(1)},${toY(v).toFixed(1)}`),
    `L ${toX(series.length - 1).toFixed(1)},${zeroY.toFixed(1)}`,
    'Z',
  ].join(' ');

  const isPositiveTotal = finalCumulative >= 0;
  const strokeColor = isPositiveTotal ? 'var(--chart-pos)' : 'var(--chart-neg)';
  const fillColor = isPositiveTotal ? 'var(--chart-pos-fill)' : 'var(--chart-neg-fill)';

  // Clamp active index cleanly if filters change row count
  const safeIdx =
    activeIdx !== null && activeIdx >= 0 && activeIdx < chronological.length ? activeIdx : null;
  const activeRow = safeIdx !== null ? chronological[safeIdx] : null;
  const activeSeriesIdx = safeIdx !== null ? safeIdx + 1 : null;
  const activeCumVal = activeSeriesIdx !== null ? series[activeSeriesIdx] : null;

  const pickIndexFromPointer = (clientX: number) => {
    const svg = svgRef.current;
    if (!svg || chronological.length === 0) return;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0) return;
    const relX = ((clientX - rect.left) / rect.width) * width;
    const norm = Math.max(0, Math.min(1, (relX - padLeft) / plotW));
    const seriesIndex = Math.round(norm * (series.length - 1));
    const pickIdx = Math.max(0, Math.min(chronological.length - 1, seriesIndex - 1));
    setActiveIdx(pickIdx);
  };

  const handleKeyDown = (e: React.KeyboardEvent<SVGSVGElement>) => {
    if (chronological.length === 0) return;
    if (e.key === 'ArrowRight') {
      e.preventDefault();
      setActiveIdx((prev) =>
        prev === null ? 0 : Math.min(chronological.length - 1, prev + 1)
      );
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      setActiveIdx((prev) =>
        prev === null ? chronological.length - 1 : Math.max(0, prev - 1)
      );
    } else if (e.key === 'Home') {
      e.preventDefault();
      setActiveIdx(0);
    } else if (e.key === 'End') {
      e.preventDefault();
      setActiveIdx(chronological.length - 1);
    } else if (e.key === 'Escape') {
      setActiveIdx(null);
    }
  };

  const activeDotColor =
    activeRow && activeRow.clv_points > 0
      ? 'var(--chart-pos)'
      : activeRow && activeRow.clv_points < 0
        ? 'var(--chart-neg)'
        : 'var(--chart-neutral)';

  return (
    <div className="mt-4 grid grid-cols-1 gap-4 border-t border-white/[0.08] pt-4 lg:grid-cols-12 lg:items-center">
      <div className="lg:col-span-8">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-small text-[#9CA3AF]">
          <span className="font-medium text-[#D1D5DB]">
            Ventaja al cierre acumulada ({unit}) · {rows.length} picks
            <span className="ml-1.5 hidden font-normal text-[#9CA3AF] sm:inline">
              · toca o mueve el cursor sobre la curva
            </span>
          </span>
          <span className={`mono-nums font-bold ${isPositiveTotal ? 'text-teal-300' : 'text-rose-400'}`}>
            {finalCumulative >= 0 ? `+${finalCumulative.toFixed(1)}` : `−${Math.abs(finalCumulative).toFixed(1)}`}{unitSuffix}
          </span>
        </div>

        {/* Interactive inspection readout (never clips on 360px mobile; live for screen readers) */}
        <div
          role="status"
          aria-live="polite"
          className="mb-2 flex min-h-[44px] flex-wrap items-center justify-between gap-x-3 gap-y-1 rounded-xl border border-white/[0.08] bg-[#090A0D]/70 px-3 py-1.5 text-small"
        >
          {activeRow && activeCumVal !== null && safeIdx !== null ? (
            <>
              <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5">
                <span className="mono-nums font-bold text-[#9CA3AF]">#{safeIdx + 1}</span>
                <span className="font-semibold text-[#F3F4F6]">{activeRow.recommended_side}</span>
                <span className="mono-nums text-[#9CA3AF]">
                  {activeRow.sport}
                  {formatPickDate(activeRow.commence_time ?? activeRow.timestamp)
                    ? ` · ${formatPickDate(activeRow.commence_time ?? activeRow.timestamp)}`
                    : ''}
                </span>
              </div>
              <div className="mono-nums flex flex-wrap items-center gap-x-2.5 gap-y-0.5">
                <span
                  className={`font-bold ${
                    activeRow.clv_points > 0
                      ? 'text-teal-300'
                      : activeRow.clv_points < 0
                        ? 'text-rose-400'
                        : 'text-[#D1D5DB]'
                  }`}
                >
                  Ventaja al cierre {activeRow.clv_points >= 0 ? `+${activeRow.clv_points.toFixed(2)}` : `−${Math.abs(activeRow.clv_points).toFixed(2)}`}{unitSuffix}
                </span>
                <span className="text-[#9CA3AF]">
                  Acum. {activeCumVal >= 0 ? `+${activeCumVal.toFixed(1)}` : `−${Math.abs(activeCumVal).toFixed(1)}`}
                </span>
                {activeRow.outcome === 'win' ? (
                  <span className="inline-flex items-center gap-1 font-semibold text-teal-300">
                    <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                    Ganada
                  </span>
                ) : activeRow.outcome === 'loss' ? (
                  <span className="inline-flex items-center gap-1 font-semibold text-rose-300">
                    <XCircle className="h-3.5 w-3.5" aria-hidden="true" />
                    Perdida
                  </span>
                ) : activeRow.outcome === 'push' ? (
                  <span className="inline-flex items-center gap-1 font-semibold text-[#D1D5DB]">
                    <MinusCircle className="h-3.5 w-3.5" aria-hidden="true" />
                    Empate
                  </span>
                ) : null}
              </div>
            </>
          ) : (
            <span className="text-[#9CA3AF]">
              Toca cualquier punto del gráfico (o usa las flechas ← →) para ver partido, ventaja al cierre y resultado.
            </span>
          )}
        </div>

        <svg
          ref={attachSvg}
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          tabIndex={0}
          aria-labelledby={`${titleId} ${descId}`}
          onPointerMove={(e) => {
            if (e.pointerType === 'mouse' || e.buttons > 0) {
              pickIndexFromPointer(e.clientX);
            }
          }}
          onPointerDown={(e) => pickIndexFromPointer(e.clientX)}
          onPointerLeave={(e) => {
            if (e.pointerType === 'mouse') {
              setActiveIdx(null);
            }
          }}
          onKeyDown={handleKeyDown}
          onBlur={() => setActiveIdx(null)}
          className="h-36 w-full cursor-crosshair touch-pan-y overflow-visible rounded-lg select-none"
        >
          <title id={titleId}>Gráfico interactivo de ventaja al cierre acumulada</title>
          <desc id={descId}>
            Evolución acumulada de la ventaja al cierre en {rows.length} picks auditados. Total acumulado:{' '}
            {finalCumulative >= 0 ? `+${finalCumulative.toFixed(1)}` : `−${Math.abs(finalCumulative).toFixed(1)}`} {unitWord}.
            Mediana por pick: {medianClv >= 0 ? `+${medianClv.toFixed(2)}` : `−${Math.abs(medianClv).toFixed(2)}`} {unitWord}.
            {positiveCount} de {rows.length} picks ({positivePct.toFixed(1)}%) le ganaron al cierre.
          </desc>

          {/* Zero baseline */}
          <line
            x1={padLeft}
            x2={width - padRight}
            y1={zeroY}
            y2={zeroY}
            stroke="var(--chart-grid)"
            strokeDasharray="4 4"
            strokeWidth="1"
          />

          {/* Y-axis labels */}
          <text
            x={padLeft - 6}
            y={padTop + 4}
            textAnchor="end"
            fill="var(--chart-label)"
            fontSize={11 * pxScale}
            fontFamily="var(--font-display)"
          >
            {maxY >= 0 ? `+${maxY.toFixed(0)}` : maxY.toFixed(0)}
          </text>
          <text
            x={padLeft - 6}
            y={zeroY + 3}
            textAnchor="end"
            fill="var(--chart-label)"
            fontSize={11 * pxScale}
            fontFamily="var(--font-display)"
          >
            0
          </text>

          {/* Area & Line */}
          <path d={areaPath} fill={fillColor} />
          <polyline
            fill="none"
            stroke={strokeColor}
            strokeWidth="2.2"
            strokeLinecap="round"
            strokeLinejoin="round"
            points={points}
          />

          {/* Interactive crosshair & active pick marker */}
          {activeSeriesIdx !== null && activeCumVal !== null ? (
            <g aria-hidden="true">
              <line
                x1={toX(activeSeriesIdx)}
                x2={toX(activeSeriesIdx)}
                y1={padTop}
                y2={height - padBottom}
                stroke="var(--chart-crosshair)"
                strokeDasharray="3 3"
                strokeWidth="1"
              />
              <circle
                cx={toX(activeSeriesIdx)}
                cy={toY(activeCumVal)}
                r="7"
                fill={activeDotColor}
                fillOpacity="0.22"
              />
              <circle
                cx={toX(activeSeriesIdx)}
                cy={toY(activeCumVal)}
                r="4"
                fill={activeDotColor}
                stroke="var(--chart-dot-stroke)"
                strokeWidth="1.5"
              />
            </g>
          ) : (
            <circle
              cx={toX(series.length - 1)}
              cy={toY(finalCumulative)}
              r="3.8"
              fill={strokeColor}
            />
          )}

          {/* X-axis start / end labels */}
          <text
            x={padLeft}
            y={height - 4}
            textAnchor="start"
            fill="var(--chart-label)"
            fontSize={11 * pxScale}
            fontFamily="var(--font-display)"
          >
            Pick #1
          </text>
          <text
            x={width - padRight}
            y={height - 4}
            textAnchor="end"
            fill="var(--chart-label)"
            fontSize={11 * pxScale}
            fontFamily="var(--font-display)"
          >
            Pick #{rows.length}
          </text>
        </svg>
      </div>

      {/* Side stats: Median + % Positive CLV */}
      <div className="grid grid-cols-2 gap-3 lg:col-span-4 lg:grid-cols-1">
        <div className="border-l-2 border-white/[0.14] pl-3">
          <p className="text-small text-[#9CA3AF]">Mediana por pick · {rows.length} picks</p>
          <p
            className={`mono-nums mt-0.5 text-title font-bold ${
              medianClv > 0 ? 'text-teal-300' : medianClv < 0 ? 'text-rose-400' : 'text-[#F3F4F6]'
            }`}
          >
            {medianClv >= 0 ? `+${medianClv.toFixed(2)}` : `−${Math.abs(medianClv).toFixed(2)}`}{unitSuffix}
          </p>
        </div>

        <div className="border-l-2 border-white/[0.14] pl-3">
          <p className="text-small text-[#9CA3AF]">Picks que le ganaron al cierre</p>
          <p
            className={`mono-nums mt-0.5 text-title font-bold ${
              positivePct >= 55 ? 'text-teal-300' : 'text-[#F3F4F6]'
            }`}
          >
            {positivePct.toFixed(1)}%{' '}
            <span className="text-small font-normal text-[#9CA3AF]">
              ({positiveCount} de {rows.length})
            </span>
          </p>
        </div>
      </div>
    </div>
  );
}
