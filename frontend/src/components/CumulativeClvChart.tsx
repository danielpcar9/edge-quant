import { useId } from 'react';
import type { AuditedSignalRow } from '../types';

interface CumulativeClvChartProps {
  rows: AuditedSignalRow[];
}

function computeMedian(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * Pure SVG cumulative CLV chart (zero dependencies) with median and % positive CLV summary.
 */
export function CumulativeClvChart({ rows }: CumulativeClvChartProps) {
  const titleId = useId();
  const descId = useId();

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

  const width = 480;
  const height = 148;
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
  const strokeColor = isPositiveTotal ? '#2DD4BF' : '#FB7185';
  const fillColor = isPositiveTotal ? 'rgba(45, 212, 191, 0.14)' : 'rgba(251, 113, 133, 0.14)';

  return (
    <div className="mt-4 grid grid-cols-1 gap-4 border-t border-white/[0.08] pt-4 lg:grid-cols-12 lg:items-center">
      <div className="lg:col-span-8">
        <div className="mb-1.5 flex items-center justify-between text-xs text-[#9CA3AF]">
          <span className="font-medium text-[#D1D5DB]">CLV acumulado (pts) · n={rows.length}</span>
          <span className={`mono-nums font-bold ${isPositiveTotal ? 'text-teal-300' : 'text-rose-400'}`}>
            {finalCumulative >= 0 ? `+${finalCumulative.toFixed(1)}` : `−${Math.abs(finalCumulative).toFixed(1)}`} pts
          </span>
        </div>

        <svg
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-labelledby={`${titleId} ${descId}`}
          className="h-36 w-full overflow-visible"
        >
          <title id={titleId}>Gráfico de CLV acumulado</title>
          <desc id={descId}>
            Evolución acumulada del CLV en {rows.length} picks auditados. Total acumulado:{' '}
            {finalCumulative >= 0 ? `+${finalCumulative.toFixed(1)}` : finalCumulative.toFixed(1)} puntos.
            Mediana por pick: {medianClv >= 0 ? `+${medianClv.toFixed(2)}` : medianClv.toFixed(2)} puntos.
            {positiveCount} de {rows.length} picks ({positivePct.toFixed(1)}%) con CLV positivo.
          </desc>

          {/* Zero baseline */}
          <line
            x1={padLeft}
            x2={width - padRight}
            y1={zeroY}
            y2={zeroY}
            stroke="rgba(255,255,255,0.22)"
            strokeDasharray="4 4"
            strokeWidth="1"
          />

          {/* Y-axis labels */}
          <text
            x={padLeft - 6}
            y={padTop + 4}
            textAnchor="end"
            fill="#9CA3AF"
            fontSize="10"
            fontFamily="var(--font-mono)"
          >
            {maxY >= 0 ? `+${maxY.toFixed(0)}` : maxY.toFixed(0)}
          </text>
          <text
            x={padLeft - 6}
            y={zeroY + 3}
            textAnchor="end"
            fill="#9CA3AF"
            fontSize="10"
            fontFamily="var(--font-mono)"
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

          {/* End point dot */}
          <circle
            cx={toX(series.length - 1)}
            cy={toY(finalCumulative)}
            r="3.8"
            fill={strokeColor}
          />

          {/* X-axis start / end labels */}
          <text
            x={padLeft}
            y={height - 4}
            textAnchor="start"
            fill="#9CA3AF"
            fontSize="10"
            fontFamily="var(--font-mono)"
          >
            Pick #1
          </text>
          <text
            x={width - padRight}
            y={height - 4}
            textAnchor="end"
            fill="#9CA3AF"
            fontSize="10"
            fontFamily="var(--font-mono)"
          >
            Pick #{rows.length}
          </text>
        </svg>
      </div>

      {/* Side stats: Median + % Positive CLV */}
      <div className="grid grid-cols-2 gap-3 lg:col-span-4 lg:grid-cols-1">
        <div className="border-l-2 border-white/[0.14] pl-3">
          <p className="text-xs text-[#9CA3AF]">Mediana por pick · n={rows.length}</p>
          <p
            className={`mono-nums mt-0.5 text-xl font-bold ${
              medianClv > 0 ? 'text-teal-300' : medianClv < 0 ? 'text-rose-400' : 'text-[#F3F4F6]'
            }`}
          >
            {medianClv >= 0 ? `+${medianClv.toFixed(2)}` : `−${Math.abs(medianClv).toFixed(2)}`} pts
          </p>
        </div>

        <div className="border-l-2 border-white/[0.14] pl-3">
          <p className="text-xs text-[#9CA3AF]">Picks con CLV positivo</p>
          <p
            className={`mono-nums mt-0.5 text-xl font-bold ${
              positivePct >= 55 ? 'text-teal-300' : 'text-[#F3F4F6]'
            }`}
          >
            {positivePct.toFixed(1)}%{' '}
            <span className="text-xs font-normal text-[#9CA3AF]">
              ({positiveCount} de {rows.length})
            </span>
          </p>
        </div>
      </div>
    </div>
  );
}
