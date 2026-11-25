import { useMemo, useState } from 'react';
import type { OddsSnapshotPoint, SparklinePoint } from '../types';

interface LineSparklineProps {
  points: SparklinePoint[] | OddsSnapshotPoint[];
  fairHomeSpread: number;
  isTier1: boolean;
  expanded?: boolean;
  homeTeam: string;
  bookmaker: string;
  market?: 'spreads' | 'totals';
}

function formatLineVal(val: number, isTotals: boolean): string {
  if (isTotals) return val.toFixed(1);
  return val > 0 ? `+${val.toFixed(1)}` : val.toFixed(1);
}

function formatShortTime(ts: string): string {
  try {
    const d = new Date(ts);
    return d.toLocaleTimeString('es-MX', {
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
    });
  } catch {
    return ts;
  }
}

export function LineSparkline({
  points,
  fairHomeSpread,
  isTier1,
  expanded = false,
  homeTeam,
  bookmaker,
  market = 'spreads',
}: LineSparklineProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const isTotals = market === 'totals';
  const formatSpread = (val: number) => formatLineVal(val, isTotals);

  const chart = useMemo(() => {
    const width = expanded ? 560 : 220;
    const height = expanded ? 156 : 56;
    const padX = expanded ? 38 : 10;
    const padY = expanded ? 22 : 10;

    const lines = points.map((p) => p.home_line);
    const allVals = [...lines, fairHomeSpread];
    const minVal = Math.min(...allVals) - 0.8;
    const maxVal = Math.max(...allVals) + 0.8;
    const range = Math.max(maxVal - minVal, 1.5);

    const xScale = (idx: number) => {
      if (points.length <= 1) return padX;
      return padX + (idx / (points.length - 1)) * (width - padX * 2);
    };

    // Higher favorite (more negative) positioned higher visually or standard numeric scale:
    // Use standard numeric Y (higher number = higher, lower/more negative = lower) with clear labels.
    const yScale = (val: number) => {
      const ratio = (val - minVal) / range;
      return height - padY - ratio * (height - padY * 2);
    };

    const coords = points.map((p, i) => ({
      x: xScale(i),
      y: yScale(p.home_line),
      point: p,
    }));

    const pathD = coords
      .map((c, idx) => `${idx === 0 ? 'M' : 'L'} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`)
      .join(' ');

    const areaD =
      coords.length > 1
        ? `${pathD} L ${coords[coords.length - 1].x.toFixed(1)} ${(height - padY).toFixed(1)} L ${coords[0].x.toFixed(1)} ${(height - padY).toFixed(1)} Z`
        : '';

    const fairY = yScale(fairHomeSpread);

    return { width, height, padX, padY, coords, pathD, areaD, fairY };
  }, [points, fairHomeSpread, expanded]);

  if (!points.length) {
    return null;
  }

  const openingLine = points[0].home_line;
  const currentLine = points[points.length - 1].home_line;
  const strokeColor = isTier1 ? '#C8F135' : '#A78BFA';
  const activePoint = hoverIdx !== null ? chart.coords[hoverIdx] : chart.coords[chart.coords.length - 1];
  const gradientId = `spark-${homeTeam.replace(/\s+/g, '')}-${expanded ? 'exp' : 'mini'}`;

  if (!expanded) {
    return (
      <div className="flex items-center justify-between gap-3 rounded-xl border border-white/[0.06] bg-[#090A0D]/50 px-3 py-2">
        <div className="min-w-0">
          <p className="text-[10px] font-medium tracking-wider text-[#9CA3AF] uppercase">
            Apertura → Actual
          </p>
          <p className="mono-nums mt-0.5 text-xs font-semibold text-[#F3F4F6]">
            {formatSpread(openingLine)} → {formatSpread(currentLine)}
          </p>
        </div>

        <svg
          role="img"
          viewBox={`0 0 ${chart.width} ${chart.height}`}
          className="h-12 w-32 shrink-0 overflow-visible"
          aria-label={`Movimiento de línea para ${homeTeam}: apertura ${formatSpread(openingLine)}, actual ${formatSpread(currentLine)}, línea real ${formatSpread(fairHomeSpread)}`}
        >
          <title>{`Sparkline ${homeTeam}: ${formatSpread(openingLine)} a ${formatSpread(currentLine)}`}</title>
          {/* Fair Line dashed reference */}
          <line
            x1={chart.padX}
            x2={chart.width - chart.padX}
            y1={chart.fairY}
            y2={chart.fairY}
            stroke="rgba(200, 241, 53, 0.35)"
            strokeWidth="1"
            strokeDasharray="3 3"
          />
          <path d={chart.pathD} fill="none" stroke={strokeColor} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
          {chart.coords.length > 0 && (
            <>
              <circle
                cx={chart.coords[0].x}
                cy={chart.coords[0].y}
                r="2.6"
                fill="#9CA3AF"
              />
              <circle
                cx={chart.coords[chart.coords.length - 1].x}
                cy={chart.coords[chart.coords.length - 1].y}
                r="3.5"
                fill={strokeColor}
              />
            </>
          )}
        </svg>
      </div>
    );
  }

  return (
    <figure className="rounded-2xl border border-white/[0.07] bg-[#090A0D]/80 p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <p className="mono-nums text-[11px] font-semibold tracking-wider text-[#9CA3AF] uppercase">
            Serie Temporal de Mercado ({bookmaker.toUpperCase()})
          </p>
          <p className="mt-0.5 text-xs text-[#6B7280]">
            {isTotals
              ? 'Total O/U del partido: Apertura → Actual vs Línea Real estadística'
              : `Spread local (${homeTeam}): Apertura → Actual vs Línea Real estadística`}
          </p>
        </div>
        {activePoint && (
          <div className="mono-nums flex items-center gap-3 rounded-lg border border-white/[0.08] bg-[#12141A] px-3 py-1.5 text-xs">
            <span className="text-[#9CA3AF]">{formatShortTime(activePoint.point.timestamp)}</span>
            <span className="font-semibold text-[#F3F4F6]">
              {formatSpread(activePoint.point.home_line)}
            </span>
          </div>
        )}
      </div>

      <svg
        role="img"
        viewBox={`0 0 ${chart.width} ${chart.height}`}
        className="h-40 w-full overflow-visible"
        aria-label={`Gráfica detallada de movimiento de línea para ${homeTeam}. Apertura ${formatSpread(openingLine)}, actual ${formatSpread(currentLine)}, línea real ${formatSpread(fairHomeSpread)}.`}
      >
        <title>{`Evolución de línea ${homeTeam}: Apertura ${formatSpread(openingLine)}, Actual ${formatSpread(currentLine)}, Línea Real ${formatSpread(fairHomeSpread)}`}</title>
        <defs>
          <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={strokeColor} stopOpacity="0.22" />
            <stop offset="100%" stopColor={strokeColor} stopOpacity="0.0" />
          </linearGradient>
        </defs>

        {/* Horizontal guide lines */}
        <line
          x1={chart.padX}
          x2={chart.width - chart.padX}
          y1={chart.padY}
          y2={chart.padY}
          stroke="rgba(255,255,255,0.05)"
          strokeWidth="1"
        />
        <line
          x1={chart.padX}
          x2={chart.width - chart.padX}
          y1={chart.height - chart.padY}
          y2={chart.height - chart.padY}
          stroke="rgba(255,255,255,0.05)"
          strokeWidth="1"
        />

        {/* Fair Line target line */}
        <line
          x1={chart.padX}
          x2={chart.width - chart.padX}
          y1={chart.fairY}
          y2={chart.fairY}
          stroke="#C8F135"
          strokeOpacity="0.55"
          strokeWidth="1.5"
          strokeDasharray="5 4"
        />
        <text
          x={chart.width - chart.padX}
          y={chart.fairY - 6}
          textAnchor="end"
          fill="#C8F135"
          fontSize="10"
          fontFamily="JetBrains Mono, monospace"
        >
          LÍNEA REAL {formatSpread(fairHomeSpread)}
        </text>

        {/* Area & line path */}
        {chart.areaD && <path d={chart.areaD} fill={`url(#${gradientId})`} />}
        <path
          d={chart.pathD}
          fill="none"
          stroke={strokeColor}
          strokeWidth="2.5"
          strokeLinecap="round"
          strokeLinejoin="round"
        />

        {/* Interactive nodes */}
        {chart.coords.map((c, idx) => {
          const isOpen = idx === 0;
          const isCurrent = idx === chart.coords.length - 1;
          const isHovered = hoverIdx === idx;
          return (
            <g
              key={`${c.point.timestamp}-${idx}`}
              onMouseEnter={() => setHoverIdx(idx)}
              onMouseLeave={() => setHoverIdx(null)}
              className="cursor-pointer"
            >
              <circle cx={c.x} cy={c.y} r="12" fill="transparent" />
              <circle
                cx={c.x}
                cy={c.y}
                r={isHovered || isCurrent ? 5 : 3.5}
                fill={isCurrent ? strokeColor : isOpen ? '#F3F4F6' : '#12141A'}
                stroke={strokeColor}
                strokeWidth="2"
              />
              {(isOpen || isCurrent) && (
                <text
                  x={c.x}
                  y={c.y > chart.height / 2 ? c.y - 10 : c.y + 18}
                  textAnchor={isOpen ? 'start' : 'end'}
                  fill="#F3F4F6"
                  fontSize="10"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {isOpen ? `OPEN ${formatSpread(c.point.home_line)}` : `NOW ${formatSpread(c.point.home_line)}`}
                </text>
              )}
            </g>
          );
        })}
      </svg>

      <figcaption className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.06] pt-2.5 text-[11px] text-[#9CA3AF]">
        <span className="mono-nums">
          Apertura: <strong className="text-[#F3F4F6]">{formatSpread(openingLine)}</strong>
        </span>
        <span className="mono-nums">
          Actual: <strong className="text-[#F3F4F6]">{formatSpread(currentLine)}</strong>
        </span>
        <span className="mono-nums">
          Línea Real: <strong className="text-[#C8F135]">{formatSpread(fairHomeSpread)}</strong>
        </span>
      </figcaption>
    </figure>
  );
}
