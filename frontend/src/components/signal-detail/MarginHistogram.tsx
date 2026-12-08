import { useSvgPxScale } from '../../hooks/useSvgPxScale';
import type { ModelDistribution } from '../../utils/lineModel';

interface MarginHistogramProps {
  dist: ModelDistribution;
  /** x where the market line splits the outcomes (home margin −line for spreads, the total for totals). */
  marketCut: number;
  /** x of our fair line. */
  oursCut: number;
  /** Which side of the market cut is drawn in lime. */
  limeAbove: boolean;
  leftLabel: string;
  rightLabel: string;
  /** Tick text for an x value (absolute margin / "Empate" / total). */
  tickLabel: (x: number) => string;
  tickStep: number;
  ariaLabel: string;
}

const VW = 320;
const VH = 150;
const TOP = 22;
const BASE = VH - 22;

export function MarginHistogram({
  dist,
  marketCut,
  oursCut,
  limeAbove,
  leftLabel,
  rightLabel,
  tickLabel,
  tickStep,
  ariaLabel,
}: MarginHistogramProps) {
  const [scale, svgRef] = useSvgPxScale(VW);
  const pts = dist.points;
  if (pts.length === 0) return null;
  const minX = pts[0].x - 0.5;
  const maxX = pts[pts.length - 1].x + 0.5;
  const sx = (x: number) => ((x - minX) / (maxX - minX)) * VW;
  const unit = VW / (maxX - minX);
  const bw = Math.max(1, unit - (unit > 4 ? 1 : 0.4));
  const maxP = Math.max(...pts.map((p) => p.p));
  const hScale = (BASE - TOP - 4) / maxP;
  const fs = 11 * scale;

  // Keep at most 5 labels so they never collide on a 360px phone.
  let step = tickStep;
  while ((maxX - minX) / step > 5) step *= 2;
  const ticks: number[] = [];
  for (let t = Math.ceil(minX / step) * step; t <= maxX; t += step) ticks.push(t);

  const clampX = (x: number) => Math.min(VW - 1, Math.max(1, sx(x)));
  const mX = clampX(marketCut);
  const oX = clampX(oursCut);
  const oursRight = oX >= mX;

  const marker = (x: number, color: string, dashed: boolean, label: string, anchor: 'start' | 'end') => (
    <g>
      <line
        x1={x}
        x2={x}
        y1={TOP - 2}
        y2={BASE}
        stroke={color}
        strokeWidth={1.5 * scale}
        strokeDasharray={dashed ? `${3 * scale} ${3 * scale}` : undefined}
      />
      <path d={`M${x - 5 * scale} ${TOP - 9 * scale}h${10 * scale}l${-5 * scale} ${7 * scale}z`} fill={color} />
      <text
        x={x + (anchor === 'start' ? 6 : -6) * scale}
        y={fs}
        textAnchor={anchor}
        fontSize={fs}
        fill={color}
        style={{ fontFamily: 'var(--font-mono)' }}
      >
        {label}
      </text>
    </g>
  );

  return (
    <div className="space-y-1.5">
      <svg ref={svgRef} viewBox={`0 0 ${VW} ${VH}`} className="block h-auto w-full" role="img" aria-label={ariaLabel}>
        {pts.map((p) => {
          const h = p.p * hScale;
          const isAbove = p.x > marketCut;
          const lime = limeAbove ? isAbove : p.x < marketCut;
          return (
            <rect
              key={p.x}
              x={sx(p.x) - bw / 2}
              y={BASE - h}
              width={bw}
              height={h}
              rx={Math.min(1, bw / 3)}
              fill={lime ? 'var(--read-pick)' : 'var(--read-other)'}
            />
          );
        })}
        <rect x={0} y={BASE} width={VW} height={1} fill="var(--surface-border-strong)" />
        {ticks.map((t) => (
          <text
            key={t}
            x={sx(t)}
            y={BASE + 6 * scale + fs}
            textAnchor="middle"
            fontSize={fs}
            fill="var(--text-muted)"
          >
            {tickLabel(t)}
          </text>
        ))}
        {marker(mX, 'var(--read-marker)', false, 'Mercado', oursRight ? 'end' : 'start')}
        {marker(oX, 'var(--accent-ink)', true, 'Nuestra', oursRight ? 'start' : 'end')}
      </svg>
      <div className="flex justify-between gap-2 text-caption font-medium read-ts" aria-hidden="true">
        <span>◀ {leftLabel}</span>
        <span>{rightLabel} ▶</span>
      </div>
    </div>
  );
}
