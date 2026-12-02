import type { ActiveSignal } from '../types';
import { buildL10Series } from '../utils/signalSummary';

interface MiniL10BarsProps {
  signal: ActiveSignal;
  compact?: boolean;
}

/**
 * Compact last-10 real game bar strip with a dashed reference threshold.
 * Uses CSS variables (--l10-hit, --l10-miss, --l10-push, --l10-ref-line) plus tip caps
 * on hits so meaning never relies on color alone (WCAG 1.4.1).
 */
export function MiniL10Bars({ signal, compact = false }: MiniL10BarsProps) {
  const series = buildL10Series(signal);

  if (!series || series.bars.length < 3) {
    const count = series?.bars.length ?? 0;
    return (
      <div className="dashed-teaser flex items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-[10px] text-[#8B9BB8]">
        <span>L10 en construcción</span>
        <span className="mono-nums font-medium">
          {count > 0 ? `${count} juegos registrados` : 'Sincroniza historial'}
        </span>
      </div>
    );
  }

  const { bars, threshold, title, summaryText, hits, total, splitIndex, leftLabel, rightLabel } =
    series;
  const hitRate = total > 0 ? hits / total : 0;
  const summaryToneClass =
    hitRate >= 0.6
      ? 'border-[#C8F135]/45 bg-[#C8F135]/14 text-[#C8F135]'
      : hitRate <= 0.35
        ? 'border-rose-400/45 bg-rose-500/14 text-rose-200'
        : 'border-white/[0.14] bg-white/[0.04] text-[#CBD5E1]';

  const vals = bars.map((b) => b.value);
  if (threshold !== null) vals.push(threshold);
  const rawMin = Math.min(...vals);
  const rawMax = Math.max(...vals);
  const rawSpan = Math.max(4, rawMax - rawMin);
  const minVal = rawMin - rawSpan * 0.14;
  const maxVal = rawMax + rawSpan * 0.14;
  const span = Math.max(1, maxVal - minVal);

  const svgW = 220;
  const svgH = compact ? 34 : 40;
  const padX = 2;
  const padY = 3;
  const plotH = svgH - padY * 2;
  const n = bars.length;
  const slotW = (svgW - padX * 2) / n;
  const barW = Math.max(8, Math.min(16, slotW - 4));

  const toY = (v: number) => padY + (1 - (v - minVal) / span) * plotH;
  const refY = threshold !== null ? toY(threshold) : toY(minVal);
  const baseLineY = threshold !== null ? refY : svgH - padY;

  const ariaLabel = `${title}: ${summaryText} (${bars
    .map((b) => `${b.label} ${b.value > 0 && threshold === 0 ? `+${b.value}` : b.value}`)
    .join(', ')})`;

  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between gap-2 text-[10px]">
        <span className="truncate font-medium text-[#8B9BB8]">{title}</span>
        <span
          className={`mono-nums shrink-0 rounded-full border px-1.5 py-0.5 text-[9.5px] leading-none font-bold ${summaryToneClass}`}
        >
          {summaryText}
        </span>
      </div>

      <svg
        viewBox={`0 0 ${svgW} ${svgH}`}
        role="img"
        aria-label={ariaLabel}
        className={`w-full overflow-visible ${compact ? 'h-[34px]' : 'h-[40px]'}`}
      >
        {/* Subtle split divider between away L5 and home L5 on Totals */}
        {splitIndex !== undefined && splitIndex > 0 && splitIndex < n && (
          <line
            x1={padX + splitIndex * slotW}
            x2={padX + splitIndex * slotW}
            y1={1}
            y2={svgH - 1}
            stroke="var(--l10-split-line)"
            strokeDasharray="2 2"
            strokeWidth="1"
          />
        )}

        {/* Bars anchored around the threshold / baseline */}
        {bars.map((bar, i) => {
          const x = padX + i * slotW + (slotW - barW) / 2;
          const valY = toY(bar.value);
          let yTop = Math.min(baseLineY, valY);
          let h = Math.abs(baseLineY - valY);
          if (h < 3.5) {
            h = 3.5;
            yTop = bar.value >= (threshold ?? minVal) ? baseLineY - h : baseLineY;
          }
          const fill =
            bar.outcome === 'hit'
              ? 'var(--l10-hit)'
              : bar.outcome === 'miss'
                ? 'var(--l10-miss)'
                : 'var(--l10-push)';
          const capY = bar.value >= (threshold ?? minVal) ? yTop : yTop + h - 1.5;

          return (
            <g key={`${bar.label}-${i}`}>
              <title>{bar.tooltip}</title>
              <rect
                x={x}
                y={yTop}
                width={barW}
                height={h}
                rx={2}
                fill={fill}
              />
              {bar.outcome === 'hit' && (
                <rect
                  x={x}
                  y={capY}
                  width={barW}
                  height={1.6}
                  rx={0.8}
                  fill="var(--l10-hit-cap)"
                />
              )}
            </g>
          );
        })}

        {/* Horizontal dashed reference line */}
        {threshold !== null && (
          <line
            x1={padX}
            x2={svgW - padX}
            y1={refY}
            y2={refY}
            stroke="var(--l10-ref-line)"
            strokeDasharray="3 2"
            strokeWidth="1.15"
          />
        )}
      </svg>

      {splitIndex !== undefined && leftLabel && rightLabel && (
        <div className="mono-nums flex items-center justify-between text-[9px] text-[#8B9BB8]">
          <span>← {leftLabel}</span>
          <span>{rightLabel} →</span>
        </div>
      )}
    </div>
  );
}
