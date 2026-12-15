import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import type { ActiveSignal } from '../types';
import { buildL10Series } from '../utils/signalSummary';

interface MiniL10BarsProps {
  signal: ActiveSignal;
  compact?: boolean;
}

interface AnchorRect {
  left: number;
  top: number;
  bottom: number;
  width: number;
}

interface ActiveBarState {
  index: number;
  rect: AnchorRect;
  pinned: boolean;
}

function readAnchorRect(el: HTMLElement): AnchorRect {
  const r = el.getBoundingClientRect();
  return { left: r.left, top: r.top, bottom: r.bottom, width: r.width };
}

/**
 * Full-width responsive Last-10 real game bar strip with dashed reference line
 * and a portal-mounted real-score tooltip (zero clipping inside overflow-hidden cards).
 */
export function MiniL10Bars({ signal, compact = false }: MiniL10BarsProps) {
  const series = buildL10Series(signal);
  const rootRef = useRef<HTMLDivElement>(null);
  const [active, setActive] = useState<ActiveBarState | null>(null);

  useEffect(() => {
    if (active === null) return;
    const dismiss = () => setActive(null);
    const onPointerDown = (e: PointerEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        dismiss();
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') dismiss();
    };
    window.addEventListener('scroll', dismiss, { passive: true, capture: true });
    window.addEventListener('resize', dismiss, { passive: true });
    window.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('scroll', dismiss, { capture: true });
      window.removeEventListener('resize', dismiss);
      window.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [active]);

  if (!series || series.bars.length < 3) {
    const count = series?.bars.length ?? 0;
    return (
      <div className="dashed-teaser flex items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-caption text-[#8B9BB8]">
        <span className="whitespace-nowrap">L10 en construcción</span>
        <span className="mono-nums font-medium whitespace-nowrap">
          {count > 0 ? `${count} juegos registrados` : 'Sincroniza historial'}
        </span>
      </div>
    );
  }

  const {
    bars,
    threshold,
    thresholdLabel,
    title,
    summaryText,
    hits,
    total,
    splitIndex,
    leftLabel,
    rightLabel,
  } = series;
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
  const minVal = rawMin - rawSpan * 0.16;
  const maxVal = rawMax + rawSpan * 0.16;
  const span = Math.max(1, maxVal - minVal);

  const toTopPct = (v: number) =>
    Math.min(96, Math.max(4, ((maxVal - v) / span) * 100));
  const refTopPct = threshold !== null ? toTopPct(threshold) : 96;

  const ariaLabel = `${title}: ${summaryText} (${bars.map((b) => b.tooltip).join('; ')})`;
  const activeBar = active !== null ? bars[active.index] ?? null : null;

  let tooltipStyle: React.CSSProperties | undefined;
  if (active && activeBar && typeof window !== 'undefined') {
    const width = 186;
    const centerX = active.rect.left + active.rect.width / 2;
    const left = Math.max(10, Math.min(window.innerWidth - width - 10, centerX - width / 2));
    const placeBelow = active.rect.top < 94;
    tooltipStyle = placeBelow
      ? { left, top: active.rect.bottom + 8, width }
      : { left, top: active.rect.top - 8, width, transform: 'translateY(-100%)' };
  }

  return (
    <div ref={rootRef} className="space-y-1">
      <div className="flex items-center justify-between gap-2 text-caption">
        <span className="truncate font-medium text-[#8B9BB8]">{title}</span>
        <span
          className={`mono-nums shrink-0 rounded-full border px-1.5 py-0.5 text-caption leading-none font-bold ${summaryToneClass}`}
        >
          {summaryText}
        </span>
      </div>

      {/* Full-width responsive bar plot */}
      <div
        role="group"
        aria-label={ariaLabel}
        onMouseLeave={() => setActive((prev) => (prev?.pinned ? prev : null))}
        className={`relative w-full select-none ${compact ? 'h-[38px] sm:h-[46px]' : 'h-[54px]'}`}
      >
        {/* Vertical 5+5 divider for Totals */}
        {splitIndex !== undefined && splitIndex > 0 && splitIndex < bars.length && (
          <div
            aria-hidden="true"
            className="l10-split-line pointer-events-none absolute inset-y-0 z-10"
            style={{ left: `${(splitIndex / bars.length) * 100}%` }}
          />
        )}

        {/* Crisp horizontal dashed reference threshold */}
        {threshold !== null && (
          <div
            aria-hidden="true"
            className="l10-ref-line pointer-events-none absolute inset-x-0 z-20"
            style={{ top: `${refTopPct}%` }}
          >
            {thresholdLabel && (
              <span
                className={`l10-ref-tag mono-nums absolute right-0 px-1 text-caption leading-tight font-semibold ${
                  refTopPct < 24 ? 'top-0.5' : '-top-3.5'
                }`}
              >
                {thresholdLabel}
              </span>
            )}
          </div>
        )}

        {/* Full-width grid of interactive bar slots */}
        <div
          className="relative z-10 grid h-full w-full gap-1"
          style={{ gridTemplateColumns: `repeat(${bars.length}, minmax(0, 1fr))` }}
        >
          {bars.map((bar, i) => {
            const valTop = toTopPct(bar.value);
            const isAbove = bar.value >= (threshold ?? minVal);
            const heightPct = isAbove
              ? Math.max(0, refTopPct - valTop)
              : Math.max(0, valTop - refTopPct);
            const isActive = active?.index === i;
            const dimmed = active !== null && !isActive;

            const barClass =
              bar.outcome === 'hit'
                ? isAbove
                  ? 'l10-bar-hit l10-bar-hit-up'
                  : 'l10-bar-hit l10-bar-hit-down'
                : bar.outcome === 'miss'
                  ? 'l10-bar-miss'
                  : 'l10-bar-push';

            const posStyle: React.CSSProperties = isAbove
              ? {
                  position: 'absolute',
                  bottom: `${(100 - refTopPct).toFixed(2)}%`,
                  height: `max(5px, ${heightPct.toFixed(2)}%)`,
                }
              : {
                  position: 'absolute',
                  top: `${refTopPct.toFixed(2)}%`,
                  height: `max(5px, ${heightPct.toFixed(2)}%)`,
                };

            return (
              <button
                key={`${signal.game_id}-${signal.market}-${bar.date}-${bar.label}-${i}`}
                type="button"
                aria-label={bar.tooltip}
                aria-pressed={isActive}
                onPointerEnter={(e) => {
                  if (e.pointerType !== 'touch') {
                    setActive({ index: i, rect: readAnchorRect(e.currentTarget), pinned: false });
                  }
                }}
                onFocus={(e) => {
                  setActive({ index: i, rect: readAnchorRect(e.currentTarget), pinned: false });
                }}
                onBlur={() => {
                  setActive((prev) => (prev?.index === i && !prev.pinned ? null : prev));
                }}
                onClick={(e) => {
                  e.stopPropagation();
                  const rect = readAnchorRect(e.currentTarget);
                  setActive((prev) =>
                    prev?.index === i && prev.pinned
                      ? null
                      : { index: i, rect, pinned: true }
                  );
                }}
                className="l10-bar-btn relative flex h-full w-full cursor-pointer items-stretch justify-center p-0"
              >
                <span
                  aria-hidden="true"
                  className={`l10-bar-fill l10-bar-rise w-[72%] max-w-[26px] rounded-[3px] transition-opacity duration-150 ${barClass} ${
                    isActive ? 'l10-bar-active' : dimmed ? 'opacity-55' : ''
                  }`}
                  style={{
                    ...posStyle,
                    transformOrigin: isAbove ? 'bottom' : 'top',
                    animationDelay: `${i * 18}ms`,
                  }}
                />
              </button>
            );
          })}
        </div>
      </div>

      {/* Opponent abbr row aligned 1:1 with bars */}
      <div
        aria-hidden="true"
        className="grid w-full gap-1"
        style={{ gridTemplateColumns: `repeat(${bars.length}, minmax(0, 1fr))` }}
      >
        {bars.map((bar, i) => (
          <span
            key={`lbl-${bar.date}-${i}`}
            className={`mono-nums truncate text-center text-caption leading-none tracking-tight ${
              active?.index === i ? 'font-bold text-[#F8FAFC]' : 'text-[#8B9BB8]'
            }`}
          >
            {bar.label}
          </span>
        ))}
      </div>

      {splitIndex !== undefined && leftLabel && rightLabel && (
        <div className="mono-nums flex items-center justify-between pt-0.5 text-caption text-[#8B9BB8]">
          <span>← {leftLabel}</span>
          <span>{rightLabel} →</span>
        </div>
      )}

      {/* Portal-mounted real-score tooltip (never clipped by overflow-hidden Top 5 cards) */}
      {active &&
        activeBar &&
        tooltipStyle &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            role="tooltip"
            className="l10-tooltip pointer-events-none fixed z-[70] rounded-xl px-2.5 py-2 text-caption"
            style={tooltipStyle}
          >
            <div className="flex items-center justify-between gap-2 text-caption">
              <span className="font-bold text-[#F8FAFC]">
                {activeBar.teamAbbr} {activeBar.isHome ? 'vs' : '@'} {activeBar.label}
              </span>
              <span className="mono-nums text-[#8B9BB8]">{activeBar.date}</span>
            </div>
            <div className="mono-nums mt-0.5 flex items-baseline justify-between gap-2">
              <span className="text-small font-bold text-[#F8FAFC]">
                {activeBar.teamScore}–{activeBar.oppScore}
              </span>
              <span className="text-caption font-semibold text-[#CBD5E1]">
                {activeBar.valueLabel}
              </span>
            </div>
            <p
              className={`mt-0.5 text-caption font-semibold ${
                activeBar.outcome === 'hit'
                  ? 'text-[#C8F135]'
                  : activeBar.outcome === 'miss'
                    ? 'text-rose-300'
                    : 'text-[#CBD5E1]'
              }`}
            >
              {activeBar.outcome === 'hit'
                ? '✓ '
                : activeBar.outcome === 'miss'
                  ? '✕ '
                  : '= '}
              {activeBar.outcomeLabel}
            </p>
          </div>,
          document.body
        )}
    </div>
  );
}
