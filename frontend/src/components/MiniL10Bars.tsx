import { useCallback, useEffect, useId, useRef, useState } from 'react';
import type { ActiveSignal } from '../types';
import { buildL10Series } from '../utils/signalSummary';
import { CleanTooltipSurface } from './CleanTooltip';
import { readTooltipAnchorRect, type TooltipAnchorRect } from '../utils/tooltipPosition';

interface MiniL10BarsProps {
  signal: ActiveSignal;
  compact?: boolean;
}

interface ActiveBarState {
  index: number;
  rect: TooltipAnchorRect;
  source: 'hover' | 'focus' | 'click';
}

/**
 * Full-width responsive Last-10 real game bar strip with dashed reference line
 * and a portal-mounted CleanTooltip (zero clipping inside overflow-hidden cards).
 */
export function MiniL10Bars({ signal, compact = false }: MiniL10BarsProps) {
  const series = buildL10Series(signal);
  const rawId = useId();
  const tooltipId = `od-l10-tip-${rawId.replace(/:/g, '')}`;
  const rootRef = useRef<HTMLDivElement>(null);
  const surfaceRef = useRef<HTMLDivElement | null>(null);
  const closeTimerRef = useRef<number | null>(null);
  const lastPointerTypeRef = useRef<string>('');
  const [active, setActive] = useState<ActiveBarState | null>(null);
  const [lastShown, setLastShown] = useState<{ index: number; rect: TooltipAnchorRect } | null>(null);

  const clearCloseTimer = useCallback(() => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }, []);

  const dismiss = useCallback(() => {
    clearCloseTimer();
    setActive(null);
  }, [clearCloseTimer]);

  const scheduleHoverClose = useCallback(() => {
    clearCloseTimer();
    closeTimerRef.current = window.setTimeout(() => {
      setActive((prev) => (prev?.source === 'hover' ? null : prev));
      closeTimerRef.current = null;
    }, 90);
  }, [clearCloseTimer]);

  const activateBar = useCallback(
    (index: number, el: HTMLElement, source: 'hover' | 'focus' | 'click') => {
      clearCloseTimer();
      const rect = readTooltipAnchorRect(el);
      setLastShown({ index, rect });
      setActive({ index, rect, source });
    },
    [clearCloseTimer]
  );

  useEffect(() => clearCloseTimer, [clearCloseTimer]);

  useEffect(() => {
    if (active === null) return;
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (
        target &&
        (rootRef.current?.contains(target) || surfaceRef.current?.contains(target))
      ) {
        return;
      }
      dismiss();
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.stopPropagation();
        dismiss();
      }
    };
    window.addEventListener('scroll', dismiss, { passive: true, capture: true });
    window.addEventListener('resize', dismiss, { passive: true });
    window.addEventListener('pointerdown', onPointerDown, true);
    window.addEventListener('keydown', onKeyDown, true);
    return () => {
      window.removeEventListener('scroll', dismiss, { capture: true });
      window.removeEventListener('resize', dismiss);
      window.removeEventListener('pointerdown', onPointerDown, true);
      window.removeEventListener('keydown', onKeyDown, true);
    };
  }, [active, dismiss]);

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
  const shownIndex = active?.index ?? lastShown?.index ?? null;
  const shownBar = shownIndex !== null ? bars[shownIndex] ?? null : null;
  const shownRect = active?.rect ?? lastShown?.rect ?? null;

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
        onPointerLeave={(e) => {
          if (e.pointerType !== 'touch') {
            scheduleHoverClose();
          }
        }}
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
                aria-label={`${bar.teamAbbr} ${bar.isHome ? 'vs' : '@'} ${bar.label} (${bar.date})`}
                aria-describedby={isActive ? tooltipId : undefined}
                aria-pressed={isActive}
                onPointerDown={(e) => {
                  lastPointerTypeRef.current = e.pointerType;
                }}
                onPointerCancel={() => {
                  lastPointerTypeRef.current = '';
                }}
                onPointerEnter={(e) => {
                  if (e.pointerType !== 'touch') {
                    const nextSource =
                      active?.index === i && active.source === 'click' ? 'click' : 'hover';
                    activateBar(i, e.currentTarget, nextSource);
                  }
                }}
                onFocus={(e) => {
                  if (lastPointerTypeRef.current === 'touch') return;
                  activateBar(i, e.currentTarget, 'focus');
                }}
                onBlur={(e) => {
                  lastPointerTypeRef.current = '';
                  const next = e.relatedTarget as Node | null;
                  if (next && (rootRef.current?.contains(next) || surfaceRef.current?.contains(next))) {
                    return;
                  }
                  dismiss();
                }}
                onClick={(e) => {
                  e.stopPropagation();
                  const el = e.currentTarget;
                  lastPointerTypeRef.current = '';
                  if (active?.index === i && active.source === 'hover') {
                    activateBar(i, el, 'click');
                    return;
                  }
                  if (active?.index === i) {
                    dismiss();
                  } else {
                    activateBar(i, el, 'click');
                  }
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

      {/* Portal-mounted CleanTooltip (never clipped by overflow-hidden Top 5 cards) */}
      <CleanTooltipSurface
        id={tooltipId}
        open={active !== null && shownBar !== null}
        anchorRect={shownRect}
        width={196}
        estimatedHeight={74}
        surfaceRef={surfaceRef}
        onSurfacePointerEnter={clearCloseTimer}
        onSurfacePointerLeave={scheduleHoverClose}
      >
        {shownBar && (
          <>
            <div className="flex items-center justify-between gap-2 text-caption">
              <span className="od-tooltip-title">
                {shownBar.teamAbbr} {shownBar.isHome ? 'vs' : '@'} {shownBar.label}
              </span>
              <span className="od-tooltip-meta mono-nums">{shownBar.date}</span>
            </div>
            <div className="mt-0.5 flex items-baseline justify-between gap-2">
              <span className="od-tooltip-title num text-small">
                {shownBar.teamScore}–{shownBar.oppScore}
              </span>
              <span className="od-tooltip-sub num text-caption">{shownBar.valueLabel}</span>
            </div>
            <p
              className={`mt-0.5 text-caption ${
                shownBar.outcome === 'hit'
                  ? 'od-tooltip-pos'
                  : shownBar.outcome === 'miss'
                    ? 'od-tooltip-neg'
                    : 'od-tooltip-sub'
              }`}
            >
              {shownBar.outcome === 'hit'
                ? '✓ '
                : shownBar.outcome === 'miss'
                  ? '✕ '
                  : '= '}
              {shownBar.outcomeLabel}
            </p>
          </>
        )}
      </CleanTooltipSurface>
    </div>
  );
}
