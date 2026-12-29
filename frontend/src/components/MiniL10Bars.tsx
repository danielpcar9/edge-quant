import { useCallback, useEffect, useId, useRef, useState } from 'react';
import type { ActiveSignal } from '../types';
import { buildL10Series, formatSpread } from '../utils/signalSummary';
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
 * Últimos 10 partidos reales contra la línea: un tallo y un punto por partido, con la línea como
 * eje. Acierto = punto lleno arriba o abajo del eje; fallo = punto hueco; empate = gris sobre el eje.
 * Es una sola parada de Tab: las flechas (Inicio y Fin) recorren los partidos. El detalle sale en
 * un CleanTooltip montado en portal (nunca se corta dentro de tarjetas con overflow-hidden).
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
  const barRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const [tabIndexAt, setTabIndexAt] = useState<number | null>(null);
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

  const { bars, threshold, title, summaryText, hits, total, pushes, splitIndex, leftLabel, rightLabel } =
    series;
  const line = signal.side_market_line;
  const periodTag = signal.market.endsWith('_1h') ? ' 1H' : '';
  const isTotals = signal.market === 'totals' || signal.market === 'totals_1h';
  const verb = isTotals ? (
    <>
      {signal.side_key === 'over' ? (
        'pasó'
      ) : (
        <>
          <span className="hidden sm:inline">quedó </span>bajo
        </>
      )}{' '}
      {line.toFixed(1)}
    </>
  ) : signal.market === 'moneyline' ? (
    'ganó'
  ) : (
    `cubrió ${formatSpread(line).replace('-', '−')}`
  );
  // Totales: a 360 px solo caben las siglas; el divisor ya separa los partidos de cada equipo.
  const who =
    splitIndex !== undefined ? (
      <>
        <span className="sm:hidden">
          {leftLabel} · {rightLabel}
        </span>
        <span className="hidden sm:inline">
          {splitIndex} de {leftLabel} · {total - splitIndex} de {rightLabel}
        </span>
      </>
    ) : (
      `Últimos ${total} de ${bars[0].teamAbbr}`
    );
  const pushNote = pushes > 0 ? ` · ${pushes} ${pushes === 1 ? 'empate' : 'empates'}` : '';
  const tabStop = Math.min(tabIndexAt ?? bars.length - 1, bars.length - 1);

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
      <div aria-hidden="true" className="t5-row">
        <span className="whitespace-nowrap">
          <span className="t5-figure">
            {hits} de {total}
          </span>{' '}
          {verb}
          {periodTag}
          {pushNote}
        </span>
        <span className="truncate">{who}</span>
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
        onKeyDown={(e) => {
          const next =
            e.key === 'ArrowRight'
              ? Math.min(bars.length - 1, tabStop + 1)
              : e.key === 'ArrowLeft'
                ? Math.max(0, tabStop - 1)
                : e.key === 'Home'
                  ? 0
                  : e.key === 'End'
                    ? bars.length - 1
                    : null;
          if (next === null) return;
          // El carrusel también escucha flechas: aquí solo mueven el partido.
          e.preventDefault();
          e.stopPropagation();
          lastPointerTypeRef.current = '';
          barRefs.current[next]?.focus();
        }}
        className={`relative w-full select-none ${compact ? 'h-[38px] sm:h-[44px]' : 'h-[54px]'}`}
      >
        {/* Vertical 5+5 divider for Totals */}
        {splitIndex !== undefined && splitIndex > 0 && splitIndex < bars.length && (
          <div
            aria-hidden="true"
            className="l10-split-line pointer-events-none absolute inset-y-0 z-10"
            style={{ left: `${(splitIndex / bars.length) * 100}%` }}
          />
        )}

        {/* Eje: la línea de la apuesta (la cifra va en el encabezado, nunca encima de un partido) */}
        {threshold !== null && (
          <div
            aria-hidden="true"
            className="l10-ref-line pointer-events-none absolute inset-x-0 z-20"
            style={{ top: `${refTopPct}%` }}
           />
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

            const isPush = bar.outcome === 'push';
            const stem = isPush ? 0 : Math.max(heightPct, 10);
            const dotTop = Math.min(89, Math.max(11, isAbove ? refTopPct - stem : refTopPct + stem));

            return (
              <button
                key={`${signal.game_id}-${signal.market}-${bar.date}-${bar.label}-${i}`}
                ref={(el) => {
                  barRefs.current[i] = el;
                }}
                type="button"
                tabIndex={i === tabStop ? 0 : -1}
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
                  setTabIndexAt(i);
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
                data-outcome={bar.outcome}
                className={`l10-bar-btn relative block h-full w-full cursor-pointer p-0 transition-opacity duration-150 ${
                  dimmed ? 'opacity-55' : ''
                }`}
              >
                <i
                  aria-hidden="true"
                  className="l10-stem"
                  style={{
                    top: `${Math.min(refTopPct, dotTop)}%`,
                    height: `${isPush ? 0 : Math.abs(dotTop - refTopPct)}%`,
                  }}
                />
                <i
                  aria-hidden="true"
                  className={`l10-dot ${isActive ? 'l10-dot-active' : ''}`}
                  style={{ top: `${isPush ? refTopPct : dotTop}%` }}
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
            className={`l10-opp ${
              active?.index === i ? 'text-[var(--text-primary)]' : 'text-[var(--text-muted)]'
            }`}
          >
            {bar.label}
          </span>
        ))}
      </div>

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
