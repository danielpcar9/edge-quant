import { useId, useState } from 'react';
import type { AuditedSignalRow } from '../types';
import { pickShortName, type ClvBarsSummary } from '../utils/clvBars';

interface ClvPickBarsProps {
  summary: ClvBarsSummary<AuditedSignalRow>;
  unit: 'pts' | '%' | 'g';
  /** Picks que cumplen el filtro de señal; el resto se atenúa. */
  isHighlighted: (row: AuditedSignalRow) => boolean;
  dateLabel: (iso: string | null) => string;
}

const OUTCOME = { win: 'ganada', loss: 'perdida', push: 'empate' } as const;
const signed = (v: number, digits = 2) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(digits)}`;

/**
 * Ventaja al cierre de cada pick, uno por barra: a diferencia de la curva acumulada, deja ver si la
 * ventaja viene de todos o de unos pocos. Se recorre con el cursor, el dedo o las flechas.
 */
export function ClvPickBars({ summary, unit, isHighlighted, dateLabel }: ClvPickBarsProps) {
  const titleId = useId();
  const [active, setActive] = useState<number | null>(null);
  const { rows } = summary;
  const suffix = unit === '%' ? '%' : ` ${unit}`;
  const up = Math.max(0.5, ...rows.map((r) => r.clv_points));
  const down = Math.max(0.5, ...rows.map((r) => -r.clv_points));
  const zero = (up / (up + down)) * 100;
  const current = active !== null ? rows[active] : undefined;

  // Extremos con nombre: los que cargan la ventaja y la peor caída, si destaca de verdad.
  const worst = rows.reduce((a, b) => (b.clv_points < a.clv_points ? b : a), rows[0]);
  const named = [...summary.carriers, ...(rows.length >= 10 && -worst.clv_points > (up + down) * 0.3 ? [worst] : [])];

  const pick = (clientX: number, el: HTMLElement) => {
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const i = Math.floor(((clientX - rect.left) / rect.width) * rows.length);
    setActive(Math.max(0, Math.min(rows.length - 1, i)));
  };
  const onKeyDown = (e: React.KeyboardEvent) => {
    const last = rows.length - 1;
    const next =
      e.key === 'ArrowRight'
        ? Math.min(last, (active ?? -1) + 1)
        : e.key === 'ArrowLeft'
          ? Math.max(0, (active ?? rows.length) - 1)
          : e.key === 'Home'
            ? 0
            : e.key === 'End'
              ? last
              : undefined;
    if (e.key === 'Escape') setActive(null);
    if (next === undefined) return;
    e.preventDefault();
    setActive(next);
  };

  const first = dateLabel(rows[0].commence_time ?? rows[0].timestamp);
  const lastDate = dateLabel(rows[rows.length - 1].commence_time ?? rows[rows.length - 1].timestamp);

  return (
    <figure className="audit-slab">
      <figcaption className="flex items-baseline justify-between gap-4">
        <strong id={titleId} className="text-body">
          Ventaja al cierre de cada pick, en {unit === '%' ? 'puntos porcentuales' : unit === 'g' ? 'goles' : 'puntos'}
        </strong>
        <span className="shrink-0 text-caption">{first === lastDate ? first : `${first} al ${lastDate}`}</span>
      </figcaption>

      <div
        role="img"
        tabIndex={0}
        aria-labelledby={titleId}
        aria-describedby={`${titleId}-d`}
        className="audit-plot"
        style={{ gridTemplateColumns: `repeat(${rows.length}, minmax(0, 1fr))`, ['--zero' as string]: `${zero}%` }}
        onPointerMove={(e) => {
          if (e.pointerType === 'mouse' || e.buttons > 0) pick(e.clientX, e.currentTarget);
        }}
        onPointerDown={(e) => pick(e.clientX, e.currentTarget)}
        onPointerLeave={(e) => {
          if (e.pointerType === 'mouse') setActive(null);
        }}
        onKeyDown={onKeyDown}
        onBlur={() => setActive(null)}
      >
        {rows.map((r, i) => {
          const h = Math.max(1.2, (Math.abs(r.clv_points) / (up + down)) * 100);
          return (
            <span
              key={r.id}
              data-negative={r.clv_points < 0 || undefined}
              data-dim={!isHighlighted(r) || undefined}
              data-active={active === i || undefined}
            >
              <i style={{ top: `${r.clv_points < 0 ? zero : zero - h}%`, height: `${h}%` }} />
            </span>
          );
        })}
        {!current &&
          named.map((r) => {
            const i = rows.indexOf(r);
            const x = ((i + 0.5) / rows.length) * 100;
            const onLeft = x > 60;
            const neg = r.clv_points < 0;
            return (
              <strong
                key={r.id}
                aria-hidden="true"
                className="audit-plot-label"
                data-left={onLeft || undefined}
                style={{
                  ...(onLeft ? { right: `${100 - x}%` } : { left: `${x}%` }),
                  ...(neg
                    ? { bottom: `${Math.max(0, 100 - zero - (-r.clv_points / (up + down)) * 100)}%` }
                    : { top: `${Math.max(0, zero - (r.clv_points / (up + down)) * 100)}%` }),
                }}
              >
                {pickShortName(r.recommended_side)}
                <br />
                <span className="num">{signed(r.clv_points)}</span>
              </strong>
            );
          })}
      </div>

      <p role="status" className="min-h-[36px] text-small font-medium">
        {current ? (
          <>
            <strong>{current.recommended_side}</strong>, {dateLabel(current.commence_time ?? current.timestamp)}:{' '}
            <strong className="num">
              {signed(current.clv_points)}
              {suffix}
            </strong>
            {current.outcome ? `, ${OUTCOME[current.outcome]}` : ', sin resultado aún'}
          </>
        ) : (
          <span className="flex flex-wrap gap-x-6 gap-y-1">
            <span>
              <strong>{summary.wins}</strong> le {summary.wins === 1 ? 'ganó' : 'ganaron'} al cierre
            </span>
            {summary.ties > 0 && (
              <span>
                <strong>{summary.ties}</strong> {summary.ties === 1 ? 'igualó' : 'igualaron'}
              </span>
            )}
            <span>
              <strong>{summary.losses}</strong> {summary.losses === 1 ? 'perdió' : 'perdieron'}
            </span>
          </span>
        )}
      </p>
      <p id={`${titleId}-d`} className="visually-hidden">
        {rows.length} picks: {summary.wins} le ganaron al cierre, {summary.ties} igualaron y {summary.losses} perdieron.
        Total {signed(summary.total)}{suffix}, mediana {signed(summary.median)}{suffix}. Usa las flechas para recorrerlos.
      </p>
    </figure>
  );
}
