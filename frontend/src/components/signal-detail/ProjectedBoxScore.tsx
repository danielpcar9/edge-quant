import type { ActiveSignal, RecentGameItem } from '../../types';
import { projectedScore } from '../../utils/matchupStats';

interface ProjectedBoxScoreProps {
  signal: ActiveSignal;
  awayAbbr: string;
  homeAbbr: string;
  /** Market total of the same game (sibling totals signal), when known. */
  marketTotal?: number | null;
  /** Compact version for the end of "Nuestra lectura" (no defensive context). */
  compact?: boolean;
}

const avg = (games: RecentGameItem[] | undefined, key: 'pf' | 'pa'): number | null => {
  if (!games || games.length === 0) return null;
  const vals = games.map((g) => g[key]).filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
  return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
};

const record = (games: RecentGameItem[] | undefined): string | null => {
  if (!games || games.length === 0) return null;
  const w = games.filter((g) => g.pf > g.pa).length;
  const l = games.filter((g) => g.pf < g.pa).length;
  return `${w}-${l}`;
};

export function ProjectedBoxScore({ signal, awayAbbr, homeAbbr, marketTotal, compact = false }: ProjectedBoxScoreProps) {
  const isNhl = signal.sport === 'NHL';
  const unit = isNhl ? 'goles' : 'pts';
  const score = projectedScore(signal);
  const projAway = score.away;
  const projHome = score.home;
  const fmt = (v: number | null | undefined, d = isNhl ? 2 : 1) => (v == null || !Number.isFinite(v) ? '—' : v.toFixed(d));
  const rows = [
    {
      abbr: awayAbbr,
      proj: projAway,
      games: signal.away_recent_games,
      rest: signal.away_rest_days,
      ctx: signal.away_defensive_context ?? [],
    },
    {
      abbr: homeAbbr,
      proj: projHome,
      games: signal.home_recent_games,
      rest: signal.home_rest_days,
      ctx: signal.home_defensive_context ?? [],
    },
  ];
  const hasForm = rows.some((r) => (r.games?.length ?? 0) > 0);
  const n = Math.max(signal.away_recent_games?.length ?? 0, signal.home_recent_games?.length ?? 0);
  const fairTotal =
    signal.fair_total ??
    (projAway != null && projHome != null && Number.isFinite(projAway) && Number.isFinite(projHome) ? projAway + projHome : null);
  const restLabel = (d: number | null) => (d == null ? '—' : d === 0 ? 'B2B' : `${d} d`);

  return (
    <section className="read-card space-y-2.5" aria-labelledby={`box-${compact ? 'c' : 'f'}-heading`}>
      <h3 id={`box-${compact ? 'c' : 'f'}-heading`} className="read-eyebrow">
        Box score proyectado
      </h3>
      <p className="text-caption leading-relaxed read-tm">
        {score.isModel ? 'Proyección por equipo del modelo (línea justa, sin mezclar con el mercado)' : 'Proyección por equipo del modelo'}
        {hasForm ? `. A favor y en contra: promedio de ${unit} en los últimos ${n} partidos` : ''}. No hay proyección por
        jugador.
      </p>
      <div className="read-table-scroll" tabIndex={0} role="region" aria-label="Box score proyectado, desplazable">
        <table className="read-table w-full text-small">
          <thead>
            <tr>
              <th scope="col">Equipo</th>
              <th scope="col">Proy.</th>
              {hasForm && <th scope="col">A favor</th>}
              {hasForm && <th scope="col">En contra</th>}
              {!compact && hasForm && <th scope="col">Récord</th>}
              <th scope="col">Descanso</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.abbr}>
                <th scope="row">{r.abbr}</th>
                <td className="num font-bold">{fmt(r.proj)}</td>
                {hasForm && <td className="num">{fmt(avg(r.games, 'pf'), 1)}</td>}
                {hasForm && <td className="num">{fmt(avg(r.games, 'pa'), 1)}</td>}
                {!compact && hasForm && <td className="num">{record(r.games) ?? '—'}</td>}
                <td className="num">{restLabel(r.rest)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {(fairTotal != null || marketTotal != null) && (
        <div className="read-tile flex items-center justify-between gap-2 px-3 py-2">
          {fairTotal != null && (
            <span className="text-caption read-tm">
              Total justo <span className="num text-small font-bold read-lime">{fmt(fairTotal, 1)}</span> {unit}
            </span>
          )}
          {marketTotal != null && (
            <span className="text-caption read-tm">
              Mercado <span className="num text-small font-bold read-tp">{marketTotal.toFixed(1)}</span>
            </span>
          )}
        </div>
      )}
      {!compact && rows.some((r) => r.ctx.length > 0) && (
        <ul className="space-y-1.5">
          {rows
            .filter((r) => r.ctx.length > 0)
            .map((r) => (
              <li key={r.abbr} className="text-caption leading-relaxed read-tm">
                <span className="font-bold read-ts">{r.abbr}</span> {r.ctx.map((c) => c.label_es).join(' · ')}
              </li>
            ))}
        </ul>
      )}
    </section>
  );
}
