import { useId, useState } from 'react';
import type { ActiveSignal } from '../../types';
import {
  MATCHUP_EVEN_GAP,
  buildMatchup,
  formatMatchupValue,
  overallMatchupScore,
  projectedScore,
  type MatchupRow,
} from '../../utils/matchupStats';

interface MatchupPanelProps {
  signal: ActiveSignal;
  awayAbbr: string;
  homeAbbr: string;
}

const SOURCE_BY_SPORT: Record<ActiveSignal['sport'], string> = {
  NFL: 'play-by-play de nflverse (temporada regular)',
  NBA: 'estadísticas de equipo y rival de ESPN',
  NHL: 'MoneyPuck (por situación) y la API oficial de la NHL',
};

/** Percentile tone: top third green, middle amber, bottom third red (100 = best unit of the league). */
const pctTone = (p: number) => (p >= 67 ? 'mu-hi' : p > 33 ? 'mu-mid' : 'mu-lo');

function scoreTone(score: number | null): string {
  if (score == null) return 'mu-even';
  if (score >= 50 + MATCHUP_EVEN_GAP / 2) return 'mu-off';
  if (score <= 50 - MATCHUP_EVEN_GAP / 2) return 'mu-def';
  return 'mu-even';
}

function AdvantageLabel({ row, offAbbr, defAbbr }: { row: MatchupRow; offAbbr: string; defAbbr: string }) {
  const g = Math.round(row.gap);
  if (Math.abs(g) < MATCHUP_EVEN_GAP) return <span className="mu-adv mu-even">Parejo</span>;
  return g > 0 ? (
    <span className="mu-adv mu-off">
      {offAbbr} +{g}
    </span>
  ) : (
    <span className="mu-adv mu-def">
      {defAbbr} +{-g}
    </span>
  );
}

/** Diverging bar: grows from the center toward the better unit (left = offense, right = defense). */
function GapBar({ gap }: { gap: number }) {
  const width = Math.min(50, Math.abs(gap) / 2);
  const even = Math.abs(gap) < MATCHUP_EVEN_GAP;
  const side = gap > 0 ? 'mu-bar-off' : 'mu-bar-def';
  return (
    <span className="mu-bar" aria-hidden="true">
      <span className="mu-bar-mid" />
      {even ? (
        <span className="mu-bar-fill mu-bar-even" style={{ left: '47%', width: '6%' }} />
      ) : (
        <span
          className={`mu-bar-fill ${side}`}
          style={gap > 0 ? { right: '50%', width: `${width}%` } : { left: '50%', width: `${width}%` }}
        />
      )}
    </span>
  );
}

export function MatchupPanel({ signal, awayAbbr, homeAbbr }: MatchupPanelProps) {
  const [offenseKey, setOffenseKey] = useState<'away' | 'home'>('away');
  const headingId = useId();
  const away = signal.away_matchup;
  const home = signal.home_matchup;
  if (!away || !home) return null;

  const sport = signal.sport;
  const offIsAway = offenseKey === 'away';
  const offAbbr = offIsAway ? awayAbbr : homeAbbr;
  const defAbbr = offIsAway ? homeAbbr : awayAbbr;
  const groups = buildMatchup(sport, offIsAway ? away : home, offIsAway ? home : away);
  if (groups.length === 0) return null;
  const overall = overallMatchupScore(groups);
  const score = projectedScore(signal);
  const offProj = offIsAway ? score.away : score.home;
  const unit = sport === 'NHL' ? 'goles' : 'pts';
  const withBall = sport === 'NFL' ? 'con el balón' : 'al ataque';
  const games = Math.min(away.games ?? Infinity, home.games ?? Infinity);

  return (
    <section className="read-card mu-panel space-y-3" aria-labelledby={headingId}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 id={headingId} className="read-eyebrow">
          Matchup por unidad
        </h3>
        <div className="read-seg" role="group" aria-label="Elige qué equipo ataca">
          {(['away', 'home'] as const).map((k) => (
            <button
              key={k}
              type="button"
              className="read-seg-btn"
              aria-pressed={offenseKey === k}
              onClick={() => setOffenseKey(k)}
            >
              {k === 'away' ? awayAbbr : homeAbbr} {withBall}
            </button>
          ))}
        </div>
      </div>

      <div className="mu-summary">
        <div className="read-tile mu-summary-main px-3 py-2">
          <p className="text-caption read-tm">
            Ataque de {offAbbr} vs defensa de {defAbbr}
          </p>
          <p className={`num font-display-condensed text-display font-extrabold leading-none ${scoreTone(overall)}`}>
            {overall ?? '—'}
          </p>
          <p className="text-caption read-tm">
            Matchup general
            {offProj != null && Number.isFinite(offProj) && (
              <>
                {' '}
                · {offAbbr} proyecta{' '}
                <span className="num font-bold read-tp">
                  {offProj.toFixed(sport === 'NHL' ? 2 : 1)} {unit}
                </span>
              </>
            )}
          </p>
        </div>
        <ul className="mu-summary-groups" aria-label="Matchup por grupo">
          {groups.map((g) => (
            <li key={g.group.id} className="read-tile flex items-center justify-between gap-2 px-3 py-1.5">
              <span className="text-small read-ts">{g.group.label}</span>
              <span className={`num text-body font-bold ${scoreTone(g.score)}`}>{g.score ?? '—'}</span>
            </li>
          ))}
        </ul>
      </div>
      <p className="text-caption leading-relaxed read-tm">
        50 es parejo: arriba de 50 la mejor unidad es el ataque de {offAbbr}; abajo, la defensa de {defAbbr}. Cada
        estadística trae su percentil en la liga (100 = la mejor de la liga, sea mejor alta o baja) y la barra crece
        hacia la unidad que lleva ventaja.
      </p>

      {groups.map((g) => (
        <div key={g.group.id} className="space-y-1">
          <div className="mu-group-head">
            <h4 className="text-small font-bold read-tp">{g.group.label}</h4>
            <span className="text-caption read-tm">
              Matchup <span className={`num font-bold ${scoreTone(g.score)}`}>{g.score ?? '—'}</span>
            </span>
          </div>
          <div className="mu-cols text-caption read-tm" aria-hidden="true">
            <span className="mu-c-label" />
            <span className="mu-c-off">{offAbbr} ataque</span>
            <span className="mu-c-bar" />
            <span className="mu-c-def">{defAbbr} defensa</span>
            <span className="mu-c-adv">Ventaja</span>
          </div>
          <ul className="mu-rows">
            {g.rows.map((r) => (
              <li
                key={r.metric.key}
                className="mu-row"
                aria-label={`${r.metric.label}: ${offAbbr} ${formatMatchupValue(r.offValue, r.metric.format)}, percentil ${r.offPct}; ${defAbbr} permite ${formatMatchupValue(r.defValue, r.metric.format)}, percentil ${r.defPct}`}
              >
                <span className="mu-c-label text-small read-ts">{r.metric.label}</span>
                <span className="mu-c-off num text-small">
                  <span className="read-tp">{formatMatchupValue(r.offValue, r.metric.format)}</span>{' '}
                  <span className={`mu-pct ${pctTone(r.offPct)}`}>{r.offPct}</span>
                </span>
                <span className="mu-c-bar">
                  <GapBar gap={r.gap} />
                </span>
                <span className="mu-c-def num text-small">
                  <span className={`mu-pct ${pctTone(r.defPct)}`}>{r.defPct}</span>{' '}
                  <span className="read-tp">{formatMatchupValue(r.defValue, r.metric.format)}</span>
                </span>
                <span className="mu-c-adv text-caption">
                  <AdvantageLabel row={r} offAbbr={offAbbr} defAbbr={defAbbr} />
                </span>
              </li>
            ))}
          </ul>
        </div>
      ))}

      <p className="text-caption leading-relaxed read-tm">
        Temporada en curso{Number.isFinite(games) ? ` · ${games} partidos` : ''} · Fuente: {SOURCE_BY_SPORT[sport]}. La
        columna de defensa es lo que esa defensa permite
        {sport === 'NFL' ? ' (en equipos especiales, el valor de cada equipo)' : ''}. Es contexto informativo: no entra a
        la línea justa ni a las señales.
      </p>
    </section>
  );
}
