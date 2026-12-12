import type { ActiveSignal } from '../../types';
import { projectedScore } from '../../utils/matchupStats';
import { pct, signedOdds } from './readFormat';

interface ReadScoreBarProps {
  signal: ActiveSignal;
  awayAbbr: string;
  homeAbbr: string;
  /** Team drawn in lime (the side our read leans to); the other uses the neutral chart tone. */
  limeKey: 'home' | 'away';
}

export function ReadScoreBar({ signal, awayAbbr, homeAbbr, limeKey }: ReadScoreBarProps) {
  const ml = signal.moneyline;
  if (!ml) return null;
  const isNhl = signal.sport === 'NHL';
  const score = projectedScore(signal);
  const awayPts = score.away;
  const homePts = score.home;
  const marketWeight = ml.market_weight_pct;
  const fmtPts = (v: number | null) => (v == null || !Number.isFinite(v) ? '—' : v.toFixed(isNhl ? 2 : 1));
  const awayWin = ml.away_win_prob_pct;
  const homeWin = ml.home_win_prob_pct;
  const sims = signal.simulations > 0 ? signal.simulations.toLocaleString('es-MX') : null;
  const awayTone = limeKey === 'away' ? 'var(--read-pick)' : 'var(--read-other)';
  const homeTone = limeKey === 'home' ? 'var(--read-pick)' : 'var(--read-other)';

  return (
    <section className="read-card space-y-3" aria-labelledby="read-score-heading">
      <h3 id="read-score-heading" className="read-eyebrow">
        Nuestra lectura
      </h3>
      <div className="flex items-end justify-between gap-2">
        <div>
          <p className="text-small read-ts">{awayAbbr}</p>
          <p className="font-display-condensed text-display font-extrabold leading-none read-tp">{fmtPts(awayPts)}</p>
        </div>
        <p className="pb-0.5 text-center text-caption read-tm">
          {score.isModel ? (
            <>
              Marcador justo
              <br />
              del modelo
            </>
          ) : sims ? (
            <>
              Promedio de {sims}
              <br />
              simulaciones
            </>
          ) : (
            'Marcador justo del modelo'
          )}
        </p>
        <div className="text-right">
          <p className="text-small read-ts">{homeAbbr}</p>
          <p className="font-display-condensed text-display font-extrabold leading-none read-tp">{fmtPts(homePts)}</p>
        </div>
      </div>
      <div
        className="flex h-2 gap-0.5 overflow-hidden rounded"
        role="img"
        aria-label={`${awayAbbr} gana ${pct(awayWin)}, ${homeAbbr} gana ${pct(homeWin)}`}
      >
        {/* Lado de nuestra lectura: degradado en OKLCH (sin zona gris en medio); el otro lado, tono neutro. */}
        <span
          className={limeKey === 'away' ? 'read-score-pick read-score-pick-away' : 'read-score-other'}
          style={{ flexGrow: awayWin, background: limeKey === 'away' ? undefined : awayTone }}
        />
        <span
          className={limeKey === 'home' ? 'read-score-pick read-score-pick-home' : 'read-score-other'}
          style={{ flexGrow: homeWin, background: limeKey === 'home' ? undefined : homeTone }}
        />
      </div>
      <div className="flex items-start justify-between gap-2">
        <div>
          <p className="text-small read-ts">
            {awayAbbr} gana <span className="num text-body font-bold read-tp">{pct(awayWin)}</span>
          </p>
          <p className="text-caption read-tm">
            justo <span className="num text-small read-tp">{signedOdds(ml.away_fair_odds)}</span>
          </p>
        </div>
        <div className="text-right">
          <p className="text-small read-ts">
            {homeAbbr} gana <span className="num text-body font-bold read-tp">{pct(homeWin)}</span>
          </p>
          <p className="text-caption read-tm">
            justo <span className="num text-small read-tp">{signedOdds(ml.home_fair_odds)}</span>
          </p>
        </div>
      </div>
      {score.isModel && marketWeight != null && (
        <p className="text-caption leading-relaxed read-tm">
          El marcador es el del modelo puro. Las probabilidades de victoria mezclan el modelo con la línea actual (
          {Math.round(marketWeight)}% mercado), la misma regla validada que usan las señales.
        </p>
      )}
    </section>
  );
}
