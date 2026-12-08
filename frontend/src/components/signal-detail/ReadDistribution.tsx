import { useMemo } from 'react';
import type { ActiveSignal, SideComparison } from '../../types';
import { modelDistribution } from '../../utils/lineModel';
import type { ReadKind } from '../../hooks/useSiblingSignal';
import { MarginHistogram } from './MarginHistogram';
import { pct, sideLineLabel } from './readFormat';

interface ReadDistributionProps {
  /** Signal of the market being shown (spreads or totals of the same game and half). */
  signal: ActiveSignal;
  kind: ReadKind;
  availableKinds: ReadKind[];
  onKindChange: (k: ReadKind) => void;
  awayAbbr: string;
  homeAbbr: string;
  /** Side key drawn in lime. */
  limeKey: SideComparison['key'];
}

function tickStepFor(signal: ActiveSignal, kind: ReadKind): number {
  if (signal.sport === 'NHL') return kind === 'total' ? 2 : 1;
  const half = signal.market.endsWith('_1h');
  if (kind === 'spread') return half ? 4 : 7;
  return signal.sport === 'NBA' ? (half ? 8 : 15) : half ? 5 : 10;
}

export function ReadDistribution({
  signal,
  kind,
  availableKinds,
  onKindChange,
  awayAbbr,
  homeAbbr,
  limeKey,
}: ReadDistributionProps) {
  const dist = useMemo(() => modelDistribution(signal), [signal]);
  const isTotal = kind === 'total';
  const sideA = signal.sides.find((s) => s.key === (isTotal ? 'under' : 'away'));
  const sideB = signal.sides.find((s) => s.key === (isTotal ? 'over' : 'home'));
  if (!dist || !sideA || !sideB) return null;

  const limeSide = limeKey === sideA.key ? sideA : sideB;
  const marketCut = isTotal ? sideB.market_line : -sideB.market_line;
  const oursCut = isTotal ? sideB.fair_line : -sideB.fair_line;
  const limeAbove = limeSide === sideB;
  const goals = signal.sport === 'NHL';
  const leftLabel = isTotal ? (goals ? 'Menos goles' : 'Menos puntos') : `${awayAbbr} gana por`;
  const rightLabel = isTotal ? (goals ? 'Más goles' : 'Más puntos') : `${homeAbbr} gana por`;
  const tickLabel = (x: number) => (isTotal ? `${x}` : x === 0 ? 'Empate' : `${Math.abs(x)}`);
  const marketLabel = sideLineLabel(signal, limeSide, limeSide.market_line);
  const oursLabel = sideLineLabel(signal, limeSide, limeSide.fair_line);
  const aria = `Distribución del modelo para ${isTotal ? 'el total' : 'el margen final'}. Mercado ${marketLabel}, nuestra línea ${oursLabel}. ${sideLineLabel(signal, sideA, sideA.market_line)} cubre ${pct(sideA.cover_prob_pct)}; ${sideLineLabel(signal, sideB, sideB.market_line)} cubre ${pct(sideB.cover_prob_pct)}.`;

  return (
    <section className="read-card space-y-3" aria-labelledby="read-dist-heading">
      <div className="flex items-center justify-between gap-2">
        <h3 id="read-dist-heading" className="read-eyebrow">
          {isTotal ? 'Total del partido' : 'Margen final'}
        </h3>
        {availableKinds.length > 1 && (
          <div className="read-seg" role="group" aria-label="Ver spread o total">
            {availableKinds.map((k) => (
              <button
                key={k}
                type="button"
                aria-pressed={k === kind}
                onClick={() => onKindChange(k)}
                className="read-seg-btn"
              >
                {k === 'spread' ? 'Spread' : 'Total'}
              </button>
            ))}
          </div>
        )}
      </div>
      <MarginHistogram
        dist={dist}
        marketCut={marketCut}
        oursCut={oursCut}
        limeAbove={limeAbove}
        leftLabel={leftLabel}
        rightLabel={rightLabel}
        tickLabel={tickLabel}
        tickStep={tickStepFor(signal, kind)}
        ariaLabel={aria}
      />
      <ul className="flex flex-wrap gap-x-3 gap-y-1.5 text-caption" aria-label="Leyenda">
        <li>
          <span aria-hidden="true" style={{ color: 'var(--read-marker)' }}>▼</span>{' '}
          <span className="read-tm">Mercado</span> <span className="num read-tp">{marketLabel}</span>
        </li>
        <li>
          <span aria-hidden="true" className="read-lime">┆</span> <span className="read-tm">Nuestra</span>{' '}
          <span className="num read-tp">{oursLabel}</span>
        </li>
        <li>
          <span aria-hidden="true" style={{ color: 'var(--read-pick)' }}>■</span>{' '}
          <span className="read-tm">Distribución del modelo</span>
        </li>
      </ul>
      <div className="grid grid-cols-2 gap-2">
        {[sideA, sideB].map((s) => {
          const lime = s === limeSide;
          return (
            <div key={s.key} className={`read-tile px-3 py-2.5 ${lime ? 'read-tile-lime' : ''}`}>
              <p className="num text-small font-bold read-tp">{sideLineLabel(signal, s, s.market_line)}</p>
              <p>
                <span className={`num text-title font-bold ${lime ? 'read-lime' : 'read-tp'}`}>{pct(s.cover_prob_pct)}</span>{' '}
                <span className="text-caption read-tm">cubre</span>
              </p>
            </div>
          );
        })}
      </div>
    </section>
  );
}
