import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { Check, Plus } from 'lucide-react';
import type { ActiveSignal, SideComparison } from '../../types';
import {
  altLineSignal,
  fairOddsFromProb,
  isTotalsMarket,
  oppositeLine,
  sideProbAtLine,
  type LineProb,
} from '../../utils/lineModel';
import { altPickStorageId, pickStorageId } from '../../utils/trackedPicks';
import { pct, sideLineLabel, signedLine, signedOdds } from './readFormat';
import { peekMotionIntensity, primeSuccessPulse } from '../../utils/motionFrequency';
import { MorphIcon } from '../MorphIcon';

interface AltLinePricerProps {
  /** Spreads or totals signal (same game, same half). */
  signal: ActiveSignal;
  /** Side the slider moves (drawn in lime). */
  primaryKey: SideComparison['key'];
  trackedIds?: Set<string>;
  onToggleTrack?: (signal: ActiveSignal) => void;
}

function rangeFor(signal: ActiveSignal): number {
  const half = signal.market.endsWith('_1h');
  if (signal.sport === 'NHL') return 2;
  if (isTotalsMarket(signal.market)) return signal.sport === 'NBA' ? (half ? 8 : 15) : half ? 6 : 10;
  return half ? 6 : 12;
}

export function AltLinePricer({ signal, primaryKey, trackedIds, onToggleTrack }: AltLinePricerProps) {
  const isTotals = isTotalsMarket(signal.market);
  const primary = signal.sides.find((s) => s.key === primaryKey);
  const other = signal.sides.find((s) => s.key !== primaryKey);
  const marketLine = primary?.market_line ?? 0;
  const [line, setLine] = useState<number>(marketLine);
  const sliderId = useId();
  const [pulsingId, setPulsingId] = useState<string | null>(null);
  const pulseTimerRef = useRef<number | null>(null);
  useEffect(
    () => () => {
      if (pulseTimerRef.current !== null) window.clearTimeout(pulseTimerRef.current);
    },
    []
  );
  const helpId = `${sliderId}-help`;

  const probs = useMemo((): { a: LineProb; b: LineProb } | null => {
    if (!primary || !other) return null;
    let a: LineProb;
    if (Math.abs(line - primary.market_line) < 1e-6) {
      // At the market line show the backend's own cover probabilities (identical for NFL/NBA,
      // and keeps NHL consistent with the side cards above).
      const win = primary.cover_prob_pct / 100;
      const loss = other.cover_prob_pct / 100;
      a = { win, loss, push: Math.max(0, 1 - win - loss) };
    } else {
      a = sideProbAtLine(signal, primary, line);
    }
    return { a, b: { win: a.loss, loss: a.win, push: a.push } };
  }, [signal, primary, other, line]);

  if (!primary || !other || !probs) return null;

  const span = rangeFor(signal);
  const min = Math.max(isTotals ? 0.5 : -Infinity, marketLine - span);
  const max = marketLine + span;
  const otherLine = oppositeLine(isTotals, line);
  const labelA = sideLineLabel(signal, primary, line);
  const labelB = sideLineLabel(signal, other, otherLine);
  const atMarket = Math.abs(line - marketLine) < 1e-6;
  const showPush = probs.a.push >= 0.005;

  const entries: { side: SideComparison; sideLine: number; label: string; p: LineProb; lime: boolean }[] = [
    { side: primary, sideLine: line, label: labelA, p: probs.a, lime: true },
    { side: other, sideLine: otherLine, label: labelB, p: probs.b, lime: false },
  ];

  return (
    <section className="read-card space-y-3" aria-labelledby={`${sliderId}-heading`}>
      <div className="flex items-center justify-between gap-2">
        <h3 id={`${sliderId}-heading`} className="read-eyebrow">
          Líneas alternas
        </h3>
        <output htmlFor={sliderId} className="num text-title font-bold read-lime">
          {labelA}
        </output>
      </div>
      <input
        id={sliderId}
        type="range"
        className="read-range"
        min={min}
        max={max}
        step={0.5}
        value={line}
        onChange={(e) => setLine(Number(e.target.value))}
        aria-label={`Línea alterna de ${isTotals ? primary.key === 'over' ? 'Over' : 'Under' : sideLineLabel(signal, primary, 0).split(' ')[0]}`}
        aria-valuetext={`${labelA}: cubre ${pct(probs.a.win * 100)}`}
        aria-describedby={helpId}
        style={{ ['--fill' as string]: `${((line - min) / (max - min)) * 100}%` }}
      />
      <div className="flex items-center justify-between gap-2 whitespace-nowrap text-caption read-tm">
        <span className="num">{sideLineLabel(signal, primary, min)}</span>
        {atMarket ? (
          <span>línea del mercado</span>
        ) : (
          <button type="button" className="read-link min-h-[44px] px-2" onClick={() => setLine(marketLine)}>
            Volver a <span className="num">{isTotals ? marketLine.toFixed(1) : signedLine(marketLine)}</span>
          </button>
        )}
        <span className="num">{sideLineLabel(signal, primary, max)}</span>
      </div>
      <div className="grid grid-cols-2 gap-2" aria-live="polite">
        {entries.map(({ side, label, p, lime }) => (
          <div key={side.key} className="read-tile px-3 py-2.5">
            <p className="num text-small font-bold read-ts">{label}</p>
            <p className={`num text-title font-bold ${lime ? 'read-lime' : 'read-tp'}`}>{pct(p.win * 100)}</p>
            <p className="text-caption read-tm">
              justo <span className="num text-small read-tp">{signedOdds(fairOddsFromProb(p))}</span>
            </p>
          </div>
        ))}
      </div>
      {showPush && (
        <p className="text-caption read-tm">
          Empate en la línea (push, se devuelve la apuesta): <span className="num read-tp">{pct(probs.a.push * 100)}</span>
        </p>
      )}
      {onToggleTrack && (
        <div className="grid grid-cols-1 gap-2 min-[420px]:grid-cols-2">
          {entries.map(({ side, sideLine, label, p, lime }) => {
            const isMain = side.key === signal.side_key && Math.abs(sideLine - side.market_line) < 1e-6;
            const id = isMain ? pickStorageId(signal) : altPickStorageId(signal, side.key, sideLine);
            const tracked = trackedIds?.has(id) ?? false;
            return (
              <button
                key={side.key}
                type="button"
                aria-pressed={tracked}
                onClick={() => {
                  if (!tracked) {
                    primeSuccessPulse('follow');
                    if (pulseTimerRef.current !== null) window.clearTimeout(pulseTimerRef.current);
                    setPulsingId(id);
                    pulseTimerRef.current = window.setTimeout(() => setPulsingId(null), 340);
                  }
                  onToggleTrack(isMain ? signal : altLineSignal(signal, side, sideLine, p, id));
                }}
                className={`read-btn mi-thumb-cta ${lime ? 'read-btn-primary' : ''} ${pulsingId === id ? 'mi-pulse' : ''}`}
              >
                <MorphIcon stateKey={tracked ? 'on' : 'off'} intensity={peekMotionIntensity('follow')}>
                  {tracked ? <Check className="h-4 w-4 shrink-0" aria-hidden="true" /> : <Plus className="h-4 w-4 shrink-0" aria-hidden="true" />}
                </MorphIcon>
                <span className="truncate">
                  {tracked ? 'Siguiendo' : 'Seguir'} <span className="num">{label}</span>
                </span>
              </button>
            );
          })}
        </div>
      )}
      <p id={helpId} className="text-caption leading-relaxed read-tm">
        Mueve la línea para ver la probabilidad y el precio justo de cada lado. El precio justo no incluye la comisión
        de la casa. Si sigues una línea distinta a la del mercado, se guarda con momio −110 por confirmar: edítalo en
        Mis picks con el momio real de tu casa.
      </p>
    </section>
  );
}
