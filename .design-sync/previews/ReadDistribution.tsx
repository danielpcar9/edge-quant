import { useState, type ReactNode } from 'react';
import { ReadDistribution, sampleSignals } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const SpreadYTotal = () => {
  const [kind, setKind] = useState<'spread' | 'total'>('spread');
  const signal = kind === 'spread' ? sampleSignals.pick : sampleSignals.siblingTotal;
  return (
    <Lienzo>
      <ReadDistribution signal={signal} kind={kind} availableKinds={['spread', 'total']} onKindChange={setKind} awayAbbr="GSW" homeAbbr="PHX" limeKey={signal.side_key} />
    </Lienzo>
  );
};
export const TotalNhl = () => (
  <Lienzo><ReadDistribution signal={sampleSignals.nhl} kind="total" availableKinds={['total']} onKindChange={() => {}} awayAbbr="VGK" homeAbbr="CHI" limeKey={sampleSignals.nhl.side_key} /></Lienzo>
);
