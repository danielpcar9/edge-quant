import { type ReactNode } from 'react';
import { ProjectedBoxScore, sampleSignals } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const Completo = () => <Lienzo><ProjectedBoxScore signal={sampleSignals.pick} awayAbbr="GSW" homeAbbr="PHX" marketTotal={sampleSignals.siblingTotal.current_line} /></Lienzo>;
export const Compacto = () => <Lienzo><ProjectedBoxScore signal={sampleSignals.nhl} awayAbbr="VGK" homeAbbr="CHI" marketTotal={6.5} compact /></Lienzo>;
