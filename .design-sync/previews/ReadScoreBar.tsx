import { type ReactNode } from 'react';
import { ReadScoreBar, sampleSignals } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const Nba = () => <Lienzo><ReadScoreBar signal={sampleSignals.pick} awayAbbr="GSW" homeAbbr="PHX" limeKey="away" /></Lienzo>;
export const Nhl = () => <Lienzo><ReadScoreBar signal={sampleSignals.nhl} awayAbbr="VGK" homeAbbr="CHI" limeKey="home" /></Lienzo>;
