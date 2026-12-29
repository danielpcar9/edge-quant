import { type ReactNode } from 'react';
import { MatchupPanel, sampleSignals } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const Nba = () => <Lienzo><MatchupPanel signal={sampleSignals.pick} awayAbbr="GSW" homeAbbr="PHX" /></Lienzo>;
export const Nfl = () => <Lienzo><MatchupPanel signal={sampleSignals.total} awayAbbr="LAR" homeAbbr="TB" /></Lienzo>;
