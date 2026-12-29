import { type ReactNode } from 'react';
import { TopFiveLineChart } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const Spread = () => (
  <Lienzo><TopFiveLineChart openingLine={7.5} currentLine={8.5} modelLine={4.9} edgePts={3.6} bookmaker="consensus" market="spreads" sideLabel="Golden State Warriors +8.5" openingOdds={-108} currentOdds={-105} accentTone="lime" /></Lienzo>
);
export const Total = () => (
  <Lienzo><TopFiveLineChart openingLine={42.5} currentLine={40.5} modelLine={43.1} edgePts={2.6} bookmaker="consensus" market="totals" sideLabel="OVER 40.5" /></Lienzo>
);
