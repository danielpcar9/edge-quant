import { type ReactNode } from 'react';
import { DetailHeader, sampleNowMs, sampleSignals } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const ConLineaYTotal = () => (
  <Lienzo><DetailHeader signal={sampleSignals.pick} nowMs={sampleNowMs} awayAbbr="GSW" homeAbbr="PHX" lineChip="GSW +8.5" totalChip={sampleSignals.siblingTotal.current_line} /></Lienzo>
);
export const Nfl = () => <Lienzo><DetailHeader signal={sampleSignals.total} nowMs={sampleNowMs} awayAbbr="LAR" homeAbbr="TB" totalChip={40.5} /></Lienzo>;
