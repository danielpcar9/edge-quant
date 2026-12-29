import { type ReactNode } from 'react';
import { AltLinePricer, sampleSignals } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const SpreadNba = () => <Lienzo><AltLinePricer signal={sampleSignals.pick} primaryKey="away" trackedIds={new Set()} onToggleTrack={() => {}} /></Lienzo>;
export const TotalNfl = () => <Lienzo><AltLinePricer signal={sampleSignals.total} primaryKey="over" /></Lienzo>;
