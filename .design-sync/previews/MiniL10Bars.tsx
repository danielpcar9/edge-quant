import { type ReactNode } from 'react';
import { MiniL10Bars, sampleSignals } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const Spread = () => <Lienzo><MiniL10Bars signal={sampleSignals.pick} /></Lienzo>;
export const TotalCompacto = () => <Lienzo><MiniL10Bars signal={sampleSignals.total} compact /></Lienzo>;
