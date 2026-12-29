import { type ReactNode } from 'react';
import { ProbabilityBridge } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const ConVentaja = () => (
  <Lienzo><ProbabilityBridge modelProbPct={53.9} impliedProbPct={51.2} sideOdds={-105} sideLabel="Golden State Warriors +8.5" bookLabel="Consenso" consensusNoVigProbPct={49.0} /></Lienzo>
);
export const SinVentaja = () => (
  <Lienzo><ProbabilityBridge modelProbPct={50.4} impliedProbPct={52.4} sideOdds={-110} sideLabel="New England Patriots +3.0" bookLabel="Consenso" isSkip /></Lienzo>
);
