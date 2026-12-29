import { type ReactNode } from 'react';
import { TopFiveCard, sampleBankroll, sampleNowMs, sampleSignals } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

const base = {
  nowMs: sampleNowMs,
  trackedIds: new Set<string>(),
  bankroll: sampleBankroll,
  currentBankrollMxn: 5000,
  oneUnitMxn: 50,
};

export const PickPrincipal = () => (
  <Lienzo w={940}><TopFiveCard {...base} signal={sampleSignals.pick} rank={1} totalSlides={4} isLead /></Lienzo>
);
export const ValorPosible = () => (
  <Lienzo w={940}><TopFiveCard {...base} signal={sampleSignals.maybe} rank={2} totalSlides={4} /></Lienzo>
);
export const TotalNfl = () => (
  <Lienzo w={940}><TopFiveCard {...base} signal={sampleSignals.total} rank={3} totalSlides={4} /></Lienzo>
);
export const Movil = () => (
  <Lienzo w={430}><TopFiveCard {...base} signal={sampleSignals.pick} rank={1} totalSlides={4} /></Lienzo>
);
