import { type ReactNode } from 'react';
import { TopFiveCarousel, sampleBankroll, sampleNowMs, sampleSignals } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

const base = {
  nowMs: sampleNowMs,
  apiBaseUrl: '',
  staticMode: true,
  trackedIds: new Set<string>(),
  bankroll: sampleBankroll,
  currentBankrollMxn: 5000,
  oneUnitMxn: 50,
  onToggleTrack: () => {},
};
const { pick, maybe, total, nhl } = sampleSignals;

export const ConSenales = () => (
  <Lienzo w={1000}><TopFiveCarousel {...base} signals={[pick, total, nhl, maybe]} totalGamesCount={37} actionableCount={4} /></Lienzo>
);
export const SinSenales = () => (
  <Lienzo w={1000}><TopFiveCarousel {...base} signals={[]} totalGamesCount={37} actionableCount={0} /></Lienzo>
);
