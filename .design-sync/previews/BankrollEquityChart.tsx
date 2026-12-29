import { type ReactNode } from 'react';
import { BankrollEquityChart, computeBankrollSummary, sampleBankroll, sampleTrackedPicks } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const CurvaDeBanca = () => (
  <Lienzo w={760}>
    <BankrollEquityChart picks={sampleTrackedPicks} bankroll={sampleBankroll} summary={computeBankrollSummary(sampleTrackedPicks, sampleBankroll)} />
  </Lienzo>
);
