import { type ReactNode } from 'react';
import { TopFiveProbChart } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const ConVentaja = () => <Lienzo w={300}><TopFiveProbChart modelProbPct={53.9} equilibriumProbPct={51.2} gapPp={2.7} accentTone="lime" /></Lienzo>;
export const SinVentaja = () => <Lienzo w={300}><TopFiveProbChart modelProbPct={50.4} equilibriumProbPct={52.4} gapPp={-2.0} isSkip /></Lienzo>;
