import { type ReactNode } from 'react';
import { TopFiveValueChart } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const Positivo = () => <Lienzo w={300}><TopFiveValueChart evPct={5.3} bookmaker="consensus" accentTone="lime" /></Lienzo>;
export const Negativo = () => <Lienzo w={300}><TopFiveValueChart evPct={-3.8} bookmaker="consensus" isSkip /></Lienzo>;
