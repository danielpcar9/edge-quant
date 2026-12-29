import { type ReactNode } from 'react';
import { PillarDots } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const Puntajes = () => (
  <Lienzo w={420}>
    <div className="flex flex-wrap items-center gap-3">
      <PillarDots score={3} pillars={{ fair_line: true, sharp_money: true, rlm: true }} />
      <PillarDots score={2} pillars={{ fair_line: true, sharp_money: false, rlm: true }} />
      <PillarDots score={1} pillars={{ fair_line: true, sharp_money: false, rlm: false }} />
    </div>
  </Lienzo>
);
export const Compacto = () => (
  <Lienzo w={420}><PillarDots compact score={2} pillars={{ fair_line: true, sharp_money: false, rlm: true }} /></Lienzo>
);
