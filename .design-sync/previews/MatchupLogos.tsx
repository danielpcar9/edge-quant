import { type ReactNode } from 'react';
import { MatchupLogos } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const Partido = () => (
  <Lienzo w={420}>
    <div className="flex items-center gap-3">
      <MatchupLogos sport="NBA" awayTeam="Golden State Warriors" homeTeam="Phoenix Suns" size={36} />
      <span className="text-body font-bold">Warriors en Suns</span>
    </div>
  </Lienzo>
);
