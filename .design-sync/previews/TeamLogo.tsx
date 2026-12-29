import { type ReactNode } from 'react';
import { TeamLogo } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const PorLiga = () => (
  <Lienzo w={420}>
    <div className="flex items-center gap-5">
      <TeamLogo sport="NBA" team="Golden State Warriors" size={48} />
      <TeamLogo sport="NFL" team="Tampa Bay Buccaneers" size={48} />
      <TeamLogo sport="NHL" team="Chicago Blackhawks" size={48} />
    </div>
  </Lienzo>
);
export const Tamanos = () => (
  <Lienzo w={420}>
    <div className="flex items-center gap-5">
      {[24, 32, 48, 72].map((s) => <TeamLogo key={s} sport="NBA" team="Phoenix Suns" size={s} />)}
    </div>
  </Lienzo>
);
