import { type ReactNode } from 'react';
import { MoneySplitBar } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const DineroProfesionalAFavor = () => (
  <Lienzo><MoneySplitBar sport="NBA" sideTeam="Memphis Grizzlies" opponentTeam="San Antonio Spurs" betsPct={34} moneyPct={57} opponentBetsPct={66} opponentMoneyPct={43} sharpOnThisSide sharpOnOpponent={false} /></Lienzo>
);
export const EnContra = () => (
  <Lienzo><MoneySplitBar sport="NFL" isTotals sideTeam="OVER" opponentTeam="UNDER" betsPct={71} moneyPct={48} opponentBetsPct={29} opponentMoneyPct={52} sharpOnThisSide={false} sharpOnOpponent /></Lienzo>
);
export const SinDatos = () => (
  <Lienzo><MoneySplitBar sport="NHL" sideTeam="Chicago Blackhawks" opponentTeam="Vegas Golden Knights" betsPct={null} moneyPct={null} opponentBetsPct={null} opponentMoneyPct={null} sharpOnThisSide={false} sharpOnOpponent={false} /></Lienzo>
);
