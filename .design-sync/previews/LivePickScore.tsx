import { type ReactNode } from 'react';
import { LivePickScore, sampleSignals, signalToTrackedPick } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

const pick = signalToTrackedPick(sampleSignals.pick);
const marcador = {
  eventId: '1', period: 3, homeName: 'Phoenix Suns', awayName: 'Golden State Warriors',
  homeAbbr: 'PHX', awayAbbr: 'GSW', home1h: 58, away1h: 55,
};

export const EnVivoCubriendo = () => <Lienzo><LivePickScore pick={pick} live={{ ...marcador, state: 'in', detail: '4:32 - 3rd', homeScore: 84, awayScore: 79 }} /></Lienzo>;
export const EnVivoPerdiendo = () => <Lienzo><LivePickScore pick={pick} live={{ ...marcador, state: 'in', detail: '4:32 - 3rd', homeScore: 92, awayScore: 76 }} /></Lienzo>;
export const Final = () => <Lienzo><LivePickScore pick={pick} live={{ ...marcador, state: 'post', period: 4, detail: 'Final', homeScore: 112, awayScore: 108 }} /></Lienzo>;
