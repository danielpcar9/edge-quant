import { type ReactNode } from 'react';
import { HeroMetrics, sampleBankroll, sampleClv, sampleNowMs, sampleSignals } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

/** Encabezado de Partidos: título, resumen y carrusel Top 5. */
export const PartidosDeHoy = () => (
  <Lienzo w={1040}>
    <HeroMetrics
      clv={sampleClv}
      topFiveSignals={[sampleSignals.pick, sampleSignals.total, sampleSignals.nhl]}
      totalGamesCount={37}
      actionableCount={3}
      sportFilter="ALL"
      nowMs={sampleNowMs}
      lastUpdatedAt={new Date(sampleNowMs).toISOString()}
      apiBaseUrl=""
      staticMode
      trackedIds={new Set()}
      bankroll={sampleBankroll}
      currentBankrollMxn={5000}
      oneUnitMxn={50}
      onToggleTrack={() => {}}
    />
  </Lienzo>
);
