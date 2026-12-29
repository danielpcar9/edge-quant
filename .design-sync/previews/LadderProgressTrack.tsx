import { type ReactNode } from 'react';
import { LadderProgressTrack, projectLadderRoadmap } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

const plan = projectLadderRoadmap(500, 0, 2000, 'vault', 25, -110, 55);

/** Vista previa del reto antes de iniciarlo: $500 → $2,000, guardando 25% de cada ganancia. */
export const PlanDelReto = () => (
  <Lienzo w={900}>
    <LadderProgressTrack active={null} metrics={null} projectedSteps={plan.steps} mode="vault" vaultPct={25} targetMxn={2000} overallSurvivalPct={plan.overallSurvivalPct} />
  </Lienzo>
);
