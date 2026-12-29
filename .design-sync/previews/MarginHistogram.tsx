import { type ReactNode } from 'react';
import { MarginHistogram, modelDistribution, sampleSignals } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

const dist = modelDistribution(sampleSignals.pick)!;

/** Lima = resultados en los que cubre el lado elegido. ▼ mercado, ┆ nuestra línea. */
export const MargenFinal = () => (
  <Lienzo>
    <MarginHistogram
      dist={dist} marketCut={8.5} oursCut={4.9} limeAbove={false}
      leftLabel="GSW gana por" rightLabel="PHX gana por"
      tickLabel={(x) => (x === 0 ? 'Empate' : `${Math.abs(x)}`)} tickStep={10}
      ariaLabel="Distribución del margen final: mercado PHX -8.5, nuestra línea PHX -4.9"
    />
  </Lienzo>
);
