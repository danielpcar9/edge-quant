import { type ReactNode } from 'react';
import { DashedTeaserCard } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

const nada = () => {};
export const SinPicks = () => (
  <Lienzo w={760}>
    <DashedTeaserCard eyebrow="Mis picks" title="Aún no sigues ninguna jugada" description="Toca «Seguir» en una señal y aquí verás su resultado y tu banca." previewVariant="picks"
      primaryAction={{ label: 'Ver señales', onClick: nada }} secondaryAction={{ label: 'Cómo funciona', onClick: nada, variant: 'secondary' }} />
  </Lienzo>
);
export const Compacta = () => (
  <Lienzo w={760}><DashedTeaserCard compact title="Sin partidos con estos filtros" description="Prueba otra liga o vuelve a ver todos los días." previewVariant="table" primaryAction={{ label: 'Quitar filtros', onClick: nada }} /></Lienzo>
);
