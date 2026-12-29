import { type ReactNode } from 'react';
import { AnimatedNumber, formatMxn } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const Banca = () => (
  <Lienzo w={320}>
    <p className="text-caption" style={{ color: 'var(--text-muted)' }}>Banca actual</p>
    <p className="mono-nums text-display font-bold"><AnimatedNumber value={5240} format={formatMxn} fromZeroOnMount={false} /></p>
  </Lienzo>
);
