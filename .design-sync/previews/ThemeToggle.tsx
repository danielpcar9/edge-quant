import { type ReactNode } from 'react';
import { ThemeToggle } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const EnEncabezado = () => (
  <Lienzo w={320}>
    <div className="flex items-center justify-between">
      <span className="text-small" style={{ color: 'var(--text-secondary)' }}>Tema oscuro / claro</span>
      <ThemeToggle />
    </div>
  </Lienzo>
);
