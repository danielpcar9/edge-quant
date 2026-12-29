import { type ReactNode } from 'react';
import { NeonNavIcon } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

const items = [
  { id: 'senales', label: 'Partidos' },
  { id: 'mispicks', label: 'Mis picks' },
  { id: 'quiniela', label: 'Quiniela' },
  { id: 'auditoria', label: 'Auditoría' },
] as const;

/** Barra inferior móvil: la pastilla real de la app, con Partidos activo. */
export const PastillaInferior = () => (
  <Lienzo w={420}>
    <nav aria-label="Navegación principal" className="neon-dock" style={{ position: 'static', transform: 'none', display: 'flex', justifyContent: 'center' }}>
      <div className="neon-dock-pill">
        {items.map((it, i) => (
          <button key={it.id} type="button" data-nav={it.id} aria-current={i === 0 ? 'page' : undefined} className="neon-dock-item">
            <NeonNavIcon id={it.id} />
            <span className="neon-dock-label">{it.label}</span>
            <span aria-hidden="true" className="neon-dock-underline" />
          </button>
        ))}
      </div>
    </nav>
  </Lienzo>
);
