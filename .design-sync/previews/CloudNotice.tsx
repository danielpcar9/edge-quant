import { type ReactNode } from 'react';
import { CloudNotice } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

export const MisPicks = () => <Lienzo w={640}><CloudNotice detail="Tus picks y tu banca solo viven en este dispositivo." onSignup={() => {}} /></Lienzo>;
