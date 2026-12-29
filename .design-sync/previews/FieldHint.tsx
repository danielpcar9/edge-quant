import { type ReactNode } from 'react';
import { FieldHint } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

const Campo = ({ valor, error }: { valor: string; error?: string }) => (
  <Lienzo w={320}>
    <label className="text-small font-semibold" htmlFor={`momio-${valor}`}>Momio</label>
    <input
      id={`momio-${valor}`}
      defaultValue={valor}
      aria-describedby={`hint-${valor}`}
      aria-invalid={Boolean(error)}
      className={`mt-1 block w-full rounded-xl border border-[var(--surface-border)] bg-[var(--card-inset)] px-3 py-2 text-body ${error ? 'input-invalid' : ''}`}
      style={{ minHeight: 44 }}
    />
    <FieldHint id={`hint-${valor}`} hint="Formato americano: -110 o +150" error={error} />
  </Lienzo>
);

export const ConPista = () => <Campo valor="-110" />;
export const ConError = () => <Campo valor="1.9" error="Escribe el momio como -110 o +150" />;
