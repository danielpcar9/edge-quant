import { useEffect, useRef, type ReactNode } from 'react';
import { CleanTooltip, Icons } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

/** El globo se abre con hover, foco o toque; aquí se simula el hover para mostrarlo abierto. */
export const AyudaDeTermino = () => {
  const ref = useRef<HTMLParagraphElement>(null);
  useEffect(() => {
    const t = setTimeout(() => {
      ref.current
        ?.querySelector('button')
        ?.dispatchEvent(new PointerEvent('pointerover', { bubbles: true, pointerType: 'mouse' }));
    }, 150);
    return () => clearTimeout(t);
  }, []);
  return (
    <Lienzo w={420}>
      <p ref={ref} className="flex items-center gap-1.5 text-body" style={{ paddingTop: 88 }}>
        Valor esperado
        <CleanTooltip
          ariaLabel="Qué es el valor esperado"
          content="Lo que ganarías en promedio por cada $100 si la probabilidad del modelo es correcta."
          triggerClassName="icon-button inline-flex h-6 w-6 items-center justify-center rounded-full text-[var(--text-muted)]"
        >
          <Icons.CircleHelp className="h-4 w-4" aria-hidden="true" />
        </CleanTooltip>
      </p>
    </Lienzo>
  );
};
