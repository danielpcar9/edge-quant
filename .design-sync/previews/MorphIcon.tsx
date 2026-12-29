import { useState, type ReactNode } from 'react';
import { Icons, MorphIcon } from 'oddslock-ui';

const Lienzo = ({ children, w = 560 }: { children: ReactNode; w?: number }) => (
  <div style={{ background: 'var(--bg-canvas)', color: 'var(--text-primary)', padding: 20, borderRadius: 16, maxWidth: w }}>
    <style>{'html,body{background:var(--bg-canvas)!important}.ds-cell{border-color:var(--line-2)!important}'}</style>
    {children}
  </div>
);

/** Toca el botón: el ícono cambia con crossfade y desenfoque. */
export const SeguirSiguiendo = () => {
  const [on, setOn] = useState(true);
  return (
    <Lienzo w={320}>
      <button
        type="button"
        aria-pressed={on}
        onClick={() => setOn(!on)}
        className="inline-flex min-h-[44px] items-center gap-2 rounded-full bg-[#C8F135] px-4 text-small font-extrabold text-[#080C18]"
      >
        <MorphIcon stateKey={on ? 'on' : 'off'}>
          {on ? <Icons.Check className="h-4 w-4" /> : <Icons.Plus className="h-4 w-4" />}
        </MorphIcon>
        {on ? 'Siguiendo GSW +8.5' : 'Seguir GSW +8.5'}
      </button>
    </Lienzo>
  );
};
