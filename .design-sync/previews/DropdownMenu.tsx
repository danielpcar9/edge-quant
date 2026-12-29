import { useState } from 'react';
import { DropdownMenu, DropdownMenuContent, DropdownMenuLabel, DropdownMenuRadioGroup, DropdownMenuRadioItem, DropdownMenuTrigger, Icons } from 'oddslock-ui';

export const MenuDeFechas = () => {
  const [dia, setDia] = useState('hoy');
  return (
    <div style={{ background: 'var(--bg-canvas)', padding: 24, minHeight: 300 }}>
      <DropdownMenu defaultOpen modal={false}>
        <DropdownMenuTrigger className="inline-flex min-h-[44px] items-center gap-2 rounded-full border border-[var(--surface-border)] px-4 text-small font-semibold" style={{ color: 'var(--text-primary)' }}>
          <Icons.Calendar className="h-4 w-4" aria-hidden="true" /> Hoy
        </DropdownMenuTrigger>
        <DropdownMenuContent align="start">
          <DropdownMenuLabel>Fecha</DropdownMenuLabel>
          <DropdownMenuRadioGroup value={dia} onValueChange={setDia}>
            <DropdownMenuRadioItem value="todos">Todos los días</DropdownMenuRadioItem>
            <DropdownMenuRadioItem value="hoy">Hoy</DropdownMenuRadioItem>
            <DropdownMenuRadioItem value="manana">Mañana</DropdownMenuRadioItem>
          </DropdownMenuRadioGroup>
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  );
};
