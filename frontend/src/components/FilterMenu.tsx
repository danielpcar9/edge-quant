import { useState } from 'react';
import { ChevronDown } from 'lucide-react';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from './ui/dropdown-menu';

interface FilterMenuProps<T extends string> {
  /** Nombre del filtro, visible en el botón: «Señal: cualquiera». */
  label: string;
  value: T;
  options: readonly { id: T; label: string; count?: number }[];
  onChange: (value: T) => void;
  className?: string;
}

/** Filtro secundario con opciones únicas: el botón siempre dice qué filtra y qué está elegido. */
export function FilterMenu<T extends string>({ label, value, options, onChange, className = '' }: FilterMenuProps<T>) {
  const [open, setOpen] = useState(false);
  const active = options.find((o) => o.id === value) ?? options[0];
  return (
    <DropdownMenu open={open} onOpenChange={setOpen}>
      <DropdownMenuTrigger className={`flat-btn min-w-0 ${className}`}>
        <span className="truncate">
          {label}: {active.label.toLowerCase()}
        </span>
        <ChevronDown className={`h-3.5 w-3.5 shrink-0 ${open ? 'rotate-180' : ''}`} aria-hidden="true" />
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-[250px] max-w-[calc(100vw-24px)]">
        <DropdownMenuRadioGroup value={value} onValueChange={(next) => onChange(next as T)}>
          {options.map((o) => (
            <DropdownMenuRadioItem key={o.id} value={o.id}>
              <span className="flex-1">{o.label}</span>
              {o.count !== undefined && <span className="filter-option-count">{o.count}</span>}
            </DropdownMenuRadioItem>
          ))}
        </DropdownMenuRadioGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
