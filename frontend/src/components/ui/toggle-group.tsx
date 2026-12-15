/**
 * shadcn/ui Toggle Group (MIT, https://ui.shadcn.com/docs/components/toggle-group) sobre
 * `@radix-ui/react-toggle-group`.
 *
 * Adaptado a ODDSLOCK:
 * - Sin `cva`/`tailwind-merge`: las variantes son clases del bloque *Filtros* de `index.css`
 *   (`.filter-tray` + `.filter-option` para la principal, `.filter-seg` + `.filter-seg-option`
 *   para las secundarias), con tokens `var(--*)` en Dark y Light (`:root[data-theme="light"]`).
 * - Solo `type="single"` controlado: son filtros sobre la misma vista, no pestañas.
 * - Semántica de interruptor: Radix pone `role="radio"` + `aria-checked` en modo single; aquí
 *   cada opción es un botón con `aria-pressed` y el grupo un `role="group"` con nombre, como
 *   pide la regla de filtros. Se conservan el foco itinerante y las flechas de Radix.
 */
import { createContext, useContext, type ComponentProps } from 'react';
import * as ToggleGroupPrimitive from '@radix-ui/react-toggle-group';
import { cn } from './utils';

type ToggleGroupVariant = 'tray' | 'plain';

const ToggleGroupContext = createContext<{ value: string; variant: ToggleGroupVariant }>({
  value: '',
  variant: 'tray',
});

type ToggleGroupProps = Omit<
  ComponentProps<typeof ToggleGroupPrimitive.Root>,
  'type' | 'value' | 'defaultValue' | 'onValueChange'
> & {
  value: string;
  onValueChange: (value: string) => void;
  variant?: ToggleGroupVariant;
};

export function ToggleGroup({
  value,
  onValueChange,
  variant = 'tray',
  className,
  children,
  ...props
}: ToggleGroupProps) {
  return (
    <ToggleGroupPrimitive.Root
      data-slot="toggle-group"
      data-variant={variant}
      role="group"
      type="single"
      value={value}
      // Un filtro siempre tiene valor: volver a tocar la opción activa no la deselecciona.
      onValueChange={(next) => {
        if (next) onValueChange(next);
      }}
      className={cn(variant === 'tray' ? 'filter-tray' : 'filter-seg', className)}
      {...props}
    >
      <ToggleGroupContext.Provider value={{ value, variant }}>{children}</ToggleGroupContext.Provider>
    </ToggleGroupPrimitive.Root>
  );
}

export function ToggleGroupItem({
  value,
  className,
  children,
  ...props
}: ComponentProps<typeof ToggleGroupPrimitive.Item>) {
  const ctx = useContext(ToggleGroupContext);
  const pressed = ctx.value === value;
  return (
    <ToggleGroupPrimitive.Item
      data-slot="toggle-group-item"
      value={value}
      role="button"
      aria-checked={undefined}
      aria-pressed={pressed}
      className={cn(ctx.variant === 'tray' ? 'filter-option' : 'filter-seg-option', className)}
      {...props}
    >
      {children}
    </ToggleGroupPrimitive.Item>
  );
}
