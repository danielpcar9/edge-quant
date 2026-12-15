/**
 * shadcn/ui Popover (MIT, https://ui.shadcn.com/docs/components/popover) sobre
 * `@radix-ui/react-popover`.
 *
 * Adaptado a ODDSLOCK: superficie `.ui-floating` (tokens `--bg-surface`,
 * `--surface-border-strong` y sombra del sistema en Dark y Light), texto en la escala
 * `text-*` del proyecto, sin `dark:` y sin animación con `prefers-reduced-motion`.
 */
import type { ComponentProps } from 'react';
import * as PopoverPrimitive from '@radix-ui/react-popover';
import { cn } from './utils';

export function Popover(props: ComponentProps<typeof PopoverPrimitive.Root>) {
  return <PopoverPrimitive.Root data-slot="popover" {...props} />;
}

export function PopoverTrigger(props: ComponentProps<typeof PopoverPrimitive.Trigger>) {
  return <PopoverPrimitive.Trigger data-slot="popover-trigger" {...props} />;
}

export function PopoverContent({
  className,
  align = 'center',
  sideOffset = 6,
  collisionPadding = 12,
  ...props
}: ComponentProps<typeof PopoverPrimitive.Content>) {
  return (
    <PopoverPrimitive.Portal>
      <PopoverPrimitive.Content
        data-slot="popover-content"
        align={align}
        sideOffset={sideOffset}
        collisionPadding={collisionPadding}
        className={cn('ui-floating z-[60] rounded-2xl p-3 outline-hidden', className)}
        {...props}
      />
    </PopoverPrimitive.Portal>
  );
}
