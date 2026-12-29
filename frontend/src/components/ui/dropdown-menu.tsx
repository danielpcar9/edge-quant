/**
 * shadcn/ui Dropdown Menu (MIT, https://ui.shadcn.com/docs/components/dropdown-menu) sobre
 * `@radix-ui/react-dropdown-menu`.
 *
 * Se trae solo lo que usa ODDSLOCK: Root, Trigger, Content, Label y el grupo de opciones
 * únicas (RadioGroup / RadioItem). Adaptado a nuestros tokens: superficie `.ui-floating`,
 * opciones `.ui-menu-item` (≥ 44 px, letra condensada `text-title`; la elegida lleva peso y un
 * punto `--accent-ink` en Dark y Light), sin `dark:` y sin animación con `prefers-reduced-motion`.
 */
import type { ComponentProps } from 'react';
import * as DropdownMenuPrimitive from '@radix-ui/react-dropdown-menu';
import { cn } from './utils';

export function DropdownMenu(props: ComponentProps<typeof DropdownMenuPrimitive.Root>) {
  return <DropdownMenuPrimitive.Root data-slot="dropdown-menu" {...props} />;
}

export function DropdownMenuTrigger(props: ComponentProps<typeof DropdownMenuPrimitive.Trigger>) {
  return <DropdownMenuPrimitive.Trigger data-slot="dropdown-menu-trigger" {...props} />;
}

export function DropdownMenuContent({
  className,
  sideOffset = 6,
  collisionPadding = 12,
  ...props
}: ComponentProps<typeof DropdownMenuPrimitive.Content>) {
  return (
    <DropdownMenuPrimitive.Portal>
      <DropdownMenuPrimitive.Content
        data-slot="dropdown-menu-content"
        sideOffset={sideOffset}
        collisionPadding={collisionPadding}
        className={cn('ui-floating z-[60] rounded-2xl px-2.5 py-2 outline-hidden', className)}
        {...props}
      />
    </DropdownMenuPrimitive.Portal>
  );
}

export function DropdownMenuLabel({
  className,
  ...props
}: ComponentProps<typeof DropdownMenuPrimitive.Label>) {
  return (
    <DropdownMenuPrimitive.Label
      data-slot="dropdown-menu-label"
      className={cn('ui-menu-label px-2.5 pt-1.5 pb-1 text-caption font-semibold tracking-wider uppercase', className)}
      {...props}
    />
  );
}

export function DropdownMenuRadioGroup(props: ComponentProps<typeof DropdownMenuPrimitive.RadioGroup>) {
  return <DropdownMenuPrimitive.RadioGroup data-slot="dropdown-menu-radio-group" {...props} />;
}

export function DropdownMenuRadioItem({
  className,
  children,
  ...props
}: ComponentProps<typeof DropdownMenuPrimitive.RadioItem>) {
  return (
    <DropdownMenuPrimitive.RadioItem
      data-slot="dropdown-menu-radio-item"
      className={cn(
        'ui-menu-item flex min-h-[44px] w-full cursor-default items-center gap-2 rounded-md px-2.5 text-left select-none',
        className,
      )}
      {...props}
    >
      <span className="inline-flex h-1.5 w-1.5 shrink-0" aria-hidden="true">
        <DropdownMenuPrimitive.ItemIndicator className="ui-menu-dot h-1.5 w-1.5 rounded-full" />
      </span>
      {children}
    </DropdownMenuPrimitive.RadioItem>
  );
}
