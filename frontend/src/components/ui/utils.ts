/** `cn` mínimo de shadcn/ui (sin clsx ni tailwind-merge): une clases condicionales. */
export function cn(...classes: Array<string | false | null | undefined>) {
  return classes.filter(Boolean).join(' ');
}
