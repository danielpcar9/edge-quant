import { useRef, type HTMLAttributes, type ReactNode } from 'react';
import { useRubberBand } from '../hooks/useRubberBand';

interface RubberScrollProps extends HTMLAttributes<HTMLDivElement> {
  axis: 'x' | 'y';
  children: ReactNode;
}

/**
 * Contenedor con scroll propio que rebota con resistencia al llegar al borde
 * (principio 3). Útil cuando el contenedor se monta de forma condicional
 * (cajones, paneles), porque el ref vive dentro del componente.
 */
export function RubberScroll({ axis, children, ...rest }: RubberScrollProps) {
  const ref = useRef<HTMLDivElement>(null);
  useRubberBand(ref, { axis });
  return (
    <div ref={ref} {...rest}>
      {children}
    </div>
  );
}
