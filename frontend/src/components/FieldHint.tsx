import type { ReactNode } from 'react';

interface FieldHintProps {
  /** id que el input referencia con aria-describedby. */
  id: string;
  /** Formato esperado, visible ANTES de cualquier error (p. ej. «-110 o +150»). */
  hint: ReactNode;
  /** Mensaje de error (solo cuando el valor ya escrito no cumple el formato). */
  error?: string | null;
}

/**
 * Pista de formato por adelantado: siempre muestra el formato esperado debajo del
 * campo; si hay un error, aparece debajo de la pista sin reemplazarla.
 */
export function FieldHint({ id, hint, error }: FieldHintProps) {
  return (
    <div id={id} className="mt-1 space-y-0.5">
      <p className="field-hint text-caption">{hint}</p>
      {error && (
        <p role="alert" className="field-error text-caption font-semibold">
          {error}
        </p>
      )}
    </div>
  );
}

export const ODDS_FORMAT_HINT = 'Formato americano: -110 o +150';
export const ODDS_FORMAT_ERROR = 'Escribe el momio como -110 o +150';
