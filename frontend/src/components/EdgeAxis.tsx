type EdgeAxisTone = 'neutral' | 'signed';

interface EdgeAxisProps {
  value: number;
  /** Valor que llena un lado completo de la barra. */
  scale: number;
  /** Posición del cero en %: 0 si nunca hay negativos, 50 si la barra va a los dos lados. */
  zero?: number;
  /** Meta marcada sobre la barra, en las mismas unidades. */
  target?: number;
  tone?: EdgeAxisTone;
}

/** Barra desde el cero. Es apoyo visual: la cifra siempre va escrita al lado. */
export function EdgeAxis({ value, scale, zero = 50, target, tone = 'signed' }: EdgeAxisProps) {
  const room = value >= 0 ? 100 - zero : zero;
  const at = (v: number, side: number) => Math.min(1, Math.abs(v) / scale) * side;
  const width = at(value, room);
  return (
    <span className="edge-axis" aria-hidden="true" style={{ ['--zero' as string]: `${zero}%` }}>
      {width > 0.2 && (
        <i
          data-dir={value >= 0 ? 'up' : 'down'}
          data-tone={tone}
          style={value >= 0 ? { left: `${zero}%`, width: `${width}%` } : { right: `${100 - zero}%`, width: `${width}%` }}
        />
      )}
      {target !== undefined && <u style={{ left: `${zero + at(target, 100 - zero)}%` }} />}
    </span>
  );
}
