/**
 * Iconos neón de línea para la pastilla de navegación inferior (móvil).
 * Cada icono usa `--neon` (trazo principal) y `--neon-2` (acento) definidos
 * por `.neon-dock-item[data-nav]` en index.css, así que el color y el glow
 * se controlan desde CSS según el estado activo/inactivo y el tema.
 */
export type NeonNavId = 'senales' | 'mispicks' | 'quiniela' | 'auditoria';

const common = {
  width: 24,
  height: 24,
  viewBox: '0 0 24 24',
  fill: 'none',
  strokeWidth: 1.75,
  strokeLinecap: 'round' as const,
  strokeLinejoin: 'round' as const,
  'aria-hidden': true,
  focusable: false,
  className: 'neon-dock-icon',
};

export function NeonNavIcon({ id }: { id: NeonNavId }) {
  if (id === 'senales') {
    // Rayo lima con balón
    return (
      <svg {...common}>
        <path d="M10.5 2.5 4 13h5l-1.5 8.5L14.5 10h-5l2-7.5Z" stroke="var(--neon)" />
        <circle cx="17.5" cy="8.75" r="4.25" stroke="var(--neon-2)" strokeWidth={1.5} />
        <path
          d="M17.5 6.85 19.31 8.16 18.62 10.29H16.38L15.69 8.16Z"
          fill="var(--neon-2)"
          fillOpacity={0.85}
          stroke="var(--neon-2)"
          strokeWidth={0.9}
        />
        <path
          d="M17.5 6.85V4.6M19.31 8.16l2.05-.67M18.62 10.29l1.27 1.75M16.38 10.29l-1.27 1.75M15.69 8.16l-2.05-.67"
          stroke="var(--neon-2)"
          strokeWidth={1}
        />
        <path d="M12 21.25h8.5" stroke="var(--neon)" />
      </svg>
    );
  }
  if (id === 'mispicks') {
    // Boleto cian con palomita
    return (
      <svg {...common}>
        <path
          d="M6 3h3.5a2.5 2.5 0 0 0 5 0H18v17.5l-2-1.5-2 1.5-2-1.5-2 1.5-2-1.5-2 1.5V3Z"
          stroke="var(--neon)"
        />
        <path d="m9 11.75 2.2 2.2 4-4.2" stroke="var(--neon-2)" />
      </svg>
    );
  }
  if (id === 'quiniela') {
    // Trofeo dorado
    return (
      <svg {...common}>
        <path d="M7.5 3.5h9V9a4.5 4.5 0 0 1-9 0V3.5Z" stroke="var(--neon)" />
        <path d="M7.5 5.5h-3V7a3.25 3.25 0 0 0 3.6 3.25M16.5 5.5h3V7a3.25 3.25 0 0 1-3.6 3.25" stroke="var(--neon)" />
        <path d="M10 6v2.75a2 2 0 0 0 .9 1.7" stroke="var(--neon-2)" strokeWidth={1.25} />
        <path d="M12 13.5V17M8.25 20.5h7.5l-.9-3.5h-5.7l-.9 3.5Z" stroke="var(--neon)" />
      </svg>
    );
  }
  // Auditoría: gráfica morada con lupa cian
  return (
    <svg {...common}>
      <path d="M3.5 3v17.5H21" stroke="var(--neon)" />
      <path d="M6.75 20.5V13.5h2.5v7M11 20.5V9.5h2.5v1.75M15.5 8.75V4.5H18v4" stroke="var(--neon)" />
      <circle cx="15.75" cy="14.25" r="3.25" stroke="var(--neon-2)" />
      <path d="m18.1 16.6 2.65 2.65" stroke="var(--neon-2)" strokeWidth={2} />
    </svg>
  );
}
