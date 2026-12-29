import { AmbientGrid, BrandLockup } from 'oddslock-ui';

/** Fondo fijo de toda la app: va una sola vez, detrás del contenido. `paused` lo deja quieto. */
export const FondoDeLaApp = () => (
  <div className="relative" style={{ minHeight: 360, isolation: 'isolate' }}>
    <AmbientGrid paused />
    <div className="flex flex-col gap-3 p-6">
      <BrandLockup />
      <h1 className="font-display-condensed text-display font-extrabold uppercase" style={{ color: 'var(--text-primary)' }}>
        Señales NFL, NBA y NHL
      </h1>
      <p className="text-body" style={{ color: 'var(--text-secondary)' }}>Línea del modelo contra la línea del mercado.</p>
    </div>
  </div>
);
