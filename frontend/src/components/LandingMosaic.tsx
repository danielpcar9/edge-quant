import type { ActiveSignal, ClvValidationResponse } from '../types';
import { buildL10Series, formatCondensedPickHeadline, formatSpread, getShortTeamMascot } from '../utils/signalSummary';
import { formatGameSchedule } from '../utils/timeFormat';

interface LandingMosaicProps {
  /** Jugadas de la portada, en orden: la losa lima usa la primera con historial suficiente. */
  signals: ActiveSignal[];
  /** Todas las jugadas cargadas: de aquí sale el conteo de dinero profesional. */
  pool: ActiveSignal[];
  clv: ClvValidationResponse | null;
  nowMs: number;
}

const pct = (v: number) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(1)}%`;

/**
 * Mosaico de la portada: el arte del sistema de diseño, con datos reales en cada bloque.
 * Lima = últimos 10 de la primera jugada; claro = acierto; violeta = dinero profesional;
 * teal = rendimiento (rosa si es negativo). Sin dato se muestra «—», nunca una cifra de relleno.
 */
export function LandingMosaic({ signals, pool, clv, nowMs }: LandingMosaicProps) {
  const lead = signals
    .map((signal) => ({ signal, series: buildL10Series(signal) }))
    .find(({ series }) => (series?.bars.length ?? 0) >= 5);
  const overall = clv?.overall && clv.overall.count > 0 ? clv.overall : null;
  const target = clv?.targets?.min_sample_size ?? 150;
  const sharpGames = new Set(
    pool.filter((s) => s.confluence_pillars?.sharp_money).map((s) => s.game_id)
  ).size;

  let slab = null;
  if (lead?.series) {
    const { signal, series } = lead;
    const base = series.threshold ?? 0;
    const diffs = series.bars.map((b) => b.value - base);
    const up = Math.max(1, ...diffs);
    const down = Math.max(1, ...diffs.map((d) => -d));
    const headline = formatCondensedPickHeadline(signal);
    const isTotals = signal.market.startsWith('totals');
    const verb = isTotals
      ? `${signal.side_key === 'over' ? 'Pasó' : 'Quedó bajo'} ${signal.side_market_line.toFixed(1)} en`
      : signal.market === 'moneyline'
        ? 'Ganó'
        : `Cubrió ${formatSpread(signal.side_market_line).replace('-', '−')} en`;
    slab = (
      <>
        <div
          role="img"
          aria-label={series.summaryText}
          className="landing-mosaic-plot"
          style={{ gridTemplateRows: `${up}fr ${down}fr` }}
        >
          {diffs.map((d, i) => (
            <i
              key={`${series.bars[i].date}-${i}`}
              data-outcome={series.bars[i].outcome}
              style={{
                gridColumn: i + 1,
                gridRow: d >= 0 ? 1 : 2,
                height: `${Math.max(6, (Math.abs(d) / (d >= 0 ? up : down)) * 100)}%`,
                alignSelf: d >= 0 ? 'end' : 'start',
              }}
            />
          ))}
          <b aria-hidden="true" />
        </div>
        <div className="min-w-0">
          <p className="font-display-condensed text-display leading-none font-extrabold uppercase">
            {headline.accent} {headline.suffix}
          </p>
          <p className="mt-1.5 text-small font-semibold">
            {verb} {series.hits} de {series.total}
          </p>
          <p className="mt-0.5 truncate text-caption">
            {getShortTeamMascot(signal.away_team)} @ {getShortTeamMascot(signal.home_team)} ·{' '}
            {formatGameSchedule(signal.commence_time, nowMs).fullLabel}
          </p>
        </div>
      </>
    );
  }

  return (
    <div className="landing-mosaic">
      <div className="landing-mosaic-slab">{slab}</div>
      <p className="landing-mosaic-win">
        <strong>{overall ? `${overall.win_rate_pct.toFixed(1)}%` : '—'}</strong>
        <span>de acierto</span>
      </p>
      <p className="landing-mosaic-sharp">
        <strong>{pool.length > 0 ? sharpGames : '—'}</strong>
        <span>{sharpGames === 1 ? 'partido' : 'partidos'} con dinero profesional</span>
      </p>
      <p className="landing-mosaic-roi" data-negative={overall !== null && overall.roi_pct < 0}>
        <strong>{overall ? pct(overall.roi_pct) : '—'}</strong>
        <span>
          {overall
            ? `de rendimiento en ${overall.count}${overall.count < target ? ` de ${target}` : ''} picks auditados`
            : 'de rendimiento auditado'}
        </span>
      </p>
    </div>
  );
}
