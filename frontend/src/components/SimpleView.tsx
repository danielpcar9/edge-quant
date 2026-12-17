import { useState } from 'react';
import { Bookmark, BookmarkCheck, ChevronRight, Info } from 'lucide-react';
import type { ActiveSignal } from '../types';
import { buildSimplePick, SIMPLE_TONE_LABEL } from '../utils/viewMode';
import { formatGameSchedule } from '../utils/timeFormat';
import {
  formatMxn,
  getDefaultKellyUnitPreset,
  pickStorageId,
  roundMoney,
  roundUnits,
  type BankrollConfig,
  type TrackedPick,
} from '../utils/trackedPicks';
import { DetailSheet } from './DetailSheet';
import { SignalDetailsPanel } from './SignalDetailsPanel';
import { TeamLogo } from './TeamLogo';

interface SimpleViewProps {
  /** Las mismas jugadas del Top 5 de PRO (PICK y VALOR, sin choque de lesiones), en el mismo orden. */
  signals: ActiveSignal[];
  heading: string;
  loading: boolean;
  nowMs: number;
  lastUpdatedAt: string | null;
  apiBaseUrl: string;
  staticMode: boolean;
  trackedIds: Set<string>;
  trackedPicksById: Map<string, TrackedPick>;
  bankroll: BankrollConfig;
  currentBankrollMxn: number;
  oneUnitMxn: number;
  onToggleTrack: (signal: ActiveSignal, chosenUnits?: number) => void;
  hasActiveFilters: boolean;
  onResetFilters: () => void;
}

/** Vista Simple de Partidos: solo qué meter, en palabras llanas, con el detalle PRO a un toque. */
export function SimpleView(props: SimpleViewProps) {
  const { signals, heading, loading, trackedIds, apiBaseUrl, staticMode, nowMs, lastUpdatedAt } = props;
  const [detailId, setDetailId] = useState<string | null>(null);
  const detailSignal = signals.find((s) => pickStorageId(s) === detailId) ?? null;
  const tones = signals.map((s) => buildSimplePick(s).tone);
  const count = (t: string) => tones.filter((x) => x === t).length;
  const pickCount = count('pick');
  const marketCount = count('market');

  return (
    <section aria-labelledby="simple-heading" className="mt-4 space-y-3 sm:mt-6">
      <p className="simple-notice text-small">
        <Info className="h-4 w-4 shrink-0" aria-hidden="true" />
        <span>
          Son estimaciones del modelo, no garantizan ganancias. Apuesta solo lo que puedas perder.
        </span>
      </p>

      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
        <h2 id="simple-heading" className="font-display-condensed text-display font-extrabold simple-text">
          {heading}
        </h2>
        {!loading && signals.length > 0 && (
          <p className="mono-nums text-small simple-muted">
            {[
              pickCount > 0 ? `${pickCount} ${pickCount === 1 ? 'pick' : 'picks'}` : null,
              marketCount > 0 ? `${marketCount} por movimiento de mercado` : null,
              count('fair') > 0 ? `${count('fair')} con valor justo` : null,
            ]
              .filter(Boolean)
              .join(' · ')}
          </p>
        )}
      </div>

      {loading ? (
        <div role="status" aria-label="Cargando jugadas" className="simple-grid">
          {[1, 2].map((n) => (
            <div key={n} aria-hidden="true" className="elevated-card h-[392px] animate-pulse rounded-2xl" />
          ))}
        </div>
      ) : signals.length === 0 ? (
        <div className="elevated-card rounded-2xl p-4 sm:p-5">
          <p className="font-display-condensed text-title font-bold simple-text">
            Hoy no hay jugada. No apostar también es una decisión.
          </p>
          <p className="mt-1 text-body simple-muted">
            El modelo no encontró ninguna apuesta que valga la pena con estos filtros. Mejor esperar
            que forzar una.
          </p>
          {props.hasActiveFilters && (
            <button type="button" onClick={props.onResetFilters} className="simple-link mt-2 text-small">
              Ver todas las ligas y días
              <ChevronRight className="h-4 w-4" aria-hidden="true" />
            </button>
          )}
        </div>
      ) : (
        <ul className="simple-grid">
          {signals.map((signal) => (
            <li key={pickStorageId(signal)}>
              <SimpleCard {...props} signal={signal} onOpenDetail={() => setDetailId(pickStorageId(signal))} />
            </li>
          ))}
        </ul>
      )}

      {/* «Ver análisis completo»: el mismo detalle PRO, en hoja; al cerrarla todo sigue igual. */}
      <DetailSheet
        open={detailSignal !== null}
        onClose={() => setDetailId(null)}
        title={detailSignal ? `Detalles · ${detailSignal.recommended_side}` : ''}
        subtitle={detailSignal ? `${detailSignal.away_team} @ ${detailSignal.home_team}` : undefined}
      >
        {detailSignal && (
          <SignalDetailsPanel
            signal={detailSignal}
            apiBaseUrl={apiBaseUrl}
            staticMode={staticMode}
            nowMs={nowMs}
            lastUpdatedAt={lastUpdatedAt}
            initialTab="lectura"
            tabRequestNonce={0}
            trackedIds={trackedIds}
            onToggleTrack={props.onToggleTrack}
          />
        )}
      </DetailSheet>
    </section>
  );
}

function SimpleCard({
  signal,
  nowMs,
  trackedIds,
  trackedPicksById,
  bankroll,
  currentBankrollMxn,
  oneUnitMxn,
  onToggleTrack,
  onOpenDetail,
}: SimpleViewProps & { signal: ActiveSignal; onOpenDetail: () => void }) {
  const id = pickStorageId(signal);
  const pick = buildSimplePick(signal);
  const sched = formatGameSchedule(signal.commence_time, nowMs);
  const isTracked = trackedIds.has(id);
  const tracked = trackedPicksById.get(id);
  // Mismas unidades sugeridas que la tarjeta del Top 5 de PRO (¼ Kelly con el tope del veredicto).
  const kelly = getDefaultKellyUnitPreset(signal, bankroll, currentBankrollMxn, oneUnitMxn);
  // Movimiento de mercado: el modelo no lo confirma, así que nunca más que el stake de la API (0.5u).
  const raw = kelly.kellyRawUnits > 0 ? kelly.kellyRawUnits : 0.5;
  const suggested = roundUnits(pick.tone === 'market' ? Math.min(raw, signal.stake_units || 0.5) : raw);
  const units = isTracked && tracked ? roundUnits(tracked.stake_units) : suggested;
  const mxn = oneUnitMxn > 0 ? roundMoney(oneUnitMxn * units) : 0;
  const isTotals = pick.sides[0].team === null;
  const [left, right] = pick.sides;
  const titleId = `simple-${id}`;

  return (
    <article aria-labelledby={titleId} className="simple-card elevated-card rounded-2xl" data-tone={pick.tone}>
      <div className="flex items-center justify-between gap-2">
        <p className="simple-chip text-caption">
          {signal.sport} · {pick.marketLabel}
        </p>
        <p className="mono-nums text-small simple-muted">
          {sched.isLive ? `${sched.dayTag} · en curso` : sched.dateLabel}
        </p>
      </div>

      <h3 id={titleId} className="visually-hidden">
        {signal.away_team} (visitante) contra {signal.home_team} (local)
      </h3>

      {isTotals && (
        <p className="mt-3 flex min-w-0 items-center gap-2 text-small simple-muted">
          <TeamLogo sport={signal.sport} team={signal.away_team} size={28} />
          <span className="truncate">
            <strong className="simple-text">{signal.away_team}</strong> (Visitante) @{' '}
            <strong className="simple-text">{signal.home_team}</strong> (Local)
          </span>
          <TeamLogo sport={signal.sport} team={signal.home_team} size={28} />
        </p>
      )}

      <ul className="mt-3 space-y-1.5">
        {pick.sides.map((side) => (
          <li key={side.name} className="simple-side" data-rec={side.recommended}>
            {side.team && <TeamLogo sport={signal.sport} team={side.team} size={36} />}
            <div className="min-w-0 flex-1">
              <p className="font-display-condensed truncate text-title font-bold simple-text">
                {side.name}
                {side.line && <span className="num simple-line"> {side.line}</span>}
              </p>
              {side.role && <p className="text-caption simple-muted">{side.role}</p>}
            </div>
            <p className="font-display-condensed simple-pct" data-rec={side.recommended}>
              {side.pct}%
            </p>
          </li>
        ))}
      </ul>

      <div
        className="simple-bar mt-2"
        role="img"
        aria-label={`Probabilidad del modelo: ${left.name} ${left.pct}%, ${right.name} ${right.pct}%${
          pick.pushPct > 0 ? `, empate en la línea ${pick.pushPct}%` : ''
        }`}
      >
        <span data-rec={left.recommended} style={{ width: `${left.pct}%` }} />
        {pick.pushPct > 0 && <span data-push="" style={{ width: `${pick.pushPct}%` }} />}
        <span data-rec={right.recommended} style={{ width: `${right.pct}%` }} />
      </div>
      {pick.pushPct > 0 && (
        <p className="mt-1 text-caption simple-muted">
          Empate exacto en la línea (se devuelve la apuesta): {pick.pushPct}%
        </p>
      )}

      <p className="simple-strip mt-3 text-small" data-tone={pick.tone}>
        <strong>{SIMPLE_TONE_LABEL[pick.tone]}</strong>
        <span>
          {pick.pickText} · <span className="num">{pick.pct}%</span>
        </span>
      </p>

      {pick.note && <p className="mt-2 text-small simple-secondary">{pick.note}</p>}

      <dl className="grid grid-cols-2 gap-2">
        <div className="simple-stat">
          <dt className="text-caption simple-muted">Momio</dt>
          <dd className="num text-body font-bold simple-text">{pick.odds}</dd>
        </div>
        <div className="simple-stat">
          <dt className="text-caption simple-muted">Unidades sugeridas</dt>
          <dd className="mono-nums text-body font-bold simple-text">
            {units}u{mxn > 0 && <span className="text-small font-semibold simple-muted"> ({formatMxn(mxn)})</span>}
          </dd>
        </div>
      </dl>

      <button
        type="button"
        onClick={() => onToggleTrack(signal, units)}
        aria-pressed={isTracked}
        aria-label={`${isTracked ? 'Siguiendo' : 'Seguir'}: ${pick.pickText}, ${units} unidades`}
        className="simple-follow text-body"
        data-tracked={isTracked}
        data-tone={pick.isPick ? 'pick' : 'fair'}
      >
        {isTracked ? (
          <BookmarkCheck className="h-4 w-4" aria-hidden="true" />
        ) : (
          <Bookmark className="h-4 w-4" aria-hidden="true" />
        )}
        {isTracked ? 'Siguiendo' : 'Seguir'}
      </button>

      <button type="button" onClick={onOpenDetail} aria-haspopup="dialog" className="simple-link mt-1 text-small">
        Ver análisis completo
        <ChevronRight className="h-4 w-4" aria-hidden="true" />
      </button>
    </article>
  );
}
