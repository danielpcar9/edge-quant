import { useState, type CSSProperties } from 'react';
import { Bookmark, BookmarkCheck, ChevronRight } from 'lucide-react';
import type { ActiveSignal } from '../types';
import {
  buildSimplePick,
  groupSimpleGames,
  SIMPLE_TONE_LABEL,
  simpleSkipReason,
  type SimpleGame,
  type SimpleTone,
} from '../utils/viewMode';
import { getShortTeamMascot } from '../utils/signalSummary';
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
  /** Todas las jugadas cargadas: de aquí salen las descartadas de cada partido. */
  pool: ActiveSignal[];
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
      <div className="simple-notice">
        <NeedBar pct={80} need={52} tone="pick" />
        <p className="min-w-0 text-small">
          La raya es <strong className="simple-text">lo que necesitas</strong> para no perder con ese momio.
          <span className="mt-1 block text-caption simple-muted">
            Son estimaciones del modelo, no garantizan ganancias. Apuesta solo lo que puedas perder.
          </span>
        </p>
      </div>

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
          {groupSimpleGames(signals, props.pool).map((game) => (
            <li key={game.id}>
              <GameCard {...props} game={game} onOpenDetail={setDetailId} />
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

/** Barra del modelo con la raya de lo que hace falta ganar; lo que la rebasa va en el color fuerte. */
function NeedBar({ pct, need, tone, label }: { pct: number; need: number; tone: SimpleTone | 'skip'; label?: string }) {
  return (
    <div
      className="need-bar"
      data-tone={tone}
      role={label ? 'img' : undefined}
      aria-label={label}
      aria-hidden={label ? undefined : true}
      style={{ '--p': `${pct}%`, '--need': `${need}%` } as CSSProperties}
    />
  );
}

type CardProps = SimpleViewProps & { onOpenDetail: (id: string) => void };

function GameCard({ game, ...props }: CardProps & { game: SimpleGame }) {
  const { away_team: away, home_team: home, sport, commence_time } = game.plays[0];
  const sched = formatGameSchedule(commence_time, props.nowMs);
  const titleId = `simple-${game.id}`;
  const { skips, more } = game;

  return (
    <article aria-labelledby={titleId} className="simple-card elevated-card rounded-2xl">
      <p className="mono-nums text-small simple-muted">
        {sport} · {sched.isLive ? `${sched.dayTag} · en curso` : sched.dateLabel}
      </p>
      <h3 id={titleId} className="simple-teams font-display-condensed text-title font-bold simple-text">
        <TeamLogo sport={sport} team={away} size={32} />
        <span>{getShortTeamMascot(away)}</span>
        <span className="text-small font-normal normal-case simple-muted">en</span>
        <span>{getShortTeamMascot(home)}</span>
        <TeamLogo sport={sport} team={home} size={32} />
      </h3>

      {game.plays.map((s) => (
        <Play key={s.market} {...props} signal={s} />
      ))}

      {more > 0 && (
        <p className="mt-3 text-small simple-secondary">
          {more === 1 ? 'Hay 1 jugada más' : `Hay ${more} jugadas más`} de este partido en la vista PRO.
        </p>
      )}

      {skips.length > 0 && (
        <details className="simple-skips">
          <summary className="text-small">
            <span className="simple-tag" data-tone="skip">
              SKIP
            </span>
            {skips.length === 1 ? '1 que no vale la pena' : `${skips.length} que no valen la pena`}
            <ChevronRight className="ml-auto h-4 w-4" aria-hidden="true" />
          </summary>
          <ul>
            {skips.map((s) => {
              const p = buildSimplePick(s);
              const why = simpleSkipReason(s);
              return (
                <li key={s.market}>
                  <p className="flex justify-between gap-3 text-small font-semibold simple-text">
                    <span>
                      {p.pickText}
                      {s.market.endsWith('_1h') && ' · 1ª mitad'}
                    </span>
                    {why.bar && <span className="num">{p.pct}%</span>}
                  </p>
                  {why.bar && (
                    <NeedBar
                      pct={s.cover_prob_pct}
                      need={p.needPct}
                      tone="skip"
                      label={`Modelo ${p.pct}%, necesitas ${Math.round(p.needPct)}%`}
                    />
                  )}
                  <p className="text-caption simple-muted">{why.text}</p>
                </li>
              );
            })}
          </ul>
        </details>
      )}
    </article>
  );
}

function Play({
  signal,
  trackedIds,
  trackedPicksById,
  bankroll,
  currentBankrollMxn,
  oneUnitMxn,
  onToggleTrack,
  onOpenDetail,
}: CardProps & { signal: ActiveSignal }) {
  const id = pickStorageId(signal);
  const pick = buildSimplePick(signal);
  const isTracked = trackedIds.has(id);
  const tracked = trackedPicksById.get(id);
  // Mismas unidades sugeridas que la tarjeta del Top 5 de PRO (¼ Kelly con el tope del veredicto).
  const kelly = getDefaultKellyUnitPreset(signal, bankroll, currentBankrollMxn, oneUnitMxn);
  // Movimiento de mercado: el modelo no lo confirma, así que nunca más que el stake de la API (0.5u).
  const raw = kelly.kellyRawUnits > 0 ? kelly.kellyRawUnits : 0.5;
  const suggested = roundUnits(pick.tone === 'market' ? Math.min(raw, signal.stake_units || 0.5) : raw);
  const units = isTracked && tracked ? roundUnits(tracked.stake_units) : suggested;
  const mxn = oneUnitMxn > 0 ? roundMoney(oneUnitMxn * units) : 0;
  const need = Math.round(pick.needPct);

  return (
    <section className="simple-play" data-tone={pick.tone} aria-label={`${pick.pickText}, ${pick.marketLabel}`}>
      <p className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-small simple-muted">
        <span className="simple-tag" data-tone={pick.tone}>
          {SIMPLE_TONE_LABEL[pick.tone]}
        </span>
        {pick.marketLabel}
      </p>
      <p className="font-display-condensed mt-2.5 flex items-center justify-between gap-3 text-display font-extrabold simple-text">
        <span className="min-w-0">{pick.pickText}</span>
        <span className="simple-pct">{pick.pct}%</span>
      </p>
      <p className="need-label text-caption simple-muted" data-right={need < 40} style={{ '--need': `${pick.needPct}%` } as CSSProperties}>
        <span>necesitas {need}%</span>
      </p>
      <NeedBar pct={signal.cover_prob_pct} need={pick.needPct} tone={pick.tone} />
      <p className="mt-3 text-small simple-secondary">
        Gana {pick.pct} de cada 100
        {need === pick.pct ? ', casi justo lo que necesitas a ' : '. A '}
        <strong className="num simple-text">{pick.odds}</strong>
        {need === pick.pct ? '.' : ` necesitas ${need}.`}
        {pick.pushPct > 0 && ` Empate en la línea (te devuelven): ${pick.pushPct}.`}
      </p>
      {pick.note && <p className="mt-1 text-small simple-note">{pick.note}</p>}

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
        <span className="mono-nums">
          {isTracked ? 'Siguiendo' : 'Seguir'} · {units}u{mxn > 0 && ` (${formatMxn(mxn)})`}
        </span>
      </button>

      <button type="button" onClick={() => onOpenDetail(id)} aria-haspopup="dialog" className="simple-link mt-1 w-full text-small">
        Ver análisis completo
        <ChevronRight className="h-4 w-4" aria-hidden="true" />
      </button>
    </section>
  );
}
