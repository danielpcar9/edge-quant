import { useId, type ReactNode } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { Bookmark, BookmarkCheck } from 'lucide-react';
import type { ActiveSignal } from '../types';
import {
  buildL10Series,
  buildSignalSummaryContext,
  buildTopFiveProofLines,
  computeProbabilityBridgeMetrics,
  displayBookName,
  formatCondensedPickHeadline,
  getEdgeUnit,
  getShortTeamMascot,
  getSignalAxisValues,
  isMarketOnlyPick,
} from '../utils/signalSummary';
import { EASE_STANDARD } from '../utils/motion';
import { getTeamBranding } from '../utils/teamLogos';
import { peekMotionIntensity } from '../utils/motionFrequency';
import { followButtonLabel } from '../utils/followLabel';
import { isMarketOnlySignal } from '../utils/viewMode';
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
import {
  TopFiveLineChart,
  TopFiveProbChart,
  TopFiveValueChart,
} from './TopFiveCharts';
import { MorphIcon } from './MorphIcon';
import { MiniL10Bars } from './MiniL10Bars';
import { MatchupLogos, TeamLogo } from './TeamLogo';

export interface TopFiveCardProps {
  signal: ActiveSignal;
  rank?: number;
  totalSlides?: number;
  nowMs: number;
  trackedIds: Set<string>;
  trackedPicksById?: Map<string, TrackedPick>;
  bankroll: BankrollConfig;
  currentBankrollMxn?: number;
  oneUnitMxn?: number;
  unitDraft?: string;
  onUnitDraftChange?: (raw: string) => void;
  onUnitDraftBlur?: (clampedOrNull: number | null) => void;
  onCommitUnits?: (nextVal: number) => void;
  onFollowClick?: (signal: ActiveSignal, chosenUnits: number) => void;
  onUpdateTrackedUnits?: (signal: ActiveSignal, units: number) => void;
  isPoppingFollow?: boolean;
  isLead?: boolean;
  isLeadChanged?: boolean;
  hoverSweepCount?: number;
  onLeadPointerEnter?: (e: React.PointerEvent<HTMLElement>) => void;
  onLeadPointerMove?: (e: React.PointerEvent<HTMLElement>) => void;
  cardRef?: (el: HTMLElement | null) => void;
  utilityActions?: ReactNode;
  staticRender?: boolean;
}

/** «Memphis Grizzlies» → «Grizzlies», para que el partido quepa en una línea. */
function teamName(team: string): string {
  return getShortTeamMascot(team)
    .toLowerCase()
    .replace(/(^|\s)\S/g, (c) => c.toUpperCase());
}

/**
 * Por qué está la jugada, en una línea bajo el título. Si solo la sostiene el dinero del mercado,
 * lo dice: un Pick con valor negativo sin explicación se lee como un error.
 */
function buildReason(signal: ActiveSignal): string | null {
  if (isMarketOnlySignal(signal)) {
    const { sideMoney, sideBets } = buildSignalSummaryContext(signal);
    return sideMoney !== null && sideBets !== null
      ? `${sideMoney.toFixed(0)}% del dinero con ${sideBets.toFixed(0)}% de las apuestas; el modelo no lo confirma.`
      : 'El dinero fuerte se movió a este lado, pero el modelo no lo confirma.';
  }
  return buildTopFiveProofLines(signal).find((p) => p.kind !== 'model')?.text ?? null;
}

function formatUnitPresetLabel(units: number): string {
  const rounded = Math.round(units * 100) / 100;
  return `${rounded}u`;
}

export function TopFiveCard({
  signal,
  rank,
  totalSlides,
  nowMs,
  trackedIds,
  trackedPicksById,
  bankroll,
  currentBankrollMxn = 0,
  oneUnitMxn = 0,
  unitDraft,
  onUnitDraftChange,
  onUnitDraftBlur,
  onCommitUnits,
  onFollowClick,
  onUpdateTrackedUnits,
  isPoppingFollow = false,
  isLead = false,
  isLeadChanged = false,
  hoverSweepCount = 0,
  onLeadPointerEnter,
  onLeadPointerMove,
  cardRef,
  utilityActions,
  staticRender = false,
}: TopFiveCardProps) {
  const prefersReducedMotion = useReducedMotion();
  const reactId = useId();
  const id = pickStorageId(signal);
  const inputId = staticRender ? `top5-share-units-${id}-${reactId}` : `top5-units-${id}`;

  const isPick = signal.verdict === 'PICK';
  const isMarketOnly = isMarketOnlyPick(signal);
  const isSkip = signal.verdict === 'SKIP';
  const isLeadPick = isLead && isPick;
  const isTracked = trackedIds.has(id);
  const isSpreadOrMl =
    signal.market === 'spreads' ||
    signal.market === 'spreads_1h' ||
    signal.market === 'moneyline';
  const sched = formatGameSchedule(signal.commence_time, nowMs);

  const kellyDefault = getDefaultKellyUnitPreset(
    signal,
    bankroll,
    currentBankrollMxn,
    oneUnitMxn
  );
  const kellyUnitsVal = roundUnits(
    kellyDefault.kellyRawUnits > 0 ? kellyDefault.kellyRawUnits : 0.5
  );
  const trackedPick = trackedPicksById?.get(id);
  const fallbackUnits =
    isTracked && trackedPick ? roundUnits(trackedPick.stake_units) : kellyUnitsVal;
  const parsedDraft =
    unitDraft !== undefined ? Number.parseFloat(unitDraft.replace(',', '.')) : Number.NaN;
  const hasValidDraft =
    unitDraft !== undefined && Number.isFinite(parsedDraft) && parsedDraft > 0;
  const chosenUnits = hasValidDraft ? roundUnits(parsedDraft) : fallbackUnits;
  const inputDisplayVal = unitDraft !== undefined ? unitDraft : String(fallbackUnits);
  const differsFromKelly = Math.abs(chosenUnits - kellyUnitsVal) >= 0.01;
  const stakeStr = formatUnitPresetLabel(chosenUnits);
  const followLabel = followButtonLabel(signal, isTracked);
  const stakeMxnPreview =
    !hasValidDraft && isTracked && trackedPick && typeof trackedPick.risk_mxn === 'number'
      ? trackedPick.risk_mxn
      : oneUnitMxn > 0
        ? roundMoney(oneUnitMxn * chosenUnits)
        : 0;

  const headline = formatCondensedPickHeadline(signal);
  const edgeUnit = getEdgeUnit(signal);
  const axis = getSignalAxisValues(signal);
  const reason = buildReason(signal);
  const probBridge = computeProbabilityBridgeMetrics({
    modelProbPct: signal.cover_prob_pct,
    impliedProbPct: signal.implied_prob_pct,
    pushProbPct: signal.push_prob_pct,
    sideOdds: signal.side_odds,
  });
  const pillars = [
    { label: 'Ventaja', on: signal.confluence_pillars.fair_line },
    { label: 'Dinero pro', on: signal.confluence_pillars.sharp_money },
    { label: 'Línea a favor', on: signal.confluence_pillars.rlm },
  ];
  const awayAbbr =
    getTeamBranding(signal.sport, signal.away_team)?.abbr ??
    getShortTeamMascot(signal.away_team).slice(0, 3).toUpperCase();
  const homeAbbr =
    getTeamBranding(signal.sport, signal.home_team)?.abbr ??
    getShortTeamMascot(signal.home_team).slice(0, 3).toUpperCase();
  const hasL10 = (buildL10Series(signal)?.bars.length ?? 0) >= 3;
  const hasRank = rank !== undefined && rank >= 1;

  const cardContent = (
    <>
      {isLeadPick && !staticRender && (
        <>
          <div className="hero-spotlight-ring" data-share-exclude="true" aria-hidden="true" />
          {!prefersReducedMotion && (
            <div
              key={`${id}-${hoverSweepCount}`}
              className="hero-light-sweep hero-light-sweep-run"
              data-share-exclude="true"
              aria-hidden="true"
            />
          )}
        </>
      )}

      <div className="flex items-center gap-2 sm:gap-3">
        {isSpreadOrMl ? (
          <TeamLogo
            sport={signal.sport}
            team={signal.recommended_team}
            size={36}
            deferLoad={staticRender}
            priority={!staticRender && isLead ? 'high' : undefined}
          />
        ) : (
          <MatchupLogos
            sport={signal.sport}
            awayTeam={signal.away_team}
            homeTeam={signal.home_team}
            size={30}
            deferLoad={staticRender}
            priority={!staticRender && isLead ? 'high' : undefined}
          />
        )}
        {/* flex-1: con el ancho justo del texto, la captura al compartir (html-to-image fija cada
            ancho) bajaba una línea y tapaba el partido y la hora. */}
        <div className="min-w-0 flex-1">
          <p className="truncate text-small font-semibold text-[var(--text-primary)]">
            <span className="sm:hidden">
              {awayAbbr} @ {homeAbbr}
            </span>
            <span className="hidden sm:inline">
              {teamName(signal.away_team)} @ {teamName(signal.home_team)}
            </span>
          </p>
          <p className="mono-nums truncate text-caption text-[var(--text-muted)]">
            <span className="hidden sm:inline">
              {hasRank && totalSlides !== undefined ? `${rank} de ${totalSlides} · ` : ''}
              {signal.sport} ·{' '}
            </span>
            <span className={sched.isLive ? 'font-semibold text-amber-200' : ''}>
              <span className="sm:hidden">
                {sched.dayTag} · {sched.isLive ? sched.countdownLabel : sched.timeLabel}
              </span>
              <span className="hidden sm:inline">{sched.fullLabel}</span>
            </span>
          </p>
        </div>
        <span className="t5-verdict" data-verdict={signal.verdict}>
          {isPick ? (isMarketOnly ? 'Solo mercado' : 'Pick') : signal.verdict === 'MAYBE' ? 'Solo modelo' : 'Skip'}
        </span>
      </div>

      <div>
        <h3 className="font-display-condensed text-display font-extrabold text-[var(--text-primary)]">
          {headline.accent} <span className="text-[var(--text-muted)]">{headline.suffix}</span>
        </h3>
        {reason && (
          <p className="mt-0.5 line-clamp-2 text-small text-[var(--text-secondary)] sm:mt-1">{reason}</p>
        )}
      </div>

      <TopFiveLineChart
        isSkip={isSkip}
        accentTone="lime"
        openingLine={axis.openingVal}
        currentLine={axis.currentVal}
        modelLine={axis.modelVal}
        edgePts={signal.stat_edge}
        edgeUnit={edgeUnit}
        currentIsNoVig={axis.currentIsNoVig}
        bookmaker={displayBookName(signal.bookmaker)}
        market={signal.market}
        sideLabel={signal.recommended_side}
        handicapLine={
          signal.sport === 'NHL' && signal.market === 'spreads' ? signal.side_market_line : null
        }
        openingOdds={signal.side_opening_odds ?? null}
        currentOdds={signal.side_odds}
      />
      <TopFiveProbChart
        modelProbPct={signal.cover_prob_pct}
        equilibriumProbPct={probBridge.equilibriumProbPct}
        gapPp={probBridge.gapPp}
        pushProbPct={signal.push_prob_pct}
        accentTone="lime"
        isSkip={isSkip}
      />
      <TopFiveValueChart
        evPct={signal.ev_pct}
        bookmaker={displayBookName(signal.bookmaker)}
        accentTone="lime"
        isSkip={isSkip}
      />
      {/* Sin L10 suficiente el aviso solo sale en escritorio: a 360 px, Seguir libra la barra inferior */}
      <div className={hasL10 ? undefined : 'hidden sm:block'}>
        <MiniL10Bars signal={signal} compact />
      </div>

      <ul
        aria-label={`Señales: ${signal.confluence_score} de 3 activas`}
        className="t5-pillars flex items-center justify-between gap-2 text-caption"
      >
        {pillars.map(({ label, on }) => (
          <li key={label} data-on={on} className="inline-flex items-center gap-1.5 whitespace-nowrap">
            {label}
            <span className="visually-hidden">{on ? ': activa' : ': inactiva'}</span>
          </li>
        ))}
      </ul>

      {/* Unidades (Kelly por defecto) + Seguir en una sola cápsula, y debajo las acciones. Una SKIP
          (solo llega aquí al compartir desde la tabla) no lleva cápsula: nadie debe leerla como apuesta. */}
      {(!isSkip || utilityActions) && (
        <div className="mt-auto">
          {!isSkip && (
            <div className="t5-capsule flex items-stretch">
              <div className="relative w-[84px] shrink-0">
                <label
                  htmlFor={inputId}
                  className="pointer-events-none absolute top-2 left-3 text-caption leading-none font-medium text-[var(--text-muted)]"
                >
                  Unidades
                </label>
                <input
                  id={inputId}
                  type="text"
                  inputMode="decimal"
                  autoComplete="off"
                  spellCheck={false}
                  readOnly={staticRender}
                  placeholder={String(kellyUnitsVal)}
                  aria-label={`Unidades a apostar en ${signal.recommended_side}`}
                  value={inputDisplayVal}
                  onFocus={staticRender ? undefined : (e) => e.currentTarget.select()}
                  onChange={
                    staticRender
                      ? undefined
                      : (e) => {
                          const raw = e.target.value.replace(/[^0-9.,]/g, '');
                          onUnitDraftChange?.(raw);
                          const parsed = Number.parseFloat(raw.replace(',', '.'));
                          if (
                            isTracked &&
                            onUpdateTrackedUnits &&
                            Number.isFinite(parsed) &&
                            parsed > 0 &&
                            parsed <= 1000
                          ) {
                            onUpdateTrackedUnits(signal, roundUnits(parsed));
                          }
                        }
                  }
                  onBlur={
                    staticRender
                      ? undefined
                      : () => {
                          const parsed = Number.parseFloat(inputDisplayVal.replace(',', '.'));
                          if (!Number.isFinite(parsed) || parsed <= 0) {
                            onUnitDraftBlur?.(null);
                          } else {
                            const clamped = roundUnits(Math.min(1000, Math.max(0.01, parsed)));
                            onUnitDraftBlur?.(clamped);
                          }
                        }
                  }
                  className="t5-units num h-[48px] w-full rounded-xl pt-4 pr-6 pl-3 text-left text-base leading-none font-bold text-[var(--text-primary)] sm:text-body"
                />
                <span
                  aria-hidden="true"
                  className="num pointer-events-none absolute right-3 bottom-2 text-caption text-[var(--text-muted)]"
                >
                  u
                </span>
              </div>
              <button
                type="button"
                onClick={
                  staticRender || !onFollowClick
                    ? undefined
                    : () => onFollowClick(signal, chosenUnits)
                }
                aria-pressed={isTracked}
                className={`btn-overshoot mi-thumb-cta mono-nums inline-flex min-h-[48px] min-w-0 flex-1 items-center justify-center gap-2 rounded-2xl px-2 py-1 text-small font-bold transition-colors sm:rounded-xl sm:px-3 ${
                  isPoppingFollow ? 'btn-overshoot-pop' : ''
                } ${
                  isTracked
                    ? 'border border-[#C8F135]/60 bg-[#C8F135]/15 text-[#C8F135]'
                    : isLeadPick
                      ? 'bg-[#C8F135] text-[#080C18] hover:opacity-90'
                      : 'top5-cta-secondary'
                }`}
              >
                <span className={isTracked ? 'inline-flex' : 'hidden sm:inline-flex'}>
                  {staticRender ? (
                    <span className="inline-flex items-center">
                      {isTracked ? (
                        <BookmarkCheck className="h-4 w-4 shrink-0" aria-hidden="true" />
                      ) : (
                        <Bookmark className="h-4 w-4 shrink-0" aria-hidden="true" />
                      )}
                    </span>
                  ) : (
                    <MorphIcon stateKey={isTracked ? 'tracked' : 'untracked'} intensity={peekMotionIntensity('follow')}>
                      {isTracked ? (
                        <BookmarkCheck className="h-4 w-4 shrink-0" aria-hidden="true" />
                      ) : (
                        <Bookmark className="h-4 w-4 shrink-0" aria-hidden="true" />
                      )}
                    </MorphIcon>
                  )}
                </span>
                {/* Si no cabe a 360 px, el monto baja completo a otra línea; nunca se trunca */}
                <span className="flex min-w-0 flex-wrap items-center justify-center gap-x-1 leading-tight">
                  <span className="whitespace-nowrap">{followLabel}</span>
                  <span className="whitespace-nowrap">
                    <span className={followLabel.length > 18 ? 'hidden sm:inline' : undefined}>· </span>
                    {stakeMxnPreview > 0 ? formatMxn(stakeMxnPreview) : stakeStr}
                  </span>
                </span>
              </button>
            </div>
          )}

          {!isSkip && !staticRender && differsFromKelly && (
            <button
              type="button"
              data-share-exclude="true"
              onClick={() => onCommitUnits?.(kellyUnitsVal)}
              className="num inline-flex min-h-[44px] items-center text-caption font-bold text-[#C8F135] underline decoration-[#C8F135]/40 underline-offset-2 hover:decoration-[#C8F135]"
            >
              Usar sugerido ({formatUnitPresetLabel(kellyUnitsVal)})
            </button>
          )}

          {utilityActions && (
            <div data-share-exclude="true" className="t5-actions flex items-center justify-between">
              {utilityActions}
            </div>
          )}
        </div>
      )}
    </>
  );

  const slideRoleProps =
    totalSlides !== undefined && hasRank
      ? {
          role: 'group' as const,
          'aria-roledescription': 'slide',
          'aria-label': `${rank} de ${totalSlides}: ${signal.recommended_side}`,
        }
      : {};

  if (staticRender) {
    return (
      <article
        ref={cardRef}
        className={`t5-card elevated-card relative flex flex-col overflow-hidden rounded-2xl ${
          isLeadPick ? 'elevated-card-close' : ''
        }`}
      >
        {cardContent}
      </article>
    );
  }

  if (isLead) {
    return (
      <motion.article
        ref={cardRef}
        {...slideRoleProps}
        onPointerEnter={isLeadPick ? onLeadPointerEnter : undefined}
        onPointerMove={isLeadPick ? onLeadPointerMove : undefined}
        initial={
          isLeadChanged && !prefersReducedMotion
            ? { opacity: 0, y: 6, scale: 0.985 }
            : false
        }
        animate={{ opacity: 1, y: 0, scale: 1 }}
        transition={
          prefersReducedMotion
            ? { duration: 0 }
            : { duration: 0.22, ease: EASE_STANDARD }
        }
        className={`top5-slide t5-card elevated-card elevated-card-lift relative flex flex-col overflow-hidden rounded-2xl ${
          isLeadPick ? 'elevated-card-close hero-spotlight-card' : ''
        }`}
      >
        {cardContent}
      </motion.article>
    );
  }

  return (
    <article
      ref={cardRef}
      {...slideRoleProps}
      className="top5-slide t5-card elevated-card elevated-card-lift relative flex flex-col overflow-hidden rounded-2xl"
    >
      {cardContent}
    </article>
  );
}
