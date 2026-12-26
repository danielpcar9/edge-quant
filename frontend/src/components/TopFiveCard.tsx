import { useId, type ReactNode } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { Bookmark, BookmarkCheck, ShieldCheck, TrendingUp } from 'lucide-react';
import type { ActiveSignal } from '../types';
import {
  buildL10Series,
  buildTopFiveProofLines,
  computeProbabilityBridgeMetrics,
  displayBookName,
  formatCondensedPickHeadline,
  formatGapPp,
  getEdgeUnit,
  getShortTeamMascot,
  getSignalAxisValues,
} from '../utils/signalSummary';
import { EASE_STANDARD } from '../utils/motion';
import { getTeamBranding } from '../utils/teamLogos';
import { peekMotionIntensity } from '../utils/motionFrequency';
import { followButtonLabel } from '../utils/followLabel';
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
import { PillarDots } from './PillarDots';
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
  const stakeMxnPreview =
    !hasValidDraft && isTracked && trackedPick && typeof trackedPick.risk_mxn === 'number'
      ? trackedPick.risk_mxn
      : oneUnitMxn > 0
        ? roundMoney(oneUnitMxn * chosenUnits)
        : 0;

  const headline = formatCondensedPickHeadline(signal);
  const edgeUnit = getEdgeUnit(signal);
  const axis = getSignalAxisValues(signal);
  // Keep ONLY non-model insight bullets (RLM / Sharp / Injury / Goalie) so we never repeat prob/edge!
  const contextProof =
    buildTopFiveProofLines(signal).find((p) => p.kind !== 'model') ?? null;
  const probBridge = computeProbabilityBridgeMetrics({
    modelProbPct: signal.cover_prob_pct,
    impliedProbPct: signal.implied_prob_pct,
    pushProbPct: signal.push_prob_pct,
    sideOdds: signal.side_odds,
  });
  const rlmConfirms =
    signal.rlm_detected &&
    signal.rlm_side !== null &&
    signal.rlm_side === signal.side_key;
  const sharpConfirms =
    signal.sharp_money_detected &&
    signal.sharp_side !== null &&
    signal.sharp_side === signal.side_key;
  const confluenceSubLabel =
    rlmConfirms && sharpConfirms
      ? 'Pro + línea'
      : rlmConfirms
        ? 'Línea a favor'
        : sharpConfirms
          ? 'Dinero pro'
          : `${signal.confluence_score}/3 señales`;
  const awayAbbr =
    getTeamBranding(signal.sport, signal.away_team)?.abbr ??
    getShortTeamMascot(signal.away_team).slice(0, 3).toUpperCase();
  const homeAbbr =
    getTeamBranding(signal.sport, signal.home_team)?.abbr ??
    getShortTeamMascot(signal.home_team).slice(0, 3).toUpperCase();
  const hasL10 = (buildL10Series(signal)?.bars.length ?? 0) >= 3;
  const awayColor =
    getTeamBranding(signal.sport, signal.away_team)?.color ?? '#38BDF8';
  const homeColor =
    getTeamBranding(signal.sport, signal.home_team)?.color ?? '#C8F135';
  const hasRank = rank !== undefined && rank >= 1;

  const cardContent = (
    <>
      {/* Dual-team subtle ambient glow on #1 featured card */}
      {isLeadPick && (
        <>
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 -z-10 opacity-90"
            style={{
              backgroundImage: `radial-gradient(ellipse 52% 65% at 6% 0%, ${awayColor}26, transparent 70%), radial-gradient(ellipse 52% 65% at 94% 0%, ${homeColor}26, transparent 70%)`,
            }}
          />
          {!staticRender && (
            <>
              <div
                className="hero-spotlight-ring"
                data-share-exclude="true"
                aria-hidden="true"
              />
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
        </>
      )}

      {/* Top row: Logo + Matchup + Badges + Rank # */}
      <div className="flex items-start justify-between gap-2.5">
        {/* flex-1: con el ancho justo del texto, la captura al compartir (html-to-image fija cada
            ancho) bajaba una etiqueta de línea y tapaba el partido y la hora. */}
        <div className="flex min-w-0 flex-1 items-center gap-2.5">
          {isSpreadOrMl ? (
            <TeamLogo
              sport={signal.sport}
              team={signal.recommended_team}
              size={38}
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
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-1.5">
              <span
                className={`rounded-full px-2 py-0.5 text-caption font-bold whitespace-nowrap ${
                  isPick
                    ? 'bg-[#C8F135] text-[#080C18]'
                    : signal.verdict === 'MAYBE'
                      ? 'border border-amber-300/45 bg-amber-400/14 text-amber-200'
                      : 'border border-white/[0.14] bg-white/[0.05] text-[#CBD5E1]'
                }`}
              >
                {isPick ? (
                  isLead ? (
                    <>
                      Pick<span className="hidden sm:inline"> destacado</span>
                    </>
                  ) : (
                    'Pick'
                  )
                ) : signal.verdict === 'MAYBE' ? (
                  'Valor'
                ) : (
                  'Skip'
                )}
              </span>
              <span className="mono-nums rounded-full border border-white/[0.14] bg-white/[0.04] px-2 py-0.5 text-caption font-semibold whitespace-nowrap text-[#CBD5E1]">
                {signal.sport} · {headline.marketBadge}
              </span>
              {sched.relativeDay !== 'today' && (
                <span
                  className={`mono-nums rounded-full border px-2 py-0.5 text-caption font-semibold whitespace-nowrap ${
                    sched.relativeDay === 'tomorrow'
                      ? 'border-[#8B5CF6]/45 bg-[#8B5CF6]/18 text-[#DDD6FE]'
                      : 'border-white/15 bg-white/[0.05] text-[#CBD5E1]'
                  }`}
                >
                  {sched.dayTag}
                </span>
              )}
            </div>
            <p className="mono-nums mt-1 truncate text-caption text-[#8B9BB8]">
              <span className="sm:hidden">
                {awayAbbr} @ {homeAbbr} ·{' '}
                <span className={sched.isLive ? 'font-semibold text-amber-200' : ''}>
                  {sched.isLive ? sched.countdownLabel : sched.timeLabel}
                </span>
              </span>
              <span className="hidden sm:inline">
                {signal.away_team} @ {signal.home_team} ·{' '}
                <span className={sched.isLive ? 'font-semibold text-amber-200' : ''}>
                  {sched.fullLabel}
                </span>
              </span>
            </p>
          </div>
        </div>

        {hasRank && (
          <span
            aria-hidden="true"
            className="font-display-condensed shrink-0 text-display font-extrabold text-[#8B9BB8]/60"
          >
            {rank}
          </span>
        )}
      </div>

      {/* Condensed bi-color sportsbook pick headline */}
      <h3 className="font-display-condensed mt-1 text-display sm:mt-2 font-extrabold">
        <span
          className={
            isPick
              ? 'text-[#C8F135]'
              : signal.verdict === 'MAYBE'
                ? 'text-teal-300'
                : 'text-[#CBD5E1]'
          }
        >
          {headline.accent}
        </span>{' '}
        <span className={isSkip ? 'text-[#CBD5E1]' : 'text-[#F8FAFC]'}>{headline.suffix}</span>
      </h3>

      {/* Single non-redundant 3-cell Decision Strip (Prob. modelo · Valor · Señales) */}
      <div className="mt-1 grid grid-cols-3 gap-1.5 sm:mt-2 sm:gap-2">
        <div className="navy-inset flex min-w-0 flex-col justify-between rounded-xl px-2 py-1 sm:px-2.5 sm:py-2">
          <div>
            <p className="text-caption font-medium text-[#8B9BB8] whitespace-nowrap">
              Prob.<span className="hidden sm:inline"> modelo</span>
            </p>
            <p className="num mt-0.5 truncate text-small font-bold text-[#F8FAFC] sm:text-body">
              {signal.cover_prob_pct.toFixed(1)}%
            </p>
            <p className="mono-nums mt-0.5 truncate text-caption text-[#8B9BB8]">
              {formatGapPp(probBridge.gapPp)}
              <span className="hidden sm:inline">
                {signal.push_prob_pct >= 0.05 ? ' vs equilibrio' : ' vs impl.'}
              </span>
            </p>
          </div>
          <TopFiveProbChart
            modelProbPct={signal.cover_prob_pct}
            equilibriumProbPct={probBridge.equilibriumProbPct}
            gapPp={probBridge.gapPp}
            pushProbPct={signal.push_prob_pct}
            accentTone={isPick ? 'lime' : 'teal'}
            isSkip={isSkip}
          />
        </div>

        <div className="navy-inset flex min-w-0 flex-col justify-between rounded-xl px-2 py-1 sm:px-2.5 sm:py-2">
          <div>
            <p className="text-caption font-medium text-[#8B9BB8]">Valor</p>
            <p
              className={`num mt-0.5 truncate text-small font-bold sm:text-body ${
                signal.ev_pct > 0
                  ? 'text-[#C8F135]'
                  : signal.ev_pct < 0
                    ? 'text-rose-400'
                    : 'text-[#F8FAFC]'
              }`}
            >
              {isLead && !staticRender ? (
                <span>
                  {signal.ev_pct >= 0
                    ? `+${signal.ev_pct.toFixed(1)}%`
                    : `−${Math.abs(signal.ev_pct).toFixed(1)}%`}
                </span>
              ) : signal.ev_pct >= 0 ? (
                `+${signal.ev_pct.toFixed(1)}%`
              ) : (
                `−${Math.abs(signal.ev_pct).toFixed(1)}%`
              )}
            </p>
            <p className="mono-nums mt-0.5 truncate text-caption text-[#8B9BB8]">
              {displayBookName(signal.bookmaker)}
            </p>
          </div>
          <TopFiveValueChart
            evPct={signal.ev_pct}
            bookmaker={displayBookName(signal.bookmaker)}
            accentTone={isPick ? 'lime' : 'teal'}
            isSkip={isSkip}
          />
        </div>

        <div className="navy-inset flex min-w-0 flex-col justify-between rounded-xl px-2 py-1 sm:px-2.5 sm:py-2">
          <p className="text-caption font-medium text-[#8B9BB8]">Señales</p>
          <div className="mt-0.5">
            <PillarDots
              pillars={signal.confluence_pillars}
              score={signal.confluence_score}
              compact
              dense
              staticRender={staticRender}
            />
          </div>
          <p className="mt-0.5 truncate text-caption text-[#CBD5E1]" title={confluenceSubLabel}>
            {confluenceSubLabel}
          </p>
        </div>
      </div>

      {/* Top 5 shadcn-pattern Line trajectory chart + MiniL10 */}
      <div className="navy-inset mt-1 space-y-1.5 rounded-xl p-2 sm:mt-2 sm:space-y-2 sm:p-3">
        <TopFiveLineChart
          isSkip={isSkip}
          accentTone={isPick ? 'lime' : 'teal'}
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
            signal.sport === 'NHL' && signal.market === 'spreads'
              ? signal.side_market_line
              : null
          }
          openingOdds={signal.side_opening_odds ?? null}
          currentOdds={signal.side_odds}
        />
        {/* Empty L10 teaser is desktop-only so the Seguir CTA clears the 360px bottom nav */}
        <div
          className={`border-t border-white/[0.08] pt-1.5 sm:pt-2 ${hasL10 ? '' : 'hidden sm:block'}`}
        >
          <MiniL10Bars signal={signal} compact />
        </div>
      </div>

      {/* Single non-redundant context/market insight (only when RLM/Sharp/Injury exists) */}
      {contextProof && (
        <p className="mt-1 flex items-start gap-1.5 text-caption sm:mt-2 leading-snug text-[#CBD5E1]">
          {contextProof.kind === 'market' ? (
            <TrendingUp
              className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#A78BFA]"
              aria-hidden="true"
            />
          ) : (
            <ShieldCheck
              className="mt-0.5 h-3.5 w-3.5 shrink-0 text-teal-300"
              aria-hidden="true"
            />
          )}
          <span className="min-w-0 line-clamp-2">{contextProof.text}</span>
        </p>
      )}

      {/* Free-entry unit input (Kelly default) + Seguir CTA + Utility Actions */}
      <div className="mt-1 space-y-1.5 sm:mt-2.5 sm:space-y-2">
        {/* Units input shares the Seguir row so the CTA clears the 360px bottom nav */}
        <div className="flex items-stretch gap-1.5">
          <div className="relative w-[84px] shrink-0">
            <label
              htmlFor={inputId}
              className="pointer-events-none absolute top-1.5 left-2 text-caption leading-none font-semibold text-[#8B9BB8]"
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
              className="num h-[48px] w-full rounded-xl sm:h-[44px] border border-white/[0.14] bg-[#090A0D]/75 pt-3.5 pr-5 pl-2 text-left text-base leading-none font-bold text-[#F8FAFC] focus:border-[#C8F135]/60 sm:text-small"
            />
            <span
              aria-hidden="true"
              className="num pointer-events-none absolute right-2 bottom-2 text-caption font-semibold text-[#8B9BB8]"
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
            className={`btn-overshoot mi-thumb-cta mono-nums inline-flex min-h-[44px] min-w-0 flex-1 items-center justify-center gap-1.5 rounded-xl px-3 py-1 text-small sm:px-3.5 sm:py-2 font-bold transition-colors ${
              isPoppingFollow ? 'btn-overshoot-pop' : ''
            } ${
              isTracked
                ? 'border border-[#C8F135]/60 bg-[#C8F135]/15 text-[#C8F135]'
                : isLeadPick
                  ? 'cta-close-shadow bg-[#C8F135] text-[#080C18] hover:opacity-90'
                  : 'top5-cta-secondary'
            }`}
          >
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
            {/* Mobile: MXN amount drops to a 2nd line inside the 44px CTA instead of truncating */}
            <span className="flex min-w-0 flex-col items-center leading-tight sm:flex-row sm:gap-1">
              <span className="whitespace-nowrap">
                {followButtonLabel(signal, isTracked)} · {stakeStr}
              </span>
              {stakeMxnPreview > 0 && (
                <span className="text-caption font-semibold whitespace-nowrap opacity-85 sm:text-small sm:font-bold sm:opacity-100">
                  ({formatMxn(stakeMxnPreview)})
                </span>
              )}
            </span>
          </button>
        </div>

        {!staticRender && differsFromKelly && (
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
          <div data-share-exclude="true" className="flex items-center gap-1.5">
            {utilityActions}
          </div>
        )}
      </div>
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
        className={`elevated-card relative flex flex-col justify-between overflow-hidden rounded-2xl px-3.5 pt-3 pb-3.5 sm:p-4 ${
          isLeadPick
            ? 'elevated-card-close ring-1 ring-[#C8F135]/35'
            : isPick
              ? 'ring-1 ring-[#C8F135]/30'
              : ''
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
        className={`top5-slide elevated-card elevated-card-lift relative flex flex-col justify-between overflow-hidden rounded-2xl px-3.5 pt-3 pb-3.5 sm:p-4 ${
          isLeadPick
            ? 'elevated-card-close hero-spotlight-card ring-1 ring-[#C8F135]/35'
            : isPick
              ? 'ring-1 ring-[#C8F135]/30'
              : ''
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
      className={`top5-slide elevated-card elevated-card-lift relative flex flex-col justify-between overflow-hidden rounded-2xl px-3.5 pt-3 pb-3.5 sm:p-4 ${
        isPick ? 'ring-1 ring-[#C8F135]/28' : ''
      }`}
    >
      {cardContent}
    </article>
  );
}
