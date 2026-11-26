import { useEffect, useRef, useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { Bookmark, BookmarkCheck, CheckCircle2, X } from 'lucide-react';
import type { ActiveSignal, ActiveSignalsResponse, ClvValidationResponse, SportFilter } from '../types';
import { formatGameSchedule } from '../utils/timeFormat';
import { getTeamBranding } from '../utils/teamLogos';
import { pickStorageId } from '../utils/trackedPicks';
import { LineAxis } from './LineAxis';
import { PillarDots } from './PillarDots';
import { ShareSignalButton } from './ShareSignalButton';
import { MatchupLogos, TeamLogo } from './TeamLogo';

interface HeroMetricsProps {
  clv: ClvValidationResponse | null;
  active: ActiveSignalsResponse | null;
  sportFilter: SportFilter;
  nowMs: number;
  trackedIds: Set<string>;
  onToggleTrack: (signal: ActiveSignal) => void;
}

const WELCOME_STORAGE_KEY = 'edge_quant_welcome_dismissed_v2';

function formatStakeUnits(units: number): string {
  return units % 1 === 0 ? `${units.toFixed(1)}u` : `${units}u`;
}

export function HeroMetrics({
  clv,
  active,
  sportFilter,
  nowMs,
  trackedIds,
  onToggleTrack,
}: HeroMetricsProps) {
  const [welcomeDismissed, setWelcomeDismissed] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    try {
      return window.localStorage.getItem(WELCOME_STORAGE_KEY) === '1';
    } catch {
      return false;
    }
  });

  const prefersReducedMotion = useReducedMotion();
  const heroCardRef = useRef<HTMLElement>(null);
  const heroRectRef = useRef<DOMRect | null>(null);

  useEffect(() => {
    const el = heroCardRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const updateRect = () => {
      heroRectRef.current = el.getBoundingClientRect();
    };
    updateRect();
    const ro = new ResizeObserver(updateRect);
    ro.observe(el);
    window.addEventListener('scroll', updateRect, { passive: true });
    return () => {
      ro.disconnect();
      window.removeEventListener('scroll', updateRect);
    };
  }, [active]);

  const handleHeroPointerMove = (e: React.PointerEvent<HTMLElement>) => {
    if (e.pointerType !== 'mouse') return;
    const el = heroCardRef.current;
    if (!el) return;
    const rect = heroRectRef.current ?? el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = ((e.clientX - rect.left) / rect.width) * 100;
    const y = ((e.clientY - rect.top) / rect.height) * 100;
    el.style.setProperty('--mouse-x', `${x.toFixed(1)}%`);
    el.style.setProperty('--mouse-y', `${y.toFixed(1)}%`);
  };

  const handleDismissWelcome = () => {
    setWelcomeDismissed(true);
    try {
      window.localStorage.setItem(WELCOME_STORAGE_KEY, '1');
    } catch {
      // Ignore storage errors
    }
  };

  const bucket =
    sportFilter === 'NFL'
      ? clv?.by_sport.NFL
      : sportFilter === 'NBA'
        ? clv?.by_sport.NBA
        : clv?.overall;

  const winRate = bucket?.win_rate_pct ?? 0;
  const roi = bucket?.roi_pct ?? 0;
  const posClvPct = bucket?.positive_clv_pct ?? 0;
  const sampleCount = bucket?.count ?? 0;

  const signals = active?.signals ?? [];
  const topPick = signals.find((s) => !s.injury_shock && s.verdict === 'PICK') ?? null;
  const topValor = signals.find((s) => !s.injury_shock && s.verdict === 'MAYBE') ?? null;

  const pickCount = active?.summary.pick_count ?? 0;
  const maybeCount = active?.summary.maybe_count ?? 0;

  return (
    <section aria-label="Resumen del día" className="space-y-3 pt-3 pb-3 sm:pt-5 sm:pb-4">
      {/* First-visit dismissible marketing banner (remembered in localStorage) */}
      {!welcomeDismissed && (
        <div
          role="region"
          aria-label="Bienvenida"
          className="flex items-start justify-between gap-3 rounded-2xl border border-white/[0.10] bg-[#12141A]/90 px-3.5 py-2.5 text-xs text-[#D1D5DB] sm:items-center sm:px-4"
        >
          <p className="leading-snug">
            <strong className="text-[#F3F4F6]">EDGE.QUANT</strong> compara el nivel real de cada equipo,
            bajas confirmadas y dinero profesional para detectar líneas mal ajustadas antes del cierre.
          </p>
          <button
            type="button"
            onClick={handleDismissWelcome}
            aria-label="Cerrar mensaje de bienvenida"
            className="inline-flex min-h-[44px] shrink-0 items-center gap-1 rounded-full border border-white/[0.14] bg-white/[0.05] px-3.5 py-2 text-xs font-medium text-[#E5E7EB] transition-colors hover:border-[#C8F135]/50 hover:text-[#C8F135]"
          >
            <span>Entendido</span>
            <X className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      )}

      {/* 1. Compact one-line KPI bar (with n=sampleCount) */}
      <div
        aria-label="Métricas históricas auditadas"
        className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 rounded-2xl border border-white/[0.08] bg-[#12141A]/85 px-3.5 py-1.5 text-xs sm:px-4"
      >
        <div className="mono-nums flex flex-wrap items-center gap-x-3 gap-y-1">
          <span>
            <span className="text-[#9CA3AF]">Acierto </span>
            <strong className={winRate > 52.4 ? 'text-teal-300' : 'text-[#F3F4F6]'}>
              {winRate.toFixed(1)}%
            </strong>
          </span>
          <span className="text-white/20" aria-hidden="true">·</span>
          <span>
            <span className="text-[#9CA3AF]">Retorno </span>
            <strong className={roi > 0 ? 'text-teal-300' : roi < 0 ? 'text-rose-400' : 'text-[#F3F4F6]'}>
              {roi >= 0 ? `+${roi.toFixed(1)}%` : `${roi.toFixed(1)}%`}
            </strong>
          </span>
          <span className="text-white/20" aria-hidden="true">·</span>
          <span>
            <span className="text-[#9CA3AF]">CLV+ </span>
            <strong className={posClvPct >= 55 ? 'text-teal-300' : 'text-[#F3F4F6]'}>
              {posClvPct.toFixed(1)}%
            </strong>
          </span>
          <span className="text-white/20" aria-hidden="true">·</span>
          <span className="font-semibold text-[#D1D5DB]">n={sampleCount}</span>
        </div>

        <a
          href="#clv-audit-heading"
          className="inline-flex min-h-[44px] items-center text-xs font-medium text-[#C8F135] underline-offset-4 hover:underline"
        >
          Ver auditoría
        </a>
      </div>

      {/* 2. Featured Pick Spotlight with visual 3-marker LineAxis (or honest empty state when 0 PICKs today) */}
      {topPick ? (() => {
        const sched = formatGameSchedule(topPick.commence_time, nowMs);
        const stakeStr = topPick.stake_units > 0 ? formatStakeUnits(topPick.stake_units) : '0.5u';
        const isTracked = trackedIds.has(pickStorageId(topPick));
        const openingLine =
          topPick.sides?.find((s) => s.key === topPick.side_key)?.opening_line ??
          (topPick.side_key === 'away' ? -topPick.opening_line : topPick.opening_line);
        const awayColor = getTeamBranding(topPick.sport, topPick.away_team)?.color ?? '#38BDF8';
        const homeColor = getTeamBranding(topPick.sport, topPick.home_team)?.color ?? '#C8F135';
        return (
          <article
            ref={heroCardRef}
            onPointerMove={handleHeroPointerMove}
            className="hero-spotlight-card elevated-card overflow-hidden rounded-2xl p-3.5 ring-1 ring-[#C8F135]/30 sm:p-5"
          >
            {/* Subtle dual-team ambient glow (away left, home right — non-interactive) */}
            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-0 -z-10 opacity-90"
              style={{
                backgroundImage: `radial-gradient(ellipse 52% 65% at 6% 0%, ${awayColor}26, transparent 70%), radial-gradient(ellipse 52% 65% at 94% 0%, ${homeColor}26, transparent 70%)`,
              }}
            />
            <div className="hero-spotlight-ring" aria-hidden="true" />
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="rounded-full bg-[#C8F135] px-2.5 py-0.5 text-xs font-bold text-[#090A0D]">
                  Pick destacado
                </span>
                <PillarDots
                  pillars={topPick.confluence_pillars}
                  score={topPick.confluence_score}
                  compact
                />
                <span className="mono-nums text-xs text-[#9CA3AF]">
                  {pickCount} {pickCount === 1 ? 'pick' : 'picks'} · {maybeCount} valor hoy
                </span>
              </div>
              <time
                dateTime={topPick.commence_time}
                className={`mono-nums text-xs ${
                  sched.isLive ? 'font-semibold text-amber-200' : 'text-[#D1D5DB]'
                }`}
              >
                {sched.fullLabel}
              </time>
            </div>

            <div className="mt-2.5 flex flex-wrap items-center justify-between gap-3">
              <div className="flex min-w-0 items-center gap-2.5">
                {topPick.market === 'spreads' ? (
                  <TeamLogo
                    sport={topPick.sport}
                    team={topPick.recommended_team}
                    size={32}
                    framed
                  />
                ) : (
                  <MatchupLogos
                    sport={topPick.sport}
                    awayTeam={topPick.away_team}
                    homeTeam={topPick.home_team}
                    size={28}
                  />
                )}
                <div className="min-w-0">
                  <h2 className="text-lg leading-tight font-bold text-[#F3F4F6] sm:text-xl">
                    {topPick.recommended_side}
                  </h2>
                  <p className="text-xs text-[#9CA3AF]">
                    {topPick.sport} · {topPick.away_team} @ {topPick.home_team}
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2.5 sm:gap-3">
                <div className="mono-nums text-right">
                  <p className="text-xl leading-tight font-bold text-teal-300 sm:text-2xl">
                    {topPick.stat_edge >= 0 ? `+${topPick.stat_edge.toFixed(1)}` : topPick.stat_edge.toFixed(1)} pts
                  </p>
                  <p className="text-sm font-bold text-[#F3F4F6]">Stake {stakeStr}</p>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => onToggleTrack(topPick)}
                    aria-pressed={isTracked}
                    className={`inline-flex min-h-[44px] items-center gap-1.5 rounded-full px-4 py-2 text-xs font-bold transition-colors ${
                      isTracked
                        ? 'border border-[#C8F135]/60 bg-[#C8F135]/15 text-[#C8F135]'
                        : 'bg-[#C8F135] text-[#090A0D] hover:opacity-90'
                    }`}
                  >
                    <motion.span
                      key={isTracked ? 'tracked' : 'untracked'}
                      initial={prefersReducedMotion ? false : { scale: 0.75 }}
                      animate={{ scale: 1 }}
                      transition={
                        prefersReducedMotion
                          ? { duration: 0 }
                          : { type: 'spring', stiffness: 460, damping: 22 }
                      }
                      className="inline-flex items-center"
                    >
                      {isTracked ? (
                        <BookmarkCheck className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                      ) : (
                        <Bookmark className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                      )}
                    </motion.span>
                    <span>{isTracked ? 'Siguiendo' : 'Seguir pick'}</span>
                  </button>
                  <ShareSignalButton signal={topPick} compact />
                </div>
              </div>
            </div>

            {/* Signature visual gap axis in Hero */}
            <div className="mt-3 border-t border-white/[0.08] pt-2.5">
              <LineAxis
                compact
                openingLine={openingLine}
                currentLine={topPick.side_market_line}
                modelLine={topPick.side_fair_line}
                edgePts={topPick.stat_edge}
                bookmaker={topPick.bookmaker}
                market={topPick.market}
                sideLabel={topPick.recommended_side}
              />
            </div>
          </article>
        );
      })() : (
        <article className="elevated-card rounded-2xl p-4 sm:p-5">
          <p className="text-base font-bold text-[#F3F4F6]">
            Hoy no hay pick. No apostar también es resultado.
          </p>
          {topValor ? (() => {
            const sched = formatGameSchedule(topValor.commence_time, nowMs);
            const stakeStr = topValor.stake_units > 0 ? formatStakeUnits(topValor.stake_units) : '0.5u';
            const valorOpening =
              topValor.sides?.find((s) => s.key === topValor.side_key)?.opening_line ??
              (topValor.side_key === 'away' ? -topValor.opening_line : topValor.opening_line);
            return (
              <div className="mt-3 space-y-3 border-t border-white/[0.08] pt-3">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex min-w-0 items-center gap-2.5">
                    {topValor.market === 'spreads' ? (
                      <TeamLogo
                        sport={topValor.sport}
                        team={topValor.recommended_team}
                        size={26}
                        framed
                      />
                    ) : (
                      <MatchupLogos
                        sport={topValor.sport}
                        awayTeam={topValor.away_team}
                        homeTeam={topValor.home_team}
                        size={26}
                      />
                    )}
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="rounded-full border border-amber-300/45 bg-amber-400/14 px-2 py-0.5 text-xs font-semibold text-amber-200">
                          Siguiente valor
                        </span>
                        <PillarDots
                          pillars={topValor.confluence_pillars}
                          score={topValor.confluence_score}
                          compact
                        />
                      </div>
                      <p className="mt-1 text-sm font-bold text-[#F3F4F6]">
                        {topValor.recommended_side}
                      </p>
                      <p className="text-xs text-[#9CA3AF]">
                        {topValor.sport} · {topValor.away_team} @ {topValor.home_team}
                      </p>
                      <p className="mono-nums text-xs text-[#9CA3AF]">{sched.fullLabel}</p>
                    </div>
                  </div>
                  <div className="flex items-center gap-2.5">
                    <div className="mono-nums text-right">
                      <p className="text-lg font-bold text-teal-300">
                        {topValor.stat_edge >= 0 ? `+${topValor.stat_edge.toFixed(1)}` : topValor.stat_edge.toFixed(1)} pts
                      </p>
                      <p className="text-xs font-bold text-[#F3F4F6]">Stake {stakeStr}</p>
                    </div>
                    <ShareSignalButton signal={topValor} compact />
                  </div>
                </div>
                <LineAxis
                  compact
                  openingLine={valorOpening}
                  currentLine={topValor.side_market_line}
                  modelLine={topValor.side_fair_line}
                  edgePts={topValor.stat_edge}
                  bookmaker={topValor.bookmaker}
                  market={topValor.market}
                  sideLabel={topValor.recommended_side}
                />
              </div>
            );
          })() : (
            <p className="mt-1.5 text-xs text-[#9CA3AF]">
              Tampoco hay jugadas de valor disponibles en este filtro por ahora.
            </p>
          )}
        </article>
      )}
    </section>
  );
}

interface HowItWorksSectionProps {
  clv: ClvValidationResponse | null;
  sportFilter: SportFilter;
}

/**
 * Collapsed "¿Cómo funciona?" section placed at the bottom of the page after Audit.
 */
export function HowItWorksSection({ clv, sportFilter }: HowItWorksSectionProps) {
  const bucket =
    sportFilter === 'NFL'
      ? clv?.by_sport.NFL
      : sportFilter === 'NBA'
        ? clv?.by_sport.NBA
        : clv?.overall;
  const statsOnly = clv?.breakdown.stats_only;
  const statsMarket = clv?.breakdown.stats_plus_market;

  return (
    <section aria-label="Cómo funciona" className="mt-10">
      <details className="clv-guide-details elevated-card rounded-2xl px-4 py-2 sm:px-5 sm:py-3">
        <summary className="min-h-[44px] text-sm font-semibold text-[#F3F4F6] select-none hover:text-[#C8F135]">
          ¿Cómo funciona EDGE.QUANT?
        </summary>
        <div className="mt-3 space-y-4 border-t border-white/[0.08] pt-4 text-xs leading-relaxed text-[#D1D5DB]">
          <ul className="grid grid-cols-1 gap-3 md:grid-cols-3">
            <li className="flex items-start gap-2">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-teal-400" aria-hidden="true" />
              <span>
                <strong className="text-[#F3F4F6]">1. Modelo y edge (pts):</strong> estima el spread y total justos con métricas ajustadas por rival, descanso y bajas, y mide la ventaja en puntos frente al momio actual.
              </span>
            </li>
            <li className="flex items-start gap-2">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#A78BFA]" aria-hidden="true" />
              <span>
                <strong className="text-[#F3F4F6]">2. Dinero profesional:</strong> cruza discrepancias sharp (≥55% dinero con ≤50% tickets) y movimiento inverso de línea (RLM).
              </span>
            </li>
            <li className="flex items-start gap-2">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-teal-400" aria-hidden="true" />
              <span>
                <strong className="text-[#F3F4F6]">3. Selección disciplinada:</strong> clasifica en Pick (2–3 pilares), Valor (1 pilar estadístico) o Skip cuando no hay ventaja clara.
              </span>
            </li>
          </ul>

          <div className="grid grid-cols-1 gap-3 border-t border-white/[0.08] pt-3 sm:grid-cols-2">
            <div>
              <div className="flex items-center justify-between">
                <span className="text-[#9CA3AF]">
                  Stats + RLM / Sharp (n={statsMarket?.count ?? 0})
                </span>
                <span className="mono-nums font-semibold text-teal-300">
                  {statsMarket
                    ? `${statsMarket.avg_clv_points >= 0 ? '+' : ''}${statsMarket.avg_clv_points.toFixed(2)} pts · ${statsMarket.positive_clv_pct.toFixed(0)}% CLV+`
                    : '—'}
                </span>
              </div>
              <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]">
                <div
                  className="h-full rounded-full bg-teal-400"
                  style={{
                    width: `${Math.min(100, Math.max(8, statsMarket?.positive_clv_pct ?? 0))}%`,
                  }}
                />
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between">
                <span className="text-[#9CA3AF]">
                  Solo estadísticas (n={statsOnly?.count ?? 0})
                </span>
                <span className="mono-nums font-medium text-[#F3F4F6]">
                  {statsOnly
                    ? `${statsOnly.avg_clv_points >= 0 ? '+' : ''}${statsOnly.avg_clv_points.toFixed(2)} pts · ${statsOnly.positive_clv_pct.toFixed(0)}% CLV+`
                    : '—'}
                </span>
              </div>
              <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]">
                <div
                  className="h-full rounded-full bg-[#9CA3AF]"
                  style={{
                    width: `${Math.min(100, Math.max(8, statsOnly?.positive_clv_pct ?? 0))}%`,
                  }}
                />
              </div>
            </div>
          </div>

          {bucket && bucket.count > 0 && bucket.mae_vs_closing !== undefined && (
            <p className="mono-nums border-t border-white/[0.08] pt-2.5 text-xs text-[#9CA3AF]">
              Error medio (MAE, n={bucket.count}): apertura {bucket.mae_vs_opening?.toFixed(2)} → cierre{' '}
              <strong className="text-[#F3F4F6]">{bucket.mae_vs_closing.toFixed(2)} pts</strong>
            </p>
          )}
        </div>
      </details>
    </section>
  );
}
