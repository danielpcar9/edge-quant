import { useEffect, useId, useRef, useState } from 'react';
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import {
  AlertCircle,
  Ban,
  Check,
  CheckCircle2,
  ChevronDown,
  Clock,
  Flame,
  Info,
  Loader2,
  Share2,
  Shield,
  ShieldAlert,
  Stethoscope,
  TrendingUp,
} from 'lucide-react';
import type { ActiveSignal, OddsHistoryResponse } from '../types';
import { LineSparkline } from './LineSparkline';
import { MoneySplitBar } from './MoneySplitBar';
import { PillarDots } from './PillarDots';
import { TeamLogo } from './TeamLogo';
import { fetchStaticGameHistory } from '../utils/staticFallback';
import { shareOrDownloadSignalCard } from '../utils/shareSignalCard';
import { getTeamBranding } from '../utils/teamLogos';
import { formatGameSchedule, formatVerifiedAgo } from '../utils/timeFormat';

interface SignalCardProps {
  signal: ActiveSignal;
  apiBaseUrl: string;
  staticMode?: boolean;
  nowMs: number;
  lastUpdatedAt?: string | null;
}

const SPRING = { type: 'spring' as const, stiffness: 300, damping: 30 };

function formatSpread(val: number): string {
  return val > 0 ? `+${val.toFixed(1)}` : val.toFixed(1);
}

function formatStakeUnits(units: number): string {
  return units % 1 === 0 ? `${units.toFixed(1)}u` : `${units}u`;
}

/** Standard normal CDF via Abramowitz & Stegun erf approximation (error < 1.5e-7). */
function normalCdf(z: number): number {
  const sign = z < 0 ? -1 : 1;
  const x = Math.abs(z) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * x);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t) *
      Math.exp(-x * x);
  return 0.5 * (1 + sign * y);
}

/** Parse American (-110, +105) or Decimal (1.91, 2.05) odds into net profit multiplier `b`. */
function parseOddsToProfitMultiplier(raw: string): { b: number; impliedPct: number } | null {
  const cleaned = raw.trim();
  if (!cleaned) return null;
  const val = Number(cleaned);
  if (!Number.isFinite(val)) return null;

  let b: number;
  if (val >= 1.01 && val <= 25 && !cleaned.startsWith('+') && !cleaned.startsWith('-')) {
    // Decimal odds (common on Novibet / Playdoit MX, e.g. 1.91)
    b = val - 1;
  } else if (val <= -100) {
    // American favorite (e.g. -110)
    b = 100 / Math.abs(val);
  } else if (val >= 100) {
    // American underdog (e.g. +105)
    b = val / 100;
  } else {
    return null;
  }
  return { b, impliedPct: (1 / (1 + b)) * 100 };
}

export function SignalCard({
  signal,
  apiBaseUrl,
  staticMode = false,
  nowMs,
  lastUpdatedAt = null,
}: SignalCardProps) {
  const [expanded, setExpanded] = useState(false);
  const [showPillarInfo, setShowPillarInfo] = useState(false);
  const [shareState, setShareState] = useState<'idle' | 'generating' | 'shared' | 'downloaded' | 'error'>('idle');
  const shareTimerRef = useRef<number | null>(null);
  const [historyData, setHistoryData] = useState<OddsHistoryResponse | null>(null);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const isTotals = signal.market === 'totals';
  const formatLine = (val: number) => (isTotals ? val.toFixed(1) : formatSpread(val));

  const [myBook, setMyBook] = useState<'Novibet' | 'Playdoit' | 'Draftea'>('Novibet');
  const [calcSideIdx, setCalcSideIdx] = useState<number>(0);
  const activeCalcSide = signal.sides?.[calcSideIdx] ?? null;
  const [myLineInput, setMyLineInput] = useState<string>(
    isTotals
      ? signal.side_market_line.toFixed(1)
      : signal.side_market_line > 0
        ? `+${signal.side_market_line.toFixed(1)}`
        : signal.side_market_line.toFixed(1)
  );
  const [myOddsInput, setMyOddsInput] = useState<string>(
    signal.side_odds > 0 ? `+${Math.round(signal.side_odds)}` : `${Math.round(signal.side_odds || -110)}`
  );

  const handleSelectCalcSide = (idx: number) => {
    setCalcSideIdx(idx);
    const s = signal.sides?.[idx];
    if (s) {
      setMyLineInput(
        isTotals ? s.market_line.toFixed(1) : s.market_line > 0 ? `+${s.market_line.toFixed(1)}` : s.market_line.toFixed(1)
      );
      setMyOddsInput(s.odds > 0 ? `+${Math.round(s.odds)}` : `${Math.round(s.odds || -110)}`);
    }
  };
  const toggleNumericSign = (raw: string): string => {
    const trimmed = raw.trim();
    if (!trimmed) return '-';
    if (trimmed.startsWith('-')) return `+${trimmed.slice(1)}`;
    if (trimmed.startsWith('+')) return `-${trimmed.slice(1)}`;
    return `-${trimmed}`;
  };

  const panelId = useId();
  const pillarInfoId = useId();
  const calcHeadingId = useId();
  const bookSelectId = useId();
  const lineInputId = useId();
  const oddsInputId = useId();
  const oddsHelpId = useId();
  const prefersReducedMotion = useReducedMotion();

  const isTier1 = signal.tier === 1 && !signal.injury_shock;
  const hasInjuryFlag = signal.home_injury_flag || signal.away_injury_flag;
  const keyInjuriesCount =
    signal.home_injuries.filter((i) => i.impact_points >= 0.55).length +
    signal.away_injuries.filter((i) => i.impact_points >= 0.55).length;

  const isPrimarySide = signal.side_key === 'home' || signal.side_key === 'over';
  const sideBets = isPrimarySide ? signal.home_bets_pct : signal.away_bets_pct;
  const sideMoney = isPrimarySide ? signal.home_money_pct : signal.away_money_pct;
  const oppBets = isPrimarySide ? signal.away_bets_pct : signal.home_bets_pct;
  const oppMoney = isPrimarySide ? signal.away_money_pct : signal.home_money_pct;
  const opponentTeam = isTotals
    ? signal.side_key === 'over'
      ? 'UNDER'
      : 'OVER'
    : signal.side_key === 'home'
      ? signal.away_team
      : signal.home_team;

  const sideLabelFromKey = (key: string | null) => {
    if (!key) return null;
    if (key === 'over') return 'OVER';
    if (key === 'under') return 'UNDER';
    if (key === 'home') return signal.home_team.split(' ').slice(-1)[0];
    return signal.away_team.split(' ').slice(-1)[0];
  };

  const rlmTeam = sideLabelFromKey(signal.rlm_side);
  const sharpTeam = sideLabelFromKey(signal.sharp_side);

  const rlmConfirms = signal.rlm_detected && signal.rlm_side === signal.side_key;
  const sharpConfirms = signal.sharp_money_detected && signal.sharp_side === signal.side_key;
  const rlmOpposes = signal.rlm_detected && signal.rlm_side !== null && signal.rlm_side !== signal.side_key;
  const sharpOpposes = signal.sharp_money_detected && signal.sharp_side !== null && signal.sharp_side !== signal.side_key;
  const schedule = formatGameSchedule(signal.commence_time, nowMs);
  const verifiedLabel = formatVerifiedAgo(lastUpdatedAt, nowMs);
  const awayAbbr = getTeamBranding(signal.sport, signal.away_team)?.abbr ?? signal.away_team.slice(0, 3).toUpperCase();
  const homeAbbr = getTeamBranding(signal.sport, signal.home_team)?.abbr ?? signal.home_team.slice(0, 3).toUpperCase();
  const awayKeyInjuries = signal.away_injuries.filter((i) => i.impact_points >= 0.55);
  const homeKeyInjuries = signal.home_injuries.filter((i) => i.impact_points >= 0.55);
  const stakeText = signal.stake_units > 0 ? formatStakeUnits(signal.stake_units) : null;
  const kellyNote =
    signal.verdict === 'SKIP' || signal.stake_units <= 0
      ? null
      : signal.kelly_units > signal.stake_units + 0.005
        ? `¼ Kelly = ${signal.kelly_units.toFixed(2)}u, tope aplicado ${stakeText}`
        : signal.kelly_units > 0
          ? `¼ Kelly = ${signal.kelly_units.toFixed(2)}u`
          : null;

  useEffect(() => {
    return () => {
      if (shareTimerRef.current !== null) {
        window.clearTimeout(shareTimerRef.current);
      }
    };
  }, []);

  const handleShareCard = async () => {
    if (shareState === 'generating') return;
    if (shareTimerRef.current !== null) {
      window.clearTimeout(shareTimerRef.current);
      shareTimerRef.current = null;
    }
    setShareState('generating');
    try {
      const outcome = await shareOrDownloadSignalCard(signal);
      if (outcome === 'cancelled') {
        setShareState('idle');
        return;
      }
      setShareState(outcome === 'shared' ? 'shared' : 'downloaded');
      shareTimerRef.current = window.setTimeout(() => {
        setShareState('idle');
      }, 2200);
    } catch {
      setShareState('error');
      shareTimerRef.current = window.setTimeout(() => {
        setShareState('idle');
      }, 2200);
    }
  };

  const handleToggle = async () => {
    const next = !expanded;
    setExpanded(next);
    if (next && !historyData && !loadingHistory) {
      setLoadingHistory(true);
      try {
        if (staticMode) {
          const staticHist = await fetchStaticGameHistory(signal.market, signal.game_id);
          if (staticHist) setHistoryData(staticHist);
          return;
        }
        const resp = await fetch(
          `${apiBaseUrl}/api/odds/history/${encodeURIComponent(signal.game_id)}?market=${signal.market}`
        );
        const isJson = (resp.headers.get('content-type') ?? '').includes('application/json');
        if (resp.ok && isJson) {
          const json: OddsHistoryResponse = await resp.json();
          setHistoryData(json);
        } else {
          const staticHist = await fetchStaticGameHistory(signal.market, signal.game_id);
          if (staticHist) setHistoryData(staticHist);
        }
      } catch {
        const staticHist = await fetchStaticGameHistory(signal.market, signal.game_id);
        if (staticHist) setHistoryData(staticHist);
      } finally {
        setLoadingHistory(false);
      }
    }
  };

  return (
    <motion.article
      layout={!prefersReducedMotion}
      variants={{
        hidden: { opacity: 0, y: prefersReducedMotion ? 0 : 18 },
        visible: { opacity: 1, y: 0, transition: SPRING },
      }}
      className={`signal-card elevated-card elevated-card-interactive relative flex flex-col justify-between rounded-2xl p-4 sm:rounded-3xl sm:p-6 ${
        isTier1 ? 'ring-1 ring-[#C8F135]/28' : ''
      } ${signal.injury_shock ? 'opacity-85' : ''}`}
    >
      {/* Top accent hairline for Tier 1 */}
      {isTier1 && (
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-x-8 top-0 h-[1.5px] bg-gradient-to-r from-transparent via-[#C8F135]/75 to-transparent"
        />
      )}

      {/* Header row: Sport + Full Date/Countdown + Verdict & 3 Pillar Dots */}
      <header className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5 sm:gap-2">
            <span className="mono-nums rounded-lg border border-white/15 bg-white/[0.04] px-2.5 py-1 text-xs font-semibold text-[#F3F4F6]">
              {signal.sport}
            </span>
            <time
              dateTime={signal.commence_time}
              className={`mono-nums inline-flex items-center gap-1.5 text-xs ${
                schedule.isLive ? 'font-semibold text-amber-200' : 'text-[#D1D5DB]'
              }`}
            >
              <Clock className="h-3.5 w-3.5 text-[#9CA3AF]" aria-hidden="true" />
              {schedule.fullLabel}
            </time>
            {signal.sport === 'NBA' && (signal.home_rest_days === 0 || signal.away_rest_days === 0) && (
              <span className="mono-nums rounded-md bg-white/[0.06] px-2 py-0.5 text-xs font-medium text-[#E5E7EB]">
                B2B {signal.away_rest_days === 0 ? 'visita' : 'local'}
                {signal.travel_adjustment > 0 ? ' + viaje' : ''}
              </span>
            )}
            {signal.is_neutral && (
              <span className="mono-nums rounded-md border border-sky-400/35 bg-sky-400/12 px-2 py-0.5 text-xs font-semibold text-sky-200">
                Sede neutral
              </span>
            )}
            {signal.weather_total_adjustment < 0 && (
              <span className="mono-nums rounded-md border border-cyan-400/35 bg-cyan-400/12 px-2 py-0.5 text-xs font-semibold text-cyan-200">
                Clima {signal.weather_total_adjustment.toFixed(1)} pts
              </span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {signal.verdict === 'PICK' && (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-[#C8F135] px-3 py-1 text-xs font-bold text-[#090A0D]">
                <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                Pick
              </span>
            )}
            {signal.verdict === 'MAYBE' && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-300/45 bg-amber-400/14 px-3 py-1 text-xs font-bold text-amber-200">
                <AlertCircle className="h-3.5 w-3.5" aria-hidden="true" />
                Valor
              </span>
            )}
            {signal.verdict === 'SKIP' && (
              <span className="inline-flex items-center gap-1 rounded-full border border-white/15 bg-white/[0.04] px-2.5 py-1 text-xs font-semibold text-[#D1D5DB]">
                <Ban className="h-3.5 w-3.5" aria-hidden="true" />
                Skip
              </span>
            )}

            <PillarDots pillars={signal.confluence_pillars} score={signal.confluence_score} />

            {signal.injury_shock && (
              <span className="inline-flex items-center gap-1 rounded-full border border-amber-400/35 bg-amber-400/12 px-2.5 py-1 text-xs font-semibold text-amber-200">
                <ShieldAlert className="h-3.5 w-3.5" aria-hidden="true" />
                Bloqueada · injury shock
              </span>
            )}

            {rlmConfirms && !signal.injury_shock && (
              <span className="inline-flex items-center gap-1 rounded-full border border-emerald-400/40 bg-emerald-500/12 px-2.5 py-1 text-xs font-semibold text-emerald-300">
                <TrendingUp className="h-3.5 w-3.5" aria-hidden="true" />
                RLM · {rlmTeam}
              </span>
            )}

            {rlmOpposes && !signal.injury_shock && (
              <span className="inline-flex items-center gap-1 rounded-full border border-rose-400/35 bg-rose-500/12 px-2.5 py-1 text-xs font-semibold text-rose-200">
                <TrendingUp className="h-3.5 w-3.5" aria-hidden="true" />
                RLM en contra · {rlmTeam}
              </span>
            )}

            {sharpConfirms && !signal.injury_shock && (
              <span className="inline-flex items-center gap-1 rounded-full border border-[#8B5CF6]/50 bg-[#8B5CF6]/18 px-2.5 py-1 text-xs font-semibold text-[#C4B5FD]">
                <Flame className="h-3.5 w-3.5 text-[#A78BFA]" aria-hidden="true" />
                Sharp · {sharpTeam}
              </span>
            )}

            {sharpOpposes && !signal.injury_shock && (
              <span className="inline-flex items-center gap-1 rounded-full border border-rose-400/35 bg-rose-500/12 px-2.5 py-1 text-xs font-semibold text-rose-200">
                <Flame className="h-3.5 w-3.5 text-rose-300" aria-hidden="true" />
                Sharp en contra · {sharpTeam}
              </span>
            )}

            {hasInjuryFlag && (
              <span className="inline-flex items-center gap-1 rounded-full border border-rose-400/35 bg-rose-500/12 px-2.5 py-1 text-xs font-semibold text-rose-200">
                <Stethoscope className="h-3.5 w-3.5" aria-hidden="true" />
                Bajas{keyInjuriesCount > 0 ? ` · ${keyInjuriesCount}` : ''}
              </span>
            )}
          </div>
      </header>

      {/* Size-aware main body: 1-col stacked in grid/mobile, 3-col horizontal row when >= 720px */}
      <div className="signal-card-body mt-4">
        {/* Column 1: Matchup, Primary Pick, Primary Edge + Single Stake, Secondary Model Estimates */}
        <div className="signal-card-col">
          <div>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="inline-flex flex-wrap items-center gap-1.5 text-xs font-medium text-[#D1D5DB]">
                <span className="inline-flex items-center gap-1.5">
                  <TeamLogo sport={signal.sport} team={signal.away_team} size={18} />
                  <span>{signal.away_team}</span>
                </span>
                <span className="text-[#9CA3AF]">@</span>
                <span className="inline-flex items-center gap-1.5">
                  <TeamLogo sport={signal.sport} team={signal.home_team} size={18} />
                  <span>{signal.home_team}</span>
                </span>
              </p>
              {signal.verdict === 'SKIP' && (
                <span className="text-xs text-[#9CA3AF]">
                  {signal.injury_shock
                    ? 'Bloqueada por injury shock'
                    : rlmOpposes || sharpOpposes
                      ? 'Dinero en contra'
                      : signal.stat_edge > 0
                        ? `${signal.confluence_score}/3 pilares`
                        : 'Sin ventaja estadística'}
                </span>
              )}
            </div>

            <div className="mt-2 flex items-center gap-2.5">
              {!isTotals && (
                <TeamLogo
                  sport={signal.sport}
                  team={signal.recommended_team}
                  size={32}
                  framed
                />
              )}
              <h3
                className={`text-xl font-bold tracking-tight sm:text-2xl ${
                  signal.verdict === 'SKIP' ? 'text-[#9CA3AF]' : 'text-[#F3F4F6]'
                }`}
              >
                {signal.recommended_side}
              </h3>
            </div>

            {/* Primary numbers: Edge in points (hero) + single large Stake */}
            <div className="mt-3 flex flex-wrap items-end justify-between gap-3 border-y border-white/[0.08] py-3">
              <div>
                <p className="text-xs text-[#9CA3AF]">Edge del modelo</p>
                <p
                  className={`mono-nums mt-0.5 text-2xl font-bold tracking-tight sm:text-3xl ${
                    signal.verdict === 'SKIP'
                      ? 'text-[#9CA3AF]'
                      : signal.stat_edge > 0
                        ? 'text-emerald-400'
                        : signal.stat_edge < 0
                          ? 'text-rose-400'
                          : 'text-[#F3F4F6]'
                  }`}
                >
                  {signal.stat_edge >= 0 ? `+${signal.stat_edge.toFixed(2)}` : signal.stat_edge.toFixed(2)}{' '}
                  <span className="text-base font-semibold">pts</span>
                </p>
              </div>

              <div className="text-right">
                <p className="text-xs text-[#9CA3AF]">Stake recomendado</p>
                {stakeText && signal.verdict !== 'SKIP' ? (
                  <p className="mono-nums mt-0.5 text-2xl font-bold text-[#F3F4F6] sm:text-3xl">
                    Stake {stakeText}
                  </p>
                ) : (
                  <p className="mono-nums mt-0.5 text-lg font-semibold text-[#9CA3AF]">
                    Sin apuesta
                  </p>
                )}
              </div>
            </div>

            {kellyNote && (
              <p className="mono-nums mt-1.5 text-xs text-[#9CA3AF]">
                {kellyNote}
              </p>
            )}

            {(rlmOpposes || sharpOpposes) && (
              <p className="mt-1.5 text-xs text-rose-200">
                {signal.verdict_reason}
              </p>
            )}
            {signal.confluence_score === 2 &&
              !signal.confluence_pillars.fair_line &&
              signal.verdict !== 'SKIP' && (
                <p className="mt-1.5 text-xs font-medium text-[#C4B5FD]">
                  Señal basada en dinero profesional (sharp + RLM)
                </p>
              )}
          </div>

          {/* Key Quantitative Lines Strip */}
          <div className="grid grid-cols-3 gap-2 rounded-2xl border border-white/[0.08] bg-white/[0.02] p-2.5 sm:gap-2.5 sm:p-3">
            <div className="min-w-0">
              <p className="text-xs text-[#9CA3AF]">Línea real</p>
              <p className="mono-nums mt-0.5 text-sm font-semibold text-[#F3F4F6]">
                {formatLine(signal.side_fair_line)}
              </p>
            </div>
            <div className="min-w-0">
              <p className="truncate text-xs text-[#9CA3AF]">{signal.bookmaker}</p>
              <p className="mono-nums mt-0.5 text-sm font-semibold text-[#F3F4F6]">
                {formatLine(signal.side_market_line)}
              </p>
            </div>
            <div className="min-w-0">
              <p className="text-xs text-[#9CA3AF]">Movimiento</p>
              <p className="mono-nums mt-0.5 text-sm font-semibold text-[#F3F4F6]">
                {signal.line_move > 0 ? `+${signal.line_move.toFixed(1)}` : signal.line_move.toFixed(1)} pts
              </p>
            </div>
          </div>

          {/* Secondary Model Estimates: Prob. & EV labeled "estimado por el modelo" */}
          <div className="rounded-2xl border border-white/[0.08] bg-[#090A0D]/55 p-3">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-1">
              <span className="text-xs font-medium text-[#D1D5DB]">Probabilidad y EV</span>
              <span className="text-xs text-[#9CA3AF]">estimado por el modelo</span>
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div className="min-w-0">
                <p className="mono-nums text-sm font-semibold text-[#F3F4F6]">
                  Prob. {signal.cover_prob_pct.toFixed(1)}%
                </p>
                <p className="mono-nums text-xs text-[#9CA3AF]">
                  Impl. {signal.implied_prob_pct.toFixed(1)}%
                  {signal.push_prob_pct > 0 ? ` · Empate ${signal.push_prob_pct.toFixed(1)}%` : ''}
                </p>
              </div>
              <div className="min-w-0 text-right">
                <p
                  className={`mono-nums text-sm font-semibold ${
                    signal.verdict === 'SKIP'
                      ? 'text-[#9CA3AF]'
                      : signal.ev_pct > 0
                        ? 'text-emerald-400'
                        : signal.ev_pct < 0
                          ? 'text-rose-400'
                          : 'text-[#D1D5DB]'
                  }`}
                >
                  EV {signal.ev_pct >= 0 ? `+${signal.ev_pct.toFixed(1)}%` : `${signal.ev_pct.toFixed(1)}%`}
                </p>
                <p className="mono-nums text-xs text-[#9CA3AF]">
                  Momio {signal.side_odds > 0 ? `+${Math.round(signal.side_odds)}` : Math.round(signal.side_odds)}
                </p>
              </div>
            </div>
          </div>
        </div>

        {/* Column 2: Two-Sided 3-Pillar Confluence Matrix & Joint Student-t Moneyline */}
        <div className="signal-card-col">
          <div className="rounded-2xl border border-white/[0.06] bg-[#090A0D]/60 p-3">
            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <span className="mono-nums text-[10px] font-semibold tracking-wider text-[#9CA3AF] uppercase">
                  Comparativa 3 Pilares (Ambos lados)
                </span>
                <button
                  type="button"
                  onClick={() => setShowPillarInfo((prev) => !prev)}
                  aria-expanded={showPillarInfo}
                  aria-controls={pillarInfoId}
                  aria-label="Explicar los 3 pilares"
                  className="icon-button inline-flex h-5 w-5 items-center justify-center rounded-full border border-white/10 bg-white/[0.04] text-[#9CA3AF] transition-colors hover:border-[#C8F135]/40 hover:text-[#C8F135]"
                >
                  <Info className="h-3 w-3" aria-hidden="true" />
                </button>
              </div>
              <span
                className={`mono-nums text-[11px] font-semibold ${
                  signal.verdict === 'PICK'
                    ? 'text-[#C8F135]'
                    : signal.verdict === 'MAYBE'
                      ? 'text-amber-200'
                      : 'text-[#9CA3AF]'
                }`}
              >
                {signal.confluence_label}
              </span>
            </div>

            {showPillarInfo && (
              <ul
                id={pillarInfoId}
                className="mb-2.5 space-y-1 rounded-xl border border-white/[0.08] bg-[#12141A] px-2.5 py-2 text-[11px] leading-snug text-[#9CA3AF]"
              >
                <li>
                  <strong className="text-[#C8F135]">Línea Real:</strong> ventaja del modelo sobre la casa (✓ supera umbral, ~ leve, ✗ en contra).
                </li>
                <li>
                  <strong className="text-[#C4B5FD]">Sharp:</strong> dinero profesional (≥55% dinero, ≤50% tickets y +10% diferencia).
                </li>
                <li>
                  <strong className="text-[#C8F135]">RLM:</strong> la línea se mueve a favor del lado con ≤45% de los tickets públicos.
                </li>
              </ul>
            )}

            <div className="space-y-2">
              {(signal.sides ?? []).map((side, idx) => {
                const isLeader = idx === 0 && side.score > 0;
                const shortName = isTotals ? side.team : side.team.split(' ').slice(-1)[0];
                return (
                  <div
                    key={side.key}
                    className={`rounded-xl border px-2.5 py-2 ${
                      side.score === 3
                        ? 'border-[#C8F135]/40 bg-[#C8F135]/[0.07]'
                        : side.score === 2
                          ? 'border-[#8B5CF6]/40 bg-[#8B5CF6]/[0.08]'
                          : isLeader
                            ? 'border-white/[0.10] bg-white/[0.03]'
                            : 'border-white/[0.05] bg-transparent'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <div className="flex items-center gap-2">
                        {!isTotals && (
                          <TeamLogo sport={signal.sport} team={side.team} size={18} />
                        )}
                        <span className="text-xs font-bold text-[#F3F4F6]">
                          {shortName} {formatLine(side.market_line)}
                        </span>
                        <span className="mono-nums text-[10px] text-[#9CA3AF]">
                          Línea Real {formatLine(side.fair_line)}
                        </span>
                      </div>
                      <span
                        className={`mono-nums rounded-md px-1.5 py-0.5 text-[10px] font-bold ${
                          side.score === 3
                            ? 'bg-[#C8F135] text-[#090A0D]'
                            : side.score === 2
                              ? 'bg-[#8B5CF6]/25 text-[#DDD6FE] ring-1 ring-[#8B5CF6]/50'
                              : 'bg-white/[0.06] text-[#9CA3AF]'
                        }`}
                      >
                        {side.score}/3
                      </span>
                    </div>

                    <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1">
                        {(() => {
                          const edgeVal = side.edge_pts;
                          const fairBadge = side.pillars.fair_line
                            ? {
                                icon: '✓',
                                label: `Línea Real · A favor (+${edgeVal.toFixed(1)})`,
                                cls: 'border-[#C8F135]/40 bg-[#C8F135]/12 text-[#C8F135]',
                                title: `Línea real según el modelo: a favor por +${edgeVal.toFixed(1)} pts (supera el umbral mínimo y suma 1 pilar)`,
                              }
                            : edgeVal > 0.05
                              ? {
                                  icon: '~',
                                  label: `Línea Real · Leve (+${edgeVal.toFixed(1)})`,
                                  cls: 'border-white/15 bg-white/[0.04] text-[#D1D5DB]',
                                  title: `Línea real según el modelo: leve ventaja de +${edgeVal.toFixed(1)} pts (por debajo del umbral mínimo para sumar pilar)`,
                                }
                              : edgeVal < -0.05
                                ? {
                                    icon: '✗',
                                    label: `Línea Real · En contra (${edgeVal.toFixed(1)})`,
                                    cls: 'border-rose-400/30 bg-rose-500/[0.08] text-rose-300/90',
                                    title: `Línea real según el modelo: en contra por ${edgeVal.toFixed(1)} pts`,
                                  }
                                : {
                                    icon: '○',
                                    label: 'Línea Real · Neutro',
                                    cls: 'border-white/[0.06] text-[#6B7280]',
                                    title: 'Línea real según el modelo: prácticamente igual a la línea de mercado',
                                  };

                          const badges = [
                            { k: 'fair', ...fairBadge },
                            {
                              k: 'sharp',
                              icon: side.pillars.sharp_money ? '✓' : '○',
                              label: 'Sharp',
                              cls: side.pillars.sharp_money
                                ? 'border-[#8B5CF6]/50 bg-[#8B5CF6]/20 text-[#C4B5FD]'
                                : 'border-white/[0.06] text-[#6B7280]',
                              title: side.pillars.sharp_money
                                ? 'Discrepancia Sharp Money confirmada a favor de este lado'
                                : 'Sin discrepancia Sharp Money confirmada en este lado',
                            },
                            {
                              k: 'rlm',
                              icon: side.pillars.rlm ? '✓' : '○',
                              label: 'RLM',
                              cls: side.pillars.rlm
                                ? 'border-[#C8F135]/40 bg-[#C8F135]/12 text-[#C8F135]'
                                : 'border-white/[0.06] text-[#6B7280]',
                              title: side.pillars.rlm
                                ? 'Movimiento inverso de línea (RLM) confirmado a favor de este lado'
                                : 'Sin movimiento inverso de línea (RLM) en este lado',
                            },
                          ];

                          return badges.map((p) => (
                            <span
                              key={p.k}
                              title={p.title}
                              className={`mono-nums inline-flex items-center gap-0.5 rounded border px-1.5 py-0.5 text-[10px] font-semibold ${p.cls}`}
                            >
                              <span aria-hidden="true">{p.icon}</span>
                              {p.label}
                            </span>
                          ));
                        })()}
                      </div>
                      {side.bets_pct !== null && (
                        <span className="mono-nums text-[10px] text-[#9CA3AF]">
                          {side.bets_pct.toFixed(0)}% tkts ·{' '}
                          <strong className={side.pillars.sharp_money ? 'text-[#C4B5FD]' : 'text-[#F3F4F6]'}>
                            {(side.money_pct ?? side.bets_pct).toFixed(0)}% $
                          </strong>
                        </span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Joint Student-t Moneyline & Projected Score Bar (derived from unified 10k score simulation) */}
          {signal.moneyline && (
            <div className="rounded-2xl border border-white/[0.06] bg-[#090A0D]/55 px-3 py-2.5 sm:px-3.5">
              <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-[10px]">
                <span className="mono-nums font-semibold tracking-wider text-[#9CA3AF] uppercase">
                  Moneyline · Simulado 10,000 veces
                </span>
                <span className="mono-nums text-[#9CA3AF]">
                  Marcador est. {signal.moneyline.projected_away_pts.toFixed(0)}–
                  {signal.moneyline.projected_home_pts.toFixed(0)}
                </span>
              </div>

              <div className="mt-2 grid grid-cols-2 gap-2 text-xs">
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    <TeamLogo sport={signal.sport} team={signal.away_team} size={18} />
                    <span className="truncate font-semibold text-[#F3F4F6]">
                      {signal.away_team.split(' ').slice(-1)[0]}
                    </span>
                    <span className="mono-nums shrink-0 font-bold text-[#F3F4F6]">
                      {signal.moneyline.away_win_prob_pct.toFixed(0)}%
                    </span>
                  </div>
                  {signal.moneyline.away_market_odds !== null && (
                    <p className="mono-nums mt-0.5 flex flex-wrap items-center gap-x-1.5 text-[10px] text-[#9CA3AF]">
                      <span>
                        ML {signal.moneyline.away_market_odds > 0 ? `+${Math.round(signal.moneyline.away_market_odds)}` : Math.round(signal.moneyline.away_market_odds)}
                      </span>
                      {signal.moneyline.away_ev_pct !== null && signal.moneyline.away_ev_pct > 2 ? (
                        <strong className="text-[#C8F135]">+{signal.moneyline.away_ev_pct.toFixed(1)}% EV</strong>
                      ) : null}
                    </p>
                  )}
                </div>

                <div className="min-w-0 text-right">
                  <div className="flex items-center justify-end gap-1.5">
                    <span className="mono-nums shrink-0 font-bold text-[#F3F4F6]">
                      {signal.moneyline.home_win_prob_pct.toFixed(0)}%
                    </span>
                    <span className="truncate font-semibold text-[#F3F4F6]">
                      {signal.home_team.split(' ').slice(-1)[0]}
                    </span>
                    <TeamLogo sport={signal.sport} team={signal.home_team} size={18} />
                  </div>
                  {signal.moneyline.home_market_odds !== null && (
                    <p className="mono-nums mt-0.5 flex flex-wrap items-center justify-end gap-x-1.5 text-[10px] text-[#9CA3AF]">
                      {signal.moneyline.home_ev_pct !== null && signal.moneyline.home_ev_pct > 2 ? (
                        <strong className="text-[#C8F135]">+{signal.moneyline.home_ev_pct.toFixed(1)}% EV</strong>
                      ) : null}
                      <span>
                        ML {signal.moneyline.home_market_odds > 0 ? `+${Math.round(signal.moneyline.home_market_odds)}` : Math.round(signal.moneyline.home_market_odds)}
                      </span>
                    </p>
                  )}
                </div>
              </div>

              <div className="mt-2 flex h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]">
                <div
                  className="h-full bg-[#8B5CF6]/80"
                  style={{ width: `${signal.moneyline.away_win_prob_pct}%` }}
                />
                <div
                  className="h-full bg-[#C8F135]/85"
                  style={{ width: `${signal.moneyline.home_win_prob_pct}%` }}
                />
              </div>
            </div>
          )}
        </div>

        {/* Column 3: Public/Money Splits, Key Injuries & Line Movement Sparkline */}
        <div className="signal-card-col">
          <MoneySplitBar
            sideTeam={signal.recommended_team}
            opponentTeam={opponentTeam}
            betsPct={sideBets}
            moneyPct={sideMoney}
            sharpOnThisSide={sharpConfirms}
            sharpOnOpponent={sharpOpposes}
            opponentBetsPct={oppBets}
            opponentMoneyPct={oppMoney}
          />

          {/* Team-grouped Key Injuries (no truncation + verification timestamp) */}
          {hasInjuryFlag && (awayKeyInjuries.length > 0 || homeKeyInjuries.length > 0) && (
            <div className="space-y-1.5 rounded-xl border border-rose-400/25 bg-rose-500/[0.06] px-3 py-2.5 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-rose-200">
                  Bajas clave · <span className="font-normal text-[#D1D5DB]">{verifiedLabel}</span>
                </span>
                <span className="mono-nums font-semibold text-rose-200">
                  Ajuste {signal.injury_adjustment >= 0 ? `+${signal.injury_adjustment.toFixed(1)}` : signal.injury_adjustment.toFixed(1)} pts
                </span>
              </div>
              <div className="space-y-1 text-[#E5E7EB]">
                {awayKeyInjuries.length > 0 && (
                  <p className="leading-snug">
                    <span className="mono-nums font-semibold text-rose-200">{awayAbbr}:</span>{' '}
                    {awayKeyInjuries
                      .slice(0, 3)
                      .map((inj) => `${inj.player_name} (${inj.position ? `${inj.position} · ` : ''}${inj.status})`)
                      .join(', ')}
                  </p>
                )}
                {homeKeyInjuries.length > 0 && (
                  <p className="leading-snug">
                    <span className="mono-nums font-semibold text-rose-200">{homeAbbr}:</span>{' '}
                    {homeKeyInjuries
                      .slice(0, 3)
                      .map((inj) => `${inj.player_name} (${inj.position ? `${inj.position} · ` : ''}${inj.status})`)
                      .join(', ')}
                  </p>
                )}
              </div>
            </div>
          )}

          {/* Compact Sparkline Preview */}
          {!expanded && (
            <LineSparkline
              points={signal.sparkline}
              fairHomeSpread={signal.fair_line}
              isTier1={isTier1}
              expanded={false}
              homeTeam={signal.home_team}
              bookmaker={signal.bookmaker}
              market={signal.market}
            />
          )}
        </div>
      </div>

      {/* Expandable Disclosure Trigger + Share PNG Action */}
      <footer className="mt-4 border-t border-white/[0.06] pt-3">
        <div className="flex items-center justify-between gap-2">
          <button
            type="button"
            onClick={handleToggle}
            aria-expanded={expanded}
            aria-controls={panelId}
            className="flex min-h-[38px] min-w-0 flex-1 items-center justify-between gap-2 rounded-xl px-2 py-1.5 text-left text-xs font-medium text-[#9CA3AF] transition-colors hover:bg-white/[0.04] hover:text-[#F3F4F6]"
          >
            <span className="truncate sm:hidden">
              {expanded ? 'Ocultar detalles' : 'Detalles y calculadora'}
            </span>
            <span className="hidden sm:inline">
              {expanded
                ? 'Ocultar evolución de línea y libros'
                : 'Inspeccionar Apertura → Actual → Línea Real'}
            </span>
            <motion.span
              animate={{ rotate: expanded ? 180 : 0 }}
              transition={prefersReducedMotion ? { duration: 0 } : SPRING}
              aria-hidden="true"
              className="shrink-0"
            >
              <ChevronDown className="h-4 w-4" />
            </motion.span>
          </button>

          <button
            type="button"
            onClick={handleShareCard}
            disabled={shareState === 'generating'}
            aria-label={`Compartir imagen de ${signal.recommended_side}`}
            className={`mono-nums inline-flex min-h-[38px] shrink-0 items-center gap-1.5 rounded-full border px-3 py-1.5 text-[11px] font-semibold transition-colors disabled:cursor-wait disabled:opacity-75 ${
              shareState === 'shared' || shareState === 'downloaded'
                ? 'border-[#C8F135]/50 bg-[#C8F135]/15 text-[#C8F135]'
                : shareState === 'error'
                  ? 'border-rose-400/40 bg-rose-500/12 text-rose-300'
                  : 'border-white/[0.10] bg-white/[0.04] text-[#D1D5DB] hover:border-[#C8F135]/45 hover:text-[#C8F135]'
            }`}
          >
            {shareState === 'generating' ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin text-[#C8F135]" aria-hidden="true" />
            ) : shareState === 'shared' || shareState === 'downloaded' ? (
              <Check className="h-3.5 w-3.5" aria-hidden="true" />
            ) : (
              <Share2 className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            <span>
              {shareState === 'generating'
                ? 'Generando...'
                : shareState === 'shared'
                  ? 'Compartida'
                  : shareState === 'downloaded'
                    ? 'PNG guardado'
                    : shareState === 'error'
                      ? 'Reintentar'
                      : 'Compartir'}
            </span>
          </button>
        </div>

        <AnimatePresence initial={false}>
          {expanded && (
            <motion.div
              id={panelId}
              initial={prefersReducedMotion ? { opacity: 1 } : { opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: 'auto' }}
              exit={prefersReducedMotion ? { opacity: 0 } : { opacity: 0, height: 0 }}
              transition={prefersReducedMotion ? { duration: 0 } : SPRING}
              className="overflow-hidden"
            >
              <div className="space-y-3 pt-3">
                {loadingHistory ? (
                  <div className="mono-nums rounded-2xl border border-white/[0.06] bg-[#090A0D]/70 p-6 text-center text-xs text-[#9CA3AF]">
                    Cargando snapshots históricos de SQLite WAL...
                  </div>
                ) : (
                  <LineSparkline
                    points={historyData?.history.length ? historyData.history : signal.sparkline}
                    fairHomeSpread={
                      isTotals
                        ? (historyData?.fair_total ?? signal.fair_line)
                        : (historyData?.fair_home_spread ?? signal.fair_line)
                    }
                    isTier1={isTier1}
                    expanded={true}
                    homeTeam={signal.home_team}
                    bookmaker={historyData?.primary_bookmaker ?? signal.bookmaker}
                    market={signal.market}
                  />
                )}

                {/* Multi-bookmaker latest line comparison */}
                {historyData && Object.keys(historyData.by_bookmaker).length > 0 && (
                  <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                    {Object.entries(historyData.by_bookmaker).map(([book, snaps]) => {
                      const latest = snaps[snaps.length - 1];
                      if (!latest) return null;
                      return (
                        <div
                          key={book}
                          className="rounded-xl border border-white/[0.06] bg-white/[0.02] px-3 py-2"
                        >
                          <p className="mono-nums text-[10px] font-semibold text-[#9CA3AF] uppercase">
                            {book}
                          </p>
                          <p className="mono-nums mt-0.5 text-xs font-semibold text-[#F3F4F6]">
                            {formatLine(latest.home_line)}
                            {latest.home_odds ? ` (${latest.home_odds > 0 ? `+${latest.home_odds}` : latest.home_odds})` : ''}
                          </p>
                        </div>
                      );
                    })}
                  </div>
                )}

                {/* Detailed Injury Report Breakdown (grouped by team, zero truncation) */}
                {(signal.away_injuries.length > 0 || signal.home_injuries.length > 0) && (
                  <div className="rounded-2xl border border-white/[0.08] bg-[#090A0D]/70 p-3.5">
                    <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#E5E7EB]">
                        <Stethoscope className="h-3.5 w-3.5 text-rose-300" aria-hidden="true" />
                        Reporte de bajas ({verifiedLabel})
                      </span>
                      <span className="mono-nums text-xs text-rose-200">
                        Neto local: {signal.injury_adjustment >= 0 ? `+${signal.injury_adjustment.toFixed(1)}` : signal.injury_adjustment.toFixed(1)} pts
                      </span>
                    </div>

                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                      {[
                        { abbr: awayAbbr, label: signal.away_team, items: signal.away_injuries, imp: signal.away_injury_impact },
                        { abbr: homeAbbr, label: signal.home_team, items: signal.home_injuries, imp: signal.home_injury_impact },
                      ].map((side) => (
                        <div key={side.label} className="space-y-1.5">
                          <div className="flex items-center justify-between text-xs">
                            <span className="inline-flex items-center gap-1.5 font-semibold text-[#F3F4F6]">
                              <TeamLogo sport={signal.sport} team={side.label} size={16} lazy />
                              <span className="mono-nums text-[#9CA3AF]">{side.abbr}</span>
                              <span>{side.label}</span>
                            </span>
                            <span className="mono-nums text-[#9CA3AF]">-{side.imp.toFixed(1)} pts</span>
                          </div>
                          {side.items.length > 0 ? (
                            <ul className="space-y-1.5">
                              {side.items.slice(0, 5).map((inj) => (
                                <li
                                  key={`${side.label}-${inj.player_name}`}
                                  className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-xs text-[#D1D5DB]"
                                >
                                  <span>
                                    <strong className="font-medium text-[#F3F4F6]">{inj.player_name}</strong>
                                    {inj.position ? ` (${inj.position})` : ''}
                                  </span>
                                  <span className="mono-nums shrink-0 rounded bg-white/[0.06] px-1.5 py-0.5 text-xs text-rose-200">
                                    {inj.status} · -{inj.impact_points.toFixed(1)}
                                  </span>
                                </li>
                              ))}
                            </ul>
                          ) : (
                            <p className="text-xs text-[#9CA3AF]">Sin bajas relevantes reportadas</p>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Informational Defensive Matchup Context (DvP in NFL / Defensive Profile in NBA) */}
                {((signal.away_defensive_context?.length ?? 0) > 0 ||
                  (signal.home_defensive_context?.length ?? 0) > 0) && (
                  <div className="rounded-2xl border border-white/[0.07] bg-[#090A0D]/70 p-3.5">
                    <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                      <span className="mono-nums inline-flex items-center gap-1.5 text-[11px] font-semibold tracking-wider text-[#9CA3AF] uppercase">
                        <Shield className="h-3.5 w-3.5 text-[#8B5CF6]" aria-hidden="true" />
                        {signal.sport === 'NFL'
                          ? 'Defensa vs Posición (Matchup NFL)'
                          : 'Tendencias Defensivas del Matchup (NBA)'}
                      </span>
                      <span className="mono-nums rounded-full border border-white/10 bg-white/[0.04] px-2 py-0.5 text-[10px] text-[#9CA3AF]">
                        Solo informativo · no altera la Línea Real
                      </span>
                    </div>

                    <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2">
                      {[
                        { label: signal.away_team, items: signal.away_defensive_context ?? [] },
                        { label: signal.home_team, items: signal.home_defensive_context ?? [] },
                      ].map((side) => (
                        <div key={`def-${side.label}`} className="space-y-1.5">
                          <div className="flex items-center gap-1.5 text-[11px] font-semibold text-[#F3F4F6]">
                            <TeamLogo sport={signal.sport} team={side.label} size={16} lazy />
                            <span>{side.label}</span>
                          </div>
                          {side.items.length > 0 ? (
                            <ul className="space-y-1.5">
                              {side.items.slice(0, 5).map((item) => {
                                const isStrength = item.category === 'strength';
                                return (
                                  <li
                                    key={`${side.label}-${item.metric_key}`}
                                    className="flex items-start justify-between gap-2 text-[11px]"
                                  >
                                    <span className="flex items-start gap-1.5 text-[#D1D5DB]">
                                      <span
                                        className={`mono-nums mt-0.5 shrink-0 rounded px-1 py-0.5 text-[9px] font-bold leading-none ${
                                          isStrength
                                            ? 'border border-[#8B5CF6]/45 bg-[#8B5CF6]/18 text-[#C4B5FD]'
                                            : 'border border-[#C8F135]/35 bg-[#C8F135]/12 text-[#C8F135]'
                                        }`}
                                      >
                                        #{item.rank}
                                      </span>
                                      <span>{item.label_es}</span>
                                    </span>
                                    <span className="mono-nums shrink-0 text-[10px] text-[#9CA3AF]">
                                      {item.unit_label}
                                    </span>
                                  </li>
                                );
                              })}
                            </ul>
                          ) : (
                            <p className="text-[11px] text-[#6B7280]">
                              Sin tendencias extremas en el Top 8 de la liga
                            </p>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Line-shopping & Real-Odds EV% calculator for MX books (Novibet / Playdoit / Draftea) */}
                <div
                  role="group"
                  aria-labelledby={calcHeadingId}
                  className="rounded-2xl border border-white/[0.07] bg-[#090A0D]/70 p-3.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <p
                      id={calcHeadingId}
                      className="mono-nums text-[11px] font-semibold tracking-wider text-[#9CA3AF] uppercase"
                    >
                      Calculadora +EV en tu book (MX)
                    </p>
                    {signal.sides && signal.sides.length === 2 && (
                      <div className="inline-flex rounded-lg border border-white/10 bg-[#12141A] p-0.5">
                        {signal.sides.map((s, idx) => (
                          <button
                            key={s.key}
                            type="button"
                            onClick={() => handleSelectCalcSide(idx)}
                            className={`mono-nums rounded-md px-2.5 py-1 text-[11px] font-semibold transition-colors ${
                              calcSideIdx === idx
                                ? 'bg-[#C8F135] text-[#090A0D]'
                                : 'text-[#9CA3AF] hover:text-[#F3F4F6]'
                            }`}
                          >
                            {isTotals ? s.team : s.team.split(' ').slice(-1)[0]} ({s.score}/3)
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                  <div className="mt-2.5 grid grid-cols-1 gap-2.5 sm:grid-cols-3">
                    <div>
                      <label htmlFor={bookSelectId} className="block text-[11px] text-[#9CA3AF] sm:text-[10px]">
                        Casa
                      </label>
                      <select
                        id={bookSelectId}
                        name="bookmaker"
                        value={myBook}
                        onChange={(e) => setMyBook(e.target.value as 'Novibet' | 'Playdoit' | 'Draftea')}
                        className="mono-nums mt-1 w-full rounded-lg border border-white/10 bg-[#12141A] px-2.5 py-2 text-base text-[#F3F4F6] sm:py-1.5 sm:text-xs"
                      >
                        <option value="Novibet">Novibet</option>
                        <option value="Playdoit">Playdoit</option>
                        <option value="Draftea">Draftea</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor={lineInputId} className="block text-[11px] text-[#9CA3AF] sm:text-[10px]">
                        {isTotals
                          ? `Total (${activeCalcSide?.team ?? signal.recommended_team})`
                          : `Spread en ${(activeCalcSide?.team ?? signal.recommended_team).split(' ').slice(-1)[0]}`}
                      </label>
                      <div className="mt-1 flex items-center gap-1.5">
                        <input
                          id={lineInputId}
                          name="line"
                          type="number"
                          step="0.5"
                          enterKeyHint="next"
                          value={myLineInput}
                          onChange={(e) => setMyLineInput(e.target.value)}
                          className="mono-nums min-w-0 flex-1 rounded-lg border border-white/10 bg-[#12141A] px-2.5 py-2 text-base text-[#F3F4F6] sm:py-1.5 sm:text-xs"
                        />
                        {!isTotals && (
                          <button
                            type="button"
                            onClick={() => setMyLineInput((v) => toggleNumericSign(v))}
                            aria-label="Cambiar signo del spread"
                            className="mono-nums shrink-0 rounded-lg border border-white/10 bg-[#12141A] px-2.5 py-2 text-xs font-bold text-[#9CA3AF] transition-colors hover:border-[#C8F135]/40 hover:text-[#C8F135] sm:py-1.5"
                          >
                            ±
                          </button>
                        )}
                      </div>
                    </div>
                    <div>
                      <label htmlFor={oddsInputId} className="block text-[11px] text-[#9CA3AF] sm:text-[10px]">
                        Momio ({myBook})
                      </label>
                      <div className="mt-1 flex items-center gap-1.5">
                        <input
                          id={oddsInputId}
                          name="odds"
                          type="text"
                          autoCorrect="off"
                          autoCapitalize="none"
                          spellCheck={false}
                          enterKeyHint="done"
                          aria-describedby={oddsHelpId}
                          value={myOddsInput}
                          onChange={(e) => setMyOddsInput(e.target.value)}
                          placeholder="-110 o 1.91"
                          className="mono-nums min-w-0 flex-1 rounded-lg border border-white/10 bg-[#12141A] px-2.5 py-2 text-base text-[#F3F4F6] sm:py-1.5 sm:text-xs"
                        />
                        <button
                          type="button"
                          onClick={() => setMyOddsInput((v) => toggleNumericSign(v))}
                          aria-label="Cambiar signo del momio"
                          className="mono-nums shrink-0 rounded-lg border border-white/10 bg-[#12141A] px-2.5 py-2 text-xs font-bold text-[#9CA3AF] transition-colors hover:border-[#C8F135]/40 hover:text-[#C8F135] sm:py-1.5"
                        >
                          ±
                        </button>
                      </div>
                      <p id={oddsHelpId} className="mt-1 text-[10px] text-[#6B7280]">
                        Americano (-110, +105) o decimal (1.91)
                      </p>
                    </div>
                  </div>

                  {(() => {
                    const parsedLine = parseFloat(myLineInput);
                    const oddsInfo = parseOddsToProfitMultiplier(myOddsInput);
                    if (Number.isNaN(parsedLine) || !oddsInfo) {
                      return (
                        <p className="mono-nums mt-2.5 text-xs text-[#6B7280]">
                          Ingresa un spread válido y un momio americano (ej. -110, +105) o decimal (ej. 1.91).
                        </p>
                      );
                    }
                    const calcKey = activeCalcSide?.key ?? signal.side_key;
                    const calcFair = activeCalcSide?.fair_line ?? signal.side_fair_line;
                    const calcSharp = activeCalcSide ? activeCalcSide.pillars.sharp_money : sharpConfirms;
                    const calcRlm = activeCalcSide ? activeCalcSide.pillars.rlm : rlmConfirms;
                    const isWhole = Math.abs(parsedLine - Math.round(parsedLine)) < 1e-6;
                    let pWin: number;
                    let pLoss: number;
                    let customEdge: number;
                    if (isTotals) {
                      const sigma = signal.sport === 'NFL' ? 13.8 : 19.5;
                      if (calcKey === 'over') {
                        pWin = isWhole
                          ? 1 - normalCdf((parsedLine + 0.5 - calcFair) / sigma)
                          : 1 - normalCdf((parsedLine - calcFair) / sigma);
                        pLoss = isWhole
                          ? normalCdf((parsedLine - 0.5 - calcFair) / sigma)
                          : 1 - pWin;
                        customEdge = calcFair - parsedLine;
                      } else {
                        pWin = isWhole
                          ? normalCdf((parsedLine - 0.5 - calcFair) / sigma)
                          : normalCdf((parsedLine - calcFair) / sigma);
                        pLoss = isWhole
                          ? 1 - normalCdf((parsedLine + 0.5 - calcFair) / sigma)
                          : 1 - pWin;
                        customEdge = parsedLine - calcFair;
                      }
                    } else {
                      const sigma = signal.sport === 'NFL' ? 13.5 : 11.8;
                      const expectedMargin = -calcFair;
                      pWin = isWhole
                        ? 1 - normalCdf((-parsedLine + 0.5 - expectedMargin) / sigma)
                        : 1 - normalCdf((-parsedLine - expectedMargin) / sigma);
                      pLoss = isWhole
                        ? normalCdf((-parsedLine - 0.5 - expectedMargin) / sigma)
                        : 1 - pWin;
                      customEdge = parsedLine - calcFair;
                    }
                    const ev = pWin * oddsInfo.b - pLoss;
                    const evPct = ev * 100;
                    const fullKelly = Math.max(0, ev / oddsInfo.b);
                    const qKelly = Math.min(1.5, Math.max(0, 0.25 * fullKelly * 100));
                    const edgeMin = isTotals
                      ? signal.sport === 'NFL'
                        ? 2.0
                        : 3.0
                      : signal.sport === 'NFL'
                        ? 1.5
                        : 2.0;
                    const calcFairOk = customEdge >= edgeMin;
                    const calcScore = (calcFairOk ? 1 : 0) + (calcSharp ? 1 : 0) + (calcRlm ? 1 : 0);
                    const customVerdict =
                      signal.injury_shock
                        ? 'SKIP'
                        : calcScore === 3 && evPct > 0
                          ? 'PICK · Muy Alta'
                          : calcScore === 2 && (evPct > 0 || !calcFairOk)
                            ? 'PICK · Alta'
                            : evPct > 0 && calcScore >= 1
                              ? 'VALOR · 0.5u'
                              : 'SKIP';

                    return (
                      <div className="mt-3 grid grid-cols-2 gap-2.5 rounded-xl border border-white/[0.08] bg-white/[0.025] px-3 py-2.5 sm:grid-cols-3">
                        <div className="min-w-0">
                          <p className="text-xs text-[#9CA3AF]">Prob. vs impl.</p>
                          <p className="mono-nums text-xs font-semibold text-[#F3F4F6]">
                            {(pWin * 100).toFixed(1)}% / {oddsInfo.impliedPct.toFixed(1)}%
                          </p>
                        </div>
                        <div className="min-w-0 text-right sm:text-left">
                          <p className="text-xs text-[#9CA3AF]">EV ({myBook})</p>
                          <p
                            className={`mono-nums text-xs font-bold ${
                              evPct > 0 ? 'text-emerald-400' : evPct < 0 ? 'text-rose-400' : 'text-[#9CA3AF]'
                            }`}
                          >
                            {evPct >= 0 ? `+${evPct.toFixed(1)}%` : `${evPct.toFixed(1)}%`} ({customEdge >= 0 ? `+${customEdge.toFixed(1)}` : customEdge.toFixed(1)} pts)
                          </p>
                        </div>
                        <div className="col-span-2 flex items-center justify-between border-t border-white/[0.08] pt-2 sm:col-span-1 sm:block sm:border-t-0 sm:pt-0 sm:text-right">
                          <p className="text-xs text-[#9CA3AF]">Veredicto (¼ Kelly)</p>
                          <p
                            className={`mono-nums text-xs font-bold ${
                              customVerdict.startsWith('PICK')
                                ? 'text-emerald-400'
                                : customVerdict.startsWith('VALOR')
                                  ? 'text-amber-200'
                                  : 'text-[#9CA3AF]'
                            }`}
                          >
                            {customVerdict} · {qKelly.toFixed(2)}u
                          </p>
                        </div>
                      </div>
                    );
                  })()}
                </div>

                {/* Quantitative notes & NFL key number indicator */}
                <p className="text-xs leading-relaxed text-[#9CA3AF]">
                  <strong className="text-[#F3F4F6]">
                    Veredicto (
                    {signal.verdict === 'PICK'
                      ? `Pick · ${signal.confluence_score}/3 pilares`
                      : signal.verdict === 'MAYBE'
                        ? `Valor · ${signal.confluence_score}/3 pilares`
                        : 'Skip'}
                    ):
                  </strong>{' '}
                  {signal.verdict_reason}.
                  {signal.notes && signal.notes !== signal.verdict_reason ? ` ${signal.notes}` : ''}
                  {signal.key_number_crossed ? ` · Cruzó número clave NFL #${signal.key_number_crossed}` : ''}
                </p>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </footer>
    </motion.article>
  );
}
