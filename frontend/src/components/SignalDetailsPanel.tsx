import { useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  Award,
  ChevronRight,
  CloudSun,
  Info,
  Shield,
  Stethoscope,
} from 'lucide-react';
import type { ActiveSignal, OddsHistoryResponse } from '../types';
import { fetchStaticGameHistory } from '../utils/staticFallback';
import { getTeamBranding } from '../utils/teamLogos';
import { formatVerifiedAgo } from '../utils/timeFormat';
import { LineAxis } from './LineAxis';
import { MoneySplitBar } from './MoneySplitBar';
import { TeamLogo } from './TeamLogo';

interface SignalDetailsPanelProps {
  signal: ActiveSignal;
  apiBaseUrl: string;
  staticMode?: boolean;
  nowMs: number;
  lastUpdatedAt?: string | null;
  hideLineAxis?: boolean;
}

type DetailTabId = 'resumen' | 'mercado' | 'bajas' | 'calc';

function formatSpread(val: number): string {
  return val > 0 ? `+${val.toFixed(1)}` : val.toFixed(1);
}

function formatOdds(val: number): string {
  const rounded = Math.round(val);
  return rounded > 0 ? `+${rounded}` : `${rounded}`;
}

function cleanVerdictReason(reason: string): string {
  return reason
    .replace(/Línea Real/g, 'Modelo')
    .replace(/\s*·\s*(Pick recomendado|Apuesta recomendada|Apuesta media unidad)\b.*$/i, '')
    .replace(/\s*\(\s*\d+(?:\.\d+)?u\s*\)/gi, '')
    .replace(/\s*·\s*Evalúa media unidad o mejor momio/i, ' · Evalúa mejor momio')
    .trim();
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

function parseOddsToProfitMultiplier(raw: string): { b: number; impliedPct: number } | null {
  const cleaned = raw.trim();
  if (!cleaned) return null;
  const val = Number(cleaned);
  if (!Number.isFinite(val)) return null;

  let b: number;
  if (val >= 1.01 && val <= 25 && !cleaned.startsWith('+') && !cleaned.startsWith('-')) {
    b = val - 1;
  } else if (val <= -100) {
    b = 100 / Math.abs(val);
  } else if (val >= 100) {
    b = val / 100;
  } else {
    return null;
  }
  return { b, impliedPct: (1 / (1 + b)) * 100 };
}

interface BookQuote {
  book: string;
  line: number;
  odds: number;
}

function extractBookQuotes(
  historyData: OddsHistoryResponse | null,
  signal: ActiveSignal
): { quotes: BookQuote[]; bestBook: BookQuote | null } {
  if (!historyData) return { quotes: [], bestBook: null };
  const isTotals = signal.market === 'totals' || signal.market === 'totals_1h';
  const quotes: BookQuote[] = [];

  for (const [book, snaps] of Object.entries(historyData.by_bookmaker)) {
    const latest = snaps[snaps.length - 1];
    if (!latest) continue;
    let line: number;
    let odds: number;
    if (isTotals) {
      line = latest.home_line;
      odds =
        signal.side_key === 'over'
          ? (latest.home_odds ?? -110)
          : (latest.away_odds ?? -110);
    } else if (signal.side_key === 'home') {
      line = latest.home_line;
      odds = latest.home_odds ?? -110;
    } else {
      line = latest.away_line ?? -latest.home_line;
      odds = latest.away_odds ?? -110;
    }
    quotes.push({ book, line, odds });
  }

  if (quotes.length === 0) return { quotes, bestBook: null };

  // Prefer individual sportsbooks over synthetic 'consensus' when picking best available price
  const nonConsensus = quotes.filter((q) => q.book.toLowerCase() !== 'consensus');
  const pool = nonConsensus.length > 0 ? nonConsensus : quotes;
  const lowerLineIsBetter = isTotals && signal.side_key === 'over';

  const bestBook = [...pool].sort((a, b) => {
    const lineDiff = lowerLineIsBetter ? a.line - b.line : b.line - a.line;
    if (Math.abs(lineDiff) > 0.01) return lineDiff;
    return b.odds - a.odds;
  })[0];

  return { quotes, bestBook };
}

function buildMarketNarrative(params: {
  sideLabel: string;
  opponentLabel: string;
  sideBets: number | null;
  sideMoney: number | null;
  oppBets: number | null;
  oppMoney: number | null;
  lineMove: number;
  sharpConfirms: boolean;
  sharpOpposes: boolean;
  rlmConfirms: boolean;
  rlmOpposes: boolean;
}): { badge: string; tone: 'teal' | 'purple' | 'amber' | 'rose' | 'neutral'; text: string } {
  const {
    sideLabel,
    opponentLabel,
    sideBets,
    sideMoney,
    oppBets,
    oppMoney,
    lineMove,
    sharpConfirms,
    sharpOpposes,
    rlmConfirms,
    rlmOpposes,
  } = params;

  const flatLine = Math.abs(lineMove) < 0.25;
  const sideMoneyDiff =
    sideMoney !== null && sideBets !== null ? Math.round(sideMoney - sideBets) : null;

  if (sharpConfirms && rlmConfirms) {
    return {
      badge: 'Sharp + RLM a favor',
      tone: 'purple',
      text: `${sideLabel} concentra ${sideMoney?.toFixed(0) ?? '—'}% del dinero con ${sideBets?.toFixed(0) ?? '—'}% de los tickets${sideMoneyDiff !== null ? ` (+${sideMoneyDiff}%)` : ''} y la línea se movió en su dirección. Doble confirmación de dinero profesional.`,
    };
  }
  if (sharpConfirms) {
    return {
      badge: 'Dinero sharp a favor',
      tone: 'purple',
      text: `${sideLabel} recibe ${sideMoney?.toFixed(0) ?? '—'}% del dinero con solo ${sideBets?.toFixed(0) ?? '—'}% de los tickets${sideMoneyDiff !== null ? ` (+${sideMoneyDiff}% de brecha)` : ''}. Las apuestas grandes respaldan este lado.`,
    };
  }
  if (rlmConfirms) {
    return {
      badge: 'Movimiento inverso (RLM)',
      tone: 'teal',
      text: `Aunque solo ${sideBets?.toFixed(0) ?? '—'}% de los tickets apoyan a ${sideLabel}, la línea se ajustó a su favor. Suele reflejar respeto de la casa hacia dinero profesional.`,
    };
  }
  if (
    flatLine &&
    oppBets !== null &&
    oppMoney !== null &&
    oppBets >= 62 &&
    oppMoney >= 62
  ) {
    return {
      badge: 'Line freeze (público en contra)',
      tone: 'teal',
      text: `${opponentLabel} recibe ${oppMoney.toFixed(0)}% del dinero y ${oppBets.toFixed(0)}% de los tickets, pero la línea no se movió. Cuando la casa aguanta el precio sin moverlo, suele ser acción pública.`,
    };
  }
  if (sharpOpposes || rlmOpposes) {
    return {
      badge: 'Dinero profesional en contra',
      tone: 'rose',
      text: `El flujo profesional apunta hacia ${opponentLabel}${oppMoney !== null && oppBets !== null ? ` (${oppMoney.toFixed(0)}% del dinero con ${oppBets.toFixed(0)}% de tickets)` : ''}. Conviene cautela o esperar mejor precio.`,
    };
  }
  if (
    flatLine &&
    sideBets !== null &&
    sideMoney !== null &&
    sideBets >= 65 &&
    sideMoney >= 65
  ) {
    return {
      badge: 'Línea congelada (acción pública)',
      tone: 'amber',
      text: `${sideLabel} concentra ${sideMoney.toFixed(0)}% del dinero y ${sideBets.toFixed(0)}% de los tickets, pero la línea sigue igual. Aquí la ventaja depende solo del modelo estadístico.`,
    };
  }
  if (sideBets !== null && sideMoney !== null) {
    return {
      badge: 'Flujo equilibrado',
      tone: 'neutral',
      text: `Mercado repartido (${sideBets.toFixed(0)}% tickets · ${sideMoney.toFixed(0)}% dinero en ${sideLabel}) sin señal sharp marcada. La decisión se apoya principalmente en el edge del modelo.`,
    };
  }
  return {
    badge: 'Sin splits disponibles',
    tone: 'neutral',
    text: 'Aún no hay porcentaje público/dinero publicado para este partido. La lectura se basa en el modelo y el movimiento de la línea.',
  };
}

export function SignalDetailsPanel({
  signal,
  apiBaseUrl,
  staticMode = false,
  nowMs,
  lastUpdatedAt = null,
  hideLineAxis = false,
}: SignalDetailsPanelProps) {
  const [activeTab, setActiveTab] = useState<DetailTabId>('resumen');
  const [showPillarInfo, setShowPillarInfo] = useState(false);
  const [historyData, setHistoryData] = useState<OddsHistoryResponse | null>(null);
  const [loadingHistory, setLoadingHistory] = useState(true);
  const tabRefs = useRef<Partial<Record<DetailTabId, HTMLButtonElement | null>>>({});

  const isTotals = signal.market === 'totals' || signal.market === 'totals_1h';
  const isFirstHalf = signal.market === 'spreads_1h' || signal.market === 'totals_1h';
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

  const idPrefix = useId();
  const pillarInfoId = `${idPrefix}-pillar-info`;
  const calcHeadingId = `${idPrefix}-calc-heading`;
  const bookSelectId = `${idPrefix}-book`;
  const lineInputId = `${idPrefix}-line`;
  const oddsInputId = `${idPrefix}-odds`;
  const oddsHelpId = `${idPrefix}-odds-help`;

  useEffect(() => {
    let active = true;
    const loadHistory = async () => {
      try {
        if (staticMode) {
          const staticHist = await fetchStaticGameHistory(signal.market, signal.game_id);
          if (active && staticHist) setHistoryData(staticHist);
          return;
        }
        const resp = await fetch(
          `${apiBaseUrl}/api/odds/history/${encodeURIComponent(signal.game_id)}?market=${signal.market}`
        );
        const isJson = (resp.headers.get('content-type') ?? '').includes('application/json');
        if (resp.ok && isJson) {
          const json: OddsHistoryResponse = await resp.json();
          if (active) setHistoryData(json);
        } else {
          const staticHist = await fetchStaticGameHistory(signal.market, signal.game_id);
          if (active && staticHist) setHistoryData(staticHist);
        }
      } catch {
        const staticHist = await fetchStaticGameHistory(signal.market, signal.game_id);
        if (active && staticHist) setHistoryData(staticHist);
      } finally {
        if (active) setLoadingHistory(false);
      }
    };
    loadHistory();
    return () => {
      active = false;
    };
  }, [apiBaseUrl, signal.game_id, signal.market, staticMode]);

  const isSkip = signal.verdict === 'SKIP';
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

  const rlmConfirms = signal.rlm_detected && signal.rlm_side === signal.side_key;
  const rlmOpposes =
    signal.rlm_detected && signal.rlm_side !== null && signal.rlm_side !== signal.side_key;
  const sharpConfirms = signal.sharp_money_detected && signal.sharp_side === signal.side_key;
  const sharpOpposes =
    signal.sharp_money_detected && signal.sharp_side !== null && signal.sharp_side !== signal.side_key;

  const verifiedLabel = formatVerifiedAgo(lastUpdatedAt, nowMs);
  const awayAbbr =
    getTeamBranding(signal.sport, signal.away_team)?.abbr ?? signal.away_team.slice(0, 3).toUpperCase();
  const homeAbbr =
    getTeamBranding(signal.sport, signal.home_team)?.abbr ?? signal.home_team.slice(0, 3).toUpperCase();

  const totalInjuries = signal.away_injuries.length + signal.home_injuries.length;
  const hasDefensiveContext =
    (signal.away_defensive_context?.length ?? 0) > 0 ||
    (signal.home_defensive_context?.length ?? 0) > 0;

  // Compact 1-line context capsule summary (stadium/weather · rest · injury count)
  const venueLabel = signal.is_neutral
    ? 'Sede neutral'
    : signal.is_indoor
      ? 'Domo · sin clima'
      : signal.weather_condition
        ? `Clima: ${signal.weather_condition}`
        : signal.sport === 'NFL'
          ? 'Estadio abierto'
          : 'Arena cubierta';

  let restLabel: string | null = null;
  if (signal.away_rest_days !== null && signal.home_rest_days !== null) {
    if (signal.away_rest_days === signal.home_rest_days) {
      restLabel = 'Descanso parejo';
    } else if (signal.sport === 'NBA' && signal.away_rest_days <= 1) {
      restLabel = `${awayAbbr} en B2B`;
    } else if (signal.sport === 'NBA' && signal.home_rest_days <= 1) {
      restLabel = `${homeAbbr} en B2B`;
    } else {
      restLabel = `Descanso ${awayAbbr} ${signal.away_rest_days}d · ${homeAbbr} ${signal.home_rest_days}d`;
    }
  }

  const sideOpeningLine =
    signal.sides?.find((s) => s.key === signal.side_key)?.opening_line ??
    (signal.side_key === 'away' ? -signal.opening_line : signal.opening_line);

  const { quotes: bookQuotes, bestBook } = useMemo(
    () => extractBookQuotes(historyData, signal),
    [historyData, signal]
  );

  const marketRead = useMemo(
    () =>
      buildMarketNarrative({
        sideLabel: isTotals
          ? signal.recommended_side
          : signal.recommended_team.split(' ').slice(-1)[0],
        opponentLabel: isTotals
          ? opponentTeam
          : opponentTeam.split(' ').slice(-1)[0],
        sideBets,
        sideMoney,
        oppBets,
        oppMoney,
        lineMove: signal.line_move,
        sharpConfirms,
        sharpOpposes,
        rlmConfirms,
        rlmOpposes,
      }),
    [
      isTotals,
      oppBets,
      oppMoney,
      opponentTeam,
      rlmConfirms,
      rlmOpposes,
      sharpConfirms,
      sharpOpposes,
      sideBets,
      sideMoney,
      signal.line_move,
      signal.recommended_side,
      signal.recommended_team,
    ]
  );

  const marketBadgeClass =
    marketRead.tone === 'purple'
      ? 'border-[#8B5CF6]/45 bg-[#8B5CF6]/18 text-[#DDD6FE]'
      : marketRead.tone === 'teal'
        ? 'border-teal-400/45 bg-teal-500/14 text-teal-300'
        : marketRead.tone === 'amber'
          ? 'border-amber-300/40 bg-amber-400/14 text-amber-200'
          : marketRead.tone === 'rose'
            ? 'border-rose-400/40 bg-rose-500/14 text-rose-200'
            : 'border-white/15 bg-white/[0.05] text-[#D1D5DB]';

  const tabs: { id: DetailTabId; label: string }[] = [
    { id: 'resumen', label: 'Resumen' },
    { id: 'mercado', label: 'Mercado' },
    {
      id: 'bajas',
      label: totalInjuries > 0 ? `Bajas (${totalInjuries})` : 'Bajas',
    },
    { id: 'calc', label: 'Calc. MX' },
  ];

  const selectTab = (next: DetailTabId, moveFocus = false) => {
    setActiveTab(next);
    const btn = tabRefs.current[next];
    if (btn) {
      btn.scrollIntoView({ block: 'nearest', inline: 'nearest' });
      if (moveFocus) btn.focus();
    }
  };

  const handleTabKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, currentIdx: number) => {
    let targetIdx: number | null = null;
    if (e.key === 'ArrowRight') targetIdx = (currentIdx + 1) % tabs.length;
    else if (e.key === 'ArrowLeft') targetIdx = (currentIdx - 1 + tabs.length) % tabs.length;
    else if (e.key === 'Home') targetIdx = 0;
    else if (e.key === 'End') targetIdx = tabs.length - 1;
    if (targetIdx !== null) {
      e.preventDefault();
      selectTab(tabs[targetIdx].id, true);
    }
  };

  const handleSelectCalcSide = (idx: number) => {
    setCalcSideIdx(idx);
    const s = signal.sides?.[idx];
    if (s) {
      setMyLineInput(
        isTotals
          ? s.market_line.toFixed(1)
          : s.market_line > 0
            ? `+${s.market_line.toFixed(1)}`
            : s.market_line.toFixed(1)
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

  return (
    <div className="pt-2.5 text-left">
      {/* Single-row accessible sub-tabs (selection follows focus, border-bottom indicator) */}
      <div
        role="tablist"
        aria-label={`Secciones de detalle para ${signal.recommended_side}`}
        className="details-tablist"
      >
        {tabs.map((tab, idx) => {
          const selected = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              ref={(el) => {
                tabRefs.current[tab.id] = el;
              }}
              id={`${idPrefix}-tab-${tab.id}`}
              type="button"
              role="tab"
              aria-selected={selected}
              tabIndex={selected ? 0 : -1}
              onClick={() => selectTab(tab.id)}
              onKeyDown={(e) => handleTabKeyDown(e, idx)}
              className="details-tab inline-flex min-h-[44px] items-center px-3.5 text-xs font-semibold text-[#9CA3AF] transition-colors hover:text-[#F3F4F6]"
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* TAB 1: RESUMEN (LineAxis + Spread EV + 3 Pillars + 1-line Context Capsule + Best Price) */}
      <div
        role="tabpanel"
        aria-labelledby={`${idPrefix}-tab-resumen`}
        hidden={activeTab !== 'resumen'}
      >
        <div className="space-y-4 pt-3.5">
          {/* 1-line compact context capsule + Best available line */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <button
              type="button"
              onClick={() => selectTab('bajas')}
              className="inline-flex min-h-[44px] flex-wrap items-center gap-x-2 gap-y-0.5 rounded-xl border border-white/[0.10] bg-white/[0.03] px-3 py-1.5 text-left text-xs text-[#D1D5DB] transition-colors hover:border-white/25 hover:text-[#F3F4F6]"
            >
              <CloudSun className="h-3.5 w-3.5 shrink-0 text-[#9CA3AF]" aria-hidden="true" />
              <span>{venueLabel}</span>
              {restLabel && (
                <>
                  <span className="text-white/25" aria-hidden="true">·</span>
                  <span>{restLabel}</span>
                </>
              )}
              <span className="text-white/25" aria-hidden="true">·</span>
              <span className={totalInjuries > 0 ? 'font-semibold text-rose-300' : 'text-[#9CA3AF]'}>
                {totalInjuries > 0
                  ? `${totalInjuries} ${totalInjuries === 1 ? 'baja' : 'bajas'}`
                  : 'Sin bajas'}
              </span>
              <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[#9CA3AF]" aria-hidden="true" />
            </button>

            {bestBook && (
              <button
                type="button"
                onClick={() => selectTab('mercado')}
                className="mono-nums inline-flex min-h-[44px] items-center gap-1.5 rounded-xl border border-teal-400/35 bg-teal-500/10 px-3 py-1.5 text-xs text-teal-200 transition-colors hover:border-teal-400/60"
              >
                <Award className="h-3.5 w-3.5 shrink-0 text-teal-300" aria-hidden="true" />
                <span className="text-[#D1D5DB]">Mejor línea:</span>
                <strong className="text-teal-300">
                  {bestBook.book} {formatLine(bestBook.line)} ({formatOdds(bestBook.odds)})
                </strong>
              </button>
            )}
          </div>

          {/* 3-marker Horizontal Line Axis (when not already shown in Hero) + Spread/Total EV */}
          <div
            className={
              hideLineAxis
                ? 'space-y-1.5'
                : 'grid grid-cols-1 gap-4 lg:grid-cols-2 lg:items-start'
            }
          >
            {!hideLineAxis && (
              <div>
                <LineAxis
                  openingLine={sideOpeningLine}
                  currentLine={signal.side_market_line}
                  modelLine={signal.side_fair_line}
                  edgePts={signal.stat_edge}
                  bookmaker={signal.bookmaker}
                  market={signal.market}
                  sideLabel={signal.recommended_side}
                  isSkip={isSkip}
                />
              </div>
            )}

            <div
              className={`space-y-1.5 ${
                hideLineAxis
                  ? ''
                  : 'border-t border-white/[0.08] pt-3 lg:border-t-0 lg:border-l lg:border-white/[0.08] lg:pt-0 lg:pl-4'
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-[#D1D5DB]">
                  {isTotals
                    ? isFirstHalf
                      ? 'EV del total 1H (el que decide)'
                      : 'EV del total (el que decide)'
                    : isFirstHalf
                      ? 'EV del spread 1H (el que decide)'
                      : 'EV del spread (el que decide)'}
                </span>
                <span className="text-[#9CA3AF]">estimado por el modelo</span>
              </div>
              <div className="flex flex-wrap items-baseline justify-between gap-3">
                <p className="mono-nums text-sm font-semibold text-[#F3F4F6]">
                  Prob. {signal.cover_prob_pct.toFixed(1)}%{' '}
                  <span className="text-xs font-normal text-[#9CA3AF]">
                    (impl. {signal.implied_prob_pct.toFixed(1)}%
                    {signal.push_prob_pct > 0 ? ` · empate ${signal.push_prob_pct.toFixed(1)}%` : ''})
                  </span>
                </p>
                <p
                  className={`mono-nums text-sm font-semibold ${
                    isSkip
                      ? 'text-[#9CA3AF]'
                      : signal.ev_pct > 0
                        ? 'text-teal-300'
                        : signal.ev_pct < 0
                          ? 'text-rose-400'
                          : 'text-[#D1D5DB]'
                  }`}
                >
                  EV {signal.ev_pct >= 0 ? `+${signal.ev_pct.toFixed(1)}%` : `−${Math.abs(signal.ev_pct).toFixed(1)}%`}{' '}
                  <span className="text-xs font-normal text-[#9CA3AF]">
                    ({formatOdds(signal.side_odds)})
                  </span>
                </p>
              </div>
              <p className="text-xs text-[#9CA3AF]">
                {cleanVerdictReason(signal.verdict_reason)}.
                {signal.key_number_crossed ? ` Cruzó número clave NFL #${signal.key_number_crossed}.` : ''}
              </p>
            </div>
          </div>

          {/* 3 numbered key reasons (Modelo · Mercado · Contexto y bajas) — scannable in 3 seconds */}
          {(() => {
            const edgeSigned =
              signal.stat_edge >= 0
                ? `+${signal.stat_edge.toFixed(1)}`
                : `−${Math.abs(signal.stat_edge).toFixed(1)}`;
            const evSigned =
              signal.ev_pct >= 0
                ? `+${signal.ev_pct.toFixed(1)}%`
                : `−${Math.abs(signal.ev_pct).toFixed(1)}%`;

            const reason1Text =
              signal.stat_edge > 0.05
                ? `El modelo proyecta ${formatLine(signal.side_fair_line)} frente al momio actual ${formatLine(signal.side_market_line)} (${edgeSigned} pts de ventaja · Prob. ${signal.cover_prob_pct.toFixed(1)}%, EV ${evSigned}).`
                : `Sin ventaja estadística frente al momio actual (${edgeSigned} pts · Prob. ${signal.cover_prob_pct.toFixed(1)}%, EV ${evSigned}).`;

            const contextParts: string[] = [];
            if (totalInjuries > 0) {
              const adjStr =
                signal.injury_adjustment >= 0
                  ? `+${signal.injury_adjustment.toFixed(1)}`
                  : `−${Math.abs(signal.injury_adjustment).toFixed(1)}`;
              contextParts.push(
                `${totalInjuries} ${totalInjuries === 1 ? 'baja reportada' : 'bajas reportadas'} (${awayAbbr} −${signal.away_injury_impact.toFixed(1)} · ${homeAbbr} −${signal.home_injury_impact.toFixed(1)} · ajuste neto local ${adjStr} pts)`
              );
            } else {
              contextParts.push('Sin bajas relevantes reportadas');
            }
            contextParts.push(venueLabel);
            if (restLabel) contextParts.push(restLabel);
            if (signal.key_number_crossed) {
              contextParts.push(`cruzó número clave NFL #${signal.key_number_crossed}`);
            }

            const marketNumCls =
              marketRead.tone === 'purple'
                ? 'border-[#8B5CF6]/45 bg-[#8B5CF6]/18 text-[#DDD6FE]'
                : marketRead.tone === 'teal'
                  ? 'border-teal-400/45 bg-teal-500/15 text-teal-300'
                  : marketRead.tone === 'rose'
                    ? 'border-rose-400/40 bg-rose-500/12 text-rose-200'
                    : marketRead.tone === 'amber'
                      ? 'border-amber-300/40 bg-amber-400/12 text-amber-200'
                      : 'border-white/15 bg-white/[0.05] text-[#D1D5DB]';

            const reasons = [
              {
                num: '1',
                title: 'Modelo',
                numCls:
                  signal.stat_edge > 0.05 && !isSkip
                    ? 'border-teal-400/45 bg-teal-500/15 text-teal-300'
                    : 'border-white/15 bg-white/[0.05] text-[#D1D5DB]',
                titleCls: signal.stat_edge > 0.05 && !isSkip ? 'text-teal-300' : 'text-[#D1D5DB]',
                body: reason1Text,
              },
              {
                num: '2',
                title: `Mercado · ${marketRead.badge}`,
                numCls: marketNumCls,
                titleCls:
                  marketRead.tone === 'purple'
                    ? 'text-[#C4B5FD]'
                    : marketRead.tone === 'teal'
                      ? 'text-teal-300'
                      : marketRead.tone === 'rose'
                        ? 'text-rose-200'
                        : 'text-[#D1D5DB]',
                body: marketRead.text,
              },
              {
                num: '3',
                title: 'Contexto y bajas',
                numCls:
                  totalInjuries > 0
                    ? 'border-rose-400/40 bg-rose-500/12 text-rose-200'
                    : 'border-white/15 bg-white/[0.05] text-[#D1D5DB]',
                titleCls: totalInjuries > 0 ? 'text-rose-200' : 'text-[#D1D5DB]',
                body: `${contextParts.join(' · ')}.`,
              },
            ];

            return (
              <ol
                aria-label="Resumen en 3 puntos clave"
                className="divide-y divide-white/[0.08] border-t border-white/[0.08]"
              >
                {reasons.map((item) => (
                  <li key={item.num} className="flex items-start gap-2.5 py-2.5">
                    <span
                      aria-hidden="true"
                      className={`mono-nums mt-0.5 inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-md border text-xs font-bold ${item.numCls}`}
                    >
                      {item.num}
                    </span>
                    <div className="min-w-0 text-xs leading-relaxed">
                      <p className={`font-semibold ${item.titleCls}`}>{item.title}</p>
                      <p className="mt-0.5 text-[#D1D5DB]">{item.body}</p>
                    </div>
                  </li>
                ))}
              </ol>
            );
          })()}

          {/* 3-pillar comparison (both sides) */}
          <div className="space-y-2.5 border-t border-white/[0.08] pt-3.5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <span className="text-xs font-semibold text-[#D1D5DB]">
                  Comparativa de 3 pilares (ambos lados)
                </span>
                <button
                  type="button"
                  onClick={() => setShowPillarInfo((v) => !v)}
                  aria-expanded={showPillarInfo}
                  aria-controls={pillarInfoId}
                  aria-label="Explicación de los 3 pilares"
                  className="icon-button inline-flex h-5 w-5 items-center justify-center rounded-full border border-white/15 bg-white/[0.04] text-[#D1D5DB] transition-colors hover:border-[#C8F135]/50 hover:text-[#C8F135]"
                >
                  <Info className="h-3 w-3" aria-hidden="true" />
                </button>
              </div>
              <span className="mono-nums text-xs text-[#9CA3AF]">
                {signal.confluence_score}/3 pilares
              </span>
            </div>

            {showPillarInfo && (
              <ul
                id={pillarInfoId}
                className="space-y-1 border-l-2 border-white/[0.15] pl-3 text-xs leading-snug text-[#D1D5DB]"
              >
                <li>
                  <strong className="text-teal-300">Edge (pts):</strong> ventaja en puntos del modelo sobre el momio actual (✓ supera mínimo, ~ leve, ✗ en contra).
                </li>
                <li>
                  <strong className="text-[#C4B5FD]">Sharp:</strong> dinero profesional (≥55% dinero, ≤50% tickets y +10% diferencia).
                </li>
                <li>
                  <strong className="text-teal-300">RLM:</strong> la línea se mueve a favor del lado con ≤45% de tickets.
                </li>
              </ul>
            )}

            <div className="grid grid-cols-1 gap-3 divide-y divide-white/[0.08] lg:grid-cols-2 lg:divide-y-0">
              {(signal.sides ?? []).map((side, idx) => {
                const shortName = isTotals ? side.team : side.team.split(' ').slice(-1)[0];
                const edgeVal = side.edge_pts;
                const fairBadge = side.pillars.fair_line
                  ? {
                      icon: '✓',
                      label: `Edge (+${edgeVal.toFixed(1)} pts)`,
                      cls: 'border-teal-400/45 bg-teal-500/15 text-teal-300',
                    }
                  : edgeVal > 0.05
                    ? {
                        icon: '~',
                        label: `Edge leve (+${edgeVal.toFixed(1)} pts)`,
                        cls: 'border-white/15 bg-white/[0.04] text-[#D1D5DB]',
                      }
                    : edgeVal < -0.05
                      ? {
                          icon: '✗',
                          label: `En contra (${edgeVal.toFixed(1)} pts)`,
                          cls: 'border-rose-400/35 bg-rose-500/12 text-rose-200',
                        }
                      : {
                          icon: '○',
                          label: 'Sin edge',
                          cls: 'border-white/10 text-[#9CA3AF]',
                        };

                return (
                  <div
                    key={side.key}
                    className={`pt-2.5 first:pt-0 lg:pt-0 ${
                      idx === 1 ? 'lg:border-l lg:border-white/[0.08] lg:pl-4' : ''
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        {!isTotals && <TeamLogo sport={signal.sport} team={side.team} size={22} priority="low" />}
                        <span className="text-xs font-bold text-[#F3F4F6]">
                          {shortName} {formatLine(side.market_line)}
                        </span>
                        <span className="mono-nums text-xs text-[#9CA3AF]">
                          modelo {formatLine(side.fair_line)}
                        </span>
                      </div>
                      <span className="mono-nums text-xs font-bold text-[#E5E7EB]">
                        {side.score}/3
                      </span>
                    </div>

                    <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className={`mono-nums inline-flex items-center gap-1 rounded border px-2 py-0.5 text-xs font-medium ${fairBadge.cls}`}>
                          <span aria-hidden="true">{fairBadge.icon}</span>
                          {fairBadge.label}
                        </span>
                        <span
                          className={`mono-nums inline-flex items-center gap-1 rounded border px-2 py-0.5 text-xs font-medium ${
                            side.pillars.sharp_money
                              ? 'border-[#8B5CF6]/50 bg-[#8B5CF6]/20 text-[#C4B5FD]'
                              : 'border-white/10 text-[#9CA3AF]'
                          }`}
                        >
                          <span aria-hidden="true">{side.pillars.sharp_money ? '✓' : '○'}</span>
                          Sharp
                        </span>
                        <span
                          className={`mono-nums inline-flex items-center gap-1 rounded border px-2 py-0.5 text-xs font-medium ${
                            side.pillars.rlm
                              ? 'border-teal-400/45 bg-teal-500/15 text-teal-300'
                              : 'border-white/10 text-[#9CA3AF]'
                          }`}
                        >
                          <span aria-hidden="true">{side.pillars.rlm ? '✓' : '○'}</span>
                          RLM
                        </span>
                      </div>

                      {side.bets_pct !== null && (
                        <span className="mono-nums text-xs text-[#9CA3AF]">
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
        </div>
      </div>

      {/* TAB 2: MERCADO (2-line plain-Spanish Market Read + Splits + Moneyline + Best/All Books) */}
      <div
        role="tabpanel"
        aria-labelledby={`${idPrefix}-tab-mercado`}
        hidden={activeTab !== 'mercado'}
      >
        <div className="space-y-4 pt-3.5">
          {/* Deterministic 2-line plain-Spanish market narrative */}
          <div className="rounded-xl border border-white/[0.08] bg-white/[0.03] px-3.5 py-3">
            <div className="flex flex-wrap items-center gap-2">
              <span className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${marketBadgeClass}`}>
                {marketRead.badge}
              </span>
              <span className="mono-nums text-xs text-[#9CA3AF]">
                Mov. línea {signal.line_move >= 0 ? `+${signal.line_move.toFixed(1)}` : `−${Math.abs(signal.line_move).toFixed(1)}`} pts
              </span>
            </div>
            <p className="mt-1.5 text-xs leading-relaxed text-[#E5E7EB]">
              {marketRead.text}
            </p>
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {/* Public vs Money Splits */}
            <div>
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
            </div>

            {/* Informative Moneyline with distinct sky-blue vs coral-orange probability bar */}
            {signal.moneyline && (
              <div className="border-t border-white/[0.08] pt-3 lg:border-t-0 lg:border-l lg:pt-0 lg:pl-4">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-medium text-[#9CA3AF]">
                    {isFirstHalf
                      ? 'EV del moneyline 1H (informativo) · Simulado 10,000 veces'
                      : 'EV del moneyline (informativo) · Simulado 10,000 veces'}
                  </span>
                  <span className="mono-nums text-[#9CA3AF]">
                    {isFirstHalf ? 'Marcador est. 1H' : 'Marcador est.'}{' '}
                    {signal.moneyline.projected_away_pts.toFixed(0)}–
                    {signal.moneyline.projected_home_pts.toFixed(0)}
                  </span>
                </div>

                <div className="mt-2 grid grid-cols-2 gap-3 text-xs">
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <TeamLogo sport={signal.sport} team={signal.away_team} size={22} priority="low" />
                      <span className="truncate font-medium text-[#D1D5DB]">
                        {signal.away_team.split(' ').slice(-1)[0]}
                      </span>
                      <span className="mono-nums shrink-0 font-bold text-[#38BDF8]">
                        {signal.moneyline.away_win_prob_pct.toFixed(0)}%
                      </span>
                    </div>
                    {signal.moneyline.away_market_odds !== null && (
                      <p className="mono-nums mt-0.5 flex flex-wrap items-center gap-x-1.5 text-xs text-[#9CA3AF]">
                        <span>ML {formatOdds(signal.moneyline.away_market_odds)}</span>
                        {signal.moneyline.away_ev_pct !== null && signal.moneyline.away_ev_pct > 2 ? (
                          <span className={isSkip ? 'text-[#9CA3AF]' : 'font-medium text-[#D1D5DB]'}>
                            +{signal.moneyline.away_ev_pct.toFixed(1)}% EV
                          </span>
                        ) : null}
                      </p>
                    )}
                  </div>

                  <div className="min-w-0 text-right">
                    <div className="flex items-center justify-end gap-1.5">
                      <span className="mono-nums shrink-0 font-bold text-[#FB923C]">
                        {signal.moneyline.home_win_prob_pct.toFixed(0)}%
                      </span>
                      <span className="truncate font-medium text-[#D1D5DB]">
                        {signal.home_team.split(' ').slice(-1)[0]}
                      </span>
                      <TeamLogo sport={signal.sport} team={signal.home_team} size={22} priority="low" />
                    </div>
                    {signal.moneyline.home_market_odds !== null && (
                      <p className="mono-nums mt-0.5 flex flex-wrap items-center justify-end gap-x-1.5 text-xs text-[#9CA3AF]">
                        {signal.moneyline.home_ev_pct !== null && signal.moneyline.home_ev_pct > 2 ? (
                          <span className={isSkip ? 'text-[#9CA3AF]' : 'font-medium text-[#D1D5DB]'}>
                            +{signal.moneyline.home_ev_pct.toFixed(1)}% EV
                          </span>
                        ) : null}
                        <span>ML {formatOdds(signal.moneyline.home_market_odds)}</span>
                      </p>
                    )}
                  </div>
                </div>

                <div
                  role="img"
                  aria-label={`Probabilidad de victoria: ${signal.away_team} ${signal.moneyline.away_win_prob_pct.toFixed(0)}%, ${signal.home_team} ${signal.moneyline.home_win_prob_pct.toFixed(0)}%`}
                  className="mt-2 flex h-2 w-full gap-[2px] overflow-hidden rounded-full bg-[#090A0D]"
                >
                  <div
                    className={`h-full rounded-l-full transition-[width] duration-300 ${
                      signal.moneyline.away_win_prob_pct >= signal.moneyline.home_win_prob_pct
                        ? 'bg-[#38BDF8]'
                        : 'bg-[#38BDF8]/75'
                    }`}
                    style={{ width: `${signal.moneyline.away_win_prob_pct}%` }}
                  />
                  <div
                    className={`h-full rounded-r-full transition-[width] duration-300 ${
                      signal.moneyline.home_win_prob_pct >= signal.moneyline.away_win_prob_pct
                        ? 'bg-[#FB923C]'
                        : 'bg-[#FB923C]/75'
                    }`}
                    style={{ width: `${signal.moneyline.home_win_prob_pct}%` }}
                  />
                </div>
              </div>
            )}
          </div>

          {/* Multi-bookmaker lines on recommended side, highlighting best available line */}
          {!loadingHistory && bookQuotes.length > 0 && (
            <div className="border-t border-white/[0.08] pt-3.5">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
                <p className="font-semibold text-[#D1D5DB]">
                  Comparativa por casa ({signal.recommended_side.split(' ')[0]})
                </p>
                {bestBook && (
                  <span className="mono-nums text-teal-300">
                    Mejor precio: {bestBook.book} {formatLine(bestBook.line)} ({formatOdds(bestBook.odds)})
                  </span>
                )}
              </div>
              <div className="flex flex-wrap gap-2">
                {bookQuotes.map((q) => {
                  const isBest = bestBook?.book === q.book;
                  return (
                    <span
                      key={q.book}
                      className={`mono-nums inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs ${
                        isBest
                          ? 'border-teal-400/45 bg-teal-500/14 text-teal-200'
                          : 'border-white/[0.10] bg-white/[0.03] text-[#E5E7EB]'
                      }`}
                    >
                      <span className={isBest ? 'font-semibold text-teal-300' : 'text-[#9CA3AF]'}>
                        {q.book}:
                      </span>
                      <strong>
                        {formatLine(q.line)} ({formatOdds(q.odds)})
                      </strong>
                    </span>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* TAB 3: BAJAS Y MATCHUP (Grouped Injuries without truncation + Defensive Context) */}
      <div
        role="tabpanel"
        aria-labelledby={`${idPrefix}-tab-bajas`}
        hidden={activeTab !== 'bajas'}
      >
        <div className="space-y-4 pt-3.5">
          {totalInjuries > 0 ? (
            <div>
              <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="inline-flex items-center gap-1.5 font-semibold text-[#E5E7EB]">
                  <Stethoscope className="h-3.5 w-3.5 text-rose-300" aria-hidden="true" />
                  Bajas por equipo · <span className="font-normal text-[#9CA3AF]">{verifiedLabel}</span>
                </span>
                <span className="mono-nums text-rose-200">
                  Ajuste neto local: {signal.injury_adjustment >= 0 ? `+${signal.injury_adjustment.toFixed(1)}` : signal.injury_adjustment.toFixed(1)} pts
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
                        <TeamLogo sport={signal.sport} team={side.label} size={20} lazy />
                        <span className="mono-nums text-[#9CA3AF]">{side.abbr}</span>
                        <span>{side.label}</span>
                      </span>
                      <span className="mono-nums text-[#9CA3AF]">-{side.imp.toFixed(1)} pts</span>
                    </div>
                    {side.items.length > 0 ? (
                      <ul className="space-y-1">
                        {side.items.slice(0, 6).map((inj) => (
                          <li
                            key={`${side.label}-${inj.player_name}`}
                            className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-xs text-[#D1D5DB]"
                          >
                            <span>
                              <strong className="font-medium text-[#F3F4F6]">{inj.player_name}</strong>
                              {inj.position ? ` (${inj.position})` : ''}
                            </span>
                            <span className="mono-nums shrink-0 text-rose-200">
                              {inj.status} · -{inj.impact_points.toFixed(1)} pts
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
          ) : (
            <p className="text-xs text-[#9CA3AF]">
              Sin bajas relevantes reportadas para este partido ({verifiedLabel}).
            </p>
          )}

          {hasDefensiveContext && (
            <div className="border-t border-white/[0.08] pt-3.5">
              <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="inline-flex items-center gap-1.5 font-semibold text-[#E5E7EB]">
                  <Shield className="h-3.5 w-3.5 text-[#A78BFA]" aria-hidden="true" />
                  {signal.sport === 'NFL'
                    ? 'Defensa vs posición (matchup NFL)'
                    : 'Tendencias defensivas del matchup (NBA)'}
                </span>
                <span className="text-[#9CA3AF]">Solo informativo · no altera la línea</span>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                {[
                  { label: signal.away_team, items: signal.away_defensive_context ?? [] },
                  { label: signal.home_team, items: signal.home_defensive_context ?? [] },
                ].map((side) => (
                  <div key={side.label} className="space-y-1.5">
                    <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#F3F4F6]">
                      <TeamLogo sport={signal.sport} team={side.label} size={20} lazy />
                      <span>{side.label}</span>
                    </span>
                    {side.items.length > 0 ? (
                      <ul className="space-y-1">
                        {side.items.map((ctx) => (
                          <li
                            key={`${side.label}-${ctx.metric_key}`}
                            className="flex items-start justify-between gap-2 text-xs text-[#D1D5DB]"
                          >
                            <span className="leading-snug">{ctx.label_es}</span>
                            <span
                              className={`mono-nums shrink-0 font-semibold ${
                                ctx.category === 'vulnerability' ? 'text-rose-300' : 'text-teal-300'
                              }`}
                            >
                              #{ctx.rank}
                            </span>
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p className="text-xs text-[#9CA3AF]">Sin tendencias extremas en el top 8</p>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* TAB 4: CALC. MX (Novibet / Playdoit / Draftea EV + Capped ¼ Kelly Calculator) */}
      <div
        role="tabpanel"
        aria-labelledby={`${idPrefix}-tab-calc`}
        hidden={activeTab !== 'calc'}
      >
        <div
          role="group"
          aria-labelledby={calcHeadingId}
          className="pt-3.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p id={calcHeadingId} className="text-xs font-semibold text-[#D1D5DB]">
              {isFirstHalf ? 'Calculadora de EV 1H en tu casa (MX)' : 'Calculadora de EV en tu casa (MX)'}
            </p>
            {signal.sides && signal.sides.length === 2 && (
              <div className="inline-flex rounded-lg border border-white/[0.12] bg-[#090A0D] p-0.5">
                {signal.sides.map((s, idx) => (
                  <button
                    key={s.key}
                    type="button"
                    onClick={() => handleSelectCalcSide(idx)}
                    className={`mono-nums inline-flex min-h-[44px] items-center rounded-md px-3 text-xs font-semibold transition-colors ${
                      calcSideIdx === idx
                        ? 'bg-[#C8F135] text-[#090A0D]'
                        : 'text-[#D1D5DB] hover:text-[#F3F4F6]'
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
              <label htmlFor={bookSelectId} className="block text-xs text-[#9CA3AF]">
                Casa
              </label>
              <select
                id={bookSelectId}
                name="bookmaker"
                value={myBook}
                onChange={(e) => setMyBook(e.target.value as 'Novibet' | 'Playdoit' | 'Draftea')}
                className="mono-nums mt-1 min-h-[44px] w-full rounded-lg border border-white/[0.14] bg-[#090A0D]/80 px-2.5 py-2 text-base text-[#F3F4F6] sm:text-xs"
              >
                <option value="Novibet">Novibet</option>
                <option value="Playdoit">Playdoit</option>
                <option value="Draftea">Draftea</option>
              </select>
            </div>
            <div>
              <label htmlFor={lineInputId} className="block text-xs text-[#9CA3AF]">
                {isTotals
                  ? `Total (${activeCalcSide?.team ?? signal.recommended_team})`
                  : `Spread (${(activeCalcSide?.team ?? signal.recommended_team).split(' ').slice(-1)[0]})`}
              </label>
              <div className="mt-1 flex items-center gap-1.5">
                <input
                  id={lineInputId}
                  name="line"
                  type="text"
                  inputMode="text"
                  autoCorrect="off"
                  autoCapitalize="none"
                  spellCheck={false}
                  enterKeyHint="next"
                  value={myLineInput}
                  onChange={(e) => setMyLineInput(e.target.value)}
                  placeholder={isTotals ? '48.5' : '+1.5 o -3.5'}
                  className="mono-nums min-h-[44px] min-w-0 flex-1 rounded-lg border border-white/[0.14] bg-[#090A0D]/80 px-2.5 py-2 text-base text-[#F3F4F6] sm:text-xs"
                />
                {!isTotals && (
                  <button
                    type="button"
                    onClick={() => setMyLineInput((v) => toggleNumericSign(v))}
                    aria-label="Cambiar signo del spread"
                    className="mono-nums inline-flex min-h-[44px] min-w-[44px] shrink-0 items-center justify-center rounded-lg border border-white/[0.14] bg-[#090A0D]/80 text-xs font-bold text-[#D1D5DB] hover:border-[#C8F135]/50 hover:text-[#C8F135]"
                  >
                    ±
                  </button>
                )}
              </div>
            </div>
            <div>
              <label htmlFor={oddsInputId} className="block text-xs text-[#9CA3AF]">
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
                  className="mono-nums min-h-[44px] min-w-0 flex-1 rounded-lg border border-white/[0.14] bg-[#090A0D]/80 px-2.5 py-2 text-base text-[#F3F4F6] sm:text-xs"
                />
                <button
                  type="button"
                  onClick={() => setMyOddsInput((v) => toggleNumericSign(v))}
                  aria-label="Cambiar signo del momio"
                  className="mono-nums inline-flex min-h-[44px] min-w-[44px] shrink-0 items-center justify-center rounded-lg border border-white/[0.14] bg-[#090A0D]/80 text-xs font-bold text-[#D1D5DB] hover:border-[#C8F135]/50 hover:text-[#C8F135]"
                >
                  ±
                </button>
              </div>
              <p id={oddsHelpId} className="mt-1 text-xs text-[#9CA3AF]">
                Americano (-110, +105) o decimal (1.91)
              </p>
            </div>
          </div>

          {(() => {
            const parsedLine = parseFloat(myLineInput);
            const oddsInfo = parseOddsToProfitMultiplier(myOddsInput);
            if (Number.isNaN(parsedLine) || !oddsInfo) {
              return (
                <p className="mt-2 text-xs text-[#9CA3AF]">
                  Ingresa una línea válida y un momio americano (ej. -110, +105) o decimal (ej. 1.91).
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
              const sigma = isFirstHalf
                ? signal.sport === 'NFL'
                  ? 9.8
                  : 13.8
                : signal.sport === 'NFL'
                  ? 13.8
                  : 19.5;
              if (calcKey === 'over') {
                pWin = isWhole
                  ? 1 - normalCdf((parsedLine + 0.5 - calcFair) / sigma)
                  : 1 - normalCdf((parsedLine - calcFair) / sigma);
                pLoss = isWhole ? normalCdf((parsedLine - 0.5 - calcFair) / sigma) : 1 - pWin;
                customEdge = calcFair - parsedLine;
              } else {
                pWin = isWhole
                  ? normalCdf((parsedLine - 0.5 - calcFair) / sigma)
                  : normalCdf((parsedLine - calcFair) / sigma);
                pLoss = isWhole ? 1 - normalCdf((parsedLine + 0.5 - calcFair) / sigma) : 1 - pWin;
                customEdge = parsedLine - calcFair;
              }
            } else {
              const sigma = isFirstHalf
                ? signal.sport === 'NFL'
                  ? 9.6
                  : 8.4
                : signal.sport === 'NFL'
                  ? 13.5
                  : 11.8;
              const expectedMargin = -calcFair;
              pWin = isWhole
                ? 1 - normalCdf((-parsedLine + 0.5 - expectedMargin) / sigma)
                : 1 - normalCdf((-parsedLine - expectedMargin) / sigma);
              pLoss = isWhole ? normalCdf((-parsedLine - 0.5 - expectedMargin) / sigma) : 1 - pWin;
              customEdge = parsedLine - calcFair;
            }
            const ev = pWin * oddsInfo.b - pLoss;
            const evPct = ev * 100;
            const fullKelly = Math.max(0, ev / oddsInfo.b);
            const qKelly = Math.min(1.5, Math.max(0, 0.25 * fullKelly * 100));
            const edgeMin = isTotals
              ? isFirstHalf
                ? signal.sport === 'NFL'
                  ? 1.5
                  : 2.0
                : signal.sport === 'NFL'
                  ? 2.0
                  : 3.0
              : isFirstHalf
                ? signal.sport === 'NFL'
                  ? 1.0
                  : 1.5
                : signal.sport === 'NFL'
                  ? 1.5
                  : 2.0;
            const calcFairOk = customEdge >= edgeMin;
            const calcScore = (calcFairOk ? 1 : 0) + (calcSharp ? 1 : 0) + (calcRlm ? 1 : 0);
            const customVerdict = signal.injury_shock
              ? 'Skip'
              : calcScore === 3 && evPct > 0
                ? 'Pick'
                : calcScore === 2 && (evPct > 0 || !calcFairOk)
                  ? 'Pick'
                  : evPct > 0 && calcScore >= 1
                    ? 'Valor'
                    : 'Skip';

            return (
              <div className="mt-3 grid grid-cols-2 gap-2.5 border-t border-white/[0.08] pt-2.5 text-xs sm:grid-cols-3">
                <div>
                  <p className="text-[#9CA3AF]">Prob. vs impl.</p>
                  <p className="mono-nums font-semibold text-[#F3F4F6]">
                    {(pWin * 100).toFixed(1)}% / {oddsInfo.impliedPct.toFixed(1)}%
                  </p>
                </div>
                <div className="text-right sm:text-left">
                  <p className="text-[#9CA3AF]">EV ({myBook})</p>
                  <p
                    className={`mono-nums font-bold ${
                      evPct > 0 ? 'text-teal-300' : evPct < 0 ? 'text-rose-400' : 'text-[#9CA3AF]'
                    }`}
                  >
                    {evPct >= 0 ? `+${evPct.toFixed(1)}%` : `−${Math.abs(evPct).toFixed(1)}%`} ({customEdge >= 0 ? `+${customEdge.toFixed(1)}` : `−${Math.abs(customEdge).toFixed(1)}`} pts)
                  </p>
                </div>
                <div className="col-span-2 flex items-center justify-between border-t border-white/[0.08] pt-2 sm:col-span-1 sm:block sm:border-t-0 sm:pt-0 sm:text-right">
                  <p className="text-[#9CA3AF]">Stake sugerido</p>
                  <p
                    className={`mono-nums font-bold ${
                      customVerdict === 'Pick'
                        ? 'text-teal-300'
                        : customVerdict === 'Valor'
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
      </div>
    </div>
  );
}
