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
import {
  buildSignalSummaryContext,
  extractBookQuotes,
  formatOdds,
  formatSpread,
} from '../utils/signalSummary';
import { fetchStaticGameHistory } from '../utils/staticFallback';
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

const MX_ODDS_PRESETS: { am: number; dec: string }[] = [
  { am: -105, dec: '1.95' },
  { am: -110, dec: '1.91' },
  { am: -115, dec: '1.87' },
  { am: -120, dec: '1.83' },
];

const OPENING_PRIOR_WEIGHT = 0.15;

function evaluateLineOdds(params: {
  line: number;
  oddsMultiplier: { b: number; impliedPct: number };
  calcKey: string;
  calcFair: number;
  openingLine?: number | null;
  sport: 'NFL' | 'NBA';
  isTotals: boolean;
  isFirstHalf: boolean;
}): { pWin: number; pLoss: number; ev: number; evPct: number; customEdge: number } {
  const { line, oddsMultiplier, calcKey, calcFair, openingLine, sport, isTotals, isFirstHalf } = params;
  const effectiveFair =
    openingLine !== undefined && openingLine !== null && Number.isFinite(openingLine)
      ? (1 - OPENING_PRIOR_WEIGHT) * calcFair + OPENING_PRIOR_WEIGHT * openingLine
      : calcFair;
  const isWhole = Math.abs(line - Math.round(line)) < 1e-6;
  let pWin: number;
  let pLoss: number;
  let customEdge: number;

  if (isTotals) {
    const sigma = isFirstHalf
      ? sport === 'NFL'
        ? 9.8
        : 13.8
      : sport === 'NFL'
        ? 13.8
        : 19.5;
    if (calcKey === 'over') {
      pWin = isWhole
        ? 1 - normalCdf((line + 0.5 - effectiveFair) / sigma)
        : 1 - normalCdf((line - effectiveFair) / sigma);
      pLoss = isWhole ? normalCdf((line - 0.5 - effectiveFair) / sigma) : 1 - pWin;
      customEdge = calcFair - line;
    } else {
      pWin = isWhole
        ? normalCdf((line - 0.5 - effectiveFair) / sigma)
        : normalCdf((line - effectiveFair) / sigma);
      pLoss = isWhole ? 1 - normalCdf((line + 0.5 - effectiveFair) / sigma) : 1 - pWin;
      customEdge = line - calcFair;
    }
  } else {
    const sigma = isFirstHalf
      ? sport === 'NFL'
        ? 9.6
        : 8.4
      : sport === 'NFL'
        ? 13.5
        : 11.8;
    const expectedMargin = -effectiveFair;
    pWin = isWhole
      ? 1 - normalCdf((-line + 0.5 - expectedMargin) / sigma)
      : 1 - normalCdf((-line - expectedMargin) / sigma);
    pLoss = isWhole ? normalCdf((-line - 0.5 - expectedMargin) / sigma) : 1 - pWin;
    customEdge = line - calcFair;
  }

  const ev = pWin * oddsMultiplier.b - pLoss;
  return { pWin, pLoss, ev, evPct: ev * 100, customEdge };
}

function formatBreakevenOdds(pWin: number, pLoss: number): { american: string; decimal: string } | null {
  if (pWin <= 0.02 || pLoss <= 0.02) return null;
  const bMin = pLoss / pWin;
  const dec = 1 + bMin;
  if (!Number.isFinite(dec) || dec < 1.02 || dec > 50) return null;
  const am = bMin < 1 ? -Math.round(100 / bMin) : Math.round(bMin * 100);
  return {
    american: am > 0 ? `+${am}` : `${am}`,
    decimal: dec.toFixed(2),
  };
}

function findTightestPlayableLine(params: {
  marketLine: number;
  calcKey: string;
  calcFair: number;
  openingLine?: number | null;
  sport: 'NFL' | 'NBA';
  isTotals: boolean;
  isFirstHalf: boolean;
}): number | null {
  const { marketLine, calcKey, calcFair, openingLine, sport, isTotals, isFirstHalf } = params;
  const stdOdds = { b: 100 / 110, impliedPct: (110 / 210) * 100 };
  const baseHalf = Math.round(marketLine * 2) / 2;
  const isOver = isTotals && calcKey === 'over';

  // Walk from tighter lines to easier lines or vice-versa to find the exact boundary where EV > 0% at -110
  let bestBoundary: number | null = null;
  for (let step = -30; step <= 30; step += 1) {
    const candidate = Number((baseHalf + step * 0.5).toFixed(1));
    if (isTotals && candidate <= 0) continue;
    const res = evaluateLineOdds({
      line: candidate,
      oddsMultiplier: stdOdds,
      calcKey,
      calcFair,
      openingLine,
      sport,
      isTotals,
      isFirstHalf,
    });
    if (res.evPct > 0.05) {
      if (bestBoundary === null) {
        bestBoundary = candidate;
      } else if (isOver) {
        // Higher total is tighter for OVER
        if (candidate > bestBoundary) bestBoundary = candidate;
      } else {
        // Lower line is tighter for Spreads and UNDER
        if (candidate < bestBoundary) bestBoundary = candidate;
      }
    }
  }
  return bestBoundary;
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

  const summaryCtx = useMemo(() => buildSignalSummaryContext(signal), [signal]);
  const {
    isSkip,
    sideBets,
    sideMoney,
    oppBets,
    oppMoney,
    opponentTeam,
    rlmConfirms,
    sharpConfirms,
    sharpOpposes,
    awayAbbr,
    homeAbbr,
    totalInjuries,
    venueLabel,
    restLabel,
    sideOpeningLine,
    marketRead,
    reason1Text,
    reason3Text,
    cleanedVerdictReason,
  } = summaryCtx;

  const verifiedLabel = formatVerifiedAgo(lastUpdatedAt, nowMs);
  const hasDefensiveContext =
    (signal.away_defensive_context?.length ?? 0) > 0 ||
    (signal.home_defensive_context?.length ?? 0) > 0;

  const { quotes: bookQuotes, bestBook } = useMemo(
    () => extractBookQuotes(historyData, signal),
    [historyData, signal]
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
                {cleanedVerdictReason}
              </p>
            </div>
          </div>

          {/* 3 numbered key reasons (Modelo · Mercado · Contexto y bajas) — scannable in 3 seconds */}
          {(() => {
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
                body: reason3Text,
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

                      {side.bets_pct !== null && ((signal.home_bets_pct ?? 0) + (signal.away_bets_pct ?? 0) > 0) && (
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

      {/* TAB 4: CALC. MX (Precomputed MX EV+ Matrix + Price Limits + Custom Override) */}
      <div
        role="tabpanel"
        aria-labelledby={`${idPrefix}-tab-calc`}
        hidden={activeTab !== 'calc'}
      >
        {(() => {
          const calcKey = activeCalcSide?.key ?? signal.side_key;
          const calcFair = activeCalcSide?.fair_line ?? signal.side_fair_line;
          const calcMarketLine = activeCalcSide?.market_line ?? signal.side_market_line;
          const calcOpeningLine =
            activeCalcSide?.opening_line ??
            (isTotals
              ? signal.opening_line
              : calcKey === 'away'
                ? -signal.opening_line
                : signal.opening_line);
          const calcSharp = activeCalcSide ? activeCalcSide.pillars.sharp_money : sharpConfirms;
          const calcRlm = activeCalcSide ? activeCalcSide.pillars.rlm : rlmConfirms;
          const activeOppSide =
            signal.sides?.length === 2 ? signal.sides[calcSideIdx === 0 ? 1 : 0] : null;
          const oppHasMarketSignal = activeOppSide
            ? activeOppSide.pillars.sharp_money || activeOppSide.pillars.rlm
            : (signal.rlm_detected && signal.rlm_side !== null && signal.rlm_side !== calcKey) ||
              (signal.sharp_money_detected && signal.sharp_side !== null && signal.sharp_side !== calcKey);
          const calcTeamShort = isTotals
            ? (activeCalcSide?.team ?? signal.recommended_team)
            : (activeCalcSide?.team ?? signal.recommended_team).split(' ').slice(-1)[0];
          const isOver = isTotals && calcKey === 'over';

          const stdOdds = { b: 100 / 110, impliedPct: (110 / 210) * 100 };
          const currentEval = evaluateLineOdds({
            line: calcMarketLine,
            oddsMultiplier: stdOdds,
            calcKey,
            calcFair,
            openingLine: calcOpeningLine,
            sport: signal.sport,
            isTotals,
            isFirstHalf,
          });
          const breakevenCurrent = formatBreakevenOdds(currentEval.pWin, currentEval.pLoss);
          const limitLineAt110 = findTightestPlayableLine({
            marketLine: calcMarketLine,
            calcKey,
            calcFair,
            openingLine: calcOpeningLine,
            sport: signal.sport,
            isTotals,
            isFirstHalf,
          });

          // 5 neighboring half-point lines ordered from most favorable (top) to tightest (bottom)
          const offsets = isOver ? [-1, -0.5, 0, 0.5, 1] : [1, 0.5, 0, -0.5, -1];
          const matrixLines = offsets
            .map((delta) => Number((calcMarketLine + delta).toFixed(1)))
            .filter((val) => !isTotals || val > 0);

          const parsedLine = parseFloat(myLineInput);
          const oddsInfo = parseOddsToProfitMultiplier(myOddsInput);
          const parsedOddsNum = Number(myOddsInput.trim());

          return (
            <div
              role="group"
              aria-labelledby={calcHeadingId}
              className="space-y-3.5 pt-3.5"
            >
              {/* Header + Side Toggle */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p id={calcHeadingId} className="text-xs font-semibold text-[#D1D5DB]">
                  {isFirstHalf
                    ? 'Referencia rápida de EV+ 1H para casas MX'
                    : 'Referencia rápida de EV+ para casas MX'}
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

              {/* Price Limit Banner (instant 1-second Novibet / Playdoit / Draftea decision) */}
              <div
                className={`rounded-xl border px-3.5 py-2.5 text-xs ${
                  currentEval.evPct > 0
                    ? 'border-teal-400/35 bg-teal-500/10'
                    : 'border-white/[0.10] bg-[#090A0D]/70'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-[#F3F4F6]">
                    Precio límite · {calcTeamShort} (Novibet / Playdoit / Draftea)
                  </span>
                  <span
                    className={`mono-nums font-bold ${
                      currentEval.evPct > 0 ? 'text-teal-300' : 'text-rose-300'
                    }`}
                  >
                    {currentEval.evPct > 0
                      ? `EV+ en ${formatLine(calcMarketLine)} (${currentEval.evPct >= 0 ? '+' : ''}${currentEval.evPct.toFixed(1)}% a -110)`
                      : `Sin EV+ en ${formatLine(calcMarketLine)} a -110`}
                  </span>
                </div>
                <div className="mt-1.5 flex flex-wrap items-center gap-x-4 gap-y-1 text-[#D1D5DB]">
                  {breakevenCurrent && (
                    <span className="mono-nums">
                      En <strong>{formatLine(calcMarketLine)}</strong>:{' '}
                      {currentEval.evPct > 0 ? 'conviene hasta ' : 'necesitas al menos '}
                      <strong className={currentEval.evPct > 0 ? 'text-teal-300' : 'text-[#F3F4F6]'}>
                        {breakevenCurrent.american} ({breakevenCurrent.decimal})
                      </strong>
                    </span>
                  )}
                  {limitLineAt110 !== null && (
                    <span className="mono-nums">
                      A <strong>-110 (1.91)</strong>:{' '}
                      {currentEval.evPct > 0 ? 'aguanta hasta ' : 'necesitas al menos '}
                      <strong className={currentEval.evPct > 0 ? 'text-teal-300' : 'text-[#F3F4F6]'}>
                        {formatLine(limitLineAt110)}
                      </strong>
                    </span>
                  )}
                </div>
              </div>

              {/* 5x4 Precomputed EV+ Matrix (zero typing; 1 tap selects into custom summary) */}
              <div
                tabIndex={0}
                role="region"
                aria-labelledby={`${idPrefix}-mx-matrix-caption`}
                className="overflow-x-auto rounded-xl border border-white/[0.10] bg-[#090A0D]/60"
              >
                <table className="w-full border-separate border-spacing-0 text-xs">
                  <caption id={`${idPrefix}-mx-matrix-caption`} className="visually-hidden">
                    Matriz rápida de EV estimado para {calcTeamShort} según línea y momio en casas de México
                  </caption>
                  <thead>
                    <tr className="text-[#9CA3AF]">
                      <th scope="col" className="border-b border-white/[0.08] px-1.5 py-2 text-left font-medium sm:px-2.5">
                        {isTotals ? 'Total' : 'Línea'}
                      </th>
                      {MX_ODDS_PRESETS.map((preset) => (
                        <th key={preset.am} scope="col" className="mono-nums border-b border-white/[0.08] px-0.5 py-2 text-center font-medium sm:px-1.5">
                          <span className="block text-[11px] font-semibold text-[#D1D5DB] sm:text-xs">{preset.am}</span>
                          <span className="text-[10px] font-normal text-[#9CA3AF] sm:text-[11px]">{preset.dec}</span>
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {matrixLines.map((rowLine, rowIdx) => {
                      const isCurrentRow = Math.abs(rowLine - calcMarketLine) < 1e-6;
                      const rowLineStr = formatLine(rowLine);
                      const rowBorderCls = rowIdx > 0 ? 'border-t border-white/[0.06]' : '';
                      return (
                        <tr
                          key={rowLine}
                          className={isCurrentRow ? 'bg-white/[0.04]' : undefined}
                        >
                          <th
                            scope="row"
                            className={`mono-nums whitespace-nowrap px-1.5 py-1.5 text-left text-[11px] font-semibold text-[#F3F4F6] sm:px-2.5 sm:text-xs ${rowBorderCls}`}
                          >
                            <span>{rowLineStr}</span>
                            {isCurrentRow && (
                              <span className="mt-0.5 block w-fit rounded bg-[#C8F135]/15 px-1 py-0.5 text-[9px] leading-none font-bold text-[#C8F135] sm:mt-0 sm:ml-1.5 sm:inline-block sm:px-1.5 sm:text-[10px]">
                                Actual
                              </span>
                            )}
                          </th>
                          {MX_ODDS_PRESETS.map((preset) => {
                            const b = 100 / Math.abs(preset.am);
                            const cell = evaluateLineOdds({
                              line: rowLine,
                              oddsMultiplier: { b, impliedPct: (1 / (1 + b)) * 100 },
                              calcKey,
                              calcFair,
                              openingLine: calcOpeningLine,
                              sport: signal.sport,
                              isTotals,
                              isFirstHalf,
                            });
                            const isSelected =
                              !Number.isNaN(parsedLine) &&
                              Math.abs(parsedLine - rowLine) < 1e-6 &&
                              Number.isFinite(parsedOddsNum) &&
                              Math.abs(parsedOddsNum - preset.am) < 1e-6;
                            const evStr =
                              cell.evPct >= 0
                                ? `+${cell.evPct.toFixed(1)}%`
                                : `−${Math.abs(cell.evPct).toFixed(1)}%`;
                            const toneCls =
                              cell.evPct >= 5
                                ? 'border-teal-400/35 bg-teal-500/14 text-teal-300 font-bold'
                                : cell.evPct > 0
                                  ? 'border-teal-400/20 bg-teal-500/10 text-teal-200 font-semibold'
                                  : 'border-transparent bg-transparent text-[#9CA3AF] font-medium';

                            return (
                              <td key={preset.am} className={`p-0.5 text-center sm:p-1 ${rowBorderCls}`}>
                                <button
                                  type="button"
                                  onClick={() => {
                                    setMyLineInput(rowLineStr);
                                    setMyOddsInput(`${preset.am}`);
                                  }}
                                  aria-label={`Línea ${rowLineStr} con momio ${preset.am} (${preset.dec}): EV ${evStr}`}
                                  aria-pressed={isSelected}
                                  className={`mono-nums inline-flex min-h-[44px] w-full items-center justify-center rounded-lg border px-0.5 text-[11px] transition-colors hover:border-[#C8F135]/50 sm:px-1.5 sm:text-xs ${toneCls} ${
                                    isSelected ? 'ring-1 ring-[#C8F135]' : ''
                                  }`}
                                >
                                  {evStr}
                                </button>
                              </td>
                            );
                          })}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* Manual Custom Override (for any unusual line or odds outside the quick matrix) */}
              <div className="border-t border-white/[0.08] pt-3">
                <p className="text-xs font-medium text-[#9CA3AF]">
                  ¿Otro momio o línea exacta? Ajústalo aquí:
                </p>
                <div className="mt-2 grid grid-cols-1 gap-2.5 sm:grid-cols-3">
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
                      {isTotals ? `Total (${calcTeamShort})` : `Spread (${calcTeamShort})`}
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

                {Number.isNaN(parsedLine) || !oddsInfo ? (
                  <p className="mt-2 text-xs text-[#9CA3AF]">
                    Ingresa una línea válida y un momio americano (ej. -110, +105) o decimal (ej. 1.91).
                  </p>
                ) : (() => {
                  const custom = evaluateLineOdds({
                    line: parsedLine,
                    oddsMultiplier: oddsInfo,
                    calcKey,
                    calcFair,
                    openingLine: calcOpeningLine,
                    sport: signal.sport,
                    isTotals,
                    isFirstHalf,
                  });
                  const fullKelly = Math.max(0, custom.ev / oddsInfo.b);
                  const rawQuarterKelly = Math.max(0, 0.25 * fullKelly * 100);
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
                  const tier2EdgeMin = Number((edgeMin * 1.5).toFixed(2));
                  const adverseMoveLimit = isTotals
                    ? isFirstHalf
                      ? 1.0
                      : 1.5
                    : isFirstHalf
                      ? 0.5
                      : 1.0;
                  const marketAgainst = isTotals
                    ? (calcKey === 'over' && signal.line_move <= -adverseMoveLimit) ||
                      (calcKey === 'under' && signal.line_move >= adverseMoveLimit)
                    : (calcKey === 'home' && signal.line_move >= adverseMoveLimit) ||
                      (calcKey === 'away' && signal.line_move <= -adverseMoveLimit);
                  const roundedCustomEdge = Math.round(custom.customEdge * 100) / 100;
                  const calcFairOk = roundedCustomEdge >= edgeMin;
                  const calcScore = (calcFairOk ? 1 : 0) + (calcSharp ? 1 : 0) + (calcRlm ? 1 : 0);

                  let customVerdict: 'Pick' | 'Valor' | 'Skip';
                  let suggestedStake: number;
                  if (signal.injury_shock || oppHasMarketSignal) {
                    customVerdict = 'Skip';
                    suggestedStake = 0;
                  } else if (calcScore === 3 && custom.evPct > 0) {
                    customVerdict = 'Pick';
                    suggestedStake = Math.min(1.0, rawQuarterKelly);
                  } else if (calcScore === 2) {
                    if (!calcFairOk) {
                      customVerdict = 'Pick';
                      suggestedStake = 0.5;
                    } else if (custom.evPct > 0) {
                      customVerdict = 'Pick';
                      suggestedStake = Math.min(0.75, rawQuarterKelly);
                    } else {
                      customVerdict = 'Skip';
                      suggestedStake = 0;
                    }
                  } else if (
                    calcFairOk &&
                    roundedCustomEdge >= tier2EdgeMin &&
                    !marketAgainst &&
                    custom.evPct > 0
                  ) {
                    customVerdict = 'Valor';
                    suggestedStake = Math.min(0.5, rawQuarterKelly);
                  } else {
                    customVerdict = 'Skip';
                    suggestedStake = 0;
                  }

                  const skipReason =
                    customVerdict === 'Skip' && custom.evPct > 0
                      ? signal.injury_shock
                        ? 'Sin stake: bloqueado por Injury Shock (movimiento brusco en <15 min).'
                        : oppHasMarketSignal
                          ? 'Sin stake: hay Sharp Money o RLM en contra de este lado.'
                          : calcFairOk && marketAgainst && calcScore < 2
                            ? 'Sin stake: la línea se mueve en contra sin apoyo de Sharp/RLM.'
                            : calcScore < 2
                              ? `Sin stake: sin Sharp/RLM se requiere ventaja ≥ ${tier2EdgeMin.toFixed(1)} pts.`
                              : null
                      : null;

                  return (
                    <div className="mt-3 grid grid-cols-2 gap-2.5 border-t border-white/[0.08] pt-2.5 text-xs sm:grid-cols-3">
                      <div>
                        <p className="text-[#9CA3AF]">Prob. vs impl.</p>
                        <p className="mono-nums font-semibold text-[#F3F4F6]">
                          {(custom.pWin * 100).toFixed(1)}% / {oddsInfo.impliedPct.toFixed(1)}%
                        </p>
                      </div>
                      <div className="text-right sm:text-left">
                        <p className="text-[#9CA3AF]">EV ({myBook})</p>
                        <p
                          className={`mono-nums font-bold ${
                            custom.evPct > 0
                              ? 'text-teal-300'
                              : custom.evPct < 0
                                ? 'text-rose-400'
                                : 'text-[#9CA3AF]'
                          }`}
                        >
                          {custom.evPct >= 0
                            ? `+${custom.evPct.toFixed(1)}%`
                            : `−${Math.abs(custom.evPct).toFixed(1)}%`}{' '}
                          ({custom.customEdge >= 0 ? `+${custom.customEdge.toFixed(1)}` : `−${Math.abs(custom.customEdge).toFixed(1)}`} pts)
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
                          {customVerdict} · {suggestedStake.toFixed(2)}u
                        </p>
                      </div>
                      {skipReason && (
                        <p className="col-span-2 text-[11px] text-[#9CA3AF] sm:col-span-3">
                          {skipReason}
                        </p>
                      )}
                    </div>
                  );
                })()}
              </div>
            </div>
          );
        })()}
      </div>
    </div>
  );
}
