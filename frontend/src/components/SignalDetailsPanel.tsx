import { useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  Award,
  ChevronRight,
  CloudSun,
  Info,
  Shield,
  Stethoscope,
} from 'lucide-react';
import type { ActiveSignal, OddsHistoryResponse, Sport } from '../types';
import {
  buildSignalSummaryContext,
  extractBookQuotes,
  formatAxisMarker,
  formatEdgeShortUnit,
  formatEdgeValue,
  formatOdds,
  formatSpread,
  getConsensusNoVigProbPct,
  normalizeAmericanOdds,
  displayBookName,
} from '../utils/signalSummary';
import { fetchStaticGameHistory } from '../utils/staticFallback';
import { formatVerifiedAgo } from '../utils/timeFormat';
import { AnimatedNumber } from './AnimatedNumber';
import { LineAxis } from './LineAxis';
import { MoneySplitBar } from './MoneySplitBar';
import { ProbabilityBridge } from './ProbabilityBridge';
import { TeamLogo } from './TeamLogo';

export type DetailTabId = 'resumen' | 'mercado' | 'bajas' | 'calc';

interface SignalDetailsPanelProps {
  signal: ActiveSignal;
  apiBaseUrl: string;
  staticMode?: boolean;
  nowMs: number;
  lastUpdatedAt?: string | null;
  hideLineAxis?: boolean;
  stackedLayout?: boolean;
  initialTab?: DetailTabId;
  tabRequestNonce?: number;
}

const formatEvSigned = (v: number): string =>
  v >= 0 ? `+${v.toFixed(1)}%` : `−${Math.abs(v).toFixed(1)}%`;

/** Closed-form exact Student-t CDF for integer degrees of freedom (matches backend). */
function studentTCdf(t: number, df: number): number {
  if (df > 200) {
    const sign = t < 0 ? -1 : 1;
    const x = Math.abs(t) / Math.SQRT2;
    const k = 1 / (1 + 0.3275911 * x);
    const y =
      1 -
      (((((1.061405429 * k - 1.453152027) * k + 1.421413741) * k - 0.284496736) * k +
        0.254829592) *
        k) *
        Math.exp(-x * x);
    return Math.max(0, Math.min(1, 0.5 * (1 + sign * y)));
  }
  const m = Math.round(df / 2);
  const denom = t * t + df;
  const x = t / Math.sqrt(denom);
  const oneMinusX2 = df / denom;
  let term = 1;
  let acc = 1;
  for (let k = 1; k < m; k += 1) {
    term *= ((2 * k - 1) / (2 * k)) * oneMinusX2;
    acc += term;
  }
  return Math.max(0, Math.min(1, 0.5 + 0.5 * x * acc));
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

const OPENING_PRIOR_WEIGHT_BY_SPORT: Record<Sport, number> = {
  NFL: 0.65,
  NBA: 0.65,
  NHL: 0.60,
};
const STUDENT_T_DF_BY_SPORT: Record<'NFL' | 'NBA', number> = {
  NFL: 8,
  NBA: 12,
};
const NHL_TIE_BOOST = 0.42;
const NHL_EMPTY_NET_RATE = 0.35;
const NHL_OT_LAMBDA_TILT = 0.08;

function noVigFirstProbPct(oddsA?: number | null, oddsB?: number | null): number | null {
  if (oddsA == null || oddsB == null || oddsA === 0 || oddsB === 0) return null;
  const imp = (o: number) => (o < 0 ? Math.abs(o) / (Math.abs(o) + 100) : 100 / (o + 100));
  const pa = imp(oddsA);
  const pb = imp(oddsB);
  const tot = pa + pb;
  if (tot <= 0) return null;
  return (pa / tot) * 100;
}

function poissonPmfArray(lam: number, maxK = 12): number[] {
  const safeLam = Math.max(0.4, Math.min(8.0, lam));
  const pmf: number[] = new Array(maxK + 1).fill(0);
  let p = Math.exp(-safeLam);
  pmf[0] = p;
  for (let k = 1; k <= maxK; k += 1) {
    p = (p * safeLam) / k;
    pmf[k] = p;
  }
  return pmf;
}

function nhlCondOverProbExact(regSum: number, shareH: number, totalLine: number): number {
  const safeSum = Math.max(1.0, regSum);
  const sh = Math.min(0.75, Math.max(0.25, shareH));
  const pmfH = poissonPmfArray(Math.max(0.4, safeSum * sh), 12);
  const pmfA = poissonPmfArray(Math.max(0.4, safeSum * (1 - sh)), 12);
  let pOver = 0;
  let pUnder = 0;
  for (let h = 0; h <= 12; h += 1) {
    const ph = pmfH[h];
    for (let a = 0; a <= 12; a += 1) {
      const w = ph * pmfA[a] * (h === a ? 1 + NHL_TIE_BOOST : 1);
      const d = h - a;
      const rt = h + a;
      if (d === 0) {
        const ft = rt + 1;
        if (ft > totalLine) pOver += w;
        else if (ft < totalLine) pUnder += w;
      } else if (d === 1 || d === -1) {
        const ftEn = rt + 1;
        if (ftEn > totalLine) pOver += w * NHL_EMPTY_NET_RATE;
        else if (ftEn < totalLine) pUnder += w * NHL_EMPTY_NET_RATE;
        if (rt > totalLine) pOver += w * (1 - NHL_EMPTY_NET_RATE);
        else if (rt < totalLine) pUnder += w * (1 - NHL_EMPTY_NET_RATE);
      } else {
        if (rt > totalLine) pOver += w;
        else if (rt < totalLine) pUnder += w;
      }
    }
  }
  const denom = pOver + pUnder;
  return denom > 0 ? pOver / denom : 0.5;
}

function invertNhlRegSumForTotal(
  totalLine: number,
  overProbPct: number | null,
  shareH = 0.5
): number {
  const target = Math.min(0.92, Math.max(0.08, (overProbPct ?? 50) / 100));
  let lo = 2.4;
  let hi = 11.0;
  for (let i = 0; i < 26; i += 1) {
    const mid = 0.5 * (lo + hi);
    if (nhlCondOverProbExact(mid, shareH, totalLine) < target) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return 0.5 * (lo + hi);
}

function applyNhlLivePrior(params: {
  lambdaHome: number;
  lambdaAway: number;
  isTotals: boolean;
  liveHomeMlProbPct?: number | null;
  liveTotalLine?: number | null;
  liveOverProbPct?: number | null;
}): { lambdaHome: number; lambdaAway: number } {
  const { isTotals, liveHomeMlProbPct, liveTotalLine, liveOverProbPct } = params;
  let lh = params.lambdaHome;
  let la = params.lambdaAway;
  const priorW = OPENING_PRIOR_WEIGHT_BY_SPORT.NHL ?? 0.15;

  if (!isTotals && liveHomeMlProbPct != null && liveHomeMlProbPct >= 5 && liveHomeMlProbPct <= 95) {
    const openMarginEst = (liveHomeMlProbPct - 50) / 100 / 0.165;
    const curMargin = lh - la;
    const curSum = lh + la;
    const blendedMargin = (1 - priorW) * curMargin + priorW * openMarginEst;
    lh = (curSum + blendedMargin) / 2;
    la = (curSum - blendedMargin) / 2;
  }

  if (isTotals && liveTotalLine != null && liveTotalLine > 2.5) {
    const curSum = Math.max(2.0, lh + la);
    const shareH = Math.min(0.75, Math.max(0.25, lh / curSum));
    const openRegSum = invertNhlRegSumForTotal(liveTotalLine, liveOverProbPct ?? null, shareH);
    const blendedSum = (1 - priorW) * curSum + priorW * openRegSum;
    const scale = blendedSum / curSum;
    lh *= scale;
    la *= scale;
  }

  return {
    lambdaHome: Math.max(1.2, Math.min(5.5, lh)),
    lambdaAway: Math.max(1.2, Math.min(5.5, la)),
  };
}

/** Exact discrete NHL Poisson + Dixon-Coles tie-boost + Empty-Net + OT/SO evaluator matching backend. */
function evaluateNhlDiscreteLine(params: {
  line: number;
  oddsMultiplier: { b: number; impliedPct: number };
  calcKey: string;
  lambdaHome: number;
  lambdaAway: number;
  isTotals: boolean;
  calcFair: number;
}): { pWin: number; pLoss: number; ev: number; evPct: number; customEdge: number } {
  const { line, oddsMultiplier, calcKey, lambdaHome, lambdaAway, isTotals, calcFair } = params;
  const maxK = 12;
  const pmfH = poissonPmfArray(lambdaHome, maxK);
  const pmfA = poissonPmfArray(lambdaAway, maxK);

  let norm = 0;
  const joint: number[][] = [];
  for (let h = 0; h <= maxK; h += 1) {
    const row: number[] = [];
    for (let a = 0; a <= maxK; a += 1) {
      const val = pmfH[h] * pmfA[a] * (h === a ? 1 + NHL_TIE_BOOST : 1);
      row.push(val);
      norm += val;
    }
    joint.push(row);
  }

  const pOtHome = Math.min(0.62, Math.max(0.38, 0.5 + NHL_OT_LAMBDA_TILT * (lambdaHome - lambdaAway)));
  let pWin = 0;
  let pLoss = 0;

  const accumOutcome = (finalH: number, finalA: number, weight: number) => {
    let diff: number;
    if (isTotals) {
      const tot = finalH + finalA;
      diff = calcKey === 'over' ? tot - line : line - tot;
    } else {
      const sideMargin = calcKey === 'home' ? finalH - finalA : finalA - finalH;
      diff = sideMargin + line;
    }
    if (diff > 1e-6) pWin += weight;
    else if (diff < -1e-6) pLoss += weight;
  };

  for (let h = 0; h <= maxK; h += 1) {
    for (let a = 0; a <= maxK; a += 1) {
      const w = joint[h][a] / norm;
      const d = h - a;
      if (d === 0) {
        accumOutcome(h + 1, a, w * pOtHome);
        accumOutcome(h, a + 1, w * (1 - pOtHome));
      } else if (d === 1) {
        accumOutcome(h + 1, a, w * NHL_EMPTY_NET_RATE);
        accumOutcome(h, a, w * (1 - NHL_EMPTY_NET_RATE));
      } else if (d === -1) {
        accumOutcome(h, a + 1, w * NHL_EMPTY_NET_RATE);
        accumOutcome(h, a, w * (1 - NHL_EMPTY_NET_RATE));
      } else {
        accumOutcome(h, a, w);
      }
    }
  }

  const ev = pWin * oddsMultiplier.b - pLoss;
  const customEdge = isTotals
    ? calcKey === 'over'
      ? calcFair - line
      : line - calcFair
    : pWin * 100 - oddsMultiplier.impliedPct;
  return { pWin, pLoss, ev, evPct: ev * 100, customEdge };
}

function buildMlOddsPresets(centerOdds: number): { am: number; dec: string }[] {
  const raw = Number.isFinite(centerOdds) && centerOdds !== 0 ? Math.round(centerOdds / 5) * 5 : -110;
  // Normalize -100 to +100 (even money 2.00) and map to continuous linear scale where 0 === +100
  const normalizedBase = raw === -100 ? 100 : raw > -100 && raw < 100 ? -110 : raw;
  const toLinear = (o: number) => (o < 0 ? o + 100 : o - 100);
  const fromLinear = (v: number) => (v < 0 ? v - 100 : v + 100);
  const baseLin = toLinear(normalizedBase);
  return [-10, 0, 10, 20].map((delta) => {
    const am = fromLinear(baseLin + delta);
    const dec = am < 0 ? 1 + 100 / Math.abs(am) : 1 + am / 100;
    return { am, dec: dec.toFixed(2) };
  });
}

function evaluateLineOdds(params: {
  line: number;
  oddsMultiplier: { b: number; impliedPct: number };
  calcKey: string;
  calcFair: number;
  openingLine?: number | null;
  sport: Sport;
  isTotals: boolean;
  isFirstHalf: boolean;
  isMoneyline?: boolean;
  mlWinProbPct?: number;
  nhlLambdaHome?: number | null;
  nhlLambdaAway?: number | null;
}): { pWin: number; pLoss: number; ev: number; evPct: number; customEdge: number } {
  const {
    line,
    oddsMultiplier,
    calcKey,
    calcFair,
    openingLine,
    sport,
    isTotals,
    isFirstHalf,
    isMoneyline = false,
    mlWinProbPct,
    nhlLambdaHome,
    nhlLambdaAway,
  } = params;

  if (isMoneyline) {
    const pWin = Math.min(0.99, Math.max(0.01, (mlWinProbPct ?? calcFair) / 100));
    const pLoss = 1 - pWin;
    const ev = pWin * oddsMultiplier.b - pLoss;
    return {
      pWin,
      pLoss,
      ev,
      evPct: ev * 100,
      customEdge: pWin * 100 - oddsMultiplier.impliedPct,
    };
  }

  if (sport === 'NHL') {
    const lamH = nhlLambdaHome ?? Math.max(1.5, ((isTotals ? calcFair : 6.1) - 0.36) / 2);
    const lamA = nhlLambdaAway ?? Math.max(1.5, ((isTotals ? calcFair : 6.1) - 0.36) / 2);
    return evaluateNhlDiscreteLine({
      line,
      oddsMultiplier,
      calcKey,
      lambdaHome: lamH,
      lambdaAway: lamA,
      isTotals,
      calcFair,
    });
  }

  // NBA spreads (full & 1H) arrive already blended with the market opening line from the backend;
  // avoid applying a second market prior on top of calcFair (NBA totals still apply 0.65).
  const priorWeight =
    sport === 'NBA' && !isTotals && !isMoneyline
      ? 0
      : (OPENING_PRIOR_WEIGHT_BY_SPORT[sport] ?? 0.15);
  const df = STUDENT_T_DF_BY_SPORT[sport as 'NFL' | 'NBA'] ?? 10;
  const effectiveFair =
    openingLine !== undefined && openingLine !== null && Number.isFinite(openingLine)
      ? (1 - priorWeight) * calcFair + priorWeight * openingLine
      : calcFair;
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
    const scale = sigma * Math.sqrt((df - 2) / df);
    const mktTot = Math.round(line * 1e6) / 1e6;
    const overCut = Math.floor(mktTot) + 0.5;
    const underCut = Math.ceil(mktTot) - 0.5;
    if (calcKey === 'over') {
      pWin = 1 - studentTCdf((overCut - effectiveFair) / scale, df);
      pLoss = studentTCdf((underCut - effectiveFair) / scale, df);
      customEdge = calcFair - line;
    } else {
      pWin = studentTCdf((underCut - effectiveFair) / scale, df);
      pLoss = 1 - studentTCdf((overCut - effectiveFair) / scale, df);
      customEdge = line - calcFair;
    }
  } else {
    const sigma = isFirstHalf
      ? sport === 'NFL'
        ? 9.6
        : 9.8
      : sport === 'NFL'
        ? 13.5
        : 13.8;
    const scale = sigma * Math.sqrt((df - 2) / df);
    const expectedMargin = -effectiveFair;
    const negLine = Math.round(-line * 1e6) / 1e6;
    const winCut = Math.floor(negLine) + 0.5;
    const lossCut = Math.ceil(negLine) - 0.5;
    pWin = 1 - studentTCdf((winCut - expectedMargin) / scale, df);
    pLoss = studentTCdf((lossCut - expectedMargin) / scale, df);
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
  sport: Sport;
  isTotals: boolean;
  isFirstHalf: boolean;
  nhlLambdaHome?: number | null;
  nhlLambdaAway?: number | null;
}): number | null {
  const {
    marketLine,
    calcKey,
    calcFair,
    openingLine,
    sport,
    isTotals,
    isFirstHalf,
    nhlLambdaHome,
    nhlLambdaAway,
  } = params;
  const stdOdds = { b: 100 / 110, impliedPct: (110 / 210) * 100 };
  const baseHalf = Math.round(marketLine * 2) / 2;
  const isOver = isTotals && calcKey === 'over';
  const maxSteps = sport === 'NHL' ? 6 : 30;

  // Walk from tighter lines to easier lines or vice-versa to find the exact boundary where EV > 0% at -110
  let bestBoundary: number | null = null;
  for (let step = -maxSteps; step <= maxSteps; step += 1) {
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
      nhlLambdaHome,
      nhlLambdaAway,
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
  stackedLayout = false,
  initialTab = 'resumen',
  tabRequestNonce = 0,
}: SignalDetailsPanelProps) {
  const [activeTab, setActiveTab] = useState<DetailTabId>(initialTab);
  const [lastTabNonce, setLastTabNonce] = useState<number>(tabRequestNonce);
  if (tabRequestNonce !== lastTabNonce) {
    setLastTabNonce(tabRequestNonce);
    setActiveTab(initialTab);
  }
  const [showPillarInfo, setShowPillarInfo] = useState(false);
  const [historyData, setHistoryData] = useState<OddsHistoryResponse | null>(null);
  const [loadingHistory, setLoadingHistory] = useState(true);
  const tabRefs = useRef<Partial<Record<DetailTabId, HTMLButtonElement | null>>>({});

  const isMoneyline = signal.market === 'moneyline';
  const isTotals = signal.market === 'totals' || signal.market === 'totals_1h';
  const isFirstHalf = signal.market === 'spreads_1h' || signal.market === 'totals_1h';
  const formatLine = (val: number) =>
    isMoneyline ? `${val.toFixed(1)}%` : isTotals ? val.toFixed(1) : formatSpread(val);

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
    edgeUnit,
    axisValues,
    sideBets,
    sideMoney,
    oppBets,
    oppMoney,
    opponentTeam,
    rlmConfirms,
    rlmOpposes,
    sharpConfirms,
    sharpOpposes,
    awayAbbr,
    homeAbbr,
    totalInjuries,
    venueLabel,
    restLabel,
    goalieLabel,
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
              className="details-tab inline-flex min-h-[44px] items-center px-2.5 sm:px-3.5 text-small font-semibold text-[#9CA3AF] transition-colors hover:text-[#F3F4F6]"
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
              className="inline-flex min-h-[44px] flex-wrap items-center gap-x-2 gap-y-0.5 rounded-xl border border-white/[0.10] bg-white/[0.03] px-3 py-1.5 text-left text-small text-[#D1D5DB] transition-colors hover:border-white/25 hover:text-[#F3F4F6]"
            >
              <CloudSun className="h-3.5 w-3.5 shrink-0 text-[#9CA3AF]" aria-hidden="true" />
              <span>{venueLabel}</span>
              {restLabel && (
                <>
                  <span className="text-white/25" aria-hidden="true">·</span>
                  <span>{restLabel}</span>
                </>
              )}
              {goalieLabel && (
                <>
                  <span className="text-white/25" aria-hidden="true">·</span>
                  <span>{goalieLabel}</span>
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
                className="mono-nums inline-flex min-h-[44px] items-center gap-1.5 rounded-xl border border-teal-400/35 bg-teal-500/10 px-3 py-1.5 text-small text-teal-200 transition-colors hover:border-teal-400/60"
              >
                <Award className="h-3.5 w-3.5 shrink-0 text-teal-300" aria-hidden="true" />
                <span className="text-[#D1D5DB]">{isMoneyline ? 'Mejor momio:' : 'Mejor línea:'}</span>
                <strong className="text-teal-300">
                  {isMoneyline
                    ? `${displayBookName(bestBook.book)} ${formatOdds(bestBook.odds)}`
                    : `${displayBookName(bestBook.book)} ${formatLine(bestBook.line)} (${formatOdds(bestBook.odds)})`}
                </strong>
              </button>
            )}
          </div>

          {/* 3-marker Horizontal Line Axis (when not already shown in Hero) + Spread/Total/ML EV */}
          <div
            className={
              hideLineAxis
                ? 'space-y-1.5'
                : stackedLayout
                  ? 'grid grid-cols-1 gap-4'
                  : 'grid grid-cols-1 gap-4 lg:grid-cols-2 lg:items-start'
            }
          >
            {!hideLineAxis && (
              <div>
                <LineAxis
                  openingLine={axisValues.openingVal}
                  currentLine={axisValues.currentVal}
                  modelLine={axisValues.modelVal}
                  edgePts={signal.stat_edge}
                  edgeUnit={edgeUnit}
                  bookmaker={signal.bookmaker}
                  market={signal.market}
                  sideLabel={signal.recommended_side}
                  handicapLine={signal.sport === 'NHL' && signal.market === 'spreads' ? signal.side_market_line : null}
                  openingOdds={signal.side_opening_odds ?? null}
                  currentOdds={signal.side_odds}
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
              <div className="flex flex-wrap items-center justify-between gap-2 text-small">
                <span className="font-semibold text-[#D1D5DB]">
                  {isMoneyline
                    ? 'Valor del moneyline (el que decide)'
                    : isTotals
                      ? isFirstHalf
                        ? 'Valor del total 1H (el que decide)'
                        : 'Valor del total (el que decide)'
                      : isFirstHalf
                        ? 'Valor del spread 1H (el que decide)'
                        : signal.sport === 'NHL'
                          ? 'Valor del puck line (el que decide)'
                          : 'Valor del spread (el que decide)'}
                </span>
                <span className="text-[#9CA3AF]">estimado por el modelo</span>
              </div>
              <div className="flex flex-wrap items-baseline justify-between gap-3">
                <p className="mono-nums text-body font-semibold text-[#F3F4F6]">
                  Prob. {signal.cover_prob_pct.toFixed(1)}%{' '}
                  <span className="text-small font-normal text-[#9CA3AF]">
                    (impl. {signal.implied_prob_pct.toFixed(1)}%
                    {signal.push_prob_pct > 0 ? ` · empate ${signal.push_prob_pct.toFixed(1)}%` : ''})
                  </span>
                </p>
                <p
                  className={`mono-nums text-body font-semibold ${
                    isSkip
                      ? 'text-[#9CA3AF]'
                      : signal.ev_pct > 0
                        ? 'text-teal-300'
                        : signal.ev_pct < 0
                          ? 'text-rose-400'
                          : 'text-[#D1D5DB]'
                  }`}
                >
                  Valor <AnimatedNumber value={signal.ev_pct} format={formatEvSigned} durationMs={220} />{' '}
                  <span className="text-small font-normal text-[#9CA3AF]">
                    ({formatOdds(signal.side_odds)})
                  </span>
                </p>
              </div>
              <ProbabilityBridge
                modelProbPct={signal.cover_prob_pct}
                impliedProbPct={signal.implied_prob_pct}
                pushProbPct={signal.push_prob_pct}
                sideOdds={signal.side_odds}
                sideLabel={signal.recommended_side}
                bookLabel={signal.bookmaker}
                consensusNoVigProbPct={getConsensusNoVigProbPct(signal)}
                isSkip={isSkip}
              />
              <p className="text-small text-[#9CA3AF]">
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
                      className={`mono-nums mt-0.5 inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-md border text-small font-bold ${item.numCls}`}
                    >
                      {item.num}
                    </span>
                    <div className="min-w-0 text-small leading-relaxed">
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
                <span className="text-small font-semibold text-[#D1D5DB]">
                  Comparativa de 3 señales (ambos lados)
                </span>
                <button
                  type="button"
                  onClick={() => setShowPillarInfo((v) => !v)}
                  aria-expanded={showPillarInfo}
                  aria-controls={pillarInfoId}
                  aria-label="Explicación de las 3 señales"
                  className="icon-button inline-flex h-5 w-5 items-center justify-center rounded-full border border-white/15 bg-white/[0.04] text-[#D1D5DB] transition-colors hover:border-[#C8F135]/50 hover:text-[#C8F135]"
                >
                  <Info className="h-3 w-3" aria-hidden="true" />
                </button>
              </div>
              <span className="mono-nums text-small text-[#9CA3AF]">
                {signal.confluence_score}/3 señales
              </span>
            </div>

            {showPillarInfo && (
              <ul
                id={pillarInfoId}
                className="space-y-1 border-l-2 border-white/[0.15] pl-3 text-small leading-snug text-[#D1D5DB]"
              >
                <li>
                  <strong className="text-teal-300">Ventaja:</strong> cuántos puntos ve el modelo a favor frente al momio actual (✓ supera mínimo, ~ leve, ✗ en contra).
                </li>
                <li>
                  <strong className="text-[#C4B5FD]">Dinero pro:</strong> apostadores profesionales de este lado (≥55% del dinero con ≤50% de las apuestas, +10% de diferencia).
                </li>
                <li>
                  <strong className="text-teal-300">Línea a favor:</strong> la línea se movió a favor de este lado aunque tiene ≤45% de las apuestas del público.
                </li>
              </ul>
            )}

            <div
              className={
                stackedLayout
                  ? 'grid grid-cols-1 gap-3 divide-y divide-white/[0.08]'
                  : 'grid grid-cols-1 gap-3 divide-y divide-white/[0.08] lg:grid-cols-2 lg:divide-y-0'
              }
            >
              {(signal.sides ?? []).map((side, idx) => {
                const shortName = isTotals ? side.team : side.team.split(' ').slice(-1)[0];
                const edgeVal = side.edge_pts;
                const edgeFmt = formatEdgeValue(edgeVal, edgeUnit);
                const fairBadge = side.pillars.fair_line
                  ? {
                      icon: '✓',
                      label: `Ventaja (${edgeFmt})`,
                      cls: 'border-teal-400/45 bg-teal-500/15 text-teal-300',
                    }
                  : edgeVal > 0.05
                    ? {
                        icon: '~',
                        label: `Ventaja leve (${edgeFmt})`,
                        cls: 'border-white/15 bg-white/[0.04] text-[#D1D5DB]',
                      }
                    : edgeVal < -0.05
                      ? {
                          icon: '✗',
                          label: `En contra (${edgeFmt})`,
                          cls: 'border-rose-400/35 bg-rose-500/12 text-rose-200',
                        }
                      : {
                          icon: '○',
                          label: 'Sin ventaja',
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
                        <span className="text-small font-bold text-[#F3F4F6]">
                          {isMoneyline
                            ? `${shortName} ${formatOdds(side.odds)}`
                            : `${shortName} ${formatLine(side.market_line)}`}
                        </span>
                        <span className="mono-nums text-small text-[#9CA3AF]">
                          {edgeUnit === 'prob_pct'
                            ? `modelo ${(side.fair_prob ?? side.cover_prob_pct).toFixed(1)}%`
                            : `modelo ${formatLine(side.fair_line)}`}
                        </span>
                      </div>
                      <span className="mono-nums text-small font-bold text-[#E5E7EB]">
                        {side.score}/3
                      </span>
                    </div>

                    <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className={`mono-nums inline-flex items-center gap-1 rounded border px-2 py-0.5 text-small font-medium ${fairBadge.cls}`}>
                          <span aria-hidden="true">{fairBadge.icon}</span>
                          {fairBadge.label}
                        </span>
                        <span
                          className={`mono-nums inline-flex items-center gap-1 rounded border px-2 py-0.5 text-small font-medium ${
                            side.pillars.sharp_money
                              ? 'border-[#8B5CF6]/50 bg-[#8B5CF6]/20 text-[#C4B5FD]'
                              : 'border-white/10 text-[#9CA3AF]'
                          }`}
                        >
                          <span aria-hidden="true">{side.pillars.sharp_money ? '✓' : '○'}</span>
                          Dinero pro
                        </span>
                        <span
                          className={`mono-nums inline-flex items-center gap-1 rounded border px-2 py-0.5 text-small font-medium ${
                            side.pillars.rlm
                              ? 'border-teal-400/45 bg-teal-500/15 text-teal-300'
                              : 'border-white/10 text-[#9CA3AF]'
                          }`}
                        >
                          <span aria-hidden="true">{side.pillars.rlm ? '✓' : '○'}</span>
                          Línea a favor
                        </span>
                      </div>

                      {side.bets_pct !== null && ((signal.home_bets_pct ?? 0) + (signal.away_bets_pct ?? 0) > 0) && (
                        <span className="mono-nums text-small text-[#9CA3AF]">
                          {side.bets_pct.toFixed(0)}% apuestas ·{' '}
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
              <span className={`rounded-full border px-2.5 py-0.5 text-small font-semibold ${marketBadgeClass}`}>
                {marketRead.badge}
              </span>
              <span className="mono-nums text-small text-[#9CA3AF]">
                {(() => {
                  const openOdds = signal.side_opening_odds ?? null;
                  const hasJuiceShift =
                    openOdds !== null &&
                    normalizeAmericanOdds(openOdds) !== normalizeAmericanOdds(signal.side_odds);
                  const isNhlPl = signal.sport === 'NHL' && !isTotals && !isMoneyline;
                  const openDisp = formatAxisMarker({
                    val: axisValues.openingVal,
                    isProbAxis: axisValues.isProbAxis,
                    isTotals,
                    handicapLine: isNhlPl ? signal.side_market_line : null,
                    explicitOdds: openOdds,
                  });
                  const currDisp = formatAxisMarker({
                    val: axisValues.currentVal,
                    isProbAxis: axisValues.isProbAxis,
                    isTotals,
                    handicapLine: isNhlPl ? signal.side_market_line : null,
                    explicitOdds: signal.side_odds,
                  });
                  if (isMoneyline) {
                    const pm = signal.prob_move_pct ?? signal.line_move;
                    const pmStr = pm >= 0 ? `+${pm.toFixed(1)}%` : `−${Math.abs(pm).toFixed(1)}%`;
                    return openDisp.primary !== currDisp.primary
                      ? `Mov. ${openDisp.primary} → ${currDisp.primary} (${pmStr})`
                      : `Mov. prob. ${pmStr}`;
                  }
                  if (Math.abs(signal.line_move) < 0.05) {
                    return hasJuiceShift && openOdds !== null
                      ? `Mov. momio ${formatOdds(openOdds)} → ${formatOdds(signal.side_odds)}`
                      : `Sin cambio (${currDisp.primary})`;
                  }
                  const unit = signal.sport === 'NHL' ? 'g' : 'pts';
                  const mvStr =
                    signal.line_move >= 0
                      ? `+${signal.line_move.toFixed(1)}`
                      : `−${Math.abs(signal.line_move).toFixed(1)}`;
                  return `Mov. ${openDisp.primary} → ${currDisp.primary} (${mvStr} ${unit})`;
                })()}
              </span>
            </div>
            <p className="mt-1.5 text-small leading-relaxed text-[#E5E7EB]">
              {marketRead.text}
            </p>
          </div>

          <div className={stackedLayout ? 'grid grid-cols-1 gap-4' : 'grid grid-cols-1 gap-4 lg:grid-cols-2'}>
            {/* Public vs Money Splits (both sides head-to-head) */}
            <div>
              <MoneySplitBar
                sport={signal.sport}
                isTotals={isTotals}
                sideTeam={signal.recommended_team}
                opponentTeam={opponentTeam}
                betsPct={sideBets}
                moneyPct={sideMoney}
                sharpOnThisSide={sharpConfirms}
                sharpOnOpponent={sharpOpposes}
                rlmOnOpponent={rlmOpposes}
                opponentBetsPct={oppBets}
                opponentMoneyPct={oppMoney}
              />
            </div>

            {/* Informative Moneyline with distinct sky-blue vs coral-orange probability bar */}
            {signal.moneyline && (
              <div className="border-t border-white/[0.08] pt-3 lg:border-t-0 lg:border-l lg:pt-0 lg:pl-4">
                <div className="flex flex-wrap items-center justify-between gap-2 text-small">
                  <span className="font-medium text-[#9CA3AF]">
                    {isFirstHalf
                      ? 'Valor del moneyline 1H (informativo) · Simulado 10,000 veces'
                      : 'Valor del moneyline (informativo) · Simulado 10,000 veces'}
                  </span>
                  <span className="mono-nums text-[#9CA3AF]">
                    {isFirstHalf ? 'Marcador est. 1H' : 'Marcador est.'}{' '}
                    {signal.sport === 'NHL'
                      ? `${signal.moneyline.projected_away_pts.toFixed(1)}–${signal.moneyline.projected_home_pts.toFixed(1)}`
                      : `${signal.moneyline.projected_away_pts.toFixed(0)}–${signal.moneyline.projected_home_pts.toFixed(0)}`}
                  </span>
                </div>

                <div className="mt-2 grid grid-cols-2 gap-3 text-small">
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <TeamLogo sport={signal.sport} team={signal.away_team} size={22} priority="low" />
                      <span className="truncate font-medium text-[#D1D5DB]">
                        {signal.away_team.split(' ').slice(-1)[0]}
                      </span>
                      <span className="num shrink-0 font-bold text-[#38BDF8]">
                        {signal.moneyline.away_win_prob_pct.toFixed(0)}%
                      </span>
                    </div>
                    {signal.moneyline.away_market_odds !== null && (
                      <p className="mono-nums mt-0.5 flex flex-wrap items-center gap-x-1.5 text-small text-[#9CA3AF]">
                        <span>ML {formatOdds(signal.moneyline.away_market_odds)}</span>
                        {signal.moneyline.away_ev_pct !== null && signal.moneyline.away_ev_pct > 2 ? (
                          <span className={isSkip ? 'text-[#9CA3AF]' : 'font-medium text-[#D1D5DB]'}>
                            valor +{signal.moneyline.away_ev_pct.toFixed(1)}%
                          </span>
                        ) : null}
                      </p>
                    )}
                  </div>

                  <div className="min-w-0 text-right">
                    <div className="flex items-center justify-end gap-1.5">
                      <span className="num shrink-0 font-bold text-[#FB923C]">
                        {signal.moneyline.home_win_prob_pct.toFixed(0)}%
                      </span>
                      <span className="truncate font-medium text-[#D1D5DB]">
                        {signal.home_team.split(' ').slice(-1)[0]}
                      </span>
                      <TeamLogo sport={signal.sport} team={signal.home_team} size={22} priority="low" />
                    </div>
                    {signal.moneyline.home_market_odds !== null && (
                      <p className="mono-nums mt-0.5 flex flex-wrap items-center justify-end gap-x-1.5 text-small text-[#9CA3AF]">
                        {signal.moneyline.home_ev_pct !== null && signal.moneyline.home_ev_pct > 2 ? (
                          <span className={isSkip ? 'text-[#9CA3AF]' : 'font-medium text-[#D1D5DB]'}>
                            valor +{signal.moneyline.home_ev_pct.toFixed(1)}%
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
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-small">
                <p className="font-semibold text-[#D1D5DB]">
                  Comparativa por casa ({signal.recommended_side.split(' ')[0]})
                </p>
                {bestBook && (
                  <span className="mono-nums text-teal-300">
                    Mejor precio:{' '}
                    {isMoneyline
                      ? `${displayBookName(bestBook.book)} ${formatOdds(bestBook.odds)}`
                      : `${displayBookName(bestBook.book)} ${formatLine(bestBook.line)} (${formatOdds(bestBook.odds)})`}
                  </span>
                )}
              </div>
              <div className="flex flex-wrap gap-2">
                {bookQuotes.map((q) => {
                  const isBest = bestBook?.book === q.book;
                  return (
                    <span
                      key={q.book}
                      className={`mono-nums inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-small ${
                        isBest
                          ? 'border-teal-400/45 bg-teal-500/14 text-teal-200'
                          : 'border-white/[0.10] bg-white/[0.03] text-[#E5E7EB]'
                      }`}
                    >
                      <span className={isBest ? 'font-semibold text-teal-300' : 'text-[#9CA3AF]'}>
                        {displayBookName(q.book)}:
                      </span>
                      <strong>
                        {isMoneyline ? formatOdds(q.odds) : `${formatLine(q.line)} (${formatOdds(q.odds)})`}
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
              <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 text-small">
                <span className="inline-flex items-center gap-1.5 font-semibold text-[#E5E7EB]">
                  <Stethoscope className="h-3.5 w-3.5 text-rose-300" aria-hidden="true" />
                  Bajas por equipo · <span className="font-normal text-[#9CA3AF]">{verifiedLabel}</span>
                </span>
                <span className="mono-nums text-rose-200">
                  Ajuste neto local: {signal.injury_adjustment >= 0 ? `+${signal.injury_adjustment.toFixed(signal.sport === 'NHL' ? 2 : 1)}` : signal.injury_adjustment.toFixed(signal.sport === 'NHL' ? 2 : 1)} {signal.sport === 'NHL' ? 'g' : 'pts'}
                </span>
              </div>

              {signal.sport === 'NHL' && signal.nhl_context && (signal.nhl_context.away_goalie || signal.nhl_context.home_goalie) && (
                <div className="mb-3 grid grid-cols-1 gap-2 rounded-xl border border-white/[0.08] bg-white/[0.03] px-3 py-2 text-small sm:grid-cols-2">
                  {[
                    {
                      team: signal.away_team,
                      goalie: signal.nhl_context.away_goalie,
                      confirmed: signal.nhl_context.away_goalie_confirmed,
                      gsax: signal.nhl_context.away_goalie_gsax,
                    },
                    {
                      team: signal.home_team,
                      goalie: signal.nhl_context.home_goalie,
                      confirmed: signal.nhl_context.home_goalie_confirmed,
                      gsax: signal.nhl_context.home_goalie_gsax,
                    },
                  ].map((g) => (
                    <div key={g.team} className="flex items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1.5 text-[#D1D5DB]">
                        <TeamLogo sport="NHL" team={g.team} size={18} lazy />
                        <strong className="text-[#F3F4F6]">{g.goalie ?? 'Por confirmar'}</strong>
                        <span
                          className={`rounded px-1.5 py-0.5 text-caption font-semibold ${
                            g.confirmed
                              ? 'bg-teal-500/15 text-teal-300'
                              : 'bg-white/[0.06] text-[#9CA3AF]'
                          }`}
                        >
                          {g.confirmed ? 'Confirmado' : 'Proyectado'}
                        </span>
                      </span>
                      {g.gsax !== null && (
                        <span className="mono-nums text-[#9CA3AF]">
                          GSAx {g.gsax >= 0 ? `+${g.gsax.toFixed(2)}` : g.gsax.toFixed(2)}/60
                        </span>
                      )}
                    </div>
                  ))}
                </div>
              )}

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                {[
                  { abbr: awayAbbr, label: signal.away_team, items: signal.away_injuries, imp: signal.away_injury_impact },
                  { abbr: homeAbbr, label: signal.home_team, items: signal.home_injuries, imp: signal.home_injury_impact },
                ].map((side) => (
                  <div key={side.label} className="space-y-1.5">
                    <div className="flex items-center justify-between text-small">
                      <span className="inline-flex items-center gap-1.5 font-semibold text-[#F3F4F6]">
                        <TeamLogo sport={signal.sport} team={side.label} size={20} lazy />
                        <span className="mono-nums text-[#9CA3AF]">{side.abbr}</span>
                        <span>{side.label}</span>
                      </span>
                      <span className="num text-[#9CA3AF]">-{side.imp.toFixed(1)} pts</span>
                    </div>
                    {side.items.length > 0 ? (
                      <ul className="space-y-1">
                        {side.items.slice(0, 6).map((inj) => (
                          <li
                            key={`${side.label}-${inj.player_name}`}
                            className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-small text-[#D1D5DB]"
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
                      <p className="text-small text-[#9CA3AF]">Sin bajas relevantes reportadas</p>
                    )}
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <p className="text-small text-[#9CA3AF]">
              Sin bajas relevantes reportadas para este partido ({verifiedLabel}).
            </p>
          )}

          {hasDefensiveContext && (
            <div className="border-t border-white/[0.08] pt-3.5">
              <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 text-small">
                <span className="inline-flex items-center gap-1.5 font-semibold text-[#E5E7EB]">
                  <Shield className="h-3.5 w-3.5 text-[#A78BFA]" aria-hidden="true" />
                  {signal.sport === 'NFL'
                    ? 'Defensa vs posición (matchup NFL)'
                    : signal.sport === 'NHL'
                      ? 'Tendencias defensivas y portería (NHL)'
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
                    <span className="inline-flex items-center gap-1.5 text-small font-semibold text-[#F3F4F6]">
                      <TeamLogo sport={signal.sport} team={side.label} size={20} lazy />
                      <span>{side.label}</span>
                    </span>
                    {side.items.length > 0 ? (
                      <ul className="space-y-1">
                        {side.items.map((ctx) => (
                          <li
                            key={`${side.label}-${ctx.metric_key}`}
                            className="flex items-start justify-between gap-2 text-small text-[#D1D5DB]"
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
                      <p className="text-small text-[#9CA3AF]">Sin tendencias extremas en el top 8</p>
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
          // Anchor Bayesian market prior to the live consensus line (never stale opening lines after injuries/steam)
          const calcOpeningLine = calcMarketLine;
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
          const calcSideOdds = activeCalcSide?.odds ?? signal.side_odds ?? -110;
          const calcCoverProb = activeCalcSide?.cover_prob_pct ?? signal.cover_prob_pct;
          const rawNhlLamH =
            signal.sport === 'NHL'
              ? (signal.nhl_context?.lambda_home ?? Math.max(1.5, ((isTotals ? calcFair : 6.1) - 0.36) / 2))
              : null;
          const rawNhlLamA =
            signal.sport === 'NHL'
              ? (signal.nhl_context?.lambda_away ?? Math.max(1.5, ((isTotals ? calcFair : 6.1) - 0.36) / 2))
              : null;
          const nhlLiveHomeMlProb =
            signal.sport === 'NHL'
              ? noVigFirstProbPct(signal.moneyline?.home_market_odds, signal.moneyline?.away_market_odds)
              : null;
          const overSide = isTotals ? signal.sides?.find((s) => s.key === 'over') : undefined;
          const underSide = isTotals ? signal.sides?.find((s) => s.key === 'under') : undefined;
          const nhlLiveOverProb =
            signal.sport === 'NHL' && isTotals
              ? noVigFirstProbPct(overSide?.odds, underSide?.odds)
              : null;
          const nhlLiveTotalLine =
            signal.sport === 'NHL' && isTotals
              ? (overSide?.market_line ?? signal.current_line)
              : null;
          const nhlBlended =
            signal.sport === 'NHL' && rawNhlLamH !== null && rawNhlLamA !== null
              ? applyNhlLivePrior({
                  lambdaHome: rawNhlLamH,
                  lambdaAway: rawNhlLamA,
                  isTotals,
                  liveHomeMlProbPct: nhlLiveHomeMlProb,
                  liveTotalLine: nhlLiveTotalLine,
                  liveOverProbPct: nhlLiveOverProb,
                })
              : null;
          const nhlLamH = nhlBlended?.lambdaHome ?? null;
          const nhlLamA = nhlBlended?.lambdaAway ?? null;
          const isNhlPuckLine = signal.sport === 'NHL' && !isTotals && !isMoneyline;
          const useDynamicOddsPresets = isMoneyline || isNhlPuckLine;
          const activeOddsPresets = useDynamicOddsPresets
            ? buildMlOddsPresets(calcSideOdds)
            : MX_ODDS_PRESETS;

          const curSideMult = parseOddsToProfitMultiplier(`${Math.round(calcSideOdds)}`) ?? {
            b: 100 / 110,
            impliedPct: (110 / 210) * 100,
          };
          const stdOdds = useDynamicOddsPresets
            ? curSideMult
            : { b: 100 / 110, impliedPct: (110 / 210) * 100 };
          const currentEval = evaluateLineOdds({
            line: calcMarketLine,
            oddsMultiplier: stdOdds,
            calcKey,
            calcFair,
            openingLine: calcOpeningLine,
            sport: signal.sport,
            isTotals,
            isFirstHalf,
            isMoneyline,
            mlWinProbPct: calcCoverProb,
            nhlLambdaHome: nhlLamH,
            nhlLambdaAway: nhlLamA,
          });
          const breakevenCurrent = formatBreakevenOdds(currentEval.pWin, currentEval.pLoss);
          const limitLineAt110 =
            isMoneyline || isNhlPuckLine
              ? null
              : findTightestPlayableLine({
                  marketLine: calcMarketLine,
                  calcKey,
                  calcFair,
                  openingLine: calcOpeningLine,
                  sport: signal.sport,
                  isTotals,
                  isFirstHalf,
                  nhlLambdaHome: nhlLamH,
                  nhlLambdaAway: nhlLamA,
                });

          // Neighboring lines ordered from most favorable (top) to tightest (bottom)
          const offsets = isMoneyline
            ? [0]
            : isNhlPuckLine
              ? [1, 0, -1]
              : isOver
                ? [-1, -0.5, 0, 0.5, 1]
                : [1, 0.5, 0, -0.5, -1];
          const matrixLines = isMoneyline
            ? [0]
            : offsets
                .map((delta) => Number((calcMarketLine + delta).toFixed(1)))
                .filter((val) => !isTotals || val > 0);

          const parsedLine = isMoneyline ? 0 : parseFloat(myLineInput);
          const oddsInfo = parseOddsToProfitMultiplier(myOddsInput);
          const parsedOddsNum = Number(myOddsInput.trim());
          const hasValidCalcInput = !Number.isNaN(parsedLine) && oddsInfo !== null;
          const activeCalcEval = hasValidCalcInput
            ? evaluateLineOdds({
                line: parsedLine,
                oddsMultiplier: oddsInfo,
                calcKey,
                calcFair,
                openingLine: calcOpeningLine,
                sport: signal.sport,
                isTotals,
                isFirstHalf,
                isMoneyline,
                mlWinProbPct: calcCoverProb,
                nhlLambdaHome: nhlLamH,
                nhlLambdaAway: nhlLamA,
              })
            : currentEval;
          const activeCalcImplied = hasValidCalcInput
            ? oddsInfo.impliedPct
            : stdOdds.impliedPct;
          const activeCalcOdds = hasValidCalcInput
            ? Number.isFinite(parsedOddsNum) && Math.abs(parsedOddsNum) >= 100
              ? parsedOddsNum
              : oddsInfo.b < 1
                ? -Math.round(100 / oddsInfo.b)
                : Math.round(oddsInfo.b * 100)
            : useDynamicOddsPresets
              ? calcSideOdds
              : -110;
          const activeCalcPushPct = Math.max(
            0,
            (1 - activeCalcEval.pWin - activeCalcEval.pLoss) * 100
          );
          const activeCalcLabel = `${calcTeamShort} ${
            isMoneyline ? 'ML' : formatLine(hasValidCalcInput ? parsedLine : calcMarketLine)
          }`;

          return (
            <div
              role="group"
              aria-labelledby={calcHeadingId}
              className="space-y-3.5 pt-3.5"
            >
              {/* Header + Side Toggle */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p id={calcHeadingId} className="text-small font-semibold text-[#D1D5DB]">
                  {isFirstHalf
                    ? 'Referencia rápida de valor 1H para casas MX'
                    : 'Referencia rápida de valor para casas MX'}
                </p>
                {signal.sides && signal.sides.length === 2 && (
                  <div className="inline-flex rounded-lg border border-white/[0.12] bg-[#090A0D] p-0.5">
                    {signal.sides.map((s, idx) => (
                      <button
                        key={s.key}
                        type="button"
                        onClick={() => handleSelectCalcSide(idx)}
                        className={`mono-nums inline-flex min-h-[44px] items-center rounded-md px-3 text-small font-semibold transition-colors ${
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
                className={`rounded-xl border px-3.5 py-2.5 text-small ${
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
                    {currentEval.evPct > 0 ? (
                      <>
                        {isMoneyline ? 'Con valor en ML (' : `Con valor en ${formatLine(calcMarketLine)} (`}
                        <AnimatedNumber
                          value={currentEval.evPct}
                          format={formatEvSigned}
                          durationMs={220}
                        />
                        {` a ${isMoneyline || useDynamicOddsPresets ? formatOdds(calcSideOdds) : '-110'})`}
                      </>
                    ) : isMoneyline ? (
                      `Sin valor en ML a ${formatOdds(calcSideOdds)}`
                    ) : (
                      `Sin valor en ${formatLine(calcMarketLine)} a ${useDynamicOddsPresets ? formatOdds(calcSideOdds) : '-110'}`
                    )}
                  </span>
                </div>
                <div className="mt-1.5 flex flex-wrap items-center gap-x-4 gap-y-1 text-[#D1D5DB]">
                  {breakevenCurrent && (
                    <span className="mono-nums">
                      {isMoneyline ? (
                        <>En <strong>ML</strong>:{' '}</>
                      ) : (
                        <>En <strong>{formatLine(calcMarketLine)}</strong>:{' '}</>
                      )}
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

              {/* Probability Bridge for active Calc. MX line & book odds */}
              <div className="rounded-xl border border-white/[0.08] bg-[#090A0D]/55 px-3 py-2.5">
                <ProbabilityBridge
                  title={`Puente de probabilidad · ${myBook}`}
                  modelProbPct={activeCalcEval.pWin * 100}
                  impliedProbPct={activeCalcImplied}
                  pushProbPct={activeCalcPushPct}
                  sideOdds={activeCalcOdds}
                  sideLabel={activeCalcLabel}
                  bookLabel={myBook}
                />
              </div>

              {/* 5x4 Precomputed EV+ Matrix (zero typing; 1 tap selects into custom summary) */}
              <div
                tabIndex={0}
                role="region"
                aria-labelledby={`${idPrefix}-mx-matrix-caption`}
                className="overflow-x-auto rounded-xl border border-white/[0.10] bg-[#090A0D]/60"
              >
                <table className="w-full border-separate border-spacing-0 text-small">
                  <caption id={`${idPrefix}-mx-matrix-caption`} className="visually-hidden">
                    Tabla rápida de valor estimado para {calcTeamShort} según línea y momio en casas de México
                  </caption>
                  <thead>
                    <tr className="text-[#9CA3AF]">
                      <th scope="col" className="border-b border-white/[0.08] px-1.5 py-2 text-left font-medium sm:px-2.5">
                        {isMoneyline ? 'Mercado' : isTotals ? 'Total' : 'Línea'}
                      </th>
                      {activeOddsPresets.map((preset) => (
                        <th key={preset.am} scope="col" className="mono-nums border-b border-white/[0.08] px-0.5 py-2 text-center font-medium sm:px-1.5">
                          <span className="block text-caption font-semibold text-[#D1D5DB] sm:text-small">{formatOdds(preset.am)}</span>
                          <span className="text-caption font-normal text-[#9CA3AF]">{preset.dec}</span>
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {matrixLines.map((rowLine, rowIdx) => {
                      const isCurrentRow = isMoneyline || Math.abs(rowLine - calcMarketLine) < 1e-6;
                      const rowLineStr = isMoneyline ? 'ML' : formatLine(rowLine);
                      const rowBorderCls = rowIdx > 0 ? 'border-t border-white/[0.06]' : '';
                      return (
                        <tr
                          key={rowLine}
                          className={isCurrentRow ? 'bg-white/[0.04]' : undefined}
                        >
                          <th
                            scope="row"
                            className={`mono-nums whitespace-nowrap px-1.5 py-1.5 text-left text-caption font-semibold text-[#F3F4F6] sm:px-2.5 sm:text-small ${rowBorderCls}`}
                          >
                            <span>{rowLineStr}</span>
                            {isCurrentRow && (
                              <span className="mt-0.5 block w-fit rounded bg-[#C8F135]/15 px-1 py-0.5 text-caption leading-none font-bold text-[#C8F135] sm:mt-0 sm:ml-1.5 sm:inline-block sm:px-1.5">
                                Actual
                              </span>
                            )}
                          </th>
                          {activeOddsPresets.map((preset) => {
                            const b = preset.am < 0 ? 100 / Math.abs(preset.am) : preset.am / 100;
                            const cell = evaluateLineOdds({
                              line: rowLine,
                              oddsMultiplier: { b, impliedPct: (1 / (1 + b)) * 100 },
                              calcKey,
                              calcFair,
                              openingLine: calcOpeningLine,
                              sport: signal.sport,
                              isTotals,
                              isFirstHalf,
                              isMoneyline,
                              mlWinProbPct: calcCoverProb,
                              nhlLambdaHome: nhlLamH,
                              nhlLambdaAway: nhlLamA,
                            });
                            const isSelected =
                              (isMoneyline || (!Number.isNaN(parsedLine) && Math.abs(parsedLine - rowLine) < 1e-6)) &&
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
                                    if (!isMoneyline) setMyLineInput(rowLineStr);
                                    setMyOddsInput(formatOdds(preset.am));
                                  }}
                                  aria-label={`${rowLineStr} con momio ${formatOdds(preset.am)} (${preset.dec}): valor ${evStr}`}
                                  aria-pressed={isSelected}
                                  className={`mono-nums inline-flex min-h-[44px] w-full items-center justify-center rounded-lg border px-0.5 text-caption transition-colors hover:border-[#C8F135]/50 sm:px-1.5 sm:text-small ${toneCls} ${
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
                <p className="text-small font-medium text-[#9CA3AF]">
                  ¿Otro momio o línea exacta? Ajústalo aquí:
                </p>
                <div className={`mt-2 grid grid-cols-1 gap-2.5 ${isMoneyline ? 'sm:grid-cols-2' : 'sm:grid-cols-3'}`}>
                  <div>
                    <label htmlFor={bookSelectId} className="block text-small text-[#9CA3AF]">
                      Casa
                    </label>
                    <select
                      id={bookSelectId}
                      name="bookmaker"
                      value={myBook}
                      onChange={(e) => setMyBook(e.target.value as 'Novibet' | 'Playdoit' | 'Draftea')}
                      className="mono-nums mt-1 min-h-[44px] w-full rounded-lg border border-white/[0.14] bg-[#090A0D]/80 px-2.5 py-2 text-body text-[#F3F4F6] sm:text-small"
                    >
                      <option value="Novibet">Novibet</option>
                      <option value="Playdoit">Playdoit</option>
                      <option value="Draftea">Draftea</option>
                    </select>
                  </div>
                  {!isMoneyline && (
                    <div>
                      <label htmlFor={lineInputId} className="block text-small text-[#9CA3AF]">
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
                          placeholder={isTotals ? (signal.sport === 'NHL' ? '6.5' : '48.5') : '+1.5 o -3.5'}
                          className="mono-nums min-h-[44px] min-w-0 flex-1 rounded-lg border border-white/[0.14] bg-[#090A0D]/80 px-2.5 py-2 text-body text-[#F3F4F6] sm:text-small"
                        />
                        {!isTotals && (
                          <button
                            type="button"
                            onClick={() => setMyLineInput((v) => toggleNumericSign(v))}
                            aria-label="Cambiar signo del spread"
                            className="mono-nums inline-flex min-h-[44px] min-w-[44px] shrink-0 items-center justify-center rounded-lg border border-white/[0.14] bg-[#090A0D]/80 text-small font-bold text-[#D1D5DB] hover:border-[#C8F135]/50 hover:text-[#C8F135]"
                          >
                            ±
                          </button>
                        )}
                      </div>
                    </div>
                  )}
                  <div>
                    <label htmlFor={oddsInputId} className="block text-small text-[#9CA3AF]">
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
                        className="mono-nums min-h-[44px] min-w-0 flex-1 rounded-lg border border-white/[0.14] bg-[#090A0D]/80 px-2.5 py-2 text-body text-[#F3F4F6] sm:text-small"
                      />
                      <button
                        type="button"
                        onClick={() => setMyOddsInput((v) => toggleNumericSign(v))}
                        aria-label="Cambiar signo del momio"
                        className="mono-nums inline-flex min-h-[44px] min-w-[44px] shrink-0 items-center justify-center rounded-lg border border-white/[0.14] bg-[#090A0D]/80 text-small font-bold text-[#D1D5DB] hover:border-[#C8F135]/50 hover:text-[#C8F135]"
                      >
                        ±
                      </button>
                    </div>
                    <p id={oddsHelpId} className="mt-1 text-small text-[#9CA3AF]">
                      Americano (-110, +105) o decimal (1.91)
                    </p>
                  </div>
                </div>

                {Number.isNaN(parsedLine) || !oddsInfo ? (
                  <p className="mt-2 text-small text-[#9CA3AF]">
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
                    isMoneyline,
                    mlWinProbPct: calcCoverProb,
                    nhlLambdaHome: nhlLamH,
                    nhlLambdaAway: nhlLamA,
                  });
                  const fullKelly = Math.max(0, custom.ev / oddsInfo.b);
                  const rawQuarterKelly = Math.max(0, 0.25 * fullKelly * 100);
                  const edgeMin = isMoneyline
                    ? 3.0
                    : isNhlPuckLine
                      ? 3.0
                      : isTotals
                        ? signal.sport === 'NHL'
                          ? 0.35
                          : isFirstHalf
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
                  const tier2EdgeMin =
                    !isMoneyline && !isTotals && !isFirstHalf && signal.sport === 'NBA'
                      ? 4.0
                      : Number((edgeMin * 1.5).toFixed(2));
                  const adverseMoveLimit = isMoneyline || isNhlPuckLine
                    ? 3.5
                    : isTotals
                      ? signal.sport === 'NHL'
                        ? 0.5
                        : isFirstHalf
                          ? 1.0
                          : 1.5
                      : isFirstHalf
                        ? 0.5
                        : 1.0;
                  const probMv = signal.prob_move_pct ?? signal.line_move;
                  const marketAgainst =
                    isMoneyline || isNhlPuckLine
                      ? (calcKey === 'home' && probMv <= -adverseMoveLimit) ||
                        (calcKey === 'away' && probMv >= adverseMoveLimit)
                      : isTotals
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
                  } else if (calcScore === 3) {
                    if (custom.evPct > 0) {
                      customVerdict = 'Pick';
                      suggestedStake = Math.min(1.0, rawQuarterKelly);
                    } else {
                      customVerdict = 'Valor';
                      suggestedStake = 0;
                    }
                  } else if (calcScore === 2) {
                    if (!calcFairOk) {
                      customVerdict = 'Pick';
                      suggestedStake = 0.5;
                    } else if (custom.evPct > 0) {
                      customVerdict = 'Pick';
                      suggestedStake = Math.min(0.75, rawQuarterKelly);
                    } else {
                      customVerdict = 'Valor';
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

                  const shortUnit = formatEdgeShortUnit(edgeUnit);
                  const skipReason =
                    customVerdict === 'Skip' && custom.evPct > 0
                      ? signal.injury_shock
                        ? 'Sin apuesta: bloqueado por una noticia de lesión de último minuto (la línea se movió brusco en <15 min).'
                        : oppHasMarketSignal
                          ? 'Sin apuesta: el dinero profesional o la línea van en contra de este lado.'
                          : calcFairOk && marketAgainst && calcScore < 2
                            ? 'Sin apuesta: la línea se mueve en contra sin apoyo de dinero profesional.'
                            : calcScore < 2
                              ? `Sin apuesta: sin apoyo del dinero profesional se requiere ventaja ≥ ${tier2EdgeMin.toFixed(edgeUnit === 'goals' ? 2 : 1)} ${shortUnit}.`
                              : null
                      : null;

                  return (
                    <div className="mt-3 grid grid-cols-2 gap-2.5 border-t border-white/[0.08] pt-2.5 text-small sm:grid-cols-3">
                      <div>
                        <p className="text-[#9CA3AF]">Prob. vs impl.</p>
                        <p className="mono-nums font-semibold text-[#F3F4F6]">
                          {(custom.pWin * 100).toFixed(1)}% / {oddsInfo.impliedPct.toFixed(1)}%
                        </p>
                      </div>
                      <div className="text-right sm:text-left">
                        <p className="text-[#9CA3AF]">Valor ({myBook})</p>
                        <p
                          className={`mono-nums font-bold ${
                            custom.evPct > 0
                              ? 'text-teal-300'
                              : custom.evPct < 0
                                ? 'text-rose-400'
                                : 'text-[#9CA3AF]'
                          }`}
                        >
                          <AnimatedNumber
                            value={custom.evPct}
                            format={formatEvSigned}
                            durationMs={200}
                          />{' '}
                          ({formatEdgeValue(custom.customEdge, edgeUnit)})
                        </p>
                      </div>
                      <div className="col-span-2 flex items-center justify-between border-t border-white/[0.08] pt-2 sm:col-span-1 sm:block sm:border-t-0 sm:pt-0 sm:text-right">
                        <p className="text-[#9CA3AF]">Monto sugerido</p>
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
                        <p className="col-span-2 text-caption text-[#9CA3AF] sm:col-span-3">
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
