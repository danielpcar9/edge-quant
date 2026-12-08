import type { ActiveSignal, SideComparison, Sport } from '../types';

/**
 * Line-probability model shared by Calc. MX, the margin histogram and the alt-line pricer.
 * Mirrors the backend (engine/probability.py): Student-t for NFL/NBA with the live-line prior,
 * discrete Poisson + tie boost + empty net + OT for NHL. Moved verbatim from SignalDetailsPanel.
 */
/** Closed-form exact Student-t CDF for integer degrees of freedom (matches backend). */
export function studentTCdf(t: number, df: number): number {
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

export function parseOddsToProfitMultiplier(raw: string): { b: number; impliedPct: number } | null {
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

export const MX_ODDS_PRESETS: { am: number; dec: string }[] = [
  { am: -105, dec: '1.95' },
  { am: -110, dec: '1.91' },
  { am: -115, dec: '1.87' },
  { am: -120, dec: '1.83' },
];

export const OPENING_PRIOR_WEIGHT_BY_SPORT: Record<Sport, number> = {
  NFL: 0.65,
  NBA: 0.65,
  NHL: 0.60,
};
export const STUDENT_T_DF_BY_SPORT: Record<'NFL' | 'NBA', number> = {
  NFL: 8,
  NBA: 12,
};
export const NHL_TIE_BOOST = 0.42;
export const NHL_EMPTY_NET_RATE = 0.35;
export const NHL_OT_LAMBDA_TILT = 0.08;
export const NHL_EXPECTED_OT_EN_DELTA = 0.29;

export function noVigFirstProbPct(oddsA?: number | null, oddsB?: number | null): number | null {
  if (oddsA == null || oddsB == null || oddsA === 0 || oddsB === 0) return null;
  const imp = (o: number) => (o < 0 ? Math.abs(o) / (Math.abs(o) + 100) : 100 / (o + 100));
  const pa = imp(oddsA);
  const pb = imp(oddsB);
  const tot = pa + pb;
  if (tot <= 0) return null;
  return (pa / tot) * 100;
}

export function poissonPmfArray(lam: number, maxK = 12): number[] {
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

export function nhlCondOverProbExact(regSum: number, shareH: number, totalLine: number): number {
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

export function invertNhlRegSumForTotal(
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

export function applyNhlLivePrior(params: {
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
export function evaluateNhlDiscreteLine(params: {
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

export function buildMlOddsPresets(centerOdds: number): { am: number; dec: string }[] {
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

export function evaluateLineOdds(params: {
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
    const lamH = nhlLambdaHome ?? Math.max(1.5, ((isTotals ? calcFair : 6.1) - NHL_EXPECTED_OT_EN_DELTA) / 2);
    const lamA = nhlLambdaAway ?? Math.max(1.5, ((isTotals ? calcFair : 6.1) - NHL_EXPECTED_OT_EN_DELTA) / 2);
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

  const priorWeight = OPENING_PRIOR_WEIGHT_BY_SPORT[sport] ?? 0.15;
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

export function formatBreakevenOdds(pWin: number, pLoss: number): { american: string; decimal: string } | null {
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

export function findTightestPlayableLine(params: {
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

// ---------------------------------------------------------------------------
// Signal-level helpers for "Nuestra lectura" (histogram + alt-line pricer).
// They reuse the exact Calc. MX math above, so every % matches the backend.
// ---------------------------------------------------------------------------

const STD_ODDS = { b: 100 / 110, impliedPct: (110 / 210) * 100 };

export const isTotalsMarket = (market: ActiveSignal['market']): boolean =>
  market === 'totals' || market === 'totals_1h';
export const isFirstHalfMarket = (market: ActiveSignal['market']): boolean =>
  market === 'spreads_1h' || market === 'totals_1h';

/** Student-t scale (σ·sqrt((df−2)/df)) and df used by NFL/NBA line probabilities. */
export function studentTParams(
  sport: Sport,
  isTotals: boolean,
  isFirstHalf: boolean
): { scale: number; df: number } {
  const df = STUDENT_T_DF_BY_SPORT[sport as 'NFL' | 'NBA'] ?? 10;
  const sigma = isTotals
    ? isFirstHalf
      ? sport === 'NFL'
        ? 9.8
        : 13.8
      : sport === 'NFL'
        ? 13.8
        : 19.5
    : isFirstHalf
      ? sport === 'NFL'
        ? 9.6
        : 9.8
      : sport === 'NFL'
        ? 13.5
        : 13.8;
  return { scale: sigma * Math.sqrt((df - 2) / df), df };
}

/** NHL lambdas after the live-market prior, exactly as Calc. MX builds them. */
export function resolveNhlLambdas(
  signal: ActiveSignal,
  calcFair: number
): { lambdaHome: number; lambdaAway: number } | null {
  if (signal.sport !== 'NHL') return null;
  const isTotals = isTotalsMarket(signal.market);
  const fallback = Math.max(1.5, ((isTotals ? calcFair : 6.1) - NHL_EXPECTED_OT_EN_DELTA) / 2);
  const rawH = signal.nhl_context?.lambda_home ?? fallback;
  const rawA = signal.nhl_context?.lambda_away ?? fallback;
  const overSide = isTotals ? signal.sides?.find((s) => s.key === 'over') : undefined;
  const underSide = isTotals ? signal.sides?.find((s) => s.key === 'under') : undefined;
  return applyNhlLivePrior({
    lambdaHome: rawH,
    lambdaAway: rawA,
    isTotals,
    liveHomeMlProbPct: noVigFirstProbPct(signal.moneyline?.home_market_odds, signal.moneyline?.away_market_odds),
    liveTotalLine: isTotals ? (overSide?.market_line ?? signal.current_line) : null,
    liveOverProbPct: isTotals ? noVigFirstProbPct(overSide?.odds, underSide?.odds) : null,
  });
}

export interface LineProb {
  /** Probabilities in [0, 1]. */
  win: number;
  push: number;
  loss: number;
}

/** Win / push / loss of `side` at an arbitrary (alternate) line. Prior stays anchored to the live market line. */
export function sideProbAtLine(signal: ActiveSignal, side: SideComparison, line: number): LineProb {
  const isTotals = isTotalsMarket(signal.market);
  const lambdas = resolveNhlLambdas(signal, side.fair_line);
  const res = evaluateLineOdds({
    line,
    oddsMultiplier: STD_ODDS,
    calcKey: side.key,
    calcFair: side.fair_line,
    openingLine: side.market_line,
    sport: signal.sport,
    isTotals,
    isFirstHalf: isFirstHalfMarket(signal.market),
    nhlLambdaHome: lambdas?.lambdaHome ?? null,
    nhlLambdaAway: lambdas?.lambdaAway ?? null,
  });
  const win = Math.max(0, Math.min(1, res.pWin));
  const loss = Math.max(0, Math.min(1, res.pLoss));
  return { win, loss, push: Math.max(0, 1 - win - loss) };
}

/** The opposite side's line for the same bet (spreads flip the sign, totals keep the number). */
export const oppositeLine = (isTotals: boolean, line: number): number =>
  isTotals ? line : Number((-line).toFixed(1));

/** Fair (no-vig, push excluded) American price for a win probability out of decided outcomes. */
export function fairOddsFromProb(p: LineProb): number | null {
  const decided = p.win + p.loss;
  if (decided <= 0) return null;
  const pct = (p.win / decided) * 100;
  if (pct < 1 || pct > 99) return null;
  const am = pct >= 50 ? -Math.round((100 * pct) / (100 - pct)) : Math.round((100 * (100 - pct)) / pct);
  return am === -100 ? 100 : am;
}

export interface DistributionPoint {
  /** Home margin (spreads) or game total (totals), in whole points/goals. */
  x: number;
  p: number;
}

export interface ModelDistribution {
  kind: 'spread' | 'total';
  points: DistributionPoint[];
  /** Model mean of x (after the live-line prior). */
  mean: number;
}

/**
 * Exact model distribution behind the cover probabilities: home margin for spreads,
 * game total for totals. NFL/NBA bins the Student-t (CDF(k+½) − CDF(k−½)); NHL enumerates
 * the Poisson + tie boost + empty net + OT outcomes. Returns null for moneyline signals.
 */
export function modelDistribution(signal: ActiveSignal): ModelDistribution | null {
  if (signal.market === 'moneyline') return null;
  const isTotals = isTotalsMarket(signal.market);
  const anchorKey = isTotals ? 'over' : 'home';
  const anchor = signal.sides?.find((s) => s.key === anchorKey);
  const fair = anchor?.fair_line ?? (isTotals ? signal.fair_total : signal.fair_line);
  const market = anchor?.market_line ?? signal.current_line;
  if (fair == null || !Number.isFinite(fair) || !Number.isFinite(market)) return null;

  if (signal.sport === 'NHL') {
    const lambdas = resolveNhlLambdas(signal, fair);
    if (!lambdas) return null;
    const maxK = 12;
    const pmfH = poissonPmfArray(lambdas.lambdaHome, maxK);
    const pmfA = poissonPmfArray(lambdas.lambdaAway, maxK);
    let norm = 0;
    for (let h = 0; h <= maxK; h += 1)
      for (let a = 0; a <= maxK; a += 1) norm += pmfH[h] * pmfA[a] * (h === a ? 1 + NHL_TIE_BOOST : 1);
    const pOtHome = Math.min(
      0.62,
      Math.max(0.38, 0.5 + NHL_OT_LAMBDA_TILT * (lambdas.lambdaHome - lambdas.lambdaAway))
    );
    const acc = new Map<number, number>();
    const put = (h: number, a: number, w: number) => {
      const x = isTotals ? h + a : h - a;
      acc.set(x, (acc.get(x) ?? 0) + w);
    };
    for (let h = 0; h <= maxK; h += 1) {
      for (let a = 0; a <= maxK; a += 1) {
        const w = (pmfH[h] * pmfA[a] * (h === a ? 1 + NHL_TIE_BOOST : 1)) / norm;
        const d = h - a;
        if (d === 0) {
          put(h + 1, a, w * pOtHome);
          put(h, a + 1, w * (1 - pOtHome));
        } else if (d === 1) {
          put(h + 1, a, w * NHL_EMPTY_NET_RATE);
          put(h, a, w * (1 - NHL_EMPTY_NET_RATE));
        } else if (d === -1) {
          put(h, a + 1, w * NHL_EMPTY_NET_RATE);
          put(h, a, w * (1 - NHL_EMPTY_NET_RATE));
        } else {
          put(h, a, w);
        }
      }
    }
    const points = [...acc.entries()]
      .map(([x, p]) => ({ x, p }))
      .filter((pt) => pt.p >= 0.002)
      .sort((a, b) => a.x - b.x);
    const mean = points.reduce((s, pt) => s + pt.x * pt.p, 0) / Math.max(1e-9, points.reduce((s, pt) => s + pt.p, 0));
    return { kind: isTotals ? 'total' : 'spread', points, mean };
  }

  const w = OPENING_PRIOR_WEIGHT_BY_SPORT[signal.sport] ?? 0.15;
  const effective = (1 - w) * fair + w * market;
  const mean = isTotals ? effective : -effective;
  const { scale, df } = studentTParams(signal.sport, isTotals, isFirstHalfMarket(signal.market));
  const span = Math.ceil(scale * 2.6);
  const lo = Math.floor(mean - span);
  const hi = Math.ceil(mean + span);
  const points: DistributionPoint[] = [];
  for (let k = Math.max(isTotals ? 0 : -999, lo); k <= hi; k += 1) {
    const p = studentTCdf((k + 0.5 - mean) / scale, df) - studentTCdf((k - 0.5 - mean) / scale, df);
    points.push({ x: k, p });
  }
  return { kind: isTotals ? 'total' : 'spread', points, mean };
}

/** Book-style signed line used in pick labels and grading ("+5.5", "-3.0", "0.0"). */
export function formatPickLine(line: number): string {
  const r = Math.round(line * 10) / 10;
  if (r === 0) return '0.0';
  return r > 0 ? `+${r.toFixed(1)}` : `-${Math.abs(r).toFixed(1)}`;
}

/**
 * A copy of `signal` re-pointed at `side` and `line` so Mis picks can follow an alternate line.
 * At the market line the side keeps its real book price; off-market lines store a −110 placeholder
 * flagged `odds_estimated` (never the fair price as if it were the book's odds).
 */
export function altLineSignal(
  signal: ActiveSignal,
  side: SideComparison,
  line: number,
  prob: LineProb,
  trackId: string
): ActiveSignal {
  const isTotals = isTotalsMarket(signal.market);
  const atMarket = Math.abs(line - side.market_line) < 1e-6;
  if (atMarket && side.key === signal.side_key) return signal;
  const odds = atMarket && Number.isFinite(side.odds) && side.odds !== 0 ? side.odds : -110;
  const b = odds < 0 ? 100 / Math.abs(odds) : odds / 100;
  const implied = (1 / (1 + b)) * 100;
  const isOver = side.key === 'over';
  const recommendedSide = isTotals
    ? `${isOver ? 'OVER' : 'UNDER'} ${line.toFixed(1)}`
    : `${side.team} ${formatPickLine(line)}`;
  const statEdge = isTotals ? (isOver ? side.fair_line - line : line - side.fair_line) : line - side.fair_line;
  return {
    ...signal,
    track_id: trackId,
    odds_estimated: !atMarket,
    recommended_side: recommendedSide,
    recommended_team: isTotals ? (isOver ? 'OVER' : 'UNDER') : side.team,
    side_key: side.key,
    side_fair_line: side.fair_line,
    side_market_line: line,
    side_odds: odds,
    cover_prob_pct: Math.round(prob.win * 1000) / 10,
    push_prob_pct: Math.round(prob.push * 1000) / 10,
    implied_prob_pct: Math.round(implied * 10) / 10,
    ev_pct: Math.round((prob.win * b - prob.loss) * 1000) / 10,
    stat_edge: Math.round(statEdge * 100) / 100,
    verdict: 'SKIP',
    stake_units: 0,
  };
}
