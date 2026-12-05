import type {
  ActiveSignal,
  AuditedSignalRow,
  ClvValidationResponse,
  FinishedGameResult,
  MarketFilter,
  Sport,
} from '../types';
import {
  americanToDecimalNet,
  americanToImpliedProb,
  gradePickAgainstFinalScore,
  roundMoney,
} from './trackedPicks';

export type LadderMode = 'classic' | 'vault';
export type LadderLevel = 'conservative' | 'normal' | 'aggressive';
export type LadderStepResult = 'pending' | 'win' | 'loss' | 'push';
export type LadderStatus = 'active' | 'completed' | 'cashed_out' | 'busted';

export interface LadderLevelMeta {
  id: LadderLevel;
  label: string;
  shortDesc: string;
  mode: LadderMode;
  vaultPct: number;
}

export const LADDER_LEVELS: readonly LadderLevelMeta[] = [
  {
    id: 'conservative',
    label: 'Conservador',
    shortDesc: 'Guarda 35% al ganar y apuesta menos en cuotas altas',
    mode: 'vault',
    vaultPct: 35,
  },
  {
    id: 'normal',
    label: 'Normal',
    shortDesc: 'Guarda 25% al ganar y ajusta el monto a la cuota',
    mode: 'vault',
    vaultPct: 25,
  },
  {
    id: 'aggressive',
    label: 'Agresiva',
    shortDesc: 'Reinvierte casi todo para llegar en menos pasos',
    mode: 'classic',
    vaultPct: 0,
  },
] as const;

export function getLadderLevel(mode: LadderMode, vaultPct: number): LadderLevel {
  if (mode === 'classic' || vaultPct <= 0) return 'aggressive';
  if (vaultPct >= 30) return 'conservative';
  return 'normal';
}

export function getLadderLevelMeta(level: LadderLevel): LadderLevelMeta {
  return LADDER_LEVELS.find((l) => l.id === level) ?? LADDER_LEVELS[1];
}

export const LADDER_MIN_EV_PCT = 3.0;
export const LADDER_MIN_PROB_EDGE_PP = 2.5;
export const LADDER_MIN_COVER_PROB_PCT = 54.0;
export const LADDER_EV_RANK_CAP_PCT = 12.0;
export const LADDER_CONTRA_MONEY_WARN_PCT = 70.0;
export const LADDER_HORIZON_WARN_HOURS = 72.0;
export const LADDER_MAX_ROADMAP_STEPS = 15;
export const LADDER_STORAGE_KEY = 'edge_quant_ladder_v1';

export interface LadderStep {
  id: string;
  stepNumber: number;
  game_id: string;
  market: MarketFilter;
  sport: Sport;
  matchup: string;
  recommended_side: string;
  recommended_team: string;
  side_odds: number;
  cover_prob_pct: number;
  implied_prob_pct: number;
  push_prob_pct: number;
  ev_pct: number;
  commence_time: string;
  stake_mxn: number;
  is_final_step_capped: boolean;
  surplus_protected_mxn: number;
  result: LadderStepResult;
  result_source?: 'manual' | 'auto';
  final_score?: string | null;
  added_at: string;
}

export interface LadderChallenge {
  id: string;
  created_at: string;
  finished_at?: string | null;
  initial_mxn: number;
  target_mxn: number;
  mode: LadderMode;
  /** Percentage of net win profit locked into Vault (0 in classic mode, e.g. 25 in vault mode). */
  vault_pct: number;
  status: LadderStatus;
  steps: LadderStep[];
}

export interface LadderState {
  active: LadderChallenge | null;
  history: LadderChallenge[];
}

export interface LadderMetrics {
  activePotMxn: number;
  vaultMxn: number;
  totalEquityMxn: number;
  netPnlMxn: number;
  remainingToTargetMxn: number;
  progressPct: number;
  completedSteps: number;
  wins: number;
  losses: number;
  pushes: number;
  hasPendingStep: boolean;
  nextStepNumber: number;
  houseMoneyUnlocked: boolean;
  targetReached: boolean;
  isBusted: boolean;
  canCashOut: boolean;
}

export interface NextStepPlan {
  stakeMxn: number;
  reserveKeptMxn: number;
  riskPctOfPot: number;
  isFinalStepCapped: boolean;
  surplusProtectedMxn: number;
  projectedNetProfitMxn: number;
  projectedVaultAddMxn: number;
  projectedNextPotMxn: number;
  projectedTotalAfterWinMxn: number;
}

export interface RoadmapStep {
  stepNumber: number;
  stakeMxn: number;
  reserveKeptMxn: number;
  netProfitMxn: number;
  vaultAddMxn: number;
  totalAfterWinMxn: number;
  isFinalStepCapped: boolean;
  cumulativeSurvivalPct: number;
}

export interface RankedLadderCandidate {
  signal: ActiveSignal;
  probEdgePp: number;
  ladderScore: number;
  marketLabel: string;
  contraMoneyPct: number | null;
  hoursToKickoff: number | null;
  warnings: string[];
}

export interface LadderNearMiss {
  signal: ActiveSignal;
  probEdgePp: number;
  reasons: string[];
}

export function marketShortLabel(market: MarketFilter): string {
  switch (market) {
    case 'moneyline':
      return 'ML';
    case 'spreads':
      return 'Spread';
    case 'totals':
      return 'Total';
    case 'spreads_1h':
      return 'Spread 1H';
    case 'totals_1h':
      return 'Total 1H';
    default:
      return market;
  }
}

export function computeNextStepStake(
  activePotMxn: number,
  vaultMxn: number,
  targetMxn: number,
  mode: LadderMode,
  vaultPct: number,
  americanOdds: number
): NextStepPlan {
  const safePot = Math.max(0, roundMoney(activePotMxn));
  const safeVault = Math.max(0, roundMoney(vaultMxn));
  const safeTarget = Math.max(0, roundMoney(targetMxn));
  const totalNow = roundMoney(safePot + safeVault);
  const remaining = Math.max(0, roundMoney(safeTarget - totalNow));
  const b = americanToDecimalNet(americanOdds);
  const effectiveVaultPct = mode === 'vault' ? Math.min(50, Math.max(0, vaultPct)) : 0;

  if (safePot <= 0 || remaining <= 0 || b <= 0) {
    return {
      stakeMxn: 0,
      reserveKeptMxn: safePot,
      riskPctOfPot: 0,
      isFinalStepCapped: false,
      surplusProtectedMxn: 0,
      projectedNetProfitMxn: 0,
      projectedVaultAddMxn: 0,
      projectedNextPotMxn: safePot,
      projectedTotalAfterWinMxn: totalNow,
    };
  }

  // Exact minimum stake so total equity (activePot + vault + stake * b) hits targetMxn cleanly
  const neededStake = roundMoney(remaining / b);
  const level = getLadderLevel(mode, effectiveVaultPct);

  // Scale risk fraction of active pot by selected level & odds variance:
  // keeps a safety cushion on higher-variance underdog odds (+150/+200/+300)
  let riskFrac = 1.0;
  if (level === 'conservative') {
    riskFrac = b > 1.0 ? Math.max(0.45, Math.min(0.75, 0.75 / Math.sqrt(b))) : 0.75;
  } else if (level === 'normal') {
    riskFrac = b > 1.0 ? Math.max(0.58, Math.min(0.90, 0.90 / Math.sqrt(b))) : 0.90;
  } else {
    riskFrac = b > 1.0 ? Math.max(0.78, Math.min(1.0, 1.0 / Math.pow(b, 0.35))) : 1.0;
  }

  const desiredStake =
    safePot <= 15 && level !== 'conservative' ? safePot : roundMoney(safePot * riskFrac);
  const isFinalStepCapped = neededStake < desiredStake - 0.01;
  const stakeMxn = isFinalStepCapped
    ? Math.min(safePot, neededStake)
    : Math.min(safePot, desiredStake);
  const reserveKeptMxn = roundMoney(Math.max(0, safePot - stakeMxn));
  const surplusProtectedMxn = isFinalStepCapped ? reserveKeptMxn : 0;
  const riskPctOfPot = safePot > 0 ? Math.round((stakeMxn / safePot) * 1000) / 10 : 0;

  const projectedNetProfitMxn = roundMoney(stakeMxn * b);
  const projectedVaultAddMxn =
    effectiveVaultPct > 0 ? roundMoney(projectedNetProfitMxn * (effectiveVaultPct / 100)) : 0;
  const rollProfit = roundMoney(projectedNetProfitMxn - projectedVaultAddMxn);
  const projectedNextPotMxn = roundMoney(reserveKeptMxn + stakeMxn + rollProfit);
  const projectedTotalAfterWinMxn = roundMoney(safeVault + projectedVaultAddMxn + projectedNextPotMxn);

  return {
    stakeMxn,
    reserveKeptMxn,
    riskPctOfPot,
    isFinalStepCapped,
    surplusProtectedMxn,
    projectedNetProfitMxn,
    projectedVaultAddMxn,
    projectedNextPotMxn,
    projectedTotalAfterWinMxn,
  };
}

export function computeLadderMetrics(challenge: LadderChallenge): LadderMetrics {
  let activePotMxn = Math.max(0, roundMoney(challenge.initial_mxn));
  let vaultMxn = 0;
  let wins = 0;
  let losses = 0;
  let pushes = 0;
  let hasPendingStep = false;
  const effectiveVaultPct =
    challenge.mode === 'vault' ? Math.min(50, Math.max(0, challenge.vault_pct)) : 0;

  for (const step of challenge.steps) {
    if (step.result === 'pending') {
      hasPendingStep = true;
      continue;
    }
    const stake = Math.max(0, roundMoney(step.stake_mxn));
    const unriskedReserve = Math.max(0, roundMoney(activePotMxn - stake));
    if (step.result === 'win') {
      wins += 1;
      const b = americanToDecimalNet(step.side_odds);
      const netProfit = roundMoney(stake * b);
      const toVault = effectiveVaultPct > 0 ? roundMoney(netProfit * (effectiveVaultPct / 100)) : 0;
      const toRoll = roundMoney(netProfit - toVault);
      vaultMxn = roundMoney(vaultMxn + toVault);
      activePotMxn = roundMoney(unriskedReserve + stake + toRoll);
    } else if (step.result === 'loss') {
      losses += 1;
      activePotMxn = roundMoney(unriskedReserve);
    } else if (step.result === 'push') {
      pushes += 1;
    }
  }

  const totalEquityMxn = roundMoney(activePotMxn + vaultMxn);
  const netPnlMxn = roundMoney(totalEquityMxn - challenge.initial_mxn);
  const remainingToTargetMxn = Math.max(0, roundMoney(challenge.target_mxn - totalEquityMxn));
  const denom = Math.max(1, challenge.target_mxn - challenge.initial_mxn);
  const progressPct = Math.min(
    100,
    Math.max(0, Math.round(((totalEquityMxn - challenge.initial_mxn) / denom) * 1000) / 10)
  );
  const targetReached = totalEquityMxn >= challenge.target_mxn - 0.01 && challenge.target_mxn > 0;
  const isBusted = activePotMxn <= 0.01 && !hasPendingStep && !targetReached;
  const houseMoneyUnlocked = vaultMxn >= challenge.initial_mxn && challenge.initial_mxn > 0;
  const canCashOut = !hasPendingStep && !isBusted && !targetReached && totalEquityMxn > challenge.initial_mxn;

  return {
    activePotMxn,
    vaultMxn,
    totalEquityMxn,
    netPnlMxn,
    remainingToTargetMxn,
    progressPct,
    completedSteps: wins + losses + pushes,
    wins,
    losses,
    pushes,
    hasPendingStep,
    nextStepNumber: challenge.steps.length + 1,
    houseMoneyUnlocked,
    targetReached,
    isBusted,
    canCashOut,
  };
}

export function projectLadderRoadmap(
  activePotMxn: number,
  vaultMxn: number,
  targetMxn: number,
  mode: LadderMode,
  vaultPct: number,
  refOdds: number,
  refWinProbPct: number,
  startStepNumber = 1
): { steps: RoadmapStep[]; stepsRemaining: number; overallSurvivalPct: number } {
  const steps: RoadmapStep[] = [];
  let pot = Math.max(0, roundMoney(activePotMxn));
  let vault = Math.max(0, roundMoney(vaultMxn));
  const pWin = Math.min(0.95, Math.max(0.05, refWinProbPct / 100));
  let cumProb = 1.0;

  if (pot <= 0 || pot + vault >= targetMxn - 0.01) {
    return { steps: [], stepsRemaining: 0, overallSurvivalPct: 100 };
  }

  for (let i = 0; i < LADDER_MAX_ROADMAP_STEPS; i += 1) {
    const plan = computeNextStepStake(pot, vault, targetMxn, mode, vaultPct, refOdds);
    if (plan.stakeMxn <= 0) break;
    cumProb *= pWin;
    steps.push({
      stepNumber: startStepNumber + i,
      stakeMxn: plan.stakeMxn,
      reserveKeptMxn: plan.reserveKeptMxn,
      netProfitMxn: plan.projectedNetProfitMxn,
      vaultAddMxn: plan.projectedVaultAddMxn,
      totalAfterWinMxn: plan.projectedTotalAfterWinMxn,
      isFinalStepCapped: plan.isFinalStepCapped,
      cumulativeSurvivalPct: Math.round(cumProb * 1000) / 10,
    });
    pot = plan.projectedNextPotMxn;
    vault = roundMoney(vault + plan.projectedVaultAddMxn);
    if (pot + vault >= targetMxn - 0.01) break;
  }

  return {
    steps,
    stepsRemaining: steps.length,
    overallSurvivalPct: steps.length > 0 ? Math.round(cumProb * 1000) / 10 : 100,
  };
}

function getContraMoneyPct(signal: ActiveSignal): number | null {
  const isHomeOrOver = signal.side_key === 'home' || signal.side_key === 'over';
  const oppMoney = isHomeOrOver ? signal.away_money_pct : signal.home_money_pct;
  if (typeof oppMoney === 'number' && Number.isFinite(oppMoney) && oppMoney > 0 && oppMoney < 100) {
    return oppMoney;
  }
  return null;
}

/**
 * Strict deterministic comparator for Ladder candidates:
 *   1. Official PICK always ranks strictly above MAYBE regardless of EV
 *   2. Higher confluence_score (3/3 -> 2/3 -> 1/3)
 *   3. Higher survival * EV (EV capped at 12% so outlier projections don't distort ranking)
 *   4. Tiebreaker: higher cover_prob_pct
 */
export function compareLadderCandidates(
  a: RankedLadderCandidate,
  b: RankedLadderCandidate
): number {
  const aPick = a.signal.verdict === 'PICK' ? 1 : 0;
  const bPick = b.signal.verdict === 'PICK' ? 1 : 0;
  if (bPick !== aPick) return bPick - aPick;

  const aConf = a.signal.confluence_score ?? 0;
  const bConf = b.signal.confluence_score ?? 0;
  if (bConf !== aConf) return bConf - aConf;

  if (b.ladderScore !== a.ladderScore) return b.ladderScore - a.ladderScore;

  return (b.signal.cover_prob_pct ?? 0) - (a.signal.cover_prob_pct ?? 0);
}

/**
 * Filter & rank multi-sport, multi-market signals strictly for Ladder Challenge survival + EV+.
 * Hard gates:
 *   - Not SKIP, not injury_shock, not already started
 *   - EV >= +3.0%
 *   - cover_prob_pct - implied_prob_pct >= +2.5 pp
 *   - cover_prob_pct >= 54.0%
 * Strict hierarchy: official PICK > MAYBE, then confluence_score, then survival * min(EV, 12%).
 * Deduplicates by game_id using the exact same comparator.
 */
export function rankLadderCandidates(
  signals: ActiveSignal[],
  options: {
    include1H: boolean;
    nowMs: number;
    excludeIds?: Set<string>;
  }
): { candidates: RankedLadderCandidate[]; nearMisses: LadderNearMiss[] } {
  const { include1H, nowMs, excludeIds } = options;
  const bestByGame = new Map<string, RankedLadderCandidate>();
  const nearMissByGame = new Map<string, LadderNearMiss>();

  for (const s of signals) {
    if (!include1H && (s.market === 'spreads_1h' || s.market === 'totals_1h')) continue;
    if (s.injury_shock) continue;
    if (s.verdict === 'SKIP') continue;
    if (excludeIds && excludeIds.has(`${s.market}:${s.game_id}`)) continue;

    const kickoffMs = Date.parse(s.commence_time);
    if (Number.isFinite(kickoffMs) && kickoffMs <= nowMs) continue;

    const impliedPct =
      typeof s.implied_prob_pct === 'number' && s.implied_prob_pct > 0
        ? s.implied_prob_pct
        : Math.round(americanToImpliedProb(s.side_odds || -110) * 1000) / 10;
    const coverPct = typeof s.cover_prob_pct === 'number' ? s.cover_prob_pct : 0;
    const evPct = typeof s.ev_pct === 'number' ? s.ev_pct : 0;
    const probEdgePp = Math.round((coverPct - impliedPct) * 10) / 10;

    const reasons: string[] = [];
    if (evPct < LADDER_MIN_EV_PCT) {
      reasons.push(`Ventaja baja (+${evPct.toFixed(1)}%)`);
    }
    if (probEdgePp < LADDER_MIN_PROB_EDGE_PP) {
      reasons.push(`Margen corto (+${probEdgePp.toFixed(1)}%)`);
    }
    if (coverPct < LADDER_MIN_COVER_PROB_PCT) {
      reasons.push(`Probabilidad justa (${coverPct.toFixed(0)}%)`);
    }

    if (reasons.length > 0) {
      if (evPct > 0 && coverPct > impliedPct) {
        const prev = nearMissByGame.get(s.game_id);
        if (!prev || reasons.length < prev.reasons.length || (reasons.length === prev.reasons.length && evPct > prev.signal.ev_pct)) {
          nearMissByGame.set(s.game_id, { signal: s, probEdgePp, reasons });
        }
      }
      continue;
    }

    // Survival * EV capped at 12% (used within the same verdict + confluence tier)
    const cappedEv = Math.min(LADDER_EV_RANK_CAP_PCT, evPct);
    const score = (coverPct / 100) * cappedEv;

    const contraMoneyPct = getContraMoneyPct(s);
    const hoursToKickoff = Number.isFinite(kickoffMs)
      ? Math.round(((kickoffMs - nowMs) / 3_600_000) * 10) / 10
      : null;

    const warnings: string[] = [];
    if (contraMoneyPct !== null && contraMoneyPct > LADDER_CONTRA_MONEY_WARN_PCT) {
      warnings.push(`${Math.round(contraMoneyPct)}% del dinero en contra`);
    }
    if (hoursToKickoff !== null && hoursToKickoff > LADDER_HORIZON_WARN_HOURS) {
      const daysAway = Math.max(3, Math.round(hoursToKickoff / 24));
      warnings.push(`Falta >72h (~${daysAway}d) · línea/clima pueden cambiar`);
    }

    const cand: RankedLadderCandidate = {
      signal: s,
      probEdgePp,
      ladderScore: Math.round(score * 1000) / 1000,
      marketLabel: marketShortLabel(s.market),
      contraMoneyPct,
      hoursToKickoff,
      warnings,
    };

    const existing = bestByGame.get(s.game_id);
    if (!existing || compareLadderCandidates(cand, existing) < 0) {
      bestByGame.set(s.game_id, cand);
    }
  }

  const candidates = Array.from(bestByGame.values()).sort(compareLadderCandidates);

  // Exclude games that already qualified via another market from nearMisses
  const nearMisses = Array.from(nearMissByGame.values())
    .filter((nm) => !bestByGame.has(nm.signal.game_id))
    .sort((a, b) => a.reasons.length - b.reasons.length || b.signal.ev_pct - a.signal.ev_pct)
    .slice(0, 3);

  return { candidates, nearMisses };
}

export function createLadderChallenge(
  initialMxn: number,
  targetMxn: number,
  mode: LadderMode,
  vaultPct: number
): LadderChallenge {
  const cleanInit = Math.max(10, roundMoney(initialMxn));
  const cleanTarget = Math.max(roundMoney(cleanInit * 1.25), roundMoney(targetMxn));
  return {
    id: `ladder-${Date.now()}`,
    created_at: new Date().toISOString(),
    finished_at: null,
    initial_mxn: cleanInit,
    target_mxn: cleanTarget,
    mode,
    vault_pct: mode === 'vault' ? Math.min(50, Math.max(5, Math.round(vaultPct))) : 0,
    status: 'active',
    steps: [],
  };
}

export function signalToLadderStep(
  signal: ActiveSignal,
  challenge: LadderChallenge
): LadderStep {
  const metrics = computeLadderMetrics(challenge);
  const odds = signal.side_odds || -110;
  const plan = computeNextStepStake(
    metrics.activePotMxn,
    metrics.vaultMxn,
    challenge.target_mxn,
    challenge.mode,
    challenge.vault_pct,
    odds
  );
  const impliedPct =
    typeof signal.implied_prob_pct === 'number' && signal.implied_prob_pct > 0
      ? signal.implied_prob_pct
      : Math.round(americanToImpliedProb(odds) * 1000) / 10;

  return {
    id: `step-${Date.now()}-${metrics.nextStepNumber}`,
    stepNumber: metrics.nextStepNumber,
    game_id: signal.game_id,
    market: signal.market,
    sport: signal.sport,
    matchup: `${signal.away_team} @ ${signal.home_team}`,
    recommended_side: signal.recommended_side,
    recommended_team: signal.recommended_team,
    side_odds: odds,
    cover_prob_pct: signal.cover_prob_pct,
    implied_prob_pct: impliedPct,
    push_prob_pct: signal.push_prob_pct ?? 0,
    ev_pct: signal.ev_pct,
    commence_time: signal.commence_time,
    stake_mxn: plan.stakeMxn,
    is_final_step_capped: plan.isFinalStepCapped,
    surplus_protected_mxn: plan.surplusProtectedMxn,
    result: 'pending',
    result_source: undefined,
    final_score: null,
    added_at: new Date().toISOString(),
  };
}

function collectAuditedRows(
  clvData: ClvValidationResponse | null,
  clv1hData: ClvValidationResponse | null
): AuditedSignalRow[] {
  const rows: AuditedSignalRow[] = [];
  const pushFrom = (resp: ClvValidationResponse | null) => {
    if (!resp) return;
    if (Array.isArray(resp.recent_signals)) rows.push(...resp.recent_signals);
    if (resp.by_market) {
      for (const [mktKey, report] of Object.entries(resp.by_market)) {
        if (!report || !Array.isArray(report.recent_signals)) continue;
        for (const r of report.recent_signals) {
          rows.push(r.market ? r : { ...r, market: mktKey as MarketFilter });
        }
      }
    }
  };
  pushFrom(clvData);
  pushFrom(clv1hData);
  return rows;
}

/**
 * Auto-detect finished step outcomes in the active ladder from CLV audit data.
 * Never overrides steps manually graded by the user.
 */
export function reconcileLadderWithAudit(
  state: LadderState,
  clvData: ClvValidationResponse | null,
  clv1hData: ClvValidationResponse | null,
  finishedGames: FinishedGameResult[] = []
): { state: LadderState; changed: boolean } {
  if (
    !state.active ||
    state.active.steps.length === 0 ||
    (!clvData && !clv1hData && finishedGames.length === 0)
  ) {
    return { state, changed: false };
  }
  const audited = collectAuditedRows(clvData, clv1hData).filter(
    (r) => r.outcome === 'win' || r.outcome === 'loss' || r.outcome === 'push'
  );

  let changed = false;
  const nextSteps = state.active.steps.map((step) => {
    if (step.result_source === 'manual' || step.result !== 'pending') return step;

    if (finishedGames.length > 0) {
      const game = finishedGames.find((g) => g.game_id === step.game_id);
      const graded = game ? gradePickAgainstFinalScore(step, game) : null;
      if (graded) {
        changed = true;
        return {
          ...step,
          result: graded.result,
          result_source: 'auto' as const,
          final_score: graded.final_score,
        };
      }
    }

    if (audited.length > 0) {
      const sideNorm = step.recommended_side.trim().toLowerCase();
      const match = audited.find((r) => {
        if (r.game_id !== step.game_id) return false;
        if (r.market && r.market !== step.market) return false;
        return r.recommended_side.trim().toLowerCase() === sideNorm;
      });
      if (match && match.outcome) {
        changed = true;
        return {
          ...step,
          result: match.outcome,
          result_source: 'auto' as const,
          final_score:
            match.away_score != null && match.home_score != null
              ? `${match.away_score}-${match.home_score}`
              : null,
        };
      }
    }

    return step;
  });

  if (!changed) return { state, changed: false };
  return {
    state: {
      ...state,
      active: {
        ...state.active,
        steps: nextSteps,
      },
    },
    changed: true,
  };
}

function normalizeStep(raw: unknown, idx: number): LadderStep | null {
  if (!raw || typeof raw !== 'object') return null;
  const s = raw as Partial<LadderStep>;
  if (typeof s.game_id !== 'string' || typeof s.recommended_side !== 'string') return null;
  const res: LadderStepResult =
    s.result === 'win' || s.result === 'loss' || s.result === 'push' || s.result === 'pending'
      ? s.result
      : 'pending';
  return {
    id: typeof s.id === 'string' ? s.id : `step-${idx + 1}`,
    stepNumber: typeof s.stepNumber === 'number' && s.stepNumber > 0 ? s.stepNumber : idx + 1,
    game_id: s.game_id,
    market: (s.market ?? 'spreads') as MarketFilter,
    sport: (s.sport ?? 'NFL') as Sport,
    matchup: typeof s.matchup === 'string' ? s.matchup : '',
    recommended_side: s.recommended_side,
    recommended_team: typeof s.recommended_team === 'string' ? s.recommended_team : '',
    side_odds:
      typeof s.side_odds === 'number' && Number.isFinite(s.side_odds) && s.side_odds !== 0
        ? s.side_odds
        : -110,
    cover_prob_pct: typeof s.cover_prob_pct === 'number' ? s.cover_prob_pct : 55,
    implied_prob_pct: typeof s.implied_prob_pct === 'number' ? s.implied_prob_pct : 52.4,
    push_prob_pct: typeof s.push_prob_pct === 'number' ? s.push_prob_pct : 0,
    ev_pct: typeof s.ev_pct === 'number' ? s.ev_pct : 0,
    commence_time: typeof s.commence_time === 'string' ? s.commence_time : '',
    stake_mxn:
      typeof s.stake_mxn === 'number' && Number.isFinite(s.stake_mxn) && s.stake_mxn >= 0
        ? roundMoney(s.stake_mxn)
        : 0,
    is_final_step_capped: Boolean(s.is_final_step_capped),
    surplus_protected_mxn:
      typeof s.surplus_protected_mxn === 'number' && Number.isFinite(s.surplus_protected_mxn)
        ? roundMoney(s.surplus_protected_mxn)
        : 0,
    result: res,
    result_source: s.result_source === 'manual' || s.result_source === 'auto' ? s.result_source : undefined,
    final_score: typeof s.final_score === 'string' ? s.final_score : null,
    added_at: typeof s.added_at === 'string' ? s.added_at : new Date().toISOString(),
  };
}

function normalizeChallenge(raw: unknown): LadderChallenge | null {
  if (!raw || typeof raw !== 'object') return null;
  const c = raw as Partial<LadderChallenge>;
  if (typeof c.initial_mxn !== 'number' || typeof c.target_mxn !== 'number') return null;
  const mode: LadderMode = c.mode === 'vault' ? 'vault' : 'classic';
  const status: LadderStatus =
    c.status === 'completed' || c.status === 'cashed_out' || c.status === 'busted'
      ? c.status
      : 'active';
  const steps = Array.isArray(c.steps)
    ? c.steps.map(normalizeStep).filter((x): x is LadderStep => x !== null)
    : [];
  return {
    id: typeof c.id === 'string' ? c.id : `ladder-${Date.now()}`,
    created_at: typeof c.created_at === 'string' ? c.created_at : new Date().toISOString(),
    finished_at: typeof c.finished_at === 'string' ? c.finished_at : null,
    initial_mxn: Math.max(1, roundMoney(c.initial_mxn)),
    target_mxn: Math.max(1, roundMoney(c.target_mxn)),
    mode,
    vault_pct:
      mode === 'vault' && typeof c.vault_pct === 'number' && Number.isFinite(c.vault_pct)
        ? Math.min(50, Math.max(0, c.vault_pct))
        : 0,
    status,
    steps,
  };
}

export function normalizeLadderState(raw: unknown): LadderState {
  if (!raw || typeof raw !== 'object') return { active: null, history: [] };
  const s = raw as Partial<LadderState>;
  const active = s.active ? normalizeChallenge(s.active) : null;
  const history = Array.isArray(s.history)
    ? s.history.map(normalizeChallenge).filter((x): x is LadderChallenge => x !== null)
    : [];
  return { active, history };
}

export function loadLadderState(): LadderState {
  if (typeof window === 'undefined') return { active: null, history: [] };
  try {
    const raw = window.localStorage.getItem(LADDER_STORAGE_KEY);
    if (!raw) return { active: null, history: [] };
    return normalizeLadderState(JSON.parse(raw));
  } catch {
    return { active: null, history: [] };
  }
}

export function saveLadderState(state: LadderState): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(LADDER_STORAGE_KEY, JSON.stringify(state));
  } catch {
    // Ignore storage quota errors
  }
}
