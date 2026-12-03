import type {
  ActiveSignal,
  AuditedSignalRow,
  ClvValidationResponse,
  MarketFilter,
  Sport,
} from '../types';

export type PickResult = 'pending' | 'win' | 'loss' | 'push';

export interface TrackedPick {
  id: string; // `${market}:${game_id}`
  game_id: string;
  market: MarketFilter;
  sport: Sport;
  matchup: string;
  recommended_side: string;
  recommended_team: string;
  stake_units: number;
  side_odds: number;
  stat_edge: number;
  commence_time: string;
  verdict: 'PICK' | 'MAYBE' | 'SKIP';
  added_at: string;
  /** Frozen MXN stake at the time the pick was followed (or edited manually). */
  risk_mxn?: number;
  /** Model cover/win probability (%) for ¼ Kelly sizing. */
  cover_prob_pct?: number;
  /** Model push probability (%) for push-adjusted Kelly sizing. */
  push_prob_pct?: number;
  /** Model expected value (%) at signal time. */
  ev_pct?: number;
  /** Bet outcome status used to update bankroll and ROI. */
  result?: PickResult;
  /** Whether the current result came from user click or CLV audit auto-detection. */
  result_source?: 'manual' | 'auto';
  /** Optional final score tag (e.g. "24-17") attached by auto-detection. */
  final_score?: string | null;
}

export interface BankrollConfig {
  /** Initial bankroll (MXN); current bankroll = bankrollMxn + settled P&L. */
  bankrollMxn: number;
  /** Value of 1u as % of current bankroll (used when unitMode === 'pct'). */
  unitPct: number;
  /** Whether 1u scales as % of current bankroll or stays a fixed MXN amount. */
  unitMode?: 'pct' | 'mxn';
  /** Fixed MXN value for 1u (used when unitMode === 'mxn'). */
  fixedUnitMxn?: number;
}

export interface BankrollSummary {
  initialBankrollMxn: number;
  currentBankrollMxn: number;
  availableBankrollMxn: number;
  oneUnitMxn: number;
  effectiveUnitPct: number;
  totalCount: number;
  pendingCount: number;
  settledCount: number;
  wins: number;
  losses: number;
  pushes: number;
  pendingUnits: number;
  pendingRiskMxn: number;
  pendingPotentialProfitMxn: number;
  settledRiskMxn: number;
  settledProfitMxn: number;
  settledUnitsNet: number;
  roiPct: number | null;
  winRatePct: number | null;
}

export interface KellySuggestion {
  fullKellyPct: number;
  appliedPct: number;
  capPct: number;
  suggestedMxn: number;
  suggestedUnits: number;
  potentialProfitMxn: number;
  evPct: number;
  impliedProbPct: number;
  isCapped: boolean;
  hasValue: boolean;
}

export interface OddsReferenceRow {
  odds: number;
  oddsLabel: string;
  impliedProbPct: number;
  requiredWinProbPct: number;
  appliedPct: number;
  suggestedMxn: number;
  potentialProfitMxn: number;
  isCapped: boolean;
}

export interface TrackedPicksBackupPayload {
  app: 'ODDSLOCK';
  version: 1;
  exported_at: string;
  bankroll: BankrollConfig;
  picks: TrackedPick[];
  ladder?: unknown;
}

export const QUARTER_KELLY_FACTOR = 0.25;
export const MAX_KELLY_BANKROLL_CAP = 0.025; // 2.5% safety cap per PICK bet
export const MAX_KELLY_MAYBE_CAP = 0.01; // 1.0% safety cap per MAYBE (Valor) bet
export const REFERENCE_AMERICAN_ODDS = [-200, -150, -120, -110, 100, 150, 200, 300] as const;

export type BettingLevel = 'conservative' | 'normal' | 'aggressive';

export interface BettingLevelMeta {
  id: BettingLevel;
  label: string;
  shortDesc: string;
  unitPct: number;
  kellyFactor: number;
}

export const BETTING_LEVELS: readonly BettingLevelMeta[] = [
  {
    id: 'conservative',
    label: 'Conservador',
    shortDesc: 'Apuesta poco, protege tu dinero',
    unitPct: 0.5,
    kellyFactor: 0.125,
  },
  {
    id: 'normal',
    label: 'Normal',
    shortDesc: 'Equilibrio entre ganancia y cuidado',
    unitPct: 1,
    kellyFactor: 0.25,
  },
  {
    id: 'aggressive',
    label: 'Agresiva',
    shortDesc: 'Apuesta más: más ganancia y más riesgo',
    unitPct: 1.5,
    kellyFactor: 0.375,
  },
] as const;

export function getBettingLevel(cfg: Pick<BankrollConfig, 'unitPct'>): BettingLevel {
  const pct = Number.isFinite(cfg.unitPct) ? cfg.unitPct : 1;
  if (pct <= 0.65) return 'conservative';
  if (pct >= 1.35) return 'aggressive';
  return 'normal';
}

export function getBettingLevelMeta(level: BettingLevel): BettingLevelMeta {
  return BETTING_LEVELS.find((l) => l.id === level) ?? BETTING_LEVELS[1];
}

export function applyBettingLevelToConfig(
  cfg: BankrollConfig,
  level: BettingLevel
): BankrollConfig {
  const meta = getBettingLevelMeta(level);
  return {
    bankrollMxn: cfg.bankrollMxn,
    unitPct: meta.unitPct,
    unitMode: 'pct',
  };
}

export function getKellyBankrollCap(verdict?: 'PICK' | 'MAYBE' | 'SKIP'): number {
  return verdict === 'MAYBE' ? MAX_KELLY_MAYBE_CAP : MAX_KELLY_BANKROLL_CAP;
}

const PICKS_KEY = 'edge_quant_tracked_picks_v2';
const BANKROLL_KEY = 'edge_quant_bankroll_v2';

export function roundMoney(amount: number): number {
  if (!Number.isFinite(amount)) return 0;
  return Math.round(amount * 100) / 100;
}

export function roundUnits(units: number): number {
  if (!Number.isFinite(units)) return 0;
  return Math.round(units * 100) / 100;
}

export function americanToDecimalNet(odds: number): number {
  const clean = Number.isFinite(odds) && odds !== 0 ? odds : -110;
  return clean > 0 ? clean / 100 : 100 / Math.abs(clean);
}

export function americanToImpliedProb(odds: number): number {
  const clean = Number.isFinite(odds) && odds !== 0 ? odds : -110;
  return clean > 0 ? 100 / (clean + 100) : Math.abs(clean) / (Math.abs(clean) + 100);
}

export function formatAmericanOdds(odds: number): string {
  const rounded = Math.round(Number.isFinite(odds) && odds !== 0 ? odds : -110);
  return rounded > 0 ? `+${rounded}` : `${rounded}`;
}

export function formatUnitsValue(units: number): string {
  const r = roundUnits(units);
  if (Number.isInteger(r)) return `${r.toFixed(1)}u`;
  return `${r}u`;
}

export function pickStorageId(signal: Pick<ActiveSignal, 'market' | 'game_id'>): string {
  return `${signal.market}:${signal.game_id}`;
}

export function getOneUnitMxn(cfg: BankrollConfig, referenceBankrollMxn: number): number {
  if (
    cfg.unitMode === 'mxn' &&
    typeof cfg.fixedUnitMxn === 'number' &&
    Number.isFinite(cfg.fixedUnitMxn) &&
    cfg.fixedUnitMxn >= 0
  ) {
    return roundMoney(cfg.fixedUnitMxn);
  }
  const safeBank = Math.max(0, Number.isFinite(referenceBankrollMxn) ? referenceBankrollMxn : 0);
  const safePct = Number.isFinite(cfg.unitPct) && cfg.unitPct > 0 ? cfg.unitPct : 1;
  return roundMoney(safeBank * (safePct / 100));
}

export function getPickRiskMxn(
  pick: Pick<TrackedPick, 'risk_mxn' | 'stake_units'>,
  cfg: BankrollConfig,
  referenceBankrollMxn?: number
): number {
  if (typeof pick.risk_mxn === 'number' && Number.isFinite(pick.risk_mxn) && pick.risk_mxn >= 0) {
    return roundMoney(pick.risk_mxn);
  }
  const oneUnit = getOneUnitMxn(cfg, referenceBankrollMxn ?? cfg.bankrollMxn);
  return roundMoney(Math.max(0, oneUnit * Math.max(0, pick.stake_units)));
}

/**
 * Compute MXN risk amount, potential net profit, and realized P&L for a tracked pick.
 */
export function calculatePickMxn(
  pick: Pick<TrackedPick, 'stake_units' | 'side_odds' | 'risk_mxn' | 'result'>,
  cfg: BankrollConfig,
  referenceBankrollMxn?: number
): {
  riskMxn: number;
  profitMxn: number;
  settledProfitMxn: number;
  settledUnits: number;
} {
  const riskMxn = getPickRiskMxn(pick, cfg, referenceBankrollMxn);
  const multiplier = americanToDecimalNet(pick.side_odds);
  const profitMxn = roundMoney(Math.max(0, riskMxn * multiplier));
  const res: PickResult = pick.result ?? 'pending';

  if (res === 'win') {
    return {
      riskMxn,
      profitMxn,
      settledProfitMxn: profitMxn,
      settledUnits: roundUnits(pick.stake_units * multiplier),
    };
  }
  if (res === 'loss') {
    return {
      riskMxn,
      profitMxn,
      settledProfitMxn: roundMoney(-riskMxn),
      settledUnits: roundUnits(-pick.stake_units),
    };
  }
  return {
    riskMxn,
    profitMxn,
    settledProfitMxn: 0,
    settledUnits: 0,
  };
}

/**
 * Compute live compounding bankroll, P&L, ROI, and record across all tracked picks.
 */
export function computeBankrollSummary(
  picks: TrackedPick[],
  cfg: BankrollConfig
): BankrollSummary {
  const initialBankrollMxn = Math.max(0, Number.isFinite(cfg.bankrollMxn) ? cfg.bankrollMxn : 0);

  let pendingCount = 0;
  let settledCount = 0;
  let wins = 0;
  let losses = 0;
  let pushes = 0;
  let pendingUnits = 0;
  let pendingRiskMxn = 0;
  let pendingPotentialProfitMxn = 0;
  let settledRiskMxn = 0;
  let settledProfitMxn = 0;
  let settledUnitsNet = 0;

  for (const pick of picks) {
    const res: PickResult = pick.result ?? 'pending';
    const calc = calculatePickMxn(pick, cfg, initialBankrollMxn);
    if (res === 'pending') {
      pendingCount += 1;
      pendingUnits += pick.stake_units;
      pendingRiskMxn += calc.riskMxn;
      pendingPotentialProfitMxn += calc.profitMxn;
    } else {
      settledCount += 1;
      if (res === 'win') wins += 1;
      else if (res === 'loss') losses += 1;
      else if (res === 'push') pushes += 1;
      settledRiskMxn += calc.riskMxn;
      settledProfitMxn += calc.settledProfitMxn;
      settledUnitsNet += calc.settledUnits;
    }
  }

  settledProfitMxn = roundMoney(settledProfitMxn);
  settledRiskMxn = roundMoney(settledRiskMxn);
  pendingRiskMxn = roundMoney(pendingRiskMxn);
  pendingPotentialProfitMxn = roundMoney(pendingPotentialProfitMxn);

  const currentBankrollMxn = Math.max(0, roundMoney(initialBankrollMxn + settledProfitMxn));
  const availableBankrollMxn = Math.max(0, roundMoney(currentBankrollMxn - pendingRiskMxn));
  const oneUnitMxn = getOneUnitMxn(cfg, currentBankrollMxn);
  const effectiveUnitPct =
    currentBankrollMxn > 0
      ? Math.round((oneUnitMxn / currentBankrollMxn) * 10000) / 100
      : cfg.unitPct;
  const roiPct =
    settledRiskMxn > 0 ? Math.round((settledProfitMxn / settledRiskMxn) * 1000) / 10 : null;
  const decided = wins + losses;
  const winRatePct = decided > 0 ? Math.round((wins / decided) * 1000) / 10 : null;

  return {
    initialBankrollMxn: roundMoney(initialBankrollMxn),
    currentBankrollMxn,
    availableBankrollMxn,
    oneUnitMxn,
    effectiveUnitPct,
    totalCount: picks.length,
    pendingCount,
    settledCount,
    wins,
    losses,
    pushes,
    pendingUnits: roundUnits(pendingUnits),
    pendingRiskMxn,
    pendingPotentialProfitMxn,
    settledRiskMxn,
    settledProfitMxn,
    settledUnitsNet: roundUnits(settledUnitsNet),
    roiPct,
    winRatePct,
  };
}

/**
 * Optimal bet sizing scaled by the user's risk level (push-adjusted, strictly capped at 2.5% PICK / 1.0% MAYBE).
 */
export function calculateQuarterKellySuggestion(
  bankrollMxn: number,
  americanOdds: number,
  winProbPct: number,
  pushProbPct = 0,
  oneUnitMxn = 0,
  maxCapFraction = MAX_KELLY_BANKROLL_CAP,
  kellyFactor = QUARTER_KELLY_FACTOR
): KellySuggestion {
  const safeBank = Math.max(0, Number.isFinite(bankrollMxn) ? bankrollMxn : 0);
  const b = americanToDecimalNet(americanOdds);
  const impliedProbPct = Math.round(americanToImpliedProb(americanOdds) * 1000) / 10;

  const pWin = Math.min(0.99, Math.max(0.01, (Number.isFinite(winProbPct) ? winProbPct : 50) / 100));
  const pPush = Math.min(0.25, Math.max(0, (Number.isFinite(pushProbPct) ? pushProbPct : 0) / 100));
  const pLoss = Math.max(0, 1 - pWin - pPush);

  const ev = pWin * b - pLoss;
  const evPct = Math.round(ev * 1000) / 10;
  const fullKelly = ev > 0 && b > 0 ? ev / b : 0;
  const safeFactor =
    Number.isFinite(kellyFactor) && kellyFactor > 0 ? kellyFactor : QUARTER_KELLY_FACTOR;
  const scaledKelly = fullKelly * safeFactor;
  const effectiveCap =
    Number.isFinite(maxCapFraction) && maxCapFraction > 0
      ? maxCapFraction
      : MAX_KELLY_BANKROLL_CAP;
  const isCapped = scaledKelly > effectiveCap;
  const appliedFrac = Math.min(effectiveCap, Math.max(0, scaledKelly));

  const suggestedMxn = roundMoney(safeBank * appliedFrac);
  const potentialProfitMxn = roundMoney(suggestedMxn * b);
  const suggestedUnits =
    oneUnitMxn > 0 ? roundUnits(suggestedMxn / oneUnitMxn) : 0;

  return {
    fullKellyPct: Math.round(fullKelly * 10000) / 100,
    appliedPct: Math.round(appliedFrac * 10000) / 100,
    capPct: Math.round(effectiveCap * 1000) / 10,
    suggestedMxn,
    suggestedUnits,
    potentialProfitMxn,
    evPct,
    impliedProbPct,
    isCapped,
    hasValue: ev > 0 && fullKelly > 0,
  };
}

/**
 * Reference table across common American odds (-200 to +300) for a given bankroll and target EV%.
 */
export function buildOddsReferenceTable(
  bankrollMxn: number,
  targetEvPct: number,
  kellyFactor = QUARTER_KELLY_FACTOR,
  maxCapFraction = MAX_KELLY_BANKROLL_CAP
): OddsReferenceRow[] {
  const safeBank = Math.max(0, Number.isFinite(bankrollMxn) ? bankrollMxn : 0);
  const targetEv = Math.max(0, (Number.isFinite(targetEvPct) ? targetEvPct : 5) / 100);
  const safeFactor =
    Number.isFinite(kellyFactor) && kellyFactor > 0 ? kellyFactor : QUARTER_KELLY_FACTOR;
  const effectiveCap =
    Number.isFinite(maxCapFraction) && maxCapFraction > 0
      ? maxCapFraction
      : MAX_KELLY_BANKROLL_CAP;

  return REFERENCE_AMERICAN_ODDS.map((odds) => {
    const b = americanToDecimalNet(odds);
    const impliedProbPct = Math.round(americanToImpliedProb(odds) * 1000) / 10;
    const reqProb = Math.min(0.99, (1 + targetEv) / (b + 1));
    const fullKelly = targetEv > 0 && b > 0 ? targetEv / b : 0;
    const rawScaled = fullKelly * safeFactor;
    const isCapped = rawScaled > effectiveCap;
    const appliedFrac = Math.min(effectiveCap, Math.max(0, rawScaled));
    const suggestedMxn = roundMoney(safeBank * appliedFrac);
    const potentialProfitMxn = roundMoney(suggestedMxn * b);

    return {
      odds,
      oddsLabel: formatAmericanOdds(odds),
      impliedProbPct,
      requiredWinProbPct: Math.round(reqProb * 1000) / 10,
      appliedPct: Math.round(appliedFrac * 10000) / 100,
      suggestedMxn,
      potentialProfitMxn,
      isCapped,
    };
  });
}

export function signalToTrackedPick(
  signal: ActiveSignal,
  cfg?: BankrollConfig,
  existingPicks?: TrackedPick[]
): TrackedPick {
  const stakeUnits = signal.stake_units > 0 ? signal.stake_units : 0.5;
  let riskMxn: number | undefined;
  if (cfg) {
    const summary = computeBankrollSummary(existingPicks ?? [], cfg);
    const levelMeta = getBettingLevelMeta(getBettingLevel(cfg));
    if (
      typeof signal.cover_prob_pct === 'number' &&
      Number.isFinite(signal.cover_prob_pct) &&
      signal.cover_prob_pct > 0
    ) {
      const suggestion = calculateQuarterKellySuggestion(
        summary.currentBankrollMxn,
        signal.side_odds || -110,
        signal.cover_prob_pct,
        signal.push_prob_pct ?? 0,
        summary.oneUnitMxn,
        getKellyBankrollCap(signal.verdict),
        levelMeta.kellyFactor
      );
      if (suggestion.hasValue && suggestion.suggestedMxn > 0) {
        riskMxn = suggestion.suggestedMxn;
      }
    }
    if (riskMxn === undefined) {
      riskMxn = roundMoney(Math.max(0, summary.oneUnitMxn * stakeUnits));
    }
  }

  return {
    id: pickStorageId(signal),
    game_id: signal.game_id,
    market: signal.market,
    sport: signal.sport,
    matchup: `${signal.away_team} @ ${signal.home_team}`,
    recommended_side: signal.recommended_side,
    recommended_team: signal.recommended_team,
    stake_units: stakeUnits,
    side_odds: signal.side_odds || -110,
    stat_edge: signal.stat_edge,
    commence_time: signal.commence_time,
    verdict: signal.verdict,
    added_at: new Date().toISOString(),
    risk_mxn: riskMxn,
    cover_prob_pct:
      typeof signal.cover_prob_pct === 'number' && Number.isFinite(signal.cover_prob_pct)
        ? signal.cover_prob_pct
        : undefined,
    push_prob_pct:
      typeof signal.push_prob_pct === 'number' && Number.isFinite(signal.push_prob_pct)
        ? signal.push_prob_pct
        : 0,
    ev_pct:
      typeof signal.ev_pct === 'number' && Number.isFinite(signal.ev_pct)
        ? signal.ev_pct
        : undefined,
    result: 'pending',
    result_source: undefined,
    final_score: null,
  };
}

function collectAuditedRows(
  clvData: ClvValidationResponse | null,
  clv1hData: ClvValidationResponse | null
): AuditedSignalRow[] {
  const rows: AuditedSignalRow[] = [];
  const pushFrom = (resp: ClvValidationResponse | null) => {
    if (!resp) return;
    if (Array.isArray(resp.recent_signals)) {
      rows.push(...resp.recent_signals);
    }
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
 * Auto-detect finished outcomes for pending picks from the model's CLV audit data.
 * Never overrides a pick that the user manually graded.
 */
export function reconcileTrackedPicksWithAudit(
  picks: TrackedPick[],
  clvData: ClvValidationResponse | null,
  clv1hData: ClvValidationResponse | null
): { picks: TrackedPick[]; changed: boolean } {
  if (picks.length === 0 || (!clvData && !clv1hData)) {
    return { picks, changed: false };
  }
  const auditedRows = collectAuditedRows(clvData, clv1hData).filter(
    (r) => r.outcome === 'win' || r.outcome === 'loss' || r.outcome === 'push'
  );
  if (auditedRows.length === 0) {
    return { picks, changed: false };
  }

  let changed = false;
  const next = picks.map((pick) => {
    if (pick.result_source === 'manual') return pick;
    const currentResult: PickResult = pick.result ?? 'pending';
    if (currentResult !== 'pending') return pick;

    const sideNorm = pick.recommended_side.trim().toLowerCase();
    const match = auditedRows.find((r) => {
      if (r.game_id !== pick.game_id) return false;
      if (r.market && r.market !== pick.market) return false;
      return r.recommended_side.trim().toLowerCase() === sideNorm;
    });
    if (!match || !match.outcome) return pick;

    changed = true;
    const scoreStr =
      match.away_score != null && match.home_score != null
        ? `${match.away_score}-${match.home_score}`
        : null;
    return {
      ...pick,
      result: match.outcome,
      result_source: 'auto' as const,
      final_score: scoreStr,
    };
  });

  return { picks: changed ? next : picks, changed };
}

function normalizeLoadedPick(raw: unknown): TrackedPick | null {
  if (!raw || typeof raw !== 'object') return null;
  const p = raw as Partial<TrackedPick>;
  if (
    typeof p.id !== 'string' ||
    typeof p.game_id !== 'string' ||
    typeof p.recommended_side !== 'string' ||
    typeof p.sport !== 'string'
  ) {
    return null;
  }
  const res: PickResult =
    p.result === 'win' || p.result === 'loss' || p.result === 'push' || p.result === 'pending'
      ? p.result
      : 'pending';

  return {
    id: p.id,
    game_id: p.game_id,
    market: (p.market ?? 'spreads') as MarketFilter,
    sport: p.sport as Sport,
    matchup: typeof p.matchup === 'string' ? p.matchup : '',
    recommended_side: p.recommended_side,
    recommended_team: typeof p.recommended_team === 'string' ? p.recommended_team : '',
    stake_units:
      typeof p.stake_units === 'number' && Number.isFinite(p.stake_units) && p.stake_units >= 0
        ? p.stake_units
        : 0.5,
    side_odds:
      typeof p.side_odds === 'number' && Number.isFinite(p.side_odds) && p.side_odds !== 0
        ? p.side_odds
        : -110,
    stat_edge: typeof p.stat_edge === 'number' && Number.isFinite(p.stat_edge) ? p.stat_edge : 0,
    commence_time: typeof p.commence_time === 'string' ? p.commence_time : '',
    verdict: p.verdict === 'PICK' || p.verdict === 'MAYBE' || p.verdict === 'SKIP' ? p.verdict : 'PICK',
    added_at: typeof p.added_at === 'string' ? p.added_at : new Date().toISOString(),
    risk_mxn:
      typeof p.risk_mxn === 'number' && Number.isFinite(p.risk_mxn) && p.risk_mxn >= 0
        ? roundMoney(p.risk_mxn)
        : undefined,
    cover_prob_pct:
      typeof p.cover_prob_pct === 'number' && Number.isFinite(p.cover_prob_pct)
        ? p.cover_prob_pct
        : undefined,
    push_prob_pct:
      typeof p.push_prob_pct === 'number' && Number.isFinite(p.push_prob_pct)
        ? p.push_prob_pct
        : 0,
    ev_pct: typeof p.ev_pct === 'number' && Number.isFinite(p.ev_pct) ? p.ev_pct : undefined,
    result: res,
    result_source: p.result_source === 'manual' || p.result_source === 'auto' ? p.result_source : undefined,
    final_score: typeof p.final_score === 'string' ? p.final_score : null,
  };
}

export function loadTrackedPicks(): TrackedPick[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(PICKS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .map(normalizeLoadedPick)
      .filter((item): item is TrackedPick => item !== null);
  } catch {
    return [];
  }
}

export function saveTrackedPicks(picks: TrackedPick[]): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(PICKS_KEY, JSON.stringify(picks));
  } catch {
    // Ignore restricted storage errors
  }
}

export function loadBankrollConfig(): BankrollConfig {
  if (typeof window === 'undefined') {
    return { bankrollMxn: 10000, unitPct: 1, unitMode: 'pct' };
  }
  try {
    const raw = window.localStorage.getItem(BANKROLL_KEY);
    if (!raw) return { bankrollMxn: 10000, unitPct: 1, unitMode: 'pct' };
    const parsed = JSON.parse(raw) as Partial<BankrollConfig>;
    const bankrollMxn =
      typeof parsed.bankrollMxn === 'number' && Number.isFinite(parsed.bankrollMxn) && parsed.bankrollMxn >= 0
        ? parsed.bankrollMxn
        : 10000;
    const unitPct =
      typeof parsed.unitPct === 'number' && Number.isFinite(parsed.unitPct) && parsed.unitPct > 0
        ? parsed.unitPct
        : 1;
    const unitMode = parsed.unitMode === 'mxn' ? 'mxn' : 'pct';
    const fixedUnitMxn =
      typeof parsed.fixedUnitMxn === 'number' && Number.isFinite(parsed.fixedUnitMxn) && parsed.fixedUnitMxn >= 0
        ? parsed.fixedUnitMxn
        : undefined;
    return { bankrollMxn, unitPct, unitMode, fixedUnitMxn };
  } catch {
    return { bankrollMxn: 10000, unitPct: 1, unitMode: 'pct' };
  }
}

export function saveBankrollConfig(cfg: BankrollConfig): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(BANKROLL_KEY, JSON.stringify(cfg));
  } catch {
    // Ignore restricted storage errors
  }
}

export function buildBackupPayload(
  bankroll: BankrollConfig,
  picks: TrackedPick[],
  ladder?: unknown
): TrackedPicksBackupPayload {
  return {
    app: 'ODDSLOCK',
    version: 1,
    exported_at: new Date().toISOString(),
    bankroll,
    picks,
    ...(ladder ? { ladder } : {}),
  };
}

export function parseBackupPayload(
  rawText: string
): { bankroll: BankrollConfig; picks: TrackedPick[]; ladder?: unknown } | null {
  try {
    const parsed = JSON.parse(rawText) as Partial<TrackedPicksBackupPayload>;
    if (!parsed || typeof parsed !== 'object' || !Array.isArray(parsed.picks)) {
      return null;
    }
    const cleanPicks = parsed.picks
      .map(normalizeLoadedPick)
      .filter((item): item is TrackedPick => item !== null);
    const b = parsed.bankroll as Partial<BankrollConfig> | undefined;
    const bankroll: BankrollConfig = {
      bankrollMxn:
        b && typeof b.bankrollMxn === 'number' && Number.isFinite(b.bankrollMxn) && b.bankrollMxn >= 0
          ? b.bankrollMxn
          : 10000,
      unitPct:
        b && typeof b.unitPct === 'number' && Number.isFinite(b.unitPct) && b.unitPct > 0
          ? b.unitPct
          : 1,
      unitMode: b?.unitMode === 'mxn' ? 'mxn' : 'pct',
      fixedUnitMxn:
        b && typeof b.fixedUnitMxn === 'number' && Number.isFinite(b.fixedUnitMxn) && b.fixedUnitMxn >= 0
          ? b.fixedUnitMxn
          : undefined,
    };
    return {
      bankroll,
      picks: cleanPicks,
      ...(parsed.ladder !== undefined ? { ladder: parsed.ladder } : {}),
    };
  } catch {
    return null;
  }
}

export function formatMxn(amount: number): string {
  const safe = Number.isFinite(amount) ? amount : 0;
  const abs = Math.abs(safe);
  const hasCents = Math.abs(abs - Math.round(abs)) >= 0.005;
  return new Intl.NumberFormat('es-MX', {
    style: 'currency',
    currency: 'MXN',
    minimumFractionDigits: hasCents ? 2 : 0,
    maximumFractionDigits: hasCents ? 2 : 0,
  }).format(safe);
}

export function formatSignedMxn(amount: number): string {
  const safe = Number.isFinite(amount) ? amount : 0;
  if (safe > 0) return `+${formatMxn(safe)}`;
  return formatMxn(safe);
}
