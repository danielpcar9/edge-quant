import type {
  ActiveSignal,
  AuditedSignalRow,
  ClvValidationResponse,
  FinishedGameResult,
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
  /** Alt-line pick saved without a book price: side_odds is a −110 placeholder until the user edits it. */
  odds_estimated?: boolean;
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

export function pickStorageId(
  signal: Pick<ActiveSignal, 'market' | 'game_id'> & { track_id?: string }
): string {
  return signal.track_id ?? `${signal.market}:${signal.game_id}`;
}

/** Mis picks id for an alternate line of one side, e.g. `spreads:123:home:3.5`. */
export function altPickStorageId(
  signal: Pick<ActiveSignal, 'market' | 'game_id'>,
  sideKey: ActiveSignal['side_key'],
  line: number
): string {
  return `${signal.market}:${signal.game_id}:${sideKey}:${Number(line.toFixed(1))}`;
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

export const TOP5_UNIT_PRESETS = [0.25, 0.5, 0.75, 1] as const;
export type Top5UnitPreset = (typeof TOP5_UNIT_PRESETS)[number];

export function snapToTop5UnitPreset(units: number): Top5UnitPreset {
  if (!Number.isFinite(units) || units <= 0) return 0.5;
  let best: Top5UnitPreset = TOP5_UNIT_PRESETS[0];
  let bestDist = Math.abs(units - best);
  for (const preset of TOP5_UNIT_PRESETS) {
    const dist = Math.abs(units - preset);
    if (dist < bestDist) {
      bestDist = dist;
      best = preset;
    }
  }
  return best;
}

/**
 * Compute the default Top 5 unit preset (0.25u | 0.5u | 0.75u | 1u) from the user's live
 * Quarter-Kelly suggestion (scaled by their betting level & bankroll).
 */
export function getDefaultKellyUnitPreset(
  signal: Pick<ActiveSignal, 'side_odds' | 'cover_prob_pct' | 'push_prob_pct' | 'verdict' | 'stake_units'>,
  cfg: BankrollConfig,
  currentBankrollMxn: number,
  oneUnitMxn: number
): {
  defaultUnits: Top5UnitPreset;
  kellyRawUnits: number;
  kellyMxn: number;
  hasValue: boolean;
} {
  const levelMeta = getBettingLevelMeta(getBettingLevel(cfg));
  if (
    currentBankrollMxn > 0 &&
    oneUnitMxn > 0 &&
    typeof signal.cover_prob_pct === 'number' &&
    Number.isFinite(signal.cover_prob_pct) &&
    signal.cover_prob_pct > 0
  ) {
    const suggestion = calculateQuarterKellySuggestion(
      currentBankrollMxn,
      signal.side_odds || -110,
      signal.cover_prob_pct,
      signal.push_prob_pct ?? 0,
      oneUnitMxn,
      getKellyBankrollCap(signal.verdict),
      levelMeta.kellyFactor
    );
    if (suggestion.hasValue && suggestion.suggestedUnits > 0) {
      return {
        defaultUnits: snapToTop5UnitPreset(suggestion.suggestedUnits),
        kellyRawUnits: suggestion.suggestedUnits,
        kellyMxn: suggestion.suggestedMxn,
        hasValue: true,
      };
    }
  }
  const fallbackUnits = signal.stake_units > 0 ? signal.stake_units : 0.5;
  return {
    defaultUnits: snapToTop5UnitPreset(fallbackUnits),
    kellyRawUnits: fallbackUnits,
    kellyMxn: oneUnitMxn > 0 ? roundMoney(oneUnitMxn * fallbackUnits) : 0,
    hasValue: false,
  };
}

export function signalToTrackedPick(
  signal: ActiveSignal,
  cfg?: BankrollConfig,
  existingPicks?: TrackedPick[],
  overrideUnits?: number
): TrackedPick {
  const hasExplicitUnits =
    typeof overrideUnits === 'number' && Number.isFinite(overrideUnits) && overrideUnits > 0;
  const stakeUnits = hasExplicitUnits
    ? roundUnits(overrideUnits)
    : signal.stake_units > 0
      ? signal.stake_units
      : 0.5;
  let riskMxn: number | undefined;
  if (cfg) {
    const summary = computeBankrollSummary(existingPicks ?? [], cfg);
    if (hasExplicitUnits) {
      riskMxn = roundMoney(Math.max(0, summary.oneUnitMxn * stakeUnits));
    } else {
      const levelMeta = getBettingLevelMeta(getBettingLevel(cfg));
      if (
        !signal.odds_estimated &&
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
    ...(signal.odds_estimated ? { odds_estimated: true } : {}),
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

function normalizeTeamToken(name: string): string {
  return name
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9]+/g, ' ')
    .trim();
}

export function teamMatchesLabel(teamName: string, label: string): boolean {
  const t = normalizeTeamToken(teamName);
  const l = normalizeTeamToken(label);
  if (!t || !l) return false;
  if (l.includes(t) || t.includes(l)) return true;
  const parts = t.split(' ');
  const mascot = parts[parts.length - 1];
  return mascot.length >= 3 && l.includes(mascot);
}

function findMatchingFinishedGame(
  pick: Pick<TrackedPick, 'game_id' | 'sport' | 'matchup' | 'commence_time'>,
  finishedGames: FinishedGameResult[]
): FinishedGameResult | null {
  if (finishedGames.length === 0) return null;
  const byId = finishedGames.find((g) => g.game_id === pick.game_id);
  if (byId) return byId;

  // Fallback match by sport + away/home teams + kickoff within 24h
  const [awayPart, homePart] = (pick.matchup || '').split(' @ ');
  if (!awayPart || !homePart) return null;
  const pickMs = Date.parse(pick.commence_time || '');
  return (
    finishedGames.find((g) => {
      if (g.sport !== pick.sport) return false;
      if (!teamMatchesLabel(g.away_team, awayPart) || !teamMatchesLabel(g.home_team, homePart)) {
        return false;
      }
      if (Number.isFinite(pickMs)) {
        const gameMs = Date.parse(g.commence_time);
        if (Number.isFinite(gameMs) && Math.abs(gameMs - pickMs) > 24 * 3600 * 1000) {
          return false;
        }
      }
      return true;
    }) ?? null
  );
}

export interface ScoreSnapshot {
  home_team: string;
  away_team: string;
  home_score: number;
  away_score: number;
}

export type ScoredPickKind = 'total' | 'moneyline' | 'spread';

export interface ScoredPick {
  result: 'win' | 'loss' | 'push';
  /** Signed cushion from the pick's point of view: > 0 = winning, < 0 = losing, 0 = on the line. */
  delta: number;
  kind: ScoredPickKind;
  /** Parsed line (total or handicap); 0 for moneyline. */
  line: number;
  /** Totals only: whether the pick is the OVER. */
  isOver?: boolean;
  /** Totals only: combined score. */
  total?: number;
  /** Side picks only: whether the pick is the home team. */
  isHome?: boolean;
}

/**
 * Pure core shared by final grading and live standing: score a pick's side/line against a
 * (possibly partial) home/away score. Returns null when the side or line cannot be parsed.
 */
export function scorePickAgainst(
  pick: Pick<TrackedPick, 'market' | 'recommended_side' | 'recommended_team'>,
  scores: ScoreSnapshot
): ScoredPick | null {
  const { home_score: homeScore, away_score: awayScore } = scores;
  if (!Number.isFinite(homeScore) || !Number.isFinite(awayScore)) return null;

  // Strip parenthesized tags such as "(1H)", "(-110)", "(+180)" before parsing numeric line
  const cleanedSide = pick.recommended_side.replace(/\([^)]*\)/g, ' ').replace(/\s+/g, ' ').trim();
  const upperSide = cleanedSide.toUpperCase();
  const verdictOf = (delta: number): 'win' | 'loss' | 'push' =>
    Math.abs(delta) < 1e-6 ? 'push' : delta > 0 ? 'win' : 'loss';

  // 1. Totals (OVER / UNDER)
  if (pick.market === 'totals' || pick.market === 'totals_1h') {
    const isOver = upperSide.startsWith('OVER') || upperSide.startsWith('ALTAS');
    const isUnder = upperSide.startsWith('UNDER') || upperSide.startsWith('BAJAS');
    if (!isOver && !isUnder) return null;
    const lineMatch = cleanedSide.match(/(\d+(?:\.\d+)?)/);
    if (!lineMatch) return null;
    const line = Number.parseFloat(lineMatch[1]);
    if (!Number.isFinite(line)) return null;
    const total = awayScore + homeScore;
    const delta = isOver ? total - line : line - total;
    return { result: verdictOf(delta), delta, kind: 'total', line, isOver, total };
  }

  // Determine picked team side (home vs away)
  const homeMatch =
    (pick.recommended_team && teamMatchesLabel(scores.home_team, pick.recommended_team)) ||
    teamMatchesLabel(scores.home_team, cleanedSide);
  const awayMatch =
    (pick.recommended_team && teamMatchesLabel(scores.away_team, pick.recommended_team)) ||
    teamMatchesLabel(scores.away_team, cleanedSide);
  if (homeMatch === awayMatch) return null;
  const isHome = Boolean(homeMatch);

  const teamScore = isHome ? homeScore : awayScore;
  const oppScore = isHome ? awayScore : homeScore;

  // 2. Moneyline
  if (pick.market === 'moneyline') {
    const delta = teamScore - oppScore;
    return { result: verdictOf(delta), delta, kind: 'moneyline', line: 0, isHome };
  }

  // 3. Spreads / Puck Line / 1H Spreads
  let spreadLine: number | null = null;
  if (/\b(PK|PICK|EVEN)\b/i.test(cleanedSide)) {
    spreadLine = 0;
  } else {
    // Match signed handicap at the end or after team name (e.g. "-3.5", "+6.5", "0")
    const spreadMatch = cleanedSide.match(/([+-]\s*\d+(?:\.\d+)?|\b0(?:\.0)?)\s*$/);
    if (spreadMatch) {
      spreadLine = Number.parseFloat(spreadMatch[1].replace(/\s+/g, ''));
    }
  }
  if (spreadLine === null || !Number.isFinite(spreadLine)) return null;

  const delta = teamScore - oppScore + spreadLine;
  return { result: verdictOf(delta), delta, kind: 'spread', line: spreadLine, isHome };
}

/**
 * Deterministically grade a pick (spreads, totals, moneyline, spreads_1h, totals_1h)
 * against a finished game's final (or 1H) score.
 */
export function gradePickAgainstFinalScore(
  pick: Pick<TrackedPick, 'market' | 'recommended_side' | 'recommended_team'>,
  game: FinishedGameResult
): { result: 'win' | 'loss' | 'push'; final_score: string } | null {
  if (game.status !== 'final') return null;

  const isFirstHalf = pick.market === 'spreads_1h' || pick.market === 'totals_1h';
  const awayScore = isFirstHalf ? game.away_score_1h : game.away_score;
  const homeScore = isFirstHalf ? game.home_score_1h : game.home_score;
  if (
    typeof awayScore !== 'number' ||
    typeof homeScore !== 'number' ||
    !Number.isFinite(awayScore) ||
    !Number.isFinite(homeScore)
  ) {
    return null;
  }

  const scored = scorePickAgainst(pick, {
    home_team: game.home_team,
    away_team: game.away_team,
    home_score: homeScore,
    away_score: awayScore,
  });
  if (!scored) return null;
  const finalScore = isFirstHalf
    ? `1H ${awayScore}-${homeScore}`
    : `${awayScore}-${homeScore}`;
  return { result: scored.result, final_score: finalScore };
}

/**
 * Auto-detect finished outcomes for pending picks from finished game scores (all markets)
 * with fallback to CLV audit rows. Never overrides a pick manually graded by the user.
 */
export function reconcileTrackedPicksWithAudit(
  picks: TrackedPick[],
  clvData: ClvValidationResponse | null,
  clv1hData: ClvValidationResponse | null,
  finishedGames: FinishedGameResult[] = []
): { picks: TrackedPick[]; changed: boolean; newlySettledCount: number } {
  if (picks.length === 0 || (!clvData && !clv1hData && finishedGames.length === 0)) {
    return { picks, changed: false, newlySettledCount: 0 };
  }
  const auditedRows = collectAuditedRows(clvData, clv1hData).filter(
    (r) => r.outcome === 'win' || r.outcome === 'loss' || r.outcome === 'push'
  );

  let changed = false;
  let newlySettledCount = 0;
  const next = picks.map((pick) => {
    if (pick.result_source === 'manual') return pick;
    const currentResult: PickResult = pick.result ?? 'pending';
    if (currentResult !== 'pending') {
      // Backfill final score on previously auto-settled picks if missing
      if (pick.result_source === 'auto' && !pick.final_score && finishedGames.length > 0) {
        const game = findMatchingFinishedGame(pick, finishedGames);
        const graded = game ? gradePickAgainstFinalScore(pick, game) : null;
        if (graded) {
          changed = true;
          return { ...pick, final_score: graded.final_score };
        }
      }
      return pick;
    }

    // Priority 1: Direct final score from games table (covers every game & market)
    if (finishedGames.length > 0) {
      const game = findMatchingFinishedGame(pick, finishedGames);
      const graded = game ? gradePickAgainstFinalScore(pick, game) : null;
      if (graded) {
        changed = true;
        newlySettledCount += 1;
        return {
          ...pick,
          result: graded.result,
          result_source: 'auto' as const,
          final_score: graded.final_score,
        };
      }
    }

    // Priority 2: Fallback to CLV audit rows
    if (auditedRows.length > 0) {
      const sideNorm = pick.recommended_side.trim().toLowerCase();
      const match = auditedRows.find((r) => {
        if (r.game_id !== pick.game_id) return false;
        if (r.market && r.market !== pick.market) return false;
        return r.recommended_side.trim().toLowerCase() === sideNorm;
      });
      if (match && match.outcome) {
        changed = true;
        newlySettledCount += 1;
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
      }
    }

    return pick;
  });

  return { picks: changed ? next : picks, changed, newlySettledCount };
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
    ...(p.odds_estimated === true ? { odds_estimated: true } : {}),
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
