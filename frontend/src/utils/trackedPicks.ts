import type { ActiveSignal, MarketFilter } from '../types';

export interface TrackedPick {
  id: string; // `${market}:${game_id}`
  game_id: string;
  market: MarketFilter;
  sport: 'NFL' | 'NBA';
  matchup: string;
  recommended_side: string;
  recommended_team: string;
  stake_units: number;
  side_odds: number;
  stat_edge: number;
  commence_time: string;
  verdict: 'PICK' | 'MAYBE' | 'SKIP';
  added_at: string;
}

export interface BankrollConfig {
  bankrollMxn: number;
  unitPct: number; // e.g., 1 => 1u = 1% of bankroll
}

const PICKS_KEY = 'edge_quant_tracked_picks_v2';
const BANKROLL_KEY = 'edge_quant_bankroll_v2';

export function pickStorageId(signal: Pick<ActiveSignal, 'market' | 'game_id'>): string {
  return `${signal.market}:${signal.game_id}`;
}

export function signalToTrackedPick(signal: ActiveSignal): TrackedPick {
  return {
    id: pickStorageId(signal),
    game_id: signal.game_id,
    market: signal.market,
    sport: signal.sport,
    matchup: `${signal.away_team} @ ${signal.home_team}`,
    recommended_side: signal.recommended_side,
    recommended_team: signal.recommended_team,
    stake_units: signal.stake_units > 0 ? signal.stake_units : 0.5,
    side_odds: signal.side_odds || -110,
    stat_edge: signal.stat_edge,
    commence_time: signal.commence_time,
    verdict: signal.verdict,
    added_at: new Date().toISOString(),
  };
}

export function loadTrackedPicks(): TrackedPick[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(PICKS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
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
    return { bankrollMxn: 10000, unitPct: 1 };
  }
  try {
    const raw = window.localStorage.getItem(BANKROLL_KEY);
    if (!raw) return { bankrollMxn: 10000, unitPct: 1 };
    const parsed = JSON.parse(raw) as Partial<BankrollConfig>;
    const bankrollMxn =
      typeof parsed.bankrollMxn === 'number' && Number.isFinite(parsed.bankrollMxn) && parsed.bankrollMxn >= 0
        ? parsed.bankrollMxn
        : 10000;
    const unitPct =
      typeof parsed.unitPct === 'number' && Number.isFinite(parsed.unitPct) && parsed.unitPct > 0
        ? parsed.unitPct
        : 1;
    return { bankrollMxn, unitPct };
  } catch {
    return { bankrollMxn: 10000, unitPct: 1 };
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

/**
 * Compute MXN risk amount and net potential profit from bankroll, unit %, stake units, and American odds.
 */
export function calculatePickMxn(
  pick: Pick<TrackedPick, 'stake_units' | 'side_odds'>,
  cfg: BankrollConfig
): { riskMxn: number; profitMxn: number } {
  const oneUnitMxn = cfg.bankrollMxn * (cfg.unitPct / 100);
  const riskMxn = Math.max(0, oneUnitMxn * pick.stake_units);
  const odds = pick.side_odds || -110;
  const multiplier = odds > 0 ? odds / 100 : 100 / Math.abs(odds);
  const profitMxn = Math.max(0, riskMxn * multiplier);
  return { riskMxn, profitMxn };
}

export function formatMxn(amount: number): string {
  return new Intl.NumberFormat('es-MX', {
    style: 'currency',
    currency: 'MXN',
    maximumFractionDigits: 0,
  }).format(amount);
}
