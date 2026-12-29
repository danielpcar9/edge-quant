import type { Sport } from '../types';

/**
 * Calc. MX custom-price verdict, kept 1:1 with the API rules (api/server.py `/api/signals/active`,
 * engine/evaluator.py):
 * - fair-only 1/3 sides are SKIP for NFL/NHL spreads, 1H spreads, puck lines and Moneyline
 *   (`side_markets_allow_tier2_fair_only`) and for NBA totals, full and 1H (`totals_allow_tier2_fair_only`);
 * - full-game NFL/NBA spreads the market moved ≥ 1.5 pts against without RLM need 3/3 (`sp_adverse_crash`);
 * - Moneyline is SKIP whenever the API's cross-market `market_against` holds without RLM (any score).
 */
export const FAIR_ONLY_BLOCKED_SPORTS: readonly Sport[] = ['NFL', 'NHL'];

export function sideMarketsAllowTier2FairOnly(sport: Sport): boolean {
  return !FAIR_ONLY_BLOCKED_SPORTS.includes(sport);
}

export function totalsAllowTier2FairOnly(sport: Sport): boolean {
  return sport !== 'NBA';
}

/**
 * Custom price → no-vig implied probability (pp), removing the live market's hold proportionally, as the
 * API de-vigs the market price (`no_vig_implied_probs`). At the market's own price it equals `market_prob`.
 */
export function noVigImpliedPct(
  customImpliedPct: number,
  marketSideOdds: number | null | undefined,
  marketOppOdds: number | null | undefined
): number {
  const impl = (o: number | null | undefined): number | null => {
    if (o === null || o === undefined || !Number.isFinite(o) || o === 0) return null;
    return o < 0 ? (-o / (-o + 100)) * 100 : (100 / (o + 100)) * 100;
  };
  const a = impl(marketSideOdds);
  const b = impl(marketOppOdds);
  if (a === null || b === null || a + b <= 0) return customImpliedPct;
  return (customImpliedPct * 100) / (a + b);
}

export type CalcVerdict = 'Pick' | 'Solo mercado' | 'Solo modelo' | 'Skip';

export interface CalcVerdictInput {
  sport: Sport;
  isTotals: boolean;
  isFirstHalf: boolean;
  isMoneyline: boolean;
  isNhlPuckLine: boolean;
  calcKey: string;
  /** Rounded custom edge (pts / goals / pp) in the same unit as edgeMin. */
  edge: number;
  edgeMin: number;
  tier2EdgeMin: number;
  sharp: boolean;
  rlm: boolean;
  evPct: number;
  rawQuarterKelly: number;
  injuryShock: boolean;
  /** The API replaced a lagging consensus line with a live book quote: no bet until it catches up. */
  staleConsensus?: boolean;
  oppHasMarketSignal: boolean;
  /** Signal's home line move (spreads / totals, pts or goals). */
  lineMove: number;
  /** Tier 2 adverse-move check already computed by the panel (unchanged rule). */
  marketAgainst: boolean;
  /** API cross-market Moneyline guard for this side (sides[].market_against); null when not exported. */
  mlMarketAgainst?: boolean | null;
}

export interface CalcVerdictResult {
  verdict: CalcVerdict;
  stake: number;
  score: number;
  fairOk: boolean;
  /** Why the verdict is a forced SKIP even though the custom price has EV+ (null otherwise). */
  skipReason: string | null;
}

export function calcMxVerdict(p: CalcVerdictInput): CalcVerdictResult {
  const fairOk = p.edge >= p.edgeMin;
  const score = (fairOk ? 1 : 0) + (p.sharp ? 1 : 0) + (p.rlm ? 1 : 0);
  const isSpreadSide = !p.isTotals && !p.isMoneyline;
  const fairOnlyAllowed = p.isTotals ? totalsAllowTier2FairOnly(p.sport) : sideMarketsAllowTier2FairOnly(p.sport);
  const spAdverseCrash =
    isSpreadSide &&
    !p.isNhlPuckLine &&
    !p.isFirstHalf &&
    !p.rlm &&
    ((p.calcKey === 'home' && p.lineMove >= 1.5) || (p.calcKey === 'away' && p.lineMove <= -1.5));
  const mlBlocked = p.isMoneyline && Boolean(p.mlMarketAgainst) && !p.rlm;
  const tier2MarketAgainst = p.isMoneyline && p.mlMarketAgainst != null ? p.mlMarketAgainst : p.marketAgainst;

  let verdict: CalcVerdict;
  let stake: number;
  let blockReason: string | null = null;
  if (p.staleConsensus) {
    verdict = 'Skip';
    stake = 0;
    blockReason = 'Sin apuesta: línea en movimiento.';
  } else if (p.injuryShock) {
    verdict = 'Skip';
    stake = 0;
    blockReason = 'Sin apuesta: bloqueado por una noticia de lesión de último minuto (la línea se movió brusco en <15 min).';
  } else if (p.oppHasMarketSignal) {
    verdict = 'Skip';
    stake = 0;
    blockReason = 'Sin apuesta: el dinero profesional o la línea van en contra de este lado.';
  } else if (mlBlocked || (spAdverseCrash && score < 3)) {
    verdict = 'Skip';
    stake = 0;
    blockReason = 'Sin apuesta: la línea se mueve en contra sin apoyo de dinero profesional.';
  } else if (score === 3) {
    verdict = p.evPct > 0 ? 'Pick' : 'Solo modelo';
    stake = p.evPct > 0 ? Math.min(1.0, p.rawQuarterKelly) : 0;
  } else if (score === 2) {
    if (!fairOk) {
      verdict = 'Solo mercado';
      stake = 0.5;
    } else if (p.evPct > 0) {
      verdict = 'Pick';
      stake = Math.min(0.75, p.rawQuarterKelly);
    } else {
      verdict = 'Solo modelo';
      stake = 0;
    }
  } else if (fairOnlyAllowed && fairOk && p.edge >= p.tier2EdgeMin && !tier2MarketAgainst && p.evPct > 0) {
    verdict = 'Solo modelo';
    stake = Math.min(0.5, p.rawQuarterKelly);
  } else {
    verdict = 'Skip';
    stake = 0;
    if (score === 1 && fairOk && !fairOnlyAllowed) {
      blockReason = p.isTotals
        ? 'Sin apuesta: los totales NBA requieren confirmación de mercado (RLM o Sharp Money).'
        : `Sin apuesta: ${p.sport} requiere confirmación de mercado (RLM o Sharp Money); una señal solo del modelo no basta.`;
    } else if (fairOk && tier2MarketAgainst && score < 2) {
      blockReason = 'Sin apuesta: la línea se mueve en contra sin apoyo de dinero profesional.';
    }
  }

  let skipReason: string | null = null;
  if (verdict === 'Skip' && p.evPct > 0) {
    skipReason = blockReason;
  }
  return { verdict, stake, score, fairOk, skipReason };
}
