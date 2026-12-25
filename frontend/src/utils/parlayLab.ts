import type { ActiveSignal, SideComparison } from '../types';
import {
  evaluateLineOdds,
  invertNhlRegSumForTotal,
  isFirstHalfMarket,
  isTotalsMarket,
  noVigFirstProbPct,
  resolveNhlLambdas,
  sideProbAtLine,
  type LineProb,
} from './lineModel';

/**
 * Parlay Lab: prices a parlay ticket with two independent probabilities per leg.
 * - `model`: the app's validated blend (sideProbAtLine, same math as Calc. MX).
 * - `market`: only the live book price without vig, extended to alternate lines with the same σ.
 * A ticket is EV+ only when both agree. Read-only: nothing here feeds signals, thresholds or the DB.
 */

export const PARLAY_MIN_LEGS = 2;
export const PARLAY_MAX_LEGS = 12;
/** Same cap as a «Valor» pick (MAX_KELLY_MAYBE_CAP): a parlay never sizes like a straight PICK. */
export const PARLAY_KELLY_CAP = 0.01;

export type SideKey = SideComparison['key'];

export interface ModelLegDraft {
  kind: 'model';
  id: string;
  gameId: string;
  market: ActiveSignal['market'];
  sideKey: SideKey;
  line: number;
  /** Optional price of this leg alone in the user's book. */
  oddsRaw: string;
}

export interface PromoLegDraft {
  kind: 'promo';
  id: string;
  label: string;
  oddsRaw: string;
  /** User's own estimate (%). There is no model behind it. */
  probRaw: string;
}

export type ParlayLegDraft = ModelLegDraft | PromoLegDraft;

export interface PricedLeg {
  id: string;
  promo: boolean;
  model: LineProb;
  market: LineProb;
  /** Decimal price of this leg alone, when known. */
  dec: number | null;
}

/** "+348", "348", "-333" or decimal "4.48" → decimal price. */
export function parseDecimalOdds(raw: string): number | null {
  const s = raw.trim().replace('−', '-').replace(',', '.');
  if (!/^[+-]?\d+(\.\d+)?$/.test(s)) return null;
  const v = Number(s);
  if (/^[+-]/.test(s) || v >= 100) {
    if (Math.abs(v) < 100 || Math.abs(v) > 1_000_000) return null;
    return v > 0 ? 1 + v / 100 : 1 + 100 / -v;
  }
  return v > 1 ? v : null;
}

export function parseProbPct(raw: string): number | null {
  const s = raw.trim().replace('%', '').replace(',', '.');
  if (!/^\d+(\.\d+)?$/.test(s)) return null;
  const v = Number(s);
  return v > 0 && v < 100 ? v : null;
}

/** Lowest American price that still pays at least `dec` (rounds in the bettor's favour). */
export function decimalToAmericanMin(dec: number): number {
  const b = dec - 1;
  if (!(b > 0)) return Number.NaN;
  const am = b >= 1 ? Math.ceil(b * 100 - 1e-6) : -Math.floor(100 / b + 1e-6);
  return am === -100 ? 100 : am;
}

/** Moneyline has no line; NHL puck lines stay at the market ±1.5 (no market price for other lines). */
export function isLineLocked(signal: Pick<ActiveSignal, 'sport' | 'market'>): boolean {
  return signal.market === 'moneyline' || (signal.sport === 'NHL' && signal.market === 'spreads');
}

export function lineRange(signal: Pick<ActiveSignal, 'sport' | 'market'>): number {
  if (isLineLocked(signal)) return 0;
  if (signal.sport === 'NHL') return 2;
  const half = isFirstHalfMarket(signal.market);
  if (isTotalsMarket(signal.market)) return signal.sport === 'NBA' ? (half ? 12 : 24) : half ? 9 : 18;
  return half ? 8 : 14;
}

const oppositeSide = (signal: ActiveSignal, side: SideComparison) => signal.sides.find((s) => s.key !== side.key);

const atMarketLine = (side: SideComparison, line: number) => Math.abs(line - side.market_line) < 1e-6;

export function modelLegProb(signal: ActiveSignal, side: SideComparison, line: number): LineProb {
  if (signal.market === 'moneyline' || atMarketLine(side, line)) {
    const win = side.cover_prob_pct / 100;
    const loss = signal.market === 'moneyline' ? 1 - win : (oppositeSide(signal, side)?.cover_prob_pct ?? 0) / 100;
    return { win, loss, push: Math.max(0, 1 - win - loss) };
  }
  return sideProbAtLine(signal, side, line);
}

/** Market-only probability: null when the book price of either side is missing. */
export function marketLegProb(signal: ActiveSignal, side: SideComparison, line: number): LineProb | null {
  const other = oppositeSide(signal, side);
  if (!other || side.odds_missing || other.odds_missing) return null;
  const novig = noVigFirstProbPct(side.odds, other.odds);
  if (novig === null) return null;
  const target = novig / 100;
  if (isLineLocked(signal)) return { win: target, loss: 1 - target, push: 0 };

  const isTotals = isTotalsMarket(signal.market);
  const probAt = (fair: number, l: number, lambdas?: { h: number; a: number }): LineProb => {
    const r = evaluateLineOdds({
      line: l,
      oddsMultiplier: { b: 1, impliedPct: 50 },
      calcKey: side.key,
      calcFair: fair,
      openingLine: null,
      sport: signal.sport,
      isTotals,
      isFirstHalf: isFirstHalfMarket(signal.market),
      nhlLambdaHome: lambdas?.h ?? null,
      nhlLambdaAway: lambdas?.a ?? null,
    });
    return { win: r.pWin, loss: r.pLoss, push: Math.max(0, 1 - r.pWin - r.pLoss) };
  };

  if (signal.sport === 'NHL') {
    const lam = resolveNhlLambdas(signal, side.fair_line);
    const share = lam ? lam.lambdaHome / (lam.lambdaHome + lam.lambdaAway) : 0.5;
    const sum = invertNhlRegSumForTotal(side.market_line, side.key === 'over' ? novig : 100 - novig, share);
    return probAt(side.fair_line, line, { h: sum * share, a: sum * (1 - share) });
  }

  // Centre of the market's own distribution: at the live line it must reproduce the no-vig price.
  const winGrows = side.key === 'over';
  let lo = side.market_line - 15;
  let hi = side.market_line + 15;
  for (let i = 0; i < 40; i += 1) {
    const mid = (lo + hi) / 2;
    const p = probAt(mid, side.market_line);
    const cond = p.win / (p.win + p.loss);
    if (cond < target === winGrows) lo = mid;
    else hi = mid;
  }
  return probAt((lo + hi) / 2, line);
}

/**
 * Same-game legs multiply as independent only where it was measured: one full-game NFL spread + one
 * full-game NFL total. Anything else from the same game is blocked.
 */
export function legConflict(
  legs: readonly ParlayLegDraft[],
  candidate: Pick<ActiveSignal, 'game_id' | 'market' | 'sport'>
): string | null {
  if (legs.length >= PARLAY_MAX_LEGS) return `Máximo ${PARLAY_MAX_LEGS} patas.`;
  const same = legs.filter((l): l is ModelLegDraft => l.kind === 'model' && l.gameId === candidate.game_id);
  if (same.length === 0) return null;
  if (same.some((l) => l.market === candidate.market)) return 'Ya tienes una pata de este mercado en ese partido.';
  const measured = (m: string) => m === 'spreads' || m === 'totals';
  if (candidate.sport === 'NFL' && measured(candidate.market) && same.every((l) => measured(l.market))) return null;
  return candidate.sport === 'NFL'
    ? 'Del mismo partido solo se puede combinar hándicap + total de juego completo: es lo único que medimos.'
    : `Del mismo partido de ${candidate.sport} no se combinan patas: no hemos medido cuánto dependen entre sí.`;
}

export interface TicketSide {
  /** Every leg wins (no pushes). */
  win: number;
  /** Decimal price that makes EV = 0. */
  fairDec: number;
  /** EV per 1 staked at the ticket price; null without a ticket price. */
  ev: number | null;
}

/**
 * A pushed leg drops out of the ticket (factor 1), so EV = Π(win·dᵢ + push) − 1. Legs without their own
 * price share the rest of the ticket price in proportion to log(1/p): only used when a leg can push.
 */
function priceTicket(probs: readonly LineProb[], decs: readonly (number | null)[], ticketDec: number | null): TicketSide {
  const win = probs.reduce((acc, p) => acc * p.win, 1);
  const evAt = (total: number): number => {
    const known = decs.reduce<number>((acc, d) => acc * (d ?? 1), 1);
    const rest = Math.max(0, Math.log(total / known));
    const usable = total > known && decs.some((d) => d === null);
    const decided = probs.map((p) => p.win / Math.max(1e-9, p.win + p.loss));
    const weight = decided.reduce((acc, p, i) => acc + (usable && decs[i] !== null ? 0 : -Math.log(p)), 0);
    const pool = usable ? rest : Math.log(total);
    return (
      probs.reduce((acc, p, i) => {
        const own = usable ? decs[i] : null;
        const d = own ?? Math.exp((pool * -Math.log(decided[i])) / Math.max(1e-9, weight));
        return acc * (p.win * d + p.push);
      }, 1) - 1
    );
  };
  let lo = 1;
  let hi = 2;
  while (evAt(hi) < 0 && hi < 1e9) hi *= 2;
  for (let i = 0; i < 60; i += 1) {
    const mid = (lo + hi) / 2;
    if (evAt(mid) < 0) lo = mid;
    else hi = mid;
  }
  return { win, fairDec: hi, ev: ticketDec === null ? null : evAt(ticketDec) };
}

/** A book's odds boost: the profit part of the ticket price grows by `pct` when its rules are met. */
export interface BoosterRule {
  pct: number;
  minLegs: number;
  /** Lowest decimal price each leg may have. */
  minDec: number;
  maxStake: number | null;
  sports: readonly ActiveSignal['sport'][];
}

export const boostDec = (dec: number, pct: number): number => 1 + (dec - 1) * (1 + pct / 100);
export const unboostDec = (dec: number, pct: number): number => 1 + (dec - 1) / (1 + pct / 100);

/** Why the ticket does not earn the boost yet; null when every checkable rule is met. */
export function boosterIssue(
  legs: readonly { sport: ActiveSignal['sport'] | null; dec: number | null }[],
  rule: BoosterRule
): string | null {
  if (legs.length < rule.minLegs) {
    const n = rule.minLegs - legs.length;
    return `${n === 1 ? 'Falta 1 pata' : `Faltan ${n} patas`} para el booster.`;
  }
  const low = legs.filter((l) => l.dec !== null && l.dec < rule.minDec - 1e-9).length;
  if (low > 0) return `${low === 1 ? '1 pata paga' : `${low} patas pagan`} menos del momio mínimo del booster.`;
  if (legs.some((l) => l.sport !== null && !rule.sports.includes(l.sport))) {
    return `Hay patas que no son de ${rule.sports.join(' o ')}.`;
  }
  return null;
}

export type ParlayVerdict = 'ev_plus' | 'model_only' | 'market_only' | 'negative';

export interface ParlayResult {
  model: TicketSide;
  market: TicketSide;
  /** Price that keeps EV ≥ 0 with both probabilities. */
  minDec: number;
  verdict: ParlayVerdict | null;
  /** ¼-Kelly style fraction of the bankroll on the lower EV; 0 unless EV+. */
  stakeFraction: number;
  /** The same ticket if the book voids every promo leg. */
  withoutPromo: { dec: number; modelEv: number; marketEv: number } | null;
}

export function evaluateParlay(
  legs: readonly PricedLeg[],
  rawDec: number | null,
  kellyFactor = 0.25,
  boost: Pick<BoosterRule, 'pct' | 'minLegs'> | null = null
): ParlayResult | null {
  if (legs.length < PARLAY_MIN_LEGS) return null;
  const paid = (dec: number, n: number) => (boost && n >= boost.minLegs ? boostDec(dec, boost.pct) : dec);
  const ticketDec = rawDec === null ? null : paid(rawDec, legs.length);
  const side = (list: readonly PricedLeg[], key: 'model' | 'market', dec: number | null) =>
    priceTicket(list.map((l) => l[key]), list.map((l) => l.dec), dec);
  const model = side(legs, 'model', ticketDec);
  const market = side(legs, 'market', ticketDec);

  let verdict: ParlayVerdict | null = null;
  let stakeFraction = 0;
  let withoutPromo: ParlayResult['withoutPromo'] = null;
  if (rawDec !== null && ticketDec !== null && model.ev !== null && market.ev !== null) {
    verdict =
      model.ev > 0 && market.ev > 0
        ? 'ev_plus'
        : model.ev > 0
          ? 'model_only'
          : market.ev > 0
            ? 'market_only'
            : 'negative';
    if (verdict === 'ev_plus') {
      stakeFraction = Math.min(PARLAY_KELLY_CAP, (Math.min(model.ev, market.ev) / (ticketDec - 1)) * kellyFactor);
    }
    const promos = legs.filter((l) => l.promo);
    const rest = legs.filter((l) => !l.promo);
    const promoDec = promos.reduce((acc, l) => acc * (l.dec ?? 1), 1);
    const dec = paid(rawDec / promoDec, rest.length);
    if (promos.length > 0 && rest.length > 0 && dec > 1) {
      withoutPromo = {
        dec,
        modelEv: side(rest, 'model', dec).ev ?? 0,
        marketEv: side(rest, 'market', dec).ev ?? 0,
      };
    }
  }
  return { model, market, minDec: Math.max(model.fairDec, market.fairDec), verdict, stakeFraction, withoutPromo };
}

/** EV of one leg at its own price, in the same unit as the ticket EV. */
export const legEv = (p: LineProb, dec: number): number => p.win * dec + p.push - 1;

export const isBettable = (s: ActiveSignal, nowMs: number): boolean =>
  s.status === 'scheduled' && Date.parse(s.commence_time) > nowMs;

/** The builder makes doubles to 4-leg parlays from games starting within this window (same as Reto Escalera). */
export const AUTO_SIZES = [2, 3, 4] as const;
export const AUTO_HORIZON_H = 72;

export interface AutoLeg extends PricedLeg {
  signal: ActiveSignal;
  dec: number;
}

/**
 * Plays the app already backs (Pick or Valor) whose model EV is positive at the real live price, one per
 * game, most likely first. The first N are the N-leg parlay with the highest chance of winning, and a
 * product of EV+ legs is always EV+ for the model.
 */
export function rankAutoLegs(signals: readonly ActiveSignal[], nowMs: number): AutoLeg[] {
  const legs: AutoLeg[] = [];
  for (const s of signals) {
    if (!isBettable(s, nowMs) || Date.parse(s.commence_time) > nowMs + AUTO_HORIZON_H * 3_600_000) continue;
    if (s.verdict === 'SKIP' || !(s.stake_units > 0) || s.injury_shock || s.stale_consensus || s.odds_missing) continue;
    const side = s.sides.find((x) => x.key === s.side_key);
    const market = side ? marketLegProb(s, side, side.market_line) : null;
    const dec = side ? parseDecimalOdds(String(side.odds)) : null;
    if (!side || !market || dec === null) continue;
    const model = modelLegProb(s, side, side.market_line);
    if (legEv(model, dec) > 0) legs.push({ id: s.game_id, promo: false, model, market, dec, signal: s });
  }
  legs.sort((a, b) => b.model.win - a.model.win || legEv(b.model, b.dec) - legEv(a.model, a.dec));
  return legs.filter((l, i) => legs.findIndex((x) => x.id === l.id) === i);
}

/** Assumed book margin per leg, used only to choose a line likely to be priced at or above the minimum. */
export const BOOSTER_ASSUMED_MARGIN = 0.04;

export interface BoosterLeg extends PricedLeg {
  signal: ActiveSignal;
  side: SideComparison;
  line: number;
  /** Lowest price to accept for this leg: the rule's minimum or the ticket's break-even share. */
  askDec: number;
}

/**
 * The boost pays for the margin, so the best ticket has the minimum number of legs, each as likely as the
 * minimum price allows. One half-point line per game (no pushes), the side where the model is most above
 * the market first. The value is judged with both probabilities, never with the model alone.
 */
export function buildBoosterLegs(
  signals: readonly ActiveSignal[],
  nowMs: number,
  rule: BoosterRule
): { legs: BoosterLeg[]; games: number; rawMinDec: number; maxMargin: number } {
  const cap = (1 - BOOSTER_ASSUMED_MARGIN) / rule.minDec;
  const pool: BoosterLeg[] = [];
  for (const s of signals) {
    if (!rule.sports.includes(s.sport) || (s.market !== 'spreads' && s.market !== 'totals')) continue;
    if (!isBettable(s, nowMs) || Date.parse(s.commence_time) > nowMs + AUTO_HORIZON_H * 3_600_000) continue;
    if (s.injury_shock || s.stale_consensus || s.odds_missing) continue;
    for (const side of s.sides) {
      const span = lineRange(s);
      let best: { line: number; market: LineProb } | null = null;
      for (let line = Math.floor(side.market_line - span) + 0.5; line <= side.market_line + span; line += 1) {
        if (line < 0 && s.market === 'totals') continue;
        const market = marketLegProb(s, side, line);
        if (market && market.win <= cap && (!best || market.win > best.market.win)) best = { line, market };
      }
      if (!best || best.market.win < cap - 0.06) continue;
      pool.push({
        id: s.game_id,
        promo: false,
        dec: null,
        askDec: rule.minDec,
        model: modelLegProb(s, side, best.line),
        signal: s,
        side,
        ...best,
      });
    }
  }
  pool.sort((a, b) => b.model.win / b.market.win - a.model.win / a.market.win);
  const unique = pool.filter((l, i) => pool.findIndex((x) => x.id === l.id) === i);
  const legs = unique.slice(0, rule.minLegs);
  const result = legs.length === rule.minLegs ? evaluateParlay(legs, null) : null;
  if (!result) return { legs: [], games: unique.length, rawMinDec: 0, maxMargin: 0 };
  const rawMinDec = unboostDec(result.minDec, rule.pct);
  const win = Math.min(result.model.win, result.market.win);
  const keep = (rawMinDec * win) ** (1 / legs.length);
  for (const l of legs) l.askDec = Math.max(rule.minDec, keep / Math.min(l.model.win, l.market.win));
  return { legs, games: unique.length, rawMinDec, maxMargin: 1 - keep };
}
