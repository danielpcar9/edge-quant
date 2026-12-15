import type { MarketFilter, PeriodFilter, SportFilter } from '../types';
import { getLocalDayKey } from './timeFormat';

/**
 * `meta.json → signal_index` (opción A de F3): índice compacto de todas las señales exportadas,
 * `[game_id, commence_time, sport, market, verdict]` con verdict `P` (Pick), `M` (Valor) o `S`
 * (resto, incluidas las bloqueadas por lesión). Permite saber el día activo, cuántos partidos y
 * cuántas jugadas accionables tiene el Top 5 sin esperar los 5 JSON de mercado.
 */
export type SignalIndexRow = [string, string, string, MarketFilter, 'P' | 'M' | 'S'];

export interface SignalIndex {
  version: number;
  rows: SignalIndexRow[];
}

export function parseSignalIndex(meta: unknown): SignalIndex | null {
  const raw = (meta as { signal_index?: unknown } | null)?.signal_index as
    | { version?: unknown; rows?: unknown }
    | undefined;
  if (!raw || raw.version !== 1 || !Array.isArray(raw.rows)) return null;
  const rows = raw.rows.filter(
    (r): r is SignalIndexRow =>
      Array.isArray(r) && r.length === 5 && r.every((v) => typeof v === 'string')
  );
  return rows.length === raw.rows.length ? { version: 1, rows } : null;
}

export interface TopFiveIndexSummary {
  /** Mismo día que elegiría App con `activeData` (null = «Todos»). */
  activeDayKey: string | null;
  totalGames: number;
  actionable: number;
}

const ONE_H_MARKETS: ReadonlySet<string> = new Set(['spreads_1h', 'totals_1h']);

/** Réplica de `dayOptions → activeDayKey` y de `sportDayFilteredPool` de App.tsx sobre el índice. */
export function summarizeTopFiveFromIndex(
  index: SignalIndex,
  opts: {
    marketFilter: MarketFilter;
    effectivePeriod: PeriodFilter;
    sportFilter: SportFilter;
    daySelection: string;
    nowMs: number;
  }
): TopFiveIndexSummary {
  const dayOf = (iso: string): string | null => {
    const dt = new Date(iso);
    return Number.isNaN(dt.getTime()) ? null : getLocalDayKey(dt);
  };
  const sportOk = (sport: string) => opts.sportFilter === 'ALL' || sport === opts.sportFilter;

  const marketDays = new Set<string>();
  for (const [, t, sport, market] of index.rows) {
    if (market !== opts.marketFilter || !sportOk(sport)) continue;
    const key = dayOf(t);
    if (key) marketDays.add(key);
  }
  const todayKey = getLocalDayKey(new Date(opts.nowMs));
  const hasToday = marketDays.has(todayKey);
  const activeDayKey =
    opts.daySelection === 'all'
      ? null
      : opts.daySelection !== 'auto' && marketDays.has(opts.daySelection)
        ? opts.daySelection
        : hasToday
          ? todayKey
          : null;

  const games = new Set<string>();
  let actionable = 0;
  for (const [gameId, t, sport, market, verdict] of index.rows) {
    const is1H = ONE_H_MARKETS.has(market);
    if (opts.effectivePeriod === '1h' ? !is1H : is1H) continue;
    if (!sportOk(sport)) continue;
    if (activeDayKey && dayOf(t) !== activeDayKey) continue;
    games.add(gameId);
    if (verdict !== 'S') actionable += 1;
  }
  return { activeDayKey, totalGames: games.size, actionable };
}
