import { useEffect, useState } from 'react';
import type { ActiveSignal, ActiveSignalsResponse, MarketFilter } from '../types';

export type ReadKind = 'spread' | 'total';

const CACHE_TTL_MS = 5 * 60_000;
const cache = new Map<string, { at: number; promise: Promise<ActiveSignal[]> }>();

async function loadMarket(market: MarketFilter, apiBaseUrl: string, staticMode: boolean): Promise<ActiveSignal[]> {
  const parse = async (resp: Response | null): Promise<ActiveSignal[] | null> => {
    if (!resp || !resp.ok || !(resp.headers.get('content-type') ?? '').includes('application/json')) return null;
    const json = (await resp.json()) as ActiveSignalsResponse;
    return Array.isArray(json.signals) ? json.signals : null;
  };
  if (!staticMode) {
    const live = await parse(
      await fetch(`${apiBaseUrl}/api/signals/active?market=${market}`).catch(() => null)
    ).catch(() => null);
    if (live) return live;
  }
  return (await parse(await fetch(`/data/${market}.json`).catch(() => null)).catch(() => null)) ?? [];
}

function fetchMarketCached(market: MarketFilter, apiBaseUrl: string, staticMode: boolean): Promise<ActiveSignal[]> {
  const key = `${staticMode ? 's' : apiBaseUrl}|${market}`;
  const hit = cache.get(key);
  if (hit && Date.now() - hit.at < CACHE_TTL_MS) return hit.promise;
  const promise = loadMarket(market, apiBaseUrl, staticMode);
  cache.set(key, { at: Date.now(), promise });
  return promise;
}

/** The spreads/totals market that pairs with `signal` for the given read kind (same half). */
export function siblingMarket(signal: Pick<ActiveSignal, 'market'>, kind: ReadKind): MarketFilter {
  const firstHalf = signal.market === 'spreads_1h' || signal.market === 'totals_1h';
  if (kind === 'spread') return firstHalf ? 'spreads_1h' : 'spreads';
  return firstHalf ? 'totals_1h' : 'totals';
}

/**
 * The signal of the same game in the paired market (e.g. the totals signal for a spreads card).
 * Returns `signal` itself when it already is that market; null while loading or when the game
 * has no signal there (the UI then hides the chip / toggle instead of inventing a number).
 */
export function useSiblingSignal(
  signal: ActiveSignal,
  kind: ReadKind,
  apiBaseUrl: string,
  staticMode: boolean
): ActiveSignal | null {
  const market = siblingMarket(signal, kind);
  const isSelf = signal.market === market;
  const [found, setFound] = useState<{ key: string; signal: ActiveSignal | null } | null>(null);
  const key = `${market}:${signal.game_id}`;

  useEffect(() => {
    if (isSelf) return;
    let active = true;
    fetchMarketCached(market, apiBaseUrl, staticMode).then((signals) => {
      if (!active) return;
      setFound({ key, signal: signals.find((s) => s.game_id === signal.game_id) ?? null });
    });
    return () => {
      active = false;
    };
  }, [apiBaseUrl, isSelf, key, market, signal.game_id, staticMode]);

  if (isSelf) return signal;
  return found?.key === key ? found.signal : null;
}
