import type {
  ActiveSignal,
  ActiveSignalsResponse,
  ClvValidationResponse,
  FinishedGameResult,
  GameResultsResponse,
  MarketFilter,
  OddsHistoryResponse,
  QuinielaResponse,
  SportFilter,
} from '../types';
import { parseSignalIndex, type SignalIndex } from './signalIndex';

interface StaticMeta {
  exported_at: string;
  mode: string;
}

let cachedHistoryPromise: Promise<Record<string, OddsHistoryResponse>> | null = null;

function isJsonResponse(resp: Response | null): resp is Response {
  if (!resp || !resp.ok) return false;
  const ct = resp.headers.get('content-type') ?? '';
  return ct.toLowerCase().includes('application/json');
}

// Una sola descarga por URL en vuelo: el tablero, el pool del Top 5 y el índice de meta.json
// piden los mismos /data/*.json al arrancar. Se olvida al resolver, así que nunca sirve datos viejos.
const inflightJson = new Map<string, Promise<unknown | null>>();

function fetchJsonShared<T>(url: string): Promise<T | null> {
  const pending = inflightJson.get(url);
  if (pending) return pending as Promise<T | null>;
  const request = fetch(url)
    .then((resp) => (isJsonResponse(resp) ? (resp.json() as Promise<unknown>) : null))
    .catch(() => null)
    .finally(() => {
      inflightJson.delete(url);
    });
  inflightJson.set(url, request);
  return request as Promise<T | null>;
}

function fetchSignalsJsonShared(url: string): Promise<ActiveSignalsResponse | null> {
  return fetchJsonShared<ActiveSignalsResponse>(url);
}

/** meta.json (≈1 KB comprimido): llega antes que los mercados y trae `signal_index` (opción A de F3). */
export async function fetchStaticSignalIndex(): Promise<SignalIndex | null> {
  return parseSignalIndex(await fetchJsonShared<unknown>('/data/meta.json'));
}

function emptySignalsResponse(market: MarketFilter): ActiveSignalsResponse {
  return {
    market,
    count: 0,
    summary: {
      tier1_count: 0,
      tier2_count: 0,
      blocked_count: 0,
      pick_count: 0,
      maybe_count: 0,
      skip_count: 0,
      confluence_3_count: 0,
      confluence_2_count: 0,
      max_edge: 0,
      avg_signal_edge: 0,
    },
    signals: [],
  };
}

export function filterStaticSignals(
  raw: ActiveSignalsResponse,
  sport: SportFilter
): ActiveSignalsResponse {
  if (sport === 'ALL') return raw;
  const signals = raw.signals.filter((s) => s.sport === sport);
  const nonShockEdges = signals.filter((s) => !s.injury_shock).map((s) => s.stat_edge);
  const activeTierSignals = signals.filter((s) => s.tier === 1 || s.tier === 2);
  const avgActiveEdge =
    activeTierSignals.length > 0
      ? Math.round(
          (activeTierSignals.reduce((acc, s) => acc + s.stat_edge, 0) / activeTierSignals.length) *
            100
        ) / 100
      : 0;

  return {
    market: raw.market,
    count: signals.length,
    summary: {
      tier1_count: signals.filter((s) => s.tier === 1).length,
      tier2_count: signals.filter((s) => s.tier === 2).length,
      blocked_count: signals.filter((s) => s.injury_shock).length,
      pick_count: signals.filter((s) => s.verdict === 'PICK').length,
      maybe_count: signals.filter((s) => s.verdict === 'MAYBE').length,
      skip_count: signals.filter((s) => s.verdict === 'SKIP').length,
      confluence_3_count: signals.filter((s) => s.confluence_score === 3 && s.verdict !== 'SKIP')
        .length,
      confluence_2_count: signals.filter((s) => s.confluence_score === 2 && s.verdict !== 'SKIP')
        .length,
      max_edge: nonShockEdges.length > 0 ? Math.round(Math.max(...nonShockEdges) * 100) / 100 : 0,
      avg_signal_edge: avgActiveEdge,
    },
    signals,
  };
}

export async function fetchStaticDashboard(
  sport: SportFilter,
  market: MarketFilter,
  bustCache = false
): Promise<{
  active: ActiveSignalsResponse;
  clv: ClvValidationResponse;
  clv1h: ClvValidationResponse | null;
  quiniela: QuinielaResponse | null;
  results: FinishedGameResult[];
  exportedAt: string | null;
}> {
  const qs = bustCache ? `?t=${Date.now()}` : '';
  const [sigJson, clvResp, clv1hResp, quinielaResp, resultsResp, metaResp] = await Promise.all([
    fetchSignalsJsonShared(`/data/${market}.json${qs}`),
    fetch(`/data/clv.json${qs}`).catch(() => null),
    fetch(`/data/clv_1h.json${qs}`).catch(() => null),
    fetch(`/data/quiniela.json${qs}`).catch(() => null),
    fetch(`/data/results.json${qs}`).catch(() => null),
    fetchJsonShared<StaticMeta>(`/data/meta.json${qs}`),
  ]);

  if (!isJsonResponse(clvResp)) {
    throw new Error('No se encontraron los snapshots estáticos (/data/*.json)');
  }

  const isOptionalMarket = market === 'spreads_1h' || market === 'totals_1h' || market === 'moneyline';
  if (!sigJson && !isOptionalMarket) {
    throw new Error(`No se encontró el snapshot estático (/data/${market}.json)`);
  }

  const [rawSig, clvJson, clv1hJson, quinielaJson, resultsJson]: [
    ActiveSignalsResponse,
    ClvValidationResponse,
    ClvValidationResponse | null,
    QuinielaResponse | null,
    GameResultsResponse | null,
  ] = await Promise.all([
    Promise.resolve(sigJson ?? emptySignalsResponse(market)),
    clvResp.json(),
    isJsonResponse(clv1hResp) ? clv1hResp.json() : Promise.resolve(null),
    isJsonResponse(quinielaResp) ? quinielaResp.json() : Promise.resolve(null),
    isJsonResponse(resultsResp) ? resultsResp.json() : Promise.resolve(null),
  ]);

  const exportedAt: string | null = metaResp?.exported_at ?? null;

  return {
    active: filterStaticSignals(rawSig, sport),
    clv: clvJson,
    clv1h: clv1hJson,
    quiniela: quinielaJson,
    results: Array.isArray(resultsJson?.games) ? resultsJson.games : [],
    exportedAt,
  };
}

export async function fetchStaticGameHistory(
  market: MarketFilter,
  gameId: string
): Promise<OddsHistoryResponse | null> {
  if (!cachedHistoryPromise) {
    cachedHistoryPromise = fetch('/data/history.json')
      .then((resp) => (isJsonResponse(resp) ? resp.json() : {}))
      .catch(() => ({}));
  }
  const map = await cachedHistoryPromise;
  return map[`${market}:${gameId}`] ?? null;
}

export function clearStaticHistoryCache(): void {
  cachedHistoryPromise = null;
}

const ALL_LADDER_MARKETS: MarketFilter[] = [
  'moneyline',
  'spreads',
  'totals',
  'spreads_1h',
  'totals_1h',
];

/**
 * Fetch signals across all markets (ML, Spreads, Totals, 1H) for the Ladder Challenge scanner.
 * Supports both static JSON snapshots (/data/*.json) and live FastAPI endpoints with graceful fallback.
 */
export async function fetchAllMarketsSignals(
  useStaticOnly: boolean,
  apiBase: string,
  bustCache = false
): Promise<ActiveSignal[]> {
  const qs = bustCache ? `?t=${Date.now()}` : '';
  const results = await Promise.all(
    ALL_LADDER_MARKETS.map(async (market): Promise<ActiveSignal[]> => {
      if (!useStaticOnly) {
        try {
          const resp = await fetch(`${apiBase}/api/signals/active?market=${market}`);
          if (isJsonResponse(resp)) {
            const json = (await resp.json()) as ActiveSignalsResponse;
            if (Array.isArray(json.signals)) return json.signals;
          }
        } catch {
          // Fall through to static snapshot
        }
      }
      // Optional market missing → null → []
      const json = await fetchSignalsJsonShared(`/data/${market}.json${qs}`);
      return json && Array.isArray(json.signals) ? json.signals : [];
    })
  );
  return results.flat();
}
