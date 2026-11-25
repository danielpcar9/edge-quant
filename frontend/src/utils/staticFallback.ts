import type {
  ActiveSignalsResponse,
  ClvValidationResponse,
  MarketFilter,
  OddsHistoryResponse,
  SportFilter,
} from '../types';

interface StaticMeta {
  exported_at: string;
  mode: string;
}

let cachedHistoryPromise: Promise<Record<string, OddsHistoryResponse>> | null = null;

function isJsonResponse(resp: Response): boolean {
  const ct = resp.headers.get('content-type') ?? '';
  return resp.ok && ct.toLowerCase().includes('application/json');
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
  exportedAt: string | null;
}> {
  const qs = bustCache ? `?t=${Date.now()}` : '';
  const [sigResp, clvResp, metaResp] = await Promise.all([
    fetch(`/data/${market}.json${qs}`),
    fetch(`/data/clv.json${qs}`),
    fetch(`/data/meta.json${qs}`).catch(() => null),
  ]);

  if (!isJsonResponse(sigResp) || !isJsonResponse(clvResp)) {
    throw new Error('No se encontraron los snapshots estáticos (/data/*.json)');
  }

  const [rawSig, clvJson]: [ActiveSignalsResponse, ClvValidationResponse] = await Promise.all([
    sigResp.json(),
    clvResp.json(),
  ]);

  let exportedAt: string | null = null;
  if (metaResp && isJsonResponse(metaResp)) {
    try {
      const meta: StaticMeta = await metaResp.json();
      exportedAt = meta.exported_at ?? null;
    } catch {
      exportedAt = null;
    }
  }

  return {
    active: filterStaticSignals(rawSig, sport),
    clv: clvJson,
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
