import type {
  ActiveSignalsResponse,
  ClvValidationResponse,
  MarketFilter,
  OddsHistoryResponse,
  QuinielaResponse,
  SportFilter,
} from '../types';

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
  exportedAt: string | null;
}> {
  const qs = bustCache ? `?t=${Date.now()}` : '';
  const [sigResp, clvResp, clv1hResp, quinielaResp, metaResp] = await Promise.all([
    fetch(`/data/${market}.json${qs}`).catch(() => null),
    fetch(`/data/clv.json${qs}`).catch(() => null),
    fetch(`/data/clv_1h.json${qs}`).catch(() => null),
    fetch(`/data/quiniela.json${qs}`).catch(() => null),
    fetch(`/data/meta.json${qs}`).catch(() => null),
  ]);

  if (!isJsonResponse(clvResp)) {
    throw new Error('No se encontraron los snapshots estáticos (/data/*.json)');
  }

  const isOptionalMarket = market === 'spreads_1h' || market === 'totals_1h' || market === 'moneyline';
  if (!isJsonResponse(sigResp) && !isOptionalMarket) {
    throw new Error(`No se encontró el snapshot estático (/data/${market}.json)`);
  }

  const [rawSig, clvJson, clv1hJson, quinielaJson]: [
    ActiveSignalsResponse,
    ClvValidationResponse,
    ClvValidationResponse | null,
    QuinielaResponse | null,
  ] = await Promise.all([
    isJsonResponse(sigResp) ? sigResp.json() : Promise.resolve(emptySignalsResponse(market)),
    clvResp.json(),
    isJsonResponse(clv1hResp) ? clv1hResp.json() : Promise.resolve(null),
    isJsonResponse(quinielaResp) ? quinielaResp.json() : Promise.resolve(null),
  ]);

  let exportedAt: string | null = null;
  if (isJsonResponse(metaResp)) {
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
    clv1h: clv1hJson,
    quiniela: quinielaJson,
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
