interface EdgeKVNamespace {
  get(key: string, type: 'text'): Promise<string | null>;
  get(key: string, type: 'stream'): Promise<ReadableStream<Uint8Array> | null>;
  put(
    key: string,
    value: string | ArrayBuffer | ReadableStream<Uint8Array>,
    options?: { expirationTtl?: number }
  ): Promise<void>;
  delete(key: string): Promise<void>;
}

interface AssetsFetcher {
  fetch(request: Request): Promise<Response>;
}

interface WorkerEnv {
  ASSETS: AssetsFetcher;
  EDGE_DATA: EdgeKVNamespace;
  SYNC_SECRET?: string;
  RENDER_SYNC_URL?: string;
  /**
   * Fine-grained GitHub token with Actions: write on GITHUB_SYNC_REPO. When set, the cron
   * dispatches the GitHub Actions KV sync on every sync tick and never calls Render
   * (no sync, no keep-alive), so only one of the two ever writes to KV.
   */
  GITHUB_DISPATCH_TOKEN?: string;
  GITHUB_SYNC_REPO?: string;
  GITHUB_SYNC_WORKFLOW?: string;
  GITHUB_SYNC_REF?: string;
}

interface ScheduledEventController {
  cron: string;
  scheduledTime: number;
}

interface WorkerExecutionContext {
  waitUntil(promise: Promise<unknown>): void;
}

const ALLOWED_DATA_FILES = new Set([
  'moneyline.json',
  'spreads.json',
  'totals.json',
  'spreads_1h.json',
  'totals_1h.json',
  'clv.json',
  'clv_1h.json',
  'quiniela.json',
  'results.json',
  'history.json',
  'meta.json',
]);

const DB_KV_KEY = 'db:sports_mvp.db.gz';
const COOLDOWN_KV_KEY = 'meta:last_refresh_ms';
const REFRESH_COOLDOWN_SEC = 120;
// GitHub Actions runs push all 12 KV keys (fresh process): the cron already spends up to
// 54 × 12 = 648 of the 1,000 daily KV writes, so manual refreshes in dispatch mode are
// limited to one per hour (≤ 24 × 13 = 312 writes incl. the cooldown key).
const DISPATCH_REFRESH_COOLDOWN_SEC = 3600;

async function timingSafeBearerCheck(
  request: Request,
  expectedSecret: string | undefined
): Promise<boolean> {
  if (!expectedSecret) return false;
  const authHeader = request.headers.get('Authorization') ?? '';
  if (!authHeader.toLowerCase().startsWith('bearer ')) return false;
  const provided = authHeader.slice(7).trim();
  if (!provided) return false;

  const encoder = new TextEncoder();
  const [providedDigest, expectedDigest] = await Promise.all([
    crypto.subtle.digest('SHA-256', encoder.encode(provided)),
    crypto.subtle.digest('SHA-256', encoder.encode(expectedSecret)),
  ]);

  const subtleWithTimingSafe = crypto.subtle as SubtleCrypto & {
    timingSafeEqual?: (a: ArrayBufferView | ArrayBuffer, b: ArrayBufferView | ArrayBuffer) => boolean;
  };
  if (typeof subtleWithTimingSafe.timingSafeEqual === 'function') {
    return subtleWithTimingSafe.timingSafeEqual(providedDigest, expectedDigest);
  }

  const a = new Uint8Array(providedDigest);
  const b = new Uint8Array(expectedDigest);
  let diff = 0;
  for (let i = 0; i < a.length; i += 1) {
    diff |= a[i] ^ b[i];
  }
  return diff === 0;
}

function jsonResponse(payload: Record<string, unknown>, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
    },
  });
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function readCurrentExportedAt(env: WorkerEnv): Promise<string | null> {
  try {
    const raw = await env.EDGE_DATA.get('data:meta.json', 'text');
    if (!raw) return null;
    const parsed = JSON.parse(raw) as { exported_at?: unknown };
    return typeof parsed.exported_at === 'string' ? parsed.exported_at : null;
  } catch {
    return null;
  }
}

/**
 * Render Free spins down after 15 min idle and immediately returns 502 to POST requests
 * while asleep, whereas GET /api/health wakes the container cleanly (~25-45s cold start).
 */
async function wakeRenderService(
  renderSyncUrl: string,
  source: 'cron' | 'manual' | 'keepalive'
): Promise<{ ok: boolean; status: number }> {
  const healthUrl = new URL('/api/health', renderSyncUrl).toString();
  const startedAt = Date.now();
  const maxAttempts = source === 'manual' ? 2 : source === 'keepalive' ? 1 : 3;
  let lastStatus = 502;

  for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
    try {
      const resp = await fetch(healthUrl, {
        method: 'GET',
        headers: { 'User-Agent': 'edge-quant-worker/1.0' },
        signal: AbortSignal.timeout(35_000),
      });
      lastStatus = resp.status;
      if (resp.ok) {
        await resp.body?.cancel();
        console.log(
          JSON.stringify({
            event: source === 'keepalive' ? 'render_keepalive_ok' : 'render_awake',
            source,
            attempt,
            elapsed_ms: Date.now() - startedAt,
          })
        );
        return { ok: true, status: resp.status };
      }
      const errSnippet = (await resp.text()).slice(0, 160);
      console.log(
        JSON.stringify({
          event: 'render_wakeup_retry',
          source,
          attempt,
          status: resp.status,
          elapsed_ms: Date.now() - startedAt,
          snippet: errSnippet,
        })
      );
    } catch (err) {
      lastStatus = 504;
      console.log(
        JSON.stringify({
          event: 'render_wakeup_timeout',
          source,
          attempt,
          elapsed_ms: Date.now() - startedAt,
          error: err instanceof Error ? err.message : String(err),
        })
      );
    }
    if (attempt < maxAttempts) {
      await sleep(source === 'manual' ? 1500 : 2500);
    }
  }

  return { ok: false, status: lastStatus };
}

async function keepRenderWarm(env: WorkerEnv): Promise<void> {
  const renderUrl = env.RENDER_SYNC_URL?.trim();
  if (!renderUrl) return;
  await wakeRenderService(renderUrl, 'keepalive');
}

const DEFAULT_GITHUB_SYNC_REPO = 'danielpcar9/edge-quant';
const DEFAULT_GITHUB_SYNC_WORKFLOW = 'sync-and-export.yml';
const DEFAULT_GITHUB_SYNC_REF = 'main';

/**
 * Starts the GitHub Actions KV sync (workflow_dispatch). GitHub answers 204 with no body on
 * success. GitHub's own `schedule:` trigger is best-effort and was dropped for hours at a
 * time on this repo, so the Worker cron (which fires reliably) drives the cadence instead.
 */
async function dispatchGithubSync(
  env: WorkerEnv,
  source: 'cron' | 'manual'
): Promise<{ ok: boolean; status: number }> {
  const token = env.GITHUB_DISPATCH_TOKEN?.trim();
  if (!token) {
    console.log(JSON.stringify({ event: 'github_dispatch_skipped_unconfigured', source }));
    return { ok: false, status: 503 };
  }
  const repo = env.GITHUB_SYNC_REPO?.trim() || DEFAULT_GITHUB_SYNC_REPO;
  const workflow = env.GITHUB_SYNC_WORKFLOW?.trim() || DEFAULT_GITHUB_SYNC_WORKFLOW;
  const ref = env.GITHUB_SYNC_REF?.trim() || DEFAULT_GITHUB_SYNC_REF;
  const url = `https://api.github.com/repos/${repo}/actions/workflows/${encodeURIComponent(workflow)}/dispatches`;
  const startedAt = Date.now();
  try {
    const resp = await fetch(url, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${token}`,
        Accept: 'application/vnd.github+json',
        'X-GitHub-Api-Version': '2022-11-28',
        'Content-Type': 'application/json',
        'User-Agent': 'edge-quant-worker/1.0',
      },
      body: JSON.stringify({ ref }),
      signal: AbortSignal.timeout(15_000),
    });
    const ok = resp.status === 204 || resp.ok;
    const snippet = ok ? '' : (await resp.text()).slice(0, 200);
    if (ok) await resp.body?.cancel();
    console.log(
      JSON.stringify({
        event: ok ? 'github_dispatch_ok' : 'github_dispatch_failed',
        source,
        status: resp.status,
        repo,
        workflow,
        ref,
        elapsed_ms: Date.now() - startedAt,
        ...(snippet ? { snippet } : {}),
      })
    );
    return { ok, status: resp.status };
  } catch (err) {
    console.error(
      JSON.stringify({
        event: 'github_dispatch_error',
        source,
        elapsed_ms: Date.now() - startedAt,
        error: err instanceof Error ? err.message : String(err),
      })
    );
    return { ok: false, status: 504 };
  }
}

async function triggerRenderSync(
  env: WorkerEnv,
  source: 'cron' | 'manual'
): Promise<{
  ok: boolean;
  status: number;
  accepted?: boolean;
  stage?: 'config' | 'wakeup' | 'sync';
  bodyText?: string;
}> {
  const renderUrl = env.RENDER_SYNC_URL?.trim();
  const secret = env.SYNC_SECRET?.trim();
  if (!renderUrl || !secret) {
    console.log(JSON.stringify({ event: 'sync_skipped_unconfigured', source }));
    return { ok: false, status: 503, stage: 'config' };
  }

  const wake = await wakeRenderService(renderUrl, source);
  if (!wake.ok) {
    console.error(
      JSON.stringify({
        event: 'sync_wakeup_failed',
        source,
        status: wake.status,
      })
    );
    return { ok: false, status: wake.status, stage: 'wakeup' };
  }

  const syncUrl = new URL(renderUrl);
  syncUrl.searchParams.set('background', 'true');

  const startedAt = Date.now();
  let lastStatus = 502;
  let lastBody = '';

  for (let attempt = 1; attempt <= 2; attempt += 1) {
    try {
      const resp = await fetch(syncUrl.toString(), {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${secret}`,
          'User-Agent': 'edge-quant-worker/1.0',
        },
        signal: AbortSignal.timeout(45_000),
      });
      lastStatus = resp.status;
      lastBody = await resp.text();
      if (resp.ok) {
        console.log(
          JSON.stringify({
            event: resp.status === 202 ? 'sync_dispatched' : 'sync_succeeded',
            source,
            attempt,
            status: resp.status,
            elapsed_ms: Date.now() - startedAt,
          })
        );
        return {
          ok: true,
          status: resp.status,
          accepted: resp.status === 202,
          bodyText: lastBody,
        };
      }
      console.log(
        JSON.stringify({
          event: 'sync_upstream_error',
          source,
          attempt,
          status: resp.status,
          elapsed_ms: Date.now() - startedAt,
        })
      );
      if ((resp.status === 502 || resp.status === 503) && attempt < 2) {
        await sleep(3000);
        continue;
      }
      return { ok: false, status: resp.status, stage: 'sync', bodyText: lastBody };
    } catch (err) {
      console.error(
        JSON.stringify({
          event: 'sync_network_error',
          source,
          attempt,
          elapsed_ms: Date.now() - startedAt,
          error: err instanceof Error ? err.message : String(err),
        })
      );
      lastStatus = 502;
      if (attempt < 2) {
        await sleep(3000);
      }
    }
  }

  return { ok: false, status: lastStatus, stage: 'sync', bodyText: lastBody };
}


const LIVE_SCORE_PATHS: Record<string, string> = {
  nba: 'basketball/nba',
  nfl: 'football/nfl',
  nhl: 'hockey/nhl',
};
const LIVE_SCORE_TTL_SEC = 30;

interface LiveTeamOut {
  name: string;
  abbr: string;
  score: number | null;
  linescores: number[];
}

interface LiveEventOut {
  id: string;
  date: string;
  state: string;
  detail: string;
  period: number;
  home: LiveTeamOut;
  away: LiveTeamOut;
}

type JsonRecord = Record<string, unknown>;

function asRecord(value: unknown): JsonRecord {
  return value && typeof value === 'object' ? (value as JsonRecord) : {};
}

function toFiniteOrNull(value: unknown): number | null {
  const n = typeof value === 'string' ? Number(value) : value;
  return typeof n === 'number' && Number.isFinite(n) ? n : null;
}

function trimEspnTeam(raw: unknown): LiveTeamOut {
  const comp = asRecord(raw);
  const team = asRecord(comp.team);
  const lines = Array.isArray(comp.linescores) ? comp.linescores : [];
  return {
    name: String(team.displayName ?? ''),
    abbr: String(team.abbreviation ?? ''),
    score: toFiniteOrNull(comp.score),
    linescores: lines
      .map((l) => toFiniteOrNull(asRecord(l).value))
      .filter((v): v is number => v !== null),
  };
}

function trimEspnScoreboard(payload: unknown): LiveEventOut[] {
  const events = Array.isArray(asRecord(payload).events) ? (asRecord(payload).events as unknown[]) : [];
  const out: LiveEventOut[] = [];
  for (const raw of events) {
    const ev = asRecord(raw);
    const comps = Array.isArray(ev.competitions) ? ev.competitions : [];
    const comp = asRecord(comps[0]);
    const competitors = Array.isArray(comp.competitors) ? comp.competitors : [];
    const home = competitors.find((c) => asRecord(c).homeAway === 'home');
    const away = competitors.find((c) => asRecord(c).homeAway === 'away');
    if (!home || !away) continue;
    const status = asRecord(ev.status ?? comp.status);
    const type = asRecord(status.type);
    out.push({
      id: String(ev.id ?? ''),
      date: String(comp.date ?? ev.date ?? ''),
      state: String(type.state ?? 'pre'),
      detail: String(type.shortDetail ?? type.detail ?? ''),
      period: toFiniteOrNull(status.period) ?? 0,
      home: trimEspnTeam(home),
      away: trimEspnTeam(away),
    });
  }
  return out;
}

async function handleLiveScores(url: URL, ctx?: WorkerExecutionContext): Promise<Response> {
  const sport = (url.searchParams.get('sport') ?? '').toLowerCase();
  const dates = url.searchParams.get('dates') ?? '';
  const espnPath = LIVE_SCORE_PATHS[sport];
  if (!espnPath || !/^\d{8}$/.test(dates)) {
    return jsonResponse({ error: 'invalid_params', events: [] }, 400);
  }

  // Canonical cache key so query-string noise never fragments the cache.
  const cacheKey = new Request(`https://live-scores.cache/${sport}/${dates}`);
  const cache = (globalThis as unknown as { caches?: { default?: Cache } }).caches?.default;
  if (cache) {
    const hit = await cache.match(cacheKey);
    if (hit) {
      const headers = new Headers(hit.headers);
      headers.set('X-Live-Cache', 'hit');
      return new Response(hit.body, { status: hit.status, headers });
    }
  }

  let events: LiveEventOut[];
  try {
    const upstream = await fetch(
      `https://site.api.espn.com/apis/site/v2/sports/${espnPath}/scoreboard?dates=${dates}`,
      { headers: { Accept: 'application/json' }, signal: AbortSignal.timeout(8000) }
    );
    if (!upstream.ok) {
      return jsonResponse({ error: 'upstream_error', upstream_status: upstream.status, events: [] }, 502);
    }
    events = trimEspnScoreboard(await upstream.json());
  } catch (err) {
    console.error(
      JSON.stringify({
        event: 'live_scores_fetch_failed',
        sport,
        dates,
        error: err instanceof Error ? err.message : String(err),
      })
    );
    return jsonResponse({ error: 'upstream_error', events: [] }, 502);
  }

  const body = JSON.stringify({ sport, dates, fetched_at: new Date().toISOString(), events });
  const response = new Response(body, {
    status: 200,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': `public, max-age=15, s-maxage=${LIVE_SCORE_TTL_SEC}`,
      'X-Live-Cache': 'miss',
    },
  });
  if (cache) {
    const put = cache.put(cacheKey, response.clone());
    if (ctx) ctx.waitUntil(put);
    else await put;
  }
  return response;
}

export default {
  async fetch(request: Request, env: WorkerEnv, ctx?: WorkerExecutionContext): Promise<Response> {
    const url = new URL(request.url);
    const { pathname } = url;

    // 1. Serve live KV snapshots at /data/*.json (falling back to static bundled assets)
    if (request.method === 'GET' && pathname.startsWith('/data/')) {
      const filename = pathname.slice('/data/'.length);
      if (ALLOWED_DATA_FILES.has(filename)) {
        const kvStream = await env.EDGE_DATA.get(`data:${filename}`, 'stream');
        if (kvStream) {
          return new Response(kvStream, {
            status: 200,
            headers: {
              'Content-Type': 'application/json; charset=utf-8',
              'Cache-Control': 'no-store',
              'X-Edge-Data-Source': 'kv',
            },
          });
        }
      }
      const assetResp = await env.ASSETS.fetch(request);
      if (assetResp.ok) {
        const headers = new Headers(assetResp.headers);
        headers.set('Cache-Control', 'no-store');
        headers.set('X-Edge-Data-Source', 'asset');
        return new Response(assetResp.body, {
          status: assetResp.status,
          statusText: assetResp.statusText,
          headers,
        });
      }
      return assetResp;
    }

    // 1b. Live scores proxy (ESPN public scoreboard, edge-cached 30 s, 0 KV writes)
    if (request.method === 'GET' && pathname === '/api/live-scores') {
      return handleLiveScores(url, ctx);
    }

    // 2. Public on-demand cloud refresh (rate-limited with KV cooldown)
    if (request.method === 'POST' && pathname === '/api/live-refresh') {
      // When the GitHub dispatch token is set, GitHub Actions is the only KV writer: a manual
      // refresh dispatches the same workflow and never calls Render (no double KV writes).
      const dispatchMode = Boolean(env.GITHUB_DISPATCH_TOKEN?.trim());
      if (!dispatchMode && (!env.RENDER_SYNC_URL || !env.SYNC_SECRET)) {
        return jsonResponse({ status: 'not_configured' }, 503);
      }

      const previousExportedAt = await readCurrentExportedAt(env);
      const lastRefresh = await env.EDGE_DATA.get(COOLDOWN_KV_KEY, 'text');
      if (lastRefresh) {
        return jsonResponse({
          status: 'cooldown',
          exported_at: previousExportedAt,
          message: dispatchMode
            ? 'Ya se pidió una actualización hace menos de 1 hora'
            : 'Datos actualizados hace menos de 2 minutos',
        });
      }

      // Dispatch mode keeps the cooldown even when the dispatch fails: deleting it let every
      // failed call be retried at once (2 KV writes per attempt) with no rate limit at all.
      await env.EDGE_DATA.put(COOLDOWN_KV_KEY, String(Date.now()), {
        expirationTtl: dispatchMode ? DISPATCH_REFRESH_COOLDOWN_SEC : REFRESH_COOLDOWN_SEC,
      });

      if (dispatchMode) {
        const dispatched = await dispatchGithubSync(env, 'manual');
        if (!dispatched.ok) {
          return jsonResponse({ status: 'upstream_error', upstream_status: dispatched.status, stage: 'dispatch' }, 502);
        }
        return jsonResponse({ status: 'started', previous_exported_at: previousExportedAt }, 202);
      }

      const result = await triggerRenderSync(env, 'manual');
      if (!result.ok) {
        // Render fallback only: the client's wake-up flow (GET wake_url, then retry) needs the
        // cooldown cleared to retry; dispatch mode above never clears it.
        await env.EDGE_DATA.delete(COOLDOWN_KV_KEY);
        const wakeUrl = new URL('/api/health', env.RENDER_SYNC_URL).toString();
        return jsonResponse(
          {
            status: result.stage === 'wakeup' || result.status === 502 ? 'needs_wakeup' : 'upstream_error',
            upstream_status: result.status,
            stage: result.stage ?? 'sync',
            wake_url: wakeUrl,
          },
          502
        );
      }
      if (result.accepted) {
        return jsonResponse(
          {
            status: 'started',
            previous_exported_at: previousExportedAt,
          },
          202
        );
      }
      return jsonResponse({ status: 'synced' });
    }

    // 3. Authenticated internal endpoints for Render to restore/persist SQLite DB & JSON snapshots
    if (pathname === '/internal/db') {
      const authorized = await timingSafeBearerCheck(request, env.SYNC_SECRET);
      if (!authorized) {
        return jsonResponse({ error: 'unauthorized' }, 401);
      }

      if (request.method === 'GET') {
        let dbStream: ReadableStream<Uint8Array> | null;
        try {
          dbStream = await env.EDGE_DATA.get(DB_KV_KEY, 'stream');
        } catch (err) {
          console.error(
            JSON.stringify({
              event: 'kv_db_get_failed',
              error: err instanceof Error ? err.message : String(err),
            })
          );
          return jsonResponse({ error: 'kv_read_failed' }, 503);
        }
        if (!dbStream) {
          return jsonResponse({ error: 'not_found' }, 404);
        }
        return new Response(dbStream, {
          status: 200,
          headers: {
            'Content-Type': 'application/gzip',
            'Cache-Control': 'no-store',
          },
        });
      }

      if (request.method === 'PUT') {
        if (!request.body) {
          return jsonResponse({ error: 'empty_body' }, 400);
        }
        await env.EDGE_DATA.put(DB_KV_KEY, request.body);
        return jsonResponse({ ok: true, key: DB_KV_KEY });
      }

      return jsonResponse({ error: 'method_not_allowed' }, 405);
    }

    if (pathname.startsWith('/internal/kv/')) {
      const authorized = await timingSafeBearerCheck(request, env.SYNC_SECRET);
      if (!authorized) {
        return jsonResponse({ error: 'unauthorized' }, 401);
      }

      const filename = pathname.slice('/internal/kv/'.length);
      if (!ALLOWED_DATA_FILES.has(filename)) {
        return jsonResponse({ error: 'invalid_key' }, 400);
      }
      if (request.method !== 'PUT') {
        return jsonResponse({ error: 'method_not_allowed' }, 405);
      }
      if (!request.body) {
        return jsonResponse({ error: 'empty_body' }, 400);
      }

      await env.EDGE_DATA.put(`data:${filename}`, request.body);
      return jsonResponse({ ok: true, key: `data:${filename}` });
    }

    // 4. Pass all other requests through to static SPA assets
    return env.ASSETS.fetch(request);
  },

  async scheduled(
    controller: ScheduledEventController,
    env: WorkerEnv,
    ctx: WorkerExecutionContext
  ): Promise<void> {
    const scheduledDate = new Date(controller.scheduledTime);
    const utcHour = scheduledDate.getUTCHours();
    const minute = scheduledDate.getUTCMinutes();
    // Active slate window: 09:00-23:59 CST (UTC-6) => UTC 15:00-05:59 -> sync every 20 min (:10, :30, :50)
    // Overnight window:    00:00-08:59 CST (UTC-6) => UTC 06:00-14:59 -> sync hourly (:10)
    // Total: 45 + 9 = 54 syncs/day; each sync writes at most 12 KV keys (<= 648 KV writes/day,
    // under Cloudflare's 1,000/day free KV cap).
    // With GITHUB_DISPATCH_TOKEN set, sync ticks dispatch the GitHub Actions KV sync and Render is
    // never called (no sync, no keep-alive). Without it, the legacy Render sync + keep-alive runs.
    const useGithubSync = Boolean(env.GITHUB_DISPATCH_TOKEN?.trim());
    const isActiveSlateWindow = utcHour >= 15 || utcHour < 6;
    const isSyncTick = isActiveSlateWindow
      ? minute === 10 || minute === 30 || minute === 50
      : minute === 10;
    console.log(
      JSON.stringify({
        event: isSyncTick ? 'cron_triggered' : useGithubSync ? 'cron_idle' : 'cron_keepalive',
        sync_backend: useGithubSync ? 'github_actions' : 'render',
        cron: controller.cron,
        utc_hour: utcHour,
        minute,
        active_window: isActiveSlateWindow,
        scheduled_time: controller.scheduledTime,
      })
    );
    if (useGithubSync) {
      if (isSyncTick) ctx.waitUntil(dispatchGithubSync(env, 'cron'));
      return;
    }
    ctx.waitUntil(isSyncTick ? triggerRenderSync(env, 'cron') : keepRenderWarm(env));
  },
};
