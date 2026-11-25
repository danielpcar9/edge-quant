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
}

interface ScheduledEventController {
  cron: string;
  scheduledTime: number;
}

interface WorkerExecutionContext {
  waitUntil(promise: Promise<unknown>): void;
}

const ALLOWED_DATA_FILES = new Set([
  'spreads.json',
  'totals.json',
  'clv.json',
  'history.json',
  'meta.json',
]);

const DB_KV_KEY = 'db:sports_mvp.db.gz';
const COOLDOWN_KV_KEY = 'meta:last_refresh_ms';
const REFRESH_COOLDOWN_SEC = 120;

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

async function triggerRenderSync(
  env: WorkerEnv,
  source: 'cron' | 'manual'
): Promise<{ ok: boolean; status: number; bodyText?: string }> {
  const renderUrl = env.RENDER_SYNC_URL?.trim();
  const secret = env.SYNC_SECRET?.trim();
  if (!renderUrl || !secret) {
    console.log(JSON.stringify({ event: 'sync_skipped_unconfigured', source }));
    return { ok: false, status: 503 };
  }

  const startedAt = Date.now();
  try {
    const resp = await fetch(renderUrl, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${secret}`,
        'User-Agent': 'edge-quant-worker/1.0',
      },
    });
    const bodyText = await resp.text();
    console.log(
      JSON.stringify({
        event: resp.ok ? 'sync_succeeded' : 'sync_upstream_error',
        source,
        status: resp.status,
        elapsed_ms: Date.now() - startedAt,
      })
    );
    return { ok: resp.ok, status: resp.status, bodyText };
  } catch (err) {
    console.error(
      JSON.stringify({
        event: 'sync_network_error',
        source,
        elapsed_ms: Date.now() - startedAt,
        error: err instanceof Error ? err.message : String(err),
      })
    );
    return { ok: false, status: 502 };
  }
}

export default {
  async fetch(request: Request, env: WorkerEnv): Promise<Response> {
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

    // 2. Public on-demand cloud refresh (rate-limited with KV cooldown)
    if (request.method === 'POST' && pathname === '/api/live-refresh') {
      if (!env.RENDER_SYNC_URL || !env.SYNC_SECRET) {
        return jsonResponse({ status: 'not_configured' }, 503);
      }

      const lastRefresh = await env.EDGE_DATA.get(COOLDOWN_KV_KEY, 'text');
      if (lastRefresh) {
        return jsonResponse({
          status: 'cooldown',
          message: 'Datos actualizados hace menos de 2 minutos',
        });
      }

      await env.EDGE_DATA.put(COOLDOWN_KV_KEY, String(Date.now()), {
        expirationTtl: REFRESH_COOLDOWN_SEC,
      });

      const result = await triggerRenderSync(env, 'manual');
      if (!result.ok) {
        await env.EDGE_DATA.delete(COOLDOWN_KV_KEY);
        return jsonResponse(
          { status: 'upstream_error', upstream_status: result.status },
          502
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
        const dbStream = await env.EDGE_DATA.get(DB_KV_KEY, 'stream');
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
    console.log(
      JSON.stringify({
        event: 'cron_triggered',
        cron: controller.cron,
        scheduled_time: controller.scheduledTime,
      })
    );
    ctx.waitUntil(triggerRenderSync(env, 'cron'));
  },
};
