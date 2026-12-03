// Minimal network-first Service Worker for PWA installability without ever caching live odds/CLV data
const CACHE_NAME = 'oddslock-shell-v4';
const SHELL_ASSETS = [
  '/manifest.webmanifest?v=2',
  '/favicon.svg?v=2',
  '/icons/icon-192.png?v=2',
  '/icons/icon-512.png?v=2',
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) => cache.addAll(SHELL_ASSETS))
      .catch(() => undefined)
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const { request } = event;
  if (request.method !== 'GET') return;

  const url = new URL(request.url);
  // Never intercept or cache live API / KV data endpoints
  if (url.origin !== self.location.origin || url.pathname.startsWith('/data/') || url.pathname.startsWith('/api/')) {
    return;
  }

  // Always bypass HTTP cache on HTML navigations so PWAs never load a stale index.html after deploys
  if (request.mode === 'navigate') {
    event.respondWith(
      fetch(new Request(request, { cache: 'no-store' })).catch(() => caches.match('/'))
    );
    return;
  }

  // If a stale hashed JS/CSS chunk hits Cloudflare's SPA fallback (text/html), return 404 so the boot guard recovers cleanly
  if (url.pathname.startsWith('/assets/')) {
    event.respondWith(
      fetch(request).then((resp) => {
        const ct = resp.headers.get('content-type') || '';
        if (resp.ok && ct.includes('text/html')) {
          return new Response('Stale asset', { status: 404, statusText: 'Not Found' });
        }
        return resp;
      })
    );
    return;
  }

  // Shell icons/manifest: network with cache fallback
  if (SHELL_ASSETS.includes(url.pathname + url.search)) {
    event.respondWith(
      fetch(request)
        .then((resp) => {
          if (resp.ok) {
            const copy = resp.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(request, copy)).catch(() => undefined);
          }
          return resp;
        })
        .catch(() => caches.match(request))
    );
  }
});
