import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { MotionConfig, motion, useReducedMotion } from 'framer-motion';
import { BarChart3, Bookmark, Pause, Play, RefreshCw, Zap } from 'lucide-react';
import { AmbientGrid } from './components/AmbientGrid';
import { ClvAuditSection } from './components/ClvAuditSection';
import { HeroMetrics, HowItWorksSection } from './components/HeroMetrics';
import { MyPicksSection } from './components/MyPicksSection';
import { SignalsList } from './components/SignalsList';
import type {
  ActiveSignal,
  ActiveSignalsResponse,
  ClvValidationResponse,
  MarketFilter,
  SportFilter,
} from './types';
import { clearStaticHistoryCache, fetchStaticDashboard } from './utils/staticFallback';
import { getFreshnessStatus, useMinuteClock } from './utils/timeFormat';
import {
  loadBankrollConfig,
  loadTrackedPicks,
  pickStorageId,
  saveBankrollConfig,
  saveTrackedPicks,
  signalToTrackedPick,
  type BankrollConfig,
  type TrackedPick,
} from './utils/trackedPicks';

const API_BASE = import.meta.env.VITE_API_URL ?? '';
const FORCE_STATIC = import.meta.env.VITE_STATIC_MODE === 'true';
const SPRING = { type: 'spring' as const, stiffness: 300, damping: 30 };

const SPORT_TABS: { id: SportFilter; label: string; shortLabel: string }[] = [
  { id: 'ALL', label: 'Todos', shortLabel: 'Todo' },
  { id: 'NFL', label: 'NFL', shortLabel: 'NFL' },
  { id: 'NBA', label: 'NBA', shortLabel: 'NBA' },
];

const MARKET_TABS: { id: MarketFilter; label: string; shortLabel: string }[] = [
  { id: 'spreads', label: 'Spreads', shortLabel: 'Spreads' },
  { id: 'totals', label: 'Over / Under', shortLabel: 'O/U' },
];

export default function App() {
  const [sportFilter, setSportFilter] = useState<SportFilter>('ALL');
  const [marketFilter, setMarketFilter] = useState<MarketFilter>('spreads');
  const [activeData, setActiveData] = useState<ActiveSignalsResponse | null>(null);
  const [clvData, setClvData] = useState<ClvValidationResponse | null>(null);
  const [staticMode, setStaticMode] = useState<boolean>(FORCE_STATIC);
  const [loading, setLoading] = useState(true);
  const [syncing, setSyncing] = useState(false);
  const [syncStatusText, setSyncStatusText] = useState<string | null>(null);
  const [syncFailed, setSyncFailed] = useState(false);
  const [lastUpdatedAt, setLastUpdatedAt] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [bgPaused, setBgPaused] = useState<boolean>(() => {
    if (typeof window === 'undefined') return true;
    return (
      window.matchMedia('(max-width: 767px)').matches ||
      window.matchMedia('(prefers-reduced-motion: reduce)').matches
    );
  });
  const [trackedPicks, setTrackedPicks] = useState<TrackedPick[]>(() => loadTrackedPicks());
  const [bankroll, setBankroll] = useState<BankrollConfig>(() => loadBankrollConfig());

  const prefersReducedMotion = useReducedMotion();
  const nowMs = useMinuteClock();
  const stickyBarRef = useRef<HTMLDivElement>(null);

  const trackedIds = useMemo(
    () => new Set(trackedPicks.map((p) => p.id)),
    [trackedPicks]
  );

  const handleToggleTrack = useCallback((signal: ActiveSignal) => {
    const id = pickStorageId(signal);
    setTrackedPicks((prev) => {
      const exists = prev.some((p) => p.id === id);
      const next = exists
        ? prev.filter((p) => p.id !== id)
        : [signalToTrackedPick(signal), ...prev];
      saveTrackedPicks(next);
      return next;
    });
  }, []);

  const handleRemoveTracked = useCallback((id: string) => {
    setTrackedPicks((prev) => {
      const next = prev.filter((p) => p.id !== id);
      saveTrackedPicks(next);
      return next;
    });
  }, []);

  const handleClearTracked = useCallback(() => {
    setTrackedPicks([]);
    saveTrackedPicks([]);
  }, []);

  const handleChangeBankroll = useCallback((next: BankrollConfig) => {
    setBankroll(next);
    saveBankrollConfig(next);
  }, []);

  const fetchDashboard = useCallback(
    async (sport: SportFilter, market: MarketFilter, bustStaticCache = false) => {
      setLoading(true);
      setError(null);

      const loadStatic = async () => {
        const res = await fetchStaticDashboard(sport, market, bustStaticCache);
        setActiveData(res.active);
        setClvData(res.clv);
        setStaticMode(true);
        setLastUpdatedAt(res.exportedAt);
      };

      try {
        if (FORCE_STATIC) {
          await loadStatic();
          return;
        }
        const params = new URLSearchParams({ market });
        if (sport !== 'ALL') {
          params.set('sport', sport);
        }
        const [sigResp, clvResp] = await Promise.all([
          fetch(`${API_BASE}/api/signals/active?${params.toString()}`),
          fetch(`${API_BASE}/api/validation/clv`),
        ]);
        const sigIsJson = (sigResp.headers.get('content-type') ?? '').includes('application/json');
        const clvIsJson = (clvResp.headers.get('content-type') ?? '').includes('application/json');
        if (!sigResp.ok || !clvResp.ok || !sigIsJson || !clvIsJson) {
          await loadStatic();
          return;
        }
        const [sigJson, clvJson]: [ActiveSignalsResponse, ClvValidationResponse] =
          await Promise.all([sigResp.json(), clvResp.json()]);
        setActiveData(sigJson);
        setClvData(clvJson);
        setStaticMode(false);
        setLastUpdatedAt(new Date().toISOString());
      } catch (err) {
        try {
          await loadStatic();
        } catch {
          setSyncFailed(true);
          setError(
            err instanceof Error
              ? err.message
              : 'Error al consultar la API local de SQLite WAL'
          );
        }
      } finally {
        setLoading(false);
      }
    },
    []
  );

  const handleLiveSync = useCallback(async () => {
    if (syncing) return;
    setSyncing(true);
    setSyncFailed(false);
    setError(null);

    if (staticMode) {
      clearStaticHistoryCache();
      setSyncStatusText('Conectando con servidor...');
      try {
        type RefreshPayload = {
          status?: string;
          previous_exported_at?: string | null;
          wake_url?: string;
        };

        const callLiveRefresh = async (): Promise<{
          resp: Response;
          payload: RefreshPayload | null;
        }> => {
          const resp = await fetch('/api/live-refresh', { method: 'POST' });
          const isJson = (resp.headers.get('content-type') ?? '').includes('application/json');
          const payload = isJson ? ((await resp.json()) as RefreshPayload) : null;
          return { resp, payload };
        };

        let { resp: refreshResp, payload } = await callLiveRefresh();

        // Fallback if Render Free ever spun down: Cloudflare Workers subrequests get 502 from
        // sleeping *.onrender.com services, whereas a direct browser GET /api/health wakes it up.
        if (
          !refreshResp.ok &&
          refreshResp.status !== 202 &&
          payload?.wake_url
        ) {
          setSyncStatusText('Despertando servidor (~35 s)...');
          try {
            await fetch(payload.wake_url, {
              method: 'GET',
              mode: 'no-cors',
              cache: 'no-store',
            });
          } catch {
            // Even if network/abort happens mid-spinup, Render is already booting
          }

          for (let wakeRetry = 0; wakeRetry < 5; wakeRetry += 1) {
            ({ resp: refreshResp, payload } = await callLiveRefresh());
            if (refreshResp.ok || refreshResp.status === 202) {
              break;
            }
            if (wakeRetry < 4) {
              await new Promise((resolve) => setTimeout(resolve, 6000));
            }
          }
        }

        if (!refreshResp.ok && refreshResp.status !== 202) {
          setSyncFailed(true);
          await fetchDashboard(sportFilter, marketFilter, true);
          setError('No se pudo conectar con el servidor de actualización. Intenta de nuevo en unos segundos');
          return;
        }

        if (refreshResp.status === 202 || payload?.status === 'started') {
          const prevExportedAt = payload?.previous_exported_at ?? lastUpdatedAt;
          setSyncStatusText('Sincronizando datos...');
          let updated = false;
          for (let attempt = 0; attempt < 25; attempt += 1) {
            await new Promise((resolve) => setTimeout(resolve, 4000));
            try {
              const metaResp = await fetch(`/data/meta.json?t=${Date.now()}`, {
                cache: 'no-store',
              });
              if (metaResp.ok) {
                const meta = (await metaResp.json()) as { exported_at?: string };
                if (meta.exported_at && meta.exported_at !== prevExportedAt) {
                  updated = true;
                  break;
                }
              }
            } catch {
              // Keep polling while Render finishes pushing snapshots to KV
            }
          }
          await fetchDashboard(sportFilter, marketFilter, true);
          if (!updated) {
            setSyncFailed(true);
            setError('La actualización tardó más de lo normal; recarga en unos segundos para ver los datos nuevos');
          } else {
            setSyncFailed(false);
          }
          return;
        }

        setSyncFailed(false);
        await fetchDashboard(sportFilter, marketFilter, true);
      } catch {
        setSyncFailed(true);
        try {
          await fetchDashboard(sportFilter, marketFilter, true);
        } catch {
          // Handled in fetchDashboard
        }
        setError('No se pudo conectar con el servidor de actualización. Intenta de nuevo en unos segundos');
      } finally {
        setSyncing(false);
        setSyncStatusText(null);
      }
      return;
    }

    try {
      const resp = await fetch(`${API_BASE}/api/sync`, { method: 'POST' });
      if (!resp.ok) {
        throw new Error('Error al ejecutar sincronización en vivo (/api/sync)');
      }
      await resp.json();
      setSyncFailed(false);
      await fetchDashboard(sportFilter, marketFilter);
    } catch (err) {
      setSyncFailed(true);
      setError(
        err instanceof Error ? err.message : 'No se pudo sincronizar en vivo'
      );
    } finally {
      setSyncing(false);
      setSyncStatusText(null);
    }
  }, [fetchDashboard, lastUpdatedAt, marketFilter, sportFilter, staticMode, syncing]);

  useEffect(() => {
    fetchDashboard(sportFilter, marketFilter);
  }, [sportFilter, marketFilter, fetchDashboard]);

  const refreshButtonLabel = syncing ? 'Actualizando...' : 'Actualizar datos';
  const refreshButtonShortLabel = syncing ? 'Cargando...' : 'Actualizar';
  const freshness = getFreshnessStatus(lastUpdatedAt, nowMs, syncFailed || Boolean(error));
  const freshnessChipClass =
    freshness.tone === 'fresh'
      ? 'border-teal-400/45 bg-teal-500/14 text-teal-300'
      : freshness.tone === 'stale'
        ? 'border-amber-300/40 bg-amber-400/12 text-amber-200'
        : 'border-rose-400/45 bg-rose-500/14 text-rose-200';
  const freshnessDotClass =
    freshness.tone === 'fresh'
      ? 'bg-teal-400'
      : freshness.tone === 'stale'
        ? 'bg-amber-300'
        : 'bg-rose-400';

  return (
    <MotionConfig reducedMotion="user">
      <div className="relative min-h-dvh text-[#F3F4F6]">
        <a
          href="#main-content"
          className="visually-hidden fixed top-4 left-4 z-50 rounded-xl bg-[#C8F135] px-4 py-2 text-sm font-bold text-[#090A0D]"
        >
          Ir al contenido principal
        </a>

        <AmbientGrid paused={bgPaused} />

        {/* Slim Non-Sticky Top Bar (on mobile ONLY the filter bar below is sticky) */}
        <header className="border-b border-white/[0.08] bg-[#090A0D]/85 pt-[env(safe-area-inset-top,0px)]">
          <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 sm:px-8 sm:py-3">
            <div className="flex items-center gap-2.5">
              <div
                aria-hidden="true"
                className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-[#C8F135]/40 bg-[#C8F135]/10"
              >
                <Zap className="h-4 w-4 text-[#C8F135]" />
              </div>
              <div>
                <h1 className="text-base font-bold tracking-tight text-[#F3F4F6] sm:text-lg">
                  EDGE<span className="text-[#C8F135]">.</span>QUANT
                </h1>
                <p className="hidden text-xs text-[#9CA3AF] sm:block">
                  Señales NFL y NBA con auditoría CLV
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {/* Freshness status chip: green <= 75 min (1.25x 60m cron), amber <= 120 min, red > 120 min or error */}
              <span
                role="status"
                aria-live="polite"
                className={`mono-nums inline-flex min-h-[36px] items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium ${freshnessChipClass}`}
              >
                <span className={`h-2 w-2 shrink-0 rounded-full ${freshnessDotClass}`} aria-hidden="true" />
                <span>{syncing ? (syncStatusText ?? 'Actualizando...') : freshness.label}</span>
              </span>

              {trackedPicks.length > 0 && (
                <a
                  href="#mis-picks-section"
                  className="mono-nums hidden min-h-[44px] items-center gap-1.5 rounded-full border border-[#C8F135]/40 bg-[#C8F135]/12 px-3.5 text-xs font-semibold text-[#C8F135] transition-colors hover:bg-[#C8F135]/20 md:inline-flex"
                >
                  <Bookmark className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Mis picks ({trackedPicks.length})</span>
                </a>
              )}

              <button
                type="button"
                onClick={handleLiveSync}
                disabled={syncing}
                aria-label={refreshButtonLabel}
                className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/[0.14] bg-[#12141A] px-3.5 text-xs font-medium text-[#F3F4F6] transition-colors hover:border-[#C8F135]/50 hover:text-[#C8F135] disabled:cursor-wait disabled:opacity-70 sm:px-4"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 shrink-0 ${syncing || loading ? 'animate-spin text-[#C8F135]' : ''}`}
                  aria-hidden="true"
                />
                <span className="sm:hidden">{refreshButtonShortLabel}</span>
                <span className="hidden sm:inline">{refreshButtonLabel}</span>
              </button>
            </div>
          </div>
        </header>

        {/* Main Dashboard (Mobile & Desktop unified scannable order) */}
        <main id="main-content" tabIndex={-1} className="mx-auto max-w-7xl px-3.5 pb-16 sm:px-8 sm:pb-20">
          {error && (
            <div
              role="alert"
              className="mt-4 rounded-2xl border border-rose-400/35 bg-rose-500/12 px-4 py-3 text-sm text-rose-200"
            >
              <strong>Aviso de sincronización:</strong> {error}.
            </div>
          )}

          {/* 1. First-visit banner -> 1-line KPI bar -> Pick destacado */}
          <HeroMetrics
            clv={clvData}
            active={activeData}
            sportFilter={sportFilter}
            nowMs={nowMs}
            trackedIds={trackedIds}
            onToggleTrack={handleToggleTrack}
          />

          {/* 2. Sticky Filter Bar (ONLY sticky element on mobile) */}
          <div
            ref={stickyBarRef}
            className="sticky top-0 z-30 -mx-3.5 border-y border-white/[0.08] bg-[#090A0D]/92 px-3.5 pt-[max(0.625rem,env(safe-area-inset-top,0px))] pb-2.5 backdrop-blur-md sm:-mx-8 sm:px-8"
          >
            <nav
              aria-label="Filtros de mercado y liga"
              className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2"
            >
              <div className="flex flex-wrap items-center gap-2">
                <div
                  role="tablist"
                  aria-label="Seleccionar mercado"
                  className="relative inline-flex rounded-full border border-white/[0.10] bg-[#12141A] p-0.5 sm:p-1"
                >
                  {MARKET_TABS.map((tab) => {
                    const isActive = marketFilter === tab.id;
                    return (
                      <button
                        key={tab.id}
                        type="button"
                        role="tab"
                        aria-selected={isActive}
                        onClick={() => setMarketFilter(tab.id)}
                        className={`relative z-10 inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-full px-3.5 text-xs font-semibold transition-colors sm:px-4 ${
                          isActive ? 'text-[#090A0D]' : 'text-[#D1D5DB] hover:text-[#F3F4F6]'
                        }`}
                      >
                        {isActive && (
                          <motion.span
                            layoutId="marketFilterPill"
                            transition={prefersReducedMotion ? { duration: 0 } : SPRING}
                            className="absolute inset-0 -z-10 rounded-full bg-[#C8F135]"
                          />
                        )}
                        <span className="sm:hidden">{tab.shortLabel}</span>
                        <span className="hidden sm:inline">{tab.label}</span>
                      </button>
                    );
                  })}
                </div>

                <div
                  role="tablist"
                  aria-label="Seleccionar liga"
                  className="relative inline-flex rounded-full border border-white/[0.10] bg-[#12141A] p-0.5 sm:p-1"
                >
                  {SPORT_TABS.map((tab) => {
                    const isActive = sportFilter === tab.id;
                    return (
                      <button
                        key={tab.id}
                        type="button"
                        role="tab"
                        aria-selected={isActive}
                        onClick={() => setSportFilter(tab.id)}
                        className={`relative z-10 inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-full px-3.5 text-xs font-semibold transition-colors sm:px-4 ${
                          isActive ? 'text-[#090A0D]' : 'text-[#D1D5DB] hover:text-[#F3F4F6]'
                        }`}
                      >
                        {isActive && (
                          <motion.span
                            layoutId="sportFilterPill"
                            transition={prefersReducedMotion ? { duration: 0 } : SPRING}
                            className="absolute inset-0 -z-10 rounded-full bg-[#C8F135]"
                          />
                        )}
                        <span className="sm:hidden">{tab.shortLabel}</span>
                        <span className="hidden sm:inline">{tab.label}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {activeData && (
                <div className="mono-nums hidden items-center gap-2 text-xs text-[#9CA3AF] sm:inline-flex">
                  <span className="font-bold text-teal-300">Pick {activeData.summary.pick_count}</span>
                  <span aria-hidden="true">·</span>
                  <span className="font-semibold text-amber-200">Valor {activeData.summary.maybe_count}</span>
                  <span aria-hidden="true">·</span>
                  <span>Skip {activeData.summary.skip_count}</span>
                </div>
              )}
            </nav>
          </div>

          {/* 3. Compact Signals List (PICK -> VALOR -> collapsed SKIP) */}
          <section aria-labelledby="active-signals-heading" className="mt-4 sm:mt-6">
            <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
              <div>
                <p className="mono-nums text-xs font-semibold tracking-[0.14em] text-[#9CA3AF] uppercase">
                  Señales de hoy
                </p>
                <h2
                  id="active-signals-heading"
                  className="mt-0.5 text-xl font-bold tracking-tight text-[#F3F4F6] sm:text-2xl"
                >
                  {marketFilter === 'totals' ? 'Totales (Over / Under)' : 'Spreads activos'}
                  {sportFilter !== 'ALL' ? ` · ${sportFilter}` : ''}
                </h2>
              </div>
              {activeData && (
                <p className="mono-nums text-xs text-[#9CA3AF] sm:hidden">
                  <strong className="text-teal-300">Pick {activeData.summary.pick_count}</strong> ·{' '}
                  <strong className="text-amber-200">Valor {activeData.summary.maybe_count}</strong> ·{' '}
                  Skip {activeData.summary.skip_count}
                </p>
              )}
            </div>

            {loading && !activeData ? (
              <div className="space-y-3">
                {[1, 2, 3].map((n) => (
                  <div
                    key={n}
                    className="elevated-card h-24 animate-pulse rounded-2xl p-4"
                  />
                ))}
              </div>
            ) : activeData && activeData.signals.length > 0 ? (
              <SignalsList
                signals={activeData.signals}
                apiBaseUrl={API_BASE}
                staticMode={staticMode}
                nowMs={nowMs}
                lastUpdatedAt={lastUpdatedAt}
                trackedIds={trackedIds}
                onToggleTrack={handleToggleTrack}
              />
            ) : (
              <div className="elevated-card rounded-2xl p-8 text-center text-sm text-[#D1D5DB]">
                No hay partidos programados con datos activos para el filtro seleccionado.
              </div>
            )}
          </section>

          {/* 4. Mis picks (Followed picks + editable MXN bankroll) */}
          <MyPicksSection
            picks={trackedPicks}
            bankroll={bankroll}
            nowMs={nowMs}
            onChangeBankroll={handleChangeBankroll}
            onRemovePick={handleRemoveTracked}
            onClearAll={handleClearTracked}
          />

          {/* 5. Post-Game CLV Audit + Cumulative CLV SVG Chart */}
          <ClvAuditSection clvData={clvData} sportFilter={sportFilter} />

          {/* 6. Collapsed "¿Cómo funciona?" section at bottom */}
          <HowItWorksSection clv={clvData} sportFilter={sportFilter} />
        </main>

        <footer className="border-t border-white/[0.08] pt-8 pb-[calc(5.25rem+env(safe-area-inset-bottom,0px))] text-center text-xs text-[#9CA3AF] md:pb-8">
          <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-center gap-4 px-3.5 sm:justify-between sm:px-8">
            <p className="mono-nums">
              EDGE.QUANT · Señales NFL y NBA con auditoría CLV
            </p>
            {!prefersReducedMotion && (
              <button
                type="button"
                onClick={() => setBgPaused((p) => !p)}
                className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/[0.12] bg-[#12141A] px-3.5 text-xs font-medium text-[#D1D5DB] transition-colors hover:border-white/25 hover:text-[#F3F4F6]"
              >
                {bgPaused ? (
                  <>
                    <Play className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Activar fondo animado</span>
                  </>
                ) : (
                  <>
                    <Pause className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Pausar fondo animado</span>
                  </>
                )}
              </button>
            )}
          </div>
        </footer>

        {/* Mobile-only fixed bottom navigation bar (3 section anchors, >= 44px touch targets) */}
        <nav
          aria-label="Navegación rápida móvil"
          className="fixed inset-x-0 bottom-0 z-40 border-t border-white/[0.10] bg-[#090A0D]/95 pb-[env(safe-area-inset-bottom,0px)] backdrop-blur-md md:hidden"
        >
          <div className="mx-auto grid max-w-md grid-cols-3">
            <a
              href="#active-signals-heading"
              className="flex min-h-[52px] flex-col items-center justify-center gap-0.5 text-xs font-medium text-[#E5E7EB] transition-colors hover:text-[#C8F135]"
            >
              <Zap className="h-4 w-4 text-[#C8F135]" aria-hidden="true" />
              <span>Señales</span>
            </a>
            <a
              href="#mis-picks-section"
              className="flex min-h-[52px] flex-col items-center justify-center gap-0.5 text-xs font-medium text-[#E5E7EB] transition-colors hover:text-[#C8F135]"
            >
              <span className="relative inline-flex items-center">
                <Bookmark className="h-4 w-4" aria-hidden="true" />
                {trackedPicks.length > 0 && (
                  <span className="mono-nums -top-1.5 -right-3 absolute rounded-full bg-[#C8F135] px-1.5 text-[10px] leading-tight font-bold text-[#090A0D]">
                    {trackedPicks.length}
                  </span>
                )}
              </span>
              <span>Mis picks</span>
            </a>
            <a
              href="#clv-audit-heading"
              className="flex min-h-[52px] flex-col items-center justify-center gap-0.5 text-xs font-medium text-[#E5E7EB] transition-colors hover:text-[#C8F135]"
            >
              <BarChart3 className="h-4 w-4" aria-hidden="true" />
              <span>Auditoría</span>
            </a>
          </div>
        </nav>
      </div>
    </MotionConfig>
  );
}
