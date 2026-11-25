import { useCallback, useEffect, useRef, useState } from 'react';
import { MotionConfig, motion, useReducedMotion } from 'framer-motion';
import {
  Flame,
  LayoutGrid,
  Pause,
  Play,
  RefreshCw,
  Rows3,
  Zap,
} from 'lucide-react';
import { AmbientGrid } from './components/AmbientGrid';
import { ClvAuditSection } from './components/ClvAuditSection';
import { HeroMetrics } from './components/HeroMetrics';
import { SignalCard } from './components/SignalCard';
import type {
  ActiveSignalsResponse,
  ClvValidationResponse,
  MarketFilter,
  SportFilter,
} from './types';
import { clearStaticHistoryCache, fetchStaticDashboard } from './utils/staticFallback';
import { useMinuteClock } from './utils/timeFormat';

const API_BASE = import.meta.env.VITE_API_URL ?? '';
const FORCE_STATIC = import.meta.env.VITE_STATIC_MODE === 'true';
const SPRING = { type: 'spring' as const, stiffness: 300, damping: 30 };

function formatSnapshotTime(iso: string | null): string {
  if (!iso) return 'reciente';
  try {
    return new Date(iso).toLocaleString('es-MX', {
      day: '2-digit',
      month: 'short',
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
    });
  } catch {
    return iso;
  }
}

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
  const [layoutMode, setLayoutMode] = useState<'horizontal' | 'grid'>(() => {
    if (typeof window === 'undefined') return 'horizontal';
    const saved = window.localStorage.getItem('sports_mvp_layout');
    return saved === 'grid' ? 'grid' : 'horizontal';
  });
  const [activeData, setActiveData] = useState<ActiveSignalsResponse | null>(null);
  const [clvData, setClvData] = useState<ClvValidationResponse | null>(null);
  const [staticMode, setStaticMode] = useState<boolean>(FORCE_STATIC);
  const [loading, setLoading] = useState(true);
  const [syncing, setSyncing] = useState(false);
  const [syncNotice, setSyncNotice] = useState<string | null>(null);
  const [lastUpdatedAt, setLastUpdatedAt] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [bgPaused, setBgPaused] = useState(false);
  const prefersReducedMotion = useReducedMotion();
  const nowMs = useMinuteClock();
  const headerRef = useRef<HTMLElement>(null);

  // Fallback for hiding the sticky header on scroll-down where CSS scroll-state queries aren't supported (Safari/Firefox)
  useEffect(() => {
    if (typeof window === 'undefined' || typeof CSS === 'undefined') return;
    if (CSS.supports('container-type', 'scroll-state')) return;
    const bar = headerRef.current;
    if (!bar) return;

    let lastY = window.scrollY;
    const onScroll = () => {
      const maxScroll = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
      const y = Math.max(0, Math.min(window.scrollY, maxScroll));
      if (y === lastY) return;
      bar.classList.toggle('is-hidden', y > lastY && y > bar.offsetHeight);
      lastY = y;
    };

    window.addEventListener('scroll', onScroll, { passive: true });
    return () => {
      window.removeEventListener('scroll', onScroll);
      bar.classList.remove('is-hidden');
    };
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
        setSyncNotice(
          `Actualización automática cada hora · Última sincronización: ${formatSnapshotTime(res.exportedAt)}`
        );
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
    setError(null);

    if (staticMode) {
      clearStaticHistoryCache();
      setSyncNotice('Actualizando cuotas, splits y lesiones en la nube...');
      try {
        try {
          const refreshResp = await fetch('/api/live-refresh', { method: 'POST' });
          const isJson = (refreshResp.headers.get('content-type') ?? '').includes('application/json');
          if (refreshResp.ok && isJson) {
            const payload = (await refreshResp.json()) as { status?: string };
            if (payload.status === 'cooldown') {
              await fetchDashboard(sportFilter, marketFilter, true);
              setSyncNotice((prev) =>
                prev ? `${prev} (ya actualizado recientemente)` : 'Datos actualizados recientemente'
              );
              return;
            }
          }
        } catch {
          // Graceful fallback to reloading latest KV / static snapshot
        }
        await fetchDashboard(sportFilter, marketFilter, true);
      } finally {
        setSyncing(false);
      }
      return;
    }

    setSyncNotice('Descargando cuotas, splits (spreads + O/U) y lesiones en vivo...');
    try {
      const resp = await fetch(`${API_BASE}/api/sync`, { method: 'POST' });
      if (!resp.ok) {
        throw new Error('Error al ejecutar sincronización en vivo (/api/sync)');
      }
      const res = await resp.json();
      await fetchDashboard(sportFilter, marketFilter);
      const timeLabel = new Date().toLocaleTimeString('es-MX', {
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
        hour12: false,
      });
      const injTotal = (res.injuries?.NFL ?? 0) + (res.injuries?.NBA ?? 0);
      const splitsTotal = (res.splits?.NFL ?? 0) + (res.splits?.NBA ?? 0);
      setSyncNotice(
        `Sincronizado ${timeLabel} · ${splitsTotal} splits · ${injTotal} reportes de lesión`
      );
    } catch (err) {
      setSyncNotice(null);
      setError(
        err instanceof Error ? err.message : 'No se pudo sincronizar en vivo'
      );
    } finally {
      setSyncing(false);
    }
  }, [fetchDashboard, marketFilter, sportFilter, staticMode, syncing]);

  useEffect(() => {
    fetchDashboard(sportFilter, marketFilter);
  }, [sportFilter, marketFilter, fetchDashboard]);

  const handleLayoutChange = (mode: 'horizontal' | 'grid') => {
    setLayoutMode(mode);
    try {
      window.localStorage.setItem('sports_mvp_layout', mode);
    } catch {
      // Ignore storage write errors in restricted browsing modes
    }
  };

  const refreshButtonLabel = syncing ? 'Actualizando...' : 'Actualizar en vivo';

  const refreshButtonShortLabel = syncing ? 'Cargando...' : 'Actualizar';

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

        {/* Compact Glass Header: hides while scrolling down and returns on scroll up */}
        <header
          ref={headerRef}
          className="top-bar border-b border-white/[0.07] bg-[#090A0D]/80 backdrop-blur-md"
        >
          <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-x-3 gap-y-2 px-3.5 py-2 sm:px-8 sm:py-3.5">
            <div className="flex w-full items-center justify-between gap-2 lg:w-auto">
              <div className="flex items-center gap-2.5 sm:gap-3">
                <div
                  aria-hidden="true"
                  className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-[#C8F135]/35 bg-[#C8F135]/10 sm:h-9 sm:w-9"
                >
                  <Zap className="h-4 w-4 text-[#C8F135]" />
                </div>
                <div>
                  <h1 className="text-base font-bold tracking-tight text-[#F3F4F6] sm:text-lg">
                    EDGE<span className="text-[#C8F135]">.</span>QUANT
                  </h1>
                  <p className="mono-nums hidden text-[11px] text-[#9CA3AF] sm:block">
                    NFL &amp; NBA · LÍNEA REAL + RLM + CLV
                  </p>
                </div>
              </div>

              <button
                type="button"
                onClick={handleLiveSync}
                disabled={syncing}
                aria-label={refreshButtonLabel}
                className="inline-flex min-h-[38px] items-center gap-1.5 rounded-full border border-white/[0.10] bg-[#12141A] px-3 text-xs font-medium text-[#F3F4F6] transition-colors hover:border-[#C8F135]/40 hover:text-[#C8F135] disabled:cursor-wait disabled:opacity-70 lg:hidden"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 shrink-0 ${syncing || loading ? 'animate-spin text-[#C8F135]' : ''}`}
                  aria-hidden="true"
                />
                <span className="sm:hidden">{refreshButtonShortLabel}</span>
                <span className="hidden sm:inline">{refreshButtonLabel}</span>
              </button>
            </div>

            {/* Spring Segmented Filters: Market (Spreads / Over-Under) + Sport (ALL / NFL / NBA) */}
            <nav
              aria-label="Filtros de mercado y deporte"
              className="flex w-full flex-wrap items-center justify-between gap-1.5 sm:justify-start sm:gap-2 lg:w-auto"
            >
              <div
                role="tablist"
                aria-label="Seleccionar mercado"
                className="relative inline-flex rounded-full border border-white/[0.08] bg-[#12141A] p-0.5 sm:p-1"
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
                      className={`relative z-10 min-h-[34px] rounded-full px-2.5 py-1 text-xs font-semibold tracking-wide transition-colors sm:px-3.5 sm:py-1.5 ${
                        isActive ? 'text-[#F3F4F6]' : 'text-[#9CA3AF] hover:text-[#F3F4F6]'
                      }`}
                    >
                      {isActive && (
                        <motion.span
                          layoutId="marketFilterPill"
                          transition={prefersReducedMotion ? { duration: 0 } : SPRING}
                          className="absolute inset-0 -z-10 rounded-full border border-[#8B5CF6]/50 bg-[#8B5CF6]/25"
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
                className="relative inline-flex rounded-full border border-white/[0.08] bg-[#12141A] p-0.5 sm:p-1"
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
                      className={`relative z-10 min-h-[34px] rounded-full px-2.5 py-1 text-xs font-semibold tracking-wide transition-colors sm:px-4 sm:py-1.5 ${
                        isActive ? 'text-[#090A0D]' : 'text-[#9CA3AF] hover:text-[#F3F4F6]'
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

              <button
                type="button"
                onClick={handleLiveSync}
                disabled={syncing}
                className="hidden min-h-[38px] items-center gap-2 rounded-full border border-white/[0.10] bg-[#12141A] px-4 text-xs font-medium text-[#F3F4F6] transition-colors hover:border-[#C8F135]/40 hover:text-[#C8F135] disabled:cursor-wait disabled:opacity-70 lg:inline-flex"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${syncing || loading ? 'animate-spin text-[#C8F135]' : ''}`}
                  aria-hidden="true"
                />
                <span>{refreshButtonLabel}</span>
              </button>
            </nav>
          </div>
        </header>

        {/* Non-sticky status strip so persistent top chrome stays compact on mobile */}
        {syncNotice && (
          <div
            role="status"
            aria-live="polite"
            className="border-b border-white/[0.05] bg-[#12141A]/75 px-3.5 py-1.5 text-center text-[11px] text-[#9CA3AF] sm:px-8"
          >
            <span className="mono-nums">{syncNotice}</span>
          </div>
        )}

        {/* Main Dashboard */}
        <main id="main-content" tabIndex={-1} className="mx-auto max-w-7xl px-3.5 pb-16 sm:px-8 sm:pb-20">
          {error && (
            <div
              role="alert"
              className="mt-6 rounded-2xl border border-amber-400/35 bg-amber-400/10 px-5 py-4 text-sm text-amber-200"
            >
              <strong>API desconectada:</strong> {error}. Ejecuta{' '}
              <code className="mono-nums rounded bg-black/40 px-1.5 py-0.5 text-xs">
                .venv/bin/python -m api.server
              </code>{' '}
              para iniciar el servidor FastAPI.
            </div>
          )}

          {/* Hero Expressive Typography KPIs */}
          <HeroMetrics clv={clvData} active={activeData} sportFilter={sportFilter} nowMs={nowMs} />

          {/* Active Signals Bento Grid */}
          <section aria-labelledby="active-signals-heading" className="mt-2">
            <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
              <div>
                <p className="mono-nums text-xs font-semibold tracking-[0.16em] text-[#9CA3AF] uppercase">
                  Radar de Mercado en Vivo
                </p>
                <h2
                  id="active-signals-heading"
                  className="mt-1 text-2xl font-bold tracking-tight text-[#F3F4F6] sm:text-3xl"
                >
                  {marketFilter === 'totals' ? 'Totales (Over / Under)' : 'Spreads Activos'}{' '}
                  {sportFilter !== 'ALL' ? `· ${sportFilter}` : ''}
                </h2>
              </div>

              <div className="mono-nums flex flex-wrap items-center gap-3 text-xs text-[#9CA3AF]">
                {activeData && (
                  <span className="inline-flex items-center gap-2 rounded-full border border-white/[0.08] bg-[#12141A] px-3 py-1">
                    <span className="font-bold text-[#C8F135]">PICK {activeData.summary.pick_count}</span>
                    <span className="text-white/20">·</span>
                    <span className="font-semibold text-amber-200">VALOR 0.5u {activeData.summary.maybe_count}</span>
                    <span className="text-white/20">·</span>
                    <span className="text-[#9CA3AF]">SKIP {activeData.summary.skip_count}</span>
                  </span>
                )}
                <span className="inline-flex items-center gap-1.5">
                  <Flame className="h-3.5 w-3.5 text-[#8B5CF6]" aria-hidden="true" />
                  Discrepancia Sharp Money
                </span>
                <div
                  role="group"
                  aria-label="Diseño de tarjetas"
                  className="hidden rounded-full border border-white/[0.08] bg-[#12141A] p-0.5 md:inline-flex"
                >
                  {(
                    [
                      { id: 'horizontal', label: 'Horizontal', Icon: Rows3 },
                      { id: 'grid', label: 'Cuadrícula', Icon: LayoutGrid },
                    ] as const
                  ).map(({ id, label, Icon }) => {
                    const active = layoutMode === id;
                    return (
                      <button
                        key={id}
                        type="button"
                        aria-pressed={active}
                        onClick={() => handleLayoutChange(id)}
                        className={`relative z-10 inline-flex min-h-[30px] items-center gap-1.5 rounded-full px-3 py-1 text-[11px] font-semibold transition-colors ${
                          active ? 'text-[#090A0D]' : 'text-[#9CA3AF] hover:text-[#F3F4F6]'
                        }`}
                      >
                        {active && (
                          <motion.span
                            layoutId="layoutModePill"
                            transition={prefersReducedMotion ? { duration: 0 } : SPRING}
                            className="absolute inset-0 -z-10 rounded-full bg-[#C8F135]"
                          />
                        )}
                        <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>{label}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            {loading && !activeData ? (
              <div
                className={
                  layoutMode === 'horizontal'
                    ? 'grid grid-cols-1 gap-5'
                    : 'grid grid-cols-1 gap-6 md:grid-cols-2 xl:grid-cols-3'
                }
              >
                {[1, 2, 3].map((n) => (
                  <div
                    key={n}
                    className={`elevated-card animate-pulse rounded-3xl p-6 ${
                      layoutMode === 'horizontal' ? 'h-56' : 'h-80'
                    }`}
                  />
                ))}
              </div>
            ) : activeData && activeData.signals.length > 0 ? (
              <motion.div
                key={`${layoutMode}-${marketFilter}-${sportFilter}`}
                initial="hidden"
                animate="visible"
                variants={{
                  hidden: {},
                  visible: {
                    transition: {
                      staggerChildren: prefersReducedMotion ? 0 : 0.05,
                    },
                  },
                }}
                className={
                  layoutMode === 'horizontal'
                    ? 'grid grid-cols-1 gap-5'
                    : 'grid grid-cols-1 gap-6 md:grid-cols-2 xl:grid-cols-3'
                }
              >
                {activeData.signals.map((sig) => (
                  <SignalCard
                    key={`${sig.market}-${sig.game_id}`}
                    signal={sig}
                    apiBaseUrl={API_BASE}
                    staticMode={staticMode}
                    nowMs={nowMs}
                    lastUpdatedAt={lastUpdatedAt}
                  />
                ))}
              </motion.div>
            ) : (
              <div className="elevated-card rounded-3xl p-10 text-center text-sm text-[#9CA3AF]">
                No hay partidos programados con snapshots activos para el filtro seleccionado.
              </div>
            )}
          </section>

          {/* Post-Game CLV Audit & Model Health Section */}
          <ClvAuditSection clvData={clvData} sportFilter={sportFilter} />
        </main>

        <footer className="border-t border-white/[0.06] pt-8 pb-[max(2rem,env(safe-area-inset-bottom,0px))] text-center text-xs text-[#6B7280]">
          <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-center gap-4 px-3.5 sm:justify-between sm:px-8">
            <p className="mono-nums">
              EDGE.QUANT · LÍNEA REAL + SHARP MONEY + RLM + AUDITORÍA CLV
            </p>
            {!prefersReducedMotion && (
              <button
                type="button"
                onClick={() => setBgPaused((p) => !p)}
                className="inline-flex min-h-[32px] items-center gap-1.5 rounded-full border border-white/[0.08] bg-[#12141A] px-3 py-1 text-[11px] font-medium text-[#9CA3AF] transition-colors hover:border-white/20 hover:text-[#F3F4F6]"
              >
                {bgPaused ? (
                  <>
                    <Play className="h-3 w-3" aria-hidden="true" />
                    <span>Reanudar fondo animado</span>
                  </>
                ) : (
                  <>
                    <Pause className="h-3 w-3" aria-hidden="true" />
                    <span>Pausar fondo animado</span>
                  </>
                )}
              </button>
            )}
          </div>
        </footer>
      </div>
    </MotionConfig>
  );
}
