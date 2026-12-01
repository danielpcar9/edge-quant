import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, MotionConfig, motion, useReducedMotion } from 'framer-motion';
import { BarChart3, Bookmark, Pause, Play, RefreshCw, Trophy, Zap } from 'lucide-react';
import { AmbientGrid } from './components/AmbientGrid';
import { BrandLockup } from './components/BrandMark';
import { ClvAuditSection } from './components/ClvAuditSection';
import { HeroMetrics, HowItWorksSection } from './components/HeroMetrics';
import { InstallAppButton } from './components/InstallAppButton';
import { MyPicksSection } from './components/MyPicksSection';
import { ProjectionsTable } from './components/ProjectionsTable';
import { QuinielaSection } from './components/QuinielaSection';
import { SignalsList } from './components/SignalsList';
import { ThemeToggle } from './components/ThemeToggle';
import type {
  ActiveSignal,
  ActiveSignalsResponse,
  BaseMarketFilter,
  ClvValidationResponse,
  MarketFilter,
  PeriodFilter,
  QuinielaResponse,
  SportFilter,
} from './types';
import {
  clearStaticHistoryCache,
  fetchAllMarketsSignals,
  fetchStaticDashboard,
} from './utils/staticFallback';
import {
  loadLadderState,
  reconcileLadderWithAudit,
  saveLadderState,
  type LadderState,
} from './utils/ladderChallenge';
import {
  formatDayPillLabel,
  getFreshnessStatus,
  getLocalDayKey,
  useMinuteClock,
} from './utils/timeFormat';
import {
  formatMxn,
  formatUnitsValue,
  loadBankrollConfig,
  loadTrackedPicks,
  pickStorageId,
  reconcileTrackedPicksWithAudit,
  saveBankrollConfig,
  saveTrackedPicks,
  signalToTrackedPick,
  type BankrollConfig,
  type TrackedPick,
} from './utils/trackedPicks';

type AppView = 'senales' | 'mispicks' | 'quiniela' | 'auditoria';

const API_BASE = import.meta.env.VITE_API_URL ?? '';
const FORCE_STATIC = import.meta.env.VITE_STATIC_MODE === 'true';
const SPRING = { type: 'spring' as const, stiffness: 300, damping: 30 };

const SPORT_TABS: { id: SportFilter; label: string; shortLabel: string }[] = [
  { id: 'ALL', label: 'Todos', shortLabel: 'Todo' },
  { id: 'NFL', label: 'NFL', shortLabel: 'NFL' },
  { id: 'NBA', label: 'NBA', shortLabel: 'NBA' },
  { id: 'NHL', label: 'NHL', shortLabel: 'NHL' },
];

const BASE_MARKET_TABS: { id: BaseMarketFilter; label: string; shortLabel: string }[] = [
  { id: 'moneyline', label: 'Moneyline', shortLabel: 'ML' },
  { id: 'spreads', label: 'Spreads', shortLabel: 'Spreads' },
  { id: 'totals', label: 'Over / Under', shortLabel: 'O/U' },
];

const PERIOD_TABS: { id: PeriodFilter; label: string; shortLabel: string }[] = [
  { id: 'full', label: 'Completo', shortLabel: 'Completo' },
  { id: '1h', label: '1H', shortLabel: '1H' },
];

function parseHashView(): AppView {
  if (typeof window === 'undefined') return 'senales';
  const hash = window.location.hash.toLowerCase();
  if (hash === '#mis-picks' || hash === '#mis-picks-section') return 'mispicks';
  if (hash === '#quiniela' || hash === '#noviquiniela') return 'quiniela';
  if (hash === '#auditoria' || hash === '#clv-audit-heading') return 'auditoria';
  return 'senales';
}

function viewToHash(view: AppView): string {
  if (view === 'mispicks') return '#mis-picks';
  if (view === 'quiniela') return '#quiniela';
  if (view === 'auditoria') return '#auditoria';
  return '#senales';
}

export default function App() {
  const [activeView, setActiveView] = useState<AppView>(() => parseHashView());
  const [boardMode, setBoardMode] = useState<'senales' | 'proyecciones'>('senales');
  const [sportFilter, setSportFilter] = useState<SportFilter>('ALL');
  const [baseMarket, setBaseMarket] = useState<BaseMarketFilter>('spreads');
  const [periodFilter, setPeriodFilter] = useState<PeriodFilter>('full');
  const canUseFirstHalf = baseMarket !== 'moneyline' && sportFilter !== 'NHL';
  const effectivePeriod: PeriodFilter = canUseFirstHalf ? periodFilter : 'full';
  const marketFilter: MarketFilter =
    baseMarket === 'moneyline'
      ? 'moneyline'
      : effectivePeriod === '1h'
        ? baseMarket === 'spreads'
          ? 'spreads_1h'
          : 'totals_1h'
        : baseMarket;
  const [daySelection, setDaySelection] = useState<'auto' | 'all' | string>('auto');
  const [activeData, setActiveData] = useState<ActiveSignalsResponse | null>(null);
  const [clvData, setClvData] = useState<ClvValidationResponse | null>(null);
  const [clv1hData, setClv1hData] = useState<ClvValidationResponse | null>(null);
  const [quinielaData, setQuinielaData] = useState<QuinielaResponse | null>(null);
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
  const [ladderState, setLadderState] = useState<LadderState>(() => loadLadderState());
  const [ladderSignals, setLadderSignals] = useState<ActiveSignal[]>([]);
  const [ladderSignalsLoading, setLadderSignalsLoading] = useState(false);
  const ladderLoadedRef = useRef(false);
  const [trackToast, setTrackToast] = useState<string | null>(null);
  const [toastNonce, setToastNonce] = useState(0);
  const [badgePulseNonce, setBadgePulseNonce] = useState(0);
  const [recentTrackedIds, setRecentTrackedIds] = useState<Set<string>>(() => new Set());
  const [newlySyncedPickIds, setNewlySyncedPickIds] = useState<Set<string>>(() => new Set());
  const trackToastTimerRef = useRef<number | null>(null);
  const seenPicksByMarketRef = useRef<Map<MarketFilter, Set<string>>>(new Map());
  const newlySyncedTimerRef = useRef<number | null>(null);

  const prefersReducedMotion = useReducedMotion();
  const nowMs = useMinuteClock();

  useEffect(() => {
    const onHashChange = () => {
      setActiveView(parseHashView());
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  const handleSelectView = useCallback(
    (nextView: AppView) => {
      setActiveView(nextView);
      const nextHash = viewToHash(nextView);
      if (typeof window !== 'undefined') {
        if (window.location.hash !== nextHash) {
          window.history.pushState(null, '', nextHash);
        }
        window.scrollTo({ top: 0, behavior: prefersReducedMotion ? 'auto' : 'smooth' });
      }
    },
    [prefersReducedMotion]
  );

  const trackedIds = useMemo(
    () => new Set(trackedPicks.map((p) => p.id)),
    [trackedPicks]
  );

  const showTrackToast = useCallback((msg: string) => {
    setTrackToast(msg);
    setToastNonce((n) => n + 1);
    if (typeof window !== 'undefined') {
      if (trackToastTimerRef.current !== null) {
        window.clearTimeout(trackToastTimerRef.current);
      }
      trackToastTimerRef.current = window.setTimeout(() => {
        setTrackToast(null);
        trackToastTimerRef.current = null;
      }, 4000);
    }
  }, []);

  useEffect(() => {
    return () => {
      if (trackToastTimerRef.current !== null) {
        window.clearTimeout(trackToastTimerRef.current);
      }
      if (newlySyncedTimerRef.current !== null) {
        window.clearTimeout(newlySyncedTimerRef.current);
      }
    };
  }, []);

  const handleAcknowledgeRecentPicks = useCallback(() => {
    setRecentTrackedIds((prev) => (prev.size === 0 ? prev : new Set()));
  }, []);

  const handleToggleTrack = useCallback(
    (signal: ActiveSignal) => {
      const id = pickStorageId(signal);
      const willRemove = trackedIds.has(id);
      if (willRemove) {
        setRecentTrackedIds((prev) => {
          if (!prev.has(id)) return prev;
          const next = new Set(prev);
          next.delete(id);
          return next;
        });
      } else {
        setBadgePulseNonce((n) => n + 1);
        setRecentTrackedIds((prev) => {
          const next = new Set(prev);
          next.add(id);
          return next;
        });
      }
      setTrackedPicks((prev) => {
        const exists = prev.some((p) => p.id === id);
        if (exists) {
          const next = prev.filter((p) => p.id !== id);
          saveTrackedPicks(next);
          showTrackToast(`Quitado de Mis picks: ${signal.recommended_side}`);
          return next;
        }
        const added = signalToTrackedPick(signal, bankroll, prev);
        const next = [added, ...prev];
        saveTrackedPicks(next);
        const mxnText = added.risk_mxn !== undefined ? ` (${formatMxn(added.risk_mxn)})` : '';
        showTrackToast(
          `Siguiendo ${added.recommended_side} · ${formatUnitsValue(added.stake_units)}${mxnText}`
        );
        return next;
      });
    },
    [bankroll, showTrackToast, trackedIds]
  );

  const handleUpdateTracked = useCallback((id: string, patch: Partial<TrackedPick>) => {
    setTrackedPicks((prev) => {
      const next = prev.map((p) => (p.id === id ? { ...p, ...patch } : p));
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
    setRecentTrackedIds(new Set());
  }, []);

  const handleChangeBankroll = useCallback((next: BankrollConfig) => {
    setBankroll(next);
    saveBankrollConfig(next);
  }, []);

  const handleChangeLadderState = useCallback((next: LadderState) => {
    setLadderState(next);
    saveLadderState(next);
  }, []);

  const loadLadderSignals = useCallback(
    async (bustCache = false) => {
      setLadderSignalsLoading(true);
      try {
        const all = await fetchAllMarketsSignals(FORCE_STATIC || staticMode, API_BASE, bustCache);
        setLadderSignals(all);
        ladderLoadedRef.current = true;
      } finally {
        setLadderSignalsLoading(false);
      }
    },
    [staticMode]
  );

  const handleOpenLadderTab = useCallback(() => {
    if (!ladderLoadedRef.current && !ladderSignalsLoading) {
      void loadLadderSignals(false);
    }
  }, [ladderSignalsLoading, loadLadderSignals]);

  const handleImportTrackedBackup = useCallback(
    (nextBankroll: BankrollConfig, nextPicks: TrackedPick[], nextLadder?: LadderState) => {
      setBankroll(nextBankroll);
      saveBankrollConfig(nextBankroll);
      setTrackedPicks(nextPicks);
      saveTrackedPicks(nextPicks);
      if (nextLadder) {
        setLadderState(nextLadder);
        saveLadderState(nextLadder);
      }
    },
    []
  );

  const syncAuditOutcomes = useCallback(
    (nextClv: ClvValidationResponse | null, nextClv1h: ClvValidationResponse | null) => {
      setTrackedPicks((prev) => {
        const { picks: reconciled, changed } = reconcileTrackedPicksWithAudit(
          prev,
          nextClv,
          nextClv1h
        );
        if (changed) {
          saveTrackedPicks(reconciled);
        }
        return reconciled;
      });
      setLadderState((prev) => {
        const { state: reconciled, changed } = reconcileLadderWithAudit(prev, nextClv, nextClv1h);
        if (changed) {
          saveLadderState(reconciled);
        }
        return reconciled;
      });
    },
    []
  );

  const fetchDashboard = useCallback(
    async (
      sport: SportFilter,
      market: MarketFilter,
      bustStaticCache = false,
      silent = false
    ) => {
      if (!silent) {
        setLoading(true);
        setError(null);
      }

      const loadStatic = async () => {
        const res = await fetchStaticDashboard(sport, market, bustStaticCache);
        setActiveData(res.active);
        setClvData(res.clv);
        setClv1hData(res.clv1h);
        syncAuditOutcomes(res.clv, res.clv1h);
        setQuinielaData(res.quiniela);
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
        const [sigResp, clvResp, clv1hResp, quinielaResp] = await Promise.all([
          fetch(`${API_BASE}/api/signals/active?${params.toString()}`),
          fetch(`${API_BASE}/api/validation/clv?market=spreads`),
          fetch(`${API_BASE}/api/validation/clv?market=spreads_1h`).catch(() => null),
          fetch(`${API_BASE}/api/quiniela/nfl`).catch(() => null),
        ]);
        const sigIsJson = (sigResp.headers.get('content-type') ?? '').includes('application/json');
        const clvIsJson = (clvResp.headers.get('content-type') ?? '').includes('application/json');
        if (!sigResp.ok || !clvResp.ok || !sigIsJson || !clvIsJson) {
          await loadStatic();
          return;
        }
        const clv1hOk =
          clv1hResp &&
          clv1hResp.ok &&
          (clv1hResp.headers.get('content-type') ?? '').includes('application/json');
        const quinielaOk =
          quinielaResp &&
          quinielaResp.ok &&
          (quinielaResp.headers.get('content-type') ?? '').includes('application/json');

        const [sigJson, clvJson, clv1hJson, quinielaJson]: [
          ActiveSignalsResponse,
          ClvValidationResponse,
          ClvValidationResponse | null,
          QuinielaResponse | null,
        ] = await Promise.all([
          sigResp.json(),
          clvResp.json(),
          clv1hOk ? clv1hResp.json() : Promise.resolve(null),
          quinielaOk ? quinielaResp.json() : Promise.resolve(null),
        ]);
        setActiveData(sigJson);
        setClvData(clvJson);
        setClv1hData(clv1hJson);
        syncAuditOutcomes(clvJson, clv1hJson);
        setQuinielaData(quinielaJson);
        setStaticMode(false);
        setLastUpdatedAt(new Date().toISOString());
      } catch (err) {
        try {
          await loadStatic();
        } catch {
          if (!silent) {
            setSyncFailed(true);
            setError(
              err instanceof Error
                ? err.message
                : 'Error al consultar la API local de SQLite WAL'
            );
          }
        }
      } finally {
        if (!silent) {
          setLoading(false);
        }
      }
    },
    [syncAuditOutcomes]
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
          void loadLadderSignals(true);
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
        void loadLadderSignals(true);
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
      void loadLadderSignals(true);
    } catch (err) {
      setSyncFailed(true);
      setError(
        err instanceof Error ? err.message : 'No se pudo sincronizar en vivo'
      );
    } finally {
      setSyncing(false);
      setSyncStatusText(null);
    }
  }, [fetchDashboard, lastUpdatedAt, loadLadderSignals, marketFilter, sportFilter, staticMode, syncing]);

  useEffect(() => {
    fetchDashboard(sportFilter, marketFilter);
  }, [sportFilter, marketFilter, fetchDashboard]);

  useEffect(() => {
    let cancelled = false;
    fetchAllMarketsSignals(FORCE_STATIC || staticMode, API_BASE, false)
      .then((all) => {
        if (!cancelled) {
          setLadderSignals(all);
          ladderLoadedRef.current = true;
        }
      })
      .catch(() => {
        // Fallback handled on demand
      });
    return () => {
      cancelled = true;
    };
  }, [staticMode]);

  const lastUpdatedAtRef = useRef<string | null>(null);
  const syncingRef = useRef<boolean>(false);
  const lastAutoCheckRef = useRef<number>(0);

  useEffect(() => {
    lastUpdatedAtRef.current = lastUpdatedAt;
  }, [lastUpdatedAt]);

  useEffect(() => {
    syncingRef.current = syncing;
  }, [syncing]);

  // Silent auto-refresh: checks lightweight /data/meta.json on tab return/focus and every 5 min
  // while visible, pulling fresh KV snapshots automatically when the cron publishes a new export.
  useEffect(() => {
    if (!staticMode) return;
    let cancelled = false;

    const checkForNewerSnapshot = async (force = false) => {
      if (cancelled || syncingRef.current) return;
      if (typeof document !== 'undefined' && document.visibilityState === 'hidden') return;
      const now = Date.now();
      if (!force && now - lastAutoCheckRef.current < 30_000) return;
      lastAutoCheckRef.current = now;

      try {
        const resp = await fetch(`/data/meta.json?t=${now}`, { cache: 'no-store' });
        if (!resp.ok || cancelled) return;
        const meta = (await resp.json()) as { exported_at?: unknown };
        const nextExportedAt = typeof meta.exported_at === 'string' ? meta.exported_at : null;
        if (nextExportedAt && nextExportedAt !== lastUpdatedAtRef.current) {
          clearStaticHistoryCache();
          await fetchDashboard(sportFilter, marketFilter, true, true);
          void loadLadderSignals(true);
        }
      } catch {
        // Ignore transient offline/network errors during silent background checks
      }
    };

    const onVisibilityOrFocus = () => {
      if (document.visibilityState === 'visible') {
        void checkForNewerSnapshot(false);
      }
    };

    document.addEventListener('visibilitychange', onVisibilityOrFocus);
    window.addEventListener('focus', onVisibilityOrFocus);
    const intervalId = window.setInterval(() => {
      void checkForNewerSnapshot(true);
    }, 5 * 60_000);

    return () => {
      cancelled = true;
      document.removeEventListener('visibilitychange', onVisibilityOrFocus);
      window.removeEventListener('focus', onVisibilityOrFocus);
      window.clearInterval(intervalId);
    };
  }, [staticMode, sportFilter, marketFilter, fetchDashboard, loadLadderSignals]);

  useEffect(() => {
    if (!activeData) return;
    const currentPickIds = activeData.signals
      .filter((s) => s.verdict === 'PICK' && !s.injury_shock)
      .map((s) => pickStorageId(s));
    const prevSet = seenPicksByMarketRef.current.get(marketFilter);
    seenPicksByMarketRef.current.set(marketFilter, new Set(currentPickIds));

    if (!prevSet) return;
    const added = currentPickIds.filter((id) => !prevSet.has(id));
    if (added.length > 0) {
      setNewlySyncedPickIds(new Set(added));
      if (newlySyncedTimerRef.current !== null) {
        window.clearTimeout(newlySyncedTimerRef.current);
      }
      newlySyncedTimerRef.current = window.setTimeout(() => {
        setNewlySyncedPickIds(new Set());
        newlySyncedTimerRef.current = null;
      }, 1200);
    }
  }, [activeData, marketFilter]);

  // Build chronological local-timezone day filter pills from current signals
  const dayOptions = useMemo(() => {
    const allSignals = activeData?.signals ?? [];
    const now = new Date(nowMs);
    const todayKey = getLocalDayKey(now);
    const tomorrow = new Date(now);
    tomorrow.setDate(tomorrow.getDate() + 1);
    const tomorrowKey = getLocalDayKey(tomorrow);

    const map = new Map<string, { key: string; date: Date; count: number; hasPick: boolean }>();
    for (const s of allSignals) {
      const dt = new Date(s.commence_time);
      if (Number.isNaN(dt.getTime())) continue;
      const key = getLocalDayKey(dt);
      const existing = map.get(key);
      if (existing) {
        existing.count += 1;
        if (s.verdict === 'PICK') existing.hasPick = true;
      } else {
        map.set(key, { key, date: dt, count: 1, hasPick: s.verdict === 'PICK' });
      }
    }

    return Array.from(map.values())
      .sort((a, b) => a.key.localeCompare(b.key))
      .map((entry) => {
        const labels = formatDayPillLabel(entry.key, entry.date, todayKey, tomorrowKey);
        return {
          key: entry.key,
          compactLabel: labels.compact,
          fullLabel: labels.full,
          count: entry.count,
          hasPick: entry.hasPick,
        };
      });
  }, [activeData, nowMs]);

  const todayKey = getLocalDayKey(new Date(nowMs));
  const hasTodayGames = dayOptions.some((d) => d.key === todayKey);
  const activeDayKey: string | null =
    daySelection === 'all'
      ? null
      : daySelection === 'auto'
        ? hasTodayGames
          ? todayKey
          : null
        : dayOptions.some((d) => d.key === daySelection)
          ? daySelection
          : hasTodayGames
            ? todayKey
            : null;

  const dayFilteredSignals = useMemo(() => {
    const allSignals = activeData?.signals ?? [];
    if (!activeDayKey) return allSignals;
    return allSignals.filter((s) => {
      const dt = new Date(s.commence_time);
      return !Number.isNaN(dt.getTime()) && getLocalDayKey(dt) === activeDayKey;
    });
  }, [activeData, activeDayKey]);

  const sportDayFilteredPool = useMemo(() => {
    const pool = ladderSignals.length > 0 ? ladderSignals : (activeData?.signals ?? []);
    return pool.filter((s) => {
      const is1H = s.market === 'spreads_1h' || s.market === 'totals_1h';
      if (effectivePeriod === '1h' ? !is1H : is1H) return false;
      if (sportFilter !== 'ALL' && s.sport !== sportFilter) return false;
      if (activeDayKey) {
        const dt = new Date(s.commence_time);
        if (Number.isNaN(dt.getTime()) || getLocalDayKey(dt) !== activeDayKey) {
          return false;
        }
      }
      return true;
    });
  }, [ladderSignals, activeData, effectivePeriod, sportFilter, activeDayKey]);

  const topFiveSignals = useMemo(() => {
    return sportDayFilteredPool
      .filter((s) => !s.injury_shock && (s.verdict === 'PICK' || s.verdict === 'MAYBE'))
      .sort((a, b) => {
        if (a.verdict !== b.verdict) return a.verdict === 'PICK' ? -1 : 1;
        if (a.confluence_score !== b.confluence_score) {
          return b.confluence_score - a.confluence_score;
        }
        if (Math.abs(b.ev_pct - a.ev_pct) > 1e-6) return b.ev_pct - a.ev_pct;
        return b.stat_edge - a.stat_edge;
      })
      .slice(0, 5);
  }, [sportDayFilteredPool]);

  const topTotalGamesCount = useMemo(
    () => new Set(sportDayFilteredPool.map((s) => s.game_id)).size,
    [sportDayFilteredPool]
  );
  const topPickCount = useMemo(
    () =>
      sportDayFilteredPool.filter((s) => !s.injury_shock && s.verdict === 'PICK')
        .length,
    [sportDayFilteredPool]
  );
  const topValueCount = useMemo(
    () =>
      sportDayFilteredPool.filter((s) => !s.injury_shock && s.verdict === 'MAYBE')
        .length,
    [sportDayFilteredPool]
  );

  const projectionSpreadSignals = useMemo(() => {
    const targetMarket = effectivePeriod === '1h' ? 'spreads_1h' : 'spreads';
    return sportDayFilteredPool.filter((s) => s.market === targetMarket);
  }, [sportDayFilteredPool, effectivePeriod]);

  const projectionTotalSignals = useMemo(() => {
    const targetMarket = effectivePeriod === '1h' ? 'totals_1h' : 'totals';
    return sportDayFilteredPool.filter((s) => s.market === targetMarket);
  }, [sportDayFilteredPool, effectivePeriod]);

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

  const navItems: { id: AppView; label: string; desktopLabel: string; badge?: number }[] = [
    { id: 'senales', label: 'Partidos', desktopLabel: 'Partidos' },
    {
      id: 'mispicks',
      label: 'Mis picks',
      desktopLabel: trackedPicks.length > 0 ? `Mis picks (${trackedPicks.length})` : 'Mis picks',
      badge: trackedPicks.length > 0 ? trackedPicks.length : undefined,
    },
    {
      id: 'quiniela',
      label: 'Quiniela',
      desktopLabel: 'Quiniela',
    },
    {
      id: 'auditoria',
      label: 'Auditoría',
      desktopLabel: 'Auditoría',
    },
  ];

  return (
    <MotionConfig reducedMotion="user">
      <div className="relative min-h-dvh text-[#F8FAFC]">
        <a
          href="#main-content"
          className="visually-hidden fixed top-4 left-4 z-50 rounded-xl bg-[#C8F135] px-4 py-2 text-sm font-bold text-[#080C18]"
        >
          Ir al contenido principal
        </a>

        <AmbientGrid paused={bgPaused} />

        {/* Slim Non-Sticky Top Bar with Primary 4-View Navigation on Desktop */}
        <header className="border-b border-white/[0.08] bg-[#080C18]/92 pt-[env(safe-area-inset-top,0px)]">
          <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 sm:px-8 sm:py-3">
            {/* Brand + Desktop Freshness */}
            <div className="flex items-center gap-2 sm:gap-2.5">
              <h1 className="m-0 text-[15px] font-bold tracking-tight text-[#F8FAFC] sm:text-lg">
                <button
                  type="button"
                  onClick={() => handleSelectView('senales')}
                  className="inline-flex min-h-[44px] items-center text-left"
                  aria-label="ODDSLOCK · Ir a Partidos"
                >
                  <BrandLockup />
                </button>
              </h1>

              <span
                role="status"
                aria-live="polite"
                title={freshness.label}
                className={`mono-nums hidden min-h-[32px] items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium lg:inline-flex ${freshnessChipClass}`}
              >
                <span className={`h-2 w-2 shrink-0 rounded-full ${freshnessDotClass}`} aria-hidden="true" />
                <span>{syncing ? (syncStatusText ?? 'Actualizando...') : freshness.shortLabel}</span>
              </span>
            </div>

            {/* Desktop Primary View Navigation (Clean white/navy active pill) */}
            <nav
              aria-label="Vistas principales"
              className="seg-tray hidden items-center rounded-full p-1 md:inline-flex"
            >
              {navItems.map((item) => {
                const isCurrent = activeView === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    aria-current={isCurrent ? 'page' : undefined}
                    onClick={() => handleSelectView(item.id)}
                    className={`mono-nums relative z-10 inline-flex min-h-[44px] items-center gap-1.5 rounded-full px-3.5 text-xs font-semibold transition-colors lg:px-4 ${
                      isCurrent ? 'seg-btn-active' : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
                    }`}
                  >
                    {isCurrent && (
                      <motion.span
                        layoutId="mainViewPill"
                        transition={prefersReducedMotion ? { duration: 0 } : SPRING}
                        className="seg-pill-active absolute inset-0 -z-10 rounded-full"
                      />
                    )}
                    {item.id === 'mispicks' && item.badge !== undefined ? (
                      <span>
                        Mis picks (
                        <motion.span
                          key={`desk-${item.badge}-${badgePulseNonce}`}
                          initial={
                            badgePulseNonce > 0 && !prefersReducedMotion
                              ? { scale: 0.72, opacity: 0.5 }
                              : false
                          }
                          animate={{ scale: 1, opacity: 1 }}
                          transition={
                            prefersReducedMotion
                              ? { duration: 0 }
                              : { type: 'spring', stiffness: 540, damping: 20 }
                          }
                          className="inline-block"
                        >
                          {item.badge}
                        </motion.span>
                        )
                      </span>
                    ) : (
                      <span>{item.desktopLabel}</span>
                    )}
                  </button>
                );
              })}
            </nav>

            {/* Right Actions: Mobile/Tablet Freshness + Install + Theme Toggle + Refresh */}
            <div className="flex flex-wrap items-center gap-1.5 sm:gap-2">
              <span
                role="status"
                aria-live="polite"
                title={freshness.label}
                className={`mono-nums inline-flex min-h-[34px] items-center gap-1.5 rounded-full border px-2 py-1 text-[11px] font-medium sm:min-h-[36px] sm:px-2.5 sm:text-xs lg:hidden ${freshnessChipClass}`}
              >
                <span className={`h-2 w-2 shrink-0 rounded-full ${freshnessDotClass}`} aria-hidden="true" />
                <span>{syncing ? (syncStatusText ?? 'Actualizando...') : freshness.shortLabel}</span>
              </span>

              <InstallAppButton />

              <ThemeToggle />

              <button
                type="button"
                onClick={handleLiveSync}
                disabled={syncing}
                aria-label={refreshButtonLabel}
                title={refreshButtonLabel}
                className="inline-flex h-[44px] min-w-[44px] items-center justify-center gap-1.5 rounded-full border border-white/[0.14] bg-[#12141A] px-2.5 text-xs font-medium text-[#F3F4F6] transition-colors hover:border-[#C8F135]/50 hover:text-[#C8F135] disabled:cursor-wait disabled:opacity-70 sm:px-3.5 xl:px-4"
              >
                <RefreshCw
                  className={`h-4 w-4 shrink-0 sm:h-3.5 sm:w-3.5 ${syncing || loading ? 'animate-spin text-[#C8F135]' : ''}`}
                  aria-hidden="true"
                />
                <span className="hidden sm:inline xl:hidden">{refreshButtonShortLabel}</span>
                <span className="hidden xl:inline">{refreshButtonLabel}</span>
              </button>
            </div>
          </div>
        </header>

        {/* Single Unified Sticky Filter Bar (ONLY in Partidos view; < 12% viewport height) */}
        {activeView === 'senales' && (
          <div className="sticky top-0 z-30 border-b border-white/[0.08] bg-[#080C18]/92 backdrop-blur-md">
            <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-3.5 py-2 sm:px-8">
              <div className="flex flex-wrap items-center gap-1.5 sm:gap-2">
                {boardMode === 'senales' && (
                  <div
                    role="group"
                    aria-label="Seleccionar mercado"
                    className="seg-tray relative inline-flex rounded-full p-0.5"
                  >
                    {BASE_MARKET_TABS.map((tab) => {
                      const isActive = baseMarket === tab.id;
                      return (
                        <button
                          key={tab.id}
                          type="button"
                          aria-pressed={isActive}
                          onClick={() => setBaseMarket(tab.id)}
                          className={`relative z-10 inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-full px-2.5 text-xs font-semibold transition-colors sm:px-3.5 ${
                            isActive ? 'seg-btn-active' : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
                          }`}
                        >
                          {isActive && (
                            <motion.span
                              layoutId="marketFilterPill"
                              transition={prefersReducedMotion ? { duration: 0 } : SPRING}
                              className="seg-pill-active absolute inset-0 -z-10 rounded-full"
                            />
                          )}
                          <span className="lg:hidden">{tab.shortLabel}</span>
                          <span className="hidden lg:inline">{tab.label}</span>
                        </button>
                      );
                    })}
                  </div>
                )}

                {canUseFirstHalf && (
                  <div
                    role="group"
                    aria-label="Seleccionar periodo"
                    className="seg-tray relative inline-flex rounded-full p-0.5"
                  >
                    {PERIOD_TABS.map((tab) => {
                      const isActive = effectivePeriod === tab.id;
                      return (
                        <button
                          key={tab.id}
                          type="button"
                          aria-pressed={isActive}
                          onClick={() => setPeriodFilter(tab.id)}
                          className={`mono-nums relative z-10 inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-full px-2.5 text-xs font-semibold transition-colors sm:px-3.5 ${
                            isActive ? 'seg-btn-active' : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
                          }`}
                        >
                          {isActive && (
                            <motion.span
                              layoutId="periodFilterPill"
                              transition={prefersReducedMotion ? { duration: 0 } : SPRING}
                              className="seg-pill-active absolute inset-0 -z-10 rounded-full"
                            />
                          )}
                          <span>{tab.label}</span>
                        </button>
                      );
                    })}
                  </div>
                )}

                <div
                  role="group"
                  aria-label="Seleccionar liga"
                  className="seg-tray relative inline-flex rounded-full p-0.5"
                >
                  {SPORT_TABS.map((tab) => {
                    const isActive = sportFilter === tab.id;
                    return (
                      <button
                        key={tab.id}
                        type="button"
                        aria-pressed={isActive}
                        onClick={() => setSportFilter(tab.id)}
                        className={`relative z-10 inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-full px-2.5 text-xs font-semibold transition-colors sm:px-3.5 ${
                          isActive ? 'seg-btn-active' : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
                        }`}
                      >
                        {isActive && (
                          <motion.span
                            layoutId="sportFilterPill"
                            transition={prefersReducedMotion ? { duration: 0 } : SPRING}
                            className="seg-pill-active absolute inset-0 -z-10 rounded-full"
                          />
                        )}
                        <span className="sm:hidden">{tab.shortLabel}</span>
                        <span className="hidden sm:inline">{tab.label}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Desktop inline Day Filter pills (same single row) */}
              {dayOptions.length > 1 ? (
                <div
                  role="group"
                  aria-label="Filtrar partidos por día"
                  className="hidden items-center gap-1 md:inline-flex"
                >
                  <button
                    type="button"
                    aria-pressed={activeDayKey === null}
                    onClick={() => setDaySelection('all')}
                    className={`mono-nums inline-flex min-h-[44px] items-center rounded-xl border px-3 text-xs font-semibold transition-colors ${
                      activeDayKey === null
                        ? 'seg-pill-active seg-btn-active border-transparent'
                        : 'border-white/[0.10] bg-[#10192E] text-[#CBD5E1] hover:border-white/25 hover:text-[#F8FAFC]'
                    }`}
                  >
                    Todos
                  </button>
                  {dayOptions.map((day) => {
                    const isDayActive = activeDayKey === day.key;
                    return (
                      <button
                        key={day.key}
                        type="button"
                        aria-pressed={isDayActive}
                        title={`${day.fullLabel} (${day.count})`}
                        onClick={() => setDaySelection(isDayActive ? 'all' : day.key)}
                        className={`mono-nums inline-flex min-h-[44px] items-center gap-1.5 rounded-xl border px-3 text-xs font-semibold transition-colors ${
                          isDayActive
                            ? 'seg-pill-active seg-btn-active border-transparent'
                            : 'border-white/[0.10] bg-[#10192E] text-[#CBD5E1] hover:border-white/25 hover:text-[#F8FAFC]'
                        }`}
                      >
                        {day.hasPick && (
                          <span
                            className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                              isDayActive ? 'bg-[#65A30D]' : 'bg-[#C8F135]'
                            }`}
                            aria-hidden="true"
                          />
                        )}
                        <span>{day.compactLabel}</span>
                        <span className={isDayActive ? 'opacity-75' : 'text-[#8B9BB8]'}>
                          ({day.count})
                        </span>
                      </button>
                    );
                  })}
                </div>
              ) : activeData ? (
                <div className="mono-nums hidden items-center gap-2 text-xs text-[#9CA3AF] md:inline-flex">
                  <span className="font-bold text-teal-300">
                    Pick {activeData.summary.pick_count}
                  </span>
                  <span aria-hidden="true">·</span>
                  <span className="font-semibold text-amber-200">
                    Valor {activeData.summary.maybe_count}
                  </span>
                  <span aria-hidden="true">·</span>
                  <span>Skip {activeData.summary.skip_count}</span>
                </div>
              ) : null}
            </div>
          </div>
        )}

        {/* Main Active View Content */}
        <main
          id="main-content"
          tabIndex={-1}
          className="mx-auto max-w-7xl px-3.5 pb-12 sm:px-8 sm:pb-16"
        >
          {error && (
            <div
              role="alert"
              className="mt-4 rounded-2xl border border-rose-400/35 bg-rose-500/12 px-4 py-3 text-sm text-rose-200"
            >
              <strong>Aviso de sincronización:</strong> {error}.
            </div>
          )}

          {/* VIEW 1: SEÑALES */}
          {activeView === 'senales' && (
            <>
              {/* Mobile-only swipeable Day filter strip (non-sticky so sticky chrome stays compact) */}
              {dayOptions.length > 1 && (
                <div className="mt-3 md:hidden">
                  <div
                    role="group"
                    aria-label="Filtrar partidos por día"
                    className="game-chips-scroller -mx-1 px-1 py-0.5"
                  >
                    <button
                      type="button"
                      aria-pressed={activeDayKey === null}
                      onClick={() => setDaySelection('all')}
                      className={`mono-nums inline-flex min-h-[44px] items-center rounded-xl border px-3.5 text-xs font-semibold transition-colors ${
                        activeDayKey === null
                          ? 'seg-pill-active seg-btn-active border-transparent'
                          : 'border-white/[0.10] bg-[#10192E] text-[#CBD5E1]'
                      }`}
                    >
                      Todos ({activeData?.signals.length ?? 0})
                    </button>
                    {dayOptions.map((day) => {
                      const isDayActive = activeDayKey === day.key;
                      return (
                        <button
                          key={day.key}
                          type="button"
                          aria-pressed={isDayActive}
                          onClick={(e) => {
                            setDaySelection(isDayActive ? 'all' : day.key);
                            e.currentTarget.scrollIntoView({ block: 'nearest', inline: 'nearest' });
                          }}
                          className={`mono-nums inline-flex min-h-[44px] items-center gap-1.5 rounded-xl border px-3.5 text-xs font-semibold transition-colors ${
                            isDayActive
                              ? 'seg-pill-active seg-btn-active border-transparent'
                              : 'border-white/[0.10] bg-[#10192E] text-[#CBD5E1]'
                          }`}
                        >
                          {day.hasPick && (
                            <span
                              className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                                isDayActive ? 'bg-[#65A30D]' : 'bg-[#C8F135]'
                              }`}
                              aria-hidden="true"
                            />
                          )}
                          <span>{day.fullLabel}</span>
                          <span className={isDayActive ? 'opacity-75' : 'text-[#8B9BB8]'}>
                            ({day.count})
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Slim KPI bar + Top 5 Horizontal Carousel */}
              <HeroMetrics
                clv={clvData}
                clv1h={clv1hData}
                periodFilter={effectivePeriod}
                marketFilter={marketFilter}
                topFiveSignals={topFiveSignals}
                totalGamesCount={topTotalGamesCount}
                pickCount={topPickCount}
                valueCount={topValueCount}
                sportFilter={sportFilter}
                nowMs={nowMs}
                lastUpdatedAt={lastUpdatedAt}
                apiBaseUrl={API_BASE}
                staticMode={staticMode}
                trackedIds={trackedIds}
                onToggleTrack={handleToggleTrack}
                onOpenAudit={() => handleSelectView('auditoria')}
              />

              {/* Board sub-tabs: Señales vs Proyecciones (Our vs Market) */}
              <section aria-label="Tablero de señales y proyecciones" className="mt-4 space-y-3 sm:mt-6">
                <div className="flex flex-wrap items-center justify-between gap-2.5">
                  <h2 className="font-display-condensed text-2xl font-extrabold text-[#F8FAFC] sm:text-3xl">
                    {boardMode === 'proyecciones' ? 'PROYECCIONES' : 'TABLERO DE SEÑALES'}
                  </h2>

                  <div
                    role="tablist"
                    aria-label="Modo del tablero"
                    className="seg-tray relative inline-flex rounded-full p-1"
                  >
                    {(
                      [
                        { id: 'senales', label: 'Señales' },
                        { id: 'proyecciones', label: 'Proyecciones' },
                      ] as const
                    ).map((tab) => {
                      const isActive = boardMode === tab.id;
                      return (
                        <button
                          key={tab.id}
                          type="button"
                          role="tab"
                          aria-selected={isActive}
                          onClick={() => setBoardMode(tab.id)}
                          className={`relative z-10 inline-flex min-h-[38px] items-center rounded-full px-3.5 text-xs font-bold transition-colors ${
                            isActive ? 'seg-btn-active' : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
                          }`}
                        >
                          {isActive && (
                            <motion.span
                              layoutId="boardModePill"
                              transition={prefersReducedMotion ? { duration: 0 } : SPRING}
                              className="seg-pill-active absolute inset-0 -z-10 rounded-full"
                            />
                          )}
                          <span>{tab.label}</span>
                        </button>
                      );
                    })}
                  </div>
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
                ) : boardMode === 'proyecciones' ? (
                  <ProjectionsTable
                    spreadSignals={projectionSpreadSignals}
                    totalSignals={projectionTotalSignals}
                    periodFilter={effectivePeriod}
                    nowMs={nowMs}
                    lastUpdatedAt={lastUpdatedAt}
                    apiBaseUrl={API_BASE}
                    staticMode={staticMode}
                    trackedIds={trackedIds}
                    onToggleTrack={handleToggleTrack}
                  />
                ) : activeData && dayFilteredSignals.length > 0 ? (
                  <SignalsList
                    signals={dayFilteredSignals}
                    excludeId={null}
                    newlySyncedPickIds={newlySyncedPickIds}
                    apiBaseUrl={API_BASE}
                    staticMode={staticMode}
                    nowMs={nowMs}
                    lastUpdatedAt={lastUpdatedAt}
                    trackedIds={trackedIds}
                    onToggleTrack={handleToggleTrack}
                  />
                ) : (
                  <div className="elevated-card rounded-2xl p-8 text-center text-sm text-[#CBD5E1]">
                    No hay partidos programados con datos activos para el filtro seleccionado.
                  </div>
                )}
              </section>
            </>
          )}

          {/* VIEW 2: MIS PICKS */}
          {activeView === 'mispicks' && (
            <MyPicksSection
              picks={trackedPicks}
              bankroll={bankroll}
              nowMs={nowMs}
              activeSignals={activeData?.signals ?? []}
              ladderState={ladderState}
              ladderSignals={ladderSignals}
              ladderSignalsLoading={ladderSignalsLoading}
              recentTrackedIds={recentTrackedIds}
              onAcknowledgeRecentPicks={handleAcknowledgeRecentPicks}
              onChangeBankroll={handleChangeBankroll}
              onUpdatePick={handleUpdateTracked}
              onRemovePick={handleRemoveTracked}
              onClearAll={handleClearTracked}
              onImportBackup={handleImportTrackedBackup}
              onChangeLadderState={handleChangeLadderState}
              onOpenLadderTab={handleOpenLadderTab}
              onRefreshLadderSignals={() => void loadLadderSignals(true)}
              onGoToSignals={() => handleSelectView('senales')}
            />
          )}

          {/* VIEW 3: QUINIELA NFL (NOVIQUINIELA) */}
          {activeView === 'quiniela' && (
            <QuinielaSection
              data={quinielaData}
              nowMs={nowMs}
              loading={loading}
            />
          )}

          {/* VIEW 4: AUDITORÍA + ¿CÓMO FUNCIONA? */}
          {activeView === 'auditoria' && (
            <>
              <ClvAuditSection
                clvData={clvData}
                clv1hData={clv1hData}
                sportFilter={sportFilter}
                initialMarket={baseMarket}
                initialPeriod={effectivePeriod}
              />
              <HowItWorksSection clv={clvData} sportFilter={sportFilter} />
            </>
          )}
        </main>

        <footer className="border-t border-white/[0.08] pt-6 pb-[calc(5.25rem+env(safe-area-inset-bottom,0px))] text-center text-xs text-[#9CA3AF] md:pb-8">
          <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-center gap-4 px-3.5 sm:justify-between sm:px-8">
            <p className="mono-nums">
              ODDSLOCK 利確 · Señales NFL, NBA y NHL con auditoría CLV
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

        {/* Instant follow/unfollow feedback toast */}
        <AnimatePresence>
          {trackToast && (
            <motion.div
              key="track-toast"
              role="status"
              aria-live="polite"
              initial={prefersReducedMotion ? false : { opacity: 0, y: 12, scale: 0.94 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={prefersReducedMotion ? { opacity: 0 } : { opacity: 0, y: 8, scale: 0.96 }}
              transition={
                prefersReducedMotion
                  ? { duration: 0 }
                  : { type: 'spring', stiffness: 520, damping: 28, mass: 0.7 }
              }
              className="fixed right-4 bottom-20 left-4 z-50 mx-auto flex max-w-md items-center justify-between gap-2 rounded-2xl border border-[#C8F135]/45 bg-[#12141A] px-3.5 py-2.5 text-xs shadow-lg md:bottom-5 md:left-auto"
            >
              <motion.span
                key={toastNonce}
                initial={prefersReducedMotion ? false : { opacity: 0.7, scale: 0.97 }}
                animate={{ opacity: 1, scale: 1 }}
                transition={prefersReducedMotion ? { duration: 0 } : { duration: 0.16 }}
                className="mono-nums font-semibold text-[#F3F4F6]"
              >
                {trackToast}
              </motion.span>
              {activeView !== 'mispicks' && (
                <button
                  type="button"
                  onClick={() => {
                    setTrackToast(null);
                    handleSelectView('mispicks');
                  }}
                  className="shrink-0 rounded-full bg-[#C8F135] px-2.5 py-1 text-[11px] font-bold text-[#090A0D]"
                >
                  Ver Mis picks
                </button>
              )}
            </motion.div>
          )}
        </AnimatePresence>

        {/* Mobile-only fixed bottom navigation bar (clean navy bar + lime active icon/text) */}
        <nav
          aria-label="Navegación principal móvil"
          className="fixed inset-x-0 bottom-0 z-40 border-t border-white/[0.10] bg-[#080C18]/96 pr-[env(safe-area-inset-right,0px)] pb-[env(safe-area-inset-bottom,0px)] pl-[env(safe-area-inset-left,0px)] backdrop-blur-md md:hidden"
        >
          <div className="mx-auto grid max-w-md grid-cols-4">
            {navItems.map((item) => {
              const isCurrent = activeView === item.id;
              const Icon =
                item.id === 'senales'
                  ? Zap
                  : item.id === 'mispicks'
                    ? Bookmark
                    : item.id === 'quiniela'
                      ? Trophy
                      : BarChart3;
              return (
                <button
                  key={item.id}
                  type="button"
                  aria-current={isCurrent ? 'page' : undefined}
                  onClick={() => handleSelectView(item.id)}
                  className={`relative flex min-h-[58px] flex-col items-center justify-center gap-1 pt-2 pb-1.5 text-[11px] transition-colors ${
                    isCurrent ? 'font-bold text-[#C8F135]' : 'font-medium text-[#8B9BB8] hover:text-[#F8FAFC]'
                  }`}
                >
                  {/* Non-color-alone top bar indicator for active view (WCAG 1.4.1) */}
                  {isCurrent && (
                    <span
                      aria-hidden="true"
                      className="absolute top-0 h-[2.5px] w-7 rounded-b-full bg-[#C8F135]"
                    />
                  )}
                  <span className="relative inline-flex items-center justify-center">
                    <Icon className="h-5 w-5" aria-hidden="true" />
                    {item.badge !== undefined && (
                      <motion.span
                        key={`mob-${item.badge}-${badgePulseNonce}`}
                        initial={
                          badgePulseNonce > 0 && !prefersReducedMotion
                            ? { scale: 0.72, opacity: 0.5 }
                            : false
                        }
                        animate={{ scale: 1, opacity: 1 }}
                        transition={
                          prefersReducedMotion
                            ? { duration: 0 }
                            : { type: 'spring', stiffness: 540, damping: 20 }
                        }
                        className="mono-nums -top-1.5 -right-2.5 absolute rounded-full bg-[#C8F135] px-1.5 text-[10px] leading-tight font-bold text-[#080C18]"
                      >
                        {item.badge}
                      </motion.span>
                    )}
                  </span>
                  <span>{item.label}</span>
                </button>
              );
            })}
          </div>
        </nav>
      </div>
    </MotionConfig>
  );
}
