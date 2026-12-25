import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, MotionConfig, motion, useReducedMotion } from 'framer-motion';
import {
  ArrowRight,
  ChevronDown,
  Cloud,
  CloudOff,
  Loader2,
  LogIn,
  LogOut,
  Pause,
  Play,
  RefreshCw,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react';
import { CloudNotice } from './components/CloudNotice';
import { AmbientGrid } from './components/AmbientGrid';
import { AuthModal, type AuthModalMode } from './components/AuthModal';
import { BrandLockup } from './components/BrandMark';
import { ClvAuditSection } from './components/ClvAuditSection';
import { DayFilterDropdown } from './components/DayFilterDropdown';
import { Popover, PopoverContent, PopoverTrigger } from './components/ui/popover';
import { ToggleGroup, ToggleGroupItem } from './components/ui/toggle-group';
import { useEdgeFade } from './hooks/useEdgeFade';
import { HeroMetrics } from './components/HeroMetrics';
import { HowItWorksPage } from './components/HowItWorksPage';
import { InstallAppButton } from './components/InstallAppButton';
import { NeonNavIcon, type NeonNavId } from './components/NeonNavIcon';
import { isActionableSignal } from './utils/signalSummary';
import { LandingPage } from './components/LandingPage';
import { MyPicksSection } from './components/MyPicksSection';
import { ProjectionsTable } from './components/ProjectionsTable';
import { SimpleView } from './components/SimpleView';
import {
  resolveInitialViewMode,
  saveViewMode,
  type ViewMode,
} from './utils/viewMode';
import { QuinielaSection } from './components/QuinielaSection';
import { ThemeToggle } from './components/ThemeToggle';
import { MorphIcon } from './components/MorphIcon';
import { peekMotionIntensity, primeTabSwitch } from './utils/motionFrequency';
import {
  bootstrapUserCloudSync,
  stableAccountDigest,
  subscribeUserCloudState,
  writeUserCloudState,
  writeUserViewMode,
  type CloudSyncStatus,
} from './utils/cloudSync';
import {
  signOutUser,
  subscribeToAuthState,
  type AuthUserSummary,
} from './utils/firebase';
import type {
  ActiveSignal,
  ActiveSignalsResponse,
  BaseMarketFilter,
  ClvValidationResponse,
  FinishedGameResult,
  GameResultsResponse,
  MarketFilter,
  PeriodFilter,
  QuinielaResponse,
  SportFilter,
} from './types';
import {
  clearStaticHistoryCache,
  fetchAllMarketsSignals,
  fetchStaticSignalIndex,
  fetchStaticDashboard,
} from './utils/staticFallback';
import { summarizeTopFiveFromIndex, type SignalIndex } from './utils/signalIndex';
import {
  DROPDOWN_CLOSE_S,
  DROPDOWN_OPEN_S,
  EASE_STANDARD,
  PANEL_CLOSE_S,
} from './utils/motion';
import {
  loadLadderState,
  reconcileLadderWithAudit,
  saveLadderState,
  type LadderState,
} from './utils/ladderChallenge';
import {
  loadQuinielaBallotState,
  saveQuinielaBallotState,
  WEEKLY_BALLOT_VERSION,
  type QuinielaBallotItem,
  type QuinielaBallotState,
} from './utils/quinielaSolver';
import {
  formatDayPillLabel,
  getFreshnessStatus,
  getLocalDayKey,
  useMinuteClock,
} from './utils/timeFormat';
import {
  computeBankrollSummary,
  formatMxn,
  loadBankrollConfig,
  loadTrackedPicks,
  pickStorageId,
  reconcileTrackedPicksWithAudit,
  roundMoney,
  roundUnits,
  saveBankrollConfig,
  saveTrackedPicks,
  signalToTrackedPick,
  type BankrollConfig,
  type TrackedPick,
} from './utils/trackedPicks';

type AppView = 'senales' | 'mispicks' | 'quiniela' | 'auditoria' | 'como-funciona';

interface ToastItem {
  id: number;
  message: string;
  actionLabel?: string;
  onAction?: () => void;
  durationMs: number;
}

const API_BASE = import.meta.env.VITE_API_URL ?? '';
const FORCE_STATIC = import.meta.env.VITE_STATIC_MODE === 'true';
const TAB_TRANSITION = { duration: 0.2, ease: EASE_STANDARD };
// Pastilla de filtros: se desliza solo con transform (layoutId), 240 ms.
const FILTER_PILL_TRANSITION = { duration: 0.24, ease: EASE_STANDARD };
const GUEST_MODE_KEY = 'oddslock_guest_mode_v1';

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

function getLocalStorage(): Storage | null {
  try {
    return typeof window === 'undefined' ? null : window.localStorage;
  } catch {
    return null;
  }
}

function isLandingHash(): boolean {
  if (typeof window === 'undefined') return false;
  const hash = window.location.hash.toLowerCase();
  return hash === '#inicio' || hash === '#landing';
}

function hasDashboardDeepLink(): boolean {
  if (typeof window === 'undefined') return false;
  const hash = window.location.hash.toLowerCase();
  return (
    hash === '#senales' ||
    hash === '#mis-picks' ||
    hash === '#mis-picks-section' ||
    hash === '#quiniela' ||
    hash === '#noviquiniela' ||
    hash === '#auditoria' ||
    hash === '#clv-audit-heading' ||
    hash === '#como-funciona' ||
    hash === '#how-it-works'
  );
}

function parseHashView(): AppView {
  if (typeof window === 'undefined') return 'senales';
  const hash = window.location.hash.toLowerCase();
  if (hash === '#mis-picks' || hash === '#mis-picks-section') return 'mispicks';
  if (hash === '#quiniela' || hash === '#noviquiniela') return 'quiniela';
  if (hash === '#auditoria' || hash === '#clv-audit-heading') return 'auditoria';
  if (hash === '#como-funciona' || hash === '#how-it-works') return 'como-funciona';
  return 'senales';
}

function viewToHash(view: AppView): string {
  if (view === 'mispicks') return '#mis-picks';
  if (view === 'quiniela') return '#quiniela';
  if (view === 'auditoria') return '#auditoria';
  if (view === 'como-funciona') return '#como-funciona';
  return '#senales';
}

export default function App() {
  const [authUser, setAuthUser] = useState<AuthUserSummary | null>(null);
  const [guestMode, setGuestMode] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    try {
      return sessionStorage.getItem(GUEST_MODE_KEY) === '1' || hasDashboardDeepLink();
    } catch {
      return hasDashboardDeepLink();
    }
  });
  const [showLandingOverride, setShowLandingOverride] = useState<boolean>(() => isLandingHash());
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authModalMode, setAuthModalMode] = useState<AuthModalMode>('signup');
  const [accountMenuOpen, setAccountMenuOpen] = useState(false);
  const [cloudSyncStatus, setCloudSyncStatus] = useState<CloudSyncStatus>('idle');
  const accountMenuRef = useRef<HTMLDivElement | null>(null);

  const [activeView, setActiveView] = useState<AppView>(() => parseHashView());
  const activeViewRef = useRef<AppView>(activeView);
  useEffect(() => {
    activeViewRef.current = activeView;
  }, [activeView]);
  // Principio 6: cambiar de vista es frecuente → el subrayado/íconos animan menos con el uso.
  const [navMotionIntensity, setNavMotionIntensity] = useState(1);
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
  const [finishedGames, setFinishedGames] = useState<FinishedGameResult[]>([]);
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
  const [quinielaBallot, setQuinielaBallot] = useState<QuinielaBallotState>(() =>
    loadQuinielaBallotState()
  );
  const [ladderSignals, setLadderSignals] = useState<ActiveSignal[]>([]);
  const [ladderSignalsLoading, setLadderSignalsLoading] = useState(false);
  const ladderLoadedRef = useRef(false);
  // El Top 5 se arma con todos los mercados. La primera pintura de Partidos (cifras del hero, Top 5
  // y tablero) espera a que esa carga termine (bien, mal o por tiempo) para salir en un solo commit:
  // sin el aviso vacío intermedio ni saltos de layout (CLS).
  const [topPoolSettled, setTopPoolSettled] = useState(false);
  // Índice de meta.json (≈1 KB): si dice que el Top 5 queda vacío, el aviso sale sin esperar los
  // 5 mercados; si hay jugadas, se espera al pool como antes (nunca «no hay pick» sin saberlo).
  const [signalIndex, setSignalIndex] = useState<SignalIndex | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const [toastsPaused, setToastsPaused] = useState(false);
  const toastIdRef = useRef(1);
  const [badgePulseNonce, setBadgePulseNonce] = useState(0);
  const [recentTrackedIds, setRecentTrackedIds] = useState<Set<string>>(() => new Set());
  const [newlySyncedPickIds, setNewlySyncedPickIds] = useState<Set<string>>(() => new Set());
  const seenPicksByMarketRef = useRef<Map<MarketFilter, Set<string>>>(new Map());
  const newlySyncedTimerRef = useRef<number | null>(null);
  const filterScrollerRef = useRef<HTMLDivElement | null>(null);
  // Ley de Hick / exceso de opciones: liga y periodo viven en un segundo paso.
  const [moreFiltersOpen, setMoreFiltersOpen] = useState(false);
  // Modo de Partidos (Simple / PRO): localStorage y, con sesión, el perfil de Firebase.
  const [viewMode, setViewMode] = useState<ViewMode>(() =>
    resolveInitialViewMode(getLocalStorage())
  );
  const viewModeRef = useRef<ViewMode>(viewMode);
  useEffect(() => {
    viewModeRef.current = viewMode;
  }, [viewMode]);

  const prefersReducedMotion = useReducedMotion();
  const nowMs = useMinuteClock();

  useEffect(() => {
    const onHashChange = () => {
      if (isLandingHash()) {
        setShowLandingOverride(true);
        return;
      }
      if (hasDashboardDeepLink()) {
        setShowLandingOverride(false);
        setGuestMode(true);
      }
      setActiveView(parseHashView());
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  useEffect(() => {
    const unsubscribe = subscribeToAuthState((user) => {
      setAuthUser(user);
    });
    return unsubscribe;
  }, []);

  useEffect(() => {
    if (!accountMenuOpen) return;
    const onClickOutside = (e: MouseEvent) => {
      if (accountMenuRef.current && !accountMenuRef.current.contains(e.target as Node)) {
        setAccountMenuOpen(false);
      }
    };
    const onEsc = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setAccountMenuOpen(false);
    };
    document.addEventListener('mousedown', onClickOutside);
    document.addEventListener('keydown', onEsc);
    return () => {
      document.removeEventListener('mousedown', onClickOutside);
      document.removeEventListener('keydown', onEsc);
    };
  }, [accountMenuOpen]);

  const handleSelectView = useCallback(
    (nextView: AppView) => {
      setNavMotionIntensity(nextView !== activeViewRef.current ? primeTabSwitch() : peekMotionIntensity('tab'));
      activeViewRef.current = nextView;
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

  const trackedPicksById = useMemo(
    () => new Map(trackedPicks.map((p) => [p.id, p])),
    [trackedPicks]
  );

  const latestOutcomesRef = useRef<{
    clv: ClvValidationResponse | null;
    clv1h: ClvValidationResponse | null;
    games: FinishedGameResult[];
  }>({ clv: null, clv1h: null, games: [] });

  useEffect(() => {
    latestOutcomesRef.current = { clv: clvData, clv1h: clv1hData, games: finishedGames };
  }, [clvData, clv1hData, finishedGames]);

  const liveBankrollSummary = useMemo(
    () => computeBankrollSummary(trackedPicks, bankroll),
    [trackedPicks, bankroll]
  );

  const dismissToast = useCallback((id: number) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const pushToast = useCallback(
    (item: {
      message: string;
      actionLabel?: string;
      onAction?: () => void;
      durationMs?: number;
    }) => {
      const id = toastIdRef.current++;
      const nextToast: ToastItem = {
        id,
        message: item.message,
        actionLabel: item.actionLabel,
        onAction: item.onAction,
        durationMs: item.durationMs ?? 4000,
      };
      setToasts((prev) => [nextToast, ...prev].slice(0, 3));
    },
    []
  );

  // Refs for lossless local -> Firestore cloud sync & anti-echo loop guard
  const latestLocalStateRef = useRef({
    bankroll,
    trackedPicks,
    ladderState,
    quinielaBallot,
  });
  const cloudReadyUidRef = useRef<string | null>(null);
  const lastSyncedDigestRef = useRef<string>('');
  const migratedAtRef = useRef<string | null>(null);

  useEffect(() => {
    latestLocalStateRef.current = {
      bankroll,
      trackedPicks,
      ladderState,
      quinielaBallot,
    };
  }, [bankroll, trackedPicks, ladderState, quinielaBallot]);

  // Bootstrap + first-login migration + live Firestore subscription
  useEffect(() => {
    if (!authUser) {
      cloudReadyUidRef.current = null;
      lastSyncedDigestRef.current = '';
      migratedAtRef.current = null;
      return;
    }

    let cancelled = false;
    let unsubscribeSnapshot: (() => void) | null = null;

    void Promise.resolve().then(() => {
      if (!cancelled) setCloudSyncStatus('migrating');
    });

    bootstrapUserCloudSync(authUser, latestLocalStateRef.current)
      .then(({ merged, migratedCount, migratedFromLocalAt, remoteViewMode }) => {
        if (cancelled) return;
        // Simple/PRO: el perfil manda si ya lo tiene; si no, se sube el modo de este equipo.
        if (remoteViewMode) {
          setViewMode(remoteViewMode);
          saveViewMode(getLocalStorage(), remoteViewMode);
        } else {
          writeUserViewMode(authUser.uid, viewModeRef.current).catch((err) => {
            console.warn('[ODDSLOCK CloudSync] viewMode write skipped:', err);
          });
        }
        const { picks: reconciledMergedPicks } = reconcileTrackedPicksWithAudit(
          merged.trackedPicks,
          latestOutcomesRef.current.clv,
          latestOutcomesRef.current.clv1h,
          latestOutcomesRef.current.games
        );
        const { state: reconciledMergedLadder } = reconcileLadderWithAudit(
          merged.ladderState,
          latestOutcomesRef.current.clv,
          latestOutcomesRef.current.clv1h,
          latestOutcomesRef.current.games
        );
        const reconciledAccount = {
          bankroll: merged.bankroll,
          trackedPicks: reconciledMergedPicks,
          ladderState: reconciledMergedLadder,
          quinielaBallot: merged.quinielaBallot,
        };
        const digest = stableAccountDigest(merged);
        lastSyncedDigestRef.current = digest;
        migratedAtRef.current = migratedFromLocalAt;
        cloudReadyUidRef.current = authUser.uid;

        setBankroll(reconciledAccount.bankroll);
        saveBankrollConfig(reconciledAccount.bankroll);
        setTrackedPicks(reconciledAccount.trackedPicks);
        saveTrackedPicks(reconciledAccount.trackedPicks);
        setLadderState(reconciledAccount.ladderState);
        saveLadderState(reconciledAccount.ladderState);
        setQuinielaBallot(reconciledAccount.quinielaBallot);
        saveQuinielaBallotState(reconciledAccount.quinielaBallot);
        setCloudSyncStatus('synced');

        if (migratedCount > 0) {
          pushToast({
            message: `Progreso migrado a la nube (${migratedCount} ${migratedCount === 1 ? 'registro' : 'registros'})`,
            durationMs: 5000,
          });
        }

        unsubscribeSnapshot = subscribeUserCloudState(
          authUser.uid,
          merged.bankroll,
          (remoteState, remoteViewMode) => {
            if (cancelled) return;
            if (remoteViewMode && remoteViewMode !== viewModeRef.current) {
              setViewMode(remoteViewMode);
              saveViewMode(getLocalStorage(), remoteViewMode);
            }
            const remoteDigest = stableAccountDigest(remoteState);
            if (remoteDigest === lastSyncedDigestRef.current) return;
            lastSyncedDigestRef.current = remoteDigest;
            setBankroll(remoteState.bankroll);
            saveBankrollConfig(remoteState.bankroll);
            setTrackedPicks(remoteState.trackedPicks);
            saveTrackedPicks(remoteState.trackedPicks);
            setLadderState(remoteState.ladderState);
            saveLadderState(remoteState.ladderState);
            setQuinielaBallot(remoteState.quinielaBallot);
            saveQuinielaBallotState(remoteState.quinielaBallot);
            setCloudSyncStatus('synced');
          },
          (err) => {
            console.warn('[ODDSLOCK CloudSync] snapshot error:', err);
            if (!cancelled) setCloudSyncStatus('error');
          }
        );
      })
      .catch((err) => {
        console.warn('[ODDSLOCK CloudSync] bootstrap error:', err);
        if (!cancelled) setCloudSyncStatus('error');
      });

    return () => {
      cancelled = true;
      if (unsubscribeSnapshot) unsubscribeSnapshot();
    };
  }, [authUser, pushToast]);

  // Debounced cloud write when bankroll, picks, ladder or quiniela change while signed in
  useEffect(() => {
    if (!authUser || cloudReadyUidRef.current !== authUser.uid) return;
    const current = { bankroll, trackedPicks, ladderState, quinielaBallot };
    const digest = stableAccountDigest(current);
    if (digest === lastSyncedDigestRef.current) return;

    const timer = window.setTimeout(() => {
      const prevDigest = lastSyncedDigestRef.current;
      lastSyncedDigestRef.current = digest;
      setCloudSyncStatus('syncing');
      writeUserCloudState(authUser, current, migratedAtRef.current)
        .then(() => {
          setCloudSyncStatus('synced');
        })
        .catch((err) => {
          if (lastSyncedDigestRef.current === digest) {
            lastSyncedDigestRef.current = prevDigest;
          }
          console.warn('[ODDSLOCK CloudSync] write error:', err);
          setCloudSyncStatus('error');
        });
    }, 600);

    return () => window.clearTimeout(timer);
  }, [authUser, bankroll, trackedPicks, ladderState, quinielaBallot]);

  // Cambio de modo hecho por la persona: se guarda local y, con sesión lista, en el perfil.
  // (Los cambios que llegan de la nube no se reescriben, así no hay eco.)
  const handleChangeViewMode = useCallback(
    (mode: ViewMode) => {
      setViewMode(mode);
      saveViewMode(getLocalStorage(), mode);
      if (authUser && cloudReadyUidRef.current === authUser.uid) {
        writeUserViewMode(authUser.uid, mode).catch((err) => {
          console.warn('[ODDSLOCK CloudSync] viewMode write skipped:', err);
        });
      }
    },
    [authUser]
  );

  const openAuthModal = useCallback((mode: AuthModalMode) => {
    setAuthModalMode(mode);
    setAuthModalOpen(true);
  }, []);

  const handleExploreGuest = useCallback(() => {
    try {
      sessionStorage.setItem(GUEST_MODE_KEY, '1');
    } catch {
      // Ignore storage quota errors
    }
    setGuestMode(true);
    setShowLandingOverride(false);
    handleSelectView('senales');
  }, [handleSelectView]);

  const handleAuthSuccess = useCallback(
    (user: AuthUserSummary) => {
      const wasOnLanding = showLandingOverride || !guestMode;
      setAuthUser(user);
      setAuthModalOpen(false);
      setShowLandingOverride(false);
      if (wasOnLanding) {
        handleSelectView('senales');
      }
      const label = user.displayName || user.email || 'tu cuenta';
      pushToast({
        message: `Sesión iniciada · ${label}`,
        durationMs: 4000,
      });
    },
    [guestMode, handleSelectView, pushToast, showLandingOverride]
  );

  const handleSignOut = useCallback(async () => {
    setAccountMenuOpen(false);
    try {
      await signOutUser();
      try {
        sessionStorage.removeItem(GUEST_MODE_KEY);
      } catch {
        // Ignore storage errors
      }
      cloudReadyUidRef.current = null;
      lastSyncedDigestRef.current = '';
      setAuthUser(null);
      setCloudSyncStatus('idle');
      setGuestMode(false);
      setShowLandingOverride(false);
      if (typeof window !== 'undefined') {
        window.history.pushState(null, '', '#inicio');
        window.scrollTo({ top: 0, behavior: prefersReducedMotion ? 'auto' : 'smooth' });
      }
      pushToast({
        message: 'Sesión cerrada · Tus datos siguen seguros en la nube',
        durationMs: 4000,
      });
    } catch {
      pushToast({
        message: 'No se pudo cerrar sesión. Intenta de nuevo.',
        durationMs: 4000,
      });
    }
  }, [prefersReducedMotion, pushToast]);

  const handleOpenLanding = useCallback(() => {
    setAccountMenuOpen(false);
    setShowLandingOverride(true);
    if (typeof window !== 'undefined') {
      window.history.pushState(null, '', '#inicio');
      window.scrollTo({ top: 0, behavior: prefersReducedMotion ? 'auto' : 'smooth' });
    }
  }, [prefersReducedMotion]);

  // Auto-dismiss oldest visible toast (pauses cleanly while pointer/focus is inside stack)
  useEffect(() => {
    if (toasts.length === 0 || toastsPaused) return;
    const front = toasts[0];
    const timer = window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== front.id));
    }, front.durationMs);
    return () => window.clearTimeout(timer);
  }, [toasts, toastsPaused]);

  useEffect(() => {
    return () => {
      if (newlySyncedTimerRef.current !== null) {
        window.clearTimeout(newlySyncedTimerRef.current);
      }
    };
  }, []);

  const handleAcknowledgeRecentPicks = useCallback(() => {
    setRecentTrackedIds((prev) => (prev.size === 0 ? prev : new Set()));
  }, []);

  const handleToggleTrack = useCallback(
    (signal: ActiveSignal, chosenUnits?: number) => {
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
        const existingIdx = prev.findIndex((p) => p.id === id);
        if (existingIdx !== -1) {
          const removed = prev[existingIdx];
          const next = prev.filter((p) => p.id !== id);
          saveTrackedPicks(next);
          pushToast({
            message: `Quitado: ${signal.recommended_side}`,
            actionLabel: 'Deshacer',
            durationMs: 6000,
            onAction: () => {
              setTrackedPicks((cur) => {
                if (cur.some((p) => p.id === removed.id)) return cur;
                const restored = [...cur];
                restored.splice(Math.min(existingIdx, restored.length), 0, removed);
                saveTrackedPicks(restored);
                return restored;
              });
            },
          });
          return next;
        }
        const added = signalToTrackedPick(signal, bankroll, prev, chosenUnits);
        const next = [added, ...prev];
        saveTrackedPicks(next);
        const unitText = ` · ${roundUnits(added.stake_units)}u`;
        const mxnText = added.risk_mxn !== undefined ? ` (${formatMxn(added.risk_mxn)})` : '';
        pushToast({
          message: `Siguiendo ${added.recommended_side}${unitText}${mxnText}`,
          actionLabel: activeView !== 'mispicks' ? 'Ver Mis picks' : undefined,
          durationMs: 4000,
          onAction: activeView !== 'mispicks' ? () => handleSelectView('mispicks') : undefined,
        });
        return next;
      });
    },
    [activeView, bankroll, handleSelectView, pushToast, trackedIds]
  );

  const handleUpdateTrackedUnits = useCallback(
    (signal: ActiveSignal, units: number) => {
      const id = pickStorageId(signal);
      const cleanUnits = roundUnits(units);
      if (cleanUnits <= 0) return;
      setTrackedPicks((prev) => {
        if (!prev.some((p) => p.id === id)) return prev;
        const summary = computeBankrollSummary(prev, bankroll);
        const nextRiskMxn = roundMoney(Math.max(0, summary.oneUnitMxn * cleanUnits));
        const next = prev.map((p) =>
          p.id === id ? { ...p, stake_units: cleanUnits, risk_mxn: nextRiskMxn } : p
        );
        saveTrackedPicks(next);
        return next;
      });
    },
    [bankroll]
  );

  const handleUpdateTracked = useCallback((id: string, patch: Partial<TrackedPick>) => {
    setTrackedPicks((prev) => {
      const next = prev.map((p) => (p.id === id ? { ...p, ...patch } : p));
      saveTrackedPicks(next);
      return next;
    });
  }, []);

  const handleResetAutoGrade = useCallback((id: string) => {
    setTrackedPicks((prev) => {
      const cleared = prev.map((p) =>
        p.id === id
          ? {
              ...p,
              result: 'pending' as const,
              result_source: undefined,
              final_score: null,
            }
          : p
      );
      const { picks: reconciled } = reconcileTrackedPicksWithAudit(
        cleared,
        latestOutcomesRef.current.clv,
        latestOutcomesRef.current.clv1h,
        latestOutcomesRef.current.games
      );
      saveTrackedPicks(reconciled);
      return reconciled;
    });
  }, []);

  const handleRemoveTracked = useCallback(
    (id: string) => {
      setTrackedPicks((prev) => {
        const idx = prev.findIndex((p) => p.id === id);
        if (idx === -1) return prev;
        const removed = prev[idx];
        const next = prev.filter((p) => p.id !== id);
        saveTrackedPicks(next);
        pushToast({
          message: `Eliminado: ${removed.recommended_side}`,
          actionLabel: 'Deshacer',
          durationMs: 6000,
          onAction: () => {
            setTrackedPicks((cur) => {
              if (cur.some((p) => p.id === removed.id)) return cur;
              const restored = [...cur];
              restored.splice(Math.min(idx, restored.length), 0, removed);
              saveTrackedPicks(restored);
              return restored;
            });
          },
        });
        return next;
      });
    },
    [pushToast]
  );

  const handleClearTracked = useCallback(() => {
    setTrackedPicks((prev) => {
      if (prev.length === 0) return prev;
      const snapshot = prev;
      saveTrackedPicks([]);
      setRecentTrackedIds(new Set());
      pushToast({
        message: `Limpiados ${snapshot.length} ${snapshot.length === 1 ? 'pick' : 'picks'}`,
        actionLabel: 'Deshacer',
        durationMs: 6500,
        onAction: () => {
          setTrackedPicks(snapshot);
          saveTrackedPicks(snapshot);
        },
      });
      return [];
    });
  }, [pushToast]);

  const handleChangeBankroll = useCallback((next: BankrollConfig) => {
    setBankroll(next);
    saveBankrollConfig(next);
  }, []);

  const handleChangeLadderState = useCallback((next: LadderState) => {
    setLadderState(next);
    saveLadderState(next);
  }, []);

  const handleChangeQuinielaBallot = useCallback(
    (
      updater:
        | QuinielaBallotItem[]
        | ((prevItems: QuinielaBallotItem[]) => QuinielaBallotItem[])
    ) => {
      setQuinielaBallot((prev) => {
        const nextItems = typeof updater === 'function' ? updater(prev.items) : updater;
        const next: QuinielaBallotState = { version: WEEKLY_BALLOT_VERSION, items: nextItems };
        saveQuinielaBallotState(next);
        return next;
      });
    },
    []
  );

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

  const autoSettledToastIdsRef = useRef<Set<string>>(new Set());

  const syncAuditOutcomes = useCallback(
    (
      nextClv: ClvValidationResponse | null,
      nextClv1h: ClvValidationResponse | null,
      nextFinishedGames: FinishedGameResult[] = []
    ) => {
      setTrackedPicks((prev) => {
        const prevPendingIds = new Set(
          prev.filter((p) => (p.result ?? 'pending') === 'pending').map((p) => p.id)
        );
        const { picks: reconciled, changed, newlySettledCount } = reconcileTrackedPicksWithAudit(
          prev,
          nextClv,
          nextClv1h,
          nextFinishedGames
        );
        if (changed) {
          saveTrackedPicks(reconciled);
          if (newlySettledCount > 0) {
            const newlyClosed = reconciled.filter(
              (p) =>
                prevPendingIds.has(p.id) &&
                (p.result ?? 'pending') !== 'pending' &&
                !autoSettledToastIdsRef.current.has(p.id)
            );
            if (newlyClosed.length > 0) {
              for (const p of newlyClosed) {
                autoSettledToastIdsRef.current.add(p.id);
              }
              const count = newlyClosed.length;
              queueMicrotask(() => {
                pushToast({
                  message: `Resultado automático: ${count} ${count === 1 ? 'pick cerrado' : 'picks cerrados'}`,
                  actionLabel: activeView !== 'mispicks' ? 'Ver Mis picks' : undefined,
                  durationMs: 5000,
                  onAction: activeView !== 'mispicks' ? () => handleSelectView('mispicks') : undefined,
                });
              });
            }
          }
        }
        return reconciled;
      });
      setLadderState((prev) => {
        const { state: reconciled, changed } = reconcileLadderWithAudit(
          prev,
          nextClv,
          nextClv1h,
          nextFinishedGames
        );
        if (changed) {
          saveLadderState(reconciled);
        }
        return reconciled;
      });
    },
    [activeView, handleSelectView, pushToast]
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
        setFinishedGames(res.results);
        syncAuditOutcomes(res.clv, res.clv1h, res.results);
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
        const [sigResp, clvResp, clv1hResp, quinielaResp, resultsResp] = await Promise.all([
          fetch(`${API_BASE}/api/signals/active?${params.toString()}`),
          fetch(`${API_BASE}/api/validation/clv?market=spreads`),
          fetch(`${API_BASE}/api/validation/clv?market=spreads_1h`).catch(() => null),
          fetch(`${API_BASE}/api/quiniela/nfl`).catch(() => null),
          fetch(`${API_BASE}/api/games/results?limit=500`).catch(() => null),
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
        const resultsOk =
          resultsResp &&
          resultsResp.ok &&
          (resultsResp.headers.get('content-type') ?? '').includes('application/json');

        const [sigJson, clvJson, clv1hJson, quinielaJson, resultsJson]: [
          ActiveSignalsResponse,
          ClvValidationResponse,
          ClvValidationResponse | null,
          QuinielaResponse | null,
          GameResultsResponse | null,
        ] = await Promise.all([
          sigResp.json(),
          clvResp.json(),
          clv1hOk ? clv1hResp.json() : Promise.resolve(null),
          quinielaOk ? quinielaResp.json() : Promise.resolve(null),
          resultsOk ? resultsResp.json() : Promise.resolve(null),
        ]);
        const nextGames = Array.isArray(resultsJson?.games) ? resultsJson.games : [];
        setActiveData(sigJson);
        setClvData(clvJson);
        setClv1hData(clv1hJson);
        setFinishedGames(nextGames);
        syncAuditOutcomes(clvJson, clv1hJson, nextGames);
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
    if (!(FORCE_STATIC || staticMode)) return;
    let cancelled = false;
    void fetchStaticSignalIndex().then((index) => {
      if (!cancelled) setSignalIndex(index);
    });
    return () => {
      cancelled = true;
    };
  }, [staticMode]);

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
      })
      .finally(() => {
        if (!cancelled) setTopPoolSettled(true);
      });
    // Una red atascada no deja Partidos en skeleton: tras 5 s se pinta con lo que haya.
    const settleTimer = window.setTimeout(() => setTopPoolSettled(true), 5000);
    return () => {
      cancelled = true;
      window.clearTimeout(settleTimer);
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
  const tomorrowDate = new Date(nowMs);
  tomorrowDate.setDate(tomorrowDate.getDate() + 1);
  const tomorrowKey = getLocalDayKey(tomorrowDate);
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

  const topFiveHeadingFor = useCallback(
    (dayKey: string | null) => {
      if (dayKey === todayKey) return 'TOP 5 DE HOY';
      if (dayKey === tomorrowKey) return 'TOP 5 DE MAÑANA';
      if (dayKey) {
        const match = dayOptions.find((d) => d.key === dayKey);
        if (match) return `TOP 5 · ${match.compactLabel.toUpperCase()}`;
      }
      return 'TOP 5 PRÓXIMOS';
    },
    [todayKey, tomorrowKey, dayOptions]
  );
  const topFiveHeading = topFiveHeadingFor(activeDayKey);

  // Carril único de filtros: en móvil se desliza con bordes difuminados (Truco 5).
  useEdgeFade(filterScrollerRef, [activeView, moreFiltersOpen, viewMode]);

  // Desde 1024 px Liga y Periodo están en línea: el Popover de «Más filtros» no aplica.
  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return;
    const mq = window.matchMedia('(min-width: 1024px)');
    const close = () => {
      if (mq.matches) setMoreFiltersOpen(false);
    };
    mq.addEventListener('change', close);
    return () => mq.removeEventListener('change', close);
  }, []);


  // Partidos por liga para el mercado (incluye 1H) y el día elegidos. Sale de ladderSignals
  // (todos los mercados y ligas, ya cargado); null mientras no carga para no mostrar ceros falsos.
  const leagueCounts = useMemo<Record<SportFilter, number> | null>(() => {
    if (ladderSignals.length === 0) return null;
    const counts: Record<SportFilter, number> = { ALL: 0, NFL: 0, NBA: 0, NHL: 0 };
    for (const s of ladderSignals) {
      if (s.market !== marketFilter) continue;
      if (activeDayKey) {
        const dt = new Date(s.commence_time);
        if (Number.isNaN(dt.getTime()) || getLocalDayKey(dt) !== activeDayKey) continue;
      }
      counts.ALL += 1;
      if (s.sport in counts) counts[s.sport] += 1;
    }
    return counts;
  }, [ladderSignals, marketFilter, activeDayKey]);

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
  const topActionableCount = useMemo(
    () => sportDayFilteredPool.filter(isActionableSignal).length,
    [sportDayFilteredPool]
  );

  // Resumen del Top 5 desde el índice mientras el pool no llega (mismo día, partidos y accionables).
  const indexTopFive = useMemo(
    () =>
      signalIndex && !topPoolSettled
        ? summarizeTopFiveFromIndex(signalIndex, {
            marketFilter,
            effectivePeriod,
            sportFilter,
            daySelection,
            nowMs,
          })
        : null,
    [signalIndex, topPoolSettled, marketFilter, effectivePeriod, sportFilter, daySelection, nowMs]
  );
  const topFiveKnownEmpty = indexTopFive?.actionable === 0;
  const topFivePending = !topPoolSettled && !topFiveKnownEmpty;
  const firstPaintPending = (loading && !activeData) || topFivePending;

  const anyNonDefaultFilter =
    sportFilter !== 'ALL' || effectivePeriod !== 'full' || (activeDayKey !== null && dayOptions.length > 1);
  const handleResetFilters = useCallback(() => {
    setSportFilter('ALL');
    setPeriodFilter('full');
    setDaySelection('all');
  }, []);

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

  // Resumen de los filtros del segundo paso (null = valores por defecto).
  const secondaryFilterSummary = (() => {
    const parts: string[] = [];
    if (sportFilter !== 'ALL') parts.push(sportFilter);
    if (effectivePeriod === '1h') parts.push('1H');
    return parts.length > 0 ? parts.join(' · ') : null;
  })();

  // Liga y Periodo (secundarios): mismos estados y conteos; se pintan en línea desde 1024 px
  // y dentro del Popover de «Más filtros» por debajo.
  const secondaryFilters = (
    <>
      <div className="filter-group">
        <span className="filter-group-label filter-group-label--always">Liga</span>
        <ToggleGroup
          variant="plain"
          aria-label="Seleccionar liga"
          value={sportFilter}
          onValueChange={(v) => setSportFilter(v as SportFilter)}
        >
          {SPORT_TABS.map((tab) => {
            // Los conteos son por mercado: en Simple (sin mercado elegido) confundirían.
            const count = leagueCounts && viewMode === 'pro' ? leagueCounts[tab.id] : null;
            return (
              <ToggleGroupItem
                key={tab.id}
                value={tab.id}
                aria-label={
                  count === null ? tab.label : `${tab.label}, ${count} ${count === 1 ? 'partido' : 'partidos'}`
                }
                data-filter-league={tab.id}
                data-empty={count === 0}
              >
                <span className="filter-option-label" data-label={tab.label}>
                  {tab.label}
                </span>
                {count !== null && (
                  <span aria-hidden="true" className="filter-option-count">
                    {count}
                  </span>
                )}
              </ToggleGroupItem>
            );
          })}
        </ToggleGroup>
      </div>

      {canUseFirstHalf && (
        <div className="filter-group">
          <span className="filter-group-label filter-group-label--always">Periodo</span>
          <ToggleGroup
            variant="plain"
            aria-label="Seleccionar periodo"
            value={effectivePeriod}
            onValueChange={(v) => setPeriodFilter(v as PeriodFilter)}
          >
            <ToggleGroupItem value="full" aria-label="Partido completo">
              <span className="filter-option-label" data-label="Partido">
                Partido
              </span>
            </ToggleGroupItem>
            <ToggleGroupItem value="1h" aria-label="Primera mitad (1H)">
              <span className="filter-option-label" data-label="1H">
                1H
              </span>
            </ToggleGroupItem>
          </ToggleGroup>
        </div>
      )}
    </>
  );

  // Interruptor Simple/PRO (shadcn ToggleGroup, ya en el bundle). Desde 640 px vive al inicio de
  // la barra de filtros; por debajo, en su propia fila, para que Mercado, «Más filtros» y la fecha
  // sigan cabiendo en una fila a 360 px.
  const viewModeToggle = (
    <ToggleGroup
      variant="plain"
      aria-label="Modo de vista"
      value={viewMode}
      onValueChange={(v) => handleChangeViewMode(v as ViewMode)}
      className="view-mode-toggle"
    >
      <ToggleGroupItem value="simple" aria-label="Vista Simple: solo qué apostar">
        <span className="filter-option-label" data-label="Simple">Simple</span>
      </ToggleGroupItem>
      <ToggleGroupItem value="pro" aria-label="Vista PRO: análisis completo">
        <span className="filter-option-label" data-label="PRO">PRO</span>
      </ToggleGroupItem>
    </ToggleGroup>
  );

  const navItems: { id: AppView; label: string; desktopLabel: string; badge?: number; desktopOnly?: boolean }[] = [
    { id: 'senales', label: 'Partidos', desktopLabel: 'Partidos' },
    {
      id: 'mispicks',
      label: 'Mis picks',
      desktopLabel: 'Mis picks',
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
    {
      id: 'como-funciona',
      label: 'Cómo funciona',
      desktopLabel: 'Cómo funciona',
      desktopOnly: true,
    },
  ];
  const mobileNavItems = navItems.filter((item) => !item.desktopOnly);
  const showLandingPage = showLandingOverride || (!authUser && !guestMode);
  const landingSignals = ladderSignals.length > 0 ? ladderSignals : (activeData?.signals ?? []);
  const userInitial = (authUser?.displayName || authUser?.email || 'U')
    .trim()
    .charAt(0)
    .toUpperCase();

  return (
    <MotionConfig reducedMotion="user">
      <div className="stage-root relative min-h-dvh text-[#F8FAFC]">
        <a
          href="#main-content"
          className="visually-hidden fixed top-4 left-4 z-50 rounded-xl bg-[#C8F135] px-4 py-2 text-body font-bold text-[#080C18]"
        >
          Ir al contenido principal
        </a>

        <AmbientGrid paused={bgPaused} />

        {showLandingPage ? (
          <LandingPage
            signals={landingSignals}
            clv={clvData}
            nowMs={nowMs}
            onOpenSignUp={() => openAuthModal('signup')}
            onOpenLogin={() => openAuthModal('login')}
            onExploreGuest={handleExploreGuest}
          />
        ) : (
          <>
        {/* Compact Sticky Top Header (single row at 360px + minimalist desktop nav) */}
        <header className="stage-dimmable-chrome header-scroll-depth sticky top-0 z-40 border-b border-white/[0.08] bg-[#080C18]/92 pt-[env(safe-area-inset-top,0px)] backdrop-blur-md">
          <div className="mx-auto flex h-14 max-w-7xl lg:h-16 flex-nowrap items-center justify-between gap-2 px-3 sm:px-8">
            {/* Brand + Desktop Freshness */}
            <div className="flex min-w-0 shrink-0 items-center gap-2.5">
              <div className="m-0 shrink-0 text-body font-bold tracking-tight text-[#F8FAFC] sm:text-title">
                <button
                  type="button"
                  onClick={() => handleSelectView('senales')}
                  className="inline-flex min-h-[44px] items-center text-left"
                  aria-label="ODDSLOCK · Ir a Partidos"
                >
                  <BrandLockup />
                </button>
              </div>

              <span
                role="status"
                aria-live="polite"
                title={freshness.label}
                className={`mono-nums hidden min-h-[44px] items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-caption font-medium xl:inline-flex ${freshnessChipClass}`}
              >
                <span className={`h-2 w-2 shrink-0 rounded-full ${freshnessDotClass}`} aria-hidden="true" />
                <span>{syncing ? (syncStatusText ?? 'Actualizando...') : freshness.shortLabel}</span>
              </span>
            </div>

            {/* Level 1: Minimalist Desktop Primary Nav (underline accent, zero capsule clutter) */}
            <nav
              aria-label="Vistas principales"
              className="hidden h-full min-w-0 items-center gap-0.5 overflow-x-auto [scrollbar-width:none] lg:flex xl:gap-1.5"
            >
              {navItems.map((item) => {
                const isCurrent = activeView === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    aria-current={isCurrent ? 'page' : undefined}
                    aria-label={
                      item.badge !== undefined ? `${item.label}, ${item.badge} seguidos` : undefined
                    }
                    onClick={() => handleSelectView(item.id)}
                    className="main-nav-item"
                  >
                    <span className="filter-option-label" data-label={item.desktopLabel}>
                      {item.desktopLabel}
                    </span>
                    {item.badge !== undefined && (
                      <motion.span
                        key={`desk-${item.badge}-${badgePulseNonce}`}
                        aria-hidden="true"
                        initial={
                          badgePulseNonce > 0 && !prefersReducedMotion
                            ? { scale: 0.95, opacity: 0.7 }
                            : false
                        }
                        animate={{ scale: 1, opacity: 1 }}
                        transition={
                          prefersReducedMotion
                            ? { duration: 0 }
                            : { duration: 0.16, ease: EASE_STANDARD }
                        }
                        className="filter-option-count inline-block"
                      >
                        {item.badge}
                      </motion.span>
                    )}
                    {isCurrent && (
                      <motion.span
                        layoutId="mainViewUnderline"
                        transition={prefersReducedMotion ? { duration: 0 } : TAB_TRANSITION}
                        className="main-nav-mark"
                      />
                    )}
                  </button>
                );
              })}
            </nav>

            {/* Right Actions: ThemeToggle + Compact Actualizar + Account / Login */}
            <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
              <div className="hidden 2xl:inline-flex">
                <InstallAppButton />
              </div>

              <ThemeToggle />

              <button
                type="button"
                onClick={handleLiveSync}
                disabled={syncing}
                aria-label={refreshButtonLabel}
                title={`${refreshButtonLabel} · ${freshness.label}`}
                className="relative inline-flex h-[42px] min-w-[44px] items-center justify-center gap-1.5 rounded-full border border-white/[0.14] bg-[#12141A] px-2.5 text-small font-medium text-[#F3F4F6] transition-colors hover:border-[#C8F135]/50 hover:text-[#C8F135] disabled:cursor-wait disabled:opacity-70 sm:h-[44px] sm:min-w-[44px] sm:px-3"
              >
                <span
                  aria-hidden="true"
                  className={`absolute -top-0.5 -right-0.5 h-2.5 w-2.5 rounded-full ring-2 ring-[#080C18] xl:hidden ${freshnessDotClass}`}
                />
                <span role="status" aria-live="polite" className="visually-hidden xl:hidden">
                  {syncing ? (syncStatusText ?? 'Actualizando...') : freshness.label}
                </span>
                <RefreshCw
                  className={`h-4 w-4 shrink-0 sm:h-3.5 sm:w-3.5 ${syncing || loading ? 'animate-spin text-[#C8F135]' : ''}`}
                  aria-hidden="true"
                />
                <span className="hidden xl:inline">{refreshButtonShortLabel}</span>
              </button>

              {authUser ? (
                <div ref={accountMenuRef} className="relative">
                  <button
                    type="button"
                    onClick={() => setAccountMenuOpen((o) => !o)}
                    aria-expanded={accountMenuOpen}
                    aria-haspopup="menu"
                    aria-label="Menú de cuenta y sincronización"
                    className="inline-flex h-[42px] items-center gap-1.5 rounded-full border border-white/[0.16] bg-[#12141A] pr-2.5 pl-1.5 text-small font-semibold text-[#F8FAFC] transition-colors hover:border-[#C8F135]/55 sm:h-[44px]"
                  >
                    {authUser.photoURL ? (
                      <img
                        src={authUser.photoURL}
                        alt=""
                        referrerPolicy="no-referrer"
                        className="h-7 w-7 rounded-full object-cover"
                      />
                    ) : (
                      <span className="inline-flex h-7 w-7 items-center justify-center rounded-full bg-[#C8F135] text-small font-extrabold text-[#080C18]">
                        {userInitial}
                      </span>
                    )}
                    <MorphIcon
                      stateKey={
                        cloudSyncStatus === 'syncing' || cloudSyncStatus === 'migrating'
                          ? 'sync'
                          : cloudSyncStatus === 'error'
                            ? 'error'
                            : 'ok'
                      }
                    >
                      {cloudSyncStatus === 'syncing' || cloudSyncStatus === 'migrating' ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-[#C8F135]" aria-hidden="true" />
                      ) : cloudSyncStatus === 'error' ? (
                        <CloudOff className="h-3.5 w-3.5 text-amber-300" aria-hidden="true" />
                      ) : (
                        <Cloud className="h-3.5 w-3.5 text-teal-300" aria-hidden="true" />
                      )}
                    </MorphIcon>
                  </button>

                  <AnimatePresence>
                    {accountMenuOpen && (
                      <motion.div
                        role="menu"
                        style={{ transformOrigin: 'top right' }}
                        initial={
                          prefersReducedMotion ? false : { opacity: 0, y: -4, scale: 0.95 }
                        }
                        animate={{
                          opacity: 1,
                          y: 0,
                          scale: 1,
                          transition: prefersReducedMotion
                            ? { duration: 0 }
                            : { duration: DROPDOWN_OPEN_S, ease: EASE_STANDARD },
                        }}
                        exit={
                          prefersReducedMotion
                            ? { opacity: 0, transition: { duration: 0 } }
                            : {
                                opacity: 0,
                                y: -4,
                                scale: 0.95,
                                transition: { duration: DROPDOWN_CLOSE_S, ease: EASE_STANDARD },
                              }
                        }
                        className="elevated-card absolute right-0 mt-2 w-60 overflow-hidden rounded-2xl border border-white/[0.14] p-2 shadow-2xl"
                      >
                        <div className="border-b border-white/[0.08] px-2.5 py-2">
                          <p className="truncate text-small font-bold text-[#F8FAFC]">
                            {authUser.displayName || 'Cuenta ODDSLOCK'}
                          </p>
                          {authUser.email && (
                            <p className="mono-nums truncate text-caption text-[#8B9BB8]">
                              {authUser.email}
                            </p>
                          )}
                          <p className="mono-nums mt-1.5 inline-flex items-center gap-1 text-caption font-semibold text-teal-300">
                            <Cloud className="h-3 w-3" aria-hidden="true" />
                            <span>
                              {cloudSyncStatus === 'migrating'
                                ? 'Migrando progreso local...'
                                : cloudSyncStatus === 'syncing'
                                  ? 'Guardando en la nube...'
                                  : cloudSyncStatus === 'error'
                                    ? 'Sync pendiente · modo local activo'
                                    : 'Sincronizado en Firestore'}
                            </span>
                          </p>
                        </div>

                        <div className="mt-1 space-y-0.5">
                          {liveBankrollSummary.oneUnitMxn > 0 && (
                            <button
                              type="button"
                              role="menuitem"
                              onClick={() => {
                                setAccountMenuOpen(false);
                                handleSelectView('mispicks');
                              }}
                              className="mono-nums flex min-h-[44px] w-full items-center justify-between gap-2 rounded-xl px-2.5 text-left text-caption font-semibold text-[#C8F135] transition-colors hover:bg-white/[0.06]"
                            >
                              <span>Bank {formatMxn(liveBankrollSummary.currentBankrollMxn)}</span>
                              <span className="text-[#CBD5E1]">1u = {formatMxn(liveBankrollSummary.oneUnitMxn)}</span>
                            </button>
                          )}
                          <button
                            type="button"
                            role="menuitem"
                            onClick={handleOpenLanding}
                            className="flex min-h-[44px] w-full items-center gap-2 rounded-xl px-2.5 text-left text-small font-medium text-[#CBD5E1] transition-colors hover:bg-white/[0.06] hover:text-[#F8FAFC]"
                          >
                            <Sparkles className="h-3.5 w-3.5 text-[#C8F135]" aria-hidden="true" />
                            <span>Ver portada</span>
                          </button>
                          <button
                            type="button"
                            role="menuitem"
                            onClick={() => void handleSignOut()}
                            className="flex min-h-[44px] w-full items-center gap-2 rounded-xl px-2.5 text-left text-small font-semibold text-rose-300 transition-colors hover:bg-rose-500/12"
                          >
                            <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
                            <span>Cerrar sesión</span>
                          </button>
                        </div>
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>
              ) : (
                <button
                  type="button"
                  onClick={() => openAuthModal('login')}
                  aria-label="Iniciar sesión o crear cuenta"
                  className="inline-flex h-[42px] items-center justify-center gap-1.5 rounded-full bg-[#C8F135] px-3 text-small font-extrabold text-[#080C18] transition-opacity hover:opacity-90 sm:h-[44px] sm:px-3.5"
                >
                  <LogIn className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span className="hidden sm:inline">Iniciar sesión</span>
                </button>
              )}
            </div>
          </div>
        </header>

        {/* Filtros de Partidos (shadcn/ui): Mercado es la decisión principal (bandeja con
            pastilla lima); Liga y Periodo son secundarios y discretos. Desde 1024 px van en
            la misma fila y la fecha a la derecha; por debajo, una fila con scroll y
            «Más filtros» abre un Popover con Liga y Periodo. */}
        {activeView === 'senales' && (
          <div className="stage-dimmable-chrome filter-bar md:sticky md:top-14 md:z-30 lg:top-16">
            <div className="mx-auto flex max-w-7xl items-center gap-1.5 px-3.5 py-1.5 sm:gap-2 sm:px-8">
              {/* Interruptor Simple/PRO desde 640 px: fuera del carril, nunca se desplaza fuera de vista. */}
              <div className="hidden sm:flex">{viewModeToggle}</div>
              <div ref={filterScrollerRef} className="filter-rail edge-fade min-w-0 flex-1">
                <div className="filter-rail-track">
                  {viewMode === 'simple' ? (
                    <div className="filter-secondary-inline filter-secondary-inline--lead flex">{secondaryFilters}</div>
                  ) : (
                  <>
                  <div className="filter-group">
                    <span className="filter-group-label" aria-hidden="true">Mercado</span>
                    <ToggleGroup
                      aria-label="Seleccionar mercado"
                      value={baseMarket}
                      onValueChange={(v) => setBaseMarket(v as BaseMarketFilter)}
                    >
                      {BASE_MARKET_TABS.map((tab) => (
                        <ToggleGroupItem key={tab.id} value={tab.id}>
                          {baseMarket === tab.id && (
                            <motion.span
                              layoutId="marketFilterPill"
                              aria-hidden="true"
                              transition={prefersReducedMotion ? { duration: 0 } : FILTER_PILL_TRANSITION}
                              className="filter-option-pill"
                            />
                          )}
                          <span className="filter-option-label xl:hidden" data-label={tab.shortLabel}>
                            {tab.shortLabel}
                          </span>
                          <span className="filter-option-label hidden xl:inline-flex" data-label={tab.label}>
                            {tab.label}
                          </span>
                        </ToggleGroupItem>
                      ))}
                    </ToggleGroup>
                  </div>

                  <span aria-hidden="true" className="filter-rail-sep" />

                  {/* Escritorio: Liga y Periodo en línea, más discretos que Mercado. */}
                  <div className="filter-secondary-inline hidden lg:flex">{secondaryFilters}</div>

                  <Popover open={moreFiltersOpen} onOpenChange={setMoreFiltersOpen}>
                    <PopoverTrigger
                      aria-label={`Más filtros: liga ${
                        SPORT_TABS.find((t) => t.id === sportFilter)?.label ?? 'Todos'
                      }, periodo ${effectivePeriod === '1h' ? 'primera mitad' : 'partido completo'}`}
                      data-selected={secondaryFilterSummary !== null}
                      className="filter-day filter-more lg:hidden"
                    >
                      <SlidersHorizontal className="h-4 w-4 shrink-0 md:h-[18px] md:w-[18px]" aria-hidden="true" />
                      <span className="hidden whitespace-nowrap sm:inline">
                        {secondaryFilterSummary ?? 'Más filtros'}
                      </span>
                      <ChevronDown
                        className={`filter-more-chevron hidden h-3.5 w-3.5 shrink-0 sm:block ${moreFiltersOpen ? 'rotate-180' : ''}`}
                        aria-hidden="true"
                      />
                    </PopoverTrigger>
                    <PopoverContent
                      align="start"
                      aria-label="Más filtros: liga y periodo"
                      className="filter-popover w-max max-w-[calc(100vw-24px)]"
                    >
                      <div className="flex flex-col gap-3">{secondaryFilters}</div>
                    </PopoverContent>
                  </Popover>
                  </>
                  )}
                </div>
              </div>

              {dayOptions.length > 0 && (
                <div className="flex shrink-0 justify-end">
                  <DayFilterDropdown
                    dayOptions={dayOptions}
                    activeDayKey={activeDayKey}
                    totalCount={activeData?.signals.length ?? 0}
                    onSelectDay={setDaySelection}
                  />
                </div>
              )}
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
              className="mt-4 rounded-2xl border border-rose-400/35 bg-rose-500/12 px-4 py-3 text-body text-rose-200"
            >
              <strong>Aviso de sincronización:</strong> {error}.
            </div>
          )}

          {activeView === 'senales' && (
            <div className="stage-dimmable mt-3 flex items-center justify-between gap-2 sm:hidden">
              <span className="text-small simple-muted">
                {viewMode === 'simple' ? 'Vista Simple: solo qué apostar' : 'Vista PRO: análisis completo'}
              </span>
              {viewModeToggle}
            </div>
          )}

          {/* VIEW 1: SEÑALES · modo Simple (mismas jugadas del Top 5, en lenguaje llano) */}
          {activeView === 'senales' && viewMode === 'simple' && (
            <SimpleView
              signals={topFiveSignals}
              pool={landingSignals}
              heading={
                indexTopFive && !activeData ? topFiveHeadingFor(indexTopFive.activeDayKey) : topFiveHeading
              }
              loading={topFivePending}
              nowMs={nowMs}
              lastUpdatedAt={lastUpdatedAt}
              apiBaseUrl={API_BASE}
              staticMode={staticMode}
              trackedIds={trackedIds}
              trackedPicksById={trackedPicksById}
              bankroll={bankroll}
              currentBankrollMxn={liveBankrollSummary.currentBankrollMxn}
              oneUnitMxn={liveBankrollSummary.oneUnitMxn}
              onToggleTrack={handleToggleTrack}
              hasActiveFilters={anyNonDefaultFilter}
              onResetFilters={handleResetFilters}
            />
          )}

          {/* VIEW 1: SEÑALES · modo PRO */}
          {activeView === 'senales' && viewMode === 'pro' && (
            <>
              {/* Compact Trust Pill + Top 5 Horizontal Carousel */}
              <HeroMetrics
                clv={clvData}
                clv1h={clv1hData}
                periodFilter={effectivePeriod}
                marketFilter={marketFilter}
                topFiveSignals={topFiveSignals}
                totalGamesCount={indexTopFive ? indexTopFive.totalGames : topTotalGamesCount}
                actionableCount={indexTopFive ? indexTopFive.actionable : topActionableCount}
                sportFilter={sportFilter}
                topFiveHeading={
                  indexTopFive && !activeData
                    ? topFiveHeadingFor(indexTopFive.activeDayKey)
                    : topFiveHeading
                }
                nowMs={nowMs}
                lastUpdatedAt={lastUpdatedAt}
                apiBaseUrl={API_BASE}
                staticMode={staticMode}
                trackedIds={trackedIds}
                trackedPicksById={trackedPicksById}
                bankroll={bankroll}
                currentBankrollMxn={liveBankrollSummary.currentBankrollMxn}
                oneUnitMxn={liveBankrollSummary.oneUnitMxn}
                onToggleTrack={handleToggleTrack}
                onUpdateTrackedUnits={handleUpdateTrackedUnits}
                hasActiveFilters={anyNonDefaultFilter}
                onResetFilters={handleResetFilters}
                motionPaused={bgPaused}
                loading={firstPaintPending}
                topFiveLoading={topFivePending}
              />

              {/* Unified Modelo vs Mercado Split Workspace. Mientras el alto del Top 5 no se conoce
                  (tarjetas o aviso vacío), debajo solo hay reserva: así nada visible se mueve (CLS). */}
              {firstPaintPending ? (
                <div aria-hidden="true" className="mt-4 min-h-[100svh] sm:mt-6" />
              ) : (
              <section
                aria-label="Tablero Modelo vs Mercado"
                className="mt-4 space-y-3 sm:mt-6"
              >
                <div className="stage-dimmable flex flex-wrap items-center justify-between gap-2.5">
                  <h2 className="font-display-condensed text-display font-extrabold text-[#F8FAFC]">
                    MODELO VS MERCADO
                  </h2>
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
                ) : (
                  <ProjectionsTable
                    signals={dayFilteredSignals}
                    marketFilter={marketFilter}
                    nowMs={nowMs}
                    lastUpdatedAt={lastUpdatedAt}
                    apiBaseUrl={API_BASE}
                    staticMode={staticMode}
                    trackedIds={trackedIds}
                    trackedPicksById={trackedPicksById}
                    bankroll={bankroll}
                    currentBankrollMxn={liveBankrollSummary.currentBankrollMxn}
                    oneUnitMxn={liveBankrollSummary.oneUnitMxn}
                    newlySyncedPickIds={newlySyncedPickIds}
                    onToggleTrack={handleToggleTrack}
                    hasActiveFilters={anyNonDefaultFilter}
                    onResetFilters={handleResetFilters}
                  />
                )}
              </section>
              )}
            </>
          )}

          {/* VIEW 2: MIS PICKS */}
          {activeView === 'mispicks' && (
            <>
              {!authUser && (
                <CloudNotice
                  detail="Inicia sesión para respaldar y sincronizar tus picks, tu banca, el Reto Escalera y tu Quiniela en la nube sin perder nada."
                  onSignup={() => openAuthModal('signup')}
                />
              )}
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
                onResetAutoGrade={handleResetAutoGrade}
                onRemovePick={handleRemoveTracked}
                onClearAll={handleClearTracked}
                onImportBackup={handleImportTrackedBackup}
                onChangeLadderState={handleChangeLadderState}
                onNotify={pushToast}
                onOpenLadderTab={handleOpenLadderTab}
                onRefreshLadderSignals={() => void loadLadderSignals(true)}
                onGoToSignals={() => handleSelectView('senales')}
              />
            </>
          )}

          {/* VIEW 3: QUINIELA NFL (NOVIQUINIELA) */}
          {activeView === 'quiniela' && (
            <>
              {!authUser && (
                <CloudNotice
                  detail="Inicia sesión para respaldar y sincronizar tu Quiniela en tiempo real entre computadora y celular sin perder tus respuestas."
                  onSignup={() => openAuthModal('signup')}
                />
              )}
              <QuinielaSection
                data={quinielaData}
                nowMs={nowMs}
                loading={loading}
                savedBallot={quinielaBallot.items}
                onChangeBallot={handleChangeQuinielaBallot}
                onOpenHowItWorks={() => handleSelectView('como-funciona')}
                onNotify={pushToast}
              />
            </>
          )}

          {/* VIEW 4: AUDITORÍA */}
          {activeView === 'auditoria' && (
            <>
              <ClvAuditSection
                clvData={clvData}
                clv1hData={clv1hData}
                sportFilter={sportFilter}
                initialMarket={baseMarket}
                initialPeriod={effectivePeriod}
                onOpenHowItWorks={() => handleSelectView('como-funciona')}
              />
              <div className="elevated-card mt-6 flex flex-wrap items-center justify-between gap-3 rounded-2xl p-4 sm:p-5">
                <div>
                  <h3 className="text-body font-bold text-[#F8FAFC]">
                    ¿Quieres ver un ejemplo numérico paso a paso?
                  </h3>
                  <p className="mt-0.5 text-small text-[#CBD5E1]">
                    Consulta cómo calculamos las probabilidades y el monto sugerido, y el descargo completo.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => handleSelectView('como-funciona')}
                  className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/[0.16] bg-white/[0.04] px-4 py-2 text-small font-semibold text-[#C8F135] transition-colors hover:border-[#C8F135]/50"
                >
                  <span>Cómo funciona ODDSLOCK</span>
                  <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </div>
            </>
          )}

          {/* VIEW 5: CÓMO FUNCIONA */}
          {activeView === 'como-funciona' && (
            <HowItWorksPage
              clv={clvData}
              onOpenAudit={() => handleSelectView('auditoria')}
              onOpenSignals={() => handleSelectView('senales')}
            />
          )}
        </main>

        <footer className="stage-dimmable border-t border-white/[0.08] pt-6 pb-[calc(7rem+env(safe-area-inset-bottom,0px))] text-center text-small text-[#9CA3AF] lg:pb-8">
          <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-center gap-4 px-3.5 sm:justify-between sm:px-8">
            <div className="flex flex-wrap items-center justify-center gap-3">
              <p className="mono-nums">
                ODDSLOCK 利確 · Señales NFL, NBA y NHL con auditoría pública
              </p>
              <button
                type="button"
                onClick={() => handleSelectView('como-funciona')}
                className="font-semibold text-[#C8F135] underline-offset-4 hover:underline"
              >
                Cómo funciona y descargo
              </button>
              <button
                type="button"
                onClick={handleOpenLanding}
                className="font-medium text-[#8B9BB8] underline-offset-4 hover:text-[#CBD5E1] hover:underline"
              >
                Portada
              </button>
            </div>
            {!prefersReducedMotion && (
              <button
                type="button"
                onClick={() => setBgPaused((p) => !p)}
                className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/[0.12] bg-[#12141A] px-3.5 text-small font-medium text-[#D1D5DB] transition-colors hover:border-white/25 hover:text-[#F3F4F6]"
              >
                <MorphIcon stateKey={bgPaused ? 'paused' : 'playing'}>
                  {bgPaused ? (
                    <Play className="h-3.5 w-3.5" aria-hidden="true" />
                  ) : (
                    <Pause className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                </MorphIcon>
                <span>{bgPaused ? 'Activar fondo animado' : 'Pausar fondo animado'}</span>
              </button>
            )}
          </div>
        </footer>

        {/* Mobile-only floating neon pill navigation (centered, separated from the bottom edge) */}
        <nav aria-label="Navegación principal móvil" className="stage-dimmable-chrome neon-dock lg:hidden">
          <div className="neon-dock-pill">
            {mobileNavItems.map((item) => {
              const isCurrent = activeView === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  data-nav={item.id}
                  aria-current={isCurrent ? 'page' : undefined}
                  onClick={() => handleSelectView(item.id)}
                  className="neon-dock-item"
                >
                  <span className="relative inline-flex items-center justify-center">
                    <MorphIcon stateKey={isCurrent ? 'on' : 'off'} intensity={navMotionIntensity}>
                      <NeonNavIcon id={item.id as NeonNavId} />
                    </MorphIcon>
                    {item.badge !== undefined && (
                      <motion.span
                        key={`mob-${item.badge}-${badgePulseNonce}`}
                        initial={
                          badgePulseNonce > 0 && !prefersReducedMotion
                            ? { scale: 0.95, opacity: 0.7 }
                            : false
                        }
                        animate={{ scale: 1, opacity: 1 }}
                        transition={
                          prefersReducedMotion
                            ? { duration: 0 }
                            : { duration: 0.16, ease: EASE_STANDARD }
                        }
                        className="mono-nums neon-dock-badge"
                      >
                        {item.badge}
                      </motion.span>
                    )}
                  </span>
                  <span className="neon-dock-label">{item.label}</span>
                  {/* Indicador no solo de color (WCAG 1.4.1): línea con glow bajo la etiqueta activa */}
                  <span aria-hidden="true" className="neon-dock-underline" />
                </button>
              );
            })}
          </div>
        </nav>
          </>
        )}

        {/* Stacked Toast Notifications (shared across Landing Page & Dashboard) */}
        <div
          role="region"
          aria-label="Notificaciones"
          aria-live="polite"
          onMouseEnter={() => setToastsPaused(true)}
          onMouseLeave={() => setToastsPaused(false)}
          onFocusCapture={() => setToastsPaused(true)}
          onBlurCapture={() => setToastsPaused(false)}
          className="pointer-events-none fixed right-4 bottom-[calc(6rem+env(safe-area-inset-bottom,0px))] left-4 z-50 mx-auto w-[min(356px,calc(100vw-2rem))] lg:right-5 lg:bottom-5 lg:left-auto lg:mx-0"
        >
          <div className="relative flex flex-col-reverse">
            <AnimatePresence initial={false}>
              {toasts.map((toast, idx) => {
                const isFront = idx === 0;
                const yOffset = toastsPaused ? -(idx * 58) : -(idx * 12);
                const scaleVal = toastsPaused ? 1 : Math.max(0.88, 1 - idx * 0.05);
                return (
                  <motion.div
                    key={toast.id}
                    role="status"
                    initial={prefersReducedMotion ? false : { opacity: 0, y: 12, scale: 0.95 }}
                    animate={{
                      opacity: isFront || toastsPaused ? 1 : 0.72,
                      y: yOffset,
                      scale: scaleVal,
                      transition: prefersReducedMotion
                        ? { duration: 0 }
                        : { duration: 0.2, ease: EASE_STANDARD },
                    }}
                    exit={
                      prefersReducedMotion
                        ? { opacity: 0, transition: { duration: 0 } }
                        : {
                            opacity: 0,
                            y: 8,
                            scale: 0.95,
                            transition: { duration: PANEL_CLOSE_S, ease: EASE_STANDARD },
                          }
                    }
                    style={{ zIndex: 30 - idx }}
                    className={`depth-raised pointer-events-auto flex w-full items-center justify-between gap-2.5 rounded-2xl border border-[#C8F135]/45 bg-[#10192E] px-3.5 py-2.5 text-small shadow-xl ${
                      idx === 0 ? 'relative' : 'absolute inset-x-0 bottom-0'
                    }`}
                  >
                    <span
                      className={`mono-nums min-w-0 truncate font-semibold text-[#F8FAFC] ${
                        !isFront && !toastsPaused ? 'opacity-0' : 'opacity-100'
                      }`}
                    >
                      {toast.message}
                    </span>
                    {toast.actionLabel && toast.onAction && (isFront || toastsPaused) && (
                      <button
                        type="button"
                        onClick={() => {
                          toast.onAction?.();
                          dismissToast(toast.id);
                        }}
                        className="shrink-0 rounded-full bg-[#C8F135] px-2.5 py-1 text-caption font-bold text-[#080C18] transition-opacity hover:opacity-90"
                      >
                        {toast.actionLabel}
                      </button>
                    )}
                  </motion.div>
                );
              })}
            </AnimatePresence>
          </div>
        </div>

        {/* Auth Modal (shared between Landing Page and Dashboard) */}
        <AuthModal
          open={authModalOpen}
          initialMode={authModalMode}
          localPicksCount={trackedPicks.length}
          hasLocalLadder={
            ladderState.active !== null || ladderState.history.length > 0
          }
          localQuinielaCount={quinielaBallot.items.length}
          onClose={() => setAuthModalOpen(false)}
          onSuccess={handleAuthSuccess}
          onContinueGuest={showLandingPage ? handleExploreGuest : undefined}
        />
      </div>
    </MotionConfig>
  );
}
