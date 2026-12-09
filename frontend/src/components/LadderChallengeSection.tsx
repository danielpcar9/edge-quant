import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion, useReducedMotion } from 'framer-motion';
import {
  AlertTriangle,
  Check,
  CheckCheck,
  CheckCircle2,
  Flame,
  History,
  Pencil,
  Play,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Trash2,
  Trophy,
} from 'lucide-react';
import type { ActiveSignal } from '../types';
import { peekMotionIntensity, primeSuccessPulse } from '../utils/motionFrequency';
import { UNDO_DURATION_MS, UNDO_LABEL, type Notify } from '../utils/notify';
import { FieldHint, ODDS_FORMAT_ERROR, ODDS_FORMAT_HINT } from './FieldHint';
import { MorphIcon } from './MorphIcon';
import {
  computeLadderMetrics,
  computeNextStepStake,
  createLadderChallenge,
  getLadderLevel,
  getLadderLevelMeta,
  LADDER_LEVELS,
  marketShortLabel,
  projectLadderRoadmap,
  rankLadderCandidates,
  signalToLadderStep,
  type LadderChallenge,
  type LadderMode,
  type LadderState,
  type LadderStep,
  type LadderStepResult,
} from '../utils/ladderChallenge';
import { CELEBRATE_SPRING, EASE_STANDARD, PANEL_CLOSE_S } from '../utils/motion';
import { formatGameSchedule } from '../utils/timeFormat';
import {
  americanToDecimalNet,
  formatAmericanOdds,
  formatMxn,
  formatSignedMxn,
  roundMoney,
} from '../utils/trackedPicks';
import { AnimatedNumber } from './AnimatedNumber';
import { LadderProgressTrack } from './LadderProgressTrack';
import { MatchupLogos, TeamLogo } from './TeamLogo';

interface LadderChallengeSectionProps {
  /** Toast compartido: quitar escalón, descartar reto o borrar historial se deshacen con «Deshacer». */
  onNotify?: Notify;
  ladderState: LadderState;
  allSignals: ActiveSignal[];
  signalsLoading: boolean;
  mainBankrollMxn: number;
  nowMs: number;
  onChangeLadderState: (next: LadderState) => void;
  onRefreshSignals: () => void;
}

const INITIAL_PRESETS = [50, 100, 200, 500] as const;
const TARGET_MULTIPLIERS = [3, 5, 10] as const;
const ROADMAP_ODDS_PRESETS = [-150, -110, 100, 150, 200] as const;

const STEP_RESULT_PILLS: {
  value: LadderStepResult;
  label: string;
  activeClass: string;
}[] = [
  {
    value: 'pending',
    label: 'Pendiente',
    activeClass: 'border-white/25 bg-white/[0.10] text-[#F3F4F6]',
  },
  {
    value: 'win',
    label: 'Ganado',
    activeClass: 'border-teal-400/50 bg-teal-500/16 text-teal-300',
  },
  {
    value: 'loss',
    label: 'Perdido',
    activeClass: 'border-rose-400/45 bg-rose-500/14 text-rose-300',
  },
  {
    value: 'push',
    label: 'Empate',
    activeClass: 'border-amber-300/45 bg-amber-400/14 text-amber-200',
  },
];

function parseAmericanOddsInput(raw: string): number | null {
  const cleaned = raw.trim().replace(/[^\d+-]/g, '');
  if (!cleaned || cleaned === '+' || cleaned === '-') return null;
  const parsed = Number.parseInt(cleaned, 10);
  if (!Number.isFinite(parsed) || parsed === 0) return null;
  if (Math.abs(parsed) < 100 || Math.abs(parsed) > 10000) return null;
  return parsed;
}

export function LadderChallengeSection({
  ladderState,
  allSignals,
  signalsLoading,
  mainBankrollMxn,
  nowMs,
  onChangeLadderState,
  onRefreshSignals,
  onNotify,
}: LadderChallengeSectionProps) {
  const initInputId = useId();
  const targetInputId = useId();

  // Setup draft state (used when creating a new ladder)
  const [draftInitialMxn, setDraftInitialMxn] = useState<number>(100);
  const [draftTargetMxn, setDraftTargetMxn] = useState<number>(1000);
  // Errores solo de presentación (la validación de negocio no cambia).
  const initError = draftInitialMxn > 0 && draftInitialMxn < 10 ? 'El monto mínimo es $10' : null;
  const targetError =
    draftTargetMxn > 0 && draftInitialMxn > 0 && draftTargetMxn <= draftInitialMxn
      ? `El objetivo debe ser mayor que ${formatMxn(draftInitialMxn)}`
      : null;
  const [draftMode, setDraftMode] = useState<LadderMode>('vault');
  const [draftVaultPct, setDraftVaultPct] = useState<number>(25);
  const [roadmapOddsOverride, setRoadmapOddsOverride] = useState<number | null>(null);

  const [include1H, setInclude1H] = useState<boolean>(false);
  const [editingStepId, setEditingStepId] = useState<string | null>(null);
  const [oddsDraftByStepId, setOddsDraftByStepId] = useState<Record<string, string>>({});
  const [confirmingKey, setConfirmingKey] = useState<string | null>(null);
  const confirmTimerRef = useRef<number | null>(null);
  const [isLaunching, setIsLaunching] = useState(false);
  const prefersReducedMotion = useReducedMotion();

  useEffect(() => {
    return () => {
      if (confirmTimerRef.current !== null) {
        window.clearTimeout(confirmTimerRef.current);
      }
    };
  }, []);

  const active = ladderState.active;
  const metrics = useMemo(() => (active ? computeLadderMetrics(active) : null), [active]);

  // Exclude picks already added to the active ladder from suggestions
  const activeStepKeys = useMemo(() => {
    if (!active) return new Set<string>();
    return new Set(active.steps.map((s) => `${s.market}:${s.game_id}`));
  }, [active]);

  const { candidates, nearMisses } = useMemo(
    () =>
      rankLadderCandidates(allSignals, {
        include1H,
        nowMs,
        excludeIds: activeStepKeys,
      }),
    [allSignals, include1H, nowMs, activeStepKeys]
  );

  const topCandidate = candidates[0] ?? null;
  const draftLevel = getLadderLevel(draftMode, draftVaultPct);
  const activeLevelMeta = active
    ? getLadderLevelMeta(getLadderLevel(active.mode, active.vault_pct))
    : null;

  // Roadmap calculation (for active ladder OR pre-start setup preview)
  const roadmapParams = useMemo(() => {
    const refOdds = roadmapOddsOverride ?? (topCandidate?.signal.side_odds || -110);
    const refProb = topCandidate?.signal.cover_prob_pct ?? 57.0;
    if (active && metrics) {
      return {
        pot: metrics.activePotMxn,
        vault: metrics.vaultMxn,
        target: active.target_mxn,
        mode: active.mode,
        vaultPct: active.vault_pct,
        refOdds,
        refProb,
        startNum: metrics.nextStepNumber,
      };
    }
    return {
      pot: Math.max(10, draftInitialMxn),
      vault: 0,
      target: Math.max(draftInitialMxn * 1.25, draftTargetMxn),
      mode: draftMode,
      vaultPct: draftMode === 'vault' ? draftVaultPct : 0,
      refOdds,
      refProb,
      startNum: 1,
    };
  }, [
    active,
    metrics,
    topCandidate,
    roadmapOddsOverride,
    draftInitialMxn,
    draftTargetMxn,
    draftMode,
    draftVaultPct,
  ]);

  const roadmap = useMemo(
    () =>
      projectLadderRoadmap(
        roadmapParams.pot,
        roadmapParams.vault,
        roadmapParams.target,
        roadmapParams.mode,
        roadmapParams.vaultPct,
        roadmapParams.refOdds,
        roadmapParams.refProb,
        roadmapParams.startNum
      ),
    [roadmapParams]
  );

  const maxRecommendedInitMxn = roundMoney(Math.max(0, mainBankrollMxn * 0.05));
  const exceedsSafetyCap =
    !active && mainBankrollMxn > 0 && draftInitialMxn > maxRecommendedInitMxn + 0.01;

  // Historical ladder stats
  const historySummary = useMemo(() => {
    let wins = 0;
    let netPnl = 0;
    for (const h of ladderState.history) {
      const m = computeLadderMetrics(h);
      netPnl += m.netPnlMxn;
      if (h.status === 'completed' || h.status === 'cashed_out') wins += 1;
    }
    return {
      count: ladderState.history.length,
      positiveRuns: wins,
      netPnlMxn: roundMoney(netPnl),
    };
  }, [ladderState.history]);

  const [startPulse, setStartPulse] = useState<'' | 'mi-pulse' | 'mi-pulse-rare'>('');
  const startTimerRef = useRef<number | null>(null);
  useEffect(
    () => () => {
      if (startTimerRef.current !== null) window.clearTimeout(startTimerRef.current);
    },
    []
  );

  const commitStartLadder = () => {
    const nextChallenge = createLadderChallenge(
      draftInitialMxn,
      draftTargetMxn,
      draftMode,
      draftVaultPct
    );
    onChangeLadderState({ ...ladderState, active: nextChallenge });
    setIsLaunching(false);
  };

  /** Acción rara: anticipación breve (120 ms) + pulso celebratorio antes de iniciar el reto. */
  const handleStartLadder = () => {
    if (startTimerRef.current !== null || isLaunching) return;
    if (prefersReducedMotion) {
      commitStartLadder();
      return;
    }
    setIsLaunching(true);
    setStartPulse(primeSuccessPulse('ladder-start'));
    startTimerRef.current = window.setTimeout(() => {
      startTimerRef.current = null;
      setStartPulse('');
      commitStartLadder();
    }, 220);
  };

  const handlePickForNextStep = (signal: ActiveSignal) => {
    const baseChallenge: LadderChallenge =
      active ??
      createLadderChallenge(draftInitialMxn, draftTargetMxn, draftMode, draftVaultPct);
    const m = computeLadderMetrics(baseChallenge);
    if (m.hasPendingStep || m.isBusted || m.targetReached) return;
    const step = signalToLadderStep(signal, baseChallenge);
    if (step.stake_mxn <= 0) return;
    onChangeLadderState({
      ...ladderState,
      active: {
        ...baseChallenge,
        steps: [...baseChallenge.steps, step],
      },
    });
  };

  const handleUpdateStep = (stepId: string, patch: Partial<LadderStep>) => {
    if (!active) return;
    const nextSteps = active.steps.map((s) => (s.id === stepId ? { ...s, ...patch } : s));
    onChangeLadderState({
      ...ladderState,
      active: { ...active, steps: nextSteps },
    });
  };

  /** Undo, no confirm: guarda el estado previo y ofrece «Deshacer» en el toast. */
  const offerUndo = (message: string, snapshot: LadderState) => {
    onNotify?.({
      message,
      actionLabel: UNDO_LABEL,
      durationMs: UNDO_DURATION_MS,
      onAction: () => onChangeLadderState(snapshot),
    });
  };

  const handleRemoveStep = (stepId: string) => {
    if (!active) return;
    const removed = active.steps.find((s) => s.id === stepId);
    offerUndo(removed ? `Escalón #${removed.stepNumber} quitado` : 'Escalón quitado', ladderState);
    const filtered = active.steps
      .filter((s) => s.id !== stepId)
      .map((s, idx) => ({ ...s, stepNumber: idx + 1 }));
    onChangeLadderState({
      ...ladderState,
      active: { ...active, steps: filtered },
    });
  };

  const handleArchiveActive = (finalStatus: 'completed' | 'cashed_out' | 'busted') => {
    if (!active) return;
    const archived: LadderChallenge = {
      ...active,
      status: finalStatus,
      finished_at: new Date().toISOString(),
    };
    onChangeLadderState({
      active: null,
      history: [archived, ...ladderState.history],
    });
    setEditingStepId(null);
  };

  const handleDiscardActive = () => {
    if (!active) return;
    offerUndo('Reto cerrado', ladderState);
    if (active.steps.length > 0 && metrics) {
      const autoStatus = metrics.targetReached
        ? 'completed'
        : metrics.isBusted
          ? 'busted'
          : 'cashed_out';
      handleArchiveActive(autoStatus);
    } else {
      onChangeLadderState({ ...ladderState, active: null });
    }
  };

  const handleDeleteHistoryItem = (id: string) => {
    offerUndo('Reto borrado del historial', ladderState);
    onChangeLadderState({
      ...ladderState,
      history: ladderState.history.filter((h) => h.id !== id),
    });
  };

  const canAddNextStep = !active || (metrics !== null && !metrics.hasPendingStep && !metrics.isBusted && !metrics.targetReached);
  const currentStepLabel = active && metrics ? `Escalón #${metrics.nextStepNumber}` : 'Escalón #1';

  const handleSelectStepWithOvershoot = (signal: ActiveSignal) => {
    const key = `${signal.market}:${signal.game_id}`;
    if (!canAddNextStep || confirmingKey !== null) return;
    if (prefersReducedMotion) {
      handlePickForNextStep(signal);
      return;
    }
    primeSuccessPulse('save');
    setConfirmingKey(key);
    if (confirmTimerRef.current !== null) {
      window.clearTimeout(confirmTimerRef.current);
    }
    confirmTimerRef.current = window.setTimeout(() => {
      confirmTimerRef.current = null;
      handlePickForNextStep(signal);
      setConfirmingKey(null);
    }, 180);
  };

  return (
    <div className="space-y-4">
      {/* 1. SETUP OR ACTIVE LADDER HEADER CARD */}
      <div className="elevated-card rounded-2xl p-4 sm:rounded-3xl sm:p-6">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-white/[0.08] pb-4">
          <div>
            <p className="mono-nums text-small font-semibold tracking-[0.14em] text-[#9CA3AF] uppercase">
              Reto escalera · Dinero aparte
            </p>
            <h3 className="font-display-condensed mt-1 flex items-center gap-2 text-display font-extrabold text-[#F8FAFC]">
              <Flame className="h-5 w-5 text-[#C8F135]" aria-hidden="true" />
              <span>
                {active
                  ? `Escalera activa (${formatMxn(active.initial_mxn)} → ${formatMxn(active.target_mxn)})`
                  : 'Reto escalera'}
              </span>
            </h3>
            <p className="mt-1 text-small text-[#9CA3AF]">
              Presupuesto separado de tu dinero principal. Solo te sugiere partidos con buena oportunidad real de
              ganar, ajustando cada paso según la cuota para proteger ganancias.
            </p>
          </div>

          {active && metrics && (
            <div className="flex flex-wrap items-center gap-2">
              {metrics.canCashOut && (
                <button
                  type="button"
                  onClick={() => handleArchiveActive('cashed_out')}
                  className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-teal-400/50 bg-teal-500/16 px-3.5 py-2 text-small font-bold text-teal-300 transition-colors hover:border-teal-400/75"
                >
                  <ShieldCheck className="h-4 w-4" aria-hidden="true" />
                  <span>Cobrar {formatMxn(metrics.totalEquityMxn)}</span>
                </button>
              )}
              <button
                type="button"
                onClick={handleDiscardActive}
                className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.04] px-3 py-2 text-small font-medium text-[#D1D5DB] transition-colors hover:border-rose-400/45 hover:text-rose-300"
              >
                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{active.steps.length > 0 ? 'Cerrar reto' : 'Cancelar reto'}</span>
              </button>
            </div>
          )}
        </div>

        {/* SETUP FORM (when no active ladder) */}
        {!active ? (
          <div className="mt-4 space-y-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-12">
              {/* Initial Stake */}
              <div className="lg:col-span-3">
                <label htmlFor={initInputId} className="block text-small font-medium text-[#D1D5DB]">
                  Monto inicial (MXN)
                </label>
                <div className="money-field mt-1.5">
                <span className="money-prefix mono-nums text-body" aria-hidden="true">$</span>
                <input
                  id={initInputId}
                  type="number"
                  min="10"
                  step="50"
                  inputMode="decimal"
                  placeholder="100"
                  aria-describedby={`${initInputId}-hint`}
                  aria-invalid={initError ? true : undefined}
                  value={draftInitialMxn === 0 ? '' : draftInitialMxn}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    if (Number.isFinite(v) && v >= 0) {
                      setDraftInitialMxn(v);
                      if (draftTargetMxn <= v) {
                        setDraftTargetMxn(Math.max(100, v * 5));
                      }
                    }
                  }}
                  className={`mono-nums w-full rounded-xl border border-white/[0.14] bg-[#090A0D]/75 px-3 py-2 text-body text-[#F3F4F6] ${initError ? 'input-invalid' : ''}`}
                />
                </div>
                <FieldHint id={`${initInputId}-hint`} hint="En pesos, sin centavos: $100" error={initError} />
                <div className="mt-1.5 flex flex-wrap gap-1">
                  {INITIAL_PRESETS.map((amt) => (
                    <button
                      key={amt}
                      type="button"
                      onClick={() => {
                        setDraftInitialMxn(amt);
                        if (draftTargetMxn <= amt) setDraftTargetMxn(amt * 5);
                      }}
                      className={`mono-nums min-h-[44px] rounded-md border px-2 text-caption font-semibold transition-colors ${
                        draftInitialMxn === amt
                          ? 'border-[#C8F135]/55 bg-[#C8F135]/14 text-[#C8F135]'
                          : 'border-white/[0.10] bg-white/[0.03] text-[#9CA3AF] hover:text-[#F3F4F6]'
                      }`}
                    >
                      ${amt}
                    </button>
                  ))}
                </div>
              </div>

              {/* Target Goal */}
              <div className="lg:col-span-3">
                <label htmlFor={targetInputId} className="block text-small font-medium text-[#D1D5DB]">
                  Objetivo de la escalera (MXN)
                </label>
                <div className="money-field mt-1.5">
                  <span className="money-prefix mono-nums text-body" aria-hidden="true">$</span>
                  <input
                    id={targetInputId}
                    type="number"
                    min="20"
                    step="100"
                    inputMode="decimal"
                    placeholder="1000"
                    aria-describedby={`${targetInputId}-hint`}
                    aria-invalid={targetError ? true : undefined}
                    value={draftTargetMxn === 0 ? '' : draftTargetMxn}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (Number.isFinite(v) && v >= 0) setDraftTargetMxn(v);
                    }}
                    className={`mono-nums w-full rounded-xl border border-white/[0.14] bg-[#090A0D]/75 px-3 py-2 text-body text-[#F3F4F6] ${targetError ? 'input-invalid' : ''}`}
                  />
                </div>
                <FieldHint id={`${targetInputId}-hint`} hint="Mayor que el monto inicial: $1,000" error={targetError} />
                <div className="mt-1.5 flex flex-wrap gap-1">
                  {TARGET_MULTIPLIERS.map((mult) => {
                    const targetVal = roundMoney(Math.max(10, draftInitialMxn) * mult);
                    const isSel = Math.abs(draftTargetMxn - targetVal) < 0.01;
                    return (
                      <button
                        key={mult}
                        type="button"
                        onClick={() => setDraftTargetMxn(targetVal)}
                        className={`mono-nums min-h-[44px] rounded-md border px-2 text-caption font-semibold transition-colors ${
                          isSel
                            ? 'border-[#C8F135]/55 bg-[#C8F135]/14 text-[#C8F135]'
                            : 'border-white/[0.10] bg-white/[0.03] text-[#9CA3AF] hover:text-[#F3F4F6]'
                        }`}
                      >
                        {mult}× ({formatMxn(targetVal)})
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Nivel de riesgo (Conservador / Normal / Agresiva) */}
              <div className="sm:col-span-2 lg:col-span-6">
                <p className="text-small font-medium text-[#D1D5DB]">Nivel de riesgo</p>
                <div className="mt-1.5 grid grid-cols-1 gap-1.5 sm:grid-cols-3">
                  {LADDER_LEVELS.map((lvl) => {
                    const isSel = draftLevel === lvl.id;
                    return (
                      <button
                        key={lvl.id}
                        type="button"
                        aria-pressed={isSel}
                        onClick={() => {
                          setDraftMode(lvl.mode);
                          setDraftVaultPct(lvl.vaultPct);
                        }}
                        className={`flex min-h-[44px] min-w-0 flex-col items-start justify-start overflow-hidden rounded-xl border px-2.5 py-2 text-left text-small font-semibold transition-colors ${
                          isSel
                            ? 'border-[#C8F135]/55 bg-[#C8F135]/14 text-[#C8F135]'
                            : 'border-white/[0.12] bg-white/[0.03] text-[#D1D5DB] hover:border-white/25'
                        }`}
                      >
                        <span className="flex w-full flex-wrap items-center justify-between gap-x-1.5 gap-y-1">
                          <span className="min-w-0">{lvl.label}</span>
                          {lvl.id === 'normal' && (
                            <span className="max-w-full shrink-0 rounded-full border border-[#C8F135]/40 bg-[#C8F135]/12 px-1.5 py-0.5 text-caption leading-none font-bold text-[#C8F135]">
                              Recomendado
                            </span>
                          )}
                        </span>
                        <span className="mt-1 block text-caption font-normal text-[#9CA3AF]">
                          {lvl.shortDesc}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Safety Guardrail Warning (>5% of main bankroll) */}
            {exceedsSafetyCap && (
              <div
                role="alert"
                className="flex items-start gap-2 rounded-xl border border-amber-300/45 bg-amber-400/12 px-3.5 py-2.5 text-small text-amber-200"
              >
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                <p>
                  Tu dinero inicial ({formatMxn(draftInitialMxn)}) es más alto de lo recomendable frente a tu
                  presupuesto principal ({formatMxn(mainBankrollMxn)}). Para cuidar tu dinero, empieza con máximo{' '}
                  <strong>{formatMxn(maxRecommendedInitMxn)}</strong>.
                </p>
              </div>
            )}

            {/* Visual Step-Ladder Preview Track */}
            <LadderProgressTrack
              active={null}
              metrics={null}
              projectedSteps={roadmap.steps}
              mode={roadmapParams.mode}
              vaultPct={roadmapParams.vaultPct}
              targetMxn={roadmapParams.target}
              overallSurvivalPct={roadmap.overallSurvivalPct}
            />

            {/* Quick Pre-start Summary + CTA */}
            <div className="navy-inset flex flex-wrap items-center justify-between gap-3 rounded-xl px-3.5 py-3">
              <div className="mono-nums space-y-0.5 text-small text-[#D1D5DB]">
                <p>
                  Plan estimado: <strong className="text-[#F3F4F6]">{roadmap.stepsRemaining} escalones</strong>{' '}
                  para ir de <strong>{formatMxn(draftInitialMxn)}</strong> a{' '}
                  <strong className="text-[#C8F135]">{formatMxn(draftTargetMxn)}</strong> (con cuota{' '}
                  {formatAmericanOdds(roadmapParams.refOdds)})
                </p>
                <p className="text-caption text-[#9CA3AF]">
                  Probabilidad realista de completar los {roadmap.stepsRemaining} pasos seguidos:{' '}
                  <strong className="text-[#F3F4F6]">{roadmap.overallSurvivalPct.toFixed(1)}%</strong> · En el
                  último escalón solo arriesgas lo mínimo para llegar a la meta.
                </p>
              </div>

              <button
                type="button"
                disabled={isLaunching}
                data-launching={isLaunching ? 'true' : undefined}
                onClick={handleStartLadder}
                className={`btn-launch-anticipate mi-thumb-cta-block cta-close-shadow inline-flex min-h-[44px] items-center gap-1.5 rounded-full bg-[#C8F135] px-4 py-2 text-small font-bold text-[#090A0D] transition-opacity hover:opacity-90 disabled:opacity-90 sm:w-auto ${startPulse}`}
              >
                <Play className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Iniciar reto escalera</span>
              </button>
            </div>
          </div>
        ) : (
          /* ACTIVE LADDER DASHBOARD */
          metrics && (
            <motion.div
              initial={prefersReducedMotion ? false : { opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={
                prefersReducedMotion
                  ? { duration: 0 }
                  : { duration: 0.24, ease: EASE_STANDARD }
              }
              className="mi-reveal mt-4 space-y-4"
            >
              {/* Stop-rule Banners */}
              {metrics.targetReached && (
                <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#C8F135]/55 bg-[#C8F135]/14 px-4 py-3">
                  <div className="flex items-start gap-2.5 text-small">
                    <Trophy className="ladder-step-celebrate mt-0.5 h-5 w-5 shrink-0 text-[#C8F135]" aria-hidden="true" />
                    <div>
                      <p className="text-body font-bold text-[#F3F4F6]">
                        ¡Meta cumplida! Detente aquí y cobra tu escalera.
                      </p>
                      <p className="mono-nums mt-0.5 text-[#D1D5DB]">
                        Llegaste a <strong>{formatMxn(metrics.totalEquityMxn)}</strong> (ganancia neta{' '}
                        <strong className="text-teal-300">{formatSignedMxn(metrics.netPnlMxn)}</strong> en{' '}
                        {metrics.wins} aciertos).
                      </p>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => handleArchiveActive('completed')}
                    className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full bg-[#C8F135] px-4 py-2 text-small font-bold text-[#090A0D]"
                  >
                    <CheckCircle2 className="h-4 w-4" aria-hidden="true" />
                    <span>Completar y archivar</span>
                  </button>
                </div>
              )}

              {metrics.isBusted && (
                <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-400/45 bg-rose-500/14 px-4 py-3">
                  <div className="text-small">
                    <p className="text-body font-bold text-rose-300">Escalera detenida por pérdida en escalón</p>
                    <p className="mono-nums mt-0.5 text-[#D1D5DB]">
                      {metrics.vaultMxn > 0
                        ? `Tu guardado seguro protegió ${formatMxn(metrics.vaultMxn)} (resultado neto ${formatSignedMxn(metrics.netPnlMxn)}).`
                        : `Pérdida limitada a tu dinero inicial (${formatMxn(active.initial_mxn)}), sin tocar tu presupuesto principal.`}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => handleArchiveActive('busted')}
                    className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-rose-400/50 bg-rose-500/20 px-4 py-2 text-small font-bold text-rose-200"
                  >
                    <span>Archivar e iniciar nueva</span>
                  </button>
                </div>
              )}

              {!metrics.targetReached && !metrics.isBusted && metrics.houseMoneyUnlocked && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-teal-400/40 bg-teal-500/14 px-3.5 py-2.5 text-small text-teal-200">
                  <span className="flex items-center gap-2">
                    <ShieldCheck className="h-4 w-4 shrink-0 text-teal-300" aria-hidden="true" />
                    <span>
                      <strong>Ya recuperaste tu dinero inicial:</strong> tienes {formatMxn(metrics.vaultMxn)}{' '}
                      guardados seguros (más que tus {formatMxn(active.initial_mxn)} iniciales). Ya no puedes
                      perder dinero en este reto.
                    </span>
                  </span>
                </div>
              )}

              {/* Progress bar */}
              <div>
                <div className="mono-nums flex items-center justify-between text-small">
                  <span className="text-[#9CA3AF]">
                    Progreso hacia {formatMxn(active.target_mxn)} (Nivel {activeLevelMeta?.label ?? 'Normal'})
                  </span>
                  <strong className="text-[#C8F135]">{metrics.progressPct.toFixed(1)}%</strong>
                </div>
                <div className="mt-1.5 h-2.5 w-full overflow-hidden rounded-full bg-white/[0.08]">
                  <div
                    className="h-full rounded-full bg-[#C8F135] transition-[width] duration-250 motion-reduce:transition-none"
                    style={{ width: `${Math.max(3, metrics.progressPct)}%` }}
                  />
                </div>
              </div>

              {/* Visual Step-Ladder Progress Track */}
              <LadderProgressTrack
                active={active}
                metrics={metrics}
                projectedSteps={roadmap.steps}
                mode={active.mode}
                vaultPct={active.vault_pct}
                targetMxn={active.target_mxn}
                overallSurvivalPct={roadmap.overallSurvivalPct}
              />

              {/* 4 KPI tiles (unified midnight-navy tokens) */}
              <div className="grid grid-cols-2 gap-2.5 lg:grid-cols-4">
                <div className="navy-inset rounded-xl p-3">
                  <p className="text-caption font-medium text-[#8B9BB8]">En juego (siguiente paso)</p>
                  <p className="mono-nums mt-1 text-title font-bold text-[#F8FAFC]">
                    <AnimatedNumber
                      value={metrics.activePotMxn}
                      format={formatMxn}
                      durationMs={260}
                    />
                  </p>
                  <p className="mono-nums mt-0.5 text-caption text-[#8B9BB8]">
                    Faltan {formatMxn(metrics.remainingToTargetMxn)} para tu meta
                  </p>
                </div>

                <div className="navy-inset rounded-xl p-3">
                  <p className="text-caption font-medium text-[#8B9BB8]">Guardado seguro</p>
                  <p className="mono-nums mt-1 text-title font-bold text-teal-300">
                    <AnimatedNumber
                      value={metrics.vaultMxn}
                      format={formatMxn}
                      durationMs={260}
                    />
                  </p>
                  <p className="mono-nums mt-0.5 text-caption text-[#8B9BB8]">
                    {active.mode === 'vault'
                      ? `Guarda ${active.vault_pct}% de cada ganancia`
                      : 'Reinvierte todo para ir rápido'}
                  </p>
                </div>

                <div className="navy-inset rounded-xl p-3">
                  <p className="text-caption font-medium text-[#8B9BB8]">Total acumulado</p>
                  <p className="mono-nums mt-1 text-title font-bold text-[#F8FAFC]">
                    <AnimatedNumber
                      value={metrics.totalEquityMxn}
                      format={formatMxn}
                      durationMs={260}
                    />
                  </p>
                  <p
                    className={`mono-nums mt-0.5 text-caption font-semibold ${
                      metrics.netPnlMxn > 0
                        ? 'text-teal-300'
                        : metrics.netPnlMxn < 0
                          ? 'text-rose-300'
                          : 'text-[#8B9BB8]'
                    }`}
                  >
                    Ganancia neta{' '}
                    <AnimatedNumber
                      value={metrics.netPnlMxn}
                      format={formatSignedMxn}
                      durationMs={240}
                    />
                  </p>
                </div>

                <div className="navy-inset rounded-xl p-3">
                  <p className="text-caption font-medium text-[#8B9BB8]">Paso actual</p>
                  <p className="mono-nums mt-1 text-title font-bold text-[#C8F135]">
                    {metrics.targetReached ? '¡Meta!' : `#${metrics.nextStepNumber}`}
                  </p>
                  <p className="mono-nums mt-0.5 text-caption text-[#8B9BB8]">
                    {metrics.wins} ganados · {metrics.losses} perdidos · ~{roadmap.stepsRemaining} restantes
                  </p>
                </div>
              </div>
            </motion.div>
          )
        )}
      </div>

      {/* 2. EV+ LADDER PICK SUGGESTIONS ENGINE */}
      <div className="elevated-card rounded-2xl p-4 sm:rounded-3xl sm:p-6">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-white/[0.08] pb-3.5">
          <div>
            <p className="mono-nums text-small font-semibold tracking-[0.14em] text-[#9CA3AF] uppercase">
              Mejores jugadas para tu {currentStepLabel}
            </p>
            <h3 className="font-display-condensed mt-1 flex items-center gap-2 text-display font-extrabold text-[#F8FAFC]">
              <Sparkles className="h-5 w-5 text-[#C8F135]" aria-hidden="true" />
              <span>Partidos recomendados para tu escalera</span>
            </h3>
            <p className="mt-1 text-small text-[#9CA3AF]">
              Ordenados de mayor probabilidad y mejor ventaja, calculando cuánto apostar según la cuota para cuidar
              tu dinero.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              aria-pressed={include1H}
              onClick={() => setInclude1H((v) => !v)}
              className={`min-h-[44px] rounded-full border px-3 py-1.5 text-small font-semibold transition-colors ${
                include1H
                  ? 'border-sky-400/45 bg-sky-500/14 text-sky-300'
                  : 'border-white/[0.14] bg-white/[0.04] text-[#D1D5DB] hover:border-white/30'
              }`}
            >
              {include1H ? '1H incluido ✓' : 'Incluir 1H'}
            </button>

            <button
              type="button"
              onClick={onRefreshSignals}
              disabled={signalsLoading}
              className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.04] px-3 py-1.5 text-small font-medium text-[#D1D5DB] hover:border-white/30 hover:text-[#F3F4F6] disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${signalsLoading ? 'animate-spin' : ''}`}
                aria-hidden="true"
              />
              <span>{signalsLoading ? 'Escaneando...' : 'Escanear'}</span>
            </button>
          </div>
        </div>

        {active && metrics?.hasPendingStep && (
          <div className="mt-3 rounded-xl border border-sky-400/45 bg-sky-500/14 px-3.5 py-2.5 text-small text-sky-300">
            Tienes un escalón pendiente en curso. Marca su resultado abajo antes de asignar el siguiente escalón
            (así nunca encadenas dos partidos al mismo tiempo).
          </div>
        )}

        {signalsLoading && allSignals.length === 0 ? (
          <div className="mt-4 space-y-2.5">
            <div className="h-28 animate-pulse rounded-xl bg-white/[0.04]" />
            <div className="h-20 animate-pulse rounded-xl bg-white/[0.04]" />
          </div>
        ) : candidates.length > 0 ? (
          <div className="mt-4 space-y-3">
            {candidates.slice(0, 6).map((cand, idx) => {
              const s = cand.signal;
              const candKey = `${s.market}:${s.game_id}`;
              const isConfirming = confirmingKey === candKey;
              const isTop = idx === 0;
              const sched = formatGameSchedule(s.commence_time, nowMs);
              const oddsStr = formatAmericanOdds(s.side_odds);
              const isSpreadOrMl =
                s.market === 'moneyline' || s.market === 'spreads' || s.market === 'spreads_1h';
              const stepPlan = computeNextStepStake(
                roadmapParams.pot,
                roadmapParams.vault,
                roadmapParams.target,
                roadmapParams.mode,
                roadmapParams.vaultPct,
                s.side_odds || -110
              );

              return (
                <article
                  key={`${s.market}:${s.game_id}`}
                  className={`rounded-2xl border p-3.5 sm:p-4 ${
                    isTop
                      ? 'border-[#C8F135]/55 bg-[#C8F135]/10'
                      : 'border-white/[0.10] bg-[#090A0D]/55'
                  }`}
                >
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="flex min-w-0 items-center gap-3">
                      {isSpreadOrMl ? (
                        <TeamLogo sport={s.sport} team={s.recommended_team} size={34} />
                      ) : (
                        <MatchupLogos
                          sport={s.sport}
                          awayTeam={s.away_team}
                          homeTeam={s.home_team}
                          size={28}
                        />
                      )}
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-1.5">
                          {isTop && (
                            <span className="rounded-full bg-[#C8F135] px-2 py-0.5 text-caption font-bold text-[#090A0D]">
                              #1 Mejor para {currentStepLabel}
                            </span>
                          )}
                          <span
                            className={`mono-nums rounded-full border px-2 py-0.5 text-caption font-bold ${
                              s.verdict === 'PICK'
                                ? 'border-teal-400/50 bg-teal-500/16 text-teal-300'
                                : 'border-amber-300/45 bg-amber-400/14 text-amber-200'
                            }`}
                          >
                            {s.verdict === 'PICK' ? `PICK T${s.tier}` : 'VALOR'}
                          </span>
                          <span className="mono-nums rounded-md border border-white/[0.12] bg-white/[0.04] px-1.5 py-0.5 text-caption font-semibold text-[#D1D5DB]">
                            {s.sport} · {cand.marketLabel}
                          </span>
                        </div>

                        <p className="mt-1 flex flex-wrap items-center gap-2 text-body font-bold text-[#F3F4F6]">
                          <span>{s.recommended_side}</span>
                          <span className="num text-small font-semibold text-[#C8F135]">{oddsStr}</span>
                        </p>
                        <p className="mono-nums text-small text-[#9CA3AF]">
                          {s.away_team} @ {s.home_team} · {sched.fullLabel}
                        </p>
                      </div>
                    </div>

                    <button
                      type="button"
                      disabled={
                        (!canAddNextStep && !isConfirming) ||
                        (confirmingKey !== null && !isConfirming)
                      }
                      onClick={() => handleSelectStepWithOvershoot(s)}
                      className={`btn-overshoot mi-thumb-cta inline-flex min-h-[44px] shrink-0 items-center gap-1.5 rounded-full px-4 py-2 text-small font-bold transition-colors disabled:opacity-40 ${
                        isConfirming
                          ? 'btn-overshoot-pop bg-[#C8F135] text-[#090A0D]'
                          : isTop
                            ? 'bg-[#C8F135] text-[#090A0D] hover:opacity-90'
                            : 'border border-[#C8F135]/50 bg-[#C8F135]/14 text-[#C8F135] hover:bg-[#C8F135]/20'
                      }`}
                    >
                      <MorphIcon stateKey={isConfirming ? 'done' : 'idle'} intensity={peekMotionIntensity('save')}>
                        {isConfirming ? (
                          <CheckCheck className="h-4 w-4" aria-hidden="true" />
                        ) : (
                          <Check className="h-4 w-4" aria-hidden="true" />
                        )}
                      </MorphIcon>
                      <span>{`Elegir para ${currentStepLabel}`}</span>
                    </button>
                  </div>

                  {/* Plain-Spanish confidence + Exact Step Payout */}
                  <div className="mono-nums mt-3 grid grid-cols-1 gap-2 border-t border-white/[0.08] pt-2.5 text-small sm:grid-cols-2">
                    <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[#D1D5DB]">
                      <span>
                        Prob. estimada:{' '}
                        <strong className="text-[#F3F4F6]">~{s.cover_prob_pct.toFixed(0)}%</strong>
                      </span>
                      <span className="rounded-full border border-[#C8F135]/40 bg-[#C8F135]/12 px-2 py-0.5 text-caption font-bold text-[#C8F135]">
                        {s.ev_pct >= 7 ? 'Ventaja muy clara' : 'Buena ventaja'}
                      </span>
                    </div>

                    {stepPlan.stakeMxn > 0 && (
                      <div className="space-y-0.5 text-left sm:text-right">
                        <p>
                          <span className="text-[#9CA3AF]">Apuesta sugerida: </span>
                          <strong className="text-[#F3F4F6]">{formatMxn(stepPlan.stakeMxn)}</strong>
                          <span className="text-[#9CA3AF]"> → Si ganas: </span>
                          <strong className="text-teal-300">+{formatMxn(stepPlan.projectedNetProfitMxn)}</strong>
                        </p>
                        <p className="flex flex-wrap items-center gap-1.5 text-caption text-[#9CA3AF] sm:justify-end">
                          {stepPlan.projectedVaultAddMxn > 0 && (
                            <span className="text-teal-300">
                              Guardas {formatMxn(stepPlan.projectedVaultAddMxn)} seguros
                            </span>
                          )}
                          {!stepPlan.isFinalStepCapped && stepPlan.reserveKeptMxn >= 1 && (
                            <span className="rounded-full border border-sky-400/35 bg-sky-500/12 px-2 py-0.5 text-caption font-semibold text-sky-300">
                              Proteges {formatMxn(stepPlan.reserveKeptMxn)} de colchón
                            </span>
                          )}
                          {stepPlan.isFinalStepCapped && (
                            <span className="rounded-full border border-teal-400/45 bg-teal-500/14 px-2 py-0.5 text-caption font-bold text-teal-300">
                              Último paso: solo arriesgas lo justo para la meta
                            </span>
                          )}
                        </p>
                      </div>
                    )}
                  </div>

                  {/* Risk warnings: >70% contra money or >72h to kickoff */}
                  {cand.warnings.length > 0 && (
                    <div className="mt-2 flex flex-wrap items-center gap-1.5">
                      {cand.warnings.map((warn) => (
                        <span
                          key={warn}
                          className="mono-nums inline-flex items-center gap-1 rounded-full border border-amber-300/45 bg-amber-400/12 px-2.5 py-0.5 text-caption font-semibold text-amber-200"
                        >
                          <AlertTriangle className="h-3 w-3 shrink-0" aria-hidden="true" />
                          <span>{warn}</span>
                        </span>
                      ))}
                    </div>
                  )}
                </article>
              );
            })}
          </div>
        ) : (
          /* NO ELIGIBLE PICKS TODAY -> PROTECT THE LADDER! */
          <div className="mt-4 space-y-3">
            <div className="rounded-2xl border border-amber-300/40 bg-amber-400/12 p-4">
              <p className="flex items-center gap-2 text-body font-bold text-amber-200">
                <ShieldCheck className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>Hoy NO juegues escalera — espera un mejor spot</span>
              </p>
              <p className="mt-1 text-small leading-relaxed text-[#D1D5DB]">
                Hoy ningún partido tiene una ventaja lo bastante clara y segura para arriesgar tu racha. En un
                reto escalera, esperar un día sin buenas jugadas protege tu dinero.
              </p>
            </div>

            {nearMisses.length > 0 && (
              <details className="rounded-xl border border-white/[0.08] bg-[#090A0D]/55 px-3.5 py-2 text-small">
                <summary className="min-h-[44px] cursor-pointer font-semibold text-[#D1D5DB] select-none hover:text-[#C8F135]">
                  Ver candidatos cercanos descartados ({nearMisses.length})
                </summary>
                <ul className="mt-2 divide-y divide-white/[0.06] border-t border-white/[0.08] pt-2">
                  {nearMisses.map((nm) => (
                    <li
                      key={`${nm.signal.market}:${nm.signal.game_id}`}
                      className="flex flex-wrap items-center justify-between gap-2 py-2"
                    >
                      <span className="font-semibold text-[#F3F4F6]">
                        {nm.signal.recommended_side}{' '}
                        <span className="mono-nums font-normal text-[#9CA3AF]">
                          ({nm.signal.sport} · {marketShortLabel(nm.signal.market)} ·{' '}
                          {formatAmericanOdds(nm.signal.side_odds)})
                        </span>
                      </span>
                      <span className="mono-nums text-caption text-rose-300">
                        Descartado: {nm.reasons.join(' · ')}
                      </span>
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </div>
        )}
      </div>

      {/* 3. STEP-BY-STEP ROADMAP PROJECTION */}
      {roadmap.steps.length > 0 && (
        <div className="elevated-card rounded-2xl p-4 sm:rounded-3xl sm:p-6">
          <div className="flex flex-wrap items-end justify-between gap-2 border-b border-white/[0.08] pb-3">
            <div>
              <p className="mono-nums text-small font-semibold tracking-[0.14em] text-[#9CA3AF] uppercase">
                Plan paso a paso
              </p>
              <h3 className="mt-0.5 text-body font-bold text-[#F3F4F6] sm:text-title">
                Cuánto apostar en cada escalón hasta llegar a {formatMxn(roadmapParams.target)}
              </h3>
            </div>
            <p className="mono-nums text-small text-[#9CA3AF]">
              Cuota de referencia {formatAmericanOdds(roadmapParams.refOdds)} · Prob. de llegar:{' '}
              <strong className="text-[#C8F135]">{roadmap.overallSurvivalPct.toFixed(1)}%</strong>
            </p>
          </div>

          <div className="mt-3 flex flex-wrap items-center gap-1.5">
            <span className="text-caption font-medium text-[#9CA3AF]">Simular con cuota:</span>
            <button
              type="button"
              onClick={() => setRoadmapOddsOverride(null)}
              className={`min-h-[44px] rounded-full border px-2.5 text-caption font-semibold transition-colors ${
                roadmapOddsOverride === null
                  ? 'border-[#C8F135]/55 bg-[#C8F135]/14 text-[#C8F135]'
                  : 'border-white/[0.12] bg-white/[0.03] text-[#D1D5DB] hover:border-white/25'
              }`}
            >
              Auto ({formatAmericanOdds(topCandidate?.signal.side_odds || -110)})
            </button>
            {ROADMAP_ODDS_PRESETS.map((odd) => {
              const isSel = roadmapOddsOverride === odd;
              return (
                <button
                  key={odd}
                  type="button"
                  onClick={() => setRoadmapOddsOverride(odd)}
                  className={`num min-h-[44px] rounded-full border px-2.5 text-caption font-semibold transition-colors ${
                    isSel
                      ? 'border-[#C8F135]/55 bg-[#C8F135]/14 text-[#C8F135]'
                      : 'border-white/[0.12] bg-white/[0.03] text-[#D1D5DB] hover:border-white/25'
                  }`}
                >
                  {formatAmericanOdds(odd)}
                </button>
              );
            })}
          </div>

          <div className="mt-3 overflow-x-auto rounded-xl border border-white/[0.08] bg-[#090A0D]/55">
            <table className="w-full min-w-[480px] border-collapse text-left text-small">
              <thead>
                <tr className="border-b border-white/[0.08] text-[#9CA3AF]">
                  <th scope="col" className="px-3 py-2 font-semibold">
                    Escalón
                  </th>
                  <th scope="col" className="px-2 py-2 text-right font-semibold">
                    Apuesta sugerida
                  </th>
                  <th scope="col" className="px-2 py-2 text-right font-semibold">
                    Si ganas
                  </th>
                  <th scope="col" className="px-2 py-2 text-right font-semibold">
                    Guardado / Colchón
                  </th>
                  <th scope="col" className="px-2 py-2 text-right font-semibold">
                    Total
                  </th>
                  <th scope="col" className="px-3 py-2 text-right font-semibold">
                    Prob. de llegar
                  </th>
                </tr>
              </thead>
              <tbody className="mono-nums divide-y divide-white/[0.06]">
                {roadmap.steps.map((st, i) => (
                  <tr
                    key={st.stepNumber}
                    className={i === 0 ? 'bg-[#C8F135]/10 text-[#F3F4F6]' : 'text-[#D1D5DB]'}
                  >
                    <td className="px-3 py-2 font-bold">
                      #{st.stepNumber}
                      {st.isFinalStepCapped && (
                        <span className="ml-1.5 rounded-full border border-teal-400/45 bg-teal-500/14 px-1.5 py-0.5 text-caption font-semibold text-teal-300">
                          Solo lo justo
                        </span>
                      )}
                    </td>
                    <td className="px-2 py-2 text-right font-bold text-[#F3F4F6]">
                      {formatMxn(st.stakeMxn)}
                    </td>
                    <td className="px-2 py-2 text-right font-semibold text-teal-300">
                      +{formatMxn(st.netProfitMxn)}
                    </td>
                    <td className="px-2 py-2 text-right text-caption">
                      {st.vaultAddMxn > 0 && (
                        <span className="block text-teal-300">+{formatMxn(st.vaultAddMxn)} guardado</span>
                      )}
                      {st.reserveKeptMxn >= 1 && (
                        <span className="block text-sky-300">{formatMxn(st.reserveKeptMxn)} colchón</span>
                      )}
                      {st.vaultAddMxn <= 0 && st.reserveKeptMxn < 1 && (
                        <span className="text-[#9CA3AF]">—</span>
                      )}
                    </td>
                    <td className="px-2 py-2 text-right font-bold text-[#C8F135]">
                      {formatMxn(st.totalAfterWinMxn)}
                    </td>
                    <td className="px-3 py-2 text-right text-[#9CA3AF]">
                      {st.cumulativeSurvivalPct.toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* 4. ACTIVE LADDER STEP-BY-STEP LOG */}
      {active && active.steps.length > 0 && (
        <div className="elevated-card rounded-2xl p-4 sm:rounded-3xl sm:p-6">
          <h3 className="border-b border-white/[0.08] pb-3 text-body font-bold text-[#F3F4F6] sm:text-title">
            Bitácora de escalones ({active.steps.length})
          </h3>
          <ul className="mt-2 divide-y divide-white/[0.08]">
            <AnimatePresence initial={false}>
              {active.steps.map((step) => {
                const sched = formatGameSchedule(step.commence_time, nowMs);
                const oddsStr = formatAmericanOdds(step.side_odds);
                const b = americanToDecimalNet(step.side_odds);
                const potProfit = roundMoney(step.stake_mxn * b);
                const isEditing = editingStepId === step.id;
                const oddsDraft = oddsDraftByStepId[step.id] ?? oddsStr;

                return (
                  <motion.li
                    key={step.id}
                    layout={prefersReducedMotion ? false : 'position'}
                    initial={
                      prefersReducedMotion ? false : { opacity: 0, y: 8 }
                    }
                    animate={{
                      opacity: 1,
                      y: 0,
                      transition: prefersReducedMotion
                        ? { duration: 0 }
                        : { duration: 0.2, ease: EASE_STANDARD },
                    }}
                    exit={
                      prefersReducedMotion
                        ? { opacity: 0, transition: { duration: 0 } }
                        : {
                            opacity: 0,
                            y: -4,
                            transition: { duration: PANEL_CLOSE_S, ease: EASE_STANDARD },
                          }
                    }
                    transition={
                      prefersReducedMotion
                        ? { duration: 0 }
                        : { layout: { duration: 0.2, ease: EASE_STANDARD } }
                    }
                    className="space-y-2.5 py-3"
                  >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="min-w-0">
                      <p className="flex flex-wrap items-center gap-1.5 text-body font-bold text-[#F3F4F6]">
                        <span className="mono-nums rounded-md border border-[#C8F135]/45 bg-[#C8F135]/12 px-1.5 py-0.5 text-small text-[#C8F135]">
                          #{step.stepNumber}
                        </span>
                        <span>{step.recommended_side}</span>
                        <span className="num rounded-md border border-white/[0.12] bg-white/[0.04] px-1.5 py-0.5 text-small font-semibold text-[#D1D5DB]">
                          {oddsStr}
                        </span>
                        <span className="mono-nums text-small font-normal text-[#9CA3AF]">
                          {step.sport} · {marketShortLabel(step.market)}
                        </span>
                        {step.result_source === 'auto' && step.result !== 'pending' && (
                          <span className="mono-nums rounded-full border border-teal-400/40 bg-teal-500/14 px-2 py-0.5 text-caption font-semibold text-teal-300">
                            Auto{step.final_score ? ` · ${step.final_score}` : ''}
                          </span>
                        )}
                      </p>
                      <p className="mono-nums mt-0.5 text-small text-[#9CA3AF]">
                        {step.matchup} · {sched.fullLabel}
                      </p>
                    </div>

                    <div className="mono-nums text-left sm:text-right">
                      <p className="text-body font-bold text-[#F3F4F6]">
                        Apostado {formatMxn(step.stake_mxn)}
                      </p>
                      {step.result === 'pending' && (
                        <p className="text-small font-semibold text-teal-300">
                          Si gana +{formatMxn(potProfit)}
                        </p>
                      )}
                      {step.result === 'win' && (
                        <p className="text-small font-bold text-teal-300">Ganado +{formatMxn(potProfit)}</p>
                      )}
                      {step.result === 'loss' && (
                        <p className="text-small font-bold text-rose-300">
                          Perdido -{formatMxn(step.stake_mxn)}
                        </p>
                      )}
                      {step.result === 'push' && (
                        <p className="text-small font-semibold text-amber-200">Empate · se repite este paso</p>
                      )}
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div
                      role="group"
                      aria-label={`Resultado escalón ${step.stepNumber}`}
                      className="flex flex-wrap items-center gap-1.5"
                    >
                      {STEP_RESULT_PILLS.map((pill) => {
                        const isAct = step.result === pill.value;
                        return (
                          <button
                            key={pill.value}
                            type="button"
                            aria-pressed={isAct}
                            onClick={() =>
                              handleUpdateStep(step.id, {
                                result: pill.value,
                                result_source: 'manual',
                              })
                            }
                            className={`inline-flex min-h-[44px] items-center gap-1 rounded-full border px-3 py-1 text-small font-semibold transition-colors ${
                              isAct
                                ? pill.activeClass
                                : 'border-white/[0.12] bg-white/[0.03] text-[#9CA3AF] hover:border-white/25 hover:text-[#F3F4F6]'
                            }`}
                          >
                            {pill.value === 'win' && isAct && (
                              <motion.span
                                initial={prefersReducedMotion ? false : { scale: 0.85, opacity: 0 }}
                                animate={{ scale: 1, opacity: 1 }}
                                transition={
                                  prefersReducedMotion
                                    ? { duration: 0 }
                                    : CELEBRATE_SPRING
                                }
                                className="inline-flex items-center"
                              >
                                <Check className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                              </motion.span>
                            )}
                            <span>{pill.label}</span>
                          </button>
                        );
                      })}
                    </div>

                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => {
                          if (isEditing) {
                            setEditingStepId(null);
                          } else {
                            setOddsDraftByStepId((prev) => ({ ...prev, [step.id]: oddsStr }));
                            setEditingStepId(step.id);
                          }
                        }}
                        className={`inline-flex min-h-[44px] items-center gap-1 rounded-full border px-3 py-1 text-small font-medium ${
                          isEditing
                            ? 'border-[#C8F135]/50 bg-[#C8F135]/14 text-[#C8F135]'
                            : 'border-white/[0.14] bg-white/[0.04] text-[#D1D5DB] hover:text-[#F3F4F6]'
                        }`}
                      >
                        <Pencil className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>{isEditing ? 'Listo' : 'Cuota'}</span>
                      </button>

                      <button
                        type="button"
                        onClick={() => handleRemoveStep(step.id)}
                        aria-label={`Eliminar escalón ${step.stepNumber}`}
                        className="inline-flex min-h-[44px] items-center gap-1 rounded-full border border-white/[0.14] bg-white/[0.04] px-3 py-1 text-small font-medium text-[#D1D5DB] hover:border-rose-400/45 hover:text-rose-300"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>Quitar</span>
                      </button>
                    </div>
                  </div>

                  {isEditing && (
                    <div className="grid grid-cols-1 gap-2.5 rounded-xl border border-white/[0.10] bg-[#090A0D]/70 p-3 sm:grid-cols-2">
                      <div>
                        <label
                          htmlFor={`ladder-odds-${step.id}`}
                          className="block text-caption font-medium text-[#9CA3AF]"
                        >
                          Cuota actual de tu casa
                        </label>
                        <input
                          id={`ladder-odds-${step.id}`}
                          type="text"
                          placeholder="-110"
                          aria-describedby={`ladder-odds-${step.id}-hint`}
                          aria-invalid={oddsDraft.trim() !== '' && parseAmericanOddsInput(oddsDraft) === null ? true : undefined}
                          value={oddsDraft}
                          onChange={(e) => {
                            const val = e.target.value;
                            setOddsDraftByStepId((prev) => ({ ...prev, [step.id]: val }));
                            const parsed = parseAmericanOddsInput(val);
                            if (parsed !== null) {
                              handleUpdateStep(step.id, { side_odds: parsed });
                            }
                          }}
                          className={`mono-nums mt-1 w-full rounded-lg border border-white/[0.14] bg-[#12141A] px-2.5 py-1.5 text-body text-[#F3F4F6] sm:text-small ${
                            oddsDraft.trim() !== '' && parseAmericanOddsInput(oddsDraft) === null ? 'input-invalid' : ''
                          }`}
                        />
                        <FieldHint
                          id={`ladder-odds-${step.id}-hint`}
                          hint={ODDS_FORMAT_HINT}
                          error={oddsDraft.trim() !== '' && parseAmericanOddsInput(oddsDraft) === null ? ODDS_FORMAT_ERROR : null}
                        />
                      </div>
                      <div>
                        <label
                          htmlFor={`ladder-stake-${step.id}`}
                          className="block text-caption font-medium text-[#9CA3AF]"
                        >
                          Cuánto apostaste (MXN)
                        </label>
                        <div className="money-field mt-1">
                          <span className="money-prefix mono-nums text-small" aria-hidden="true">$</span>
                          <input
                            id={`ladder-stake-${step.id}`}
                            type="number"
                            min="0"
                            step="5"
                            inputMode="decimal"
                            placeholder="100"
                            aria-describedby={`ladder-stake-${step.id}-hint`}
                            value={step.stake_mxn}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              if (Number.isFinite(v) && v >= 0) {
                                handleUpdateStep(step.id, { stake_mxn: roundMoney(v) });
                              }
                            }}
                            className="mono-nums w-full rounded-lg border border-white/[0.14] bg-[#12141A] px-2.5 py-1.5 text-body text-[#F3F4F6] sm:text-small"
                          />
                        </div>
                        <FieldHint id={`ladder-stake-${step.id}-hint`} hint="En pesos: $100" />
                      </div>
                    </div>
                  )}
                  </motion.li>
                );
              })}
            </AnimatePresence>
          </ul>
        </div>
      )}

      {/* 5. LADDER HISTORY */}
      {ladderState.history.length > 0 && (
        <div className="elevated-card rounded-2xl p-4 sm:rounded-3xl sm:p-6">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.08] pb-3">
            <h3 className="flex items-center gap-2 text-body font-bold text-[#F3F4F6]">
              <History className="h-4 w-4 text-[#C8F135]" aria-hidden="true" />
              <span>Historial de escaleras ({historySummary.count})</span>
            </h3>
            <p className="mono-nums text-small text-[#9CA3AF]">
              Cobradas/Completadas: <strong className="text-[#F3F4F6]">{historySummary.positiveRuns}</strong> ·
              Ganancia neta:{' '}
              <strong
                className={
                  historySummary.netPnlMxn > 0
                    ? 'text-teal-300'
                    : historySummary.netPnlMxn < 0
                      ? 'text-rose-300'
                      : 'text-[#F3F4F6]'
                }
              >
                <AnimatedNumber
                  value={historySummary.netPnlMxn}
                  format={formatSignedMxn}
                  durationMs={240}
                />
              </strong>
            </p>
          </div>

          <ul className="mt-2 divide-y divide-white/[0.08]">
            {ladderState.history.map((item) => {
              const hm = computeLadderMetrics(item);
              const badge =
                item.status === 'completed'
                  ? { label: 'Meta cumplida', cls: 'border-[#C8F135]/45 bg-[#C8F135]/14 text-[#C8F135]' }
                  : item.status === 'cashed_out'
                    ? { label: 'Cobrada', cls: 'border-teal-400/45 bg-teal-500/14 text-teal-300' }
                    : { label: 'Caída', cls: 'border-rose-400/45 bg-rose-500/14 text-rose-300' };
              const dateLabel = new Date(item.finished_at ?? item.created_at).toLocaleDateString(
                'es-MX',
                { day: '2-digit', month: 'short' }
              );

              return (
                <li
                  key={item.id}
                  className="flex flex-wrap items-center justify-between gap-2 py-2.5 text-small"
                >
                  <div className="mono-nums flex flex-wrap items-center gap-2">
                    <span className={`rounded-full border px-2 py-0.5 text-caption font-bold ${badge.cls}`}>
                      {badge.label}
                    </span>
                    <span className="font-semibold text-[#F3F4F6]">
                      {formatMxn(item.initial_mxn)} → {formatMxn(hm.totalEquityMxn)}
                    </span>
                    <span className="text-[#9CA3AF]">
                      (meta {formatMxn(item.target_mxn)} · {item.steps.length} escalones · {dateLabel})
                    </span>
                  </div>

                  <div className="mono-nums flex items-center gap-2">
                    <strong
                      className={
                        hm.netPnlMxn > 0
                          ? 'text-teal-300'
                          : hm.netPnlMxn < 0
                            ? 'text-rose-300'
                            : 'text-[#D1D5DB]'
                      }
                    >
                      {formatSignedMxn(hm.netPnlMxn)}
                    </strong>
                    <button
                      type="button"
                      onClick={() => handleDeleteHistoryItem(item.id)}
                      aria-label="Eliminar escalera del historial"
                      className="inline-flex min-h-[44px] items-center rounded-full border border-white/[0.12] px-2 text-[#9CA3AF] hover:border-rose-400/45 hover:text-rose-300"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>
                </li>
              );
            })}
          </ul>
        </div>
      )}
    </div>
  );
}
