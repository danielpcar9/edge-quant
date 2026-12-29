import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion, useReducedMotion, type Variants } from 'framer-motion';
import {
  Bookmark,
  Calculator,
  Check,
  Clock,
  Download,
  Flame,
  Layers,
  Minus,
  Pencil,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import type { ActiveSignal } from '../types';
import { EASE_STANDARD, PANEL_CLOSE_S, rowStaggerDelay } from '../utils/motion';
import { isMarketOnlyPick } from '../utils/signalSummary';
import {
  normalizeLadderState,
  type LadderState,
} from '../utils/ladderChallenge';
import {
  BETTING_LEVELS,
  MAX_KELLY_BANKROLL_CAP,
  MAX_KELLY_MAYBE_CAP,
  applyBettingLevelToConfig,
  buildBackupPayload,
  buildOddsReferenceTable,
  calculatePickMxn,
  calculateQuarterKellySuggestion,
  computeBankrollSummary,
  formatAmericanOdds,
  formatMxn,
  formatSignedMxn,
  getBettingLevel,
  getBettingLevelMeta,
  getKellyBankrollCap,
  parseBackupPayload,
  roundMoney,
  roundUnits,
  type BankrollConfig,
  type PickResult,
  type TrackedPick,
} from '../utils/trackedPicks';
import { formatGameSchedule } from '../utils/timeFormat';
import { peekMotionIntensity, primeTabSwitch } from '../utils/motionFrequency';
import type { Notify } from '../utils/notify';
import { AnimatedNumber } from './AnimatedNumber';
import { BankrollEquityChart } from './BankrollEquityChart';
import { DashedTeaserCard } from './DashedTeaserCard';
import { DetailSheet } from './DetailSheet';
import { LadderChallengeSection } from './LadderChallengeSection';
import { ParlayLabSection } from './ParlayLabSection';
import { FieldHint, ODDS_FORMAT_ERROR, ODDS_FORMAT_HINT } from './FieldHint';
import { MorphIcon } from './MorphIcon';
import { LivePickScore } from './LivePickScore';
import { useLiveScores } from '../hooks/useLiveScores';
import { MatchupLogos, TeamLogo } from './TeamLogo';

interface MyPicksSectionProps {
  picks: TrackedPick[];
  bankroll: BankrollConfig;
  nowMs: number;
  activeSignals?: ActiveSignal[];
  ladderState: LadderState;
  ladderSignals: ActiveSignal[];
  ladderSignalsLoading: boolean;
  recentTrackedIds?: Set<string>;
  onAcknowledgeRecentPicks?: () => void;
  onChangeBankroll: (next: BankrollConfig) => void;
  onUpdatePick: (id: string, patch: Partial<TrackedPick>) => void;
  onResetAutoGrade?: (id: string) => void;
  onRemovePick: (id: string) => void;
  /** Toast compartido para «Deshacer» en el Reto Escalera. */
  onNotify?: Notify;
  onClearAll: () => void;
  onImportBackup: (
    bankroll: BankrollConfig,
    picks: TrackedPick[],
    ladder?: LadderState
  ) => void;
  onChangeLadderState: (next: LadderState) => void;
  onOpenLadderTab: () => void;
  onRefreshLadderSignals: () => void;
  onGoToSignals?: () => void;
}

type MyPicksSubTab = 'bankroll' | 'ladder' | 'parlay';
type ResultFilter = 'all' | 'pending' | 'settled';

const SIM_ODDS_PRESETS = [-150, -110, 100, 150, 200] as const;

const RESULT_PILLS: {
  value: PickResult;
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
    label: 'Push',
    activeClass: 'border-amber-300/45 bg-amber-400/14 text-amber-200',
  },
];

function formatSimpleOdds(odds: number): string {
  return formatAmericanOdds(odds);
}

function parseAmericanOddsInput(raw: string): number | null {
  const cleaned = raw.trim().replace(/[^\d+-]/g, '');
  if (!cleaned || cleaned === '+' || cleaned === '-') return null;
  const parsed = Number.parseInt(cleaned, 10);
  if (!Number.isFinite(parsed) || parsed === 0) return null;
  if (Math.abs(parsed) < 100 || Math.abs(parsed) > 10000) return null;
  return parsed;
}

export function MyPicksSection({
  picks,
  bankroll,
  nowMs,
  activeSignals = [],
  ladderState,
  ladderSignals,
  ladderSignalsLoading,
  recentTrackedIds,
  onAcknowledgeRecentPicks,
  onChangeBankroll,
  onUpdatePick,
  onResetAutoGrade,
  onRemovePick,
  onNotify,
  onClearAll,
  onImportBackup,
  onChangeLadderState,
  onOpenLadderTab,
  onRefreshLadderSignals,
  onGoToSignals,
}: MyPicksSectionProps) {
  const bankrollId = useId();
  const simBankId = useId();
  const simOddsId = useId();
  const simModeId = useId();
  const importInputRef = useRef<HTMLInputElement | null>(null);
  const bankrollInputRef = useRef<HTMLInputElement | null>(null);

  const [subTab, setSubTab] = useState<MyPicksSubTab>('bankroll');
  const [openDialog, setOpenDialog] = useState<'bankroll' | 'calculator' | null>(null);
  const liveScores = useLiveScores(picks);
  const [filter, setFilter] = useState<ResultFilter>('all');
  const [editingId, setEditingId] = useState<string | null>(null);
  const [correctingId, setCorrectingId] = useState<string | null>(null);
  const [oddsDraftById, setOddsDraftById] = useState<Record<string, string>>({});
  const [backupFeedback, setBackupFeedback] = useState<{
    kind: 'ok' | 'err';
    text: string;
  } | null>(null);

  const prefersReducedMotion = useReducedMotion();
  const [highlightedNewIds, setHighlightedNewIds] = useState<Set<string>>(
    () => new Set(recentTrackedIds ?? [])
  );

  useEffect(() => {
    if (recentTrackedIds && recentTrackedIds.size > 0) {
      onAcknowledgeRecentPicks?.();
    }
    if (highlightedNewIds.size === 0) return;
    const timer = window.setTimeout(() => {
      setHighlightedNewIds(new Set());
    }, 450);
    return () => window.clearTimeout(timer);
  }, [recentTrackedIds, onAcknowledgeRecentPicks, highlightedNewIds.size]);

  // Spatial model (ui-principles-3 #8): tabs don't move through space, so crossfade cleanly without sliding
  const subTabVariants: Variants = {
    enter: { opacity: prefersReducedMotion ? 1 : 0 },
    center: {
      opacity: 1,
      transition: prefersReducedMotion
        ? { duration: 0 }
        : { duration: 0.16, ease: EASE_STANDARD },
    },
    exit: {
      opacity: 0,
      transition: prefersReducedMotion
        ? { duration: 0 }
        : { duration: 0.09, ease: EASE_STANDARD },
    },
  };

  // Simulator state (overrideBank = null follows live currentBankrollMxn automatically)
  const [simBankOverride, setSimBankOverride] = useState<number | null>(null);
  const simBankInputRef = useRef<HTMLInputElement>(null);
  const [simOddsRaw, setSimOddsRaw] = useState<string>('+100');
  const [simSource, setSimSource] = useState<string>('ev:5');

  const summary = useMemo(() => computeBankrollSummary(picks, bankroll), [picks, bankroll]);
  const activeLevel = getBettingLevel(bankroll);
  const activeLevelMeta = getBettingLevelMeta(activeLevel);

  // Combine followed picks and active signals for quick selection in "¿Cuánto apostar?"
  const probCandidates = useMemo(() => {
    const map = new Map<
      string,
      {
        key: string;
        label: string;
        probPct: number;
        pushPct: number;
        odds: number;
        verdict: 'PICK' | 'MAYBE' | 'SKIP';
      }
    >();
    for (const p of picks) {
      if (typeof p.cover_prob_pct === 'number' && p.cover_prob_pct > 0) {
        map.set(`pick:${p.id}`, {
          key: `pick:${p.id}`,
          label: `${p.recommended_side} (${formatSimpleOdds(p.side_odds)} · ${p.verdict === 'MAYBE' ? 'Solo modelo' : 'Pick'} · Mis picks)`,
          probPct: p.cover_prob_pct,
          pushPct: p.push_prob_pct ?? 0,
          odds: p.side_odds,
          verdict: p.verdict,
        });
      }
    }
    for (const s of activeSignals) {
      if (s.verdict === 'SKIP') continue;
      const k = `sig:${s.market}:${s.game_id}`;
      if (!map.has(`pick:${s.market}:${s.game_id}`)) {
        map.set(k, {
          key: k,
          label: `${s.recommended_side} (${formatSimpleOdds(s.side_odds || -110)} · ${s.verdict === 'MAYBE' ? 'Solo modelo' : isMarketOnlyPick(s) ? 'Solo mercado' : 'Pick'} · ${s.sport})`,
          probPct: s.cover_prob_pct,
          pushPct: s.push_prob_pct ?? 0,
          odds: s.side_odds || -110,
          verdict: s.verdict,
        });
      }
    }
    return Array.from(map.values());
  }, [picks, activeSignals]);

  const simBankrollMxn = simBankOverride ?? summary.currentBankrollMxn;
  const simOdds = parseAmericanOddsInput(simOddsRaw) ?? 100;

  const selectedCandidate = useMemo(
    () => probCandidates.find((c) => c.key === simSource) ?? null,
    [probCandidates, simSource]
  );

  const simCapFraction = getKellyBankrollCap(selectedCandidate?.verdict);

  const simTargetEvPct = useMemo(() => {
    if (simSource === 'ev:3') return 3;
    if (simSource === 'ev:8') return 8;
    if (!selectedCandidate) return 5;
    return null;
  }, [simSource, selectedCandidate]);

  const simEffectiveProb = useMemo(() => {
    if (selectedCandidate) {
      return { probPct: selectedCandidate.probPct, pushPct: selectedCandidate.pushPct };
    }
    const evPct = simTargetEvPct ?? 5;
    const b = simOdds > 0 ? simOdds / 100 : 100 / Math.abs(simOdds);
    const reqProb = Math.min(99, Math.max(1, ((1 + evPct / 100) / (b + 1)) * 100));
    return { probPct: Math.round(reqProb * 10) / 10, pushPct: 0 };
  }, [selectedCandidate, simTargetEvPct, simOdds]);

  const simSuggestion = useMemo(
    () =>
      calculateQuarterKellySuggestion(
        simBankrollMxn,
        simOdds,
        simEffectiveProb.probPct,
        simEffectiveProb.pushPct,
        summary.oneUnitMxn,
        simCapFraction,
        activeLevelMeta.kellyFactor
      ),
    [
      simBankrollMxn,
      simOdds,
      simEffectiveProb,
      summary.oneUnitMxn,
      simCapFraction,
      activeLevelMeta.kellyFactor,
    ]
  );

  const referenceRows = useMemo(() => {
    if (simTargetEvPct !== null) {
      return buildOddsReferenceTable(
        simBankrollMxn,
        simTargetEvPct,
        activeLevelMeta.kellyFactor,
        simCapFraction
      );
    }
    return [-200, -150, -120, -110, 100, 150, 200, 300].map((odds) => {
      const k = calculateQuarterKellySuggestion(
        simBankrollMxn,
        odds,
        simEffectiveProb.probPct,
        simEffectiveProb.pushPct,
        summary.oneUnitMxn,
        simCapFraction,
        activeLevelMeta.kellyFactor
      );
      return {
        odds,
        oddsLabel: formatAmericanOdds(odds),
        impliedProbPct: k.impliedProbPct,
        requiredWinProbPct: simEffectiveProb.probPct,
        appliedPct: k.appliedPct,
        suggestedMxn: k.suggestedMxn,
        potentialProfitMxn: k.potentialProfitMxn,
        isCapped: k.isCapped,
      };
    });
  }, [
    simBankrollMxn,
    simTargetEvPct,
    simEffectiveProb,
    summary.oneUnitMxn,
    simCapFraction,
    activeLevelMeta.kellyFactor,
  ]);

  const filteredPicks = useMemo(() => {
    if (filter === 'pending') {
      return picks.filter((p) => (p.result ?? 'pending') === 'pending');
    }
    if (filter === 'settled') {
      return picks.filter((p) => (p.result ?? 'pending') !== 'pending');
    }
    return picks;
  }, [picks, filter]);

  const handleExportJson = () => {
    try {
      const payload = buildBackupPayload(bankroll, picks, ladderState);
      const blob = new Blob([JSON.stringify(payload, null, 2)], {
        type: 'application/json',
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      const stamp = new Date().toISOString().slice(0, 10);
      a.href = url;
      a.download = `oddslock-mis-picks-${stamp}.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      setBackupFeedback({
        kind: 'ok',
        text: `Respaldo exportado (${picks.length} picks + escaleras).`,
      });
    } catch {
      setBackupFeedback({ kind: 'err', text: 'No se pudo exportar el respaldo.' });
    }
  };

  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = parseBackupPayload(text);
      if (!parsed) {
        setBackupFeedback({
          kind: 'err',
          text: 'Archivo inválido. Usa un respaldo JSON exportado desde ODDSLOCK.',
        });
        return;
      }
      const nextLadder =
        parsed.ladder !== undefined ? normalizeLadderState(parsed.ladder) : undefined;
      onImportBackup(parsed.bankroll, parsed.picks, nextLadder);
      setBackupFeedback({
        kind: 'ok',
        text: `Respaldo importado: ${parsed.picks.length} picks y banca de ${formatMxn(parsed.bankroll.bankrollMxn)}.`,
      });
    } catch {
      setBackupFeedback({ kind: 'err', text: 'Error al leer el archivo de respaldo.' });
    }
  };

  const pendingOutOfSync = useMemo(() => {
    const out: { pick: TrackedPick; suggestedMxn: number }[] = [];
    for (const p of picks) {
      if ((p.result ?? 'pending') !== 'pending') continue;
      if (typeof p.cover_prob_pct !== 'number' || p.cover_prob_pct <= 0) continue;
      const k = calculateQuarterKellySuggestion(
        summary.currentBankrollMxn,
        p.side_odds,
        p.cover_prob_pct,
        p.push_prob_pct ?? 0,
        summary.oneUnitMxn,
        getKellyBankrollCap(p.verdict),
        activeLevelMeta.kellyFactor
      );
      if (!k.hasValue || k.suggestedMxn <= 0) continue;
      const calc = calculatePickMxn(p, bankroll, summary.currentBankrollMxn);
      if (Math.abs(k.suggestedMxn - calc.riskMxn) >= 1) {
        out.push({ pick: p, suggestedMxn: k.suggestedMxn });
      }
    }
    return out;
  }, [picks, bankroll, summary.currentBankrollMxn, summary.oneUnitMxn, activeLevelMeta.kellyFactor]);

  const handleApplyLevelToPending = () => {
    for (const item of pendingOutOfSync) {
      const nextUnits =
        summary.oneUnitMxn > 0
          ? roundUnits(item.suggestedMxn / summary.oneUnitMxn)
          : item.pick.stake_units;
      onUpdatePick(item.pick.id, {
        risk_mxn: item.suggestedMxn,
        stake_units: nextUnits,
      });
    }
  };

  const pnlPositive = summary.settledProfitMxn > 0;
  const pnlNegative = summary.settledProfitMxn < 0;
  const pnlColorClass = pnlPositive
    ? 'text-teal-300'
    : pnlNegative
      ? 'text-rose-300'
      : 'text-[#F3F4F6]';
  const roiColorClass =
    summary.roiPct == null
      ? 'text-[#F3F4F6]'
      : summary.roiPct > 0
        ? 'text-teal-300'
        : summary.roiPct < 0
          ? 'text-rose-300'
          : 'text-[#F3F4F6]';

  return (
    <section
      id="mis-picks-section"
      aria-labelledby="my-picks-heading"
      className="mt-4 space-y-4 sm:mt-6"
    >
      {/* Sub-tab navigation inside Mis picks: Seguimiento y dinero | Reto Escalera | Parlay Lab */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div
          role="tablist"
          aria-label="Herramientas de Mis picks"
          className="seg-tray relative inline-flex max-w-full rounded-full p-1"
        >
          <button
            id={`${bankrollId}-tab-bankroll`}
            type="button"
            role="tab"
            aria-selected={subTab === 'bankroll'}
            aria-controls={`${bankrollId}-panel-bankroll`}
            onClick={() => {
              if (subTab !== 'bankroll') primeTabSwitch();
              setSubTab('bankroll');
            }}
            className={`relative z-10 inline-flex min-h-[44px] items-center gap-1.5 whitespace-nowrap rounded-full px-2.5 text-small font-bold transition-colors sm:px-3.5 ${
              subTab === 'bankroll'
                ? 'seg-btn-active'
                : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
            }`}
          >
            {subTab === 'bankroll' && (
              <motion.span
                layoutId="myPicksSubTabPill"
                transition={
                  prefersReducedMotion
                    ? { duration: 0 }
                    : { duration: 0.2, ease: EASE_STANDARD }
                }
                className="seg-pill-active absolute inset-0 -z-10 rounded-full"
              />
            )}
            <MorphIcon stateKey={subTab === 'bankroll' ? 'on' : 'off'} intensity={peekMotionIntensity('tab')}>
              <Bookmark
                className="h-3.5 w-3.5 shrink-0 max-[429px]:hidden"
                strokeWidth={subTab === 'bankroll' ? 2.6 : 2}
                aria-hidden="true"
              />
            </MorphIcon>
            <span>
              Seguimiento<span className="max-sm:hidden"> y dinero</span>
            </span>
          </button>
          <button
            id={`${bankrollId}-tab-ladder`}
            type="button"
            role="tab"
            aria-selected={subTab === 'ladder'}
            aria-controls={`${bankrollId}-panel-ladder`}
            onClick={() => {
              if (subTab !== 'ladder') primeTabSwitch();
              setSubTab('ladder');
              onOpenLadderTab();
            }}
            className={`relative z-10 inline-flex min-h-[44px] items-center gap-1.5 whitespace-nowrap rounded-full px-2.5 text-small font-bold transition-colors sm:px-3.5 ${
              subTab === 'ladder'
                ? 'seg-btn-active'
                : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
            }`}
          >
            {subTab === 'ladder' && (
              <motion.span
                layoutId="myPicksSubTabPill"
                transition={
                  prefersReducedMotion
                    ? { duration: 0 }
                    : { duration: 0.2, ease: EASE_STANDARD }
                }
                className="seg-pill-active absolute inset-0 -z-10 rounded-full"
              />
            )}
            <MorphIcon stateKey={subTab === 'ladder' ? 'on' : 'off'} intensity={peekMotionIntensity('tab')}>
              <Flame
                className="h-3.5 w-3.5 shrink-0 max-[429px]:hidden"
                strokeWidth={subTab === 'ladder' ? 2.6 : 2}
                aria-hidden="true"
              />
            </MorphIcon>
            <span>
              <span className="max-sm:hidden">Reto </span>Escalera
            </span>
            {ladderState.active && (
              <span
                className={`mono-nums rounded-full px-1.5 py-0.5 text-caption font-bold ${
                  subTab === 'ladder'
                    ? 'bg-[#C8F135] text-[#080C18]'
                    : 'border border-[#C8F135]/45 bg-[#C8F135]/14 text-[#C8F135]'
                }`}
              >
                #{ladderState.active.steps.length + 1}
              </span>
            )}
          </button>
          <button
            id={`${bankrollId}-tab-parlay`}
            type="button"
            role="tab"
            aria-selected={subTab === 'parlay'}
            aria-controls={`${bankrollId}-panel-parlay`}
            onClick={() => {
              if (subTab !== 'parlay') primeTabSwitch();
              setSubTab('parlay');
              onOpenLadderTab();
            }}
            className={`relative z-10 inline-flex min-h-[44px] items-center gap-1.5 whitespace-nowrap rounded-full px-2.5 text-small font-bold transition-colors sm:px-3.5 ${
              subTab === 'parlay'
                ? 'seg-btn-active'
                : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
            }`}
          >
            {subTab === 'parlay' && (
              <motion.span
                layoutId="myPicksSubTabPill"
                transition={
                  prefersReducedMotion
                    ? { duration: 0 }
                    : { duration: 0.2, ease: EASE_STANDARD }
                }
                className="seg-pill-active absolute inset-0 -z-10 rounded-full"
              />
            )}
            <MorphIcon stateKey={subTab === 'parlay' ? 'on' : 'off'} intensity={peekMotionIntensity('tab')}>
              <Layers
                className="h-3.5 w-3.5 shrink-0 max-[429px]:hidden"
                strokeWidth={subTab === 'parlay' ? 2.6 : 2}
                aria-hidden="true"
              />
            </MorphIcon>
            <span>Parlay Lab</span>
          </button>
        </div>
      </div>

      <div className="overflow-x-clip">
        <AnimatePresence mode="wait" initial={false}>
          {subTab === 'ladder' ? (
            <motion.div
              key="ladder"
              id={`${bankrollId}-panel-ladder`}
              role="tabpanel"
              aria-labelledby={`${bankrollId}-tab-ladder`}
              variants={subTabVariants}
              initial="enter"
              animate="center"
              exit="exit"
              className="mi-tab-reveal"
            >
              <LadderChallengeSection
                ladderState={ladderState}
                allSignals={ladderSignals}
                signalsLoading={ladderSignalsLoading}
                mainBankrollMxn={summary.currentBankrollMxn}
                nowMs={nowMs}
                onChangeLadderState={onChangeLadderState}
                onRefreshSignals={onRefreshLadderSignals}
                onNotify={onNotify}
              />
            </motion.div>
          ) : subTab === 'parlay' ? (
            <motion.div
              key="parlay"
              id={`${bankrollId}-panel-parlay`}
              role="tabpanel"
              aria-labelledby={`${bankrollId}-tab-parlay`}
              variants={subTabVariants}
              initial="enter"
              animate="center"
              exit="exit"
              className="mi-tab-reveal"
            >
              <ParlayLabSection
                signals={ladderSignals}
                signalsLoading={ladderSignalsLoading}
                bankroll={bankroll}
                bankrollMxn={summary.currentBankrollMxn}
                nowMs={nowMs}
                onNotify={onNotify}
              />
            </motion.div>
          ) : (
            <motion.div
              key="bankroll"
              id={`${bankrollId}-panel-bankroll`}
              role="tabpanel"
              aria-labelledby={`${bankrollId}-tab-bankroll`}
              variants={subTabVariants}
              initial="enter"
              animate="center"
              exit="exit"
              className="mi-tab-reveal space-y-4"
            >
          <div className="elevated-card rounded-2xl p-4 sm:rounded-3xl sm:p-6">
        {/* Header + Export / Import / Clear actions */}
        <div className="flex flex-wrap items-end justify-between gap-3 border-b border-white/[0.08] pb-4">
          <div>
            <p className="mono-nums text-small font-semibold tracking-[0.14em] text-[#9CA3AF] uppercase">
              Mis picks
            </p>
            <h2
              id="my-picks-heading"
              className="font-display-condensed mt-1 flex items-center gap-2 text-display font-extrabold text-[#F8FAFC]"
            >
              <Bookmark className="h-5 w-5 text-[#C8F135]" aria-hidden="true" />
              <span>Seguimiento y tu dinero</span>
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <input
              ref={importInputRef}
              type="file"
              accept="application/json,.json"
              onChange={handleImportFile}
              className="sr-only"
              aria-label="Importar respaldo JSON de Mis picks"
            />
            <button
              type="button"
              onClick={handleExportJson}
              className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.04] px-3 py-2 text-small font-medium text-[#D1D5DB] transition-colors hover:border-white/30 hover:text-[#F3F4F6]"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Exportar</span>
            </button>
            <button
              type="button"
              onClick={() => importInputRef.current?.click()}
              className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.04] px-3 py-2 text-small font-medium text-[#D1D5DB] transition-colors hover:border-white/30 hover:text-[#F3F4F6]"
            >
              <Upload className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Importar</span>
            </button>
            {picks.length > 0 && (
              <button
                type="button"
                onClick={onClearAll}
                className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.04] px-3 py-2 text-small font-medium text-[#D1D5DB] transition-colors hover:border-rose-400/45 hover:text-rose-300"
              >
                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Limpiar ({picks.length})</span>
              </button>
            )}
          </div>
        </div>

        {backupFeedback && (
          <div
            role="status"
            className={`mt-3 flex items-center justify-between gap-2 rounded-xl border px-3 py-2 text-small ${
              backupFeedback.kind === 'ok'
                ? 'border-teal-400/40 bg-teal-500/14 text-teal-200'
                : 'border-rose-400/45 bg-rose-500/14 text-rose-300'
            }`}
          >
            <span>{backupFeedback.text}</span>
            <button
              type="button"
              onClick={() => setBackupFeedback(null)}
              className="font-semibold underline"
            >
              Cerrar
            </button>
          </div>
        )}

        {/* Banca y calculadora: resumen arriba (2 toques desde el dock), configuración en diálogo (§6.4) */}
        <div className="navy-inset mt-4 flex flex-col gap-2.5 rounded-xl p-3 sm:flex-row sm:items-center sm:justify-between">
          <p className="mono-nums text-small text-[#8B9BB8]">
            Banca inicial <strong className="text-[#F8FAFC]">{formatMxn(summary.initialBankrollMxn)}</strong> · Nivel{' '}
            <strong className="text-[#F8FAFC]">{activeLevelMeta.label}</strong> · Límite{' '}
            <strong className="text-[#C8F135]">
              {formatMxn(roundMoney(summary.currentBankrollMxn * MAX_KELLY_BANKROLL_CAP))}
            </strong>{' '}
            Pick /{' '}
            <strong className="text-amber-200">
              {formatMxn(roundMoney(summary.currentBankrollMxn * MAX_KELLY_MAYBE_CAP))}
            </strong>{' '}
            Solo modelo
          </p>
          <div className="grid shrink-0 grid-cols-1 gap-2 min-[400px]:grid-cols-2">
            <button
              type="button"
              onClick={() => setOpenDialog('bankroll')}
              aria-haspopup="dialog"
              className="inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.04] px-3 text-small font-semibold text-[#F8FAFC] transition-colors hover:border-white/30"
            >
              <SlidersHorizontal className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>Ajustar banca</span>
            </button>
            <button
              type="button"
              onClick={() => setOpenDialog('calculator')}
              aria-haspopup="dialog"
              className="inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.04] px-3 text-small font-semibold text-[#F8FAFC] transition-colors hover:border-white/30"
            >
              <Calculator className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>¿Cuánto apostar?</span>
            </button>
          </div>
        </div>
        {pendingOutOfSync.length > 0 && (
              <button
                type="button"
                onClick={handleApplyLevelToPending}
                className="mt-2.5 inline-flex min-h-[44px] items-center gap-1 rounded-full border border-[#C8F135]/45 bg-[#C8F135]/12 px-3 py-1 text-caption font-bold text-[#C8F135] transition-colors hover:bg-[#C8F135]/20"
              >
                <Check className="h-3 w-3 shrink-0" aria-hidden="true" />
                <span>
                  Ajustar {pendingOutOfSync.length} pend. a nivel {activeLevelMeta.label}
                </span>
              </button>
            )}

        {/* Live KPI Strip in plain Spanish */}
        <div className="mt-2.5 grid grid-cols-2 gap-2.5 lg:grid-cols-4">
          <div className="navy-inset rounded-xl p-3">
            <p className="text-caption font-medium text-[#8B9BB8]">Tu dinero actual</p>
            <p className="mono-nums mt-1 text-title font-bold text-[#F8FAFC]">
              <AnimatedNumber
                value={summary.currentBankrollMxn}
                format={formatMxn}
                durationMs={260}
              />
            </p>
            <p className="mono-nums mt-0.5 text-caption text-[#8B9BB8]">
              Inicial {formatMxn(summary.initialBankrollMxn)} · Libre{' '}
              <strong className="text-[#CBD5E1]">{formatMxn(summary.availableBankrollMxn)}</strong>
            </p>
          </div>

          <div className="navy-inset rounded-xl p-3">
            <p className="text-caption font-medium text-[#8B9BB8]">Ganancia neta</p>
            <p className={`mono-nums mt-1 text-title font-bold ${pnlColorClass}`}>
              <AnimatedNumber
                value={summary.settledProfitMxn}
                format={formatSignedMxn}
                durationMs={260}
              />
            </p>
            <p className="mono-nums mt-0.5 text-caption text-[#8B9BB8]">
              En juego{' '}
              <strong className="text-[#CBD5E1]">{formatMxn(summary.pendingRiskMxn)}</strong>
            </p>
          </div>

          <div className="navy-inset rounded-xl p-3">
            <p className="text-caption font-medium text-[#8B9BB8]">Rendimiento</p>
            <p className={`mono-nums mt-1 text-title font-bold ${roiColorClass}`}>
              {summary.roiPct == null ? (
                '—'
              ) : (
                <AnimatedNumber
                  value={summary.roiPct}
                  format={(v) => `${v > 0 ? '+' : ''}${v.toFixed(1)}%`}
                  durationMs={260}
                />
              )}
            </p>
            <p className="mono-nums mt-0.5 text-caption text-[#8B9BB8]">
              {summary.settledRiskMxn > 0
                ? `Sobre ${formatMxn(summary.settledRiskMxn)} jugados`
                : 'Se actualiza al cerrar partidos'}
            </p>
          </div>

          <div className="navy-inset rounded-xl p-3">
            <p className="text-caption font-medium text-[#8B9BB8]">Resultados (G-P-E)</p>
            <p className="mono-nums mt-1 text-title font-bold text-[#F8FAFC]">
              {summary.wins}-{summary.losses}
              {summary.pushes > 0 ? `-${summary.pushes}` : ''}
            </p>
            <p className="mono-nums mt-0.5 text-caption text-[#8B9BB8]">
              {summary.winRatePct != null ? `${summary.winRatePct.toFixed(1)}% de acierto` : 'Sin cerrados'} ·{' '}
              {summary.pendingCount} pend.
            </p>
          </div>
        </div>

        {/* Interactive SVG Equity Curve */}
        {picks.length > 0 && (
          <BankrollEquityChart picks={picks} bankroll={bankroll} summary={summary} />
        )}

        {/* Filter pills (Todos / Pendientes / Cerrados) */}
        {picks.length > 0 && (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
            <div
              role="group"
              aria-label="Filtrar Mis picks por estado"
              className="seg-tray inline-flex rounded-full p-1"
            >
              {(
                [
                  { id: 'all', label: `Todos (${summary.totalCount})` },
                  { id: 'pending', label: `Pendientes (${summary.pendingCount})` },
                  { id: 'settled', label: `Cerrados (${summary.settledCount})` },
                ] as { id: ResultFilter; label: string }[]
              ).map((tab) => {
                const active = filter === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    aria-pressed={active}
                    onClick={() => setFilter(tab.id)}
                    className={`mono-nums min-h-[44px] whitespace-nowrap rounded-full px-2.5 text-small font-semibold transition-colors sm:px-3 ${
                      active
                        ? 'seg-pill-active seg-btn-active'
                        : 'text-[#CBD5E1] hover:text-[#F8FAFC]'
                    }`}
                  >
                    {tab.label}
                  </button>
                );
              })}
            </div>
            <p className="text-caption text-[#9CA3AF]">
              Resultado y saldo automáticos al terminar cada partido · Usa «Corregir» solo si necesitas ajustar a mano.
            </p>
          </div>
        )}

        {/* Followed picks list */}
        {filteredPicks.length > 0 ? (
          <ul className="mt-3 divide-y divide-white/[0.08]">
            <AnimatePresence initial={false}>
              {filteredPicks.map((pick, idx) => {
              const res: PickResult = pick.result ?? 'pending';
              const calc = calculatePickMxn(pick, bankroll, summary.currentBankrollMxn);
              const sched = formatGameSchedule(pick.commence_time, nowMs);
              const oddsStr = formatAmericanOdds(pick.side_odds);
              const isEditing = editingId === pick.id;
              const isCorrecting = correctingId === pick.id;
              const oddsDraft = oddsDraftById[pick.id] ?? oddsStr;
              const oddsInvalid = oddsDraft.trim() !== '' && parseAmericanOddsInput(oddsDraft) === null;
              const commenceMs = Date.parse(pick.commence_time || '');
              const hasStarted = Number.isFinite(commenceMs) && commenceMs <= nowMs;
              const live = res === 'pending' ? liveScores.get(pick.id) : undefined;
              const showLive = Boolean(live && live.state !== 'pre');

              const isSpread =
                pick.market === 'spreads' || pick.market === 'spreads_1h' || pick.market === 'moneyline';
              const isFirstHalf = pick.market === 'spreads_1h' || pick.market === 'totals_1h';

              const suggestion =
                typeof pick.cover_prob_pct === 'number' && pick.cover_prob_pct > 0
                  ? calculateQuarterKellySuggestion(
                      summary.currentBankrollMxn,
                      pick.side_odds,
                      pick.cover_prob_pct,
                      pick.push_prob_pct ?? 0,
                      summary.oneUnitMxn,
                      getKellyBankrollCap(pick.verdict),
                      activeLevelMeta.kellyFactor
                    )
                  : null;

              const applySuggestionToPick = () => {
                if (!suggestion || !suggestion.hasValue) return;
                const nextUnits =
                  summary.oneUnitMxn > 0
                    ? roundUnits(suggestion.suggestedMxn / summary.oneUnitMxn)
                    : pick.stake_units;
                onUpdatePick(pick.id, {
                  risk_mxn: suggestion.suggestedMxn,
                  stake_units: nextUnits,
                });
              };

              return (
                <motion.li
                  key={pick.id}
                  layout={prefersReducedMotion ? false : 'position'}
                  initial={
                    prefersReducedMotion ? false : { opacity: 0, y: 8 }
                  }
                  animate={{
                    opacity: 1,
                    y: 0,
                    transition: prefersReducedMotion
                      ? { duration: 0 }
                      : { duration: 0.2, delay: rowStaggerDelay(idx), ease: EASE_STANDARD },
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
                  className={`mi-reveal space-y-3 py-3.5 ${
                    highlightedNewIds.has(pick.id) ? 'pick-pop-in' : ''
                  }`}
                >
                  {/* Top row: Matchup + Pick + Pesos MXN */}
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="flex min-w-0 items-center gap-3">
                      {isSpread ? (
                        <TeamLogo sport={pick.sport} team={pick.recommended_team} size={34} />
                      ) : (() => {
                        const [awayTeam, homeTeam] = pick.matchup.split(' @ ');
                        return awayTeam && homeTeam ? (
                          <MatchupLogos
                            sport={pick.sport}
                            awayTeam={awayTeam}
                            homeTeam={homeTeam}
                            size={28}
                          />
                        ) : null;
                      })()}
                      <div className="min-w-0">
                        <p className="flex flex-wrap items-center gap-1.5 text-body font-bold text-[#F3F4F6]">
                          <span>{pick.recommended_side}</span>
                          {isFirstHalf && (
                            <span className="mono-nums rounded-full border border-sky-400/45 bg-sky-500/14 px-2 py-0.5 text-caption font-bold text-sky-300">
                              1H
                            </span>
                          )}
                          <span className="num rounded-md border border-white/[0.12] bg-white/[0.04] px-1.5 py-0.5 text-small font-semibold text-[#D1D5DB]">
                            {oddsStr}
                          </span>
                          {pick.odds_estimated && (
                            <span className="rounded-full border border-amber-300/40 bg-amber-400/14 px-2 py-0.5 text-caption font-semibold text-amber-200">
                              momio por confirmar · formato -110
                            </span>
                          )}
                          <span className="mono-nums text-small font-normal text-[#9CA3AF]">
                            {pick.sport}
                          </span>
                        </p>
                        <p className="mono-nums mt-0.5 text-small text-[#9CA3AF]">
                          {pick.matchup} · {sched.fullLabel}
                        </p>
                      </div>
                    </div>

                    {/* Right side: Actual bet money & realized or potential profit in pesos */}
                    <div className="mono-nums text-left sm:text-right">
                      <p className="text-body font-bold text-[#F3F4F6]">
                        Apuesta: {formatMxn(calc.riskMxn)}
                      </p>
                      {res === 'pending' && (
                        <p className="text-small font-semibold text-teal-300">
                          Si ganas +{formatMxn(calc.profitMxn)}
                        </p>
                      )}
                      {res === 'win' && (
                        <p className="text-small font-bold text-teal-300">
                          Ganado {formatSignedMxn(calc.settledProfitMxn)}
                        </p>
                      )}
                      {res === 'loss' && (
                        <p className="text-small font-bold text-rose-300">
                          Perdido {formatSignedMxn(calc.settledProfitMxn)}
                        </p>
                      )}
                      {res === 'push' && (
                        <p className="text-small font-semibold text-amber-200">
                          Push · $0 (se devuelve)
                        </p>
                      )}
                    </div>
                  </div>

                  {/* Plain-Spanish suggestion strip (according to money, odds & level) */}
                  {suggestion && res === 'pending' && (
                    <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-white/[0.08] bg-[#090A0D]/55 px-3 py-2 text-small">
                      <div className="mono-nums flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[#D1D5DB]">
                        <span className="inline-flex items-center gap-1 font-semibold text-[#C8F135]">
                          <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Apuesta sugerida:</span>
                        </span>
                        {suggestion.hasValue && suggestion.suggestedMxn > 0 ? (
                          <>
                            <strong className="text-[#F3F4F6]">
                              {formatMxn(suggestion.suggestedMxn)}
                            </strong>
                            <span className="text-[#9CA3AF]">
                              (Nivel {activeLevelMeta.label} · cuota {oddsStr} · si ganas +
                              {formatMxn(suggestion.potentialProfitMxn)}
                              {suggestion.isCapped
                                ? ` · tope ${suggestion.capPct}%${pick.verdict === 'MAYBE' ? ' Solo modelo' : ''}`
                                : ''}
                              )
                            </span>
                          </>
                        ) : (
                          <span className="font-semibold text-rose-300">
                            Mejor no apostar ($0) — A cuota {oddsStr} paga poco para el riesgo de este partido.
                          </span>
                        )}
                      </div>

                      {suggestion.hasValue &&
                        suggestion.suggestedMxn > 0 &&
                        Math.abs(suggestion.suggestedMxn - calc.riskMxn) >= 0.5 && (
                          <button
                            type="button"
                            onClick={applySuggestionToPick}
                            className="inline-flex min-h-[44px] items-center gap-1 rounded-full border border-[#C8F135]/45 bg-[#C8F135]/12 px-2.5 py-1 text-caption font-bold text-[#C8F135] transition-colors hover:bg-[#C8F135]/20"
                          >
                            <Check className="h-3 w-3" aria-hidden="true" />
                            <span>Usar {formatMxn(suggestion.suggestedMxn)}</span>
                          </button>
                        )}
                    </div>
                  )}

                  {showLive && live && <LivePickScore pick={pick} live={live} />}

                  {/* Bottom row: Automatic Outcome Status + Secondary Manual Correction / Edit / Remove */}
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      {res === 'pending' ? (
                        <span className="inline-flex min-h-[38px] items-center gap-1.5 rounded-full border border-white/[0.12] bg-white/[0.04] px-3 py-1 text-small font-medium text-[#CBD5E1]">
                          {hasStarted ? (
                            <span
                              aria-hidden="true"
                              className="h-2 w-2 shrink-0 animate-pulse rounded-full bg-amber-300"
                            />
                          ) : (
                            <Clock className="h-3.5 w-3.5 shrink-0 text-[#8B9BB8]" aria-hidden="true" />
                          )}
                          <span>
                            {showLive && live?.state === 'post'
                              ? 'Final (provisional) · se califica automático'
                              : showLive
                                ? 'Se califica automático al terminar'
                                : hasStarted
                                  ? 'Esperando marcador final (automático)'
                                  : 'Automático al terminar'}
                          </span>
                        </span>
                      ) : (
                        <span
                          className={`inline-flex min-h-[38px] items-center gap-1.5 rounded-full border px-3 py-1 text-small font-bold ${
                            res === 'win'
                              ? 'border-teal-400/50 bg-teal-500/16 text-teal-300'
                              : res === 'loss'
                                ? 'border-rose-400/45 bg-rose-500/14 text-rose-300'
                                : 'border-amber-300/45 bg-amber-400/14 text-amber-200'
                          }`}
                        >
                          {res === 'win' && (
                            <motion.span
                              initial={prefersReducedMotion ? false : { scale: 0.95, opacity: 0 }}
                              animate={{ scale: 1, opacity: 1 }}
                              transition={
                                prefersReducedMotion
                                  ? { duration: 0 }
                                  : { duration: 0.18, ease: EASE_STANDARD }
                              }
                              className="inline-flex items-center"
                            >
                              <Check className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                            </motion.span>
                          )}
                          {res === 'loss' && <X className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />}
                          {res === 'push' && <Minus className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />}
                          <span>
                            {res === 'win' ? 'Ganado' : res === 'loss' ? 'Perdido' : 'Push'}
                          </span>
                          {pick.final_score && (
                            <span className="num font-semibold opacity-85">· {pick.final_score}</span>
                          )}
                          <span className="rounded-full border border-current/25 px-1.5 py-0.5 text-caption font-semibold">
                            {pick.result_source === 'manual' ? 'Manual' : 'Auto'}
                          </span>
                        </span>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5">
                      <button
                        type="button"
                        aria-expanded={isCorrecting}
                        onClick={() =>
                          setCorrectingId((cur) => (cur === pick.id ? null : pick.id))
                        }
                        className={`inline-flex min-h-[44px] items-center gap-1 rounded-full border px-3 py-1.5 text-small font-medium transition-colors ${
                          isCorrecting
                            ? 'border-[#C8F135]/50 bg-[#C8F135]/14 text-[#C8F135]'
                            : 'border-white/[0.14] bg-white/[0.04] text-[#D1D5DB] hover:border-white/30 hover:text-[#F3F4F6]'
                        }`}
                      >
                        <SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>{isCorrecting ? 'Cerrar' : 'Corregir'}</span>
                      </button>

                      <button
                        type="button"
                        onClick={() => {
                          if (isEditing) {
                            setEditingId(null);
                          } else {
                            setOddsDraftById((prev) => ({ ...prev, [pick.id]: oddsStr }));
                            setEditingId(pick.id);
                          }
                        }}
                        className={`inline-flex min-h-[44px] items-center gap-1 rounded-full border px-3 py-1.5 text-small font-medium transition-colors ${
                          isEditing
                            ? 'border-[#C8F135]/50 bg-[#C8F135]/14 text-[#C8F135]'
                            : 'border-white/[0.14] bg-white/[0.04] text-[#D1D5DB] hover:border-white/30 hover:text-[#F3F4F6]'
                        }`}
                      >
                        <Pencil className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>{isEditing ? 'Cerrar edición' : pick.odds_estimated ? 'Confirmar momio' : 'Editar momio y monto'}</span>
                      </button>

                      <button
                        type="button"
                        onClick={() => onRemovePick(pick.id)}
                        aria-label={`Quitar ${pick.recommended_side} de Mis picks`}
                        className="inline-flex min-h-[44px] items-center gap-1 rounded-full border border-white/[0.14] bg-white/[0.04] px-3 py-1.5 text-small font-medium text-[#D1D5DB] transition-colors hover:border-rose-400/45 hover:text-rose-300"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>Quitar</span>
                      </button>
                    </div>
                  </div>

                  {/* Secondary Manual Correction Drawer (only shown on demand via "Corregir") */}
                  {isCorrecting && (
                    <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-white/[0.10] bg-[#090A0D]/70 px-3 py-2.5">
                      <div
                        role="group"
                        aria-label={`Corrección manual de ${pick.recommended_side}`}
                        className="flex flex-wrap items-center gap-1.5"
                      >
                        <span className="mr-1 text-[11px] font-medium text-[#8B9BB8]">
                          Corrección manual:
                        </span>
                        {RESULT_PILLS.map((pill) => {
                          const isActive = res === pill.value;
                          return (
                            <button
                              key={pill.value}
                              type="button"
                              aria-pressed={isActive}
                              onClick={() => {
                                onUpdatePick(pick.id, {
                                  result: pill.value,
                                  result_source: 'manual',
                                });
                                setCorrectingId(null);
                              }}
                              className={`inline-flex min-h-[36px] items-center gap-1 rounded-full border px-3 py-1 text-xs font-semibold transition-colors ${
                                isActive
                                  ? pill.activeClass
                                  : 'border-white/[0.12] bg-white/[0.03] text-[#9CA3AF] hover:border-white/25 hover:text-[#F3F4F6]'
                              }`}
                            >
                              <span>{pill.label}</span>
                            </button>
                          );
                        })}
                      </div>

                      {pick.result_source === 'manual' && onResetAutoGrade && (
                        <button
                          type="button"
                          onClick={() => {
                            onResetAutoGrade(pick.id);
                            setCorrectingId(null);
                          }}
                          className="inline-flex min-h-[36px] items-center gap-1 rounded-full border border-teal-400/40 bg-teal-500/12 px-3 py-1 text-[11px] font-semibold text-teal-300 transition-colors hover:bg-teal-500/20"
                        >
                          <RotateCcw className="h-3 w-3" aria-hidden="true" />
                          <span>Volver a automático</span>
                        </button>
                      )}
                    </div>
                  )}

                  {/* Inline 2-field simple editor: Current Book Odds + Amount in MXN */}
                  {isEditing && (
                    <div className="grid grid-cols-1 gap-2.5 rounded-xl border border-white/[0.10] bg-[#090A0D]/70 p-3 sm:grid-cols-2">
                      <div>
                        <label
                          htmlFor={`edit-odds-${pick.id}`}
                          className="block text-caption font-medium text-[#9CA3AF]"
                        >
                          {pick.odds_estimated ? 'Confirma el momio de tu casa' : 'Cuota actual de tu casa'}
                        </label>
                        <input
                          id={`edit-odds-${pick.id}`}
                          type="text"
                          inputMode="text"
                          placeholder="-110"
                          aria-describedby={`edit-odds-${pick.id}-hint`}
                          aria-invalid={oddsInvalid ? true : undefined}
                          value={oddsDraft}
                          onChange={(e) => {
                            const val = e.target.value;
                            setOddsDraftById((prev) => ({ ...prev, [pick.id]: val }));
                            const parsed = parseAmericanOddsInput(val);
                            if (parsed !== null) {
                              onUpdatePick(pick.id, { side_odds: parsed, odds_estimated: false });
                            }
                          }}
                          className={`mono-nums mt-1 w-full rounded-lg border border-white/[0.14] bg-[#12141A] px-2.5 py-1.5 text-body text-[#F3F4F6] sm:text-small ${oddsInvalid ? 'input-invalid' : ''}`}
                        />
                        <FieldHint
                          id={`edit-odds-${pick.id}-hint`}
                          hint={ODDS_FORMAT_HINT}
                          error={oddsInvalid ? ODDS_FORMAT_ERROR : null}
                        />
                      </div>

                      <div>
                        <label
                          htmlFor={`edit-mxn-${pick.id}`}
                          className="block text-caption font-medium text-[#9CA3AF]"
                        >
                          Cuánto apostaste (MXN)
                        </label>
                        <div className="money-field mt-1">
                        <span className="money-prefix mono-nums text-small" aria-hidden="true">$</span>
                        <input
                          id={`edit-mxn-${pick.id}`}
                          type="number"
                          min="0"
                          step="5"
                          inputMode="decimal"
                          placeholder="100"
                          aria-describedby={`edit-mxn-${pick.id}-hint`}
                          value={calc.riskMxn}
                          onChange={(e) => {
                            const m = Number(e.target.value);
                            if (!Number.isFinite(m) || m < 0) return;
                            const nextUnits =
                              summary.oneUnitMxn > 0 ? roundUnits(m / summary.oneUnitMxn) : pick.stake_units;
                            onUpdatePick(pick.id, {
                              risk_mxn: roundMoney(m),
                              stake_units: nextUnits,
                            });
                          }}
                          className="mono-nums w-full rounded-lg border border-white/[0.14] bg-[#12141A] px-2.5 py-1.5 text-body text-[#F3F4F6] sm:text-small"
                        />
                        </div>
                        <FieldHint id={`edit-mxn-${pick.id}-hint`} hint="En pesos: $100" />
                      </div>
                    </div>
                  )}
                </motion.li>
              );
            })}
            </AnimatePresence>
          </ul>
        ) : picks.length > 0 ? (
          <DashedTeaserCard
            className="mt-4"
            compact
            previewVariant="picks"
            eyebrow={`Filtro · ${filter === 'pending' ? 'Pendientes' : 'Cerrados'}`}
            title={`No hay picks en ${filter === 'pending' ? 'Pendientes' : 'Cerrados'}.`}
            description="Cambia el filtro a Todos para revisar el historial completo de jugadas seguidas."
            primaryAction={{
              label: 'Mostrar todos',
              onClick: () => setFilter('all'),
              variant: 'secondary',
            }}
          />
        ) : (
          <DashedTeaserCard
            className="mt-4"
            compact
            previewVariant="picks"
            eyebrow="Tu registro en pesos"
            title="Aquí verás tus picks y cuánto llevas ganado."
            description="Toca Seguir en cualquier partido para recibir el monto sugerido en pesos (máx. 2.5% Pick / 1.0% Solo modelo) y ver si ganaste al cierre."
            primaryAction={
              onGoToSignals
                ? {
                    label: 'Ver partidos',
                    onClick: onGoToSignals,
                    variant: 'primary',
                  }
                : undefined
            }
          />
        )}
      </div>

            </motion.div>
          )}
        </AnimatePresence>
      </div>
      <DetailSheet
        variant="dialog"
        open={openDialog === 'bankroll'}
        onClose={() => setOpenDialog(null)}
        title="Ajustar banca"
        subtitle="Tu dinero inicial y cómo quieres apostar"
        initialFocusRef={bankrollInputRef}
      >
        <div className="space-y-3">
          <div className="grid grid-cols-1 gap-3">
            <div>
              <label htmlFor={bankrollId} className="block text-small font-medium text-[#CBD5E1]">
                ¿Con cuánto dinero empiezas? (MXN)
              </label>
              <input
                ref={bankrollInputRef}
                id={bankrollId}
                name="bankroll_mxn"
                type="number"
                min="0"
                step="100"
                inputMode="decimal"
                value={bankroll.bankrollMxn === 0 ? '' : bankroll.bankrollMxn}
                onChange={(e) => {
                  const parsed = Number(e.target.value);
                  const nextBank = Number.isFinite(parsed) && parsed >= 0 ? parsed : 0;
                  onChangeBankroll({
                    ...bankroll,
                    bankrollMxn: nextBank,
                  });
                }}
                className="mono-nums mt-1.5 w-full rounded-xl border border-white/[0.14] bg-[#090A0D]/75 px-3 py-2 text-body text-[#F3F4F6]"
              />
            </div>

            <div>
              <p className="text-small font-medium text-[#CBD5E1]">
                ¿Cómo quieres apostar?
              </p>
              <div
                role="group"
                aria-label="Nivel de apuesta"
                className="mt-1.5 grid grid-cols-1 gap-2"
              >
                {BETTING_LEVELS.map((lvl) => {
                  const isActive = activeLevel === lvl.id;
                  return (
                    <button
                      key={lvl.id}
                      type="button"
                      aria-pressed={isActive}
                      onClick={() =>
                        onChangeBankroll(applyBettingLevelToConfig(bankroll, lvl.id))
                      }
                      className={`flex min-h-[58px] flex-col justify-between rounded-xl border px-3 py-2 text-left transition-colors ${
                        isActive
                          ? 'border-[#C8F135]/65 bg-[#C8F135]/14 ring-1 ring-[#C8F135]/30'
                          : 'border-white/[0.12] bg-white/[0.03] hover:border-white/25'
                      }`}
                    >
                      <span className="flex items-center justify-between gap-1.5">
                        <span
                          className={`text-small font-bold ${
                            isActive ? 'text-[#C8F135]' : 'text-[#F8FAFC]'
                          }`}
                        >
                          {lvl.label}
                        </span>
                        {lvl.id === 'normal' && (
                          <span className="rounded-full border border-[#C8F135]/40 bg-[#C8F135]/12 px-1.5 py-0.5 text-caption font-bold text-[#C8F135]">
                            Recomendado
                          </span>
                        )}
                      </span>
                      <span className="mt-0.5 text-caption leading-snug text-[#8B9BB8]">
                        {lvl.shortDesc}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Plain-Spanish Protection Cap Strip + Optional Sync Button */}
          <div className="mono-nums flex flex-wrap items-center justify-between gap-2 text-small text-[#8B9BB8]">
            <p>
              Límite para cuidar tu dinero:{' '}
              <strong className="text-[#C8F135]">
                máx. {formatMxn(roundMoney(summary.currentBankrollMxn * MAX_KELLY_BANKROLL_CAP))}
              </strong>{' '}
              en Pick (2.5%) y{' '}
              <strong className="text-amber-200">
                máx. {formatMxn(roundMoney(summary.currentBankrollMxn * MAX_KELLY_MAYBE_CAP))}
              </strong>{' '}
              en Solo modelo (1%).
            </p>
          </div>
        </div>
      </DetailSheet>

      <DetailSheet
        variant="dialog"
        open={openDialog === 'calculator'}
        onClose={() => setOpenDialog(null)}
        title="¿Cuánto apostar?"
        subtitle="Calculadora en pesos · Máx. 2.5% Pick · 1% Solo modelo"
      >
        <div className="space-y-4">
            <p className="text-small text-[#9CA3AF]">
              Elige un partido o escribe la cuota de tu casa. Calculamos cuánto meter en pesos según tu dinero y tu nivel{' '}
              <strong className="text-[#CBD5E1]">{activeLevelMeta.label}</strong> para ganar bien sin arriesgar de más.
            </p>
          {simBankOverride !== null && (
            <button
              type="button"
              onClick={() => setSimBankOverride(null)}
              className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.04] px-3 py-1.5 text-small font-medium text-[#D1D5DB] hover:border-white/30 hover:text-[#F3F4F6]"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Usar mi dinero ({formatMxn(summary.currentBankrollMxn)})</span>
            </button>
          )}
        {/* Simulator controls */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div>
            {simBankOverride === null ? (
              <>
                <p id={simBankId} className="block text-small font-medium text-[#D1D5DB]">
                  Tu dinero disponible (MXN)
                </p>
                <div
                  aria-labelledby={simBankId}
                  className="mt-1.5 flex min-h-[44px] w-full items-center justify-between gap-2 rounded-xl border border-white/[0.14] bg-[#090A0D]/75 py-1 pr-1 pl-3"
                >
                  <span className="mono-nums text-body whitespace-nowrap text-[#F3F4F6]">
                    {formatMxn(summary.currentBankrollMxn)}
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      setSimBankOverride(summary.currentBankrollMxn);
                      requestAnimationFrame(() => simBankInputRef.current?.focus());
                    }}
                    className="inline-flex min-h-[44px] items-center rounded-lg px-2 text-small font-semibold whitespace-nowrap text-[#C8F135] hover:underline"
                  >
                    Probar con otro monto
                  </button>
                </div>
                <p className="mt-1 text-caption text-[#9CA3AF]">Sale de tu banca en Seguimiento.</p>
              </>
            ) : (
              <>
                <label htmlFor={simBankId} className="block text-small font-medium text-[#D1D5DB]">
                  Monto de prueba (MXN)
                </label>
                <input
                  id={simBankId}
                  ref={simBankInputRef}
                  type="number"
                  min="0"
                  step="100"
                  inputMode="decimal"
                  value={simBankrollMxn === 0 ? '' : simBankrollMxn}
                  onChange={(e) => {
                    const parsed = Number(e.target.value);
                    setSimBankOverride(Number.isFinite(parsed) && parsed >= 0 ? parsed : 0);
                  }}
                  className="mono-nums mt-1.5 w-full rounded-xl border border-white/[0.14] bg-[#090A0D]/75 px-3 py-2 text-body text-[#F3F4F6]"
                />
                <p className="mt-1 text-caption text-[#9CA3AF]">Solo para esta calculadora; no cambia tu bankroll.</p>
              </>
            )}
          </div>

          <div>
            <label htmlFor={simOddsId} className="block text-small font-medium text-[#D1D5DB]">
              Cuota del momento
            </label>
            <input
              id={simOddsId}
              type="text"
              inputMode="text"
              value={simOddsRaw}
              onChange={(e) => setSimOddsRaw(e.target.value)}
              placeholder="+100 o -110"
              className="mono-nums mt-1.5 w-full rounded-xl border border-white/[0.14] bg-[#090A0D]/75 px-3 py-2 text-body text-[#F3F4F6]"
            />
            <div className="mt-1.5 flex flex-wrap gap-1">
              {SIM_ODDS_PRESETS.map((preset) => {
                const lbl = formatAmericanOdds(preset);
                const active = simOdds === preset;
                return (
                  <button
                    key={preset}
                    type="button"
                    onClick={() => setSimOddsRaw(lbl)}
                    className={`mono-nums min-h-[44px] rounded-md border px-2 text-caption font-semibold transition-colors ${
                      active
                        ? 'border-[#C8F135]/55 bg-[#C8F135]/14 text-[#C8F135]'
                        : 'border-white/[0.10] bg-white/[0.03] text-[#9CA3AF] hover:text-[#F3F4F6]'
                    }`}
                  >
                    {lbl}
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <label htmlFor={simModeId} className="block text-small font-medium text-[#D1D5DB]">
              Partido o claridad de ventaja
            </label>
            <select
              id={simModeId}
              value={simSource}
              onChange={(e) => {
                const next = e.target.value;
                setSimSource(next);
                const cand = probCandidates.find((c) => c.key === next);
                if (cand) {
                  setSimOddsRaw(formatAmericanOdds(cand.odds));
                }
              }}
              className="mt-1.5 w-full rounded-xl border border-white/[0.14] bg-[#090A0D]/75 px-3 py-2 text-body text-[#F3F4F6]"
            >
              <optgroup label="Si no eliges partido">
                <option value="ev:3">Ventaja ligera</option>
                <option value="ev:5">Ventaja normal (estándar)</option>
                <option value="ev:8">Ventaja muy clara</option>
              </optgroup>
              {probCandidates.length > 0 && (
                <optgroup label="Picks de ODDSLOCK">
                  {probCandidates.map((c) => (
                    <option key={c.key} value={c.key}>
                      {c.label}
                    </option>
                  ))}
                </optgroup>
              )}
            </select>
          </div>

          {/* Highlighted Recommendation Box in MXN */}
          <div className="flex flex-col justify-between rounded-xl border border-[#C8F135]/40 bg-[#C8F135]/10 p-3">
            <p className="text-caption font-semibold text-[#C8F135]">
              Apuesta sugerida ({formatAmericanOdds(simOdds)})
            </p>
            {simSuggestion.hasValue && simSuggestion.suggestedMxn > 0 ? (
              <>
                <p className="mono-nums mt-1 text-display font-bold text-[#F3F4F6]">
                  <AnimatedNumber
                    value={simSuggestion.suggestedMxn}
                    format={formatMxn}
                    durationMs={220}
                  />
                </p>
                <p className="mono-nums mt-1 text-caption text-[#D1D5DB]">
                  Si ganas te llevas{' '}
                  <strong className="text-teal-300">+{formatMxn(simSuggestion.potentialProfitMxn)}</strong>
                </p>
                <p className="mono-nums text-caption text-[#9CA3AF]">
                  Nivel {activeLevelMeta.label}
                  {simSuggestion.isCapped
                    ? ` · Tope ${simSuggestion.capPct}%${selectedCandidate?.verdict === 'MAYBE' ? ' Solo modelo' : ''}`
                    : ' · dentro del límite'}
                </p>
              </>
            ) : (
              <>
                <p className="mono-nums mt-1 text-title font-bold text-rose-300">$0 MXN</p>
                <p className="mono-nums mt-1 text-caption text-[#D1D5DB]">
                  Mejor pasar a {formatAmericanOdds(simOdds)}: la cuota paga muy poco para el riesgo de este partido.
                </p>
              </>
            )}
          </div>
        </div>

        {/* Clean 3-column Quick Reference Table (fits 360px cleanly without horizontal overflow) */}
        <div className="mt-4 overflow-hidden rounded-xl border border-white/[0.08] bg-[#090A0D]/55">
          <table className="w-full border-collapse text-left text-small">
            <thead>
              <tr className="border-b border-white/[0.08] text-[#9CA3AF]">
                <th scope="col" className="px-3 py-2 font-semibold">
                  Cuota
                </th>
                <th scope="col" className="px-2 py-2 text-right font-semibold">
                  Apuesta sugerida
                </th>
                <th scope="col" className="px-3 py-2 text-right font-semibold">
                  Si ganas
                </th>
              </tr>
            </thead>
            <tbody className="mono-nums divide-y divide-white/[0.06]">
              {referenceRows.map((row) => {
                const isSelected = row.odds === simOdds;
                return (
                  <tr
                    key={row.odds}
                    onClick={() => setSimOddsRaw(row.oddsLabel)}
                    className={`cursor-pointer transition-colors ${
                      isSelected
                        ? 'bg-[#C8F135]/12 text-[#F3F4F6]'
                        : 'text-[#D1D5DB] hover:bg-white/[0.03]'
                    }`}
                  >
                    <td className="px-3 py-2 font-bold">
                      {row.oddsLabel}
                      {isSelected && (
                        <span className="ml-1.5 text-caption font-semibold text-[#C8F135]">●</span>
                      )}
                    </td>
                    <td className="px-2 py-2 text-right font-bold text-[#F3F4F6]">
                      {row.suggestedMxn > 0 ? formatMxn(row.suggestedMxn) : '$0'}
                      {row.isCapped && (
                        <span className="ml-1 rounded border border-[#C8F135]/40 px-1 py-0.5 text-caption font-bold text-[#C8F135]">
                          Máx.
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-2 text-right font-semibold text-teal-300">
                      {row.potentialProfitMxn > 0 ? `+${formatMxn(row.potentialProfitMxn)}` : '—'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="mt-2 text-caption text-[#9CA3AF]">
          Cuando la cuota es más alta (+200, +300), es más difícil acertar; por eso bajamos el monto para cuidar tu dinero (Máx. = límite de seguridad: 2.5% Pick / 1% Solo modelo). Toca cualquier fila para probar esa cuota.
        </p>
        </div>
      </DetailSheet>
    </section>
  );
}
