import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion, useReducedMotion, type Variants } from 'framer-motion';
import {
  Bookmark,
  Calculator,
  Check,
  Download,
  Flame,
  Pencil,
  RotateCcw,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react';
import type { ActiveSignal } from '../types';
import {
  normalizeLadderState,
  type LadderState,
} from '../utils/ladderChallenge';
import {
  MAX_KELLY_BANKROLL_CAP,
  MAX_KELLY_MAYBE_CAP,
  buildBackupPayload,
  buildOddsReferenceTable,
  calculatePickMxn,
  calculateQuarterKellySuggestion,
  computeBankrollSummary,
  formatAmericanOdds,
  formatMxn,
  formatSignedMxn,
  formatUnitsValue,
  getKellyBankrollCap,
  parseBackupPayload,
  roundMoney,
  roundUnits,
  type BankrollConfig,
  type PickResult,
  type TrackedPick,
} from '../utils/trackedPicks';
import { formatGameSchedule } from '../utils/timeFormat';
import { AnimatedNumber } from './AnimatedNumber';
import { BankrollEquityChart } from './BankrollEquityChart';
import { DashedTeaserCard } from './DashedTeaserCard';
import { LadderChallengeSection } from './LadderChallengeSection';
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
  onRemovePick: (id: string) => void;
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

type MyPicksSubTab = 'bankroll' | 'ladder';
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
  onRemovePick,
  onClearAll,
  onImportBackup,
  onChangeLadderState,
  onOpenLadderTab,
  onRefreshLadderSignals,
  onGoToSignals,
}: MyPicksSectionProps) {
  const bankrollId = useId();
  const unitPctId = useId();
  const unitMxnId = useId();
  const simBankId = useId();
  const simOddsId = useId();
  const simModeId = useId();
  const simProbId = useId();
  const importInputRef = useRef<HTMLInputElement | null>(null);

  const [subTab, setSubTab] = useState<MyPicksSubTab>('bankroll');
  const [filter, setFilter] = useState<ResultFilter>('all');
  const [editingId, setEditingId] = useState<string | null>(null);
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
        : { duration: 0.14, ease: [0.16, 1, 0.3, 1] },
    },
    exit: {
      opacity: 0,
      transition: prefersReducedMotion
        ? { duration: 0 }
        : { duration: 0.08, ease: [0.7, 0, 0.84, 0] },
    },
  };

  // Simulator state (overrideBank = null follows live currentBankrollMxn automatically)
  const [simBankOverride, setSimBankOverride] = useState<number | null>(null);
  const [simOddsRaw, setSimOddsRaw] = useState<string>('+100');
  const [simSource, setSimSource] = useState<string>('ev:5');
  const [simCustomProb, setSimCustomProb] = useState<number>(55);

  const summary = useMemo(() => computeBankrollSummary(picks, bankroll), [picks, bankroll]);

  // Combine followed picks (with prob) and active signals for quick selection in the Kelly calculator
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
          label: `${p.recommended_side} (${p.cover_prob_pct.toFixed(1)}% · ${p.verdict === 'MAYBE' ? 'Valor' : 'Pick'} · Mis picks)`,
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
          label: `${s.recommended_side} (${s.cover_prob_pct.toFixed(1)}% · ${s.verdict === 'MAYBE' ? 'Valor' : 'Pick'} · ${s.sport})`,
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
    if (simSource === 'ev:5') return 5;
    if (simSource === 'ev:8') return 8;
    return null;
  }, [simSource]);

  const simEffectiveProb = useMemo(() => {
    if (selectedCandidate) {
      return { probPct: selectedCandidate.probPct, pushPct: selectedCandidate.pushPct };
    }
    if (simTargetEvPct !== null) {
      const b = simOdds > 0 ? simOdds / 100 : 100 / Math.abs(simOdds);
      const reqProb = Math.min(99, Math.max(1, ((1 + simTargetEvPct / 100) / (b + 1)) * 100));
      return { probPct: Math.round(reqProb * 10) / 10, pushPct: 0 };
    }
    return { probPct: simCustomProb, pushPct: 0 };
  }, [selectedCandidate, simTargetEvPct, simOdds, simCustomProb]);

  const simSuggestion = useMemo(
    () =>
      calculateQuarterKellySuggestion(
        simBankrollMxn,
        simOdds,
        simEffectiveProb.probPct,
        simEffectiveProb.pushPct,
        summary.oneUnitMxn,
        simCapFraction
      ),
    [simBankrollMxn, simOdds, simEffectiveProb, summary.oneUnitMxn, simCapFraction]
  );

  const referenceRows = useMemo(() => {
    if (simTargetEvPct !== null) {
      return buildOddsReferenceTable(simBankrollMxn, simTargetEvPct);
    }
    // Fixed probability mode (selected pick or manual %): show how ¼ Kelly reacts across odds!
    return [-200, -150, -120, -110, 100, 150, 200, 300].map((odds) => {
      const k = calculateQuarterKellySuggestion(
        simBankrollMxn,
        odds,
        simEffectiveProb.probPct,
        simEffectiveProb.pushPct,
        summary.oneUnitMxn,
        simCapFraction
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
  }, [simBankrollMxn, simTargetEvPct, simEffectiveProb, summary.oneUnitMxn, simCapFraction]);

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
        text: `Respaldo importado: ${parsed.picks.length} picks y bankroll ${formatMxn(parsed.bankroll.bankrollMxn)}.`,
      });
    } catch {
      setBackupFeedback({ kind: 'err', text: 'Error al leer el archivo de respaldo.' });
    }
  };

  const handleUnitPctChange = (raw: string) => {
    const parsed = Number(raw);
    if (!Number.isFinite(parsed) || parsed <= 0 || parsed > 100) return;
    const syncedMxn = roundMoney(summary.currentBankrollMxn * (parsed / 100));
    onChangeBankroll({
      ...bankroll,
      unitMode: 'pct',
      unitPct: parsed,
      fixedUnitMxn: syncedMxn,
    });
  };

  const handleUnitMxnChange = (raw: string) => {
    const parsed = Number(raw);
    if (!Number.isFinite(parsed) || parsed < 0) return;
    const syncedPct =
      summary.currentBankrollMxn > 0
        ? Math.max(0.05, Math.min(100, Math.round((parsed / summary.currentBankrollMxn) * 10000) / 100))
        : bankroll.unitPct;
    onChangeBankroll({
      ...bankroll,
      unitMode: 'mxn',
      fixedUnitMxn: roundMoney(parsed),
      unitPct: syncedPct,
    });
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
      {/* Sub-tab navigation inside Mis picks: Seguimiento y Bankroll | Reto Escalera */}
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
            onClick={() => setSubTab('bankroll')}
            className={`relative z-10 inline-flex min-h-[40px] items-center gap-1.5 whitespace-nowrap rounded-full px-2.5 text-xs font-bold transition-colors sm:px-3.5 ${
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
                    : { type: 'spring', stiffness: 420, damping: 32, mass: 0.8 }
                }
                className="seg-pill-active absolute inset-0 -z-10 rounded-full"
              />
            )}
            <Bookmark className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>Seguimiento y Bankroll</span>
          </button>
          <button
            id={`${bankrollId}-tab-ladder`}
            type="button"
            role="tab"
            aria-selected={subTab === 'ladder'}
            aria-controls={`${bankrollId}-panel-ladder`}
            onClick={() => {
              setSubTab('ladder');
              onOpenLadderTab();
            }}
            className={`relative z-10 inline-flex min-h-[40px] items-center gap-1.5 whitespace-nowrap rounded-full px-2.5 text-xs font-bold transition-colors sm:px-3.5 ${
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
                    : { type: 'spring', stiffness: 420, damping: 32, mass: 0.8 }
                }
                className="seg-pill-active absolute inset-0 -z-10 rounded-full"
              />
            )}
            <Flame className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>Reto Escalera</span>
            {ladderState.active && (
              <span
                className={`mono-nums rounded-full px-1.5 py-0.5 text-[10px] font-bold ${
                  subTab === 'ladder'
                    ? 'bg-[#C8F135] text-[#080C18]'
                    : 'border border-[#C8F135]/45 bg-[#C8F135]/14 text-[#C8F135]'
                }`}
              >
                #{ladderState.active.steps.length + 1}
              </span>
            )}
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
            >
              <LadderChallengeSection
                ladderState={ladderState}
                allSignals={ladderSignals}
                signalsLoading={ladderSignalsLoading}
                mainBankrollMxn={summary.currentBankrollMxn}
                nowMs={nowMs}
                onChangeLadderState={onChangeLadderState}
                onRefreshSignals={onRefreshLadderSignals}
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
              className="space-y-4"
            >
          <div className="elevated-card rounded-2xl p-4 sm:rounded-3xl sm:p-6">
        {/* Header + Export / Import / Clear actions */}
        <div className="flex flex-wrap items-end justify-between gap-3 border-b border-white/[0.08] pb-4">
          <div>
            <p className="mono-nums text-xs font-semibold tracking-[0.14em] text-[#9CA3AF] uppercase">
              Mis picks
            </p>
            <h2
              id="my-picks-heading"
              className="font-display-condensed mt-1 flex items-center gap-2 text-2xl font-extrabold text-[#F8FAFC] sm:text-3xl"
            >
              <Bookmark className="h-5 w-5 text-[#C8F135]" aria-hidden="true" />
              <span>Seguimiento y bankroll</span>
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
              className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.04] px-3 py-2 text-xs font-medium text-[#D1D5DB] transition-colors hover:border-white/30 hover:text-[#F3F4F6]"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Exportar</span>
            </button>
            <button
              type="button"
              onClick={() => importInputRef.current?.click()}
              className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.04] px-3 py-2 text-xs font-medium text-[#D1D5DB] transition-colors hover:border-white/30 hover:text-[#F3F4F6]"
            >
              <Upload className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Importar</span>
            </button>
            {picks.length > 0 && (
              <button
                type="button"
                onClick={onClearAll}
                className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.04] px-3 py-2 text-xs font-medium text-[#D1D5DB] transition-colors hover:border-rose-400/45 hover:text-rose-300"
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
            className={`mt-3 flex items-center justify-between gap-2 rounded-xl border px-3 py-2 text-xs ${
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

        {/* Live KPI Strip: Current Bankroll, Net P&L, ROI, Record (unified midnight-navy tokens) */}
        <div className="mt-4 grid grid-cols-2 gap-2.5 lg:grid-cols-4">
          <div className="navy-inset rounded-xl p-3">
            <p className="text-[11px] font-medium text-[#8B9BB8]">Bankroll actual</p>
            <p className="mono-nums mt-1 text-lg font-bold text-[#F8FAFC] sm:text-xl">
              <AnimatedNumber
                value={summary.currentBankrollMxn}
                format={formatMxn}
                durationMs={260}
              />
            </p>
            <p className="mono-nums mt-0.5 text-[11px] text-[#8B9BB8]">
              Inicial {formatMxn(summary.initialBankrollMxn)} · Disp.{' '}
              <strong className="text-[#CBD5E1]">{formatMxn(summary.availableBankrollMxn)}</strong>
            </p>
          </div>

          <div className="navy-inset rounded-xl p-3">
            <p className="text-[11px] font-medium text-[#8B9BB8]">P&amp;L neto cerrado</p>
            <p className={`mono-nums mt-1 text-lg font-bold sm:text-xl ${pnlColorClass}`}>
              <AnimatedNumber
                value={summary.settledProfitMxn}
                format={formatSignedMxn}
                durationMs={260}
              />
            </p>
            <p className="mono-nums mt-0.5 text-[11px] text-[#8B9BB8]">
              {summary.settledUnitsNet > 0 ? '+' : ''}
              {summary.settledUnitsNet.toFixed(2)}u · En riesgo{' '}
              <strong className="text-[#CBD5E1]">{formatMxn(summary.pendingRiskMxn)}</strong>
            </p>
          </div>

          <div className="navy-inset rounded-xl p-3">
            <p className="text-[11px] font-medium text-[#8B9BB8]">ROI real</p>
            <p className={`mono-nums mt-1 text-lg font-bold sm:text-xl ${roiColorClass}`}>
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
            <p className="mono-nums mt-0.5 text-[11px] text-[#8B9BB8]">
              {summary.settledRiskMxn > 0
                ? `Sobre ${formatMxn(summary.settledRiskMxn)} jugados`
                : 'Marca resultados para calcular'}
            </p>
          </div>

          <div className="navy-inset rounded-xl p-3">
            <p className="text-[11px] font-medium text-[#8B9BB8]">Récord (G-P-E)</p>
            <p className="mono-nums mt-1 text-lg font-bold text-[#F8FAFC] sm:text-xl">
              {summary.wins}-{summary.losses}
              {summary.pushes > 0 ? `-${summary.pushes}` : ''}
            </p>
            <p className="mono-nums mt-0.5 text-[11px] text-[#8B9BB8]">
              {summary.winRatePct != null ? `${summary.winRatePct.toFixed(1)}% acierto` : 'Sin cerrados'} ·{' '}
              {summary.pendingCount} pend.
            </p>
          </div>
        </div>

        {/* Interactive SVG Bankroll Equity Curve */}
        <BankrollEquityChart picks={picks} bankroll={bankroll} summary={summary} />

        {/* Editable Initial Bankroll & 1u (% or direct MXN) */}
        <div className="mt-4 grid grid-cols-1 gap-3 border-b border-white/[0.08] pb-4 sm:grid-cols-3">
          <div>
            <label htmlFor={bankrollId} className="block text-xs font-medium text-[#D1D5DB]">
              Bankroll inicial (MXN)
            </label>
            <input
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
              className="mono-nums mt-1.5 w-full rounded-xl border border-white/[0.14] bg-[#090A0D]/75 px-3 py-2 text-base text-[#F3F4F6] sm:text-sm"
            />
          </div>

          <div>
            <label htmlFor={unitPctId} className="flex items-center justify-between text-xs font-medium text-[#D1D5DB]">
              <span>Valor de 1u (% del bank)</span>
              {bankroll.unitMode !== 'mxn' && (
                <span className="rounded-full border border-[#C8F135]/40 bg-[#C8F135]/12 px-1.5 py-0.5 text-[10px] font-bold text-[#C8F135]">
                  Activo
                </span>
              )}
            </label>
            <input
              id={unitPctId}
              name="unit_pct"
              type="number"
              min="0.1"
              max="25"
              step="0.25"
              inputMode="decimal"
              value={bankroll.unitMode === 'mxn' ? summary.effectiveUnitPct : bankroll.unitPct}
              onChange={(e) => handleUnitPctChange(e.target.value)}
              className="mono-nums mt-1.5 w-full rounded-xl border border-white/[0.14] bg-[#090A0D]/75 px-3 py-2 text-base text-[#F3F4F6] sm:text-sm"
            />
          </div>

          <div>
            <label htmlFor={unitMxnId} className="flex items-center justify-between text-xs font-medium text-[#D1D5DB]">
              <span>Valor de 1u (MXN directo)</span>
              {bankroll.unitMode === 'mxn' && (
                <span className="rounded-full border border-[#C8F135]/40 bg-[#C8F135]/12 px-1.5 py-0.5 text-[10px] font-bold text-[#C8F135]">
                  Fijo
                </span>
              )}
            </label>
            <input
              id={unitMxnId}
              name="unit_mxn"
              type="number"
              min="0"
              step="5"
              inputMode="decimal"
              value={summary.oneUnitMxn === 0 ? '' : summary.oneUnitMxn}
              onChange={(e) => handleUnitMxnChange(e.target.value)}
              className="mono-nums mt-1.5 w-full rounded-xl border border-white/[0.14] bg-[#090A0D]/75 px-3 py-2 text-base text-[#F3F4F6] sm:text-sm"
            />
          </div>
        </div>

        {/* Unit & Risk equivalence strip */}
        <div className="mono-nums mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-[#9CA3AF]">
          <p>
            1u actual = <strong className="text-[#F3F4F6]">{formatMxn(summary.oneUnitMxn)}</strong> (
            {summary.effectiveUnitPct.toFixed(2)}% del bank) · Tope ¼ Kelly:{' '}
            <strong className="text-[#C8F135]">
              2.5% ({formatMxn(roundMoney(summary.currentBankrollMxn * MAX_KELLY_BANKROLL_CAP))})
            </strong>{' '}
            · Valor:{' '}
            <strong className="text-amber-200">
              1% ({formatMxn(roundMoney(summary.currentBankrollMxn * MAX_KELLY_MAYBE_CAP))})
            </strong>
          </p>
          {summary.pendingCount > 0 && (
            <p>
              Pendientes ({summary.pendingCount}):{' '}
              <strong className="text-[#F3F4F6]">{formatMxn(summary.pendingRiskMxn)}</strong> · Ganancia
              pot.: <strong className="text-teal-300">+{formatMxn(summary.pendingPotentialProfitMxn)}</strong>
            </p>
          )}
        </div>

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
                    className={`mono-nums min-h-[38px] whitespace-nowrap rounded-full px-2.5 text-xs font-semibold transition-colors sm:px-3 ${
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
            <p className="text-[11px] text-[#9CA3AF]">
              Los resultados finales se auto-detectan desde Auditoría y siempre puedes editarlos en 1 clic.
            </p>
          </div>
        )}

        {/* Followed picks list */}
        {filteredPicks.length > 0 ? (
          <ul className="mt-3 divide-y divide-white/[0.08]">
            <AnimatePresence initial={false}>
              {filteredPicks.map((pick) => {
              const res: PickResult = pick.result ?? 'pending';
              const calc = calculatePickMxn(pick, bankroll, summary.currentBankrollMxn);
              const sched = formatGameSchedule(pick.commence_time, nowMs);
              const stakeStr = formatUnitsValue(pick.stake_units);
              const oddsStr = formatAmericanOdds(pick.side_odds);
              const isEditing = editingId === pick.id;
              const oddsDraft = oddsDraftById[pick.id] ?? oddsStr;

              const isSpread =
                pick.market === 'spreads' || pick.market === 'spreads_1h' || pick.market === 'moneyline';
              const isFirstHalf = pick.market === 'spreads_1h' || pick.market === 'totals_1h';

              const kelly =
                typeof pick.cover_prob_pct === 'number' && pick.cover_prob_pct > 0
                  ? calculateQuarterKellySuggestion(
                      summary.currentBankrollMxn,
                      pick.side_odds,
                      pick.cover_prob_pct,
                      pick.push_prob_pct ?? 0,
                      summary.oneUnitMxn,
                      getKellyBankrollCap(pick.verdict)
                    )
                  : null;

              const applyKellyToPick = () => {
                if (!kelly || !kelly.hasValue) return;
                const nextUnits =
                  summary.oneUnitMxn > 0
                    ? roundUnits(kelly.suggestedMxn / summary.oneUnitMxn)
                    : pick.stake_units;
                onUpdatePick(pick.id, {
                  risk_mxn: kelly.suggestedMxn,
                  stake_units: nextUnits,
                });
              };

              return (
                <motion.li
                  key={pick.id}
                  layout={prefersReducedMotion ? false : 'position'}
                  initial={
                    prefersReducedMotion ? false : { opacity: 0, y: -6, scale: 0.98 }
                  }
                  animate={{ opacity: 1, y: 0, scale: 1 }}
                  exit={
                    prefersReducedMotion
                      ? { opacity: 0 }
                      : { opacity: 0, scale: 0.98 }
                  }
                  transition={
                    prefersReducedMotion
                      ? { duration: 0 }
                      : { duration: 0.2, ease: [0.22, 1, 0.36, 1] }
                  }
                  className={`space-y-3 py-3.5 ${
                    highlightedNewIds.has(pick.id) ? 'pick-pop-in' : ''
                  }`}
                >
                  {/* Top row: Matchup + Pick + Stake/P&L */}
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
                        <p className="flex flex-wrap items-center gap-1.5 text-sm font-bold text-[#F3F4F6]">
                          <span>{pick.recommended_side}</span>
                          {isFirstHalf && (
                            <span className="mono-nums rounded-full border border-sky-400/45 bg-sky-500/14 px-2 py-0.5 text-[11px] font-bold text-sky-300">
                              1H
                            </span>
                          )}
                          <span className="mono-nums rounded-md border border-white/[0.12] bg-white/[0.04] px-1.5 py-0.5 text-xs font-semibold text-[#D1D5DB]">
                            {oddsStr}
                          </span>
                          <span className="mono-nums text-xs font-normal text-[#9CA3AF]">
                            {pick.sport}
                          </span>
                          {pick.result_source === 'auto' && res !== 'pending' && (
                            <span className="mono-nums rounded-full border border-teal-400/40 bg-teal-500/14 px-2 py-0.5 text-[10px] font-semibold text-teal-300">
                              Auto{pick.final_score ? ` · ${pick.final_score}` : ''}
                            </span>
                          )}
                        </p>
                        <p className="mono-nums mt-0.5 text-xs text-[#9CA3AF]">
                          {pick.matchup} · {sched.fullLabel}
                        </p>
                      </div>
                    </div>

                    {/* Right side: Actual bet money & realized or potential P&L */}
                    <div className="mono-nums text-left sm:text-right">
                      <p className="text-sm font-bold text-[#F3F4F6]">
                        {formatMxn(calc.riskMxn)}{' '}
                        <span className="text-xs font-medium text-[#9CA3AF]">({stakeStr})</span>
                      </p>
                      {res === 'pending' && (
                        <p className="text-xs font-semibold text-teal-300">
                          Ganancia pot. +{formatMxn(calc.profitMxn)}
                        </p>
                      )}
                      {res === 'win' && (
                        <p className="text-xs font-bold text-teal-300">
                          Ganado {formatSignedMxn(calc.settledProfitMxn)} (+
                          {calc.settledUnits.toFixed(2)}u)
                        </p>
                      )}
                      {res === 'loss' && (
                        <p className="text-xs font-bold text-rose-300">
                          Perdido {formatSignedMxn(calc.settledProfitMxn)} (
                          {calc.settledUnits.toFixed(2)}u)
                        </p>
                      )}
                      {res === 'push' && (
                        <p className="text-xs font-semibold text-amber-200">
                          Push · $0 (reembolso)
                        </p>
                      )}
                    </div>
                  </div>

                  {/* ¼ Kelly suggestion strip (for pending picks with model probability) */}
                  {kelly && res === 'pending' && (
                    <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-white/[0.08] bg-[#090A0D]/55 px-3 py-2 text-xs">
                      <div className="mono-nums flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[#D1D5DB]">
                        <span className="inline-flex items-center gap-1 font-semibold text-[#C8F135]">
                          <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Sugerido ¼ Kelly:</span>
                        </span>
                        {kelly.hasValue ? (
                          <>
                            <strong className="text-[#F3F4F6]">{formatMxn(kelly.suggestedMxn)}</strong>
                            <span className="text-[#9CA3AF]">
                              ({kelly.appliedPct.toFixed(2)}% bank
                              {kelly.isCapped
                                ? ` · tope ${kelly.capPct}%${pick.verdict === 'MAYBE' ? ' Valor' : ''}`
                                : ''}{' '}
                              · EV +{kelly.evPct.toFixed(1)}%)
                            </span>
                          </>
                        ) : (
                          <span className="font-semibold text-rose-300">
                            $0 MXN — Sin valor a {oddsStr} (prob. modelo {pick.cover_prob_pct?.toFixed(1)}% vs mín.{' '}
                            {kelly.impliedProbPct.toFixed(1)}%)
                          </span>
                        )}
                      </div>

                      {kelly.hasValue && Math.abs(kelly.suggestedMxn - calc.riskMxn) >= 0.5 && (
                        <button
                          type="button"
                          onClick={applyKellyToPick}
                          className="inline-flex min-h-[36px] items-center gap-1 rounded-full border border-[#C8F135]/45 bg-[#C8F135]/12 px-2.5 py-1 text-[11px] font-bold text-[#C8F135] transition-colors hover:bg-[#C8F135]/20"
                        >
                          <Check className="h-3 w-3" aria-hidden="true" />
                          <span>Usar {formatMxn(kelly.suggestedMxn)}</span>
                        </button>
                      )}
                    </div>
                  )}

                  {/* Bottom controls: Result pills + Edit / Remove */}
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div
                      role="group"
                      aria-label={`Resultado de ${pick.recommended_side}`}
                      className="flex flex-wrap items-center gap-1.5"
                    >
                      {RESULT_PILLS.map((pill) => {
                        const isActive = res === pill.value;
                        return (
                          <button
                            key={pill.value}
                            type="button"
                            aria-pressed={isActive}
                            onClick={() =>
                              onUpdatePick(pick.id, {
                                result: pill.value,
                                result_source: 'manual',
                              })
                            }
                            className={`inline-flex min-h-[40px] items-center gap-1 rounded-full border px-3 py-1.5 text-xs font-semibold transition-colors ${
                              isActive
                                ? pill.activeClass
                                : 'border-white/[0.12] bg-white/[0.03] text-[#9CA3AF] hover:border-white/25 hover:text-[#F3F4F6]'
                            }`}
                          >
                            {pill.value === 'win' && isActive && (
                              <motion.span
                                initial={prefersReducedMotion ? false : { scale: 0.55, opacity: 0 }}
                                animate={{ scale: [0.55, 1.18, 1], opacity: 1 }}
                                transition={
                                  prefersReducedMotion
                                    ? { duration: 0 }
                                    : { duration: 0.24, ease: [0.16, 1, 0.3, 1] }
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
                            setEditingId(null);
                          } else {
                            setOddsDraftById((prev) => ({ ...prev, [pick.id]: oddsStr }));
                            setEditingId(pick.id);
                          }
                        }}
                        className={`inline-flex min-h-[40px] items-center gap-1 rounded-full border px-3 py-1.5 text-xs font-medium transition-colors ${
                          isEditing
                            ? 'border-[#C8F135]/50 bg-[#C8F135]/14 text-[#C8F135]'
                            : 'border-white/[0.14] bg-white/[0.04] text-[#D1D5DB] hover:border-white/30 hover:text-[#F3F4F6]'
                        }`}
                      >
                        <Pencil className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>{isEditing ? 'Listo' : 'Editar'}</span>
                      </button>

                      <button
                        type="button"
                        onClick={() => onRemovePick(pick.id)}
                        aria-label={`Quitar ${pick.recommended_side} de Mis picks`}
                        className="inline-flex min-h-[40px] items-center gap-1 rounded-full border border-white/[0.14] bg-white/[0.04] px-3 py-1.5 text-xs font-medium text-[#D1D5DB] transition-colors hover:border-rose-400/45 hover:text-rose-300"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>Quitar</span>
                      </button>
                    </div>
                  </div>

                  {/* Inline editor: Real Odds, Units, Real MXN */}
                  {isEditing && (
                    <div className="grid grid-cols-1 gap-2.5 rounded-xl border border-white/[0.10] bg-[#090A0D]/70 p-3 sm:grid-cols-3">
                      <div>
                        <label
                          htmlFor={`edit-odds-${pick.id}`}
                          className="block text-[11px] font-medium text-[#9CA3AF]"
                        >
                          Momio real (ej. -110 o +100)
                        </label>
                        <input
                          id={`edit-odds-${pick.id}`}
                          type="text"
                          inputMode="text"
                          value={oddsDraft}
                          onChange={(e) => {
                            const val = e.target.value;
                            setOddsDraftById((prev) => ({ ...prev, [pick.id]: val }));
                            const parsed = parseAmericanOddsInput(val);
                            if (parsed !== null) {
                              onUpdatePick(pick.id, { side_odds: parsed });
                            }
                          }}
                          className="mono-nums mt-1 w-full rounded-lg border border-white/[0.14] bg-[#12141A] px-2.5 py-1.5 text-base text-[#F3F4F6] sm:text-xs"
                        />
                      </div>

                      <div>
                        <label
                          htmlFor={`edit-units-${pick.id}`}
                          className="block text-[11px] font-medium text-[#9CA3AF]"
                        >
                          Unidades (1u = {formatMxn(summary.oneUnitMxn)})
                        </label>
                        <input
                          id={`edit-units-${pick.id}`}
                          type="number"
                          min="0"
                          step="0.25"
                          inputMode="decimal"
                          value={pick.stake_units}
                          onChange={(e) => {
                            const u = Number(e.target.value);
                            if (!Number.isFinite(u) || u < 0) return;
                            onUpdatePick(pick.id, {
                              stake_units: roundUnits(u),
                              risk_mxn: roundMoney(summary.oneUnitMxn * u),
                            });
                          }}
                          className="mono-nums mt-1 w-full rounded-lg border border-white/[0.14] bg-[#12141A] px-2.5 py-1.5 text-base text-[#F3F4F6] sm:text-xs"
                        />
                      </div>

                      <div>
                        <label
                          htmlFor={`edit-mxn-${pick.id}`}
                          className="block text-[11px] font-medium text-[#9CA3AF]"
                        >
                          Monto apostado (MXN)
                        </label>
                        <input
                          id={`edit-mxn-${pick.id}`}
                          type="number"
                          min="0"
                          step="5"
                          inputMode="decimal"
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
                          className="mono-nums mt-1 w-full rounded-lg border border-white/[0.14] bg-[#12141A] px-2.5 py-1.5 text-base text-[#F3F4F6] sm:text-xs"
                        />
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
            eyebrow="Registro de banca ¼ Kelly"
            title="Tu bitácora de picks y ROI aparecerá aquí."
            description="Toca Seguir en cualquier señal para calcular tu monto óptimo en MXN (tope 2.5% Pick / 1.0% Valor) y auditar tu resultado al cierre."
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

      {/* Quarter-Kelly Optimal Bet Simulator + Quick Odds Reference Table */}
      <div className="elevated-card rounded-2xl p-4 sm:rounded-3xl sm:p-6">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-white/[0.08] pb-3.5">
          <div>
            <p className="mono-nums text-xs font-semibold tracking-[0.14em] text-[#9CA3AF] uppercase">
              Optimizador ¼ Kelly · Tope 2.5% Pick · 1% Valor
            </p>
            <h3 className="font-display-condensed mt-1 flex items-center gap-2 text-2xl font-extrabold text-[#F8FAFC] sm:text-3xl">
              <Calculator className="h-5 w-5 text-[#C8F135]" aria-hidden="true" />
              <span>Optimizador ¼ Kelly</span>
            </h3>
            <p className="mt-1 text-xs text-[#9CA3AF]">
              Calcula el monto óptimo para maximizar crecimiento compuesto sin sobreexponer tu bank. Ajusta tu
              bankroll (ej. $700 MXN) y el momio real (ej. +100).
            </p>
          </div>

          {simBankOverride !== null && (
            <button
              type="button"
              onClick={() => setSimBankOverride(null)}
              className="inline-flex min-h-[40px] items-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.04] px-3 py-1.5 text-xs font-medium text-[#D1D5DB] hover:border-white/30 hover:text-[#F3F4F6]"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Usar mi bank ({formatMxn(summary.currentBankrollMxn)})</span>
            </button>
          )}
        </div>

        {/* Simulator controls */}
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <label htmlFor={simBankId} className="block text-xs font-medium text-[#D1D5DB]">
              Tu bankroll (MXN)
            </label>
            <input
              id={simBankId}
              type="number"
              min="0"
              step="100"
              inputMode="decimal"
              value={simBankrollMxn === 0 ? '' : simBankrollMxn}
              onChange={(e) => {
                const parsed = Number(e.target.value);
                setSimBankOverride(Number.isFinite(parsed) && parsed >= 0 ? parsed : 0);
              }}
              className="mono-nums mt-1.5 w-full rounded-xl border border-white/[0.14] bg-[#090A0D]/75 px-3 py-2 text-base text-[#F3F4F6] sm:text-sm"
            />
          </div>

          <div>
            <label htmlFor={simOddsId} className="block text-xs font-medium text-[#D1D5DB]">
              Momio de la cuota
            </label>
            <input
              id={simOddsId}
              type="text"
              inputMode="text"
              value={simOddsRaw}
              onChange={(e) => setSimOddsRaw(e.target.value)}
              placeholder="+100 o -110"
              className="mono-nums mt-1.5 w-full rounded-xl border border-white/[0.14] bg-[#090A0D]/75 px-3 py-2 text-base text-[#F3F4F6] sm:text-sm"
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
                    className={`mono-nums min-h-[30px] rounded-md border px-2 text-[11px] font-semibold transition-colors ${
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
            <label htmlFor={simModeId} className="block text-xs font-medium text-[#D1D5DB]">
              Pick o nivel de ventaja (EV)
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
              className="mt-1.5 w-full rounded-xl border border-white/[0.14] bg-[#090A0D]/75 px-3 py-2 text-base text-[#F3F4F6] sm:text-sm"
            >
              <optgroup label="Niveles de ventaja típicos">
                <option value="ev:3">Conservador (+3% EV)</option>
                <option value="ev:5">Estándar modelo (+5% EV)</option>
                <option value="ev:8">Fuerte Tier 1 (+8% EV)</option>
                <option value="custom">Probabilidad manual (%)</option>
              </optgroup>
              {probCandidates.length > 0 && (
                <optgroup label="Picks del modelo">
                  {probCandidates.map((c) => (
                    <option key={c.key} value={c.key}>
                      {c.label}
                    </option>
                  ))}
                </optgroup>
              )}
            </select>

            {simSource === 'custom' && (
              <div className="mt-2">
                <label htmlFor={simProbId} className="block text-[11px] text-[#9CA3AF]">
                  Probabilidad estimada (%)
                </label>
                <input
                  id={simProbId}
                  type="number"
                  min="5"
                  max="95"
                  step="0.5"
                  inputMode="decimal"
                  value={simCustomProb}
                  onChange={(e) => {
                    const p = Number(e.target.value);
                    if (Number.isFinite(p) && p >= 1 && p <= 99) setSimCustomProb(p);
                  }}
                  className="mono-nums mt-1 w-full rounded-lg border border-white/[0.14] bg-[#12141A] px-2.5 py-1.5 text-base text-[#F3F4F6] sm:text-xs"
                />
              </div>
            )}
          </div>

          {/* Highlighted Recommendation Box */}
          <div className="flex flex-col justify-between rounded-xl border border-[#C8F135]/40 bg-[#C8F135]/10 p-3">
            <p className="text-[11px] font-semibold text-[#C8F135]">
              Monto sugerido ({formatAmericanOdds(simOdds)})
            </p>
            {simSuggestion.hasValue ? (
              <>
                <p className="mono-nums mt-1 text-2xl font-bold text-[#F3F4F6]">
                  <AnimatedNumber
                    value={simSuggestion.suggestedMxn}
                    format={formatMxn}
                    durationMs={220}
                  />
                </p>
                <p className="mono-nums mt-1 text-[11px] text-[#D1D5DB]">
                  {simSuggestion.appliedPct.toFixed(2)}% del bank
                  {simSuggestion.isCapped
                    ? ` (tope ${simSuggestion.capPct}%${selectedCandidate?.verdict === 'MAYBE' ? ' Valor' : ''})`
                    : ''}{' '}
                  · Ganas{' '}
                  <strong className="text-teal-300">+{formatMxn(simSuggestion.potentialProfitMxn)}</strong>
                </p>
                <p className="mono-nums text-[11px] text-[#9CA3AF]">
                  Prob. {simEffectiveProb.probPct.toFixed(1)}% vs mín.{' '}
                  {simSuggestion.impliedProbPct.toFixed(1)}% (EV{' '}
                  <AnimatedNumber
                    value={simSuggestion.evPct}
                    format={(v) => `+${v.toFixed(1)}%`}
                    durationMs={220}
                  />
                  )
                </p>
              </>
            ) : (
              <>
                <p className="mono-nums mt-1 text-xl font-bold text-rose-300">$0 MXN</p>
                <p className="mono-nums mt-1 text-[11px] text-[#D1D5DB]">
                  Sin valor a {formatAmericanOdds(simOdds)}: necesitas &gt;
                  {simSuggestion.impliedProbPct.toFixed(1)}% (tienes {simEffectiveProb.probPct.toFixed(1)}%).
                </p>
              </>
            )}
          </div>
        </div>

        {/* Quick Reference Table by Odds (-200 to +300) */}
        <div className="mt-4 overflow-x-auto rounded-xl border border-white/[0.08] bg-[#090A0D]/55">
          <table className="w-full min-w-[460px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-white/[0.08] text-[#9CA3AF]">
                <th scope="col" className="px-3 py-2 font-semibold">
                  Cuota
                </th>
                <th scope="col" className="px-2 py-2 text-right font-semibold">
                  {simTargetEvPct !== null ? 'Prob. necesaria' : 'Prob. mín.'}
                </th>
                <th scope="col" className="px-2 py-2 text-right font-semibold">
                  % Bank (¼ Kelly)
                </th>
                <th scope="col" className="px-2 py-2 text-right font-semibold">
                  Mete ({formatMxn(simBankrollMxn)})
                </th>
                <th scope="col" className="px-3 py-2 text-right font-semibold">
                  Ganas neto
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
                        <span className="ml-1.5 text-[10px] font-semibold text-[#C8F135]">●</span>
                      )}
                    </td>
                    <td className="px-2 py-2 text-right text-[#9CA3AF]">
                      {simTargetEvPct !== null
                        ? `${row.requiredWinProbPct.toFixed(1)}%`
                        : `${row.impliedProbPct.toFixed(1)}%`}
                    </td>
                    <td className="px-2 py-2 text-right">
                      {row.appliedPct.toFixed(2)}%
                      {row.isCapped ? ' *' : ''}
                    </td>
                    <td className="px-2 py-2 text-right font-bold text-[#F3F4F6]">
                      {row.suggestedMxn > 0 ? formatMxn(row.suggestedMxn) : '$0'}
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
        <p className="mt-2 text-[11px] text-[#9CA3AF]">
          Con la misma ventaja esperada, cuotas más altas (+200, +300) tienen mayor varianza y ¼ Kelly reduce el
          monto para proteger tu bankroll (* = tope de seguridad: 2.5% Pick / 1% Valor). Toca cualquier fila para cargarla en el simulador.
        </p>
      </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </section>
  );
}
