import { Check, Lock, Sparkles, Trophy } from 'lucide-react';
import type {
  LadderChallenge,
  LadderMetrics,
  LadderMode,
  RoadmapStep,
} from '../utils/ladderChallenge';
import { formatMxn } from '../utils/trackedPicks';

interface LadderProgressTrackProps {
  active: LadderChallenge | null;
  metrics: LadderMetrics | null;
  projectedSteps: RoadmapStep[];
  mode: LadderMode;
  vaultPct: number;
  targetMxn: number;
  overallSurvivalPct: number;
}

interface VisualStepNode {
  key: string;
  stepNumber: number;
  state: 'won' | 'pending' | 'current' | 'upcoming' | 'goal';
  badge: string;
  amountLabel: string;
  /** Monto destino si el escalón se gana; va en su propia línea, nunca truncado. */
  amountTo?: string;
  subLabel: string;
  isCapped?: boolean;
}

export function LadderProgressTrack({
  active,
  metrics,
  projectedSteps,
  mode,
  vaultPct,
  targetMxn,
  overallSurvivalPct,
}: LadderProgressTrackProps) {
  const nodes: VisualStepNode[] = [];

  if (active && metrics) {
    // Completed or pending real steps first (most recent 3 if long)
    const realSteps = active.steps.filter((s) => s.result !== 'push');
    for (const s of realSteps) {
      if (s.result === 'win') {
        nodes.push({
          key: `real-${s.id}`,
          stepNumber: s.stepNumber,
          state: 'won',
          badge: `#${s.stepNumber} ✓`,
          amountLabel: formatMxn(s.stake_mxn),
          subLabel: 'Ganado',
        });
      } else if (s.result === 'pending') {
        nodes.push({
          key: `real-${s.id}`,
          stepNumber: s.stepNumber,
          state: 'pending',
          badge: `#${s.stepNumber} ●`,
          amountLabel: formatMxn(s.stake_mxn),
          subLabel: 'En juego',
        });
      }
    }

    // Remaining projected steps
    if (!metrics.targetReached && !metrics.isBusted) {
      projectedSteps.forEach((st, idx) => {
        const isLast = idx === projectedSteps.length - 1;
        const isNextAction = idx === 0 && !metrics.hasPendingStep;
        nodes.push({
          key: `proj-${st.stepNumber}`,
          stepNumber: st.stepNumber,
          state: isNextAction ? 'current' : isLast ? 'goal' : 'upcoming',
          badge: isNextAction
            ? `#${st.stepNumber} ●`
            : isLast
              ? `#${st.stepNumber} ★`
              : `#${st.stepNumber}`,
          amountLabel: formatMxn(st.stakeMxn),
          amountTo: `→ ${formatMxn(st.totalAfterWinMxn)}`,
          subLabel: isNextAction
            ? 'Jugar ahora'
            : st.isFinalStepCapped
              ? 'Solo lo justo'
              : mode === 'vault' && st.vaultAddMxn > 0
                ? `+${formatMxn(st.vaultAddMxn)} guardado`
                : `${st.cumulativeSurvivalPct.toFixed(0)}% prob.`,
          isCapped: st.isFinalStepCapped,
        });
      });
    }
  } else {
    // Pre-start preview track
    projectedSteps.forEach((st, idx) => {
      const isLast = idx === projectedSteps.length - 1;
      const isFirst = idx === 0;
      nodes.push({
        key: `preview-${st.stepNumber}`,
        stepNumber: st.stepNumber,
        state: isFirst ? 'current' : isLast ? 'goal' : 'upcoming',
        badge: isFirst
          ? `#${st.stepNumber} ●`
          : isLast
            ? `#${st.stepNumber} ★`
            : `#${st.stepNumber}`,
        amountLabel: formatMxn(st.stakeMxn),
          amountTo: `→ ${formatMxn(st.totalAfterWinMxn)}`,
        subLabel: isFirst
          ? 'Inicio'
          : st.isFinalStepCapped
            ? 'Solo lo justo'
            : mode === 'vault' && st.vaultAddMxn > 0
              ? `+${formatMxn(st.vaultAddMxn)} guardado`
              : `${st.cumulativeSurvivalPct.toFixed(0)}% prob.`,
        isCapped: st.isFinalStepCapped,
      });
    });
  }

  if (nodes.length === 0) return null;

  // Keep track readable: cap displayed nodes to 6 with an ellipsis badge if > 6
  const visibleNodes =
    nodes.length <= 6
      ? nodes
      : [...nodes.slice(0, 4), nodes[nodes.length - 1]];
  const omittedCount = nodes.length > 6 ? nodes.length - 5 : 0;

  return (
    <div className="navy-inset cc-2 p-3 sm:p-4">
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="mono-nums text-caption font-semibold tracking-[0.14em] text-[#8B9BB8] uppercase">
            Ruta visual · {nodes.length} {nodes.length === 1 ? 'escalón' : 'escalones'} hasta{' '}
            {formatMxn(targetMxn)}
          </span>
          {mode === 'vault' && (
            <span className="mono-nums inline-flex items-center gap-1 rounded-full border border-teal-400/40 bg-teal-500/14 px-2 py-0.5 text-caption font-bold text-teal-300">
              <Lock className="h-3 w-3 shrink-0" aria-hidden="true" />
              <span>
                Guardado {vaultPct}%
                {active && metrics ? ` · ${formatMxn(metrics.vaultMxn)}` : ''}
              </span>
            </span>
          )}
        </div>
        <span className="mono-nums text-caption text-[#8B9BB8]">
          Prob. de llegar{' '}
          <strong className="text-[#C8F135]">{overallSurvivalPct.toFixed(1)}%</strong>
        </span>
      </div>

      {/* Responsive step rail */}
      <ol
        aria-label="Progreso visual de escalones"
        className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:flex lg:items-stretch lg:gap-2"
      >
        {visibleNodes.map((node, idx) => {
          const isWon = node.state === 'won';
          const isCurrent = node.state === 'current' || node.state === 'pending';
          const isGoal = node.state === 'goal';
          const showOmittedBefore = omittedCount > 0 && idx === visibleNodes.length - 1;

          return (
            <li
              key={node.key}
              className="flex min-w-0 items-stretch gap-2 lg:flex-1"
            >
              {showOmittedBefore && (
                <div
                  aria-hidden="true"
                  className="hidden items-center justify-center cc-3 border border-dashed border-white/[0.14] px-2 text-caption font-bold text-[#8B9BB8] lg:flex"
                >
                  +{omittedCount}
                </div>
              )}
              <div
                className={`flex w-full min-w-0 flex-col justify-between cc-3 border px-2.5 py-2 transition-colors ${
                  isCurrent
                    ? 'border-[#C8F135]/55 bg-[#C8F135]/12 ring-1 ring-[#C8F135]/25'
                    : isWon
                      ? 'ladder-step-celebrate border-teal-400/45 bg-teal-500/12'
                      : isGoal
                        ? 'border-sky-400/35 bg-sky-500/10'
                        : 'border-white/[0.10] bg-white/[0.03]'
                }`}
              >
                <div className="flex items-center justify-between gap-1">
                  <span
                    className={`mono-nums inline-flex items-center gap-1 text-caption font-bold ${
                      isCurrent
                        ? 'text-[#C8F135]'
                        : isWon
                          ? 'text-teal-300'
                          : isGoal
                            ? 'text-sky-300'
                            : 'text-[#8B9BB8]'
                    }`}
                  >
                    {isWon && <Check className="h-3 w-3 shrink-0" aria-hidden="true" />}
                    {isCurrent && <Sparkles className="h-3 w-3 shrink-0" aria-hidden="true" />}
                    {isGoal && <Trophy className="h-3 w-3 shrink-0" aria-hidden="true" />}
                    <span>{node.badge}</span>
                  </span>
                  {node.isCapped && (
                    <span className="mono-nums rounded-full border border-teal-400/45 bg-teal-500/14 px-1.5 py-0.5 text-caption font-bold text-teal-300">
                      Tope
                    </span>
                  )}
                </div>

                <p className="mono-nums mt-1.5 whitespace-nowrap text-small font-bold text-[#F8FAFC]">
                  {node.amountLabel}
                </p>
                {node.amountTo && (
                  <p className="mono-nums whitespace-nowrap text-small font-semibold text-[#C8F135]">
                    {node.amountTo}
                  </p>
                )}
                <p className="mono-nums mt-0.5 text-caption break-words text-[#8B9BB8]">
                  {node.subLabel}
                </p>
              </div>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
