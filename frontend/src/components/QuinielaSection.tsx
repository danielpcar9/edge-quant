import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import {
  Check,
  Copy,
  Plus,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Trophy,
} from 'lucide-react';
import type { QuinielaGame, QuinielaQuestionValidation, QuinielaResponse } from '../types';
import {
  buildDefaultBallot,
  DEFAULT_FG_BOUNDS,
  DEFAULT_MARGIN_CUTS,
  DEFAULT_TD_BOUNDS,
  DEFAULT_TOTAL_PTS_1H_CUTS,
  DEFAULT_TOTAL_PTS_CUTS,
  filterUpcomingQuinielaGames,
  getQuinielaLineMoveNotice,
  QUINIELA_TEMPLATES,
  solveQuinielaQuestion,
  type QuinielaBallotItem,
  type QuinielaCutoffs,
  type QuinielaQuestionType,
} from '../utils/quinielaSolver';
import { EASE_STANDARD, rowStaggerDelay } from '../utils/motion';
import { formatGameSchedule } from '../utils/timeFormat';
import { peekMotionIntensity, primeSuccessPulse } from '../utils/motionFrequency';
import { UNDO_DURATION_MS, UNDO_LABEL, type Notify } from '../utils/notify';
import { MorphIcon } from './MorphIcon';
import { DashedTeaserCard } from './DashedTeaserCard';
import { MatchupLogos } from './TeamLogo';

interface QuinielaSectionProps {
  data: QuinielaResponse | null;
  nowMs: number;
  loading?: boolean;
  savedBallot: QuinielaBallotItem[];
  onChangeBallot: (
    updater:
      | QuinielaBallotItem[]
      | ((prevItems: QuinielaBallotItem[]) => QuinielaBallotItem[])
  ) => void;
  onOpenHowItWorks?: () => void;
  /** Toast compartido: cambiar/quitar respuesta, quitar pregunta o restaurar semana se deshacen. */
  onNotify?: Notify;
}

const MARGIN_PRESETS: { label: string; cuts: [number, number] }[] = [
  { label: '1-4 / 5-9 / 10+', cuts: [4, 9] },
  { label: '1-6 / 7-13 / 14+', cuts: [6, 13] },
  { label: '1-3 / 4-7 / 8+', cuts: [3, 7] },
];

const TOTAL_PTS_PRESETS: { label: string; cuts: [number, number, number, number] }[] = [
  { label: '0-34 … 56+', cuts: [34, 41, 48, 55] },
  { label: '0-37 … 59+', cuts: [37, 44, 51, 58] },
  { label: '0-30 … 52+', cuts: [30, 37, 44, 51] },
];

const TOTAL_1H_PRESETS: { label: string; cuts: [number, number, number, number] }[] = [
  { label: '0-17 … 30+', cuts: [17, 21, 25, 29] },
  { label: '0-13 … 28+', cuts: [13, 17, 22, 27] },
  { label: '0-19 … 32+', cuts: [19, 23, 27, 31] },
];

const TD_PRESETS: { label: string; bounds: [number, number] }[] = [
  { label: '0-2 … 7+', bounds: [2, 7] },
  { label: '0-3 … 8+', bounds: [3, 8] },
  { label: '0-1 … 6+', bounds: [1, 6] },
];

const FG_PRESETS: { label: string; bounds: [number, number] }[] = [
  { label: '0 … 5+', bounds: [0, 5] },
  { label: '0-1 … 6+', bounds: [1, 6] },
  { label: '0 … 4+', bounds: [0, 4] },
];

function parseIntSafe(raw: string, fallback: number): number {
  const n = Number.parseInt(raw.replace(/[^\d]/g, ''), 10);
  return Number.isFinite(n) ? n : fallback;
}

function formatSpreadSigned(val: number): string {
  const n = Math.abs(val) < 0.05 ? 0 : val;
  return n > 0 ? `+${n.toFixed(1)}` : n.toFixed(1);
}

interface QuinielaCardProps {
  item: QuinielaBallotItem;
  index: number;
  game: QuinielaGame;
  games: QuinielaGame[];
  nowMs: number;
  canDelete: boolean;
  onChangeGame: (gameId: string) => void;
  onChangeType: (questionType: QuinielaQuestionType) => void;
  onChangeCutoffs: (cutoffs: QuinielaCutoffs) => void;
  onSelectOption: (optionKey: string) => void;
  onRemove: () => void;
}

function QuinielaCard({
  item,
  index,
  game,
  games,
  nowMs,
  canDelete,
  onChangeGame,
  onChangeType,
  onChangeCutoffs,
  onSelectOption,
  onRemove,
}: QuinielaCardProps) {
  const prefersReducedMotion = useReducedMotion();
  const idBase = useId();
  const gameSelectId = `${idBase}-game`;
  // Pulso de éxito al votar: la MISMA opción crece y vuelve; el voto se guarda al instante.
  const [pulsingKey, setPulsingKey] = useState<string | null>(null);
  const pulseTimerRef = useRef<number | null>(null);
  useEffect(
    () => () => {
      if (pulseTimerRef.current !== null) window.clearTimeout(pulseTimerRef.current);
    },
    []
  );
  const handleVote = (optionKey: string) => {
    if (item.selectedOptionKey !== optionKey) {
      primeSuccessPulse('vote');
      if (pulseTimerRef.current !== null) window.clearTimeout(pulseTimerRef.current);
      setPulsingKey(optionKey);
      pulseTimerRef.current = window.setTimeout(() => {
        setPulsingKey(null);
        pulseTimerRef.current = null;
      }, 340);
    }
    onSelectOption(optionKey);
  };
  const typeSelectId = `${idBase}-type`;

  const template =
    QUINIELA_TEMPLATES.find((t) => t.type === item.questionType) ?? QUINIELA_TEMPLATES[0];
  const options = useMemo(
    () => solveQuinielaQuestion(game, item.questionType, item.cutoffs),
    [game, item.questionType, item.cutoffs]
  );
  const bestOption = options.find((o) => o.isBest) ?? options[0] ?? null;
  const selectedOption = options.find((o) => o.key === item.selectedOptionKey) ?? null;
  const lineMoveNotice = getQuinielaLineMoveNotice(game.params);
  const sched = formatGameSchedule(game.commence_time, nowMs);

  const awayShort = game.away_team.split(' ').slice(-1)[0];
  const homeShort = game.home_team.split(' ').slice(-1)[0];

  const marginCuts = item.cutoffs?.marginCuts ?? DEFAULT_MARGIN_CUTS;
  const includeTie = Boolean(item.cutoffs?.includeTie);
  const totalPtsCuts = item.cutoffs?.totalPtsCuts ?? DEFAULT_TOTAL_PTS_CUTS;
  const totalPts1hCuts = item.cutoffs?.totalPts1hCuts ?? DEFAULT_TOTAL_PTS_1H_CUTS;
  const tdBounds = item.cutoffs?.tdBounds ?? DEFAULT_TD_BOUNDS;
  const fgBounds = item.cutoffs?.fgBounds ?? DEFAULT_FG_BOUNDS;

  const gridColsClass =
    options.length === 2
      ? 'grid-cols-2'
      : options.length === 6 || options.length === 7
        ? 'grid-cols-2 sm:grid-cols-3'
        : 'grid-cols-2 sm:grid-cols-5 xl:grid-cols-3 min-[90rem]:grid-cols-5';

  return (
    <motion.article
      initial={prefersReducedMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={
        prefersReducedMotion
          ? { duration: 0 }
          : { duration: 0.2, delay: rowStaggerDelay(index), ease: EASE_STANDARD }
      }
      className="mi-reveal elevated-card flex flex-col justify-between rounded-2xl p-4 sm:p-5"
    >
      <div>
        {/* Card top bar: slot number + logos + matchup + kickoff + remove */}
        <div className="flex items-start justify-between gap-2">
          <div className="flex min-w-0 items-center gap-2.5">
            <span className="mono-nums inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-[#C8F135]/40 bg-[#C8F135]/12 text-small font-bold text-[#C8F135]">
              #{index + 1}
            </span>
            <MatchupLogos
              sport="NFL"
              awayTeam={game.away_team}
              homeTeam={game.home_team}
              size={28}
            />
            <div className="min-w-0">
              <p className="truncate text-body font-bold text-[#F3F4F6]">
                {game.away_team} @ {game.home_team}
              </p>
              <time
                dateTime={game.commence_time}
                className="mono-nums block text-small text-[#9CA3AF]"
              >
                {sched.fullLabel}
              </time>
            </div>
          </div>

          {canDelete && (
            <button
              type="button"
              onClick={onRemove}
              aria-label={`Quitar pregunta #${index + 1}`}
              className="inline-flex min-h-[44px] min-w-[44px] shrink-0 items-center justify-center rounded-full border border-white/[0.10] bg-white/[0.03] text-[#9CA3AF] transition-colors hover:border-rose-400/45 hover:text-rose-300"
            >
              <Trash2 className="h-4 w-4" aria-hidden="true" />
            </button>
          )}
        </div>

        {/* Selectors: Matchup + Question Type (visible stacked labels per forms guide) */}
        <div className="mt-3 grid grid-cols-1 gap-2.5 sm:grid-cols-2">
          <div>
            <label htmlFor={gameSelectId} className="block text-small font-medium text-[#9CA3AF]">
              Partido NFL
            </label>
            <select
              id={gameSelectId}
              name={`game-${index}`}
              value={game.game_id}
              onChange={(e) => onChangeGame(e.target.value)}
              className="mt-1 min-h-[44px] w-full rounded-xl border border-white/[0.14] bg-[#090A0D]/85 px-3 py-2 text-body text-[#F3F4F6] sm:text-small"
            >
              {games.map((g) => (
                <option key={g.game_id} value={g.game_id}>
                  {g.away_team.split(' ').slice(-1)[0]} @ {g.home_team.split(' ').slice(-1)[0]} (
                  {formatSpreadSigned(g.params.eff_home_spread)} · O/U {g.params.eff_total.toFixed(1)})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor={typeSelectId} className="block text-small font-medium text-[#9CA3AF]">
              Pregunta de la semana
            </label>
            <select
              id={typeSelectId}
              name={`type-${index}`}
              value={item.questionType}
              onChange={(e) => onChangeType(e.target.value as QuinielaQuestionType)}
              className="mt-1 min-h-[44px] w-full rounded-xl border border-white/[0.14] bg-[#090A0D]/85 px-3 py-2 text-body text-[#F3F4F6] sm:text-small"
            >
              {QUINIELA_TEMPLATES.map((tpl) => (
                <option key={tpl.type} value={tpl.type}>
                  {tpl.shortTitle}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Question title + model anchor metrics */}
        <div className="mt-3.5 border-t border-white/[0.08] pt-3">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <h3 className="text-body leading-snug font-bold text-[#F3F4F6]">
              {template.questionEs}
            </h3>
            <div className="flex flex-wrap items-center gap-1.5">
              {selectedOption && (
                <span className="mono-nums inline-flex shrink-0 items-center gap-1 rounded-full border border-[#C8F135]/55 bg-[#C8F135]/15 px-2.5 py-0.5 text-small font-bold text-[#C8F135]">
                  <Check className="h-3 w-3" aria-hidden="true" />
                  <span>Tu respuesta: {selectedOption.label}</span>
                </span>
              )}
              {bestOption && (
                <span className="mono-nums inline-flex shrink-0 items-center gap-1 rounded-full bg-teal-500/18 px-2.5 py-0.5 text-small font-bold text-teal-300 ring-1 ring-teal-400/45">
                  <Sparkles className="h-3 w-3" aria-hidden="true" />
                  {bestOption.label} ({bestOption.prob.toFixed(1)}%)
                </span>
              )}
            </div>
          </div>

          <p className="mono-nums mt-1 text-small text-[#9CA3AF]">
            {game.params.market_home_spread !== undefined
              ? `Mkt ${formatSpreadSigned(game.params.market_home_spread)} · `
              : ''}
            Proy. {awayShort} {game.params.projected_away_pts.toFixed(0)}–
            {game.params.projected_home_pts.toFixed(0)} {homeShort} · Total{' '}
            {game.params.eff_total.toFixed(1)} · 1H {game.params.eff_total_1h.toFixed(1)} ·{' '}
            {item.questionType === 'total_fgs' && game.params.expected_total_fgs !== undefined
              ? `${game.params.expected_total_fgs.toFixed(1)} FGs est.`
              : `${game.params.expected_total_tds.toFixed(1)} TDs est.`}
          </p>
          {lineMoveNotice && (
            <p className="mono-nums mt-1.5 inline-flex max-w-full items-start gap-1.5 rounded-lg border border-amber-300/40 bg-amber-400/12 px-2.5 py-1 text-caption font-semibold text-amber-200">
              <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-300" aria-hidden="true" />
              <span>{lineMoveNotice}</span>
            </p>
          )}
        </div>

        {/* Interactive Noviquiniela answer buttons with probability bars */}
        <div
          role="group"
          aria-label={`Opciones para ${template.questionEs}`}
          className={`mt-3 grid gap-2 ${gridColsClass}`}
        >
          {options.map((opt) => {
            const barWidth = Math.max(4, Math.min(100, opt.prob));
            const isFullWidthTie = options.length === 7 && opt.key === 'tie';
            const isSelected = item.selectedOptionKey === opt.key;
            return (
              <button
                key={opt.key}
                type="button"
                aria-pressed={isSelected}
                onClick={() => handleVote(opt.key)}
                className={`relative flex min-h-[44px] cursor-pointer ${pulsingKey === opt.key ? 'mi-pulse' : ''} flex-col items-center justify-between overflow-hidden rounded-xl border px-2.5 py-2.5 text-center transition-colors ${
                  isFullWidthTie ? 'col-span-2 sm:col-span-3' : ''
                } ${
                  isSelected
                    ? 'quiniela-option-selected border-[#C8F135] bg-[#C8F135]/15 text-[#F3F4F6] ring-1 ring-[#C8F135]/40'
                    : opt.isBest
                      ? 'border-teal-400/75 bg-teal-500/16 text-[#F3F4F6] ring-1 ring-teal-400/35 hover:border-[#C8F135]/50'
                      : opt.isRunnerUp
                        ? 'border-white/[0.18] bg-white/[0.05] text-[#E5E7EB] hover:border-white/30'
                        : 'border-white/[0.08] bg-[#090A0D]/55 text-[#D1D5DB] hover:border-white/25'
                }`}
              >
                <span className="text-small leading-tight font-bold tracking-tight">
                  {opt.label}
                </span>
                <span
                  className={`num mt-1.5 text-body font-bold ${
                    isSelected
                      ? 'text-[#C8F135]'
                      : opt.isBest
                        ? 'text-teal-300'
                        : opt.isRunnerUp
                          ? 'text-[#F3F4F6]'
                          : 'text-[#9CA3AF]'
                  }`}
                >
                  {opt.prob.toFixed(1)}%
                </span>
                {isSelected ? (
                  <span className="mono-nums mt-0.5 inline-flex items-center justify-center gap-0.5 text-caption font-bold text-[#C8F135] uppercase">
                    <MorphIcon stateKey="sel" intensity={peekMotionIntensity('vote')}>
                      <Check className="h-3 w-3 shrink-0" aria-hidden="true" />
                    </MorphIcon>
                    <span>{opt.isBest ? 'Elegida · ★' : 'Elegida'}</span>
                  </span>
                ) : opt.isBest ? (
                  <span className="mono-nums mt-0.5 text-caption font-semibold text-teal-300 uppercase">
                    ★ Mejor
                  </span>
                ) : null}
                {/* Visual probability bar at bottom */}
                <span
                  aria-hidden="true"
                  className="pointer-events-none absolute inset-x-0 bottom-0 h-1 bg-white/[0.06]"
                >
                  <span
                    className={`block h-full ${
                      isSelected
                        ? 'bg-[#C8F135]'
                        : opt.isBest
                          ? 'bg-teal-400'
                          : opt.isRunnerUp
                            ? 'bg-[#C8F135]/65'
                            : 'bg-white/25'
                    }`}
                    style={{ width: `${barWidth}%` }}
                  />
                </span>
              </button>
            );
          })}
        </div>
        <p className="mt-2 text-caption text-[#9CA3AF]">
          {selectedOption
            ? 'Toca otra opción para cambiar tu respuesta o vuelve a tocarla para desmarcar.'
            : 'Toca una opción para marcar y sincronizar tu respuesta en esta pregunta.'}
        </p>
      </div>

      {/* Footer note + optional native <details> range editor */}
      <div className="mt-3 space-y-2">
        <p className="text-small leading-snug text-[#9CA3AF]">{template.helperEs}</p>

        {template.supportsCustomRanges && (
          <details className="clv-guide-details rounded-xl border border-white/[0.09] bg-[#090A0D]/55 px-3 py-1">
            <summary className="min-h-[44px] text-small font-semibold text-[#D1D5DB] select-none hover:text-[#C8F135]">
              <SlidersHorizontal className="h-3.5 w-3.5 text-[#9CA3AF]" aria-hidden="true" />
              <span>Editar rangos de esta semana</span>
            </summary>

            <div className="space-y-3 border-t border-white/[0.08] pt-3 pb-2.5 text-small">
              {item.questionType === 'winning_margin' && (
                <>
                  <div className="flex flex-wrap gap-1.5">
                    {MARGIN_PRESETS.map((preset) => (
                      <button
                        key={preset.label}
                        type="button"
                        onClick={() =>
                          onChangeCutoffs({ ...item.cutoffs, marginCuts: preset.cuts })
                        }
                        className={`mono-nums min-h-[44px] rounded-lg border px-2.5 text-small font-semibold transition-colors ${
                          marginCuts[0] === preset.cuts[0] && marginCuts[1] === preset.cuts[1]
                            ? 'border-[#C8F135] bg-[#C8F135]/15 text-[#C8F135]'
                            : 'border-white/[0.12] bg-white/[0.03] text-[#D1D5DB] hover:border-white/25'
                        }`}
                      >
                        {preset.label}
                      </button>
                    ))}
                    <button
                      type="button"
                      aria-pressed={includeTie}
                      onClick={() =>
                        onChangeCutoffs({ ...item.cutoffs, includeTie: !includeTie })
                      }
                      className={`mono-nums min-h-[44px] rounded-lg border px-2.5 text-small font-semibold transition-colors ${
                        includeTie
                          ? 'border-teal-400/75 bg-teal-500/16 text-teal-300'
                          : 'border-white/[0.12] bg-white/[0.03] text-[#D1D5DB] hover:border-white/25'
                      }`}
                    >
                      {includeTie ? '✓ Con Empate' : '+ Empate'}
                    </button>
                  </div>
                  <div className="grid grid-cols-2 gap-2.5">
                    <div>
                      <label htmlFor={`${idBase}-m1`} className="block text-small text-[#9CA3AF]">
                        Corte banda 1 (1–X)
                      </label>
                      <input
                        id={`${idBase}-m1`}
                        name={`m1-${index}`}
                        type="text"
                        inputMode="numeric"
                        value={marginCuts[0]}
                        onChange={(e) => {
                          const v = Math.max(1, Math.min(20, parseIntSafe(e.target.value, marginCuts[0])));
                          const c2 = Math.max(v + 1, marginCuts[1]);
                          onChangeCutoffs({ ...item.cutoffs, marginCuts: [v, c2] });
                        }}
                        className="mono-nums mt-1 min-h-[44px] w-full rounded-lg border border-white/[0.14] bg-[#12141A] px-2.5 text-body text-[#F3F4F6] sm:text-small"
                      />
                    </div>
                    <div>
                      <label htmlFor={`${idBase}-m2`} className="block text-small text-[#9CA3AF]">
                        Corte banda 2 (hasta X)
                      </label>
                      <input
                        id={`${idBase}-m2`}
                        name={`m2-${index}`}
                        type="text"
                        inputMode="numeric"
                        value={marginCuts[1]}
                        onChange={(e) => {
                          const v = Math.max(
                            marginCuts[0] + 1,
                            Math.min(35, parseIntSafe(e.target.value, marginCuts[1]))
                          );
                          onChangeCutoffs({ ...item.cutoffs, marginCuts: [marginCuts[0], v] });
                        }}
                        className="mono-nums mt-1 min-h-[44px] w-full rounded-lg border border-white/[0.14] bg-[#12141A] px-2.5 text-body text-[#F3F4F6] sm:text-small"
                      />
                    </div>
                  </div>
                </>
              )}

              {item.questionType === 'total_fgs' && (
                <>
                  <div className="flex flex-wrap gap-1.5">
                    {FG_PRESETS.map((preset) => (
                      <button
                        key={preset.label}
                        type="button"
                        onClick={() =>
                          onChangeCutoffs({ ...item.cutoffs, fgBounds: preset.bounds })
                        }
                        className={`mono-nums min-h-[44px] rounded-lg border px-2.5 text-small font-semibold transition-colors ${
                          fgBounds[0] === preset.bounds[0] && fgBounds[1] === preset.bounds[1]
                            ? 'border-[#C8F135] bg-[#C8F135]/15 text-[#C8F135]'
                            : 'border-white/[0.12] bg-white/[0.03] text-[#D1D5DB] hover:border-white/25'
                        }`}
                      >
                        {preset.label}
                      </button>
                    ))}
                  </div>
                  <div className="grid grid-cols-2 gap-2.5">
                    <div>
                      <label htmlFor={`${idBase}-fg1`} className="block text-small text-[#9CA3AF]">
                        Banda baja (0–X)
                      </label>
                      <input
                        id={`${idBase}-fg1`}
                        name={`fg1-${index}`}
                        type="text"
                        inputMode="numeric"
                        value={fgBounds[0]}
                        onChange={(e) => {
                          const lo = Math.max(0, Math.min(3, parseIntSafe(e.target.value, fgBounds[0])));
                          const hi = Math.max(lo + 2, fgBounds[1]);
                          onChangeCutoffs({ ...item.cutoffs, fgBounds: [lo, hi] });
                        }}
                        className="mono-nums mt-1 min-h-[44px] w-full rounded-lg border border-white/[0.14] bg-[#12141A] px-2.5 text-body text-[#F3F4F6] sm:text-small"
                      />
                    </div>
                    <div>
                      <label htmlFor={`${idBase}-fg2`} className="block text-small text-[#9CA3AF]">
                        Banda alta (X+)
                      </label>
                      <input
                        id={`${idBase}-fg2`}
                        name={`fg2-${index}`}
                        type="text"
                        inputMode="numeric"
                        value={fgBounds[1]}
                        onChange={(e) => {
                          const hi = Math.max(
                            fgBounds[0] + 2,
                            Math.min(9, parseIntSafe(e.target.value, fgBounds[1]))
                          );
                          onChangeCutoffs({ ...item.cutoffs, fgBounds: [fgBounds[0], hi] });
                        }}
                        className="mono-nums mt-1 min-h-[44px] w-full rounded-lg border border-white/[0.14] bg-[#12141A] px-2.5 text-body text-[#F3F4F6] sm:text-small"
                      />
                    </div>
                  </div>
                </>
              )}

              {item.questionType === 'total_tds' && (
                <>
                  <div className="flex flex-wrap gap-1.5">
                    {TD_PRESETS.map((preset) => (
                      <button
                        key={preset.label}
                        type="button"
                        onClick={() =>
                          onChangeCutoffs({ ...item.cutoffs, tdBounds: preset.bounds })
                        }
                        className={`mono-nums min-h-[44px] rounded-lg border px-2.5 text-small font-semibold transition-colors ${
                          tdBounds[0] === preset.bounds[0] && tdBounds[1] === preset.bounds[1]
                            ? 'border-[#C8F135] bg-[#C8F135]/15 text-[#C8F135]'
                            : 'border-white/[0.12] bg-white/[0.03] text-[#D1D5DB] hover:border-white/25'
                        }`}
                      >
                        {preset.label}
                      </button>
                    ))}
                  </div>
                  <div className="grid grid-cols-2 gap-2.5">
                    <div>
                      <label htmlFor={`${idBase}-td1`} className="block text-small text-[#9CA3AF]">
                        Banda baja (0–X)
                      </label>
                      <input
                        id={`${idBase}-td1`}
                        name={`td1-${index}`}
                        type="text"
                        inputMode="numeric"
                        value={tdBounds[0]}
                        onChange={(e) => {
                          const lo = Math.max(0, Math.min(5, parseIntSafe(e.target.value, tdBounds[0])));
                          const hi = Math.max(lo + 2, tdBounds[1]);
                          onChangeCutoffs({ ...item.cutoffs, tdBounds: [lo, hi] });
                        }}
                        className="mono-nums mt-1 min-h-[44px] w-full rounded-lg border border-white/[0.14] bg-[#12141A] px-2.5 text-body text-[#F3F4F6] sm:text-small"
                      />
                    </div>
                    <div>
                      <label htmlFor={`${idBase}-td2`} className="block text-small text-[#9CA3AF]">
                        Banda alta (X+)
                      </label>
                      <input
                        id={`${idBase}-td2`}
                        name={`td2-${index}`}
                        type="text"
                        inputMode="numeric"
                        value={tdBounds[1]}
                        onChange={(e) => {
                          const hi = Math.max(
                            tdBounds[0] + 2,
                            Math.min(12, parseIntSafe(e.target.value, tdBounds[1]))
                          );
                          onChangeCutoffs({ ...item.cutoffs, tdBounds: [tdBounds[0], hi] });
                        }}
                        className="mono-nums mt-1 min-h-[44px] w-full rounded-lg border border-white/[0.14] bg-[#12141A] px-2.5 text-body text-[#F3F4F6] sm:text-small"
                      />
                    </div>
                  </div>
                </>
              )}

              {(item.questionType === 'total_points' || item.questionType === 'total_points_1h') && (() => {
                const is1h = item.questionType === 'total_points_1h';
                const current = is1h ? totalPts1hCuts : totalPtsCuts;
                const presets = is1h ? TOTAL_1H_PRESETS : TOTAL_PTS_PRESETS;
                const applyCuts = (next: [number, number, number, number]) => {
                  onChangeCutoffs(
                    is1h
                      ? { ...item.cutoffs, totalPts1hCuts: next }
                      : { ...item.cutoffs, totalPtsCuts: next }
                  );
                };

                return (
                  <>
                    <div className="flex flex-wrap gap-1.5">
                      {presets.map((preset) => (
                        <button
                          key={preset.label}
                          type="button"
                          onClick={() => applyCuts(preset.cuts)}
                          className={`mono-nums min-h-[44px] rounded-lg border px-2.5 text-small font-semibold transition-colors ${
                            current.every((v, i) => v === preset.cuts[i])
                              ? 'border-[#C8F135] bg-[#C8F135]/15 text-[#C8F135]'
                              : 'border-white/[0.12] bg-white/[0.03] text-[#D1D5DB] hover:border-white/25'
                          }`}
                        >
                          {preset.label}
                        </button>
                      ))}
                    </div>
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                      {current.map((val, ci) => (
                        <div key={ci}>
                          <label
                            htmlFor={`${idBase}-tp-${ci}`}
                            className="block text-small text-[#9CA3AF]"
                          >
                            Tope #{ci + 1}
                          </label>
                          <input
                            id={`${idBase}-tp-${ci}`}
                            name={`tp-${index}-${ci}`}
                            type="text"
                            inputMode="numeric"
                            value={val}
                            onChange={(e) => {
                              const parsed = parseIntSafe(e.target.value, val);
                              const next: [number, number, number, number] = [...current];
                              next[ci] = parsed;
                              // Enforce strictly ascending order
                              for (let j = 1; j < 4; j += 1) {
                                if (next[j] <= next[j - 1]) next[j] = next[j - 1] + 1;
                              }
                              applyCuts(next);
                            }}
                            className="mono-nums mt-1 min-h-[44px] w-full rounded-lg border border-white/[0.14] bg-[#12141A] px-2.5 text-body text-[#F3F4F6] sm:text-small"
                          />
                        </div>
                      ))}
                    </div>
                  </>
                );
              })()}
            </div>
          </details>
        )}
      </div>
    </motion.article>
  );
}

/** Honest comparison vs. using only market odds (paired bootstrap 95% CI from the nested walk-forward). */
function marketVerdict(row: QuinielaQuestionValidation): { label: string; className: string } | null {
  const ci = row.production_ci95_vs_market ?? row.logloss_ci95_vs_market;
  if (!ci || ci.length !== 2) return null;
  if (ci[1] < 0) return { label: 'Mejor', className: 'text-teal-300' };
  if (ci[0] > 0) return { label: 'Peor', className: 'text-rose-300' };
  return { label: 'Igual', className: 'text-[#9CA3AF]' };
}

const FEATURE_SET_LABELS: Record<string, string> = {
  market_full_dvoa_proxy: 'Momios + eficiencia ofensiva + jugadas explosivas + márgenes comunes',
  market_epa_sr: 'Momios + eficiencia ofensiva + márgenes comunes',
  market_novig: 'Momios del mercado (ganador, spread y total)',
  market_only: 'Momios del mercado (ganador, spread y total)',
  market_td_pg: 'Momios + touchdowns por partido',
  market_rz_td: 'Momios + anotación cerca de la zona + touchdowns por partido',
  market_novig_key_totals: 'Momios + totales más comunes en la NFL',
  market_novig_key_nums: 'Momios + márgenes más comunes en la NFL',
  market_gaussian: 'Momios del mercado (total)',
  market_key_totals_zero_bias: 'Momios + totales más comunes en la NFL',
  market_bias_only: 'Momios del mercado (total ajustado)',
  market_epa_pace: 'Momios + eficiencia ofensiva + ritmo + techo/viento',
  market_dome_wind: 'Momios + margen + techo/viento',
  market_td_dome_wind: 'Momios + % de touchdowns + techo/viento',
  market_rz_dome_wind: 'Momios + anotación cerca de la zona + techo/viento',
  empirical_prior_only: 'Momios del mercado (total y spread)',
};

const MARKET_NOVIG_BY_Q: Record<string, string> = {
  total_tds: 'Total del mercado (CMP)',
  total_fgs: 'Total y margen del mercado (CMP)',
};

export function QuinielaSection({
  data,
  nowMs,
  loading = false,
  savedBallot,
  onChangeBallot,
  onOpenHowItWorks,
  onNotify,
}: QuinielaSectionProps) {
  const prefersReducedMotion = useReducedMotion();
  const games = useMemo(
    () => filterUpcomingQuinielaGames(data?.games ?? [], nowMs),
    [data, nowMs]
  );
  const modelMeta = data?.model_meta;
  const validationRows = useMemo(
    () => Object.values(modelMeta?.validation_report ?? {}),
    [modelMeta]
  );
  const [copied, setCopied] = useState(false);

  // Derive active ballot cleanly without setState-in-effect:
  // keeps user edits while games are valid, or auto-seeds when a new NFL week arrives.
  const ballot = useMemo(() => {
    if (games.length === 0) return [];
    const validIds = new Set(games.map((g) => g.game_id));
    const stillValid = savedBallot.filter((item) => validIds.has(item.gameId));
    return stillValid.length > 0 ? stillValid : buildDefaultBallot(games);
  }, [games, savedBallot]);

  const updateBallot = (updater: (prev: QuinielaBallotItem[]) => QuinielaBallotItem[]) => {
    onChangeBallot((prevSaved) => {
      const validIds = new Set(games.map((g) => g.game_id));
      const stillValid = prevSaved.filter((item) => validIds.has(item.gameId));
      const base = stillValid.length > 0 ? stillValid : buildDefaultBallot(games);
      return updater(base);
    });
  };

  const handleAddQuestion = () => {
    if (games.length === 0) return;
    const usedIds = new Set(ballot.map((b) => b.gameId));
    const nextGame = games.find((g) => !usedIds.has(g.game_id)) ?? games[0];
    const nextType = QUINIELA_TEMPLATES[ballot.length % QUINIELA_TEMPLATES.length].type;
    updateBallot((prev) => [
      ...prev,
      {
        id: `q-${Date.now()}-${prev.length + 1}`,
        gameId: nextGame.game_id,
        questionType: nextType,
      },
    ]);
  };

  /** Undo, no confirm: el cambio se aplica ya y el toast ofrece volver al estado previo. */
  const offerUndo = (message: string, snapshot: QuinielaBallotItem[]) => {
    onNotify?.({
      message,
      actionLabel: UNDO_LABEL,
      durationMs: UNDO_DURATION_MS,
      onAction: () => onChangeBallot(snapshot),
    });
  };

  const handleResetWeek = () => {
    offerUndo('Semana restaurada', ballot);
    onChangeBallot(buildDefaultBallot(games));
  };

  const resolvedRows = useMemo(() => {
    const byId = new Map(games.map((g) => [g.game_id, g]));
    return ballot
      .map((item) => {
        const game = byId.get(item.gameId);
        if (!game) return null;
        const options = solveQuinielaQuestion(game, item.questionType, item.cutoffs);
        const best = options.find((o) => o.isBest) ?? options[0] ?? null;
        const selectedOption = options.find((o) => o.key === item.selectedOptionKey) ?? null;
        const template =
          QUINIELA_TEMPLATES.find((t) => t.type === item.questionType) ?? QUINIELA_TEMPLATES[0];
        return { item, game, options, best, selectedOption, template };
      })
      .filter((r): r is NonNullable<typeof r> => r !== null);
  }, [ballot, games]);

  const answeredCount = useMemo(
    () => resolvedRows.filter((row) => row.selectedOption !== null).length,
    [resolvedRows]
  );

  const handleCopySummary = async () => {
    if (resolvedRows.length === 0) return;
    const lines = [
      'ODDSLOCK 利確 · Noviquiniela NFL',
      ...resolvedRows.map((row, idx) => {
        const away = row.game.away_team.split(' ').slice(-1)[0];
        const home = row.game.home_team.split(' ').slice(-1)[0];
        const chosen = row.selectedOption ?? row.best;
        const tag = row.selectedOption ? ' ✓' : '';
        return `${idx + 1}. ${away} @ ${home} (${row.template.shortTitle}): ${chosen?.label ?? '—'} (${chosen?.prob.toFixed(1) ?? '0'}%)${tag}`;
      }),
    ];
    try {
      await navigator.clipboard.writeText(lines.join('\n'));
      primeSuccessPulse('share');
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2200);
    } catch {
      // Clipboard blocked
    }
  };

  return (
    <section aria-labelledby="quiniela-heading" className="mt-4 space-y-4 sm:mt-6">
      {/* Header + Toolbar */}
      <div className="elevated-card rounded-2xl p-4 sm:rounded-3xl sm:p-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="max-w-2xl">
            <p className="mono-nums text-small font-semibold tracking-[0.14em] text-[#9CA3AF] uppercase">
              Noviquiniela · Modelo NFL
            </p>
            <h2
              id="quiniela-heading"
              className="font-display-condensed mt-1 flex items-center gap-2 text-display font-extrabold text-[#F8FAFC]"
            >
              <Trophy className="h-6 w-6 shrink-0 text-[#C8F135]" aria-hidden="true" />
              <span>Quiniela NFL · Boleta semanal</span>
            </h2>
            <p className="mt-1.5 text-small leading-relaxed text-[#D1D5DB] sm:text-body">
              Probabilidades ancladas a los momios actuales del mercado y ajustadas con frecuencias reales de la NFL
              (márgenes clave, totales de 1ª mitad y ritmo de anotación). Puedes cambiar partidos, preguntas o rangos en segundos.
            </p>
            {modelMeta && modelMeta.trained_games > 0 && (
              <div className="mono-nums mt-2.5 flex flex-wrap items-center gap-1.5 text-caption">
                <span className="rounded-full border border-white/[0.12] bg-white/[0.04] px-2.5 py-0.5 text-[#D1D5DB]">
                  Base histórica: {modelMeta.trained_games.toLocaleString('es-MX')} juegos NFL ({modelMeta.seasons})
                </span>
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleAddQuestion}
              disabled={games.length === 0}
              className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full bg-[#C8F135] px-4 py-2 text-small font-bold text-[#090A0D] transition-opacity hover:opacity-90 disabled:opacity-50"
            >
              <Plus className="h-4 w-4" aria-hidden="true" />
              <span>Agregar pregunta</span>
            </button>

            <button
              type="button"
              onClick={handleCopySummary}
              disabled={resolvedRows.length === 0}
              className={`${copied ? 'mi-pulse-rare' : ''} inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-teal-400/45 bg-teal-500/14 px-3.5 py-2 text-small font-semibold text-teal-200 transition-colors hover:border-teal-400/75 disabled:opacity-50`}
            >
              <MorphIcon stateKey={copied ? 'copied' : 'idle'}>
                {copied ? (
                  <Check className="h-3.5 w-3.5 text-teal-300" aria-hidden="true" />
                ) : (
                  <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                )}
              </MorphIcon>
              <span>Copiar resumen</span>
              <span role="status" className="visually-hidden">
                {copied ? 'Resumen copiado' : ''}
              </span>
            </button>

            <button
              type="button"
              onClick={handleResetWeek}
              disabled={games.length === 0}
              className="inline-flex min-h-[44px] items-center gap-1.5 rounded-full border border-white/[0.14] bg-white/[0.04] px-3.5 py-2 text-small font-medium text-[#D1D5DB] transition-colors hover:border-white/30 hover:text-[#F3F4F6] disabled:opacity-50"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Restaurar semana</span>
            </button>
          </div>
        </div>

        {/* Compact Quick-Entry Summary Strip */}
        {resolvedRows.length > 0 && (
          <div className="mt-4 border-t border-white/[0.08] pt-3.5">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <p className="text-small font-semibold text-[#D1D5DB]">
                {answeredCount > 0
                  ? `Resumen de tu boleta (${answeredCount}/${resolvedRows.length} respondidas)`
                  : `Resumen rápido de mejores opciones (${resolvedRows.length})`}
              </p>
              {answeredCount > 0 && (
                <span className="mono-nums inline-flex items-center gap-1 rounded-full border border-[#C8F135]/45 bg-[#C8F135]/12 px-2.5 py-0.5 text-caption font-semibold text-[#C8F135]">
                  <Check className="h-3 w-3" aria-hidden="true" />
                  <span>{answeredCount} {answeredCount === 1 ? 'respuesta guardada' : 'respuestas guardadas'}</span>
                </span>
              )}
            </div>
            <ol className="grid grid-cols-1 gap-2 sm:grid-cols-2 min-[90rem]:grid-cols-3">
              {resolvedRows.map((row, idx) => {
                const away = row.game.away_team.split(' ').slice(-1)[0];
                const home = row.game.home_team.split(' ').slice(-1)[0];
                const chosen = row.selectedOption;
                return (
                  <motion.li
                    key={`sum-${row.item.id}`}
                    initial={prefersReducedMotion ? false : { opacity: 0, y: 6 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={
                      prefersReducedMotion
                        ? { duration: 0 }
                        : { duration: 0.18, delay: rowStaggerDelay(idx), ease: EASE_STANDARD }
                    }
                    className={`flex items-center justify-between gap-2 rounded-xl border px-3 py-2 text-small lg:max-xl:flex-wrap ${
                      chosen
                        ? 'border-[#C8F135]/40 bg-[#C8F135]/10'
                        : 'border-white/[0.08] bg-[#090A0D]/60'
                    }`}
                  >
                    <div className="min-w-0 lg:max-xl:flex-[1_0_9.5rem]">
                      <span className="mono-nums font-bold text-[#C8F135]">#{idx + 1}</span>{' '}
                      <span className="font-medium text-[#D1D5DB]">
                        {away} @ {home}
                      </span>
                      <span className="block truncate text-caption text-[#9CA3AF]">
                        {row.template.shortTitle}
                      </span>
                    </div>
                    {chosen ? (
                      <span className="mono-nums inline-flex shrink-0 items-center gap-1 rounded-lg border border-[#C8F135]/55 bg-[#C8F135]/15 px-2 py-1 font-bold text-[#C8F135]">
                        <Check className="h-3 w-3 shrink-0" aria-hidden="true" />
                        <span>
                          {chosen.label} · {chosen.prob.toFixed(0)}%
                        </span>
                      </span>
                    ) : (
                      <span className="mono-nums shrink-0 rounded-lg border border-teal-400/40 bg-teal-500/14 px-2 py-1 font-bold text-teal-300">
                        {row.best?.label ?? '—'} · {row.best?.prob.toFixed(0) ?? '0'}%
                      </span>
                    )}
                  </motion.li>
                );
              })}
            </ol>
          </div>
        )}

        {/* Collapsible Out-of-Sample Walk-Forward Calibration Audit */}
        {validationRows.length > 0 && (
          <details className="clv-guide-details mt-4 rounded-xl border border-white/[0.08] bg-[#090A0D]/55 px-3.5 py-1">
            <summary className="min-h-[44px] text-small font-semibold text-[#D1D5DB] select-none hover:text-[#C8F135]">
              Qué tan bien acierta cada pregunta en temporadas que el modelo no había visto ({modelMeta?.oos_seasons ?? '2021–2025'} ·{' '}
              {modelMeta?.oos_games?.toLocaleString('es-MX') ?? '1,424'} partidos NFL)
            </summary>
            <div className="mt-2 overflow-x-auto border-t border-white/[0.08] pt-3 pb-2.5">
              <table className="w-full min-w-[540px] border-collapse text-left text-small">
                <thead>
                  <tr className="border-b border-white/[0.08] text-[#9CA3AF]">
                    <th scope="col" className="py-1.5 pr-3 font-semibold">Pregunta</th>
                    <th scope="col" className="px-2 py-1.5 font-semibold">Qué usa el modelo</th>
                    <th scope="col" className="px-2 py-1.5 text-right font-semibold">Error (menor es mejor)</th>
                    <th scope="col" className="px-2 py-1.5 text-right font-semibold">Error de probabilidad</th>
                    <th scope="col" className="px-2 py-1.5 text-right font-semibold">Acierto</th>
                    <th scope="col" className="py-1.5 pl-2 text-right font-semibold">Frente a solo momios</th>
                  </tr>
                </thead>
                <tbody className="mono-nums divide-y divide-white/[0.06]">
                  {validationRows.map((row) => {
                    const verdict = marketVerdict(row);
                    return (
                    <tr key={row.question_key} className="text-[#D1D5DB]">
                      <td className="py-2 pr-3 font-semibold text-[#F3F4F6]">
                        {row.label_es}
                      </td>
                      <td className="px-2 py-2 text-[#9CA3AF]">
                        {(() => {
                          const fs = row.production_feature_set ?? row.winner_features;
                          return (fs === 'market_novig' && MARKET_NOVIG_BY_Q[row.question_key]) || FEATURE_SET_LABELS[fs] || fs;
                        })()}
                      </td>
                      <td className="px-2 py-2 text-right whitespace-nowrap">
                        <strong className="text-teal-300">{(row.logloss_production ?? row.logloss_v2).toFixed(3)}</strong>
                      </td>
                      <td className="px-2 py-2 text-right whitespace-nowrap">
                        <strong className="text-[#F3F4F6]">{(row.brier_production ?? row.brier_v2).toFixed(3)}</strong>
                      </td>
                      <td className="px-2 py-2 text-right whitespace-nowrap">
                        <strong className="text-teal-300">{(row.hit_rate_production_pct ?? row.hit_rate_v2_pct).toFixed(1)}%</strong>
                      </td>
                      <td className="py-2 pl-2 text-right whitespace-nowrap">
                        {verdict ? (
                          <strong className={verdict.className}>{verdict.label}</strong>
                        ) : (
                          <span className="text-[#9CA3AF]">—</span>
                        )}
                      </td>
                    </tr>
                    );
                  })}
                </tbody>
              </table>
              <p className="mt-2 text-caption leading-relaxed text-[#9CA3AF]">
                Métricas del modelo de producción evaluado fuera de muestra en cada temporada solo con temporadas anteriores. En las dos columnas de error, menos es mejor. «Frente a solo momios» compara contra usar únicamente momios del mercado: «Mejor» solo con 95 % de confianza; «Igual» significa que la diferencia podría ser azar. «Quién anota primero» excluye partidos cuya primera anotación fue safety.
              </p>
            </div>
          </details>
        )}
      </div>

      {/* Ballot Cards Grid */}
      {loading && games.length === 0 ? (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
          {[1, 2, 3, 4].map((n) => (
            <div key={n} className="elevated-card h-64 animate-pulse rounded-2xl p-5" />
          ))}
        </div>
      ) : games.length === 0 ? (
        <DashedTeaserCard
          previewVariant="quiniela"
          eyebrow="Noviquiniela NFL"
          title="Esperando próxima jornada NFL publicada."
          description="Aquí generamos las probabilidades exactas para ganador, margen, HT/FT, totales, touchdowns y goles de campo en cuanto abra la semana NFL. Puedes pulsar Actualizar datos en la barra superior."
          primaryAction={
            onOpenHowItWorks
              ? {
                  label: 'Ver cómo funciona el modelo',
                  onClick: onOpenHowItWorks,
                  variant: 'secondary',
                }
              : undefined
          }
        />
      ) : (
        <div className="mi-reveal-stagger grid grid-cols-1 gap-4 xl:grid-cols-2">
          {resolvedRows.map((row, idx) => (
            <QuinielaCard
              key={row.item.id}
              item={row.item}
              index={idx}
              game={row.game}
              games={games}
              nowMs={nowMs}
              canDelete={resolvedRows.length > 1}
              onChangeGame={(gameId) => {
                updateBallot((prev) =>
                  prev.map((it) =>
                    it.id === row.item.id
                      ? {
                          id: it.id,
                          gameId,
                          questionType: it.questionType,
                        }
                      : it
                  )
                );
              }}
              onChangeType={(questionType) => {
                updateBallot((prev) =>
                  prev.map((it) =>
                    it.id === row.item.id
                      ? {
                          id: it.id,
                          gameId: it.gameId,
                          questionType,
                        }
                      : it
                  )
                );
              }}
              onChangeCutoffs={(cutoffs) => {
                const nextOpts = solveQuinielaQuestion(row.game, row.item.questionType, cutoffs);
                updateBallot((prev) =>
                  prev.map((it) => {
                    if (it.id !== row.item.id) return it;
                    const keepSel =
                      it.selectedOptionKey &&
                      nextOpts.some((opt) => opt.key === it.selectedOptionKey)
                        ? it.selectedOptionKey
                        : undefined;
                    return {
                      id: it.id,
                      gameId: it.gameId,
                      questionType: it.questionType,
                      cutoffs,
                      ...(keepSel ? { selectedOptionKey: keepSel } : {}),
                    };
                  })
                );
              }}
              onSelectOption={(optionKey) => {
                const prevKey = row.item.selectedOptionKey;
                if (prevKey) {
                  const prevLabel = row.options.find((o) => o.key === prevKey)?.label ?? prevKey;
                  const nextLabel =
                    prevKey === optionKey
                      ? null
                      : (row.options.find((o) => o.key === optionKey)?.label ?? optionKey);
                  offerUndo(
                    nextLabel
                      ? `Respuesta cambiada: ${prevLabel} → ${nextLabel}`
                      : `Respuesta quitada: ${prevLabel}`,
                    ballot
                  );
                }
                updateBallot((prev) =>
                  prev.map((it) => {
                    if (it.id !== row.item.id) return it;
                    const nextSel = it.selectedOptionKey === optionKey ? undefined : optionKey;
                    return {
                      id: it.id,
                      gameId: it.gameId,
                      questionType: it.questionType,
                      ...(it.cutoffs ? { cutoffs: it.cutoffs } : {}),
                      ...(nextSel ? { selectedOptionKey: nextSel } : {}),
                    };
                  })
                );
              }}
              onRemove={() => {
                offerUndo(`Pregunta #${idx + 1} quitada`, ballot);
                updateBallot((prev) => prev.filter((it) => it.id !== row.item.id));
              }}
            />
          ))}
        </div>
      )}
    </section>
  );
}
