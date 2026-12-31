import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { Check, Copy } from 'lucide-react';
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
  type QuinielaOptionResult,
  type QuinielaQuestionType,
} from '../utils/quinielaSolver';
import { EASE_STANDARD, rowStaggerDelay } from '../utils/motion';
import { getTeamBranding } from '../utils/teamLogos';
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
  /** Sin sesión: ofrece guardar la boleta en la nube. */
  onSignup?: () => void;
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
  options: QuinielaOptionResult[];
  /** Probabilidad más alta de toda la boleta: así las barras se comparan entre preguntas. */
  maxProb: number;
  nowMs: number;
  canDelete: boolean;
  onChangeGame: (gameId: string) => void;
  onChangeType: (questionType: QuinielaQuestionType) => void;
  onChangeCutoffs: (cutoffs: QuinielaCutoffs) => void;
  onSelectOption: (optionKey: string) => void;
  onRemove: () => void;
}

const nickname = (team: string) => team.split(' ').slice(-1)[0];
const abbr = (team: string) => getTeamBranding('NFL', team)?.abbr ?? nickname(team);

/** «Chiefs POR 10+» → «Chiefs 10+». Las claves y las etiquetas del modelo no cambian. */
function readableLabel(raw: string, away: string, home: string): string {
  const label = raw.replaceAll(nickname(away).toUpperCase(), away).replaceAll(nickname(home).toUpperCase(), home);
  if (label === 'OTROS') return 'Otros';
  if (label === 'EMPATE') return 'Empate';
  return label
    .replace(' POR ', ' ')
    .replace(/([^\d\s])-([^\d\s])/, '$1 / $2')
    .replace(/(\d)-(\d)/, '$1–$2');
}

/** El margen se lee como distribución: visita por mucho … por poco | local por poco … por mucho. */
const MARGIN_ORDER = ['a3', 'a2', 'a1', 'tie', 'h1', 'h2', 'h3'];
const BAR_MAX_PX = 84;

function QuinielaCard({
  item,
  index,
  game,
  games,
  options,
  maxProb,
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
  const [editing, setEditing] = useState(false);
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

  const template =
    QUINIELA_TEMPLATES.find((t) => t.type === item.questionType) ?? QUINIELA_TEMPLATES[0];
  const ranked = [...options].sort((a, b) => b.prob - a.prob);
  const best = options.find((o) => o.isBest) ?? ranked[0] ?? null;
  const second = ranked.find((o) => o.key !== best?.key) ?? null;
  const selected = options.find((o) => o.key === item.selectedOptionKey) ?? null;
  const ordered =
    item.questionType === 'winning_margin'
      ? [...options].sort((a, b) => MARGIN_ORDER.indexOf(a.key) - MARGIN_ORDER.indexOf(b.key))
      : options;
  const lineMoveNotice = getQuinielaLineMoveNotice(game.params);
  const sched = formatGameSchedule(game.commence_time, nowMs);

  const awayShort = nickname(game.away_team);
  const homeShort = nickname(game.home_team);
  const fullLabel = (label: string) => readableLabel(label, game.away_team, game.home_team);
  const shortLabel = (label: string) =>
    fullLabel(label).replaceAll(game.away_team, abbr(game.away_team)).replaceAll(game.home_team, abbr(game.home_team));
  const nickLabel = (label: string) =>
    fullLabel(label).replaceAll(game.away_team, awayShort).replaceAll(game.home_team, homeShort);

  const note = !best
    ? ''
    : !selected
      ? `Sin responder. La más probable: ${nickLabel(best.label)}`
      : selected.key !== best.key
        ? `El modelo prefiere ${nickLabel(best.label)}`
        : second && best.prob - second.prob < 2
          ? `Casi empatada con ${nickLabel(second.label)}`
          : second
            ? `${nickLabel(second.label)} le sigue, con ${second.prob.toFixed(1)}%`
            : '';

  const marginCuts = item.cutoffs?.marginCuts ?? DEFAULT_MARGIN_CUTS;
  const includeTie = Boolean(item.cutoffs?.includeTie);
  const totalPtsCuts = item.cutoffs?.totalPtsCuts ?? DEFAULT_TOTAL_PTS_CUTS;
  const totalPts1hCuts = item.cutoffs?.totalPts1hCuts ?? DEFAULT_TOTAL_PTS_1H_CUTS;
  const tdBounds = item.cutoffs?.tdBounds ?? DEFAULT_TD_BOUNDS;
  const fgBounds = item.cutoffs?.fgBounds ?? DEFAULT_FG_BOUNDS;

  return (
    <motion.article
      aria-labelledby={`${idBase}-ask`}
      initial={prefersReducedMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={
        prefersReducedMotion
          ? { duration: 0 }
          : { duration: 0.2, delay: rowStaggerDelay(index), ease: EASE_STANDARD }
      }
      className="border-b border-[var(--line-1)] py-4"
    >
      <div className="grid gap-x-8 gap-y-3 lg:grid-cols-[minmax(0,340px)_minmax(0,1fr)] lg:items-end">
        <div className="flex min-w-0 flex-col gap-1.5 self-stretch">
          <h3 id={`${idBase}-ask`} className="text-body leading-snug font-bold text-balance text-[var(--text-primary)]">
            {template.questionEs}
          </h3>
          <div className="flex min-w-0 items-center gap-2.5">
            <MatchupLogos sport="NFL" awayTeam={game.away_team} homeTeam={game.home_team} size={28} />
            <div className="min-w-0">
              <p className="text-small text-[var(--text-secondary)]" title={`${game.away_team} @ ${game.home_team}`}>
                {awayShort} @ {homeShort}
              </p>
              <time dateTime={game.commence_time} className="block text-caption text-[var(--text-muted)]">
                {sched.dateLabel.replace(' · ', ', ')}
              </time>
            </div>
          </div>
          {lineMoveNotice && (
            <p className="text-small font-semibold text-amber-200">{lineMoveNotice}</p>
          )}
          <div className="mt-auto flex items-center justify-between gap-3">
            <p className="text-small text-[var(--text-secondary)]">{note}</p>
            <button
              type="button"
              aria-expanded={editing}
              aria-controls={`${idBase}-edit`}
              aria-label={`${editing ? 'Cerrar' : 'Cambiar'} la pregunta ${index + 1}: ${template.shortTitle}`}
              onClick={() => setEditing((prev) => !prev)}
              className="inline-flex min-h-[44px] shrink-0 items-center rounded-lg pl-2 text-small font-semibold text-[var(--accent-ink)] hover:underline"
            >
              {editing ? 'Cerrar' : 'Cambiar'}
            </button>
          </div>
        </div>

        <div
          role="group"
          aria-labelledby={`${idBase}-ask`}
          className="grid items-end gap-1"
          style={{ gridTemplateColumns: `repeat(${ordered.length}, minmax(0, 1fr))` }}
        >
          {ordered.map((opt) => {
            const isSelected = item.selectedOptionKey === opt.key;
            return (
              <button
                key={opt.key}
                type="button"
                aria-pressed={isSelected}
                aria-label={`${fullLabel(opt.label)}, ${opt.prob.toFixed(1)}%${opt.isBest ? ', la más probable' : ''}`}
                data-best={(opt.isBest && !isSelected) || undefined}
                onClick={() => handleVote(opt.key)}
                className={`q-opt ${pulsingKey === opt.key ? 'mi-pulse' : ''}`}
              >
                <span className="q-opt-value num">
                  {isSelected && (
                    <MorphIcon stateKey="sel" intensity={peekMotionIntensity('vote')}>
                      <Check className="h-3 w-3 shrink-0" aria-hidden="true" />
                    </MorphIcon>
                  )}
                  {opt.prob.toFixed(1)}%
                </span>
                <i aria-hidden="true" style={{ height: Math.max(3, (opt.prob / maxProb) * BAR_MAX_PX) }} />
                <span className="q-opt-label">
                  <span className="sm:hidden">{shortLabel(opt.label)}</span>
                  <span className="hidden sm:inline">{nickLabel(opt.label)}</span>
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {editing && (
        <div id={`${idBase}-edit`} className="mt-3 space-y-4 rounded-2xl bg-[var(--bg-surface)] p-4">
          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label htmlFor={`${idBase}-game`} className="block text-small text-[var(--text-secondary)]">
                Partido
              </label>
              <select
                id={`${idBase}-game`}
                name={`game-${index}`}
                value={game.game_id}
                onChange={(e) => onChangeGame(e.target.value)}
                className="flat-field"
              >
                {games.map((g) => (
                  <option key={g.game_id} value={g.game_id}>
                    {nickname(g.away_team)} @ {nickname(g.home_team)} ({formatSpreadSigned(g.params.eff_home_spread)}, O/U{' '}
                    {g.params.eff_total.toFixed(1)})
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label htmlFor={`${idBase}-type`} className="block text-small text-[var(--text-secondary)]">
                Pregunta
              </label>
              <select
                id={`${idBase}-type`}
                name={`type-${index}`}
                value={item.questionType}
                onChange={(e) => onChangeType(e.target.value as QuinielaQuestionType)}
                className="flat-field"
              >
                {QUINIELA_TEMPLATES.map((tpl) => (
                  <option key={tpl.type} value={tpl.type}>
                    {tpl.shortTitle}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {template.supportsCustomRanges && (
            <fieldset className="space-y-3 text-small">
              <legend className="mb-2 text-small font-semibold text-[var(--text-primary)]">Rangos de esta semana</legend>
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
                        aria-pressed={marginCuts[0] === preset.cuts[0] && marginCuts[1] === preset.cuts[1]}
                        className="flat-btn mono-nums"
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
                      className="flat-btn mono-nums"
                    >
                      {includeTie ? 'Quitar empate' : 'Agregar empate'}
                    </button>
                  </div>
                  <div className="grid grid-cols-2 gap-2.5">
                    <div>
                      <label htmlFor={`${idBase}-m1`} className="block text-small text-[var(--text-secondary)]">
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
                        className="flat-field mono-nums"
                      />
                    </div>
                    <div>
                      <label htmlFor={`${idBase}-m2`} className="block text-small text-[var(--text-secondary)]">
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
                        className="flat-field mono-nums"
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
                        aria-pressed={fgBounds[0] === preset.bounds[0] && fgBounds[1] === preset.bounds[1]}
                        className="flat-btn mono-nums"
                      >
                        {preset.label}
                      </button>
                    ))}
                  </div>
                  <div className="grid grid-cols-2 gap-2.5">
                    <div>
                      <label htmlFor={`${idBase}-fg1`} className="block text-small text-[var(--text-secondary)]">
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
                        className="flat-field mono-nums"
                      />
                    </div>
                    <div>
                      <label htmlFor={`${idBase}-fg2`} className="block text-small text-[var(--text-secondary)]">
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
                        className="flat-field mono-nums"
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
                        aria-pressed={tdBounds[0] === preset.bounds[0] && tdBounds[1] === preset.bounds[1]}
                        className="flat-btn mono-nums"
                      >
                        {preset.label}
                      </button>
                    ))}
                  </div>
                  <div className="grid grid-cols-2 gap-2.5">
                    <div>
                      <label htmlFor={`${idBase}-td1`} className="block text-small text-[var(--text-secondary)]">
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
                        className="flat-field mono-nums"
                      />
                    </div>
                    <div>
                      <label htmlFor={`${idBase}-td2`} className="block text-small text-[var(--text-secondary)]">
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
                        className="flat-field mono-nums"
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
                          aria-pressed={current.every((v, i) => v === preset.cuts[i])}
                        className="flat-btn mono-nums"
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
                            className="block text-small text-[var(--text-secondary)]"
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
                            className="flat-field mono-nums"
                          />
                        </div>
                      ))}
                    </div>
                  </>
                );
              })()}
            </fieldset>
          )}

          <div className="space-y-1 text-small text-[var(--text-secondary)]">
            <p>
              Proyección: {awayShort} {game.params.projected_away_pts.toFixed(0)}, {homeShort}{' '}
              {game.params.projected_home_pts.toFixed(0)}. Total {game.params.eff_total.toFixed(1)}, primera mitad{' '}
              {game.params.eff_total_1h.toFixed(1)},{' '}
              {item.questionType === 'total_fgs' && game.params.expected_total_fgs !== undefined
                ? `${game.params.expected_total_fgs.toFixed(1)} goles de campo`
                : `${game.params.expected_total_tds.toFixed(1)} touchdowns`}
              .
              {game.params.market_home_spread !== undefined &&
                ` Spread del mercado: ${homeShort} ${formatSpreadSigned(game.params.market_home_spread)}.`}
            </p>
            <p className="text-[var(--text-muted)]">{template.helperEs}</p>
          </div>

          {canDelete && (
            <button type="button" onClick={onRemove} aria-label={`Quitar pregunta ${index + 1}`} className="flat-btn text-rose-300">
              Quitar pregunta
            </button>
          )}
        </div>
      )}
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
  onSignup,
  onNotify,
}: QuinielaSectionProps) {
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

  const maxProb = Math.max(1, ...resolvedRows.flatMap((row) => row.options.map((o) => o.prob)));
  const firstKickoff = games.length > 0
    ? formatGameSchedule(
        games.reduce((a, b) => (new Date(b.commence_time) < new Date(a.commence_time) ? b : a)).commence_time,
        nowMs
      )
    : null;

  return (
    <section aria-labelledby="quiniela-heading" className="flat-screen mt-4 sm:mt-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 id="quiniela-heading" className="font-display-condensed text-display font-extrabold text-[var(--text-primary)]">
            Quiniela NFL
          </h2>
          {resolvedRows.length > 0 && (
            <p className="mt-1 text-small text-[var(--text-secondary)]">
              {answeredCount} de {resolvedRows.length} {resolvedRows.length === 1 ? 'respondida' : 'respondidas'}.
              {firstKickoff &&
                ` Primer partido: ${firstKickoff.dayTag.toLowerCase()}, ${firstKickoff.timeLabel}.`}
            </p>
          )}
        </div>

        {games.length > 0 && (
          <div className="flex flex-wrap items-center gap-2 max-sm:w-full">
            <button type="button" onClick={handleResetWeek} className="flat-btn max-sm:flex-1">
              Restaurar semana
            </button>
            <button type="button" onClick={handleAddQuestion} className="flat-btn max-sm:flex-1">
              Agregar pregunta
            </button>
            <button
              type="button"
              onClick={handleCopySummary}
              disabled={resolvedRows.length === 0}
              className={`${copied ? 'mi-pulse-rare' : ''} flat-btn flat-btn--primary max-sm:w-full`}
            >
              <MorphIcon stateKey={copied ? 'copied' : 'idle'}>
                {copied ? <Check className="h-4 w-4" aria-hidden="true" /> : <Copy className="h-4 w-4" aria-hidden="true" />}
              </MorphIcon>
              <span>{copied ? 'Respuestas copiadas' : 'Copiar mis respuestas'}</span>
              <span role="status" className="visually-hidden">
                {copied ? 'Respuestas copiadas' : ''}
              </span>
            </button>
          </div>
        )}
      </div>

      {/* Ballot Cards Grid */}
      {loading && games.length === 0 ? (
        <div className="space-y-3">
          {[1, 2, 3, 4].map((n) => (
            <div key={n} className="h-32 animate-pulse rounded-2xl bg-[var(--bg-surface)]" />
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
        <div className="border-t border-[var(--line-1)]">
          {resolvedRows.map((row, idx) => (
            <QuinielaCard
              key={row.item.id}
              item={row.item}
              index={idx}
              game={row.game}
              games={games}
              options={row.options}
              maxProb={maxProb}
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
                offerUndo(`Pregunta ${idx + 1} quitada`, ballot);
                updateBallot((prev) => prev.filter((it) => it.id !== row.item.id));
              }}
            />
          ))}
        </div>
      )}

      {resolvedRows.length > 0 && (
        <div className="max-w-[78ch] space-y-1 text-small text-[var(--text-muted)]">
          <p>
            La altura de cada barra es la probabilidad del modelo. Toca una para responder y vuelve a tocarla para borrar tu
            respuesta. Al copiar, las preguntas sin responder llevan la opción más probable.
          </p>
          <p>
            Las probabilidades parten de los momios del mercado y se ajustan con lo que de verdad pasa en la NFL
            {modelMeta && modelMeta.trained_games > 0
              ? `: ${modelMeta.trained_games.toLocaleString('es-MX')} partidos, ${modelMeta.seasons}`
              : ''}
            .
          </p>
          {onSignup && (
            <p>
              Tus respuestas se guardan solo en este dispositivo.{' '}
              <button
                type="button"
                onClick={onSignup}
                className="inline-flex min-h-[44px] items-center font-semibold text-[var(--accent-ink)] hover:underline"
              >
                Inicia sesión para guardarlas en la nube
              </button>
            </p>
          )}
        </div>
      )}

      {validationRows.length > 0 && (
        <details className="clv-guide-details">
          <summary className="min-h-[44px] text-small font-semibold text-[var(--text-primary)] select-none hover:text-[var(--accent-ink)]">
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
    </section>
  );
}
