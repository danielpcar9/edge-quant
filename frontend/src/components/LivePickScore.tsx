import type { TrackedPick } from '../utils/trackedPicks';
import { liveDetailEs, livePickStanding, type LiveScore } from '../utils/liveScores';

interface LivePickScoreProps {
  pick: TrackedPick;
  live: LiveScore;
}

const TONE_CLASS = {
  up: 'text-teal-300',
  down: 'text-rose-300',
  even: 'text-[var(--text-secondary)]',
} as const;

/**
 * Live (provisional) scoreboard for one followed pick: ESPN clock, away–home score and how the
 * pick stands against its line. Official grading still comes from results.json.
 */
export function LivePickScore({ pick, live }: LivePickScoreProps) {
  if (live.state === 'pre') return null;
  const standing = livePickStanding(pick, live);
  const isFinal = live.state === 'post';
  const isFirstHalf = pick.market === 'spreads_1h' || pick.market === 'totals_1h';
  const showHalf = isFirstHalf && live.home1h !== null && live.away1h !== null && (live.period > 2 || isFinal);

  return (
    <div
      className="flex flex-wrap items-center gap-x-3 gap-y-1.5 rounded-xl border border-[var(--surface-border)] bg-[var(--card-inset)] px-3 py-2"
      aria-live="polite"
      aria-atomic="true"
    >
      {isFinal ? (
        <span className="inline-flex items-center rounded-full border border-[var(--surface-border)] px-2 py-0.5 text-caption font-bold uppercase tracking-wide text-[var(--text-secondary)]">
          Final
        </span>
      ) : (
        <span className="inline-flex items-center gap-1.5 rounded-full border border-rose-400/45 bg-rose-500/12 px-2 py-0.5 text-caption font-bold uppercase tracking-wide text-rose-300">
          <span aria-hidden="true" className="h-1.5 w-1.5 animate-pulse rounded-full bg-rose-400 motion-reduce:animate-none" />
          En vivo
        </span>
      )}
      {!isFinal && live.detail && (
        <span className="text-caption tabular-nums text-[var(--text-muted)]">{liveDetailEs(live.detail)}</span>
      )}
      <span className="text-body font-bold text-[var(--text-primary)]">
        <span className="sr-only">Marcador: </span>
        {live.awayAbbr} <span className="num">{live.awayScore}</span>
        <span className="mx-1 text-[var(--text-muted)]">–</span>
        <span className="num">{live.homeScore}</span> {live.homeAbbr}
      </span>
      {showHalf && (
        <span className="text-caption text-[var(--text-muted)]">
          1H <span className="num">{live.away1h}–{live.home1h}</span>
        </span>
      )}
      {standing && (
        <span className={`w-full text-small font-semibold ${TONE_CLASS[standing.tone]}`}>
          {standing.label}
          {!standing.settled && <span className="font-normal text-[var(--text-muted)]"> · provisional</span>}
        </span>
      )}
    </div>
  );
}
