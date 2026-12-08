import type { Sport } from '../types';
import { scorePickAgainst, teamMatchesLabel, type TrackedPick } from './trackedPicks';

/** One trimmed ESPN scoreboard event, as served by the Worker at /api/live-scores. */
export interface LiveEventTeam {
  name: string;
  abbr: string;
  score: number | null;
  linescores: number[];
}

export interface LiveEvent {
  id: string;
  date: string;
  state: 'pre' | 'in' | 'post' | string;
  detail: string;
  period: number;
  home: LiveEventTeam;
  away: LiveEventTeam;
}

/** Live score attached to one followed pick (provisional; never used for official grading). */
export interface LiveScore {
  eventId: string;
  state: 'pre' | 'in' | 'post';
  detail: string;
  period: number;
  homeName: string;
  awayName: string;
  homeAbbr: string;
  awayAbbr: string;
  homeScore: number;
  awayScore: number;
  /** First-half score (sum of the first 2 periods); null when not derivable (NHL or no linescores). */
  home1h: number | null;
  away1h: number | null;
}

export type LiveTone = 'up' | 'down' | 'even';

export interface LiveStanding {
  label: string;
  tone: LiveTone;
  /** True when this part of the game is over (full game final, or halftime reached for 1H picks). */
  settled: boolean;
}

export const LIVE_WINDOW_MS = 8 * 3600 * 1000;
const MATCH_WINDOW_MS = 12 * 3600 * 1000;

export const LIVE_SPORT_PARAM: Record<Sport, string> = { NBA: 'nba', NFL: 'nfl', NHL: 'nhl' };

/** ESPN `dates=` param (YYYYMMDD) for a kickoff, in US Eastern time like the ESPN scoreboard. */
export function espnDateParam(commenceIso: string): string | null {
  const ms = Date.parse(commenceIso);
  if (!Number.isFinite(ms)) return null;
  const ymd = new Date(ms).toLocaleDateString('en-CA', { timeZone: 'America/New_York' });
  return /^\d{4}-\d{2}-\d{2}$/.test(ymd) ? ymd.replace(/-/g, '') : null;
}

/** Pending picks whose game started within the live window (the only ones we poll for). */
export function isLiveCandidate(
  pick: Pick<TrackedPick, 'commence_time' | 'result'>,
  nowMs: number
): boolean {
  if ((pick.result ?? 'pending') !== 'pending') return false;
  const ms = Date.parse(pick.commence_time || '');
  return Number.isFinite(ms) && ms <= nowMs && ms > nowMs - LIVE_WINDOW_MS;
}

function normState(state: string): 'pre' | 'in' | 'post' {
  return state === 'in' || state === 'post' ? state : 'pre';
}

function firstHalf(lines: number[]): number | null {
  if (lines.length < 1) return null;
  return lines.slice(0, 2).reduce((a, b) => a + b, 0);
}

export function eventToLiveScore(ev: LiveEvent, sport: Sport): LiveScore | null {
  if (ev.home.score === null || ev.away.score === null) {
    if (normState(ev.state) !== 'pre') return null;
  }
  const withHalves = sport !== 'NHL';
  return {
    eventId: ev.id,
    state: normState(ev.state),
    detail: ev.detail,
    period: ev.period,
    homeName: ev.home.name,
    awayName: ev.away.name,
    homeAbbr: ev.home.abbr,
    awayAbbr: ev.away.abbr,
    homeScore: ev.home.score ?? 0,
    awayScore: ev.away.score ?? 0,
    home1h: withHalves ? firstHalf(ev.home.linescores) : null,
    away1h: withHalves ? firstHalf(ev.away.linescores) : null,
  };
}

/** Find the scoreboard event of a pick by teams ("Away @ Home") and kickoff within ±12 h. */
export function matchPickToEvent(
  pick: Pick<TrackedPick, 'matchup' | 'commence_time'>,
  events: LiveEvent[]
): LiveEvent | null {
  const [awayPart, homePart] = (pick.matchup || '').split(' @ ');
  if (!awayPart || !homePart) return null;
  const pickMs = Date.parse(pick.commence_time || '');
  return (
    events.find((ev) => {
      if (!teamMatchesLabel(ev.away.name, awayPart) || !teamMatchesLabel(ev.home.name, homePart)) {
        return false;
      }
      const evMs = Date.parse(ev.date);
      if (Number.isFinite(pickMs) && Number.isFinite(evMs) && Math.abs(evMs - pickMs) > MATCH_WINDOW_MS) {
        return false;
      }
      return true;
    }) ?? null
  );
}

function fmtNum(n: number): string {
  const r = Math.round(Math.abs(n) * 10) / 10;
  return Number.isInteger(r) ? String(r) : r.toFixed(1);
}

/** Whether the first half is over for a 1H pick (periods 1–2 done). */
function firstHalfDone(live: LiveScore): boolean {
  return live.state === 'post' || live.period > 2 || /half/i.test(live.detail);
}

/**
 * How the pick is doing right now against its line. Provisional only: official grading stays in
 * reconcileTrackedPicksWithAudit (results.json), so bankroll/ROI never move on live data.
 */
export function livePickStanding(
  pick: Pick<TrackedPick, 'market' | 'recommended_side' | 'recommended_team' | 'sport'>,
  live: LiveScore
): LiveStanding | null {
  if (live.state === 'pre') return null;
  const isFirstHalfPick = pick.market === 'spreads_1h' || pick.market === 'totals_1h';
  let home = live.homeScore;
  let away = live.awayScore;
  let settled = live.state === 'post';
  if (isFirstHalfPick) {
    if (live.period > 2 || live.state === 'post') {
      if (live.home1h === null || live.away1h === null) return null;
      home = live.home1h;
      away = live.away1h;
    }
    settled = firstHalfDone(live);
  }

  const scored = scorePickAgainst(pick, {
    home_team: live.homeName,
    away_team: live.awayName,
    home_score: home,
    away_score: away,
  });
  if (!scored) return null;

  if (settled) {
    const prefix = isFirstHalfPick ? '1H terminó' : 'Final';
    const word = scored.result === 'win' ? 'ganado' : scored.result === 'loss' ? 'perdido' : 'push';
    return {
      label: `${prefix}: ${word} (provisional)`,
      tone: scored.result === 'win' ? 'up' : scored.result === 'loss' ? 'down' : 'even',
      settled: true,
    };
  }

  const unit = pick.sport === 'NHL' ? 'goles' : 'pts';
  const d = scored.delta;
  const even = Math.abs(d) < 1e-6;

  if (scored.kind === 'total') {
    if (scored.isOver) {
      if (d > 0) return { label: `Over ya ganó (+${fmtNum(d)})`, tone: 'up', settled: false };
      // Points still needed to clear the line (a half line needs floor+1; a whole line pushes at 0).
      const need = Math.floor(-d) + 1;
      return { label: `Faltan ${need} ${unit} para el Over`, tone: 'even', settled: false };
    }
    if (d > 0) return { label: `Under con margen de ${fmtNum(d)}`, tone: 'up', settled: false };
    if (even) return { label: 'Under en la línea', tone: 'even', settled: false };
    return { label: `Under superado por ${fmtNum(d)}`, tone: 'down', settled: false };
  }

  if (scored.kind === 'moneyline') {
    if (even) return { label: 'Empatados', tone: 'even', settled: false };
    return d > 0
      ? { label: `Ganando por ${fmtNum(d)}`, tone: 'up', settled: false }
      : { label: `Perdiendo por ${fmtNum(d)}`, tone: 'down', settled: false };
  }

  if (even) return { label: 'Empate en la línea', tone: 'even', settled: false };
  return d > 0
    ? { label: `Cubriendo por ${fmtNum(d)}`, tone: 'up', settled: false }
    : { label: `No cubre por ${fmtNum(d)}`, tone: 'down', settled: false };
}

/** Spanish version of ESPN's short clock detail ("4:12 - 3rd" → "3º · 4:12", "Halftime" → "Medio tiempo"). */
export function liveDetailEs(detail: string): string {
  const d = detail.trim();
  if (!d) return '';
  if (/^halftime$/i.test(d)) return 'Medio tiempo';
  if (/^delayed/i.test(d)) return 'Retrasado';
  const ord = (s: string) =>
    s.replace(/\b(\d)(st|nd|rd|th)\b/gi, '$1º').replace(/\bOT\b/g, 'TE').replace(/\bSO\b/g, 'Penales');
  const clock = d.match(/^(\d{1,2}:\d{2}|\d+(?:\.\d+)?)\s*-\s*(.+)$/);
  if (clock) return `${ord(clock[2])} · ${clock[1]}`;
  const end = d.match(/^end(?: of)?\s+(.+)$/i);
  if (end) return `Fin del ${ord(end[1])}`;
  return ord(d);
}
