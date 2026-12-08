import { useEffect, useMemo, useState } from 'react';
import type { Sport } from '../types';
import type { TrackedPick } from '../utils/trackedPicks';
import {
  LIVE_SPORT_PARAM,
  espnDateParam,
  eventToLiveScore,
  isLiveCandidate,
  matchPickToEvent,
  type LiveEvent,
  type LiveScore,
} from '../utils/liveScores';

const POLL_MS = 30_000;
const EMPTY_SCORES: Map<string, LiveScore> = new Map();

async function fetchEvents(sport: Sport, dates: string): Promise<LiveEvent[] | null> {
  try {
    const resp = await fetch(`/api/live-scores?sport=${LIVE_SPORT_PARAM[sport]}&dates=${dates}`);
    if (!resp.ok || !(resp.headers.get('content-type') ?? '').includes('application/json')) return null;
    const json = (await resp.json()) as { events?: LiveEvent[] };
    return Array.isArray(json.events) ? json.events : null;
  } catch {
    return null;
  }
}

/**
 * Live scores for followed picks whose game is in progress (started < 8 h ago, still pending).
 * Polls the Worker's edge-cached ESPN proxy every 30 s only while the tab is visible and at least
 * one game is not final. Returns an empty map when there is nothing live or the proxy is down.
 */
export function useLiveScores(picks: TrackedPick[]): Map<string, LiveScore> {
  const [scores, setScores] = useState<Map<string, LiveScore>>(() => new Map());
  const [nowMs, setNowMs] = useState(() => Date.now());

  // Re-check the live window once a minute so a pick that just kicked off starts polling.
  useEffect(() => {
    const id = setInterval(() => setNowMs(Date.now()), 60_000);
    return () => clearInterval(id);
  }, []);

  // Stable key of the candidate set so polling restarts only when it actually changes.
  const candidateKey = useMemo(
    () =>
      picks
        .filter((p) => isLiveCandidate(p, nowMs))
        .map((p) => `${p.id}|${p.sport}|${p.commence_time}`)
        .sort()
        .join(','),
    [picks, nowMs]
  );

  useEffect(() => {
    const now = Date.now();
    const candidates = picks.filter((p) => isLiveCandidate(p, now));
    if (candidates.length === 0) return undefined;

    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const groups = new Map<string, { sport: Sport; dates: string }>();
    for (const p of candidates) {
      const dates = espnDateParam(p.commence_time);
      if (!dates || !LIVE_SPORT_PARAM[p.sport]) continue;
      groups.set(`${p.sport}|${dates}`, { sport: p.sport, dates });
    }

    const poll = async () => {
      if (document.visibilityState !== 'visible') return;
      const results = await Promise.all(
        [...groups.values()].map(async (g) => ({ ...g, events: await fetchEvents(g.sport, g.dates) }))
      );
      if (cancelled) return;
      const next = new Map<string, LiveScore>();
      for (const p of candidates) {
        const dates = espnDateParam(p.commence_time);
        const group = results.find((r) => r.sport === p.sport && r.dates === dates);
        if (!group?.events) continue;
        const ev = matchPickToEvent(p, group.events);
        const live = ev ? eventToLiveScore(ev, p.sport) : null;
        if (live) next.set(p.id, live);
      }
      setScores(next);
      const allFinal = next.size === candidates.length && [...next.values()].every((s) => s.state === 'post');
      if (!allFinal && !cancelled) timer = setTimeout(() => void poll(), POLL_MS);
    };

    const onVisible = () => {
      if (document.visibilityState !== 'visible' || cancelled) return;
      if (timer) clearTimeout(timer);
      timer = null;
      void poll();
    };

    void poll();
    document.addEventListener('visibilitychange', onVisible);
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
      document.removeEventListener('visibilitychange', onVisible);
    };
    // picks is read through candidateKey to avoid restarting on unrelated edits
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [candidateKey]);

  return candidateKey ? scores : EMPTY_SCORES;
}
