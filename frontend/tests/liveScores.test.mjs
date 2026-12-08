import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, '..');
// Real ESPN NBA scoreboard (MIA @ IND, 2026-12-07 final) plus an in-progress copy cut after Q3.
const scoreboard = JSON.parse(readFileSync(path.join(__dirname, 'fixtures/espnScoreboardNba.json'), 'utf8'));

let viteServer;
let ls;
let tp;
let worker;

before(async () => {
  viteServer = await createServer({
    root: frontendRoot,
    configFile: false,
    logLevel: 'silent',
    server: { middlewareMode: true, hmr: false },
    appType: 'custom',
  });
  ls = await viteServer.ssrLoadModule('/src/utils/liveScores.ts');
  tp = await viteServer.ssrLoadModule('/src/utils/trackedPicks.ts');
  worker = (await viteServer.ssrLoadModule('/worker/index.ts')).default;
});

after(async () => {
  await viteServer?.close();
});

function mockCaches() {
  const store = new Map();
  return {
    default: {
      match: async (req) => store.get(req.url)?.clone() ?? undefined,
      put: async (req, resp) => {
        store.set(req.url, resp);
      },
    },
  };
}

async function workerEvents() {
  const origFetch = globalThis.fetch;
  const origCaches = globalThis.caches;
  let upstreamCalls = 0;
  globalThis.caches = mockCaches();
  globalThis.fetch = async (url) => {
    upstreamCalls += 1;
    assert.match(String(url), /^https:\/\/site\.api\.espn\.com\/apis\/site\/v2\/sports\/basketball\/nba\/scoreboard\?dates=20261207$/);
    return new Response(JSON.stringify(scoreboard), { headers: { 'Content-Type': 'application/json' } });
  };
  try {
    const req = () => new Request('https://x.test/api/live-scores?sport=nba&dates=20261207');
    const first = await worker.fetch(req(), {});
    const second = await worker.fetch(req(), {});
    assert.equal(first.status, 200);
    assert.equal(first.headers.get('X-Live-Cache'), 'miss');
    assert.equal(second.headers.get('X-Live-Cache'), 'hit');
    assert.equal(upstreamCalls, 1, 'second call must come from the edge cache');
    return (await second.json()).events;
  } finally {
    globalThis.fetch = origFetch;
    globalThis.caches = origCaches;
  }
}

const basePick = {
  sport: 'NBA',
  matchup: 'Miami Heat @ Indiana Pacers',
  commence_time: '2026-12-08T00:00:00Z',
  recommended_team: '',
};

describe('worker /api/live-scores', () => {
  it('rejects anything outside the sport allowlist or a non YYYYMMDD date (no open proxy)', async () => {
    for (const qs of ['sport=mlb&dates=20261207', 'sport=nba&dates=2026-12-07', 'sport=nba&dates=x', 'dates=20261207']) {
      const resp = await worker.fetch(new Request(`https://x.test/api/live-scores?${qs}`), {});
      assert.equal(resp.status, 400, qs);
    }
  });

  it('returns 502 with an empty list when ESPN fails', async () => {
    const origFetch = globalThis.fetch;
    const origCaches = globalThis.caches;
    globalThis.caches = mockCaches();
    globalThis.fetch = async () => new Response('nope', { status: 503 });
    try {
      const resp = await worker.fetch(new Request('https://x.test/api/live-scores?sport=nhl&dates=20261207'), {});
      assert.equal(resp.status, 502);
      assert.deepEqual((await resp.json()).events, []);
    } finally {
      globalThis.fetch = origFetch;
      globalThis.caches = origCaches;
    }
  });

  it('trims the scoreboard and serves the second call from cache', async () => {
    const events = await workerEvents();
    assert.equal(events.length, 2);
    const [fin, live] = events;
    assert.deepEqual(fin.home, { name: 'Indiana Pacers', abbr: 'IND', score: 138, linescores: [33, 41, 39, 25] });
    assert.equal(fin.state, 'post');
    assert.equal(live.state, 'in');
    assert.equal(live.detail, '4:12 - 3rd');
    assert.equal(live.period, 3);
    assert.equal(live.away.score, 94);
  });
});

describe('liveScores helpers', () => {
  it('matches the pick by teams and builds 1H from the first two periods', async () => {
    const events = await workerEvents();
    const ev = ls.matchPickToEvent(basePick, events);
    assert.equal(ev.id, events[0].id);
    const score = ls.eventToLiveScore(ev, 'NBA');
    assert.equal(score.home1h, 74);
    assert.equal(score.away1h, 70);
    assert.equal(ls.matchPickToEvent({ ...basePick, matchup: 'Boston Celtics @ Indiana Pacers' }, events), null);
    assert.equal(
      ls.matchPickToEvent({ ...basePick, commence_time: '2026-12-09T14:00:00Z' }, events),
      null,
      'kickoff more than 12 h away must not match'
    );
    assert.equal(ls.eventToLiveScore(ev, 'NHL').home1h, null);
  });

  it('uses the ET calendar date for the ESPN dates param', () => {
    assert.equal(ls.espnDateParam('2026-12-08T00:00:00Z'), '20261207');
    assert.equal(ls.espnDateParam('2026-12-08T17:00:00Z'), '20261208');
  });

  it('only polls pending picks that started within the last 8 h', () => {
    const now = Date.parse('2026-12-08T02:00:00Z');
    assert.equal(ls.isLiveCandidate({ commence_time: '2026-12-08T00:00:00Z', result: 'pending' }, now), true);
    assert.equal(ls.isLiveCandidate({ commence_time: '2026-12-08T03:00:00Z', result: 'pending' }, now), false);
    assert.equal(ls.isLiveCandidate({ commence_time: '2026-12-07T17:00:00Z', result: 'pending' }, now), false);
    assert.equal(ls.isLiveCandidate({ commence_time: '2026-12-08T00:00:00Z', result: 'win' }, now), false);
  });
});

describe('livePickStanding (Q3: MIA 94 – 113 IND, 1H MIA 70 – 74 IND)', () => {
  let live;
  before(async () => {
    const events = await workerEvents();
    live = ls.eventToLiveScore(events[1], 'NBA');
  });
  const st = (market, side, team = '') =>
    ls.livePickStanding({ ...basePick, market, recommended_side: side, recommended_team: team }, live);

  it('spreads', () => {
    assert.deepEqual(st('spreads', 'Miami Heat +5.5', 'Miami Heat'), { label: 'No cubre por 13.5', tone: 'down', settled: false });
    assert.deepEqual(st('spreads', 'Indiana Pacers -19', 'Indiana Pacers'), { label: 'Empate en la línea', tone: 'even', settled: false });
    assert.deepEqual(st('spreads', 'Indiana Pacers -9.5', 'Indiana Pacers'), { label: 'Cubriendo por 9.5', tone: 'up', settled: false });
  });

  it('totals', () => {
    assert.deepEqual(st('totals', 'OVER 217.5'), { label: 'Faltan 11 pts para el Over', tone: 'even', settled: false });
    assert.deepEqual(st('totals', 'OVER 200.5'), { label: 'Over ya ganó (+6.5)', tone: 'up', settled: false });
    assert.deepEqual(st('totals', 'OVER 207'), { label: 'Faltan 1 pts para el Over', tone: 'even', settled: false });
    assert.deepEqual(st('totals', 'UNDER 217.5'), { label: 'Under con margen de 10.5', tone: 'up', settled: false });
    assert.deepEqual(st('totals', 'UNDER 200.5'), { label: 'Under superado por 6.5', tone: 'down', settled: false });
  });

  it('moneyline', () => {
    assert.deepEqual(st('moneyline', 'Indiana Pacers', 'Indiana Pacers'), { label: 'Ganando por 19', tone: 'up', settled: false });
    assert.deepEqual(st('moneyline', 'Miami Heat', 'Miami Heat'), { label: 'Perdiendo por 19', tone: 'down', settled: false });
  });

  it('1H picks settle once the third quarter starts', () => {
    assert.deepEqual(st('spreads_1h', 'Miami Heat +4.5 (1H)', 'Miami Heat'), { label: '1H terminó: ganado (provisional)', tone: 'up', settled: true });
    assert.deepEqual(st('totals_1h', 'OVER 144 (1H)'), { label: '1H terminó: push (provisional)', tone: 'even', settled: true });
  });

  it('final game is provisional and matches official grading', async () => {
    const events = await workerEvents();
    const fin = ls.eventToLiveScore(events[0], 'NBA');
    const pick = { ...basePick, market: 'spreads', recommended_side: 'Miami Heat +12.5', recommended_team: 'Miami Heat' };
    assert.deepEqual(ls.livePickStanding(pick, fin), { label: 'Final: perdido (provisional)', tone: 'down', settled: true });
    const graded = tp.gradePickAgainstFinalScore(pick, {
      status: 'final', home_team: 'Indiana Pacers', away_team: 'Miami Heat', home_score: 138, away_score: 110,
    });
    assert.deepEqual(graded, { result: 'loss', final_score: '110-138' });
  });
});

describe('liveDetailEs', () => {
  it('translates ESPN short details', () => {
    assert.equal(ls.liveDetailEs('4:12 - 3rd'), '3º · 4:12');
    assert.equal(ls.liveDetailEs('Halftime'), 'Medio tiempo');
    assert.equal(ls.liveDetailEs('End of 2nd'), 'Fin del 2º');
    assert.equal(ls.liveDetailEs('1:05 - OT'), 'TE · 1:05');
    assert.equal(ls.liveDetailEs(''), '');
  });
});
