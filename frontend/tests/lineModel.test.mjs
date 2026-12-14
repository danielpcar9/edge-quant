import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, '..');
// Live production signals (2026-12-08 snapshot) with the backend's own cover_prob_pct per side.
const fixtures = JSON.parse(readFileSync(path.join(__dirname, 'fixtures/lineModelSignals.json'), 'utf8'));

let viteServer;
let lm;
let picks;

before(async () => {
  viteServer = await createServer({
    root: frontendRoot,
    configFile: false,
    logLevel: 'silent',
    server: { middlewareMode: true, hmr: false },
    appType: 'custom',
  });
  lm = await viteServer.ssrLoadModule('/src/utils/lineModel.ts');
  picks = await viteServer.ssrLoadModule('/src/utils/trackedPicks.ts');
});

after(async () => {
  await viteServer?.close();
});

describe('lineModel (frontend ↔ backend parity)', () => {
  for (const [name, signal] of Object.entries(fixtures)) {
    it(`${name}: sideProbAtLine at the market line reproduces backend cover_prob_pct`, () => {
      for (const side of signal.sides) {
        const p = lm.sideProbAtLine(signal, side, side.market_line);
        assert.ok(
          Math.abs(p.win * 100 - side.cover_prob_pct) <= 0.1,
          `${name} ${side.key}: ${(p.win * 100).toFixed(3)} vs ${side.cover_prob_pct}`
        );
        assert.ok(Math.abs(p.win + p.loss + p.push - 1) < 1e-9);
      }
    });

    it(`${name}: model distribution is a proper, centred density`, () => {
      const dist = lm.modelDistribution(signal);
      assert.ok(dist);
      const mass = dist.points.reduce((a, b) => a + b.p, 0);
      assert.ok(mass > 0.95 && mass <= 1 + 1e-9, `mass ${mass}`);
      assert.ok(dist.points.every((pt) => pt.p >= 0));
      const peak = dist.points.reduce((a, b) => (b.p > a.p ? b : a));
      assert.ok(Math.abs(peak.x - dist.mean) <= 1.5, `peak ${peak.x} vs mean ${dist.mean}`);
    });
  }

  it('NBA spread: cover probability at a line equals the distribution mass past the cut', () => {
    const s = fixtures.nba_spread;
    const home = s.sides.find((x) => x.key === 'home');
    const dist = lm.modelDistribution(s);
    const p = lm.sideProbAtLine(s, home, home.market_line);
    const mass = dist.points.filter((pt) => pt.x > -home.market_line).reduce((a, b) => a + b.p, 0);
    // Truncated tails only remove mass, so the binned histogram can never exceed the closed form.
    assert.ok(mass <= p.win + 1e-9 && p.win - mass < 0.02, `${mass} vs ${p.win}`);
  });

  it('integer alt line has push mass and symmetric fair prices', () => {
    const s = fixtures.nba_spread;
    const home = s.sides.find((x) => x.key === 'home');
    const p = lm.sideProbAtLine(s, home, 3);
    assert.ok(p.push > 0.02 && p.push < 0.05, `push ${p.push}`);
    const a = lm.fairOddsFromProb(p);
    const b = lm.fairOddsFromProb({ win: p.loss, loss: p.win, push: p.push });
    assert.equal(Math.abs(a), Math.abs(b));
    assert.ok(Math.sign(a) !== Math.sign(b));
    // Moving the line toward the dog side lowers its cover probability monotonically.
    let prev = 1;
    for (let line = 12; line >= -6; line -= 0.5) {
      const w = lm.sideProbAtLine(s, home, line).win;
      assert.ok(w <= prev + 1e-12);
      prev = w;
    }
  });
});

describe('alt-line picks in Mis picks', () => {
  it('off-market line gets its own id, −110 placeholder and odds_estimated', () => {
    const s = { ...fixtures.nba_spread, verdict: 'SKIP', stake_units: 0, stat_edge: 0, side_odds: -116 };
    const home = s.sides.find((x) => x.key === 'home');
    const prob = lm.sideProbAtLine(s, home, 3.5);
    const id = picks.altPickStorageId(s, 'home', 3.5);
    assert.equal(id, `spreads:${s.game_id}:home:3.5`);
    const alt = lm.altLineSignal(s, home, 3.5, prob, id);
    assert.equal(picks.pickStorageId(alt), id);
    assert.equal(alt.side_odds, -110);
    assert.equal(alt.odds_estimated, true);
    assert.equal(alt.recommended_side, `${home.team} +3.5`);
    const tracked = picks.signalToTrackedPick(alt);
    assert.equal(tracked.id, id);
    assert.equal(tracked.odds_estimated, true);
    // Grading still parses the alternate line from recommended_side.
    const graded = picks.gradePickAgainstFinalScore(tracked, {
      status: 'final',
      home_team: s.home_team,
      away_team: s.away_team,
      home_score: 100,
      away_score: 103,
      home_score_1h: null,
      away_score_1h: null,
    });
    assert.equal(graded.result, 'win');
  });

  it('opposite side at the market line keeps the real book price', () => {
    const s = { ...fixtures.nba_spread, verdict: 'SKIP', stake_units: 0, stat_edge: 0, side_odds: -116 };
    const away = s.sides.find((x) => x.key === 'away');
    const prob = lm.sideProbAtLine(s, away, away.market_line);
    const alt = lm.altLineSignal(s, away, away.market_line, prob, picks.altPickStorageId(s, 'away', away.market_line));
    assert.equal(alt.side_odds, away.odds);
    assert.equal(alt.odds_estimated, false);
  });

  it('main pick id is unchanged for existing picks', () => {
    assert.equal(picks.pickStorageId({ market: 'spreads', game_id: 'g1' }), 'spreads:g1');
  });
});

// Backend exact NHL PMF (engine/probability.py:nhl_final_goal_pmf, generated fixture) == Calc. MX evaluator.
const nhlPmf = JSON.parse(readFileSync(path.join(__dirname, 'fixtures/nhlExactPmf.json'), 'utf8'));

describe('NHL exact PMF parity with the backend', () => {
  it('evaluateNhlDiscreteLine reproduces backend pWin/pLoss for puck lines and totals', () => {
    for (const c of nhlPmf.cases) {
      const r = lm.evaluateNhlDiscreteLine({
        line: c.line,
        oddsMultiplier: { b: 100 / 110, impliedPct: 52.38 },
        calcKey: c.calcKey,
        lambdaHome: c.lambdaHome,
        lambdaAway: c.lambdaAway,
        isTotals: c.isTotals,
        calcFair: 0,
      });
      const tag = `${c.isTotals ? 'tot' : 'pl'} ${c.calcKey} ${c.line} (${c.lambdaHome}/${c.lambdaAway})`;
      assert.ok(Math.abs(r.pWin - c.pWin) < 1e-9, `${tag}: pWin ${r.pWin} vs ${c.pWin}`);
      assert.ok(Math.abs(r.pLoss - c.pLoss) < 1e-9, `${tag}: pLoss ${r.pLoss} vs ${c.pLoss}`);
    }
  });
});
