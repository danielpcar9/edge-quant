import assert from 'node:assert/strict';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, '..');

let viteServer;
let mu;

before(async () => {
  viteServer = await createServer({
    root: frontendRoot,
    configFile: false,
    logLevel: 'silent',
    server: { middlewareMode: true, hmr: false },
    appType: 'custom',
  });
  mu = await viteServer.ssrLoadModule('/src/utils/matchupStats.ts');
});

after(async () => {
  await viteServer?.close();
});

// TEN offense vs DET defense (real 2026 nflverse percentiles for the Overall group).
const ten = {
  off: {
    epa_play: [-0.031, 32],
    success_rate: [0.448, 61],
    yards_per_play: [5.125, 29],
    points_per_drive: [1.975, 42],
    explosive_rate: [0.075, 13],
    points_pg: [20.333, 27],
  },
  def: {},
  games: 12,
};
const det = {
  off: {},
  def: {
    epa_play: [0.039, 29],
    success_rate: [0.452, 29],
    yards_per_play: [5.207, 68],
    points_per_drive: [2.135, 42],
    explosive_rate: [0.095, 39],
    points_pg: [22.583, 48],
  },
  games: 12,
};

describe('matchup stats', () => {
  it('pairs offense with the opposing defense and scores 50 + mean gap / 2', () => {
    const groups = mu.buildMatchup('NFL', ten, det);
    assert.equal(groups.length, 1);
    assert.equal(groups[0].group.id, 'general');
    assert.deepEqual(
      groups[0].rows.map((r) => r.gap),
      [3, 32, -39, 0, -26, -21],
    );
    // mean gap = -51/6 = -8.5 -> 50 - 4.25 = 45.75 -> 46
    assert.equal(groups[0].score, 46);
    assert.equal(mu.overallMatchupScore(groups), 46);
    assert.equal(mu.matchupScore([]), null);
  });

  it('skips metrics missing on either side and empty groups', () => {
    const groups = mu.buildMatchup('NFL', { off: { epa_play: [0.1, 90] }, def: {}, games: 1 }, det);
    assert.equal(groups.length, 1);
    assert.equal(groups[0].rows.length, 1);
    assert.equal(groups[0].score, 81);
    assert.deepEqual(mu.buildMatchup('NBA', ten, det), []);
  });

  it('formats values by kind', () => {
    assert.equal(mu.formatMatchupValue(0.448, 'pct'), '44.8%');
    assert.equal(mu.formatMatchupValue(-0.031, 'signed2'), '-0.03');
    assert.equal(mu.formatMatchupValue(0.0499, 'signed2'), '+0.05');
    assert.equal(mu.formatMatchupValue(0.001, 'signed2'), '0.00');
    assert.equal(mu.formatMatchupValue(5.125, 'dec1'), '5.1');
    assert.equal(mu.formatMatchupValue(Number.NaN, 'dec2'), '—');
  });

  it('every registry key is unique per sport', () => {
    for (const sport of ['NFL', 'NBA', 'NHL']) {
      const keys = mu.MATCHUP_GROUPS[sport].flatMap((g) => g.metrics.map((m) => m.key));
      assert.equal(new Set(keys).size, keys.length, sport);
    }
  });

  it('projectedScore prefers the pure model score and falls back to the simulated one', () => {
    const base = { sport: 'NFL', moneyline: { projected_home_pts: 31.7, projected_away_pts: 21.2 } };
    assert.deepEqual(mu.projectedScore({ ...base, moneyline: { ...base.moneyline, model_home_pts: 31.7, model_away_pts: 19.5 } }), {
      away: 19.5,
      home: 31.7,
      isModel: true,
    });
    assert.deepEqual(mu.projectedScore(base), { away: 21.2, home: 31.7, isModel: false });
    assert.deepEqual(
      mu.projectedScore({ sport: 'NHL', moneyline: { projected_home_pts: 3, projected_away_pts: 2 }, nhl_context: { projected_home_goals: 3.4, projected_away_goals: 2.6 } }),
      { away: 2.6, home: 3.4, isModel: false },
    );
    assert.deepEqual(mu.projectedScore({ sport: 'NBA' }), { away: null, home: null, isModel: false });
  });
});
