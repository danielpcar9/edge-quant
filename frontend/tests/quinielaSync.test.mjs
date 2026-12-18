import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, '..');
const repoRoot = path.resolve(frontendRoot, '..');

let viteServer;
let quinielaSolver;
let cloudSync;

function makeBaseAccount(overrides = {}) {
  return {
    bankroll: { bankrollMxn: 10000, unitPct: 1, unitMode: 'pct' },
    trackedPicks: [],
    ladderState: { active: null, history: [] },
    quinielaBallot: { version: quinielaSolver.WEEKLY_BALLOT_VERSION, items: [] },
    ...overrides,
  };
}

before(async () => {
  viteServer = await createServer({
    root: frontendRoot,
    logLevel: 'silent',
    server: { middlewareMode: true, hmr: false },
  });
  quinielaSolver = await viteServer.ssrLoadModule('/src/utils/quinielaSolver.ts');
  cloudSync = await viteServer.ssrLoadModule('/src/utils/cloudSync.ts');
});

after(async () => {
  await viteServer?.close();
});

describe('Quiniela storage & sanitization', () => {
  it('migrates pre-existing localStorage ballot (without selectedOptionKey) verbatim', () => {
    const legacyCurrentWeek = {
      version: quinielaSolver.WEEKLY_BALLOT_VERSION,
      items: [
        {
          id: 'q-1-nfl_an_291021',
          gameId: 'nfl_an_291021',
          questionType: 'winning_margin',
          cutoffs: { marginCuts: [3, 7], includeTie: true },
        },
        {
          id: 'q-2-nfl_an_291018',
          gameId: 'nfl_an_291018',
          questionType: 'ht_ft',
        },
      ],
    };

    const normalized = quinielaSolver.normalizeQuinielaBallotState(legacyCurrentWeek);
    assert.equal(normalized.version, quinielaSolver.WEEKLY_BALLOT_VERSION);
    assert.equal(normalized.items.length, 2);
    assert.deepEqual(normalized.items[0], {
      id: 'q-1-nfl_an_291021',
      gameId: 'nfl_an_291021',
      questionType: 'winning_margin',
      cutoffs: { marginCuts: [3, 7], includeTie: true },
    });
    assert.equal('selectedOptionKey' in normalized.items[0], false);
  });

  it('auto-invalidates prior-week versions and legacy unversioned arrays', () => {
    const stale = quinielaSolver.normalizeQuinielaBallotState({
      version: '2025-old-week',
      items: [{ id: 'q-1', gameId: 'g1', questionType: 'ht_ft', selectedOptionKey: 'hh' }],
    });
    assert.equal(stale.version, quinielaSolver.WEEKLY_BALLOT_VERSION);
    assert.deepEqual(stale.items, []);

    const legacyArr = quinielaSolver.normalizeQuinielaBallotState([
      { id: 'q-1', gameId: 'g1', questionType: 'ht_ft' },
    ]);
    assert.deepEqual(legacyArr.items, []);
  });

  it('deduplicates ids, drops invalid types, sanitizes cutoffs, and enforces 50-item cap', () => {
    const many = Array.from({ length: 65 }, (_, i) => ({
      id: `q-${i}`,
      gameId: `g-${i}`,
      questionType: 'total_points',
      cutoffs: { totalPtsCuts: [50, 40, 40, 30] },
      selectedOptionKey: 'b3',
    }));
    many.unshift({
      id: 'q-0',
      gameId: 'g-0',
      questionType: 'total_points',
      cutoffs: {},
      selectedOptionKey: 'b1',
    });
    many.push({
      id: 'bad',
      gameId: 'g-bad',
      questionType: 'not_a_real_type',
    });

    const normalized = quinielaSolver.normalizeQuinielaBallotState({
      version: quinielaSolver.WEEKLY_BALLOT_VERSION,
      items: many,
    });
    assert.equal(normalized.items.length, 50);
    assert.equal(normalized.items[0].selectedOptionKey, 'b1');
    assert.equal('cutoffs' in normalized.items[0], false);
    // Ascending enforcement on item #1 (originally [50, 40, 40, 30])
    assert.deepEqual(normalized.items[1].cutoffs?.totalPtsCuts, [50, 51, 52, 53]);
  });

  it('round-trips through window.localStorage using exact key edge_quant_quiniela_ballot_v1', () => {
    const store = new Map();
    globalThis.window = {
      localStorage: {
        getItem: (k) => (store.has(k) ? store.get(k) : null),
        setItem: (k, v) => {
          store.set(k, String(v));
        },
      },
    };
    try {
      const payload = {
        version: quinielaSolver.WEEKLY_BALLOT_VERSION,
        items: [
          {
            id: 'q-1-nfl_an_291021',
            gameId: 'nfl_an_291021',
            questionType: 'winning_margin',
            cutoffs: { includeTie: true, marginCuts: [3, 7] },
            selectedOptionKey: 'h2',
          },
        ],
      };
      quinielaSolver.saveQuinielaBallotState(payload);
      assert.equal(store.has('edge_quant_quiniela_ballot_v1'), true);
      const loaded = quinielaSolver.loadQuinielaBallotState();
      assert.equal(loaded.items.length, 1);
      assert.equal(loaded.items[0].selectedOptionKey, 'h2');
      assert.deepEqual(loaded.items[0].cutoffs, { marginCuts: [3, 7], includeTie: true });
    } finally {
      delete globalThis.window;
    }
  });
});

describe('Cloud sync digest & lossless Quiniela merge', () => {
  it('produces identical stableAccountDigest regardless of Firestore map key ordering', () => {
    const stateA = makeBaseAccount({
      quinielaBallot: {
        version: quinielaSolver.WEEKLY_BALLOT_VERSION,
        items: [
          {
            id: 'q-1',
            gameId: 'g-1',
            questionType: 'winning_margin',
            cutoffs: { marginCuts: [3, 7], includeTie: true },
            selectedOptionKey: 'h2',
          },
        ],
      },
    });
    const stateB = makeBaseAccount({
      quinielaBallot: {
        items: [
          {
            selectedOptionKey: 'h2',
            cutoffs: { includeTie: true, marginCuts: [3, 7] },
            questionType: 'winning_margin',
            gameId: 'g-1',
            id: 'q-1',
          },
        ],
        version: quinielaSolver.WEEKLY_BALLOT_VERSION,
      },
    });

    assert.equal(cloudSync.stableAccountDigest(stateA), cloudSync.stableAccountDigest(stateB));

    const stateC = makeBaseAccount({
      quinielaBallot: {
        version: quinielaSolver.WEEKLY_BALLOT_VERSION,
        items: [
          {
            id: 'q-1',
            gameId: 'g-1',
            questionType: 'winning_margin',
            cutoffs: { marginCuts: [3, 7], includeTie: true },
            selectedOptionKey: 'a1',
          },
        ],
      },
    });
    assert.notEqual(cloudSync.stableAccountDigest(stateA), cloudSync.stableAccountDigest(stateC));
  });

  it('migrates local Quiniela answers on first-ever login (remote === null) even with 0 picks', () => {
    const local = makeBaseAccount({
      quinielaBallot: {
        version: quinielaSolver.WEEKLY_BALLOT_VERSION,
        items: [
          { id: 'q-1', gameId: 'g-1', questionType: 'ht_ft', selectedOptionKey: 'hh' },
          { id: 'q-2', gameId: 'g-2', questionType: 'total_tds', selectedOptionKey: 'td_4' },
        ],
      },
    });

    const { merged, needsCloudWrite, migratedCount } = cloudSync.mergeLocalAndCloudState(local, null);
    assert.equal(needsCloudWrite, true);
    assert.equal(migratedCount, 2);
    assert.equal(merged.quinielaBallot.items.length, 2);
    assert.equal(merged.quinielaBallot.items[0].selectedOptionKey, 'hh');
    assert.equal(merged.quinielaBallot.items[1].selectedOptionKey, 'td_4');
  });

  it('migrates local Quiniela onto existing cloud account that predates quinielaBallot without losing cloud picks/bankroll', () => {
    const remote = makeBaseAccount({
      bankroll: { bankrollMxn: 25000, unitPct: 2, unitMode: 'pct' },
      trackedPicks: [
        {
          id: 'pick-cloud-1',
          game_id: 'nba_1',
          added_at: '2026-12-05T12:00:00Z',
          result: 'win',
        },
      ],
      quinielaBallot: { version: quinielaSolver.WEEKLY_BALLOT_VERSION, items: [] },
    });
    const local = makeBaseAccount({
      quinielaBallot: {
        version: quinielaSolver.WEEKLY_BALLOT_VERSION,
        items: [
          {
            id: 'q-1',
            gameId: 'nfl_1',
            questionType: 'winning_margin',
            cutoffs: { marginCuts: [3, 7], includeTie: true },
            selectedOptionKey: 'h3',
          },
        ],
      },
    });

    const { merged, needsCloudWrite, migratedCount } = cloudSync.mergeLocalAndCloudState(local, remote);
    assert.equal(needsCloudWrite, true);
    assert.equal(migratedCount, 1);
    assert.equal(merged.bankroll.bankrollMxn, 25000);
    assert.equal(merged.trackedPicks.length, 1);
    assert.equal(merged.quinielaBallot.items.length, 1);
    assert.equal(merged.quinielaBallot.items[0].selectedOptionKey, 'h3');
  });

  it('adopts cloud Quiniela cleanly on second device with empty local storage', () => {
    const remote = makeBaseAccount({
      quinielaBallot: {
        version: quinielaSolver.WEEKLY_BALLOT_VERSION,
        items: [{ id: 'q-1', gameId: 'nfl_1', questionType: 'first_score', selectedOptionKey: 'home_td' }],
      },
    });
    const local = makeBaseAccount();

    const { merged, needsCloudWrite, migratedCount } = cloudSync.mergeLocalAndCloudState(local, remote);
    assert.equal(needsCloudWrite, false);
    assert.equal(migratedCount, 0);
    assert.equal(merged.quinielaBallot.items.length, 1);
    assert.equal(merged.quinielaBallot.items[0].selectedOptionKey, 'home_td');
  });

  it('losslessly merges extra local questions and unanswered cloud slots without overwriting answered cloud slots', () => {
    const remote = makeBaseAccount({
      quinielaBallot: {
        version: quinielaSolver.WEEKLY_BALLOT_VERSION,
        items: [
          {
            id: 'q-1',
            gameId: 'nfl_1',
            questionType: 'winning_margin',
            cutoffs: { marginCuts: [3, 7], includeTie: true },
            selectedOptionKey: 'h2', // already answered in cloud -> keep h2
          },
          {
            id: 'q-2',
            gameId: 'nfl_2',
            questionType: 'ht_ft',
            // unanswered in cloud -> adopt local answer 'aa'
          },
          {
            id: 'q-3',
            gameId: 'nfl_3',
            questionType: 'total_tds',
            cutoffs: { tdBounds: [2, 7] },
            // unanswered in cloud, but local changed cutoffs -> do NOT adopt incompatible key
          },
        ],
      },
    });
    const local = makeBaseAccount({
      quinielaBallot: {
        version: quinielaSolver.WEEKLY_BALLOT_VERSION,
        items: [
          {
            id: 'q-1',
            gameId: 'nfl_1',
            questionType: 'winning_margin',
            cutoffs: { marginCuts: [3, 7], includeTie: true },
            selectedOptionKey: 'a1',
          },
          {
            id: 'q-2',
            gameId: 'nfl_2',
            questionType: 'ht_ft',
            selectedOptionKey: 'aa',
          },
          {
            id: 'q-3',
            gameId: 'nfl_3',
            questionType: 'total_tds',
            cutoffs: { tdBounds: [3, 8] },
            selectedOptionKey: 'td_7',
          },
          {
            id: 'q-extra-phone',
            gameId: 'nfl_4',
            questionType: 'highest_quarter',
            selectedOptionKey: 'q2',
          },
        ],
      },
    });

    const { merged, needsCloudWrite, migratedCount } = cloudSync.mergeLocalAndCloudState(local, remote);
    assert.equal(needsCloudWrite, true);
    assert.equal(migratedCount, 2); // q-2 answer + q-extra-phone
    assert.equal(merged.quinielaBallot.items.length, 4);
    assert.equal(merged.quinielaBallot.items[0].selectedOptionKey, 'h2');
    assert.equal(merged.quinielaBallot.items[1].selectedOptionKey, 'aa');
    assert.equal(merged.quinielaBallot.items[2].selectedOptionKey, undefined);
    assert.equal(merged.quinielaBallot.items[3].id, 'q-extra-phone');
    assert.equal(merged.quinielaBallot.items[3].selectedOptionKey, 'q2');
  });
});

describe('firestore.rules quinielaBallot schema contract', () => {
  it('allowlists optional quinielaBallot with strict map keys, version bounds, and 50-item cap', () => {
    const rules = readFileSync(path.join(repoRoot, 'firestore.rules'), 'utf8');
    assert.match(rules, /'quinielaBallot'/);
    assert.match(rules, /function isValidQuinielaBallot\(ballot\)/);
    assert.match(rules, /ballot\.keys\(\)\.hasOnly\(\['version', 'items'\]\)/);
    assert.match(rules, /ballot\.version\.size\(\) <= 64/);
    assert.match(rules, /isValidList\(ballot\.items, 50\)/);
    assert.match(rules, /\(!\('quinielaBallot' in data\) \|\| isValidQuinielaBallot\(data\.quinielaBallot\)\)/);
    // Must remain optional in hasRequiredFields so legacy docs stay valid
    const reqBlock = rules.match(/hasRequiredFields\(data,\s*\[([\s\S]*?)\]\)/);
    assert.ok(reqBlock);
    assert.equal(reqBlock[1].includes('quinielaBallot'), false);
  });
});

describe('Quiniela hygiene helpers & line-move badge', () => {
  it('filters out started games with commence_time <= nowMs', () => {
    const nowMs = Date.parse('2026-12-18T20:00:00Z');
    const games = [
      { game_id: 'past', commence_time: '2026-12-18T19:59:59Z' },
      { game_id: 'exact', commence_time: '2026-12-18T20:00:00Z' },
      { game_id: 'future', commence_time: '2026-12-18T20:00:01Z' },
    ];
    const upcoming = quinielaSolver.filterUpcomingQuinielaGames(games, nowMs);
    assert.deepEqual(
      upcoming.map((g) => g.game_id),
      ['future']
    );
  });

  it('builds default ballot directly from live games (up to 6) with no hardcoded stale slots', () => {
    const games = Array.from({ length: 8 }, (_, i) => ({
      game_id: `live_${i + 1}`,
      away_team: `Away ${i + 1}`,
      home_team: `Home ${i + 1}`,
      commence_time: '2026-12-20T18:00:00Z',
    }));
    const ballot = quinielaSolver.buildDefaultBallot(games);
    assert.equal(ballot.length, 6);
    assert.deepEqual(
      ballot.map((b) => b.gameId),
      ['live_1', 'live_2', 'live_3', 'live_4', 'live_5', 'live_6']
    );
    assert.deepEqual(
      ballot.map((b) => b.questionType),
      ['winning_margin', 'ht_ft', 'total_points', 'total_tds', 'first_score', 'total_fgs']
    );
    assert.equal(ballot.every((b) => b.cutoffs === undefined), true);
  });

  it('formats line-move notice for >= 3.0 pt moves and favorite flips only', () => {
    assert.equal(
      quinielaSolver.getQuinielaLineMoveNotice({ opening_home_spread: 1.5, market_home_spread: -4.5 }),
      'Línea movida -6.0 pts desde apertura · cambio de favorito'
    );
    assert.equal(
      quinielaSolver.getQuinielaLineMoveNotice({ opening_home_spread: -2.5, market_home_spread: -10.5 }),
      'Línea movida -8.0 pts desde apertura'
    );
    assert.equal(
      quinielaSolver.getQuinielaLineMoveNotice({ opening_home_spread: -0.5, market_home_spread: 0.5 }),
      'Línea movida +1.0 pts desde apertura · cambio de favorito'
    );
    assert.equal(
      quinielaSolver.getQuinielaLineMoveNotice({ opening_home_spread: -3.0, market_home_spread: -3.5 }),
      null
    );
    assert.equal(
      quinielaSolver.getQuinielaLineMoveNotice({ opening_home_spread: null, market_home_spread: -4.5 }),
      null
    );
  });

  it('keeps QUINIELA_TEMPLATES copy honest about active model features', () => {
    const allHelper = quinielaSolver.QUINIELA_TEMPLATES.map((t) => t.helperEs.toLowerCase()).join(' ');
    assert.equal(allHelper.includes('eficiencia ofensiva'), false);
    assert.equal(allHelper.includes('jugadas explosivas'), false);
    assert.equal(allHelper.includes('zona de anotación'), false);
    const htft = quinielaSolver.QUINIELA_TEMPLATES.find((t) => t.type === 'ht_ft');
    assert.equal(htft.helperEs.includes('~10%'), false);
    assert.equal(htft.helperEs.includes('~7.3%'), true);
  });
});
