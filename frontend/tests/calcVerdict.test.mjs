import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, '..');
// Live production Moneyline sides with the API's own no-vig market_prob / edge_pts.
const mlFixture = JSON.parse(readFileSync(path.join(__dirname, 'fixtures/calcMlNoVig.json'), 'utf8'));

let viteServer;
let cv;

before(async () => {
  viteServer = await createServer({
    root: frontendRoot,
    configFile: false,
    logLevel: 'silent',
    server: { middlewareMode: true, hmr: false },
    appType: 'custom',
  });
  cv = await viteServer.ssrLoadModule('/src/utils/calcVerdict.ts');
});

after(async () => {
  await viteServer?.close();
});

const impliedPct = (o) => (o < 0 ? (-o / (-o + 100)) * 100 : (100 / (o + 100)) * 100);

const base = {
  sport: 'NBA',
  isTotals: false,
  isFirstHalf: false,
  isMoneyline: false,
  isNhlPuckLine: false,
  calcKey: 'home',
  edge: 3.0,
  edgeMin: 2.0,
  tier2EdgeMin: 4.0,
  sharp: false,
  rlm: false,
  evPct: 5,
  rawQuarterKelly: 0.9,
  injuryShock: false,
  oppHasMarketSignal: false,
  lineMove: 0,
  marketAgainst: false,
  mlMarketAgainst: null,
};

describe('Calc. MX no-vig edge parity with the API', () => {
  it('fixture is not empty (never passes on 0 rows)', () => {
    assert.ok(mlFixture.rows.length >= 10, `only ${mlFixture.rows.length} rows`);
  });

  it('at the market price, the no-vig implied prob and edge equal the API market_prob / edge_pts', () => {
    let checked = 0;
    for (const r of mlFixture.rows) {
      const nv = cv.noVigImpliedPct(impliedPct(r.odds), r.odds, r.opp_odds);
      assert.ok(Math.abs(Math.round(nv * 10) / 10 - r.market_prob) <= 0.1 + 1e-9, `${r.game_id} ${r.key}: ${nv} vs ${r.market_prob}`);
      const edge = Math.round((r.cover_prob_pct - Math.round(nv * 10) / 10) * 10) / 10;
      assert.ok(Math.abs(edge - r.edge_pts) <= 0.1 + 1e-9, `${r.game_id} ${r.key}: edge ${edge} vs ${r.edge_pts}`);
      checked += 1;
    }
    assert.ok(checked >= 10);
  });

  it('a vigged implied prob understates the edge by about half the hold', () => {
    const nv = cv.noVigImpliedPct(impliedPct(-110), -110, -110);
    assert.ok(Math.abs(nv - 50) < 1e-9);
  });
});

describe('Calc. MX verdict rules match the API guards', () => {
  it('fair-only 1/3 is SKIP for NFL/NHL sides and NBA totals, allowed for NBA sides and NFL/NHL totals', () => {
    const fairOnly = { ...base, edge: 5.0 };
    assert.equal(cv.calcMxVerdict({ ...fairOnly, sport: 'NBA' }).verdict, 'Solo modelo');
    for (const sport of ['NFL', 'NHL']) {
      const r = cv.calcMxVerdict({ ...fairOnly, sport });
      assert.equal(r.verdict, 'Skip');
      assert.match(r.skipReason, /confirmación de mercado/);
      assert.equal(cv.calcMxVerdict({ ...fairOnly, sport, isMoneyline: true }).verdict, 'Skip');
      assert.equal(cv.calcMxVerdict({ ...fairOnly, sport, isFirstHalf: true }).verdict, 'Skip');
      assert.equal(cv.calcMxVerdict({ ...fairOnly, sport, isTotals: true, calcKey: 'over' }).verdict, 'Solo modelo');
    }
    const nbaTot = cv.calcMxVerdict({ ...fairOnly, isTotals: true, calcKey: 'over' });
    assert.equal(nbaTot.verdict, 'Skip');
    assert.match(nbaTot.skipReason, /totales NBA/);
    assert.equal(cv.calcMxVerdict({ ...fairOnly, isTotals: true, isFirstHalf: true, calcKey: 'over' }).verdict, 'Skip');
    // 2/3 with market confirmation is never blocked by the fair-only rule
    assert.equal(cv.calcMxVerdict({ ...fairOnly, sport: 'NFL', sharp: true }).verdict, 'Pick');
  });

  it('2/3 market-only (sharp + rlm, fair off) returns «Solo mercado» with stake 0.5', () => {
    const mktOnly = cv.calcMxVerdict({ ...base, edge: 0.5, sharp: true, rlm: true, evPct: -10 });
    assert.equal(mktOnly.verdict, 'Solo mercado');
    assert.equal(mktOnly.stake, 0.5);
    assert.equal(cv.calcMxVerdict({ ...base, edge: 3.0, sharp: true, rlm: false, evPct: 5 }).verdict, 'Pick');
  });

  it('sp_adverse_crash: full-game NFL/NBA spread moved >= 1.5 against without RLM needs 3/3', () => {
    const twoOfThree = { ...base, sharp: true, lineMove: 1.5 };
    assert.equal(cv.calcMxVerdict(twoOfThree).verdict, 'Skip');
    assert.equal(cv.calcMxVerdict({ ...twoOfThree, calcKey: 'away' }).verdict, 'Pick');
    assert.equal(cv.calcMxVerdict({ ...twoOfThree, lineMove: 1.4 }).verdict, 'Pick');
    assert.equal(cv.calcMxVerdict({ ...twoOfThree, isFirstHalf: true }).verdict, 'Pick');
    assert.equal(cv.calcMxVerdict({ ...twoOfThree, sport: 'NHL', isNhlPuckLine: true }).verdict, 'Pick');
    assert.equal(cv.calcMxVerdict({ ...twoOfThree, rlm: true }).verdict, 'Pick');
  });

  it('Moneyline: the API cross-market market_against blocks any score without RLM', () => {
    const ml = { ...base, isMoneyline: true, sharp: true, edge: 4.0, edgeMin: 3.0, mlMarketAgainst: true };
    assert.equal(cv.calcMxVerdict(ml).verdict, 'Skip');
    assert.equal(cv.calcMxVerdict({ ...ml, rlm: true }).verdict, 'Pick');
    assert.equal(cv.calcMxVerdict({ ...ml, mlMarketAgainst: false }).verdict, 'Pick');
  });

  it('a stale consensus line forces SKIP with its own reason, never the injury text', () => {
    const r = cv.calcMxVerdict({ ...base, sharp: true, rlm: true, staleConsensus: true });
    assert.equal(r.verdict, 'Skip');
    assert.equal(r.stake, 0);
    assert.match(r.skipReason, /línea en movimiento/i);
    assert.doesNotMatch(r.skipReason, /lesión/);
  });

  it('injury shock and opposing market signals force SKIP', () => {
    assert.equal(cv.calcMxVerdict({ ...base, sharp: true, rlm: true, injuryShock: true }).verdict, 'Skip');
    assert.equal(cv.calcMxVerdict({ ...base, sharp: true, oppHasMarketSignal: true }).verdict, 'Skip');
  });
});
