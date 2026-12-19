import assert from 'node:assert/strict';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, '..');

let viteServer;
let summary;

before(async () => {
  viteServer = await createServer({
    root: frontendRoot,
    configFile: false,
    logLevel: 'silent',
    server: { middlewareMode: true, hmr: false },
    appType: 'custom',
  });
  summary = await viteServer.ssrLoadModule('/src/utils/signalSummary.ts');
});

after(async () => {
  await viteServer?.close();
});

const implied = (o) => (o > 0 ? 100 / (o + 100) : -o / (-o + 100));
function snap(book, homeOdds, awayOdds) {
  const h = implied(homeOdds);
  const a = implied(awayOdds);
  return {
    timestamp: '2026-12-19T05:31:11+00:00',
    bookmaker: book,
    home_line: (100 * h) / (h + a),
    home_odds: homeOdds,
    away_line: (100 * a) / (h + a),
    away_odds: awayOdds,
    is_opening: false,
    is_closing: false,
  };
}

function history(byBook) {
  return {
    game: { game_id: 'g', sport: 'NHL', home_team: 'H', away_team: 'A', commence_time: '', status: 'scheduled' },
    primary_bookmaker: 'consensus',
    fair_home_spread: null,
    fair_total: null,
    fair_components: {},
    opening_home_line: null,
    current_home_line: null,
    closing_home_line: null,
    history: [],
    by_bookmaker: Object.fromEntries(byBook.map((s) => [s.bookmaker, [s]])),
  };
}

function mlSignal(sideKey, sideProb) {
  return { market: 'moneyline', sport: 'NHL', side_key: sideKey, side_market_line: sideProb };
}

describe('Mejor precio — Moneyline flip tolerance', () => {
  it('drops the real BetMGM flips (MTL@MIN 15 pp, UTA@EDM 4.6 pp) and keeps the honest books', () => {
    // MTL @ MIN, signal on the away dog: consensus -152/+130, BetMGM flipped +125/-155 (shown as best +125 before the fix)
    const cons = snap('consensus', -152, 130);
    const h1 = history([cons, snap('betmgm', 125, -155), snap('draftkings', -155, 130), snap('fanduel', -154, 128)]);
    const r1 = summary.extractBookQuotes(h1, mlSignal('away', cons.away_line));
    assert.deepEqual(r1.quotes.map((q) => q.book).sort(), ['consensus', 'draftkings', 'fanduel']);
    assert.equal(r1.bestBook.book, 'draftkings');
    assert.equal(r1.bestBook.odds, 130);

    // UTA @ EDM home favourite: consensus -120/+105, BetMGM flipped +100/-120 (only 4.6 pp away: 40 pp let it through)
    const cons2 = snap('consensus', -120, 105);
    const h2 = history([cons2, snap('betmgm', 100, -120), snap('draftkings', -125, 105)]);
    const r2 = summary.extractBookQuotes(h2, mlSignal('home', cons2.home_line));
    assert.ok(!r2.quotes.some((q) => q.book === 'betmgm'));
    assert.equal(r2.bestBook.book, 'draftkings');
  });

  it('keeps a near pick’em book on the other side of 50% and an 8.6 pp same-side gap', () => {
    assert.equal(summary.isSuspectMoneylineQuote(50.0, 51.9), false); // -110/-110 vs -114/-106
    assert.equal(summary.isSuspectMoneylineQuote(60 - 8.6, 60), false);
    assert.equal(summary.isSuspectMoneylineQuote(60 - 10.5, 60), true); // beyond 10 pp tolerance
    assert.equal(summary.ML_QUOTE_MAX_DEVIATION_PP, 10);
  });
});
