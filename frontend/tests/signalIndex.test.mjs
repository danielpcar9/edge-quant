import assert from 'node:assert/strict';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, '..');

let viteServer;
let mod;

before(async () => {
  process.env.TZ = 'UTC';
  viteServer = await createServer({
    root: frontendRoot,
    configFile: false,
    logLevel: 'silent',
    server: { middlewareMode: true, hmr: false },
    appType: 'custom',
  });
  mod = await viteServer.ssrLoadModule('/src/utils/signalIndex.ts');
});

after(async () => {
  await viteServer?.close();
});

const rows = [
  ['g1', '2026-12-20T18:00:00Z', 'NFL', 'moneyline', 'P'],
  ['g1', '2026-12-20T18:00:00Z', 'NFL', 'spreads', 'S'],
  ['g2', '2026-12-20T20:00:00Z', 'NBA', 'spreads', 'M'],
  ['g3', '2026-12-21T20:00:00Z', 'NBA', 'spreads', 'S'],
  ['g1', '2026-12-20T18:00:00Z', 'NFL', 'spreads_1h', 'P'],
];
const meta = { signal_index: { version: 1, rows } };
const base = { marketFilter: 'spreads', effectivePeriod: 'full', sportFilter: 'ALL', daySelection: 'auto' };

describe('signal index (meta.json, opción A de F3)', () => {
  it('rejects malformed or unknown-version indexes', () => {
    assert.equal(mod.parseSignalIndex(null), null);
    assert.equal(mod.parseSignalIndex({ signal_index: { version: 2, rows } }), null);
    assert.equal(mod.parseSignalIndex({ signal_index: { version: 1, rows: [['x']] } }), null);
    assert.equal(mod.parseSignalIndex(meta).rows.length, 5);
  });

  it('matches the App pool: today, full game, all markets, Pick/Valor only', () => {
    const s = mod.summarizeTopFiveFromIndex(mod.parseSignalIndex(meta), {
      ...base,
      nowMs: Date.parse('2026-12-20T12:00:00Z'),
    });
    assert.deepEqual(s, { activeDayKey: '2026-12-20', totalGames: 2, actionable: 2 });
  });

  it('knows the Top 5 is empty without the market files', () => {
    const s = mod.summarizeTopFiveFromIndex(mod.parseSignalIndex(meta), {
      ...base,
      nowMs: Date.parse('2026-12-21T12:00:00Z'),
    });
    assert.deepEqual(s, { activeDayKey: '2026-12-21', totalGames: 1, actionable: 0 });
  });

  it('falls back to all days when the market has no game today, and filters sport and 1H', () => {
    const idx = mod.parseSignalIndex(meta);
    const noToday = mod.summarizeTopFiveFromIndex(idx, { ...base, nowMs: Date.parse('2026-12-25T12:00:00Z') });
    assert.equal(noToday.activeDayKey, null);
    assert.equal(noToday.actionable, 2);
    const nba = mod.summarizeTopFiveFromIndex(idx, {
      ...base,
      sportFilter: 'NBA',
      nowMs: Date.parse('2026-12-20T12:00:00Z'),
    });
    assert.deepEqual(nba, { activeDayKey: '2026-12-20', totalGames: 1, actionable: 1 });
    const firstHalf = mod.summarizeTopFiveFromIndex(idx, {
      ...base,
      marketFilter: 'spreads_1h',
      effectivePeriod: '1h',
      nowMs: Date.parse('2026-12-20T12:00:00Z'),
    });
    assert.deepEqual(firstHalf, { activeDayKey: '2026-12-20', totalGames: 1, actionable: 1 });
  });
});
