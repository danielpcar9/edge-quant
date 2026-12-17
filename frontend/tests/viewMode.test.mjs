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
let vm;

before(async () => {
  viteServer = await createServer({
    root: frontendRoot,
    configFile: false,
    logLevel: 'silent',
    server: { middlewareMode: true, hmr: false },
    appType: 'custom',
  });
  vm = await viteServer.ssrLoadModule('/src/utils/viewMode.ts');
});

after(async () => {
  await viteServer?.close();
});

function memStorage(init = {}) {
  const map = new Map(Object.entries(init));
  return {
    map,
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => map.set(k, String(v)),
  };
}

const base = {
  sport: 'NBA',
  market: 'moneyline',
  verdict: 'PICK',
  home_team: 'Los Angeles Lakers',
  away_team: 'Phoenix Suns',
  recommended_team: 'Phoenix Suns',
  side_key: 'away',
  side_market_line: 0,
  side_odds: -150,
  cover_prob_pct: 67.6,
  push_prob_pct: 0,
  ev_pct: 4.2,
  confluence_pillars: { fair_line: true, rlm: false, sharp_money: true },
};

describe('resolveInitialViewMode', () => {
  it('new visitor (no edge_quant_* keys) defaults to Simple and persists it', () => {
    const st = memStorage();
    assert.equal(vm.resolveInitialViewMode(st), 'simple');
    assert.equal(st.map.get(vm.VIEW_MODE_STORAGE_KEY), 'simple');
  });

  for (const key of [
    'edge_quant_theme',
    'edge_quant_tracked_picks_v2',
    'edge_quant_bankroll_v2',
    'edge_quant_ladder_v1',
    'edge_quant_quiniela_ballot_v1',
  ]) {
    it(`existing user with ${key} keeps PRO`, () => {
      const st = memStorage({ [key]: 'x' });
      assert.equal(vm.resolveInitialViewMode(st), 'pro');
      assert.equal(st.map.get(vm.VIEW_MODE_STORAGE_KEY), 'pro');
    });
  }

  it('stored choice wins over the heuristic, invalid values are ignored', () => {
    assert.equal(vm.resolveInitialViewMode(memStorage({ edge_quant_theme: 'dark', [vm.VIEW_MODE_STORAGE_KEY]: 'simple' })), 'simple');
    assert.equal(vm.resolveInitialViewMode(memStorage({ [vm.VIEW_MODE_STORAGE_KEY]: 'pro' })), 'pro');
    assert.equal(vm.resolveInitialViewMode(memStorage({ [vm.VIEW_MODE_STORAGE_KEY]: 'PRO!' })), 'simple');
    assert.equal(vm.normalizeViewMode('ultra'), null);
  });

  it('storage that throws falls back to Simple without crashing', () => {
    const broken = { getItem: () => { throw new Error('denied'); }, setItem: () => {} };
    assert.equal(vm.resolveInitialViewMode(broken), 'simple');
    assert.equal(vm.resolveInitialViewMode(null), 'simple');
  });
});

describe('buildSimplePick: same data as PRO, plain language, round numbers', () => {
  it('moneyline PICK → «Ganador», away/home roles, rounded probabilities', () => {
    const p = vm.buildSimplePick(base);
    assert.equal(p.marketLabel, 'Ganador');
    assert.equal(p.pickText, 'Ganador: SUNS');
    assert.equal(p.isPick, true);
    assert.equal(p.pct, 68);
    assert.equal(p.odds, '−150');
    assert.deepEqual(
      p.sides.map((s) => [s.name, s.role, s.pct, s.recommended]),
      [
        ['SUNS', 'Visitante', 68, true],
        ['LAKERS', 'Local', 32, false],
      ]
    );
  });

  it('plain note: negative value is disclosed, underdog value is explained, none otherwise', () => {
    assert.equal(vm.buildSimplePick(base).note, null);
    assert.match(vm.buildSimplePick({ ...base, ev_pct: -2.67, cover_prob_pct: 42.5, side_odds: 129 }).note, /no compensa/);
    assert.match(vm.buildSimplePick({ ...base, ev_pct: 3.1, cover_prob_pct: 45, side_odds: 140 }).note, /menos de la mitad/);
  });

  it('MAYBE never becomes a PICK', () => {
    const p = vm.buildSimplePick({ ...base, verdict: 'MAYBE' });
    assert.equal(p.isPick, false);
    assert.equal(p.tone, 'fair');
    assert.equal(vm.SIMPLE_TONE_LABEL[p.tone], 'Valor justo, sin ventaja clara');
  });

  it('2/3 market-only (RLM + Sharp, fair off) is «Movimiento de mercado», never a model PICK', () => {
    const marketOnly = { ...base, verdict: 'PICK', confluence_pillars: { fair_line: false, rlm: true, sharp_money: true } };
    assert.equal(vm.isMarketOnlySignal(marketOnly), true);
    const p = vm.buildSimplePick({ ...marketOnly, ev_pct: -3.1, cover_prob_pct: 44 });
    assert.equal(p.isPick, false);
    assert.equal(p.tone, 'market');
    assert.equal(vm.SIMPLE_TONE_LABEL[p.tone], 'Movimiento de mercado');
    assert.match(p.note, /dinero fuerte se movió a este lado, pero el modelo no lo confirma/);
    // Model pillar on (3/3 or fair + one market pillar) stays a PICK; SKIP is never market-only
    for (const pillars of [
      { fair_line: true, rlm: true, sharp_money: true },
      { fair_line: true, rlm: true, sharp_money: false },
    ]) {
      const q = vm.buildSimplePick({ ...base, confluence_pillars: pillars });
      assert.equal(q.tone, 'pick');
      assert.equal(q.isPick, true);
    }
    assert.equal(vm.isMarketOnlySignal({ ...marketOnly, verdict: 'SKIP' }), false);
    assert.equal(vm.isMarketOnlySignal({ ...marketOnly, confluence_pillars: { fair_line: false, rlm: true, sharp_money: false } }), false);
  });

  it('spread → «Hándicap» with each side line and push share', () => {
    const p = vm.buildSimplePick({
      ...base,
      market: 'spreads',
      side_key: 'home',
      recommended_team: 'Los Angeles Lakers',
      side_market_line: -4.5,
      side_odds: -110,
      cover_prob_pct: 55.4,
      push_prob_pct: 0,
    });
    assert.equal(p.marketLabel, 'Hándicap');
    assert.equal(p.pickText, 'Hándicap: LAKERS −4.5');
    assert.deepEqual(p.sides.map((s) => s.line), ['+4.5', '−4.5']);
    assert.deepEqual(p.sides.map((s) => s.pct), [45, 55]);
  });

  it('NFL spread with push reports the push separately', () => {
    const p = vm.buildSimplePick({
      ...base,
      sport: 'NFL',
      market: 'spreads',
      side_market_line: 3,
      cover_prob_pct: 52.2,
      push_prob_pct: 9.3,
    });
    assert.equal(p.pushPct, 9);
    assert.equal(p.sides[0].pct + p.sides[1].pct + p.pushPct, 100);
  });

  it('totals → «Más/Menos puntos», NHL in goles, 1H labelled', () => {
    const t = vm.buildSimplePick({ ...base, market: 'totals', side_key: 'over', side_market_line: 224.5, cover_prob_pct: 57.4 });
    assert.equal(t.marketLabel, 'Más/Menos puntos');
    assert.equal(t.pickText, 'Más de 224.5 puntos');
    assert.deepEqual(t.sides.map((s) => [s.name, s.role, s.pct]), [['Más de 224.5', null, 57], ['Menos de 224.5', null, 43]]);
    const n = vm.buildSimplePick({ ...base, sport: 'NHL', market: 'totals', side_key: 'under', side_market_line: 6.5 });
    assert.equal(n.pickText, 'Menos de 6.5 goles');
    const h = vm.buildSimplePick({ ...base, market: 'totals_1h', side_key: 'over', side_market_line: 112.5 });
    assert.equal(h.marketLabel, 'Más/Menos puntos · 1ª mitad');
  });

  it('no jargon in the Simple strings', () => {
    const texts = [];
    for (const market of ['moneyline', 'spreads', 'totals', 'spreads_1h', 'totals_1h']) {
      const p = vm.buildSimplePick({ ...base, market, side_market_line: market.startsWith('totals') ? 220.5 : -2.5, side_key: market.startsWith('totals') ? 'over' : 'away' });
      texts.push(p.marketLabel, p.pickText, ...p.sides.map((s) => s.name));
    }
    const joined = texts.join(' | ');
    for (const word of ['CLV', 'EV', 'vig', 'implícit', 'confluencia', 'Over', 'Under', 'ML', 'spread', 'simulaci']) {
      assert.equal(joined.includes(word), false, `${word} in ${joined}`);
    }
  });
});

describe('Simple view & Firestore contract', () => {
  it('SimpleView copy keeps the responsible notice and never claims fixed simulations', () => {
    const src = readFileSync(path.join(frontendRoot, 'src/components/SimpleView.tsx'), 'utf8');
    assert.match(src, /no garantizan ganancias/);
    assert.match(src, /SIMPLE_TONE_LABEL\[pick\.tone\]/);
    const vmSrc = readFileSync(path.join(frontendRoot, 'src/utils/viewMode.ts'), 'utf8');
    assert.match(vmSrc, /Valor justo, sin ventaja clara/);
    assert.match(vmSrc, /Movimiento de mercado/);
    assert.doesNotMatch(src, /10,000|10\.000|simulaci/i);
    assert.doesNotMatch(src, /\bdark:|text-xs|text-sm\b/);
    const detail = readFileSync(path.join(frontendRoot, 'src/components/SignalDetailsPanel.tsx'), 'utf8');
    assert.doesNotMatch(detail, /Simulado 10,000 veces/);
  });

  it('rules allowlist optional viewMode with a strict enum and keep it out of required fields', () => {
    const rules = readFileSync(path.join(repoRoot, 'firestore.rules'), 'utf8');
    assert.match(rules, /'viewMode',/);
    assert.match(rules, /\(!\('viewMode' in data\) \|\| data\.viewMode in \['simple', 'pro'\]\)/);
    const reqBlock = rules.match(/hasRequiredFields\(data,\s*\[([\s\S]*?)\]\)/);
    assert.ok(reqBlock);
    assert.equal(reqBlock[1].includes('viewMode'), false);
  });

  it('account writes preserve viewMode (mergeFields) and viewMode stays out of the account digest', () => {
    const src = readFileSync(path.join(frontendRoot, 'src/utils/cloudSync.ts'), 'utf8');
    assert.match(src, /mergeFields: Object\.keys\(payload\)/);
    const digestFn = src.match(/export function stableAccountDigest[\s\S]*?\n}\n/);
    assert.ok(digestFn);
    assert.equal(digestFn[0].includes('viewMode'), false);
  });
});
