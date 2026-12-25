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
  it('moneyline PICK → «Gana Suns», rounded probability and the exact line to clear', () => {
    const p = vm.buildSimplePick(base);
    assert.equal(p.marketLabel, 'Ganador');
    assert.equal(p.pickText, 'Gana Suns');
    assert.equal(p.isPick, true);
    assert.equal(p.pct, 68);
    assert.equal(p.odds, '−150');
    assert.ok(Math.abs(p.needPct - 60) < 1e-9);
  });

  it('plain note: negative value is disclosed, underdog value is explained, none otherwise', () => {
    assert.equal(vm.buildSimplePick(base).note, null);
    assert.match(vm.buildSimplePick({ ...base, ev_pct: -2.67, cover_prob_pct: 42.5, side_odds: 129 }).note, /no compensa/);
    assert.match(vm.buildSimplePick({ ...base, ev_pct: 3.1, cover_prob_pct: 45, side_odds: 140 }).note, /menos de la mitad/);
  });

  it('the injury check the API asks for is never lost', () => {
    const p = vm.buildSimplePick({ ...base, verdict_reason: 'Confluencia completa 3/3 (+8.2% EV) — confirmar alineación por lesión antes de entrar (1.0u)' });
    assert.equal(p.note, 'Confirma la alineación antes de entrar.');
    const q = vm.buildSimplePick({ ...base, verdict_reason: '2 de 3 pilares (+3.0% EV, falta RLM) · Revisar lesión antes de entrar (0.75u)' });
    assert.match(q.note, /Confirma la alineación/);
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

  it('spread → «Hándicap» with the side line', () => {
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
    assert.equal(p.pickText, 'Lakers −4.5');
  });

  it('NFL spread with push: reported apart and discounted from the line (EV sign parity)', () => {
    const p = vm.buildSimplePick({
      ...base,
      sport: 'NFL',
      market: 'spreads',
      side_market_line: 3,
      cover_prob_pct: 52.2,
      push_prob_pct: 9.3,
    });
    assert.equal(p.pushPct, 9);
    // −150: hay que ganar 0.6 de las veces en que no hay empate
    assert.ok(Math.abs(p.needPct - 0.6 * (100 - 9.3)) < 1e-9);
    for (const cover of [40, 54.3, 54.5, 60]) {
      const ev = cover * (100 / 150) - (100 - 9.3 - cover);
      assert.equal(cover > p.needPct, ev > 0);
    }
  });

  it('totals → «Total de puntos», NHL in goles, 1H labelled', () => {
    const t = vm.buildSimplePick({ ...base, market: 'totals', side_key: 'over', side_market_line: 224.5, cover_prob_pct: 57.4 });
    assert.equal(t.marketLabel, 'Total de puntos');
    assert.equal(t.pickText, 'Más de 224.5');
    const n = vm.buildSimplePick({ ...base, sport: 'NHL', market: 'totals', side_key: 'under', side_market_line: 6.5 });
    assert.equal(n.pickText, 'Menos de 6.5');
    assert.equal(n.marketLabel, 'Total de goles');
    const h = vm.buildSimplePick({ ...base, market: 'totals_1h', side_key: 'over', side_market_line: 112.5 });
    assert.equal(h.marketLabel, 'Total de puntos · 1ª mitad');
  });

  it('no jargon in the Simple strings', () => {
    const texts = [];
    for (const market of ['moneyline', 'spreads', 'totals', 'spreads_1h', 'totals_1h']) {
      const p = vm.buildSimplePick({ ...base, market, side_market_line: market.startsWith('totals') ? 220.5 : -2.5, side_key: market.startsWith('totals') ? 'over' : 'away' });
      texts.push(p.marketLabel, p.pickText);
    }
    const joined = texts.join(' | ');
    for (const word of ['CLV', 'EV', 'vig', 'implícit', 'confluencia', 'Over', 'Under', 'ML', 'spread', 'simulaci']) {
      assert.equal(joined.includes(word), false, `${word} in ${joined}`);
    }
  });
});

describe('Simple view: one card per game, discarded plays with their real reason', () => {
  const skip = { ...base, verdict: 'SKIP', cover_prob_pct: 65, verdict_reason: 'Sin confluencia suficiente o ventaja demasiado pequeña' };

  it('groups by game without dropping, adding or reordering the Top 5', () => {
    const top = [
      { ...base, game_id: 'b', market: 'totals' },
      { ...base, game_id: 'a', market: 'spreads', verdict: 'MAYBE' },
      { ...base, game_id: 'b', market: 'moneyline' },
    ];
    const pool = [
      ...top,
      { ...skip, game_id: 'b', market: 'spreads_1h' },
      { ...base, game_id: 'b', market: 'totals_1h', injury_shock: true },
      { ...base, game_id: 'a', market: 'totals_1h' },
      { ...skip, game_id: 'c', market: 'totals' },
    ];
    const games = vm.groupSimpleGames(top, pool);
    assert.deepEqual(games.map((g) => g.id), ['b', 'a']);
    assert.deepEqual(games[0].plays, [top[0], top[2]]);
    assert.deepEqual(games[0].skips.map((s) => s.market), ['spreads_1h', 'totals_1h']);
    assert.equal(games[0].more, 0);
    // Una jugada válida fuera del filtro se avisa; nunca sale como «no vale la pena».
    assert.deepEqual([games[1].skips.length, games[1].more], [0, 1]);
    assert.deepEqual(vm.groupSimpleGames([], pool), []);
  });

  it('clearing the line is not enough: each SKIP says why', () => {
    const why = (o) => vm.simpleSkipReason({ ...skip, ...o });
    assert.deepEqual(why({ cover_prob_pct: 59.9 }), { text: 'No llega a la raya', bar: true });
    assert.deepEqual(why({}), { text: 'Ventaja muy chica', bar: true });
    assert.equal(why({ verdict_reason: 'Conflicto: RLM a favor de Lakers' }).text, 'El mercado va al otro lado');
    for (const v of [
      'NFL requiere confirmación de mercado (RLM o Sharp Money): señal solo-modelo 1/3 → Pasar',
      'Totales NBA requieren confirmación de mercado (RLM o Sharp Money)',
    ]) {
      assert.equal(why({ verdict_reason: v }).text, 'El mercado no lo confirma');
    }
    assert.match(why({ injury_shock: true }).text, /quizá por una lesión/);
    assert.match(why({ stale_consensus: true }).text, /moviendo la línea/);
    // Sin precio o sin modelo no se dibuja barra.
    assert.equal(why({ odds_missing: true }).bar, false);
    assert.equal(why({ verdict_reason: "Sin rating/fair disponible del modelo (no se asume pick'em 50/50) · Pasar" }).bar, false);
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
