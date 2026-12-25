import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
// Señales reales de producción (2026-12-25) recortadas a los campos que usa Parlay Lab.
const { signals } = JSON.parse(readFileSync(path.join(__dirname, 'fixtures/parlayLabSignals.json'), 'utf8'));
const NOW = Date.parse('2026-12-25T09:00:00Z');
const near = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg ?? ''} ${a} vs ${b}`);

let server;
let lab;
let lm;
before(async () => {
  server = await createServer({
    root: path.resolve(__dirname, '..'),
    configFile: false,
    logLevel: 'silent',
    server: { middlewareMode: true, hmr: false },
    appType: 'custom',
  });
  lab = await server.ssrLoadModule('/src/utils/parlayLab.ts');
  lm = await server.ssrLoadModule('/src/utils/lineModel.ts');
});
after(async () => server?.close());

const sig = (market, gameId) => signals.find((s) => s.market === market && s.game_id === gameId);
const leg = (market, gameId, key, line, dec = null) => {
  const s = sig(market, gameId);
  const side = s.sides.find((x) => x.key === key);
  return { id: `${market}${gameId}`, promo: false, model: lab.modelLegProb(s, side, line), market: lab.marketLegProb(s, side, line), dec };
};
const sure = (p, dec = null, promo = false) => {
  const prob = { win: p, loss: 1 - p, push: 0 };
  return { id: `p${p}`, promo, model: prob, market: prob, dec };
};
const draft = (gameId, market) => ({ kind: 'model', id: 'x', gameId, market, sideKey: 'over', line: 0, oddsRaw: '' });

describe('Parlay Lab', () => {
  it('lee cuotas americanas y decimales y rechaza lo ambiguo', () => {
    near(lab.parseDecimalOdds('+348'), 4.48, 1e-9);
    near(lab.parseDecimalOdds('−333'), 1.3003, 1e-4);
    near(lab.parseDecimalOdds('348'), 4.48, 1e-9);
    near(lab.parseDecimalOdds('4,48'), 4.48, 1e-9);
    near(lab.parseDecimalOdds('45.5'), 45.5, 1e-9);
    for (const bad of ['', '+50', '-99', '1', '0', 'abc', '+', '-1.5']) assert.equal(lab.parseDecimalOdds(bad), null, bad);
    assert.equal(lab.parseProbPct('99.5%'), 99.5);
    for (const bad of ['0', '100', 'x', '-5']) assert.equal(lab.parseProbPct(bad), null, bad);
  });

  it('la cuota mínima siempre paga al menos lo justo', () => {
    for (const dec of [1.2, 1.7519, 1.91, 2, 2.005, 3.9021, 4.15, 27.3]) {
      const am = lab.decimalToAmericanMin(dec);
      const back = lab.parseDecimalOdds(am > 0 ? `+${am}` : `${am}`);
      assert.ok(back >= dec - 1e-6, `${dec} → ${am} → ${back}`);
    }
  });

  it('en la línea principal, «modelo» es el backend y «mercado» es el precio sin comisión', () => {
    for (const s of signals) {
      for (const side of s.sides) {
        const other = s.sides.find((x) => x !== side);
        near(lab.modelLegProb(s, side, side.market_line).win * 100, side.cover_prob_pct, 1e-9, s.game_id);
        const p = lab.marketLegProb(s, side, side.market_line);
        near((100 * p.win) / (p.win + p.loss), lm.noVigFirstProbPct(side.odds, other.odds), 0.01, `${s.market} ${s.game_id} ${side.key}`);
      }
    }
  });

  it('en líneas alternas, los dos lados suman 1 y una línea más fácil nunca baja la probabilidad', () => {
    for (const s of signals.filter((x) => !lab.isLineLocked(x))) {
      const [a, b] = s.sides;
      let prev = null;
      for (let d = -6; d <= 6; d += 0.5) {
        const line = a.market_line + d;
        const opp = lm.oppositeLine(lm.isTotalsMarket(s.market), line);
        for (const fn of [lab.modelLegProb, lab.marketLegProb]) {
          near(fn(s, a, line).win + fn(s, b, opp).win + fn(s, a, line).push, 1, 0.002, `${s.game_id} ${line}`);
        }
        const win = lab.marketLegProb(s, a, line).win;
        if (prev !== null) assert.ok(a.key === 'over' ? win <= prev + 1e-9 : win >= prev - 1e-9);
        prev = win;
      }
    }
  });

  it('sin precio de un lado no inventa la probabilidad del mercado', () => {
    const s = structuredClone(sig('totals', 'nfl_an_291055'));
    s.sides[1].odds_missing = true;
    assert.equal(lab.marketLegProb(s, s.sides[0], 52.5), null);
  });

  it('parlay real de +348: EV+ solo por la promoción a -333', () => {
    const legs = [
      leg('totals', 'nfl_an_291054', 'over', 35.5),
      leg('spreads', 'nfl_an_291054', 'away', 10.5),
      leg('totals', 'nfl_an_291055', 'under', 66.5),
      leg('spreads', 'nba_an_295148', 'home', 6.5),
      leg('totals', 'nba_an_295149', 'under', 246.5),
      leg('totals', 'nfl_an_291061', 'under', 51.5),
      sure(0.995, lab.parseDecimalOdds('-333'), true),
    ];
    const r = lab.evaluateParlay(legs, 4.48);
    near(r.model.win, 0.255, 0.001);
    near(r.model.ev, 0.142, 0.002);
    near(r.model.ev, r.model.win * 4.48 - 1, 1e-9, 'sin push, EV = p·cuota − 1');
    near(r.model.fairDec, 1 / r.model.win, 1e-6);
    assert.equal(r.verdict, 'ev_plus');
    assert.ok(r.market.ev > 0 && r.market.ev < r.model.ev);
    assert.ok(r.stakeFraction > 0 && r.stakeFraction <= lab.PARLAY_KELLY_CAP);
    near(r.withoutPromo.dec, 3.445, 0.001);
    near(r.withoutPromo.modelEv, -0.117, 0.002);
    assert.ok(r.withoutPromo.marketEv < 0);
  });

  it('el veredicto exige modelo y mercado; sin eso no sugiere monto', () => {
    const mk = (m, k) => ({ id: 'a', promo: false, dec: null, model: { win: m, loss: 1 - m, push: 0 }, market: { win: k, loss: 1 - k, push: 0 } });
    const v = (m, k) => lab.evaluateParlay([mk(m, k), sure(0.5)], 4);
    assert.equal(v(0.55, 0.45).verdict, 'model_only');
    assert.equal(v(0.45, 0.55).verdict, 'market_only');
    assert.equal(v(0.45, 0.45).verdict, 'negative');
    assert.equal(v(0.55, 0.52).verdict, 'ev_plus');
    assert.equal(v(0.55, 0.45).stakeFraction, 0);
    assert.equal(v(0.9, 0.9).stakeFraction, lab.PARLAY_KELLY_CAP);
    assert.equal(lab.evaluateParlay([mk(0.5, 0.5)], 4), null);
    assert.equal(lab.evaluateParlay([mk(0.5, 0.5), sure(0.5)], null).verdict, null);
  });

  it('un push saca la pata del boleto (EV = Π(p·d + push) − 1)', () => {
    const push = { win: 0.45, loss: 0.45, push: 0.1 };
    const a = { id: 'a', promo: false, model: push, market: push, dec: 2 };
    const b = { ...sure(0.5), dec: 2 };
    near(lab.evaluateParlay([a, b], 4).model.ev, (0.45 * 2 + 0.1) * 0.5 * 2 - 1, 1e-6);
    // Justo: con d = 2 en ambas el EV es 0, así que la cuota justa es 4.
    near(lab.evaluateParlay([a, b], 4).model.fairDec, 4, 1e-6);
  });

  it('mismo partido: solo hándicap + total de NFL a juego completo', () => {
    const nfl = { game_id: 'g', sport: 'NFL' };
    const nba = { game_id: 'g', sport: 'NBA' };
    assert.equal(lab.legConflict([draft('g', 'spreads')], { ...nfl, market: 'totals' }), null);
    assert.ok(lab.legConflict([draft('g', 'spreads')], { ...nfl, market: 'moneyline' }));
    assert.ok(lab.legConflict([draft('g', 'totals')], { ...nfl, market: 'totals_1h' }));
    assert.ok(lab.legConflict([draft('g', 'totals')], { ...nfl, market: 'totals' }));
    assert.ok(lab.legConflict([draft('g', 'spreads')], { ...nba, market: 'totals' }));
    assert.equal(lab.legConflict([draft('otro', 'spreads')], { ...nba, market: 'totals' }), null);
  });

  it('armador: solo Pick/Valor con EV+ al precio real, uno por partido, el más probable primero', () => {
    const legs = lab.rankAutoLegs(signals, NOW);
    assert.deepEqual(legs.map((l) => l.id), ['nba_an_295149', 'nfl_an_291061']);
    // Las jugadas con EV+ pero veredicto SKIP (BUF–DEN under, MIN +5.5) no entran.
    assert.ok(legs.every((l) => l.signal.verdict !== 'SKIP' && lab.legEv(l.model, l.dec) > 0));
    const mk = (id, p, odds, extra = {}) => {
      const s = structuredClone(sig('totals', 'nba_an_295149'));
      const [a, b] = s.sides.find((x) => x.key === 'under') === s.sides[0] ? s.sides : [s.sides[1], s.sides[0]];
      a.cover_prob_pct = p;
      b.cover_prob_pct = 100 - p;
      a.odds = odds;
      return { ...s, game_id: id, ...extra };
    };
    const pool = [
      mk('a', 40, 180),
      mk('b', 60, -120),
      mk('b', 70, -150, { market: 'totals_1h' }),
      mk('c', 55, -110),
      mk('d', 58, -115),
      mk('e', 80, -500),
      mk('f', 90, -110, { injury_shock: true }),
      mk('g', 90, -110, { commence_time: '2026-12-29T12:00:00+00:00' }),
      mk('h', 90, -110, { verdict: 'SKIP' }),
    ];
    const ranked = lab.rankAutoLegs(pool, NOW);
    assert.deepEqual(ranked.map((l) => l.id), ['b', 'd', 'c', 'a']);
    near(ranked[0].model.win, 0.7, 1e-9, 'se queda con la más probable del partido');
    let prev = 1;
    for (const n of lab.AUTO_SIZES) {
      const combo = ranked.slice(0, n);
      const res = lab.evaluateParlay(combo, combo.reduce((acc, l) => acc * l.dec, 1));
      assert.ok(res.model.ev > 0, `${n} patas EV+`);
      assert.ok(res.model.win < prev);
      prev = res.model.win;
    }
  });
});
