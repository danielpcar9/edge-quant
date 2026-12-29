import assert from 'node:assert/strict';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, '..');

let viteServer;
let charts;

before(async () => {
  viteServer = await createServer({
    root: frontendRoot,
    configFile: false,
    logLevel: 'silent',
    server: { middlewareMode: true, hmr: false },
    appType: 'custom',
  });
  charts = await viteServer.ssrLoadModule('/src/utils/topFiveCharts.ts');
});

after(async () => {
  await viteServer?.close();
});

describe('topFiveCharts: geometría y accesibilidad', () => {
  it('Prob chart calcula brecha positiva, negativa, neutral y mención de empate', () => {
    const pos = charts.computeProbChartGeometry({
      modelProbPct: 59.1,
      equilibriumProbPct: 51.7,
      gapPp: 7.4,
      pushProbPct: 0,
    });
    assert.equal(pos.tone, 'positive');
    assert.ok(pos.baseWidthPct > 50 && pos.gapWidthPct > 7);
    assert.match(pos.srText, /59\.1%/);
    assert.match(pos.srText, /51\.7%/);
    assert.match(pos.srText, /ventaja a favor del modelo/);

    const negWithPush = charts.computeProbChartGeometry({
      modelProbPct: 45.7,
      equilibriumProbPct: 53.3,
      gapPp: -7.6,
      pushProbPct: 3.2,
    });
    assert.equal(negWithPush.tone, 'negative');
    assert.match(negWithPush.srText, /por debajo del equilibrio/);
    assert.match(negWithPush.srText, /3\.2% de empate/);

    const neutral = charts.computeProbChartGeometry({
      modelProbPct: 50.0,
      equilibriumProbPct: 50.0,
      gapPp: 0.0,
    });
    assert.equal(neutral.tone, 'neutral');
    assert.equal(neutral.gapWidthPct, 0);
  });

  it('Value chart centra en 0% y acota valores extremos sin depender del color', () => {
    const pos = charts.computeValueChartGeometry({ evPct: 19.6, bookmaker: 'consensus' });
    assert.equal(pos.direction, 'positive');
    assert.equal(pos.capped, false);
    assert.equal(pos.barLeftPct, 50);
    assert.ok(pos.barWidthPct > 39 && pos.barWidthPct < 40);
    assert.match(pos.srText, /\+19\.6%/);

    const over = charts.computeValueChartGeometry({ evPct: 38.0, bookmaker: 'consensus' });
    assert.equal(over.capped, true);
    assert.equal(over.barWidthPct, 50);
    assert.match(over.srText, /acotada a ±25%/);

    const neg = charts.computeValueChartGeometry({ evPct: -6.0, bookmaker: 'fanduel' });
    assert.equal(neg.direction, 'negative');
    assert.equal(neg.capped, false);
    assert.equal(neg.barLeftPct + neg.barWidthPct, 50);
    assert.match(neg.srText, /−6\.0%/);
    assert.match(neg.srText, /izquierda del cero/);

    const zero = charts.computeValueChartGeometry({ evPct: 0.0, bookmaker: 'draftkings' });
    assert.equal(zero.direction, 'neutral');
    assert.equal(zero.barWidthPct, 0);
  });

  it('Line chart cubre spreads, moneyline, puck line NHL y totales 1H con texto SR completo', () => {
    const spread = charts.computeLineChartGeometry({
      openingLine: -3.0,
      currentLine: 3.5,
      modelLine: -0.89,
      edgePts: 4.39,
      edgeUnit: 'pts',
      bookmaker: 'fanduel',
      market: 'spreads',
      sideLabel: 'Jacksonville Jaguars +3.5',
    });
    assert.equal(spread.edgeTone, 'positive');
    assert.equal(spread.edgeGlyph, '▲');
    assert.ok(spread.openPct >= 6 && spread.openPct <= 94);
    assert.ok(spread.currPct >= 6 && spread.currPct <= 94);
    assert.ok(spread.modelPct >= 6 && spread.modelPct <= 94);
    assert.match(spread.srText, /Apertura|apertura/);
    assert.match(spread.srText, /Jacksonville Jaguars \+3\.5/);

    const ml = charts.computeLineChartGeometry({
      openingLine: 30.8,
      currentLine: 31.5,
      modelLine: 39.2,
      edgePts: 7.7,
      edgeUnit: 'prob_pct',
      bookmaker: 'consensus',
      market: 'moneyline',
      sideLabel: 'Memphis Grizzlies ML (+205)',
      openingOdds: 212,
      currentOdds: 205,
    });
    assert.equal(ml.axisTitle, 'Moneyline');
    assert.equal(ml.currDisplay.primary, '+205');
    assert.equal(ml.currDisplay.secondary, '31.5%');

    const puck = charts.computeLineChartGeometry({
      openingLine: 60.0,
      currentLine: 57.5,
      modelLine: 64.0,
      edgePts: 6.5,
      edgeUnit: 'prob_pct',
      bookmaker: 'draftkings',
      market: 'spreads',
      sideLabel: 'Oilers -1.5',
      handicapLine: -1.5,
      currentOdds: -135,
    });
    assert.equal(puck.axisTitle, 'Puck line');
    assert.match(puck.currDisplay.primary, /-1\.5 \(-135\)/);

    const nhlTotal = charts.computeLineChartGeometry({
      openingLine: 6.0,
      currentLine: 5.5,
      modelLine: 6.1,
      edgePts: 0.6,
      edgeUnit: 'goals',
      bookmaker: 'pinnacle',
      market: 'totals',
      sideLabel: 'Over 5.5',
      isSkip: true,
    });
    assert.equal(nhlTotal.edgeTone, 'neutral');
    assert.equal(nhlTotal.edgeGlyph, '●');
    assert.match(nhlTotal.edgeLabel, /\+0\.6 g/);

    const neg1h = charts.computeLineChartGeometry({
      openingLine: 23.0,
      currentLine: 24.5,
      modelLine: 22.0,
      edgePts: -2.5,
      edgeUnit: 'pts',
      bookmaker: 'fanduel',
      market: 'totals_1h',
      sideLabel: 'Under 24.5 1H',
    });
    assert.equal(neg1h.axisTitle, 'Línea 1H');
    assert.equal(neg1h.edgeTone, 'negative');
    assert.equal(neg1h.edgeGlyph, '▼');
  });

  it('Line chart: la derecha siempre es a favor y cada columna separa cifra y momio', () => {
    const base = { edgeUnit: 'pts', bookmaker: 'consensus', sideLabel: 'x' };
    const dog = charts.computeLineChartGeometry({
      ...base, market: 'spreads', openingLine: 8.5, currentLine: 6.5, modelLine: -2.0, edgePts: 8.5,
      openingOdds: -116, currentOdds: -107,
    });
    assert.ok(dog.openPct < dog.currPct && dog.currPct < dog.modelPct);
    assert.deepEqual(dog.currCell, { value: '+6.5', sub: '−107' });
    assert.deepEqual(dog.modelCell, { value: '−2.0', sub: '' });
    assert.equal(dog.edgeText, '+8.5 pts a favor');

    const against = charts.computeLineChartGeometry({
      ...base, market: 'spreads', openingLine: -12.5, currentLine: -13.5, modelLine: -9.5, edgePts: -4.0,
    });
    assert.ok(against.modelPct < against.currPct);
    assert.equal(against.edgeText, '−4.0 pts en contra');

    const under = charts.computeLineChartGeometry({
      ...base, market: 'totals', openingLine: 220, currentLine: 218.5, modelLine: 212, edgePts: 6.5,
    });
    assert.ok(under.modelPct > under.currPct);

    const puck = charts.computeLineChartGeometry({
      ...base, market: 'spreads', edgeUnit: 'prob_pct', openingLine: 60, currentLine: 57.5, modelLine: 64,
      edgePts: 6.5, handicapLine: -1.5, currentOdds: -135,
    });
    assert.deepEqual(puck.currCell, { value: '−135', sub: '57.5%' });
    assert.equal(puck.footLabel, 'Momio promedio · % sin vig');

    const skip = charts.computeLineChartGeometry({
      ...base, market: 'spreads', openingLine: 3, currentLine: 3, modelLine: 2, edgePts: 1, isSkip: true,
    });
    assert.doesNotMatch(skip.edgeText, /a favor/);
  });
});
