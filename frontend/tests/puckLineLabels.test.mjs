import assert from 'node:assert/strict';
import path from 'node:path';
import { after, before, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, '..');

let viteServer;
let summary;
let charts;

before(async () => {
  viteServer = await createServer({
    root: frontendRoot,
    configFile: false,
    logLevel: 'silent',
    server: { middlewareMode: true, hmr: false },
    appType: 'custom',
  });
  summary = await viteServer.ssrLoadModule('/src/utils/signalSummary.ts');
  charts = await viteServer.ssrLoadModule('/src/utils/topFiveCharts.ts');
});

after(async () => {
  await viteServer?.close();
});

const PENGUINS_PL_SIGNAL = {
  game_id: 'nhl-tbl-pit-20261215',
  market: 'spreads',
  edge_unit: 'prob_pct',
  sport: 'NHL',
  home_team: 'Pittsburgh Penguins',
  away_team: 'Tampa Bay Lightning',
  commence_time: '2026-12-16T00:00:00Z',
  status: 'scheduled',
  bookmaker: 'consensus',
  opening_line: 1.5,
  current_line: 1.5,
  line_move: 0.0,
  prob_move_pct: 1.6,
  fair_line: -0.04,
  fair_total: 6.24,
  moneyline: null,
  nhl_context: null,
  stat_edge: 1.1,
  recommended_side: 'Pittsburgh Penguins +1.5',
  recommended_team: 'Pittsburgh Penguins',
  side_key: 'home',
  side_fair_line: -0.04,
  side_market_line: 1.5,
  side_odds: -238,
  odds_missing: false,
  side_opening_odds: -222,
  simulations: 1,
  cover_prob_pct: 68.6,
  push_prob_pct: 0.0,
  implied_prob_pct: 70.4,
  ev_pct: -2.56,
  kelly_units: 0.0,
  confluence_score: 0,
  confluence_pillars: { fair_line: false, sharp_money: false, rlm: false },
  confluence_label: '0/3 · Pasar',
  confidence_score: 18,
  confidence_tier: 'low',
  confidence_label: 'Pasar',
  sides: [
    {
      key: 'home',
      team: 'Pittsburgh Penguins',
      label: 'Pittsburgh Penguins +1.5',
      market_line: 1.5,
      opening_line: 1.5,
      fair_line: -0.04,
      odds: -238,
      odds_missing: false,
      edge_pts: 1.1,
      bets_pct: 48,
      money_pct: 45,
      pillars: { fair_line: false, sharp_money: false, rlm: false },
      score: 0,
      market_score: 0,
      cover_prob_pct: 68.6,
      ev_pct: -2.56,
      injured: false,
      market_prob: 67.5,
      opening_prob: 65.9,
      fair_prob: 68.6,
    },
    {
      key: 'away',
      team: 'Tampa Bay Lightning',
      label: 'Tampa Bay Lightning -1.5',
      market_line: -1.5,
      opening_line: -1.5,
      fair_line: 0.04,
      odds: 195,
      odds_missing: false,
      edge_pts: -1.1,
      bets_pct: 52,
      money_pct: 55,
      pillars: { fair_line: false, sharp_money: false, rlm: false },
      score: 0,
      market_score: 0,
      cover_prob_pct: 31.4,
      ev_pct: -7.37,
      injured: false,
      market_prob: 32.5,
      opening_prob: 34.1,
      fair_prob: 31.4,
    },
  ],
  verdict: 'SKIP',
  verdict_reason: 'Sin confluencia suficiente o ventaja demasiado pequeña',
  tier: 0,
  stake_units: 0,
  rlm_detected: false,
  rlm_side: null,
  sharp_money_detected: false,
  sharp_side: null,
  money_diff_pct: null,
  injury_shock: false,
  key_number_crossed: null,
  home_bets_pct: 48,
  away_bets_pct: 52,
  home_money_pct: 45,
  away_money_pct: 55,
  home_rest_days: 2,
  away_rest_days: 1,
  home_injuries: [],
  away_injuries: [],
  home_injury_impact: 0,
  away_injury_impact: 0,
  injury_adjustment: 0,
  is_indoor: true,
  is_neutral: false,
  weather_condition: null,
  home_recent_games: [],
  away_recent_games: [],
};

describe('NHL puck line & probability axis labeling (implícito vs sin vig vs modelo/precio justo)', () => {
  it('distingue 67.5% sin vig, 70.4% implícito (-238) y 68.6% modelo / -218 precio justo', () => {
    const axis = summary.getSignalAxisValues(PENGUINS_PL_SIGNAL);
    assert.equal(axis.isProbAxis, true);
    assert.equal(axis.currentIsNoVig, true);
    assert.equal(axis.openingVal, 65.9);
    assert.equal(axis.currentVal, 67.5);
    assert.equal(axis.modelVal, 68.6);

    const noVigCheck = summary.computeNoVigTwoWayProbPct(-238, 195);
    assert.equal(noVigCheck, 67.5);
    assert.equal(summary.getConsensusNoVigProbPct(PENGUINS_PL_SIGNAL), 67.5);
    assert.equal(summary.probToFairAmericanOdds(68.6), -218);

    const openDisp = summary.formatAxisMarker({
      val: axis.openingVal,
      isProbAxis: true,
      isTotals: false,
      handicapLine: 1.5,
      explicitOdds: -222,
      probKind: 'no_vig',
    });
    const currDisp = summary.formatAxisMarker({
      val: axis.currentVal,
      isProbAxis: true,
      isTotals: false,
      handicapLine: 1.5,
      explicitOdds: -238,
      probKind: 'no_vig',
    });
    const modelDisp = summary.formatAxisMarker({
      val: axis.modelVal,
      isProbAxis: true,
      isTotals: false,
      handicapLine: 1.5,
      probKind: 'model',
    });

    assert.equal(openDisp.primary, '+1.5 (-222)');
    assert.equal(summary.formatAxisMarkerSecondary(openDisp), '65.9% sin vig');
    assert.equal(currDisp.primary, '+1.5 (-238)');
    assert.equal(summary.formatAxisMarkerSecondary(currDisp), '67.5% sin vig');
    assert.equal(modelDisp.primary, '+1.5 (-218)');
    assert.equal(summary.formatAxisMarkerSecondary(modelDisp), '68.6% modelo');
  });

  it('el badge del eje (+1.1%) y del puente (−1.8%) indican explícitamente contra qué comparan', () => {
    assert.equal(summary.formatAxisEdgeLabel(1.1, 'prob_pct', true), '+1.1% vs sin vig');
    assert.equal(summary.formatAxisEdgeLabel(-0.8, 'prob_pct', true), '−0.8% vs sin vig');
    assert.equal(summary.formatAxisEdgeLabel(0.0, 'prob_pct', false), '+0.0% vs impl.');
    assert.equal(summary.formatAxisEdgeLabel(2.5, 'pts', false), '+2.5 pts');
    assert.equal(summary.formatAxisEdgeLabel(0.6, 'goals', false), '+0.6 g');

    const bridge = summary.computeProbabilityBridgeMetrics({
      modelProbPct: 68.6,
      impliedProbPct: 70.4,
      pushProbPct: 0,
      sideOdds: -238,
      consensusNoVigProbPct: 67.5,
    });
    assert.equal(bridge.equilibriumProbPct, 70.4);
    assert.equal(bridge.gapPp, -1.8);
    assert.deepEqual(bridge.noValueLimitOdds, { american: '-218', decimal: '1.46' });

    assert.equal(summary.formatProbabilityBridgeGapBadge(-1.8, 0), '−1.8% vs impl.');
    // Floating-point dust (e.g. 1e-15 from Calc. MX 1 - pWin - pLoss on .5 lines) must NOT trigger push/equilibrio
    assert.equal(summary.formatProbabilityBridgeGapBadge(-1.8, 1e-15), '−1.8% vs impl.');
    assert.equal(summary.formatProbabilityBridgeGapBadge(0.0, 0), '0.0% vs impl.');
    assert.equal(summary.formatProbabilityBridgeGapBadge(-6.4, 3.5), '−6.4% vs equilibrio');
    assert.equal(summary.formatProbabilityBridgeGapBadge(0.0, 3.2), '0.0% vs equilibrio');
  });

  it('fallback sin market_prob en puck line marca impl. en vez de sin vig', () => {
    const degraded = {
      ...PENGUINS_PL_SIGNAL,
      stat_edge: 0.0,
      sides: PENGUINS_PL_SIGNAL.sides.map((s) => ({ ...s, market_prob: null })),
    };
    const axis = summary.getSignalAxisValues(degraded);
    assert.equal(axis.currentIsNoVig, false);
    assert.equal(axis.currentVal, 70.4);

    const currDisp = summary.formatAxisMarker({
      val: axis.currentVal,
      isProbAxis: true,
      isTotals: false,
      handicapLine: 1.5,
      explicitOdds: -238,
      probKind: axis.currentIsNoVig ? 'no_vig' : 'implied',
    });
    assert.equal(summary.formatAxisMarkerSecondary(currDisp), '70.4% impl.');
    assert.equal(summary.formatAxisEdgeLabel(0.0, 'prob_pct', axis.currentIsNoVig), '+0.0% vs impl.');
  });

  it('resumen, proof lines y TopFiveLineChart se mantienen sincronizados', () => {
    const ctx = summary.buildSignalSummaryContext(PENGUINS_PL_SIGNAL);
    assert.match(ctx.reason1Text, /68\.6%/);
    assert.match(ctx.reason1Text, /67\.5% sin vig/);
    assert.match(ctx.reason1Text, /\+1\.1% vs sin vig/);
    assert.match(ctx.reason1Text, /impl\. 70\.4%/);

    const [proof1] = summary.buildTopFiveProofLines(PENGUINS_PL_SIGNAL);
    assert.match(proof1.text, /67\.5% sin vig/);
    assert.match(proof1.text, /\+1\.1% vs sin vig/);
    assert.match(proof1.text, /−1\.8% vs impl\./);

    const geo = charts.computeLineChartGeometry({
      openingLine: 65.9,
      currentLine: 67.5,
      modelLine: 68.6,
      edgePts: 1.1,
      edgeUnit: 'prob_pct',
      currentIsNoVig: true,
      bookmaker: 'consensus',
      market: 'spreads',
      sideLabel: 'Pittsburgh Penguins +1.5',
      handicapLine: 1.5,
      openingOdds: -222,
      currentOdds: -238,
      isSkip: true,
    });
    assert.equal(geo.edgeLabel, '+1.1% vs sin vig');
    assert.equal(geo.currDisplay.secondary, '67.5%');
    assert.equal(geo.currDisplay.secondaryTag, 'sin vig');
    assert.equal(geo.modelDisplay.secondary, '68.6%');
    assert.equal(geo.modelDisplay.secondaryTag, 'modelo');
    assert.match(geo.srText, /67\.5% sin vig/);
    assert.match(geo.srText, /precio justo del modelo \+1\.5 \(-218\) \(68\.6% modelo\)/);
    assert.match(geo.srText, /\+1\.1% vs sin vig/);
  });

  it('odds_missing no fabrica un 50.0% sin vig desde placeholders -110/-110', () => {
    const missingSignal = {
      ...PENGUINS_PL_SIGNAL,
      odds_missing: true,
      side_odds: -110,
      sides: PENGUINS_PL_SIGNAL.sides.map((s) => ({
        ...s,
        odds: -110,
        odds_missing: true,
        market_prob: null,
      })),
    };
    assert.equal(summary.getConsensusNoVigProbPct(missingSignal), null);

    const sideMissingOnly = {
      ...PENGUINS_PL_SIGNAL,
      odds_missing: false,
      sides: PENGUINS_PL_SIGNAL.sides.map((s, idx) => ({
        ...s,
        odds: -110,
        odds_missing: idx === 1,
        market_prob: null,
      })),
    };
    assert.equal(summary.getConsensusNoVigProbPct(sideMissingOnly), null);
  });

  it('puck line volteado (side_opening_odds: null), moneyline y polvo de push en TopFiveProbChart', () => {
    const flipped = charts.computeLineChartGeometry({
      openingLine: 31.6,
      currentLine: 30.1,
      modelLine: 31.7,
      edgePts: 1.6,
      edgeUnit: 'prob_pct',
      currentIsNoVig: true,
      bookmaker: 'consensus',
      market: 'spreads',
      sideLabel: 'Boston Bruins -1.5',
      handicapLine: -1.5,
      openingOdds: null,
      currentOdds: 220,
      isSkip: true,
    });
    assert.equal(flipped.openDisplay.primary, '-1.5 (+216)');
    assert.equal(summary.formatAxisMarkerSecondary(flipped.openDisplay), '31.6% sin vig');
    assert.equal(flipped.currDisplay.primary, '-1.5 (+220)');
    assert.equal(summary.formatAxisMarkerSecondary(flipped.currDisplay), '30.1% sin vig');
    assert.equal(flipped.modelDisplay.primary, '-1.5 (+215)');
    assert.equal(summary.formatAxisMarkerSecondary(flipped.modelDisplay), '31.7% modelo');

    const mlGeo = charts.computeLineChartGeometry({
      openingLine: 42.4,
      currentLine: 46.3,
      modelLine: 47.1,
      edgePts: 0.8,
      edgeUnit: 'prob_pct',
      currentIsNoVig: true,
      bookmaker: 'consensus',
      market: 'moneyline',
      sideLabel: 'Washington Capitals ML (+105)',
      openingOdds: 125,
      currentOdds: 105,
      isSkip: false,
    });
    assert.equal(mlGeo.edgeLabel, '+0.8% vs sin vig');
    assert.equal(summary.formatAxisMarkerSecondary(mlGeo.openDisplay), '42.4% sin vig');
    assert.equal(summary.formatAxisMarkerSecondary(mlGeo.currDisplay), '46.3% sin vig');
    assert.equal(summary.formatAxisMarkerSecondary(mlGeo.modelDisplay), '47.1% modelo');

    const probDust = charts.computeProbChartGeometry({
      modelProbPct: 68.6,
      equilibriumProbPct: 70.4,
      gapPp: -1.8,
      pushProbPct: 1e-15,
    });
    assert.doesNotMatch(probDust.srText, /empate/);
  });

  it('isMarketOnlyPick solo marca PICK con pilar fair_line apagado y dinero pro o RLM activos', () => {
    assert.equal(
      summary.isMarketOnlyPick({ verdict: 'PICK', confluence_pillars: { fair_line: false, sharp_money: true, rlm: true } }),
      true
    );
    assert.equal(
      summary.isMarketOnlyPick({ verdict: 'PICK', confluence_pillars: { fair_line: false, sharp_money: true, rlm: false } }),
      true
    );
    assert.equal(
      summary.isMarketOnlyPick({ verdict: 'PICK', confluence_pillars: { fair_line: false, sharp_money: false, rlm: true } }),
      true
    );
    for (const sharp_money of [false, true]) {
      for (const rlm of [false, true]) {
        assert.equal(
          summary.isMarketOnlyPick({ verdict: 'PICK', confluence_pillars: { fair_line: true, sharp_money, rlm } }),
          false
        );
      }
    }
    assert.equal(
      summary.isMarketOnlyPick({ verdict: 'MAYBE', confluence_pillars: { fair_line: false, sharp_money: true, rlm: true } }),
      false
    );
    assert.equal(
      summary.isMarketOnlyPick({ verdict: 'SKIP', confluence_pillars: { fair_line: false, sharp_money: true, rlm: true } }),
      false
    );
    assert.equal(
      summary.isMarketOnlyPick({ verdict: 'PICK', confluence_pillars: { fair_line: false, sharp_money: false, rlm: false } }),
      false
    );
  });
});
