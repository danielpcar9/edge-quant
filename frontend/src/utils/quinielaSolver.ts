import type { QuinielaGame } from '../types';

export type QuinielaQuestionType =
  | 'winning_margin'
  | 'ht_ft'
  | 'total_tds'
  | 'total_fgs'
  | 'total_points'
  | 'total_points_1h'
  | 'first_score'
  | 'highest_quarter'
  | 'first_to_score';

export interface QuinielaCutoffs {
  /** Winning margin upper bounds of band 1 and band 2: [c1, c2] -> 1-c1, (c1+1)-c2, (c2+1)+ */
  marginCuts?: [number, number];
  /** Optional 7th 'EMPATE' pill in winning_margin (~0.3% empirical NFL regular-season tie rate) */
  includeTie?: boolean;
  /** Total points upper bounds of first 4 bands: [c1, c2, c3, c4] -> 0-c1, ..., (c4+1)+ */
  totalPtsCuts?: [number, number, number, number];
  /** First-half total points upper bounds of first 4 bands */
  totalPts1hCuts?: [number, number, number, number];
  /** Total TDs low cap & high floor: [lowCap, highFloor] -> 0-lowCap, ..., highFloor+ */
  tdBounds?: [number, number];
  /** Total FGs low cap & high floor: [lowCap, highFloor] -> 0-lowCap (or 0), ..., highFloor+ */
  fgBounds?: [number, number];
}

export interface QuinielaBallotItem {
  id: string;
  gameId: string;
  questionType: QuinielaQuestionType;
  cutoffs?: QuinielaCutoffs;
  /** Optional user-selected answer key (e.g. 'a1', 'hh', 'b3', 'td_4', 'away_td', 'q2'). */
  selectedOptionKey?: string;
}

export interface QuinielaBallotState {
  version: string;
  items: QuinielaBallotItem[];
}

export interface QuinielaOptionResult {
  key: string;
  label: string;
  prob: number; // 0..100 rounded to 1 decimal
  isBest: boolean;
  isRunnerUp: boolean;
}

export interface QuinielaQuestionTemplate {
  type: QuinielaQuestionType;
  shortTitle: string;
  questionEs: string;
  supportsCustomRanges: boolean;
  helperEs: string;
}

export const QUINIELA_TEMPLATES: QuinielaQuestionTemplate[] = [
  {
    type: 'winning_margin',
    shortTitle: 'Ganador y margen',
    questionEs: '¿Quién ganará y por cuántos puntos?',
    supportsCustomRanges: true,
    helperEs:
      'Momios del mercado + eficiencia ofensiva y jugadas explosivas + márgenes más comunes en la NFL (3 y 7 puntos).',
  },
  {
    type: 'ht_ft',
    shortTitle: 'Medio tiempo / Final',
    questionEs: '¿Cuál será el resultado del medio tiempo y tiempo completo?',
    supportsCustomRanges: false,
    helperEs:
      'Aprendido de 1,960 partidos NFL con los momios del mercado (ganador y spread de 1ª mitad y partido) y la frecuencia real de empates al medio tiempo (~10%).',
  },
  {
    type: 'total_tds',
    shortTitle: 'Total de touchdowns',
    questionEs: '¿Cuántos touchdowns se anotarán en total?',
    supportsCustomRanges: true,
    helperEs:
      'Momios del mercado + qué tanto anota cada equipo cerca de la zona de anotación + touchdowns por partido.',
  },
  {
    type: 'total_fgs',
    shortTitle: 'Total de goles de campo',
    questionEs: '¿Cuántos goles de campo se anotarán en total?',
    supportsCustomRanges: true,
    helperEs:
      'Probado en 1,960 partidos NFL con el total del mercado, el margen esperado, estadio techado, viento y anotaciones cerca de la zona de anotación.',
  },
  {
    type: 'total_points',
    shortTitle: 'Total de puntos',
    questionEs: '¿Cuántos puntos se anotarán en total?',
    supportsCustomRanges: true,
    helperEs:
      'Momios del mercado + los totales que más se repiten en la NFL.',
  },
  {
    type: 'first_score',
    shortTitle: 'Primera anotación',
    questionEs: '¿Cuál será la primera anotación del partido?',
    supportsCustomRanges: false,
    helperEs:
      'Aprendido de 1,960 partidos NFL con los momios de ganador, spread y total.',
  },
  {
    type: 'highest_quarter',
    shortTitle: 'Cuarto con más puntos',
    questionEs: '¿Cuál será el cuarto con más puntos?',
    supportsCustomRanges: false,
    helperEs:
      'Aprendido de partidos NFL usando el total y el spread del mercado (el 2.° y 4.° cuarto suelen tener más puntos).',
  },
  {
    type: 'total_points_1h',
    shortTitle: 'Puntos en 1H',
    questionEs: '¿Cuántos puntos se anotarán en la primera mitad (1H)?',
    supportsCustomRanges: true,
    helperEs:
      'Total del mercado de 1ª mitad y partido + eficiencia ofensiva, ritmo, estadio techado y viento.',
  },
  {
    type: 'first_to_score',
    shortTitle: 'Quién anota primero',
    questionEs: '¿Qué equipo anotará primero?',
    supportsCustomRanges: false,
    helperEs:
      'Probabilidad agregada de TD + FG de cada equipo desde el modelo de primera anotación.',
  },
];

export const DEFAULT_MARGIN_CUTS: [number, number] = [4, 9];
export const DEFAULT_TOTAL_PTS_CUTS: [number, number, number, number] = [34, 41, 48, 55];
export const DEFAULT_TOTAL_PTS_1H_CUTS: [number, number, number, number] = [17, 21, 25, 29];
export const DEFAULT_TD_BOUNDS: [number, number] = [2, 7];
export const DEFAULT_FG_BOUNDS: [number, number] = [0, 5];
const NFL_EMPIRICAL_TIE_PROB = 0.003; // ~0.3% NFL regular-season tie rate after OT

const NFL_DF = 7;
const NFL_MARGIN_STD = 13.5;
const NFL_MARGIN_1H_STD = 9.6;
const NFL_TOTAL_STD = 13.7;
const NFL_TOTAL_1H_STD = 9.8;
const CLIENT_SIMS = 8000;

function shortTeamLabel(fullName: string): string {
  const parts = fullName.trim().split(/\s+/);
  return parts[parts.length - 1].toUpperCase();
}

function hashSeed(str: string): number {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i += 1) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h || 1;
}

function createMulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleStandardNormal(rng: () => number): number {
  let u1 = rng();
  let u2 = rng();
  while (u1 <= 1e-12) u1 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/** Exact variance-matched Student-t(df=7) sample matching backend engine/probability.py. */
function sampleStudentT(rng: () => number, mean: number, std: number, df = NFL_DF): number {
  const z = sampleStandardNormal(rng);
  let chiSq = 0;
  for (let i = 0; i < df; i += 1) {
    const g = sampleStandardNormal(rng);
    chiSq += g * g;
  }
  const tRaw = z / Math.sqrt(chiSq / df);
  const scale = std * Math.sqrt((df - 2) / df);
  return mean + tRaw * scale;
}

function roundProbsTo100(raw: number[]): number[] {
  if (raw.length === 0) return [];
  const total = raw.reduce((acc, v) => acc + v, 0);
  if (total <= 0) {
    const eq = Math.round((100 / raw.length) * 10) / 10;
    return raw.map(() => eq);
  }
  const scaled = raw.map((v) => Math.round(((v / total) * 100) * 10) / 10);
  const sum = Math.round(scaled.reduce((acc, v) => acc + v, 0) * 10) / 10;
  const diff = Math.round((100 - sum) * 10) / 10;
  if (diff !== 0) {
    let maxIdx = 0;
    for (let i = 1; i < scaled.length; i += 1) {
      if (scaled[i] > scaled[maxIdx]) maxIdx = i;
    }
    scaled[maxIdx] = Math.round(Math.max(0, scaled[maxIdx] + diff) * 10) / 10;
  }
  return scaled;
}

function poissonPmf(k: number, lam: number): number {
  if (k < 0 || lam <= 0) return 0;
  let logFact = 0;
  for (let i = 2; i <= k; i += 1) logFact += Math.log(i);
  return Math.exp(k * Math.log(lam) - lam - logFact);
}

function arraysEqual(a?: number[], b?: number[]): boolean {
  if (!a || !b || a.length !== b.length) return false;
  return a.every((v, i) => v === b[i]);
}

function decorateOptions(items: { key: string; label: string; prob: number }[]): QuinielaOptionResult[] {
  if (items.length === 0) return [];
  const indexed = items.map((item, idx) => ({ idx, prob: item.prob }));
  indexed.sort((a, b) => b.prob - a.prob);
  const bestIdx = indexed[0]?.idx ?? 0;
  const runnerIdx = indexed.length > 1 ? indexed[1].idx : -1;
  return items.map((item, idx) => ({
    ...item,
    isBest: idx === bestIdx,
    isRunnerUp: idx === runnerIdx,
  }));
}

function sanitizeAscending(values: number[], minVal: number, maxVal: number): number[] {
  const out: number[] = [];
  let prev = minVal - 1;
  for (const raw of values) {
    const clean = Math.max(prev + 1, Math.min(maxVal, Math.round(Number.isFinite(raw) ? raw : prev + 1)));
    out.push(clean);
    prev = clean;
  }
  return out;
}

export function solveQuinielaQuestion(
  game: QuinielaGame,
  questionType: QuinielaQuestionType,
  cutoffs?: QuinielaCutoffs
): QuinielaOptionResult[] {
  const awayShort = shortTeamLabel(game.away_team);
  const homeShort = shortTeamLabel(game.home_team);
  const p = game.params;

  if (questionType === 'ht_ft') {
    const probs = game.defaults.ht_ft;
    return decorateOptions([
      { key: 'aa', label: `${awayShort}-${awayShort}`, prob: probs[0] ?? 0 },
      { key: 'ah', label: `${awayShort}-${homeShort}`, prob: probs[1] ?? 0 },
      { key: 'ha', label: `${homeShort}-${awayShort}`, prob: probs[2] ?? 0 },
      { key: 'hh', label: `${homeShort}-${homeShort}`, prob: probs[3] ?? 0 },
      { key: 'other', label: 'OTROS', prob: probs[4] ?? 0 },
    ]);
  }

  if (questionType === 'first_score') {
    const probs = game.defaults.first_score;
    return decorateOptions([
      { key: 'away_td', label: `${awayShort} TD`, prob: probs[0] ?? 0 },
      { key: 'away_fg', label: `${awayShort} FG`, prob: probs[1] ?? 0 },
      { key: 'home_td', label: `${homeShort} TD`, prob: probs[2] ?? 0 },
      { key: 'home_fg', label: `${homeShort} FG`, prob: probs[3] ?? 0 },
      { key: 'other', label: 'OTROS', prob: probs[4] ?? 0 },
    ]);
  }

  if (questionType === 'highest_quarter') {
    const probs = game.defaults.highest_quarter;
    return decorateOptions([
      { key: 'q1', label: '1.°', prob: probs[0] ?? 0 },
      { key: 'q2', label: '2.°', prob: probs[1] ?? 0 },
      { key: 'q3', label: '3.°', prob: probs[2] ?? 0 },
      { key: 'q4', label: '4.°', prob: probs[3] ?? 0 },
      { key: 'tie', label: 'EMPATE', prob: probs[4] ?? 0 },
    ]);
  }

  if (questionType === 'first_to_score') {
    const pHome = Math.min(0.95, Math.max(0.05, p.home_first_score_prob));
    const probs = roundProbsTo100([1 - pHome, pHome]);
    return decorateOptions([
      { key: 'away', label: awayShort, prob: probs[0] ?? 50 },
      { key: 'home', label: homeShort, prob: probs[1] ?? 50 },
    ]);
  }

  if (questionType === 'winning_margin') {
    const rawCuts = cutoffs?.marginCuts ?? DEFAULT_MARGIN_CUTS;
    const [c1, c2] = sanitizeAscending([rawCuts[0], rawCuts[1]], 1, 35) as [number, number];
    const isDefault = arraysEqual([c1, c2], [...DEFAULT_MARGIN_CUTS]);
    let probs = game.defaults.winning_margin;

    if (!isDefault && game.pmfs?.margin?.length) {
      // Exact summation over the calibrated NFL key-number discrete PMF (zero sampling error!)
      const mMin = game.pmfs.margin_min;
      const mPmf = game.pmfs.margin;
      const sums = [0, 0, 0, 0, 0, 0];
      for (let i = 0; i < mPmf.length; i += 1) {
        const m = mMin + i;
        const w = mPmf[i] ?? 0;
        if (m <= -1 && m >= -c1) sums[0] += w;
        else if (m <= -(c1 + 1) && m >= -c2) sums[1] += w;
        else if (m <= -(c2 + 1)) sums[2] += w;
        else if (m >= 1 && m <= c1) sums[3] += w;
        else if (m >= c1 + 1 && m <= c2) sums[4] += w;
        else if (m >= c2 + 1) sums[5] += w;
      }
      probs = roundProbsTo100(sums);
    } else if (!isDefault) {
      const muFull = -p.eff_home_spread;
      const mu1h = -p.eff_home_spread_1h;
      const mu2h = muFull - mu1h;
      const sigma2h = Math.sqrt(Math.max(25, NFL_MARGIN_STD ** 2 - NFL_MARGIN_1H_STD ** 2));
      const rng = createMulberry32(hashSeed(`wm:${game.game_id}:${c1}:${c2}`));
      const counts = [0, 0, 0, 0, 0, 0];
      const pHomeOt = 0.5 + Math.min(0.12, Math.max(-0.12, muFull * 0.015));

      for (let i = 0; i < CLIENT_SIMS; i += 1) {
        const h1 = Math.round(sampleStudentT(rng, mu1h, NFL_MARGIN_1H_STD));
        const h2 = Math.round(sampleStudentT(rng, mu2h, sigma2h));
        let ft = h1 + h2;
        if (ft === 0) {
          const otMag = rng() < 0.67 ? 3 : 6;
          ft = rng() < pHomeOt ? otMag : -otMag;
        }
        if (ft <= -1 && ft >= -c1) counts[0] += 1;
        else if (ft <= -(c1 + 1) && ft >= -c2) counts[1] += 1;
        else if (ft <= -(c2 + 1)) counts[2] += 1;
        else if (ft >= 1 && ft <= c1) counts[3] += 1;
        else if (ft >= c1 + 1 && ft <= c2) counts[4] += 1;
        else if (ft >= c2 + 1) counts[5] += 1;
      }
      probs = roundProbsTo100(counts);
    }

    const includeTie = Boolean(cutoffs?.includeTie);
    if (includeTie) {
      const scaled = probs.map((v) => v * (1 - NFL_EMPIRICAL_TIE_PROB));
      const probsWithTie = roundProbsTo100([...scaled, NFL_EMPIRICAL_TIE_PROB * 100]);
      return decorateOptions([
        { key: 'a1', label: `${awayShort} POR 1-${c1}`, prob: probsWithTie[0] ?? 0 },
        { key: 'a2', label: `${awayShort} POR ${c1 + 1}-${c2}`, prob: probsWithTie[1] ?? 0 },
        { key: 'a3', label: `${awayShort} POR ${c2 + 1}+`, prob: probsWithTie[2] ?? 0 },
        { key: 'h1', label: `${homeShort} POR 1-${c1}`, prob: probsWithTie[3] ?? 0 },
        { key: 'h2', label: `${homeShort} POR ${c1 + 1}-${c2}`, prob: probsWithTie[4] ?? 0 },
        { key: 'h3', label: `${homeShort} POR ${c2 + 1}+`, prob: probsWithTie[5] ?? 0 },
        { key: 'tie', label: 'EMPATE', prob: probsWithTie[6] ?? 0 },
      ]);
    }

    return decorateOptions([
      { key: 'a1', label: `${awayShort} POR 1-${c1}`, prob: probs[0] ?? 0 },
      { key: 'a2', label: `${awayShort} POR ${c1 + 1}-${c2}`, prob: probs[1] ?? 0 },
      { key: 'a3', label: `${awayShort} POR ${c2 + 1}+`, prob: probs[2] ?? 0 },
      { key: 'h1', label: `${homeShort} POR 1-${c1}`, prob: probs[3] ?? 0 },
      { key: 'h2', label: `${homeShort} POR ${c1 + 1}-${c2}`, prob: probs[4] ?? 0 },
      { key: 'h3', label: `${homeShort} POR ${c2 + 1}+`, prob: probs[5] ?? 0 },
    ]);
  }

  if (questionType === 'total_fgs') {
    const rawBounds = cutoffs?.fgBounds ?? DEFAULT_FG_BOUNDS;
    const lowCap = Math.max(0, Math.min(3, Math.round(rawBounds[0])));
    const highFloor = Math.max(lowCap + 2, Math.min(9, Math.round(rawBounds[1])));
    const isDefault = lowCap === DEFAULT_FG_BOUNDS[0] && highFloor === DEFAULT_FG_BOUNDS[1];

    const labels: { key: string; label: string }[] = [
      { key: `fg_0_${lowCap}`, label: lowCap === 0 ? '0' : `0-${lowCap}` },
    ];
    for (let k = lowCap + 1; k < highFloor; k += 1) {
      labels.push({ key: `fg_${k}`, label: `${k}` });
    }
    labels.push({ key: `fg_${highFloor}_plus`, label: `${highFloor}+` });

    if (isDefault && game.defaults.total_fgs && game.defaults.total_fgs.length === labels.length) {
      return decorateOptions(
        labels.map((item, i) => ({ ...item, prob: game.defaults.total_fgs?.[i] ?? 0 }))
      );
    }

    if (game.pmfs?.fgs?.length) {
      const fgPmf = game.pmfs.fgs;
      const rawProbs: number[] = [];
      let pLow = 0;
      for (let k = 0; k <= lowCap && k < fgPmf.length; k += 1) pLow += fgPmf[k] ?? 0;
      rawProbs.push(pLow);
      for (let k = lowCap + 1; k < highFloor; k += 1) {
        rawProbs.push(fgPmf[k] ?? 0);
      }
      let pHigh = 0;
      for (let k = highFloor; k < fgPmf.length; k += 1) pHigh += fgPmf[k] ?? 0;
      rawProbs.push(pHigh);
      const probs = roundProbsTo100(rawProbs);
      return decorateOptions(labels.map((item, i) => ({ ...item, prob: probs[i] ?? 0 })));
    }

    // Analytic Poisson fallback when older quiniela.json lacks pmfs.fgs
    const estFgs =
      p.expected_total_fgs ??
      Math.max(1.4, Math.min(5.2, (p.eff_total - 6.95 * p.expected_total_tds - 0.15) / 3.0));
    const rawProbs: number[] = [];
    let pLow = 0;
    for (let k = 0; k <= lowCap; k += 1) pLow += poissonPmf(k, estFgs);
    rawProbs.push(pLow);
    let cum = pLow;
    for (let k = lowCap + 1; k < highFloor; k += 1) {
      const pk = poissonPmf(k, estFgs);
      rawProbs.push(pk);
      cum += pk;
    }
    rawProbs.push(Math.max(0, 1 - cum));
    const probs = roundProbsTo100(rawProbs);
    return decorateOptions(labels.map((item, i) => ({ ...item, prob: probs[i] ?? 0 })));
  }

  if (questionType === 'total_tds') {
    const rawBounds = cutoffs?.tdBounds ?? DEFAULT_TD_BOUNDS;
    const lowCap = Math.max(0, Math.min(5, Math.round(rawBounds[0])));
    const highFloor = Math.max(lowCap + 2, Math.min(12, Math.round(rawBounds[1])));
    const isDefault = lowCap === DEFAULT_TD_BOUNDS[0] && highFloor === DEFAULT_TD_BOUNDS[1];

    const labels: { key: string; label: string }[] = [
      { key: `td_0_${lowCap}`, label: lowCap === 0 ? '0' : `0-${lowCap}` },
    ];
    for (let k = lowCap + 1; k < highFloor; k += 1) {
      labels.push({ key: `td_${k}`, label: `${k}` });
    }
    labels.push({ key: `td_${highFloor}_plus`, label: `${highFloor}+` });

    if (isDefault && game.defaults.total_tds.length === labels.length) {
      return decorateOptions(
        labels.map((item, i) => ({ ...item, prob: game.defaults.total_tds[i] ?? 0 }))
      );
    }

    if (game.pmfs?.tds?.length) {
      const tdPmf = game.pmfs.tds;
      const rawProbs: number[] = [];
      let pLow = 0;
      for (let k = 0; k <= lowCap && k < tdPmf.length; k += 1) pLow += tdPmf[k] ?? 0;
      rawProbs.push(pLow);
      for (let k = lowCap + 1; k < highFloor; k += 1) {
        rawProbs.push(tdPmf[k] ?? 0);
      }
      let pHigh = 0;
      for (let k = highFloor; k < tdPmf.length; k += 1) pHigh += tdPmf[k] ?? 0;
      rawProbs.push(pHigh);
      const probs = roundProbsTo100(rawProbs);
      return decorateOptions(labels.map((item, i) => ({ ...item, prob: probs[i] ?? 0 })));
    }

    // Exact analytic Poisson fallback
    const lam = Math.max(1.5, p.expected_total_tds);
    const rawProbs: number[] = [];
    let pLow = 0;
    for (let k = 0; k <= lowCap; k += 1) pLow += poissonPmf(k, lam);
    rawProbs.push(pLow);
    let cum = pLow;
    for (let k = lowCap + 1; k < highFloor; k += 1) {
      const pk = poissonPmf(k, lam);
      rawProbs.push(pk);
      cum += pk;
    }
    rawProbs.push(Math.max(0, 1 - cum));
    const probs = roundProbsTo100(rawProbs);
    return decorateOptions(labels.map((item, i) => ({ ...item, prob: probs[i] ?? 0 })));
  }

  if (questionType === 'total_points' || questionType === 'total_points_1h') {
    const is1h = questionType === 'total_points_1h';
    const defCuts = is1h ? DEFAULT_TOTAL_PTS_1H_CUTS : DEFAULT_TOTAL_PTS_CUTS;
    const rawCuts = (is1h ? cutoffs?.totalPts1hCuts : cutoffs?.totalPtsCuts) ?? defCuts;
    const [c1, c2, c3, c4] = sanitizeAscending(
      [rawCuts[0], rawCuts[1], rawCuts[2], rawCuts[3]],
      is1h ? 3 : 10,
      is1h ? 60 : 95
    ) as [number, number, number, number];
    const isDefault = arraysEqual([c1, c2, c3, c4], [...defCuts]);
    let probs = is1h ? game.defaults.total_points_1h : game.defaults.total_points;

    const pmfArr = is1h ? game.pmfs?.total_1h : game.pmfs?.total;
    if (!isDefault && pmfArr?.length) {
      const sums = [0, 0, 0, 0, 0];
      for (let pts = 0; pts < pmfArr.length; pts += 1) {
        const w = pmfArr[pts] ?? 0;
        if (pts <= c1) sums[0] += w;
        else if (pts <= c2) sums[1] += w;
        else if (pts <= c3) sums[2] += w;
        else if (pts <= c4) sums[3] += w;
        else sums[4] += w;
      }
      probs = roundProbsTo100(sums);
    } else if (!isDefault) {
      const mean = is1h ? p.eff_total_1h : p.eff_total;
      const sigma = is1h ? NFL_TOTAL_1H_STD : NFL_TOTAL_STD;
      const floorVal = is1h ? 0 : 6;
      const rng = createMulberry32(hashSeed(`tp:${questionType}:${game.game_id}:${c1}:${c2}:${c3}:${c4}`));
      const counts = [0, 0, 0, 0, 0];
      for (let i = 0; i < CLIENT_SIMS; i += 1) {
        const val = Math.max(floorVal, Math.round(sampleStudentT(rng, mean, sigma)));
        if (val <= c1) counts[0] += 1;
        else if (val <= c2) counts[1] += 1;
        else if (val <= c3) counts[2] += 1;
        else if (val <= c4) counts[3] += 1;
        else counts[4] += 1;
      }
      probs = roundProbsTo100(counts);
    }

    return decorateOptions([
      { key: 'b1', label: `0-${c1}`, prob: probs[0] ?? 0 },
      { key: 'b2', label: `${c1 + 1}-${c2}`, prob: probs[1] ?? 0 },
      { key: 'b3', label: `${c2 + 1}-${c3}`, prob: probs[2] ?? 0 },
      { key: 'b4', label: `${c3 + 1}-${c4}`, prob: probs[3] ?? 0 },
      { key: 'b5', label: `${c4 + 1}+`, prob: probs[4] ?? 0 },
    ]);
  }

  return [];
}

/**
 * Build a smart weekly Noviquiniela starter ballot.
 * Automatically matches the active week's Noviquiniela games when present,
 * and falls back cleanly to the top 6 upcoming NFL games in any future week.
 */
export const WEEKLY_BALLOT_VERSION = '2026-novi-j15-dal-sea-8plus';

const WEEKLY_SUGGESTED_SLOTS: {
  awayKw: string;
  homeKw: string;
  questionType: QuinielaQuestionType;
  cutoffs?: QuinielaCutoffs;
}[] = [
  {
    awayKw: 'Cowboys',
    homeKw: 'Seahawks',
    questionType: 'winning_margin',
    cutoffs: { marginCuts: [3, 7], includeTie: true },
  },
  { awayKw: 'Bills', homeKw: 'Patriots', questionType: 'ht_ft' },
  { awayKw: 'Texans', homeKw: 'Steelers', questionType: 'total_points' },
  { awayKw: 'Eagles', homeKw: 'Cardinals', questionType: 'total_tds' },
  { awayKw: '49ers', homeKw: 'Giants', questionType: 'first_score' },
  { awayKw: 'Bengals', homeKw: 'Browns', questionType: 'total_fgs' },
];

export function getSuggestedCutoffs(
  game: QuinielaGame,
  questionType: QuinielaQuestionType
): QuinielaCutoffs | undefined {
  const slot = WEEKLY_SUGGESTED_SLOTS.find(
    (s) =>
      s.questionType === questionType &&
      game.away_team.toLowerCase().includes(s.awayKw.toLowerCase()) &&
      game.home_team.toLowerCase().includes(s.homeKw.toLowerCase())
  );
  return slot?.cutoffs ? { ...slot.cutoffs } : undefined;
}

const ROTATING_FALLBACK_TYPES: QuinielaQuestionType[] = [
  'winning_margin',
  'ht_ft',
  'total_points',
  'total_tds',
  'first_score',
  'total_fgs',
];

export function buildDefaultBallot(games: QuinielaGame[]): QuinielaBallotItem[] {
  if (games.length === 0) return [];

  const matched: QuinielaBallotItem[] = [];
  const usedGameIds = new Set<string>();

  for (let i = 0; i < WEEKLY_SUGGESTED_SLOTS.length; i += 1) {
    const slot = WEEKLY_SUGGESTED_SLOTS[i];
    const g = games.find(
      (cand) =>
        cand.away_team.toLowerCase().includes(slot.awayKw.toLowerCase()) &&
        cand.home_team.toLowerCase().includes(slot.homeKw.toLowerCase())
    );
    if (g) {
      matched.push({
        id: `q-${i + 1}-${g.game_id}`,
        gameId: g.game_id,
        questionType: slot.questionType,
        ...(slot.cutoffs ? { cutoffs: slot.cutoffs } : {}),
      });
      usedGameIds.add(g.game_id);
    }
  }

  if (matched.length >= 4) {
    return matched;
  }

  // Generic future week: take up to 6 upcoming NFL matchups with the 6 core Noviquiniela question types
  const fallback: QuinielaBallotItem[] = [...matched];
  for (const g of games) {
    if (fallback.length >= 6) break;
    if (usedGameIds.has(g.game_id)) continue;
    const idx = fallback.length;
    fallback.push({
      id: `q-${idx + 1}-${g.game_id}`,
      gameId: g.game_id,
      questionType: ROTATING_FALLBACK_TYPES[idx % ROTATING_FALLBACK_TYPES.length],
    });
    usedGameIds.add(g.game_id);
  }
  return fallback;
}

export const QUINIELA_BALLOT_STORAGE_KEY = 'edge_quant_quiniela_ballot_v1';
export const MAX_SYNCED_QUINIELA_ITEMS = 50;

const VALID_QUINIELA_QUESTION_TYPES = new Set<QuinielaQuestionType>(
  QUINIELA_TEMPLATES.map((t) => t.type)
);

export function emptyQuinielaBallotState(): QuinielaBallotState {
  return { version: WEEKLY_BALLOT_VERSION, items: [] };
}

function sanitizeNumberTuple(
  raw: unknown,
  len: number,
  minVal: number,
  maxVal: number
): number[] | undefined {
  if (!Array.isArray(raw) || raw.length !== len) return undefined;
  const nums: number[] = [];
  for (const v of raw) {
    if (typeof v !== 'number' || !Number.isFinite(v)) return undefined;
    nums.push(Math.max(minVal, Math.min(maxVal, Math.round(v))));
  }
  return nums;
}

/**
 * Normalize cutoffs into a deterministic key order and omit empty objects so
 * `stableAccountDigest` stays immune to Firestore map key reordering.
 */
export function sanitizeQuinielaCutoffs(raw: unknown): QuinielaCutoffs | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  const c = raw as Record<string, unknown>;
  const out: QuinielaCutoffs = {};

  const margin = sanitizeNumberTuple(c.marginCuts, 2, 1, 35);
  if (margin) {
    out.marginCuts = sanitizeAscending(margin, 1, 35) as [number, number];
  }
  if (typeof c.includeTie === 'boolean') {
    out.includeTie = c.includeTie;
  }
  const totalPts = sanitizeNumberTuple(c.totalPtsCuts, 4, 10, 95);
  if (totalPts) {
    out.totalPtsCuts = sanitizeAscending(totalPts, 10, 95) as [number, number, number, number];
  }
  const totalPts1h = sanitizeNumberTuple(c.totalPts1hCuts, 4, 3, 60);
  if (totalPts1h) {
    out.totalPts1hCuts = sanitizeAscending(totalPts1h, 3, 60) as [number, number, number, number];
  }
  const tdBounds = sanitizeNumberTuple(c.tdBounds, 2, 0, 12);
  if (tdBounds) {
    const lo = Math.max(0, Math.min(5, tdBounds[0]));
    const hi = Math.max(lo + 2, Math.min(12, tdBounds[1]));
    out.tdBounds = [lo, hi];
  }
  const fgBounds = sanitizeNumberTuple(c.fgBounds, 2, 0, 9);
  if (fgBounds) {
    const lo = Math.max(0, Math.min(3, fgBounds[0]));
    const hi = Math.max(lo + 2, Math.min(9, fgBounds[1]));
    out.fgBounds = [lo, hi];
  }

  return Object.keys(out).length > 0 ? out : undefined;
}

export function areQuinielaCutoffsEqual(a?: QuinielaCutoffs, b?: QuinielaCutoffs): boolean {
  return JSON.stringify(sanitizeQuinielaCutoffs(a) ?? null) === JSON.stringify(sanitizeQuinielaCutoffs(b) ?? null);
}

/**
 * Sanitize a single ballot item into canonical key order (`id`, `gameId`,
 * `questionType`, optional `cutoffs`, optional `selectedOptionKey`).
 */
export function sanitizeQuinielaBallotItem(raw: unknown): QuinielaBallotItem | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const obj = raw as Record<string, unknown>;
  const id = typeof obj.id === 'string' ? obj.id.trim().slice(0, 128) : '';
  const gameId = typeof obj.gameId === 'string' ? obj.gameId.trim().slice(0, 128) : '';
  const qType = obj.questionType as QuinielaQuestionType;
  if (!id || !gameId || !VALID_QUINIELA_QUESTION_TYPES.has(qType)) {
    return null;
  }

  const cutoffs = sanitizeQuinielaCutoffs(obj.cutoffs);
  const rawSel =
    typeof obj.selectedOptionKey === 'string' ? obj.selectedOptionKey.trim().slice(0, 64) : '';

  return {
    id,
    gameId,
    questionType: qType,
    ...(cutoffs ? { cutoffs } : {}),
    ...(rawSel ? { selectedOptionKey: rawSel } : {}),
  };
}

/**
 * Normalize a persisted (localStorage or Firestore) weekly Quiniela ballot.
 * Auto-invalidates stale ballots from prior Noviquiniela weeks (or legacy unversioned arrays)
 * so new weekly matchups & custom range cutoffs load immediately without cross-week contamination.
 */
export function normalizeQuinielaBallotState(raw: unknown): QuinielaBallotState {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return emptyQuinielaBallotState();
  }
  const obj = raw as Record<string, unknown>;
  if (obj.version !== WEEKLY_BALLOT_VERSION || !Array.isArray(obj.items)) {
    return emptyQuinielaBallotState();
  }

  const seenIds = new Set<string>();
  const cleanItems: QuinielaBallotItem[] = [];
  for (const entry of obj.items) {
    const clean = sanitizeQuinielaBallotItem(entry);
    if (!clean || seenIds.has(clean.id)) continue;
    seenIds.add(clean.id);
    cleanItems.push(clean);
    if (cleanItems.length >= MAX_SYNCED_QUINIELA_ITEMS) break;
  }

  return {
    version: WEEKLY_BALLOT_VERSION,
    items: cleanItems,
  };
}

export function loadQuinielaBallotState(): QuinielaBallotState {
  if (typeof window === 'undefined') return emptyQuinielaBallotState();
  try {
    const raw = window.localStorage.getItem(QUINIELA_BALLOT_STORAGE_KEY);
    if (!raw) return emptyQuinielaBallotState();
    return normalizeQuinielaBallotState(JSON.parse(raw));
  } catch {
    return emptyQuinielaBallotState();
  }
}

export function saveQuinielaBallotState(state: QuinielaBallotState): void {
  if (typeof window === 'undefined') return;
  try {
    const clean = normalizeQuinielaBallotState(state);
    window.localStorage.setItem(QUINIELA_BALLOT_STORAGE_KEY, JSON.stringify(clean));
  } catch {
    // Ignore storage quota / private mode errors
  }
}
