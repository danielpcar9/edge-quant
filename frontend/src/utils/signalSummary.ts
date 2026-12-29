import type { ActiveSignal, EdgeUnit, OddsHistoryResponse, OddsSnapshotPoint, RecentGameItem } from '../types';
import { getTeamBranding } from './teamLogos';

export interface BookQuote {
  book: string;
  line: number;
  odds: number;
}

export interface MarketNarrative {
  badge: string;
  tone: 'teal' | 'purple' | 'amber' | 'rose' | 'neutral';
  text: string;
}

export interface SignalAxisValues {
  openingVal: number;
  currentVal: number;
  modelVal: number;
  isProbAxis: boolean;
  currentIsNoVig: boolean;
  edgeUnit: EdgeUnit;
}

export interface SignalSummaryContext {
  isMoneyline: boolean;
  isTotals: boolean;
  isFirstHalf: boolean;
  isSkip: boolean;
  edgeUnit: EdgeUnit;
  axisValues: SignalAxisValues;
  awayAbbr: string;
  homeAbbr: string;
  opponentTeam: string;
  sideBets: number | null;
  sideMoney: number | null;
  oppBets: number | null;
  oppMoney: number | null;
  rlmConfirms: boolean;
  rlmOpposes: boolean;
  sharpConfirms: boolean;
  sharpOpposes: boolean;
  totalInjuries: number;
  venueLabel: string;
  restLabel: string | null;
  goalieLabel: string | null;
  sideOpeningLine: number;
  marketRead: MarketNarrative;
  reason1Text: string;
  reason3Text: string;
  cleanedVerdictReason: string;
}

/**
 * Single definition of an "Accionable" signal, shared by the Top 5 header and
 * the Modelo vs Mercado table filter: PICK or VALOR (MAYBE) tier, never
 * blocked by an injury shock.
 */
export function isActionableSignal(signal: Pick<ActiveSignal, 'verdict' | 'injury_shock'>): boolean {
  return !signal.injury_shock && (signal.verdict === 'PICK' || signal.verdict === 'MAYBE');
}

/**
 * PICK de solo mercado: veredicto PICK con el pilar de línea justa apagado y al menos un pilar
 * de mercado encendido (dinero pro o RLM). Solo cambia la insignia visible («SOLO MERCADO»);
 * el veredicto interno, los umbrales y los stakes siguen intactos.
 */
export function isMarketOnlyPick(
  signal: Pick<ActiveSignal, 'verdict' | 'confluence_pillars'>
): boolean {
  const p = signal.confluence_pillars;
  return signal.verdict === 'PICK' && !!p && !p.fair_line && (p.sharp_money || p.rlm);
}

export function getEdgeUnit(signal: Pick<ActiveSignal, 'sport' | 'market' | 'edge_unit'>): EdgeUnit {
  if (signal.edge_unit) return signal.edge_unit;
  if (signal.market === 'moneyline') return 'prob_pct';
  if (signal.sport === 'NHL') {
    return signal.market === 'totals' ? 'goals' : 'prob_pct';
  }
  return 'pts';
}

export function formatEdgeValue(val: number, unit: EdgeUnit): string {
  const sign = val >= 0 ? '+' : '−';
  const abs = Math.abs(val);
  if (unit === 'prob_pct') return `${sign}${abs.toFixed(1)}% prob`;
  if (unit === 'goals') return `${sign}${abs.toFixed(2).replace(/0$/, '')} g`;
  return `${sign}${abs.toFixed(1)} pts`;
}

export function formatAxisEdgeLabel(
  val: number,
  unit: EdgeUnit,
  currentIsNoVig = true
): string {
  if (unit === 'prob_pct') {
    const sign = val >= 0 ? '+' : '−';
    const abs = Math.abs(val);
    return `${sign}${abs.toFixed(1)}% ${currentIsNoVig ? 'vs sin vig' : 'vs impl.'}`;
  }
  return formatEdgeValue(val, unit);
}

export function formatCompactEdgeValue(val: number, unit: EdgeUnit): string {
  const sign = val >= 0 ? '+' : '−';
  const abs = Math.abs(val);
  if (unit === 'prob_pct') return `${sign}${abs.toFixed(1)}%`;
  if (unit === 'goals') return `${sign}${abs.toFixed(2).replace(/0$/, '')}g`;
  return `${sign}${abs.toFixed(1)} pts`;
}

export function formatEdgeShortUnit(unit: EdgeUnit): string {
  if (unit === 'prob_pct') return '% prob';
  if (unit === 'goals') return 'g';
  return 'pts';
}

export function formatSpread(val: number): string {
  return val > 0 ? `+${val.toFixed(1)}` : val.toFixed(1);
}

export function normalizeAmericanOdds(val: number): number {
  const rounded = Math.round(val);
  return rounded === -100 ? 100 : rounded;
}

export function formatOdds(val: number): string {
  const rounded = normalizeAmericanOdds(val);
  return rounded > 0 ? `+${rounded}` : `${rounded}`;
}

export function probToFairAmericanOdds(probPct: number): number {
  const p = Math.min(99, Math.max(1, probPct)) / 100;
  if (p >= 0.5) {
    const am = -Math.round((100 * p) / (1 - p));
    return am === -100 ? 100 : am;
  }
  return Math.round((100 * (1 - p)) / p);
}

export type AxisProbKind = 'no_vig' | 'implied' | 'model';

export interface AxisMarkerDisplay {
  primary: string;
  secondary?: string;
  secondaryTag?: string;
}

const PROB_KIND_TAG: Record<AxisProbKind, string> = {
  no_vig: 'sin vig',
  implied: 'impl.',
  model: 'modelo',
};

export function formatAxisMarkerSecondary(disp: AxisMarkerDisplay): string | undefined {
  if (!disp.secondary) return undefined;
  return disp.secondaryTag ? `${disp.secondary} ${disp.secondaryTag}` : disp.secondary;
}

export function formatAxisMarker(params: {
  val: number;
  isProbAxis: boolean;
  isTotals: boolean;
  handicapLine?: number | null;
  explicitOdds?: number | null;
  probKind?: AxisProbKind;
}): AxisMarkerDisplay {
  const {
    val,
    isProbAxis,
    isTotals,
    handicapLine = null,
    explicitOdds = null,
    probKind,
  } = params;
  const hasExplicitOdds =
    explicitOdds !== null && Number.isFinite(explicitOdds) && explicitOdds !== 0;

  if (!isProbAxis) {
    const baseStr = isTotals ? val.toFixed(1) : formatSpread(val);
    if (hasExplicitOdds) {
      return {
        primary: `${baseStr} (${formatOdds(explicitOdds)})`,
      };
    }
    return { primary: baseStr };
  }
  const oddsNum = hasExplicitOdds ? explicitOdds : probToFairAmericanOdds(val);
  const oddsStr = formatOdds(oddsNum);
  const probStr = `${val.toFixed(1)}%`;
  const secondaryTag = probKind ? PROB_KIND_TAG[probKind] : undefined;
  if (handicapLine !== null && Number.isFinite(handicapLine)) {
    return {
      primary: `${formatSpread(handicapLine)} (${oddsStr})`,
      secondary: probStr,
      ...(secondaryTag ? { secondaryTag } : {}),
    };
  }
  return {
    primary: oddsStr,
    secondary: probStr,
    ...(secondaryTag ? { secondaryTag } : {}),
  };
}

export function formatMarketLine(val: number, isTotals: boolean, isMoneyline = false): string {
  if (isMoneyline) return `${val.toFixed(1)}%`;
  return isTotals ? val.toFixed(1) : formatSpread(val);
}

export function getSignalAxisValues(signal: ActiveSignal): SignalAxisValues {
  const edgeUnit = getEdgeUnit(signal);
  const isProbAxis = edgeUnit === 'prob_pct';
  const leadSide = signal.sides?.find((s) => s.key === signal.side_key);

  if (isProbAxis) {
    const openingVal =
      leadSide?.opening_prob ??
      leadSide?.opening_line ??
      (signal.side_key === 'away' ? 100 - signal.opening_line : signal.opening_line);
    const hasNoVigMarketProb =
      (leadSide?.market_prob !== undefined && leadSide.market_prob !== null) ||
      signal.market === 'moneyline';
    const currentVal =
      leadSide?.market_prob ??
      (signal.market === 'moneyline' ? signal.side_market_line : signal.implied_prob_pct);
    const modelVal = leadSide?.fair_prob ?? signal.cover_prob_pct;
    return {
      openingVal,
      currentVal,
      modelVal,
      isProbAxis: true,
      currentIsNoVig: hasNoVigMarketProb,
      edgeUnit,
    };
  }

  const openingVal =
    leadSide?.opening_line ??
    (signal.side_key === 'away' ? -signal.opening_line : signal.opening_line);
  return {
    openingVal,
    currentVal: signal.side_market_line,
    modelVal: signal.side_fair_line,
    isProbAxis: false,
    currentIsNoVig: false,
    edgeUnit,
  };
}

export function cleanVerdictReason(reason: string): string {
  return (
    reason
      .replace(/\s*·\s*(Pick recomendado|Apuesta recomendada|Apuesta media unidad)\b.*$/i, '')
      .replace(/\s*\(\s*\d+(?:\.\d+)?u\s*\)/gi, '')
      .replace(/\s*·\s*Evalúa media unidad o mejor momio/i, ' · Evalúa mejor momio')
      // Plain-Spanish display of backend verdict wording (no betting jargon in the UI)
      .replace(/Bloqueada por Injury Shock \(movimiento abrupto en <15 min\)/i, 'Bloqueada: noticia de lesión de último minuto (la línea se movió brusco en <15 min)')
      .replace(/Confluencia completa 3\/3/g, 'Las 3 señales a favor')
      .replace(/Línea Real \+ Sharp \+ RLM/g, 'modelo + dinero pro + línea')
      .replace(/Sharp Money \+ RLM/g, 'Dinero pro + línea')
      .replace(/RLM \+ Sharp Money/g, 'línea + dinero pro')
      .replace(
        /^Hay valor estadístico\s*\(\+(\d+(?:\.\d+)?)% EV en Línea Real,\s*sin RLM\/Sharp\)/i,
        'Solo modelo (+$1%, sin apoyo del mercado)'
      )
      .replace(/^Hay valor estadístico\b/i, 'Solo modelo')
      .replace(/sin RLM\/Sharp/g, 'sin apoyo del mercado')
      .replace(/\+(\d+(?:\.\d+)?)% EV en Línea Real/g, '+$1% según el modelo')
      .replace(/sin ventaja en Línea Real/g, 'sin ventaja del modelo')
      .replace(/en Línea Real/g, 'según el modelo')
      .replace(/Línea Real/g, 'Modelo')
      .replace(/Sharp Money/g, 'dinero pro')
      .replace(/\bRLM\b/g, 'línea a favor')
      .replace(/\+(\d+(?:\.\d+)?)% EV/g, 'valor +$1%')
      .replace(/reduce el EV/g, 'reduce el valor')
      .replace(/\bpilares\b/g, 'señales')
      .replace(/Sin confluencia suficiente/g, 'No coinciden suficientes señales')
      .trim()
  );
}

const TWO_WORD_MASCOTS = [
  'Trail Blazers',
  'Maple Leafs',
  'Red Wings',
  'Blue Jackets',
  'Golden Knights',
];

export function getShortTeamMascot(teamName: string): string {
  const trimmed = teamName.trim();
  if (!trimmed) return '';
  for (const mascot of TWO_WORD_MASCOTS) {
    if (trimmed.toLowerCase().endsWith(mascot.toLowerCase())) {
      return mascot.toUpperCase();
    }
  }
  const parts = trimmed.split(/\s+/);
  return (parts[parts.length - 1] ?? trimmed).toUpperCase();
}

export function formatCondensedPickHeadline(
  signal: Pick<
    ActiveSignal,
    'recommended_side' | 'recommended_team' | 'market' | 'sport' | 'side_market_line' | 'side_odds'
  >
): { accent: string; suffix: string; marketBadge: string } {
  const is1H = signal.market === 'spreads_1h' || signal.market === 'totals_1h';
  if (signal.market === 'totals' || signal.market === 'totals_1h') {
    const isUnder = /\bunder\b/i.test(signal.recommended_side);
    const dirLabel = isUnder ? 'UNDER' : 'OVER';
    const unitLabel = signal.sport === 'NHL' ? 'GOLES' : 'PUNTOS';
    return {
      accent: `${dirLabel} ${signal.side_market_line.toFixed(1)}`,
      suffix: `${unitLabel}${is1H ? ' 1H' : ''}`,
      marketBadge: is1H ? 'O/U 1H' : 'O/U',
    };
  }

  const shortTeam = getShortTeamMascot(signal.recommended_team || signal.recommended_side);
  if (signal.market === 'moneyline') {
    return {
      accent: `${shortTeam} ML`,
      suffix: formatOdds(signal.side_odds),
      marketBadge: 'ML',
    };
  }

  return {
    accent: `${shortTeam} ${formatSpread(signal.side_market_line)}`,
    suffix: signal.sport === 'NHL' ? 'PUCK LINE' : is1H ? 'SPREAD 1H' : 'SPREAD',
    marketBadge: is1H ? 'SPREAD 1H' : signal.sport === 'NHL' ? 'PUCK LINE' : 'SPREAD',
  };
}

/**
 * Moneyline quote tolerance vs the consensus no-vig side probability (pp), mirroring the backend flip
 * guard (`ingestors/moneyline_guard.py`): legit same-sync gaps are <= 3.3 pp NHL and <= 8.6 pp NBA, so
 * anything farther than 10 pp is dropped; a quote on the other side of 50% that is >= 4 pp away and
 * within 2 pp of the exact mirror of consensus (|p + ref − 100| <= 2) is a home/away flip and is dropped too.
 */
export const ML_QUOTE_MAX_DEVIATION_PP = 10;

export function isSuspectMoneylineQuote(sideProb: number, refSideProb: number): boolean {
  const delta = Math.abs(sideProb - refSideProb);
  // NaN fails every comparison, so a non-finite probability is treated as suspect.
  if (!(delta <= ML_QUOTE_MAX_DEVIATION_PP)) return true;
  return (sideProb - 50) * (refSideProb - 50) < 0 && delta >= 4 && Math.abs(sideProb + refSideProb - 100) <= 2;
}

export function extractBookQuotes(
  historyData: OddsHistoryResponse | null,
  signal: ActiveSignal
): { quotes: BookQuote[]; bestBook: BookQuote | null } {
  if (!historyData) return { quotes: [], bestBook: null };
  const isMoneyline = signal.market === 'moneyline';
  const isTotals = signal.market === 'totals' || signal.market === 'totals_1h';
  const isFirstHalf = signal.market === 'spreads_1h' || signal.market === 'totals_1h';
  const consensusLatest = historyData.by_bookmaker.consensus?.at(-1);
  const sideProb = (snap: OddsSnapshotPoint) =>
    signal.side_key === 'home' ? snap.home_line : (snap.away_line ?? 100 - snap.home_line);
  const mlReference = consensusLatest ? sideProb(consensusLatest) : signal.side_market_line;
  const maxLineDeviation = isMoneyline
    ? ML_QUOTE_MAX_DEVIATION_PP
    : isTotals
      ? signal.sport === 'NHL'
        ? 1.0
        : isFirstHalf
          ? 12
          : 18
      : signal.sport === 'NHL'
        ? 0.5
        : 8;
  const quotes: BookQuote[] = [];

  for (const [book, snaps] of Object.entries(historyData.by_bookmaker)) {
    const latest = snaps[snaps.length - 1];
    if (!latest) continue;
    let line: number;
    let odds: number;
    if (isMoneyline) {
      line = sideProb(latest);
      odds =
        signal.side_key === 'home'
          ? (latest.home_odds ?? -110)
          : (latest.away_odds ?? -110);
    } else if (isTotals) {
      line = latest.home_line;
      odds =
        signal.side_key === 'over'
          ? (latest.home_odds ?? -110)
          : (latest.away_odds ?? -110);
    } else if (signal.side_key === 'home') {
      line = latest.home_line;
      odds = latest.home_odds ?? -110;
    } else {
      line = latest.away_line ?? -latest.home_line;
      odds = latest.away_odds ?? -110;
    }
    // Guard against corrupt/alt-prop feed quotes (e.g. a quarter or player line leaked into full-game totals)
    // and, for Moneyline, against home/away-flipped book quotes (compared with the consensus, not the signal).
    if (isMoneyline) {
      if (isSuspectMoneylineQuote(line, mlReference)) continue;
    } else if (!Number.isFinite(line) || Math.abs(line - signal.side_market_line) > maxLineDeviation) {
      continue;
    }
    quotes.push({ book, line, odds });
  }

  if (quotes.length === 0) return { quotes, bestBook: null };

  // Prefer individual sportsbooks over synthetic 'consensus' when picking best available price
  const nonConsensus = quotes.filter((q) => q.book.toLowerCase() !== 'consensus');
  const pool = nonConsensus.length > 0 ? nonConsensus : quotes;
  const lowerLineIsBetter = isTotals && signal.side_key === 'over';

  const bestBook = [...pool].sort((a, b) => {
    if (isMoneyline) {
      return b.odds - a.odds;
    }
    const lineDiff = lowerLineIsBetter ? a.line - b.line : b.line - a.line;
    if (Math.abs(lineDiff) > 0.01) return lineDiff;
    return b.odds - a.odds;
  })[0];

  return { quotes, bestBook };
}

export function buildMarketNarrative(params: {
  sideLabel: string;
  opponentLabel: string;
  sideBets: number | null;
  sideMoney: number | null;
  oppBets: number | null;
  oppMoney: number | null;
  lineMove: number;
  openingLineText?: string | null;
  currentLineText?: string | null;
  openingOdds?: number | null;
  currentOdds?: number | null;
  sharpConfirms: boolean;
  sharpOpposes: boolean;
  rlmConfirms: boolean;
  rlmOpposes: boolean;
}): MarketNarrative {
  const {
    sideLabel,
    opponentLabel,
    sideBets,
    sideMoney,
    oppBets,
    oppMoney,
    lineMove,
    openingLineText = null,
    currentLineText = null,
    openingOdds = null,
    currentOdds = null,
    sharpConfirms,
    sharpOpposes,
    rlmConfirms,
    rlmOpposes,
  } = params;

  const flatLine = Math.abs(lineMove) < 0.25;
  const hasOddsShift =
    openingOdds !== null &&
    currentOdds !== null &&
    Number.isFinite(openingOdds) &&
    Number.isFinite(currentOdds) &&
    normalizeAmericanOdds(openingOdds) !== normalizeAmericanOdds(currentOdds);
  const oddsShiftStr = hasOddsShift
    ? `${formatOdds(openingOdds)} → ${formatOdds(currentOdds)}`
    : null;
  const lineShiftStr =
    !flatLine && openingLineText && currentLineText && openingLineText !== currentLineText
      ? `${openingLineText} → ${currentLineText}`
      : null;
  const sideMoneyDiff =
    sideMoney !== null && sideBets !== null ? Math.round(sideMoney - sideBets) : null;

  if (sharpConfirms && rlmConfirms) {
    return {
      badge: 'Profesionales + línea a favor',
      tone: 'purple',
      text: `${sideLabel} concentra ${sideMoney?.toFixed(0) ?? '—'}% del dinero con ${sideBets?.toFixed(0) ?? '—'}% de las apuestas${sideMoneyDiff !== null ? ` (+${sideMoneyDiff}%)` : ''} y ${
        flatLine && oddsShiftStr
          ? `el momio se ajustó a su favor (${oddsShiftStr})`
          : lineShiftStr
            ? `la línea se movió en su dirección (${lineShiftStr})`
            : 'la línea se movió en su dirección'
      }. Doble confirmación de dinero profesional.`,
    };
  }
  if (sharpConfirms) {
    return {
      badge: 'Dinero profesional a favor',
      tone: 'purple',
      text: `${sideLabel} recibe ${sideMoney?.toFixed(0) ?? '—'}% del dinero con solo ${sideBets?.toFixed(0) ?? '—'}% de las apuestas${sideMoneyDiff !== null ? ` (+${sideMoneyDiff}% de brecha)` : ''}. Las apuestas grandes respaldan este lado.`,
    };
  }
  if (rlmConfirms) {
    return {
      badge: 'Línea contra el público',
      tone: 'teal',
      text:
        flatLine && oddsShiftStr
          ? `Aunque solo ${sideBets?.toFixed(0) ?? '—'}% de las apuestas apoyan a ${sideLabel}, el momio se ajustó a su favor (${oddsShiftStr} sin cambiar el número de la línea). Suele reflejar respeto de la casa hacia dinero profesional.`
          : `Aunque solo ${sideBets?.toFixed(0) ?? '—'}% de las apuestas apoyan a ${sideLabel}, la línea se ajustó a su favor${lineShiftStr ? ` (${lineShiftStr})` : ''}. Suele reflejar respeto de la casa hacia dinero profesional.`,
    };
  }
  if (
    flatLine &&
    oppBets !== null &&
    oppMoney !== null &&
    oppBets >= 62 &&
    oppMoney >= 62
  ) {
    return {
      badge: 'Line freeze (público en contra)',
      tone: 'teal',
      text: `${opponentLabel} recibe ${oppMoney.toFixed(0)}% del dinero y ${oppBets.toFixed(0)}% de las apuestas, pero la línea no se movió. Cuando la casa aguanta el precio sin moverlo, suele ser acción pública.`,
    };
  }
  const oppMoneyDiff =
    oppMoney !== null && oppBets !== null ? Math.round(oppMoney - oppBets) : null;

  if (sharpOpposes && rlmOpposes) {
    return {
      badge: 'Profesionales + línea en contra',
      tone: 'rose',
      text: `${opponentLabel} concentra ${oppMoney?.toFixed(0) ?? '—'}% del dinero con ${oppBets?.toFixed(0) ?? '—'}% de las apuestas${oppMoneyDiff !== null ? ` (+${oppMoneyDiff}%)` : ''} y la línea se movió en su favor. Doble señal profesional en contra.`,
    };
  }
  if (sharpOpposes) {
    return {
      badge: 'Dinero profesional en contra',
      tone: 'rose',
      text: `${opponentLabel} concentra ${oppMoney?.toFixed(0) ?? '—'}% del dinero con solo ${oppBets?.toFixed(0) ?? '—'}% de las apuestas${oppMoneyDiff !== null ? ` (+${oppMoneyDiff}% de brecha)` : ''}. Las apuestas grandes respaldan al rival.`,
    };
  }
  if (rlmOpposes) {
    const moveDetail =
      flatLine && oddsShiftStr
        ? `el momio se movió en contra (${oddsShiftStr})`
        : lineShiftStr
          ? `la línea se movió hacia ${opponentLabel} (${lineShiftStr})`
          : `la línea se movió hacia ${opponentLabel}`;
    return {
      badge: 'Línea en contra',
      tone: 'rose',
      text:
        sideBets !== null && sideMoney !== null && oppBets !== null && oppMoney !== null
          ? `Aunque ${sideLabel} tiene ${sideBets.toFixed(0)}% de las apuestas y ${sideMoney.toFixed(0)}% del dinero (vs ${oppBets.toFixed(0)}% / ${oppMoney.toFixed(0)}% en ${opponentLabel}), ${moveDetail}. Suele reflejar dinero profesional reciente o noticia de lesión que supera el handle acumulado.`
          : `${moveDetail.charAt(0).toUpperCase()}${moveDetail.slice(1)} en sentido contrario a las apuestas del público. Conviene cautela o esperar mejor precio.`,
    };
  }
  if (
    flatLine &&
    sideBets !== null &&
    sideMoney !== null &&
    sideBets >= 65 &&
    sideMoney >= 65
  ) {
    return {
      badge: 'Línea congelada (acción pública)',
      tone: 'amber',
      text: `${sideLabel} concentra ${sideMoney.toFixed(0)}% del dinero y ${sideBets.toFixed(0)}% de las apuestas, pero la línea sigue igual. Aquí la ventaja depende solo del modelo estadístico.`,
    };
  }
  if (sideBets !== null && sideMoney !== null) {
    return {
      badge: 'Flujo equilibrado',
      tone: 'neutral',
      text:
        oppBets !== null && oppMoney !== null
          ? `Mercado repartido: ${sideLabel} (${sideBets.toFixed(0)}% apuestas · ${sideMoney.toFixed(0)}% dinero) vs ${opponentLabel} (${oppBets.toFixed(0)}% · ${oppMoney.toFixed(0)}%), sin señal clara de dinero profesional.`
          : `Mercado repartido (${sideBets.toFixed(0)}% apuestas · ${sideMoney.toFixed(0)}% dinero en ${sideLabel}) sin señal clara de dinero profesional. La decisión se apoya principalmente en la ventaja del modelo.`,
    };
  }
  return {
    badge: 'Sin splits disponibles',
    tone: 'neutral',
    text: 'Aún no hay porcentaje público/dinero publicado para este partido. La lectura se basa en el modelo y el movimiento de la línea.',
  };
}

export function buildSignalSummaryContext(signal: ActiveSignal): SignalSummaryContext {
  const isMoneyline = signal.market === 'moneyline';
  const isTotals = signal.market === 'totals' || signal.market === 'totals_1h';
  const isFirstHalf = signal.market === 'spreads_1h' || signal.market === 'totals_1h';
  const isSkip = signal.verdict === 'SKIP';
  const edgeUnit = getEdgeUnit(signal);
  const axisValues = getSignalAxisValues(signal);
  const fmtLine = (v: number) => formatMarketLine(v, isTotals, isMoneyline);

  const hasValidBets = (signal.home_bets_pct ?? 0) + (signal.away_bets_pct ?? 0) > 0;
  const hasValidMoney = (signal.home_money_pct ?? 0) + (signal.away_money_pct ?? 0) > 0;
  const isPrimarySide = signal.side_key === 'home' || signal.side_key === 'over';
  const sideBets = hasValidBets
    ? isPrimarySide
      ? signal.home_bets_pct
      : signal.away_bets_pct
    : null;
  const sideMoney = hasValidMoney
    ? isPrimarySide
      ? signal.home_money_pct
      : signal.away_money_pct
    : null;
  const oppBets = hasValidBets
    ? isPrimarySide
      ? signal.away_bets_pct
      : signal.home_bets_pct
    : null;
  const oppMoney = hasValidMoney
    ? isPrimarySide
      ? signal.away_money_pct
      : signal.home_money_pct
    : null;
  const opponentTeam = isTotals
    ? signal.side_key === 'over'
      ? 'UNDER'
      : 'OVER'
    : signal.side_key === 'home'
      ? signal.away_team
      : signal.home_team;

  const rlmConfirms = signal.rlm_detected && signal.rlm_side === signal.side_key;
  const rlmOpposes =
    signal.rlm_detected && signal.rlm_side !== null && signal.rlm_side !== signal.side_key;
  const sharpConfirms = signal.sharp_money_detected && signal.sharp_side === signal.side_key;
  const sharpOpposes =
    signal.sharp_money_detected && signal.sharp_side !== null && signal.sharp_side !== signal.side_key;

  const awayAbbr =
    getTeamBranding(signal.sport, signal.away_team)?.abbr ?? signal.away_team.slice(0, 3).toUpperCase();
  const homeAbbr =
    getTeamBranding(signal.sport, signal.home_team)?.abbr ?? signal.home_team.slice(0, 3).toUpperCase();

  const totalInjuries = signal.away_injuries.length + signal.home_injuries.length;

  const venueLabel = signal.is_neutral
    ? 'Sede neutral'
    : signal.is_indoor
      ? signal.sport === 'NHL'
        ? 'Arena de hielo'
        : 'Domo · sin clima'
      : signal.weather_condition
        ? `Clima: ${signal.weather_condition}`
        : signal.sport === 'NFL'
          ? 'Estadio abierto'
          : signal.sport === 'NHL'
            ? 'Arena de hielo'
            : 'Arena cubierta';

  let restLabel: string | null = null;
  if (signal.away_rest_days !== null && signal.home_rest_days !== null) {
    if (signal.away_rest_days === signal.home_rest_days) {
      restLabel = 'Descanso parejo';
    } else if ((signal.sport === 'NBA' || signal.sport === 'NHL') && signal.away_rest_days === 0) {
      restLabel = `${awayAbbr} jugó ayer`;
    } else if ((signal.sport === 'NBA' || signal.sport === 'NHL') && signal.home_rest_days === 0) {
      restLabel = `${homeAbbr} jugó ayer`;
    } else {
      restLabel = `Descanso ${awayAbbr} ${signal.away_rest_days}d · ${homeAbbr} ${signal.home_rest_days}d`;
    }
  }

  let goalieLabel: string | null = null;
  if (signal.sport === 'NHL' && signal.nhl_context) {
    const ag = signal.nhl_context.away_goalie;
    const hg = signal.nhl_context.home_goalie;
    const shortG = (n: string | null, conf: boolean) => {
      if (!n) return 'TBD';
      const last = n.split(' ').slice(-1)[0];
      return conf ? `${last} ✓` : `${last} (proy.)`;
    };
    if (ag || hg) {
      goalieLabel = `Porteros: ${shortG(ag, signal.nhl_context.away_goalie_confirmed)} vs ${shortG(hg, signal.nhl_context.home_goalie_confirmed)}`;
    }
  }

  const sideOpeningLine = axisValues.openingVal;

  const isNhlPuckLine = signal.sport === 'NHL' && !isTotals && !isMoneyline;
  const openMarkerDisp = formatAxisMarker({
    val: axisValues.openingVal,
    isProbAxis: axisValues.isProbAxis,
    isTotals,
    handicapLine: isNhlPuckLine ? signal.side_market_line : null,
    explicitOdds: signal.side_opening_odds ?? null,
  });
  const currMarkerDisp = formatAxisMarker({
    val: axisValues.currentVal,
    isProbAxis: axisValues.isProbAxis,
    isTotals,
    handicapLine: isNhlPuckLine ? signal.side_market_line : null,
    explicitOdds: signal.side_odds,
  });

  const marketRead = buildMarketNarrative({
    sideLabel: isTotals
      ? signal.recommended_side
      : signal.recommended_team.split(' ').slice(-1)[0],
    opponentLabel: isTotals ? opponentTeam : opponentTeam.split(' ').slice(-1)[0],
    sideBets,
    sideMoney,
    oppBets,
    oppMoney,
    lineMove: isMoneyline ? (signal.prob_move_pct ?? signal.line_move) : signal.line_move,
    openingLineText: openMarkerDisp.primary,
    currentLineText: currMarkerDisp.primary,
    openingOdds: signal.side_opening_odds ?? null,
    currentOdds: signal.side_odds,
    sharpConfirms,
    sharpOpposes,
    rlmConfirms,
    rlmOpposes,
  });

  const edgeFormatted = formatEdgeValue(signal.stat_edge, edgeUnit);
  const axisEdgeFormatted = formatAxisEdgeLabel(
    signal.stat_edge,
    edgeUnit,
    axisValues.currentIsNoVig
  );
  const evSigned =
    signal.ev_pct >= 0
      ? `+${signal.ev_pct.toFixed(1)}%`
      : `−${Math.abs(signal.ev_pct).toFixed(1)}%`;

  const probMarketRef = axisValues.currentIsNoVig ? 'sin vig del mercado' : 'implícito del momio';
  const reason1Text =
    edgeUnit === 'prob_pct'
      ? signal.stat_edge > 0.05
        ? `El modelo asigna ${axisValues.modelVal.toFixed(1)}% frente a ${axisValues.currentVal.toFixed(1)}% ${probMarketRef} (${axisEdgeFormatted} · momio ${formatOdds(signal.side_odds)}, impl. ${signal.implied_prob_pct.toFixed(1)}%, valor ${evSigned}).`
        : `Sin ventaja frente al mercado (${axisEdgeFormatted} · modelo ${axisValues.modelVal.toFixed(1)}%, impl. ${signal.implied_prob_pct.toFixed(1)}%, valor ${evSigned}).`
      : signal.stat_edge > 0.05
        ? `El modelo proyecta ${fmtLine(signal.side_fair_line)} frente al momio actual ${fmtLine(signal.side_market_line)} (${edgeFormatted} de ventaja · Prob. ${signal.cover_prob_pct.toFixed(1)}%, valor ${evSigned}).`
        : `Sin ventaja estadística frente al momio actual (${edgeFormatted} · Prob. ${signal.cover_prob_pct.toFixed(1)}%, valor ${evSigned}).`;

  const injUnit = signal.sport === 'NHL' ? 'g' : 'pts';
  const contextParts: string[] = [];
  if (totalInjuries > 0) {
    const adjStr =
      signal.injury_adjustment >= 0
        ? `+${signal.injury_adjustment.toFixed(signal.sport === 'NHL' ? 2 : 1)}`
        : `−${Math.abs(signal.injury_adjustment).toFixed(signal.sport === 'NHL' ? 2 : 1)}`;
    contextParts.push(
      `${totalInjuries} ${totalInjuries === 1 ? 'baja reportada' : 'bajas reportadas'} (${awayAbbr} −${signal.away_injury_impact.toFixed(signal.sport === 'NHL' ? 2 : 1)} · ${homeAbbr} −${signal.home_injury_impact.toFixed(signal.sport === 'NHL' ? 2 : 1)} · ajuste neto local ${adjStr} ${injUnit})`
    );
  } else {
    contextParts.push('Sin bajas relevantes reportadas');
  }
  if (goalieLabel) contextParts.push(goalieLabel);
  contextParts.push(venueLabel);
  if (restLabel) contextParts.push(restLabel);
  if (signal.key_number_crossed) {
    contextParts.push(`cruzó número clave NFL #${signal.key_number_crossed}`);
  }

  const cleanedVerdictReason =
    cleanVerdictReason(signal.verdict_reason) +
    (signal.key_number_crossed ? `. Cruzó número clave NFL #${signal.key_number_crossed}` : '') +
    '.';

  return {
    isMoneyline,
    isTotals,
    isFirstHalf,
    isSkip,
    edgeUnit,
    axisValues,
    awayAbbr,
    homeAbbr,
    opponentTeam,
    sideBets,
    sideMoney,
    oppBets,
    oppMoney,
    rlmConfirms,
    rlmOpposes,
    sharpConfirms,
    sharpOpposes,
    totalInjuries,
    venueLabel,
    restLabel,
    goalieLabel,
    sideOpeningLine,
    marketRead,
  reason1Text,
    reason3Text: `${contextParts.join(' · ')}.`,
    cleanedVerdictReason,
  };
}

export interface ProbabilityBridgeMetrics {
  modelProbPct: number;
  impliedProbPct: number;
  pushProbPct: number;
  equilibriumProbPct: number;
  gapPp: number;
  noValueLimitProbPct: number;
  noValueLimitOdds: { american: string; decimal: string } | null;
  consensusNoVigProbPct: number | null;
  sideOdds: number;
  isPositive: boolean;
  isNoValue: boolean;
}

export function computeNoVigTwoWayProbPct(
  sideOdds: number | null | undefined,
  oppOdds: number | null | undefined
): number | null {
  if (
    sideOdds === null ||
    sideOdds === undefined ||
    oppOdds === null ||
    oppOdds === undefined ||
    !Number.isFinite(sideOdds) ||
    !Number.isFinite(oppOdds) ||
    sideOdds === 0 ||
    oppOdds === 0
  ) {
    return null;
  }
  const toImplied = (am: number) => (am < 0 ? Math.abs(am) / (Math.abs(am) + 100) : 100 / (am + 100));
  const pSide = toImplied(sideOdds);
  const pOpp = toImplied(oppOdds);
  const sum = pSide + pOpp;
  if (!Number.isFinite(sum) || sum <= 0) return null;
  return Math.round((pSide / sum) * 1000) / 10;
}

export function getConsensusNoVigProbPct(signal: ActiveSignal): number | null {
  if (signal.odds_missing) return null;
  const sides = signal.sides ?? [];
  const lead = sides.find((s) => s.key === signal.side_key);
  const opp = sides.find((s) => s.key !== signal.side_key);
  if (lead?.market_prob !== undefined && lead.market_prob !== null && Number.isFinite(lead.market_prob)) {
    return Math.round(lead.market_prob * 10) / 10;
  }
  if (lead && opp && !lead.odds_missing && !opp.odds_missing) {
    return computeNoVigTwoWayProbPct(lead.odds, opp.odds);
  }
  return null;
}

/** User-facing bookmaker name: the market average feed is shown as "promedio", never "consensus". */
export function displayBookName(book: string | null | undefined): string {
  if (!book) return '';
  return book.trim().toLowerCase() === 'consensus' ? 'promedio' : book;
}

export function formatGapPp(gapPp: number): string {
  if (Math.abs(gapPp) < 0.05) return '0.0%';
  return gapPp > 0 ? `+${gapPp.toFixed(1)}%` : `−${Math.abs(gapPp).toFixed(1)}%`;
}

export function formatProbabilityBridgeGapBadge(gapPp: number, pushProbPct = 0): string {
  const target = pushProbPct >= 0.05 ? 'equilibrio' : 'impl.';
  return `${formatGapPp(gapPp)} vs ${target}`;
}

export function computeProbabilityBridgeMetrics(params: {
  modelProbPct: number;
  impliedProbPct: number;
  pushProbPct?: number;
  sideOdds: number;
  consensusNoVigProbPct?: number | null;
}): ProbabilityBridgeMetrics {
  const {
    modelProbPct,
    impliedProbPct,
    pushProbPct = 0,
    sideOdds,
    consensusNoVigProbPct = null,
  } = params;

  const pWin = Math.min(0.995, Math.max(0.005, modelProbPct / 100));
  const pPush = Math.min(0.5, Math.max(0, (pushProbPct ?? 0) / 100));
  const pLoss = Math.max(0.005, 1 - pWin - pPush);

  const equilibriumProbPct = Math.round(impliedProbPct * (1 - pPush) * 10) / 10;
  const gapPp = Math.round((modelProbPct - equilibriumProbPct) * 10) / 10;
  const noValueLimitProbPct = Math.round((pWin / (pWin + pLoss)) * 100 * 10) / 10;

  let noValueLimitOdds: { american: string; decimal: string } | null = null;
  if (pWin > 0.02 && pLoss > 0.02) {
    const bMin = pLoss / pWin;
    const dec = 1 + bMin;
    if (Number.isFinite(dec) && dec >= 1.02 && dec <= 50) {
      const amRaw = bMin < 1 ? -Math.round(100 / bMin) : Math.round(bMin * 100);
      noValueLimitOdds = {
        american: formatOdds(amRaw),
        decimal: dec.toFixed(2),
      };
    }
  }

  return {
    modelProbPct,
    impliedProbPct,
    pushProbPct,
    equilibriumProbPct,
    gapPp,
    noValueLimitProbPct,
    noValueLimitOdds,
    consensusNoVigProbPct,
    sideOdds,
    isPositive: gapPp > 0.05,
    isNoValue: gapPp <= 0,
  };
}

export interface ProofLine {
  kind: 'model' | 'market' | 'matchup' | 'context';
  text: string;
}

function getPreferredContextBullet(signal: ActiveSignal, summary: SignalSummaryContext): string | null {
  const homeCtx = signal.home_defensive_context ?? [];
  const awayCtx = signal.away_defensive_context ?? [];
  const homeShort = getTeamBranding(signal.sport, signal.home_team)?.abbr ?? summary.homeAbbr;
  const awayShort = getTeamBranding(signal.sport, signal.away_team)?.abbr ?? summary.awayAbbr;

  if (summary.isTotals) {
    const isOver = signal.side_key === 'over';
    const preferredCat = isOver ? 'vulnerability' : 'strength';
    const combined = [
      ...awayCtx.map((c) => ({ team: awayShort, item: c })),
      ...homeCtx.map((c) => ({ team: homeShort, item: c })),
    ];
    const match =
      combined.find((x) => x.item.category === preferredCat) ?? combined[0];
    if (!match) return null;
    return `Matchup: ${match.team} #${match.item.rank} (${match.item.label_es}).`;
  }

  const isHomeRec = signal.side_key === 'home';
  const oppCtx = isHomeRec ? awayCtx : homeCtx;
  const oppShort = isHomeRec ? awayShort : homeShort;
  const recCtx = isHomeRec ? homeCtx : awayCtx;
  const recShort = isHomeRec ? homeShort : awayShort;

  const oppVuln = oppCtx.find((c) => c.category === 'vulnerability');
  if (oppVuln) {
    return `Matchup: rival ${oppShort} #${oppVuln.rank} (${oppVuln.label_es}).`;
  }
  const recStr = recCtx.find((c) => c.category === 'strength');
  if (recStr) {
    return `Matchup: ${recShort} #${recStr.rank} (${recStr.label_es}).`;
  }
  const anyItem = oppCtx[0] ?? recCtx[0];
  if (!anyItem) return null;
  const teamTag = oppCtx[0] ? oppShort : recShort;
  return `Matchup: ${teamTag} #${anyItem.rank} (${anyItem.label_es}).`;
}

export function buildTopFiveProofLines(signal: ActiveSignal): [ProofLine, ProofLine] {
  const summary = buildSignalSummaryContext(signal);
  const {
    isMoneyline,
    isTotals,
    edgeUnit,
    axisValues,
    awayAbbr,
    homeAbbr,
    sideBets,
    sideMoney,
    rlmConfirms,
    sharpConfirms,
    totalInjuries,
    venueLabel,
    restLabel,
    goalieLabel,
    marketRead,
  } = summary;

  const bridge = computeProbabilityBridgeMetrics({
    modelProbPct: signal.cover_prob_pct,
    impliedProbPct: signal.implied_prob_pct,
    pushProbPct: signal.push_prob_pct,
    sideOdds: signal.side_odds,
  });
  const gapStr = formatGapPp(bridge.gapPp);
  const fmtLine = (v: number) => formatMarketLine(v, isTotals, isMoneyline);

  // Proof 1: Concrete model vs market number + probability gap
  const bridgeTarget = signal.push_prob_pct >= 0.05 ? 'equilibrio' : 'impl.';
  const line1Text =
    edgeUnit === 'prob_pct'
      ? `Modelo ${axisValues.modelVal.toFixed(1)}% vs ${axisValues.currentVal.toFixed(1)}% ${axisValues.currentIsNoVig ? 'sin vig' : 'impl.'} (${formatAxisEdgeLabel(signal.stat_edge, edgeUnit, axisValues.currentIsNoVig)} · ${gapStr} vs ${bridgeTarget}).`
      : `Modelo proyecta ${fmtLine(signal.side_fair_line)} vs ${fmtLine(signal.side_market_line)} (${formatEdgeValue(signal.stat_edge, edgeUnit)} · ${gapStr} vs ${bridgeTarget}).`;

  // Proof 2: Strongest independent corroboration (Sharp/RLM -> Matchup -> Context)
  let line2: ProofLine;
  if (sharpConfirms && rlmConfirms) {
    line2 = {
      kind: 'market',
      text: `Profesionales + línea: ${sideMoney?.toFixed(0) ?? '—'}% del dinero con ${sideBets?.toFixed(0) ?? '—'}% de las apuestas y la línea a favor.`,
    };
  } else if (sharpConfirms && sideMoney !== null && sideBets !== null) {
    const gap = Math.round(sideMoney - sideBets);
    line2 = {
      kind: 'market',
      text: `Dinero profesional: ${sideMoney.toFixed(0)}% del dinero con ${sideBets.toFixed(0)}% de las apuestas (+${gap}%).`,
    };
  } else if (rlmConfirms) {
    line2 = {
      kind: 'market',
      text: `Línea a favor aunque solo ${sideBets?.toFixed(0) ?? '—'}% del público apuesta aquí.`,
    };
  } else {
    const matchupLine = getPreferredContextBullet(signal, summary);
    if (matchupLine) {
      line2 = { kind: 'matchup', text: matchupLine };
    } else if (goalieLabel) {
      line2 = {
        kind: 'context',
        text: `${goalieLabel}${restLabel ? ` · ${restLabel}` : ''}.`,
      };
    } else if (restLabel && restLabel !== 'Descanso parejo') {
      line2 = {
        kind: 'context',
        text: `Contexto: ${restLabel}${totalInjuries > 0 ? ` · ${totalInjuries} bajas` : ` · ${venueLabel}`}.`,
      };
    } else if (totalInjuries > 0) {
      const decimals = signal.sport === 'NHL' ? 2 : 1;
      const injUnit = signal.sport === 'NHL' ? 'g' : 'pts';
      const adjStr =
        signal.injury_adjustment >= 0
          ? `+${signal.injury_adjustment.toFixed(decimals)}`
          : `−${Math.abs(signal.injury_adjustment).toFixed(decimals)}`;
      line2 = {
        kind: 'context',
        text: `Bajas: ${awayAbbr} −${signal.away_injury_impact.toFixed(decimals)} · ${homeAbbr} −${signal.home_injury_impact.toFixed(decimals)} (neto ${adjStr} ${injUnit}).`,
      };
    } else {
      line2 = {
        kind: 'context',
        text: `${marketRead.badge} · ${venueLabel}.`,
      };
    }
  }

  return [{ kind: 'model', text: line1Text }, line2];
}

export interface L10BarPoint {
  label: string;
  date: string;
  teamAbbr: string;
  isHome: boolean;
  teamScore: number;
  oppScore: number;
  value: number;
  valueLabel: string;
  outcomeLabel: string;
  outcome: 'hit' | 'miss' | 'push';
  tooltip: string;
  group?: 'away' | 'home';
}

export interface L10Series {
  title: string;
  summaryText: string;
  hits: number;
  losses: number;
  pushes: number;
  total: number;
  threshold: number | null;
  thresholdLabel?: string | null;
  higherIsHit: boolean;
  splitIndex?: number;
  leftLabel?: string;
  rightLabel?: string;
  bars: L10BarPoint[];
}

export function buildL10Series(signal: ActiveSignal): L10Series | null {
  const awayAbbr =
    getTeamBranding(signal.sport, signal.away_team)?.abbr ?? signal.away_team.slice(0, 3).toUpperCase();
  const homeAbbr =
    getTeamBranding(signal.sport, signal.home_team)?.abbr ?? signal.home_team.slice(0, 3).toUpperCase();
  const isFirstHalf = signal.market === 'spreads_1h' || signal.market === 'totals_1h';
  const isTotals = signal.market === 'totals' || signal.market === 'totals_1h';
  // Grade every bar against THIS card's bet. 1H markets use the exact 1H score (pf1/pa1);
  // games without a recorded 1H linescore are skipped instead of falling back to full-game W/L.
  const toPeriod = (games: RecentGameItem[]) =>
    isFirstHalf
      ? games
          .filter((g) => g.pf1 != null && g.pa1 != null)
          .map((g) => ({ ...g, fullPf: g.pf, fullPa: g.pa, pf: g.pf1 as number, pa: g.pa1 as number }))
      : games.map((g) => ({ ...g, fullPf: g.pf, fullPa: g.pa }));
  const homeGames = toPeriod(signal.home_recent_games ?? []);
  const awayGames = toPeriod(signal.away_recent_games ?? []);
  const periodTag = isFirstHalf ? ' 1H' : '';
  const fullScoreNote = (g: { fullPf: number; fullPa: number }) =>
    isFirstHalf ? ` · final ${g.fullPf}–${g.fullPa}` : '';

  if (isTotals) {
    const awaySlice = awayGames.slice(-5);
    const homeSlice = homeGames.slice(-5);
    const combined = [
      ...awaySlice.map((g) => ({ ...g, teamAbbr: awayAbbr, group: 'away' as const })),
      ...homeSlice.map((g) => ({ ...g, teamAbbr: homeAbbr, group: 'home' as const })),
    ];
    if (combined.length === 0) return null;

    const threshold = signal.side_market_line;
    const isOver = signal.side_key === 'over';
    const totUnit = signal.sport === 'NHL' ? 'g' : 'pts';
    let hits = 0;
    let losses = 0;
    let pushes = 0;
    const bars: L10BarPoint[] = combined.map((g) => {
      const tot = g.pf + g.pa;
      const diff = isOver ? tot - threshold : threshold - tot;
      const outcome: 'hit' | 'miss' | 'push' =
        Math.abs(diff) < 1e-6 ? 'push' : diff > 0 ? 'hit' : 'miss';
      if (outcome === 'hit') hits += 1;
      else if (outcome === 'miss') losses += 1;
      else pushes += 1;
      const outcomeLabel =
        outcome === 'push'
          ? 'Empate'
          : outcome === 'hit'
            ? `${isOver ? 'Over' : 'Under'} ${threshold.toFixed(1)}`
            : `${isOver ? 'Bajo' : 'Sobre'} ${threshold.toFixed(1)}`;
      return {
        label: g.opp,
        date: g.d,
        teamAbbr: g.teamAbbr,
        isHome: g.h === 1,
        teamScore: g.pf,
        oppScore: g.pa,
        value: tot,
        valueLabel: `${tot} ${totUnit}${periodTag}`,
        outcomeLabel,
        outcome,
        group: g.group,
        tooltip: `${g.teamAbbr} ${g.h ? 'vs' : '@'} ${g.opp} (${g.d}): ${isFirstHalf ? '1H ' : ''}${g.pf}–${g.pa} (Total${periodTag} ${tot})${fullScoreNote(g)}`,
      };
    });
    return {
      title: `L${bars.length} totales${periodTag} (${awaySlice.length}+${homeSlice.length}) vs ${threshold.toFixed(1)}`,
      summaryText: pushes > 0 ? `${hits}-${losses}-${pushes}` : `${hits}/${bars.length}`,
      hits,
      losses,
      pushes,
      total: bars.length,
      threshold,
      thresholdLabel: threshold.toFixed(1),
      higherIsHit: isOver,
      splitIndex: awaySlice.length > 0 && homeSlice.length > 0 ? awaySlice.length : undefined,
      leftLabel: awayAbbr,
      rightLabel: homeAbbr,
      bars,
    };
  }

  // Spread / Puck Line / Moneyline / Spreads 1H
  const isHomeSide = signal.side_key === 'home';
  const recGames = (isHomeSide ? homeGames : awayGames).slice(-10);
  if (recGames.length === 0) return null;
  const recAbbr = isHomeSide ? homeAbbr : awayAbbr;

  const isMl = signal.market === 'moneyline';
  // Margin needed to clear current spread (full game or 1H): margin + side_market_line > 0  <=>  margin > -side_market_line
  const threshold = isMl ? 0 : -signal.side_market_line;
  const lineStr = formatSpread(signal.side_market_line);
  let hits = 0;
  let losses = 0;
  let pushes = 0;

  const bars: L10BarPoint[] = recGames.map((g) => {
    const margin = g.pf - g.pa;
    const diff = margin - threshold;
    const outcome: 'hit' | 'miss' | 'push' =
      Math.abs(diff) < 1e-6 ? 'push' : diff > 0 ? 'hit' : 'miss';
    if (outcome === 'hit') hits += 1;
    else if (outcome === 'miss') losses += 1;
    else pushes += 1;
    const signM = margin > 0 ? `+${margin}` : margin < 0 ? `−${Math.abs(margin)}` : '0';
    const outcomeLabel =
      outcome === 'push'
        ? 'Empate'
        : isMl
          ? outcome === 'hit'
            ? 'Ganó'
            : 'Perdió'
          : outcome === 'hit'
            ? `Cubrió ${lineStr}`
            : `No cubrió ${lineStr}`;
    return {
      label: g.opp,
      date: g.d,
      teamAbbr: recAbbr,
      isHome: g.h === 1,
      teamScore: g.pf,
      oppScore: g.pa,
      value: margin,
      valueLabel: `${signM}${periodTag}`,
      outcomeLabel,
      outcome,
      tooltip: `${recAbbr} ${g.h ? 'vs' : '@'} ${g.opp} (${g.d}): ${isFirstHalf ? '1H ' : ''}${g.pf}–${g.pa} (${margin > 0 ? `+${margin}` : margin})${fullScoreNote(g)}`,
    };
  });

  const title =
    signal.market === 'moneyline'
      ? `L${bars.length} ganados · ${recAbbr}`
      : `L${bars.length} ${recAbbr}${periodTag} vs ${lineStr}`;

  const thresholdLabel = isMl
    ? '0'
    : threshold > 0
      ? `+${threshold.toFixed(1)}`
      : threshold < 0
        ? `−${Math.abs(threshold).toFixed(1)}`
        : '0';

  return {
    title,
    summaryText: pushes > 0 ? `${hits}-${losses}-${pushes}` : `${hits}/${bars.length}`,
    hits,
    losses,
    pushes,
    total: bars.length,
    threshold,
    thresholdLabel,
    higherIsHit: true,
    bars,
  };
}
