import type { ActiveSignal, OddsHistoryResponse } from '../types';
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

export interface SignalSummaryContext {
  isTotals: boolean;
  isFirstHalf: boolean;
  isSkip: boolean;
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
  sideOpeningLine: number;
  marketRead: MarketNarrative;
  reason1Text: string;
  reason3Text: string;
  cleanedVerdictReason: string;
}

export function formatSpread(val: number): string {
  return val > 0 ? `+${val.toFixed(1)}` : val.toFixed(1);
}

export function formatOdds(val: number): string {
  const rounded = Math.round(val);
  return rounded > 0 ? `+${rounded}` : `${rounded}`;
}

export function formatMarketLine(val: number, isTotals: boolean): string {
  return isTotals ? val.toFixed(1) : formatSpread(val);
}

export function cleanVerdictReason(reason: string): string {
  return reason
    .replace(/Línea Real/g, 'Modelo')
    .replace(/\s*·\s*(Pick recomendado|Apuesta recomendada|Apuesta media unidad)\b.*$/i, '')
    .replace(/\s*\(\s*\d+(?:\.\d+)?u\s*\)/gi, '')
    .replace(/\s*·\s*Evalúa media unidad o mejor momio/i, ' · Evalúa mejor momio')
    .trim();
}

export function extractBookQuotes(
  historyData: OddsHistoryResponse | null,
  signal: ActiveSignal
): { quotes: BookQuote[]; bestBook: BookQuote | null } {
  if (!historyData) return { quotes: [], bestBook: null };
  const isTotals = signal.market === 'totals' || signal.market === 'totals_1h';
  const isFirstHalf = signal.market === 'spreads_1h' || signal.market === 'totals_1h';
  const maxLineDeviation = isTotals ? (isFirstHalf ? 12 : 18) : 8;
  const quotes: BookQuote[] = [];

  for (const [book, snaps] of Object.entries(historyData.by_bookmaker)) {
    const latest = snaps[snaps.length - 1];
    if (!latest) continue;
    let line: number;
    let odds: number;
    if (isTotals) {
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
    if (!Number.isFinite(line) || Math.abs(line - signal.side_market_line) > maxLineDeviation) {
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
    sharpConfirms,
    sharpOpposes,
    rlmConfirms,
    rlmOpposes,
  } = params;

  const flatLine = Math.abs(lineMove) < 0.25;
  const sideMoneyDiff =
    sideMoney !== null && sideBets !== null ? Math.round(sideMoney - sideBets) : null;

  if (sharpConfirms && rlmConfirms) {
    return {
      badge: 'Sharp + RLM a favor',
      tone: 'purple',
      text: `${sideLabel} concentra ${sideMoney?.toFixed(0) ?? '—'}% del dinero con ${sideBets?.toFixed(0) ?? '—'}% de los tickets${sideMoneyDiff !== null ? ` (+${sideMoneyDiff}%)` : ''} y la línea se movió en su dirección. Doble confirmación de dinero profesional.`,
    };
  }
  if (sharpConfirms) {
    return {
      badge: 'Dinero sharp a favor',
      tone: 'purple',
      text: `${sideLabel} recibe ${sideMoney?.toFixed(0) ?? '—'}% del dinero con solo ${sideBets?.toFixed(0) ?? '—'}% de los tickets${sideMoneyDiff !== null ? ` (+${sideMoneyDiff}% de brecha)` : ''}. Las apuestas grandes respaldan este lado.`,
    };
  }
  if (rlmConfirms) {
    return {
      badge: 'Movimiento inverso (RLM)',
      tone: 'teal',
      text: `Aunque solo ${sideBets?.toFixed(0) ?? '—'}% de los tickets apoyan a ${sideLabel}, la línea se ajustó a su favor. Suele reflejar respeto de la casa hacia dinero profesional.`,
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
      text: `${opponentLabel} recibe ${oppMoney.toFixed(0)}% del dinero y ${oppBets.toFixed(0)}% de los tickets, pero la línea no se movió. Cuando la casa aguanta el precio sin moverlo, suele ser acción pública.`,
    };
  }
  if (sharpOpposes || rlmOpposes) {
    return {
      badge: 'Dinero profesional en contra',
      tone: 'rose',
      text: `El flujo profesional apunta hacia ${opponentLabel}${oppMoney !== null && oppBets !== null ? ` (${oppMoney.toFixed(0)}% del dinero con ${oppBets.toFixed(0)}% de tickets)` : ''}. Conviene cautela o esperar mejor precio.`,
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
      text: `${sideLabel} concentra ${sideMoney.toFixed(0)}% del dinero y ${sideBets.toFixed(0)}% de los tickets, pero la línea sigue igual. Aquí la ventaja depende solo del modelo estadístico.`,
    };
  }
  if (sideBets !== null && sideMoney !== null) {
    return {
      badge: 'Flujo equilibrado',
      tone: 'neutral',
      text: `Mercado repartido (${sideBets.toFixed(0)}% tickets · ${sideMoney.toFixed(0)}% dinero en ${sideLabel}) sin señal sharp marcada. La decisión se apoya principalmente en el edge del modelo.`,
    };
  }
  return {
    badge: 'Sin splits disponibles',
    tone: 'neutral',
    text: 'Aún no hay porcentaje público/dinero publicado para este partido. La lectura se basa en el modelo y el movimiento de la línea.',
  };
}

export function buildSignalSummaryContext(signal: ActiveSignal): SignalSummaryContext {
  const isTotals = signal.market === 'totals' || signal.market === 'totals_1h';
  const isFirstHalf = signal.market === 'spreads_1h' || signal.market === 'totals_1h';
  const isSkip = signal.verdict === 'SKIP';
  const fmtLine = (v: number) => formatMarketLine(v, isTotals);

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
      ? 'Domo · sin clima'
      : signal.weather_condition
        ? `Clima: ${signal.weather_condition}`
        : signal.sport === 'NFL'
          ? 'Estadio abierto'
          : 'Arena cubierta';

  let restLabel: string | null = null;
  if (signal.away_rest_days !== null && signal.home_rest_days !== null) {
    if (signal.away_rest_days === signal.home_rest_days) {
      restLabel = 'Descanso parejo';
    } else if (signal.sport === 'NBA' && signal.away_rest_days <= 1) {
      restLabel = `${awayAbbr} en B2B`;
    } else if (signal.sport === 'NBA' && signal.home_rest_days <= 1) {
      restLabel = `${homeAbbr} en B2B`;
    } else {
      restLabel = `Descanso ${awayAbbr} ${signal.away_rest_days}d · ${homeAbbr} ${signal.home_rest_days}d`;
    }
  }

  const sideOpeningLine =
    signal.sides?.find((s) => s.key === signal.side_key)?.opening_line ??
    (signal.side_key === 'away' ? -signal.opening_line : signal.opening_line);

  const marketRead = buildMarketNarrative({
    sideLabel: isTotals
      ? signal.recommended_side
      : signal.recommended_team.split(' ').slice(-1)[0],
    opponentLabel: isTotals ? opponentTeam : opponentTeam.split(' ').slice(-1)[0],
    sideBets,
    sideMoney,
    oppBets,
    oppMoney,
    lineMove: signal.line_move,
    sharpConfirms,
    sharpOpposes,
    rlmConfirms,
    rlmOpposes,
  });

  const edgeSigned =
    signal.stat_edge >= 0
      ? `+${signal.stat_edge.toFixed(1)}`
      : `−${Math.abs(signal.stat_edge).toFixed(1)}`;
  const evSigned =
    signal.ev_pct >= 0
      ? `+${signal.ev_pct.toFixed(1)}%`
      : `−${Math.abs(signal.ev_pct).toFixed(1)}%`;

  const reason1Text =
    signal.stat_edge > 0.05
      ? `El modelo proyecta ${fmtLine(signal.side_fair_line)} frente al momio actual ${fmtLine(signal.side_market_line)} (${edgeSigned} pts de ventaja · Prob. ${signal.cover_prob_pct.toFixed(1)}%, EV ${evSigned}).`
      : `Sin ventaja estadística frente al momio actual (${edgeSigned} pts · Prob. ${signal.cover_prob_pct.toFixed(1)}%, EV ${evSigned}).`;

  const contextParts: string[] = [];
  if (totalInjuries > 0) {
    const adjStr =
      signal.injury_adjustment >= 0
        ? `+${signal.injury_adjustment.toFixed(1)}`
        : `−${Math.abs(signal.injury_adjustment).toFixed(1)}`;
    contextParts.push(
      `${totalInjuries} ${totalInjuries === 1 ? 'baja reportada' : 'bajas reportadas'} (${awayAbbr} −${signal.away_injury_impact.toFixed(1)} · ${homeAbbr} −${signal.home_injury_impact.toFixed(1)} · ajuste neto local ${adjStr} pts)`
    );
  } else {
    contextParts.push('Sin bajas relevantes reportadas');
  }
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
    isTotals,
    isFirstHalf,
    isSkip,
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
    sideOpeningLine,
    marketRead,
    reason1Text,
    reason3Text: `${contextParts.join(' · ')}.`,
    cleanedVerdictReason,
  };
}
