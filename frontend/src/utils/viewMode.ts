import type { ActiveSignal } from '../types';
import { formatOdds, formatSpread, getShortTeamMascot } from './signalSummary';
import { americanToImpliedProb } from './trackedPicks';

/** Modo de vista de Partidos: «simple» (solo qué meter) o «pro» (vista completa). */
export type ViewMode = 'simple' | 'pro';

export const VIEW_MODE_STORAGE_KEY = 'edge_quant_view_mode_v1';

/** Llaves que solo existen si la persona ya usó la app (tema, picks, banca, escalera, quiniela). */
const EXISTING_USER_KEYS = [
  'edge_quant_theme',
  'edge_quant_tracked_picks_v2',
  'edge_quant_bankroll_v2',
  'edge_quant_ladder_v1',
  'edge_quant_quiniela_ballot_v1',
];

export function normalizeViewMode(raw: unknown): ViewMode | null {
  return raw === 'simple' || raw === 'pro' ? raw : null;
}

type StorageLike = Pick<Storage, 'getItem' | 'setItem'>;

/**
 * Modo inicial: el guardado si existe; si no, PRO para quien ya dejó huella en la app (conserva
 * la vista de siempre) y Simple para quien llega por primera vez. Se guarda al resolverlo para
 * que no cambie después (p. ej. al seguir su primer pick).
 */
export function resolveInitialViewMode(storage: StorageLike | null): ViewMode {
  if (!storage) return 'simple';
  try {
    const stored = normalizeViewMode(storage.getItem(VIEW_MODE_STORAGE_KEY));
    if (stored) return stored;
    const existing = EXISTING_USER_KEYS.some((k) => storage.getItem(k) !== null);
    const mode: ViewMode = existing ? 'pro' : 'simple';
    storage.setItem(VIEW_MODE_STORAGE_KEY, mode);
    return mode;
  } catch {
    return 'simple';
  }
}

export function saveViewMode(storage: StorageLike | null, mode: ViewMode): void {
  try {
    storage?.setItem(VIEW_MODE_STORAGE_KEY, mode);
  } catch {
    // Sin almacenamiento (modo privado): el modo vive solo en esta sesión.
  }
}

/**
 * 2/3 «solo mercado»: RLM y Sharp Money a favor y el modelo sin ventaja. En PRO su veredicto es PICK
 * (no se toca); en Simple no se presenta como pick del modelo sino como movimiento de mercado.
 */
export function isMarketOnlySignal(
  signal: Pick<ActiveSignal, 'verdict' | 'confluence_pillars'>
): boolean {
  const p = signal.confluence_pillars;
  return signal.verdict !== 'SKIP' && !!p && !p.fair_line && p.rlm && p.sharp_money;
}

/** Tono de la tarjeta Simple: pick del modelo, movimiento de mercado o valor justo (MAYBE). */
export type SimpleTone = 'pick' | 'market' | 'fair';

export const SIMPLE_TONE_LABEL: Record<SimpleTone, string> = {
  pick: 'PICK',
  market: 'Movimiento de mercado',
  fair: 'Valor justo, sin ventaja clara',
};

export interface SimplePick {
  /** Mercado en lenguaje llano: «Ganador», «Hándicap», «Total de puntos» (+ «· 1ª mitad»). */
  marketLabel: string;
  /** La jugada: «Gana Suns», «Suns −4.5», «Menos de 224.5». */
  pickText: string;
  /** Solo un PICK del modelo; nunca un MAYBE ni un 2/3 solo-mercado. */
  isPick: boolean;
  tone: SimpleTone;
  /** Probabilidad del modelo del lado recomendado (entero). */
  pct: number;
  /** Probabilidad de empate en la línea (se devuelve la apuesta), entero; 0 si no aplica. */
  pushPct: number;
  /** % exacto que hay que ganar para no perder a ese momio: la raya (1 − empate) / cuota. */
  needPct: number;
  odds: string;
  /** Aviso llano: el pago no compensa, gana menos de la mitad o hay que confirmar la alineación. */
  note: string | null;
}

const clampPct = (v: number) => Math.min(100, Math.max(0, Math.round(Number.isFinite(v) ? v : 0)));

/**
 * Traduce una señal a lenguaje llano. Solo reformatea lo que ya trae la señal
 * (mismo veredicto, lado, momio y probabilidad del modelo); no recalcula nada.
 */
export function buildSimplePick(
  signal: Pick<
    ActiveSignal,
    | 'sport'
    | 'market'
    | 'verdict'
    | 'verdict_reason'
    | 'home_team'
    | 'away_team'
    | 'recommended_team'
    | 'side_key'
    | 'side_market_line'
    | 'side_odds'
    | 'cover_prob_pct'
    | 'push_prob_pct'
    | 'ev_pct'
    | 'confluence_pillars'
  >
): SimplePick {
  const tone: SimpleTone = isMarketOnlySignal(signal) ? 'market' : signal.verdict === 'PICK' ? 'pick' : 'fair';
  const isTotals = signal.market.startsWith('totals');
  const isSpread = signal.market.startsWith('spreads');
  const line = signal.side_market_line;
  const pct = clampPct(signal.cover_prob_pct);
  const push = signal.push_prob_pct ?? 0;
  const team = getShortTeamMascot(
    signal.recommended_team || (signal.side_key === 'home' ? signal.home_team : signal.away_team)
  )
    .toLowerCase()
    .replace(/(^|\s)\S/g, (c) => c.toUpperCase());

  const notes = [
    // Lo mismo que PRO muestra como «Valor» negativo, dicho sin jerga.
    tone === 'market'
      ? 'El dinero fuerte se movió a este lado, pero el modelo no lo confirma.'
      : signal.ev_pct < 0
        ? 'Ojo: con el momio actual, el pago no compensa del todo el riesgo según el modelo.'
        : pct < 50
          ? 'Gana menos de la mitad de las veces, pero el momio paga de más.'
          : '',
    /alineación|revisar lesión/i.test(signal.verdict_reason ?? '') ? 'Confirma la alineación antes de entrar.' : '',
  ];

  return {
    marketLabel:
      (isTotals ? `Total de ${signal.sport === 'NHL' ? 'goles' : 'puntos'}` : isSpread ? 'Hándicap' : 'Ganador') +
      (signal.market.endsWith('_1h') ? ' · 1ª mitad' : ''),
    pickText: isTotals
      ? `${signal.side_key === 'over' ? 'Más' : 'Menos'} de ${Number.isFinite(line) ? line.toFixed(1) : '—'}`
      : isSpread
        ? `${team} ${Number.isFinite(line) ? formatSpread(line).replace('-', '−') : ''}`.trim()
        : `Gana ${team}`,
    isPick: tone === 'pick',
    tone,
    pct,
    pushPct: clampPct(push),
    needPct: (100 - push) * americanToImpliedProb(signal.side_odds),
    odds: formatOdds(signal.side_odds).replace('-', '−'),
    note: notes.filter(Boolean).join(' ') || null,
  };
}

/**
 * Por qué una jugada en SKIP no vale la pena. Rebasar la raya no basta (la app también pide
 * confirmación del mercado), así que cada una dice su motivo real. `bar` es false sin precio o sin modelo.
 */
export function simpleSkipReason(
  signal: Pick<
    ActiveSignal,
    'verdict_reason' | 'injury_shock' | 'stale_consensus' | 'odds_missing' | 'cover_prob_pct' | 'push_prob_pct' | 'side_odds'
  >
): { text: string; bar: boolean } {
  const why = signal.verdict_reason ?? '';
  if (signal.odds_missing) return { text: 'Falta el momio', bar: false };
  if (why.startsWith('Sin rating')) return { text: 'El modelo no tiene datos suficientes', bar: false };
  if (signal.injury_shock) return { text: 'La línea se movió de golpe, quizá por una lesión', bar: true };
  if (signal.stale_consensus) return { text: 'Las casas están moviendo la línea', bar: true };
  const need = (100 - (signal.push_prob_pct ?? 0)) * americanToImpliedProb(signal.side_odds);
  const text =
    signal.cover_prob_pct <= need
      ? 'No llega a la raya'
      : why.startsWith('Conflicto')
        ? 'El mercado va al otro lado'
        : /confirmación de mercado/.test(why)
          ? 'El mercado no lo confirma'
          : 'Ventaja muy chica';
  return { text, bar: true };
}

export interface SimpleGame {
  id: string;
  /** Jugadas del Top 5 de este partido, en el mismo orden. */
  plays: ActiveSignal[];
  /** Las demás del partido que la app descarta (todas las mitades). */
  skips: ActiveSignal[];
  /** Jugadas del partido fuera de este Top 5 o de este filtro: nunca se listan como descartadas. */
  more: number;
}

/** Agrupa el Top 5 por partido sin cambiar qué jugadas salen ni su orden. */
export function groupSimpleGames(plays: readonly ActiveSignal[], pool: readonly ActiveSignal[]): SimpleGame[] {
  return [...new Set(plays.map((p) => p.game_id))].map((id) => {
    const rest = pool.filter((s) => s.game_id === id);
    const mine = plays.filter((s) => s.game_id === id);
    const skips = rest.filter((s) => s.verdict === 'SKIP' || s.injury_shock);
    return {
      id,
      plays: mine,
      skips,
      more: rest.filter((s) => !skips.includes(s) && !mine.some((m) => m.market === s.market)).length,
    };
  });
}
