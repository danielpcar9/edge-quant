import type { ActiveSignal } from '../types';
import { formatOdds, formatSpread, getShortTeamMascot } from './signalSummary';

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

export interface SimpleSide {
  /** Nombre corto del equipo («SUNS») o del lado del total («Más de 224.5»). */
  name: string;
  /** «Visitante» / «Local» en mercados de equipo; null en totales. */
  role: 'Visitante' | 'Local' | null;
  team: string | null;
  /** Línea del hándicap de ese lado («−4.5»); null en Ganador y totales. */
  line: string | null;
  /** Probabilidad del modelo en % entero. */
  pct: number;
  recommended: boolean;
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
  /** Mercado en lenguaje llano: «Ganador», «Hándicap», «Más/Menos puntos» (+ «· 1ª mitad»). */
  marketLabel: string;
  /** Lado recomendado: «Ganador: SUNS», «Hándicap: SUNS −4.5», «Más de 224.5 puntos». */
  pickText: string;
  /** Solo un PICK del modelo; nunca un MAYBE ni un 2/3 solo-mercado. */
  isPick: boolean;
  tone: SimpleTone;
  /** Probabilidad del lado recomendado (entero). */
  pct: number;
  /** Probabilidad de empate en la línea (se devuelve la apuesta), entero; 0 si no aplica. */
  pushPct: number;
  odds: string;
  sides: [SimpleSide, SimpleSide];
  /** Aviso llano cuando el pago no compensa (valor negativo) o el lado gana menos de la mitad. */
  note: string | null;
}

const clampPct = (v: number) => Math.min(100, Math.max(0, Math.round(Number.isFinite(v) ? v : 0)));

/**
 * Traduce una señal del Top 5 a lenguaje llano. Solo reformatea lo que ya trae la señal
 * (mismo veredicto, lado, momio y probabilidad del modelo); no recalcula nada.
 */
export function buildSimplePick(
  signal: Pick<
    ActiveSignal,
    | 'sport'
    | 'market'
    | 'verdict'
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
  const isTotals = signal.market === 'totals' || signal.market === 'totals_1h';
  const isSpread = signal.market === 'spreads' || signal.market === 'spreads_1h';
  const is1H = signal.market === 'spreads_1h' || signal.market === 'totals_1h';
  const unit = signal.sport === 'NHL' ? 'goles' : 'puntos';
  const halfSuffix = is1H ? ' · 1ª mitad' : '';

  const pct = clampPct(signal.cover_prob_pct);
  const pushPct = clampPct(signal.push_prob_pct ?? 0);
  // Del resto de los enteros ya redondeados: lado + otro lado + empate suman siempre 100.
  const otherPct = clampPct(100 - pct - pushPct);
  const line = signal.side_market_line;

  let sides: [SimpleSide, SimpleSide];
  let pickText: string;
  let marketLabel: string;

  if (isTotals) {
    const lineStr = Number.isFinite(line) ? line.toFixed(1) : '—';
    const overRec = signal.side_key === 'over';
    sides = [
      { name: `Más de ${lineStr}`, role: null, team: null, line: null, pct: overRec ? pct : otherPct, recommended: overRec },
      { name: `Menos de ${lineStr}`, role: null, team: null, line: null, pct: overRec ? otherPct : pct, recommended: !overRec },
    ];
    marketLabel = `Más/Menos ${unit}${halfSuffix}`;
    pickText = `${overRec ? 'Más' : 'Menos'} de ${lineStr} ${unit}`;
  } else {
    const homeRec = signal.side_key === 'home';
    const recLine = isSpread && Number.isFinite(line) ? formatSpread(line).replace('-', '−') : null;
    const oppLine = isSpread && Number.isFinite(line) ? formatSpread(-line).replace('-', '−') : null;
    const mk = (team: string, role: 'Visitante' | 'Local', rec: boolean): SimpleSide => ({
      name: getShortTeamMascot(team),
      role,
      team,
      line: rec ? recLine : oppLine,
      pct: rec ? pct : otherPct,
      recommended: rec,
    });
    sides = [mk(signal.away_team, 'Visitante', !homeRec), mk(signal.home_team, 'Local', homeRec)];
    const recName = getShortTeamMascot(signal.recommended_team || (homeRec ? signal.home_team : signal.away_team));
    marketLabel = (isSpread ? 'Hándicap' : 'Ganador') + halfSuffix;
    pickText = isSpread ? `Hándicap: ${recName} ${recLine ?? ''}`.trim() : `Ganador: ${recName}`;
  }

  return {
    marketLabel,
    pickText,
    isPick: tone === 'pick',
    tone,
    pct,
    pushPct,
    odds: formatOdds(signal.side_odds).replace('-', '−'),
    sides,
    // Lo mismo que PRO muestra como «Valor» negativo, dicho sin jerga.
    note:
      tone === 'market'
        ? 'El dinero fuerte se movió a este lado, pero el modelo no lo confirma.'
        : signal.ev_pct < 0
        ? 'Ojo: con el momio actual, el pago no compensa del todo el riesgo según el modelo.'
        : pct < 50
          ? 'Gana menos de la mitad de las veces, pero el momio paga de más.'
          : null,
  };
}
