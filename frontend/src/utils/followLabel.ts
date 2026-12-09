import type { ActiveSignal } from '../types';
import { formatSpread, getShortTeamMascot } from './signalSummary';
import { getTeamBranding } from './teamLogos';

/**
 * Texto descriptivo para botones «Seguir»: dice exactamente qué se sigue.
 * Spread → «ATL +3.0», Moneyline → «ATL ML», Total → «Over 48.5» (1H añade «1H»).
 */
export function followTargetLabel(signal: ActiveSignal): string {
  const isTotals = signal.market === 'totals' || signal.market === 'totals_1h';
  const is1H = signal.market === 'spreads_1h' || signal.market === 'totals_1h';
  const suffix1H = is1H ? ' 1H' : '';
  if (isTotals) {
    const side = signal.side_key === 'over' ? 'Over' : 'Under';
    return `${side} ${signal.side_market_line.toFixed(1)}${suffix1H}`;
  }
  const abbr =
    getTeamBranding(signal.sport, signal.recommended_team)?.abbr ??
    getShortTeamMascot(signal.recommended_team).slice(0, 3).toUpperCase();
  if (signal.market === 'moneyline') return `${abbr} ML`;
  return `${abbr} ${formatSpread(signal.side_market_line)}${suffix1H}`;
}

export function followButtonLabel(signal: ActiveSignal, tracked: boolean): string {
  return `${tracked ? 'Siguiendo' : 'Seguir'} ${followTargetLabel(signal)}`;
}
