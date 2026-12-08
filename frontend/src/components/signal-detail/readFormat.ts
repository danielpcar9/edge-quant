import type { ActiveSignal, SideComparison } from '../../types';
import { getTeamBranding } from '../../utils/teamLogos';

export const teamAbbr = (signal: Pick<ActiveSignal, 'sport'>, team: string): string =>
  getTeamBranding(signal.sport, team)?.abbr ?? team.slice(0, 3).toUpperCase();

/** "+5.5" / "−5.5" / "0.0" with a typographic minus for display. */
export const signedLine = (v: number): string => {
  const r = Math.round(v * 10) / 10;
  if (r === 0) return '0.0';
  return r > 0 ? `+${r.toFixed(1)}` : `−${Math.abs(r).toFixed(1)}`;
};

export const signedOdds = (v: number | null | undefined): string => {
  if (v == null || !Number.isFinite(v)) return '—';
  const r = Math.round(v);
  if (r === -100 || r === 100) return '+100';
  return r > 0 ? `+${r}` : `−${Math.abs(r)}`;
};

export const pct = (p: number, digits = 1): string => `${p.toFixed(digits)}%`;

/** Short side label: "ATL +5.5" for spreads, "Over 217.5" for totals. */
export function sideLineLabel(signal: ActiveSignal, side: Pick<SideComparison, 'key' | 'team'>, line: number): string {
  if (side.key === 'over' || side.key === 'under') {
    return `${side.key === 'over' ? 'Over' : 'Under'} ${line.toFixed(1)}`;
  }
  return `${teamAbbr(signal, side.team)} ${signedLine(line)}`;
}
