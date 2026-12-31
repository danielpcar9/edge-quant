import type { AuditedSignalRow } from '../types';

type BarRow = Pick<AuditedSignalRow, 'id' | 'clv_points' | 'commence_time' | 'timestamp'>;

export interface ClvBarsSummary<T extends BarRow> {
  /** De la más antigua a la más reciente. */
  rows: T[];
  wins: number;
  ties: number;
  losses: number;
  total: number;
  median: number;
  /**
   * Los pocos picks (1 a 3) que por sí solos suman toda la ventaja. Vacío cuando la ventaja está
   * repartida, cuando no hay ventaja o cuando la muestra es de menos de 10 picks.
   */
  carriers: T[];
}

const FLAT = 0.005;
const MIN_FOR_CARRIERS = 10;
const MAX_CARRIERS = 3;

export function summarizeClvBars<T extends BarRow>(input: T[]): ClvBarsSummary<T> {
  const at = (r: T) => new Date(r.commence_time ?? r.timestamp).getTime();
  const rows = [...input].sort((a, b) => at(a) - at(b) || a.id - b.id);
  const wins = rows.filter((r) => r.clv_points > FLAT).length;
  const losses = rows.filter((r) => r.clv_points < -FLAT).length;
  const total = rows.reduce((sum, r) => sum + r.clv_points, 0);
  const values = rows.map((r) => r.clv_points).sort((a, b) => a - b);
  const mid = values.length >> 1;
  const median =
    values.length === 0 ? 0 : values.length % 2 ? values[mid] : (values[mid - 1] + values[mid]) / 2;

  let carriers: T[] = [];
  if (rows.length >= MIN_FOR_CARRIERS && total > FLAT) {
    const best = [...rows].sort((a, b) => b.clv_points - a.clv_points).slice(0, MAX_CARRIERS);
    let sum = 0;
    const k = best.findIndex((r) => (sum += r.clv_points) >= total);
    if (k >= 0) carriers = best.slice(0, k + 1);
  }
  return { rows, wins, ties: rows.length - wins - losses, losses, total, median, carriers };
}

/** «Portland Trail Blazers +3.5» → «Blazers»; «Over 221.5» se queda igual. */
export function pickShortName(side: string): string {
  if (/^(over|under)\b/i.test(side)) return side;
  const team = side
    .replace(/\s+ML\b.*$/i, '')
    .replace(/\s*[+−-]?\d+(\.\d+)?\s*(1H)?$/i, '')
    .trim();
  return team.split(' ').slice(-1)[0] || side;
}
