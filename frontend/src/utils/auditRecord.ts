import type { AuditedSignalRow, LastSignalsRecord } from '../types';

/**
 * Récord de las filas visibles en «Última al inicio», con la misma regla del servidor
 * (api/server.py:_last_signals_report): empates y picks sin momio real no entran en unidades ni retorno.
 */
export function auditRecord(
  rows: Pick<AuditedSignalRow, 'outcome' | 'profit_units' | 'stake_units' | 'odds_missing'>[]
): LastSignalsRecord {
  const rec = { count: rows.length, wins: 0, losses: 0, pushes: 0, net_units: 0, roi_pct: 0 };
  let risked = 0;
  for (const r of rows) {
    if (r.outcome === 'push') rec.pushes += 1;
    if (r.outcome !== 'win' && r.outcome !== 'loss') continue;
    if (r.outcome === 'win') rec.wins += 1;
    else rec.losses += 1;
    if (r.odds_missing) continue;
    risked += r.stake_units;
    rec.net_units += r.profit_units;
  }
  if (risked > 0) rec.roi_pct = (rec.net_units / risked) * 100;
  return rec;
}
