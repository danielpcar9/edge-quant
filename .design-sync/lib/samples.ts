/** Datos de ejemplo (instantánea pública de la app, sin lesiones) para previews y prototipos. */
import type { ActiveSignal, AuditedSignalRow, ClvValidationResponse } from '../../frontend/src/types';
import type { BankrollConfig, TrackedPick } from '../../frontend/src/utils/trackedPicks';
import { signalToTrackedPick } from '../../frontend/src/utils/trackedPicks';
import data from './samples.json';

/** Reloj fijo que acompaña a los datos: pásalo como `nowMs`. */
export const sampleNowMs: number = Date.parse(data.now);

/** Señales reales: `pick`, `maybe`, `skip` (spread), `total` (NFL), `nhl`, y `sibling*` del mismo partido que `pick`. */
export const sampleSignals = data.signals as unknown as Record<
  'pick' | 'maybe' | 'skip' | 'total' | 'nhl' | 'siblingTotal' | 'siblingMoneyline',
  ActiveSignal
>;

export const sampleAuditRows = data.audit as unknown as AuditedSignalRow[];

/** Resumen de auditoría de spreads (copia de `/data/clv.json`, sin filas). */
export const sampleClv = data.clv as unknown as ClvValidationResponse;

export const sampleBankroll: BankrollConfig = { bankrollMxn: 5000, unitPct: 1, unitMode: 'pct' };

/** Picks seguidos ficticios (resultados inventados) para la curva de banca. */
export const sampleTrackedPicks: TrackedPick[] = (
  ['win', 'loss', 'win', 'win', 'push', 'loss', 'win', 'pending'] as const
).map((result, i) => {
  const base = [sampleSignals.pick, sampleSignals.maybe, sampleSignals.total, sampleSignals.nhl][i % 4];
  return {
    ...signalToTrackedPick(base, sampleBankroll, [], i % 3 === 0 ? 1 : 0.5),
    id: `${base.market}:sample-${i}`,
    game_id: `sample-${i}`,
    commence_time: new Date(sampleNowMs - (8 - i) * 86_400_000).toISOString(),
    added_at: new Date(sampleNowMs - (9 - i) * 86_400_000).toISOString(),
    result,
  };
});
