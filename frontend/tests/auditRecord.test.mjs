import assert from 'node:assert/strict';
import test from 'node:test';
import { auditRecord } from '../src/utils/auditRecord.ts';

const row = (outcome, profit_units, extra = {}) => ({ outcome, profit_units, stake_units: 0.5, ...extra });

test('auditRecord sigue las filas filtradas y excluye empates y picks sin momio de unidades y retorno', () => {
  const pro = [row('win', 0.44), row('loss', -0.5), row('push', 0)];
  const stats = [row('win', 0, { odds_missing: true }), row('loss', -0.5)];
  const r = auditRecord(pro);
  assert.deepEqual([r.count, r.wins, r.losses, r.pushes], [3, 1, 1, 1]);
  assert.ok(Math.abs(r.net_units + 0.06) < 1e-9 && Math.abs(r.roi_pct + 6) < 1e-9);
  const all = auditRecord([...pro, ...stats]);
  assert.deepEqual([all.count, all.wins, all.losses], [5, 2, 2]);
  assert.ok(Math.abs(all.net_units + 0.56) < 1e-9 && Math.abs(all.roi_pct + (0.56 / 1.5) * 100) < 1e-9);
  assert.equal(auditRecord([]).count, 0);
  assert.equal(auditRecord([row('win', 0, { odds_missing: true })]).roi_pct, 0);
});
