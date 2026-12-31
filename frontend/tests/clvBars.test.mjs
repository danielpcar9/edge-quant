import assert from 'node:assert/strict';
import { test } from 'node:test';
import { pickShortName, summarizeClvBars } from '../src/utils/clvBars.ts';

const rows = (values) =>
  values.map((clv_points, i) => ({
    id: i,
    clv_points,
    commence_time: `2026-11-${String(10 + i).padStart(2, '0')}T00:00:00Z`,
    timestamp: '2026-11-01T00:00:00Z',
  }));

test('señala los pocos picks que suman toda la ventaja', () => {
  const s = summarizeClvBars(rows([4, 0.1, -0.5, 3, -0.4, 0.2, -0.3, 0.1, 0, -0.6]));
  assert.deepEqual(s.carriers.map((r) => r.clv_points), [4, 3]);
  assert.deepEqual([s.wins, s.ties, s.losses], [5, 1, 4]);
  assert.ok(Math.abs(s.total - 5.6) < 1e-9);
  assert.ok(Math.abs(s.median - 0.05) < 1e-9);
});

test('no acusa a nadie si la ventaja está repartida, es negativa o hay menos de 10 picks', () => {
  assert.equal(summarizeClvBars(rows(Array(12).fill(0.5))).carriers.length, 0);
  assert.equal(summarizeClvBars(rows([3, ...Array(11).fill(-1)])).carriers.length, 0);
  assert.equal(summarizeClvBars(rows([5, -1, -1])).carriers.length, 0);
});

test('ordena por fecha aunque lleguen al revés y soporta cero picks', () => {
  const s = summarizeClvBars(rows([1, 2, 3]).reverse());
  assert.deepEqual(s.rows.map((r) => r.clv_points), [1, 2, 3]);
  assert.deepEqual([summarizeClvBars([]).total, summarizeClvBars([]).median], [0, 0]);
});

test('nombre corto del pick', () => {
  const cases = [
    ['Portland Trail Blazers +3.5', 'Blazers'],
    ['San Francisco 49ers -3.0', '49ers'],
    ['Philadelphia 76ers ML (+120)', '76ers'],
    ['Over 221.5', 'Over 221.5'],
  ];
  for (const [side, name] of cases) assert.equal(pickShortName(side), name);
});
