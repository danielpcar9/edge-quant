# Gate M-03 · totales y moneyline: señales 2/3 «solo mercado» (pre-registro)

Escrito el 2026-12-17. Es el espejo del gate de spreads (`validation/m03_market_only_gate.md`): misma métrica, misma inferencia, mismas miradas y misma regla.
La regla no se cambia después de ver datos.
Script: `scripts/eval_m03_market_only_gate_totals_ml.py`.

No cambia el modelo, ni pesos, umbrales, priors, sigma, guardas ni veredictos. El gate solo decide si un subgrupo se sigue mostrando como accionable.

## 1. Por qué hace falta

- En spreads, la paridad API ↔ `signals_log` se cerró en `396d624` y el gate ya existe.
- En totales y moneyline estas señales ya se registran en `signals_log`, igual que en la API, pero no tenían gate.
- El veredicto de estas señales es **PICK** («2/3 · Confianza Alta · Solo Mercado», `engine/probability.py`, rama `score == 2 and not fair_line`), con tier 2 y 0.5u. No es MAYBE.

## 2. Muestra vista antes de registrar (declaración)

Esta muestra **ya se vio** antes de escribir la regla:
- la auditoría de Gemini del 17 dic 2026 (corte 19:11Z);
- la revisión de Claude sobre el export público de las 22:31Z.

Datos de `clv.json`, señales calificadas (tier 2 + RLM + Sharp):

| Mercado | n | fair_edge ≥ 0 / < 0 | Resultado | CLV E-01 medio |
|---|---|---|---|---|
| Totales (NBA, puntos) | 5 | 0 / 5 | 2-3, −0.60u | +0.444 pts |
| Moneyline (NBA 4, NHL 3, NFL 1) | 8 | 2 / 6 | 6-2, +2.20u | −1.27 pp, dominado por una señal (Raptors, −15.44 pp) |

Ids: totales 198, 211, 220, 301, 365; moneyline 275, 288, 325, 362, 364, 368, 374, 375.

**Cómo se trata:**
- La regla es la del gate de spreads, sin cambios. No se eligió ni se ajustó mirando esta muestra: ni umbrales, ni miradas, ni bloques, ni subgrupos.
- Esas filas son parte de la población y cuentan para las miradas, como cualquier otra.
- El script informa en cada mirada cuántas filas son anteriores a `SEEN_DATA_CUTOFF = 2026-12-17T22:31:26Z` (`n_used_before_registration`). Es transparencia, no un filtro: la decisión no cambia según ese número.
- Con n = 13 ningún mercado llega a la primera mirada (30), así que hoy no hay decisión posible.

## 3. Población

Filas de `signals_log` unidas con `games` que cumplen:
- `market IN ('totals', 'totals_1h', 'moneyline')`;
- `injury_shock_blocked = 0` y `stake_units > 0`;
- `tier = 2`, `rlm_detected = 1` y `sharp_money_detected = 1`;
- `timestamp < commence_time`;
- `clv_points` no nulo (ya calificada).

Tier 2 con los dos pilares de mercado es exactamente el caso 2/3 solo-mercado (RLM + Sharp, `fair_ok = False`):
- en `evaluate_total_matchup` y `evaluate_moneyline_matchup`, `score == 2` sin `fair_ok` da tier 2 / 0.5u;
- el tier 2 fair-only no tiene ningún pilar de mercado;
- el 3/3 y el fair + 1 pilar de mercado son tier 1.

**Totales y moneyline se evalúan por separado.** Nunca se mezclan entre sí ni con spreads.

## 4. Métrica, bloques y subgrupos

CLV E-01 simétrico por señal, tal como lo guarda `validation/clv_tracker.py`. Las unidades no se promedian juntas:

| Mercado | Bloque | Deportes / mercados | Unidad | `clv_method` válido |
|---|---|---|---|---|
| totales | `points` | NFL + NBA, totals y totals_1h | puntos | `line_novig_sym_v2`, `line_raw_sym_v2` |
| totales | `nhl_goals` | NHL totals | goles | `line_novig_sym_v2`, `line_raw_sym_v2` |
| moneyline | `pp` | NFL + NBA + NHL | pp sin vig | `ml_novig_prob_v1` |

NHL va en un bloque aparte dentro de totales porque un gol y un punto de NBA no son la misma escala. Es lo mismo que en spreads, donde la puck line NHL va aparte.

Subgrupos en cada bloque:
- `all`;
- `fair_edge_ge_0`: `stat_edge >= 0`;
- `fair_edge_lt_0`: `stat_edge < 0`.

`stat_edge` es el del lado tomado:
- totales: total del modelo menos la línea para OVER, o la línea menos el total del modelo para UNDER;
- moneyline: prob. de ganar del modelo menos la prob. sin vig del mercado, en pp.

## 5. Inferencia (igual que spreads)

- Media del CLV con bootstrap por bloques de día de juego (fecha ET de `commence_time`).
- B = 4,000, semilla 20261217, IC 95% por percentiles.
- **Miradas fijas:** n ∈ {30, 60, 120} por (mercado, bloque, subgrupo). Se usa la mayor mirada alcanzada y solo las primeras `n` filas en orden cronológico. Una mirada ya hecha no se reabre con filas nuevas.

## 6. Regla de decisión, por (mercado, bloque, subgrupo)

| Condición | Decisión | Acción |
|---|---|---|
| n < 30 | `insufficient_sample` | Sigue abierto, no se concluye nada y nada cambia |
| Cota superior del IC 95% < 0 en una mirada | `block` | Ese subgrupo deja de ser accionable: SKIP en `/api/signals/active` y en el evaluador, en el mismo commit y con prueba de paridad |
| Cota inferior del IC 95% > 0 | `keep_positive` | Se mantiene. Se puede decir que hay CLV positivo |
| En otro caso | `keep_inconclusive` | Se mantiene. No se dice nada a favor |

- **Sin bloqueo por ROI, por acierto ni por una sola señal.** El único criterio es el IC del CLV medio en una mirada pre-registrada.
- Estado por mercado: `BLOCK` si algún subgrupo bloquea. `KEEP` si hay al menos una decisión y ninguna bloquea. `insufficient_sample` si todavía no hay ninguna.
- **Un mercado que no llega a n = 30** queda en `insufficient_sample`: sigue abierto, sin concluir, sin tiempo límite.
- Precondición por mercado: una fila calificada con `clv_method` nulo, el legacy `line_novig_v1` o un método de otra unidad da `FAIL_PRECONDITIONS` en ese mercado. Primero se corrigen los datos; no se decide.
- Varias miradas suben un poco la probabilidad de bloquear por azar. Se acepta porque bloquear es la dirección conservadora: no muestra señales.

## 7. Cómo se corre

```bash
.venv/bin/python scripts/eval_m03_market_only_gate_totals_ml.py --db data/sports_mvp.db --out validation/m03_market_only_gate_totals_ml_results.json
```

La DB es la restaurada desde KV (`db:sports_mvp.db.gz`).
