# Gate M-03 — señales spreads 2/3 «solo mercado» (pre-registro)

Escrito el 2026-12-17, **antes** de que exista una sola fila de este tipo en `signals_log`.
La regla no se cambia después de ver datos. Script: `scripts/eval_m03_market_only_gate.py`.

## 1. Decisión de producto: registrar (salida a)

**Salida (a):** `evaluate_matchup` ahora registra en `signals_log` las señales spreads 2/3 solo-mercado, igual que totales y moneyline.

**Por qué (una línea):** sin registro la muestra del gate nunca crece, y (a) no rompe nada medible: la suite completa queda verde y el CLV E-01 ya cubre estas filas.

Qué cambió y qué no:
- `engine/evaluator.py:_evaluate_spread_market_only` replica 1:1 la regla de `/api/signals/active`:
  - el lado con RLM **y** Sharp Money, sin el pilar fair (edge bajo el umbral, el modelo del otro lado o sin precio real);
  - sin Injury Shock;
  - tier 2, 0.5u, veredicto de `compute_signal_verdict(fair_edge_ok=False)`;
  - `notes = verdict_reason`, el mismo formato que totales y moneyline;
  - momios reales `side_odds`/`opp_odds`. En puck line NHL hacen falta los dos precios; si falta uno, el veredicto es SKIP y no se registra.
- Sin cambios: pesos, umbrales, priors, sigma, guardas (fair-only NFL/NHL 1/3, `sp_adverse_crash`, conflicto de mercado) y el camino 3/3 / fair + 1.
- Telegram: estas señales se etiquetan `TIER 2 (MARKET ONLY: RLM + SHARP)` y no `STAT EDGE`. El edge se imprime con signo.

Efectos colaterales, iguales a los que ya tienen totales y moneyline:
- `persist_signal` guarda una sola señal activa por `(game_id, market)`. Si la primera es solo-mercado y después el mismo partido llega a 3/3, la 3/3 no se registra.
- `selection_bias` (`mae_vs_closing`, `clv_edge_slope_signals`) y el CLV agregado de spreads en `clv.json` ahora incluyen estas filas. Algunas tienen `stat_edge < 0`.

## 2. Corrección de un dato de la auditoría

El veredicto de estas señales es **PICK**, no MAYBE:
- `engine/probability.py:_evaluate_confluence_and_verdict`, rama `score == 2 and not fair_line`.
- Etiqueta: «2/3 · Confianza Alta · Solo Mercado (72%)», con tier 2 y 0.5u.

Lo confirma la prueba de regresión: la API muestra `Boston Celtics +1.5 (PICK)`.

El Top 5 (`App.tsx`), el modo Simple (`utils/viewMode.ts`, `SimpleView.tsx`) y el índice de `meta.json` (`build_signal_index`) toman `verdict` tal cual. La UI las muestra como PICK porque ese es su veredicto, no porque la UI lo promueva.

Cambiar ese veredicto (por ejemplo, a MAYBE) es otra decisión. Corresponde a este gate o a una decisión explícita, no a este arreglo.

## 3. Estado al pre-registrar

| Fuente | Spreads 2/3 solo-mercado |
|---|---|
| `clv.json` público, 100 señales spreads recientes (17 dic, 22:00Z) | **0** (tier 2 + RLM + Sharp) |
| `/data/spreads.json` + `spreads_1h.json` en vivo (17 dic, 22:00Z) | **0** emitidas |
| `signals_log` histórico (auditoría del 17 dic) | **0** |

Toda fila de la población es posterior a este arreglo. No hace falta filtro de fecha.

## 4. Población

Filas de `signals_log` unidas con `games` que cumplen:
- `market IN ('spreads','spreads_1h')`;
- `injury_shock_blocked = 0` y `stake_units > 0`;
- `tier = 2`, `rlm_detected = 1` y `sharp_money_detected = 1`;
- `timestamp < commence_time`;
- `clv_points` no nulo (ya calificada).

Tier 2 con los dos pilares de mercado es exactamente el caso 2/3 solo-mercado: el tier 2 fair-only no tiene ningún pilar de mercado y el 3/3 es tier 1.

## 5. Métrica y bloques

CLV E-01 por señal, tal como lo guarda `validation/clv_tracker.py`. Las unidades no se mezclan nunca:

| Bloque | Deportes / mercados | Unidad | `clv_method` válido |
|---|---|---|---|
| `points` | NFL + NBA, spreads y spreads_1h | puntos | `line_novig_sym_v2`, `line_raw_sym_v2` |
| `nhl_pp` | NHL puck line | pp sin vig | `pl_novig_prob_same_line_v1`, `pl_novig_prob_ml_mapped_v1` |

Subgrupos en cada bloque:
- `all`;
- `fair_edge_ge_0`: `stat_edge >= 0`;
- `fair_edge_lt_0`: `stat_edge < 0`.

`stat_edge` es la línea de mercado menos la línea del modelo del lado tomado. En NHL es la prob. de cubrir del modelo menos la prob. sin vig del mercado, en pp.

## 6. Inferencia

- Media del CLV con bootstrap por bloques de día de juego (fecha ET de `commence_time`).
- B = 4,000, semilla 20261217, IC 95% por percentiles.
- **Miradas fijas:** n ∈ {30, 60, 120} por subgrupo. Se usa la mayor mirada alcanzada y solo las primeras `n` filas en orden cronológico. Una mirada ya hecha no se reabre con filas nuevas.

## 7. Regla de decisión, por (bloque, subgrupo)

| Condición | Decisión | Acción |
|---|---|---|
| n < 30 | `insufficient_sample` | Nada |
| Cota superior del IC 95% < 0 | `block` | Ese subgrupo deja de ser accionable: SKIP en `/api/signals/active` y en el evaluador, en el mismo commit y con prueba de paridad |
| Cota inferior del IC 95% > 0 | `keep_positive` | Se mantiene. Se puede decir que hay CLV positivo |
| En otro caso | `keep_inconclusive` | Se mantiene. No se dice nada a favor |

- Estado global: `BLOCK` si algún subgrupo bloquea. `KEEP` si hay al menos una decisión y ninguna bloquea. `insufficient_sample` si todavía no hay ninguna decisión.
- Precondición: una fila calificada con `clv_method` nulo, el legacy `line_novig_v1` o un método de la otra unidad da `FAIL_PRECONDITIONS`. Primero se corrigen los datos; no se decide.
- Varias miradas suben un poco la probabilidad de bloquear por azar. Se acepta porque bloquear es la dirección conservadora: no muestra señales.
- El gate decide solo si se muestran o no. No toca pesos, umbrales, priors, sigma ni el veredicto PICK/MAYBE.

## 8. Cómo se corre

```bash
.venv/bin/python scripts/eval_m03_market_only_gate.py --db data/sports_mvp.db --out validation/m03_market_only_gate_results.json
```

La DB es la restaurada desde KV (`db:sports_mvp.db.gz`).

## 9. Verificación en producción (paso 6): CERRADA el 2026-12-21

Lo que faltaba comprobar: que las señales spreads 2/3 solo-mercado se guardan de verdad en `signals_log` y reciben CLV E-01.
Fuente: `clv.json` público (export del 2026-12-21 19:31Z), que `/api/validation/clv` arma con filas de `signals_log`.

| id | Emisión | Partido | Lado | CLV | `clv_method` | Resultado |
|---|---|---|---|---|---|---|
| 391 | 2026-12-18T04:51Z | Lakers @ Timberwolves (NBA) | Timberwolves −2.5 | −1.03 pts | `line_novig_sym_v2` | perdida |
| 393 | 2026-12-18T13:11Z | Ducks @ Wild (NHL) | Ducks +1.5 | +0.38 pp | `pl_novig_prob_same_line_v1` | ganada |
| 399 | 2026-12-19T09:11Z | Stars @ Jets (NHL) | Stars −1.5 | 0.00 pp | `pl_novig_prob_same_line_v1` | perdida |

- Las tres son posteriores a `396d624` (2026-12-17 22:08Z), tier 2, 0.5u, con RLM y Sharp.
- Las tres tienen el método válido de su bloque (§5). Ninguna es legacy ni nula, así que la precondición de §7 pasa.
- El export solo trae filas calificadas. Las pendientes no se ven ahí, y la DB de KV no se abrió para esta verificación.

**Se cierra el registro, no el gate.** Van n = 1 en `points` y n = 2 en `nhl_pp`; la primera mirada es a n = 30. El estado sigue en `insufficient_sample` y la regla no cambia.

## 10. Enmienda del 2026-12-22: señales con dato degradado fuera de la muestra limpia

Entre el 2026-12-17 10:10Z y el 2026-12-21 21:50Z la API de la NHL rechazó la consulta de uso de jugadores y las lesiones NHL usaron el respaldo fijo por posición.
Las 10 señales NHL emitidas ahí (381, 382, 392, 393, 399, 401, 405, 420, 421 y 422) llevan `signals_log.quality_flag = 'nhl_injury_usage_fallback'`.

- No se borra ni se recalcula ninguna. Siguen en `signals_log` y en `clv.json`.
- El gate las lista en `excluded_quality_flag` y no las cuenta en `n`, miradas ni decisiones.
- De las 10, solo 393 y 399 son spreads 2/3 solo-mercado. La muestra limpia de §9 queda en n = 1 (`points`) y n = 0 (`nhl_pp`).
- La exclusión depende de la fecha de emisión y del dato que faltaba, no del CLV. Se decidió viendo su CLV (+0.38 y 0.00 pp), con ninguna mirada alcanzada.
- 420 y 421 (totales NHL emitidos el 2026-12-21 10:11Z) se añadieron a la lista el mismo 2026-12-22, antes de calificarse.

La regla de §6 y §7 no cambia.
