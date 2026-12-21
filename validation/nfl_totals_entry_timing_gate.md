# Prueba de totales NFL: momento de entrada a 72 h (pre-registro)

Registrada el 2026-12-21 a las 20:30Z. La regla no se cambia después de ver datos.
Script: `scripts/eval_nfl_totals_entry_timing.py`.

No toca producción: ni emisión, ni pesos, umbrales, guardas, priors o sigma.

## 1. Hipótesis

Los totales NFL de partido completo pierden CLV porque se emiten muy temprano: más de 72 h antes del kickoff, sobre una línea que todavía no recoge lesiones ni clima.

- **H1:** el mismo lado, tomado a la línea vigente 72 h antes del kickoff, tiene mejor CLV que al emitir.
- **H0:** esperar no mejora el CLV.

La hipótesis es sobre el momento de entrada. Un resultado negativo no autoriza a tocar pesos.

## 2. Datos ya vistos (declaración)

La hipótesis salió de estas 13 señales calificadas del modelo actual (`clv.json` público, export del 2026-12-21 19:31Z). **No cuentan para la prueba.**

| id | Emisión | Partido | Lado | Horas antes | CLV | Resultado |
|---|---|---|---|---|---|---|
| 291 | 2026-12-06T21:31Z | Colts @ Eagles | UNDER 42.5 | 164 | +1.05 | ganada |
| 292 | 2026-12-06T21:31Z | Bears @ Dolphins | UNDER 43.5 | 164 | +4.17 | perdida |
| 293 | 2026-12-06T21:31Z | Bills @ Packers | UNDER 46.5 | 172 | −5.19 | perdida |
| 304 | 2026-12-07T16:31Z | Texans @ Commanders | UNDER 44.5 | 145 | −0.20 | ganada |
| 305 | 2026-12-07T19:11Z | Falcons @ Browns | UNDER 36.5 | 143 | −0.27 | perdida |
| 306 | 2026-12-07T19:11Z | Chiefs @ Bengals | UNDER 48.5 | 143 | −1.00 | perdida |
| 322 | 2026-12-10T16:31Z | Titans @ Lions | UNDER 53.5 | 73 | −0.02 | perdida |
| 344 | 2026-12-13T21:31Z | Saints @ Buccaneers | UNDER 42.5 | 164 | −0.85 | perdida |
| 345 | 2026-12-13T21:31Z | Broncos @ Raiders | OVER 43.5 | 168 | +1.26 | ganada |
| 346 | 2026-12-13T21:31Z | Lions @ Vikings | UNDER 45.5 | 172 | −1.45 | perdida |
| 349 | 2026-12-14T03:11Z | Jaguars @ Texans | OVER 47.5 | 159 | −6.78 | perdida |
| 350 | 2026-12-14T08:11Z | Bears @ Bills | UNDER 52.5 | 137 | −2.91 | perdida |
| 387 | 2026-12-17T22:51Z | Jets @ Cardinals | OVER 43.5 | 70 | −0.17 | ganada |

- Más de 72 h: n = 12, CLV medio −1.02 pts, 3-9. A 72 h o menos: n = 1, −0.17 pts, 1-0.
- También se vieron las 5 señales del modelo anterior (ids 105, 135, 172, 197 y 200) y dos señales en vivo sin calificar: UNDER 41.5 Commanders @ Vikings y UNDER 53.5 Bengals @ Colts.
- Toda señal emitida antes del registro queda fuera, calificada o no.
- No se calculó la línea a 72 h de ninguna señal ya vista.

## 3. Población

Filas de `signals_log` unidas con `games` que cumplen:
- `sport = 'NFL'`, `market = 'totals'` (partido completo; los totales 1H no entran);
- `injury_shock_blocked = 0` y `stake_units > 0`;
- `timestamp >= 2026-12-21T20:30:00Z`;
- `model_version = 'v2_ridge_passrush_rest_posinj'`, exacta. Una señal con el fallback EPA no entra;
- `timestamp < commence_time` y `clv_points` no nulo.

Si la versión del modelo de totales NFL cambia, esta prueba deja de sumar filas. La versión nueva necesita su propio registro; las muestras no se juntan.

## 4. Brazos y métrica

- **Más de 72 h** (`gt72h`): `commence_time − timestamp > 72 h`.
- **72 h o menos** (`le72h`): el resto.

**Métrica principal, una pareja por cada señal `gt72h`:**

`ganancia_72h = CLV E-01 del mismo lado a la línea de 72 h antes − CLV E-01 al emitir`

- La línea de 72 h es la última cotización de `odds_snapshots` del mismo libro de la señal en ese momento o antes.
- Las dos se comparan contra el mismo cierre sin vig y con el mismo ajuste de vig (`line_novig_sym_v2`).
- Positiva quiere decir que esperar daba mejor línea.

**Por qué en pareja y no brazo contra brazo.** `signals_log` guarda una sola señal activa por partido y mercado. Con la emisión actual, el brazo `le72h` solo recibe partidos que no dispararon antes, así que son otros partidos y casi no hay (1 de 13). La comparación directa entre brazos se reporta siempre, pero **no decide**.

También se reporta, sin decidir, cuántas señales seguirían con edge ≥ 2.0 a 72 h usando el fair de la emisión. El fair recalculado a 72 h no se guarda hoy.

## 5. Inferencia, n mínimo y miradas

- Media de `ganancia_72h` con bootstrap por bloques de semana NFL (martes a lunes, ET). B = 10,000, semilla 20261221.
- **Miradas: 30, 60 y 120 parejas.** Cada una usa el tramo más corto, en orden de kickoff, con al menos esas parejas y **8 semanas NFL distintas**.
- IC de 98.33% en cada mirada (Bonferroni: 0.05 / 3). Aquí la decisión cambiaría la emisión, así que las miradas repetidas sí se corrigen.
- La primera decisión terminal es definitiva. Las filas posteriores no la reabren.

**Potencia, sin adornos.** Con la SD del CLV vista en estas señales (3.2 pts) como referencia, el efecto mínimo detectable al 80% es de unos 1.9 pts con 30 parejas, 1.3 con 60 y 0.95 con 120. La SD de la ganancia en pareja no se conoce. Al ritmo visto (unas 6 señales por semana) y con lo que queda de temporada, la primera mirada cae en la temporada 2027.

## 6. Regla de decisión

| Resultado en una mirada | Estado | Acción |
|---|---|---|
| Menos de 30 parejas o de 8 semanas | `insufficient_sample` | Nada |
| Cota inferior > 0 **y** CLV medio a 72 h ≥ 0 | `DELAY_JUSTIFIED` | **Único resultado que justifica retrasar.** Se propone a Daniel no emitir totales NFL de partido completo antes de 72 h, en evaluador y API en el mismo commit, con prueba de paridad y versión nueva |
| Cota inferior > 0 y CLV medio a 72 h < 0 | `TIMING_CONFIRMED_NOT_SUFFICIENT` | No se retrasa: esperar mejora la línea, pero el pick sigue perdiendo contra el cierre |
| Cota superior < 0 | `EARLY_IS_BETTER` | No se retrasa. Se cierra |
| Otro caso, en 30 o 60 | `CONTINUE` | Se sigue juntando muestra |
| Otro caso, en 120 | `CLOSED_NO_CHANGE` | Se cierra sin cambio |

- No decide el ROI, ni el récord, ni una señal suelta.
- `FAIL_PRECONDITIONS`, sin decisión, si una fila trae un `clv_method` distinto de `line_novig_sym_v2`, o si con 30 o más señales `gt72h` más del 10% no tiene cotización de 72 h. Primero se corrigen los datos.
- Ningún estado cambia producción por sí solo.

## 7. Cómo se corre

```bash
.venv/bin/python scripts/eval_nfl_totals_entry_timing.py --db data/sports_mvp.db --out validation/nfl_totals_entry_timing_results.json
```

La DB es la restaurada desde KV (`db:sports_mvp.db.gz`), que ya trae la columna `model_version`.
