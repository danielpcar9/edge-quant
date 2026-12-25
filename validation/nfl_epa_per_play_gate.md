# Gate: EPA por jugada (nflverse) como insumo del modelo NFL

Pre-registrado el 2026-12-25, antes de calcular ningún resultado del candidato. Las secciones 1 a 8 no se editan después de correr. El resultado va en la sección 9.
Rama `claude/quirky-volta-d95v43`. Producción no cambia.

## 1. Qué se sabe antes de correr (divulgación)

**La premisa «hoy trabaja con puntos y ratings» es solo parcialmente cierta.** El baseline ya usa EPA de nflverse:
- **Spreads y Moneyline:** el objetivo del ridge es `0.5 · margen + 0.5 · 1.2 · (diferencia de EPA ofensivo total, pase + carrera)` (`engine/ridge_ratings.py`, `solve_nfl_points_ratings`).
- **Totales:** tres ridges por ataque: puntos, **suma** de EPA de pase y **suma** de EPA de carrera, con pesos 0.3099 / 0.2846 / 0.1165 (`NFL_TOTAL_RIDGE_MAPPING`).

Lo nuevo es la **tasa por jugada** (eficiencia sin volumen) y, en spreads, separar ataque y defensa. No es una fuente de datos nueva.

**Vecino ya rechazado.** El 2026-12-14 se rechazó dividir pase/carrera **en el EPA del ridge de spreads** (`validation/nfl_spread_epa_split_oos_results.json`: MAE vs cierre −0.002 n.s., MSE vs final +0.42 peor). Ese rechazo era del rating, no de lesiones. Este gate no cambia el objetivo ni los pesos del ridge: suma un término aparte. Aun así comparte información con aquel, y un rechazo aquí cierra también esta vía.

**Diagnóstico visto antes de registrar (sin candidato).** Hora del opener de ESPN: regresión de `cierre − apertura` del spread sobre la sorpresa (resultado − cierre) de los últimos 3 partidos de cada equipo, semanas ≥ 5. Si la apertura se publicó antes de esos partidos, la línea reacciona a ellos.

| Temporada | n | t sorpresa −1 | t sorpresa −2 | t sorpresa −3 | Uso |
|---|---|---|---|---|---|
| 2023 | 192 | 1.22 | −0.94 | −1.58 | CLV válido |
| 2024 | 221 | 0.87 | −0.12 | −1.03 | CLV válido |
| 2025 | 221 | **5.24** | 1.66 | 0.63 | apertura anticipada: excluida |
| 2026 | 161 | 1.89 | **3.30** | **2.75** | apertura anticipada: excluida |

## 2. Baseline

- **Spreads: `PROD_NFL_SPREAD_v1`** = `NFL_SIDE_MODEL_VERSION = v1_points_ridge_rest_inj050`: ridge de puntos (HL 16, α 8, prior 0.9 con 50% mercado, HFA 1.5), lesiones 0.5× con cap 4.5 y descanso.
- **Totales: `PROD_NFL_TOTAL_v2`** = `NFL_TOTAL_MODEL_VERSION = v2_ridge_passrush_rest_posinj`: ridge de totales, ritmo, zona roja, lesiones posicionales por jugador, clima y descanso.

Los dos se replayean de forma causal con los harness existentes (`eval_nfl_ratings_oos.py`, `eval_nfl_totals_injury_parity_oos.py`), sin tocar constantes.

## 3. Rasgos (cuatro por equipo, ninguno más)

EPA/pase ofensivo, EPA/pase defensivo permitido, EPA/carrera ofensivo, EPA/carrera defensivo permitido.

- Jugadas: `play_type ∈ {pass, run}`, `epa` y `posteam` no nulos, igual que `ingestors/stats_nfl.py:_nfl_game_epa_split`. Dato por partido y ataque: `Σ EPA / nº de jugadas` de ese tipo.
- Rating por equipo: el solver de producción `solve_nfl_total_ratings` (ataque y defensa ajustados por rival) con las constantes de producción: **HL 16 semanas aplicado una vez**, α 4, prior 0.9 × final de la temporada anterior, penalización mu/h 1.0. Sin rejilla.
- Partido de la semana w: solo semanas < w de esa temporada, más la temporada anterior completa.

## 4. Candidato (una sola configuración por mercado)

- **Spread:** `margen = PROD + Σ_k b_k · (rasgo_k local − rasgo_k visitante)`. 4 coeficientes, sin intercepto (el margen es antisimétrico).
- **Total:** `total = redondeo(PROD sin redondear + b_0 + Σ_k b_k · (rasgo_k local + rasgo_k visitante), 1)`. 4 coeficientes más intercepto.
- `b` = OLS del residuo `cierre − PROD`, ajustado solo con las temporadas 2018..S−1.

No se prueban otras combinaciones, ponderaciones, interacciones ni objetivos, salga lo que salga.

**Control, informativo:** la misma regresión del residuo con los ratings que producción ya tiene (spread: diferencia de `power_rating`; total: indoor + puntos + pase + carrera). Dice si una mejora viene del EPA por jugada o de recalibrar.

## 5. Datos y walk-forward

- nflverse: play-by-play, lesiones y `games.csv`, 2017–2026. Partidos REG + POST terminados con línea de cierre.
- Test S = 2021, 2022, 2023, 2024, 2025, 2026. Ajuste en 2018..S−1.
- Mínimos: ≥ 150 partidos por fold (MAE), ≥ 150 partidos con apertura válida por fold de CLV.

**CLV E-01.** `line_clv_symmetric` (`line_novig_sym_v2`): entrada a la apertura de ESPN BET (proveedor 58) y cierre del mismo libro, ambos con sus dos precios.
- Solo folds **2023 y 2024**, por la tabla de la sección 1. Los openers de Action Network siguen vetados (AGENTS: son anteriores a los insumos) y ESPN no publica la hora de la apertura.
- Línea de entrada de ambos brazos **sin lesiones ni clima**: no se conocían con certeza a la apertura.
- Dispara cada brazo por su cuenta: `|fair − apertura| ≥ 1.5` en spreads (`nfl_edge_threshold`) y `≥ 2.0` en totales (`nfl_total_edge_threshold`). Son inclinaciones del modelo, no señales emitidas: producción bloquea el 1/3 solo-modelo en spreads NFL.
- Delta = CLV medio de los disparos del candidato − CLV medio de los del baseline.

## 6. Pruebas previas (si una falla: `FAIL_PRECONDITIONS`, sin veredicto de modelo)

1. **Paridad del baseline:** spread contra la ingesta de producción ≤ 0.01; total contra `calculate_nfl_fair_line` = 0.0.
2. **Paridad entrenar/servir:** los rasgos calculados desde el play-by-play recortado a semanas < w, como lo haría el sync, son iguales a los del replay (≤ 1e-9) en todas las temporadas y semanas.
3. **No-fuga por envenenamiento:** se sustituye el EPA de todas las jugadas de semanas ≥ w por valores absurdos; los rasgos de la semana w no cambian (diferencia 0.0).
4. **No-fuga por fecha:** todo partido usado para la semana w se jugó antes del día de cada partido de la semana w.
5. **Candidato nulo:** con `b = 0` el candidato es idéntico al baseline (0.0).

Cada prueba debe revisar ≥ 1 fila; con 0 filas falla.

## 7. Métricas

- **Primarias:** MAE contra el cierre (`games.csv`) y CLV E-01.
- **Guardas:** MAE vs marcador final, Brier y Log-Loss de cubrir / over con el prior y σ de producción, y Brier / Log-Loss de Moneyline (solo spreads).
- IC95 pareado por bloques de **día de partido**, B = 4,000, semilla 7. Se informa también el IC por semana de temporada; no decide.
- CLV: además, sin los equipos que jugaron lunes la semana previa (la apertura pudo salir antes de ese partido). Informativo.

## 8. Regla (spreads y totales se deciden por separado)

`PROMOTE` solo si se cumple **todo**:
1. MAE vs cierre: IC95 entero < 0.
2. CLV E-01: IC95 entero > 0.
3. Folds de MAE: delta ≤ 0 en ≥ 4/6, ninguno con delta > +0.05 pts y ninguno significativamente peor.
4. Folds de CLV: ninguno significativamente peor ni con delta < −0.25 pts.
5. Ninguna guarda significativamente peor.

En otro caso, `REJECTED`: se documenta y se cierra, sin buscar otras combinaciones. Mejorar solo el MAE no basta. `PROMOTE` tampoco cambia producción: solo permite proponer el cambio.

**Limitaciones conocidas de antemano:**
- Las constantes de producción (config del ridge, mapping de totales, descanso) se eligieron mirando 2018–2026, incluidas las temporadas de test. Eso favorece al baseline.
- El CLV descansa en 2 folds: tiene poca potencia, y un resultado n.s. no prueba ausencia de efecto. La regla lo rechaza igual.
- El modelo EPA de nflverse se entrenó con temporadas posteriores a algunas jugadas. Afecta por igual al baseline.

## 9. Resultado (2026-12-25). Pre-registro: commit `7a412d7`; B = 4,000 por día de partido

**Veredicto: spreads `REJECTED`, totales `REJECTED`.** Producción no cambia y no se prueban otras combinaciones.

Harness `scripts/eval_nfl_epa_per_play_oos.py` y artefacto `validation/nfl_epa_per_play_oos_results.json`, los dos en la rama `claude/quirky-volta-d95v43`.

**Pruebas previas: pasan todas.** Spread contra la ingesta de producción 0.0099; total contra el motor 0.0 en 2,499 partidos; entrenar/servir ≤ 2e-15 y envenenamiento 0.0 en 6,112 equipo-semanas; 0 violaciones de fecha en 2,355 partidos; candidato nulo 0.0. Mínimos cumplidos. Entrenamiento del primer fold: 803 partidos.

### Baseline y candidato, test 2021–2026 (delta negativo = mejor, salvo en CLV; * = el IC95 no cruza cero)

| Mercado | Métrica | n | Baseline | Candidato | Delta | IC95 |
|---|---|---|---|---|---|---|
| Spread | **MAE vs cierre** (primaria) | 1,649 | 2.192 | 2.187 | −0.005 | [−0.028, +0.019] |
| Spread | **CLV E-01, pts** (primaria) | 472 | +0.280 | +0.216 | −0.065 | [−0.190, +0.039] |
| Spread | MAE vs final | 1,649 | 10.059 | 10.028 | −0.031* | [−0.058, −0.003] |
| Spread | Brier cubrir | 1,609 | 0.25117 | 0.25082 | −0.00035* | [−0.00067, −0.00003] |
| Spread | Log-Loss cubrir | 1,609 | 0.69551 | 0.69481 | −0.00070* | [−0.00134, −0.00005] |
| Spread | Brier Moneyline | 1,643 | 0.21365 | 0.21342 | −0.00023 | [−0.00049, +0.00004] |
| Spread | Log-Loss Moneyline | 1,643 | 0.61523 | 0.61472 | −0.00051 | [−0.00111, +0.00009] |
| Total | **MAE vs cierre** (primaria) | 1,649 | 1.917 | 1.884 | −0.033* | [−0.064, −0.004] |
| Total | **CLV E-01, pts** (primaria) | 476 | +0.497 | +0.460 | −0.036 | [−0.158, +0.078] |
| Total | MAE vs final | 1,649 | 10.532 | 10.538 | +0.005 | [−0.023, +0.033] |
| Total | Brier over | 1,636 | 0.25116 | 0.25131 | +0.00015 | [−0.00015, +0.00045] |
| Total | Log-Loss over | 1,636 | 0.69549 | 0.69578 | +0.00030 | [−0.00029, +0.00090] |

En CLV, n = partidos con apertura y cierre válidos. Disparos baseline / candidato: spread 258 / 265, total 174 / 189. Los IC por semana de temporada no cambian ninguna conclusión.

### Por fold

| Fold | n | Spread MAE cierre: base → cand. | Delta [IC95] | Total MAE cierre: base → cand. | Delta [IC95] |
|---|---|---|---|---|---|
| 2021 | 285 | 2.368 → 2.358 | −0.010 [−0.064, +0.041] | 2.036 → 1.943 | −0.094* [−0.178, −0.001] |
| 2022 | 284 | 2.158 → 2.099 | −0.058* [−0.109, −0.004] | 2.012 → 1.995 | −0.017 [−0.093, +0.066] |
| 2023 | 285 | 2.125 → 2.134 | +0.009 [−0.062, +0.077] | 1.748 → 1.727 | −0.021 [−0.108, +0.065] |
| 2024 | 285 | 2.382 → 2.444 | **+0.062* [+0.011, +0.113]** | 1.748 → 1.701 | −0.047* [−0.103, −0.002] |
| 2025 | 285 | 2.039 → 2.022 | −0.017 [−0.074, +0.042] | 1.721 → 1.723 | +0.002 [−0.050, +0.063] |
| 2026 | 225 | 2.051 → 2.032 | −0.019 [−0.081, +0.038] | 2.325 → 2.304 | −0.022 [−0.083, +0.041] |

| Fold CLV | Partidos | Spread: base → cand. | Delta [IC95] | Partidos | Total: base → cand. | Delta [IC95] |
|---|---|---|---|---|---|---|
| 2023 | 188 | +0.439 → +0.373 | −0.066 [−0.213, +0.070] | 192 | +0.495 → +0.445 | −0.050 [−0.280, +0.150] |
| 2024 | 284 | +0.183 → +0.104 | −0.079 [−0.256, +0.059] | 284 | +0.498 → +0.472 | −0.026 [−0.155, +0.095] |

### Reglas

| Regla | Spread | Total |
|---|---|---|
| 1. MAE vs cierre con IC < 0 | No | Sí |
| 2. CLV E-01 con IC > 0 | No | No |
| 3. Folds de MAE sin deterioro feo | **No** (2024: +0.062, significativo) | Sí |
| 4. Folds de CLV | Sí | Sí |
| 5. Ninguna guarda peor | Sí | Sí |

### Lectura

- **Totales:** se acerca 0.03 puntos al cierre, pero no predice mejor el marcador, el over ni el CLV. Es el mismo patrón que ya hizo rechazar otros gates: copiar mejor al mercado sin ganar nada contra él. El control sin EPA por jugada no mejora el cierre (+0.024 n.s.), así que ese acercamiento sí viene del rasgo.
- **Spreads:** hay una mejora pequeña y significativa en tres guardas (MAE vs final y cubrir). **No cuenta como ganancia:** no eran las métricas primarias, son varias métricas correlacionadas sin corregir, equivale al 0.3% del error, y la primaria no se mueve y empeora en 2024. No autoriza un reintento con otra regla sobre estas mismas temporadas.
- **CLV:** el punto es negativo en los 4 folds, todos n.s. Con intervalos de unos ±0.12 pts, un efecto menor no se detectaría. El CLV positivo del baseline no se debe citar como ventaja: la hora de la apertura de ESPN no está publicada, solo se infirió.

Cerrado.
