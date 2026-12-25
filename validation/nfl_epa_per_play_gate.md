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
