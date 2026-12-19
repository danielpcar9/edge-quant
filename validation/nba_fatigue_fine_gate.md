# NBA — fatiga fina sobre B2B y viaje (gate pre-registrado)

Estado: **RECHAZADO el 2026-12-19 en spread y en totales (sección 9).** Pre-registrado el mismo día antes de abrir ninguna línea de mercado. Un solo intento: no se reintenta ni se prueban variantes. Producción no cambia.

Pregunta: ¿la carga reciente agrega algo **sobre** el B2B (`settings.nba_b2b_penalty = 1.5` en el spread) y el viaje (`NBA_B2B_TRAVEL_PENALTY = 0.0`) que ya están en producción?

## 1. Datos (paso 1, ya corrido)

Fuente: box scores de jugador de ESPN publicados por sportsdataverse (parquet por temporada en GitHub). Auditoría: `scripts/audit_nba_fatigue_data.py` → `validation/nba_fatigue_data_audit.json`.

| Temporada | Juegos (regular) | Minutos completos | 5 titulares | Prórroga conocida | B2B (equipo-juego) | B2B tras prórroga | Juego previo conocido a tip − 18 h |
|---|---|---|---|---|---|---|---|
| 2024-25 | 1,234 | 97.5% | 100% | 99.4% | 452 | 25 | 99.6% |
| 2025-26 | 1,235 | 98.6% | 100% | 99.7% | 446 | 21 | 98.9% |
| 2026-27 (al 18 dic) | 411 | 99.6% | 100% | 100% | 123 | 4 | 100% |

- La prórroga sale de los minutos: `n_ot = (suma de minutos − 240) / 25`, solo con todos los minutos presentes y residuo ≤ 0.2; si falta, se toma del rival (mismo partido). Ambos lados coinciden en el 100% de los casos con los dos datos.
- El fin del partido anterior se estima como tip programado + 140 min + 15 min por prórroga. El tip es el programado, no el real.
- Los partidos en 4 y 7 días salen del calendario, que es público antes de la temporada.
- La temporada 2026-27 trae solo 4 B2B tras prórroga: el coeficiente de prórroga se estima casi entero con 2024-26.

**Veredicto de datos:** hay datos sin fuga, con una condición de disponibilidad explícita (abajo). El paso 2 necesita además las líneas de apertura y cierre con precios de los dos lados (Action Network) y las entradas del replay de producción (basketball-data.billmill.org), que esta sesión no alcanza.

## 2. Variables declaradas (antes de ver resultados)

Por equipo y partido, calculadas solo con lo conocido en el corte `T`:

1. `x_min` = si el partido anterior fue B2B (tip < 36 h antes) **y** su fin estimado es ≤ `T`: (minutos de los 5 titulares en ese partido − 150) / 10. Si no, 0. Si faltan minutos de algún jugador, 0.
2. `x_ot` = 1 si el partido anterior fue B2B, terminó ≤ `T` y tuvo prórroga (`n_ot ≥ 1`). Si no, 0 (prórroga desconocida = 0).
3. `x_34` = 1 si el equipo juega su 3.er partido en 4 días ET (contando el de hoy). Si no, 0.

Nada más. No se prueban otras combinaciones, umbrales ni transformaciones. Partidos en 7 días se reportan como dato, no entran al modelo.

Cortes: `T = tip` para métricas al cierre; `T = tip − 18 h` (convención `preopen` del proyecto) para el CLV con entrada al opener.

## 3. Modelo candidato

- **Spread:** `fair_home_spread' = fair_home_spread_prod + b_min·(x_min_h − x_min_a) + b_ot·(x_ot_h − x_ot_a) + b_34·(x_34_h − x_34_a)`. Fatiga del local sube su spread (menos favorito).
- **Total:** `fair_total' = fair_total_prod + t_min·(x_min_h + x_min_a) + t_ot·(x_ot_h + x_ot_a) + t_34·(x_34_h + x_34_a)`.
- Coeficientes por OLS en las temporadas de entrenamiento del fold: objetivo `cierre − fair_prod`, sin intercepto, sin selección de variables. Spreads y totales por separado.
- **Replay del baseline:** copia recortada de `scripts/eval_nba_official_pdf_oos.py` (ratings causales ESPN, `apply_nba_cloud_ridge` con OT/48 usando `n_ot` de los linescores del calendario ESPN, lesiones del PDF oficial pasadas por el `estimate_nba_injury_impact(..., is_official_pdf=True)` de producción, `rest_days` para el B2B) y luego `calculate_nba_fair_line` de producción con las constantes de hoy.
- **Baseline por nombre:** `PROD_NBA_SPREAD` = `calculate_nba_fair_line` de producción (B2B ±1.5, viaje 0.0, ridge de nube, lesiones PDF oficial) y `PROD_NBA_TOTAL_v3_sos_ot48_noshrink_inj040` (B2B de totales 0.0). Nunca un baseline sin fatiga. Paridad del replay contra `calculate_nba_fair_line` = 0.0 o el gate no corre.

## 4. Walk-forward anidado

- Fold 1: ajusta en 2024-25, prueba en 2025-26.
- Fold 2: ajusta en 2024-26, prueba en 2026-27.

## 5. Métricas (por mercado y por fold)

- **Principal: MAE del fair contra el cierre** (Action Network, lesiones `preclose`).
- CLV E-01 del lado de valor: `line_clv_symmetric` (`validation/clv_tracker.py`, `line_novig_sym_v2`), entrada al opener AN con lesiones y fatiga `preopen` (≤ tip − 18 h), regla de producción para elegir lado (spread `edge ≥ 2.0`, total `≥ 3.0`).
- MAE contra el resultado final (guarda).
- IC95 por bootstrap pareado por día de juego ET, `B = 4,000`, semilla 7.

## 6. Regla de promoción

Por mercado, por separado. Pasa solo si:

1. El Δ de MAE contra cierre agrupado (candidato − producción) tiene IC95 entero bajo cero, **y**
2. ningún fold empeora significativamente (IC95 entero sobre cero) en MAE contra cierre, MAE contra final o CLV E-01, **y**
3. el CLV E-01 agrupado no empeora significativamente.

Si pasa solo por (1) con CLV no significativo, se reporta como lo que es: el fair se acerca al cierre, sin ventaja probada.

## 7. Fuga y paridad

- Minutos y prórroga solo del partido anterior y solo si su fin estimado es ≤ `T`. El calendario no fuga.
- Si se promueve, producción debe calcular `x_min`, `x_ot`, `x_34` con la misma función que el harness, desde los box scores de ESPN del partido anterior, con una prueba de paridad 1:1 contra el harness.

## 8. Cómo correrlo

Necesita red a GitHub, basketball-data.billmill.org y api.actionnetwork.com (por eso corre en la Mac de Daniel):

```
uv run python -m scripts.eval_nba_fatigue_fine_oos
```

Escribe `validation/nba_fatigue_fine_oos_results.json` y el reporte único `validation/nba_fatigue_fine_report.md` (tabla por mercado y fold, veredicto y, si pasa, qué falta para producción). Las descargas quedan en `/tmp/oddslock_audit_cache`; si alguna fecha de Action Network falla, volver a correrlo reintenta solo esas.

Veredictos posibles por mercado: `PASS`, `PASS_CLOSE_ONLY` (pasa la regla 6 pero el CLV E-01 no es significativo), `REJECTED`, `FAIL_PRECONDITIONS` (fuga detectada, menos de 150 partidos con cierre AN por fold, menos de 800 agrupados, menos de 100 apuestas de CLV por brazo, u OT/48 apagado).

**Advertencia sobre el opener (no cambia la regla):** la hora real del opener AN no está en los datos. El corte `tip − 18 h` es la convención `preopen` del proyecto. En un B2B el partido anterior termina unas 21.5 h antes del tip, así que si el opener se publicó antes de que terminara, el CLV con fatiga a `tip − 18 h` estaría inflado. El reporte trae como sensibilidad, fuera del gate, el CLV con fatiga a `tip − 24 h`.

## 9. Resultado (corrida única, 2026-12-19)

Corrido por Daniel en su Mac (commit `143f195`): `validation/nba_fatigue_fine_report.md` y `validation/nba_fatigue_fine_oos_results.json`. Precondiciones: ninguna fallida (0 fugas de fatiga, OT/48 activo, ≥ 150 partidos con cierre AN por fold, ≥ 100 apuestas de CLV por brazo).

**Único cambio al script antes de correr:** la ruta del archivo de lesiones de billmill pasó de `/nba/injury_report/` a `/nba/stats/injury_report/` (la primera no existe). No toca variables, modelo, métricas ni regla.

Δ = candidato − producción, IC95 por día ET (B = 4,000), `*` = significativo.

| Mercado | Fold | n | Δ MAE vs cierre (principal) | Δ MAE vs final | Δ CLV E-01 (apuestas prod → cand) |
|---|---|---|---|---|---|
| Spread | 2025-26 | 1,033 | +0.009 [−0.011, +0.027] | **+0.021 [+0.004, +0.041]*** | +0.022 [−0.013, +0.062] (513 → 504) |
| Spread | 2026-27 | 254 | +0.008 [−0.011, +0.026] | −0.005 [−0.024, +0.020] | +0.013 [−0.035, +0.061] (120 → 119) |
| Spread | Agrupado | 1,287 | +0.008 [−0.007, +0.024] | **+0.016 [+0.001, +0.033]*** | +0.021 [−0.009, +0.053] (633 → 623) |
| Totales | 2025-26 | 1,029 | +0.017 [−0.008, +0.042] | −0.003 [−0.028, +0.023] | −0.010 [−0.104, +0.090] (393 → 401) |
| Totales | 2026-27 | 254 | **+0.041 [+0.002, +0.087]*** | −0.021 [−0.059, +0.013] | −0.014 [−0.049, +0.000] (112 → 114) |
| Totales | Agrupado | 1,283 | **+0.022 [+0.000, +0.045]*** | −0.006 [−0.028, +0.015] | −0.011 [−0.086, +0.062] (505 → 515) |

**Veredicto: REJECTED en los dos mercados.**
- Spread: el MAE contra cierre no mejora (IC agrupado cruza cero) y el MAE contra el final empeora significativamente en 2025-26 y agrupado.
- Totales: el MAE contra cierre empeora significativamente en 2026-27 y agrupado.
- El CLV E-01 no se mueve de forma significativa en ningún mercado ni fold. La sensibilidad a tip − 24 h (fuera del gate) tampoco: spread +0.002, totales +0.021, ambos n.s.
- Los coeficientes no son estables entre folds en spread (`x_34` cambia de signo) y el de prórroga descansa en ~50 casos.

**Lectura:** con el B2B ±1.5, el viaje en 0.0 y el resto de producción, los minutos de titulares de anoche, la prórroga de anoche y el 3 en 4 días no agregan información medible sobre el cierre ni sobre el resultado. Se mantiene producción tal cual. No reintentar con otras variables, cortes, umbrales o formas funcionales sin un pre-registro nuevo con una hipótesis distinta.
