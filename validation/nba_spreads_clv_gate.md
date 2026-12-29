# Gate de spreads NBA: ¿el modelo actual le gana al cierre? (pre-registro)

Escrito el 2026-12-29. Cuenta desde el **2026-12-30 a las 00:00Z**. La regla no se cambia después de ver datos.
Script: `scripts/eval_nba_spreads_clv_gate.py`.

No toca producción: ni emisión, ni pesos, umbrales, guardas, priors o sigma, ni las metas de la pantalla de Auditoría.

## 1. Preguntas

La auditoría de 150 spreads se cerró sin demostrar ventaja (161 picks, versiones mezcladas). Este gate mide solo el modelo NBA vigente y responde dos preguntas por separado:

1. **¿Le gana al cierre?** CLV medio mayor que 0.
2. **¿Alcanza la meta?** CLV medio de +0.70 pts o más (`nba_avg_clv_target`).

**Por qué hacen falta las dos.** Ganarle al cierre no basta para ganar dinero. A −110 hay que acertar 52.4%, 2.4 pp sobre 50%. Con la pendiente NBA del repo (3.2 pp por punto) eso son unos **+0.74 pts** de CLV. Un «sí» a la primera pregunta y un «no» a la segunda describen un modelo que lee bien el mercado, pero no lo suficiente para pagar la comisión.

## 2. Datos ya vistos (declaración)

Las 20 señales calificadas de esta versión (`clv.json` público, export del 2026-12-29 21:32Z). **No cuentan para el gate.**

| id | Emisión | Lado | CLV (pts) | Resultado | Tipo |
|---|---|---|---|---|---|
| 431 | 2026-12-22T05:11Z | Dallas Mavericks +3.5 | +6.83 | ganada | con modelo |
| 438 | 2026-12-23T02:51Z | Utah Jazz +8.5 | +0.37 | ganada | con modelo |
| 439 | 2026-12-23T03:51Z | Washington Wizards +7.5 | −2.93 | perdida | con modelo |
| 441 | 2026-12-23T05:11Z | Oklahoma City Thunder +1.5 | +3.53 | ganada | con modelo |
| 446 | 2026-12-23T16:51Z | Brooklyn Nets +11.5 | +0.21 | ganada | con modelo |
| 450 | 2026-12-24T00:51Z | Denver Nuggets +3.5 | +0.44 | ganada | solo mercado |
| 452 | 2026-12-24T05:11Z | Los Angeles Lakers −4.5 | −2.86 | perdida | con modelo |
| 458 | 2026-12-26T14:11Z | Chicago Bulls +3.5 | −0.70 | perdida | con modelo |
| 459 | 2026-12-26T15:51Z | Utah Jazz +2.5 | +0.74 | perdida | solo mercado |
| 460 | 2026-12-26T20:31Z | New Orleans Pelicans +1.5 | −0.66 | perdida | solo mercado |
| 462 | 2026-12-27T01:11Z | Brooklyn Nets +10.5 | −0.40 | ganada | con modelo |
| 463 | 2026-12-27T01:51Z | Houston Rockets −14.5 | +3.03 | perdida | solo mercado |
| 464 | 2026-12-27T01:51Z | Indiana Pacers +8.5 | −3.70 | perdida | con modelo |
| 467 | 2026-12-27T05:11Z | Washington Wizards +11.5 | +1.20 | perdida | con modelo |
| 468 | 2026-12-27T05:11Z | Los Angeles Clippers +8.5 | −2.90 | ganada | con modelo |
| 474 | 2026-12-27T11:11Z | Charlotte Hornets +9.5 | −0.69 | ganada | con modelo |
| 476 | 2026-12-27T12:11Z | Portland Trail Blazers +3.5 | +1.70 | perdida | con modelo |
| 478 | 2026-12-27T13:11Z | Memphis Grizzlies +2.5 | +0.77 | perdida | con modelo |
| 489 | 2026-12-28T06:11Z | Minnesota Timberwolves +4.5 | −1.86 | ganada | con modelo |
| 500 | 2026-12-29T00:51Z | Golden State Warriors +8.5 | −0.26 | ganada | con modelo |

- Las 20: 10-10, CLV medio +0.09 pts, ROI −4.6%. Las 16 con modelo: 9-7, CLV medio −0.11 pts.
- También se vieron 82 señales NBA sin versión registrada: 52-30, CLV medio +0.15 pts. No cuentan.
- Toda señal emitida antes del registro queda fuera, calificada o no.

## 3. Población

Filas de `recent_signals` en `clv.json` (la primera señal auditada de cada partido) que cumplen:
- `sport = 'NBA'`, `market = 'spreads'` (partido completo; la 1H no entra);
- `model_version = 'v1_cloud_ridge_live_anchor|inj:v6_official_pdf_single_040'`, exacta;
- `timestamp >= 2026-12-30T00:00:00Z` y anterior a `commence_time`;
- partido de temporada regular: hasta el 2027-04-11 (ET), sin play-in ni playoffs;
- **con el modelo detrás**: 3/3, modelo + 1 pilar de mercado, o solo modelo. Las 2/3 «solo mercado» (tier 2 con RLM y Sharp) miden otra regla y se quedan en el gate M-03;
- sin `quality_flag`. Las marcadas se listan aparte.

El panel ya excluye las bloqueadas por lesión y las de stake 0.

**Si la versión cambia,** este gate deja de sumar filas y las respuestas ya dadas se quedan. La versión nueva necesita su propio registro; las muestras no se juntan. Subir la versión solo para cerrar o reiniciar el gate está prohibido.

## 4. Métrica

CLV E-01 por señal en puntos, tal como lo guarda `validation/clv_tracker.py`. Métodos válidos: `line_novig_sym_v2` y `line_raw_sym_v2`. Se promedia sin ponderar por stake.

**No deciden:** el ROI, el récord, el porcentaje que le gana al cierre, la mediana, la media sin el pick de mayor movimiento, ni la división solo modelo / modelo + mercado. El script los reporta en cada mirada. El 55% del panel no decide porque distinguirlo de 50% pide unos 780 picks.

## 5. Inferencia y miradas

- Intervalo t de la media con error agrupado por día de juego (ET) y `días − 1` grados de libertad.
- **Miradas: 60, 120 y 200 señales.** Cada una usa las primeras `n` por hora de inicio y pide al menos 15 días de juego.
- IC de 98.33% en cada mirada (Bonferroni: 0.05 / 3).
- Una mirada hecha no se reabre. La primera respuesta a cada pregunta es definitiva.
- **Fin de temporada:** desde el 2027-04-14 se hace una última mirada con todas las señales si hay más de 60 y no se llegó a 200. Ocupa el lugar de la primera que faltó, así que nunca son más de tres.

**Por qué no 30/60/120 como en M-03.** Se simuló antes de registrar, remuestreando días completos de las 96 señales NBA con modelo ya calificadas (SD 1.86 pts). Con un CLV real de +0.32 pts, 30/60/120 lo detecta 35% de las veces y 60/120/200, 63%. **Por qué t y no bootstrap:** con 60 señales el bootstrap por días cubre 94.8% y el t 96.7%, contra 98.3% nominal.

**Qué puede ver esta prueba** (6,000 simulaciones de la regla exacta):

| CLV real | Responde «sí le gana» | Responde «no alcanza la meta» | Responde «alcanza la meta» |
|---|---|---|---|
| −0.30 | 0% | 100% | 0% |
| 0 | 1.2% | 99.9% | 0% |
| +0.14 (lo visto en la muestra mezclada) | 12% | 98% | 0% |
| +0.32 (walk-forward ESPN) | 63% | 78% | 0% |
| +0.50 | 98% | 33% | 0.1% |
| +0.70 (la meta) | 100% | 4.3% | 1.3% |
| +1.00 | 100% | 0% | 56% |

Medio ancho típico del IC: ±0.55 pts con 60, ±0.38 con 120 y ±0.29 con 200.

**Límites, sin adornos:**
- Confirmar la meta pide un CLV real cercano a +1.00. El gate sirve sobre todo para descartarla.
- Un CLV real de +0.14 casi seguro termina sin respuesta a la primera pregunta.
- El walk-forward histórico dio +0.32 (ESPN) y +0.66 (Action Network), los dos por debajo de la meta.
- Al ritmo visto (2.3 a 2.6 señales con modelo por día), 60 llega a finales de enero, 120 en la segunda mitad de febrero y 200 a finales de marzo.

## 6. Regla de decisión

| Pregunta | Condición | Respuesta | Qué se hace |
|---|---|---|---|
| ¿Le gana al cierre? | Cota inferior > 0 | `YES` | Se puede decir «los spreads NBA de esta versión le ganan al cierre en promedio». No se dice «rentable» |
| | Cota superior < 0 | `NO` | Se propone a Daniel dejar de presentar estos spreads como PICK y abrir un diagnóstico acotado |
| ¿Alcanza +0.70? | Cota inferior ≥ 0.70 | `YES` | El frente cumple la meta de CLV medio con esta versión |
| | Cota superior < 0.70 | `NO` | El frente no cumple la meta. La meta no se baja |
| Cualquiera | Otro caso | `OPEN` | Se sigue hasta la próxima mirada |

- Si se cierra con una pregunta en `OPEN`, la respuesta es «sin evidencia». No se alarga la muestra ni se añade otra mirada.
- `FAIL_PRECONDITIONS`, sin decisión, si una fila trae otro `clv_method` o un partido se repite. Primero se corrigen los datos.
- **Ningún resultado cambia producción por sí solo.** Todo cambio de pesos, umbrales, priors o sigma pide su propio walk-forward fuera de muestra y un gate nuevo. Las señales de este gate no sirven para elegirlo.

## 7. Cómo se corre

```bash
curl -s https://edge-quant.eldanypalomo.workers.dev/data/clv.json -o /tmp/clv.json
```

```bash
.venv/bin/python scripts/eval_nba_spreads_clv_gate.py --clv /tmp/clv.json --out validation/nba_spreads_clv_gate_results.json
```

No hace falta la DB de KV. El export solo trae filas ya calificadas: una señal sin línea de cierre no aparece, y eso solo se puede revisar en `signals_log`.

El resultado de cada mirada se guarda en el repo el día que se alcanza, para que una calificación tardía no mueva una mirada anterior.
