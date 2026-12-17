# Auditoría Gemini — Lote 1 (2026-12-14)

Verificado contra `main` en `e4e7d5c` (M-02), no contra `cc7a29c`. Las líneas citadas son las de `e4e7d5c`.
Los arreglos están en la rama `claude/affectionate-noether-370yw0` (`b95fd1e`, `752a9ad`, más este documento).

## 1. Triage de los 22 bugs

| # | Veredicto | Dónde (main e4e7d5c) | Estado |
|---|---|---|---|
| 1 | Confirmado | `frontend/src/components/SignalDetailsPanel.tsx:1669-1700`: sin bloqueo solo-fair (lados NFL/NHL, totales NBA) y sin `sp_adverse_crash`. `market_against` de ML no es el de la API. Edge en pp con vig (`utils/lineModel.ts:255,311`) mientras la API usa `market_prob` sin vig (`api/server.py:670`) | Arreglado: `utils/calcVerdict.ts`; la API exporta `market_against`/`injury_shock` por lado ML |
| 2 | Ya corregido | Monte Carlo NHL | M-02 (`e4e7d5c`) |
| 3 | Confirmado | `ingestors/stats_nhl.py:603,659-665,723`: un `PRE/FINAL` podía bajar `is_confirmed` 1→0 | Arreglado: no se degrada un titular confirmado y se omiten juegos `OFF/FINAL` |
| 4 | Confirmado | `ingestors/injuries.py:1899`: con ESPN caído, `DELETE` de todo NBA borraba los equipos sin PDF | Arreglado: borra solo los equipos que cubre el PDF |
| 5 | Confirmado | `scripts/export_static.py:75-87`: `_is_stale` a las 00:00 ET; finales solo de ayer | Arreglado: día de juego con corte a las 06:00 ET y backfill de 7 días (como `server.py:1484-1513`) |
| 6 | Confirmado | `validation/clv_tracker.py:258-291,452-475` y `validation/calibration.py:626-650`: línea tomada cruda contra cierre sin vig | Arreglado (E-01, sección 2) |
| 7 | Confirmado | E-02 | Sección 3 |
| 8 | Confirmado (solo reporte) | `validation/clv_tracker.py:561-628`: `compression_slope` mezcla orientaciones; el docstring decía que era invariante | Arreglado: se reorienta a local |
| 9 | Confirmado | evaluador 2/3 con stake 1.0 vs 0.75 en la API; spreads del evaluador no revisaban señales contrarias; la API dejaba tier/stake en SKIP | Arreglado. "2/3 solo mercado" en spreads: se registra desde el 2026-12-17 (M-03, salida a; gate pre-registrado en `validation/m03_market_only_gate.md`) |
| 10 | Confirmado (modelado) | `scripts/eval_nfl_totals_ridge_oos.py:165-170` pasa solo floats → `inj_total_adj = 0`; producción suma `compute_nfl_injury_total_adjustment` (`engine/fair_line.py:133-158,437`) | Gate G1 |
| 11 | Confirmado | sin dedup de splits (`ingestors/splits_scraper.py:419-438`), índice redundante, `meta.json` antes que la DB | Arreglado. Lo de la caché de `history.json` no aplica con Actions (cada corrida empuja todo) |
| 12 | (a) confirmado, solo local; (b) por diseño; (c) confirmado | (c) perfiles 1H NBA nunca expiran | (c) arreglado; (a) diferido |
| 13 | (a) confirmado; (b) confirmado | (a) `ingestors/game_context.py:425-438` reescribía el clima en vivo; (b) PBP en cada sync (`injuries.py:513-519`) | (a) arreglado; (b) menor bajo Actions |
| 14 | Confirmado | `api/server.py:1999-2031`: pérdidas sin precio entraban al ROI y las ganancias no | Arreglado |
| 15 | Confirmado (modelado) | `engine/fair_line.py:792-845`: el perfil 1H NFL usa HFA 1.8, sin descanso, y reporta `rest × 0.35` (factor NBA) | Sin tocar (cambio de modelo) |
| 16 | Confirmado | `validation/calibration.py:486`: `opening_line` no seguía un cambio de lado | Arreglado; los 9 min de antelación son una limitación de diseño (E-03) |
| 17 | (a) confirmado; (b) confirmado | (a) `ingestors/stats_nfl.py:99` fecha UTC; (b) filtro REG en playoffs (`injuries.py:519`) | (a) arreglado; (b) diferido (es input del modelo) |
| 18 | Refutado / sin arreglar | `LIMIT 1` es por diseño (fallback a `current_row`). `injury_shock` con ventana de 15 min contra cadencia de 20 (`market_signals.py:73`, `settings.py:95`): en la práctica nunca se dispara | Corregirlo implica cambiar un umbral: no se toca |
| 19 | (a,e,f) confirmados; (b) confirmado, bajo; (c) ya corregido (`814aa04`/`72385e4`); (d) superado | (f) `/api/live-refresh` llamaba a Render (un segundo escritor de KV) y borraba el cooldown al fallar | (a,e,f) arreglados: en modo dispatch dispara Actions, cooldown de 1 h que se conserva al fallar |
| 20 | Confirmado | redondeo del edge PL 2.96 vs 3.0 | Arreglado; deriva entre harnesses ya documentada |
| 21 | Confirmado | precio `None` → 0.5 en el no-vig; `finalize_closing_lines` tomaba filas sin precio; se calificaba sin `status = final` | Arreglados. Conexiones RW en lecturas: cosmético. `ece_decile_pp`: no revisado a fondo |
| 22 | Confirmados, mixtos | `verdict_reason` de totales NBA y `_ensure_db_exists` duplicado | Arreglados. RLM de juice en totales NHL sin `no_live_contra` (`market_signals.py:554`), `NBA_PACE_LEAGUE_AVG` (`fair_line.py:249`), quiniela prioriza consensus (`server.py:1877`), numpy fuera de `pyproject.toml`, settings NHL muertos: sin tocar (guardas/modelo/lockfile) |

Ninguno de los arreglos cambia pesos, umbrales, priors ni sigma.

## 2. E-01 — CLV con vig asimétrico

**Bug.** `line_novig_v1` comparaba la línea tomada **cruda** con la línea de cierre **sin vig**. Un OVER 5.5 a −135/+115 que cierra igual sumaba +0.31 goles de CLV sin ningún movimiento.

**Arreglo.** `line_novig_sym_v2`: la línea tomada se quita el vig con los `side_odds`/`opp_odds` del momento de la señal, igual que el cierre con sus momios de cierre.
- Si no hay momios tomados, se comparan las dos líneas crudas (`line_raw_sym_v2`).
- Un precio faltante nunca se toma como 50%.
- La sincronización recalcula una sola vez las filas v1 de `signals_log` y `model_predictions_log` (`scripts/export_static.py:218`).

**Totales NHL 1/3 (`clv.json` público, 16 señales en 10 días, 13 de 17 OVER).**

| Medición | CLV medio | % CLV > 0 |
|---|---|---|
| v1 (la de hoy) | +0.166 goles | 75% |
| Simétrico, estimado | +0.08 goles, IC por día [−0.02, +0.19] | 50% |

Cómo se estimó:
- El export no trae el momio contrario del momento de la señal. Lo reconstruí con el hold mediano de consensus NHL totales en `history.json` (4.5%; rango 2.9–5.2%).
- Según el hold que se asuma, el CLV medio queda entre +0.03 y +0.10. En ningún caso es significativo.

Conclusión: con la medición corregida, el CLV de esas señales sigue siendo positivo pero no significativo. Eso no basta para bloquearlas (M-01) ni para defenderlas. El número exacto sale de la base en vivo (consulta A ahora, o consulta B después del merge).

## 3. E-02 — Lesiones preclose contra entrada al opener: **confirmado**

**El problema.**
- `scripts/eval_nba_large_edges_oos.py:455-476` (`_collect_causal_dataset`) toma, por juego, el último reporte de lesiones con `report_time < tipoff`, o sea preclose.
- `eval_nba_totals_sos_oos.py`, `eval_nba_injury_split_oos.py`, `eval_fair_expansion_oos.py` y `eval_nba_1h_scale_sigma_oos.py` reutilizan ese replay.
- Con ese replay seleccionan apuestas `|fair − open| ≥ umbral` y miden el CLV desde el **opener**. El fair ya trae noticias de lesiones posteriores al opener, que el cierre también incorpora. Eso infla el CLV.

**Evidencia cuantitativa** (`validation/nba_official_pdf_oos_results.json`, que sí separa preopen ≤ tip − 18h):
- Con lesiones preopen, el CLV de totales al opener ESPN contra sin lesiones es `+0.018 [−0.118, +0.143]`, no significativo.
- Es decir, la información de lesiones disponible antes del opener casi no aporta CLV en totales.
- El `+0.13*` del split off/def medido con preclose es, con alta probabilidad, efecto de la filtración.

**Contaminados.**

| Validación | Métrica afectada | ¿Cambia la decisión? |
|---|---|---|
| `nba_injury_split_oos` (v4 `w_off = 0.60` / `w_def = 0.0`, en producción) | CLV de totales al opener `+0.13*`, y `+0.07*` contra el control. Era la **única** ganancia propia del split | **Sí. Hay que repetirla** con lesiones preopen |
| `nba_totals_sos_oos` (SOS, en producción) | CLV al opener `0.70 → 0.95` (`+0.25*`) | No: el SOS también pasó MAE vs cierre/final, Brier y LL a cierre, que son limpios. Solo hay que re-expresar el número de CLV |
| `nba_totals_sos_grid_ext` (rechazado) | CLV no significativo | No |
| `fair_expansion_oos`, variante post-hoc con media móvil (`+0.33*`) | CLV al opener | No se envió. Ese `+0.33` no vale como evidencia |
| `nba_1h_scale_sigma_oos` (sin cambio) | CLV al opener AN 1H, solo como métrica de daño | No (la decisión salió de MAE y Brier) |

**Limpios.**
- Métricas al cierre o contra el resultado final con lesiones preclose (MAE vs cierre/final, Brier y LL a cierre): legítimas, porque el cierre es en el tip. Aplica a `nba_large_edges`, `nba_cloud_ridge`, `nba_preseason_prior`, `nba_3pt_luck`, `nba_injury_oos` y `nba_1h_totals`.
- Usan preopen: `nba_official_pdf_oos` (track preopen), `nba_spread_anchor_oos`, `nba_market_blend_oos` y NBA Moneyline en `eval_thresholds_oos`.
- Riesgo residual en esos cuatro: el corte preopen es tip − 18h, no el timestamp real del opener. Hay que verificar que el opener ESPN/AN sea posterior a ese corte; si no, queda una filtración menor.

**Repetir, cuando lo apruebes:** `eval_nba_injury_split_oos.py`, con lesiones preopen para el CLV y preclose para las métricas al cierre. Del SOS solo el CLV, para re-expresarlo.

## 4. Gates pre-registrados (escritos antes de ver ningún resultado)

Reglas comunes a los tres gates:
- **Baseline:** la producción, con nombre. Nunca un baseline vacío.
- **Paridad del replay:** debe pasar antes de cualquier métrica. Se exigen ≥ 1 fila revisada y 0 faltantes; con 0 filas el gate **falla**, nunca pasa por defecto.
- **Mínimos de tamaño:** cualquier métrica con `n = 0`, o un fold de test con menos del mínimo de juegos, deja el gate en **FAIL**.
- **Bootstrap:** pareado por bloques de día de juego (fecha ET), `B = 4,000`, `seed = 7`.
- **Walk-forward:** anidado; la selección se hace solo con temporadas anteriores a la de test.
- **Entradas sin filtración:** toda métrica con entrada al opener usa inputs con timestamp anterior al opener.
- **Rechazo por patrón conocido:** acercarse al cierre empeorando contra el resultado (MAE vs final, Brier o LL significativamente peores) es rechazo automático.

### G1 — Totales NFL con paridad de lesiones (MOD-01/13)

**Baseline `PROD_NFL_TOTAL`.** `calculate_nfl_fair_line`, total completo:
- NFL Totals Ridge: α 4, HL 16 semanas, carryover 0.9 y el mapping.
- `compute_nfl_injury_total_adjustment`: −0.55 ofensivo / +0.30 defensivo, acotado a [−3.5, +2.0].
- Más ritmo, `rz_td_rate`, descanso y clima.

Hoy el harness del ridge valida sin el término de lesiones; ese es el bug #10.

**Paridad.** El replay con las lesiones posicionales causales (réplica de `eval_nfl_injury_quality_oos.py`, paridad 0.0) contra `calculate_nfl_fair_line` debe dar diff ≤ 0.01 pts en ≥ 95% de los juegos y máximo ≤ 0.05.

**Candidatos.** `w_off ∈ {0, 0.25, 0.40, 0.55}` × `w_def ∈ {0, 0.15, 0.30}`, 12 configuraciones. La de producción es 0.55/0.30 y el control sin término es 0/0. Se selecciona por MAE vs cierre en entrenamiento: 2018..S−1, test 2021–2026, ≥ 150 juegos por temporada de test.

**Métricas.**
- Entrada al cierre: MAE vs cierre, MAE vs final, Brier/LL del over al cierre, sesgo medio `fair − close` y % OVER.
- **Sin CLV:** el opener AN de NFL es look-ahead (AGENTS) y se quita del gate.

**Se implementa solo si se cumple todo esto:**
- El MAE vs cierre del candidato anidado contra producción tiene IC < 0, y mejora en ≥ 4/6 temporadas.
- MAE vs final, Brier y LL no son significativamente peores.
- Si el elegido está en el borde de la grilla, se extiende una vez y se repite.

Si producción resulta significativamente **peor** que 0/0 en cualquier métrica, se quita el término. Si no, se queda como está. Arreglar el sesgo `−0.8` sin bajar el MAE no basta.

### G2 — Totales NBA: doble encogimiento y techo del centro 2.4 (MOD-03)

**Requisito previo.** Primero hay que corregir E-02 en el harness: lesiones preopen para el CLV al opener y preclose para las métricas al cierre.

**Baseline `PROD_NBA_TOTAL_v5`.**
- Ridge SOS cloud: α 5, w 1.0, rampa 10.
- Encogimiento 0.85/0.88/1.00.
- Lesiones v5 PDF con arrastre off/def `0.60/0.0`.
- Centro `clamp(2·Σcap/30, 1.0, 2.4)`, B2B 0, escala 1H 0.50.
- Paridad del replay 0.0 contra `calculate_nba_fair_line`.

**Brazos.**
- A, encogimiento off/def: `{0.85/0.88 (prod), 0.90/0.92, 0.95/0.96, 1.00/1.00}`.
- B, techo del centro: `{2.4 (prod), 2.8, 3.2, 3.6, sin techo}`.
- C, conjunto: 20 combinaciones.

**Diseño.** Se selecciona por MAE vs cierre en entrenamiento (2024-25 → test 2025-26; 2024-26 → test 2026-27).

Descriptivo pre-registrado: p10/p50/p90 del centro crudo por temporada. Hoy en vivo el centro es 1.847, no 2.4; la saturación >90% que reporta Gemini se verifica con la consulta C.

**Métricas.** MAE vs cierre, MAE vs final, Brier/LL del over a cierre, MAE 1H vs 1H real y CLV al opener ESPN. El CLV se mide solo con lesiones preopen y solo en juegos cuyo opener es posterior al corte.

**Se implementa solo si se cumple todo esto:**
- El elegido difiere de producción y es el mismo, o adyacente, en ambos folds.
- MAE vs cierre o MAE vs final con IC < 0, y ninguno de los dos significativamente peor.
- Brier y LL no son significativamente peores.
- Ambas temporadas de test con delta ≥ 0 en la métrica principal.
- En C, cada componente por separado no es significativamente peor (guarda de componentes).

### G3 — B2B NHL: rebalanceo off/def con el margen fijo (MOD-02)

**Baseline `PROD_NHL_B2B`.** `calculate_nhl_fair_line` (`engine/fair_line.py:620-640`):
- `nhl_b2b_penalty = 0.24`, o 0.12 solo skaters con portero confirmado.
- λ propio `−1.0·pen` y λ rival `+0.35·pen`: margen `1.35·pen` (0.324 / 0.162 goles), total `−0.65·pen`.

**Candidatos.**
- Se fija `b_off + b_def = 1.35`, es decir, el margen no cambia.
- `b_def ∈ {0.35 (prod), 0.50, 0.675, 0.85, 1.00}` y `b_off = 1.35 − b_def`.

**Harness.**
- Track 3 de producción: situacional + prior S-1, con la composición de `eval_thresholds_oos`.
- AN 2024–2026, `lag = 2` (el horizonte sin filtración según NHL-1).
- Paridad 0.0 contra `calculate_nhl_fair_line`.

**Precondiciones; si no se cumplen, el gate queda inconcluso y no se implementa:**
- El harness reproduce el % OVER de los totales en vivo dentro de ±15 pp. Hoy el harness da 0.5% OVER contra ~90% en vivo.
- Hay ≥ 300 juegos de test con B2B.

**Métricas.**
- Principales: MAE del total vs cierre sin vig, CLV de totales en pp al opener y Brier/LL de totales.
- Guardas: CLV de ML y PL en pp, Brier y LL de ML y PL, y MAE vs margen de cierre.

**Se implementa solo si se cumple todo esto:**
- Una métrica principal con IC significativo a favor y ninguna guarda significativamente peor.
- Ambas temporadas de test ≥ 0 en la principal.
- La misma selección en ambos folds.

## 5. Consultas para la base en vivo (las corres tú o Muse; no hace falta el SYNC_SECRET aquí)

**A — Insumos exactos del CLV simétrico de totales NHL, hoy, antes del merge:**

```sql
WITH firsts AS (
  SELECT s.*, ROW_NUMBER() OVER (PARTITION BY s.game_id ORDER BY s.timestamp, s.id) AS rn
  FROM signals_log s JOIN games g ON g.game_id = s.game_id
  WHERE g.sport = 'NHL' AND COALESCE(s.market, 'spreads') = 'totals'
    AND s.clv_points IS NOT NULL AND s.injury_shock_blocked = 0 AND s.stake_units > 0
)
SELECT f.id, f.game_id, f.timestamp, f.recommended_side, f.market_line_at_signal,
       f.side_odds, f.opp_odds, f.rlm_detected, f.sharp_money_detected, f.clv_points AS clv_v1,
       c.bookmaker AS close_book, c.home_line AS close_total, c.home_odds AS close_over, c.away_odds AS close_under
FROM firsts f
LEFT JOIN odds_snapshots c ON c.id = (
  SELECT o.id FROM odds_snapshots o
  WHERE o.game_id = f.game_id AND o.market = 'totals' AND o.is_closing = 1
    AND o.bookmaker IN ('pinnacle', 'circa', 'consensus', 'draftkings', 'fanduel')
  ORDER BY CASE o.bookmaker WHEN 'pinnacle' THEN 0 WHEN 'circa' THEN 1 WHEN 'consensus' THEN 2
                            WHEN 'draftkings' THEN 3 ELSE 4 END, o.timestamp DESC, o.id DESC
  LIMIT 1)
WHERE f.rn = 1
ORDER BY f.timestamp;
```

**B — CLV corregido de totales NHL 1/3, después del merge y una sincronización:**

```sql
WITH firsts AS (
  SELECT s.*, ROW_NUMBER() OVER (PARTITION BY s.game_id ORDER BY s.timestamp, s.id) AS rn
  FROM signals_log s JOIN games g ON g.game_id = s.game_id
  WHERE g.sport = 'NHL' AND COALESCE(s.market, 'spreads') = 'totals'
    AND s.clv_points IS NOT NULL AND s.injury_shock_blocked = 0 AND s.stake_units > 0
)
SELECT COUNT(*) AS n,
       ROUND(AVG(clv_points), 3) AS avg_clv_goals,
       ROUND(100.0 * AVG(clv_points > 0), 1) AS pct_pos,
       SUM(clv_method = 'line_raw_sym_v2') AS rows_without_taken_odds,
       SUM(clv_method = 'line_novig_v1') AS legacy_rows_left
FROM firsts
WHERE rn = 1 AND rlm_detected = 0 AND sharp_money_detected = 0;
```

**C — Saturación del centro de lesiones NBA (techo 2.4), por día:**

```sql
WITH t AS (
  SELECT snapshot_date_et AS d, source, team, MIN(SUM(impact_points), 5.0) AS team_capped
  FROM nba_injury_snapshots
  GROUP BY snapshot_date_et, source, team
)
SELECT d, source, ROUND(2.0 * SUM(team_capped) / 30.0, 3) AS raw_center,
       MIN(2.4, MAX(1.0, 2.0 * SUM(team_capped) / 30.0)) AS used_center
FROM t
GROUP BY d, source
ORDER BY d, source;
```

### Resultados en la base en vivo (corridas por Muse con su acceso guardado, 2026-12-14; nadie pidió ni recibió el SYNC_SECRET)

- **A:** 17 señales de totales NHL (primera señal por juego, stake > 0), 13 OVER y 4 UNDER (76% OVER). Todas tienen cierre de `consensus`. La consulta se escribió para "antes del merge" y quedó histórica: describe los insumos, no un CLV.
- **B:** totales NHL solo modelo (sin RLM ni Sharp): n = 16, CLV medio **+0.074 goles**, 37.5% positivo, 0 filas legacy `line_novig_v1`. Es el CLV corregido por E-01. Media positiva con mayoría negativa: pocas señales grandes a favor, n chico, sin IC. No justifica ni bloquea nada por sí solo. Es insumo del diagnóstico OVER/UNDER de NHL (M-01).
- **C:** 17 filas día/fuente del centro de lesiones NBA; 1 saturada arriba de 2.4 en el corte reciente. Es informativa: T2 sigue rechazado (§7) y no se reintenta.

## 6. Gate E-02R — re-validación del split off/def de totales NBA con lesiones preopen (pre-registrado 2026-12-14, antes de correr)

**Qué se repite.** El gate original de `scripts/eval_nba_injury_split_oos.py`, el que envió `w_off = 0.60` / `w_def = 0.0`, sin cambiar grilla, folds, criterio de selección ni bootstrap. Lo único que cambia es la fuente de lesiones de cada métrica:
- **Métricas con entrada al cierre** (MAE vs cierre, MAE vs final, Brier/LL del over al cierre, MAE 1H vs 1H real): lesiones **preclose** (`report_time < tip`), como hasta ahora. Son legítimas, porque el cierre es en el tip.
- **CLV al opener ESPN** (`|fair − open| ≥ nba_total_edge_threshold`): lesiones **preopen**, último reporte por jugador con `report_time <= tip − 18h`. Es la convención de NBA-1; el timestamp real del opener ESPN no existe en los datos. Tanto el fair de la apuesta como el pool de la liga (centro y φ) se reconstruyen con ese corte.

**Implementación.** `scripts/eval_nba_large_edges_oos.py` recibe `INJURY_CUTOFF_HOURS_BEFORE_TIP`:
- Con `0.0` (default) se conserva el `< tip` actual.
- Con `> 0` aplica `report_time <= tip − H`.

Script nuevo: `scripts/eval_nba_injury_split_preopen_oos.py`. Artefacto: `validation/nba_injury_split_preopen_oos_results.json`.

**Brazos.** Todos sobre los mismos juegos de test.
- **Baseline por nombre `PROD_V5_SPLIT_060_000`.** La producción actual, `0.60/0.0` fijo (`pinned`).
- **Referencia `LEGACY_SINGLE_040`.** Un solo arrastre de 0.40. Es la producción anterior y contra la que se juzgó el split.
- **`NESTED_SPLIT`.** Grilla de 24, elegida por MAE vs cierre (preclose) en las temporadas de entrenamiento.
- **`NESTED_CTL`.** El peso único re-afinado, con la misma regla.

La configuración que se elige con preclose se aplica tal cual a las filas preopen para medir el CLV. No se re-selecciona con preopen.

**Folds y bootstrap.** Se selecciona en 2024-25 y se prueba en 2025-26; se selecciona en 2024-26 y se prueba en 2026-27. Bootstrap pareado por día de juego, `B = 4,000`, `seed = 7`.

**Paridad (FAIL si no se cumple, nunca pasa en vacío).**
1. Con corte 0, el script reproduce exactamente el artefacto vigente `validation/nba_injury_split_oos_results.json`: mismas selecciones por fold, `n_test = 1,242`, mismos deltas agrupados y mismo CLV `+0.133`.
2. Con corte 18h:
   - la paridad del replay contra el motor de producción (`games_checked ≥ 1`, diff 0) y la paridad engine/split siguen en 0;
   - hay ≥ 1 juego con lesiones preopen no nulas.

**Mínimos (FAIL si no se cumplen).**
- `n_test ≥ 1,000` juegos, con ≥ 300 por temporada de test.
- ≥ 100 apuestas CLV por brazo con preopen.
- Cualquier métrica con `n = 0` falla.

**Regla de decisión. Se mantiene el split solo si se cumple todo esto** (es la misma regla del gate original, aplicada a `NESTED_SPLIT` contra `LEGACY_SINGLE_040`):
- **(a) Ganancia significativa** en al menos una de estas métricas: IC 95% agrupado `< 0` en MAE vs cierre, MAE vs final o Brier, o `> 0` en el CLV preopen.
- **(b) Esa métrica cumple dos condiciones:**
  - mejora en ambas temporadas de test;
  - el split le gana significativamente a `NESTED_CTL` en ella.
- **(c) Nada significativamente peor:** ni MAE vs cierre, ni MAE vs final, ni Brier, ni LL, ni MAE 1H, ni CLV preopen.
- **(d) La producción tampoco empeora.** `PROD_V5_SPLIT_060_000` contra `LEGACY_SINGLE_040` no es significativamente peor en ninguna de esas métricas. Es descriptivo, porque `0.60/0.0` se eligió con todas las temporadas.

**Si falla.** El split pierde su única ganancia propia. Se documenta como rechazado en AGENTS.md junto con el artefacto, y la recomendación es volver al arrastre único `0.40` (`NBA_INJURY_TOTAL_OFF_WEIGHT = NBA_INJURY_TOTAL_DEF_WEIGHT = 0.40`, bit-idéntico al legacy). Ese cambio de producción solo se hace con tu aprobación. No se prueba ningún otro peso en esta corrida.

**Solo se reporta, no forma parte del gate:**
- La magnitud de la filtración: CLV de cada brazo con preclose contra preopen.
- Sensibilidad con corte 24h.
- El CLV del SOS (`nba_totals_sos_oos`), re-expresado con preopen.
- La cobertura: % de juegos con al menos un reporte preopen.

### Resultado E-02R (2026-12-14, `validation/nba_injury_split_preopen_oos_results.json`)

**Veredicto del gate:** `FAIL_PRECONDITIONS`, y además la regla de decisión rechaza el split.
- Precondiciones que fallaron:
  - **2026-27 tiene 207 juegos de test, por debajo del mínimo de 300.** La temporada está en curso; el mínimo por temporada que fijé no se puede cumplir hoy.
  - **El artefacto del 06-12 no se reproduce exactamente.** El dataset creció (2,313 → 2,349 juegos) y las fuentes revisaron datos.
- Diagnóstico posterior, que no forma parte del gate. Sobre los mismos 2,313 juegos (fecha < 2026-12-05):
  - Coinciden exactamente: el baseline (MAE vs cierre 3.8904), las selecciones por fold, n = 1,242 y el CLV `+0.133 [0.0618, 0.2098]`.
  - Los deltas de las métricas al cierre difieren ≤ 0.0005 por las revisiones de datos.
  - El arnés no cambió.
- La regla de decisión también falla. Ninguna métrica pasa (b): `NESTED_SPLIT` no le gana a `NESTED_CTL` en ninguna, y el CLV preopen no es significativo.

**Comparaciones en test (n = 1,278; bootstrap por día, B = 4,000):**

| Comparación | MAE cierre | MAE final | Brier | LL | CLV preopen 18h | CLV preclose (con filtración) |
|---|---|---|---|---|---|---|
| NESTED_SPLIT vs LEGACY_0.40 | −0.023* | −0.013* | −0.00009* | −0.00018* | +0.005 [−0.044, +0.056] | +0.129* |
| NESTED_CTL vs LEGACY_0.40 | −0.024* | +0.001 | +0.00003 | +0.00006 | +0.034 [−0.014, +0.088] | +0.061 |
| NESTED_SPLIT vs NESTED_CTL | +0.000 | −0.015 [−0.034, +0.003] | −0.00012 [−0.00025, +0.00001] | −0.00024 [−0.00051, +0.00002] | −0.029 [−0.079, +0.015] | +0.068* |
| PROD 0.60/0.0 vs LEGACY_0.40 | −0.039* | −0.003 | −0.00001 | −0.00001 | +0.024 [−0.030, +0.083] | +0.088* |

**Magnitud de la filtración.** CLV medio por apuesta (pts) al opener ESPN:

| Brazo | Preclose (con filtración) | Preopen 18h | Preopen 24h |
|---|---|---|---|
| PROD | 1.02 | 0.69 | 0.76 |
| LEGACY | 0.94 | 0.67 | 0.74 |
| NESTED_SPLIT | 1.06 | 0.68 | 0.74 |
| NESTED_CTL | 1.00 | 0.70 | 0.77 |

- Alrededor de un tercio del CLV de totales NBA del replay venía de la filtración.
- La ventaja del split sobre el legacy desaparece: pasa de +0.13* a +0.005.

**CLV del SOS re-expresado.**
- Con preclose daba `+0.25 [+0.08, +0.43]*`; con preopen da `+0.05 [−0.11, +0.21]`, no significativo.
- El SOS se mantiene por sus ganancias limpias al cierre, pero ya no se le atribuye ganancia de CLV.

**Cobertura de lesiones.** El impacto medio por juego es 3.59 con preclose, 2.39 con preopen 18h y 1.99 con 24h.

**Decisión pre-registrada.** Se rechaza el split: no tiene ganancia propia demostrada. La recomendación pre-registrada es volver al arrastre único 0.40, y queda pendiente de tu aprobación.
- **Costo de revertir:** producción le gana al legacy en MAE vs cierre (`−0.039*`) y no es peor en nada. Esa ventaja, sin embargo, se midió con pesos elegidos usando todas las temporadas.
- En esta corrida no se prueba ningún otro peso.

## 7. Gates de totales NBA T1–T3 (pre-registrados 2026-12-14, antes de correr; sustituyen al G2 conjunto)

Un cambio a la vez; cada uno contra la producción por nombre y nunca contra otro candidato.

**Baseline `PROD_NBA_TOTAL_v6`** (producción tras la reversión E-02R, commit `e2fd57d`):
- Ridge SOS cloud: α 5, step, w 1.0, rampa 10.
- Encogimiento `0.85/0.88/1.00`.
- Arrastre de lesiones único `0.40`; centro `clamp(2·Σcap/30, 1.0, 2.4)`.
- B2B 0; escala 1H 0.50.

**Reglas comunes:**
- **Paridad del replay.** Con las constantes de producción, el candidato reproduce `pinned` (= `base`) con diff 0.0 y `calculate_nba_fair_line` con diff 0.0, tanto en preclose como en preopen. Exige `games_checked ≥ 1`; si no hay filas, es FAIL.
- **Métricas con entrada al cierre**, usando lesiones preclose (`< tip`): MAE vs cierre, MAE vs final, Brier/LL del over al cierre y MAE 1H vs 1H real.
- **CLV al opener ESPN**, usando lesiones preopen (`report_time <= tip − 18h`), con el fair y el pool de liga también preopen y `|fair − open| ≥ 3.0`.
- **Folds.** Se selecciona en 2024-25 y se prueba en 2025-26; se selecciona en 2024-26 y se prueba en 2026-27. La selección es el mínimo MAE vs cierre en entrenamiento (preclose).
- **Bootstrap** pareado por día de juego, `B = 4,000`, `seed = 7`.
- **Mínimos (FAIL si no se cumplen):**
  - `n_test ≥ 1,000`.
  - ≥ 150 juegos por temporada de test (2026-27 va en curso, con ~207; el 300 de E-02R era inalcanzable y fue error mío).
  - ≥ 100 apuestas CLV por brazo.
  - Ninguna métrica con `n = 0`.

**Regla de envío. Se cumple todo esto o se rechaza:**
1. El elegido es distinto de producción y es el mismo, o adyacente en la grilla, en ambos folds. Si ambos folds eligen producción, el resultado es "sin cambio" y queda documentado como rechazado.
2. MAE vs cierre o MAE vs final tiene IC 95% < 0, y ninguno de los dos es significativamente peor.
3. Brier, LL, MAE 1H y CLV preopen no son significativamente peores.
4. En la métrica de ganancia, el delta es ≤ 0 en ambas temporadas de test.

Si falla, se rechaza, se documenta en AGENTS.md con su artefacto y no se prueba otro ajuste en la misma corrida.

### T1 — Doble encogimiento tras el SOS
- Grilla `(off, def)`: `{(0.85, 0.88) prod, (0.90, 0.92), (0.95, 0.96), (1.00, 1.00)}`. El pace queda en 1.00.
- Contexto: el SOS ya encoge vía α; la hipótesis de Gemini es que el `0.85/0.88` posterior encoge dos veces.
- Artefacto: `validation/nba_totals_shrink_postsos_oos_results.json`.

### T2 — Techo del centro de lesiones `NBA_INJURY_CENTER_MAX`
- Grilla: `{2.4 prod, 2.8, 3.2, 3.6, sin techo}`, con el mínimo en 1.0 fijo.
- El centro crudo `2·Σcap/30` se reconstruye del pool causal del replay. Paridad: `clamp(crudo, 1.0, 2.4)` == centro de producción, diff 0.
- Descriptivo pre-registrado: p10/p50/p90 del centro crudo por temporada y % de días saturados en 2.4.
- Artefacto: `validation/nba_totals_center_cap_oos_results.json`.

### T3 — Normalización de tiempo extra a 48 minutos en el ridge SOS de totales
- **Candidato.** En `build_nba_off_def_design`, los puntos de cada juego con tiempo extra se escalan a 48 minutos:
  - factor `f = 48 / (48 + 5·n_ot)`, aplicado a los puntos y al término de suerte de 3PT;
  - luego se re-nivela `y` para conservar la media causal de entrenamiento, de modo que el tiempo extra esperado de la liga quede en el nivel y la normalización solo quite el ruido de tiempo extra por equipo.
- `n_ot` = número de periodos − 4, de los linescores ESPN (sdv schedule).
- Brazo binario: no hay selección y el criterio 1 se cumple trivialmente.
- Precondiciones:
  - ≥ 1 juego con tiempo extra; se reporta el % de juegos con OT por temporada;
  - con `f = 1` (sin normalizar) reproduce producción con diff 0.0.
- **Si pasa**, producción necesita guardar `n_ot` en `nba_game_results`, que hoy no existe; eso se implementa solo con tu aprobación.
- Artefacto: `validation/nba_totals_ot48_oos_results.json`.

### Resultados T1–T3 (2026-12-14). Baseline `PROD_NBA_TOTAL_v6`; n_test = 1,278 (2025-26: 1,071, 2026-27: 207); B = 4,000

**Paridad.** Diff 0.0 en preclose y en preopen: brazo de producción contra el replay, `calculate_nba_fair_line` y centro reconstruido. En T3, `f = 1` reproduce producción con diff 0.0.

**Nota de transparencia.** La primera corrida de T1 falló en la paridad preopen: el centro reconstruido omitía las fechas sin lesiones. Corregí la reconstrucción, que ahora se captura directamente del replay. El gate no cambió.

| | T1 encogimiento 1.00/1.00 (ambos folds) | T2 techo del centro (folds: sin techo / 3.6) | T3 tiempo extra a 48 min |
|---|---|---|---|
| MAE vs cierre | **−0.099 [−0.116, −0.081]*** | **+0.056 [+0.029, +0.083]*** (peor) | **−0.066 [−0.098, −0.034]*** |
| MAE vs final | **−0.025 [−0.045, −0.007]*** | +0.009 | −0.028 [−0.065, +0.009] |
| Brier del over | −0.00006 | +0.00004 | −0.00018 |
| LL del over | −0.00013 | +0.00008 | −0.00035 |
| MAE 1H | +0.0015 | −0.0075 | **−0.019 [−0.036, −0.003]*** |
| CLV preopen | **+0.139 [+0.051, +0.237]*** (0.67 → 0.81 pts) | −0.009 | +0.085 [−0.027, +0.211] |
| Por temporada (cierre) | −0.100 / −0.098 | +0.059 / +0.044 | −0.056 / −0.119 |
| Decisión | **Pasa → pendiente de tu aprobación** | **RECHAZADO** | **Pasa → pendiente de tu aprobación** |

Notas por cambio:
- **T1.** En 2026-27 (n = 207), MAE vs final `+0.021`, Brier `+0.0003` y LL `+0.0006`, ninguno significativo. Los puntos intermedios de la grilla mejoran de forma monótona (0.90: −0.036*; 0.95: −0.069*).
- **T2.** El centro crudo del replay sí satura: 96–98% de los días en 2024-26, con p50 3.3–3.6. Aun así, quitar el techo empeora OOS.
- **T3.** El tiempo extra aparece en el 4.4–4.9% de los juegos por temporada completa.

**T1 y T3 se probaron por separado contra producción; su combinación no está validada.** Si apruebas ambos, primero corre un gate conjunto con guarda de componentes. T3 además requiere guardar `n_ot` en `nba_game_results` (cambio de esquema y de ingesta).

## 8. Gate conjunto T1 + T3 (pre-registrado 2026-12-14, antes de correr; T1 ya en producción `97c18fe`)

**Baseline `PROD_NBA_TOTAL_v7`** (producción tras T1, `NBA_TOTAL_MODEL_VERSION = v2_sos_noshrink_inj040`):
- Ridge SOS cloud: α 5, step, w 1.0, rampa 10.
- Encogimiento off/def/pace `1.00/1.00/1.00`.
- Arrastre de lesiones único `0.40/0.40`; centro `clamp(2·Σcap/30, 1.0, 2.4)`.
- B2B 0; escala 1H 0.50.
- Lesiones preclose para las métricas de cierre y preopen (`report_time <= tip − 18h`) para el CLV.

**Candidato `PROD_NBA_TOTAL_v7 + OT48`.** Es exactamente el T3 de §7 (factor `f = 48/(48 + 5·n_ot)` en puntos y suerte de 3PT dentro del diseño SOS, con `y` re-nivelado a la media cruda), aplicado encima de v7. Nada más cambia.

**Walk-forward anidado.** En cada fold se elige entre `{v7, v7+OT48}` por el MAE vs cierre de entrenamiento (preclose):
- se selecciona en 2024-25 y se prueba en 2025-26;
- se selecciona en 2024-26 y se prueba en 2026-27.

Se compara la selección anidada contra v7. El candidato fijo contra v7 se reporta solo como información.

**Paridad. Si cualquiera falla, el resultado es FAIL_PRECONDITIONS:**
- El brazo v7 reproduce `calculate_nba_fair_line` con diff 0.0 en preclose y en preopen, con `games_checked ≥ 1`. Si revisa 0 filas, FAIL.
- El brazo OT48 con `f = 1` reproduce v7 con diff 0.0.
- Las constantes de producción leídas son las esperadas: `1.00/1.00` y lesiones `0.40/0.40`.

**Mínimos:** los de §7. `n_test ≥ 1,000`, ≥ 150 juegos por temporada de test, ≥ 100 apuestas CLV por brazo, ≥ 1 juego con OT y ninguna métrica con `n = 0`.

**Bootstrap** pareado por día de juego, `B = 4,000`, `seed = 7`.

**Regla de envío. Se cumple todo esto o T3 se rechaza:**
1. Ambos folds eligen v7+OT48. Si algún fold elige v7, el resultado es "sin cambio" y T3 se rechaza.
2. MAE vs cierre o MAE vs final tiene IC 95% < 0, y ninguno de los dos es significativamente peor.
3. MAE vs final, Brier del over y Log-Loss del over no son significativamente peores. El CLV preopen tampoco es significativamente peor.
4. En la métrica de ganancia, el delta es ≤ 0 en ambas temporadas de test.

**MAE 1H.** Se reporta aparte, en su propio bloque. Si es significativamente peor, también bloquea; es la regla más estricta y la fijo ahora, antes de ver el resultado.

**Informativo, no decide:** la combinación v6 → v7+OT48 contra v6, para la guarda de componentes.

**Artefacto:** `validation/nba_totals_t1t3_joint_oos_results.json`, generado por `scripts/eval_nba_totals_t1t3_joint_oos.py`.

**Si no pasa,** T3 queda rechazado y documentado en AGENTS.md, sin reintentar con otro ajuste en la misma corrida. **Si pasa,** entrego el plan de implementación (esquema `n_ot` en `nba_game_results`, ingesta y relleno histórico sin leakage) y no implemento nada sin tu aprobación.

### Resultado gate conjunto (2026-12-14, `validation/nba_totals_t1t3_joint_oos_results.json`). Baseline `PROD_NBA_TOTAL_v7`; n_test = 1,278 (2025-26: 1,071, 2026-27: 207); B = 4,000

**Paridad.** Diff 0.0 en preclose y en preopen contra `calculate_nba_fair_line`, con `games_checked = 2,349` en los tres brazos (v7, OT48, v6). El brazo OT48 con `f = 1` reproduce v7 con diff 0.0.

**Nota de transparencia.** El primer arranque se detuvo antes de calcular cualquier métrica: el assert de paridad del replay base falló (diff 1.3). El motivo era que `eval_nba_totals_sos_oos.py` tenía `PROD_TOTAL_SHRINK = 0.85/0.88` fijo, mientras producción ya está en 1.00/1.00. Ahora el harness lee el encogimiento vigente al momento de la llamada. El gate no cambió.

**Folds.** Ambos eligen v7+OT48: entrenamiento 3.934 → 3.840 y 3.807 → 3.723.

| Anidado vs v7 | Delta [IC 95%] |
|---|---|
| MAE vs cierre | **−0.087 [−0.123, −0.051]*** (−0.075 / −0.149 por temporada) |
| MAE vs final | −0.034 [−0.077, +0.008] (−0.018 / −0.116) |
| Brier del over | −0.00021 [−0.00054, +0.00012] |
| LL del over | −0.00041 [−0.00109, +0.00024] |
| CLV preopen | +0.008 [−0.096, +0.119] (0.81 → 0.82 pts; n = 570 / 562) |
| **MAE 1H (bloque aparte)** | **−0.023 [−0.041, −0.004]*** (2025-26: −0.024*; 2026-27: −0.018 n.s.) |

**Componentes (informativo).**
- v7 vs v6 reproduce exactamente el artefacto T1: MAE vs cierre −0.099*, CLV +0.139*.
- v7+OT48 vs v6: MAE vs cierre −0.186*, MAE vs final −0.059*, MAE 1H −0.021*, CLV +0.147*.

**Decisión: PASA (SHIP_CANDIDATE_PENDING_APPROVAL).** No hay ninguna métrica significativamente peor y la ganancia vs cierre es ≤ 0 en ambas temporadas.

**Lectura honesta.** Encima de T1, OT48 mejora el ajuste al cierre y el 1H, pero no mejora el CLV preopen (+0.008, no significativo) ni el resultado final de forma significativa. No se implementa sin tu aprobación.

## 9. Gate NFL totales: paridad de lesiones y ablaciones de ritmo / zona roja (pre-registrado 2026-12-14, antes de correr; sustituye a G1 de §4)

### 9.1 Verificación de las dos afirmaciones de Gemini (código actual, `1d77c23`)

**(1) "El harness que validó el ridge de totales NFL nunca pasó `home_injuries`/`away_injuries`": CONFIRMADO.**
- `scripts/eval_nfl_totals_ridge_oos.py:165-170` llama `calculate_nfl_fair_line(dict(hs), dict(as_), pg["inj_h"], pg["inj_a"], ...)`: pasa impactos de equipo como `home_injury_impact`/`away_injury_impact` (`engine/fair_line.py:355-356`) y nunca las filas `home_injuries`/`away_injuries` (`engine/fair_line.py:362-363`).
- Con ambas listas en `None` el motor cae al fallback binario `-1.5 if (h_inj >= 3.0 or a_inj >= 3.0) else 0.0` (`engine/fair_line.py:445-448`).
- Ese fallback entra en los offsets con que se ajustó el mapping en fold (`scripts/eval_nfl_totals_ridge_oos.py:225`). La "paridad 0.0002" del artefacto `nfl_totals_ridge_oos_results.json` era contra esa réplica, no contra producción.
- Ningún script de `scripts/` pasa `home_injuries` (grep): `eval_nfl_ratings_oos.py:272-273` y sus derivados (descanso, spreads) usan el mismo fallback para el total.

**(2) "Producción inyecta `inj_total_adj` sin centrar ni cap, arrastre medio ≈ −0.80 pts/partido": PARCIALMENTE CORRECTO.**
- Producción sí pasa las filas: `compute_fair_line_for_game` (`engine/fair_line.py:1235-1250`) y `/api/signals/active` (`api/server.py:412`, `:436`) → `compute_nfl_injury_total_adjustment` (`engine/fair_line.py:142-164`, usado en `:445-446`): `−0.55·ofensivo + 0.30·defensivo`.
- **Sin centrar: confirmado.**
- **"Sin cap": incorrecto.** Está acotado a `[−3.5, +2.0]` (`engine/fair_line.py:164`). El cap casi nunca muerde: 0.1% de los juegos históricos y 0/17 en vivo.
- **−0.80 en vivo: confirmado.** `totals.json` exportado 2026-12-14T18:31Z, 17 juegos NFL (semana 15), recalculado desde `home_injuries`/`away_injuries` exportados: media **−0.81**, mediana −0.80, 16/17 negativos.
- **Histórico más bajo.** Réplica con reportes oficiales nflverse + `estimate_nfl_injury_impact` de producción + dedup de QB, 2018–2026, n = 2,434: media **−0.54**, mediana −0.43, 77% negativos, 22% positivos. Por temporada va de −0.45 a −0.61.
- **Lo que vio el mapping.** El fallback del harness tiene media −0.39 y solo es ≠ 0 en 26% de los juegos (siempre −1.5). El mapping absorbió ese nivel; producción aplica un término continuo 0.15 (histórico) a 0.42 pts (vivo) más bajo en promedio, con otra forma por juego.
- **Diferencia de fuente.** En vivo son filas ESPN; la réplica histórica usa reportes oficiales nflverse. El histórico no puede reproducir las filas ESPN, y esa es una limitación declarada.
- **Divulgación.** Antes de registrar vi un diagnóstico con resultados: OLS de `(final − cierre)` sobre el término posicional, pendiente +0.34 e intercepto +0.80 (n = 2,434, sin IC). No es métrica del gate.

### 9.2 Gate

**Baseline `PROD_NFL_TOTAL_v2`** (producción actual, total completo):
- Ridge de totales con la config de producción: `pts+pass_rush`, HL 16, α 4, carryover 0.9, penalización mu/h 1.0. Pesos causales: juegos de semanas < w más el prior S−1, como en `eval_nfl_totals_ridge_oos.py`.
- Mapping de producción fijo: `NFL_TOTAL_RIDGE_MAPPING`.
- Ritmo `0.22·(plays − 62)`, zona roja (0.56 / 12.0 / 2.5, caps ±2.5 / ±1.0), clima y descanso.
- **Lesiones posicionales reales** `compute_nfl_injury_total_adjustment`, sin centrar, cap `[−3.5, +2.0]`, calculadas sobre filas por jugador:
  - fuente: reporte oficial nflverse de la semana w, estados Out/Doubtful/Questionable;
  - impacto: `estimate_nfl_injury_impact` de producción con el uso de QB causal;
  - dedup de QB independiente del orden: `ingestors/injuries.py:1446-1458`.
- Se replayea llamando al motor real: `calculate_nfl_fair_line(..., home_injuries=filas, away_injuries=filas)` con `total_off/def_rating`, `total_hfa_term` y `rest_days`.

El harness anterior, con el fallback, se llama `PROD_NFL_TOTAL_v1_legacy` y es solo informativo.

**Paridad. Si cualquiera falla, el resultado es FAIL_PRECONDITIONS:**
- P1: el `fair_total` del motor es igual a `round(fuerza + ritmo + rz + lesiones + clima + descanso, 1)` en todos los juegos. Diff máximo 0.0 y `games_checked ≥ 1`: con 0 filas, FAIL.
- P2: el motor con `home_injuries = away_injuries = None` reproduce bit a bit el `prod_total` legacy del harness anterior. Así queda demostrado que la única diferencia es el término de lesiones.
- P3: suma de filas por jugador tras el dedup = `eval_nfl_ratings_oos._team_injury_impact` en cada equipo-juego, diff 0.0.
- P4: constantes leídas en tiempo de ejecución iguales a las esperadas: mapping, −0.55/+0.30, `[−3.5, 2.0]`, 62/0.22 y 0.56/12/2.5.

**Brazos.** Todos re-ajustan el mapping en fold por OLS vs el cierre en las temporadas < S, el mismo procedimiento que eligió el mapping de producción. Los ratings quedan fijos.
- **R0 = (a-i) "paridad":** offsets de producción con el término posicional. Centrar con una constante equivale exactamente al intercepto re-ajustado, así que a-i es el brazo "paridad + centro constante (media de entrenamiento)".
- **(a-ii) centro dinámico:** `inj_c = adj − c_w`, con `c_w` = media del término posicional sobre todos los juegos de la semana w (la liga de esa semana, como el centro vivo de NBA). Como sensibilidad se corre el centro rezagado `c_{w−1}` (en la semana 1, la media de entrenamiento); debe dar el mismo signo en la métrica de ganancia. Nota: los juegos de jueves ven los estados de viernes de los equipos del domingo, lo que afecta a ≤ ~6% de los juegos; el rezagado no tiene ese problema.
- **Brazo (a):** elección anidada {a-i, a-ii} por MAE vs cierre de entrenamiento. a-ii solo es candidato si lo eligen ≥ 4/6 folds; si no, el candidato de (a) es a-i.
- **(b)** R0 sin `pace_adj`. **(c)** R0 sin `rz_adj`. **(d)** R0 sin ambos. Así cada ablación mide el componente sobre la base con lesiones reales.
- **Informativo, no decide:** R0 sin término de lesiones, y v1_legacy.

**Walk-forward anidado.** Test S ∈ 2021…2026, entrenamiento 2018…S−1, juegos REG + POST completos con cierre. Bootstrap pareado por bloques de semana de juego `(temporada, semana)`, `B = 4,000`, `seed = 7`.

**Mínimos:**
- `n_test ≥ 1,000` y ≥ 150 juegos por temporada de test.
- Ninguna métrica con `n = 0`.
- ≥ 1 juego con término de lesiones ≠ 0 en cada temporada de test.

**Métricas, con entrada al cierre de nflverse:**
- MAE `fair − cierre`, MAE vs total final, y Brier / Log-Loss de P(over el cierre) con `engine.probability` y el prior/σ de producción.
- Guarda: MAE 1H vs el 1H real (el 1H hereda ×0.49).
- Informativo: sesgo medio `fair − cierre` y % OVER.

**CLV: no medible sin look-ahead, así que queda fuera del gate.**
- `games.csv` solo tiene el cierre.
- Los openers AN de NFL (libro 30, solo desde 2024) son anteriores a los reportes de lesiones de la semana y a menudo a los juegos de la semana previa (AGENTS, auditoría de umbrales #5).
- No se calcula ese CLV contaminado ni se cita. El CLV se mide forward en `signals_log` (`line_novig_sym_v2`) tras implementar, y nunca rescata un brazo.

**Regla de aprobación por brazo X vs `PROD_NFL_TOTAL_v2`. Se exige todo:**
1. **Ganancia:** IC Bonferroni (98.75%, 4 brazos) < 0 en al menos una de MAE vs cierre, MAE vs final, Brier o LL. Además, delta ≤ 0 en esa métrica en ≥ 4/6 temporadas de test.
2. **Nada peor:** ninguna de MAE vs cierre, MAE vs final, Brier, LL o MAE 1H con IC 95% > 0.
3. **No basta acercarse al cierre:** si la única mejora significativa es MAE vs cierre, los deltas puntuales de MAE vs final, Brier y LL deben ser ≤ 0.
4. **Guarda de componentes:**
   - (a): a-i vs PROD cumple 2–3. Si el candidato es a-ii, además a-ii vs a-i no es significativamente peor en nada, y la sensibilidad rezagada tiene el mismo signo.
   - (b) y (c): R0 vs PROD cumple 2–3, y X vs R0 no es significativamente peor (95%) en nada.
   - (d): lo mismo, y además (b) y (c) por separado no son significativamente peores que R0 en ninguna métrica. El conjunto no se aprueba si un componente empeora.
5. **Si pasan varios brazos,** se propone solo el de menor Brier OVER anidado. Combinar brazos que no se probaron juntos requiere otro gate.

**Qué haría que NO se implemente (cualquiera basta):**
- Falla cualquier paridad P1–P4, o se revisan 0 filas, o no se cumple algún mínimo.
- Ningún brazo logra un IC Bonferroni < 0, o la ganancia se da en < 4/6 temporadas.
- Cualquier métrica significativamente peor (MAE vs final, Brier, LL, MAE vs cierre o 1H) en el brazo o en uno de sus componentes.
- R0 significativamente peor que PROD en algo: bloquea (a), (b), (c) y (d).
- La única mejora es acercarse al cierre con MAE vs final, Brier o LL con delta puntual > 0, aunque no sea significativo.
- (d) gana pero (b) o (c) por separado empeoran contra R0.
- El CLV no puede rescatar nada.

**Fuera de alcance, no se toca:** spreads NFL, ML, guard 1/3, `nfl_total_edge_threshold = 2.0`, priors, σ y la config del ridge.

**Artefacto:** `validation/nfl_totals_injury_parity_oos_results.json`, generado por `scripts/eval_nfl_totals_injury_parity_oos.py`.

**Si ningún brazo pasa,** queda rechazado y documentado en AGENTS.md con el artefacto, sin reintentar con otro ajuste en la misma corrida. Producción conserva el término posicional sin centrar, y queda documentado que su mapping se ajustó con el fallback. **Si un brazo pasa,** entrego el plan de implementación y espero aprobación.

### Resultado §9 (2026-12-14, `validation/nfl_totals_injury_parity_oos_results.json`). Baseline `PROD_NFL_TOTAL_v2`; n_test = 1,631 (2021–2025: 284–285 por temporada, 2026: 207); B = 4,000

**Precondiciones: todas pasan.**
- P1: 0.0 en 2,499 juegos, componentes redondeados 0 discrepancias.
- P2: 0.0 en 2,499 juegos.
- P3: 0.0 en 4,998 equipo-juegos.
- P4: constantes OK.
- Mínimos OK. El término de lesiones es ≠ 0 en 98.9% de los juegos de test, con media −0.543.

**Deltas vs `PROD_NFL_TOTAL_v2`** (IC 95%; * = significativo; positivo = peor):

| Brazo | MAE vs cierre | MAE vs final | Brier OVER | LL OVER | MAE 1H |
|---|---|---|---|---|---|
| (a) = a-i (a-ii elegido 0/6 folds) | +0.024 [−0.002, +0.051] | +0.020 [−0.001, +0.042] | +0.0002 n.s. | +0.0004 n.s. | +0.004 n.s. |
| (b) sin ritmo | **+0.050 [+0.017, +0.083]*** | +0.010 n.s. | +0.0001 n.s. | +0.0002 n.s. | +0.007 n.s. |
| (c) sin zona roja | +0.034 [−0.004, +0.072] | +0.027 [−0.005, +0.057] | +0.0002 n.s. | +0.0004 n.s. | +0.007 n.s. |
| (d) sin ambos | **+0.056 [+0.017, +0.096]*** | +0.017 n.s. | +0.0001 n.s. | +0.0003 n.s. | +0.009 n.s. |

**Guardas de componentes, contra R0:**
- (b) MAE vs cierre +0.026 [+0.009, +0.044]*.
- (c) n.s. en todo.
- (d) +0.032 [+0.008, +0.057]*.
- a-ii +0.025 [+0.013, +0.039]*; su versión rezagada +0.018 [+0.007, +0.030]*.

**Decisión: RECHAZADO.**
- Ningún brazo logra una ganancia con IC Bonferroni (regla 1).
- (b) y (d) además son significativamente peores vs cierre (regla 2) y fallan la guarda de componentes.
- Todos los deltas puntuales son ≥ 0 en MAE vs cierre, MAE vs final, Brier y LL.

**Informativo, no decide:**
- Quitar el término de lesiones (R0 sin lesiones) vs PROD: MAE vs cierre +0.127 [+0.088, +0.165]* y MAE vs final +0.051 [+0.014, +0.090]*. El término posicional de producción sí aporta información.
- El total legacy del harness anterior (fallback −1.5, fuerza EPA) vs PROD: MAE vs cierre +0.356*.

**Limitación que no estaba en el pre-registro, divulgada aquí.** El mapping de producción se ajustó sobre 2018–2026 completo (`scripts/eval_nfl_totals_ridge_oos.py:589-593`), así que incluye las temporadas de test. Eso favorece al baseline en toda comparación contra PROD: sesgo `fair − cierre` de +0.04 en PROD contra +0.40 en los brazos re-ajustados en fold. Las comparaciones limpias, todas anidadas contra R0, dan el mismo veredicto:
- el centro dinámico empeora;
- quitar ritmo empeora;
- quitar zona roja es neutro.

No se reintenta con otro ajuste en esta corrida.

**Qué queda en producción:** sin cambios. Término posicional sin centrar con cap [−3.5, +2.0], ritmo, zona roja y mapping. Queda documentado que ese mapping se ajustó con el fallback de lesiones, y que re-ajustarlo con el término real no mostró ganancia.

## 10. Diagnóstico: por qué los totales NHL en vivo salen cargados a OVER y la réplica histórica a UNDER (2026-12-14; diagnóstico, sin cambio de modelo)

**Artefactos.**
- Script: `scripts/diag_nhl_totals_over_lean.py`.
- Salida: `validation/nhl_totals_over_lean_diagnostic.json`.
- Réplica: Track 3 de producción (situacional + prior S-1 `LIN40_r90`), AN opener/cierre, lag 1. Captura `(λh, λa, fair, B2B)` por juego y verifica que la secuencia coincide 1:1 con el `n` de Track 3.
- Señales vivas: las 17 de `clv.json` (`by_market.totals.recent_signals`, NHL), emparejadas juego a juego, 17/17.

**Cómo decide producción un total NHL solo-fair.**
1. Edge en goles contra la línea **cruda**, sin mirar el precio (`engine/evaluator.py:420`).
2. Tier 2 solo-fair exige `edge ≥ 0.35 × 1.5 = 0.525` y que no haya movimiento adverso ≥ 0.5 (`evaluator.py:462-468`, `settings.py:103,113`).
3. Prior 0.60 anclado al no-vig **actual** (`evaluator.py:472-494`).
4. EV > 0 al precio actual de consensus.

### 10.1 Qué se comparó y qué salió

| | Vivo (17 señales, 30-nov a 13-dic) | Réplica, misma ventana (n = 101) |
|---|---|---|
| Fair medio | 6.228 | 6.159 (vivo − réplica emparejado: +0.108) |
| SD del fair | 0.09 (pizarra del 14-dic) | 0.126 (cierre SD 0.455, pendiente fair~cierre 0.09) |
| Juegos con fair ≥ 6.0 | — | 89% |
| Líneas | 12 OVER 5.5, 1 OVER 6.5, 4 UNDER 6.5 | opener: 39.6% en 5.5, 60.4% en 6.5, ninguna en 6.0 |
| % OVER de los triggers | 76.5% | **0%** al precio del opener AN (3 triggers) |

**Lambdas.** Iguales en construcción. `_lambdas_and_fair_total` es la réplica de `calculate_nhl_fair_line` con paridad 0.0 verificada en Track 3. El nivel de fair vivo y el de la réplica difieren en solo +0.108.

**Sensibilidad al precio, misma regla de producción (0.525 + EV), mismo fair y misma línea, cambiando solo el precio de entrada:**

| Precio de entrada | Ventana 30-nov a 13-dic | 2026-27 completo (n = 487) | 2025-26 | 2024-25 |
|---|---|---|---|---|
| Opener AN (book 30, hold medio 4.55%) | 0% OVER (3) | 4.3% (23) | 1.0% (193) | 9.6% (104) |
| Opener re-preciado a hold 4.5% | 0% (3) | 8.3% (24) | 1.0% (202) | 8.7% (126) |
| Opener re-preciado a hold 3% | 63.6% (11) | 51.0% (49) | 3.9% (233) | 15.2% (158) |
| Cierre AN (línea y precio) | **71.4% (7)** | 27.8% (36) | 4.3% (232) | 16.8% (143) |
| Opener sin vig (cota, ficticio) | 87.1% (31) | 80.6% (124) | 27.3% (311) | 47.9% (257) |

**Precio de los 12 OVER 5.5 vivos.** Medio −123 en vivo contra −129 en el opener AN, con −141 en varios juegos. Al precio del opener AN, el EV de la réplica para cada OVER 5.5 sale negativo, entre −0.65% y −5.0%, aunque el edge en goles sea ≥ 0.525. Los UNDER 6.5 a +105/+123 sí pasan.

### 10.2 Clasificación

> **Corregida por §12 (reconciliación con Gemini).** La conclusión "la causa principal es de medición" no se sostiene para la carga OVER **observada**: 13 de 13 OVER vivos son anteriores a M-02 y 9 de 13 anteriores al fair actual. Ver §12.1.

**1. Medición (sí, es la causa de la divergencia).**
- El "la réplica sale a UNDER" es un artefacto del precio de entrada del harness. El harness entra al opener de un solo libro (book 30), con OVER 5.5 muy cargado; producción entra al consensus del momento.
- Con el precio de cierre, la misma réplica, en la misma ventana, da 71.4% OVER contra 76.5% en vivo.
- La precondición de G3 (§4), "el harness da 0.5% OVER contra ~90% en vivo", medía eso, no una diferencia de modelo.
- La regla 0.35 de los harnesses viejos tampoco es la de producción: solo-fair exige 0.525.

**2. Población de apuestas (sí, explica la carga OVER en vivo).**
- El fair está comprimido: SD 0.13 contra 0.455 del cierre, pendiente fair~cierre 0.09–0.22 en todas las temporadas. Está centrado en ~6.15 en 2026-27, contra 5.97 en 2025-26.
- Con eso, el lado lo decide la línea que cuelga el libro, no el juego:
  - una línea 5.5 pasa el edge de 0.525 casi siempre (fair ≥ 6.025 en ~89% de los juegos);
  - una 6.5 casi nunca (necesita fair ≤ 5.975).
- El filtro EV al precio decide cuáles OVER 5.5 entran.
- En 2026-27 hay 35–40% de líneas en 5.5 y ninguna en 6.0, más que la mezcla de 2025-26. Por eso la población viva es OVER 5.5.

**3. Modelo (no causa la divergencia, pero la habilita).**
- No hay diferencia de modelo entre vivo y réplica: mismo nivel, misma compresión, mismas lambdas.
- La compresión del fair es un rasgo del modelo compartido por ambos. Hace que la señal dependa de la línea y del precio más que de información del juego.
- No es algo que este diagnóstico autorice a cambiar. El edge en pp ya se rechazó el 2026-12-10, y los umbrales, el prior y σ no se tocan.

**4. Datos en vivo (menor, no explica la dirección).**
- El vivo sale +0.108 por encima de la réplica.
- El caché de gamelogs de la réplica termina el 2026-11-30, así que en diciembre sus lesiones y porteros están congelados. Por eso no puedo atribuir esos +0.108 con precisión.
- Es chico frente al 0.525 y no cambia el lado: la réplica a precio de cierre ya reproduce la carga OVER sin datos vivos.

### 10.3 ¿Hay valor? (para M-01, informativo)

- **Vivo, CLV E-01 (consulta B de Muse):** n = 16, +0.074 goles, 37.5% positivas.
- **Vivo, récord (export):** 8-9, ROI −10.6%. OVER 6-7 (OVER 5.5 6-6), UNDER 2-2.
- **Réplica, OVER disparados a precio de cierre:**
  - 2024-25: n = 24, 54.2%, ROI +1.7%.
  - 2025-26: n = 10, 50%, −0.9%.
  - 2026-27: n = 10, 30%, −41.9%.
- Ninguna muestra es suficiente para un IC.

**Conclusión.** No hay evidencia de valor ni de daño significativo. La carga OVER no es un bug de datos en vivo ni una divergencia del modelo. Es la combinación de:
- un fair comprimido;
- una regla de edge contra la línea cruda;
- la mezcla de líneas 5.5/6.5 de esta temporada;
- un filtro EV sensible al precio.

M-01 queda sin bloquear. Bloquear o re-gatear los totales NHL solo-fair tocaría el guard 1/3 y necesitaría su propio gate pre-registrado; no se propone aquí.

## 11. Gate B2B NHL: rebalanceo ofensivo/defensivo con el margen fijo (pre-registrado 2026-12-14, antes de correr; sustituye a G3 de §4; no reabre NHL-1)

> **Sustituido por el gate unificado de §12.4.** No se corre esta versión.

### 11.1 Split actual verificado (`engine/fair_line.py`, `main` = `9e94404`)

**Penalización**, `fair_line.py:569-574`:
- `pen = 0.24` sin portero confirmado (`settings.py:62`).
- `pen = 0.12` solo skaters con portero confirmado (`settings.py:63`).

**Lambdas**:
- `fair_line.py:632-633`: `exp_home_reg = … − 1.00·h_pen + 0.35·a_pen`.
- `fair_line.py:642-643`: `exp_away_reg = … − 1.00·a_pen + 0.35·h_pen`.
- Después se aplica `× NHL_REG_SCALE 0.953` (`:647-648`).

**`rest_adj`**: `(a_pen − h_pen) × 1.35` en `fair_line.py:658`. Es informativo; el margen sale de las lambdas.

**Efecto actual** (equipo B2B, λ base 3.05 por lado, PMF exacta):

| Portero | Margen | Total final esperado |
|---|---|---|
| Sin confirmar (0.24) | −0.309 | −0.148 |
| Confirmado (0.12) | −0.154 | −0.073 |

**Réplica de harness:**
- `scripts/eval_nhl_preseason_prior_oos.py:280-283`, con 0.24 fijo.
- `scripts/eval_nhl_goalie_fatigue_oos.py:1138-1139`, el buffer vectorizado de NHL-1.

### 11.2 Candidatos

- `b_def` = coeficiente sobre la λ del **rival**: la defensa del equipo B2B cede.
- `b_off = 1.35 − b_def` = coeficiente sobre la λ **propia**.
- El margen queda fijo en `1.35·pen` para todo candidato. Solo se mueve el total, `(b_def − b_off)·pen`.
- `b_def ∈ {0.00, 0.175, 0.35 (prod), 0.50, 0.675, 0.85, 1.00}`.

Efecto en el total para un equipo sin portero confirmado:

| `b_def` | 0.00 | 0.175 | 0.35 | 0.50 | 0.675 | 0.85 | 1.00 |
|---|---|---|---|---|---|---|---|
| Δ total | −0.304 | −0.226 | −0.148 | −0.081 | −0.002 | +0.076 | +0.143 |

**Fijos:**
- Las magnitudes 0.24 / 0.12 (NHL-1 cerrado).
- Porteros, viaje (0.0), lesiones, umbrales, prior 0.60, σ y el guard 1/3.

### 11.3 Harness

- **Baseline por nombre: `PROD_NHL_B2B_v1`.** Es Track 3 de producción (situacional + `LIN40_r90`) con `b_def = 0.35`, en el buffer de `eval_nhl_goalie_fatigue_oos.py` con `keep_024|bak=0|fat=0`.
- **Paridad:** 0.0 contra `calculate_nhl_fair_line` (λ, fair total y margen) en todos los juegos de test. Paridad ≠ 0.0, o 0 filas revisadas, hacen **FAIL**.
- **Folds anidados:**
  - selección en 2024-25 → test 2025-26;
  - selección en 2024-26 → test 2026-27.
- **Horizonte:** lag = 2 principal, sin filtración al opener AN según NHL-1. Lag = 1 solo como sensibilidad.
- **Selección dentro del fold:** mínima Log-Loss de OVER (PMF exacta a la línea de cierre) en las temporadas de entrenamiento. En empate gana producción. Es un solo candidato anidado por fold, así que basta un IC al 95%. Las 7 variantes fijas se reportan, pero no deciden.
- **Bootstrap:** por día de juego, B = 4,000, semilla fija.

**Precondiciones; si alguna falla, el resultado es INCONCLUSO y no se implementa:**
- ≥ 300 juegos de test con B2B. Conteo previo, sin resultados: 2025-26 = 352, 2026-27 = 102, total 454.
- Paridad 0.0.
- n > 0 en cada métrica.

### 11.4 Métricas

Todas sobre todos los juegos de test; los que no tienen B2B tienen delta 0 por construcción.

**Principales:**
- (P1) MAE del total contra el total de cierre sin vig.
- (P2) CLV de totales E-01: `line_clv_symmetric` (`validation/clv_tracker.py:315`, `line_novig_sym_v2`). Entrada al opener AN (línea y precios de ambos lados) contra el cierre AN, con la regla de producción (0.525 solo-fair + EV > 0 al precio de entrada, prior 0.60). También se reporta en pp a la misma línea.

**De resultado** (no pueden empeorar):
- MAE del total contra el final.
- Brier y Log-Loss de OVER a la línea de cierre.

**Guardas:**
- MAE contra el margen de cierre. Debe ser ≈ 0 por construcción; se verifica.
- Brier y LL de ML y PL.
- CLV de ML y de PL en pp (E-01, misma línea).

**Descriptivo** (no decide, por §10): % OVER y mezcla de líneas de los triggers al precio del opener y al de cierre, contra producción.

### 11.5 Qué haría que NO se implemente (cualquiera basta)

1. Algún fold elige `b_def = 0.35`, o los dos folds eligen valores distintos.
2. Ni P1 ni P2 mejoran con un IC 95% que excluya 0.
3. MAE vs final, Brier OVER o LL OVER con delta puntual > 0 (peor), aunque no sea significativo; o cualquiera de ellos significativamente peor.
4. Cualquier guarda significativamente peor (IC 95%).
5. La métrica principal significativa es < 0 en alguna temporada de test por separado (2026-27 solo tiene 102 juegos B2B: se reporta igual).
6. Precondiciones incumplidas (INCONCLUSO), paridad ≠ 0.0 o 0 filas (FAIL).
7. El resultado depende de lag = 1: si a lag = 2 no pasa, no pasa.

**Si no pasa:** se rechaza y queda en AGENTS.md con el artefacto `validation/nhl_b2b_offdef_rebalance_oos_results.json`. No se reintenta con otro ajuste en la misma corrida.

**Si pasa:** se cambia solo el coeficiente 0.35 → `b_def` y 1.00 → `1.35 − b_def`, en `fair_line.py:632-633,642-643` y en las réplicas de harness. Va con test de regresión y versión de modelo NHL publicada, y a `main` solo con tu aprobación y la suite en verde.

## 12. Reconciliación del diagnóstico NHL con el reporte de Gemini, y gate B2B unificado (2026-12-14; diagnóstico sin cambio de modelo; el gate es pre-registro, no se ha corrido)

**Artefactos.**
- Script: `scripts/diag_nhl_totals_reconcile.py`.
- Salida: `validation/nhl_totals_over_lean_reconciliation.json`.
- Señales: las 17 de `clv.json`, con corte 2026-12-14T19:00Z.

**Regímenes, por la marca de tiempo de la señal:**
- **A:** antes del fair actual (`35f9f95`, prior S-1 `LIN40_r90`, 2026-12-06 20:57Z).
- **B:** fair actual con precio Monte Carlo.
- **C:** tras M-02 (`e4e7d5c`, PMF exacto, 2026-12-14 07:11Z).

**Cómo se re-precia cada señal.**
- Con la función de producción actual, `compute_total_verdict` (`engine/probability.py:895`): PMF exacto, prior 0.60 anclado al no-vig de la línea (`evaluator.py:472-494`).
- Al precio real de entrada (`side_odds`).
- El export no trae el momio contrario. Se reconstruye con un hold total de 3.0 / 4.5 / 5.2% (rango de consensus NHL, §2). Va 4.5% central y el rango entre corchetes.

### 12.1 Pregunta 1: de los 13 OVER vivos, ¿cuántos dispararían hoy?

| Régimen | Señales | OVER | Disparan hoy con su fair vivo, PMF exacto, precio real | Disparan con el fair actual (réplica Track 3) | Fair vivo − réplica |
|---|---|---|---|---|---|
| A (modelo retirado, Monte Carlo) | 11 | 9 | 2 [2–5] | **0 [0–0]** | +0.19 |
| B (fair actual, Monte Carlo) | 6 | 4 | **0 [0–1]** | 1 [1–3] | −0.04 |
| C (post-M-02) | **0** | 0 | — | — | — |

**Régimen A.**
- Los 2 que disparan con el fair vivo tienen fair 6.87 y 7.09. Son fairs del modelo retirado; con el modelo actual la réplica los pone en 6.19 y 6.29.
- Los otros 7 tienen EV exacto negativo, entre −0.28% y −2.16%.

**Régimen B.**
- Los 4 OVER tienen, con su fair vivo, EV exacto de −0.06%, −0.89%, −1.10% y −2.33%.
- Gemini reporta −0.28% a −2.38%. Coincide dentro de la incertidumbre del momio contrario.
- La brecha cobertura − implícita va de 0.0 a 1.2 pp. El ruido Monte Carlo retirado tenía una SD de 0.49 pp por evaluación, y producción evalúa cada juego en cada sync (decenas de veces antes del juego). Un EV positivo espurio en alguna de esas evaluaciones es lo esperable: es la maldición del ganador.
- Los 2 UNDER de B tienen EV exacto de +6.85% y +10.43%. Coincide con Gemini.

**Régimen C.**
- 0 señales.
- La pizarra post-M-02 (16 juegos, export 19:03Z): 16 SKIP, con lean de 14 UNDER y 2 OVER.
- La "población limpia post-6-dic" de Gemini es un recálculo, no una población observada.

**Total.** Con el modelo actual, PMF exacto y precio real, dispararían hoy **0 a 1 de los 13 OVER** al hold de 4.5% (0 a 3 entre 3% y 5.2%). Gemini dice 0. Coincide.

### 12.2 Pregunta 2: el 71.4% OVER de mi réplica a precio de cierre

- Los 7 triggers (5 OVER, 2 UNDER) son del régimen actual: Track 3 = fair actual con PMF exacto. **Ninguno** hereda el fair retirado ni ruido Monte Carlo.
- Pero el precio de cierre AN no es un precio al que producción apueste:
  - Los OVER 5.5 de esos juegos cerraron, en promedio, a −116.
  - Se tomaron en vivo a −123.
  - Abrieron a −129.
- El 71.4% muestra **sensibilidad al precio**, no la población que producción apuesta. Mi lectura de §10 ("la causa principal es la medición") queda corregida.

### 12.3 Pregunta 3: ¿precio de entrada o población contaminada?

**Es población contaminada. Lo que aporta cada causa a los 13 OVER observados:**

| Causa | OVER | Cuáles |
|---|---|---|
| Fair del modelo retirado | 2 | régimen A, EV exacto positivo con su fair vivo |
| Ruido Monte Carlo con evaluación repetida | 11 [8–11] | EV exacto ≤ 0 al precio real |
| Precio de entrada | 0 | con PMF exacto, ninguno necesita el precio para explicarse |

**Qué evidencia lo distingue:**
1. **Cronología.** Las 13 señales OVER son anteriores a M-02, 9 de ellas anteriores al fair actual. Hay 0 señales post-M-02 y la pizarra post-M-02 está toda en SKIP.
2. **EV exacto al precio real.** Es ≤ 0 en 11 a 13 de 13 con el modelo actual.
3. **Brecha vivo − réplica.** Es +0.19 en A y −0.04 en B. La brecha de +0.108 que en §10 atribuí a datos vivos (lesiones y porteros congelados) es en realidad el modelo retirado.
4. **Precio vs. lado.** El precio solo cambia el lado de forma contrafactual: al cierre AN, o con hold ≤ 3%.

**Implicación para el gate B2B.**
- El harness histórico (opener AN, PMF exacto, regla 0.525 + EV) **sí mide** lo que producción apuesta después de M-02: casi solo UNDER 6.5.
- Riesgo residual de medición: producción mira el precio de consensus en cada sync, mientras el harness ve un solo precio. Eso puede sub-representar algún OVER cerca de EV 0, pero es de segundo orden (12.1).

### 12.4 Errores en el reporte de Gemini, verificados contra el código y los datos

**1. MATERIAL: el CLV de los triggers B2B no está medido con E-01.**

| Medición (regla 0.35, 2025-27) | B2B | No-B2B |
|---|---|---|
| pp a misma línea (la de Gemini) | −0.66 [−1.09, −0.21]* (n = 181) | +0.47 [−0.06, +0.97] |
| CLV simétrico E-01 (`clv_tracker.py:315`) | **+0.076 [+0.032, +0.124]*** goles (n = 219) | +0.182 [+0.136, +0.226]* |

- Los −0.657 pp contra +0.461 pp de Gemini se reproducen: −0.66 [−1.09, −0.21]* contra +0.47.
- Ese número excluye el 17% de los triggers B2B en que la línea se movió. Esos juegos son los que se llevan el CLV: movimiento medio −0.79, CLV +0.62 goles.
- Con E-01, sobre todos los triggers, el signo cambia: los B2B tienen CLV **positivo** significativo.
- Lo que sí se sostiene: B2B − no-B2B = **−0.106 [−0.169, −0.046]*** goles. Los triggers B2B son peores que los no-B2B, no perdedores.

**2. Regla de trigger.** Sus cifras (453 triggers, 49.0% B2B) usan la regla vieja de 0.35. Producción solo-fair exige 0.525 (`evaluator.py:462-468`); con 0.525 el peso B2B sube a 67.6% (146 de 216 triggers).

**3. "0/450 OVER".** Son 4 de 453 en 2025-27 con la regla 0.35, y 16 de 605 con 2024-25 incluido. Menor.

**4. "Arrastre B2B de −0.156 g".** Es la regulación antes de `NHL_REG_SCALE`: −0.65 × 0.24. En el total final esperado es −0.148 (pen 0.24) y −0.073 (pen 0.12). Menor.

**5. Asimetría Poisson+OT/EN: confirmada** (PMF exacto, λ iguales):

| Fair | Apuesta | P(gana) | Precio de equilibrio |
|---|---|---|---|
| 6.025 | OVER 5.5 | 54.4% | −119 |
| 5.975 | UNDER 6.5 | 60.1% | −150 |

Con el mismo edge de 0.525 goles, el UNDER tiene mucho más margen de probabilidad.

**Divulgación.** Para verificar el punto 1 vi CLV de triggers B2B en temporadas que serán de test. La grilla y la regla de abajo se justifican sin ese dato: la grilla es simétrica y la regla no se ajusta a él.

### 12.5 Gate B2B unificado (pre-registrado; sustituye a §11 y a la propuesta de Gemini)

**Split actual verificado** (`engine/fair_line.py`, `main` = `9e94404`):
- Penalización en `:569-574`: 0.24 sin portero confirmado y 0.12 con portero confirmado (`settings.py:62-63`).
- λ propia `−1.00·pen` y λ rival `+0.35·pen` en `:632-633` / `:642-643`, luego `× NHL_REG_SCALE 0.953` (`:647-648`).
- Efecto en el total final: −0.148 / −0.073. Efecto en el margen: −0.309 / −0.154.

**Candidatos.**
- `b_def` = coeficiente sobre la λ del rival; `b_off = 1.35 − b_def` sobre la λ propia.
- Margen fijo en `1.35·pen`. El efecto en el total es `(2·b_def − 1.35)·pen`.
- **Grilla: `b_def ∈ {0, 0.175, 0.35 (prod), 0.50, 0.675, 0.85, 1.00, 1.175, 1.35}`.**

**Por qué esta grilla.**
- Es la unión de las dos propuestas. 1.15 se cambia por 1.175 para que el paso sea uniforme.
- Es simétrica respecto de 0.675, donde el efecto en el total es nulo. No presupone la dirección; eso importa porque ya vi el CLV B2B (divulgación de 12.4).
- Los extremos son los límites físicos con ambos coeficientes ≥ 0: toda la fatiga en el ataque propio, o toda en la defensa.
- La selección es anidada, un solo candidato por fold, así que el tamaño de la grilla no infla la prueba.

| `b_def` | 0 | 0.175 | 0.35 | 0.50 | 0.675 | 0.85 | 1.00 | 1.175 | 1.35 |
|---|---|---|---|---|---|---|---|---|---|
| Δ total con pen 0.24 | −0.304 | −0.226 | −0.148 | −0.081 | −0.002 | +0.076 | +0.143 | +0.221 | +0.300 |


**Fijo.** Magnitudes 0.24 / 0.12, porteros (NHL-1 cerrado), viaje 0.0, lesiones, umbrales, prior 0.60, σ, `NHL_REG_SCALE` y el guard 1/3.

**Sin datos de porteros.** El harness usa siempre pen 0.24, sin confirmación de portero. Si el gate pasa, el mismo par de coeficientes se aplicaría también en la rama de 0.12; esa rama queda sin validación directa, y se divulga.

**Harness.**
- **Baseline por nombre: `PROD_NHL_B2B_v1`.** Es Track 3 de `scripts/eval_nhl_preseason_prior_oos.py` (situacional + `LIN40_r90`, `_lambdas_and_fair_total` en `:261-287`) con `b_def = 0.35`.
- **Paridad 0.0** contra `calculate_nhl_fair_line` en λ, total y margen, en todos los juegos de test.
- **Invariante:** el margen de cada brazo es igual al del baseline (|Δ| ≤ 1e-9, salvo juegos que tocan el clamp de λ [1.35, 5.20], que se reportan).
- **FAIL** si se revisan 0 filas, si alguna métrica tiene n = 0 o si la paridad es ≠ 0.0.

**Walk-forward anidado, sin filtración.**
- Fold 1: selección en 2024-25 → test 2025-26.
- Fold 2: selección en 2024-26 → test 2026-27.
- Ratings causales con lag = 2 (horizonte sin filtración al opener AN, según NHL-1). Lag = 1 solo como sensibilidad.

**Selección dentro del fold.**
- Mínima Log-Loss de OVER (PMF exacto, línea de cierre AN, todos los juegos de entrenamiento). En empate gana producción.
- Se selecciona contra el resultado, no contra el cierre, para no premiar solo acercarse al cierre.

**Trigger para CLV.**
- La regla de producción post-M-02: edge ≥ 0.525 solo-fair, sin movimiento adverso ≥ 0.5, `compute_total_verdict` con EV > 0.
- Entrada al opener AN, con línea y los dos precios.

**Bootstrap.** Por día de juego, B = 4,000, semilla 7.

**Precondiciones; si fallan, el resultado es INCONCLUSO y no se implementa:**
- ≥ 300 juegos de test con B2B. Conteo previo: 352 + 102 = 454.
- ≥ 30 triggers B2B de test en el baseline.

**Métricas.** Todas sobre todos los juegos de test; los juegos sin B2B tienen delta 0 por construcción.

- **Principales:**
  - (P1) MAE del total contra el total de cierre sin vig.
  - (P2) CLV de totales **E-01** (`line_clv_symmetric`, goles, todos los triggers, incluidos los de línea movida).
- **De resultado, no pueden empeorar:** MAE del total contra el final, y Brier y Log-Loss de OVER a la línea de cierre.
- **Guardas:**
  - MAE contra el margen de cierre (debe ser ≈ 0).
  - Brier y LL de ML y de puck line.
  - CLV de ML y de puck line en pp E-01 (misma línea, `pl_novig_prob_same_line_v1`).
  - CLV E-01 del subconjunto de triggers B2B (no puede empeorar significativamente).
- **Descriptivo, no decide:** CLV en pp a misma línea; % OVER y mezcla de líneas de los triggers; resultados con la regla 0.35.

**Regla de decisión.** Se implementa solo si se cumplen todas:
1. Los dos folds eligen el mismo `b_def`, y es ≠ 0.35.
2. P1 o P2 mejora con un IC 95% que excluye 0. Basta con 95%, porque es un único candidato anidado por fold.
3. MAE vs final, Brier OVER y LL OVER tienen delta puntual ≤ 0 y ninguno es significativamente peor.
4. Ninguna guarda es significativamente peor (IC 95%).
5. La métrica principal que pasó es ≥ 0 (delta favorable) en cada temporada de test por separado.
6. Todo lo anterior se cumple a lag = 2.

**Qué resultado hace que NO se implemente (cualquiera basta):**
- Algún fold elige 0.35, o los folds eligen distinto.
- Ninguna principal con IC favorable que excluya 0.
- Cualquiera de MAE vs final, Brier o LL de OVER peor, aunque sea solo en el punto estimado.
- Alguna guarda significativamente peor, incluido el margen o el CLV B2B.
- Alguna temporada de test en contra en la principal.
- Que solo pase a lag = 1.
- Paridad ≠ 0.0 o 0 filas (FAIL).
- Precondiciones sin cumplir (INCONCLUSO).

**Por qué esta regla y no la de Gemini.**
- Mantiene la exigencia del usuario de no empeorar contra el final ni la calibración, a nivel del punto estimado, no solo del IC.
- Usa el CLV E-01 sobre todos los triggers. El CLV en pp a misma línea invierte el signo (12.4).
- Exige la misma selección en los dos folds, para no implementar un valor que depende del fold.

**Si no pasa:** rechazado y documentado en AGENTS.md con `validation/nhl_b2b_offdef_rebalance_oos_results.json`, sin reintento en la corrida.

**Si pasa:** se cambian solo los coeficientes en `fair_line.py:632-633,642-643` y en las réplicas, con test de regresión. A `main` solo con aprobación y la suite en verde.

**M-01** no se bloquea hasta ver el resultado.

### 12.6 Resultado del gate B2B unificado (2026-12-14, `validation/nhl_b2b_offdef_rebalance_oos_results.json`). Baseline `PROD_NHL_B2B_v1`; n_test = 1,754 (2025-26: 1,267, 2026-27: 487), 454 con B2B; B = 4,000

**Paridad y precondiciones.**
- Paridad **0.0** en λ, total y margen contra `calculate_nhl_fair_line`: 3,057 juegos, tanto a lag 2 como a lag 1.
- Paridad **0.0** contra Track 3 a lag 1 (MAE vs final y Brier ML).
- **Margen sin redondear:** idéntico en los 9 brazos (|Δ| ≤ 1.1e-15).
- **Margen redondeado:** difiere ≤ 0.001, que es el redondeo de cada λ a 3 decimales que hace producción (`fair_line.py:647-648`). Ningún juego toca el clamp de λ.
- **Juegos B2B de test:** 454 ≥ 300.
- **Triggers B2B del baseline:** 152 ≥ 30.

**Detalle de implementación.** El umbral solo-fair de producción es `round(0.35 × 1.5, 2) = 0.52` en punto flotante (`evaluator.py:466`), no 0.525. El harness usa la expresión de producción.

**Selección anidada a lag 2 (mínima LL de OVER en entrenamiento):**

| Fold | Elige |
|---|---|
| 2024-25 → 2025-26 | **0.35 (producción)** |
| 2024-26 → 2026-27 | **0.675** (LL 0.700455 contra 0.700854 de producción) |

**Nested contra baseline, lag 2:**

| Métrica | Δ | IC 95% |
|---|---|---|
| (P1) MAE del total vs cierre sin vig | **−0.0065** | [−0.0095, −0.0040]* |
| (P2) CLV totales E-01 (goles, n = 209) | +0.007 | [−0.013, +0.026] |
| MAE vs final | **+0.0001** (peor en el punto) | [−0.0022, +0.0027] |
| Brier OVER | −0.00014 | [−0.00057, +0.00027] |
| LL OVER | −0.0003 | [−0.0011, +0.0005] |
| MAE vs margen de cierre | 0.0 | [−0.00001, +0.00001] |
| Brier / LL ML | +0.00001 / +0.00002 | n.s. |
| Brier / LL PL | +0.00003 / +0.00006 | límite inferior 0.0, n.s. |
| CLV ML / PL (pp) | −0.04 / +0.03 | n.s. |
| CLV E-01 de triggers B2B | +0.003 | [−0.030, +0.036] |

**Principal por temporada.** 2025-26 = 0 (eligió producción). 2026-27: MAE cierre −0.023*, CLV +0.149 [−0.03, +0.39].

**Triggers.** Baseline 228 (1.3% OVER, 152 B2B) contra candidato 213 (3.8% OVER).

**Lag 1 (sensibilidad):** mismas selecciones y mismo veredicto. MAE cierre −0.0068*, CLV +0.007 n.s., MAE final +0.00014.

**Decisión: RECHAZADO.** Lo decidió la regla programada; fallan tres reglas:
1. Un fold eligió producción.
2. Los folds no coinciden.
3. MAE vs final peor en el punto estimado.

P1 sí mejoró, pero no basta.

**Informativo, no decide** (brazos fijos contra baseline a lag 2; no son la selección pre-registrada):

| `b_def` | MAE vs cierre | CLV E-01 | MAE vs final | LL OVER |
|---|---|---|---|---|
| 0 | +0.045* | −0.052* | +0.0015 | +0.0026* |
| 0.175 | +0.022* | −0.036* | +0.0005 | +0.0011* |
| 0.50 | −0.017* | +0.028 | −0.0002 | −0.0007* |
| 0.675 | −0.034* | +0.124* | +0.0002 | −0.0013 |
| 0.85 | −0.047* | +0.177* | +0.0013 | −0.0015 |
| 1.00 | −0.055* | +0.158* | +0.0023 | −0.0015 |
| 1.175 | −0.060* | +0.148* | +0.0037 | −0.0012 |
| 1.35 | −0.058* | +0.122* | +0.0053 | −0.0007 |

**Lectura.** Reducir menos el total en juegos B2B acerca el fair al cierre y sube el CLV E-01. Ningún brazo mejora el MAE contra el final: todos los de `b_def ≥ 0.675` son peores en el punto. La LL de OVER solo mejora significativamente en 0.50, y por muy poco. Es justo el caso que el gate pide no implementar: acercarse al cierre sin mejorar el resultado final.

**No se reintenta** con otro ajuste en esta corrida. Producción conserva `−1.00·pen` / `+0.35·pen` y `pen = 0.24 / 0.12`. M-01 sigue sin bloquear; con este resultado, cualquier decisión sobre M-01 se toma aparte.
