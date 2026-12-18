# Decisión de Producto — Coherencia axiomática de `ht_ft` (2026-12-18)

## Estado del Gate Pre-Registrado

- **Gate 1 (`ht_ft` — edge OOS):** **`REJECTED`** (NO pasó el gate pre-registrado; NO se relaja la regla ni se reclama edge estadístico).
- Regla pre-registrada (`validation/quiniela_gates_oos_results.json`, `n = 1,633`, NFL 2021–2026, 6 folds, bootstrap por semana-temporada `B = 4,000`):
  - `Δ LL <= 0.0` AND `IC95 sup <= +0.001` AND `0` violaciones axiomáticas OOS AND `max_fold_delta <= +0.005`.
- Resultados exactos (2021–2026, `n = 1,633`):
  - `prod_htft_unconstrained` (baseline): `LL = 1.332126`, `693/1,633` violaciones OOS (`123` `AH+HH > p_home`, `570` `AH+HH+OT < p_home`, máx `8.82 pp`; `50/209` en 2026; `5/15` en vivo Semana 15).
  - `simple_proportional`: `LL = 1.330831`, `Δ = −0.001295`, `IC95 = [−0.004250, +0.001605]`, `max_fold = +0.003886` (2021), `0/1,633` violaciones OOS, `0/15` en vivo. **Falla solo `IC95 sup <= +0.001`** (`+0.001605 > +0.001`).
  - `total_prob_coherent`: `LL = 1.330895`, `Δ = −0.001231`, `IC95 = [−0.004866, +0.002399]`, `max_fold = +0.006183` (2021), `0/1,633` violaciones OOS, `0/15` en vivo. **Falla `IC95 sup` y `max_fold`**.

## Decisión de Daniel (Honestidad / Coherencia de Producto)

Daniel aprueba explícitamente adoptar **`simple_proportional` + retiro del ajuste no validado `dev_1h`** como cambio de **honestidad y coherencia axiomática**, **sin** cambiar el veredicto `REJECTED` de Gate 1 y **sin** reclamar ventaja estadística frente al mercado:

- **0 parámetros adicionales:** los pesos `W`, `b`, `mean`, `std` y `l2` de `models["ht_ft"]` permanecen idénticos bit a bit a `5fa1dc1`.
- **Invariante garantizado:** `P(AH) + P(HH) <= P(local gana FT) <= P(AH) + P(HH) + P(OTROS)` (y `P(OT)` preservada) en el 100% de los partidos.
- **Retiro de `dev_1h`:** elimina el desplazamiento heurístico no validado (±4 pp según diferencia entre spread 1H y `0.53 * spread_full`) que rompía la consistencia con `moneyline` y `winning_margin`.
- **Reducción de violaciones:** `5/15 → 0/15` en vivo Semana 15 y `693/1,633 → 0/1,633` en OOS 2021–2026.
- **Impacto puntual 2021–2025 (`validation/quiniela_walkforward_eval.json`, `n = 1,424`):** `logloss_production = 1.33737` vs `1.33917` baseline (`Δ = −0.00180`, `IC95 = [−0.00565, +0.00194]`, n.s., `brier = 0.6708`, `hit_rate = 48.9%`).
- **Paridad:** `parity.engine_live.max_abs_diff_htft_pct = 0.0`, `parity.wf_2021_2025_baseline.pass = True` (`ht_ft` `0.0`, `total_tds` `3e-6`, `total_fgs` `0.0`), `parity.stats_nfl_shrinkage.pass = True` (`0.0`).

## Impacto Real en Semana 15 (Antes → Después)

| Partido | `P(local)` | Antes `[AH+HH, +OT]` | Después `[AH+HH, +OT]` |
| :--- | :---: | :---: | :---: |
| Seattle Seahawks @ Philadelphia Eagles | `14.9%` | `[18.9%, 25.6%]` (**VIOL**) | `[13.9%, 20.6%]` (OK) |
| Chicago Bears @ Buffalo Bills | `59.9%` | `[51.4%, 58.8%]` (**VIOL**) | `[55.4%, 62.8%]` (OK) |
| Cincinnati Bengals @ Carolina Panthers | `37.0%` | `[29.0%, 35.8%]` (**VIOL**) | `[34.5%, 41.3%]` (OK) |
| Indianapolis Colts @ Tennessee Titans | `47.9%` | `[39.2%, 46.5%]` (**VIOL**) | `[44.4%, 51.7%]` (OK) |
| Dallas Cowboys @ Los Angeles Rams | `65.3%` | `[56.3%, 63.8%]` (**VIOL**) | `[60.4%, 67.9%]` (OK) |

## Modelos No Tocados

`winning_margin`, `total_tds`, `total_points`, `total_points_1h`, `first_score`, `highest_quarter`, `total_fgs` y `first_to_score` permanecen idénticos bit a bit a `main` (`46e307f`).
