# Fatiga fina NBA — resultado del gate

Pre-registro: validation/nba_fatigue_fine_gate.md (pre-registered 2026-12-19, one attempt). Baseline: spread `PROD_NBA_SPREAD (B2B 1.5, travel 0.0)`, total `v3_sos_ot48_noshrink_inj040`.

Δ = candidato − producción. MAE: negativo es mejor. CLV E-01: positivo es mejor. `*` = IC95 sin cero (bootstrap por día ET, B = 4,000).

## Spread — veredicto: **REJECTED**

| Fold | n | MAE vs cierre (prod → cand) | Δ MAE vs cierre | Δ MAE vs final | CLV E-01 (prod → cand, apuestas) | Δ CLV E-01 |
|---|---|---|---|---|---|---|
| 2025-26 | 1033 | 2.477 → 2.4856 | +0.009 [-0.011, +0.027] | +0.021 [+0.004, +0.041]* | 0.6514 → 0.6738 (513 → 504) | +0.022 [-0.013, +0.062] |
| 2026-27 | 254 | 2.2646 → 2.2722 | +0.008 [-0.011, +0.026] | -0.005 [-0.024, +0.020] | 0.7427 → 0.756 (120 → 119) | +0.013 [-0.035, +0.061] |
| Agrupado | 1287 | 2.4351 → 2.4434 | +0.008 [-0.007, +0.024] | +0.016 [+0.001, +0.033]* | 0.6687 → 0.6895 (633 → 623) | +0.021 [-0.009, +0.053] |

Coeficientes por fold: 2025-26: {'x_min': -0.2215, 'x_ot': 2.6209, 'x_34': -0.102}; 2026-27: {'x_min': -0.113, 'x_ot': 1.5326, 'x_34': 0.1271}
Solo partidos con B2B, Δ MAE vs cierre agrupado: +0.024 [-0.030, +0.076]
Sensibilidad (no gate), CLV con fatiga a tip − 24 h: +0.002 [-0.019, +0.025]

Notas: MAE vs close: the pooled 95% CI does not sit entirely below zero; 2025-26: mae_vs_final significantly worse

## Totales — veredicto: **REJECTED**

| Fold | n | MAE vs cierre (prod → cand) | Δ MAE vs cierre | Δ MAE vs final | CLV E-01 (prod → cand, apuestas) | Δ CLV E-01 |
|---|---|---|---|---|---|---|
| 2025-26 | 1029 | 3.6212 → 3.6383 | +0.017 [-0.008, +0.042] | -0.003 [-0.028, +0.023] | 1.8264 → 1.8161 (393 → 401) | -0.010 [-0.104, +0.090] |
| 2026-27 | 254 | 3.4217 → 3.463 | +0.041 [+0.002, +0.087]* | -0.021 [-0.059, +0.013] | 1.9746 → 1.961 (112 → 114) | -0.014 [-0.049, +0.000] |
| Agrupado | 1283 | 3.5817 → 3.6036 | +0.022 [+0.000, +0.045]* | -0.006 [-0.028, +0.015] | 1.8593 → 1.8482 (505 → 515) | -0.011 [-0.086, +0.062] |

Coeficientes por fold: 2025-26: {'x_min': 0.2205, 'x_ot': -2.1591, 'x_34': 0.3954}; 2026-27: {'x_min': 0.2477, 'x_ot': -3.0307, 'x_34': -0.0044}
Solo partidos con B2B, Δ MAE vs cierre agrupado: +0.052 [-0.013, +0.116]
Sensibilidad (no gate), CLV con fatiga a tip − 24 h: +0.021 [-0.043, +0.088]

Notas: MAE vs close: the pooled 95% CI does not sit entirely below zero; 2026-27: mae_vs_close significantly worse

## Datos

Fatiga: {"2024-25": {"missing_team_game": 0, "leak_violations": 0, "b2b_home": 194, "b2b_away": 203}, "2025-26": {"missing_team_game": 0, "leak_violations": 0, "b2b_home": 190, "b2b_away": 201}, "2026-27": {"missing_team_game": 0, "leak_violations": 0, "b2b_home": 34, "b2b_away": 40}}
Action Network: {"2024-25": {"spread_close": 1068, "spread_open_close": 1064, "total_close": 1068, "games": 1071}, "2025-26": {"spread_close": 1033, "spread_open_close": 986, "total_close": 1029, "games": 1071}, "2026-27": {"spread_close": 254, "spread_open_close": 250, "total_close": 254, "games": 254}}
Replay: {"2024-25": {"games_replayed": 1071, "ot48_active_share_of_days": 1.0, "n_ot_coverage_season": {"n_finals": 1231, "n_with_n_ot": 1231, "coverage": 1.0, "active": true}}, "2025-26": {"games_replayed": 1071, "ot48_active_share_of_days": 1.0, "n_ot_coverage_season": {"n_finals": 1231, "n_with_n_ot": 1231, "coverage": 1.0, "active": true}}, "2026-27": {"games_replayed": 254, "ot48_active_share_of_days": 1.0, "n_ot_coverage_season": {"n_finals": 411, "n_with_n_ot": 411, "coverage": 1.0, "active": true}}}
Precondiciones fallidas: ninguna
