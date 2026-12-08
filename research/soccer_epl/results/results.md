# Backtest Premier League 2019/20–2024/25 · resultados

Generado por `research/soccer_epl/backtest.py` siguiendo `PREREG.md`. CLV y ROI por apuesta de 1u.

## Por temporada (modelo de goles)

| Temp. | n | ρ | w | RPS 1X2 mezcla / Pinnacle | Brier O/U mezcla / Pinnacle | Brier AH (.5) mezcla / Pinnacle | MAE total mezcla / cierre | Empates pred / obs |
|---|---|---|---|---|---|---|---|---|
| 19/20 | 380 | -0.065 | 0.00 | 0.1991 / 0.1987 | 0.2358 / 0.2358 | 0.2498 / 0.2487 (n=105) | 1.151 / 1.149 | 23.5% / 24.2% |
| 20/21 | 380 | -0.070 | 0.10 | 0.2129 / 0.2138 | 0.2487 / 0.2486 | 0.2497 / 0.2470 (n=89) | 1.375 / 1.365 | 24.4% / 21.8% |
| 21/22 | 380 | -0.060 | 0.15 | 0.1889 / 0.1888 | 0.2442 / 0.2446 | 0.2463 / 0.2484 (n=80) | 1.300 / 1.310 | 23.8% / 23.2% |
| 22/23 | 379 | -0.050 | 0.10 | 0.2010 / 0.1997 | 0.2388 / 0.2386 | 0.2486 / 0.2471 (n=102) | 1.387 / 1.388 | 23.7% / 23.0% |
| 23/24 | 372 | -0.035 | 0.00 | 0.1866 / 0.1865 | 0.2287 / 0.2287 | 0.2481 / 0.2499 (n=84) | 1.331 / 1.327 | 21.8% / 22.0% |
| 24/25 | 377 | -0.035 | 0.00 | 0.1985 / 0.1989 | 0.2439 / 0.2439 | 0.2510 / 0.2525 (n=95) | 1.304 / 1.298 | 22.1% / 24.7% |

Pendiente de calibración del empate (6 temporadas): **0.978** (EE 0.186).

## 1X2

| Temp. | Apuestas | CLV medio | IC 95% | ROI |
|---|---|---|---|---|
| 19/20 | 86 | -0.0240 | [-0.0411, -0.0037] | +0.028 |
| 20/21 | 108 | -0.0186 | [-0.0325, -0.0033] | +0.054 |
| 21/22 | 187 | -0.0258 | [-0.0363, -0.0151] | -0.081 |
| 22/23 | 99 | -0.0308 | [-0.0454, -0.0163] | -0.025 |
| 23/24 | 39 | -0.0212 | [-0.0576, +0.0196] | -0.107 |
| 24/25 | 85 | -0.0340 | [-0.0502, -0.0162] | +0.002 |

- Global: 604 apuestas · CLV -0.0259 [-0.0326, -0.0198] · ROI -0.022 [-0.160, +0.114]
- ❌ 1. RPS mejor que Pinnacle pre-cierre: 2/6 temporadas (≥ 4)
- ✅ 2. MAE total ≤ cierre + 0.02: 6/6 (≥ 4)
- ✅ 3. Pendiente empate 0.978 ∈ [0.9, 1.1]
- ❌ 4. CLV > 0 con IC sin 0 y ≥ 4/6 temporadas positivas con ≥ 100 apuestas: 0/6
- ❌ 5. ROI ≥ 0 (apoyo)
- **Veredicto: RECHAZADO** (sin la condición 5: rechazado)

## Over/Under 2.5

| Temp. | Apuestas | CLV medio | IC 95% | ROI |
|---|---|---|---|---|
| 19/20 | 0 | — | [—, —] | — |
| 20/21 | 5 | +0.0054 | [-0.0635, +0.0576] | +0.818 |
| 21/22 | 8 | -0.0330 | [-0.0812, +0.0296] | +0.193 |
| 22/23 | 1 | +0.0161 | [—, —] | -1.000 |
| 23/24 | 0 | — | [—, —] | — |
| 24/25 | 0 | — | [—, —] | — |

- Global: 14 apuestas · CLV -0.0158 [-0.0581, +0.0279] · ROI +0.331 [-0.294, +0.930]
- ❌ 1. RPS mejor que Pinnacle pre-cierre: 2/6 temporadas (≥ 4)
- ✅ 2. MAE total ≤ cierre + 0.02: 6/6 (≥ 4)
- ✅ 3. Pendiente empate 0.978 ∈ [0.9, 1.1]
- ❌ 4. CLV > 0 con IC sin 0 y ≥ 4/6 temporadas positivas con ≥ 100 apuestas: 0/6
- ✅ 5. ROI ≥ 0 (apoyo)
- **Veredicto: RECHAZADO** (sin la condición 5: rechazado)

## Hándicap asiático

| Temp. | Apuestas | CLV medio | IC 95% | ROI |
|---|---|---|---|---|
| 19/20 | 54 | +0.0048 | [-0.0128, +0.0232] | -0.099 |
| 20/21 | 64 | -0.0175 | [-0.0398, +0.0059] | -0.067 |
| 21/22 | 101 | -0.0092 | [-0.0202, +0.0014] | +0.025 |
| 22/23 | 34 | -0.0161 | [-0.0363, +0.0045] | -0.405 |
| 23/24 | 21 | -0.0315 | [-0.0627, -0.0031] | +0.185 |
| 24/25 | 22 | -0.0076 | [-0.0361, +0.0197] | -0.273 |

- Global: 296 apuestas · CLV -0.0107 [-0.0187, -0.0029] · ROI -0.078 [-0.183, +0.029]
- ❌ 1. RPS mejor que Pinnacle pre-cierre: 3/6 temporadas (≥ 4)
- ✅ 2. MAE total ≤ cierre + 0.02: 6/6 (≥ 4)
- ✅ 3. Pendiente empate 0.978 ∈ [0.9, 1.1]
- ❌ 4. CLV > 0 con IC sin 0 y ≥ 4/6 temporadas positivas con ≥ 100 apuestas: 0/6
- ❌ 5. ROI ≥ 0 (apoyo)
- **Veredicto: RECHAZADO** (sin la condición 5: rechazado)

## Contexto (no cuenta para el gate)

| Mercado | CLV de apostar todos los lados | Solo modelo (w=1): apuestas · CLV · IC 95% · ROI |
|---|---|---|
| 1X2 | -0.0342 (6804 lados) | 1953 · -0.0379 · [-0.0422, -0.0334] · -0.014 |
| OU25 | -0.0299 (4536 lados) | 1523 · -0.0277 · [-0.0305, -0.0249] · -0.054 |
| AH | -0.0209 (2812 lados) | 1816 · -0.0240 · [-0.0271, -0.0209] · -0.023 |

Datos (SHA-256):

- `E0_1415.csv` `76b7858051ff6b17…`
- `E0_1516.csv` `bd3502a18c38a159…`
- `E0_1617.csv` `9625a7652b5f98fb…`
- `E0_1718.csv` `4f3389365ef3f7ac…`
- `E0_1819.csv` `7c096b3c2ecd54c6…`
- `E0_1920.csv` `100037618b94f940…`
- `E0_2021.csv` `5afe63f69401457b…`
- `E0_2122.csv` `335afcbabeb2939f…`
- `E0_2223.csv` `8442792d3b614c94…`
- `E0_2324.csv` `b2e057b0ed959f19…`
- `E0_2425.csv` `d0c8ce4a96d886cf…`
