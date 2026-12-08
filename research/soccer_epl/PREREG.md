# Pre-registro · Backtest Premier League 2019/20–2024/25

Este documento se commitea **antes** de correr el backtest sobre las temporadas de prueba.
Nada de lo de abajo se ajusta después de ver los resultados. Es investigación: no toca producción
ni los thresholds, guards, priors ni sigma de NFL/NBA/NHL.

## Datos
- football-data.co.uk `mmz4281/{1415..2425}/E0.csv` (Premier League). Se registra el SHA-256 de cada archivo en `results/results.json`.
- Precio de apuesta: Pinnacle **pre-cierre** `PSH/PSD/PSA`, `P>2.5/P<2.5`, `AHh` + `PAHH/PAHA`.
- Referencia de cierre: Pinnacle `PSCH/PSCD/PSCA`, `PC>2.5/PC<2.5`, `AHCh` + `PCAHH/PCAHA`.
- **Nunca** `Max*` ni `Avg*` como precio. Única excepción, solo para calibrar el peso de mezcla en temporadas
  de entrenamiento 2016/17–2018/19 (no tienen Pinnacle O/U): proxy de mercado O/U `BbAv>2.5/BbAv<2.5`.
- xG (Understat) y Elo (ClubElo API) **no disponibles** desde este entorno (Understat responde página de
  mantenimiento; `api.clubelo.com` solo HTTP). Descanso: no medible sin calendario completo (copas/Europa).
  Por eso el modelo usa solo goles. Queda registrado como limitación, no se sustituye con proxies.

## Modelo (fijo)
- Dixon-Coles: `log λ_home = μ + home + att_h − def_a`, `log λ_away = μ + att_a − def_h`, ajuste de
  baja puntuación con `ρ`.
- Ataque/defensa/local: Poisson ponderado (IRLS) con decaimiento temporal `ξ = 0.0019/día`
  (valor de Dixon & Coles 1997, no se tunea), ventana de 3 años, penalización ridge `κ = 2.0` hacia el prior.
- Prior de equipos ascendidos: promedio de ataque/defensa de los 3 equipos descendidos la temporada anterior.
- Re-ajuste antes de cada fecha de partidos, usando **solo partidos anteriores a esa fecha**.
- `ρ`: un valor por temporada de prueba S, estimado por máxima verosimilitud (grid −0.20…0.05, paso 0.005)
  con partidos de temporadas **< S** únicamente.

## Mezcla modelo–mercado (peso fijo por temporada, calibrado en entrenamiento)
- Lambdas implícitas del mercado pre-cierre: se resuelven `(λh, λa)` Poisson que reproducen P(local)
  sin margen (Shin) y P(over 2.5) sin margen (proporcional).
- Mezcla geométrica: `λ_blend = λ_model^w · λ_mkt^(1−w)`; todos los mercados se valúan con la matriz DC de `λ_blend` y `ρ`.
- `w` ∈ {0, 0.05, …, 1}: minimiza RPS 1X2 medio en temporadas 2016/17…S−1 (walk-forward). Se fija para toda la temporada S.

## Quitar margen
- 1X2: método de Shin. Dos lados (O/U 2.5, hándicap asiático): proporcional.

## Regla de apuesta
- Por mercado y partido, el lado de mayor valor esperado con `p_blend` y precio Pinnacle pre-cierre;
  se apuesta si `EV ≥ +2%`. Stake plano 1u. Hándicap asiático con cuartos se liquida mitad/mitad.

## CLV
- `CLV = cuota_tomada / cuota_justa_cierre − 1`, cuota justa = sin margen del cierre Pinnacle (Shin en 1X2, proporcional en dos lados).
- Hándicap asiático: si `AHh == AHCh`, directo. Si la línea se movió, el lado se valúa con las lambdas Poisson
  implícitas del cierre (1X2 Shin + O/U 2.5 proporcional) y `CLV = EV` de la apuesta a ese precio justo.
- IC 95%: bootstrap por conglomerados (semana ISO de partido), 2,000 réplicas, semilla 20261208.

## Gate (por mercado: 1X2, O/U 2.5, hándicap asiático)
Un mercado se **aprueba solo si pasa las 5** condiciones:
1. **RPS** del mercado (1X2: RPS de 3 resultados; O/U: RPS binario = Brier; AH: Brier en líneas .5 pre-cierre)
   de la mezcla **menor** que el de Pinnacle pre-cierre sin margen, en ≥ 4 de 6 temporadas.
2. **MAE de goles totales**: `MAE(total esperado de la mezcla) ≤ MAE(total implícito de cierre) + 0.02`, en ≥ 4 de 6.
3. **Calibración del empate**: pendiente OLS (resultado empate ~ P(empate) de la mezcla), las 6 temporadas
   agrupadas, dentro de [0.9, 1.1].
4. **CLV**: media global > 0 con IC 95% que no incluye 0, **y** CLV medio > 0 en ≥ 4 de 6 temporadas
   contando solo temporadas con ≥ 100 apuestas (una temporada con < 100 cuenta como no positiva).
5. **ROI** global ≥ 0 (apoyo; también se informa el veredicto sin esta condición).

Condiciones 2 y 3 son del modelo de goles y aplican igual a los tres mercados.
