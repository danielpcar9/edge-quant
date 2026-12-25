# Polymarket US como segundo cierre para el Moneyline NFL: auditoría y diseño

Fecha: 2026-12-25 (datos de producción exportados a las 06:11 UTC). Solo API pública gratuita, sin cuenta. No se tocó ningún peso, umbral ni archivo de producción.

## Conclusión

**No conviene implementarlo ahora.** Los datos existen, son gratis y casan bien, pero el cierre de Polymarket dice prácticamente lo mismo que el nuestro:

- Diferencia media contra el cierre AN sin vig: **+0.05 pp**, IC95 [−0.35, +0.34], desviación 0.82 pp, máximo 1.51 pp (28 partidos).
- El favorito fue el mismo en **28 de 28**.
- En las 10 señales NFL ML ya cerradas, el CLV medio es −1.37 pp contra AN y −1.80 pp contra Polymarket. **Ninguna cambia de signo.**
- No hay prisa: el histórico se puede descargar después del partido, así que esperar casi no pierde datos mientras Polymarket lo conserve. La excepción son los mercados reemplazados (sección 2).

## 1. Qué da la API

Base: `https://gateway.polymarket.us`, sin clave.

| Tema | Resultado comprobado |
|---|---|
| Mercados, temporada 2026 | Ganador, spread (32–41 líneas), total (21–45), totales por equipo, mitades y props |
| Mercados, temporada 2025 | **Solo ganador** en los 24 eventos revisados del 14 dic 2025 al 8 feb 2026 y en 2 anteriores. Spread y total aparecen en los eventos revisados desde el 6 ago 2026 |
| Primer partido | Dolphins–Ravens, 30 oct 2025 (hora del Este). La fecha de la guía es correcta |
| Partidos | **389** ya jugados sin pretemporada (440 mercados de ganador, con 49 de pretemporada y 2 duplicados). La guía dice ~388. No pude leer la guía; comprobé la cifra contra la API |
| Precio antes del kickoff | **Sí**: 440 de 440 mercados pasados tienen precio por minuto hasta el kickoff |
| Límite de consulta | 20 solicitudes/s por IP en historial; ventana máxima de 24 h por consulta; respuestas con hasta 30 s de caché |

**Qué es el precio.** El historial da la mejor oferta de compra y de venta, no operaciones cerradas. Uso el punto medio: `(longPrice + 1 − shortPrice) / 2`. El libro es estrecho en 2026 (mediana 0.25 centavos, máximo 0.5) y ancho en 2025 (mediana 1.6, máximo 12.8).

**Frescura.** Que haya un punto cada minuto no prueba que la cotización sea nueva. En 7 de los 28 partidos comparados, el precio llevaba más de 60 minutos sin cambiar antes del kickoff. Aun así, los 28 quedaron a 1.51 pp o menos de AN.

**Comisiones** = `Θ × contratos × p × (1 − p)`, solo para quien toma la oferta. Costo de 100 contratos a 50 centavos:

| Vía | Θ | Costo |
|---|---|---|
| API | 0.0695, con reembolso del 70% del 21 nov al 31 dic 2026 | $1.74 bruto, ≈ $0.52 neto |
| App, menos de $10 mil en 30 días | 0.11 | $2.75 |
| App, $10 mil a $50 mil | 0.10 | $2.50 |
| App, $50 mil a $250 mil | 0.09 | $2.25 |
| App, $250 mil o más | 0.0695 | $1.74 |

Una cuenta nueva paga 0.0695 los días 1 a 7. Quien pone la oferta no paga; el reembolso para ese lado empieza en $10 M de volumen. La comisión no entra en el precio de referencia, solo importa para apostar.

## 2. Mapeo contra nuestros partidos

Regla: mismos dos equipos por nombre completo, mismo local y **misma hora exacta** de kickoff. Sin coincidencias aproximadas.

| Partidos NFL en producción | n | Casan | Detalle |
|---|---|---|---|
| Ya jugados (20 nov – 25 dic) | 75 | **75** | Un evento y un solo mercado de ganador cada uno |
| Por jugar (semana 16) | 15 | 15 | Un evento, pero **dos mercados** de ganador: el original cerrado y uno nuevo `-v2` abierto |

**Trampa de los `-v2`.** El 23 dic Polymarket reemplazó el mercado de ganador en los 27 partidos por jugar que tenía listados, incluidos esos 15. El viejo sigue devolviendo precio: Packers–Bears quedó congelado en 0.3725 y el historial lo repite cada minuto como si fuera actual. Hay que elegir el mercado abierto por su campo `closed`, nunca por el nombre. Después del partido los dos estarán cerrados, así que lo seguro es **guardar el mercado correcto antes del kickoff**; si no, habría que deducirlo de cuál llevaba días congelado. En enero de 2026 hubo otros 2 partidos con evento duplicado.

La lista de 75 sale de `results.json`, las señales exportadas y las copias de la base que hay en git. La base completa de KV pide una clave que no usé.

## 3. Comparación de cierres

**Muestra: 28 de los 75.** Son los únicos con cierre AN legible sin credenciales: 10 de señales ML exportadas en `clv.json` y 18 de la copia de la base del 2 dic. Los otros 47 tendrían su cierre solo en KV; 20 de ellos tienen en la copia un precio de 22 horas o más antes del partido, y los excluí porque no es un cierre.

Polymarket: último minuto **anterior** al kickoff. AN: consenso sin vig, proporcional. Diferencia = Polymarket − AN en probabilidad del local. IC95 por bootstrap de días de partido, B = 4,000.

| Muestra | n | Media (pp) | IC95 | Desviación | Error absoluto medio | Máximo | Otro favorito |
|---|---|---|---|---|---|---|---|
| **AN, total** | 28 | +0.05 | [−0.35, +0.34] | 0.82 | 0.68 | 1.51 | **0** |
| AN, señales ML | 10 | +0.20 | [−0.19, +0.93] | 0.78 | 0.60 | 1.51 | 0 |
| AN, copia de la base | 18 | −0.03 | [−1.11, +0.22] | 0.86 | 0.73 | 1.29 | 0 |
| *nflverse (no es AN), oct 2025 – dic 2026* | 386 | +0.33 | [+0.20, +0.47] | 1.30 | 1.04 | 5.40 | 4 |

- 9 de 28 difieren más de 1 pp y ninguno más de 2 pp.
- La fila de nflverse es un apoyo para ver una muestra grande, **no sustituye a AN**. Las diferencias mayores son de 2025, con libros de hasta 12.8 centavos.
- En esos 386 partidos Polymarket tampoco predice mejor el ganador: Brier 0.2120 contra 0.2124, diferencia −0.0003 [−0.0016, +0.0010], no significativa.

**El minuto del kickoff no sirve.** Mi primer cálculo incluía ese minuto y Jaguars–Giants salía con −4.48 pp. El precio saltó de 0.7175 a 0.755 justo ahí. Con el minuto anterior la diferencia es −0.73 pp. Con ese minuto incluido, el total daba −0.20 pp de media y 1.27 de desviación. Con el precio de 5 minutos antes da +0.08 y 0.79, así que el resultado es estable.

**CLV de las 10 señales NFL ML, en pp:**

| Señal | vs AN | vs Polymarket |
|---|---|---|
| Cardinals (vs Commanders) | +0.22 | +0.67 |
| Browns (vs Bengals) | −4.58 | −5.72 |
| Jaguars (vs Bears) | −0.82 | −1.02 |
| Cardinals (vs Eagles) | −2.47 | −3.02 |
| Steelers (vs Texans) | +1.44 | +1.48 |
| Buccaneers (vs Ravens) | +0.16 | +0.17 |
| Colts (vs Eagles) | +4.90 | +4.07 |
| Bears (vs Bills) | −8.36 | −9.87 |
| Browns (vs Giants) | +1.52 | +0.58 |
| Texans (vs Eagles) | −5.67 | −5.38 |
| **Media** | **−1.37** | **−1.80** |

Correlación 0.99. Con n = 10, ninguna media permite concluir algo sobre la ventaja de las señales.

**Límites.** n = 28 es chico y cubre cinco semanas. Los 18 cierres de la copia son en su mayoría el valor final que AN publica después del partido, guardado como «kickoff − 3 min»; uno (Cardinals–Chiefs) es de 58 minutos antes. Para las 10 señales, `clv.json` no publica la hora exacta del cierre.

## 4. Diseño del registro forward (sin implementar)

**Dónde guardar.** Tabla nueva, una fila por partido. No columnas en `signals_log`: así el CLV E-01 oficial no se mezcla y dos señales del mismo partido comparten cierre.

```sql
CREATE TABLE polymarket_closes (
  game_id        TEXT PRIMARY KEY REFERENCES games(game_id),
  event_slug     TEXT,
  market_slug    TEXT,     -- el mercado abierto antes del kickoff
  long_is_home   INTEGER,  -- leído de marketSides, nunca supuesto
  bid            REAL,
  ask            REAL,
  home_prob      REAL,     -- punto medio, 0-100; NULL si status no es 'ok'
  quote_ts       TEXT,     -- último minuto < commence_time
  unchanged_min  REAL,     -- minutos sin cambiar de precio
  status         TEXT,     -- pending | ok | unmatched | ambiguous | time_mismatch | wide | error
  captured_at    TEXT
);
```

**Cuándo.** Solo partidos con señal NFL ML.
1. **Al registrar la señal y en cada sync hasta el kickoff:** confirmar el mercado abierto y guardar su `market_slug`. Hace falta por los `-v2`.
2. **Una vez, después del kickoff:** pedir el historial de las 6 h previas y guardar el último minuto anterior al kickoff.

**Reglas.**
- Cero o más de un mercado abierto, u hora distinta: `home_prob` queda NULL con su estado. No se adivina.
- Libro de más de 2 centavos: estado `wide`, fuera del promedio.
- Si Polymarket falla: tiempo límite de 5 s, el sync sigue y se reintenta en el siguiente.

**Costo en el sync.**

| Recurso | Costo |
|---|---|
| Solicitudes | 1 por sync mientras haya señales ML pendientes y 1 por partido al cerrar: unas 54 al día como máximo |
| Escrituras KV | **0 extra**: la base ya se sube en cada sync |
| Dinero | $0 |
| Tamaño | Una fila por partido con señal |

Falta comprobar que los servidores de GitHub Actions puedan llegar a la API; solo lo probé desde este entorno.

**Qué miraríamos.** CLV del mismo lado contra los dos cierres, lado a lado y nunca promediados. E-01 contra AN sigue siendo el oficial y Polymarket no entra a ningún gate, peso ni umbral.

| | n = 30 | n = 60 |
|---|---|---|
| Cobertura | % con estado `ok`; por debajo de 90%, parar | Igual |
| Diferencia entre los dos CLV | Media, desviación e IC95 por día (precisión esperada ±0.24 pp) | ±0.17 pp |
| Cambios de signo | Cuántas señales pasan de positivo a negativo o al revés | Igual |
| Decisión | Desviación ≤ 1 pp y como máximo 1 cambio de signo: **redundante, se cierra** | Si no se cerró: se queda como columna informativa solo si la media difiere de 0 con IC95 |

**Cuánto tardaría.** Van 10 señales ML en 75 partidos (13%). Quedan 47 de temporada regular y 13 de playoffs, unas 8 señales más. A ese ritmo, contando las 10 actuales, n = 30 llegaría cerca de la semana 6 de 2027 y **n = 60 ya en la temporada 2028**. Un segundo cierre tampoco acelera la pregunta de fondo: el CLV por señal tiene una desviación de unos 4 pp, así que con n = 30 su media se conoce a ±1.4 pp con cualquiera de los dos cierres.

## Anexo: los 28 partidos

Probabilidad del local, en %. «Sin cambio» = minutos que el precio de Polymarket llevaba igual. Fechas UTC.

| Fecha | Partido | Fuente AN | AN | Polymarket | Dif. (pp) | Sin cambio (min) |
|---|---|---|---|---|---|---|
| 2026-11-20 | Indianapolis Colts @ Houston Texans | copia de la base | 85.15 | 84.62 | -0.53 | 357 |
| 2026-11-22 | Tennessee Titans @ Dallas Cowboys | copia de la base | 75.95 | 76.38 | +0.43 | 50 |
| 2026-11-22 | Tampa Bay Buccaneers @ Detroit Lions | copia de la base | 65.07 | 65.88 | +0.80 | 127 |
| 2026-11-22 | Arizona Cardinals @ Kansas City Chiefs | copia de la base | 90.22 | 91.38 | +1.15 | 192 |
| 2026-11-22 | Miami Dolphins @ Buffalo Bills | copia de la base | 91.57 | 91.62 | +0.06 | 6 |
| 2026-11-22 | Baltimore Ravens @ Carolina Panthers | copia de la base | 55.60 | 55.38 | -0.23 | 1 |
| 2026-11-22 | New Orleans Saints @ Chicago Bears | copia de la base | 84.54 | 84.62 | +0.08 | 15 |
| 2026-11-22 | Pittsburgh Steelers @ Philadelphia Eagles | copia de la base | 36.27 | 35.38 | -0.90 | 6 |
| 2026-11-22 | New York Jets @ Los Angeles Chargers | copia de la base | 60.92 | 60.62 | -0.30 | 297 |
| 2026-11-22 | Jacksonville Jaguars @ New York Giants | copia de la base | 29.10 | 28.37 | -0.73 | 1 |
| 2026-11-22 | Las Vegas Raiders @ Denver Broncos | copia de la base | 83.94 | 84.38 | +0.44 | 5 |
| 2026-11-23 | Minnesota Vikings @ San Francisco 49ers | copia de la base | 65.07 | 66.12 | +1.05 | 4 |
| 2026-11-24 | Cincinnati Bengals @ Washington Commanders | copia de la base | 28.17 | 26.88 | -1.29 | 149 |
| 2026-11-26 | Green Bay Packers @ Los Angeles Rams | copia de la base | 56.49 | 55.38 | -1.12 | 4 |
| 2026-11-26 | Chicago Bears @ Detroit Lions | copia de la base | 48.17 | 49.38 | +1.21 | 69 |
| 2026-11-26 | Philadelphia Eagles @ Dallas Cowboys | copia de la base | 79.69 | 79.12 | -0.57 | 2 |
| 2026-11-27 | Kansas City Chiefs @ Buffalo Bills | copia de la base | 59.28 | 60.38 | +1.10 | 360 |
| 2026-11-27 | Denver Broncos @ Pittsburgh Steelers | copia de la base | 31.83 | 30.63 | -1.20 | 7 |
| 2026-11-29 | Washington Commanders @ Arizona Cardinals | señal | 27.42 | 27.87 | +0.45 | 1 |
| 2026-12-06 | Cincinnati Bengals @ Cleveland Browns | señal | 26.02 | 24.88 | -1.14 | 13 |
| 2026-12-06 | Jacksonville Jaguars @ Chicago Bears | señal | 60.92 | 61.12 | +0.20 | 2 |
| 2026-12-06 | Philadelphia Eagles @ Arizona Cardinals | señal | 34.93 | 34.38 | -0.55 | 2 |
| 2026-12-07 | Houston Texans @ Pittsburgh Steelers | señal | 45.84 | 45.88 | +0.03 | 7 |
| 2026-12-13 | Tampa Bay Buccaneers @ Baltimore Ravens | señal | 55.14 | 55.12 | -0.02 | 35 |
| 2026-12-13 | Indianapolis Colts @ Philadelphia Eagles | señal | 58.30 | 59.13 | +0.83 | 14 |
| 2026-12-20 | Chicago Bears @ Buffalo Bills | señal | 61.36 | 62.87 | +1.51 | 5 |
| 2026-12-20 | Cleveland Browns @ New York Giants | señal | 55.68 | 56.62 | +0.94 | 1 |
| 2026-12-25 | Houston Texans @ Philadelphia Eagles | señal | 28.17 | 27.87 | -0.30 | 8 |
