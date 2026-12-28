# Piloto de props NBA: precios y líneas fuera del consenso (pre-registro)

Registrado el 2026-12-24 a las 03:30Z. **Cerrado:** la regla no se cambia después de ver datos del piloto.

**Enmienda 1, 2026-12-28 a las 01:34Z, antes del primer dato (§11):** la fuente pasa a ser PropLine en su plan gratuito, con 9 casas y su propia hora de inicio. Donde §11 y el resto difieran, manda §11. Hipótesis, umbrales, métricas, revisiones y regla de decisión no cambian.

**Registro de contexto, 2026-12-28 a las 03:49Z, antes del primer dato (§12):** cada entrada guarda además datos del jugador y del partido, solo como descripción. No cambia ninguna regla.

- Módulo aparte y solo de registro. No toca producción, el modelo de equipos, `signals_log`, la app ni sus datos.
- No usa proyecciones propias ni aciertos de los últimos 10 partidos.
- **No hay plan de pago.** El inicio depende del ensayo con la fuente real (§11.7).

## 1. Hipótesis

Una casa que se separa del consenso en puntos, rebotes o asistencias ofrece un precio que sigue teniendo valor contra el cierre de las demás casas.

- **H1:** el EV medio contra el cierre sin vig de las demás casas es mayor que 0.
- **H0:** es 0 o menor. El desacuerdo es ruido, sesgo del método de no-vig o una casa que se movió antes que el resto.

Se prueba por separado en PTS, REB y AST. Las tres no se juntan nunca para decidir.

## 2. Datos ya vistos (declaración)

El paso 0 midió 10 partidos del 22 y 23 de diciembre de 2026 con el plan gratuito. **Ninguno de sus datos cuenta para el piloto.**

- Cobertura en la última captura (407 pares jugador-estadística): 93.9% con 5 o más casas a dos lados; 91.2% con 5 o más en la misma línea.
- Con las reglas del paso 0 salieron 104 entradas. Con las reglas finales de este documento salen 94: 15 PTS, 40 REB y 39 AST, todas por precio y ninguna por línea.

Resultado de esas 94 entradas con las reglas finales, 90 con cierre válido:

| | Entradas | Con cierre | EV al cierre, multiplicativo | EV al cierre, potencia | SD del EV |
|---|---|---|---|---|---|
| PTS | 15 | 13 | −1.3% | −1.3% | 8.7 pp |
| REB | 40 | 39 | +2.2% | +1.8% | 5.5 pp |
| AST | 39 | 38 | +2.3% | +1.5% | 7.5 pp |
| Solo BetRivers | 30 | 28 | +1.7% | +0.9% | 7.9 pp |
| Sin BetRivers | 64 | 62 | +1.7% | +1.4% | 6.5 pp |

Son dos días y no prueban nada. Sirvieron para fijar estas decisiones, tomadas **después** de ver los datos del paso 0 y **antes** de cualquier dato del piloto:

1. betPARX es una copia de BetRivers y queda fuera. Bally Bet solo publica el over y queda fuera.
2. El consenso del paso 0 no llevaba a Pinnacle. **Corregido por la enmienda 1:** este punto decía «No hay props de Pinnacle», y era falso como regla general. Pinnacle sí publica props de NBA y entra en el panel (§11.2).
3. La captura de cierre no genera entradas, porque su EV al cierre sería el de la entrada.
4. Las líneas que se mueven se valoran con una conversión fija (§6) en vez de excluirse.
5. El intervalo es t por día y no bootstrap por día, que era la propuesta de la auditoría (§8).
6. Cada revisión exige también un mínimo de días.

## 3. Fuente y casas

*Fuente, lista y formato de cuotas: sustituidos por §11.1 y §11.2. La definición de cotización válida sigue igual.*

The Odds API v4, `basketball_nba`, mercados `player_points`, `player_rebounds` y `player_assists`, cuotas decimales.

**Lista fija de 10 casas**, la misma que midió el paso 0: `draftkings`, `fanduel`, `betmgm`, `betrivers`, `espnbet`, `hardrockbet`, `fliff`, `williamhill`, `sport888`, `bovada`.

- `betparx` = `betrivers`: no se pide, no se evalúa y no cuenta en el consenso.
- `ballybet` queda fuera. Bolsas y DFS (`novig`, `prophetx`, `polymarket` y similares) no cuentan como casas.
- `williamhill` es la casa del Reino Unido; Caesars es otra clave y no está en la lista. `sport888` tampoco es de EE. UU., y `fliff` es una casa social.
- La lista no cambia durante el piloto, aunque el plan de pago permita más casas. Si una casa deja de publicar, no se reemplaza.

**Cotización válida:** over y under de la misma casa, a la misma línea terminada en .5, con `last_update` de menos de 10 minutos al capturar. Si una casa publica varias líneas, cuenta la que tiene probabilidad multiplicativa más cercana a 50%; en empate, la menor. `last_update` es la hora de consulta a la casa, no la del cambio de precio.

## 4. Consenso sin vig

Para cada casa evaluada, el consenso a una línea es la **mediana de P(over) sin vig de las demás casas** en esa línea. La casa evaluada nunca entra. Hacen falta al menos 4 casas en la línea; si no, no hay consenso ahí.

Con cuotas decimales `o` (over) y `u` (under):

- **Principal, multiplicativo:** `P(over) = (1/o) / (1/o + 1/u)`.
- **Segundo método, potencia:** `P(over) = (1/o)^k`, con `k` tal que `(1/o)^k + (1/u)^k = 1`.

`P(under) = 1 − P(over)`. El multiplicativo decide las entradas. El de potencia las verifica (§7).

## 5. Disparadores y capturas

*La «hora de inicio» se define en §11.3.*

**Precio:** a la misma línea que el consenso, `EV = P(lado) × cuota − 1 ≥ +2%`.

**Línea:** la casa evaluada ofrece una línea mejor que la del consenso y el precio ya vale con la probabilidad de la línea peor. No usa modelo.
- Over a `L`, consenso en `L' > L`: `P_consenso(over L') × cuota − 1 ≥ +2%`.
- Under a `L`, consenso en `L' < L`: `P_consenso(under L') × cuota − 1 ≥ +2%`.

**Una entrada por partido, jugador y estadística:** la primera captura que dispara. Si coinciden varias casas, lados o disparadores, se toma el EV más alto; en empate, la casa en orden alfabético.

**Capturas por partido** (hora de inicio vigente al capturar), en todos los partidos NBA de la ventana, sin elegir:
- **10 de entrada:** de T−10 h a T−1 h, una por hora, con tolerancia de ±5 minutos.
- **1 de cierre:** a T−15 min, válida entre T−20 y T−5. No genera entradas. Si el inicio se retrasa, se repite a la nueva T−15 y vale la última.

Un partido aplazado sale completo. Cada captura guarda la respuesta íntegra con su hora. En cada entrada se anota si la misma casa seguía con esa línea y un precio igual o mejor en la captura siguiente; en el paso 0 pasó en 40 de 94.

## 6. Cierre y métricas

**Cierre de una entrada:** consenso de las demás casas en la captura de cierre, con las reglas de §3 y §4 y sin la casa donde se tomó.

- Con 4 o más de las demás casas en la línea tomada `L`, se usa esa probabilidad.
- Si no, se usa la línea con más casas (mínimo 4; en empate, la más cercana a `L` y luego la menor) y se convierte a `L`: distribución de conteo con varianza `φ × media` (Poisson si φ = 1, binomial negativa si φ > 1), con la media que reproduce la probabilidad del cierre en su línea.
- **φ fijos: PTS 3.3, REB 1.5, AST 1.35.** Salen de las líneas alternativas de una misma casa en el paso 0, casi todas de Bovada (145, 138 y 108 pares). El error absoluto medio por salto entre líneas fue de unos 0.7 pp en PTS, 1.5 en REB y 1.9 en AST. Es una conversión de precios, no una proyección, y no se reajusta.
- Sin ninguna línea con 4 casas, la entrada queda sin cierre: se excluye y se cuenta.
- Jugador con 0 minutos en el box score de ESPN: apuesta anulada. Se excluye de todo y se cuenta aparte.

**Métrica principal, la única que decide:** `EV_cierre = P_cierre(lado, L) × cuota tomada − 1`.

**Secundaria:** `CLV (pp) = 100 × [P_cierre(lado, L) − P sin vig de la casa tomada al entrar]`, con el mismo método en ambos lados.

**El CLV no decide porque sale positivo casi por construcción.** La entrada exige que la casa esté lejos del consenso; si nadie se mueve, el CLV ya es positivo. En el paso 0 fue +4.1 pp aun con un EV de +1.7%. Por eso se reporta también la **deriva del consenso**: `P_cierre − P_consenso al entrar`, a la línea `L`. Una deriva negativa indica que la casa disidente se movió antes que las demás.

**Solo informativos:** ROI y aciertos reales contra `P_cierre`, EV de las entradas que seguían ahí una captura después, desglose por casa, disparador, lado y horas al inicio, resultado solo sobre líneas sin mover, y población alternativa con entradas elegidas por potencia.

## 7. Verificación del sesgo de BetRivers y del método

En el paso 0, 30 de las 94 entradas fueron de BetRivers, 20 de ellas a cuota 2.10 o más. Al pasar a potencia, solo 20 de 30 conservaban un EV de entrada de +2%, contra 53 de 64 en las demás casas. Parte de esos desacuerdos puede ser el método y no el precio.

En cada revisión y por estadística, sobre las mismas entradas:

1. **Segundo método:** se recalcula `EV_cierre` con potencia. Para pasar, su cota inferior también debe ser mayor que 0.
2. **Sin BetRivers:** se quitan las entradas tomadas en BetRivers, que sigue en el consenso de las demás. Para pasar, el EV medio debe ser mayor que 0 con los dos métodos.
3. **BetRivers sola**, con 10 entradas o más: queda marcada `BETRIVERS_BIASED` si su EV medio al cierre con potencia es 0 o menor, o si menos de la mitad de sus entradas conserva +2% al entrar con potencia. Marcada, no puede entrar en una fase 2 para esa estadística aunque la estadística pase. Con menos de 10 entradas tampoco entra.

## 8. Revisiones e inferencia

**Revisiones por estadística: 30, 60 y 120 entradas con cierre válido**, y además **10, 15 y 20 días de juego (ET)**. Cada una usa el tramo más corto de días completos, desde el inicio, que cumple las dos condiciones. No hay miradas intermedias.

**Los días mandan, no el n.** Con unos 7.7 partidos por día, al décimo día habría cerca de 300 entradas en REB y en AST y 115 en PTS. Diez días son solo diez bloques independientes, aunque haya cientos de entradas.

**Intervalo:** media de las entradas con error estándar agrupado por día e intervalo t con `G − 1` grados de libertad (`G` = días con entradas):

`EE = sqrt( G/(G−1) × Σ_día [ Σ_entradas del día (x − media) ]² ) / n`

**Confianza de 99.44%** en cada revisión: Bonferroni, 0.05 / (3 estadísticas × 3 revisiones).

**Por qué no bootstrap por día.** En simulación (3,000 repeticiones por caso, H0 cierta), el bootstrap percentil daba entre 1.8% y 3.4% de falsos positivos por revisión, contra 0.56% nominal. El t por día dio entre 0.5% y 0.8%.

**Potencia, sin adornos.** Efecto mínimo detectable al 80%, con la SD del paso 0 y sin correlación dentro del día. Con correlación es peor:

| | Primera revisión (10 días) | Última (20 días) |
|---|---|---|
| REB | 1.4 pp de EV | 0.9 pp |
| AST | 1.9 pp | 1.2 pp |
| PTS | 3.6 pp | 2.3 pp |

## 9. Regla de decisión, por estadística

| Resultado en una revisión | Estado | Acción |
|---|---|---|
| Faltan entradas o días | `insufficient_sample` | Nada |
| Cota inferior > 0 con multiplicativo **y** con potencia, **y** EV medio sin BetRivers > 0 con ambos | `PASS` | Se puede proponer a Daniel una fase 2 para esa estadística |
| Cota superior < 0 con multiplicativo | `DISCARD` | Se cierra la estadística |
| Cota inferior > 0 con multiplicativo, pero falla potencia o "sin BetRivers" | `METHOD_OR_BOOK_ARTIFACT` | No pasa. Sigue si quedan revisiones; en la tercera se cierra |
| Otro caso, en la primera o segunda | `CONTINUE` | Se sigue juntando muestra |
| Otro caso, en la tercera | `CLOSED_NO_EVIDENCE` | Se cierra |

- `PASS`, `DISCARD` y los cierres son definitivos. Los datos posteriores se reportan y no los reabren.
- No deciden el ROI, los aciertos, el CLV, una casa suelta ni el total de las tres estadísticas.
- **`FAIL_PRECONDITIONS`**, sin decisión en esa revisión, si en su tramo: más del 10% de las entradas no anuladas quedó sin cierre; faltó más del 10% de las capturas programadas; o menos del 80% de los pares tuvo 5 o más casas a dos lados en el cierre. La estadística espera a la revisión siguiente; si falla en la tercera, se cierra sin evidencia.
- **Duración máxima: 30 días naturales** desde la primera captura, sin prórroga. La estadística que no llegue a su tercera revisión y no tenga decisión se cierra como `CLOSED_NO_EVIDENCE`.

**Qué no demuestra un `PASS`.** Que el consenso de cierre sea correcto (Pinnacle es una casa más entre nueve y no tiene todos los pares), que el precio se pudiera tomar a tiempo o que la casa esté disponible para los usuarios. Si las casas disidentes nunca se corrigen, el EV sale positivo aunque la razón la tengan ellas. Por eso `PASS` solo permite proponer una fase 2, con su propio registro, que pruebe ejecución y resultados reales. No publica picks ni cambia producción.

## 10. Antes de empezar

*Los puntos 1 y 3 quedan sustituidos por §11.6; se añade el ensayo de §11.7.*

El piloto arranca con la primera captura posterior a cumplir **todo** esto. Nada de esta lista cambia las reglas anteriores:

1. **Aprobación expresa de Daniel** del plan de $30 al mes (20,000 créditos), que rompe la regla de $0. Un solo mes, sin renovación automática. Consumo previsto: 11 capturas × 3 créditos × unos 222 partidos en 30 días ≈ 7,300 créditos.
2. **Un lugar privado y persistente** para capturar cada hora y guardar las respuestas. No valen este repo público, los artefactos de sus GitHub Actions, el KV ni la base de producción. Las cuotas crudas no se publican; aquí solo entran agregados.
3. **Clave `PROPS_ODDS_API_KEY`**, nunca `ODDS_API_KEY` (cambiaría la fuente del modelo de equipos) y nunca en el repo.
4. **Script de evaluación con pruebas en `main` antes de la primera captura**, fiel a este documento. Si script y documento difieren, manda el documento.
5. **Lista de casas donde los usuarios pueden apostar**, dada por Daniel y anotada antes de la primera captura. Solo se usa para un desglose informativo y para limitar una fase 2.

Un error de código se corrige con una nota fechada al final, sin tocar hipótesis, umbrales, casas, métricas ni revisiones. Cualquier otro cambio exige un registro nuevo y datos nuevos.

## 11. Enmienda 1: fuente PropLine

Cerrada el 2026-12-28 a las 01:34Z por decisión de Daniel, **antes de la primera captura del piloto**. Ninguna captura anterior a esa hora cuenta; el script las rechaza.

### 11.1 Fuente

PropLine v1, `basketball_nba`, mercados `player_points`, `player_rebounds` y `player_assists`, plan gratuito (1,000 consultas al día). Sustituye a The Odds API.

- Las cuotas llegan en formato americano y se pasan a decimal sin redondear.
- Las casas se unen por el identificador de jugador de PropLine, no por el nombre: cada una lo escribe distinto.
- Un mercado suspendido, de un periodo o de tipo «X o más» no es una cotización ni cuenta como par publicado.
- Si PropLine fusiona dos registros del mismo partido, vale el que queda y conserva las capturas del otro.

### 11.2 Casas

**Lista fija de 9 casas**, con las claves de PropLine: `draftkings`, `fanduel`, `betmgm`, `betrivers`, `thescorebet`, `hardrock`, `fliff`, `bovada`, `pinnacle`.

- Son las 8 del panel anterior que PropLine publica, más Pinnacle. `thescorebet` y `hardrock` son las antiguas `espnbet` y `hardrockbet`.
- Salen `williamhill` y `sport888`, porque PropLine no trae sus props de NBA.
- Pinnacle se trata como cualquier otra: se evalúa, puede dar entradas y pesa igual en la mediana.
- Las demás casas de PropLine no se piden. Siguen fuera `betparx`, `ballybet`, las bolsas y los DFS.
- Siguen iguales el mínimo de 4 casas para el consenso y el de 5 con ambos lados para la cobertura.

### 11.3 Hora de inicio

PropLine publica la hora nominal del partido. The Odds API publicaba 10 minutos más, y sobre esa hora se fijaron las ventanas de §5.

- **Inicio del piloto = `commence_time` + 10 minutos.** De ahí salen todas las ventanas: el cierre se toma a la hora nominal − 5, válido entre la nominal − 10 y la nominal + 5.
- **Por qué 10.** En 269 partidos de esta temporada (16 de noviembre a 26 de diciembre), el salto real según ESPN llegó una mediana de 10.9 minutos después de la hora nominal; el 98% cayó entre 9.8 y 17.5, y el máximo fue 19.3.
- En los 68 partidos que PropLine tenía publicados el 28 de diciembre, su hora era la misma que la de ESPN.
- PropLine marca el partido como en vivo un minuto antes de la hora nominal, pero las casas siguen con la línea previa hasta el salto. En el partido observado, a la nominal + 4 minutos, 33 de 34 pares tenían 5 o más casas a dos lados. Solo faltaba theScore, que desapareció al llegar la hora nominal.

**Comprobación de retrasos, en dos pasos:**
1. **Durante la captura.** Se vuelve a leer la hora de PropLine justo antes de cada inicio. Si cambió, el cierre se repite a la nueva T−15.
2. **Después, con el salto real.** Un cierre solo vale si se tomó en los 30 minutos anteriores al salto real, que es la hora de la primera jugada en ESPN. Entre varios, vale el último que lo cumple. Si ninguno lo cumple o ESPN no da la hora, el partido queda sin cierre y cuenta como captura perdida.

El segundo paso cubre un retraso que PropLine no publique e impide usar como cierre un precio con el partido en juego.

### 11.4 Datos ya vistos antes de esta enmienda

La auditoría de PropLine usó 4 partidos de la noche del 27 de diciembre de 2026 (ET). **Ninguno cuenta para el piloto.**

- Cobertura: 94.2% de 138 pares con 5 o más casas a dos lados.
- Comparación con The Odds API en 4 partidos: 893 de 956 precios iguales y 0.07 puntos de probabilidad de diferencia media.
- Para ver si la fuente cambiaba las entradas se contaron los lados con +2% de EV: 10 con PropLine y 8 con The Odds API. **No se calculó ningún EV al cierre ni ningún resultado.**

### 11.5 Lo que esta fuente no garantiza

- PropLine lanzó en abril de 2026 y solo se ha medido una noche. Si falla, actúan las condiciones de §9; no se cambia de fuente a mitad del piloto.
- Los 10 minutos son un valor típico. Si un partido salta antes de lo habitual, el cierre queda más pegado al inicio, pero nunca después (paso 2).

### 11.6 Requisitos que cambian

- **Coste $0.** No se contrata el plan de $30. Consumo previsto: unas 115 consultas al día de media y unas 210 en un día de 15 partidos.
- **La clave gratuita de PropLine es de Daniel** y va en el secreto `PROPS_ODDS_API_KEY` del repo privado. La clave pública de demostración no se usa en el piloto.

### 11.7 Ensayo con la fuente real

Un día completo (ET) con la fuente, los horarios y el código del piloto. Sus datos se guardan aparte y **no cuentan nunca**. Solo se mira la operación: no se calculan entradas, valor ni resultados.

El piloto empieza solo si se cumple todo, según `scripts/eval_nba_props_pilot.py --rehearsal`:

1. El día tuvo 3 partidos o más.
2. Se hizo al menos el 90% de las capturas previstas.
3. Al menos el 90% de los partidos tiene un cierre válido según el salto real.
4. En PTS, REB y AST, cada una por separado, al menos el 80% de los pares del cierre tiene 5 o más casas a dos lados.
5. Las 9 casas aparecen con ambos lados en algún cierre.

Si falla, se corrige la causa técnica y se repite otro día completo. Las reglas y estos límites no se cambian por el resultado del ensayo. Los 30 días empiezan un día completo después de aprobarlo.

## 12. Registro de contexto (solo metadatos)

Anotado el 2026-12-28 a las 03:49Z por decisión de Daniel, **antes de la primera captura del piloto**. Es un registro de contexto, no un cambio de reglas: no cambia disparadores, umbrales, revisiones ni la regla de decisión. La captura tampoco cambia. Si falta un dato o el archivo entero, la evaluación da la misma decisión.

### 12.1 Qué se guarda en cada entrada

Lo calcula `scripts/build_nba_props_context.py` y va a `context.json`, en la carpeta privada, sin precios ni valor.

| Dato | Definición | Fuente |
|---|---|---|
| Descanso | Días (ET) desde el partido anterior del equipo. Back-to-back = 1 día | Box scores de ESPN |
| Defensa rival | Puesto del rival en puntos, rebotes o asistencias permitidos por partido en la temporada, contra todo el equipo y **no por posición**. Puesto 1 = el que más permite | Box scores de ESPN, suma de los jugadores rivales |
| Compañero clave fuera | Titulares habituales de su equipo que están `Out` para ese partido, y cuántos partidos del equipo llevan sin jugar. No cuenta el propio jugador | Reporte oficial de lesiones de la NBA |
| Minutos | Los de los últimos 5 partidos que jugó, del más reciente al más antiguo | Box scores de ESPN |

- **Titular habitual:** esta temporada fue titular con ese equipo en al menos 5 partidos y en la mitad o más de los que jugó. Quien no ha jugado en la temporada no cuenta.
- Si el equipo aún no había entregado su reporte, el dato queda como desconocido, no como «nadie fuera».

### 12.2 Solo información anterior a la entrada

La referencia es la hora de la captura que dio la entrada, que siempre es anterior al partido.

- Un partido cuenta solo si ya había terminado a esa hora.
- Del reporte de lesiones vale la última versión publicada hasta entonces. La NBA publica una cada 15 minutos y conserva las anteriores con su hora, así que se puede reconstruir después sin mirar el futuro.
- Única excepción, sin efecto en los datos: si el jugador no tiene ningún partido previo con ninguno de los dos equipos, su equipo se toma del propio partido.

### 12.3 Cómo se reporta

En las revisiones de 30, 60 y 120 se añade, sobre las mismas entradas, el número y el EV medio al cierre por grupo. Los grupos quedan fijados aquí:

- **Descanso:** back-to-back, 2 días, 3 o más.
- **Defensa rival:** puestos 1–10, 11–20 y 21–30.
- **Compañero clave fuera:** sí o no.
- **Media de minutos de los últimos 5:** menos de 25, de 25 a menos de 32, y 32 o más.
- Lo que falte va a «desconocido».

**Ningún grupo decide nada**, ni para aprobar ni para descartar una estadística. Van sin intervalo a propósito: son 11 grupos por estadística y revisión, y alguno saldrá bien por azar. Convertir uno en filtro o en etiqueta de confluencia exige su propio pre-registro y datos nuevos en una fase 2.
