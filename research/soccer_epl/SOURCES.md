# Fuentes de soccer · verificación en vivo (2026-12-08)

| Fuente | Resultado verificado |
|---|---|
| football-data.co.uk `E0` | 2019/20–2024/25: 380/380 partidos con `PSH`, `PSCH`, `PAHH`, `PCAHH`, `AHh`, `AHCh`; `P>2.5`/`PC>2.5` 372–380/380. Antes de 2019/20 no hay Pinnacle O/U ni AH (solo `BbAv*`/`BbAHh`). Cuotas pre-cierre: viernes por la tarde (fin de semana) o martes (entre semana), según `notes.txt`. Redirige `www.` → `football-data.co.uk`. |
| football-data.co.uk `new/MEX.csv` (Liga MX) | Columnas: `Country,League,Season,Date,Time,Home,Away,HG,AG,Res,PSCH,PSCD,PSCA,MaxCH…,AvgCH…,BFECH…,B365CH…`. Solo 1X2 de cierre: sin pre-cierre, sin O/U, sin AH, sin medio tiempo ni tiros. Pinnacle cierre completo 2012/13–2024/25; **135/336 en 2025/26 y 0/163 en 2026/27**. |
| football-data.org | Gratis = `TIER_ONE`, 12 competencias: PL, ELC, PD, SA, BL1, FL1, DED, PPL, BSA, CL, EC, WC; 10 llamadas/min. **Liga MX (`LMX`) es `TIER_THREE`**: `403 restricted` sin suscripción. |
| The Odds API | Lista `pinnacle` (región `eu`, "odds are from public website which may incur a delay"). Plan gratis: 500 créditos/mes. Costo por llamada = mercados × regiones (ej. `soccer_epl` h2h en us,uk,eu = 3). Sin API key no se pudo listar sport keys. |
| ClubElo | Cubre **Liga MX** (18 equipos; p. ej. Cruz Azul 1729, Toluca 1715, América 1708) y MLS. `api.clubelo.com` solo responde por HTTP; por HTTPS el servidor resetea la conexión, así que no es accesible desde este entorno. |
| Understat | Todas las rutas (incluso `robots.txt`) devuelven "We will come back soon". Sin datos de xG disponibles. |
| Action Network | `api.actionnetwork.com/web/v2/scoreboard/{soccer,epl,ligamx,mls,nba}` → 403 de CloudFront desde esta IP, incluso NBA. Producción usa `curl_cffi impersonate="chrome"`; no se replicó aquí (AGENTS.md: no saltar WAF/anti-bot). 1X2 a tres vías y porcentajes de apuestas en soccer: **sin verificar**. |
