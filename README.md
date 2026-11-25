# Sports MVP — NFL & NBA Quantitative Edge, RLM & CLV Platform

MVP completo de apuestas deportivas cuantitativas para **NFL** y **NBA** construido en Python 3.12 (`uv`), SQLite en modo WAL, FastAPI y un dashboard **Elevated Dark UI** en React 19 + Vite + TypeScript + Tailwind CSS v4 + Framer Motion.

## Estructura del Proyecto

```text
sports_mvp/
├── config/settings.py         # API keys, umbrales RLM/Edge/Injury Shock e intervalos
├── db/database.py             # SQLite en modo WAL + esquema relacional + índices
├── ingestors/
│   ├── team_names.py          # Normalización canónica de equipos NFL y NBA
│   ├── stats_nfl.py           # EPA/play (60% últimos 4 partidos / 40% temporada) y Success Rate
│   ├── stats_nba.py           # Net Rating, Off/Def Rtg, Pace (últimos 10 vs temporada) y B2B rest
│   ├── odds_api.py            # Snapshots append-only de The Odds API (is_opening / is_closing)
│   └── splits_scraper.py      # Scraper anti-bot curl_cffi (Chrome TLS) + JSON __NEXT_DATA__
├── engine/
│   ├── fair_line.py           # Cálculo de Fair Spread / Fair Total (NFL y NBA)
│   ├── market_signals.py      # Detección RLM, Sharp Money (>=15%) y filtro NBA Injury Shock
│   └── evaluator.py           # Matriz Tier 1 (1.0u) / Tier 2 (0.5u), log SQLite y alertas Telegram
├── validation/
│   └── clv_tracker.py         # CLV post-partido vs cierre Pinnacle sin vig + reporte semanal CSV
├── api/
│   └── server.py              # Micro-servidor FastAPI en lectura WAL (/api/signals/active, /api/odds/history/{game_id}, /api/validation/clv)
├── scripts/
│   └── seed_demo.py           # Generador de datos realistas NFL/NBA para pruebas locales
├── frontend/                  # Dashboard React 19 + Vite + TypeScript + Tailwind CSS v4 + Framer Motion
├── tests/test_pipeline.py     # Suite pytest end-to-end (Pasos 1-6)
└── main.py                    # Orquestador APScheduler (NBA 30m/5m, NFL 3h/15m, CLV 15m)
```

## Uso Rápido

### 1. Configuración
Copia `.env.example` a `.env` y agrega tu clave de [The Odds API](https://the-odds-api.com/) y (opcionalmente) tu bot de Telegram:
```bash
cp .env.example .env
```

### 2. Base de Datos y Datos Demo
```bash
# Inicializar SQLite en modo WAL (vacía)
.venv/bin/python -m db.database

# (Opcional) Cargar datos realistas de demostración NFL/NBA + auditoría CLV
.venv/bin/python -m scripts.seed_demo
```

### 3. Ejecutar el Dashboard (API FastAPI + Frontend React)
```bash
# Terminal 1: Bridge API FastAPI (puerto 8000, lectura WAL)
.venv/bin/python -m api.server

# Terminal 2: Dashboard Vite (puerto 5173 con proxy a /api)
cd frontend && npm run dev
```
Abre `http://localhost:5173` en tu navegador.

### 4. Ejecutar el Orquestador en Producción / Local
```bash
# Un ciclo manual completo (stats + cuotas + splits + evaluación + CLV)
.venv/bin/python main.py --run-once

# Reporte semanal CLV (consola + CSV en reports/)
.venv/bin/python main.py --report

# Scheduler continuo (APScheduler)
.venv/bin/python main.py
```

### 5. Pruebas
```bash
.venv/bin/pytest -v
```
