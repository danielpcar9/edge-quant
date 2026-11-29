# ODDSLOCK `利確` — Project Instructions & Agent Workflow

## 1. Identity & Production Stack (\$0/month Architecture)
- **Brand:** **ODDSLOCK `利確`** (never use the legacy name `EDGE.QUANT` in UI or user-facing copy).
- **Repository:** `/Users/danielpcar/PROYECTOS PERSONALES/sports_mvp` · GitHub `danielpcar9/edge-quant` · branch `main`.
- **Frontend & Edge Worker (Cloudflare Workers + Assets + KV):** `https://edge-quant.eldanypalomo.workers.dev`
  - Auto-deploys on push to `origin/main` (~3–5 min).
  - KV namespace `EDGE_DATA` (`9f1c6c9941094e7c8aa92cfa3ea6d462`) stores `/data/*.json` and `db:sports_mvp.db.gz`.
  - Cron (`frontend/worker/index.ts`, `*/10 * * * *`): runs full sync every **20 min** (`:10, :30, :50`) during active slate hours `09:00–23:59` CST (`15:00–05:59 UTC`) and hourly (`:10`) overnight (~540 KV puts/day, safely under Cloudflare's 1,000/day free KV cap); non-sync ticks ping Render `/api/health` to keep it warm.
- **Sync Backend (Render Free FastAPI):** `https://edge-quant-api-bu23.onrender.com` (auto-deploys on push to `origin/main`).
- **Constraints:** Keep total hosting/data cost at **\$0/month** unless the user explicitly approves a paid API. Never bypass anti-bot/WAF/CAPTCHA gates.

## 2. Backend Architecture & Invariants (`ingestors/`, `engine/`, `api/`, `scripts/`)
- **Live Odds & Splits (`ingestors/odds_api.py`, `ingestors/splits_scraper.py`):**
  - Source: Action Network v2 (`event` + `firsthalf`).
  - **Odds & Splits Ingestion Hygiene Invariant (`G2`):** Reuse `_is_pregame_main_an_outcome` (excluding `is_live`, `is_alt_market`, `event_type != "game"`, `player_id != 0`, `competitor_id != 0`) across both `ingestors/odds_api.py` and `ingestors/splits_scraper.py`. Validate `_is_plausible_an_total` **inside** the parser loop for both `over` and `under` (including NHL `[5.0, 7.5]` to block Caesars live totals like `3.5/4.5/8.5` and BetMGM NBA `19.5` props), enforce pair symmetry (`hl + al == 0`, `ov == un`), include `away_line`/`away_odds` in snapshot dedup, and never overwrite an existing valid pre-tipoff `is_closing = 1` snapshot during `status == 'final'` backfills.
  - **Strict Split Integrity Invariant (`_sanitize_split_pair`):** Require both sides of every ticket/money split pair to be non-`None`, finite, strictly positive (`0 < a < 100`, `0 < b < 100`), and sum within `[98.0, 102.0]` (otherwise `(None, None)`) across `ingestors/splits_scraper.py`, `ingestors/odds_api.py:_parse_an_moneyline`, and `engine/market_signals.py` (never synthesize `100 - X` in `1H`/legacy splits, ingest `public_splits` only for `status = 'scheduled'` games, and fall back `latest_split -> current_row` in `evaluate_moneyline_market_signals` when `latest_split` is missing or invalid). Keep `M >= B` excluded from Moneyline RLM.
- **NFL Context, Weather & Totals (`ingestors/game_context.py`, `engine/fair_line.py`, `api/server.py`):**
  - ESPN scoreboard provides `is_neutral` and `is_indoor`; `NFL_STADIUMS` marks all 32 home venues (including SoFi Stadium roofed canopy).
  - Scheduled outdoor non-neutral NFL games are batch-enriched with real 3-hour kickoff-window weather (temp, rain/snow, sustained wind, gusts) via **Open-Meteo** (1 HTTP call, no API key).
  - Full-game NFL totals use the empirically calibrated asymmetric formula (`43.6` outdoor + `1.9` indoor, `off_epa * 17.5 + def_epa * 6.5`, pace, `team_half_profiles.rz_td_rate`, position-aware offensive vs. defensive injuries, continuous weather drag). Do not reintroduce flat `45.0` or symmetric 1:1 off/def weights.
  - **NFL Injury Invariant (`ingestors/injuries.py`):** Always pass `injury_type` into `estimate_nfl_injury_impact` and return `0.0` for `Coach's Decision`, `Not Injury Related`, or `Rest` (plus `"emergency third"` / `"healthy scratch"` comments). Keep 2-QB deduplication strictly order-independent so two injured QBs on the same team never sum above `3.25 pts` (`max QB + 0.25`, never `4.0`). Measure QB injury decay in **team games missed** (from `nflverse` PBP, never calendar days, so Bye-week starters stay intact), returning `0.0` when `gp_ratio < 0.25` (or `games_missed >= 4`); zero stale/rehab non-QB IR entries with `report_age_days >= 7.0` (or stale IR tokens); and keep `OL` and `FB` in `NFL_HIGH_IMPACT_POS`.
- **NBA Stats, Injuries & Totals (`ingestors/stats_nba.py`, `ingestors/injuries.py`, `engine/ridge_ratings.py`, `engine/fair_line.py`):**
  - **Critical cloud rule:** `stats.nba.com` blocks Render's cloud IPs. Always keep the cloud-safe **ESPN** fallbacks (`_fetch_espn_nba_team_stats` via `byteam` and `_fetch_espn_nba_player_usage` via `byathlete`) working and fast (`nba_api` timeout <= 10s).
  - **NBA Local–Production Parity & GameScore Invariant (`ingestors/injuries.py`):** Never use raw `PLUS_MINUS` in `estimate_nba_injury_impact`. Use 100% ESPN-compatible `GameScore` (`0.40 * REB`, 0 extra HTTP calls) with `k = 0.14` (`(mins / 36.0) * (0.14 * max(0.0, gmsc))`, clamped `[0.20, 4.0]`) identically in local (`nba_api`) and production (ESPN `byathlete`), falling back to `0.11 * pts` whenever `gmsc` is absent. Normalize player names in `_normalize_player_key` with Unicode `NFKD` diacritic folding (`+ đ/ł/ø/ß`) and generational suffix stripping (`Jr.`, `Sr.`, `II`–`V`). Always paginate ESPN `byathlete` (`_fetch_espn_nba_player_usage`, `limit=500`) up to 5 pages using `pagination.pages`.
  - **NBA Injury Decay Invariant (`estimate_nba_injury_impact`):** Do NOT apply the `× 0.45` `is_ongoing_absence` slash (e.g. for `"re-evaluated"` / `"weeks"` wording) when the player has played `≥ 75%` of the season (`gp_ratio >= 0.75`) and the injury report is `< 7` days old (`report_age_days < 7.0`). Keep the `× 0.45` discount for `gp_ratio < 0.75` and keep zeroing ongoing absences at `report_age_days >= 7.0`.
  - Opponent-adjusted Bayesian Ridge solves both NetRtg and `(OffRtg, DefRtg, Pace)`.
  - **Per-Game B2B Rest Parity Invariant (`engine/fair_line.py`, `engine/evaluator.py`, `api/server.py`):** Both NBA and NHL per-game `rest_days` (B2B detection) MUST be computed dynamically via the shared `get_game_rest_days` helper using `commence_time` in both `compute_fair_line_for_game` (called by `evaluator.py`) and `api/server.py`, so tomorrow's B2B matchups match 1:1 across `/api/signals/active` and `signals_log`. Always parse fallback `rest_days` via `_safe_rest_days` (`int(v) if v is not None else 1`), never `int(v or 1)` (which coerces `0` B2B to `1`).
  - **NBA Totals & Centered Injury Drag Invariant (`engine/fair_line.py`, `api/server.py`):** NBA totals apply calibrated Bayesian shrinkage (`0.72` off / `0.75` def toward dynamic league mean, `0.85` pace), B2B scoring fatigue (`-0.8` home / `-0.6` away), and centered injury drag `((h_inj + a_inj - center) * NBA_INJURY_TOTAL_WEIGHT)` clamped to `[-1.5, 4.5]` (and `[-0.75, 2.25]` in 1H), where `NBA_INJURY_TOTAL_WEIGHT = 0.40` and `center` is dynamic `league_avg_game_injury` computed from `team_injuries` (`2.0 * sum_capped / 30.0`, clamped `[1.0, 2.4]`; `None` → `0.0` when empty or `apply_injuries=False` — **never hardcode `1.75`**). Keep NBA spread math (`NBA_NET_RATING_SHRINKAGE = 0.78`, `NBA_PACE_SHRINKAGE = 0.75`) strictly isolated from `inj_total_drag`.
- **NHL Injuries (`ingestors/injuries.py`, `engine/fair_line.py`):**
  - **NHL Injury Pagination & Parity Invariant:** Always paginate NHL `skater/summary` (`limit=100`) with a deterministic `playerId` ASC tie-breaker and position-scoped keys (`name|pos_group`) to avoid 100-row truncation, tie drops, and name collisions. Apply NBA-parity `bc0d522` GP/age/`× 0.45` decay rules in `estimate_nhl_injury_impact` **only alongside full pagination**, never on a truncated usage table.
  - **NHL Goalie Injury Invariant:** Validate injured goalies (`pos == "G"`) against team-scoped `nhl_team_goalies` — any goalie with `gp <= 0` (or absent for that team) scores `0.0`. In `calculate_nhl_fair_line`, when `nhl_game_goalies` has confirmed the starter (`is_confirmed == 1`), exclude `position == "G"` injury rows from `h_inj`/`a_inj` (and `home_injury_flag`/`away_injury_flag`) to prevent double-counting on top of `h_goalie_adj`/`a_goalie_adj`.
- **Market Signals (`engine/market_signals.py`, `config/settings.py`):**
  - RLM checks both opening-to-current movement and confirmed post-opening peak/trough reversals (`>= min_move + 0.5` across `>= 3` snapshots).
  - **RLM Guardrails Invariant (Spreads & Totals):** Whenever money splits exist (`side_money_pct is not None`), require `side_money_pct >= side_bets_pct` (`M >= B`). Reject `open → curr` RLM if post-opening live snapshots (`s1 → sN`, with `>= 2` live rows) move `>= 0.5 pts` against the RLM direction (`no_live_contra`). Totals use `rlm_total_public_max_pct = 40.0%`, while Spreads keep `rlm_public_max_pct = 45.0%`; keep `min_move` thresholds and Moneyline RLM logic (`evaluate_moneyline_market_signals`) untouched.
- **Quiniela NFL (`engine/quiniela.py`, `scripts/train_quiniela_models.py`):** Calibrated no-vig market-anchored Monte Carlo models.

## 3. Frontend Architecture & UI Invariants (`frontend/src/`)
- **Stack:** React + Vite + TypeScript + Tailwind CSS (PWA with `sw.js`, `manifest.webmanifest`, `_headers`).
- **Themes:** Dark mode (default) + Light mode (`ThemeToggle.tsx`, `utils/theme.ts`, `index.css` light-theme overrides). Any new color/border/ring utility must have readable contrast in **both** Dark and Light themes.
- **Preserve `localStorage` keys:** Never rename `edge_quant_theme`, `edge_quant_tracked_picks_v1`, `edge_quant_bankroll_v1`, or `edge_quant_welcome_dismissed_v2` so user preferences and saved picks persist.
- **Shared Signal Summary & Share PNG (`utils/signalSummary.ts`, `utils/shareSignalCard.ts`):** Keep both `Detalles → Resumen` and exported share PNG cards synchronized through `signalSummary.ts` (including active theme and outlier book quote filtering: in `extractBookQuotes`, cap NHL `maxLineDeviation` at `0.5` for spreads so opposite `+1.5` puck lines never beat `-1.5` as `bestBook`, and `1.0` for NHL totals).
- **Schedule UX (`App.tsx`, `utils/timeFormat.ts`, `SignalsList.tsx`, `HeroMetrics.tsx`):**
  - Day filter opens on `Hoy` automatically when today has scheduled games, falling back smoothly to `Todos` otherwise.
  - Non-today games show distinct `Mañana` / calendar-date badges and 24h local kickoff times.
- **`Calc. MX` (`SignalDetailsPanel.tsx`):** Automatic breakeven price limits + tappable 5×4 EV+ matrix (`-105 / 1.95` to `-120 / 1.83`) that fits all 4 columns cleanly at `360px` width without horizontal clipping + manual custom override below.
- **Silent Auto-Refresh (`App.tsx`):** Checks `/data/meta.json` on `visibilitychange`, `focus`, and 5-min visible intervals (0 KV writes) and refreshes silently when `exported_at` changes.

## 4. Verification, Testing & Git Workflow (Mandatory)
- **macOS Environment:**
  - Prefix Node/npm commands with: `export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"`
  - Python venv: `.venv/bin/python` and `.venv/bin/pytest`
- **Backend Verification:** Run `.venv/bin/pytest -q` (must pass 100%). Add regression tests in `tests/test_pipeline.py` for every model/parser/signal change.
- **Model Calibration Rule:** Never guess new scoring/total weights arbitrarily — validate changes chronologically (walk-forward out-of-sample) against real historical NFL/NBA data before shipping.
- **Frontend & Worker Verification:**
  - Inside `frontend/`: `npm run lint && npx tsc -b && VITE_STATIC_MODE=true npm run build`
  - When modifying `frontend/worker/index.ts`: `npx tsc --ignoreConfig --noEmit --target es2022 --module esnext --moduleResolution bundler --strict worker/index.ts`
  - For UI/layout edits: visually verify Dark mode, Light mode, and mobile `360px` (`overflowX: false`) using headless Chrome directly (`/Applications/Google Chrome.app/Contents/MacOS/Google Chrome --headless --screenshot=...`, see `.agents/skills/ui-qa/SKILL.md`).
- **Git Commits & Deploy:**
  - Never stage untracked/local scratch outputs (`reports/clv_report_*.csv`, `screenshots/`).
  - Use concise conventional commits (`feat(...)`, `fix(...)`, `chore(...)`) and push to `origin/main` so Cloudflare Workers and Render deploy automatically.
- **Communication:** Respond concisely in Spanish; link referenced files with clickable `file://` links; back technical findings and pick comparisons with actual live/DB numbers.
