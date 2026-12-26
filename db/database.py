"""SQLite database management in WAL mode with full time-series schema and indexes."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone
from typing import Iterator

from config.settings import settings

logger = logging.getLogger(__name__)

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS games (
    game_id TEXT PRIMARY KEY,
    sport TEXT NOT NULL CHECK (sport IN ('NFL', 'NBA', 'NHL')),
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    commence_time TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'scheduled' CHECK (status IN ('scheduled', 'live', 'final')),
    home_score INTEGER,
    away_score INTEGER,
    home_score_1h INTEGER,
    away_score_1h INTEGER,
    is_neutral INTEGER NOT NULL DEFAULT 0 CHECK (is_neutral IN (0, 1)),
    is_indoor INTEGER NOT NULL DEFAULT 0 CHECK (is_indoor IN (0, 1)),
    weather_condition TEXT
);

CREATE TABLE IF NOT EXISTS odds_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    bookmaker TEXT NOT NULL,
    market TEXT NOT NULL CHECK (market IN ('spreads', 'totals', 'spreads_1h', 'totals_1h')),
    home_line REAL,
    home_odds REAL,
    away_line REAL,
    away_odds REAL,
    is_opening INTEGER NOT NULL DEFAULT 0 CHECK (is_opening IN (0, 1)),
    is_closing INTEGER NOT NULL DEFAULT 0 CHECK (is_closing IN (0, 1)),
    FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS public_splits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    source TEXT NOT NULL,
    market TEXT NOT NULL DEFAULT 'spreads' CHECK (market IN ('spreads', 'totals', 'spreads_1h', 'totals_1h', 'moneyline')),
    home_bets_pct REAL,
    away_bets_pct REAL,
    home_money_pct REAL,
    away_money_pct REAL,
    FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS team_stats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sport TEXT NOT NULL CHECK (sport IN ('NFL', 'NBA', 'NHL')),
    team TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    off_metric REAL NOT NULL,
    def_metric REAL NOT NULL,
    pace_or_tempo REAL,
    rest_days INTEGER DEFAULT 2,
    injury_flag INTEGER NOT NULL DEFAULT 0 CHECK (injury_flag IN (0, 1)),
    net_metric REAL,
    success_rate REAL,
    power_rating REAL,
    total_off_rating REAL,
    total_def_rating REAL,
    total_hfa_term REAL
);

CREATE TABLE IF NOT EXISTS team_half_profiles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sport TEXT NOT NULL CHECK (sport IN ('NFL', 'NBA', 'NHL')),
    team TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    off_1h REAL,
    def_1h REAL,
    net_1h REAL,
    pace_1h REAL,
    q1_share REAL,
    q2_share REAL,
    q3_share REAL,
    q4_share REAL,
    td_per_game REAL,
    td_drive_share REAL,
    fg_drive_share REAL,
    first_score_rate REAL,
    off_sr REAL,
    def_sr REAL,
    off_explosive REAL,
    def_explosive REAL,
    rz_td_rate REAL,
    def_rz_td_rate REAL
);

CREATE TABLE IF NOT EXISTS signals_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    fair_line REAL NOT NULL,
    market_line_at_signal REAL NOT NULL,
    stat_edge REAL NOT NULL,
    rlm_detected INTEGER NOT NULL DEFAULT 0 CHECK (rlm_detected IN (0, 1)),
    sharp_money_detected INTEGER NOT NULL DEFAULT 0 CHECK (sharp_money_detected IN (0, 1)),
    recommended_side TEXT NOT NULL,
    stake_units REAL NOT NULL,
    closing_line REAL,
    clv_points REAL,
    tier INTEGER NOT NULL DEFAULT 1,
    bookmaker TEXT DEFAULT 'pinnacle',
    injury_shock_blocked INTEGER NOT NULL DEFAULT 0 CHECK (injury_shock_blocked IN (0, 1)),
    notes TEXT,
    market TEXT NOT NULL DEFAULT 'spreads',
    side_odds REAL,
    opp_odds REAL,
    taken_novig_prob REAL,
    closing_novig_prob REAL,
    clv_method TEXT,
    model_version TEXT,
    quality_flag TEXT,
    FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
);

-- What the card said right before kickoff (validation/last_signals.py): one row per (game, market), upserted by every
-- sync while the game has not started. Reporting only; signals_log keeps the frozen first signal.
CREATE TABLE IF NOT EXISTS last_signals (
    game_id TEXT NOT NULL,
    market TEXT NOT NULL,
    captured_at TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('PICK', 'MAYBE', 'SKIP')),
    side_key TEXT NOT NULL,
    recommended_side TEXT NOT NULL,
    fair_line REAL,
    market_line REAL,
    side_odds REAL,
    stake_units REAL NOT NULL DEFAULT 0.0,
    tier INTEGER NOT NULL DEFAULT 0,
    rlm_detected INTEGER NOT NULL DEFAULT 0,
    sharp_money_detected INTEGER NOT NULL DEFAULT 0,
    bookmaker TEXT,
    PRIMARY KEY (game_id, market),
    FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS team_injuries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sport TEXT NOT NULL CHECK (sport IN ('NFL', 'NBA', 'NHL')),
    team TEXT NOT NULL,
    player_name TEXT NOT NULL,
    position TEXT,
    status TEXT NOT NULL,
    injury_type TEXT,
    short_comment TEXT,
    reported_at TEXT,
    impact_points REAL NOT NULL DEFAULT 0.0,
    impact_def REAL,
    is_recent INTEGER NOT NULL DEFAULT 1 CHECK (is_recent IN (0, 1)),
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS moneyline_odds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    bookmaker TEXT NOT NULL,
    home_odds REAL,
    away_odds REAL,
    is_opening INTEGER NOT NULL DEFAULT 0 CHECK (is_opening IN (0, 1)),
    is_closing INTEGER NOT NULL DEFAULT 0 CHECK (is_closing IN (0, 1)),
    home_bets_pct REAL,
    away_bets_pct REAL,
    home_money_pct REAL,
    away_money_pct REAL,
    -- origin mark (ingestors/moneyline_guard.py ML_SOURCE_*); NULL only until init_db labels legacy rows
    source TEXT,
    -- NULL = clean; any value (flip_vs_reference, post_tip) excludes the row from every reader. Never deleted.
    quality_flag TEXT,
    FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
);

-- Moneyline quotes discarded at ingest (never written to moneyline_odds): team_id/side conflicts and
-- same-sync flips vs consensus. One row per distinct (game, book, prices, reason); repeats bump n_seen.
CREATE TABLE IF NOT EXISTS moneyline_quote_rejections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id TEXT NOT NULL,
    captured_at TEXT NOT NULL,
    last_seen_at TEXT,
    n_seen INTEGER NOT NULL DEFAULT 1,
    bookmaker TEXT NOT NULL,
    home_odds REAL,
    away_odds REAL,
    reason TEXT NOT NULL,
    ref_source TEXT,
    ref_home_prob REAL,
    book_home_prob REAL,
    delta_pp REAL,
    mirror_pp REAL
);

-- One-off data-quality reports (e.g. the first legacy moneyline marking), kept for audit.
CREATE TABLE IF NOT EXISTS data_quality_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    kind TEXT NOT NULL,
    report_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS team_defensive_context (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sport TEXT NOT NULL CHECK (sport IN ('NFL', 'NBA', 'NHL')),
    team TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('vulnerability', 'strength')),
    metric_key TEXT NOT NULL,
    rank INTEGER NOT NULL,
    value REAL NOT NULL,
    unit_label TEXT NOT NULL,
    label_es TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS team_matchup_stats (
    sport TEXT NOT NULL CHECK (sport IN ('NFL', 'NBA', 'NHL')),
    team TEXT NOT NULL,
    unit TEXT NOT NULL CHECK (unit IN ('off', 'def')),
    metric_key TEXT NOT NULL,
    value REAL NOT NULL,
    pct INTEGER NOT NULL,
    games INTEGER,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (sport, team, unit, metric_key)
);

CREATE TABLE IF NOT EXISTS team_recent_games (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sport TEXT NOT NULL CHECK (sport IN ('NFL', 'NBA', 'NHL')),
    team TEXT NOT NULL,
    game_date TEXT NOT NULL,
    opponent TEXT NOT NULL,
    is_home INTEGER NOT NULL DEFAULT 0 CHECK (is_home IN (0, 1)),
    team_score INTEGER NOT NULL,
    opp_score INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(sport, team, game_date, opponent)
);

CREATE TABLE IF NOT EXISTS nba_game_results (
    espn_event_id TEXT PRIMARY KEY,
    season INTEGER NOT NULL,
    game_date TEXT NOT NULL,
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    home_score INTEGER NOT NULL,
    away_score INTEGER NOT NULL,
    home_3pm INTEGER,
    home_3pa INTEGER,
    away_3pm INTEGER,
    away_3pa INTEGER,
    is_neutral INTEGER NOT NULL DEFAULT 0 CHECK (is_neutral IN (0, 1)),
    n_ot INTEGER,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS nba_results_fetch_log (
    game_date TEXT PRIMARY KEY,
    n_final INTEGER NOT NULL,
    fetched_at TEXT NOT NULL,
    n_ot_checked INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS nhl_game_goalies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id TEXT NOT NULL,
    team TEXT NOT NULL,
    goalie_name TEXT NOT NULL,
    is_confirmed INTEGER NOT NULL DEFAULT 0 CHECK (is_confirmed IN (0, 1)),
    gsax_per_60 REAL NOT NULL DEFAULT 0.0,
    save_pct REAL,
    games_played INTEGER DEFAULT 0,
    updated_at TEXT NOT NULL,
    UNIQUE(game_id, team),
    FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS nhl_team_goalies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    team TEXT NOT NULL,
    goalie_name TEXT NOT NULL,
    is_starter INTEGER NOT NULL DEFAULT 0 CHECK (is_starter IN (0, 1)),
    games_played INTEGER NOT NULL DEFAULT 0,
    icetime_sec REAL NOT NULL DEFAULT 0.0,
    gsax_per_60 REAL NOT NULL DEFAULT 0.0,
    save_pct REAL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_predictions_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id TEXT NOT NULL,
    sport TEXT NOT NULL,
    market TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    verdict TEXT NOT NULL,
    tier INTEGER NOT NULL DEFAULT 0,
    confluence_score INTEGER NOT NULL DEFAULT 0,
    recommended_side TEXT NOT NULL,
    side_key TEXT NOT NULL,
    fair_line REAL NOT NULL,
    market_line REAL NOT NULL,
    opening_line REAL,
    stat_edge REAL NOT NULL,
    cover_prob_pct REAL NOT NULL,
    push_prob_pct REAL NOT NULL DEFAULT 0.0,
    implied_prob_pct REAL NOT NULL,
    no_vig_prob_pct REAL,
    side_odds REAL NOT NULL,
    ev_pct REAL NOT NULL,
    rlm_detected INTEGER NOT NULL DEFAULT 0,
    sharp_money_detected INTEGER NOT NULL DEFAULT 0,
    injury_shock INTEGER NOT NULL DEFAULT 0,
    bookmaker TEXT NOT NULL,
    raw_inputs_json TEXT,
    closing_line REAL,
    clv_points REAL,
    clv_method TEXT,
    outcome TEXT,
    graded_at TEXT,
    model_version TEXT,
    UNIQUE(game_id, market),
    FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS nba_injury_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_date_et TEXT NOT NULL,
    captured_at TEXT NOT NULL,
    team TEXT NOT NULL,
    player_name TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'espn',
    report_time TEXT,
    reason TEXT,
    espn_athlete_id TEXT,
    position TEXT,
    status TEXT NOT NULL,
    short_comment TEXT,
    reported_at TEXT,
    report_age_days REAL,
    game_id TEXT,
    commence_time TEXT,
    min REAL,
    pts REAL,
    gmsc REAL,
    off_share REAL,
    player_gp REAL,
    team_gp REAL,
    league_gp REAL,
    l10_played INTEGER,
    l10_games INTEGER,
    l10_source TEXT,
    explicit_out INTEGER NOT NULL DEFAULT 0 CHECK (explicit_out IN (0, 1)),
    explicit_questionable INTEGER NOT NULL DEFAULT 0 CHECK (explicit_questionable IN (0, 1)),
    is_ongoing_absence INTEGER NOT NULL DEFAULT 0 CHECK (is_ongoing_absence IN (0, 1)),
    in_usage INTEGER NOT NULL DEFAULT 0 CHECK (in_usage IN (0, 1)),
    impact_points REAL NOT NULL DEFAULT 0.0,
    model_version TEXT NOT NULL,
    UNIQUE(snapshot_date_et, team, player_name, source)
);

-- Per (game, team, injury source) team-impact change log: one row each time a source's capped team impact for the
-- team's next game changes (pre-tipoff only). Lets scripts/eval_nba_injury_source_forward.py rebuild what each
-- source (official NBA PDF vs ESPN) said at any entry time (opener) without lookahead.
CREATE TABLE IF NOT EXISTS nba_injury_team_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id TEXT NOT NULL,
    team TEXT NOT NULL,
    source TEXT NOT NULL,
    captured_at TEXT NOT NULL,
    commence_time TEXT,
    impact_points REAL NOT NULL DEFAULT 0.0,
    n_players INTEGER NOT NULL DEFAULT 0,
    report_time TEXT,
    model_version TEXT NOT NULL DEFAULT '',
    UNIQUE(game_id, team, source, captured_at)
);

CREATE TABLE IF NOT EXISTS quiniela_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id TEXT NOT NULL,
    commence_time TEXT NOT NULL,
    snapshot_stage TEXT NOT NULL CHECK (snapshot_stage IN ('thu_open', 'pre_kickoff')),
    captured_at TEXT NOT NULL,
    model_version TEXT NOT NULL,
    anchor_source TEXT NOT NULL,
    market_home_spread REAL,
    opening_home_spread REAL,
    market_total REAL,
    opening_total REAL,
    market_home_spread_1h REAL,
    market_total_1h REAL,
    home_ml_odds REAL,
    away_ml_odds REAL,
    defaults_json TEXT NOT NULL,
    params_json TEXT NOT NULL,
    actual_outcomes_json TEXT,
    graded_at TEXT,
    UNIQUE(game_id, snapshot_stage),
    FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
);

-- Indexes for fast time-series and signal lookups
CREATE INDEX IF NOT EXISTS idx_quiniela_snapshots_stage_commence
    ON quiniela_snapshots (snapshot_stage, commence_time);
CREATE INDEX IF NOT EXISTS idx_quiniela_snapshots_ungraded
    ON quiniela_snapshots (graded_at, game_id);
CREATE INDEX IF NOT EXISTS idx_nba_injury_snapshots_date_team
    ON nba_injury_snapshots (snapshot_date_et, team);
CREATE INDEX IF NOT EXISTS idx_nba_injury_team_log_game
    ON nba_injury_team_log (game_id, team, source, captured_at);
CREATE INDEX IF NOT EXISTS idx_model_preds_sport_market
    ON model_predictions_log (sport, market, verdict);
CREATE INDEX IF NOT EXISTS idx_model_preds_outcome
    ON model_predictions_log (outcome, sport, market);
CREATE INDEX IF NOT EXISTS idx_model_preds_timestamp
    ON model_predictions_log (timestamp);
CREATE INDEX IF NOT EXISTS idx_nhl_game_goalies_game
    ON nhl_game_goalies (game_id, team);
CREATE INDEX IF NOT EXISTS idx_nhl_team_goalies_team
    ON nhl_team_goalies (team, icetime_sec DESC);
CREATE INDEX IF NOT EXISTS idx_team_def_ctx_sport_team
    ON team_defensive_context (sport, team, rank ASC);
CREATE INDEX IF NOT EXISTS idx_team_recent_games_lookup
    ON team_recent_games (sport, team, game_date DESC);
CREATE INDEX IF NOT EXISTS idx_nba_game_results_season_date
    ON nba_game_results (season, game_date);
CREATE INDEX IF NOT EXISTS idx_moneyline_game_book_ts
    ON moneyline_odds (game_id, bookmaker, timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_team_injuries_sport_team
    ON team_injuries (sport, team, impact_points DESC);

CREATE INDEX IF NOT EXISTS idx_games_sport_commence
    ON games (sport, commence_time);

CREATE INDEX IF NOT EXISTS idx_games_status
    ON games (status, commence_time);

CREATE INDEX IF NOT EXISTS idx_odds_game_book_market_ts
    ON odds_snapshots (game_id, bookmaker, market, timestamp);

CREATE INDEX IF NOT EXISTS idx_odds_opening_closing
    ON odds_snapshots (game_id, market, is_opening, is_closing);

CREATE INDEX IF NOT EXISTS idx_team_stats_sport_team_updated
    ON team_stats (sport, team, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_team_half_profiles_sport_team_updated
    ON team_half_profiles (sport, team, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_signals_game_ts
    ON signals_log (game_id, timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_signals_clv_pending
    ON signals_log (closing_line, game_id);
"""


def get_connection(db_path: Path | None = None, read_only: bool = False) -> sqlite3.Connection:
    """Create a SQLite connection configured with WAL mode and Row factory."""
    target = Path(db_path or settings.db_path)
    if not read_only:
        target.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(target), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    # Read-only URI mode for API server concurrency against WAL
    uri = f"file:{target.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000;")
    conn.execute("PRAGMA query_only = ON;")
    return conn


@contextmanager
def db_session(db_path: Path | None = None, read_only: bool = False) -> Iterator[sqlite3.Connection]:
    """Context manager handling commit/rollback and closing cleanly."""
    conn = get_connection(db_path=db_path, read_only=read_only)
    try:
        yield conn
        if not read_only:
            conn.commit()
    except Exception:
        if not read_only:
            conn.rollback()
        raise
    finally:
        conn.close()


def _migrate_market_check_constraints(conn: sqlite3.Connection) -> None:
    """Losslessly expand CHECK (market IN (...)) on existing DBs to allow spreads_1h and totals_1h."""
    odds_sql_row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='odds_snapshots';"
    ).fetchone()
    if odds_sql_row and "spreads_1h" not in str(odds_sql_row[0]):
        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.executescript(
            """
            CREATE TABLE odds_snapshots_migrated (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                game_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                bookmaker TEXT NOT NULL,
                market TEXT NOT NULL CHECK (market IN ('spreads', 'totals', 'spreads_1h', 'totals_1h')),
                home_line REAL,
                home_odds REAL,
                away_line REAL,
                away_odds REAL,
                is_opening INTEGER NOT NULL DEFAULT 0 CHECK (is_opening IN (0, 1)),
                is_closing INTEGER NOT NULL DEFAULT 0 CHECK (is_closing IN (0, 1)),
                FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
            );
            INSERT INTO odds_snapshots_migrated (
                id, game_id, timestamp, bookmaker, market,
                home_line, home_odds, away_line, away_odds, is_opening, is_closing
            )
            SELECT id, game_id, timestamp, bookmaker, market,
                   home_line, home_odds, away_line, away_odds, is_opening, is_closing
            FROM odds_snapshots;
            DROP TABLE odds_snapshots;
            ALTER TABLE odds_snapshots_migrated RENAME TO odds_snapshots;
            CREATE INDEX IF NOT EXISTS idx_odds_game_book_market_ts
                ON odds_snapshots (game_id, bookmaker, market, timestamp);
            CREATE INDEX IF NOT EXISTS idx_odds_opening_closing
                ON odds_snapshots (game_id, market, is_opening, is_closing);
            """
        )
        conn.execute("PRAGMA foreign_keys = ON;")

    splits_sql_row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='public_splits';"
    ).fetchone()
    if splits_sql_row and "spreads_1h" not in str(splits_sql_row[0]):
        split_cols = {row[1] for row in conn.execute("PRAGMA table_info(public_splits);").fetchall()}
        market_expr = "market" if "market" in split_cols else "'spreads'"
        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.executescript(
            f"""
            CREATE TABLE public_splits_migrated (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                game_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                source TEXT NOT NULL,
                market TEXT NOT NULL DEFAULT 'spreads' CHECK (market IN ('spreads', 'totals', 'spreads_1h', 'totals_1h')),
                home_bets_pct REAL,
                away_bets_pct REAL,
                home_money_pct REAL,
                away_money_pct REAL,
                FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
            );
            INSERT INTO public_splits_migrated (
                id, game_id, timestamp, source, market,
                home_bets_pct, away_bets_pct, home_money_pct, away_money_pct
            )
            SELECT id, game_id, timestamp, source, {market_expr},
                   home_bets_pct, away_bets_pct, home_money_pct, away_money_pct
            FROM public_splits;
            DROP TABLE public_splits;
            ALTER TABLE public_splits_migrated RENAME TO public_splits;
            CREATE INDEX IF NOT EXISTS idx_splits_game_ts
                ON public_splits (game_id, timestamp DESC);
            CREATE INDEX IF NOT EXISTS idx_splits_game_market_ts
                ON public_splits (game_id, market, timestamp DESC);
            """
        )
        conn.execute("PRAGMA foreign_keys = ON;")


def _migrate_sport_and_market_constraints(conn: sqlite3.Connection) -> None:
    """Losslessly expand CHECK constraints on existing DBs to allow NHL and moneyline splits."""
    # 1. Expand public_splits market CHECK to include 'moneyline'
    splits_sql_row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='public_splits';"
    ).fetchone()
    if splits_sql_row and "'moneyline'" not in str(splits_sql_row[0]):
        split_cols = {row[1] for row in conn.execute("PRAGMA table_info(public_splits);").fetchall()}
        market_expr = "market" if "market" in split_cols else "'spreads'"
        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.executescript(
            f"""
            CREATE TABLE public_splits_migrated_ml (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                game_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                source TEXT NOT NULL,
                market TEXT NOT NULL DEFAULT 'spreads' CHECK (market IN ('spreads', 'totals', 'spreads_1h', 'totals_1h', 'moneyline')),
                home_bets_pct REAL,
                away_bets_pct REAL,
                home_money_pct REAL,
                away_money_pct REAL,
                FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
            );
            INSERT INTO public_splits_migrated_ml (
                id, game_id, timestamp, source, market,
                home_bets_pct, away_bets_pct, home_money_pct, away_money_pct
            )
            SELECT id, game_id, timestamp, source, {market_expr},
                   home_bets_pct, away_bets_pct, home_money_pct, away_money_pct
            FROM public_splits;
            DROP TABLE public_splits;
            ALTER TABLE public_splits_migrated_ml RENAME TO public_splits;
            CREATE INDEX IF NOT EXISTS idx_splits_game_ts
                ON public_splits (game_id, timestamp DESC);
            CREATE INDEX IF NOT EXISTS idx_splits_game_market_ts
                ON public_splits (game_id, market, timestamp DESC);
            """
        )
        conn.execute("PRAGMA foreign_keys = ON;")

    # 2. Expand sport CHECK IN ('NFL', 'NBA') -> ('NFL', 'NBA', 'NHL') on all sport-keyed tables
    sport_tables = [
        (
            "games",
            """
            CREATE TABLE games_migrated_nhl (
                game_id TEXT PRIMARY KEY,
                sport TEXT NOT NULL CHECK (sport IN ('NFL', 'NBA', 'NHL')),
                home_team TEXT NOT NULL,
                away_team TEXT NOT NULL,
                commence_time TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'scheduled' CHECK (status IN ('scheduled', 'live', 'final')),
                home_score INTEGER,
                away_score INTEGER,
                home_score_1h INTEGER,
                away_score_1h INTEGER,
                is_neutral INTEGER NOT NULL DEFAULT 0 CHECK (is_neutral IN (0, 1)),
                is_indoor INTEGER NOT NULL DEFAULT 0 CHECK (is_indoor IN (0, 1)),
                weather_condition TEXT
            )
            """,
            [
                "CREATE INDEX IF NOT EXISTS idx_games_sport_commence ON games (sport, commence_time);",
                "CREATE INDEX IF NOT EXISTS idx_games_status ON games (status, commence_time);",
            ],
        ),
        (
            "team_stats",
            """
            CREATE TABLE team_stats_migrated_nhl (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sport TEXT NOT NULL CHECK (sport IN ('NFL', 'NBA', 'NHL')),
                team TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                off_metric REAL NOT NULL,
                def_metric REAL NOT NULL,
                pace_or_tempo REAL,
                rest_days INTEGER DEFAULT 2,
                injury_flag INTEGER NOT NULL DEFAULT 0 CHECK (injury_flag IN (0, 1)),
                net_metric REAL,
                success_rate REAL,
                power_rating REAL,
                total_off_rating REAL,
                total_def_rating REAL,
                total_hfa_term REAL
            )
            """,
            [
                "CREATE INDEX IF NOT EXISTS idx_team_stats_sport_team_updated ON team_stats (sport, team, updated_at DESC);"
            ],
        ),
        (
            "team_half_profiles",
            """
            CREATE TABLE team_half_profiles_migrated_nhl (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sport TEXT NOT NULL CHECK (sport IN ('NFL', 'NBA', 'NHL')),
                team TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                off_1h REAL,
                def_1h REAL,
                net_1h REAL,
                pace_1h REAL,
                q1_share REAL,
                q2_share REAL,
                q3_share REAL,
                q4_share REAL,
                td_per_game REAL,
                td_drive_share REAL,
                fg_drive_share REAL,
                first_score_rate REAL,
                off_sr REAL,
                def_sr REAL,
                off_explosive REAL,
                def_explosive REAL,
                rz_td_rate REAL,
                def_rz_td_rate REAL
            )
            """,
            [
                "CREATE INDEX IF NOT EXISTS idx_team_half_profiles_sport_team_updated ON team_half_profiles (sport, team, updated_at DESC);"
            ],
        ),
        (
            "team_injuries",
            """
            CREATE TABLE team_injuries_migrated_nhl (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sport TEXT NOT NULL CHECK (sport IN ('NFL', 'NBA', 'NHL')),
                team TEXT NOT NULL,
                player_name TEXT NOT NULL,
                position TEXT,
                status TEXT NOT NULL,
                injury_type TEXT,
                short_comment TEXT,
                reported_at TEXT,
                impact_points REAL NOT NULL DEFAULT 0.0,
                impact_def REAL,
                is_recent INTEGER NOT NULL DEFAULT 1 CHECK (is_recent IN (0, 1)),
                updated_at TEXT NOT NULL
            )
            """,
            [
                "CREATE INDEX IF NOT EXISTS idx_team_injuries_sport_team ON team_injuries (sport, team, impact_points DESC);"
            ],
        ),
        (
            "team_defensive_context",
            """
            CREATE TABLE team_defensive_context_migrated_nhl (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sport TEXT NOT NULL CHECK (sport IN ('NFL', 'NBA', 'NHL')),
                team TEXT NOT NULL,
                category TEXT NOT NULL CHECK (category IN ('vulnerability', 'strength')),
                metric_key TEXT NOT NULL,
                rank INTEGER NOT NULL,
                value REAL NOT NULL,
                unit_label TEXT NOT NULL,
                label_es TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
            [
                "CREATE INDEX IF NOT EXISTS idx_team_def_ctx_sport_team ON team_defensive_context (sport, team, rank ASC);"
            ],
        ),
    ]

    for tbl, create_sql, idx_stmts in sport_tables:
        sql_row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?;",
            (tbl,),
        ).fetchone()
        if not sql_row or "'NHL'" in str(sql_row[0]):
            continue
        existing_cols = [row[1] for row in conn.execute(f"PRAGMA table_info({tbl});").fetchall()]
        tmp_tbl = f"{tbl}_migrated_nhl"
        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.execute(create_sql)
        target_cols = {row[1] for row in conn.execute(f"PRAGMA table_info({tmp_tbl});").fetchall()}
        common_cols = [c for c in existing_cols if c in target_cols]
        col_list = ", ".join(common_cols)
        conn.execute(f"INSERT INTO {tmp_tbl} ({col_list}) SELECT {col_list} FROM {tbl};")
        conn.execute(f"DROP TABLE {tbl};")
        conn.execute(f"ALTER TABLE {tmp_tbl} RENAME TO {tbl};")
        for idx_sql in idx_stmts:
            conn.execute(idx_sql)
        conn.execute("PRAGMA foreign_keys = ON;")


NBA_INJURY_SNAPSHOTS_UNIQUE = "UNIQUE(snapshot_date_et, team, player_name, source)"


def _migrate_nba_injury_snapshots_unique_source(conn: sqlite3.Connection) -> bool:
    """
    Rebuild a legacy `nba_injury_snapshots` table whose UNIQUE key lacks `source` (official PDF and ESPN rows for the
    same player/day must coexist). Copies every row (incl. ids) into the current schema. Returns True if rebuilt.
    """
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='nba_injury_snapshots';"
    ).fetchone()
    if row is None or row[0] is None:
        return False
    if NBA_INJURY_SNAPSHOTS_UNIQUE.replace(" ", "") in str(row[0]).replace(" ", "").replace("\n", ""):
        return False
    m = re.search(r"CREATE TABLE IF NOT EXISTS nba_injury_snapshots \(.*?\n\);", SCHEMA_SQL, re.S)
    if m is None:  # pragma: no cover - schema constant always contains the table
        raise RuntimeError("nba_injury_snapshots DDL not found in SCHEMA_SQL")
    old_cols = [r[1] for r in conn.execute("PRAGMA table_info(nba_injury_snapshots);").fetchall()]
    conn.execute("DROP INDEX IF EXISTS idx_nba_injury_snapshots_date_team;")
    conn.execute("DROP INDEX IF EXISTS idx_nba_injury_snapshots_game;")
    conn.execute("ALTER TABLE nba_injury_snapshots RENAME TO nba_injury_snapshots_legacy_key;")
    conn.execute(m.group(0))
    new_cols = {r[1] for r in conn.execute("PRAGMA table_info(nba_injury_snapshots);").fetchall()}
    cols = ", ".join(c for c in old_cols if c in new_cols)
    conn.execute(f"INSERT INTO nba_injury_snapshots ({cols}) SELECT {cols} FROM nba_injury_snapshots_legacy_key;")
    conn.execute("DROP TABLE nba_injury_snapshots_legacy_key;")
    return True


def flag_legacy_moneyline_rows(conn: sqlite3.Connection, max_ref_age_hours: float = 6.0) -> dict[str, int]:
    """
    One-time, idempotent quality marking of moneyline_odds rows written before the flip guard
    (``source IS NULL``). Nothing is deleted; every row gets an origin mark and, when bad, a ``quality_flag``
    that every moneyline reader excludes (``quality_flag IS NULL``):

    * ``post_tip``: timestamp after the game's commence_time (in-play quote stored as a snapshot).
    * ``flip_vs_reference``: the same rule as the ingest guard (``ingestors.moneyline_guard``) against the
      consensus as of that timestamp (latest consensus row at or before it, at most ``max_ref_age_hours``
      old; rows are only written when a price changes, so as-of = the value of that same sync), or the
      median of the other books as of then when consensus is missing. Consensus rows are checked against
      the median of the individual books.
    * ``source = legacy_an_final_backfill`` for rows stamped exactly commence − 3 min (the old final-game
      backfill wrote post-game data there with no origin mark); other rows get ``source = legacy``.

    Re-runs are no-ops once every row has a source. Returns counts by outcome.
    """
    from bisect import bisect_right
    from datetime import timedelta

    from ingestors.moneyline_guard import (
        ML_FLAG_FLIP_REFERENCE,
        ML_FLAG_POST_TIP,
        ML_SOURCE_LEGACY,
        ML_SOURCE_LEGACY_FINAL_BACKFILL,
        detect_flipped_books,
        home_novig_prob_pct,
    )

    def _p(ts: str) -> datetime | None:
        try:
            dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        except ValueError:
            return None
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)

    counts: dict[str, object] = {"checked": 0, "post_tip": 0, "flip_vs_reference": 0, "legacy_final_backfill": 0}
    by_group: dict[str, int] = {}
    closings_hidden: dict[str, int] = {}
    game_ids = [
        r[0]
        for r in conn.execute("SELECT DISTINCT game_id FROM moneyline_odds WHERE source IS NULL").fetchall()
    ]
    if not game_ids:
        return counts
    max_age = timedelta(hours=max_ref_age_hours)
    for gid in game_ids:
        g = conn.execute("SELECT commence_time, sport FROM games WHERE game_id = ?", (gid,)).fetchone()
        commence = _p(g[0]) if g and g[0] else None
        sport = str(g[1]) if g and g[1] else "?"
        rows = conn.execute(
            """
            SELECT id, timestamp, bookmaker, home_odds, away_odds, source, quality_flag, is_closing
            FROM moneyline_odds WHERE game_id = ?
            ORDER BY timestamp ASC, id ASC
            """,
            (gid,),
        ).fetchall()
        parsed = [(r, _p(r[1])) for r in rows]
        # per-book chronological series of clean, priced, non-opening-only rows for as-of lookups
        series: dict[str, list[tuple[datetime, float]]] = {}
        for r, dt in parsed:
            if dt is None or r[6] is not None:
                continue
            p = home_novig_prob_pct(r[3], r[4])
            if p is None:
                continue
            series.setdefault(str(r[2]), []).append((dt, p))

        keys = {b: [dt for dt, _ in pts] for b, pts in series.items()}

        def _asof(book: str, at: datetime) -> tuple[float, float] | None:
            i = bisect_right(keys.get(book, []), at) - 1
            if i < 0:
                return None
            dt, p = series[book][i]
            return None if (at - dt) > max_age else (p, (at - dt).total_seconds() / 3600.0)

        for r, dt in parsed:
            if r[5] is not None:
                continue
            counts["checked"] += 1  # type: ignore[operator]
            row_id, ts, book = r[0], r[1], str(r[2])
            flag = None
            source = ML_SOURCE_LEGACY
            if commence is not None and dt is not None:
                if dt > commence:
                    flag = ML_FLAG_POST_TIP
                elif dt == commence - timedelta(minutes=3):
                    source = ML_SOURCE_LEGACY_FINAL_BACKFILL
            if flag is None and dt is not None:
                p_book = home_novig_prob_pct(r[3], r[4])
                if p_book is not None:
                    ctx = {b: v for b in series if b != book and (v := _asof(b, dt)) is not None}
                    snapshot = {b: v[0] for b, v in ctx.items()}
                    snapshot[book] = p_book
                    if book in detect_flipped_books(snapshot, ref_age_hours={b: v[1] for b, v in ctx.items()}):
                        flag = ML_FLAG_FLIP_REFERENCE
            if flag == ML_FLAG_POST_TIP:
                counts["post_tip"] += 1  # type: ignore[operator]
            elif flag == ML_FLAG_FLIP_REFERENCE:
                counts["flip_vs_reference"] += 1  # type: ignore[operator]
            if source == ML_SOURCE_LEGACY_FINAL_BACKFILL:
                counts["legacy_final_backfill"] += 1  # type: ignore[operator]
            if flag is not None:
                key = f"{flag}|{sport}|{book}|{'pre_tip' if commence is None or (dt is not None and dt <= commence) else 'post_tip'}"
                by_group[key] = by_group.get(key, 0) + 1
                if int(r[7] or 0) == 1:
                    ck = f"{flag}|{sport}|{book}"
                    closings_hidden[ck] = closings_hidden.get(ck, 0) + 1
            conn.execute(
                "UPDATE moneyline_odds SET source = ?, quality_flag = COALESCE(quality_flag, ?) WHERE id = ?",
                (source, flag, row_id),
            )
    counts["by_flag_sport_book_timing"] = dict(sorted(by_group.items()))
    counts["closings_hidden_by_flag_sport_book"] = dict(sorted(closings_hidden.items()))
    counts["clv_impact"] = moneyline_closing_clv_impact(conn)
    created = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO data_quality_reports (created_at, kind, report_json) VALUES (?, 'moneyline_legacy_flags', ?)",
        (created, json.dumps(counts, sort_keys=True)),
    )
    logger.info("Moneyline legacy quality marking: %s", json.dumps(counts, sort_keys=True))
    return counts


def repair_moneyline_flip_flags_v2(conn: sqlite3.Connection, max_ref_age_hours: float = 6.0) -> dict[str, object] | None:
    """
    One-time repair (2026-12-19) of ``flip_vs_reference`` marks written with rule v1, whose consensus
    reference was the median of the other books: with only consensus + a flipped BetMGM + one stale honest
    book that median was half-flipped, and 19 honest NHL consensus rows were marked (e.g. nhl_an_293823
    2026-12-12T15:51Z consensus −265/+217). Every flagged row is re-evaluated with rule v2
    (``ingestors.moneyline_guard.detect_flipped_books``) on the as-of snapshot of all books at that time
    (post-tip rows excluded); rows v2 does not flag get ``quality_flag = NULL`` back. Nothing is added or
    deleted. If an un-flagged row was a closing, the closing ``finalize_closing_lines`` re-assigned for that
    game/book (an earlier clean row) goes back to ``is_closing = 0``, restoring the original closing.
    Runs once (marker: a ``data_quality_reports`` row of kind ``moneyline_flags_v2_repair``).
    """
    from bisect import bisect_right
    from datetime import timedelta

    from ingestors.moneyline_guard import ML_FLAG_FLIP_REFERENCE, detect_flipped_books, home_novig_prob_pct

    if conn.execute(
        "SELECT 1 FROM data_quality_reports WHERE kind = 'moneyline_flags_v2_repair' LIMIT 1"
    ).fetchone():
        return None

    def _p(ts: str) -> datetime | None:
        try:
            dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        except ValueError:
            return None
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)

    max_age = timedelta(hours=max_ref_age_hours)
    report: dict[str, object] = {"reviewed": 0, "kept": 0, "unflagged": 0}
    kept_by: dict[str, int] = {}
    unflagged_by: dict[str, int] = {}
    closings_restored: dict[str, int] = {}
    details: list[dict[str, object]] = []
    gids = [
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT game_id FROM moneyline_odds WHERE quality_flag = ?", (ML_FLAG_FLIP_REFERENCE,)
        ).fetchall()
    ]
    for gid in gids:
        g = conn.execute("SELECT commence_time, sport FROM games WHERE game_id = ?", (gid,)).fetchone()
        commence = _p(g[0]) if g and g[0] else None
        sport = str(g[1]) if g and g[1] else "?"
        rows = conn.execute(
            """
            SELECT id, timestamp, bookmaker, home_odds, away_odds, quality_flag, is_closing
            FROM moneyline_odds WHERE game_id = ? AND (quality_flag IS NULL OR quality_flag = ?)
            ORDER BY timestamp ASC, id ASC
            """,
            (gid, ML_FLAG_FLIP_REFERENCE),
        ).fetchall()
        series: dict[str, list[tuple[datetime, float, str]]] = {}
        for r in rows:
            dt = _p(r[1])
            p = home_novig_prob_pct(r[3], r[4])
            if dt is None or p is None or (commence is not None and dt > commence):
                continue
            series.setdefault(str(r[2]), []).append((dt, p, f"{r[3]:+.0f}/{r[4]:+.0f}"))
        keys = {b: [x[0] for x in pts] for b, pts in series.items()}

        def _asof(book: str, at: datetime) -> tuple[float, str, str] | None:
            i = bisect_right(keys.get(book, []), at) - 1
            if i < 0:
                return None
            dt, p, txt = series[book][i]
            return None if (at - dt) > max_age else (p, txt, dt.isoformat())

        for r in rows:
            if r[5] != ML_FLAG_FLIP_REFERENCE:
                continue
            dt = _p(r[1])
            p_book = home_novig_prob_pct(r[3], r[4])
            book = str(r[2])
            if dt is None or p_book is None:
                continue
            report["reviewed"] += 1  # type: ignore[operator]
            ctx = {b: v for b in series if b != book and (v := _asof(b, dt)) is not None}
            snapshot = {b: v[0] for b, v in ctx.items()}
            snapshot[book] = p_book
            key = f"{sport}|{book}"
            if book in detect_flipped_books(snapshot):
                report["kept"] += 1  # type: ignore[operator]
                kept_by[key] = kept_by.get(key, 0) + 1
                if book != "betmgm":
                    details.append({"decision": "kept", "game_id": gid, "timestamp": r[1], "book": book,
                                    "odds": f"{r[3]:+.0f}/{r[4]:+.0f}",
                                    "asof": {b: [v[1], v[2]] for b, v in sorted(ctx.items())}})
                continue
            report["unflagged"] += 1  # type: ignore[operator]
            unflagged_by[key] = unflagged_by.get(key, 0) + 1
            conn.execute("UPDATE moneyline_odds SET quality_flag = NULL WHERE id = ?", (r[0],))
            if int(r[6] or 0) == 1:
                cur = conn.execute(
                    """
                    UPDATE moneyline_odds SET is_closing = 0
                    WHERE game_id = ? AND bookmaker = ? AND is_closing = 1 AND quality_flag IS NULL
                      AND id <> ? AND timestamp < ?
                    """,
                    (gid, book, r[0], r[1]),
                )
                if cur.rowcount:
                    closings_restored[key] = closings_restored.get(key, 0) + int(cur.rowcount)
            if book != "betmgm" or len(details) < 60:
                details.append({"decision": "unflagged", "game_id": gid, "timestamp": r[1], "book": book,
                                "odds": f"{r[3]:+.0f}/{r[4]:+.0f}", "was_closing": int(r[6] or 0),
                                "asof": {b: [v[1], v[2]] for b, v in sorted(ctx.items())}})
    report["kept_by_sport_book"] = dict(sorted(kept_by.items()))
    report["unflagged_by_sport_book"] = dict(sorted(unflagged_by.items()))
    report["closings_restored_by_sport_book"] = dict(sorted(closings_restored.items()))
    report["clv_impact_after"] = moneyline_closing_clv_impact(conn)
    report["details"] = details
    conn.execute(
        "INSERT INTO data_quality_reports (created_at, kind, report_json) VALUES (?, 'moneyline_flags_v2_repair', ?)",
        (datetime.now(timezone.utc).isoformat(), json.dumps(report, sort_keys=True)),
    )
    logger.info("Moneyline flip flags v2 repair: %s", json.dumps(report, sort_keys=True))
    return report


# Rows confirmed as false positives by manual review (game_id, bookmaker, timestamp prefix, home, away).
MONEYLINE_FLAG_REVIEW_UNFLAG_2026_12_19: tuple[tuple[str, str, str, float, float], ...] = (
    # Consensus moved across pick'em (+105/−125) while the other books' last quotes were 3.5–5.6 h old;
    # 4 h later every book was at +110/+116 (Muse, 2026-12-19). BetRivers nhl_an_293706, Caesars
    # nhl_an_293709 and FanDuel nhl_an_293831 (stale +105 opener seeded at −122) stay flagged.
    ("nhl_an_293728", "consensus", "2026-11-29T13:10", 105.0, -125.0),
)


def apply_moneyline_flag_review_2026_12_19(conn: sqlite3.Connection) -> dict[str, object] | None:
    """
    One-time manual-review un-flag of the ``flip_vs_reference`` rows listed in
    ``MONEYLINE_FLAG_REVIEW_UNFLAG_2026_12_19`` (only those; nothing else is touched or deleted). If the row
    was a closing, the closing ``finalize_closing_lines`` re-assigned for that game/book goes back to
    ``is_closing = 0``. Runs once (marker: report kind ``moneyline_flag_review_2026_12_19``).
    """
    from ingestors.moneyline_guard import ML_FLAG_FLIP_REFERENCE

    if conn.execute(
        "SELECT 1 FROM data_quality_reports WHERE kind = 'moneyline_flag_review_2026_12_19' LIMIT 1"
    ).fetchone():
        return None
    unflagged: list[dict[str, object]] = []
    for gid, book, ts_prefix, home, away in MONEYLINE_FLAG_REVIEW_UNFLAG_2026_12_19:
        rows = conn.execute(
            """
            SELECT id, timestamp, is_closing FROM moneyline_odds
            WHERE game_id = ? AND bookmaker = ? AND quality_flag = ? AND substr(timestamp, 1, 16) = ?
              AND home_odds = ? AND away_odds = ?
            """,
            (gid, book, ML_FLAG_FLIP_REFERENCE, ts_prefix, home, away),
        ).fetchall()
        for row_id, ts, is_closing in rows:
            conn.execute("UPDATE moneyline_odds SET quality_flag = NULL WHERE id = ?", (row_id,))
            restored = 0
            if int(is_closing or 0) == 1:
                restored = int(
                    conn.execute(
                        """
                        UPDATE moneyline_odds SET is_closing = 0
                        WHERE game_id = ? AND bookmaker = ? AND is_closing = 1 AND quality_flag IS NULL
                          AND id <> ? AND timestamp < ?
                        """,
                        (gid, book, row_id, ts),
                    ).rowcount
                )
            unflagged.append({"id": row_id, "game_id": gid, "book": book, "timestamp": ts,
                              "was_closing": int(is_closing or 0), "closings_restored": restored})
    report: dict[str, object] = {
        "targets": len(MONEYLINE_FLAG_REVIEW_UNFLAG_2026_12_19),
        "unflagged": unflagged,
        "clv_impact_after": moneyline_closing_clv_impact(conn),
    }
    conn.execute(
        "INSERT INTO data_quality_reports (created_at, kind, report_json) "
        "VALUES (?, 'moneyline_flag_review_2026_12_19', ?)",
        (datetime.now(timezone.utc).isoformat(), json.dumps(report, sort_keys=True)),
    )
    logger.info("Moneyline flag manual review 2026-12-19: %s", json.dumps(report, sort_keys=True))
    return report


# NHL signals emitted while api.nhle.com rejected our skater-usage query (AGENTS.md, NHL Stats REST Query Shape): skater
# injuries used the flat positional fallback. The window ends when the first sync with the fix started.
NHL_INJURY_FALLBACK_FLAG = "nhl_injury_usage_fallback"
NHL_INJURY_FALLBACK_SIGNAL_IDS: tuple[int, ...] = (381, 382, 392, 393, 399, 401, 405, 420, 421, 422)
NHL_INJURY_FALLBACK_WINDOW = ("2026-12-17T10:10:00", "2026-12-21T21:50:49")


def flag_nhl_injury_fallback_signals(conn: sqlite3.Connection) -> dict[str, object] | None:
    """
    Flag the audited signals_log rows in place (idempotent, nothing deleted or recomputed). A listed id is only
    flagged if it really is an NHL row emitted inside the window. NHL rows in the window that are not listed are
    reported, never flagged. Returns the stored report, or None when there was nothing left to flag.
    """
    in_window = conn.execute(
        """
        SELECT s.id, s.quality_flag FROM signals_log s
        JOIN games g ON g.game_id = s.game_id
        WHERE g.sport = 'NHL' AND s.timestamp >= ? AND s.timestamp < ?
        ORDER BY s.id
        """,
        NHL_INJURY_FALLBACK_WINDOW,
    ).fetchall()
    todo = [int(sid) for sid, flag in in_window if int(sid) in NHL_INJURY_FALLBACK_SIGNAL_IDS and flag is None]
    if not todo:
        return None
    conn.executemany(
        "UPDATE signals_log SET quality_flag = ? WHERE id = ?", [(NHL_INJURY_FALLBACK_FLAG, sid) for sid in todo]
    )
    report: dict[str, object] = {
        "flag": NHL_INJURY_FALLBACK_FLAG,
        "flagged_ids": todo,
        "listed_ids_not_found": sorted(set(NHL_INJURY_FALLBACK_SIGNAL_IDS) - {int(sid) for sid, _ in in_window}),
        "unlisted_nhl_ids_in_window": [
            int(sid) for sid, _ in in_window if int(sid) not in NHL_INJURY_FALLBACK_SIGNAL_IDS
        ],
    }
    conn.execute(
        "INSERT INTO data_quality_reports (created_at, kind, report_json) VALUES (?, 'nhl_injury_fallback_signals', ?)",
        (datetime.now(timezone.utc).isoformat(), json.dumps(report, sort_keys=True)),
    )
    logger.info("NHL injury-fallback signals flagged: %s", json.dumps(report, sort_keys=True))
    return report


def moneyline_closing_clv_impact(conn: sqlite3.Connection) -> dict[str, object]:
    """
    For every graded Moneyline row (signals_log with clv_points, model_predictions_log with closing_line),
    compare the closing no-vig home prob the CLV readers pick (first book of the CLV priority with an
    ``is_closing = 1`` row) with and without excluding flagged rows. Stored CLV is never rewritten by the
    marking (only pending rows are graded); this measures what would differ if those rows were recomputed.
    """
    from ingestors.moneyline_guard import home_novig_prob_pct

    priority = ("pinnacle", "circa", "consensus", "draftkings", "fanduel")

    def _closing(gid: str, clean: bool) -> float | None:
        extra = " AND quality_flag IS NULL" if clean else ""
        for book in priority:
            row = conn.execute(
                f"""
                SELECT home_odds, away_odds FROM moneyline_odds
                WHERE game_id = ? AND bookmaker = ? AND is_closing = 1
                  AND home_odds IS NOT NULL AND away_odds IS NOT NULL{extra}
                ORDER BY timestamp DESC, id DESC LIMIT 1
                """,
                (gid, book),
            ).fetchone()
            if row:
                return home_novig_prob_pct(row[0], row[1])
        return None

    out: dict[str, object] = {}
    for table, cond in (
        ("signals_log", "market = 'moneyline' AND clv_points IS NOT NULL"),
        ("model_predictions_log", "market = 'moneyline' AND closing_line IS NOT NULL"),
    ):
        try:
            gids = [r[0] for r in conn.execute(f"SELECT game_id FROM {table} WHERE {cond}").fetchall()]
        except sqlite3.OperationalError:
            continue
        cache: dict[str, tuple[float | None, float | None]] = {}
        diffs: list[float] = []
        lost = 0
        for gid in gids:
            if gid not in cache:
                cache[gid] = (_closing(gid, False), _closing(gid, True))
            old, new = cache[gid]
            if old is None:
                continue
            if new is None:
                lost += 1
            elif abs(new - old) > 1e-9:
                diffs.append(abs(new - old))
        out[table] = {
            "n_graded": len(gids),
            "n_closing_changed": len(diffs),
            "n_closing_lost": lost,
            "max_abs_pp": round(max(diffs), 3) if diffs else 0.0,
            "mean_abs_pp": round(sum(diffs) / len(diffs), 3) if diffs else 0.0,
        }
    return out


def init_db(db_path: Path | None = None) -> dict[str, object]:
    """Initialize database file in WAL mode and create all tables and indexes."""
    target = Path(db_path or settings.db_path)
    with db_session(db_path=target, read_only=False) as conn:
        conn.executescript(SCHEMA_SQL)
        # Lightweight migrations for existing DBs
        _migrate_market_check_constraints(conn)
        _migrate_sport_and_market_constraints(conn)
        game_cols = {row[1] for row in conn.execute("PRAGMA table_info(games);").fetchall()}
        if "home_score_1h" not in game_cols:
            conn.execute("ALTER TABLE games ADD COLUMN home_score_1h INTEGER;")
        if "away_score_1h" not in game_cols:
            conn.execute("ALTER TABLE games ADD COLUMN away_score_1h INTEGER;")
        if "is_neutral" not in game_cols:
            conn.execute("ALTER TABLE games ADD COLUMN is_neutral INTEGER NOT NULL DEFAULT 0 CHECK (is_neutral IN (0, 1));")
        if "is_indoor" not in game_cols:
            conn.execute("ALTER TABLE games ADD COLUMN is_indoor INTEGER NOT NULL DEFAULT 0 CHECK (is_indoor IN (0, 1));")
        if "weather_condition" not in game_cols:
            conn.execute("ALTER TABLE games ADD COLUMN weather_condition TEXT;")
        ml_cols = {row[1] for row in conn.execute("PRAGMA table_info(moneyline_odds);").fetchall()}
        if "is_closing" not in ml_cols:
            conn.execute("ALTER TABLE moneyline_odds ADD COLUMN is_closing INTEGER NOT NULL DEFAULT 0 CHECK (is_closing IN (0, 1));")
        if "source" not in ml_cols:
            conn.execute("ALTER TABLE moneyline_odds ADD COLUMN source TEXT;")
        if "quality_flag" not in ml_cols:
            conn.execute("ALTER TABLE moneyline_odds ADD COLUMN quality_flag TEXT;")
        flag_legacy_moneyline_rows(conn)
        repair_moneyline_flip_flags_v2(conn)
        apply_moneyline_flag_review_2026_12_19(conn)
        sig_cols = {row[1] for row in conn.execute("PRAGMA table_info(signals_log);").fetchall()}
        if "market" not in sig_cols:
            conn.execute("ALTER TABLE signals_log ADD COLUMN market TEXT NOT NULL DEFAULT 'spreads';")
        for col_name, col_def in (
            ("side_odds", "REAL"),
            ("opp_odds", "REAL"),
            ("taken_novig_prob", "REAL"),
            ("closing_novig_prob", "REAL"),
            ("clv_method", "TEXT"),
            # Set at emission (engine/model_versions.py). Rows logged before the column stay NULL: never backfilled
            ("model_version", "TEXT"),
            # Known-degraded input at emission (NULL = clean); rows stay in every report, only gates' clean counts skip them
            ("quality_flag", "TEXT"),
        ):
            if col_name not in sig_cols:
                conn.execute(f"ALTER TABLE signals_log ADD COLUMN {col_name} {col_def};")
        flag_nhl_injury_fallback_signals(conn)
        ts_cols = {row[1] for row in conn.execute("PRAGMA table_info(team_stats);").fetchall()}
        if "power_rating" not in ts_cols:
            # NFL points-ridge spread rating (engine/ridge_ratings.py:solve_nfl_points_ratings); NULL elsewhere
            conn.execute("ALTER TABLE team_stats ADD COLUMN power_rating REAL;")
        for new_col in ("total_off_rating", "total_def_rating", "total_hfa_term"):
            # NFL totals ridge (engine/ridge_ratings.py:nfl_total_team_ratings); NULL elsewhere
            if new_col not in ts_cols:
                conn.execute(f"ALTER TABLE team_stats ADD COLUMN {new_col} REAL;")
        hp_cols = {row[1] for row in conn.execute("PRAGMA table_info(team_half_profiles);").fetchall()}
        for new_col in ("off_sr", "def_sr", "off_explosive", "def_explosive", "rz_td_rate", "def_rz_td_rate"):
            if new_col not in hp_cols:
                conn.execute(f"ALTER TABLE team_half_profiles ADD COLUMN {new_col} REAL;")
        pred_cols = {row[1] for row in conn.execute("PRAGMA table_info(model_predictions_log);").fetchall()}
        if "raw_inputs_json" not in pred_cols:
            conn.execute("ALTER TABLE model_predictions_log ADD COLUMN raw_inputs_json TEXT;")
        if "clv_method" not in pred_cols:
            conn.execute("ALTER TABLE model_predictions_log ADD COLUMN clv_method TEXT;")
        if "model_version" not in pred_cols:
            # Set at logging time like signals_log.model_version. Rows closed before the column stay NULL (unknown)
            conn.execute("ALTER TABLE model_predictions_log ADD COLUMN model_version TEXT;")
        # T3 (OT/48 SOS totals ridge): overtime periods per ESPN final (NULL = unknown -> f = 1) and a per-date flag
        # so each pre-T3 date is re-fetched once for the n_ot backfill. Idempotent, no row is deleted.
        ngr_cols = {row[1] for row in conn.execute("PRAGMA table_info(nba_game_results);").fetchall()}
        if "n_ot" not in ngr_cols:
            conn.execute("ALTER TABLE nba_game_results ADD COLUMN n_ot INTEGER;")
        nba_log_cols = {row[1] for row in conn.execute("PRAGMA table_info(nba_results_fetch_log);").fetchall()}
        if "n_ot_checked" not in nba_log_cols:
            conn.execute("ALTER TABLE nba_results_fetch_log ADD COLUMN n_ot_checked INTEGER NOT NULL DEFAULT 0;")
        inj_cols = {row[1] for row in conn.execute("PRAGMA table_info(team_injuries);").fetchall()}
        if "impact_def" not in inj_cols:
            # NBA defensive part of impact_points (offense/defense totals drag split); NULL = legacy single drag
            conn.execute("ALTER TABLE team_injuries ADD COLUMN impact_def REAL;")
        snap_cols = {row[1] for row in conn.execute("PRAGMA table_info(nba_injury_snapshots);").fetchall()}
        for col_name, col_def in (
            ("source", "TEXT NOT NULL DEFAULT 'espn'"),
            ("report_time", "TEXT"),
            ("reason", "TEXT"),
            ("espn_athlete_id", "TEXT"),
            ("position", "TEXT"),
            ("short_comment", "TEXT"),
            ("reported_at", "TEXT"),
            ("report_age_days", "REAL"),
            ("game_id", "TEXT"),
            ("commence_time", "TEXT"),
            ("min", "REAL"),
            ("pts", "REAL"),
            ("gmsc", "REAL"),
            ("off_share", "REAL"),
            ("player_gp", "REAL"),
            ("team_gp", "REAL"),
            ("league_gp", "REAL"),
            ("l10_played", "INTEGER"),
            ("l10_games", "INTEGER"),
            ("l10_source", "TEXT"),
            ("explicit_out", "INTEGER NOT NULL DEFAULT 0 CHECK (explicit_out IN (0, 1))"),
            ("explicit_questionable", "INTEGER NOT NULL DEFAULT 0 CHECK (explicit_questionable IN (0, 1))"),
            ("is_ongoing_absence", "INTEGER NOT NULL DEFAULT 0 CHECK (is_ongoing_absence IN (0, 1))"),
            ("in_usage", "INTEGER NOT NULL DEFAULT 0 CHECK (in_usage IN (0, 1))"),
            ("impact_points", "REAL NOT NULL DEFAULT 0.0"),
            ("model_version", "TEXT NOT NULL DEFAULT ''"),
        ):
            if col_name not in snap_cols:
                conn.execute(f"ALTER TABLE nba_injury_snapshots ADD COLUMN {col_name} {col_def};")
        _migrate_nba_injury_snapshots_unique_source(conn)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_nba_injury_snapshots_date_team ON nba_injury_snapshots (snapshot_date_et, team);"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_nba_injury_snapshots_game ON nba_injury_snapshots (game_id);"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_splits_game_market_ts ON public_splits (game_id, market, timestamp DESC);"
        )
        # Every public_splits query filters (game_id, market): idx_splits_game_market_ts covers them all, so the
        # (game_id, timestamp) index only cost space in the KV-synced DB.
        conn.execute("DROP INDEX IF EXISTS idx_splits_game_ts;")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_signals_game_market_ts ON signals_log (game_id, market, timestamp DESC);"
        )
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
            ).fetchall()
        ]
        indexes = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
            ).fetchall()
        ]
    return {
        "db_path": str(target),
        "journal_mode": journal_mode,
        "tables": tables,
        "indexes": indexes,
    }


if __name__ == "__main__":
    info = init_db()
    print(f"[DB INIT OK] Path: {info['db_path']}")
    print(f"Journal mode: {info['journal_mode']}")
    print(f"Tables ({len(info['tables'])}): {', '.join(info['tables'])}")
    print(f"Indexes ({len(info['indexes'])}): {', '.join(info['indexes'])}")
