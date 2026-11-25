"""SQLite database management in WAL mode with full time-series schema and indexes."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from config.settings import settings

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS games (
    game_id TEXT PRIMARY KEY,
    sport TEXT NOT NULL CHECK (sport IN ('NFL', 'NBA')),
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    commence_time TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'scheduled' CHECK (status IN ('scheduled', 'live', 'final')),
    home_score INTEGER,
    away_score INTEGER,
    is_neutral INTEGER NOT NULL DEFAULT 0 CHECK (is_neutral IN (0, 1)),
    is_indoor INTEGER NOT NULL DEFAULT 0 CHECK (is_indoor IN (0, 1)),
    weather_condition TEXT
);

CREATE TABLE IF NOT EXISTS odds_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    bookmaker TEXT NOT NULL,
    market TEXT NOT NULL CHECK (market IN ('spreads', 'totals')),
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
    market TEXT NOT NULL DEFAULT 'spreads' CHECK (market IN ('spreads', 'totals')),
    home_bets_pct REAL,
    away_bets_pct REAL,
    home_money_pct REAL,
    away_money_pct REAL,
    FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS team_stats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sport TEXT NOT NULL CHECK (sport IN ('NFL', 'NBA')),
    team TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    off_metric REAL NOT NULL,
    def_metric REAL NOT NULL,
    pace_or_tempo REAL,
    rest_days INTEGER DEFAULT 2,
    injury_flag INTEGER NOT NULL DEFAULT 0 CHECK (injury_flag IN (0, 1)),
    net_metric REAL,
    success_rate REAL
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
    FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS team_injuries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sport TEXT NOT NULL CHECK (sport IN ('NFL', 'NBA')),
    team TEXT NOT NULL,
    player_name TEXT NOT NULL,
    position TEXT,
    status TEXT NOT NULL,
    injury_type TEXT,
    short_comment TEXT,
    reported_at TEXT,
    impact_points REAL NOT NULL DEFAULT 0.0,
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
    home_bets_pct REAL,
    away_bets_pct REAL,
    home_money_pct REAL,
    away_money_pct REAL,
    FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS team_defensive_context (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sport TEXT NOT NULL CHECK (sport IN ('NFL', 'NBA')),
    team TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('vulnerability', 'strength')),
    metric_key TEXT NOT NULL,
    rank INTEGER NOT NULL,
    value REAL NOT NULL,
    unit_label TEXT NOT NULL,
    label_es TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- Indexes for fast time-series and signal lookups
CREATE INDEX IF NOT EXISTS idx_team_def_ctx_sport_team
    ON team_defensive_context (sport, team, rank ASC);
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

CREATE INDEX IF NOT EXISTS idx_splits_game_ts
    ON public_splits (game_id, timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_team_stats_sport_team_updated
    ON team_stats (sport, team, updated_at DESC);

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


def init_db(db_path: Path | None = None) -> dict[str, object]:
    """Initialize database file in WAL mode and create all tables and indexes."""
    target = Path(db_path or settings.db_path)
    with db_session(db_path=target, read_only=False) as conn:
        conn.executescript(SCHEMA_SQL)
        # Lightweight migrations for existing DBs
        split_cols = {row[1] for row in conn.execute("PRAGMA table_info(public_splits);").fetchall()}
        if "market" not in split_cols:
            conn.execute(
                "ALTER TABLE public_splits ADD COLUMN market TEXT NOT NULL DEFAULT 'spreads' CHECK (market IN ('spreads', 'totals'));"
            )
        game_cols = {row[1] for row in conn.execute("PRAGMA table_info(games);").fetchall()}
        if "is_neutral" not in game_cols:
            conn.execute("ALTER TABLE games ADD COLUMN is_neutral INTEGER NOT NULL DEFAULT 0 CHECK (is_neutral IN (0, 1));")
        if "is_indoor" not in game_cols:
            conn.execute("ALTER TABLE games ADD COLUMN is_indoor INTEGER NOT NULL DEFAULT 0 CHECK (is_indoor IN (0, 1));")
        if "weather_condition" not in game_cols:
            conn.execute("ALTER TABLE games ADD COLUMN weather_condition TEXT;")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_splits_game_market_ts ON public_splits (game_id, market, timestamp DESC);"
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
