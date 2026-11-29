"""Configuration settings, thresholds, API keys, and scheduler intervals."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _resolve_db_path() -> Path:
    raw = os.getenv("DB_PATH", "data/sports_mvp.db")
    path = Path(raw)
    if not path.is_absolute():
        path = BASE_DIR / path
    return path


@dataclass(frozen=True)
class Settings:
    # Paths
    base_dir: Path = BASE_DIR
    db_path: Path = field(default_factory=_resolve_db_path)
    reports_dir: Path = BASE_DIR / "reports"

    # External APIs & Alerts
    odds_api_key: str = os.getenv("ODDS_API_KEY", "")
    odds_api_base_url: str = "https://api.the-odds-api.com/v4"
    telegram_bot_token: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
    telegram_chat_id: str = os.getenv("TELEGRAM_CHAT_ID", "")

    # Sports & Bookmakers
    odds_api_sport_keys: dict[str, str] = field(
        default_factory=lambda: {
            "NFL": "americanfootball_nfl",
            "NBA": "basketball_nba",
            "NHL": "icehockey_nhl",
        }
    )
    odds_regions: str = "us,eu"
    odds_bookmakers: tuple[str, ...] = ("pinnacle", "circa", "consensus", "draftkings", "fanduel")
    sharp_bookmakers: tuple[str, ...] = ("pinnacle", "circa", "consensus")
    odds_markets: tuple[str, ...] = ("spreads", "totals")

    # Model Parameters (Fair Line)
    # Empirically calibrated NBA HCA (+1.683 across 2024-27 regular season, n=2,730)
    nba_home_court_advantage: float = 1.7
    nba_b2b_penalty: float = 1.5
    nfl_avg_plays_per_game: float = 65.0
    nfl_home_field_advantage: float = 1.8
    nfl_recent_weight: float = 0.60
    nfl_season_weight: float = 0.40
    nfl_recent_games: int = 4
    nba_recent_weight: float = 0.60
    nba_season_weight: float = 0.40
    nba_recent_games: int = 10
    # Empirically calibrated NHL params (walk-forward 2021-2024 -> 2025-2026 OOS)
    nhl_home_ice_advantage: float = 0.22
    nhl_b2b_penalty: float = 0.24  # Total B2B penalty (fatigue + typical backup goalie)
    nhl_b2b_skater_only_penalty: float = 0.12  # Used when confirmed starting goalie GSAx is applied explicitly
    nhl_b2b_travel_penalty: float = 0.0  # Disabled (OOS 2021-26: home-city TZ delta had 100% North American false positives)
    nhl_recent_weight: float = 0.15
    nhl_season_weight: float = 0.85
    nhl_recent_games: int = 10
    nhl_xg_weight: float = 0.50

    # Market Signal Thresholds (Balanced Profile)
    rlm_public_max_pct: float = float(os.getenv("RLM_PUBLIC_MAX_PCT", "45.0"))
    rlm_total_public_max_pct: float = float(os.getenv("RLM_TOTAL_PUBLIC_MAX_PCT", "40.0"))
    rlm_nfl_min_move: float = 1.0
    rlm_nba_min_move: float = 1.0
    rlm_nhl_total_min_move: float = 0.5
    rlm_nhl_prob_min_move: float = 3.5  # Implied no-vig prob shift (%) for NHL Puck Line & ML
    rlm_ml_prob_min_move: float = 3.5  # Implied no-vig prob shift (%) for ML across NFL/NBA/NHL
    rlm_nfl_total_min_move: float = 1.5
    rlm_nba_total_min_move: float = 1.5
    rlm_nfl_1h_min_move: float = 0.5
    rlm_nba_1h_min_move: float = 0.5
    rlm_nfl_1h_total_min_move: float = 1.0
    rlm_nba_1h_total_min_move: float = 1.0
    nfl_key_numbers: tuple[float, ...] = (3.0, 7.0)
    nfl_1h_key_numbers: tuple[float, ...] = (3.0,)
    sharp_money_diff_min_pct: float = float(os.getenv("SHARP_MONEY_DIFF_MIN_PCT", "10.0"))
    sharp_money_min_pct: float = float(os.getenv("SHARP_MONEY_MIN_PCT", "55.0"))
    sharp_tickets_max_pct: float = float(os.getenv("SHARP_TICKETS_MAX_PCT", "50.0"))

    # Anti-Noise Filter (NBA Injury Shock)
    nba_injury_shock_points: float = float(os.getenv("NBA_INJURY_SHOCK_POINTS", "2.5"))
    nba_total_injury_shock_points: float = 3.5
    nba_1h_injury_shock_points: float = 1.5
    nba_1h_total_injury_shock_points: float = 2.0
    nba_injury_shock_minutes: int = int(os.getenv("NBA_INJURY_SHOCK_MINUTES", "15"))

    # Evaluator Thresholds & Staking
    nfl_edge_threshold: float = float(os.getenv("NFL_EDGE_THRESHOLD", "1.5"))
    nba_edge_threshold: float = float(os.getenv("NBA_EDGE_THRESHOLD", "2.0"))
    # NBA stats-only Tier 2 threshold (>= model RMSE vs close to avoid Early-Season false positives)
    nba_tier2_edge_threshold: float = float(os.getenv("NBA_TIER2_EDGE_THRESHOLD", "4.0"))
    nhl_puckline_edge_prob_threshold: float = float(os.getenv("NHL_PUCKLINE_EDGE_PROB_THRESHOLD", "3.0"))
    nhl_total_edge_threshold: float = float(os.getenv("NHL_TOTAL_EDGE_THRESHOLD", "0.35"))
    ml_edge_prob_threshold: float = float(os.getenv("ML_EDGE_PROB_THRESHOLD", "3.0"))
    nfl_total_edge_threshold: float = float(os.getenv("NFL_TOTAL_EDGE_THRESHOLD", "2.0"))
    nba_total_edge_threshold: float = float(os.getenv("NBA_TOTAL_EDGE_THRESHOLD", "3.0"))
    nfl_1h_edge_threshold: float = float(os.getenv("NFL_1H_EDGE_THRESHOLD", "1.0"))
    nba_1h_edge_threshold: float = float(os.getenv("NBA_1H_EDGE_THRESHOLD", "1.5"))
    nfl_1h_total_edge_threshold: float = float(os.getenv("NFL_1H_TOTAL_EDGE_THRESHOLD", "1.5"))
    nba_1h_total_edge_threshold: float = float(os.getenv("NBA_1H_TOTAL_EDGE_THRESHOLD", "2.0"))
    tier1_stake_units: float = 1.0
    tier2_stake_units: float = 0.5
    tier2_edge_multiplier: float = 1.5

    # Closing Line Window (minutes before commence_time)
    closing_window_minutes: int = 10

    # Scheduler Intervals (minutes)
    nba_gameday_interval_min: int = 30
    nba_final_hour_interval_min: int = 5
    nhl_gameday_interval_min: int = 30
    nhl_final_hour_interval_min: int = 5
    nfl_weekday_interval_min: int = 180
    nfl_sunday_pre_kickoff_interval_min: int = 15

    # API & CORS
    api_host: str = os.getenv("API_HOST", "127.0.0.1")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            o.strip()
            for o in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
            if o.strip()
        )
    )


settings = Settings()
