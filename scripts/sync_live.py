"""Full real-world live sync: 2026 NFL EPA, 2026-27 NBA stats/B2B, official schedules, live odds & splits, and real CLV audit."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from config.settings import settings
from db.database import init_db
from engine.evaluator import run_signal_evaluation
from ingestors.game_context import sync_game_context
from ingestors.injuries import ingest_injuries
from ingestors.odds_api import fetch_action_network_live_schedule_and_odds, fetch_and_store_odds
from ingestors.splits_scraper import scrape_public_splits
from ingestors.stats_nba import ingest_nba_stats
from ingestors.stats_nfl import ingest_nfl_stats
from ingestors.stats_nhl import fetch_nhl_confirmed_goalies, ingest_nhl_stats
from validation.clv_tracker import export_weekly_clv_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("sports_mvp.sync_live")


def _backfill_recent_completed_games(db_path: Path, nba_days_back: int = 5) -> int:
    """
    Refresh recent completed NBA & NHL slates so final scores and closing lines are recorded
    for genuinely pre-game signals in signals_log. Never generates retroactive post-game signals
    (which would introduce look-ahead bias from post-game team_stats / injuries).
    """
    et_today = datetime.now(ZoneInfo("America/New_York")).date()
    refreshed = 0
    for offset in range(1, nba_days_back + 1):
        d_str = (et_today - timedelta(days=offset)).strftime("%Y%m%d")
        for sp_bf in ("NBA", "NHL"):
            try:
                refreshed += fetch_action_network_live_schedule_and_odds(sp_bf, date_str=d_str, db_path=db_path)
            except Exception as exc:
                logger.warning("Could not refresh %s scores/closing lines for %s: %s", sp_bf, d_str, exc)
    return refreshed


def run_live_sync(db_path: Path | None = None, reset: bool = True) -> None:
    target = Path(db_path or settings.db_path)
    if reset and target.exists():
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{target}{suffix}")
            if p.exists():
                p.unlink()

    init_db(db_path=target)

    logger.info("1/5 Ingesting REAL 2026 NFL play-by-play EPA/play stats...")
    nfl_n = ingest_nfl_stats(db_path=target)
    logger.info("    -> %d NFL teams loaded.", nfl_n)

    logger.info("2/7 Ingesting REAL 2026-27 NBA Advanced NetRtg/Pace/B2B stats...")
    nba_n = ingest_nba_stats(db_path=target)
    logger.info("    -> %d NBA teams loaded.", nba_n)

    logger.info("3/7 Ingesting REAL 2026-27 NHL xG/SOS/Goalie GSAx stats...")
    nhl_n = ingest_nhl_stats(db_path=target)
    logger.info("    -> %d NHL teams loaded.", nhl_n)

    logger.info("4/7 Ingesting REAL live NFL, NBA & NHL injury reports...")
    inj_counts = ingest_injuries(db_path=target)
    logger.info("    -> Injuries loaded: %s", inj_counts)

    logger.info("5/7 Syncing REAL official NFL, NBA & NHL schedules + live odds...")
    fetch_and_store_odds("NFL", db_path=target)
    fetch_and_store_odds("NBA", db_path=target)
    fetch_and_store_odds("NHL", db_path=target)
    fetch_nhl_confirmed_goalies(db_path=target)
    sync_game_context(db_path=target)

    logger.info("6/7 Scraping REAL public betting splits (%% Bets & %% Money)...")
    scrape_public_splits("NFL", db_path=target)
    scrape_public_splits("NBA", db_path=target)
    scrape_public_splits("NHL", db_path=target)

    logger.info("5/5 Evaluating live signals & auditing recent real completed games for CLV...")
    from validation.calibration import log_active_model_predictions

    active_sigs = run_signal_evaluation(send_alerts=False, db_path=target)
    logger.info("    -> %d active live signals logged.", len(active_sigs))
    preds_logged = log_active_model_predictions(db_path=target)
    logger.info("    -> %d total pre-game predictions (PICK/MAYBE/SKIP) logged.", preds_logged)

    hist_sigs = _backfill_recent_completed_games(db_path=target, nba_days_back=3)
    logger.info("    -> %d real recent completed games added to CLV audit.", hist_sigs)

    export_weekly_clv_report(db_path=target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sync real live NFL & NBA schedules, stats, odds, splits, and CLV")
    parser.add_argument("--no-reset", action="store_true", help="Keep existing DB rows instead of resetting")
    args = parser.parse_args()
    run_live_sync(reset=not args.no_reset)
