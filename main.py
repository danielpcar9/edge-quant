"""Master APScheduler orchestrator for NFL & NBA stats ingestion, odds snapshots, splits, signals, and CLV."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timedelta, timezone

from apscheduler.schedulers.blocking import BlockingScheduler

from config.settings import settings
from db.database import db_session, init_db
from engine.evaluator import run_signal_evaluation
from ingestors.defensive_context import ingest_defensive_context
from ingestors.game_context import sync_game_context
from ingestors.injuries import ingest_injuries
from ingestors.odds_api import fetch_and_store_odds, parse_utc
from ingestors.splits_scraper import scrape_public_splits
from ingestors.stats_nba import ingest_nba_stats
from ingestors.stats_nfl import ingest_nfl_stats
from ingestors.stats_nhl import fetch_nhl_confirmed_goalies, ingest_nhl_stats
from validation.clv_tracker import export_weekly_clv_report, update_clv_records

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("sports_mvp.scheduler")


def _has_upcoming_game_within(sport: str, minutes: int) -> bool:
    """Return True if any scheduled game for `sport` starts within `minutes` from now."""
    now = datetime.now(timezone.utc)
    horizon = now + timedelta(minutes=minutes)
    with db_session(read_only=False) as conn:
        rows = conn.execute(
            "SELECT commence_time FROM games WHERE sport = ? AND status = 'scheduled'",
            (sport.upper(),),
        ).fetchall()
    for row in rows:
        dt = parse_utc(row["commence_time"])
        if now <= dt <= horizon:
            return True
    return False


def job_daily_stats() -> None:
    logger.info("Running daily batch stats + injury + defensive context ingestion (NFL + NBA + NHL)...")
    ingest_nfl_stats()
    ingest_nba_stats()
    ingest_nhl_stats()
    ingest_injuries()
    ingest_defensive_context()


def job_injury_refresh() -> None:
    logger.info("Refreshing live NFL, NBA & NHL injury reports, goalies, and situational context...")
    sync_game_context()
    ingest_injuries()
    fetch_nhl_confirmed_goalies()


def job_nhl_market_poll(high_frequency: bool = False) -> None:
    """NHL cadence: every 30 min on gameday, every 5 min during final hour prior to puck drop."""
    if high_frequency and not _has_upcoming_game_within("NHL", minutes=65):
        return
    logger.info("Polling NHL odds + public splits + goalies (high_freq=%s)...", high_frequency)
    fetch_and_store_odds("NHL")
    fetch_nhl_confirmed_goalies()
    scrape_public_splits("NHL")
    run_signal_evaluation(sport="NHL")


def job_nba_market_poll(high_frequency: bool = False) -> None:
    """
    NBA cadence:
      - Every 30 min on gameday
      - Every 5 min during the final hour prior to tip-off
    """
    if high_frequency and not _has_upcoming_game_within("NBA", minutes=65):
        return
    logger.info("Polling NBA odds + public splits (high_freq=%s)...", high_frequency)
    fetch_and_store_odds("NBA")
    scrape_public_splits("NBA")
    run_signal_evaluation(sport="NBA")


def job_nfl_market_poll(sunday_pre_kickoff: bool = False) -> None:
    """
    NFL cadence:
      - Every 3 hours Tuesday through Saturday
      - Every 15 min on Sundays within 4 hours of kickoff
    """
    now = datetime.now(timezone.utc)
    if sunday_pre_kickoff:
        if now.weekday() != 6 or not _has_upcoming_game_within("NFL", minutes=240):
            return
    logger.info("Polling NFL odds + public splits (sunday_pre_kickoff=%s)...", sunday_pre_kickoff)
    fetch_and_store_odds("NFL")
    scrape_public_splits("NFL")
    run_signal_evaluation(sport="NFL")


def job_clv_audit() -> None:
    logger.info("Running post-game CLV tracker update...")
    update_clv_records()


def job_weekly_report() -> None:
    logger.info("Generating weekly CLV CSV validation report...")
    export_weekly_clv_report()


def start_scheduler() -> None:
    init_db()
    scheduler = BlockingScheduler(timezone="UTC")

    # Daily stats refresh at 11:00 UTC
    scheduler.add_job(job_daily_stats, "cron", hour=11, minute=0, id="daily_stats")

    # NBA market snapshots: every 30 min baseline + every 5 min in final hour before tip-off
    scheduler.add_job(
        job_nba_market_poll,
        "interval",
        minutes=settings.nba_gameday_interval_min,
        kwargs={"high_frequency": False},
        id="nba_poll_30m",
    )
    scheduler.add_job(
        job_nba_market_poll,
        "interval",
        minutes=settings.nba_final_hour_interval_min,
        kwargs={"high_frequency": True},
        id="nba_poll_5m_final_hour",
    )

    # NFL market snapshots: every 3h Tue-Sat + every 15 min Sunday pre-kickoff
    scheduler.add_job(
        job_nfl_market_poll,
        "cron",
        day_of_week="tue-sat",
        hour="*/3",
        minute=0,
        kwargs={"sunday_pre_kickoff": False},
        id="nfl_poll_3h",
    )
    scheduler.add_job(
        job_nfl_market_poll,
        "interval",
        minutes=settings.nfl_sunday_pre_kickoff_interval_min,
        kwargs={"sunday_pre_kickoff": True},
        id="nfl_poll_15m_sunday",
    )

    # NHL market snapshots: every 30 min baseline + every 5 min in final hour before puck drop
    scheduler.add_job(
        job_nhl_market_poll,
        "interval",
        minutes=settings.nhl_gameday_interval_min,
        kwargs={"high_frequency": False},
        id="nhl_poll_30m",
    )
    scheduler.add_job(
        job_nhl_market_poll,
        "interval",
        minutes=settings.nhl_final_hour_interval_min,
        kwargs={"high_frequency": True},
        id="nhl_poll_5m_final_hour",
    )

    # Post-game CLV check every 15 minutes + live injury refresh every 30 min + weekly CSV export Monday 13:00 UTC
    scheduler.add_job(job_injury_refresh, "interval", minutes=30, id="injury_refresh_30m")
    scheduler.add_job(job_clv_audit, "interval", minutes=15, id="clv_audit")
    scheduler.add_job(job_weekly_report, "cron", day_of_week="mon", hour=13, minute=0, id="weekly_clv_report")

    logger.info("Scheduler started (NFL + NBA + CLV). Press Ctrl+C to stop.")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped gracefully.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sports Betting MVP (NFL & NBA) Orchestrator")
    parser.add_argument("--init-db", action="store_true", help="Initialize SQLite WAL database and exit")
    parser.add_argument("--run-once", action="store_true", help="Run one full ingest + evaluate + CLV cycle")
    parser.add_argument("--report", action="store_true", help="Run CLV tracker and print/export weekly CSV report")
    args = parser.parse_args()

    if args.init_db:
        info = init_db()
        print(f"Initialized DB: {info}")
        return

    if args.report:
        init_db()
        export_weekly_clv_report()
        return

    if args.run_once:
        init_db()
        job_daily_stats()
        job_nfl_market_poll(sunday_pre_kickoff=False)
        job_nba_market_poll(high_frequency=False)
        job_nhl_market_poll(high_frequency=False)
        job_clv_audit()
        return

    start_scheduler()


if __name__ == "__main__":
    main()
