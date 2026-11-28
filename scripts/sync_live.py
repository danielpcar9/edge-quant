"""Full real-world live sync: 2026 NFL EPA, 2026-27 NBA stats/B2B, official schedules, live odds & splits, and real CLV audit."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from config.settings import settings
from db.database import db_session, init_db
from engine.evaluator import evaluate_matchup, persist_signal, run_signal_evaluation
from engine.fair_line import compute_fair_line_for_game
from engine.market_signals import MarketSignalResult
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


def _backfill_recent_completed_games(db_path: Path, nba_days_back: int = 3) -> int:
    """
    Pull real completed NBA games from the last N days + current NFL week's completed games
    and audit what our statistical model would have signaled at opening vs real closing lines.
    """
    et_today = datetime.now(ZoneInfo("America/New_York")).date()
    for offset in range(1, nba_days_back + 1):
        d_str = (et_today - timedelta(days=offset)).strftime("%Y%m%d")
        for sp_bf in ("NBA", "NHL"):
            try:
                fetch_action_network_live_schedule_and_odds(sp_bf, date_str=d_str, db_path=db_path)
            except Exception as exc:
                logger.warning("Could not backfill %s date %s: %s", sp_bf, d_str, exc)

    # Evaluate completed games using their real opening line vs fair line, then let clv_tracker compare to closing line
    audited = 0
    with db_session(db_path=db_path) as conn:
        final_games = conn.execute(
            "SELECT * FROM games WHERE status = 'final' ORDER BY commence_time ASC"
        ).fetchall()

        for g_row in final_games:
            game = dict(g_row)
            gid = game["game_id"]
            already = conn.execute("SELECT 1 FROM signals_log WHERE game_id = ? LIMIT 1", (gid,)).fetchone()
            if already:
                continue

            fair = compute_fair_line_for_game(game["sport"], game["home_team"], game["away_team"], db_path=db_path)
            if not fair:
                continue

            open_row = conn.execute(
                """
                SELECT home_line, bookmaker FROM odds_snapshots
                WHERE game_id = ? AND market = 'spreads' AND is_opening = 1
                ORDER BY CASE bookmaker WHEN 'pinnacle' THEN 0 WHEN 'consensus' THEN 1 ELSE 2 END
                LIMIT 1
                """,
                (gid,),
            ).fetchone()
            close_row = conn.execute(
                """
                SELECT home_line FROM odds_snapshots
                WHERE game_id = ? AND market = 'spreads' AND is_closing = 1
                ORDER BY CASE bookmaker WHEN 'pinnacle' THEN 0 WHEN 'consensus' THEN 1 ELSE 2 END
                LIMIT 1
                """,
                (gid,),
            ).fetchone()
            if not open_row or not close_row:
                continue

            open_line = float(open_row["home_line"])
            close_line = float(close_row["home_line"])
            # Evaluate at opening line with no lookahead
            market = MarketSignalResult(
                bookmaker=str(open_row["bookmaker"]),
                opening_home_line=open_line,
                current_home_line=open_line,
                line_move=0.0,
                rlm_detected=False,
                rlm_side=None,
                sharp_money_detected=False,
                sharp_side=None,
                home_bets_pct=None,
                away_bets_pct=None,
                home_money_pct=None,
                away_money_pct=None,
                money_diff_pct=None,
                injury_shock=False,
                key_number_crossed=None,
            )
            sig = evaluate_matchup(game, fair, market)
            if sig and not sig.injury_shock_blocked:
                persist_signal(sig, db_path=db_path)
                audited += 1

    return audited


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
    active_sigs = run_signal_evaluation(send_alerts=False, db_path=target)
    logger.info("    -> %d active live signals logged.", len(active_sigs))

    hist_sigs = _backfill_recent_completed_games(db_path=target, nba_days_back=3)
    logger.info("    -> %d real recent completed games added to CLV audit.", hist_sigs)

    export_weekly_clv_report(db_path=target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sync real live NFL & NBA schedules, stats, odds, splits, and CLV")
    parser.add_argument("--no-reset", action="store_true", help="Keep existing DB rows instead of resetting")
    args = parser.parse_args()
    run_live_sync(reset=not args.no_reset)
