"""Export static JSON snapshots for Cloudflare Pages (plus optional headless cloud sync)."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient

from api.server import create_app
from config.settings import settings
from db.database import db_session, init_db
from engine.evaluator import run_signal_evaluation
from ingestors.defensive_context import ingest_defensive_context
from ingestors.game_context import sync_game_context
from ingestors.injuries import ingest_injuries
from ingestors.odds_api import fetch_action_network_live_schedule_and_odds, fetch_and_store_odds
from ingestors.splits_scraper import scrape_public_splits
from ingestors.stats_nba import ingest_nba_stats
from ingestors.stats_nfl import ingest_nfl_stats
from validation.clv_tracker import update_clv_records

logger = logging.getLogger(__name__)

DEFAULT_OUT_DIR = settings.base_dir / "frontend" / "public" / "data"


def _checkpoint_sqlite(db_path: Path) -> None:
    """Flush WAL frames cleanly into the main SQLite file before committing/deploying."""
    with db_session(db_path=db_path, read_only=False) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")


def run_cloud_sync(db_path: Path | None = None) -> dict[str, Any]:
    """Run a resilient, headless sync cycle safe for GitHub Actions / CI environments."""
    target_db = Path(db_path or settings.db_path)
    init_db(db_path=target_db)
    summary: dict[str, Any] = {}

    for label, fn in (
        ("odds_nfl", lambda: fetch_and_store_odds("NFL", db_path=target_db)),
        ("odds_nba", lambda: fetch_and_store_odds("NBA", db_path=target_db)),
    ):
        try:
            summary[label] = fn()
        except Exception as exc:
            logger.warning("Cloud sync step %s failed (continuing): %s", label, exc)
            summary[label] = 0

    # Refresh yesterday's ET NBA slate so finished games record final scores & CLV
    if not settings.odds_api_key or settings.odds_api_key == "your_the_odds_api_key_here":
        yday_et = (datetime.now(ZoneInfo("America/New_York")).date() - timedelta(days=1)).strftime("%Y%m%d")
        try:
            fetch_action_network_live_schedule_and_odds("NBA", date_str=yday_et, db_path=target_db)
        except Exception as exc:
            logger.warning("Yesterday NBA scoreboard sync skipped: %s", exc)

    # Refresh NBA / NFL team stats & defensive context at most once per ET gameday
    et_today = datetime.now(ZoneInfo("America/New_York")).date()

    def _is_stale(table: str, sport: str | None = None, max_hours: float | None = None) -> bool:
        with db_session(db_path=target_db, read_only=True) as conn:
            if sport:
                ts = conn.execute(f"SELECT MAX(updated_at) FROM {table} WHERE sport = ?", (sport,)).fetchone()[0]
            else:
                ts = conn.execute(f"SELECT MAX(updated_at) FROM {table}").fetchone()[0]
        if not ts:
            return True
        try:
            dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
            if max_hours is not None:
                return (datetime.now(timezone.utc) - dt).total_seconds() / 3600.0 >= max_hours
            return dt.astimezone(ZoneInfo("America/New_York")).date() < et_today
        except Exception:
            return True

    if _is_stale("team_stats", "NBA"):
        try:
            summary["stats_nba"] = ingest_nba_stats(db_path=target_db)
        except Exception as exc:
            logger.warning("NBA stats refresh failed (keeping existing team_stats): %s", exc)

    if _is_stale("team_stats", "NFL", max_hours=24.0):
        try:
            summary["stats_nfl"] = ingest_nfl_stats(db_path=target_db)
        except Exception as exc:
            logger.warning("NFL stats refresh failed (keeping existing team_stats): %s", exc)

    for label, fn in (
        ("splits_nfl", lambda: scrape_public_splits("NFL", db_path=target_db)),
        ("splits_nba", lambda: scrape_public_splits("NBA", db_path=target_db)),
        ("context", lambda: sync_game_context(db_path=target_db)),
        ("injuries", lambda: ingest_injuries(db_path=target_db)),
    ):
        try:
            summary[label] = fn()
        except Exception as exc:
            logger.warning("Cloud sync step %s failed (continuing): %s", label, exc)

    if _is_stale("team_defensive_context", max_hours=12.0):
        try:
            summary["defensive_context"] = ingest_defensive_context(db_path=target_db)
        except Exception as exc:
            logger.warning("Defensive context refresh failed (keeping existing rows): %s", exc)

    try:
        new_sigs = run_signal_evaluation(send_alerts=False, db_path=target_db)
        summary["new_signals"] = len(new_sigs)
    except Exception as exc:
        logger.warning("Signal evaluation failed: %s", exc)

    try:
        summary["clv_updated"] = update_clv_records(db_path=target_db)
    except Exception as exc:
        logger.warning("CLV update failed: %s", exc)

    _checkpoint_sqlite(target_db)
    return summary


def export_static_json(
    db_path: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Export spreads, totals, CLV audit, and per-game odds history to static JSON files."""
    target_db = Path(db_path or settings.db_path)
    target_out = Path(out_dir or DEFAULT_OUT_DIR)
    target_out.mkdir(parents=True, exist_ok=True)
    init_db(db_path=target_db)

    client = TestClient(create_app(db_path=target_db))

    spreads = client.get("/api/signals/active?market=spreads").json()
    totals = client.get("/api/signals/active?market=totals").json()
    clv = client.get("/api/validation/clv").json()

    history_map: dict[str, Any] = {}
    for market_key, payload in (("spreads", spreads), ("totals", totals)):
        for sig in payload.get("signals", []):
            gid = sig["game_id"]
            r = client.get(f"/api/odds/history/{gid}?market={market_key}")
            if r.status_code == 200:
                history_map[f"{market_key}:{gid}"] = r.json()

    exported_at = datetime.now(timezone.utc).isoformat()
    meta = {
        "exported_at": exported_at,
        "mode": "static",
        "spreads_count": spreads.get("count", 0),
        "totals_count": totals.get("count", 0),
        "clv_count": clv.get("overall", {}).get("count", 0),
    }

    files = {
        "spreads.json": spreads,
        "totals.json": totals,
        "clv.json": clv,
        "history.json": history_map,
        "meta.json": meta,
    }
    for filename, content in files.items():
        (target_out / filename).write_text(
            json.dumps(content, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    _checkpoint_sqlite(target_db)
    logger.info("Exported static JSON bundle to %s: %s", target_out, meta)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Export static JSON snapshots for Cloudflare Pages.")
    parser.add_argument("--sync", action="store_true", help="Run live cloud sync before exporting JSON")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for JSON files")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    if args.sync:
        sync_res = run_cloud_sync()
        logger.info("Cloud sync summary: %s", sync_res)
    meta = export_static_json(out_dir=args.out_dir)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
