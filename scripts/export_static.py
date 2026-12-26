"""Export static JSON snapshots for Cloudflare Pages (plus optional headless cloud sync)."""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import logging
import os
import sqlite3
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import httpx
from fastapi.testclient import TestClient

from api.server import create_app
from config.settings import settings
from engine.fair_line import (
    NBA_INJURY_TOTAL_DEF_WEIGHT,
    NBA_INJURY_TOTAL_OFF_WEIGHT,
    NBA_TOTAL_DEF_SHRINKAGE,
    NBA_TOTAL_OFF_SHRINKAGE,
)
from db.database import db_session, init_db
from engine.evaluator import run_signal_evaluation
from engine.model_versions import nba_total_model_version
from ingestors.defensive_context import ingest_defensive_context
from ingestors.game_context import sync_game_context
from ingestors.injuries import NBA_INJURY_MODEL_VERSION, ingest_injuries
from ingestors.odds_api import fetch_action_network_live_schedule_and_odds, fetch_and_store_odds
from ingestors.splits_scraper import scrape_public_splits
from ingestors.stats_nba import ingest_nba_stats, nba_ot48_status
from ingestors.stats_nfl import ingest_nfl_stats
from ingestors.stats_nhl import fetch_nhl_confirmed_goalies, ingest_nhl_stats
from validation.clv_tracker import update_clv_records
from validation.last_signals import capture_last_signals

logger = logging.getLogger(__name__)

DEFAULT_OUT_DIR = settings.base_dir / "frontend" / "public" / "data"

ET_TZ = ZoneInfo("America/New_York")
# The daily NBA/NHL stats refresh rolls over at 06:00 ET, not midnight: 10:00-10:30 PM ET West Coast tips are still
# being played at 00:10 ET, and a midnight rollover froze team_stats / ESPN finals for 24 h without them.
STATS_GAMEDAY_ROLLOVER_HOURS_ET = 6
FINALS_BACKFILL_DAYS = 7


def stats_gameday(dt: datetime) -> Any:
    """ET 'gameday' of a UTC timestamp for the daily stats refresh (the day starts at 06:00 ET)."""
    return (dt.astimezone(ET_TZ) - timedelta(hours=STATS_GAMEDAY_ROLLOVER_HOURS_ET)).date()


def finals_refresh_dates(conn: Any, now_utc: datetime) -> dict[str, set[str]]:
    """
    ET dates (YYYYMMDD) to re-pull from the Action Network scoreboard so started NBA/NHL games record final scores and
    CLV: always yesterday ET, plus any date in the last 7 days with a started game still missing its final.
    """
    et_now_date = now_utc.astimezone(ET_TZ).date()
    yday = (et_now_date - timedelta(days=1)).strftime("%Y%m%d")
    out: dict[str, set[str]] = {"NBA": {yday}, "NHL": {yday}}
    cutoff = (now_utc - timedelta(days=FINALS_BACKFILL_DAYS)).isoformat()
    rows = conn.execute(
        """
        SELECT sport, commence_time FROM games
        WHERE sport IN ('NBA', 'NHL')
          AND (home_score IS NULL OR status != 'final')
          AND commence_time < ? AND commence_time >= ?
        """,
        (now_utc.isoformat(), cutoff),
    ).fetchall()
    for r in rows:
        try:
            et_d = datetime.fromisoformat(str(r["commence_time"]).replace("Z", "+00:00")).astimezone(ET_TZ).date()
        except Exception:
            continue
        if et_d < et_now_date:
            out[str(r["sport"])].add(et_d.strftime("%Y%m%d"))
    return out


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
        ("odds_nhl", lambda: fetch_and_store_odds("NHL", db_path=target_db)),
    ):
        try:
            summary[label] = fn()
        except Exception as exc:
            logger.warning("Cloud sync step %s failed (continuing): %s", label, exc)
            summary[label] = 0

    # Refresh yesterday's ET NBA & NHL slates (+ any date of the last 7 days still missing a final) so finished
    # games record final scores & CLV
    if not settings.odds_api_key or settings.odds_api_key == "your_the_odds_api_key_here":
        try:
            with db_session(db_path=target_db, read_only=True) as conn:
                refresh_dates = finals_refresh_dates(conn, datetime.now(timezone.utc))
        except Exception as exc:
            logger.warning("Final-score backfill date scan failed (yesterday only): %s", exc)
            yday_et = (datetime.now(ET_TZ).date() - timedelta(days=1)).strftime("%Y%m%d")
            refresh_dates = {"NBA": {yday_et}, "NHL": {yday_et}}
        for sp_yday, date_set in refresh_dates.items():
            for d_str in sorted(date_set):
                try:
                    fetch_action_network_live_schedule_and_odds(sp_yday, date_str=d_str, db_path=target_db)
                except Exception as exc:
                    logger.warning("%s scoreboard sync for %s skipped: %s", sp_yday, d_str, exc)

    # Refresh NBA / NHL team stats & defensive context at most once per stats gameday (rolls over at 06:00 ET)
    et_today = stats_gameday(datetime.now(timezone.utc))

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
            return stats_gameday(dt) < et_today
        except Exception:
            return True

    def _recent_games_missing(sport: str) -> bool:
        try:
            with db_session(db_path=target_db, read_only=True) as conn:
                cnt = conn.execute(
                    "SELECT COUNT(*) FROM team_recent_games WHERE sport = ?",
                    (sport.upper(),),
                ).fetchone()[0]
            return int(cnt or 0) == 0
        except Exception:
            return True

    if _is_stale("team_stats", "NBA") or _recent_games_missing("NBA"):
        try:
            summary["stats_nba"] = ingest_nba_stats(db_path=target_db)
        except Exception as exc:
            logger.warning("NBA stats refresh failed (keeping existing team_stats): %s", exc)

    if _is_stale("team_stats", "NHL") or _recent_games_missing("NHL"):
        try:
            summary["stats_nhl"] = ingest_nhl_stats(db_path=target_db)
        except Exception as exc:
            logger.warning("NHL stats refresh failed (keeping existing team_stats): %s", exc)

    try:
        summary["nhl_goalies"] = fetch_nhl_confirmed_goalies(db_path=target_db)
    except Exception as exc:
        logger.warning("NHL confirmed goalies sync skipped: %s", exc)

    def _nfl_v2_profiles_missing() -> bool:
        with db_session(db_path=target_db, read_only=True) as conn:
            cnt = conn.execute(
                "SELECT COUNT(*) FROM team_half_profiles WHERE sport = 'NFL' AND rz_td_rate IS NOT NULL"
            ).fetchone()[0]
        return int(cnt or 0) == 0

    if (
        _is_stale("team_stats", "NFL", max_hours=24.0)
        or _is_stale("team_half_profiles", "NFL", max_hours=24.0)
        or _nfl_v2_profiles_missing()
        or _recent_games_missing("NFL")
    ):
        try:
            summary["stats_nfl"] = ingest_nfl_stats(db_path=target_db)
        except Exception as exc:
            logger.warning("NFL stats refresh failed (keeping existing team_stats): %s", exc)
        finally:
            gc.collect()

    for label, fn in (
        ("splits_nfl", lambda: scrape_public_splits("NFL", db_path=target_db)),
        ("splits_nba", lambda: scrape_public_splits("NBA", db_path=target_db)),
        ("splits_nhl", lambda: scrape_public_splits("NHL", db_path=target_db)),
        ("context", lambda: sync_game_context(db_path=target_db)),
        ("injuries", lambda: ingest_injuries(db_path=target_db)),
    ):
        try:
            summary[label] = fn()
        except Exception as exc:
            logger.warning("Cloud sync step %s failed (continuing): %s", label, exc)

    if _is_stale("team_defensive_context", max_hours=12.0) or _is_stale("team_matchup_stats", max_hours=12.0):
        try:
            summary["defensive_context"] = ingest_defensive_context(db_path=target_db)
        except Exception as exc:
            logger.warning("Defensive context refresh failed (keeping existing rows): %s", exc)
        finally:
            gc.collect()

    try:
        from validation.calibration import log_active_model_predictions

        new_sigs = run_signal_evaluation(send_alerts=False, db_path=target_db)
        summary["new_signals"] = len(new_sigs)
        summary["predictions_logged"] = log_active_model_predictions(db_path=target_db)
    except Exception as exc:
        logger.warning("Signal evaluation failed: %s", exc)

    try:
        summary["clv_updated"] = update_clv_records(db_path=target_db)
    except Exception as exc:
        logger.warning("CLV update failed: %s", exc)

    try:
        from validation.quiniela_snapshots import grade_quiniela_snapshots, log_quiniela_snapshots

        summary["quiniela_snapshots"] = log_quiniela_snapshots(db_path=target_db)
        summary["quiniela_graded"] = grade_quiniela_snapshots(db_path=target_db)
    except Exception as exc:
        logger.warning("Quiniela snapshot logging/grading failed (continuing): %s", exc)

    _checkpoint_sqlite(target_db)
    return summary


def _quiniela_snapshots_status(db_path: Path) -> dict[str, Any]:
    from validation.quiniela_snapshots import quiniela_snapshots_status

    return quiniela_snapshots_status(db_path=db_path)


def _nba_ot48_status(db_path: Path) -> dict[str, Any]:
    with db_session(db_path=db_path, read_only=True) as conn:
        return nba_ot48_status(conn)


SIGNAL_INDEX_MARKETS: tuple[str, ...] = ("moneyline", "spreads", "totals", "spreads_1h", "totals_1h")
SIGNAL_INDEX_VERDICT_CODES = {"PICK": "P", "MAYBE": "M"}
PICK_VALUE_DAY_TZ = ZoneInfo("America/Mexico_City")


def build_signal_index(payloads: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compact index of every exported signal for meta.json (F3 option A).

    The Top 5 heading, its empty state and its "N partidos · M accionables" line depend on which local
    days have games and how many Pick/Valor signals there are, which before this needed the 5 market
    files. Each row is ``[game_id, commence_time, sport, market, verdict]`` with verdict ``P`` (Pick),
    ``M`` (Valor) or ``S`` (anything else, incl. injury-shock picks, which are never actionable).
    meta.json is pushed on every sync anyway, so this adds 0 KV writes.
    """
    rows: list[list[str]] = []
    by_day: dict[str, dict[str, int]] = {}
    for market in SIGNAL_INDEX_MARKETS:
        for sig in (payloads.get(market) or {}).get("signals", []) or []:
            verdict = "S" if sig.get("injury_shock") else SIGNAL_INDEX_VERDICT_CODES.get(sig.get("verdict"), "S")
            commence = str(sig.get("commence_time") or "")
            rows.append([str(sig.get("game_id")), commence, str(sig.get("sport")), market, verdict])
            if verdict == "S":
                continue
            try:
                day = datetime.fromisoformat(commence.replace("Z", "+00:00")).astimezone(PICK_VALUE_DAY_TZ).date()
            except ValueError:
                continue
            counts = by_day.setdefault(day.isoformat(), {"pick": 0, "value": 0})
            counts["pick" if verdict == "P" else "value"] += 1
    return {"version": 1, "rows": rows, "pick_value_by_day": dict(sorted(by_day.items())), "day_tz": "America/Mexico_City"}


def build_static_bundle(
    db_path: Path | None = None,
    mode: str = "static",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build spreads, totals, CLV audit, per-game history, and meta payloads in memory."""
    target_db = Path(db_path or settings.db_path)
    init_db(db_path=target_db)

    client = TestClient(create_app(db_path=target_db))

    moneyline = client.get("/api/signals/active?market=moneyline").json()
    spreads = client.get("/api/signals/active?market=spreads").json()
    totals = client.get("/api/signals/active?market=totals").json()
    spreads_1h = client.get("/api/signals/active?market=spreads_1h").json()
    totals_1h = client.get("/api/signals/active?market=totals_1h").json()
    # Record what these cards say right before kickoff; a failure here never blocks publishing
    last_signals_captured: int | None = None
    try:
        last_signals_captured = capture_last_signals(
            (moneyline, spreads, totals, spreads_1h, totals_1h), db_path=target_db
        )
    except Exception:
        logger.exception("Could not capture the last pre-kickoff signals.")
    clv = client.get("/api/validation/clv?market=spreads").json()
    clv_1h = client.get("/api/validation/clv?market=spreads_1h").json()
    quiniela = client.get("/api/quiniela/nfl").json()
    results = client.get("/api/games/results?limit=500").json()

    history_map: dict[str, Any] = {}
    for market_key, payload in (
        ("moneyline", moneyline),
        ("spreads", spreads),
        ("totals", totals),
        ("spreads_1h", spreads_1h),
        ("totals_1h", totals_1h),
    ):
        for sig in payload.get("signals", []):
            gid = sig["game_id"]
            r = client.get(f"/api/odds/history/{gid}?market={market_key}")
            if r.status_code == 200:
                history_map[f"{market_key}:{gid}"] = r.json()

    exported_at = datetime.now(timezone.utc).isoformat()
    ot48 = _nba_ot48_status(target_db)
    meta = {
        "exported_at": exported_at,
        "mode": mode,
        "moneyline_count": moneyline.get("count", 0),
        "spreads_count": spreads.get("count", 0),
        "totals_count": totals.get("count", 0),
        "spreads_1h_count": spreads_1h.get("count", 0),
        "totals_1h_count": totals_1h.get("count", 0),
        "clv_count": clv.get("overall", {}).get("count", 0),
        "clv_1h_count": clv_1h.get("overall", {}).get("count", 0),
        "quiniela_count": quiniela.get("count", 0),
        "results_count": results.get("count", 0),
        "signal_index": build_signal_index(
            {
                "moneyline": moneyline,
                "spreads": spreads,
                "totals": totals,
                "spreads_1h": spreads_1h,
                "totals_1h": totals_1h,
            }
        ),
        # Live audit of model constants (meta.json is pushed on every sync anyway: 0 extra KV writes)
        "model_versions": {
            "nba_injury": NBA_INJURY_MODEL_VERSION,
            "nba_injury_total_weights": {"off": NBA_INJURY_TOTAL_OFF_WEIGHT, "def": NBA_INJURY_TOTAL_DEF_WEIGHT},
            "nba_total": nba_total_model_version(bool(ot48["active"])),
            "nba_total_shrinkage": {"off": NBA_TOTAL_OFF_SHRINKAGE, "def": NBA_TOTAL_DEF_SHRINKAGE},
            # T3: whether the OT/48 SOS ridge was active this sync (>= 99% of stored finals with n_ot)
            "nba_total_ot48": ot48,
        },
        "quiniela_snapshots": _quiniela_snapshots_status(target_db),
        "last_signals_captured": last_signals_captured,  # null = the capture failed this sync
    }

    files = {
        "moneyline.json": moneyline,
        "spreads.json": spreads,
        "totals.json": totals,
        "spreads_1h.json": spreads_1h,
        "totals_1h.json": totals_1h,
        "clv.json": clv,
        "clv_1h.json": clv_1h,
        "quiniela.json": quiniela,
        "results.json": results,
        "history.json": history_map,
        "meta.json": meta,
    }
    return files, meta


RestoreStatus = Literal["restored", "absent", "error"]
RESTORE_RETRY_DELAYS: tuple[float, ...] = (2.0, 5.0)


def restore_db_from_worker(
    db_path: Path,
    cf_worker_url: str,
    sync_secret: str,
    retry_delays: tuple[float, ...] = RESTORE_RETRY_DELAYS,
) -> RestoreStatus:
    """
    Download latest gzipped SQLite DB from Cloudflare Worker KV before running ephemeral-disk sync.
    Returns:
      - "restored": valid gzipped SQLite DB downloaded, verified via header + PRAGMA quick_check, and installed.
      - "absent":   worker returned an explicit 404 (first boot, key does not exist yet in KV).
      - "error":    transient failure after retries, non-404 HTTP error, empty/corrupt payload, or failed integrity
                    check. Callers MUST abort sync/upload on "error" to avoid overwriting KV history.
    """
    base = cf_worker_url.rstrip("/")
    headers = {"Authorization": f"Bearer {sync_secret}"}
    max_attempts = 1 + len(retry_delays)
    payload_bytes: bytes | None = None

    for attempt in range(max_attempts):
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.get(f"{base}/internal/db", headers=headers)
        except Exception as exc:
            logger.warning(
                "KV DB restore attempt %d/%d failed with network/timeout error: %s",
                attempt + 1,
                max_attempts,
                exc,
            )
            if attempt < len(retry_delays):
                time.sleep(retry_delays[attempt])
                continue
            return "error"

        if resp.status_code == 404:
            logger.info("No remote DB backup found in KV yet (HTTP 404); treating as first boot ('absent').")
            return "absent"

        if resp.status_code >= 500 or resp.status_code == 429:
            logger.warning(
                "KV DB restore attempt %d/%d received HTTP %d from worker.",
                attempt + 1,
                max_attempts,
                resp.status_code,
            )
            if attempt < len(retry_delays):
                time.sleep(retry_delays[attempt])
                continue
            return "error"

        if resp.status_code != 200:
            logger.error("KV DB restore received unexpected HTTP %d; refusing to overwrite KV.", resp.status_code)
            return "error"

        if not resp.content:
            logger.warning(
                "KV DB restore attempt %d/%d returned HTTP 200 with empty body.",
                attempt + 1,
                max_attempts,
            )
            if attempt < len(retry_delays):
                time.sleep(retry_delays[attempt])
                continue
            return "error"

        payload_bytes = resp.content
        break

    if not payload_bytes:
        return "error"

    try:
        raw_db = gzip.decompress(payload_bytes)
    except Exception as exc:
        logger.warning("Remote DB payload failed gzip decompression (%s); refusing to overwrite KV.", exc)
        return "error"

    if not raw_db.startswith(b"SQLite format 3\x00"):
        logger.warning("Remote DB payload failed SQLite header check; refusing to overwrite KV.")
        return "error"

    db_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="restore_", suffix=".db", dir=str(db_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw_db)
        check_conn = sqlite3.connect(str(tmp_path))
        try:
            check_res = check_conn.execute("PRAGMA quick_check;").fetchone()
        finally:
            check_conn.close()
        if not check_res or str(check_res[0]).lower() != "ok":
            logger.warning("Remote DB failed PRAGMA quick_check (%s); refusing to overwrite KV.", check_res)
            return "error"

        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{db_path}{suffix}")
            if sidecar.exists():
                sidecar.unlink()
        os.replace(tmp_path, db_path)
        logger.info("Restored SQLite DB (%d bytes) from Cloudflare KV.", len(raw_db))
        return "restored"
    except Exception as exc:
        logger.warning("Could not install restored SQLite DB (%s); refusing to overwrite KV.", exc)
        return "error"
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


# KV write budget (Workers Free = 1,000 writes/day). Every sync used to PUT all 11 JSON files + the DB
# (12 writes x 54 syncs/day = 648 writes/day). Files whose bytes did not change since the last successful
# push in this process are skipped. meta.json and the DB are always written. The cache lives only in this
# process (a Render restart pushes everything again) and is ignored every KV_FULL_PUSH_INTERVAL_SEC so KV
# self-heals if a key is ever changed or removed by hand.
KV_ALWAYS_PUSH_FILES = frozenset({"meta.json"})
KV_FULL_PUSH_INTERVAL_SEC = 6 * 3600
_last_pushed_digests: dict[str, str] = {}
_last_full_push_monotonic: float | None = None


def reset_kv_push_cache() -> None:
    """Forget what was pushed, so the next push writes every file (used by tests)."""
    global _last_full_push_monotonic
    _last_pushed_digests.clear()
    _last_full_push_monotonic = None


def push_bundle_to_worker(
    db_path: Path,
    files: dict[str, Any],
    cf_worker_url: str,
    sync_secret: str,
) -> bool:
    """Upload changed JSON snapshots and the gzipped SQLite DB into Cloudflare Worker KV."""
    global _last_full_push_monotonic
    base = cf_worker_url.rstrip("/")
    headers = {"Authorization": f"Bearer {sync_secret}"}
    _checkpoint_sqlite(db_path)

    now = time.monotonic()
    force_full = (
        _last_full_push_monotonic is None
        or now - _last_full_push_monotonic >= KV_FULL_PUSH_INTERVAL_SEC
    )
    pushed: list[str] = []
    skipped: list[str] = []

    with httpx.Client(timeout=30.0) as client:
        # The DB goes first and meta.json last: if a PUT fails mid-push, KV never advertises a new exported_at (which
        # makes clients refresh) over a DB that the next sync would restore without this run's rows.
        db_gz = gzip.compress(db_path.read_bytes(), compresslevel=6)
        db_resp = client.put(
            f"{base}/internal/db",
            headers={**headers, "Content-Type": "application/gzip"},
            content=db_gz,
        )
        db_resp.raise_for_status()

        ordered = [k for k in files if k != "meta.json"] + (["meta.json"] if "meta.json" in files else [])
        for filename in ordered:
            content = files[filename]
            payload_bytes = json.dumps(content, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            digest = hashlib.sha256(payload_bytes).hexdigest()
            if (
                not force_full
                and filename not in KV_ALWAYS_PUSH_FILES
                and _last_pushed_digests.get(filename) == digest
            ):
                skipped.append(filename)
                continue
            resp = client.put(
                f"{base}/internal/kv/{filename}",
                headers={**headers, "Content-Type": "application/json; charset=utf-8"},
                content=payload_bytes,
            )
            resp.raise_for_status()
            _last_pushed_digests[filename] = digest
            pushed.append(filename)

    if force_full:
        _last_full_push_monotonic = now

    logger.info(
        "KV push: %d JSON written, %d unchanged skipped (%s), + gzipped DB (%d bytes); kv_writes=%d%s.",
        len(pushed),
        len(skipped),
        ",".join(skipped) or "-",
        len(db_gz),
        len(pushed) + 1,
        " [full push]" if force_full else "",
    )
    return True


def export_static_json(
    db_path: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Export spreads, totals, CLV audit, and per-game odds history to static JSON files."""
    target_db = Path(db_path or settings.db_path)
    target_out = Path(out_dir or DEFAULT_OUT_DIR)
    target_out.mkdir(parents=True, exist_ok=True)

    files, meta = build_static_bundle(db_path=target_db)
    for filename, content in files.items():
        (target_out / filename).write_text(
            json.dumps(content, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    _checkpoint_sqlite(target_db)
    logger.info("Exported static JSON bundle to %s: %s", target_out, meta)
    return meta


def run_kv_sync_cycle(
    db_path: Path | None = None,
    cf_worker_url: str | None = None,
    sync_secret: str | None = None,
) -> dict[str, Any]:
    """
    Same cycle as POST /api/cloud-sync, for a headless runner (GitHub Actions):
    restore the DB from Worker KV -> live sync -> build the bundle -> push JSON + DB back to KV.

    A KV restore "error" aborts before syncing or uploading (KV DB Restore Guard), so an
    ephemeral runner never overwrites KV history with a stale checkout DB.
    """
    target_db = Path(db_path or settings.db_path)
    url = (cf_worker_url if cf_worker_url is not None else os.environ.get("CF_WORKER_URL", "")).strip()
    secret = (sync_secret if sync_secret is not None else os.environ.get("SYNC_SECRET", "")).strip()
    if not url or not secret:
        return {"status": "error", "reason": "missing_cf_worker_url_or_sync_secret"}

    restore_status = restore_db_from_worker(target_db, url, secret)
    if restore_status == "error":
        logger.error("Aborting KV sync: KV DB restore returned 'error' (skipping sync and KV upload).")
        return {"status": "error", "reason": "kv_restore_failed"}

    sync_summary = run_cloud_sync(db_path=target_db)
    files_map, meta = build_static_bundle(db_path=target_db)
    pushed = push_bundle_to_worker(target_db, files_map, url, secret)
    return {
        "status": "ok" if pushed else "error",
        "reason": None if pushed else "kv_push_failed",
        "restored_from_kv": restore_status == "restored",
        "pushed_to_kv": pushed,
        "meta": meta,
        "sync": sync_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export static JSON snapshots for Cloudflare Pages.")
    parser.add_argument("--sync", action="store_true", help="Run live cloud sync before exporting JSON")
    parser.add_argument(
        "--kv",
        action="store_true",
        help="Restore DB from Worker KV, sync, and push JSON + DB back to KV (needs CF_WORKER_URL and SYNC_SECRET)",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for JSON files")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    if args.kv:
        result = run_kv_sync_cycle()
        print(json.dumps(result, indent=2, default=str))
        raise SystemExit(0 if result.get("status") == "ok" else 1)
    if args.sync:
        sync_res = run_cloud_sync()
        logger.info("Cloud sync summary: %s", sync_res)
    meta = export_static_json(out_dir=args.out_dir)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
