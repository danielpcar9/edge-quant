"""Forward snapshot logging and post-game grading for the NFL Quiniela.

Stores two stages per game in ``quiniela_snapshots`` (0 extra KV writes; travels inside ``db:sports_mvp.db.gz``):
  - ``thu_open``: immutable first snapshot captured once kickoff is <= 96 h away (or Thu+ ET and <= 114 h).
  - ``pre_kickoff``: upserted strictly while ``commence_time > now`` and frozen once kickoff arrives.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from config.settings import settings
from db.database import db_session, init_db
from ingestors.odds_api import parse_utc

logger = logging.getLogger(__name__)

ET_TZ = ZoneInfo("America/New_York")
QUINIELA_OUTCOME_KEYS: tuple[str, ...] = (
    "margin_ft",
    "margin_1h",
    "total_ft",
    "total_1h",
    "total_tds",
    "total_fgs",
    "first_score_cls",
    "hq_cls",
)


def _should_capture_thu_open(now_utc: datetime, commence_dt: datetime) -> bool:
    hours_to_kickoff = (commence_dt - now_utc).total_seconds() / 3600.0
    if hours_to_kickoff <= 0.0:
        return False
    now_et = now_utc.astimezone(ET_TZ)
    return hours_to_kickoff <= 96.0 or (now_et.weekday() >= 3 and hours_to_kickoff <= 114.0)


def log_quiniela_snapshots(
    db_path: Path | None = None,
    now: datetime | None = None,
) -> dict[str, int]:
    """Capture immutable ``thu_open`` and anti-leakage ``pre_kickoff`` NFL Quiniela snapshots."""
    from api.server import build_active_nfl_quiniela_entries

    target_db = Path(db_path or settings.db_path)
    init_db(db_path=target_db)
    now_utc = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    captured_at = now_utc.isoformat()

    entries, raw_inputs = build_active_nfl_quiniela_entries(db_path=target_db, now=now_utc)
    if not entries:
        return {"thu_open_inserted": 0, "pre_kickoff_upserted": 0, "active_games": 0}

    thu_inserted = 0
    pre_upserted = 0

    with db_session(db_path=target_db, read_only=False) as conn:
        conn.execute("SAVEPOINT sp_quiniela_snap")
        try:
            for entry in entries:
                gid = str(entry["game_id"])
                commence_dt = parse_utc(str(entry["commence_time"]))
                if commence_dt <= now_utc:
                    continue
                commence_iso = commence_dt.isoformat()
                params = entry.get("params") or {}
                raw_mkt = raw_inputs.get(gid) or {}

                p_hf = float(params.get("home_first_score_prob", 0.5))
                defaults_payload = {
                    **(entry.get("defaults") or {}),
                    "first_to_score": [round((1.0 - p_hf) * 100.0, 1), round(p_hf * 100.0, 1)],
                    "home_first_score_prob": p_hf,
                }
                defaults_json = json.dumps(defaults_payload, ensure_ascii=False, separators=(",", ":"))
                params_json = json.dumps(params, ensure_ascii=False, separators=(",", ":"))
                model_version = str(params.get("model_version", "2.0"))
                anchor_source = str(params.get("anchor_source", "market"))

                row_values = (
                    gid,
                    commence_iso,
                    captured_at,
                    model_version,
                    anchor_source,
                    raw_mkt.get("market_home_spread"),
                    raw_mkt.get("opening_home_spread"),
                    raw_mkt.get("market_total"),
                    raw_mkt.get("opening_total"),
                    raw_mkt.get("market_home_spread_1h"),
                    raw_mkt.get("market_total_1h"),
                    raw_mkt.get("home_ml_odds"),
                    raw_mkt.get("away_ml_odds"),
                    defaults_json,
                    params_json,
                )

                if _should_capture_thu_open(now_utc, commence_dt):
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO quiniela_snapshots (
                            game_id, commence_time, snapshot_stage, captured_at, model_version, anchor_source,
                            market_home_spread, opening_home_spread, market_total, opening_total,
                            market_home_spread_1h, market_total_1h, home_ml_odds, away_ml_odds,
                            defaults_json, params_json
                        ) VALUES (?, ?, 'thu_open', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        row_values,
                    )
                    if cur.rowcount and cur.rowcount > 0:
                        thu_inserted += 1

                cur = conn.execute(
                    """
                    INSERT INTO quiniela_snapshots (
                        game_id, commence_time, snapshot_stage, captured_at, model_version, anchor_source,
                        market_home_spread, opening_home_spread, market_total, opening_total,
                        market_home_spread_1h, market_total_1h, home_ml_odds, away_ml_odds,
                        defaults_json, params_json
                    ) VALUES (?, ?, 'pre_kickoff', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(game_id, snapshot_stage) DO UPDATE SET
                        commence_time = excluded.commence_time,
                        captured_at = excluded.captured_at,
                        model_version = excluded.model_version,
                        anchor_source = excluded.anchor_source,
                        market_home_spread = excluded.market_home_spread,
                        opening_home_spread = excluded.opening_home_spread,
                        market_total = excluded.market_total,
                        opening_total = excluded.opening_total,
                        market_home_spread_1h = excluded.market_home_spread_1h,
                        market_total_1h = excluded.market_total_1h,
                        home_ml_odds = excluded.home_ml_odds,
                        away_ml_odds = excluded.away_ml_odds,
                        defaults_json = excluded.defaults_json,
                        params_json = excluded.params_json
                    WHERE quiniela_snapshots.commence_time > excluded.captured_at
                    """,
                    row_values,
                )
                if cur.rowcount and cur.rowcount > 0:
                    pre_upserted += 1

            conn.execute("RELEASE SAVEPOINT sp_quiniela_snap")
        except Exception:
            conn.execute("ROLLBACK TO SAVEPOINT sp_quiniela_snap")
            conn.execute("RELEASE SAVEPOINT sp_quiniela_snap")
            raise

    return {
        "thu_open_inserted": thu_inserted,
        "pre_kickoff_upserted": pre_upserted,
        "active_games": len(entries),
    }


def _canonical_nfl_team(name: str) -> str:
    try:
        from ingestors.team_names import NFL_ABBR_TO_FULL

        return NFL_ABBR_TO_FULL.get(name, name)
    except Exception:
        return name


def _extract_pbp_outcomes_for_seasons(seasons: set[int]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Fetch per-game PBP outcomes keyed by (home_abbr, away_abbr, gameday_iso). Best-effort."""
    import io

    import httpx
    import polars as pl

    from scripts.train_quiniela_models import DEFAULT_CACHE_DIR, PBP_COLS, PBP_URL_TEMPLATE, _download_cached

    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    with httpx.Client(timeout=45.0) as client:
        for season in sorted(seasons):
            raw = _download_cached(
                client,
                PBP_URL_TEMPLATE.format(season=season),
                DEFAULT_CACHE_DIR / f"play_by_play_{season}.parquet",
            )
            pbp = pl.read_parquet(io.BytesIO(raw))
            keep_cols = [c for c in PBP_COLS if c in pbp.columns] + (["game_date"] if "game_date" in pbp.columns else [])
            keep_cols = list(dict.fromkeys(keep_cols))
            pbp = pbp.select(keep_cols)
            for (gid,), gdf in pbp.group_by(["game_id"]):
                if not gid:
                    continue
                home = str(gdf["home_team"][0] or "")
                away = str(gdf["away_team"][0] or "")
                gdate = str(gdf["game_date"][0] or "") if "game_date" in gdf.columns else ""
                if not home or not away or not gdate:
                    continue
                q_home = [0, 0, 0, 0]
                q_away = [0, 0, 0, 0]
                total_tds = 0
                total_fgs = 0
                first_score_cls: int | None = None

                q12 = gdf.filter(pl.col("qtr").is_not_null() & (pl.col("qtr").cast(pl.Int64) <= 2))
                if q12.height > 0 and "total_home_score" in gdf.columns:
                    h1_home = int(q12["total_home_score"].drop_nulls().max() or 0)
                    h1_away = int(q12["total_away_score"].drop_nulls().max() or 0)
                    margin_1h: int | None = h1_home - h1_away
                    total_1h: int | None = h1_home + h1_away
                else:
                    margin_1h, total_1h = None, None

                sp_rows = gdf.filter(pl.col("sp").is_not_null() & (pl.col("sp").cast(pl.Int64) == 1)).to_dicts()
                for r in sp_rows:
                    qtr = int(r.get("qtr") or 0)
                    scorer = str(r.get("td_team") or r.get("posteam") or "")
                    pos = str(r.get("posteam") or "")
                    is_td = bool(r.get("touchdown") == 1)
                    is_fg = str(r.get("field_goal_result") or "").lower() == "made"
                    is_safety = bool(r.get("safety") == 1)
                    pts = int(r.get("sp") or 0)
                    if is_td:
                        total_tds += 1
                    elif is_fg:
                        total_fgs += 1
                    if first_score_cls is None and pts > 0 and scorer:
                        if is_safety or (not is_td and not is_fg):
                            first_score_cls = 4
                        elif scorer == away and is_td:
                            first_score_cls = 0
                        elif scorer == away and is_fg:
                            first_score_cls = 1
                        elif scorer == home and is_td:
                            first_score_cls = 2
                        elif scorer == home and is_fg:
                            first_score_cls = 3
                    if 1 <= qtr <= 4:
                        q_idx = qtr - 1
                        if is_td:
                            if scorer == home:
                                q_home[q_idx] += 6
                            elif scorer == away:
                                q_away[q_idx] += 6
                        elif is_fg:
                            if pos == home:
                                q_home[q_idx] += 3
                            elif pos == away:
                                q_away[q_idx] += 3
                        elif is_safety:
                            if pos == away:
                                q_home[q_idx] += 2
                            elif pos == home:
                                q_away[q_idx] += 2

                # Use exact scoreboard quarter differentials when total_home_score/total_away_score exist
                if "total_home_score" in gdf.columns and "total_away_score" in gdf.columns:
                    prev_h, prev_a = 0, 0
                    q_tot = [0, 0, 0, 0]
                    for qi in range(1, 5):
                        qdf = gdf.filter(pl.col("qtr").is_not_null() & (pl.col("qtr").cast(pl.Int64) == qi))
                        if qdf.height == 0:
                            continue
                        mh = int(qdf["total_home_score"].drop_nulls().max() or prev_h)
                        ma = int(qdf["total_away_score"].drop_nulls().max() or prev_a)
                        q_tot[qi - 1] = max(0, (mh - prev_h) + (ma - prev_a))
                        prev_h, prev_a = mh, ma
                else:
                    q_tot = [q_home[i] + q_away[i] for i in range(4)]

                max_q = max(q_tot)
                winners = [i for i, v in enumerate(q_tot) if v == max_q]
                hq_cls = winners[0] if len(winners) == 1 else 4
                if first_score_cls is None:
                    first_score_cls = 4

                out[(_canonical_nfl_team(home), _canonical_nfl_team(away), gdate)] = {
                    "margin_1h": margin_1h,
                    "total_1h": total_1h,
                    "total_tds": total_tds,
                    "total_fgs": total_fgs,
                    "first_score_cls": first_score_cls,
                    "hq_cls": hq_cls,
                }
    return out


def grade_quiniela_snapshots(
    db_path: Path | None = None,
    now: datetime | None = None,
    *,
    pbp_outcomes: dict[tuple[str, str, str], dict[str, Any]] | None = None,
    fetch_pbp: bool = True,
) -> int:
    """Populate ``actual_outcomes_json`` (and ``graded_at`` when all 8 outcomes are present) for final games."""
    target_db = Path(db_path or settings.db_path)
    init_db(db_path=target_db)
    now_iso = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()

    with db_session(db_path=target_db, read_only=True) as conn:
        pending = conn.execute(
            """
            SELECT DISTINCT g.game_id, g.home_team, g.away_team, g.commence_time,
                   g.home_score, g.away_score, g.home_score_1h, g.away_score_1h
            FROM quiniela_snapshots qs
            JOIN games g ON g.game_id = qs.game_id
            WHERE qs.graded_at IS NULL
              AND g.status = 'final'
              AND g.home_score IS NOT NULL
              AND g.away_score IS NOT NULL
            """
        ).fetchall()

    if not pending:
        return 0

    resolved_pbp = dict(pbp_outcomes) if pbp_outcomes is not None else {}
    if pbp_outcomes is None and fetch_pbp:
        seasons: set[int] = set()
        for row in pending:
            try:
                dt = parse_utc(str(row["commence_time"])).astimezone(ET_TZ)
                seasons.add(dt.year - 1 if dt.month <= 2 else dt.year)
            except Exception:
                continue
        if seasons:
            try:
                resolved_pbp = _extract_pbp_outcomes_for_seasons(seasons)
            except Exception as exc:
                logger.warning("Quiniela PBP grading fetch skipped (will retry later): %s", exc)

    fully_graded = 0
    with db_session(db_path=target_db, read_only=False) as conn:
        for row in pending:
            gid = str(row["game_id"])
            h_pts = int(row["home_score"])
            a_pts = int(row["away_score"])
            outcomes: dict[str, Any] = {
                "margin_ft": h_pts - a_pts,
                "total_ft": h_pts + a_pts,
                "margin_1h": (
                    int(row["home_score_1h"]) - int(row["away_score_1h"])
                    if row["home_score_1h"] is not None and row["away_score_1h"] is not None
                    else None
                ),
                "total_1h": (
                    int(row["home_score_1h"]) + int(row["away_score_1h"])
                    if row["home_score_1h"] is not None and row["away_score_1h"] is not None
                    else None
                ),
                "total_tds": None,
                "total_fgs": None,
                "first_score_cls": None,
                "hq_cls": None,
            }

            h_canon = _canonical_nfl_team(str(row["home_team"]))
            a_canon = _canonical_nfl_team(str(row["away_team"]))
            if resolved_pbp:
                try:
                    et_date = parse_utc(str(row["commence_time"])).astimezone(ET_TZ).date()
                    for d_off in (0, -1, 1):
                        gdate = (et_date + timedelta(days=d_off)).isoformat()
                        pbp_hit = None
                        for hk, ak in (
                            (h_canon, a_canon),
                            (str(row["home_team"]), str(row["away_team"])),
                        ):
                            pbp_hit = resolved_pbp.get((hk, ak, gdate))
                            if pbp_hit:
                                break
                        if pbp_hit:
                            for k in ("total_tds", "total_fgs", "first_score_cls", "hq_cls"):
                                if pbp_hit.get(k) is not None:
                                    outcomes[k] = pbp_hit[k]
                            if outcomes["margin_1h"] is None and pbp_hit.get("margin_1h") is not None:
                                outcomes["margin_1h"] = pbp_hit["margin_1h"]
                            if outcomes["total_1h"] is None and pbp_hit.get("total_1h") is not None:
                                outcomes["total_1h"] = pbp_hit["total_1h"]
                            break
                except Exception:
                    pass

            is_complete = all(outcomes.get(k) is not None for k in QUINIELA_OUTCOME_KEYS)
            outcomes_json = json.dumps(outcomes, ensure_ascii=False, separators=(",", ":"))
            conn.execute(
                """
                UPDATE quiniela_snapshots
                SET actual_outcomes_json = ?,
                    graded_at = ?
                WHERE game_id = ? AND graded_at IS NULL
                """,
                (outcomes_json, now_iso if is_complete else None, gid),
            )
            if is_complete:
                fully_graded += 1

    return fully_graded


def quiniela_snapshots_status(
    db_path: Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Read-only summary for ``meta.json`` (0 extra KV writes)."""
    target_db = Path(db_path or settings.db_path)
    now_iso = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
    try:
        with db_session(db_path=target_db, read_only=True) as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_rows,
                    COUNT(DISTINCT CASE WHEN commence_time > ? THEN game_id END) AS active_games,
                    SUM(CASE WHEN commence_time > ? AND snapshot_stage = 'thu_open' THEN 1 ELSE 0 END) AS active_thu_open,
                    SUM(CASE WHEN commence_time > ? AND snapshot_stage = 'pre_kickoff' THEN 1 ELSE 0 END) AS active_pre_kickoff,
                    SUM(CASE WHEN graded_at IS NOT NULL THEN 1 ELSE 0 END) AS graded,
                    MAX(captured_at) AS latest_captured_at
                FROM quiniela_snapshots
                """,
                (now_iso, now_iso, now_iso),
            ).fetchone()
        if not row:
            return {
                "total_rows": 0,
                "active_games": 0,
                "active_thu_open": 0,
                "active_pre_kickoff": 0,
                "graded": 0,
                "latest_captured_at": None,
            }
        return {
            "total_rows": int(row["total_rows"] or 0),
            "active_games": int(row["active_games"] or 0),
            "active_thu_open": int(row["active_thu_open"] or 0),
            "active_pre_kickoff": int(row["active_pre_kickoff"] or 0),
            "graded": int(row["graded"] or 0),
            "latest_captured_at": row["latest_captured_at"],
        }
    except Exception as exc:  # pragma: no cover - defensive: meta must never fail export
        return {
            "total_rows": 0,
            "active_games": 0,
            "active_thu_open": 0,
            "active_pre_kickoff": 0,
            "graded": 0,
            "latest_captured_at": None,
            "error": str(exc)[:120],
        }
