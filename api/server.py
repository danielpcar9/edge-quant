"""FastAPI read-only bridge serving SQLite (WAL) signals, odds history, and CLV analytics."""

from __future__ import annotations

import hmac
import logging
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

from config.settings import settings
from db.database import db_session, init_db
from engine.evaluator import evaluate_matchup, run_signal_evaluation
from engine.fair_line import (
    calculate_first_half_fair_line,
    calculate_nba_fair_line,
    calculate_nfl_fair_line,
)
from engine.market_signals import evaluate_market_signals, evaluate_total_market_signals
from engine.probability import (
    compute_moneyline_ev,
    compute_signal_verdict,
    compute_total_verdict,
    simulate_joint_scores,
    simulate_spread_probability,
    simulate_total_probability,
)
from engine.quiniela import compute_nfl_quiniela_game, get_quiniela_model_meta
from ingestors.defensive_context import ingest_defensive_context
from ingestors.game_context import sync_game_context
from ingestors.injuries import ingest_injuries
from ingestors.odds_api import fetch_action_network_live_schedule_and_odds, fetch_and_store_odds
from ingestors.splits_scraper import scrape_public_splits
from ingestors.stats_nba import ingest_nba_stats
from validation.clv_tracker import update_clv_records


def _side_sort_key(side: dict[str, Any]) -> tuple[int, bool, int, float, int]:
    """
    Order the two opposing sides of a market:
      1. Any side with >= 2/3 confluence (3/3 PICK or 2/3 Solo Mercado Sharp+RLM) leads.
      2. When neither side reaches 2/3, keep the side favored by Línea Real (edge_pts >= 0)
         as lead so a lone opposing market signal flags a conflict rather than promoting
         a negative-edge SKIP side.
      3. Tie-break by raw score, statistical edge, and market score.
    """
    score = int(side["score"])
    return (
        score if score >= 2 else 0,
        float(side["edge_pts"]) >= 0.0,
        score,
        float(side["edge_pts"]),
        int(side["market_score"]),
    )


def create_app(db_path: Path | None = None) -> FastAPI:
    target_db = Path(db_path or settings.db_path)

    app = FastAPI(
        title="Sports MVP — Quantitative Edge & Market Intelligence API",
        version="0.1.0",
        description="Read-only FastAPI bridge over SQLite WAL for NFL & NBA fair lines, RLM/Sharp signals, and CLV validation.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins) + ["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    sync_lock = threading.Lock()

    def _ensure_db_exists() -> None:
        if not target_db.exists():
            init_db(db_path=target_db)

    def _get_latest_team_stats_ro(conn: Any, sport: str, team: str) -> dict[str, Any] | None:
        row = conn.execute(
            """
            SELECT * FROM team_stats
            WHERE sport = ? AND team = ?
            ORDER BY updated_at DESC, id DESC
            LIMIT 1
            """,
            (sport.upper(), team),
        ).fetchone()
        return dict(row) if row else None

    def _get_team_injuries_ro(
        conn: Any, sport: str, team: str
    ) -> tuple[float, list[dict[str, Any]], list[dict[str, Any]]]:
        rows = conn.execute(
            """
            SELECT player_name, position, status, injury_type, short_comment, impact_points, is_recent
            FROM team_injuries
            WHERE sport = ? AND team = ?
            ORDER BY impact_points DESC, player_name ASC
            """,
            (sport.upper(), team),
        ).fetchall()
        inj_list = [dict(r) for r in rows]
        cap = 4.5 if sport.upper() == "NFL" else 5.0
        total = round(min(sum(float(r["impact_points"]) for r in inj_list), cap), 2)
        # Return (capped impact, top 6 injuries for UI, all injuries for position-aware total drag)
        return total, inj_list[:6], inj_list

    def _get_team_defensive_context_ro(conn: Any, sport: str, team: str) -> list[dict[str, Any]]:
        try:
            rows = conn.execute(
                """
                SELECT category, metric_key, rank, value, unit_label, label_es
                FROM team_defensive_context
                WHERE sport = ? AND team = ?
                ORDER BY rank ASC, CASE category WHEN 'vulnerability' THEN 0 ELSE 1 END, metric_key ASC
                LIMIT 6
                """,
                (sport.upper(), team),
            ).fetchall()
            return [dict(r) for r in rows]
        except Exception:
            return []

    def _get_team_half_profile_ro(conn: Any, sport: str, team: str) -> dict[str, Any] | None:
        try:
            row = conn.execute(
                """
                SELECT * FROM team_half_profiles
                WHERE sport = ? AND team = ?
                ORDER BY updated_at DESC, id DESC
                LIMIT 1
                """,
                (sport.upper(), team),
            ).fetchone()
            return dict(row) if row else None
        except Exception:
            return None

    def _get_nba_league_avgs_ro(conn: Any) -> tuple[float | None, float | None]:
        rows = conn.execute(
            """
            SELECT t.off_metric, t.pace_or_tempo
            FROM team_stats t
            INNER JOIN (
                SELECT team, MAX(id) AS max_id
                FROM team_stats
                WHERE sport = 'NBA'
                GROUP BY team
            ) latest ON t.id = latest.max_id
            WHERE t.off_metric IS NOT NULL AND t.pace_or_tempo IS NOT NULL
            """
        ).fetchall()
        if len(rows) < 10:
            return None, None
        avg_rtg = sum(float(r["off_metric"]) for r in rows) / len(rows)
        avg_pace = sum(float(r["pace_or_tempo"]) for r in rows) / len(rows)
        return avg_rtg, avg_pace

    def _get_nba_game_rest_days_ro(
        conn: Any, team: str, commence_time: str | None, fallback_rest: int
    ) -> int:
        """Compute exact per-game NBA rest_days from scheduled/played games so tomorrow's B2Bs are always caught."""
        if not commence_time:
            return fallback_rest
        try:
            et_tz = ZoneInfo("America/New_York")
            game_et_date = datetime.fromisoformat(str(commence_time).replace("Z", "+00:00")).astimezone(et_tz).date()
        except Exception:
            return fallback_rest
        rows = conn.execute(
            """
            SELECT commence_time FROM games
            WHERE sport = 'NBA' AND (home_team = ? OR away_team = ?) AND commence_time < ?
            ORDER BY commence_time DESC
            LIMIT 5
            """,
            (team, team, commence_time),
        ).fetchall()
        for r in rows:
            try:
                prev_et_date = datetime.fromisoformat(str(r["commence_time"]).replace("Z", "+00:00")).astimezone(et_tz).date()
                delta_days = (game_et_date - prev_et_date).days
                if delta_days >= 1:
                    return max(0, min(delta_days - 1, 7))
            except Exception:
                continue
        return fallback_rest

    def _compute_fair_ro(
        conn: Any,
        sport: str,
        home_team: str,
        away_team: str,
        is_neutral: bool = False,
        is_indoor: bool = False,
        weather_condition: str | None = None,
        period: str = "full",
        commence_time: str | None = None,
    ) -> tuple[Any | None, list[dict[str, Any]], list[dict[str, Any]]]:
        hs = _get_latest_team_stats_ro(conn, sport, home_team)
        as_ = _get_latest_team_stats_ro(conn, sport, away_team)
        h_imp, h_injs, h_injs_all = _get_team_injuries_ro(conn, sport, home_team)
        a_imp, a_injs, a_injs_all = _get_team_injuries_ro(conn, sport, away_team)
        if not hs or not as_:
            return None, h_injs, a_injs
        sport_upper = sport.upper()
        h_prof = _get_team_half_profile_ro(conn, sport_upper, home_team) if (sport_upper == "NFL" or period == "1h") else None
        a_prof = _get_team_half_profile_ro(conn, sport_upper, away_team) if (sport_upper == "NFL" or period == "1h") else None
        if sport_upper == "NBA":
            hs = dict(hs)
            as_ = dict(as_)
            hs["rest_days"] = _get_nba_game_rest_days_ro(conn, home_team, commence_time, int(hs.get("rest_days") or 1))
            as_["rest_days"] = _get_nba_game_rest_days_ro(conn, away_team, commence_time, int(as_.get("rest_days") or 1))
            lg_rtg, lg_pace = _get_nba_league_avgs_ro(conn)
            fair = calculate_nba_fair_line(
                hs,
                as_,
                home_injury_impact=h_imp,
                away_injury_impact=a_imp,
                is_neutral=is_neutral,
                league_avg_rtg=lg_rtg,
                league_avg_pace=lg_pace,
            )
        else:
            fair = calculate_nfl_fair_line(
                hs,
                as_,
                home_injury_impact=h_imp,
                away_injury_impact=a_imp,
                is_neutral=is_neutral,
                is_indoor=is_indoor,
                weather_condition=weather_condition,
                home_half_profile=h_prof,
                away_half_profile=a_prof,
                home_injuries=h_injs_all,
                away_injuries=a_injs_all,
            )
        if period == "1h":
            fair = calculate_first_half_fair_line(fair, h_prof, a_prof)
        return fair, h_injs, a_injs

    def _load_game_snapshots_ro(conn: Any, game_id: str, market: str = "spreads") -> tuple[str, list[dict[str, Any]]]:
        for book in (*settings.sharp_bookmakers, *settings.odds_bookmakers):
            rows = conn.execute(
                """
                SELECT * FROM odds_snapshots
                WHERE game_id = ? AND bookmaker = ? AND market = ?
                ORDER BY timestamp ASC, id ASC
                """,
                (game_id, book, market),
            ).fetchall()
            if rows:
                return book, [dict(r) for r in rows]
        rows = conn.execute(
            """
            SELECT * FROM odds_snapshots
            WHERE game_id = ? AND market = ?
            ORDER BY timestamp ASC, id ASC
            """,
            (game_id, market),
        ).fetchall()
        if not rows:
            return "pinnacle", []
        chosen = str(rows[-1]["bookmaker"])
        return chosen, [dict(r) for r in rows if r["bookmaker"] == chosen]

    @app.get("/")
    def root_status() -> dict[str, str]:
        return {"service": "edge-quant-api", "status": "ok"}

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        _ensure_db_exists()
        with db_session(db_path=target_db, read_only=True) as conn:
            games_cnt = conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]
            snaps_cnt = conn.execute("SELECT COUNT(*) FROM odds_snapshots").fetchone()[0]
            sigs_cnt = conn.execute("SELECT COUNT(*) FROM signals_log").fetchone()[0]
        return {
            "status": "ok",
            "db_path": str(target_db),
            "counts": {
                "games": games_cnt,
                "odds_snapshots": snaps_cnt,
                "signals_log": sigs_cnt,
            },
        }

    @app.post("/api/sync")
    def sync_live_market() -> dict[str, Any]:
        """Trigger an on-demand live refresh of odds, public splits, injuries, signals, and CLV."""
        _ensure_db_exists()
        if not sync_lock.acquire(blocking=False):
            return {
                "status": "already_running",
                "synced_at": datetime.now(timezone.utc).isoformat(),
            }
        try:
            odds_nfl = fetch_and_store_odds("NFL", db_path=target_db)
            odds_nba = fetch_and_store_odds("NBA", db_path=target_db)
            # Also refresh yesterday's ET NBA slate so finished games update scores/status & CLV
            if not settings.odds_api_key or settings.odds_api_key == "your_the_odds_api_key_here":
                yday_et = (datetime.now(ZoneInfo("America/New_York")).date() - timedelta(days=1)).strftime("%Y%m%d")
                try:
                    fetch_action_network_live_schedule_and_odds("NBA", date_str=yday_et, db_path=target_db)
                except Exception:
                    pass
            # Auto-refresh NBA team stats & B2B rest_days whenever the ET calendar rolls to a new gameday
            et_today = datetime.now(ZoneInfo("America/New_York")).date()
            with db_session(db_path=target_db, read_only=True) as conn:
                last_nba_ts = conn.execute(
                    "SELECT MAX(updated_at) FROM team_stats WHERE sport = 'NBA'"
                ).fetchone()[0]
            needs_nba_stats = True
            if last_nba_ts:
                try:
                    last_et = datetime.fromisoformat(str(last_nba_ts).replace("Z", "+00:00")).astimezone(
                        ZoneInfo("America/New_York")
                    ).date()
                    needs_nba_stats = last_et < et_today
                except Exception:
                    needs_nba_stats = True
            if needs_nba_stats:
                ingest_nba_stats(db_path=target_db)

            splits_nfl = scrape_public_splits("NFL", db_path=target_db)
            splits_nba = scrape_public_splits("NBA", db_path=target_db)
            context_updated = sync_game_context(db_path=target_db)
            injuries = ingest_injuries(db_path=target_db)
            # Refresh informational defensive context if missing or >12h old
            needs_def_ctx = True
            with db_session(db_path=target_db, read_only=True) as conn:
                try:
                    last_ctx_ts = conn.execute("SELECT MAX(updated_at) FROM team_defensive_context").fetchone()[0]
                    if last_ctx_ts:
                        age_hours = (
                            datetime.now(timezone.utc)
                            - datetime.fromisoformat(str(last_ctx_ts).replace("Z", "+00:00"))
                        ).total_seconds() / 3600.0
                        needs_def_ctx = age_hours >= 12.0
                except Exception:
                    needs_def_ctx = True
            if needs_def_ctx:
                try:
                    ingest_defensive_context(db_path=target_db)
                except Exception:
                    pass
            new_sigs = run_signal_evaluation(send_alerts=False, db_path=target_db)
            clv_updated = update_clv_records(db_path=target_db)
            return {
                "status": "ok",
                "synced_at": datetime.now(timezone.utc).isoformat(),
                "odds_snapshots": {"NFL": odds_nfl, "NBA": odds_nba},
                "splits": {"NFL": splits_nfl, "NBA": splits_nba},
                "context_updated": context_updated,
                "injuries": injuries,
                "new_signals": len(new_sigs),
                "clv_updated": clv_updated,
            }
        finally:
            sync_lock.release()

    @app.post("/api/cloud-sync")
    def cloud_sync_to_kv(
        authorization: str | None = Header(default=None),
        background: bool = Query(default=False),
    ) -> Any:
        """Authenticated cloud sync: restore DB from Cloudflare KV -> live sync -> push JSON + DB back to KV."""
        expected_secret = os.environ.get("SYNC_SECRET", "").strip()
        if not expected_secret:
            raise HTTPException(status_code=503, detail="SYNC_SECRET is not configured on server")

        token = ""
        if authorization and authorization.lower().startswith("bearer "):
            token = authorization[7:].strip()
        if not token or not hmac.compare_digest(token.encode("utf-8"), expected_secret.encode("utf-8")):
            raise HTTPException(status_code=401, detail="Unauthorized")

        if not sync_lock.acquire(blocking=False):
            payload = {
                "status": "already_running",
                "synced_at": datetime.now(timezone.utc).isoformat(),
            }
            return JSONResponse(payload, status_code=202 if background else 200)

        def _execute_cloud_sync() -> dict[str, Any]:
            try:
                from scripts.export_static import (
                    build_static_bundle,
                    push_bundle_to_worker,
                    restore_db_from_worker,
                    run_cloud_sync,
                )

                cf_worker_url = os.environ.get("CF_WORKER_URL", "").strip()
                restored = False
                if cf_worker_url:
                    restored = restore_db_from_worker(target_db, cf_worker_url, expected_secret)

                sync_summary = run_cloud_sync(db_path=target_db)
                files_map, meta = build_static_bundle(db_path=target_db)

                pushed = False
                if cf_worker_url:
                    pushed = push_bundle_to_worker(target_db, files_map, cf_worker_url, expected_secret)

                return {
                    "status": "ok",
                    "synced_at": meta["exported_at"],
                    "restored_from_kv": restored,
                    "pushed_to_kv": pushed,
                    "meta": meta,
                    "sync": sync_summary,
                }
            except Exception:
                logger.exception("Background cloud sync failed")
                raise
            finally:
                sync_lock.release()

        if background:
            def _bg_runner() -> None:
                try:
                    _execute_cloud_sync()
                except Exception:
                    # Already logged with traceback inside _execute_cloud_sync
                    pass

            threading.Thread(target=_bg_runner, name="cloud-sync-worker", daemon=True).start()
            return JSONResponse(
                {
                    "status": "started",
                    "started_at": datetime.now(timezone.utc).isoformat(),
                },
                status_code=202,
            )

        return _execute_cloud_sync()

    @app.get("/api/signals/active")
    def get_active_signals(
        sport: str | None = Query(default=None, pattern="^(NFL|NBA|nfl|nba)$"),
        market: str = Query(default="spreads", pattern="^(spreads|totals|spreads_1h|totals_1h)$"),
    ) -> dict[str, Any]:
        _ensure_db_exists()
        is_1h = market.endswith("_1h")
        period = "1h" if is_1h else "full"
        is_spread_market = market in ("spreads", "spreads_1h")
        now_iso = datetime.now(timezone.utc).isoformat()
        with db_session(db_path=target_db, read_only=True) as conn:
            if sport:
                games = conn.execute(
                    """
                    SELECT * FROM games
                    WHERE sport = ? AND status = 'scheduled' AND commence_time > ?
                    ORDER BY commence_time ASC
                    """,
                    (sport.upper(), now_iso),
                ).fetchall()
            else:
                games = conn.execute(
                    """
                    SELECT * FROM games
                    WHERE status = 'scheduled' AND commence_time > ?
                    ORDER BY commence_time ASC
                    """,
                    (now_iso,),
                ).fetchall()

            items: list[dict[str, Any]] = []
            for g_row in games:
                game = dict(g_row)
                gid = game["game_id"]
                sp = game["sport"]

                fair, home_injuries, away_injuries = _compute_fair_ro(
                    conn,
                    sp,
                    game["home_team"],
                    game["away_team"],
                    is_neutral=bool(game.get("is_neutral", 0)),
                    is_indoor=bool(game.get("is_indoor", 0)),
                    weather_condition=game.get("weather_condition"),
                    period=period,
                    commence_time=game.get("commence_time"),
                )
                book, snaps = _load_game_snapshots_ro(conn, gid, market=market)
                if not snaps:
                    continue

                split_row = conn.execute(
                    """
                    SELECT * FROM public_splits
                    WHERE game_id = ? AND market = ?
                    ORDER BY timestamp DESC, id DESC
                    LIMIT 1
                    """,
                    (gid, market),
                ).fetchone()
                split = dict(split_row) if split_row else None

                if is_spread_market:
                    mkt = evaluate_market_signals(
                        sport=sp, snapshots=snaps, latest_split=split, bookmaker=book, period=period
                    )
                    if not mkt:
                        continue

                    evaluated = evaluate_matchup(game, fair, mkt, market_type=market) if fair else None
                    fair_home = fair.fair_home_spread if fair else mkt.current_home_line
                    if is_1h:
                        edge_threshold = settings.nfl_1h_edge_threshold if sp == "NFL" else settings.nba_1h_edge_threshold
                    else:
                        edge_threshold = settings.nfl_edge_threshold if sp == "NFL" else settings.nba_edge_threshold
                    latest_snap = snaps[-1]

                    def _build_spread_side(s_key: str) -> dict[str, Any]:
                        is_h = s_key == "home"
                        team_name = game["home_team"] if is_h else game["away_team"]
                        m_line = mkt.current_home_line if is_h else round(-mkt.current_home_line, 2)
                        open_side = mkt.opening_home_line if is_h else round(-mkt.opening_home_line, 2)
                        f_line = fair_home if is_h else round(-fair_home, 2)
                        s_odds = latest_snap.get("home_odds") if is_h else latest_snap.get("away_odds")
                        # Positive edge_pts = statistical model favors this side
                        edge_pts = round(m_line - f_line, 2)
                        fair_ok = edge_pts >= edge_threshold
                        sharp_ok = bool(mkt.sharp_money_detected and mkt.sharp_side == s_key)
                        rlm_ok = bool(mkt.rlm_detected and mkt.rlm_side == s_key)
                        cover_p, _, _, ev_p, _ = simulate_spread_probability(
                            sp, f_line, m_line, s_odds, opening_side_line=open_side, period=period
                        )
                        return {
                            "key": s_key,
                            "team": team_name,
                            "label": f"{team_name} {m_line:+.1f}",
                            "market_line": m_line,
                            "opening_line": open_side,
                            "fair_line": f_line,
                            "odds": float(s_odds) if s_odds is not None else -110.0,
                            "edge_pts": edge_pts,
                            "bets_pct": mkt.home_bets_pct if is_h else mkt.away_bets_pct,
                            "money_pct": mkt.home_money_pct if is_h else mkt.away_money_pct,
                            "pillars": {
                                "fair_line": fair_ok,
                                "sharp_money": sharp_ok,
                                "rlm": rlm_ok,
                            },
                            "score": int(fair_ok) + int(sharp_ok) + int(rlm_ok),
                            "market_score": int(sharp_ok) + int(rlm_ok),
                            "cover_prob_pct": cover_p,
                            "ev_pct": ev_p,
                            "injured": bool(fair and (fair.home_injury_flag if is_h else fair.away_injury_flag)),
                        }

                    away_side_obj = _build_spread_side("away")
                    home_side_obj = _build_spread_side("home")
                    sides_ordered = sorted(
                        [away_side_obj, home_side_obj],
                        key=_side_sort_key,
                        reverse=True,
                    )
                    lead, opp = sides_ordered[0], sides_ordered[1]
                    side_key = lead["key"]
                    rec_team = lead["team"]
                    rec_line = lead["market_line"]
                    rec_fair = lead["fair_line"]
                    side_odds = lead["odds"]
                    stat_edge = round(lead["edge_pts"], 2)
                    fair_edge_ok = lead["pillars"]["fair_line"]
                    rec_side_injured = lead["injured"]

                    opp_labels = [
                        lbl
                        for cond, lbl in (
                            (opp["pillars"]["rlm"], "RLM"),
                            (opp["pillars"]["sharp_money"], "Sharp Money"),
                        )
                        if cond
                    ]

                    if mkt.injury_shock:
                        rec_tier = 0
                        stake_units = 0.0
                    elif lead["score"] == 3:
                        rec_tier = 1
                        stake_units = settings.tier1_stake_units
                    elif lead["score"] == 2 and not opp_labels:
                        rec_tier = 1 if fair_edge_ok else 2
                        stake_units = 0.75 if fair_edge_ok else 0.5
                    elif evaluated and evaluated.side_key == side_key:
                        rec_tier = evaluated.tier
                        stake_units = evaluated.stake_units
                    else:
                        rec_tier = 0
                        stake_units = 0.0

                    prob = compute_signal_verdict(
                        sport=sp,
                        side_fair_line=rec_fair,
                        side_market_line=rec_line,
                        side_odds=side_odds,
                        tier=rec_tier,
                        fair_edge_ok=fair_edge_ok,
                        opening_side_line=lead["opening_line"],
                        injury_shock=bool(mkt.injury_shock),
                        recommended_side_injured=rec_side_injured,
                        rlm_detected=lead["pillars"]["rlm"],
                        sharp_money_detected=lead["pillars"]["sharp_money"],
                        opposing_market_team=opp["team"] if opp_labels else None,
                        opposing_signals_label=" + ".join(opp_labels) if opp_labels else None,
                        period=period,
                    )
                    recommended_side_str = lead["label"]
                    fair_display_line = fair_home
                    notes_str = (
                        evaluated.notes
                        if (evaluated and evaluated.side_key == side_key)
                        else prob.verdict_reason
                    )
                    sides_payload = [
                        {k: v for k, v in s.items() if k not in ("market_score", "injured")}
                        for s in sides_ordered
                    ]
                else:
                    # Overs / Unders (totals or totals_1h) two-sided evaluation
                    mkt = evaluate_total_market_signals(
                        sport=sp, snapshots=snaps, latest_split=split, bookmaker=book, period=period
                    )
                    if not mkt:
                        continue

                    fair_tot = fair.fair_total if (fair and fair.fair_total is not None) else mkt.current_home_line
                    if is_1h:
                        tot_threshold = settings.nfl_1h_total_edge_threshold if sp == "NFL" else settings.nba_1h_total_edge_threshold
                    else:
                        tot_threshold = settings.nfl_total_edge_threshold if sp == "NFL" else settings.nba_total_edge_threshold
                    latest_snap = snaps[-1]

                    def _build_total_side(s_key: str) -> dict[str, Any]:
                        is_ov = s_key == "over"
                        lbl = "OVER" if is_ov else "UNDER"
                        m_line = mkt.current_home_line
                        s_odds = latest_snap.get("home_odds") if is_ov else latest_snap.get("away_odds")
                        edge_pts = round(fair_tot - m_line, 2) if is_ov else round(m_line - fair_tot, 2)
                        fair_ok = edge_pts >= tot_threshold
                        sharp_ok = bool(mkt.sharp_money_detected and mkt.sharp_side == s_key)
                        rlm_ok = bool(mkt.rlm_detected and mkt.rlm_side == s_key)
                        cover_p, _, _, ev_p, _ = simulate_total_probability(
                            sp, fair_tot, m_line, s_key, s_odds, opening_total=mkt.opening_home_line, period=period
                        )
                        return {
                            "key": s_key,
                            "team": lbl,
                            "label": f"{lbl} {m_line:.1f}",
                            "market_line": m_line,
                            "fair_line": fair_tot,
                            "odds": float(s_odds) if s_odds is not None else -110.0,
                            "edge_pts": edge_pts,
                            "bets_pct": mkt.home_bets_pct if is_ov else mkt.away_bets_pct,
                            "money_pct": mkt.home_money_pct if is_ov else mkt.away_money_pct,
                            "pillars": {
                                "fair_line": fair_ok,
                                "sharp_money": sharp_ok,
                                "rlm": rlm_ok,
                            },
                            "score": int(fair_ok) + int(sharp_ok) + int(rlm_ok),
                            "market_score": int(sharp_ok) + int(rlm_ok),
                            "cover_prob_pct": cover_p,
                            "ev_pct": ev_p,
                        }

                    over_obj = _build_total_side("over")
                    under_obj = _build_total_side("under")
                    sides_ordered = sorted(
                        [over_obj, under_obj],
                        key=_side_sort_key,
                        reverse=True,
                    )
                    lead, opp = sides_ordered[0], sides_ordered[1]
                    side_key = lead["key"]
                    rec_team = lead["team"]
                    rec_line = lead["market_line"]
                    rec_fair = lead["fair_line"]
                    side_odds = lead["odds"]
                    stat_edge = round(lead["edge_pts"], 2)
                    fair_edge_ok = lead["pillars"]["fair_line"]
                    rlm_confirms = lead["pillars"]["rlm"]
                    sharp_confirms = lead["pillars"]["sharp_money"]

                    opp_labels = [
                        lbl
                        for cond, lbl in (
                            (opp["pillars"]["rlm"], "RLM"),
                            (opp["pillars"]["sharp_money"], "Sharp Money"),
                        )
                        if cond
                    ]
                    tot_adverse = 1.0 if is_1h else 1.5
                    market_against = (side_key == "over" and mkt.line_move <= -tot_adverse) or (
                        side_key == "under" and mkt.line_move >= tot_adverse
                    )

                    if mkt.injury_shock or opp_labels:
                        rec_tier = 0
                        stake_units = 0.0
                        notes_str = "Bloqueada: Injury Shock o mercado sharp en contra"
                    elif lead["score"] == 3:
                        rec_tier = 1
                        stake_units = settings.tier1_stake_units
                        notes_str = "Total Tier 1 (3/3): Línea Real + Sharp + RLM"
                    elif lead["score"] == 2:
                        rec_tier = 1 if fair_edge_ok else 2
                        stake_units = 0.75 if fair_edge_ok else 0.5
                        notes_str = "Total 2/3: Apostar con más cuidado"
                    elif fair_edge_ok and stat_edge >= round(tot_threshold * settings.tier2_edge_multiplier, 2) and not market_against:
                        rec_tier = 2
                        stake_units = settings.tier2_stake_units
                        notes_str = "Total Tier 2 (1/3): Solo Línea Real estadística"
                    else:
                        rec_tier = 0
                        stake_units = 0.0
                        notes_str = "Watchlist Totals — sin confluencia suficiente"

                    any_injured = bool(fair and (fair.home_injury_flag or fair.away_injury_flag))
                    prob = compute_total_verdict(
                        sport=sp,
                        fair_total=fair_tot,
                        market_total=mkt.current_home_line,
                        side=side_key,
                        side_odds=side_odds,
                        tier=rec_tier,
                        fair_edge_ok=fair_edge_ok,
                        opening_total=mkt.opening_home_line,
                        injury_shock=bool(mkt.injury_shock),
                        any_team_injured=any_injured,
                        rlm_detected=rlm_confirms,
                        sharp_money_detected=sharp_confirms,
                        opposing_side_label=opp["team"] if opp_labels else None,
                        opposing_signals_label=" + ".join(opp_labels) if opp_labels else None,
                        period=period,
                    )
                    recommended_side_str = lead["label"]
                    fair_display_line = fair_tot
                    sides_payload = [
                        {k: v for k, v in s.items() if k != "market_score"}
                        for s in sides_ordered
                    ]

                # Joint Student-t 10,000-sim score pair derivation for coherent Moneyline + projected score
                default_tot = (22.0 if sp == "NFL" else 112.0) if is_1h else (45.0 if sp == "NFL" else 222.0)
                fair_sp_val = fair.fair_home_spread if fair else (mkt.current_home_line if is_spread_market else 0.0)
                fair_tot_val = fair.fair_total if (fair and fair.fair_total is not None) else (
                    mkt.current_home_line if not is_spread_market else default_tot
                )
                open_sp_val = mkt.opening_home_line if is_spread_market else None
                open_tot_val = mkt.opening_home_line if not is_spread_market else None
                _, _, joint_sim = simulate_joint_scores(
                    sport=sp,
                    fair_home_spread=fair_sp_val,
                    fair_total=fair_tot_val,
                    opening_home_spread=open_sp_val,
                    opening_total=open_tot_val,
                    period=period,
                )
                ml_row = conn.execute(
                    """
                    SELECT home_odds, away_odds, bookmaker FROM moneyline_odds
                    WHERE game_id = ? AND home_odds IS NOT NULL AND away_odds IS NOT NULL
                    ORDER BY CASE bookmaker WHEN 'pinnacle' THEN 0 WHEN 'consensus' THEN 1 WHEN 'draftkings' THEN 2 ELSE 3 END,
                             timestamp DESC, id DESC
                    LIMIT 1
                    """,
                    (gid,),
                ).fetchone()
                ml_home_odds = float(ml_row["home_odds"]) if (ml_row and ml_row["home_odds"] is not None) else None
                ml_away_odds = float(ml_row["away_odds"]) if (ml_row and ml_row["away_odds"] is not None) else None
                moneyline_payload = {
                    "projected_home_pts": joint_sim.projected_home_pts,
                    "projected_away_pts": joint_sim.projected_away_pts,
                    "home_win_prob_pct": joint_sim.home_win_prob_pct,
                    "away_win_prob_pct": joint_sim.away_win_prob_pct,
                    "home_fair_odds": joint_sim.home_fair_ml_odds,
                    "away_fair_odds": joint_sim.away_fair_ml_odds,
                    "home_market_odds": ml_home_odds,
                    "away_market_odds": ml_away_odds,
                    "home_ev_pct": compute_moneyline_ev(joint_sim.home_win_prob_pct, ml_home_odds),
                    "away_ev_pct": compute_moneyline_ev(joint_sim.away_win_prob_pct, ml_away_odds),
                }

                items.append(
                    {
                        "game_id": gid,
                        "market": market,
                        "sport": sp,
                        "home_team": game["home_team"],
                        "away_team": game["away_team"],
                        "commence_time": game["commence_time"],
                        "status": game["status"],
                        "bookmaker": mkt.bookmaker,
                        "opening_line": mkt.opening_home_line,
                        "current_line": mkt.current_home_line,
                        "line_move": mkt.line_move,
                        "fair_line": fair_display_line,
                        "fair_total": fair.fair_total if fair else None,
                        "moneyline": moneyline_payload,
                        "stat_edge": stat_edge,
                        "recommended_side": recommended_side_str,
                        "recommended_team": rec_team,
                        "side_key": side_key,
                        "side_fair_line": rec_fair,
                        "side_market_line": rec_line,
                        "side_odds": prob.side_odds,
                        "simulations": prob.simulations,
                        "cover_prob_pct": prob.cover_prob_pct,
                        "push_prob_pct": prob.push_prob_pct,
                        "implied_prob_pct": prob.implied_prob_pct,
                        "ev_pct": prob.ev_pct,
                        "kelly_units": prob.kelly_units,
                        "confluence_score": prob.confluence_score,
                        "confluence_pillars": prob.confluence_pillars,
                        "confluence_label": prob.confluence_label,
                        "confidence_score": prob.confidence_score,
                        "confidence_tier": prob.confidence_tier,
                        "confidence_label": prob.confidence_label,
                        "sides": sides_payload,
                        "verdict": prob.verdict,
                        "verdict_reason": prob.verdict_reason,
                        "tier": rec_tier,
                        "stake_units": stake_units,
                        "rlm_detected": bool(mkt.rlm_detected),
                        "rlm_side": mkt.rlm_side,
                        "sharp_money_detected": bool(mkt.sharp_money_detected),
                        "sharp_side": mkt.sharp_side,
                        "money_diff_pct": mkt.money_diff_pct,
                        "injury_shock": bool(mkt.injury_shock),
                        "key_number_crossed": mkt.key_number_crossed,
                        "home_bets_pct": mkt.home_bets_pct,
                        "away_bets_pct": mkt.away_bets_pct,
                        "home_money_pct": mkt.home_money_pct,
                        "away_money_pct": mkt.away_money_pct,
                        "home_rest_days": fair.home_rest_days if fair else None,
                        "away_rest_days": fair.away_rest_days if fair else None,
                        "rest_adjustment": fair.rest_adjustment if fair else 0.0,
                        "is_neutral": bool(game.get("is_neutral", 0)),
                        "is_indoor": bool(game.get("is_indoor", 0)),
                        "weather_condition": game.get("weather_condition"),
                        "travel_adjustment": fair.travel_adjustment if fair else 0.0,
                        "weather_total_adjustment": fair.weather_total_adjustment if fair else 0.0,
                        "home_injury_flag": bool(fair.home_injury_flag) if fair else False,
                        "away_injury_flag": bool(fair.away_injury_flag) if fair else False,
                        "home_injury_impact": fair.home_injury_impact if fair else 0.0,
                        "away_injury_impact": fair.away_injury_impact if fair else 0.0,
                        "injury_adjustment": fair.injury_adjustment if fair else 0.0,
                        "home_injuries": home_injuries,
                        "away_injuries": away_injuries,
                        "home_defensive_context": _get_team_defensive_context_ro(conn, sp, game["home_team"]),
                        "away_defensive_context": _get_team_defensive_context_ro(conn, sp, game["away_team"]),
                        "notes": notes_str,
                        "sparkline": [
                            {
                                "timestamp": s["timestamp"],
                                "home_line": s["home_line"],
                                "is_opening": bool(s["is_opening"]),
                                "is_closing": bool(s["is_closing"]),
                            }
                            for s in snaps
                        ],
                    }
                )

            # Sort: 3/3 Very High PICKs first, then 2/3 High PICKs, then 1/3 Value (0.5u) MAYBE, then SKIP
            items.sort(
                key=lambda x: (
                    0 if x["verdict"] == "PICK" else (1 if x["verdict"] == "MAYBE" else (3 if x["injury_shock"] else 2)),
                    -x["confluence_score"],
                    -x["confidence_score"],
                    -x["stat_edge"],
                )
            )

            tier1_count = sum(1 for x in items if x["tier"] == 1)
            max_edge = max((x["stat_edge"] for x in items if not x["injury_shock"]), default=0.0)
            avg_active_edge = (
                round(
                    sum(x["stat_edge"] for x in items if x["tier"] in (1, 2))
                    / max(1, sum(1 for x in items if x["tier"] in (1, 2))),
                    2,
                )
                if any(x["tier"] in (1, 2) for x in items)
                else 0.0
            )

        return {
            "market": market,
            "count": len(items),
            "summary": {
                "tier1_count": tier1_count,
                "tier2_count": sum(1 for x in items if x["tier"] == 2),
                "blocked_count": sum(1 for x in items if x["injury_shock"]),
                "pick_count": sum(1 for x in items if x["verdict"] == "PICK"),
                "maybe_count": sum(1 for x in items if x["verdict"] == "MAYBE"),
                "skip_count": sum(1 for x in items if x["verdict"] == "SKIP"),
                "confluence_3_count": sum(1 for x in items if x["confluence_score"] == 3 and x["verdict"] != "SKIP"),
                "confluence_2_count": sum(1 for x in items if x["confluence_score"] == 2 and x["verdict"] != "SKIP"),
                "max_edge": round(max_edge, 2),
                "avg_signal_edge": avg_active_edge,
            },
            "signals": items,
        }

    @app.get("/api/odds/history/{game_id}")
    def get_odds_history(
        game_id: str,
        market: str = Query(default="spreads", pattern="^(spreads|totals|spreads_1h|totals_1h)$"),
    ) -> dict[str, Any]:
        _ensure_db_exists()
        period = "1h" if market.endswith("_1h") else "full"
        with db_session(db_path=target_db, read_only=True) as conn:
            game_row = conn.execute("SELECT * FROM games WHERE game_id = ?", (game_id,)).fetchone()
            if not game_row:
                raise HTTPException(status_code=404, detail=f"Game '{game_id}' not found")
            game = dict(game_row)

            primary_book, primary_snaps = _load_game_snapshots_ro(conn, game_id, market=market)
            all_snaps = conn.execute(
                """
                SELECT id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing
                FROM odds_snapshots
                WHERE game_id = ? AND market = ?
                ORDER BY timestamp ASC, id ASC
                """,
                (game_id, market),
            ).fetchall()

            splits = conn.execute(
                """
                SELECT timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct
                FROM public_splits
                WHERE game_id = ? AND market = ?
                ORDER BY timestamp ASC, id ASC
                """,
                (game_id, market),
            ).fetchall()

            fair, home_injuries, away_injuries = _compute_fair_ro(
                conn,
                game["sport"],
                game["home_team"],
                game["away_team"],
                is_neutral=bool(game.get("is_neutral", 0)),
                is_indoor=bool(game.get("is_indoor", 0)),
                weather_condition=game.get("weather_condition"),
                period=period,
            )

        opening_line = primary_snaps[0]["home_line"] if primary_snaps else None
        current_line = primary_snaps[-1]["home_line"] if primary_snaps else None
        closing_snap = next((s for s in reversed(primary_snaps) if s.get("is_closing")), None)

        by_bookmaker: dict[str, list[dict[str, Any]]] = {}
        for r in all_snaps:
            d = dict(r)
            d["is_opening"] = bool(d["is_opening"])
            d["is_closing"] = bool(d["is_closing"])
            by_bookmaker.setdefault(d["bookmaker"], []).append(d)

        return {
            "game": game,
            "primary_bookmaker": primary_book,
            "fair_home_spread": fair.fair_home_spread if fair else None,
            "fair_total": fair.fair_total if fair else None,
            "fair_components": fair.components if fair else {},
            "home_injury_flag": bool(fair.home_injury_flag) if fair else False,
            "away_injury_flag": bool(fair.away_injury_flag) if fair else False,
            "injury_adjustment": fair.injury_adjustment if fair else 0.0,
            "home_injuries": home_injuries,
            "away_injuries": away_injuries,
            "opening_home_line": opening_line,
            "current_home_line": current_line,
            "closing_home_line": closing_snap["home_line"] if closing_snap else None,
            "history": [
                {
                    "timestamp": s["timestamp"],
                    "bookmaker": s["bookmaker"],
                    "home_line": s["home_line"],
                    "home_odds": s["home_odds"],
                    "away_line": s["away_line"],
                    "away_odds": s["away_odds"],
                    "is_opening": bool(s["is_opening"]),
                    "is_closing": bool(s["is_closing"]),
                }
                for s in primary_snaps
            ],
            "by_bookmaker": by_bookmaker,
            "splits_history": [dict(s) for s in splits],
        }

    @app.get("/api/quiniela/nfl")
    def get_nfl_quiniela() -> dict[str, Any]:
        """Return quantitative Noviquiniela probabilities & underlying model params for all upcoming NFL games."""
        _ensure_db_exists()
        now_iso = datetime.now(timezone.utc).isoformat()
        with db_session(db_path=target_db, read_only=True) as conn:
            games = conn.execute(
                """
                SELECT * FROM games
                WHERE sport = 'NFL' AND status = 'scheduled' AND commence_time > ?
                ORDER BY commence_time ASC
                """,
                (now_iso,),
            ).fetchall()

            entries: list[dict[str, Any]] = []
            for g_row in games:
                game = dict(g_row)
                gid = game["game_id"]
                fair_full, _, _ = _compute_fair_ro(
                    conn,
                    "NFL",
                    game["home_team"],
                    game["away_team"],
                    is_neutral=bool(game.get("is_neutral", 0)),
                    is_indoor=bool(game.get("is_indoor", 0)),
                    weather_condition=game.get("weather_condition"),
                    period="full",
                )
                if not fair_full:
                    continue
                h_prof = _get_team_half_profile_ro(conn, "NFL", game["home_team"])
                a_prof = _get_team_half_profile_ro(conn, "NFL", game["away_team"])
                fair_1h = calculate_first_half_fair_line(fair_full, h_prof, a_prof)

                _, sp_snaps = _load_game_snapshots_ro(conn, gid, market="spreads")
                _, tot_snaps = _load_game_snapshots_ro(conn, gid, market="totals")
                _, sp1h_snaps = _load_game_snapshots_ro(conn, gid, market="spreads_1h")
                _, tot1h_snaps = _load_game_snapshots_ro(conn, gid, market="totals_1h")

                def _opening_val(snaps_list: list[dict[str, Any]]) -> float | None:
                    valid = [s for s in snaps_list if s.get("home_line") is not None]
                    if not valid:
                        return None
                    op = next((s for s in valid if s.get("is_opening")), valid[0])
                    return float(op["home_line"])

                def _current_val(snaps_list: list[dict[str, Any]]) -> float | None:
                    valid = [s for s in snaps_list if s.get("home_line") is not None]
                    if not valid:
                        return None
                    return float(valid[-1]["home_line"])

                # Fetch latest live moneyline odds & team_stats for calibrated no-vig Quiniela v2
                ml_row = conn.execute(
                    """
                    SELECT home_odds, away_odds FROM moneyline_odds
                    WHERE game_id = ?
                    ORDER BY CASE WHEN bookmaker = 'consensus' THEN 0 ELSE 1 END, timestamp DESC, id DESC
                    LIMIT 1
                    """,
                    (gid,),
                ).fetchone()
                h_ml = float(ml_row["home_odds"]) if (ml_row and ml_row["home_odds"] is not None) else None
                a_ml = float(ml_row["away_odds"]) if (ml_row and ml_row["away_odds"] is not None) else None

                h_stats_row = conn.execute(
                    "SELECT * FROM team_stats WHERE sport = 'NFL' AND team = ? ORDER BY updated_at DESC, id DESC LIMIT 1",
                    (game["home_team"],),
                ).fetchone()
                a_stats_row = conn.execute(
                    "SELECT * FROM team_stats WHERE sport = 'NFL' AND team = ? ORDER BY updated_at DESC, id DESC LIMIT 1",
                    (game["away_team"],),
                ).fetchone()

                entries.append(
                    compute_nfl_quiniela_game(
                        game_id=gid,
                        home_team=game["home_team"],
                        away_team=game["away_team"],
                        commence_time=game["commence_time"],
                        fair_home_spread=fair_full.fair_home_spread,
                        fair_total=fair_full.fair_total if fair_full.fair_total is not None else 44.5,
                        fair_home_spread_1h=fair_1h.fair_home_spread,
                        fair_total_1h=fair_1h.fair_total if fair_1h.fair_total is not None else 22.0,
                        opening_home_spread=_opening_val(sp_snaps),
                        opening_total=_opening_val(tot_snaps),
                        opening_home_spread_1h=_opening_val(sp1h_snaps),
                        opening_total_1h=_opening_val(tot1h_snaps),
                        market_home_spread=_current_val(sp_snaps),
                        market_total=_current_val(tot_snaps),
                        market_home_spread_1h=_current_val(sp1h_snaps),
                        market_total_1h=_current_val(tot1h_snaps),
                        home_ml_odds=h_ml,
                        away_ml_odds=a_ml,
                        is_indoor=bool(game.get("is_indoor", 0)),
                        weather_condition=game.get("weather_condition"),
                        home_team_stats=dict(h_stats_row) if h_stats_row else None,
                        away_team_stats=dict(a_stats_row) if a_stats_row else None,
                        home_profile=h_prof,
                        away_profile=a_prof,
                    )
                )

        return {
            "sport": "NFL",
            "count": len(entries),
            "model_meta": get_quiniela_model_meta(),
            "games": entries,
        }

    @app.get("/api/validation/clv")
    def get_clv_validation(
        market: str = Query(default="spreads", pattern="^(spreads|spreads_1h)$"),
    ) -> dict[str, Any]:
        _ensure_db_exists()
        is_1h = market == "spreads_1h"
        with db_session(db_path=target_db, read_only=True) as conn:
            rows = conn.execute(
                """
                SELECT s.*, g.sport, g.home_team, g.away_team, g.commence_time, g.status,
                       g.home_score, g.away_score, g.home_score_1h, g.away_score_1h
                FROM signals_log s
                JOIN games g ON g.game_id = s.game_id
                WHERE s.clv_points IS NOT NULL
                  AND COALESCE(s.market, 'spreads') = ?
                  AND s.injury_shock_blocked = 0
                  AND s.stake_units > 0
                ORDER BY s.timestamp ASC, s.id ASC
                """,
                (market,),
            ).fetchall()

            records: list[dict[str, Any]] = []
            seen_games: set[str] = set()
            for r in rows:
                gid = str(r["game_id"])
                if gid in seen_games:
                    continue
                seen_games.add(gid)
                d = dict(r)
                # For 1H audit, grade against 1H half scores (Q1 + Q2)
                if is_1h:
                    d["home_score"] = d.get("home_score_1h")
                    d["away_score"] = d.get("away_score_1h")
                # Apples-to-apples baseline: compare fair_line vs market_line_at_signal (same injury state) vs closing_line
                d["opening_line"] = float(d["market_line_at_signal"])
                records.append(d)

        def _evaluate_bet_outcome(r: dict[str, Any]) -> tuple[str | None, float]:
            """Compute ATS win/loss/push and unit profit assuming -110 standard juice."""
            hs, as_ = r.get("home_score"), r.get("away_score")
            if hs is None or as_ is None:
                return None, 0.0
            rec_lower = str(r["recommended_side"]).lower()
            is_home = str(r["home_team"]).lower() in rec_lower
            margin = (int(hs) - int(as_)) if is_home else (int(as_) - int(hs))
            adjusted = margin + float(r["market_line_at_signal"])
            stake = float(r["stake_units"])
            if adjusted > 0:
                return "win", round(stake * (100.0 / 110.0), 3)
            if adjusted < 0:
                return "loss", round(-stake, 3)
            return "push", 0.0

        def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
            n = len(subset)
            if n == 0:
                return {
                    "count": 0,
                    "positive_clv_pct": 0.0,
                    "avg_clv_points": 0.0,
                    "win_rate_pct": 0.0,
                    "roi_pct": 0.0,
                    "net_units": 0.0,
                    "mae_vs_opening": 0.0,
                    "mae_vs_closing": 0.0,
                }
            pos = sum(1 for r in subset if float(r["clv_points"]) > 0)
            avg_clv = sum(float(r["clv_points"]) for r in subset) / n
            mae_open = sum(abs(float(r["fair_line"]) - float(r["opening_line"])) for r in subset) / n
            mae_close = sum(abs(float(r["fair_line"]) - float(r["closing_line"])) for r in subset) / n
            wins = losses = 0
            risked = net = 0.0
            for r in subset:
                outcome, profit = _evaluate_bet_outcome(r)
                if outcome in ("win", "loss"):
                    risked += float(r["stake_units"])
                    net += profit
                    if outcome == "win":
                        wins += 1
                    else:
                        losses += 1
            decided = wins + losses
            return {
                "count": n,
                "positive_clv_pct": round((pos / n) * 100.0, 1),
                "avg_clv_points": round(avg_clv, 2),
                "win_rate_pct": round((wins / decided) * 100.0, 1) if decided else 0.0,
                "roi_pct": round((net / risked) * 100.0, 1) if risked > 0 else 0.0,
                "net_units": round(net, 2),
                "mae_vs_opening": round(mae_open, 2),
                "mae_vs_closing": round(mae_close, 2),
            }

        nfl_rows = [r for r in records if r["sport"] == "NFL"]
        nba_rows = [r for r in records if r["sport"] == "NBA"]
        stats_only = [r for r in records if not r["rlm_detected"] and not r["sharp_money_detected"]]
        stats_plus_market = [r for r in records if r["rlm_detected"] or r["sharp_money_detected"]]

        recent_signals_payload: list[dict[str, Any]] = []
        ordered_recent = sorted(
            records,
            key=lambda r: (str(r.get("commence_time") or r["timestamp"]), str(r["timestamp"]), int(r["id"])),
            reverse=True,
        )[:100]
        for r in ordered_recent:
            outcome, profit = _evaluate_bet_outcome(r)
            recent_signals_payload.append(
                {
                    "id": r["id"],
                    "sport": r["sport"],
                    "game_id": r["game_id"],
                    "matchup": f"{r['away_team']} @ {r['home_team']}",
                    "recommended_side": r["recommended_side"],
                    "fair_line": round(float(r["fair_line"]), 2),
                    "market_line_at_signal": float(r["market_line_at_signal"]),
                    "closing_line": float(r["closing_line"]),
                    "clv_points": float(r["clv_points"]),
                    "rlm_detected": bool(r["rlm_detected"]),
                    "sharp_money_detected": bool(r["sharp_money_detected"]),
                    "tier": int(r["tier"]),
                    "stake_units": float(r["stake_units"]),
                    "bookmaker": str(r.get("bookmaker") or "consensus"),
                    "home_score": r.get("home_score"),
                    "away_score": r.get("away_score"),
                    "outcome": outcome,
                    "profit_units": round(profit, 2),
                    "commence_time": r.get("commence_time"),
                    "timestamp": r["timestamp"],
                }
            )

        return {
            "overall": _agg(records),
            "by_sport": {
                "NFL": _agg(nfl_rows),
                "NBA": _agg(nba_rows),
            },
            "breakdown": {
                "stats_only": _agg(stats_only),
                "stats_plus_market": _agg(stats_plus_market),
            },
            "targets": {
                "min_sample_size": 150,
                "positive_clv_pct_target": 55.0,
                "nfl_avg_clv_target": 0.5,
                "nba_avg_clv_target": 0.7,
            },
            "recent_signals": recent_signals_payload,
        }

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.server:app", host=settings.api_host, port=settings.api_port, reload=False)
