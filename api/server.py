"""FastAPI read-only bridge serving SQLite (WAL) signals, odds history, and CLV analytics."""

from __future__ import annotations

import dataclasses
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
from engine.evaluator import (
    fair_only_block_note,
    side_markets_allow_tier2_fair_only,
    totals_allow_tier2_fair_only,
)
from engine.fair_line import (
    _safe_rest_days,
    calculate_first_half_fair_line,
    calculate_nba_fair_line,
    calculate_nfl_fair_line,
    calculate_nhl_fair_line,
    compute_nba_league_avg_game_injury_from_rows,
    compute_nba_league_injury_off_share_from_rows,
    compute_nba_team_injury_def_from_rows,
    get_game_rest_days,
)
from engine.market_signals import (
    STALE_CONSENSUS_REASON,
    evaluate_market_signals,
    evaluate_moneyline_market_signals,
    evaluate_total_market_signals,
    with_live_quote,
)
from engine.probability import (
    american_to_decimal_profit,
    OPENING_PRIOR_WEIGHT,
    OPENING_PRIOR_WEIGHT_BY_SPORT,
    compute_moneyline_ev,
    compute_moneyline_verdict,
    compute_signal_verdict,
    compute_total_verdict,
    no_vig_implied_probs,
    model_projected_scores,
    simulate_joint_scores,
    simulate_spread_probability,
    simulate_total_probability,
)
from engine.model_versions import signal_model_version
from engine.quiniela import compute_nfl_quiniela_game, get_quiniela_model_meta
from ingestors.defensive_context import ingest_defensive_context
from ingestors.matchup_stats import load_team_matchup_stats
from ingestors.game_context import sync_game_context
from ingestors.injuries import ingest_injuries
from ingestors.odds_api import fetch_action_network_live_schedule_and_odds, fetch_and_store_odds, parse_utc
from ingestors.splits_scraper import scrape_public_splits
from ingestors.stats_nba import ingest_nba_stats, nba_ot48_status
from ingestors.stats_nhl import fetch_nhl_confirmed_goalies, ingest_nhl_stats
from ingestors.team_names import get_team_abbr
from validation.clv_tracker import (
    clv_bucket_stats,
    clv_unit_for,
    parse_label_american_odds,
    quality_flag_counts,
    selection_bias_kpis,
    update_clv_records,
)
from validation.last_signals import is_actionable, load_last_signals, sibling_market, state_at_start


def _real_odds(odds: Any) -> float | None:
    """Return float American odds, or None when missing/zero/invalid (prices are never assumed to be -110)."""
    if odds is None:
        return None
    try:
        val = float(odds)
    except (TypeError, ValueError):
        return None
    return val if val != 0.0 else None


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
    sp_u = sport.upper()
    cap = 4.5 if sp_u == "NFL" else (0.75 if sp_u == "NHL" else 5.0)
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


def _get_team_recent_games_ro(conn: Any, sport: str, team: str, limit: int = 10) -> list[dict[str, Any]]:
    try:
        sp_u = sport.upper()
        rows = conn.execute(
            """
            SELECT
                t.game_date, t.opponent, t.is_home, t.team_score, t.opp_score,
                (
                    -- Exact 1H score from the final `games` row (Action Network linescore).
                    -- UTC commence_time can roll to the next calendar day for night games.
                    SELECT CASE WHEN t.is_home = 1 THEN g.home_score_1h ELSE g.away_score_1h END
                    FROM games g
                    WHERE g.sport = t.sport
                      AND g.status = 'final'
                      AND g.home_score_1h IS NOT NULL AND g.away_score_1h IS NOT NULL
                      AND g.home_team = CASE WHEN t.is_home = 1 THEN t.team ELSE t.opponent END
                      AND g.away_team = CASE WHEN t.is_home = 1 THEN t.opponent ELSE t.team END
                      AND substr(g.commence_time, 1, 10) BETWEEN t.game_date AND date(t.game_date, '+1 day')
                    ORDER BY substr(g.commence_time, 1, 10) ASC
                    LIMIT 1
                ) AS team_score_1h,
                (
                    SELECT CASE WHEN t.is_home = 1 THEN g.away_score_1h ELSE g.home_score_1h END
                    FROM games g
                    WHERE g.sport = t.sport
                      AND g.status = 'final'
                      AND g.home_score_1h IS NOT NULL AND g.away_score_1h IS NOT NULL
                      AND g.home_team = CASE WHEN t.is_home = 1 THEN t.team ELSE t.opponent END
                      AND g.away_team = CASE WHEN t.is_home = 1 THEN t.opponent ELSE t.team END
                      AND substr(g.commence_time, 1, 10) BETWEEN t.game_date AND date(t.game_date, '+1 day')
                    ORDER BY substr(g.commence_time, 1, 10) ASC
                    LIMIT 1
                ) AS opp_score_1h
            FROM team_recent_games t
            WHERE t.sport = ? AND t.team = ?
            ORDER BY t.game_date DESC, t.id DESC
            LIMIT ?
            """,
            (sp_u, team, int(limit)),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in reversed(rows):
            item: dict[str, Any] = {
                "d": str(r["game_date"])[5:],
                "opp": get_team_abbr(sp_u, str(r["opponent"])),
                "h": int(r["is_home"]),
                "pf": int(r["team_score"]),
                "pa": int(r["opp_score"]),
            }
            if r["team_score_1h"] is not None and r["opp_score_1h"] is not None:
                item["pf1"] = int(r["team_score_1h"])
                item["pa1"] = int(r["opp_score_1h"])
            out.append(item)
        return out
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

def _get_nba_league_avg_game_injury_ro(conn: Any) -> float | None:
    rows = conn.execute(
        """
        SELECT team, COALESCE(SUM(impact_points), 0.0) AS team_sum
        FROM team_injuries
        WHERE sport = 'NBA'
        GROUP BY team
        """
    ).fetchall()
    return compute_nba_league_avg_game_injury_from_rows(rows)

def _get_nba_injury_split_ro(
    conn: Any, home_team: str, away_team: str
) -> tuple[float | None, float | None, float | None]:
    """(home DEF, away DEF, league offensive share phi) for the NBA totals injury split (parity with evaluator)."""
    rows = conn.execute(
        "SELECT team, impact_points, impact_def FROM team_injuries WHERE sport = 'NBA'"
    ).fetchall()
    return (
        compute_nba_team_injury_def_from_rows([r for r in rows if r["team"] == home_team]),
        compute_nba_team_injury_def_from_rows([r for r in rows if r["team"] == away_team]),
        compute_nba_league_injury_off_share_from_rows(rows),
    )

def _get_nhl_league_avg_goals_ro(conn: Any) -> float | None:
    rows = conn.execute(
        """
        SELECT t.off_metric
        FROM team_stats t
        INNER JOIN (
            SELECT team, MAX(id) AS max_id
            FROM team_stats
            WHERE sport = 'NHL'
            GROUP BY team
        ) latest ON t.id = latest.max_id
        WHERE t.off_metric IS NOT NULL
        """
    ).fetchall()
    if len(rows) < 10:
        return None
    return sum(float(r["off_metric"]) for r in rows) / len(rows)

def _get_nhl_game_goalies_ro(
    conn: Any, game_id: str, home_team: str, away_team: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, float | None, float | None]:
    """Return (home_goalie, away_goalie, home_starter_gsax, away_starter_gsax)."""
    h_g = a_g = None
    h_base = a_base = None
    try:
        g_rows = conn.execute(
            "SELECT * FROM nhl_game_goalies WHERE game_id = ?",
            (game_id,),
        ).fetchall()
        for r in g_rows:
            d = dict(r)
            if d["team"] == home_team:
                h_g = d
            elif d["team"] == away_team:
                a_g = d
        for t_name, setter in ((home_team, "h"), (away_team, "a")):
            st_row = conn.execute(
                """
                SELECT goalie_name, gsax_per_60, save_pct, games_played
                FROM nhl_team_goalies
                WHERE team = ?
                ORDER BY is_starter DESC, icetime_sec DESC
                LIMIT 1
                """,
                (t_name,),
            ).fetchone()
            if st_row:
                if setter == "h":
                    h_base = float(st_row["gsax_per_60"])
                    if h_g is None:
                        h_g = {
                            "goalie_name": st_row["goalie_name"],
                            "is_confirmed": 0,
                            "gsax_per_60": h_base,
                            "save_pct": st_row["save_pct"],
                            "games_played": st_row["games_played"],
                        }
                else:
                    a_base = float(st_row["gsax_per_60"])
                    if a_g is None:
                        a_g = {
                            "goalie_name": st_row["goalie_name"],
                            "is_confirmed": 0,
                            "gsax_per_60": a_base,
                            "save_pct": st_row["save_pct"],
                            "games_played": st_row["games_played"],
                        }
    except Exception:
        pass
    return h_g, a_g, h_base, a_base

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
    game_id: str | None = None,
) -> tuple[Any | None, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    hs = _get_latest_team_stats_ro(conn, sport, home_team)
    as_ = _get_latest_team_stats_ro(conn, sport, away_team)
    h_imp, h_injs, h_injs_all = _get_team_injuries_ro(conn, sport, home_team)
    a_imp, a_injs, a_injs_all = _get_team_injuries_ro(conn, sport, away_team)
    if not hs or not as_:
        return None, h_injs, a_injs, None
    sport_upper = sport.upper()
    nhl_ctx: dict[str, Any] | None = None
    h_prof = _get_team_half_profile_ro(conn, sport_upper, home_team) if (sport_upper == "NFL" or period == "1h") else None
    a_prof = _get_team_half_profile_ro(conn, sport_upper, away_team) if (sport_upper == "NFL" or period == "1h") else None
    if sport_upper == "NBA":
        hs = dict(hs)
        as_ = dict(as_)
        hs["rest_days"] = get_game_rest_days(
            conn, "NBA", home_team, commence_time, _safe_rest_days(hs.get("rest_days"), 1)
        )
        as_["rest_days"] = get_game_rest_days(
            conn, "NBA", away_team, commence_time, _safe_rest_days(as_.get("rest_days"), 1)
        )
        lg_rtg, lg_pace = _get_nba_league_avgs_ro(conn)
        lg_inj = _get_nba_league_avg_game_injury_ro(conn)
        h_def, a_def, lg_off_share = _get_nba_injury_split_ro(conn, home_team, away_team)
        fair = calculate_nba_fair_line(
            hs,
            as_,
            home_injury_impact=h_imp,
            away_injury_impact=a_imp,
            is_neutral=is_neutral,
            league_avg_rtg=lg_rtg,
            league_avg_pace=lg_pace,
            league_avg_game_injury=lg_inj,
            home_injury_def=h_def,
            away_injury_def=a_def,
            league_injury_off_share=lg_off_share,
        )
    elif sport_upper == "NHL":
        hs = dict(hs)
        as_ = dict(as_)
        hs["rest_days"] = get_game_rest_days(
            conn, "NHL", home_team, commence_time, _safe_rest_days(hs.get("rest_days"), 1)
        )
        as_["rest_days"] = get_game_rest_days(
            conn, "NHL", away_team, commence_time, _safe_rest_days(as_.get("rest_days"), 1)
        )
        lg_g = _get_nhl_league_avg_goals_ro(conn)
        h_g, a_g, h_base, a_base = _get_nhl_game_goalies_ro(conn, game_id or "", home_team, away_team)
        fair = calculate_nhl_fair_line(
            hs,
            as_,
            home_injury_impact=h_imp,
            away_injury_impact=a_imp,
            is_neutral=is_neutral,
            league_avg_goals=lg_g,
            home_goalie=h_g,
            away_goalie=a_g,
            home_team_starter_gsax=h_base,
            away_team_starter_gsax=a_base,
            home_injuries=h_injs_all,
            away_injuries=a_injs_all,
        )
        nhl_ctx = {
            "home_goalie": h_g["goalie_name"] if h_g else None,
            "away_goalie": a_g["goalie_name"] if a_g else None,
            "home_goalie_confirmed": bool(h_g and h_g.get("is_confirmed")),
            "away_goalie_confirmed": bool(a_g and a_g.get("is_confirmed")),
            "home_goalie_gsax": float(h_g["gsax_per_60"]) if (h_g and h_g.get("gsax_per_60") is not None) else None,
            "away_goalie_gsax": float(a_g["gsax_per_60"]) if (a_g and a_g.get("gsax_per_60") is not None) else None,
            "lambda_home": fair.components.get("lambda_home"),
            "lambda_away": fair.components.get("lambda_away"),
        }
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
    if period == "1h" and sport_upper != "NHL":
        fair = calculate_first_half_fair_line(fair, h_prof, a_prof)
    return fair, h_injs, a_injs, nhl_ctx

def _load_moneyline_snapshots_ro(conn: Any, game_id: str) -> tuple[str, list[dict[str, Any]]]:
    for book in (*settings.sharp_bookmakers, *settings.odds_bookmakers):
        rows = conn.execute(
            """
            SELECT * FROM moneyline_odds
            WHERE game_id = ? AND bookmaker = ? AND home_odds IS NOT NULL AND away_odds IS NOT NULL AND quality_flag IS NULL
            ORDER BY timestamp ASC, id ASC
            """,
            (game_id, book),
        ).fetchall()
        if rows:
            return book, with_live_quote(conn, game_id, "moneyline", book, [dict(r) for r in rows])
    rows = conn.execute(
        """
        SELECT * FROM moneyline_odds
        WHERE game_id = ? AND home_odds IS NOT NULL AND away_odds IS NOT NULL AND quality_flag IS NULL
        ORDER BY timestamp ASC, id ASC
        """,
        (game_id,),
    ).fetchall()
    if not rows:
        return "consensus", []
    chosen = str(rows[-1]["bookmaker"])
    return chosen, [dict(r) for r in rows if r["bookmaker"] == chosen]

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
            return book, with_live_quote(conn, game_id, market, book, [dict(r) for r in rows])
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


def _latest_valid_snapshot_ro(
    snaps: list[dict[str, Any]],
    required_keys: tuple[str, ...],
) -> dict[str, Any] | None:
    """Return the latest snapshot by parsed UTC timestamp (1:1 with evaluate_*_market_signals)."""
    valid = [s for s in snaps if all(s.get(k) is not None for k in required_keys)]
    if not valid:
        return None
    return max(valid, key=lambda s: (parse_utc(str(s["timestamp"])), int(s.get("id") or 0)))


def compute_active_signals_for_market(
    db_path: Path | None = None,
    sport: str | None = None,
    market: str = "spreads",
    now: datetime | None = None,
    include_raw_inputs: bool = False,
) -> dict[str, Any]:
    """Evaluate and return full active slate payload (PICK, MAYBE, SKIP) for a market."""
    is_1h = market.endswith("_1h")
    period = "1h" if is_1h else "full"
    is_moneyline_market = market == "moneyline"
    is_spread_market = market in ("spreads", "spreads_1h")
    now_iso = (now or datetime.now(timezone.utc)).isoformat()
    target_db = Path(db_path or settings.db_path)
    if not target_db.exists():
        init_db(db_path=target_db)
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

        ot48_active = bool(nba_ot48_status(conn)["active"]) if include_raw_inputs else False
        items: list[dict[str, Any]] = []
        for g_row in games:
            game = dict(g_row)
            gid = game["game_id"]
            sp = game["sport"]
            # NHL has 3 periods (no 1H market)
            if sp == "NHL" and is_1h:
                continue

            fair, home_injuries, away_injuries, nhl_ctx = _compute_fair_ro(
                conn,
                sp,
                game["home_team"],
                game["away_team"],
                is_neutral=bool(game.get("is_neutral", 0)),
                is_indoor=bool(game.get("is_indoor", 0)),
                weather_condition=game.get("weather_condition"),
                period=period,
                commence_time=game.get("commence_time"),
                game_id=gid,
            )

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

            lam_h = (fair.components.get("lambda_home") if fair else None) if sp == "NHL" else None
            lam_a = (fair.components.get("lambda_away") if fair else None) if sp == "NHL" else None

            # Joint simulation used for Moneyline tab AND for informative moneyline block on Spreads/Totals.
            # Never fall back to pick'em (0.0 / 50/50) when model fair is missing -> SKIP and moneyline=None.
            default_tot = (
                6.1
                if sp == "NHL"
                else ((22.0 if sp == "NFL" else 112.0) if is_1h else (45.0 if sp == "NFL" else 222.0))
            )
            fair_missing = fair is None
            fair_sp_val: float | None = fair.fair_home_spread if fair is not None else None
            fair_tot_val = fair.fair_total if (fair is not None and fair.fair_total is not None) else default_tot

            # Unified bookmaker priority (*settings.sharp_bookmakers, *settings.odds_bookmakers) and UTC ordering
            # so Spreads, Moneyline, Totals, and engine/evaluator.py always share the exact same live market anchors.
            ml_book_ctx, ml_snaps_ctx = _load_moneyline_snapshots_ro(conn, gid)
            ml_latest_ctx = _latest_valid_snapshot_ro(ml_snaps_ctx, ("home_odds", "away_odds"))
            ml_home_odds = float(ml_latest_ctx["home_odds"]) if ml_latest_ctx else None
            ml_away_odds = float(ml_latest_ctx["away_odds"]) if ml_latest_ctx else None
            curr_ml_hp: float | None = (
                no_vig_implied_probs(ml_home_odds, ml_away_odds)[0]
                if (ml_home_odds is not None and ml_away_odds is not None)
                else None
            )

            sp_mkt_name = "spreads_1h" if is_1h else "spreads"
            tot_mkt_name = "totals_1h" if is_1h else "totals"
            sp_book_ctx, sp_snaps_ctx = _load_game_snapshots_ro(conn, gid, market=sp_mkt_name)
            curr_sp_snap = _latest_valid_snapshot_ro(sp_snaps_ctx, ("home_line",))
            curr_sp_val = float(curr_sp_snap["home_line"]) if curr_sp_snap else None

            tot_book_ctx, tot_snaps_ctx = _load_game_snapshots_ro(conn, gid, market=tot_mkt_name)
            curr_tot_snap = _latest_valid_snapshot_ro(tot_snaps_ctx, ("home_line",))
            curr_tot_val = float(curr_tot_snap["home_line"]) if curr_tot_snap else None
            curr_tot_over_novig = (
                no_vig_implied_probs(curr_tot_snap.get("home_odds"), curr_tot_snap.get("away_odds"))[0]
                if curr_tot_snap
                else None
            )
            tot_over_novig: float | None = curr_tot_over_novig

            joint_sim: Any = None
            if is_moneyline_market:
                book, ml_snaps = ml_book_ctx, ml_snaps_ctx
                if not ml_snaps:
                    continue
                mkt = evaluate_moneyline_market_signals(
                    sport=sp, ml_snapshots=ml_snaps, latest_split=split, bookmaker=book
                )
                if not mkt:
                    continue
                sp_mkt_ml = (
                    evaluate_market_signals(
                        sport=sp, snapshots=sp_snaps_ctx, latest_split=None, bookmaker=sp_book_ctx, period="full"
                    )
                    if sp_snaps_ctx
                    else None
                )
                if fair_sp_val is not None:
                    _, _, joint_sim = simulate_joint_scores(
                        sport=sp,
                        fair_home_spread=fair_sp_val,
                        fair_total=fair_tot_val,
                        opening_home_spread=sp_mkt_ml.current_home_line if (sp_mkt_ml and sp != "NHL") else None,
                        opening_total=curr_tot_val,
                        period="full",
                        lambda_home=lam_h,
                        lambda_away=lam_a,
                        opening_home_ml_prob=mkt.current_home_prob if sp == "NHL" else None,
                        opening_total_over_prob=curr_tot_over_novig if sp == "NHL" else None,
                    )

                edge_unit = "prob_pct"
                ml_threshold = settings.ml_edge_prob_threshold
                # Never assume -110 / 50% when a real price is missing: the side is forced to SKIP (stake 0)
                h_odds_raw = _real_odds(mkt.current_home_odds)
                a_odds_raw = _real_odds(mkt.current_away_odds)
                ml_odds_missing = mkt.current_home_prob is None or h_odds_raw is None or a_odds_raw is None
                open_hp = mkt.opening_home_prob if mkt.opening_home_prob is not None else 50.0
                curr_hp = mkt.current_home_prob if mkt.current_home_prob is not None else 50.0
                h_odds_cur = h_odds_raw if h_odds_raw is not None else -110.0  # display placeholder only
                a_odds_cur = a_odds_raw if a_odds_raw is not None else -110.0  # display placeholder only

                def _fmt_am(o: float) -> str:
                    r = int(round(o))
                    return f"+{r}" if r > 0 else f"{r}"

                def _build_ml_side(s_key: str) -> dict[str, Any]:
                    is_h = s_key == "home"
                    team_name = game["home_team"] if is_h else game["away_team"]
                    m_prob = round(curr_hp if is_h else (100.0 - curr_hp), 1)
                    o_prob = round(open_hp if is_h else (100.0 - open_hp), 1)
                    s_odds = h_odds_cur if is_h else a_odds_cur
                    if joint_sim is not None:
                        f_prob = joint_sim.home_win_prob_pct if is_h else joint_sim.away_win_prob_pct
                        edge_prob = round(f_prob - m_prob, 1)
                        ev_p = 0.0 if ml_odds_missing else (compute_moneyline_ev(f_prob, s_odds) or 0.0)
                        fair_ok = (not ml_odds_missing) and (edge_prob >= ml_threshold) and (ev_p > 0.0)
                    else:
                        # No model fair available: never fall back to pick'em 50/50; display market prob with 0 edge & SKIP
                        f_prob = m_prob
                        edge_prob = 0.0
                        ev_p = 0.0
                        fair_ok = False
                    sharp_ok = bool(mkt.sharp_money_detected and mkt.sharp_side == s_key)
                    rlm_ok = bool(mkt.rlm_detected and mkt.rlm_side == s_key)
                    return {
                        "key": s_key,
                        "team": team_name,
                        "label": f"{team_name} ML ({_fmt_am(s_odds)})",
                        "market_line": m_prob,
                        "opening_line": o_prob,
                        "fair_line": f_prob,
                        "market_prob": m_prob,
                        "opening_prob": o_prob,
                        "fair_prob": f_prob,
                        "odds": float(s_odds),
                        "edge_pts": edge_prob,
                        "bets_pct": mkt.home_bets_pct if is_h else mkt.away_bets_pct,
                        "money_pct": mkt.home_money_pct if is_h else mkt.away_money_pct,
                        "pillars": {
                            "fair_line": fair_ok,
                            "sharp_money": sharp_ok,
                            "rlm": rlm_ok,
                        },
                        "score": int(fair_ok) + int(sharp_ok) + int(rlm_ok),
                        "market_score": int(sharp_ok) + int(rlm_ok),
                        "cover_prob_pct": f_prob,
                        "ev_pct": ev_p,
                        "odds_missing": ml_odds_missing,
                        "injured": bool(fair and (fair.home_injury_flag if is_h else fair.away_injury_flag)),
                    }

                away_ml_obj = _build_ml_side("away")
                home_ml_obj = _build_ml_side("home")
                sides_ordered = sorted([away_ml_obj, home_ml_obj], key=_side_sort_key, reverse=True)
                lead, opp = sides_ordered[0], sides_ordered[1]
                side_key = lead["key"]
                rec_team = lead["team"]
                rec_line = lead["market_line"]
                rec_fair = lead["fair_line"]
                side_odds = None if lead["odds_missing"] else lead["odds"]
                stat_edge = round(lead["edge_pts"], 1)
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
                # Cross-market anti-trap guard: check spreads shock & sharp intraday moves against our ML side
                ml_injury_shock = bool(mkt.injury_shock or (sp_mkt_ml and sp_mkt_ml.injury_shock))

                ml_adverse = settings.rlm_ml_prob_min_move
                pm = mkt.prob_move_pct or 0.0
                # Detect intraday ML crash from peak/trough (e.g., breaking injury scratch moving +140 -> +164)
                ml_probs_series = [
                    p
                    for p in (no_vig_implied_probs(s["home_odds"], s["away_odds"])[0] for s in ml_snaps)
                    if p is not None
                ]
                intraday_drop_home = (curr_hp - max(ml_probs_series)) if ml_probs_series else 0.0
                intraday_rise_home = (curr_hp - min(ml_probs_series)) if ml_probs_series else 0.0
                sp_move = sp_mkt_ml.line_move if (sp_mkt_ml and sp != "NHL") else 0.0
                sp_adverse_limit = 1.5 if sp in ("NBA", "NFL") else 99.0

                def _ml_market_against(k: str) -> bool:
                    return (
                        (k == "home" and (pm <= -ml_adverse or intraday_drop_home <= -3.0 or sp_move >= sp_adverse_limit))
                        or (k == "away" and (pm >= ml_adverse or intraday_rise_home >= 3.0 or sp_move <= -sp_adverse_limit))
                    )

                market_against = _ml_market_against(side_key)
                # Exported per side so Calc. MX applies the same cross-market guards as the API (both sides)
                for _s in sides_ordered:
                    _s["market_against"] = _ml_market_against(_s["key"])
                    _s["injury_shock"] = ml_injury_shock

                if fair_missing or ml_injury_shock or opp_labels or (market_against and not lead["pillars"]["rlm"]):
                    rec_tier = 0
                    stake_units = 0.0
                elif lead["score"] == 3:
                    rec_tier = 1
                    stake_units = settings.tier1_stake_units
                elif lead["score"] == 2:
                    rec_tier = 1 if fair_edge_ok else 2
                    stake_units = 0.75 if fair_edge_ok else 0.5
                elif (
                    side_markets_allow_tier2_fair_only(sp)
                    and fair_edge_ok
                    and stat_edge >= round(ml_threshold * settings.tier2_edge_multiplier, 1)
                    and not market_against
                ):
                    rec_tier = 2
                    stake_units = settings.tier2_stake_units
                else:
                    rec_tier = 0
                    stake_units = 0.0
                ml_fair_only_blocked = (
                    not fair_missing and not side_markets_allow_tier2_fair_only(sp) and fair_edge_ok and lead["score"] == 1
                )

                ml_opp_signals = " + ".join(opp_labels) if opp_labels else (
                    "movimiento adverso de mercado" if (market_against and not lead["pillars"]["rlm"]) else None
                )
                prob = compute_moneyline_verdict(
                    win_prob_pct=lead["cover_prob_pct"],
                    side_odds=side_odds,
                    tier=rec_tier,
                    fair_edge_ok=fair_edge_ok,
                    injury_shock=ml_injury_shock,
                    recommended_side_injured=rec_side_injured,
                    rlm_detected=lead["pillars"]["rlm"],
                    sharp_money_detected=lead["pillars"]["sharp_money"],
                    opposing_market_team=opp["team"] if ml_opp_signals else None,
                    opposing_signals_label=ml_opp_signals,
                    # The projected score is a 10k Student-t mean for NBA/NFL but the exact PMF expectation for NHL
                    n_sims=joint_sim.simulations if joint_sim is not None else 0,
                    fair_missing=fair_missing,
                )
                if ml_fair_only_blocked and prob.verdict == "SKIP" and not prob.odds_missing and not prob.fair_missing:
                    prob = dataclasses.replace(prob, verdict_reason=fair_only_block_note(sp))
                recommended_side_str = lead["label"]
                fair_display_line = joint_sim.home_win_prob_pct if joint_sim is not None else round(curr_hp, 1)
                notes_str = prob.verdict_reason
                sides_payload = [
                    {k: v for k, v in s.items() if k not in ("market_score", "injured")}
                    for s in sides_ordered
                ]
                sparkline_rows = [
                    {
                        "timestamp": s["timestamp"],
                        "home_line": no_vig_implied_probs(s["home_odds"], s["away_odds"])[0] or 50.0,
                        "is_opening": bool(s.get("is_opening")),
                        "is_closing": bool(s.get("is_closing")),
                    }
                    for s in ml_snaps
                ]
            elif is_spread_market:
                book, snaps = sp_book_ctx, sp_snaps_ctx
                if not snaps:
                    continue
                mkt = evaluate_market_signals(
                    sport=sp, snapshots=snaps, latest_split=split, bookmaker=book, period=period
                )
                if not mkt:
                    continue

                is_nhl_pl = sp == "NHL"
                nhl_curr_ml_hp = curr_ml_hp if is_nhl_pl else None
                evaluated = (
                    evaluate_matchup(
                        game,
                        fair,
                        mkt,
                        market_type=market,
                        current_home_ml_prob=nhl_curr_ml_hp,
                    )
                    if fair
                    else None
                )
                fair_home = fair_sp_val if fair_sp_val is not None else mkt.current_home_line
                edge_unit = "prob_pct" if is_nhl_pl else "pts"
                if is_nhl_pl:
                    edge_threshold = settings.nhl_puckline_edge_prob_threshold
                elif is_1h:
                    edge_threshold = settings.nfl_1h_edge_threshold if sp == "NFL" else settings.nba_1h_edge_threshold
                else:
                    edge_threshold = settings.nfl_edge_threshold if sp == "NFL" else settings.nba_edge_threshold
                latest_snap = _latest_valid_snapshot_ro(snaps, ("home_line",)) or snaps[-1]
                open_hp_pl = mkt.opening_home_prob if mkt.opening_home_prob is not None else 50.0
                curr_hp_pl = mkt.current_home_prob if mkt.current_home_prob is not None else 50.0

                def _build_spread_side(s_key: str) -> dict[str, Any]:
                    is_h = s_key == "home"
                    team_name = game["home_team"] if is_h else game["away_team"]
                    m_line = mkt.current_home_line if is_h else round(-mkt.current_home_line, 2)
                    open_side = mkt.opening_home_line if is_h else round(-mkt.opening_home_line, 2)
                    f_line = fair_home if is_h else round(-fair_home, 2)
                    s_odds = _real_odds(latest_snap.get("home_odds") if is_h else latest_snap.get("away_odds"))
                    o_odds = _real_odds(latest_snap.get("away_odds") if is_h else latest_snap.get("home_odds"))
                    # Puck lines need BOTH real prices (no-vig market prob); spreads need the side price for EV.
                    s_odds_missing = s_odds is None or (
                        is_nhl_pl and (o_odds is None or mkt.current_home_prob is None)
                    )
                    curr_side_ml_p = (
                        (nhl_curr_ml_hp if is_h else (100.0 - nhl_curr_ml_hp))
                        if (is_nhl_pl and nhl_curr_ml_hp is not None)
                        else None
                    )
                    if fair_missing:
                        if is_nhl_pl:
                            m_prob = None if s_odds_missing else round(curr_hp_pl if is_h else (100.0 - curr_hp_pl), 1)
                            o_prob = round(open_hp_pl if is_h else (100.0 - open_hp_pl), 1)
                            cover_p = m_prob if m_prob is not None else 0.0
                        else:
                            m_prob = None
                            o_prob = None
                            b_side = american_to_decimal_profit(float(s_odds) if s_odds is not None else -110.0)
                            cover_p = round((1.0 / (1.0 + b_side)) * 100.0, 1)
                        ev_p = 0.0
                        edge_pts = 0.0
                        fair_ok = False
                    else:
                        cover_p, _, _, ev_p, _ = simulate_spread_probability(
                            sp,
                            f_line,
                            m_line,
                            s_odds,
                            opening_side_line=m_line if not is_nhl_pl else None,
                            period=period,
                            fair_total=fair_tot_val if is_nhl_pl else None,
                            lambda_side=(lam_h if is_h else lam_a) if is_nhl_pl else None,
                            lambda_opp=(lam_a if is_h else lam_h) if is_nhl_pl else None,
                            opening_side_ml_prob=curr_side_ml_p,
                        )
                        if s_odds_missing:
                            ev_p = 0.0
                        if is_nhl_pl:
                            m_prob = None if s_odds_missing else round(curr_hp_pl if is_h else (100.0 - curr_hp_pl), 1)
                            o_prob = round(open_hp_pl if is_h else (100.0 - open_hp_pl), 1)
                            edge_pts = 0.0 if m_prob is None else round(cover_p - m_prob, 1)
                            fair_ok = (not s_odds_missing) and (edge_pts >= edge_threshold) and (ev_p > 0.0)
                        else:
                            m_prob = None
                            o_prob = None
                            edge_pts = round(m_line - f_line, 2)
                            fair_ok = (not s_odds_missing) and edge_pts >= edge_threshold
                    sharp_ok = bool(mkt.sharp_money_detected and mkt.sharp_side == s_key)
                    rlm_ok = bool(mkt.rlm_detected and mkt.rlm_side == s_key)
                    side_dict: dict[str, Any] = {
                        "key": s_key,
                        "team": team_name,
                        "label": f"{team_name} {m_line:+.1f}",
                        "market_line": m_line,
                        "opening_line": open_side,
                        "fair_line": f_line,
                        "odds": float(s_odds) if s_odds is not None else -110.0,  # display placeholder only
                        "odds_missing": s_odds_missing,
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
                    if is_nhl_pl:
                        side_dict["market_prob"] = m_prob
                        side_dict["opening_prob"] = o_prob
                        side_dict["fair_prob"] = cover_p
                    return side_dict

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
                side_odds = None if lead["odds_missing"] else lead["odds"]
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

                sp_adverse_crash = (
                    not is_nhl_pl
                    and not is_1h
                    and not lead["pillars"]["rlm"]
                    and (
                        (side_key == "home" and mkt.line_move >= 1.5)
                        or (side_key == "away" and mkt.line_move <= -1.5)
                    )
                )

                if fair_missing or mkt.injury_shock or (sp_adverse_crash and lead["score"] < 3):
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

                sp_opp_signals = " + ".join(opp_labels) if opp_labels else (
                    "movimiento adverso de mercado" if sp_adverse_crash else None
                )
                prob = compute_signal_verdict(
                    sport=sp,
                    side_fair_line=rec_fair,
                    side_market_line=rec_line,
                    side_odds=side_odds,
                    tier=rec_tier,
                    fair_edge_ok=fair_edge_ok,
                    opening_side_line=rec_line if not is_nhl_pl else None,
                    injury_shock=bool(mkt.injury_shock),
                    recommended_side_injured=rec_side_injured,
                    rlm_detected=lead["pillars"]["rlm"],
                    sharp_money_detected=lead["pillars"]["sharp_money"],
                    opposing_market_team=opp["team"] if sp_opp_signals else None,
                    opposing_signals_label=sp_opp_signals,
                    period=period,
                    fair_total=fair_tot_val if is_nhl_pl else None,
                    lambda_side=(lam_h if side_key == "home" else lam_a) if is_nhl_pl else None,
                    lambda_opp=(lam_a if side_key == "home" else lam_h) if is_nhl_pl else None,
                    opening_side_ml_prob=(
                        (nhl_curr_ml_hp if side_key == "home" else (100.0 - nhl_curr_ml_hp))
                        if (is_nhl_pl and nhl_curr_ml_hp is not None)
                        else None
                    ),
                    fair_missing=fair_missing,
                )
                sp_fair_only_blocked = (
                    not fair_missing and not side_markets_allow_tier2_fair_only(sp) and fair_edge_ok and lead["score"] == 1
                )
                if sp_fair_only_blocked and prob.verdict == "SKIP" and not prob.odds_missing and not prob.fair_missing:
                    prob = dataclasses.replace(prob, verdict_reason=fair_only_block_note(sp))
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
                sparkline_rows = [
                    {
                        "timestamp": s["timestamp"],
                        "home_line": s["home_line"],
                        "is_opening": bool(s["is_opening"]),
                        "is_closing": bool(s["is_closing"]),
                    }
                    for s in snaps
                ]
                if fair_sp_val is not None:
                    _, _, joint_sim = simulate_joint_scores(
                        sport=sp,
                        fair_home_spread=fair_sp_val,
                        fair_total=fair_tot_val,
                        opening_home_spread=mkt.current_home_line if not is_nhl_pl else None,
                        opening_total=curr_tot_val,
                        period=period,
                        lambda_home=lam_h,
                        lambda_away=lam_a,
                        opening_home_ml_prob=nhl_curr_ml_hp if is_nhl_pl else None,
                        opening_total_over_prob=curr_tot_over_novig if is_nhl_pl else None,
                    )
            else:
                # Overs / Unders (totals or totals_1h) two-sided evaluation
                book, snaps = tot_book_ctx, tot_snaps_ctx
                if not snaps:
                    continue
                mkt = evaluate_total_market_signals(
                    sport=sp, snapshots=snaps, latest_split=split, bookmaker=book, period=period
                )
                if not mkt:
                    continue

                edge_unit = "goals" if sp == "NHL" else "pts"
                tot_fair_missing = fair is None or fair.fair_total is None
                fair_tot = float(fair.fair_total) if not tot_fair_missing else mkt.current_home_line
                if sp == "NHL":
                    tot_threshold = settings.nhl_total_edge_threshold
                elif is_1h:
                    tot_threshold = settings.nfl_1h_total_edge_threshold if sp == "NFL" else settings.nba_1h_total_edge_threshold
                else:
                    tot_threshold = settings.nfl_total_edge_threshold if sp == "NFL" else settings.nba_total_edge_threshold
                latest_snap = _latest_valid_snapshot_ro(snaps, ("home_line",)) or snaps[-1]
                tot_over_novig = no_vig_implied_probs(
                    latest_snap.get("home_odds"), latest_snap.get("away_odds")
                )[0]

                def _build_total_side(s_key: str) -> dict[str, Any]:
                    is_ov = s_key == "over"
                    lbl = "OVER" if is_ov else "UNDER"
                    m_line = mkt.current_home_line
                    s_odds = _real_odds(latest_snap.get("home_odds") if is_ov else latest_snap.get("away_odds"))
                    s_odds_missing = s_odds is None
                    if tot_fair_missing:
                        b_side = american_to_decimal_profit(float(s_odds) if s_odds is not None else -110.0)
                        cover_p = round((1.0 / (1.0 + b_side)) * 100.0, 1)
                        ev_p = 0.0
                        edge_pts = 0.0
                        fair_ok = False
                    else:
                        edge_pts = round(fair_tot - m_line, 2) if is_ov else round(m_line - fair_tot, 2)
                        fair_ok = (not s_odds_missing) and edge_pts >= tot_threshold
                        cover_p, _, _, ev_p, _ = simulate_total_probability(
                            sp,
                            fair_tot,
                            m_line,
                            s_key,
                            s_odds,
                            opening_total=m_line,
                            period=period,
                            lambda_home=lam_h,
                            lambda_away=lam_a,
                            opening_total_over_prob=tot_over_novig if sp == "NHL" else None,
                        )
                        if s_odds_missing:
                            ev_p = 0.0
                    sharp_ok = bool(mkt.sharp_money_detected and mkt.sharp_side == s_key)
                    rlm_ok = bool(mkt.rlm_detected and mkt.rlm_side == s_key)
                    return {
                        "key": s_key,
                        "team": lbl,
                        "label": f"{lbl} {m_line:.1f}",
                        "market_line": m_line,
                        "fair_line": fair_tot,
                        "odds": float(s_odds) if s_odds is not None else -110.0,  # display placeholder only
                        "odds_missing": s_odds_missing,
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
                side_odds = None if lead["odds_missing"] else lead["odds"]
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
                tot_adverse = 0.5 if sp == "NHL" else (1.0 if is_1h else 1.5)
                market_against = (side_key == "over" and mkt.line_move <= -tot_adverse) or (
                    side_key == "under" and mkt.line_move >= tot_adverse
                )

                if tot_fair_missing or mkt.injury_shock or opp_labels:
                    rec_tier = 0
                    stake_units = 0.0
                    notes_str = (
                        "Sin rating/fair disponible del modelo (no se asume pick'em 50/50) · Pasar"
                        if tot_fair_missing
                        else "Bloqueada: Injury Shock o mercado sharp en contra"
                    )
                elif lead["score"] == 3:
                    rec_tier = 1
                    stake_units = settings.tier1_stake_units
                    notes_str = "Total Tier 1 (3/3): Línea Real + Sharp + RLM"
                elif lead["score"] == 2:
                    rec_tier = 1 if fair_edge_ok else 2
                    stake_units = 0.75 if fair_edge_ok else 0.5
                    notes_str = "Total 2/3: Apostar con más cuidado"
                elif (
                    totals_allow_tier2_fair_only(sp, is_1h)
                    and fair_edge_ok
                    and stat_edge >= round(tot_threshold * settings.tier2_edge_multiplier, 2)
                    and not market_against
                ):
                    rec_tier = 2
                    stake_units = settings.tier2_stake_units
                    notes_str = "Total Tier 2 (1/3): Solo Línea Real estadística"
                else:
                    rec_tier = 0
                    stake_units = 0.0
                    notes_str = (
                        "Totales NBA requieren confirmación de mercado (RLM o Sharp Money)"
                        if (not totals_allow_tier2_fair_only(sp, is_1h) and fair_edge_ok)
                        else "Watchlist Totals — sin confluencia suficiente"
                    )

                any_injured = bool(fair and (fair.home_injury_flag or fair.away_injury_flag))
                prob = compute_total_verdict(
                    sport=sp,
                    fair_total=fair_tot,
                    market_total=mkt.current_home_line,
                    side=side_key,
                    side_odds=side_odds,
                    tier=rec_tier,
                    fair_edge_ok=fair_edge_ok,
                    opening_total=mkt.current_home_line,
                    injury_shock=bool(mkt.injury_shock),
                    any_team_injured=any_injured,
                    rlm_detected=rlm_confirms,
                    sharp_money_detected=sharp_confirms,
                    opposing_side_label=opp["team"] if opp_labels else None,
                    opposing_signals_label=" + ".join(opp_labels) if opp_labels else None,
                    period=period,
                    lambda_home=lam_h,
                    lambda_away=lam_a,
                    opening_total_over_prob=tot_over_novig if sp == "NHL" else None,
                    fair_missing=tot_fair_missing,
                )
                tot_fair_only_blocked = (
                    not tot_fair_missing
                    and not totals_allow_tier2_fair_only(sp, is_1h)
                    and fair_edge_ok
                    and lead["score"] == 1
                )
                if tot_fair_only_blocked and prob.verdict == "SKIP" and not prob.odds_missing and not prob.fair_missing:
                    # Same explicit reason as fair-only blocked sides: say why a 1/3 NBA total is SKIP
                    prob = dataclasses.replace(prob, verdict_reason=notes_str)
                recommended_side_str = lead["label"]
                fair_display_line = fair_tot
                sides_payload = [
                    {k: v for k, v in s.items() if k != "market_score"}
                    for s in sides_ordered
                ]
                sparkline_rows = [
                    {
                        "timestamp": s["timestamp"],
                        "home_line": s["home_line"],
                        "is_opening": bool(s["is_opening"]),
                        "is_closing": bool(s["is_closing"]),
                    }
                    for s in snaps
                ]
                if fair_sp_val is not None:
                    _, _, joint_sim = simulate_joint_scores(
                        sport=sp,
                        fair_home_spread=fair_sp_val,
                        fair_total=fair_tot,
                        opening_home_spread=curr_sp_val if sp != "NHL" else None,
                        opening_total=mkt.current_home_line,
                        period=period,
                        lambda_home=lam_h,
                        lambda_away=lam_a,
                        opening_home_ml_prob=curr_ml_hp if sp == "NHL" else None,
                        opening_total_over_prob=tot_over_novig if sp == "NHL" else None,
                    )

            model_home_pts, model_away_pts = model_projected_scores(
                fair_sp_val, fair.fair_total if fair is not None else None, decimals=2 if sp == "NHL" else 1
            )
            moneyline_payload = (
                {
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
                    # Pure model score (fair spread + fair total, no market prior). The simulated
                    # projected_*_pts / win probs above blend the model with the live line (market_weight_pct).
                    "model_home_pts": model_home_pts,
                    "model_away_pts": model_away_pts,
                    "market_weight_pct": round(100.0 * OPENING_PRIOR_WEIGHT_BY_SPORT.get(sp, OPENING_PRIOR_WEIGHT), 1),
                }
                if joint_sim is not None
                else None
            )
            if nhl_ctx is not None and joint_sim is not None:
                nhl_ctx["projected_home_goals"] = joint_sim.projected_home_pts
                nhl_ctx["projected_away_goals"] = joint_sim.projected_away_pts

            is_primary_side = side_key in ("home", "over")
            nhl_pl_flipped = (
                sp == "NHL"
                and is_spread_market
                and abs(mkt.opening_home_line - mkt.current_home_line) > 1e-6
            )
            side_opening_odds = (
                None
                if nhl_pl_flipped
                else (mkt.opening_home_odds if is_primary_side else mkt.opening_away_odds)
            )

            if mkt.stale_consensus:
                # The line shown is a live book quote; no signal until the consensus catches up (1:1 with evaluator.py)
                prob = dataclasses.replace(
                    prob,
                    verdict="SKIP",
                    verdict_reason=STALE_CONSENSUS_REASON,
                    confluence_label=f"{prob.confluence_score}/3 · Línea en movimiento",
                    confidence_score=0,
                    confidence_tier="low",
                    confidence_label="Bloqueada",
                    kelly_units=0.0,
                )

            if prob.odds_missing or prob.fair_missing or prob.verdict == "SKIP":
                # No real side price, no model fair, or a SKIP verdict (e.g. EV <= 0) -> never staked: the exported
                # tier/stake must agree with the verdict (no tier 2 / 0.5u on a SKIP), as in evaluate_matchup
                rec_tier = 0
                stake_units = 0.0

            item_payload: dict[str, Any] = {
                "game_id": gid,
                "market": market,
                "edge_unit": edge_unit,
                "sport": sp,
                "home_team": game["home_team"],
                "away_team": game["away_team"],
                "commence_time": game["commence_time"],
                "status": game["status"],
                "bookmaker": mkt.bookmaker,
                "opening_line": mkt.opening_home_line,
                "current_line": mkt.current_home_line,
                "line_move": mkt.line_move,
                "prob_move_pct": mkt.prob_move_pct,
                "fair_line": fair_display_line,
                "fair_total": fair.fair_total if fair else None,
                "moneyline": moneyline_payload,
                "nhl_context": nhl_ctx,
                "stat_edge": stat_edge,
                "recommended_side": recommended_side_str,
                "recommended_team": rec_team,
                "side_key": side_key,
                "side_fair_line": rec_fair,
                "side_market_line": rec_line,
                "side_odds": prob.side_odds,
                "odds_missing": bool(prob.odds_missing),
                "side_opening_odds": side_opening_odds,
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
                "stale_consensus": bool(mkt.stale_consensus),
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
                "home_matchup": load_team_matchup_stats(conn, sp, game["home_team"]),
                "away_matchup": load_team_matchup_stats(conn, sp, game["away_team"]),
                "home_recent_games": _get_team_recent_games_ro(conn, sp, game["home_team"]),
                "away_recent_games": _get_team_recent_games_ro(conn, sp, game["away_team"]),
                "notes": notes_str,
                "sparkline": sparkline_rows,
            }
            if include_raw_inputs:
                item_payload["model_version"] = (
                    signal_model_version(sp, market, fair.components, nba_ot48_active=ot48_active) if fair else None
                )
                ml_prob_for_raw = mkt.current_home_prob if is_moneyline_market else curr_ml_hp
                item_payload["raw_inputs"] = {
                    "period": period,
                    "prior_weight_used": OPENING_PRIOR_WEIGHT_BY_SPORT.get(sp, OPENING_PRIOR_WEIGHT),
                    "raw_fair_spread": round(float(fair.fair_home_spread), 4) if fair else None,
                    "raw_fair_total": round(float(fair.fair_total), 4) if (fair and fair.fair_total is not None) else None,
                    "raw_lambda_home": round(float(lam_h), 4) if lam_h is not None else None,
                    "raw_lambda_away": round(float(lam_a), 4) if lam_a is not None else None,
                    "market_home_spread": float(mkt.current_home_line) if is_spread_market else curr_sp_val,
                    "market_total": float(mkt.current_home_line) if (not is_moneyline_market and not is_spread_market) else curr_tot_val,
                    "market_home_ml_prob": round(float(ml_prob_for_raw), 3) if ml_prob_for_raw is not None else None,
                    "no_vig_over_prob": round(float(tot_over_novig), 3) if tot_over_novig is not None else None,
                    "home_goalie_confirmed": bool(nhl_ctx.get("home_goalie_confirmed")) if nhl_ctx else None,
                    "away_goalie_confirmed": bool(nhl_ctx.get("away_goalie_confirmed")) if nhl_ctx else None,
                    "goalie_confirmed": bool(nhl_ctx.get("home_goalie_confirmed") and nhl_ctx.get("away_goalie_confirmed")) if nhl_ctx else None,
                    "home_injury_impact": round(float(fair.home_injury_impact), 3) if fair else 0.0,
                    "away_injury_impact": round(float(fair.away_injury_impact), 3) if fair else 0.0,
                }
            items.append(item_payload)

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



def build_active_nfl_quiniela_entries(
    db_path: Path | None = None,
    now: datetime | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Compute active NFL Quiniela entries and their raw market inputs (single source of truth for API & snapshots)."""
    target_db = Path(db_path or settings.db_path)
    if not target_db.exists():
        init_db(db_path=target_db)
    now_iso = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
    entries: list[dict[str, Any]] = []
    raw_inputs: dict[str, dict[str, Any]] = {}

    with db_session(db_path=target_db, read_only=True) as conn:
        games = conn.execute(
            """
            SELECT * FROM games
            WHERE sport = 'NFL' AND status = 'scheduled' AND commence_time > ?
            ORDER BY commence_time ASC
            """,
            (now_iso,),
        ).fetchall()

        for g_row in games:
            game = dict(g_row)
            gid = game["game_id"]
            fair_full, _, _, _ = _compute_fair_ro(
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
                latest = _latest_valid_snapshot_ro(snaps_list, ("home_line",))
                return float(latest["home_line"]) if latest is not None else None

            # Align moneyline lookup with _load_moneyline_snapshots_ro (book priority + NOT NULL + parsed UTC)
            _, ml_snaps = _load_moneyline_snapshots_ro(conn, gid)
            ml_latest = _latest_valid_snapshot_ro(ml_snaps, ("home_odds", "away_odds"))
            h_ml = float(ml_latest["home_odds"]) if ml_latest is not None else None
            a_ml = float(ml_latest["away_odds"]) if ml_latest is not None else None

            h_stats_row = conn.execute(
                "SELECT * FROM team_stats WHERE sport = 'NFL' AND team = ? ORDER BY updated_at DESC, id DESC LIMIT 1",
                (game["home_team"],),
            ).fetchone()
            a_stats_row = conn.execute(
                "SELECT * FROM team_stats WHERE sport = 'NFL' AND team = ? ORDER BY updated_at DESC, id DESC LIMIT 1",
                (game["away_team"],),
            ).fetchone()

            open_sp = _opening_val(sp_snaps)
            open_tot = _opening_val(tot_snaps)
            open_sp_1h = _opening_val(sp1h_snaps)
            open_tot_1h = _opening_val(tot1h_snaps)
            cur_sp = _current_val(sp_snaps)
            cur_tot = _current_val(tot_snaps)
            cur_sp_1h = _current_val(sp1h_snaps)
            cur_tot_1h = _current_val(tot1h_snaps)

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
                    opening_home_spread=open_sp,
                    opening_total=open_tot,
                    opening_home_spread_1h=open_sp_1h,
                    opening_total_1h=open_tot_1h,
                    market_home_spread=cur_sp,
                    market_total=cur_tot,
                    market_home_spread_1h=cur_sp_1h,
                    market_total_1h=cur_tot_1h,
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
            raw_inputs[gid] = {
                "commence_time": game["commence_time"],
                "market_home_spread": cur_sp,
                "opening_home_spread": open_sp,
                "market_total": cur_tot,
                "opening_total": open_tot,
                "market_home_spread_1h": cur_sp_1h,
                "market_total_1h": cur_tot_1h,
                "home_ml_odds": h_ml,
                "away_ml_odds": a_ml,
            }

    return entries, raw_inputs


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
            odds_nhl = fetch_and_store_odds("NHL", db_path=target_db)
            # Also refresh yesterday's ET NBA & NHL slates + any recent past dates missing final scores (up to 7d back)
            if not settings.odds_api_key or settings.odds_api_key == "your_the_odds_api_key_here":
                et_tz = ZoneInfo("America/New_York")
                now_utc = datetime.now(timezone.utc)
                et_now_date = now_utc.astimezone(et_tz).date()
                dates_to_refresh: dict[str, set[str]] = {
                    "NBA": {(et_now_date - timedelta(days=1)).strftime("%Y%m%d")},
                    "NHL": {(et_now_date - timedelta(days=1)).strftime("%Y%m%d")},
                }
                cutoff_7d = (now_utc - timedelta(days=7)).isoformat()
                with db_session(db_path=target_db, read_only=True) as conn:
                    missing_rows = conn.execute(
                        """
                        SELECT sport, commence_time FROM games
                        WHERE sport IN ('NBA', 'NHL')
                          AND (home_score IS NULL OR status != 'final')
                          AND commence_time < ? AND commence_time >= ?
                        """,
                        (now_utc.isoformat(), cutoff_7d),
                    ).fetchall()
                for mr in missing_rows:
                    try:
                        et_d = datetime.fromisoformat(str(mr["commence_time"]).replace("Z", "+00:00")).astimezone(et_tz).date()
                        if et_d < et_now_date:
                            dates_to_refresh[str(mr["sport"])].add(et_d.strftime("%Y%m%d"))
                    except Exception:
                        pass
                for sp_yday, date_set in dates_to_refresh.items():
                    for d_str in sorted(date_set):
                        try:
                            fetch_action_network_live_schedule_and_odds(sp_yday, date_str=d_str, db_path=target_db)
                        except Exception:
                            pass
            # Auto-refresh NBA & NHL team stats & B2B rest_days whenever the ET calendar rolls to a new gameday
            et_today = datetime.now(ZoneInfo("America/New_York")).date()

            def _needs_daily_stats(sp_code: str) -> bool:
                with db_session(db_path=target_db, read_only=True) as conn:
                    last_ts = conn.execute(
                        "SELECT MAX(updated_at) FROM team_stats WHERE sport = ?", (sp_code,)
                    ).fetchone()[0]
                if not last_ts:
                    return True
                try:
                    last_dt = parse_utc(str(last_ts))
                    last_et = last_dt.astimezone(ZoneInfo("America/New_York")).date()
                    age_hours = (datetime.now(timezone.utc) - last_dt).total_seconds() / 3600.0
                    return last_et < et_today or age_hours >= 2.0
                except Exception:
                    return True

            if _needs_daily_stats("NBA"):
                ingest_nba_stats(db_path=target_db)
            if _needs_daily_stats("NHL"):
                ingest_nhl_stats(db_path=target_db)
            try:
                fetch_nhl_confirmed_goalies(db_path=target_db)
            except Exception:
                pass

            splits_nfl = scrape_public_splits("NFL", db_path=target_db)
            splits_nba = scrape_public_splits("NBA", db_path=target_db)
            splits_nhl = scrape_public_splits("NHL", db_path=target_db)
            context_updated = sync_game_context(db_path=target_db)
            injuries = ingest_injuries(db_path=target_db)
            # Refresh informational defensive context if missing or >12h old
            needs_def_ctx = True
            with db_session(db_path=target_db, read_only=True) as conn:
                try:
                    last_ctx_ts = conn.execute("SELECT MAX(updated_at) FROM team_defensive_context").fetchone()[0]
                    last_matchup_ts = conn.execute("SELECT MAX(updated_at) FROM team_matchup_stats").fetchone()[0]
                    if last_ctx_ts and last_matchup_ts:
                        last_ctx_ts = min(str(last_ctx_ts), str(last_matchup_ts))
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
            from validation.calibration import log_active_model_predictions

            new_sigs = run_signal_evaluation(send_alerts=False, db_path=target_db)
            preds_logged = log_active_model_predictions(db_path=target_db)
            clv_updated = update_clv_records(db_path=target_db)
            return {
                "status": "ok",
                "synced_at": datetime.now(timezone.utc).isoformat(),
                "odds_snapshots": {"NFL": odds_nfl, "NBA": odds_nba, "NHL": odds_nhl},
                "splits": {"NFL": splits_nfl, "NBA": splits_nba, "NHL": splits_nhl},
                "context_updated": context_updated,
                "injuries": injuries,
                "new_signals": len(new_sigs),
                "predictions_logged": preds_logged,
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

        def _execute_cloud_sync() -> Any:
            try:
                from scripts.export_static import (
                    build_static_bundle,
                    push_bundle_to_worker,
                    restore_db_from_worker,
                    run_cloud_sync,
                )

                cf_worker_url = os.environ.get("CF_WORKER_URL", "").strip()
                restore_status = "absent"
                if cf_worker_url:
                    restore_status = restore_db_from_worker(target_db, cf_worker_url, expected_secret)
                    if restore_status == "error":
                        logger.error(
                            "Aborting cloud sync: KV DB restore returned 'error' (skipping run_cloud_sync and KV upload)."
                        )
                        return JSONResponse(
                            {"status": "error", "reason": "kv_restore_failed"},
                            status_code=503,
                        )
                restored = restore_status == "restored"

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
        sport: str | None = Query(default=None, pattern="^(NFL|NBA|NHL|nfl|nba|nhl)$"),
        market: str = Query(default="spreads", pattern="^(moneyline|spreads|totals|spreads_1h|totals_1h)$"),
    ) -> dict[str, Any]:
        _ensure_db_exists()
        return compute_active_signals_for_market(target_db, sport=sport, market=market)

    @app.get("/api/odds/history/{game_id}")
    def get_odds_history(
        game_id: str,
        market: str = Query(default="spreads", pattern="^(moneyline|spreads|totals|spreads_1h|totals_1h)$"),
    ) -> dict[str, Any]:
        _ensure_db_exists()
        period = "1h" if market.endswith("_1h") else "full"
        with db_session(db_path=target_db, read_only=True) as conn:
            game_row = conn.execute("SELECT * FROM games WHERE game_id = ?", (game_id,)).fetchone()
            if not game_row:
                raise HTTPException(status_code=404, detail=f"Game '{game_id}' not found")
            game = dict(game_row)

            if market == "moneyline":
                primary_book, raw_primary = _load_moneyline_snapshots_ro(conn, game_id)
                primary_snaps = []
                for s in raw_primary:
                    hp, ap = no_vig_implied_probs(s.get("home_odds"), s.get("away_odds"))
                    primary_snaps.append(
                        {
                            "timestamp": s["timestamp"],
                            "bookmaker": s["bookmaker"],
                            "home_line": hp if hp is not None else 50.0,
                            "home_odds": s["home_odds"],
                            "away_line": ap if ap is not None else 50.0,
                            "away_odds": s["away_odds"],
                            "is_opening": bool(s.get("is_opening")),
                            "is_closing": bool(s.get("is_closing")),
                        }
                    )
                raw_all = conn.execute(
                    """
                    SELECT id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing
                    FROM moneyline_odds
                    WHERE game_id = ? AND home_odds IS NOT NULL AND away_odds IS NOT NULL AND quality_flag IS NULL
                    ORDER BY timestamp ASC, id ASC
                    """,
                    (game_id,),
                ).fetchall()
                all_snaps = []
                for r in raw_all:
                    hp, ap = no_vig_implied_probs(r["home_odds"], r["away_odds"])
                    all_snaps.append(
                        {
                            "id": r["id"],
                            "timestamp": r["timestamp"],
                            "bookmaker": r["bookmaker"],
                            "market": "moneyline",
                            "home_line": hp if hp is not None else 50.0,
                            "home_odds": r["home_odds"],
                            "away_line": ap if ap is not None else 50.0,
                            "away_odds": r["away_odds"],
                            "is_opening": bool(r["is_opening"]),
                            "is_closing": bool(r["is_closing"]),
                        }
                    )
            else:
                primary_book, primary_snaps = _load_game_snapshots_ro(conn, game_id, market=market)
                all_snaps = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing
                        FROM odds_snapshots
                        WHERE game_id = ? AND market = ?
                        ORDER BY timestamp ASC, id ASC
                        """,
                        (game_id, market),
                    ).fetchall()
                ]

            splits = conn.execute(
                """
                SELECT timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct
                FROM public_splits
                WHERE game_id = ? AND market = ?
                ORDER BY timestamp ASC, id ASC
                """,
                (game_id, market),
            ).fetchall()

            fair, home_injuries, away_injuries, _ = _compute_fair_ro(
                conn,
                game["sport"],
                game["home_team"],
                game["away_team"],
                is_neutral=bool(game.get("is_neutral", 0)),
                is_indoor=bool(game.get("is_indoor", 0)),
                weather_condition=game.get("weather_condition"),
                period=period,
                commence_time=game.get("commence_time"),
                game_id=game_id,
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
        entries, _ = build_active_nfl_quiniela_entries(db_path=target_db)
        return {
            "sport": "NFL",
            "count": len(entries),
            "model_meta": get_quiniela_model_meta(),
            "games": entries,
        }

    @app.get("/api/validation/clv")
    def get_clv_validation(
        market: str = Query(default="spreads", pattern="^(spreads|totals|moneyline|spreads_1h|totals_1h)$"),
    ) -> dict[str, Any]:
        _ensure_db_exists()

        def _build_market_clv(conn: Any, target_market: str) -> dict[str, Any]:
            is_1h_mkt = target_market.endswith("_1h")
            is_tot_mkt = target_market in ("totals", "totals_1h")
            is_ml_mkt = target_market == "moneyline"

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
                (target_market,),
            ).fetchall()

            records: list[dict[str, Any]] = []
            seen_games: set[str] = set()
            for r in rows:
                # Strict pre-game guard: exclude any retroactive/post-tipoff backfill rows from CLV audit
                try:
                    if parse_utc(str(r["timestamp"])) >= parse_utc(str(r["commence_time"])):
                        continue
                except Exception:
                    continue
                gid = str(r["game_id"])
                if gid in seen_games:
                    continue
                seen_games.add(gid)
                d = dict(r)
                if is_1h_mkt:
                    d["home_score"] = d.get("home_score_1h")
                    d["away_score"] = d.get("away_score_1h")
                d["opening_line"] = float(d["market_line_at_signal"])
                records.append(d)

            last_own = load_last_signals(conn, target_market)
            sibling = sibling_market(target_market)
            last_sibling = load_last_signals(conn, sibling) if sibling else {}
            if is_1h_mkt:
                for r in last_own.values():
                    r["home_score"], r["away_score"] = r.get("home_score_1h"), r.get("away_score_1h")

            def _graded_side_odds(r: dict[str, Any], is_ml_mkt: bool = is_ml_mkt) -> float | None:
                """Real American odds taken at signal time (signals_log.side_odds); ML falls back to its label."""
                raw = r.get("side_odds")
                if raw is not None and float(raw) != 0.0:
                    return float(raw)
                if is_ml_mkt:
                    return parse_label_american_odds(str(r["recommended_side"]))
                return None

            def _evaluate_bet_outcome(
                r: dict[str, Any], is_ml_mkt: bool = is_ml_mkt
            ) -> tuple[str | None, float | None]:
                """
                Compute win/loss/push and unit profit across spreads, totals, and moneyline at the REAL side odds
                stored at signal time (puck lines at -200/+170 etc.), never at an assumed -110.
                Profit is None when the outcome is known but the taken price is not (excluded from ROI).
                """
                hs, as_ = r.get("home_score"), r.get("away_score")
                if hs is None or as_ is None:
                    return None, 0.0
                if not is_1h_mkt and str(r.get("status") or "") != "final":
                    return None, 0.0  # full-game picks are graded on the final score only
                stake = float(r["stake_units"])
                rec_str = str(r["recommended_side"])
                rec_upper = rec_str.strip().upper()
                rec_lower = rec_str.lower()
                odds = _graded_side_odds(r, is_ml_mkt)
                win_profit = round(stake * american_to_decimal_profit(odds), 3) if odds is not None else None
                # Without the real taken price a decided pick counts in win rate but never in ROI: excluding only the
                # wins (and keeping the losses) biased ROI down
                loss_profit = round(-stake, 3) if odds is not None else None

                if is_tot_mkt:
                    total_pts = int(hs) + int(as_)
                    line = float(r["market_line_at_signal"])
                    is_over = rec_upper.startswith("OVER")
                    diff = (total_pts - line) if is_over else (line - total_pts)
                    if diff > 0:
                        return "win", win_profit
                    if diff < 0:
                        return "loss", loss_profit
                    return "push", 0.0

                is_home = str(r["home_team"]).lower() in rec_lower
                if not is_home and str(r["away_team"]).lower() not in rec_lower:
                    home_mascot = str(r["home_team"]).split()[-1].lower()
                    is_home = home_mascot in rec_lower

                if is_ml_mkt:
                    margin = (int(hs) - int(as_)) if is_home else (int(as_) - int(hs))
                    if margin == 0:
                        return "push", 0.0
                    if margin < 0:
                        return "loss", loss_profit
                    return "win", win_profit

                margin = (int(hs) - int(as_)) if is_home else (int(as_) - int(hs))
                adjusted = margin + float(r["market_line_at_signal"])
                if adjusted > 0:
                    return "win", win_profit
                if adjusted < 0:
                    return "loss", loss_profit
                return "push", 0.0

            def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
                n = len(subset)
                if n == 0:
                    return {
                        "count": 0,
                        "clv_unit": "pp" if is_ml_mkt else "pts",
                        "positive_clv_pct": 0.0,
                        "avg_clv_points": 0.0,
                        "avg_clv_prob_pct": None,
                        "win_rate_pct": 0.0,
                        "roi_pct": 0.0,
                        "net_units": 0.0,
                        "graded_odds_missing": 0,
                        "mae_vs_opening": 0.0,
                        "mae_vs_closing": 0.0,
                    }
                st = clv_bucket_stats(subset, target_market)
                wins = losses = 0
                odds_missing = 0
                risked = net = 0.0
                for r in subset:
                    outcome, profit = _evaluate_bet_outcome(r)
                    if outcome in ("win", "loss"):
                        if outcome == "win":
                            wins += 1
                        else:
                            losses += 1
                        if profit is None:
                            odds_missing += 1
                            continue
                        risked += float(r["stake_units"])
                        net += profit
                decided = wins + losses
                return {
                    "count": n,
                    "clv_unit": st["clv_unit"],
                    "positive_clv_pct": round(st["positive_clv_pct"], 1),
                    "avg_clv_points": round(st["avg_clv_points"], 2),
                    "avg_clv_prob_pct": (
                        round(st["avg_clv_prob_pct"], 2) if st["avg_clv_prob_pct"] is not None else None
                    ),
                    "win_rate_pct": round((wins / decided) * 100.0, 1) if decided else 0.0,
                    "roi_pct": round((net / risked) * 100.0, 1) if risked > 0 else 0.0,
                    "net_units": round(net, 2),
                    "graded_odds_missing": odds_missing,
                    "mae_vs_opening": round(st["mae_vs_opening"], 2),
                    "mae_vs_closing": round(st["mae_vs_closing"], 2),
                }

            def _at_start(r: dict[str, Any]) -> dict[str, Any] | None:
                """What the card said at kickoff for a frozen first signal (None: the game predates the record)."""
                found = state_at_start(r, target_market, last_own, last_sibling)
                if found is None:
                    return None
                state, last = found
                if last is None:
                    return {"state": state}
                outcome, _ = _evaluate_bet_outcome(last, is_ml_mkt=last["market"] == "moneyline")
                return {"state": state, "side": last["recommended_side"], "outcome": outcome}

            def _last_signals_report() -> dict[str, Any]:
                """Own record of the signals still on the cards at kickoff (no CLV: it is ~0 minutes before the close)."""
                rows: list[dict[str, Any]] = []
                for r in sorted(
                    last_own.values(), key=lambda x: (str(x["commence_time"]), str(x["game_id"])), reverse=True
                ):
                    if not is_actionable(r):
                        continue
                    outcome, profit = _evaluate_bet_outcome(r)
                    if outcome is None:
                        continue
                    start, seen = parse_utc(str(r["commence_time"])), parse_utc(str(r["captured_at"]))
                    rows.append(
                        {
                            "sport": r["sport"],
                            "market": target_market,
                            "game_id": r["game_id"],
                            "matchup": f"{r['away_team']} @ {r['home_team']}",
                            "recommended_side": r["recommended_side"],
                            "fair_line": r["fair_line"],
                            "market_line_at_signal": r["market_line"],
                            "side_odds": r["side_odds"],
                            "rlm_detected": bool(r["rlm_detected"]),
                            "sharp_money_detected": bool(r["sharp_money_detected"]),
                            "tier": int(r["tier"]),
                            "stake_units": float(r["stake_units"]),
                            "bookmaker": str(r["bookmaker"] or "consensus"),
                            "home_score": r["home_score"],
                            "away_score": r["away_score"],
                            "outcome": outcome,
                            "profit_units": round(profit, 2) if profit is not None else 0.0,
                            "odds_missing": outcome in ("win", "loss") and profit is None,
                            "commence_time": r["commence_time"],
                            "timestamp": r["captured_at"],
                            "minutes_before": int((start - seen).total_seconds() // 60),
                        }
                    )

                def _record(subset: list[dict[str, Any]]) -> dict[str, Any]:
                    priced = [x for x in subset if x["outcome"] != "push" and not x["odds_missing"]]
                    risked = sum(x["stake_units"] for x in priced)
                    net = sum(x["profit_units"] for x in priced)
                    return {
                        "count": len(subset),
                        "wins": sum(x["outcome"] == "win" for x in subset),
                        "losses": sum(x["outcome"] == "loss" for x in subset),
                        "pushes": sum(x["outcome"] == "push" for x in subset),
                        "net_units": round(net, 2),
                        "roi_pct": round(net / risked * 100.0, 1) if risked > 0 else 0.0,
                    }

                return {
                    "record": {
                        "ALL": _record(rows),
                        **{sp: _record([x for x in rows if x["sport"] == sp]) for sp in ("NFL", "NBA", "NHL")},
                    },
                    "rows": rows,
                }

            nfl_rows = [r for r in records if r["sport"] == "NFL"]
            nba_rows = [r for r in records if r["sport"] == "NBA"]
            nhl_rows = [r for r in records if r["sport"] == "NHL"]
            stats_only = [r for r in records if not r["rlm_detected"] and not r["sharp_money_detected"]]
            stats_plus_market = [r for r in records if r["rlm_detected"] or r["sharp_money_detected"]]

            recent_signals_payload: list[dict[str, Any]] = []
            # Every audited signal, no cap: a 100-row cut silently dropped the oldest ones (32 spreads by 2026-12-22)
            ordered_recent = sorted(
                records,
                key=lambda r: (str(r.get("commence_time") or r["timestamp"]), str(r["timestamp"]), int(r["id"])),
                reverse=True,
            )
            for r in ordered_recent:
                outcome, profit = _evaluate_bet_outcome(r)
                recent_signals_payload.append(
                    {
                        "clv_unit": clv_unit_for(str(r["sport"]), target_market),
                        "side_odds": _graded_side_odds(r),
                        "taken_novig_prob": r.get("taken_novig_prob"),
                        "closing_novig_prob": r.get("closing_novig_prob"),
                        "clv_method": r.get("clv_method"),
                        "model_version": r.get("model_version"),
                        "quality_flag": r.get("quality_flag"),
                        "id": r["id"],
                        "sport": r["sport"],
                        "market": target_market,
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
                        "profit_units": round(profit, 2) if profit is not None else 0.0,
                        "odds_missing": outcome in ("win", "loss") and profit is None,
                        "commence_time": r.get("commence_time"),
                        "timestamp": r["timestamp"],
                        "at_start": _at_start(r),
                    }
                )

            return {
                "market": target_market,
                "overall": _agg(records),
                "by_sport": {
                    "NFL": _agg(nfl_rows),
                    "NBA": _agg(nba_rows),
                    "NHL": _agg(nhl_rows),
                },
                "breakdown": {
                    "stats_only": _agg(stats_only),
                    "stats_plus_market": _agg(stats_plus_market),
                },
                "targets": {
                    "min_sample_size": 150,
                    "positive_clv_pct_target": 55.0,
                    "nfl_avg_clv_target": 1.0 if is_ml_mkt else 0.5,
                    "nba_avg_clv_target": 1.0 if is_ml_mkt else 0.7,
                    "nhl_avg_clv_target": 1.0 if (is_ml_mkt or clv_unit_for("NHL", target_market) == "pp") else 0.15,
                },
                # Per league: versions never mix sports, and rows logged before the column stay under "unknown"
                "by_model_version": {
                    sport: {v: _agg([r for r in rows_s if (r.get("model_version") or "unknown") == v]) for v in versions}
                    for sport, rows_s in (("NFL", nfl_rows), ("NBA", nba_rows), ("NHL", nhl_rows))
                    if (versions := sorted({str(r.get("model_version") or "unknown") for r in rows_s}))
                },
                "quality_flags": quality_flag_counts(records),
                "recent_signals": recent_signals_payload,
                "last_signals": _last_signals_report(),
                "selection_bias": selection_bias_kpis(conn, target_market, records),
            }

        with db_session(db_path=target_db, read_only=True) as conn:
            primary = _build_market_clv(conn, market)
            if market == "spreads":
                primary["by_market"] = {
                    "spreads": {k: v for k, v in primary.items() if k != "by_market"},
                    "totals": _build_market_clv(conn, "totals"),
                    "moneyline": _build_market_clv(conn, "moneyline"),
                }
            elif market == "spreads_1h":
                primary["by_market"] = {
                    "spreads_1h": {k: v for k, v in primary.items() if k != "by_market"},
                    "totals_1h": _build_market_clv(conn, "totals_1h"),
                }
            return primary

    @app.get("/api/games/results")
    def get_finished_game_results(
        sport: str | None = Query(default=None, pattern="^(NFL|NBA|NHL|nfl|nba|nhl)$"),
        limit: int = Query(default=500, ge=1, le=1000),
    ) -> dict[str, Any]:
        """Return finished games with final (and 1H) scores for automatic Mis picks settlement."""
        _ensure_db_exists()
        with db_session(db_path=target_db, read_only=True) as conn:
            where = [
                "status = 'final'",
                "home_score IS NOT NULL",
                "away_score IS NOT NULL",
            ]
            params: list[Any] = []
            if sport:
                where.append("sport = ?")
                params.append(sport.upper())
            params.append(limit)
            rows = conn.execute(
                f"""
                SELECT game_id, sport, home_team, away_team, commence_time, status,
                       home_score, away_score, home_score_1h, away_score_1h
                FROM games
                WHERE {' AND '.join(where)}
                ORDER BY commence_time DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()

        games_payload = [
            {
                "game_id": str(r["game_id"]),
                "sport": str(r["sport"]),
                "home_team": str(r["home_team"]),
                "away_team": str(r["away_team"]),
                "commence_time": str(r["commence_time"]),
                "status": str(r["status"]),
                "home_score": int(r["home_score"]),
                "away_score": int(r["away_score"]),
                "home_score_1h": int(r["home_score_1h"]) if r["home_score_1h"] is not None else None,
                "away_score_1h": int(r["away_score_1h"]) if r["away_score_1h"] is not None else None,
            }
            for r in rows
        ]
        return {
            "count": len(games_payload),
            "games": games_payload,
        }

    @app.get("/api/validation/calibration")
    def get_calibration_validation(
        sport: str | None = Query(default=None, pattern="^(NFL|NBA|NHL|nfl|nba|nhl)$"),
        market: str | None = Query(default=None, pattern="^(moneyline|spreads|totals|spreads_1h|totals_1h)$"),
        verdict: str | None = Query(default=None, pattern="^(PICK|MAYBE|SKIP|pick|maybe|skip)$"),
    ) -> dict[str, Any]:
        from validation.calibration import summarize_live_predictions_calibration

        _ensure_db_exists()
        return summarize_live_predictions_calibration(
            db_path=target_db,
            sport=sport,
            market=market,
            verdict=verdict,
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.server:app", host=settings.api_host, port=settings.api_port, reload=False)
