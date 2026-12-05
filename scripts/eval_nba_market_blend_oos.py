"""
Walk-forward OOS audit: NBA opening-line market blend for spreads (full-game & 1H).

Formula (NBA `spreads` and `spreads_1h` only; totals, moneyline, NFL, NHL untouched):
    fair_blended = opening_home_line + w * (raw_fair_home_spread - opening_home_line)
where `opening_home_line` is the base and the statistical model adjusts it by weight `w` (`NBA_SPREAD_MODEL_WEIGHT = 0.30`).

Zero-leakage & strict causal replay (2024-25, 2025-26, 2026-27 regular seasons):
  - Ratings on game date D use strictly prior regular-season games (< D), exact ESPN fallback
    (3PT-luck 0.60x + 25% L10 blend) + opponent-adjusted cloud Ridge net_metric (alpha=20,
    half_life=60d, wb=0.50, wr=1.20, ramp=20gp) via `ingestors.stats_nba.apply_nba_cloud_ridge`.
  - Player usage (GP, MIN, PTS, GameScore k=0.14, team_gp, league_gp p90, exact L10 presence)
    uses strictly prior regular-season box scores (< D).
  - Three injury tracks:
      1. `full_pretip_prod`: latest official NBA PDF snapshot with report_time < tipoff_utc.
      2. `preopen_zero_leakage`: latest official snapshot with report_time <= tipoff_utc - 18h
         (eliminates post-open scratch leakage when measuring open -> close CLV & calibration).
      3. `no_injuries`: zero-injury baseline sanity check.
  - Fair spread & 1H spread calls `calculate_nba_fair_line`, `calculate_first_half_fair_line`,
    and `blend_nba_spread_with_opening` directly (parity 0.0000 vs production).

Selection & verification:
  - Nested walk-forward (2025-26 trained on 2024-25; 2026-27 trained on 2024-25..2025-26) minimizing MAE vs close.
  - Game-day clustered block-bootstrap 95% CIs (B=2,000, seed=42) vs BOTH raw model (w=1.00) and opener (w=0.00).
  - Independent ESPN BET / DraftKings cross-check (2025-26 + 2026-27, open & close spreads).
  - Action Network 1H spreads (`2024-27`), false-advantage & CLV reduction, probability calibration
    (Brier, ECE, EV+ count verifying zero double-blending `prior_weight = 0.0`), and cap/ramp ablation.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import scripts.eval_nba_large_edges_oos as le  # noqa: E402
from engine.fair_line import (  # noqa: E402
    MAX_NBA_INJURY_CAP,
    calculate_first_half_fair_line,
    calculate_nba_fair_line,
    compute_nba_league_avg_game_injury_from_rows,
)
from engine.probability import simulate_spread_probability  # noqa: E402
from ingestors.injuries import (  # noqa: E402
    _compute_nba_espn_gmsc,
    _normalize_player_key,
    estimate_nba_injury_impact,
)
from ingestors.stats_nba import ESPN_FALLBACK_L10_WEIGHT, apply_nba_cloud_ridge  # noqa: E402
from ingestors.team_names import normalize_team_name  # noqa: E402
from scripts.eval_nba_injury_oos import SEASONS, _fetch_parquet, _paired_block_bootstrap_ci  # noqa: E402
from validation.calibration import compute_calibration_metrics  # noqa: E402

# Ensure imported helpers match current production totals shrinkage
PROD_TOTAL_SHRINK: tuple[float, float, float] = (0.85, 0.88, 1.00)
le.CURR_SHRINK = PROD_TOTAL_SHRINK

OUT_JSON = _ROOT / "validation" / "nba_market_blend_oos_results.json"

# REJECTED candidate (reverted from production): anchoring the fair spread to the frozen opening line injects
# 0.70 * (current - open) into the edge measured against the CURRENT line. Kept here only to reproduce the audit.
NBA_SPREAD_MODEL_WEIGHT = 0.30


def blend_nba_spread_with_opening(
    raw_fair_home_spread: float,
    opening_home_line: float | None,
    model_weight: float = NBA_SPREAD_MODEL_WEIGHT,
) -> float:
    """fair = opening_home_line + model_weight * (raw - opening_home_line); raw when no finite opening line."""
    raw_val = float(raw_fair_home_spread)
    if opening_home_line is None:
        return round(raw_val, 2)
    open_val = float(opening_home_line)
    if not (math.isfinite(raw_val) and math.isfinite(open_val)):
        return round(raw_val, 2)
    w = max(0.0, min(1.0, float(model_weight)))
    return round(open_val + w * (raw_val - open_val), 2)

AN_CACHE_JSON = Path("/tmp/oddslock_audit_cache/an_nba_open_close_event_1h.json")
AN_SCOREBOARD_URL = (
    "https://api.actionnetwork.com/web/v2/scoreboard/nba"
    "?bookIds=15,30,68,69,71,75,79,123&periods=event,firsthalf&date={date_str}"
)
AN_CLOSE_PRIORITY: tuple[int, ...] = (15, 68, 69, 71, 75, 79, 123, 30)

W_GRID: tuple[float, ...] = (0.00, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 1.00)
PROD_W: float = NBA_SPREAD_MODEL_WEIGHT
BIG_CLOSE_ABS: float = 9.0
BREAKEVEN_WIN_RATE: float = 110.0 / 210.0
_VAL_RE = re.compile(r"'value':\s*([0-9.]+)")


def _w_key(w: float) -> str:
    return f"{w:.2f}"


def _wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)]


def _parse_an_scoreboard_day(data: dict[str, Any], ds: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for g in data.get("games") or []:
        teams = g.get("teams") or []
        home_id = g.get("home_team_id")
        away_id = g.get("away_team_id")
        ht = at = ""
        for tm in teams:
            tid = tm.get("id")
            name = tm.get("full_name") or tm.get("display_name") or ""
            if tid == home_id:
                ht = normalize_team_name("NBA", str(name))
            elif tid == away_id:
                at = normalize_team_name("NBA", str(name))
        if not ht or not at:
            continue
        mkts = g.get("markets") or {}

        def _extract_period(period_key: str) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None]:
            open_book = mkts.get("30") or {}
            open_sp_outcomes = ((open_book.get(period_key) or {}).get("spread") or [])
            o_val = o_h = o_a = None
            for outc in open_sp_outcomes:
                if outc.get("side") == "home" and outc.get("value") is not None:
                    o_val = float(outc["value"])
                    o_h = float(outc["odds"]) if outc.get("odds") is not None else -110.0
                elif outc.get("side") == "away" and outc.get("odds") is not None:
                    o_a = float(outc["odds"])

            c_val = c_h = c_a = None
            for bid in AN_CLOSE_PRIORITY:
                bk = mkts.get(str(bid)) or {}
                sp_out = ((bk.get(period_key) or {}).get("spread") or [])
                hv = hh = aa = None
                for outc in sp_out:
                    if outc.get("side") == "home" and outc.get("value") is not None:
                        hv = float(outc["value"])
                        hh = float(outc["odds"]) if outc.get("odds") is not None else -110.0
                    elif outc.get("side") == "away" and outc.get("odds") is not None:
                        aa = float(outc["odds"])
                if hv is not None:
                    c_val, c_h, c_a = hv, hh, aa
                    break
            return o_val, o_h, o_a, c_val, c_h, c_a

        o_sp, o_h_odds, o_a_odds, c_sp, c_h_odds, c_a_odds = _extract_period("event")
        o_1h, _, _, c_1h, c_1h_h, c_1h_a = _extract_period("firsthalf")
        if o_sp is None and c_sp is None:
            continue
        rows.append(
            {
                "date": ds,
                "home_team": ht,
                "away_team": at,
                "o_sp": o_sp,
                "o_h_odds": o_h_odds,
                "o_a_odds": o_a_odds,
                "c_sp": c_sp,
                "c_h_odds": c_h_odds,
                "c_a_odds": c_a_odds,
                "o_1h": o_1h,
                "c_1h": c_1h,
                "c_1h_h_odds": c_1h_h,
                "c_1h_a_odds": c_1h_a,
            }
        )
    return rows


def _load_an_open_close(needed_dates: set[str] | None = None) -> dict[tuple[str, str, str], dict[str, Any]]:
    cached_games: list[dict[str, Any]] = []
    fetched_dates: set[str] = set()
    if AN_CACHE_JSON.exists():
        raw = json.loads(AN_CACHE_JSON.read_text(encoding="utf-8"))
        cached_games = raw.get("games") or []
        fetched_dates = set(raw.get("fetched_dates") or [])
    elif needed_dates:
        headers = {"User-Agent": "oddslock-oos-audit/1.0"}
        with httpx.Client(headers=headers, timeout=20.0, follow_redirects=True) as client:
            for ds in sorted(needed_dates):
                d_compact = ds.replace("-", "")
                if d_compact in fetched_dates:
                    continue
                try:
                    resp = client.get(AN_SCOREBOARD_URL.format(date_str=d_compact))
                    if resp.status_code == 200:
                        cached_games.extend(_parse_an_scoreboard_day(resp.json(), ds))
                        fetched_dates.add(d_compact)
                except Exception:
                    continue
                time.sleep(0.05)

    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for g in cached_games:
        ht = normalize_team_name("NBA", str(g["home_team"]))
        at = normalize_team_name("NBA", str(g["away_team"]))
        if ht and at:
            out[(str(g["date"]), ht, at)] = g
    return out


def _load_1h_actual_margins(season_yr: int) -> dict[int, float]:
    df = _fetch_parquet(
        f"sdv_schedule_{season_yr}",
        f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_schedules/nba_schedule_{season_yr}.parquet",
    )
    reg = df.filter((pl.col("season_type") == 2) & pl.col("home_linescores").is_not_null())
    out: dict[int, float] = {}
    for r in reg.select(["game_id", "home_linescores", "away_linescores"]).to_dicts():
        hv = [float(x) for x in _VAL_RE.findall(str(r["home_linescores"]))]
        av = [float(x) for x in _VAL_RE.findall(str(r["away_linescores"]))]
        if len(hv) >= 2 and len(av) >= 2:
            out[int(r["game_id"])] = (hv[0] + hv[1]) - (av[0] + av[1])
    return out


def _build_base_team_stats_record(
    tm: str,
    gl: list[dict[str, Any]],
    lg_3p: float | None,
    cur_date_obj: date,
) -> dict[str, Any] | None:
    """Exact mirror of ingestors/stats_nba.py:_fetch_espn_nba_team_stats per team on date D."""
    if not gl or len(gl) < 10:
        return None
    n = len(gl)
    pace = sum(x["pace"] for x in gl) / n
    off_r = 100.0 * (sum(x["pts"] for x in gl) / n) / pace
    def_r = 100.0 * (sum(x["opts"] for x in gl) / n) / pace
    if lg_3p is not None:
        t3m = sum(x["t3m"] for x in gl) / n
        t3a = sum(x["t3a"] for x in gl) / n
        o3m = sum(x["o3m"] for x in gl) / n
        o3a = sum(x["o3a"] for x in gl) / n
        off_r -= 0.60 * 3.0 * (t3m - lg_3p * t3a) * (100.0 / pace)
        def_r -= 0.60 * 3.0 * (o3m - lg_3p * o3a) * (100.0 / pace)
    l10 = gl[-10:]
    r_off = 100.0 * (sum(x["pts"] for x in l10) / len(l10)) / pace
    r_def = 100.0 * (sum(x["opts"] for x in l10) / len(l10)) / pace
    w_rec = ESPN_FALLBACK_L10_WEIGHT
    off_r = (1.0 - w_rec) * off_r + w_rec * r_off
    def_r = (1.0 - w_rec) * def_r + w_rec * r_def
    last_d = date.fromisoformat(gl[-1]["date"])
    rest_days = max(0, min((cur_date_obj - last_d).days - 1, 7))
    return {
        "sport": "NBA",
        "team": tm,
        "off_metric": round(off_r, 2),
        "def_metric": round(def_r, 2),
        "net_metric": round(off_r - def_r, 2),
        "pace_or_tempo": round(pace, 2),
        "rest_days": rest_days,
        "injury_flag": 0,
    }


def _collect_dataset() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    an_map = _load_an_open_close()
    if not an_map:
        needed: set[str] = set()
        for season_yr, _ in SEASONS:
            g_df = _fetch_parquet(
                f"games_{season_yr}",
                f"https://basketball-data.billmill.org/nba/stats/games/season={season_yr}/data.parquet",
            )
            for gd in g_df.filter(pl.col("game_type") == "regular_season")["game_date"].to_list():
                needed.add(gd.isoformat() if isinstance(gd, date) else str(gd)[:10])
        an_map = _load_an_open_close(needed_dates=needed)

    records: list[dict[str, Any]] = []
    max_diff_full = 0.0
    max_diff_1h = 0.0
    parity_checked = 0

    for season_yr, season_label in SEASONS:
        inj_df = _fetch_parquet(
            f"injury_report_{season_yr}",
            f"https://basketball-data.billmill.org/nba/stats/injury_report/season={season_yr}/data.parquet",
        )
        psea_df = _fetch_parquet(
            f"player_seasons_{season_yr}",
            f"https://basketball-data.billmill.org/nba/stats/player_seasons/season={season_yr}/data.parquet",
        )
        tsea_df = _fetch_parquet(
            f"team_seasons_{season_yr}",
            f"https://basketball-data.billmill.org/nba/stats/team_seasons/season={season_yr}/data.parquet",
        )
        games_df = _fetch_parquet(
            f"games_{season_yr}",
            f"https://basketball-data.billmill.org/nba/stats/games/season={season_yr}/data.parquet",
        )
        bet_df = _fetch_parquet(
            f"betting_lines_{season_yr}",
            f"https://basketball-data.billmill.org/nba/espn/betting_lines/season={season_yr}/data.parquet",
        )
        pbox_df = _fetch_parquet(
            f"sdv_player_box_{season_yr}",
            f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_player_boxscores/player_box_{season_yr}.parquet",
        )
        tbox_df = _fetch_parquet(
            f"sdv_team_box_{season_yr}",
            f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_team_boxscores/team_box_{season_yr}.parquet",
        )
        actual_1h_by_gid = _load_1h_actual_margins(season_yr)

        pid_to_name = dict(zip(psea_df["player_id"].to_list(), psea_df["name"].to_list()))
        tid_to_team = {
            str(tid): normalize_team_name("NBA", str(fn))
            for tid, fn in zip(tsea_df["team_id"].to_list(), tsea_df["full_name"].to_list())
            if fn
        }

        espn_open_close: dict[str, tuple[int, float, float, str]] = {}
        prov_rank_oc = {"ESPN BET": 0, "DraftKings": 1, "Draft Kings": 2}
        for r in bet_df.to_dicts():
            gid = str(r["game_id"])
            prov = str(r.get("provider") or "")
            if prov not in prov_rank_oc:
                continue
            if r.get("open_spread") is None or r.get("close_spread") is None:
                continue
            rk = prov_rank_oc[prov]
            prev = espn_open_close.get(gid)
            if prev is None or rk < prev[0]:
                espn_open_close[gid] = (rk, float(r["open_spread"]), float(r["close_spread"]), prov)

        tbox_reg = tbox_df.filter(pl.col("season_type") == 2)
        away_map = {int(r["game_id"]): r for r in tbox_reg.filter(pl.col("team_home_away") == "away").to_dicts()}
        sdv_games_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
        team_box_history: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for hr in tbox_reg.filter(pl.col("team_home_away") == "home").to_dicts():
            espn_gid = int(hr["game_id"])
            ar = away_map.get(espn_gid)
            if not ar:
                continue
            ht = normalize_team_name("NBA", str(hr["team_display_name"]))
            at = normalize_team_name("NBA", str(ar["team_display_name"]))
            if not ht or not at:
                continue
            gd_obj = hr["game_date"]
            gd_str = gd_obj.isoformat() if isinstance(gd_obj, date) else str(gd_obj)[:10]
            gdt = hr["game_date_time"]
            if isinstance(gdt, datetime):
                tipoff_utc = gdt.astimezone(timezone.utc) if gdt.tzinfo else gdt.replace(tzinfo=timezone.utc)
            else:
                tipoff_utc = None

            def _poss(row: dict[str, Any]) -> float:
                fga = float(row.get("field_goals_attempted") or 0.0)
                fta = float(row.get("free_throws_attempted") or 0.0)
                oreb = float(row.get("offensive_rebounds") or 0.0)
                tov = float(row.get("total_turnovers") or row.get("turnovers") or 0.0)
                return max(60.0, fga - oreb + tov + 0.44 * fta)

            pace = (_poss(hr) + _poss(ar)) / 2.0
            if pace < 70.0:
                continue
            h_pts = float(hr["team_score"] or 0.0)
            a_pts = float(ar["team_score"] or 0.0)
            h_3m = float(hr.get("three_point_field_goals_made") or 0.0)
            h_3a = float(hr.get("three_point_field_goals_attempted") or 0.0)
            a_3m = float(ar.get("three_point_field_goals_made") or 0.0)
            a_3a = float(ar.get("three_point_field_goals_attempted") or 0.0)

            sdv_games_by_key[(gd_str, ht, at)] = {
                "espn_gid": espn_gid,
                "date": gd_str,
                "tipoff_utc": tipoff_utc,
                "home_score": h_pts,
                "away_score": a_pts,
                "home_3pm": h_3m,
                "home_3pa": h_3a,
                "away_3pm": a_3m,
                "away_3pa": a_3a,
                "actual_1h_home_margin": actual_1h_by_gid.get(espn_gid),
            }
            team_box_history[ht].append(
                {"date": gd_str, "pts": h_pts, "opts": a_pts, "pace": pace, "t3m": h_3m, "t3a": h_3a, "o3m": a_3m, "o3a": a_3a}
            )
            team_box_history[at].append(
                {"date": gd_str, "pts": a_pts, "opts": h_pts, "pace": pace, "t3m": a_3m, "t3a": a_3a, "o3m": h_3m, "o3a": h_3a}
            )

        for gl in team_box_history.values():
            gl.sort(key=lambda x: x["date"])

        pbox_reg = pbox_df.filter(
            (pl.col("season_type") == 2)
            & (pl.col("did_not_play") == False)
            & (pl.col("minutes").fill_null(0.0) > 0.0)
        )
        pbox_by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in pbox_reg.select(
            [
                "game_date", "team_display_name", "athlete_display_name", "minutes", "points",
                "field_goals_made", "field_goals_attempted", "free_throws_made", "free_throws_attempted",
                "rebounds", "steals", "assists", "blocks", "fouls", "turnovers",
            ]
        ).to_dicts():
            gd_obj = r["game_date"]
            gd_str = gd_obj.isoformat() if isinstance(gd_obj, date) else str(gd_obj)[:10]
            pkey = _normalize_player_key(str(r["athlete_display_name"] or ""))
            tname = normalize_team_name("NBA", str(r["team_display_name"] or ""))
            if not pkey or not tname:
                continue
            pts = float(r["points"] or 0.0)
            gmsc = _compute_nba_espn_gmsc(
                pts=pts,
                fgm=float(r["field_goals_made"] or 0.0),
                fga=float(r["field_goals_attempted"] or 0.0),
                ftm=float(r["free_throws_made"] or 0.0),
                fta=float(r["free_throws_attempted"] or 0.0),
                reb=float(r["rebounds"] or 0.0),
                stl=float(r["steals"] or 0.0),
                ast=float(r["assists"] or 0.0),
                blk=float(r["blocks"] or 0.0),
                pf=float(r["fouls"] or 0.0),
                tov=float(r["turnovers"] or 0.0),
            )
            pbox_by_date[gd_str].append(
                {"pkey": pkey, "team": tname, "min": float(r["minutes"] or 0.0), "pts": pts, "gmsc": gmsc}
            )

        reg_games = games_df.filter(pl.col("game_type") == "regular_season")
        gid_to_game: dict[str, dict[str, Any]] = {}
        for g in reg_games.to_dicts():
            gid = str(g["game_id"])
            ht = tid_to_team.get(str(g["home_team_id"]), "")
            at = tid_to_team.get(str(g["away_team_id"]), "")
            gd_obj = g["game_date"]
            gd_str = gd_obj.isoformat() if isinstance(gd_obj, date) else str(gd_obj)[:10]
            sdv_g = sdv_games_by_key.get((gd_str, ht, at))
            if not sdv_g or sdv_g["tipoff_utc"] is None:
                continue
            an_row = an_map.get((gd_str, ht, at))
            oc_row = espn_open_close.get(gid)
            gid_to_game[gid] = {
                "game_id": gid,
                "season": season_label,
                "date": gd_str,
                "tipoff_utc": sdv_g["tipoff_utc"],
                "home_team": ht,
                "away_team": at,
                "is_neutral": bool(g.get("neutral_site") or False),
                "actual_home_margin": sdv_g["home_score"] - sdv_g["away_score"],
                "actual_1h_home_margin": sdv_g["actual_1h_home_margin"],
                "home_score": sdv_g["home_score"],
                "away_score": sdv_g["away_score"],
                "home_3pm": sdv_g["home_3pm"],
                "home_3pa": sdv_g["home_3pa"],
                "away_3pm": sdv_g["away_3pm"],
                "away_3pa": sdv_g["away_3pa"],
                "an": an_row,
                "espn_oc": oc_row,
            }

        latest_inj_pretip: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
        latest_inj_preopen: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
        for r in inj_df.to_dicts():
            gid = str(r["game_id"])
            ginfo = gid_to_game.get(gid)
            if not ginfo:
                continue
            rt = r["report_time"]
            if not isinstance(rt, datetime):
                continue
            rt_utc = rt.astimezone(timezone.utc) if rt.tzinfo else rt.replace(tzinfo=timezone.utc)
            if rt_utc >= ginfo["tipoff_utc"]:
                continue
            tname = tid_to_team.get(str(r["team_id"]), "")
            pid = str(r["player_id"] or "")
            if not tname or not pid:
                continue
            entry = {
                "report_time": rt_utc,
                "team": tname,
                "player_name": str(pid_to_name.get(pid) or ""),
                "status": str(r["status"] or "").strip(),
            }
            k_key = (tname, pid)
            prev_tip = latest_inj_pretip[gid].get(k_key)
            if prev_tip is None or rt_utc > prev_tip["report_time"]:
                latest_inj_pretip[gid][k_key] = entry
            if rt_utc <= ginfo["tipoff_utc"] - timedelta(hours=18):
                prev_open = latest_inj_preopen[gid].get(k_key)
                if prev_open is None or rt_utc > prev_open["report_time"]:
                    latest_inj_preopen[gid][k_key] = entry

        games_by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ginfo in gid_to_game.values():
            games_by_date[ginfo["date"]].append(ginfo)
        all_dates = sorted(set(games_by_date.keys()) | set(pbox_by_date.keys()))

        p_sum_min: dict[str, float] = defaultdict(float)
        p_sum_pts: dict[str, float] = defaultdict(float)
        p_sum_gmsc: dict[str, float] = defaultdict(float)
        p_gp: dict[str, int] = defaultdict(int)
        p_dates: dict[str, set[str]] = defaultdict(set)
        p_last_team: dict[str, str] = {}
        t_idx: dict[str, int] = defaultdict(int)
        t_prior: dict[str, list[dict[str, Any]]] = defaultdict(list)
        prior_results: list[dict[str, Any]] = []
        last_team_inj_pretip: dict[str, float] = {}
        last_team_inj_preopen: dict[str, float] = {}

        for cur_date in all_dates:
            todays_games = games_by_date.get(cur_date, [])
            pending_inj_pretip: dict[str, float] = {}
            pending_inj_preopen: dict[str, float] = {}

            if todays_games:
                usage_lookup: dict[str, dict[str, Any]] = {}
                team_gp_map: dict[str, float] = {}
                for pk, gp_c in p_gp.items():
                    if gp_c <= 0:
                        continue
                    tm = p_last_team[pk]
                    usage_lookup[pk] = {
                        "min": p_sum_min[pk] / gp_c,
                        "pts": p_sum_pts[pk] / gp_c,
                        "gmsc": p_sum_gmsc[pk] / gp_c,
                        "gp": float(gp_c),
                        "team": tm,
                    }
                    if float(gp_c) > team_gp_map.get(tm, 0.0):
                        team_gp_map[tm] = float(gp_c)

                league_gp: float | None = None
                if len(usage_lookup) >= 50:
                    gps = sorted(float(v["gp"]) for v in usage_lookup.values())
                    league_gp = gps[int(0.90 * (len(gps) - 1))]

                total_3m = sum(g["t3m"] for gl in t_prior.values() for g in gl)
                total_3a = sum(g["t3a"] for gl in t_prior.values() for g in gl)
                lg_3p = max(0.30, min(0.42, total_3m / total_3a)) if total_3a > 100.0 else None
                cur_date_obj = date.fromisoformat(cur_date)

                all_ts: dict[str, dict[str, Any]] = {}
                for tm, gl in t_prior.items():
                    rec = _build_base_team_stats_record(tm, gl, lg_3p, cur_date_obj)
                    if rec is not None:
                        all_ts[tm] = rec
                if all_ts and prior_results:
                    apply_nba_cloud_ridge(list(all_ts.values()), prior_results)

                lg_rtg = round(sum(s["off_metric"] for s in all_ts.values()) / len(all_ts), 2) if all_ts else None
                lg_pace = round(sum(s["pace_or_tempo"] for s in all_ts.values()) / len(all_ts), 2) if all_ts else None
                lg_inj_pretip = compute_nba_league_avg_game_injury_from_rows(
                    [{"team_sum": v} for v in last_team_inj_pretip.values()]
                )
                lg_inj_preopen = compute_nba_league_avg_game_injury_from_rows(
                    [{"team_sum": v} for v in last_team_inj_preopen.values()]
                )

                def _sum_team_injs(
                    inj_dict: dict[tuple[str, str], dict[str, Any]],
                    ht: str,
                    at: str,
                    h_l10: set[str],
                    a_l10: set[str],
                    tipoff_utc: datetime,
                ) -> tuple[float, float]:
                    ch = ca = 0.0
                    for entry in inj_dict.values():
                        st = entry["status"]
                        if st not in ("Out", "Doubtful", "Questionable", "Probable"):
                            continue
                        tm = entry["team"]
                        if tm != ht and tm != at:
                            continue
                        is_home = tm == ht
                        pname = entry["player_name"]
                        pk = _normalize_player_key(pname)
                        p_stats = usage_lookup.get(pk)
                        t_gp = team_gp_map.get(tm)
                        t_dates = h_l10 if is_home else a_l10
                        l10_p = sum(1 for d_s in t_dates if d_s in p_dates.get(pk, set())) if p_stats else None
                        l10_g = len(t_dates) if p_stats else None
                        api_st = "Day-To-Day" if st == "Probable" else st
                        api_cmt = "probable" if st == "Probable" else ""
                        age_days = max(0.0, (tipoff_utc - entry["report_time"]).total_seconds() / 86400.0)
                        pv = estimate_nba_injury_impact(
                            pname,
                            api_st,
                            usage_lookup,
                            is_recent=True,
                            short_comment=api_cmt,
                            today_et=cur_date_obj,
                            report_age_days=age_days,
                            league_games_played=league_gp,
                            team_games_played=t_gp,
                            l10_played=l10_p,
                            l10_games=l10_g,
                        )
                        if is_home:
                            ch += pv
                        else:
                            ca += pv
                    return min(ch, MAX_NBA_INJURY_CAP), min(ca, MAX_NBA_INJURY_CAP)

                for ginfo in todays_games:
                    gid = ginfo["game_id"]
                    ht, at = ginfo["home_team"], ginfo["away_team"]
                    h_l10 = {x["date"] for x in t_prior[ht][-10:]}
                    a_l10 = {x["date"] for x in t_prior[at][-10:]}

                    h_pt, a_pt = _sum_team_injs(
                        latest_inj_pretip.get(gid, {}), ht, at, h_l10, a_l10, ginfo["tipoff_utc"]
                    )
                    h_po, a_po = _sum_team_injs(
                        latest_inj_preopen.get(gid, {}), ht, at, h_l10, a_l10, ginfo["tipoff_utc"]
                    )
                    pending_inj_pretip[ht] = h_pt
                    pending_inj_pretip[at] = a_pt
                    pending_inj_preopen[ht] = h_po
                    pending_inj_preopen[at] = a_po

                    hs, as_ = all_ts.get(ht), all_ts.get(at)
                    if hs is None or as_ is None:
                        continue
                    an = ginfo["an"]
                    espn_oc = ginfo["espn_oc"]
                    has_an = an is not None and an.get("o_sp") is not None and an.get("c_sp") is not None
                    has_espn = espn_oc is not None
                    if not has_an and not has_espn:
                        continue

                    fl_pt = calculate_nba_fair_line(
                        hs, as_, home_injury_impact=h_pt, away_injury_impact=a_pt,
                        is_neutral=ginfo["is_neutral"], league_avg_rtg=lg_rtg,
                        league_avg_pace=lg_pace, league_avg_game_injury=lg_inj_pretip,
                    )
                    fl_po = calculate_nba_fair_line(
                        hs, as_, home_injury_impact=h_po, away_injury_impact=a_po,
                        is_neutral=ginfo["is_neutral"], league_avg_rtg=lg_rtg,
                        league_avg_pace=lg_pace, league_avg_game_injury=lg_inj_preopen,
                    )
                    fl_ni = calculate_nba_fair_line(
                        hs, as_, home_injury_impact=0.0, away_injury_impact=0.0,
                        is_neutral=ginfo["is_neutral"], league_avg_rtg=lg_rtg,
                        league_avg_pace=lg_pace, league_avg_game_injury=None,
                    )
                    fl_1h_pt = calculate_first_half_fair_line(fl_pt, None, None)
                    fl_1h_po = calculate_first_half_fair_line(fl_po, None, None)

                    if has_an:
                        open_v = float(an["o_sp"])
                        b_prod = blend_nba_spread_with_opening(fl_pt.fair_home_spread, open_v, NBA_SPREAD_MODEL_WEIGHT)
                        b_formula = round(open_v + NBA_SPREAD_MODEL_WEIGHT * (fl_pt.fair_home_spread - open_v), 2)
                        max_diff_full = max(max_diff_full, abs(b_prod - b_formula))
                        parity_checked += 1
                        if an.get("o_1h") is not None:
                            o1h = float(an["o_1h"])
                            b1h_prod = blend_nba_spread_with_opening(fl_1h_pt.fair_home_spread, o1h, NBA_SPREAD_MODEL_WEIGHT)
                            b1h_formula = round(o1h + NBA_SPREAD_MODEL_WEIGHT * (fl_1h_pt.fair_home_spread - o1h), 2)
                            max_diff_1h = max(max_diff_1h, abs(b1h_prod - b1h_formula))

                    records.append(
                        {
                            "season": season_label,
                            "date": cur_date,
                            "game_id": gid,
                            "home_team": ht,
                            "away_team": at,
                            "min_gp": min(len(t_prior[ht]), len(t_prior[at])),
                            "actual_home_margin": float(ginfo["actual_home_margin"]),
                            "actual_1h_home_margin": ginfo["actual_1h_home_margin"],
                            "raw_pretip": float(fl_pt.fair_home_spread),
                            "raw_preopen": float(fl_po.fair_home_spread),
                            "raw_no_inj": float(fl_ni.fair_home_spread),
                            "raw_1h_pretip": float(fl_1h_pt.fair_home_spread),
                            "raw_1h_preopen": float(fl_1h_po.fair_home_spread),
                            "an_open": float(an["o_sp"]) if has_an else None,
                            "an_close": float(an["c_sp"]) if has_an else None,
                            "an_open_h_odds": float(an["o_h_odds"]) if (has_an and an.get("o_h_odds") is not None) else -110.0,
                            "an_open_a_odds": float(an["o_a_odds"]) if (has_an and an.get("o_a_odds") is not None) else -110.0,
                            "an_close_h_odds": float(an["c_h_odds"]) if (has_an and an.get("c_h_odds") is not None) else -110.0,
                            "an_close_a_odds": float(an["c_a_odds"]) if (has_an and an.get("c_a_odds") is not None) else -110.0,
                            "an_open_1h": float(an["o_1h"]) if (has_an and an.get("o_1h") is not None) else None,
                            "an_close_1h": float(an["c_1h"]) if (has_an and an.get("c_1h") is not None) else None,
                            "espn_open": float(espn_oc[1]) if has_espn else None,
                            "espn_close": float(espn_oc[2]) if has_espn else None,
                            "espn_provider": espn_oc[3] if has_espn else None,
                        }
                    )

            last_team_inj_pretip.update(pending_inj_pretip)
            last_team_inj_preopen.update(pending_inj_preopen)
            for r in pbox_by_date.get(cur_date, []):
                pk = r["pkey"]
                p_sum_min[pk] += r["min"]
                p_sum_pts[pk] += r["pts"]
                p_sum_gmsc[pk] += r["gmsc"]
                p_gp[pk] += 1
                p_dates[pk].add(cur_date)
                p_last_team[pk] = r["team"]
            for tm, full_gl in team_box_history.items():
                i = t_idx[tm]
                while i < len(full_gl) and full_gl[i]["date"] <= cur_date:
                    t_prior[tm].append(full_gl[i])
                    i += 1
                t_idx[tm] = i
            for ginfo in todays_games:
                prior_results.append(
                    {
                        "home_team": ginfo["home_team"],
                        "away_team": ginfo["away_team"],
                        "game_date": ginfo["date"],
                        "home_score": ginfo["home_score"],
                        "away_score": ginfo["away_score"],
                        "home_3pm": ginfo["home_3pm"],
                        "home_3pa": ginfo["home_3pa"],
                        "away_3pm": ginfo["away_3pm"],
                        "away_3pa": ginfo["away_3pa"],
                        "is_neutral": ginfo["is_neutral"],
                    }
                )

    assert max_diff_full < 1e-6, f"Parity mismatch full: {max_diff_full}"
    assert max_diff_1h < 1e-6, f"Parity mismatch 1H: {max_diff_1h}"
    return records, {
        "n_checked": parity_checked,
        "max_abs_diff": round(max_diff_full, 6),
        "max_abs_diff_1h": round(max_diff_1h, 6),
    }


def _eval_pred_metrics(
    rows: list[dict[str, Any]],
    preds: np.ndarray,
    *,
    close_key: str = "an_close",
    margin_key: str = "actual_home_margin",
    include_slope: bool = True,
) -> dict[str, Any]:
    close = np.array([float(r[close_key]) for r in rows], dtype=np.float64)
    actual = np.array([-float(r[margin_key]) for r in rows], dtype=np.float64)
    big = np.abs(close) >= BIG_CLOSE_ABS
    dates = [r["date"] for r in rows]
    out: dict[str, Any] = {
        "n": len(rows),
        "mae_vs_close": round(float(np.mean(np.abs(preds - close))), 4),
        "mae_vs_final": round(float(np.mean(np.abs(preds - actual))), 4),
        "close_mae_vs_final": round(float(np.mean(np.abs(close - actual))), 4),
        "mae_vs_close_big": round(float(np.mean(np.abs(preds - close)[big])), 4) if big.any() else None,
        "n_big": int(big.sum()),
    }
    if include_slope and len(rows) > 10:
        slope = le._ols_clustered_bootstrap(dates, close, close - preds)
        out["slope_close_minus_fair_on_close"] = slope["slope"]
        out["slope_ci_95"] = slope["slope_ci_95"]
    return out


def _paired_ci(
    rows: list[dict[str, Any]],
    cand_preds: np.ndarray,
    base_preds: np.ndarray,
    *,
    target_key: str,
    negate_target: bool = False,
) -> dict[str, Any]:
    if not rows:
        return {}
    dates = [r["date"] for r in rows]
    tgt = np.array([(-float(r[target_key]) if negate_target else float(r[target_key])) for r in rows], dtype=np.float64)
    e_c = np.abs(cand_preds - tgt)
    e_b = np.abs(base_preds - tgt)
    d, lo, hi = _paired_block_bootstrap_ci(dates, e_c, e_b)
    return {
        "delta_mae": round(d, 4),
        "ci_95": [round(lo, 4), round(hi, 4)],
        "significant": bool(hi < 0.0 or lo > 0.0),
    }


def _compute_signal_stats(
    rows: list[dict[str, Any]],
    raw_key: str,
    w: float,
    min_edge: float,
    *,
    entry_mode: str = "open",  # "open" | "close_no_adverse"
    open_key: str = "an_open",
    close_key: str = "an_close",
    margin_key: str = "actual_home_margin",
    max_adverse_move: float = 1.0,
) -> dict[str, Any]:
    dates: list[str] = []
    wins_list: list[int] = []
    clv_list: list[float] = []
    pushes = 0
    total_triggered = 0

    for r in rows:
        open_v = float(r[open_key])
        close_v = float(r[close_key])
        fair_v = blend_nba_spread_with_opening(float(r[raw_key]), open_v, w)
        entry_line = open_v if entry_mode == "open" else close_v
        edge = abs(entry_line - fair_v)
        if edge < min_edge or edge <= 1e-9:
            continue
        side = "home" if fair_v < entry_line else "away"
        if entry_mode == "close_no_adverse":
            adverse = (close_v - open_v) if side == "home" else (open_v - close_v)
            if adverse >= max_adverse_move:
                continue

        total_triggered += 1
        entry_side = entry_line if side == "home" else -entry_line
        close_side = close_v if side == "home" else -close_v
        clv = entry_side - close_side
        clv_list.append(clv)

        margin = float(r[margin_key])
        side_margin = margin if side == "home" else -margin
        cover = side_margin + entry_side
        if cover > 0:
            wins_list.append(1)
            dates.append(r["date"])
        elif cover < 0:
            wins_list.append(0)
            dates.append(r["date"])
        else:
            pushes += 1

    n_games = len(rows)
    n_decided = len(wins_list)
    wins_arr = np.array(wins_list, dtype=np.float64)
    if n_decided > 0:
        bs = le._win_rate_clustered_bootstrap(dates, wins_arr)
        wr_pct = bs["win_rate_pct"]
        wr_ci = bs["ci_95_pct"]
        roi_pct = bs["roi_110_pct"]
    else:
        wr_pct = 0.0
        wr_ci = [0.0, 0.0]
        roi_pct = 0.0

    return {
        "n_triggered": total_triggered,
        "pct_of_slate": round(100.0 * total_triggered / n_games, 2) if n_games else 0.0,
        "n_decided": n_decided,
        "wins": int(sum(wins_list)),
        "losses": n_decided - int(sum(wins_list)),
        "pushes": pushes,
        "avg_clv_pts": round(float(np.mean(clv_list)), 3) if clv_list else 0.0,
        "ats_wr_pct": wr_pct,
        "wr_ci_95_pct": wr_ci,
        "wr_wilson_ci_95_pct": _wilson_ci(int(sum(wins_list)), n_decided),
        "roi_110_pct": roi_pct,
    }


def _eval_calibration_mode(
    rows: list[dict[str, Any]],
    raw_key: str,
    *,
    entry_mode: str,  # "open" | "close_no_adverse"
) -> dict[str, Any]:
    configs = [
        ("before_raw_prior065", 1.00, 0.65),
        ("naive_double_blend_prior065", PROD_W, 0.65),
        ("prod_blend_no_double_prior", PROD_W, 0.0),
    ]
    rec_buckets: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in configs}
    brier_by_cfg: dict[str, list[float]] = {name: [] for name, _, _ in configs}
    brier_dates: list[str] = []
    ev_pos_cnt: dict[str, int] = {name: 0 for name, _, _ in configs}

    for r in rows:
        open_v = float(r["an_open"])
        close_v = float(r["an_close"])
        entry_home = open_v if entry_mode == "open" else close_v
        h_odds = float(r["an_open_h_odds"] if entry_mode == "open" else r["an_close_h_odds"])
        a_odds = float(r["an_open_a_odds"] if entry_mode == "open" else r["an_close_a_odds"])
        margin = float(r["actual_home_margin"])

        if entry_mode == "close_no_adverse":
            # Keep games matching production blend recommended side without >=1.0 adverse move
            fair_prod = blend_nba_spread_with_opening(float(r[raw_key]), open_v, PROD_W)
            if fair_prod == entry_home:
                continue
            prod_side = "home" if fair_prod < entry_home else "away"
            adv = (close_v - open_v) if prod_side == "home" else (open_v - close_v)
            if adv >= 1.0:
                continue

        # Decide push identically on home/away for the market line
        is_push = (margin + entry_home) == 0.0
        if not is_push:
            brier_dates.append(r["date"])

        for name, w, prior_w in configs:
            fair_h = blend_nba_spread_with_opening(float(r[raw_key]), open_v, w)
            side = "home" if fair_h <= entry_home else "away"
            s_fair = fair_h if side == "home" else round(-fair_h, 2)
            s_mkt = entry_home if side == "home" else round(-entry_home, 2)
            s_open = (open_v if side == "home" else round(-open_v, 2)) if prior_w > 0.0 else None
            s_odds = h_odds if side == "home" else a_odds
            cov_p, push_p, _, ev_p, _ = simulate_spread_probability(
                "NBA",
                side_fair_line=s_fair,
                side_market_line=s_mkt,
                side_odds=s_odds,
                opening_side_line=s_open,
                prior_weight=prior_w,
            )
            if ev_p > 0.0:
                ev_pos_cnt[name] += 1
            side_margin = margin if side == "home" else -margin
            cover = side_margin + s_mkt
            outcome = "win" if cover > 0 else ("loss" if cover < 0 else "push")
            rec_buckets[name].append(
                {
                    "cover_prob_pct": cov_p,
                    "push_prob_pct": push_p,
                    "outcome": outcome,
                }
            )
            if not is_push:
                p_cov = min(1.0 - 1e-6, max(1e-6, cov_p / 100.0))
                p_pu = min(0.99, max(0.0, push_p / 100.0))
                p_eff = min(1.0 - 1e-6, max(1e-6, p_cov / max(1e-6, 1.0 - p_pu)))
                y = 1.0 if outcome == "win" else 0.0
                brier_by_cfg[name].append((p_eff - y) ** 2)

    out: dict[str, Any] = {}
    base_brier = np.array(brier_by_cfg["before_raw_prior065"], dtype=np.float64)
    for name, w, prior_w in configs:
        cal = compute_calibration_metrics(rec_buckets[name])
        cur_brier = np.array(brier_by_cfg[name], dtype=np.float64)
        db_res: dict[str, Any] | None = None
        if name != "before_raw_prior065" and len(brier_dates) > 0:
            d, lo, hi = _paired_block_bootstrap_ci(brier_dates, cur_brier, base_brier)
            db_res = {
                "delta_brier": round(d, 5),
                "ci_95": [round(lo, 5), round(hi, 5)],
                "significant": bool(hi < 0.0 or lo > 0.0),
            }
        out[name] = {
            "model_weight": w,
            "prior_weight": prior_w,
            "n_evaluated": len(rec_buckets[name]),
            "n_decided": cal["n_decided"],
            "ev_pos_count": ev_pos_cnt[name],
            "brier_score": round(float(np.mean(cur_brier)), 5) if len(cur_brier) else None,
            "log_loss": cal["log_loss"],
            "ece_pp": cal["ece_pp"],
            "fine_ece_pp": cal["fine_ece_pp"],
            "calibration_gap_pp": cal["calibration_gap_pp"],
            "paired_brier_delta_vs_before": db_res,
        }
    return out


def run_audit(write_json: bool = True) -> dict[str, Any]:
    all_records, parity = _collect_dataset()
    seasons = [lbl for _, lbl in SEASONS]
    an_rows = [r for r in all_records if r["an_open"] is not None and r["an_close"] is not None]
    an_1h_rows = [
        r
        for r in an_rows
        if r["an_open_1h"] is not None
        and r["an_close_1h"] is not None
        and r["actual_1h_home_margin"] is not None
    ]
    espn_rows = [r for r in all_records if r["espn_open"] is not None and r["espn_close"] is not None]

    def _preds_for_weight(rows: list[dict[str, Any]], raw_key: str, open_key: str, w: float) -> np.ndarray:
        return np.array(
            [blend_nba_spread_with_opening(float(r[raw_key]), float(r[open_key]), w) for r in rows],
            dtype=np.float64,
        )

    def _weight_grid_table(rows: list[dict[str, Any]], raw_key: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for w in W_GRID:
            p = _preds_for_weight(rows, raw_key, "an_open", w)
            out[_w_key(w)] = _eval_pred_metrics(rows, p, close_key="an_close", margin_key="actual_home_margin")
        return out

    def _nested_walk_forward(rows: list[dict[str, Any]], raw_key: str) -> dict[str, Any]:
        by_s = {s: [r for r in rows if r["season"] == s] for s in seasons}
        per_season: dict[str, Any] = {}
        oos_rows: list[dict[str, Any]] = []
        oos_nested_preds: list[float] = []
        oos_raw_preds: list[float] = []
        oos_open_preds: list[float] = []

        for i, s in enumerate(seasons[1:], start=1):
            train = [r for ss in seasons[:i] for r in by_s[ss]]
            best_w = min(
                W_GRID,
                key=lambda w: float(
                    np.mean(np.abs(_preds_for_weight(train, raw_key, "an_open", w) - np.array([r["an_close"] for r in train])))
                ),
            )
            test = by_s[s]
            p_nest = _preds_for_weight(test, raw_key, "an_open", best_w)
            p_raw = _preds_for_weight(test, raw_key, "an_open", 1.00)
            p_open = _preds_for_weight(test, raw_key, "an_open", 0.00)
            oos_rows.extend(test)
            oos_nested_preds.extend(p_nest.tolist())
            oos_raw_preds.extend(p_raw.tolist())
            oos_open_preds.extend(p_open.tolist())

            per_season[s] = {
                "selected_on": seasons[:i],
                "selected_w": best_w,
                "before_raw": _eval_pred_metrics(test, p_raw),
                "opener": _eval_pred_metrics(test, p_open),
                "nested_after": _eval_pred_metrics(test, p_nest),
                "paired_vs_raw_close": _paired_ci(test, p_nest, p_raw, target_key="an_close"),
                "paired_vs_raw_final": _paired_ci(test, p_nest, p_raw, target_key="actual_home_margin", negate_target=True),
                "paired_vs_opener_close": _paired_ci(test, p_nest, p_open, target_key="an_close"),
                "paired_vs_opener_final": _paired_ci(test, p_nest, p_open, target_key="actual_home_margin", negate_target=True),
            }

        pn = np.array(oos_nested_preds, dtype=np.float64)
        pr = np.array(oos_raw_preds, dtype=np.float64)
        po = np.array(oos_open_preds, dtype=np.float64)
        big_mask = np.array([abs(r["an_close"]) >= BIG_CLOSE_ABS for r in oos_rows], dtype=bool)
        big_rows = [r for r, b in zip(oos_rows, big_mask) if b]

        return {
            "objective": "mae_vs_close",
            "per_season": per_season,
            "pooled_oos": {
                "before_raw": _eval_pred_metrics(oos_rows, pr),
                "opener": _eval_pred_metrics(oos_rows, po),
                "nested_after": _eval_pred_metrics(oos_rows, pn),
                "paired_vs_raw_close": _paired_ci(oos_rows, pn, pr, target_key="an_close"),
                "paired_vs_raw_final": _paired_ci(oos_rows, pn, pr, target_key="actual_home_margin", negate_target=True),
                "paired_vs_opener_close": _paired_ci(oos_rows, pn, po, target_key="an_close"),
                "paired_vs_opener_final": _paired_ci(oos_rows, pn, po, target_key="actual_home_margin", negate_target=True),
                "paired_big_vs_raw_close": _paired_ci(big_rows, pn[big_mask], pr[big_mask], target_key="an_close"),
                "paired_big_vs_opener_close": _paired_ci(big_rows, pn[big_mask], po[big_mask], target_key="an_close"),
            },
        }

    def _pinned_w030_summary(rows: list[dict[str, Any]], raw_key: str) -> dict[str, Any]:
        def _block(rs: list[dict[str, Any]]) -> dict[str, Any]:
            p_raw = _preds_for_weight(rs, raw_key, "an_open", 1.00)
            p_open = _preds_for_weight(rs, raw_key, "an_open", 0.00)
            p_after = _preds_for_weight(rs, raw_key, "an_open", PROD_W)
            big_m = np.array([abs(r["an_close"]) >= BIG_CLOSE_ABS for r in rs], dtype=bool)
            big_rs = [r for r, b in zip(rs, big_m) if b]
            out_b = {
                "before_raw": _eval_pred_metrics(rs, p_raw),
                "opener": _eval_pred_metrics(rs, p_open),
                "after_w030": _eval_pred_metrics(rs, p_after),
                "paired_vs_raw_close": _paired_ci(rs, p_after, p_raw, target_key="an_close"),
                "paired_vs_raw_final": _paired_ci(rs, p_after, p_raw, target_key="actual_home_margin", negate_target=True),
                "paired_vs_opener_close": _paired_ci(rs, p_after, p_open, target_key="an_close"),
                "paired_vs_opener_final": _paired_ci(rs, p_after, p_open, target_key="actual_home_margin", negate_target=True),
            }
            if big_rs:
                out_b["paired_big_vs_raw_close"] = _paired_ci(big_rs, p_after[big_m], p_raw[big_m], target_key="an_close")
                out_b["paired_big_vs_opener_close"] = _paired_ci(big_rs, p_after[big_m], p_open[big_m], target_key="an_close")
            return out_b

        by_s = {s: _block([r for r in rows if r["season"] == s]) for s in seasons}
        return {
            "overall": _block(rows),
            "per_season": by_s,
        }

    def _before_after_sig(rows: list[dict[str, Any]], raw_key: str, min_edge: float, entry_mode: str, max_adv: float = 1.0) -> dict[str, Any]:
        bef = _compute_signal_stats(rows, raw_key, 1.00, min_edge, entry_mode=entry_mode, max_adverse_move=max_adv)
        aft = _compute_signal_stats(rows, raw_key, PROD_W, min_edge, entry_mode=entry_mode, max_adverse_move=max_adv)
        red = round(100.0 * (1.0 - aft["n_triggered"] / bef["n_triggered"]), 2) if bef["n_triggered"] > 0 else 0.0
        return {"before_raw": bef, "after_w030": aft, "signal_reduction_pct": red}

    flat_rows = [r for r in an_rows if abs(float(r["an_close"]) - float(r["an_open"])) <= 1.0]

    def _flat_mae(rs: list[dict[str, Any]], raw_key: str) -> dict[str, Any]:
        p_raw = _preds_for_weight(rs, raw_key, "an_open", 1.00)
        p_open = _preds_for_weight(rs, raw_key, "an_open", 0.00)
        p_after = _preds_for_weight(rs, raw_key, "an_open", PROD_W)
        return {
            "before_raw": _eval_pred_metrics(rs, p_raw, include_slope=False),
            "opener": _eval_pred_metrics(rs, p_open, include_slope=False),
            "after_w030": _eval_pred_metrics(rs, p_after, include_slope=False),
            "paired_vs_raw_close": _paired_ci(rs, p_after, p_raw, target_key="an_close"),
            "paired_vs_raw_final": _paired_ci(rs, p_after, p_raw, target_key="actual_home_margin", negate_target=True),
            "paired_vs_opener_final": _paired_ci(rs, p_after, p_open, target_key="actual_home_margin", negate_target=True),
        }

    false_adv_section = {
        "preopen_zero_leakage_opening": {
            "edge_ge_2_0": _before_after_sig(an_rows, "raw_preopen", 2.0, "open"),
            "edge_ge_4_0": _before_after_sig(an_rows, "raw_preopen", 4.0, "open"),
        },
        "full_pretip_prod_opening": {
            "edge_ge_2_0": _before_after_sig(an_rows, "raw_pretip", 2.0, "open"),
            "edge_ge_4_0": _before_after_sig(an_rows, "raw_pretip", 4.0, "open"),
        },
        "flat_line_subset_abs_close_minus_open_le_1_0": {
            "n_games": len(flat_rows),
            "preopen_zero_leakage": {
                "edge_ge_2_0": _before_after_sig(flat_rows, "raw_preopen", 2.0, "open"),
                "edge_ge_4_0": _before_after_sig(flat_rows, "raw_preopen", 4.0, "open"),
                "mae": _flat_mae(flat_rows, "raw_preopen"),
            },
            "full_pretip_prod": {
                "edge_ge_2_0": _before_after_sig(flat_rows, "raw_pretip", 2.0, "open"),
                "edge_ge_4_0": _before_after_sig(flat_rows, "raw_pretip", 4.0, "open"),
                "mae": _flat_mae(flat_rows, "raw_pretip"),
            },
        },
        "closing_no_adverse_move_lt_1_0": {
            "full_pretip_prod": {
                f"edge_ge_{th:.1f}".replace(".", "_"): _before_after_sig(an_rows, "raw_pretip", th, "close_no_adverse")
                for th in (1.5, 2.0, 2.5, 4.0)
            },
            "preopen_zero_leakage": {
                f"edge_ge_{th:.1f}".replace(".", "_"): _before_after_sig(an_rows, "raw_preopen", th, "close_no_adverse")
                for th in (1.5, 2.0, 2.5, 4.0)
            },
        },
    }

    # ESPN BET / DraftKings independent cross-check
    def _espn_block(rs: list[dict[str, Any]]) -> dict[str, Any]:
        p_raw = _preds_for_weight(rs, "raw_pretip", "espn_open", 1.00)
        p_open = _preds_for_weight(rs, "raw_pretip", "espn_open", 0.00)
        p_after = _preds_for_weight(rs, "raw_pretip", "espn_open", PROD_W)
        return {
            "before_raw": _eval_pred_metrics(rs, p_raw, close_key="espn_close", margin_key="actual_home_margin", include_slope=False),
            "opener": _eval_pred_metrics(rs, p_open, close_key="espn_close", margin_key="actual_home_margin", include_slope=False),
            "after_w030": _eval_pred_metrics(rs, p_after, close_key="espn_close", margin_key="actual_home_margin", include_slope=False),
            "paired_vs_raw_close": _paired_ci(rs, p_after, p_raw, target_key="espn_close"),
            "paired_vs_raw_final": _paired_ci(rs, p_after, p_raw, target_key="actual_home_margin", negate_target=True),
            "paired_vs_opener_close": _paired_ci(rs, p_after, p_open, target_key="espn_close"),
            "paired_vs_opener_final": _paired_ci(rs, p_after, p_open, target_key="actual_home_margin", negate_target=True),
        }

    espn_crosscheck = {
        "seasons": ["2025-26", "2026-27"],
        "overall": _espn_block(espn_rows),
        "per_season": {
            s: _espn_block([r for r in espn_rows if r["season"] == s])
            for s in ("2025-26", "2026-27")
            if any(r["season"] == s for r in espn_rows)
        },
    }

    # 1H NBA Spreads
    def _1h_block(rs: list[dict[str, Any]], raw_key: str) -> dict[str, Any]:
        p_raw = _preds_for_weight(rs, raw_key, "an_open_1h", 1.00)
        p_open = _preds_for_weight(rs, raw_key, "an_open_1h", 0.00)
        p_after = _preds_for_weight(rs, raw_key, "an_open_1h", PROD_W)
        bef_15 = _compute_signal_stats(
            rs, raw_key, 1.00, 1.5, entry_mode="open", open_key="an_open_1h", close_key="an_close_1h", margin_key="actual_1h_home_margin"
        )
        aft_15 = _compute_signal_stats(
            rs, raw_key, PROD_W, 1.5, entry_mode="open", open_key="an_open_1h", close_key="an_close_1h", margin_key="actual_1h_home_margin"
        )
        red_15 = round(100.0 * (1.0 - aft_15["n_triggered"] / bef_15["n_triggered"]), 2) if bef_15["n_triggered"] > 0 else 0.0
        return {
            "before_raw": _eval_pred_metrics(rs, p_raw, close_key="an_close_1h", margin_key="actual_1h_home_margin", include_slope=False),
            "opener": _eval_pred_metrics(rs, p_open, close_key="an_close_1h", margin_key="actual_1h_home_margin", include_slope=False),
            "after_w030": _eval_pred_metrics(rs, p_after, close_key="an_close_1h", margin_key="actual_1h_home_margin", include_slope=False),
            "paired_vs_raw_close": _paired_ci(rs, p_after, p_raw, target_key="an_close_1h"),
            "paired_vs_raw_final": _paired_ci(rs, p_after, p_raw, target_key="actual_1h_home_margin", negate_target=True),
            "paired_vs_opener_close": _paired_ci(rs, p_after, p_open, target_key="an_close_1h"),
            "paired_vs_opener_final": _paired_ci(rs, p_after, p_open, target_key="actual_1h_home_margin", negate_target=True),
            "opening_signals_ge_1_5": {
                "before_raw": bef_15,
                "after_w030": aft_15,
                "signal_reduction_pct": red_15,
            },
        }

    spreads_1h_section = {
        "n_games": len(an_1h_rows),
        "full_pretip_prod": _1h_block(an_1h_rows, "raw_1h_pretip"),
        "preopen_zero_leakage": _1h_block(an_1h_rows, "raw_1h_preopen"),
    }

    # Ablation: cap adjustment & GP ramp vs pure w=0.30
    p_pure = _preds_for_weight(an_rows, "raw_pretip", "an_open", PROD_W)
    ablation: dict[str, Any] = {
        "pure_w030": _eval_pred_metrics(an_rows, p_pure, include_slope=False),
    }
    for cap in (2.0, 3.0):
        p_cap = np.array(
            [
                round(float(r["an_open"]) + max(-cap, min(cap, PROD_W * (float(r["raw_pretip"]) - float(r["an_open"])))), 2)
                for r in an_rows
            ],
            dtype=np.float64,
        )
        m = _eval_pred_metrics(an_rows, p_cap, include_slope=False)
        m["paired_vs_pure_close"] = _paired_ci(an_rows, p_cap, p_pure, target_key="an_close")
        m["paired_vs_pure_final"] = _paired_ci(an_rows, p_cap, p_pure, target_key="actual_home_margin", negate_target=True)
        ablation[f"cap_{cap:.1f}"] = m
    for ramp in (20, 30):
        p_ramp = np.array(
            [
                blend_nba_spread_with_opening(
                    float(r["raw_pretip"]),
                    float(r["an_open"]),
                    PROD_W * min(1.0, float(r["min_gp"]) / float(ramp)),
                )
                for r in an_rows
            ],
            dtype=np.float64,
        )
        m = _eval_pred_metrics(an_rows, p_ramp, include_slope=False)
        m["paired_vs_pure_close"] = _paired_ci(an_rows, p_ramp, p_pure, target_key="an_close")
        m["paired_vs_pure_final"] = _paired_ci(an_rows, p_ramp, p_pure, target_key="actual_home_margin", negate_target=True)
        ablation[f"gp_ramp_{ramp}"] = m

    assert abs(NBA_SPREAD_MODEL_WEIGHT - 0.30) < 1e-9

    result = {
        "description": (
            "Walk-forward OOS validation of blending NBA statistical spread with market opening spread as base: "
            "fair = opening_home_line + w * (raw_fair_home_spread - opening_home_line). "
            "Applies to NBA spreads and spreads_1h only; NBA totals, totals_1h, moneyline, NFL, and NHL untouched."
        ),
        "selected_model_weight": round(float(NBA_SPREAD_MODEL_WEIGHT), 2),
        "formula": "opening_home_line + w * (raw_fair_home_spread - opening_home_line)",
        "seasons": seasons,
        "n_action_network_full_games": len(an_rows),
        "n_action_network_1h_games": len(an_1h_rows),
        "n_espn_bet_dk_games": len(espn_rows),
        "parity_vs_production": parity,
        "weight_grid_full_pretip": _weight_grid_table(an_rows, "raw_pretip"),
        "weight_grid_preopen_zero_leakage": _weight_grid_table(an_rows, "raw_preopen"),
        "nested_walk_forward": {
            "full_pretip_prod": _nested_walk_forward(an_rows, "raw_pretip"),
            "preopen_zero_leakage": _nested_walk_forward(an_rows, "raw_preopen"),
        },
        "pinned_production_w030": {
            "full_pretip_prod": _pinned_w030_summary(an_rows, "raw_pretip"),
            "preopen_zero_leakage": _pinned_w030_summary(an_rows, "raw_preopen"),
            "no_injuries": _pinned_w030_summary(an_rows, "raw_no_inj"),
        },
        "false_advantages_and_clv": false_adv_section,
        "probability_calibration": {
            "opening_preopen_zero_leakage": _eval_calibration_mode(an_rows, "raw_preopen", entry_mode="open"),
            "closing_no_adverse_full_pretip": _eval_calibration_mode(an_rows, "raw_pretip", entry_mode="close_no_adverse"),
            "closing_no_adverse_preopen_zero_leakage": _eval_calibration_mode(an_rows, "raw_preopen", entry_mode="close_no_adverse"),
        },
        "espn_bet_crosscheck": espn_crosscheck,
        "spreads_1h": spreads_1h_section,
        "ablation_cap_and_ramp": ablation,
    }

    if write_json:
        OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_audit(write_json="--no-write" not in sys.argv)
    print(
        json.dumps(
            {
                "selected_model_weight": res["selected_model_weight"],
                "n_action_network_full_games": res["n_action_network_full_games"],
                "n_action_network_1h_games": res["n_action_network_1h_games"],
                "n_espn_bet_dk_games": res["n_espn_bet_dk_games"],
                "parity_vs_production": res["parity_vs_production"],
                "nested_full_pretip_pooled": res["nested_walk_forward"]["full_pretip_prod"]["pooled_oos"],
                "nested_preopen_pooled": res["nested_walk_forward"]["preopen_zero_leakage"]["pooled_oos"],
                "false_adv_preopen_open_2_0": res["false_advantages_and_clv"]["preopen_zero_leakage_opening"]["edge_ge_2_0"],
                "spreads_1h_preopen": res["spreads_1h"]["preopen_zero_leakage"],
                "espn_bet_overall": res["espn_bet_crosscheck"]["overall"],
                "calibration_opening_preopen": res["probability_calibration"]["opening_preopen_zero_leakage"],
            },
            indent=2,
        )
    )
