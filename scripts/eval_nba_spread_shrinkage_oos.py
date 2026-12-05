"""
Read-only walk-forward OOS audit of NBA spread shrinkage (NBA_NET_RATING_SHRINKAGE x NBA_PACE_SHRINKAGE)
and 1H total impact of the deployed full-game totals shrinkage (0.72/0.75/0.85 -> 0.85/0.88/1.00).

Zero edits to engine/, ingestors/, or config/.

Data sources (100% public Parquet downloads, zero anti-bot bypass):
  - Player & team box scores + 1H quarter linescores (nba_schedule_{2025,2026,2027}.parquet):
    sportsdataverse/sportsdataverse-data (CC-BY-4.0)
  - Official NBA pre-game injury snapshots + public closing lines:
    llimllib/nba_data (public Parquet; no 1H closing lines available)
  - Optional local cross-check (NOT committed): /tmp/oddslock_audit_cache/an_nba_oos_lines.json (full-game lines only)

Protocol:
  1. Strict causal 2024-27 regular-season dataset (n=2,313, parity 0.000000 with current production main:
     v3 NBA injury weights 0.75/0.25, ramp_lo=0.15, q=0.42, k=0.14; totals shrinkage 0.85/0.88/1.00).
  2. Spreads 4x3 grid: NBA_NET_RATING_SHRINKAGE in {0.78, 0.85, 0.92, 1.00} x NBA_PACE_SHRINKAGE in {0.75, 0.90, 1.00}.
     Strict nested walk-forward (2025-26 selected on 2024-25; 2026-27 selected on 2024-25..2025-26).
     MAE vs closing spread (public + AN local) and actual final margin, date-clustered 95% CIs, and
     over-shrinkage slope (close - fair) ~ close before vs after.
  3. Edge-bucket simulation (2-4, 4-6, 6-8, >=8 pts vs 52.38% breakeven) for current vs winner,
     split by big favorites (|close| >= 9.0) vs rest (|close| < 9.0).
  4. 1H totals check (Render cloud behavior: calculate_first_half_fair_line without 1H profiles = full_fair.fair_total * 0.505)
     against actual 1H final totals (Q1+Q2), comparing pre-deploy (0.72/0.75/0.85) vs deployed (0.85/0.88/1.00).
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import polars as pl

from config.settings import settings
from engine.fair_line import (
    MAX_NBA_INJURY_CAP,
    NBA_1H_TOTAL_SCALE,
    NBA_B2B_TRAVEL_PENALTY,
    NBA_NET_RATING_SHRINKAGE,
    NBA_PACE_LEAGUE_AVG,
    NBA_PACE_SHRINKAGE,
    NBA_TOTAL_DEF_SHRINKAGE,
    NBA_TOTAL_OFF_SHRINKAGE,
    NBA_TOTAL_PACE_SHRINKAGE,
    calculate_first_half_fair_line,
    calculate_nba_fair_line,
    compute_nba_league_avg_game_injury_from_rows,
    nba_timezone_delta,
)
from ingestors.injuries import (
    _compute_nba_espn_gmsc,
    _normalize_player_key,
    estimate_nba_injury_impact,
)
from ingestors.stats_nba import ESPN_FALLBACK_L10_WEIGHT
from ingestors.team_names import normalize_team_name
from scripts.eval_nba_injury_oos import (
    SEASONS,
    _fetch_parquet,
    _load_local_an_closing_lines,
    _paired_block_bootstrap_ci,
)
from scripts.eval_nba_large_edges_oos import (
    BREAKEVEN_WIN_RATE,
    _calc_param_total,
    _ols_clustered_bootstrap,
    _win_rate_clustered_bootstrap,
)

OUT_JSON = _ROOT / "validation" / "nba_spread_shrinkage_oos_results.json"

NET_SHRINK_GRID: tuple[float, ...] = (0.78, 0.85, 0.92, 1.00)
PACE_SHRINK_GRID: tuple[float, ...] = (0.75, 0.90, 1.00)
SPREAD_GRID: list[tuple[float, float]] = [(ns, ps) for ns in NET_SHRINK_GRID for ps in PACE_SHRINK_GRID]
CURR_SP_KEY: tuple[float, float] = (0.78, 0.75)

_VAL_RE = re.compile(r"'value':\s*([0-9.]+)")


def _calc_param_spread(
    hs: dict[str, Any],
    as_: dict[str, Any],
    h_inj: float,
    a_inj: float,
    is_neutral: bool,
    *,
    net_s: float,
    pace_s: float,
) -> float:
    """Exact mirror of calculate_nba_fair_line fair_home_spread parameterized by (net_s, pace_s)."""
    home_net = float(hs["net_metric"])
    away_net = float(as_["net_metric"])
    avg_pace = (float(hs["pace_or_tempo"]) + float(as_["pace_or_tempo"])) / 2.0
    reg_pace = pace_s * avg_pace + (1.0 - pace_s) * NBA_PACE_LEAGUE_AVG

    home_rest = int(hs.get("rest_days") if hs.get("rest_days") is not None else 1)
    away_rest = int(as_.get("rest_days") if as_.get("rest_days") is not None else 1)
    rest_adj = 0.0
    if home_rest == 0:
        rest_adj -= settings.nba_b2b_penalty
    if away_rest == 0:
        rest_adj += settings.nba_b2b_penalty

    tz_delta = nba_timezone_delta(str(as_["team"]), str(hs["team"]))
    travel_adj = NBA_B2B_TRAVEL_PENALTY if (away_rest == 0 and tz_delta >= 2 and not is_neutral) else 0.0
    hca = 0.0 if is_neutral else settings.nba_home_court_advantage
    h_i = round(min(max(0.0, h_inj), MAX_NBA_INJURY_CAP), 2)
    a_i = round(min(max(0.0, a_inj), MAX_NBA_INJURY_CAP), 2)
    inj_adj = round(a_i - h_i, 2)

    exp_margin = (home_net - away_net) * net_s * (reg_pace / 100.0) + hca + rest_adj + travel_adj + inj_adj
    return round(-exp_margin, 2)


def _load_1h_actual_totals(season_yr: int) -> dict[int, float]:
    """Load actual 1H totals (Q1 + Q2 home + away) keyed by ESPN game_id from sportsdataverse schedule."""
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
            out[int(r["game_id"])] = hv[0] + hv[1] + av[0] + av[1]
    return out


def _collect_dataset() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    an_lines = _load_local_an_closing_lines()
    all_records: list[dict[str, Any]] = []
    parity_sp_diff = 0.0
    parity_tot_diff = 0.0
    parity_1h_diff = 0.0
    parity_n = 0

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
        actual_1h_by_espn_gid = _load_1h_actual_totals(season_yr)

        pid_to_name = dict(zip(psea_df["player_id"].to_list(), psea_df["name"].to_list()))
        tid_to_team = {
            str(tid): normalize_team_name("NBA", str(fn))
            for tid, fn in zip(tsea_df["team_id"].to_list(), tsea_df["full_name"].to_list())
            if fn
        }

        prov_rank = {"The Odds API consensus": 0, "ESPN BET": 1, "DraftKings": 2, "Draft Kings": 3}
        espn_close_sp: dict[str, tuple[int, float]] = {}
        espn_close_tot: dict[str, tuple[int, float]] = {}
        for r in bet_df.to_dicts():
            gid = str(r["game_id"])
            rk = prov_rank.get(str(r.get("provider") or ""), 9)
            if r.get("close_spread") is not None:
                prev = espn_close_sp.get(gid)
                if prev is None or rk < prev[0]:
                    espn_close_sp[gid] = (rk, float(r["close_spread"]))
            if r.get("close_total") is not None:
                prev_t = espn_close_tot.get(gid)
                if prev_t is None or rk < prev_t[0]:
                    espn_close_tot[gid] = (rk, float(r["close_total"]))

        tbox_reg = tbox_df.filter(pl.col("season_type") == 2)
        home_tb = tbox_reg.filter(pl.col("team_home_away") == "home")
        away_tb = tbox_reg.filter(pl.col("team_home_away") == "away")
        away_map = {int(r["game_id"]): r for r in away_tb.to_dicts()}

        sdv_games_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
        team_box_history: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for hr in home_tb.to_dicts():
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
            tipoff_utc = gdt.astimezone(timezone.utc) if isinstance(gdt, datetime) else None

            h_fga, h_fta = float(hr["field_goals_attempted"] or 0.0), float(hr["free_throws_attempted"] or 0.0)
            h_oreb, h_tov = float(hr["offensive_rebounds"] or 0.0), float(hr["turnovers"] or 0.0)
            a_fga, a_fta = float(ar["field_goals_attempted"] or 0.0), float(ar["free_throws_attempted"] or 0.0)
            a_oreb, a_tov = float(ar["offensive_rebounds"] or 0.0), float(ar["turnovers"] or 0.0)
            pace = ((h_fga - h_oreb + h_tov + 0.44 * h_fta) + (a_fga - a_oreb + a_tov + 0.44 * a_fta)) / 2.0
            if pace < 70.0:
                continue

            h_pts, a_pts = float(hr["team_score"] or 0.0), float(ar["team_score"] or 0.0)
            h_3m, h_3a = float(hr["three_point_field_goals_made"] or 0.0), float(hr["three_point_field_goals_attempted"] or 0.0)
            a_3m, a_3a = float(ar["three_point_field_goals_made"] or 0.0), float(ar["three_point_field_goals_attempted"] or 0.0)

            sdv_games_by_key[(gd_str, ht, at)] = {
                "espn_gid": espn_gid,
                "date": gd_str,
                "tipoff_utc": tipoff_utc,
                "home_score": h_pts,
                "away_score": a_pts,
                "actual_1h_total": actual_1h_by_espn_gid.get(espn_gid),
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
            an_e = an_lines.get((gd_str, ht, at)) or {}
            gid_to_game[gid] = {
                "game_id": gid,
                "season": season_label,
                "date": gd_str,
                "tipoff_utc": sdv_g["tipoff_utc"],
                "home_team": ht,
                "away_team": at,
                "is_neutral": bool(g.get("neutral_site") or False),
                "actual_home_margin": sdv_g["home_score"] - sdv_g["away_score"],
                "actual_total": sdv_g["home_score"] + sdv_g["away_score"],
                "actual_1h_total": sdv_g["actual_1h_total"],
                "espn_close": espn_close_sp[gid][1] if gid in espn_close_sp else None,
                "espn_close_total": espn_close_tot[gid][1] if gid in espn_close_tot else None,
                "an_close": an_e.get("spread"),
            }

        latest_inj: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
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
            k_key = (tname, pid)
            prev = latest_inj[gid].get(k_key)
            if prev is None or rt_utc > prev["report_time"]:
                latest_inj[gid][k_key] = {
                    "report_time": rt_utc,
                    "team": tname,
                    "player_name": str(pid_to_name.get(pid) or ""),
                    "status": str(r["status"] or "").strip(),
                }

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
        last_team_inj: dict[str, float] = {}

        for cur_date in all_dates:
            todays_games = games_by_date.get(cur_date, [])
            pending_team_inj: dict[str, float] = {}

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

                def _team_stats(tm: str) -> dict[str, Any] | None:
                    gl = t_prior.get(tm)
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
                    w = ESPN_FALLBACK_L10_WEIGHT
                    off_r = (1.0 - w) * off_r + w * r_off
                    def_r = (1.0 - w) * def_r + w * r_def
                    last_d = date.fromisoformat(gl[-1]["date"])
                    rest_days = max(0, min((cur_date_obj - last_d).days - 1, 7))
                    return {
                        "team": tm,
                        "off_metric": round(off_r, 2),
                        "def_metric": round(def_r, 2),
                        "net_metric": round(off_r - def_r, 2),
                        "pace_or_tempo": round(pace, 2),
                        "rest_days": rest_days,
                    }

                all_ts = {tm: st for tm in t_prior.keys() if (st := _team_stats(tm)) is not None}
                lg_rtg = round(sum(s["off_metric"] for s in all_ts.values()) / len(all_ts), 2) if all_ts else None
                lg_pace = round(sum(s["pace_or_tempo"] for s in all_ts.values()) / len(all_ts), 2) if all_ts else None
                lg_inj = compute_nba_league_avg_game_injury_from_rows(
                    [{"team_sum": v} for v in last_team_inj.values()]
                )

                for ginfo in todays_games:
                    ht, at = ginfo["home_team"], ginfo["away_team"]
                    h_l10 = {x["date"] for x in t_prior[ht][-10:]}
                    a_l10 = {x["date"] for x in t_prior[at][-10:]}
                    gid_injs = list(latest_inj.get(ginfo["game_id"], {}).values())

                    prod_h = prod_a = 0.0
                    for entry in gid_injs:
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
                        pv = estimate_nba_injury_impact(
                            pname, api_st, usage_lookup, is_recent=True, short_comment=api_cmt,
                            today_et=cur_date_obj, report_age_days=0.5, league_games_played=league_gp,
                            team_games_played=t_gp, l10_played=l10_p, l10_games=l10_g,
                        )
                        if is_home:
                            prod_h += pv
                        else:
                            prod_a += pv
                    prod_h = min(prod_h, MAX_NBA_INJURY_CAP)
                    prod_a = min(prod_a, MAX_NBA_INJURY_CAP)
                    pending_team_inj[ht] = prod_h
                    pending_team_inj[at] = prod_a

                    hs, as_ = all_ts.get(ht), all_ts.get(at)
                    if hs is None or as_ is None:
                        continue
                    if ginfo["espn_close"] is None and ginfo["an_close"] is None:
                        continue

                    # Exact production full-game + 1H (no 1H profiles, matching Render)
                    prod_fl = calculate_nba_fair_line(
                        hs, as_,
                        home_injury_impact=prod_h,
                        away_injury_impact=prod_a,
                        is_neutral=ginfo["is_neutral"],
                        league_avg_rtg=lg_rtg,
                        league_avg_pace=lg_pace,
                        league_avg_game_injury=lg_inj,
                    )
                    prod_1h = calculate_first_half_fair_line(prod_fl, home_half_profile=None, away_half_profile=None)

                    # Spread 4x3 shrinkage grid
                    sp_grid: dict[tuple[float, float], float] = {
                        (ns, ps): _calc_param_spread(
                            hs, as_, prod_h, prod_a, ginfo["is_neutral"], net_s=ns, pace_s=ps
                        )
                        for ns, ps in SPREAD_GRID
                    }

                    # 1H totals: old (0.72/0.75/0.85) vs deployed (0.85/0.88/1.00) vs unshrunk (1.00/1.00/1.00)
                    tot_old_fg = _calc_param_total(hs, as_, prod_h, prod_a, lg_rtg, lg_pace, lg_inj, off_s=0.72, def_s=0.75, pace_s=0.85)
                    tot_new_fg = _calc_param_total(hs, as_, prod_h, prod_a, lg_rtg, lg_pace, lg_inj, off_s=0.85, def_s=0.88, pace_s=1.00)
                    tot_100_fg = _calc_param_total(hs, as_, prod_h, prod_a, lg_rtg, lg_pace, lg_inj, off_s=1.00, def_s=1.00, pace_s=1.00)
                    tot_1h_old = round(tot_old_fg * NBA_1H_TOTAL_SCALE, 1)
                    tot_1h_new = round(tot_new_fg * NBA_1H_TOTAL_SCALE, 1)
                    tot_1h_100 = round(tot_100_fg * NBA_1H_TOTAL_SCALE, 1)

                    parity_sp_diff = max(parity_sp_diff, abs(float(prod_fl.fair_home_spread) - sp_grid[CURR_SP_KEY]))
                    parity_tot_diff = max(parity_tot_diff, abs(float(prod_fl.fair_total) - tot_new_fg))
                    parity_1h_diff = max(parity_1h_diff, abs(float(prod_1h.fair_total) - tot_1h_new))
                    parity_n += 1

                    all_records.append(
                        {
                            "season": season_label,
                            "date": cur_date,
                            "game_id": ginfo["game_id"],
                            "espn_close": ginfo["espn_close"],
                            "an_close": ginfo["an_close"],
                            "actual_home_margin": ginfo["actual_home_margin"],
                            "actual_1h_total": ginfo["actual_1h_total"],
                            "sp_grid": sp_grid,
                            "tot_1h_old": tot_1h_old,
                            "tot_1h_new": tot_1h_new,
                            "tot_1h_100": tot_1h_100,
                        }
                    )

            last_team_inj.update(pending_team_inj)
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

    assert parity_sp_diff < 1e-6, f"Spread parity mismatch: {parity_sp_diff}"
    assert parity_tot_diff < 1e-6, f"Total parity mismatch: {parity_tot_diff}"
    assert parity_1h_diff < 1e-6, f"1H total parity mismatch: {parity_1h_diff}"
    return all_records, {
        "games_checked": parity_n,
        "spread_max_abs_diff": round(parity_sp_diff, 6),
        "total_max_abs_diff": round(parity_tot_diff, 6),
        "total_1h_max_abs_diff": round(parity_1h_diff, 6),
    }


def run_audit(write_json: bool = True) -> dict[str, Any]:
    records, parity = _collect_dataset()
    print("=== PARITY CHECK (production main: v3 injuries + totals 0.85/0.88/1.00 + 1H * 0.505) ===")
    print(
        f"  Games: {parity['games_checked']} | spread_diff={parity['spread_max_abs_diff']:.6f} "
        f"| total_diff={parity['total_max_abs_diff']:.6f} | 1h_total_diff={parity['total_1h_max_abs_diff']:.6f}"
    )

    season_labels = [lbl for _, lbl in SEASONS]
    test_seasons = ["2025-26", "2026-27"]
    sub_pub = [r for r in records if r["espn_close"] is not None]
    sub_an = [r for r in records if r["an_close"] is not None]
    sub_1h = [r for r in sub_pub if r["actual_1h_total"] is not None]

    # =========================================================================
    # 1. SPREAD SHRINKAGE 4x3 GRID + STRICT NESTED WALK-FORWARD + SLOPES
    # =========================================================================
    print("\n================ 1. SPREAD SHRINKAGE GRID (net_s x pace_s) ================")
    targets = [
        ("spread_close_pub", sub_pub, lambda r, k: r["sp_grid"][k], lambda r: float(r["espn_close"])),
        ("spread_close_an", sub_an, lambda r, k: r["sp_grid"][k], lambda r: float(r["an_close"])),
        ("final_margin", sub_pub, lambda r, k: r["sp_grid"][k], lambda r: -float(r["actual_home_margin"])),
    ]

    full_grid_out: dict[str, Any] = {}
    for tname, sub_t, pfn, yfn in targets:
        dates_t = [r["date"] for r in sub_t]
        y_t = np.array([yfn(r) for r in sub_t], dtype=np.float64)
        err_cur = np.abs(np.array([pfn(r, CURR_SP_KEY) for r in sub_t], dtype=np.float64) - y_t)
        base_mae = float(np.mean(err_cur))
        by_s_idx = {s: [i for i, r in enumerate(sub_t) if r["season"] == s] for s in season_labels}
        print(f"\n  [{tname}] (n={len(sub_t)}, curr {CURR_SP_KEY} MAE={base_mae:.4f})")
        rows_j = []
        for gk in SPREAD_GRID:
            err_g = np.abs(np.array([pfn(r, gk) for r in sub_t], dtype=np.float64) - y_t)
            mae_g = float(np.mean(err_g))
            d, lo, hi = _paired_block_bootstrap_ci(dates_t, err_g, err_cur)
            sig = "*" if (hi < 0.0 or lo > 0.0) else " "
            s_map = {}
            for s in season_labels:
                idxs = by_s_idx[s]
                ds, los, his = _paired_block_bootstrap_ci([dates_t[i] for i in idxs], err_g[idxs], err_cur[idxs])
                s_map[s] = {"dmae": round(ds, 4), "ci_95": [round(los, 4), round(his, 4)]}
            s_str = " | ".join(f"{s}:{s_map[s]['dmae']:+.4f}{'!' if s_map[s]['dmae']>0 else ' '}" for s in season_labels)
            print(f"    ({gk[0]:.2f}, {gk[1]:.2f}) | MAE={mae_g:7.4f} | dMAE={d:+.4f} [{lo:+.4f},{hi:+.4f}]{sig} | {s_str}")
            rows_j.append({
                "candidate": f"({gk[0]:.2f}, {gk[1]:.2f})",
                "net_shrink": gk[0],
                "pace_shrink": gk[1],
                "mae": round(mae_g, 4),
                "dmae": round(d, 4),
                "ci_95": [round(lo, 4), round(hi, 4)],
                "significant": bool(hi < 0.0 or lo > 0.0),
                "by_season": s_map,
            })
        full_grid_out[tname] = {"n": len(sub_t), "current_mae": round(base_mae, 4), "candidates": rows_j}

    # Nested walk-forward selection (strictly on < S minimizing spread_close_pub MAE)
    selected_by_s: dict[str, tuple[float, float]] = {}
    sel_info: dict[str, Any] = {}
    for pos, ts in enumerate(test_seasons):
        prior_s = season_labels[: pos + 1]
        tr = [r for r in sub_pub if r["season"] in prior_s]
        y_tr = np.array([float(r["espn_close"]) for r in tr], dtype=np.float64)
        best_k = min(
            SPREAD_GRID,
            key=lambda gk: float(np.mean(np.abs(np.array([r["sp_grid"][gk] for r in tr], dtype=np.float64) - y_tr))),
        )
        best_mae = float(np.mean(np.abs(np.array([r["sp_grid"][best_k] for r in tr], dtype=np.float64) - y_tr)))
        selected_by_s[ts] = best_k
        sel_info[ts] = {
            "train_seasons": prior_s,
            "train_n": len(tr),
            "selected": f"({best_k[0]:.2f}, {best_k[1]:.2f})",
            "train_mae": round(best_mae, 4),
        }

    print("\n  --- STRICT NESTED WALK-FORWARD (selected on spread_close_pub < S) ---")
    for ts in test_seasons:
        si = sel_info[ts]
        print(f"    Test {ts}: train {si['train_seasons']} (n={si['train_n']}) -> selected {si['selected']} (train MAE={si['train_mae']:.4f})")

    nested_metrics: dict[str, Any] = {}
    for tname, sub_t, pfn, yfn in targets:
        oos = [r for r in sub_t if r["season"] in test_seasons]
        dates_o = [r["date"] for r in oos]
        y_o = np.array([yfn(r) for r in oos], dtype=np.float64)
        err_sel = np.abs(np.array([pfn(r, selected_by_s[r["season"]]) for r in oos], dtype=np.float64) - y_o)
        err_cur = np.abs(np.array([pfn(r, CURR_SP_KEY) for r in oos], dtype=np.float64) - y_o)
        d, lo, hi = _paired_block_bootstrap_ci(dates_o, err_sel, err_cur)
        sig = "*" if (hi < 0.0 or lo > 0.0) else " "
        by_s_n = {}
        s_parts = []
        for ts in test_seasons:
            idxs = [i for i, r in enumerate(oos) if r["season"] == ts]
            ds, los, his = _paired_block_bootstrap_ci([dates_o[i] for i in idxs], err_sel[idxs], err_cur[idxs])
            by_s_n[ts] = {"n": len(idxs), "dmae": round(ds, 4), "ci_95": [round(los, 4), round(his, 4)]}
            s_parts.append(f"{ts}:{ds:+.4f}[{los:+.4f},{his:+.4f}]")
        print(f"    {tname:18s} (n={len(oos):4d}): dMAE={d:+.4f} [{lo:+.4f},{hi:+.4f}]{sig} | " + " | ".join(s_parts))
        nested_metrics[tname] = {
            "n": len(oos),
            "mae": round(float(np.mean(err_sel)), 4),
            "current_mae": round(float(np.mean(err_cur)), 4),
            "dmae": round(d, 4),
            "ci_95": [round(lo, 4), round(hi, 4)],
            "significant": bool(hi < 0.0 or lo > 0.0),
            "by_season": by_s_n,
        }

    # Winner key (from latest fold 2026-27, which trains on 2024-25 + 2025-26)
    winner_key = selected_by_s["2026-27"]

    # Over-shrinkage slope (close - fair) ~ close across key candidates
    print("\n  --- OVER-SHRINKAGE SLOPE (close_spread - fair_spread) ~ close_spread ---")
    dates_p = [r["date"] for r in sub_pub]
    x_cl = np.array([float(r["espn_close"]) for r in sub_pub], dtype=np.float64)
    slopes_out: dict[str, Any] = {}
    for gk in sorted(set([CURR_SP_KEY, (0.85, 0.75), (0.85, 1.00), (0.92, 0.75), (0.92, 1.00), (1.00, 1.00), winner_key])):
        f_arr = np.array([float(r["sp_grid"][gk]) for r in sub_pub], dtype=np.float64)
        reg = _ols_clustered_bootstrap(dates_p, x_cl, x_cl - f_arr)
        lbl = f"({gk[0]:.2f}, {gk[1]:.2f})"
        slopes_out[lbl] = reg
        print(f"    {lbl:14s}: slope={reg['slope']:+.4f} [{reg['slope_ci_95'][0]:+.4f}, {reg['slope_ci_95'][1]:+.4f}] (R2={reg['r_squared']:.3f}, int={reg['intercept']:+.2f})")

    # =========================================================================
    # 2. EDGE-BUCKET WIN RATE (CURRENT vs WINNER, OVERALL & BIG FAVORITES |close|>=9 vs REST)
    # =========================================================================
    print("\n================ 2. SPREAD EDGE-BUCKET WIN RATE (CURRENT vs WINNER; |close|>=9 vs <9) ================")

    def _eval_spread_buckets(gk: tuple[float, float], subset_label: str, sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
        rows_b = []
        for r in sub_rows:
            f_val = float(r["sp_grid"][gk])
            c_val = float(r["espn_close"])
            diff = c_val - f_val
            edge = abs(diff)
            am = float(r["actual_home_margin"])
            rm = (am + c_val) if diff > 0 else -(am + c_val)
            if abs(rm) < 1e-9:
                continue
            rows_b.append({"date": r["date"], "season": r["season"], "edge": edge, "win": 1.0 if rm > 0 else 0.0})

        out_b: dict[str, Any] = {}
        print(f"\n  ({gk[0]:.2f}, {gk[1]:.2f}) [{subset_label}] (n_games={len(sub_rows)}):")
        for blbl, lo, hi in [("all_ge_2.0", 2.0, 1e9), ("2_to_4", 2.0, 4.0), ("4_to_6", 4.0, 6.0), ("6_to_8", 6.0, 8.0), ("ge_8", 8.0, 1e9)]:
            sb = [x for x in rows_b if lo <= x["edge"] < hi]
            st = _win_rate_clustered_bootstrap([x["date"] for x in sb], np.array([x["win"] for x in sb], dtype=np.float64))
            out_b[blbl] = st
            print(
                f"    {blbl:12s}: n={st['n_graded']:4d} ({st['wins']:4d}-{st['losses']:4d}) "
                f"WR={st['win_rate_pct']:5.2f}% [{st['ci_95_pct'][0]:5.2f}%, {st['ci_95_pct'][1]:5.2f}%] ROI={st['roi_110_pct']:+6.2f}%"
            )
        return out_b

    big_favs = [r for r in sub_pub if abs(float(r["espn_close"])) >= 9.0]
    rest_games = [r for r in sub_pub if abs(float(r["espn_close"])) < 9.0]

    # Also report MAE on big_favs vs rest for current vs winner!
    bf_mae_diag: dict[str, Any] = {}
    for seg_lbl, seg_rows in [("big_favorites_abs_close_ge_9", big_favs), ("rest_abs_close_lt_9", rest_games)]:
        ds_seg = [r["date"] for r in seg_rows]
        y_sp_s = np.array([float(r["espn_close"]) for r in seg_rows], dtype=np.float64)
        y_mg_s = np.array([-float(r["actual_home_margin"]) for r in seg_rows], dtype=np.float64)
        ec_sp = np.abs(np.array([r["sp_grid"][CURR_SP_KEY] for r in seg_rows], dtype=np.float64) - y_sp_s)
        ew_sp = np.abs(np.array([r["sp_grid"][winner_key] for r in seg_rows], dtype=np.float64) - y_sp_s)
        ec_mg = np.abs(np.array([r["sp_grid"][CURR_SP_KEY] for r in seg_rows], dtype=np.float64) - y_mg_s)
        ew_mg = np.abs(np.array([r["sp_grid"][winner_key] for r in seg_rows], dtype=np.float64) - y_mg_s)
        dsp, losp, hisp = _paired_block_bootstrap_ci(ds_seg, ew_sp, ec_sp)
        dmg, lomg, himg = _paired_block_bootstrap_ci(ds_seg, ew_mg, ec_mg)
        print(
            f"\n  Segment {seg_lbl} (n={len(seg_rows)}): "
            f"Close MAE {np.mean(ec_sp):.4f}->{np.mean(ew_sp):.4f} ({dsp:+.4f} [{losp:+.4f},{hisp:+.4f}]) | "
            f"Margin MAE {np.mean(ec_mg):.4f}->{np.mean(ew_mg):.4f} ({dmg:+.4f} [{lomg:+.4f},{himg:+.4f}])"
        )
        bf_mae_diag[seg_lbl] = {
            "n": len(seg_rows),
            "close_mae_curr": round(float(np.mean(ec_sp)), 4),
            "close_mae_winner": round(float(np.mean(ew_sp)), 4),
            "close_dmae": round(dsp, 4),
            "close_ci_95": [round(losp, 4), round(hisp, 4)],
            "margin_mae_curr": round(float(np.mean(ec_mg)), 4),
            "margin_mae_winner": round(float(np.mean(ew_mg)), 4),
            "margin_dmae": round(dmg, 4),
            "margin_ci_95": [round(lomg, 4), round(himg, 4)],
        }

    buckets_out = {}
    for gk_lbl, gk_val in [("current_078_075", CURR_SP_KEY), ("winner", winner_key)]:
        buckets_out[gk_lbl] = {
            "config": f"({gk_val[0]:.2f}, {gk_val[1]:.2f})",
            "all": _eval_spread_buckets(gk_val, "ALL", sub_pub),
            "big_favorites_ge_9": _eval_spread_buckets(gk_val, "|close| >= 9.0", big_favs),
            "rest_lt_9": _eval_spread_buckets(gk_val, "|close| < 9.0", rest_games),
        }

    # =========================================================================
    # 3. 1H TOTALS CHECK (ACTUAL 1H FINAL TOTALS: Q1+Q2; NO 1H CLOSING LINES IN LLIMLLIB/AN)
    # =========================================================================
    print(f"\n================ 3. 1H TOTALS CHECK (Render cloud: full_fair.fair_total * {NBA_1H_TOTAL_SCALE}, n={len(sub_1h)}) ================")
    print("  Note: Neither llimllib/espn/betting_lines nor local an_nba_oos_lines.json includes 1H closing lines;")
    print("        evaluated strictly against actual 1H final totals (Q1+Q2 from sportsdataverse nba_schedule).")
    dates_1h = [r["date"] for r in sub_1h]
    y_1h = np.array([float(r["actual_1h_total"]) for r in sub_1h], dtype=np.float64)
    f_1h_old = np.array([float(r["tot_1h_old"]) for r in sub_1h], dtype=np.float64)
    f_1h_new = np.array([float(r["tot_1h_new"]) for r in sub_1h], dtype=np.float64)
    f_1h_100 = np.array([float(r["tot_1h_100"]) for r in sub_1h], dtype=np.float64)

    e_1h_old = np.abs(f_1h_old - y_1h)
    e_1h_new = np.abs(f_1h_new - y_1h)
    e_1h_100 = np.abs(f_1h_100 - y_1h)
    d_new, lo_new, hi_new = _paired_block_bootstrap_ci(dates_1h, e_1h_new, e_1h_old)
    d_100, lo_100, hi_100 = _paired_block_bootstrap_ci(dates_1h, e_1h_100, e_1h_old)

    by_s_1h = {}
    for s in season_labels:
        idxs = [i for i, r in enumerate(sub_1h) if r["season"] == s]
        ds_n, los_n, his_n = _paired_block_bootstrap_ci([dates_1h[i] for i in idxs], e_1h_new[idxs], e_1h_old[idxs])
        ds_1, los_1, his_1 = _paired_block_bootstrap_ci([dates_1h[i] for i in idxs], e_1h_100[idxs], e_1h_old[idxs])
        by_s_1h[s] = {
            "n": len(idxs),
            "old_mae": round(float(np.mean(e_1h_old[idxs])), 4),
            "new_mae": round(float(np.mean(e_1h_new[idxs])), 4),
            "new_vs_old_dmae": round(ds_n, 4),
            "new_vs_old_ci_95": [round(los_n, 4), round(his_n, 4)],
            "unshrunk_vs_old_dmae": round(ds_1, 4),
            "mean_bias_actual_minus_new": round(float(np.mean(y_1h[idxs] - f_1h_new[idxs])), 3),
        }

    print(f"  Old (0.72/0.75/0.85) * 0.505: MAE={float(np.mean(e_1h_old)):.4f} | mean(actual - fair)={float(np.mean(y_1h - f_1h_old)):+.3f}")
    print(f"  New (0.85/0.88/1.00) * 0.505: MAE={float(np.mean(e_1h_new)):.4f} | dMAE={d_new:+.4f} [{lo_new:+.4f},{hi_new:+.4f}]{'*' if (hi_new<0 or lo_new>0) else ' '} | mean(actual - fair)={float(np.mean(y_1h - f_1h_new)):+.3f}")
    print(f"  Unsh(1.00/1.00/1.00) * 0.505: MAE={float(np.mean(e_1h_100)):.4f} | dMAE={d_100:+.4f} [{lo_100:+.4f},{hi_100:+.4f}]{'*' if (hi_100<0 or lo_100>0) else ' '}")
    for s in season_labels:
        bs = by_s_1h[s]
        print(f"    {s} (n={bs['n']}): old={bs['old_mae']:.4f} -> new={bs['new_mae']:.4f} (dMAE={bs['new_vs_old_dmae']:+.4f} [{bs['new_vs_old_ci_95'][0]:+.4f},{bs['new_vs_old_ci_95'][1]:+.4f}], bias={bs['mean_bias_actual_minus_new']:+.3f})")

    results = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "current_spread_shrinkage": {"net": NBA_NET_RATING_SHRINKAGE, "pace": NBA_PACE_SHRINKAGE},
            "deployed_totals_shrinkage": {"off": NBA_TOTAL_OFF_SHRINKAGE, "def": NBA_TOTAL_DEF_SHRINKAGE, "pace": NBA_TOTAL_PACE_SHRINKAGE},
            "parity_check": parity,
            "1h_closing_lines_available": False,
            "1h_actual_score_source": "sportsdataverse/sportsdataverse-data espn_nba_schedules (CC-BY-4.0, Q1+Q2 linescores)",
        },
        "spread_shrinkage_grid": full_grid_out,
        "spread_nested_walkforward": {"selection": sel_info, "metrics": nested_metrics},
        "spread_over_shrinkage_slopes": slopes_out,
        "spread_segment_mae_big_favs_vs_rest": bf_mae_diag,
        "spread_edge_buckets": buckets_out,
        "totals_1h_actual_check": {
            "n": len(sub_1h),
            "old_072_075_085_mae": round(float(np.mean(e_1h_old)), 4),
            "new_085_088_100_mae": round(float(np.mean(e_1h_new)), 4),
            "new_vs_old_dmae": round(d_new, 4),
            "new_vs_old_ci_95": [round(lo_new, 4), round(hi_new, 4)],
            "new_vs_old_significant": bool(hi_new < 0.0 or lo_new > 0.0),
            "mean_bias_actual_minus_old": round(float(np.mean(y_1h - f_1h_old)), 3),
            "mean_bias_actual_minus_new": round(float(np.mean(y_1h - f_1h_new)), 3),
            "unshrunk_100_vs_old_dmae": round(d_100, 4),
            "unshrunk_100_vs_old_ci_95": [round(lo_100, 4), round(hi_100, 4)],
            "by_season": by_s_1h,
        },
    }

    if write_json:
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON: {OUT_JSON}")

    return results


if __name__ == "__main__":
    run_audit()
