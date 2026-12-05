"""
Walk-forward OOS audit of NBA 1H totals scaling (NBA_1H_TOTAL_SCALE) and production 1H CLV.

Data sources (100% public Parquet downloads, zero anti-bot bypass):
  - Player & team box scores + 1H quarter linescores (nba_schedule_{2025,2026,2027}.parquet):
    sportsdataverse/sportsdataverse-data (CC-BY-4.0)
  - Official NBA pre-game injury snapshots + public closing lines:
    llimllib/nba_data (public Parquet; no 1H closing lines available)

Protocol (Step 0):
  a. NBA_1H_TOTAL_SCALE grid {0.490, 0.495, 0.500, 0.505, 0.510} on the strictly causal 2024-27
     dataset (n=2,313, parity 0.000000 with production full_fair.fair_total * NBA_1H_TOTAL_SCALE):
       - Strict nested walk-forward (2025-26 trained on 2024-25; 2026-27 trained on 2024-25..2025-26)
       - MAE & dMAE vs baseline 0.510 with date-clustered 95% bootstrap CIs (overall + per season)
       - Mean bias (actual_1h - fair_1h) with date-clustered 95% CIs by season and by team
         games-played regime (<25 vs >=25, both pooled and per season)
       - Empirical actual 1H / actual full-game scoring share and actual 1H / full_fair ratio
  b. Production CLV 1H audit (from live clv_1h.json if staged locally):
     n, win rate, avg CLV, positive CLV%, and OVER/UNDER share for 1/3 fair-only vs 2/3+ NBA totals_1h.
  c. Render cloud 1H parity confirmation (without team_half_profiles, fair_total_1h == round(full_fair * scale, 1)).
"""

from __future__ import annotations

import json
import math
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

from engine.fair_line import (
    MAX_NBA_INJURY_CAP,
    NBA_1H_TOTAL_SCALE,
    calculate_first_half_fair_line,
    calculate_nba_fair_line,
    compute_nba_league_avg_game_injury_from_rows,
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
    _paired_block_bootstrap_ci,
)

OUT_JSON = _ROOT / "validation" / "nba_1h_totals_oos_results.json"
LIVE_PROD_DIR = Path("/tmp/oddslock_audit_cache/live_prod")

SCALE_GRID: tuple[float, ...] = (0.490, 0.495, 0.500, 0.505, 0.510)
BASELINE_SCALE: float = 0.510

_VAL_RE = re.compile(r"'value':\s*([0-9.]+)")


def _mean_clustered_bootstrap_ci(
    vals: np.ndarray,
    dates: list[str],
    n_boot: int = 2000,
    seed: int = 20261205,
) -> tuple[float, float, float]:
    """Date-clustered bootstrap 95% CI for the mean of `vals`."""
    if len(vals) == 0:
        return (0.0, 0.0, 0.0)
    date_to_idx: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(dates):
        date_to_idx[d].append(i)
    clusters = [np.asarray(idxs, dtype=int) for idxs in date_to_idx.values()]
    c_sums = np.asarray([vals[idx].sum() for idx in clusters], dtype=float)
    c_cnts = np.asarray([len(idx) for idx in clusters], dtype=float)
    n_c = len(clusters)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_c, size=(n_boot, n_c))
    boot_means = c_sums[draws].sum(axis=1) / c_cnts[draws].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return (float(vals.mean()), float(lo), float(hi))


def _wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2))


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
    all_records: list[dict[str, Any]] = []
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
            dt_raw = hr["game_date_time"]
            tipoff_utc: datetime | None = None
            if isinstance(dt_raw, datetime):
                tipoff_utc = dt_raw.astimezone(timezone.utc) if dt_raw.tzinfo else dt_raw.replace(tzinfo=timezone.utc)
            elif dt_raw:
                tipoff_utc = datetime.fromisoformat(str(dt_raw).replace("Z", "+00:00")).astimezone(timezone.utc)

            def _poss(row: dict[str, Any]) -> float:
                fga = float(row.get("field_goals_attempted") or 0.0)
                fta = float(row.get("free_throws_attempted") or 0.0)
                oreb = float(row.get("offensive_rebounds") or 0.0)
                tov = float(row.get("total_turnovers") or row.get("turnovers") or 0.0)
                return max(60.0, fga - oreb + tov + 0.44 * fta)

            h_pts = float(hr["team_score"] or 0.0)
            a_pts = float(ar["team_score"] or 0.0)
            pace = (_poss(hr) + _poss(ar)) / 2.0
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
            gid_to_game[gid] = {
                "game_id": gid,
                "season": season_label,
                "date": gd_str,
                "tipoff_utc": sdv_g["tipoff_utc"],
                "home_team": ht,
                "away_team": at,
                "is_neutral": bool(g.get("neutral_site") or False),
                "actual_total": sdv_g["home_score"] + sdv_g["away_score"],
                "actual_1h_total": sdv_g["actual_1h_total"],
                "espn_close": espn_close_sp[gid][1] if gid in espn_close_sp else None,
                "espn_close_total": espn_close_tot[gid][1] if gid in espn_close_tot else None,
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

                    hs = all_ts.get(ht)
                    as_ = all_ts.get(at)
                    if not hs or not as_ or ginfo["espn_close"] is None or ginfo["actual_1h_total"] is None:
                        continue

                    prod_fl = calculate_nba_fair_line(
                        hs, as_,
                        home_injury_impact=prod_h, away_injury_impact=prod_a,
                        is_neutral=ginfo["is_neutral"],
                        league_avg_rtg=lg_rtg, league_avg_pace=lg_pace,
                        league_avg_game_injury=lg_inj,
                    )
                    prod_1h = calculate_first_half_fair_line(prod_fl, None, None)
                    full_fair = float(prod_fl.fair_total or 224.0)

                    fair_1h_by_scale = {sc: round(full_fair * sc, 1) for sc in SCALE_GRID}
                    parity_1h_diff = max(
                        parity_1h_diff,
                        abs(round(full_fair * NBA_1H_TOTAL_SCALE, 1) - float(prod_1h.fair_total or 0.0)),
                    )
                    parity_n += 1

                    h_gp = len(t_prior[ht])
                    a_gp = len(t_prior[at])
                    all_records.append({
                        "season": season_label,
                        "date": cur_date,
                        "home_team": ht,
                        "away_team": at,
                        "home_gp": h_gp,
                        "away_gp": a_gp,
                        "avg_gp": (h_gp + a_gp) / 2.0,
                        "min_gp": min(h_gp, a_gp),
                        "full_fair": full_fair,
                        "espn_close_total": ginfo["espn_close_total"],
                        "actual_total": float(ginfo["actual_total"]),
                        "actual_1h_total": float(ginfo["actual_1h_total"]),
                        "fair_1h_by_scale": fair_1h_by_scale,
                    })

            for tm, v in pending_team_inj.items():
                last_team_inj[tm] = v
            for tm, gl in team_box_history.items():
                idx = t_idx[tm]
                while idx < len(gl) and gl[idx]["date"] <= cur_date:
                    t_prior[tm].append(gl[idx])
                    idx += 1
                t_idx[tm] = idx
            for pr in pbox_by_date.get(cur_date, []):
                pk = pr["pkey"]
                p_sum_min[pk] += pr["min"]
                p_sum_pts[pk] += pr["pts"]
                p_sum_gmsc[pk] += pr["gmsc"]
                p_gp[pk] += 1
                p_dates[pk].add(cur_date)
                p_last_team[pk] = pr["team"]

    parity = {
        "games_checked": parity_n,
        "current_code_scale": NBA_1H_TOTAL_SCALE,
        "total_1h_max_abs_diff": round(parity_1h_diff, 6),
    }
    return all_records, parity


def _audit_live_prod_clv_1h() -> dict[str, Any]:
    clv_path = LIVE_PROD_DIR / "clv_1h.json"
    t1h_path = LIVE_PROD_DIR / "totals_1h.json"
    tot_path = LIVE_PROD_DIR / "totals.json"
    meta_path = LIVE_PROD_DIR / "meta.json"
    if not clv_path.exists():
        return {"available": False, "note": "live_prod cache not present"}

    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    clv_1h = json.loads(clv_path.read_text())
    t1h_block = (clv_1h.get("by_market") or {}).get("totals_1h") or {}
    sigs = [s for s in (t1h_block.get("recent_signals") or []) if str(s.get("sport", "")).upper() == "NBA"]

    def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        wins = sum(1 for r in rows if r.get("outcome") == "win")
        losses = sum(1 for r in rows if r.get("outcome") == "loss")
        pushes = sum(1 for r in rows if r.get("outcome") == "push")
        graded = wins + losses
        clvs = [float(r["clv_points"]) for r in rows if r.get("clv_points") is not None]
        pos_clv = sum(1 for c in clvs if c > 0.0)
        overs = sum(1 for r in rows if str(r.get("recommended_side") or "").upper().startswith("OVER"))
        unders = sum(1 for r in rows if str(r.get("recommended_side") or "").upper().startswith("UNDER"))
        diffs_close = [
            float(r["closing_line"]) - float(r["fair_line"])
            for r in rows
            if r.get("closing_line") is not None and r.get("fair_line") is not None
        ]
        diffs_act = [
            (float(r["home_score"]) + float(r["away_score"])) - float(r["fair_line"])
            for r in rows
            if r.get("home_score") is not None and r.get("away_score") is not None and r.get("fair_line") is not None
        ]
        return {
            "n": n,
            "wins": wins,
            "losses": losses,
            "pushes": pushes,
            "win_rate_pct": round(100.0 * wins / graded, 2) if graded else None,
            "win_rate_wilson_95_pct": list(_wilson_ci(wins, graded)) if graded else None,
            "avg_clv_points": round(sum(clvs) / len(clvs), 3) if clvs else None,
            "positive_clv_pct": round(100.0 * pos_clv / len(clvs), 2) if clvs else None,
            "over_count": overs,
            "under_count": unders,
            "over_share_pct": round(100.0 * overs / n, 2) if n else None,
            "under_share_pct": round(100.0 * unders / n, 2) if n else None,
            "mean_close_minus_fair": round(sum(diffs_close) / len(diffs_close), 2) if diffs_close else None,
            "mean_actual_1h_minus_fair": round(sum(diffs_act) / len(diffs_act), 2) if diffs_act else None,
            "mae_vs_closing": round(sum(abs(x) for x in diffs_close) / len(diffs_close), 2) if diffs_close else None,
        }

    tier_1_of_3 = [r for r in sigs if not r.get("rlm_detected") and not r.get("sharp_money_detected")]
    tier_2_plus = [r for r in sigs if bool(r.get("rlm_detected")) or bool(r.get("sharp_money_detected"))]

    # 0c live parity check: full_fair * 0.51 == 1h_fair
    render_parity: list[dict[str, Any]] = []
    if t1h_path.exists() and tot_path.exists():
        t_full = {s["game_id"]: s for s in json.loads(tot_path.read_text()).get("signals", []) if s.get("sport") == "NBA"}
        for s1 in json.loads(t1h_path.read_text()).get("signals", []):
            if s1.get("sport") != "NBA":
                continue
            sf = t_full.get(s1["game_id"])
            ff = sf.get("fair_line") if sf else None
            f1 = s1.get("fair_line")
            exp1 = round(ff * 0.51, 1) if ff is not None else None
            render_parity.append({
                "matchup": f"{s1['away_team']} @ {s1['home_team']}",
                "full_fair": ff,
                "live_1h_fair": f1,
                "expected_full_times_051": exp1,
                "abs_diff": round(abs(f1 - exp1), 4) if (f1 is not None and exp1 is not None) else None,
                "current_line_1h": s1.get("current_line"),
                "verdict": s1.get("verdict"),
                "tier": s1.get("tier"),
                "recommended_side": s1.get("recommended_side"),
                "stat_edge": s1.get("stat_edge"),
                "rlm_detected": s1.get("rlm_detected"),
                "sharp_money_detected": s1.get("sharp_money_detected"),
                "notes": s1.get("notes"),
            })

    return {
        "available": True,
        "exported_at": meta.get("exported_at"),
        "nba_totals_1h_clv_overall_from_export": (t1h_block.get("by_sport") or {}).get("NBA"),
        "tier_1_of_3_fair_only": _summarize(tier_1_of_3),
        "tier_2_of_3_plus_market": _summarize(tier_2_plus),
        "all_nba_totals_1h": _summarize(sigs),
        "render_live_1h_parity_check": render_parity,
    }


def main() -> None:
    print("Building strictly causal 2024-27 NBA 1H dataset...")
    records, parity = _collect_dataset()
    print(f"Dataset ready: n={len(records)} games | parity={parity}")

    dates = [r["date"] for r in records]
    seasons = [r["season"] for r in records]
    act_1h = np.asarray([r["actual_1h_total"] for r in records], dtype=float)
    act_full = np.asarray([r["actual_total"] for r in records], dtype=float)
    full_fair = np.asarray([r["full_fair"] for r in records], dtype=float)
    avg_gp = np.asarray([r["avg_gp"] for r in records], dtype=float)

    # 1. Full 3-season scale grid vs baseline 0.510
    base_err = np.abs(np.asarray([r["fair_1h_by_scale"][BASELINE_SCALE] for r in records]) - act_1h)
    grid_rows: list[dict[str, Any]] = []
    for sc in SCALE_GRID:
        preds = np.asarray([r["fair_1h_by_scale"][sc] for r in records], dtype=float)
        err = np.abs(preds - act_1h)
        d_mean, d_lo, d_hi = _paired_block_bootstrap_ci(dates, err, base_err)

        # Bias = actual_1h - fair_1h
        bias_arr = act_1h - preds
        b_mean, b_lo, b_hi = _mean_clustered_bootstrap_ci(bias_arr, dates)

        by_season: dict[str, Any] = {}
        for _, sl in SEASONS:
            idxs = [i for i, s in enumerate(seasons) if s == sl]
            s_dates = [dates[i] for i in idxs]
            sd_m, sd_lo, sd_hi = _paired_block_bootstrap_ci(s_dates, err[idxs], base_err[idxs])
            sb_m, sb_lo, sb_hi = _mean_clustered_bootstrap_ci(bias_arr[idxs], s_dates)
            by_season[sl] = {
                "n": len(idxs),
                "mae": round(float(err[idxs].mean()), 4),
                "dmae_vs_0510": round(sd_m, 4),
                "dmae_ci_95": [round(sd_lo, 4), round(sd_hi, 4)],
                "bias_actual_minus_fair": round(sb_m, 4),
                "bias_ci_95": [round(sb_lo, 4), round(sb_hi, 4)],
            }

        # Bias by games-played regime (<25 vs >=25), pooled AND per season
        by_gp: dict[str, Any] = {}
        for reg_name, mask_fn in (
            ("early_lt_25", lambda i: avg_gp[i] < 25.0),
            ("mid_late_ge_25", lambda i: avg_gp[i] >= 25.0),
        ):
            idxs = [i for i in range(len(records)) if mask_fn(i)]
            r_dates = [dates[i] for i in idxs]
            rb_m, rb_lo, rb_hi = _mean_clustered_bootstrap_ci(bias_arr[idxs], r_dates)
            rd_m, rd_lo, rd_hi = _paired_block_bootstrap_ci(r_dates, err[idxs], base_err[idxs])
            per_s: dict[str, Any] = {}
            for _, sl in SEASONS:
                s_idxs = [i for i in idxs if seasons[i] == sl]
                if not s_idxs:
                    continue
                sd2 = [dates[i] for i in s_idxs]
                bm2, blo2, bhi2 = _mean_clustered_bootstrap_ci(bias_arr[s_idxs], sd2)
                dm2, dlo2, dhi2 = _paired_block_bootstrap_ci(sd2, err[s_idxs], base_err[s_idxs])
                per_s[sl] = {
                    "n": len(s_idxs),
                    "mae": round(float(err[s_idxs].mean()), 4),
                    "dmae_vs_0510": round(dm2, 4),
                    "dmae_ci_95": [round(dlo2, 4), round(dhi2, 4)],
                    "bias_actual_minus_fair": round(bm2, 4),
                    "bias_ci_95": [round(blo2, 4), round(bhi2, 4)],
                }
            by_gp[reg_name] = {
                "n": len(idxs),
                "mae": round(float(err[idxs].mean()), 4),
                "dmae_vs_0510": round(rd_m, 4),
                "dmae_ci_95": [round(rd_lo, 4), round(rd_hi, 4)],
                "bias_actual_minus_fair": round(rb_m, 4),
                "bias_ci_95": [round(rb_lo, 4), round(rb_hi, 4)],
                "by_season": per_s,
            }

        grid_rows.append({
            "scale": sc,
            "mae": round(float(err.mean()), 4),
            "dmae_vs_0510": round(d_mean, 4),
            "dmae_ci_95": [round(d_lo, 4), round(d_hi, 4)],
            "dmae_significant": bool(d_hi < 0.0 or d_lo > 0.0),
            "bias_actual_minus_fair": round(b_mean, 4),
            "bias_ci_95": [round(b_lo, 4), round(b_hi, 4)],
            "by_season": by_season,
            "by_games_played": by_gp,
        })

    # 2. Strict nested walk-forward (2025-26 trained on 2024-25; 2026-27 trained on 2024-25..2025-26)
    folds = [
        (["2024-25"], "2025-26"),
        (["2024-25", "2025-26"], "2026-27"),
    ]
    nested_sel: dict[str, Any] = {}
    oos_err_list: list[float] = []
    oos_base_list: list[float] = []
    oos_dates: list[str] = []
    oos_seasons: list[str] = []
    for train_s, test_s in folds:
        tr_idxs = [i for i, s in enumerate(seasons) if s in train_s]
        te_idxs = [i for i, s in enumerate(seasons) if s == test_s]
        best_sc = BASELINE_SCALE
        best_mae = float("inf")
        train_maes: dict[str, float] = {}
        for sc in SCALE_GRID:
            m = float(np.mean([abs(records[i]["fair_1h_by_scale"][sc] - records[i]["actual_1h_total"]) for i in tr_idxs]))
            train_maes[f"{sc:.3f}"] = round(m, 4)
            if m < best_mae:
                best_mae = m
                best_sc = sc
        nested_sel[test_s] = {
            "train_seasons": train_s,
            "train_n": len(tr_idxs),
            "selected_scale": best_sc,
            "train_mae": round(best_mae, 4),
            "all_train_maes": train_maes,
        }
        for i in te_idxs:
            oos_err_list.append(abs(records[i]["fair_1h_by_scale"][best_sc] - records[i]["actual_1h_total"]))
            oos_base_list.append(abs(records[i]["fair_1h_by_scale"][BASELINE_SCALE] - records[i]["actual_1h_total"]))
            oos_dates.append(dates[i])
            oos_seasons.append(test_s)

    oos_err = np.asarray(oos_err_list, dtype=float)
    oos_base = np.asarray(oos_base_list, dtype=float)
    nd_m, nd_lo, nd_hi = _paired_block_bootstrap_ci(oos_dates, oos_err, oos_base)
    nested_by_s: dict[str, Any] = {}
    for _, test_s in folds:
        idxs = [i for i, s in enumerate(oos_seasons) if s == test_s]
        sd = [oos_dates[i] for i in idxs]
        sm, slo, shi = _paired_block_bootstrap_ci(sd, oos_err[idxs], oos_base[idxs])
        nested_by_s[test_s] = {
            "n": len(idxs),
            "selected_scale": nested_sel[test_s]["selected_scale"],
            "mae": round(float(oos_err[idxs].mean()), 4),
            "baseline_0510_mae": round(float(oos_base[idxs].mean()), 4),
            "dmae_vs_0510": round(sm, 4),
            "ci_95": [round(slo, 4), round(shi, 4)],
            "significant": bool(shi < 0.0 or slo > 0.0),
        }

    # 3. Empirical 1H scoring share diagnostics (actual_1h / actual_full and actual_1h / full_fair)
    empirical_shares: dict[str, Any] = {}
    for label, idxs in [
        ("all", list(range(len(records)))),
        ("2024-25", [i for i, s in enumerate(seasons) if s == "2024-25"]),
        ("2025-26", [i for i, s in enumerate(seasons) if s == "2025-26"]),
        ("2026-27", [i for i, s in enumerate(seasons) if s == "2026-27"]),
        ("early_lt_25_all", [i for i in range(len(records)) if avg_gp[i] < 25.0]),
        ("mid_late_ge_25_all", [i for i in range(len(records)) if avg_gp[i] >= 25.0]),
        ("2024-25_early_lt_25", [i for i in range(len(records)) if seasons[i] == "2024-25" and avg_gp[i] < 25.0]),
        ("2024-25_ge_25", [i for i in range(len(records)) if seasons[i] == "2024-25" and avg_gp[i] >= 25.0]),
        ("2025-26_early_lt_25", [i for i in range(len(records)) if seasons[i] == "2025-26" and avg_gp[i] < 25.0]),
        ("2025-26_ge_25", [i for i in range(len(records)) if seasons[i] == "2025-26" and avg_gp[i] >= 25.0]),
        ("2026-27_early_lt_25", [i for i in range(len(records)) if seasons[i] == "2026-27" and avg_gp[i] < 25.0]),
    ]:
        if not idxs:
            continue
        r_full = act_1h[idxs] / act_full[idxs]
        r_fair = act_1h[idxs] / full_fair[idxs]
        d_sub = [dates[i] for i in idxs]
        # Full-game bias too (actual_full - full_fair) to disentangle full-game vs 1H-share bias!
        fg_bias = act_full[idxs] - full_fair[idxs]
        fgb_m, fgb_lo, fgb_hi = _mean_clustered_bootstrap_ci(fg_bias, d_sub)
        empirical_shares[label] = {
            "n": len(idxs),
            "mean_actual_1h": round(float(act_1h[idxs].mean()), 2),
            "mean_actual_full": round(float(act_full[idxs].mean()), 2),
            "mean_full_fair": round(float(full_fair[idxs].mean()), 2),
            "mean_full_game_bias_actual_minus_fair": round(fgb_m, 3),
            "full_game_bias_ci_95": [round(fgb_lo, 3), round(fgb_hi, 3)],
            "ratio_sum_1h_over_sum_full": round(float(act_1h[idxs].sum() / act_full[idxs].sum()), 4),
            "mean_ratio_1h_over_full": round(float(r_full.mean()), 4),
            "ratio_sum_1h_over_sum_full_fair": round(float(act_1h[idxs].sum() / full_fair[idxs].sum()), 4),
            "mean_ratio_1h_over_full_fair": round(float(r_fair.mean()), 4),
        }

    # 4. Production CLV 1H & Render parity
    prod_clv_1h = _audit_live_prod_clv_1h()

    out = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_games": len(records),
            "baseline_scale": BASELINE_SCALE,
            "scale_grid": list(SCALE_GRID),
            "parity_check": parity,
            "1h_closing_lines_available_in_oos_parquet": False,
        },
        "scale_grid_results": grid_rows,
        "nested_walkforward": {
            "selection": nested_sel,
            "aggregate": {
                "n": len(oos_err),
                "mae": round(float(oos_err.mean()), 4),
                "baseline_0510_mae": round(float(oos_base.mean()), 4),
                "dmae_vs_0510": round(nd_m, 4),
                "ci_95": [round(nd_lo, 4), round(nd_hi, 4)],
                "significant": bool(nd_hi < 0.0 or nd_lo > 0.0),
            },
            "by_season": nested_by_s,
        },
        "empirical_1h_shares_and_full_game_bias": empirical_shares,
        "production_clv_1h_and_render_parity": prod_clv_1h,
    }

    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_JSON}")

    print("\n=== 0a. NBA_1H_TOTAL_SCALE GRID (ALL 3 SEASONS vs 0.510) ===")
    for row in grid_rows:
        s24 = row["by_season"]["2024-25"]
        s25 = row["by_season"]["2025-26"]
        s26 = row["by_season"]["2026-27"]
        g_lt = row["by_games_played"]["early_lt_25"]
        g_ge = row["by_games_played"]["mid_late_ge_25"]
        print(
            f"scale={row['scale']:.3f} | MAE={row['mae']:.4f} | dMAE={row['dmae_vs_0510']:+.4f} "
            f"[{row['dmae_ci_95'][0]:+.4f}, {row['dmae_ci_95'][1]:+.4f}] | "
            f"seasons=({s24['dmae_vs_0510']:+.4f}, {s25['dmae_vs_0510']:+.4f}, {s26['dmae_vs_0510']:+.4f}) | "
            f"bias={row['bias_actual_minus_fair']:+.3f} (24:{s24['bias_actual_minus_fair']:+.2f}, "
            f"25:{s25['bias_actual_minus_fair']:+.2f}, 26:{s26['bias_actual_minus_fair']:+.2f}) | "
            f"gp<25:{g_lt['bias_actual_minus_fair']:+.2f} gp>=25:{g_ge['bias_actual_minus_fair']:+.2f}"
        )

    print("\n=== 0a. STRICT NESTED WALK-FORWARD ===")
    agg = out["nested_walkforward"]["aggregate"]
    print(
        f"Aggregate (n={agg['n']}): MAE={agg['mae']:.4f} vs 0.510={agg['baseline_0510_mae']:.4f} | "
        f"dMAE={agg['dmae_vs_0510']:+.4f} [{agg['ci_95'][0]:+.4f}, {agg['ci_95'][1]:+.4f}] sig={agg['significant']}"
    )
    for sk, sv in nested_by_s.items():
        print(
            f"  {sk} (sel={sv['selected_scale']:.3f}, n={sv['n']}): MAE={sv['mae']:.4f} vs {sv['baseline_0510_mae']:.4f} "
            f"| dMAE={sv['dmae_vs_0510']:+.4f} [{sv['ci_95'][0]:+.4f}, {sv['ci_95'][1]:+.4f}] sig={sv['significant']}"
        )

    print("\n=== 0a. EMPIRICAL 1H SHARE & FULL-GAME BIAS (<25 vs >=25) ===")
    for k, v in empirical_shares.items():
        print(
            f"  {k:22s} (n={v['n']:4d}): 1H/Full={v['ratio_sum_1h_over_sum_full']:.4f} | "
            f"1H/FullFair={v['ratio_sum_1h_over_sum_full_fair']:.4f} | "
            f"FG bias(act-fair)={v['mean_full_game_bias_actual_minus_fair']:+.2f} "
            f"[{v['full_game_bias_ci_95'][0]:+.2f}, {v['full_game_bias_ci_95'][1]:+.2f}]"
        )

    print("\n=== 0b/0c. PRODUCTION CLV 1H & RENDER PARITY ===")
    print(json.dumps(prod_clv_1h, indent=2))


if __name__ == "__main__":
    main()
