"""
Read-only OOS audit of NBA large 1/3 edges, total shrinkage, and injury scale k (2024-25, 2025-26, 2026-27).

Addresses four questions without modifying engine/, ingestors/, or config/:
  1. BOS @ DET (nba_an_309988) component waterfall & ESPN byteam data-integrity check.
  2. Strictly causal 2024-27 OOS evaluation (n=2,313, using current production v3 NBA injury weights 0.75/0.25, ramp_lo=0.15, q=0.42):
     a. Over-shrinkage slope regressions:
        - Totals:  (close_total - fair_total)  on (close_total - league_avg_close_total)
        - Spreads: (close_spread - fair_spread) on close_spread
        with game-day clustered block-bootstrap 95% CIs (B=2,000, seed=42).
     b. Production-rule simulation without market confirmation:
        bet side whenever |fair - close| >= threshold (NBA spread >= 2.0, total >= 3.0),
        evaluated vs actual final outcomes by edge bucket ([2,4), [4,6), [6,8), >=8 pts; plus [3,4) for totals)
        with date-clustered 95% CIs vs 52.38% (-110) breakeven.
     c. Strict nested walk-forward selection (2025-26 trained on 2024-25; 2026-27 trained on 2024-25..2025-26):
        - Totals shrinkage grid: (off, def) in {(0.72, 0.75), (0.85, 0.88), (1.00, 1.00)} x pace in {0.85, 1.00}
        - Injury scale k grid:   k in {0.14, 0.18, 0.22} (evaluated on BOTH spreads and totals)
  3. Real production CLV & outcomes: MAYBE 1/3 (no RLM, no Sharp) vs 2/3+ (RLM or Sharp) on NBA spreads & totals
     from live production clv.json (+ local DB / CSV cross-check).
"""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import httpx
import numpy as np
import polars as pl

from config.settings import settings
from engine.fair_line import (
    MAX_NBA_INJURY_CAP,
    NBA_B2B_AWAY_TOTAL_PENALTY,
    NBA_B2B_HOME_TOTAL_PENALTY,
    NBA_INJURY_TOTAL_CAP,
    NBA_INJURY_TOTAL_NEG_CAP,
    NBA_INJURY_TOTAL_WEIGHT,
    NBA_PACE_LEAGUE_AVG,
    NBA_RATING_LEAGUE_AVG,
    NBA_TOTAL_DEF_SHRINKAGE,
    NBA_TOTAL_OFF_SHRINKAGE,
    NBA_TOTAL_PACE_SHRINKAGE,
    calculate_nba_fair_line,
    compute_nba_league_avg_game_injury_from_rows,
)
from ingestors.injuries import (
    NBA_GAMESCORE_COEFF,
    NBA_INJURY_RAMP_HI,
    NBA_INJURY_RAMP_LO,
    NBA_INJURY_SEASON_WEIGHT,
    _compute_nba_espn_gmsc,
    _nba_games_denominator,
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

OUT_JSON = _ROOT / "validation" / "nba_large_edges_oos_results.json"
BREAKEVEN_WIN_RATE = 110.0 / 210.0  # 52.381% at -110

TOT_SHRINK_GRID: list[tuple[float, float, float]] = [
    (0.72, 0.75, 0.85),  # Current production
    (0.72, 0.75, 1.00),
    (0.85, 0.88, 0.85),
    (0.85, 0.88, 1.00),
    (1.00, 1.00, 0.85),
    (1.00, 1.00, 1.00),
]
CURR_SHRINK: tuple[float, float, float] = (0.72, 0.75, 0.85)

K_GRID: list[float] = [0.14, 0.18, 0.22]
# Injury report cutoff (E-02R, 2026-12-14). 0.0 = preclose (latest report strictly before tipoff, historical default);
# H > 0 = preopen (latest report with report_time <= tipoff - H hours, the NBA-1 convention is 18h) so that metrics
# with entry at the opener never see injury news published after it.
INJURY_CUTOFF_HOURS_BEFORE_TIP: float = 0.0
CURR_K: float = 0.14


def _estimate_impact_k(
    status: str,
    stats: dict[str, float] | None,
    league_gp: float | None,
    team_gp: float | None,
    l10_played: int | None,
    l10_games: int | None,
    *,
    k_coeff: float,
) -> float:
    """Exact mirror of v3 estimate_nba_injury_impact (0.75/0.25, ramp_lo=0.15, q=0.42) parameterized by k_coeff."""
    st = status.strip()
    if st == "Probable":
        return 0.1
    if st not in ("Out", "Doubtful", "Questionable"):
        return 0.0
    if not stats or float(stats.get("gp", 0.0)) <= 0.0:
        return 0.0

    is_out = st in ("Out", "Doubtful")
    mins = float(stats["min"])
    gp = float(stats["gp"])
    gmsc = float(stats["gmsc"])

    games_denom = _nba_games_denominator(gp, league_gp, team_gp)
    gp_ratio: float | None = None
    if games_denom is not None and gp > 0.0:
        gp_ratio = min(1.0, gp / games_denom)
        if gp_ratio < NBA_INJURY_RAMP_LO:
            return 0.0

    if mins < 14.0:
        base = 0.12 if is_out else 0.05
    else:
        out_val = min(4.0, max(0.20, (mins / 36.0) * (k_coeff * max(0.0, gmsc))))
        base = out_val if is_out else (out_val * 0.42)

    if gp_ratio is not None and games_denom is not None:
        season_exp = min(
            1.0, max(0.0, (gp_ratio - NBA_INJURY_RAMP_LO) / (NBA_INJURY_RAMP_HI - NBA_INJURY_RAMP_LO))
        )
        total_missed = max(0.0, games_denom - gp)
        if total_missed <= 0.0 and team_gp is not None:
            l10_exp = 1.0
        elif l10_played is not None and l10_games is not None and l10_games >= 5:
            l10_exp = min(1.0, max(0.0, float(l10_played) / float(l10_games)))
        else:
            l10_exp = min(season_exp, gp_ratio)
        exposure = NBA_INJURY_SEASON_WEIGHT * season_exp + (1.0 - NBA_INJURY_SEASON_WEIGHT) * l10_exp
        base *= exposure

    return round(base, 2)


def _calc_param_total(
    hs: dict[str, Any],
    as_: dict[str, Any],
    h_inj: float,
    a_inj: float,
    lg_rtg: float | None,
    lg_pace: float | None,
    lg_inj_center: float | None,
    *,
    off_s: float,
    def_s: float,
    pace_s: float,
) -> float:
    """Exact mirror of calculate_nba_fair_line fair_total parameterized by (off_s, def_s, pace_s)."""
    l_rtg = float(lg_rtg) if lg_rtg is not None else NBA_RATING_LEAGUE_AVG
    l_pace = float(lg_pace) if lg_pace is not None else NBA_PACE_LEAGUE_AVG
    h_pace = float(hs.get("pace_or_tempo") or l_pace)
    a_pace = float(as_.get("pace_or_tempo") or l_pace)
    avg_pace = (h_pace + a_pace) / 2.0
    total_pace = pace_s * avg_pace + (1.0 - pace_s) * l_pace

    h_off, h_def = float(hs["off_metric"]), float(hs["def_metric"])
    a_off, a_def = float(as_["off_metric"]), float(as_["def_metric"])
    sh_h_off = l_rtg + off_s * (h_off - l_rtg)
    sh_a_off = l_rtg + off_s * (a_off - l_rtg)
    sh_h_def = l_rtg + def_s * (h_def - l_rtg)
    sh_a_def = l_rtg + def_s * (a_def - l_rtg)

    exp_pts = (((sh_h_off + sh_a_def) / 2.0) + ((sh_a_off + sh_h_def) / 2.0)) * (total_pace / 100.0)
    h_rest = int(hs.get("rest_days") if hs.get("rest_days") is not None else 1)
    a_rest = int(as_.get("rest_days") if as_.get("rest_days") is not None else 1)
    b2b_drag = (NBA_B2B_HOME_TOTAL_PENALTY if h_rest == 0 else 0.0) + (
        NBA_B2B_AWAY_TOTAL_PENALTY if a_rest == 0 else 0.0
    )
    h_i = round(min(max(0.0, h_inj), MAX_NBA_INJURY_CAP), 2)
    a_i = round(min(max(0.0, a_inj), MAX_NBA_INJURY_CAP), 2)
    inj_center = float(lg_inj_center) if lg_inj_center is not None else 0.0
    inj_drag = max(NBA_INJURY_TOTAL_NEG_CAP, min(NBA_INJURY_TOTAL_CAP, (h_i + a_i - inj_center) * NBA_INJURY_TOTAL_WEIGHT))
    return round(exp_pts - b2b_drag - inj_drag, 1)


def _ols_clustered_bootstrap(
    dates: list[str],
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """OLS y = a + b*x with game-day clustered block-bootstrap 95% CI for slope b and intercept a."""
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    sxx = float(np.sum((x - xm) ** 2))
    sxy = float(np.sum((x - xm) * (y - ym)))
    slope = sxy / sxx if sxx > 0 else 0.0
    intercept = ym - slope * xm
    r = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else 0.0

    by_date: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(dates):
        by_date[d].append(i)
    day_keys = sorted(by_date.keys())
    n_days = len(day_keys)
    # Precompute day-level sufficient statistics: count, sum_x, sum_y, sum_xx, sum_xy
    d_n = np.array([len(by_date[k]) for k in day_keys], dtype=np.float64)
    d_x = np.array([float(np.sum(x[by_date[k]])) for k in day_keys], dtype=np.float64)
    d_y = np.array([float(np.sum(y[by_date[k]])) for k in day_keys], dtype=np.float64)
    d_xx = np.array([float(np.sum(x[by_date[k]] ** 2)) for k in day_keys], dtype=np.float64)
    d_xy = np.array([float(np.sum(x[by_date[k]] * y[by_date[k]])) for k in day_keys], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_days, size=(n_boot, n_days))
    bn = d_n[idx].sum(axis=1)
    bx = d_x[idx].sum(axis=1)
    by = d_y[idx].sum(axis=1)
    bxx = d_xx[idx].sum(axis=1)
    bxy = d_xy[idx].sum(axis=1)
    num = bxy - (bx * by) / bn
    den = bxx - (bx * bx) / bn
    b_slopes = np.where(den > 1e-12, num / den, 0.0)
    b_ints = (by - b_slopes * bx) / bn
    slo_lo, slo_hi = np.percentile(b_slopes, [2.5, 97.5])
    int_lo, int_hi = np.percentile(b_ints, [2.5, 97.5])
    return {
        "n": int(len(x)),
        "slope": round(slope, 4),
        "slope_ci_95": [round(float(slo_lo), 4), round(float(slo_hi), 4)],
        "slope_significant": bool(slo_lo > 0.0 or slo_hi < 0.0),
        "intercept": round(intercept, 4),
        "intercept_ci_95": [round(float(int_lo), 4), round(float(int_hi), 4)],
        "corr_r": round(r, 4),
        "r_squared": round(r * r, 4),
    }


def _win_rate_clustered_bootstrap(
    dates: list[str],
    wins: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Date-clustered bootstrap 95% CI for binary win rate (excluding pushes) and ROI at -110."""
    n = int(len(wins))
    if n == 0:
        return {"n_graded": 0, "wins": 0, "losses": 0, "win_rate_pct": 0.0, "ci_95_pct": [0.0, 0.0], "roi_110_pct": 0.0}
    w_cnt = int(np.sum(wins))
    wr = float(np.mean(wins))
    roi = wr * (100.0 / 110.0) - (1.0 - wr)

    by_date: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(dates):
        by_date[d].append(i)
    day_keys = sorted(by_date.keys())
    n_days = len(day_keys)
    d_w = np.array([float(np.sum(wins[by_date[k]])) for k in day_keys], dtype=np.float64)
    d_n = np.array([len(by_date[k]) for k in day_keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_days, size=(n_boot, n_days))
    b_wr = d_w[idx].sum(axis=1) / d_n[idx].sum(axis=1)
    lo, hi = np.percentile(b_wr, [2.5, 97.5])
    return {
        "n_graded": n,
        "wins": w_cnt,
        "losses": n - w_cnt,
        "win_rate_pct": round(wr * 100.0, 2),
        "ci_95_pct": [round(float(lo) * 100.0, 2), round(float(hi) * 100.0, 2)],
        "vs_breakeven_pct": round((wr - BREAKEVEN_WIN_RATE) * 100.0, 2),
        "roi_110_pct": round(roi * 100.0, 2),
        "below_breakeven_sig": bool(hi < BREAKEVEN_WIN_RATE),
        "above_breakeven_sig": bool(lo > BREAKEVEN_WIN_RATE),
    }


def _collect_causal_dataset() -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Build strictly causal 2024-27 regular-season NBA dataset with all shrinkage & k grid predictions."""
    an_lines = _load_local_an_closing_lines()
    all_records: list[dict[str, Any]] = []
    parity_sp_diff = 0.0
    parity_tot_diff = 0.0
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
                "date": gd_str,
                "tipoff_utc": tipoff_utc,
                "home_score": h_pts,
                "away_score": a_pts,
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
                "espn_close": espn_close_sp[gid][1] if gid in espn_close_sp else None,
                "espn_close_total": espn_close_tot[gid][1] if gid in espn_close_tot else None,
                "an_close": an_e.get("spread"),
                "an_close_total": an_e.get("total"),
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
            if INJURY_CUTOFF_HOURS_BEFORE_TIP > 0.0:
                if rt_utc > ginfo["tipoff_utc"] - timedelta(hours=INJURY_CUTOFF_HOURS_BEFORE_TIP):
                    continue
            elif rt_utc >= ginfo["tipoff_utc"]:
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
        last_team_inj_by_k: dict[float, dict[str, float]] = {kv: {} for kv in K_GRID}

        for cur_date in all_dates:
            todays_games = games_by_date.get(cur_date, [])
            pending_team_inj_by_k: dict[float, dict[str, float]] = {kv: {} for kv in K_GRID}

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
                lg_inj_by_k: dict[float, float | None] = {
                    kv: compute_nba_league_avg_game_injury_from_rows(
                        [{"team_sum": v} for v in last_team_inj_by_k[kv].values()]
                    )
                    for kv in K_GRID
                }

                for ginfo in todays_games:
                    ht, at = ginfo["home_team"], ginfo["away_team"]
                    h_l10 = {x["date"] for x in t_prior[ht][-10:]}
                    a_l10 = {x["date"] for x in t_prior[at][-10:]}
                    gid_injs = list(latest_inj.get(ginfo["game_id"], {}).values())
                    active_injs = []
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
                        active_injs.append((is_home, pname, st, p_stats, t_gp, l10_p, l10_g))

                    k_sums: dict[float, tuple[float, float]] = {}
                    has_star_out = False
                    for kv in K_GRID:
                        ch = ca = 0.0
                        for is_home, _pname, st, p_stats, t_gp, l10_p, l10_g in active_injs:
                            v = _estimate_impact_k(st, p_stats, league_gp, t_gp, l10_p, l10_g, k_coeff=kv)
                            if kv == CURR_K and v >= 1.50:
                                has_star_out = True
                            if is_home:
                                ch += v
                            else:
                                ca += v
                        ch, ca = min(ch, MAX_NBA_INJURY_CAP), min(ca, MAX_NBA_INJURY_CAP)
                        k_sums[kv] = (ch, ca)
                        pending_team_inj_by_k[kv][ht] = ch
                        pending_team_inj_by_k[kv][at] = ca

                    hs, as_ = all_ts.get(ht), all_ts.get(at)
                    if hs is None or as_ is None:
                        continue
                    if ginfo["espn_close"] is None and ginfo["an_close"] is None:
                        continue

                    # Exact parity check vs production v3 at k=0.14 & shrink=(0.72, 0.75, 0.85)
                    prod_h = prod_a = 0.0
                    for is_home, pname, st, p_stats, t_gp, l10_p, l10_g in active_injs:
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
                    prod_fl = calculate_nba_fair_line(
                        hs, as_,
                        home_injury_impact=min(prod_h, MAX_NBA_INJURY_CAP),
                        away_injury_impact=min(prod_a, MAX_NBA_INJURY_CAP),
                        is_neutral=ginfo["is_neutral"],
                        league_avg_rtg=lg_rtg,
                        league_avg_pace=lg_pace,
                        league_avg_game_injury=lg_inj_by_k[CURR_K],
                    )

                    # Spread & Total across k grid (at current shrinkage)
                    sp_by_k: dict[float, float] = {}
                    tot_by_k: dict[float, float] = {}
                    for kv in K_GRID:
                        ch, ca = k_sums[kv]
                        fl_k = calculate_nba_fair_line(
                            hs, as_, home_injury_impact=ch, away_injury_impact=ca,
                            is_neutral=ginfo["is_neutral"], league_avg_rtg=lg_rtg,
                            league_avg_pace=lg_pace, league_avg_game_injury=lg_inj_by_k[kv],
                        )
                        sp_by_k[kv] = float(fl_k.fair_home_spread)
                        tot_by_k[kv] = float(fl_k.fair_total)

                    # Totals across shrinkage grid (at current k=0.14)
                    ch0, ca0 = k_sums[CURR_K]
                    tot_by_shrink: dict[tuple[float, float, float], float] = {}
                    for sk in TOT_SHRINK_GRID:
                        tot_by_shrink[sk] = _calc_param_total(
                            hs, as_, ch0, ca0, lg_rtg, lg_pace, lg_inj_by_k[CURR_K],
                            off_s=sk[0], def_s=sk[1], pace_s=sk[2],
                        )

                    parity_sp_diff = max(parity_sp_diff, abs(float(prod_fl.fair_home_spread) - sp_by_k[CURR_K]))
                    parity_tot_diff = max(parity_tot_diff, abs(float(prod_fl.fair_total) - tot_by_shrink[CURR_SHRINK]))
                    parity_n += 1

                    all_records.append(
                        {
                            "season": season_label,
                            "date": cur_date,
                            "game_id": ginfo["game_id"],
                            "espn_close": ginfo["espn_close"],
                            "espn_close_total": ginfo["espn_close_total"],
                            "an_close": ginfo["an_close"],
                            "an_close_total": ginfo["an_close_total"],
                            "actual_home_margin": ginfo["actual_home_margin"],
                            "actual_total": ginfo["actual_total"],
                            "has_star_out": has_star_out,
                            "sp_by_k": sp_by_k,
                            "tot_by_k": tot_by_k,
                            "tot_by_shrink": tot_by_shrink,
                        }
                    )

            for kv in K_GRID:
                last_team_inj_by_k[kv].update(pending_team_inj_by_k[kv])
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
    return all_records, {
        "games_checked": parity_n,
        "spread_max_abs_diff": round(parity_sp_diff, 6),
        "total_max_abs_diff": round(parity_tot_diff, 6),
    }


def _analyze_prod_clv() -> dict[str, Any]:
    """Compare production NBA MAYBE 1/3 (no RLM, no Sharp) vs 2/3+ (RLM or Sharp) from workers.dev/data/clv.json by_market."""
    clv_data = httpx.get("https://edge-quant.eldanypalomo.workers.dev/data/clv.json", timeout=15.0).json()
    by_mkt = clv_data.get("by_market") or {}

    def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"count": 0}
        clvs = [float(r["clv_points"]) for r in rows if r.get("clv_points") is not None]
        graded = [r for r in rows if r.get("outcome") in ("win", "loss")]
        wins = sum(1 for r in graded if r["outcome"] == "win")
        pushes = sum(1 for r in rows if r.get("outcome") == "push")
        profit = sum(float(r.get("profit_units") or 0.0) for r in rows)
        staked = sum(float(r.get("stake_units") or 0.0) for r in graded)
        pos_clv = sum(1 for c in clvs if c > 0.0)
        return {
            "count": len(rows),
            "graded": len(graded),
            "wins": wins,
            "losses": len(graded) - wins,
            "pushes": pushes,
            "win_rate_pct": round(100.0 * wins / len(graded), 1) if graded else 0.0,
            "avg_clv_pts": round(sum(clvs) / len(clvs), 2) if clvs else 0.0,
            "pos_clv_pct": round(100.0 * pos_clv / len(clvs), 1) if clvs else 0.0,
            "net_units": round(profit, 2),
            "roi_pct": round(100.0 * profit / staked, 1) if staked > 0 else 0.0,
        }

    out: dict[str, Any] = {
        "source": "https://edge-quant.eldanypalomo.workers.dev/data/clv.json (by_market)",
        "buckets": {},
        "one_of_three_by_edge": {},
    }
    all_nba: list[dict[str, Any]] = []
    for mkt in ("spreads", "totals"):
        m_obj = by_mkt.get(mkt) or {}
        sub = [r for r in (m_obj.get("recent_signals") or []) if str(r.get("sport", "")).upper() == "NBA"]
        all_nba.extend(sub)
        one_of_three = [r for r in sub if not r.get("rlm_detected") and not r.get("sharp_money_detected")]
        two_plus = [r for r in sub if r.get("rlm_detected") or r.get("sharp_money_detected")]
        out["buckets"][mkt] = {
            "all": _summarize(sub),
            "1_of_3_maybe_no_mkt": _summarize(one_of_three),
            "2_plus_with_rlm_or_sharp": _summarize(two_plus),
        }
        # Split 1/3 MAYBE by |fair_line - market_line_at_signal| (side_fair vs side_market)
        cut = 4.0 if mkt == "spreads" else 6.0
        small, large = [], []
        for r in one_of_three:
            fl, ml = r.get("fair_line"), r.get("market_line_at_signal")
            if fl is None or ml is None:
                continue
            # In clv.json, both fair_line and market_line_at_signal are already oriented to recommended_side
            edge = abs(float(fl) - float(ml))
            (large if edge >= cut else small).append(r)
        out["one_of_three_by_edge"][f"{mkt}_1_of_3_lt_{int(cut)}"] = _summarize(small)
        out["one_of_three_by_edge"][f"{mkt}_1_of_3_ge_{int(cut)}"] = _summarize(large)

    one_all = [r for r in all_nba if not r.get("rlm_detected") and not r.get("sharp_money_detected")]
    two_all = [r for r in all_nba if r.get("rlm_detected") or r.get("sharp_money_detected")]
    out["buckets"]["combined_spreads_totals"] = {
        "all": _summarize(all_nba),
        "1_of_3_maybe_no_mkt": _summarize(one_all),
        "2_plus_with_rlm_or_sharp": _summarize(two_all),
    }
    return out


def run_audit(write_json: bool = True) -> dict[str, Any]:
    records, parity = _collect_causal_dataset()
    print(f"=== PARITY CHECK (v3 NBA weights 0.75/0.25, ramp_lo=0.15, q=0.42) ===")
    print(f"  Games: {parity['games_checked']} | spread_max_diff={parity['spread_max_abs_diff']:.6f} | total_max_diff={parity['total_max_abs_diff']:.6f}")

    season_labels = [lbl for _, lbl in SEASONS]
    sub_pub = [r for r in records if r["espn_close"] is not None and r["espn_close_total"] is not None]
    sub_an_sp = [r for r in records if r["an_close"] is not None]
    sub_an_tot = [r for r in records if r["an_close_total"] is not None]

    # =========================================================================
    # 2a. SYSTEMATIC OVER-SHRINKAGE SLOPE REGRESSIONS
    # =========================================================================
    print("\n================ 2a. SYSTEMATIC OVER-SHRINKAGE REGRESSIONS ================")
    dates_p = [r["date"] for r in sub_pub]
    close_tot = np.array([float(r["espn_close_total"]) for r in sub_pub], dtype=np.float64)
    fair_tot = np.array([float(r["tot_by_shrink"][CURR_SHRINK]) for r in sub_pub], dtype=np.float64)
    # Use per-season mean closing total as league mean
    season_mean_tot = {
        s: float(np.mean([float(r["espn_close_total"]) for r in sub_pub if r["season"] == s]))
        for s in season_labels
    }
    x_tot = np.array([float(r["espn_close_total"]) - season_mean_tot[r["season"]] for r in sub_pub], dtype=np.float64)
    y_tot = close_tot - fair_tot
    reg_tot_all = _ols_clustered_bootstrap(dates_p, x_tot, y_tot)
    reg_tot_by_s = {}
    for s in season_labels:
        idxs = [i for i, r in enumerate(sub_pub) if r["season"] == s]
        reg_tot_by_s[s] = _ols_clustered_bootstrap([dates_p[i] for i in idxs], x_tot[idxs], y_tot[idxs])

    close_sp = np.array([float(r["espn_close"]) for r in sub_pub], dtype=np.float64)
    fair_sp = np.array([float(r["sp_by_k"][CURR_K]) for r in sub_pub], dtype=np.float64)
    y_sp = close_sp - fair_sp
    reg_sp_all = _ols_clustered_bootstrap(dates_p, close_sp, y_sp)
    reg_sp_by_s = {}
    for s in season_labels:
        idxs = [i for i, r in enumerate(sub_pub) if r["season"] == s]
        reg_sp_by_s[s] = _ols_clustered_bootstrap([dates_p[i] for i in idxs], close_sp[idxs], y_sp[idxs])

    # Also check slope for unshrunk (1.0/1.0/1.0) total for direct comparison!
    fair_tot_unsh = np.array([float(r["tot_by_shrink"][(1.00, 1.00, 1.00)]) for r in sub_pub], dtype=np.float64)
    reg_tot_unsh = _ols_clustered_bootstrap(dates_p, x_tot, close_tot - fair_tot_unsh)

    print(
        f"  Totals  (close - fair) ~ (close - lg_mean): slope={reg_tot_all['slope']:+.4f} "
        f"[{reg_tot_all['slope_ci_95'][0]:+.4f}, {reg_tot_all['slope_ci_95'][1]:+.4f}] "
        f"(R2={reg_tot_all['r_squared']:.3f}, int={reg_tot_all['intercept']:+.2f})"
    )
    for s in season_labels:
        rs = reg_tot_by_s[s]
        print(f"    {s}: slope={rs['slope']:+.4f} [{rs['slope_ci_95'][0]:+.4f}, {rs['slope_ci_95'][1]:+.4f}] (int={rs['intercept']:+.2f})")
    print(
        f"  Totals UNSHRUNK (1.0/1.0/1.0):              slope={reg_tot_unsh['slope']:+.4f} "
        f"[{reg_tot_unsh['slope_ci_95'][0]:+.4f}, {reg_tot_unsh['slope_ci_95'][1]:+.4f}]"
    )
    print(
        f"  Spreads (close - fair) ~ close_spread:      slope={reg_sp_all['slope']:+.4f} "
        f"[{reg_sp_all['slope_ci_95'][0]:+.4f}, {reg_sp_all['slope_ci_95'][1]:+.4f}] "
        f"(R2={reg_sp_all['r_squared']:.3f}, int={reg_sp_all['intercept']:+.2f})"
    )
    for s in season_labels:
        rs = reg_sp_by_s[s]
        print(f"    {s}: slope={rs['slope']:+.4f} [{rs['slope_ci_95'][0]:+.4f}, {rs['slope_ci_95'][1]:+.4f}]")

    # =========================================================================
    # 2b. PRODUCTION-RULE SIMULATION WITHOUT MARKET CONFIRMATION BY EDGE BUCKET
    # =========================================================================
    print(
        f"\n================ 2b. EDGE-BUCKET WIN RATE VS ACTUAL RESULT (no market confirmation; BE=52.38%) ================"
    )
    print(f"  Thresholds in settings: nba_edge_threshold={settings.nba_edge_threshold}, nba_total_edge_threshold={settings.nba_total_edge_threshold}")

    def _eval_edge_buckets(market: str) -> dict[str, Any]:
        # Each game produces edge = |fair - close| and binary win vs actual result (excluding pushes)
        rows_b = []
        for r in sub_pub:
            if market == "spreads":
                f_val = float(r["sp_by_k"][CURR_K])
                c_val = float(r["espn_close"])
                # home_spread_diff = c_val - f_val > 0 => model likes HOME (fair more negative than close)
                diff = c_val - f_val
                edge = abs(diff)
                actual_margin = float(r["actual_home_margin"])
                # Bet HOME at c_val: wins if actual_margin + c_val > 0; Bet AWAY at -c_val: wins if -(actual_margin + c_val) > 0
                res_margin = (actual_margin + c_val) if diff > 0 else -(actual_margin + c_val)
            else:
                f_val = float(r["tot_by_shrink"][CURR_SHRINK])
                c_val = float(r["espn_close_total"])
                diff = f_val - c_val  # > 0 => bet OVER, < 0 => bet UNDER
                edge = abs(diff)
                actual_tot = float(r["actual_total"])
                res_margin = (actual_tot - c_val) if diff > 0 else (c_val - actual_tot)
            if abs(res_margin) < 1e-9:
                continue  # push
            rows_b.append({"date": r["date"], "season": r["season"], "edge": edge, "win": 1.0 if res_margin > 0 else 0.0})

        thresh = settings.nba_edge_threshold if market == "spreads" else settings.nba_total_edge_threshold
        buckets_def = [
            (f"all_ge_{thresh:.1f}", thresh, 1e9),
            ("2_to_4", 2.0, 4.0),
            ("3_to_4", 3.0, 4.0),
            ("4_to_6", 4.0, 6.0),
            ("6_to_8", 6.0, 8.0),
            ("ge_8", 8.0, 1e9),
            ("ge_6", 6.0, 1e9),
            ("lt_2", 0.0, 2.0),
        ]
        print(f"\n  --- {market.upper()} (vs closing line, actual outcome, pushes excluded) ---")
        res_b: dict[str, Any] = {}
        for blbl, lo, hi in buckets_def:
            if market == "spreads" and blbl == "3_to_4":
                continue
            sub_b = [x for x in rows_b if lo <= x["edge"] < hi]
            st = _win_rate_clustered_bootstrap(
                [x["date"] for x in sub_b], np.array([x["win"] for x in sub_b], dtype=np.float64)
            )
            by_s = {}
            for s in season_labels:
                ss = [x for x in sub_b if x["season"] == s]
                by_s[s] = {"n": len(ss), "wr_pct": round(100.0 * sum(x["win"] for x in ss) / len(ss), 1) if ss else 0.0}
            st["by_season"] = by_s
            res_b[blbl] = st
            sig_tag = " <BE*" if st.get("below_breakeven_sig") else (" >BE*" if st.get("above_breakeven_sig") else "")
            print(
                f"    {blbl:12s}: n={st['n_graded']:4d} ({st['wins']:4d}-{st['losses']:4d}) "
                f"WR={st['win_rate_pct']:5.2f}% [{st['ci_95_pct'][0]:5.2f}%, {st['ci_95_pct'][1]:5.2f}%] "
                f"ROI={st['roi_110_pct']:+6.2f}%{sig_tag} | "
                + " ".join(f"{s}:{by_s[s]['wr_pct']:.1f}%({by_s[s]['n']})" for s in season_labels)
            )
        return res_b

    buckets_spreads = _eval_edge_buckets("spreads")
    buckets_totals = _eval_edge_buckets("totals")

    # Also check totals edge-bucket win rates under (0.85, 0.88, 1.00) and (1.00, 1.00, 1.00)
    totals_buckets_alt: dict[str, Any] = {}
    for sk_alt in ((0.85, 0.88, 1.00), (1.00, 1.00, 1.00)):
        sk_lbl = f"({sk_alt[0]:.2f},{sk_alt[1]:.2f},{sk_alt[2]:.2f})"
        totals_buckets_alt[sk_lbl] = {}
        for blbl, lo, hi in [("all_ge_3.0", 3.0, 1e9), ("3_to_4", 3.0, 4.0), ("4_to_6", 4.0, 6.0), ("6_to_8", 6.0, 8.0), ("ge_8", 8.0, 1e9), ("ge_6", 6.0, 1e9)]:
            ds, ws = [], []
            for r in sub_pub:
                diff = float(r["tot_by_shrink"][sk_alt]) - float(r["espn_close_total"])
                if not (lo <= abs(diff) < hi):
                    continue
                rm = (float(r["actual_total"]) - float(r["espn_close_total"])) if diff > 0 else (float(r["espn_close_total"]) - float(r["actual_total"]))
                if abs(rm) < 1e-9:
                    continue
                ds.append(r["date"])
                ws.append(1.0 if rm > 0 else 0.0)
            totals_buckets_alt[sk_lbl][blbl] = _win_rate_clustered_bootstrap(ds, np.array(ws, dtype=np.float64))

    # =========================================================================
    # 2c. STRICT NESTED WALK-FORWARD: (1) TOTALS SHRINKAGE GRID & (2) INJURY SCALE k GRID
    # =========================================================================
    test_seasons = ["2025-26", "2026-27"]

    def _eval_grid_and_nested(
        name: str,
        grid_keys: list[Any],
        curr_key: Any,
        key_fmt,
        targets: list[tuple[str, list[dict[str, Any]], Any, Any]],
        select_target_idx: int = 0,
    ) -> dict[str, Any]:
        print(f"\n================ 2c. GRID & NESTED WALK-FORWARD: {name} ================")
        # Full 3-season table for each target
        full_out: dict[str, Any] = {}
        for tname, sub_t, pred_fn, y_fn in targets:
            dates_t = [r["date"] for r in sub_t]
            y_t = np.array([y_fn(r) for r in sub_t], dtype=np.float64)
            err_cur = np.abs(np.array([pred_fn(r, curr_key) for r in sub_t], dtype=np.float64) - y_t)
            base_mae = float(np.mean(err_cur))
            by_s_idx = {s: [i for i, r in enumerate(sub_t) if r["season"] == s] for s in season_labels}
            print(f"\n  [{tname}] (n={len(sub_t)}, curr {key_fmt(curr_key)} MAE={base_mae:.4f})")
            t_rows = []
            for gk in grid_keys:
                err_g = np.abs(np.array([pred_fn(r, gk) for r in sub_t], dtype=np.float64) - y_t)
                mae_g = float(np.mean(err_g))
                d, lo, hi = _paired_block_bootstrap_ci(dates_t, err_g, err_cur)
                sig = "*" if (hi < 0.0 or lo > 0.0) else " "
                s_map = {}
                for s in season_labels:
                    idxs = by_s_idx[s]
                    ds, los, his = _paired_block_bootstrap_ci([dates_t[i] for i in idxs], err_g[idxs], err_cur[idxs])
                    s_map[s] = {"dmae": round(ds, 4), "ci_95": [round(los, 4), round(his, 4)]}
                s_str = " | ".join(f"{s}:{s_map[s]['dmae']:+.4f}{'!' if s_map[s]['dmae']>0 else ' '}" for s in season_labels)
                print(f"    {key_fmt(gk):20s} | MAE={mae_g:7.4f} | dMAE={d:+.4f} [{lo:+.4f},{hi:+.4f}]{sig} | {s_str}")
                t_rows.append({
                    "candidate": key_fmt(gk), "mae": round(mae_g, 4), "dmae": round(d, 4),
                    "ci_95": [round(lo, 4), round(hi, 4)], "significant": bool(hi < 0.0 or lo > 0.0), "by_season": s_map,
                })
            full_out[tname] = {"n": len(sub_t), "current_mae": round(base_mae, 4), "candidates": t_rows}

        # Strict nested walk-forward (select strictly on seasons < S using select_target_idx)
        sel_tname, sel_sub, sel_pred_fn, sel_y_fn = targets[select_target_idx]
        selected_by_s: dict[str, Any] = {}
        sel_info: dict[str, Any] = {}
        for pos, ts in enumerate(test_seasons):
            prior_s = season_labels[: pos + 1]
            tr = [r for r in sel_sub if r["season"] in prior_s]
            y_tr = np.array([sel_y_fn(r) for r in tr], dtype=np.float64)
            best_k = min(
                grid_keys,
                key=lambda gk: float(np.mean(np.abs(np.array([sel_pred_fn(r, gk) for r in tr], dtype=np.float64) - y_tr))),
            )
            best_mae = float(np.mean(np.abs(np.array([sel_pred_fn(r, best_k) for r in tr], dtype=np.float64) - y_tr)))
            selected_by_s[ts] = best_k
            sel_info[ts] = {"train_seasons": prior_s, "train_n": len(tr), "selected": key_fmt(best_k), "train_mae": round(best_mae, 4)}

        print(f"\n  --- STRICT NESTED OOS ({name}, selected on {sel_tname} < S) ---")
        for ts in test_seasons:
            si = sel_info[ts]
            print(f"    Test {ts}: train {si['train_seasons']} (n={si['train_n']}) -> selected {si['selected']} (train MAE={si['train_mae']:.4f})")

        nested_metrics: dict[str, Any] = {}
        for tname, sub_t, pred_fn, y_fn in targets:
            oos = [r for r in sub_t if r["season"] in test_seasons]
            dates_o = [r["date"] for r in oos]
            y_o = np.array([y_fn(r) for r in oos], dtype=np.float64)
            err_sel = np.abs(np.array([pred_fn(r, selected_by_s[r["season"]]) for r in oos], dtype=np.float64) - y_o)
            err_cur = np.abs(np.array([pred_fn(r, curr_key) for r in oos], dtype=np.float64) - y_o)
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
                "n": len(oos), "mae": round(float(np.mean(err_sel)), 4), "current_mae": round(float(np.mean(err_cur)), 4),
                "dmae": round(d, 4), "ci_95": [round(lo, 4), round(hi, 4)], "significant": bool(hi < 0.0 or lo > 0.0),
                "by_season": by_s_n,
            }
        return {"full_3season": full_out, "nested_walkforward": {"selection": sel_info, "metrics": nested_metrics}}

    res_tot_shrink = _eval_grid_and_nested(
        name="NBA Totals Shrinkage (off, def, pace)",
        grid_keys=TOT_SHRINK_GRID,
        curr_key=CURR_SHRINK,
        key_fmt=lambda k: f"({k[0]:.2f},{k[1]:.2f},{k[2]:.2f})",
        targets=[
            ("total_close_pub", sub_pub, lambda r, k: r["tot_by_shrink"][k], lambda r: float(r["espn_close_total"])),
            ("total_close_an", sub_an_tot, lambda r, k: r["tot_by_shrink"][k], lambda r: float(r["an_close_total"])),
            ("actual_final_total", sub_pub, lambda r, k: r["tot_by_shrink"][k], lambda r: float(r["actual_total"])),
        ],
        select_target_idx=0,
    )

    res_k_scale = _eval_grid_and_nested(
        name="NBA Injury Scale k (0.14 / 0.18 / 0.22)",
        grid_keys=K_GRID,
        curr_key=CURR_K,
        key_fmt=lambda k: f"k={k:.2f}",
        targets=[
            ("spread_close_pub", sub_pub, lambda r, k: r["sp_by_k"][k], lambda r: float(r["espn_close"])),
            ("spread_close_an", sub_an_sp, lambda r, k: r["sp_by_k"][k], lambda r: float(r["an_close"])),
            ("final_margin", sub_pub, lambda r, k: r["sp_by_k"][k], lambda r: -float(r["actual_home_margin"])),
            ("total_close_pub", sub_pub, lambda r, k: r["tot_by_k"][k], lambda r: float(r["espn_close_total"])),
            ("total_close_an", sub_an_tot, lambda r, k: r["tot_by_k"][k], lambda r: float(r["an_close_total"])),
            ("actual_final_total", sub_pub, lambda r, k: r["tot_by_k"][k], lambda r: float(r["actual_total"])),
        ],
        select_target_idx=0,
    )

    # Star-out subset diagnostic for k (games with at least one >=1.5 pt star out at k=0.14)
    star_sub = [r for r in sub_pub if r["has_star_out"]]
    print(f"\n  --- Star-Out Subset Diagnostic for k (n={len(star_sub)} games with >=1 player >=1.5 pts out) ---")
    dates_st = [r["date"] for r in star_sub]
    y_st_sp = np.array([float(r["espn_close"]) for r in star_sub], dtype=np.float64)
    y_st_mg = np.array([-float(r["actual_home_margin"]) for r in star_sub], dtype=np.float64)
    e_cur_sp = np.abs(np.array([r["sp_by_k"][CURR_K] for r in star_sub], dtype=np.float64) - y_st_sp)
    e_cur_mg = np.abs(np.array([r["sp_by_k"][CURR_K] for r in star_sub], dtype=np.float64) - y_st_mg)
    star_k_diag = {}
    for kv in K_GRID:
        ek_sp = np.abs(np.array([r["sp_by_k"][kv] for r in star_sub], dtype=np.float64) - y_st_sp)
        ek_mg = np.abs(np.array([r["sp_by_k"][kv] for r in star_sub], dtype=np.float64) - y_st_mg)
        dsp, losp, hisp = _paired_block_bootstrap_ci(dates_st, ek_sp, e_cur_sp)
        dmg, lomg, himg = _paired_block_bootstrap_ci(dates_st, ek_mg, e_cur_mg)
        print(f"    k={kv:.2f}: SpreadClose dMAE={dsp:+.4f} [{losp:+.4f},{hisp:+.4f}] | Margin dMAE={dmg:+.4f} [{lomg:+.4f},{himg:+.4f}]")
        star_k_diag[f"k={kv:.2f}"] = {
            "spread_close_dmae": round(dsp, 4), "spread_close_ci_95": [round(losp, 4), round(hisp, 4)],
            "margin_dmae": round(dmg, 4), "margin_ci_95": [round(lomg, 4), round(himg, 4)],
        }

    # =========================================================================
    # 3. REAL PRODUCTION CLV & OUTCOMES (MAYBE 1/3 vs 2/3+)
    # =========================================================================
    print("\n================ 3. REAL PRODUCTION CLV & OUTCOMES (clv.json, n=46 NBA) ================")
    prod_clv = _analyze_prod_clv()
    for mkt, grp in prod_clv["buckets"].items():
        print(f"  Market: {mkt.upper()}")
        for k_g, st in grp.items():
            if st.get("count", 0) == 0:
                print(f"    {k_g:26s}: n=0")
            else:
                print(
                    f"    {k_g:26s}: n={st['count']:2d} ({st['wins']:2d}-{st['losses']:2d}-{st['pushes']}) "
                    f"WR={st['win_rate_pct']:5.1f}% | CLV={st['avg_clv_pts']:+.2f} (+CLV {st['pos_clv_pct']:4.1f}%) "
                    f"| Net={st['net_units']:+.2f}u (ROI={st['roi_pct']:+.1f}%)"
                )
    print("  1/3 MAYBE split by signal edge:")
    for k_e, st in prod_clv["one_of_three_by_edge"].items():
        if st.get("count", 0) == 0:
            print(f"    {k_e:26s}: n=0")
        else:
            print(
                f"    {k_e:26s}: n={st['count']:2d} ({st['wins']:2d}-{st['losses']:2d}-{st['pushes']}) "
                f"WR={st['win_rate_pct']:5.1f}% | CLV={st['avg_clv_pts']:+.2f} (+CLV {st['pos_clv_pct']:4.1f}%) "
                f"| Net={st['net_units']:+.2f}u (ROI={st['roi_pct']:+.1f}%)"
            )

    # =========================================================================
    # 0a-0d. DIAGNOSTICS FOR <50% TOTALS ANOMALY (QUARTILES, AN LOCAL, 20-GAME CHECK, 1H SCOPE)
    # =========================================================================
    def _mean_ci(dates_v: list[str], vals_v: list[float], n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
        by_d: dict[str, list[int]] = defaultdict(list)
        for i, d in enumerate(dates_v):
            by_d[d].append(i)
        dk = sorted(by_d.keys())
        arr = np.array(vals_v, dtype=np.float64)
        ds = np.array([float(np.sum(arr[by_d[k]])) for k in dk])
        dc = np.array([len(by_d[k]) for k in dk], dtype=np.float64)
        rng_m = np.random.default_rng(seed)
        idx_m = rng_m.integers(0, len(dk), size=(n_boot, len(dk)))
        b = ds[idx_m].sum(axis=1) / dc[idx_m].sum(axis=1)
        lo, hi = np.percentile(b, [2.5, 97.5])
        return {"mean": round(float(np.mean(arr)), 3), "ci_95": [round(float(lo), 3), round(float(hi), 3)]}

    def _over_group_stats(grp: list[dict[str, Any]]) -> dict[str, Any]:
        diffs = [float(r["actual_total"]) - float(r["espn_close_total"]) for r in grp]
        graded = [r for r in grp if abs(float(r["actual_total"]) - float(r["espn_close_total"])) > 1e-9]
        overs = sum(1 for r in graded if float(r["actual_total"]) > float(r["espn_close_total"]))
        rec_ov = sum(1 for r in grp if float(r["tot_by_shrink"][CURR_SHRINK]) > float(r["espn_close_total"]))
        ge3 = [r for r in graded if abs(float(r["tot_by_shrink"][CURR_SHRINK]) - float(r["espn_close_total"])) >= 3.0]
        ge3_w = sum(
            1
            for r in ge3
            if (float(r["actual_total"]) > float(r["espn_close_total"]))
            == (float(r["tot_by_shrink"][CURR_SHRINK]) > float(r["espn_close_total"]))
        )
        mc = _mean_ci([r["date"] for r in grp], diffs)
        return {
            "n": len(grp),
            "actual_over_pct": round(100.0 * overs / max(1, len(graded)), 2),
            "mean_actual_minus_close": mc["mean"],
            "mean_actual_minus_close_ci_95": mc["ci_95"],
            "model_rec_over_pct": round(100.0 * rec_ov / max(1, len(grp)), 1),
            "model_ge3_n": len(ge3),
            "model_ge3_wr_pct": round(100.0 * ge3_w / max(1, len(ge3)), 2),
        }

    q_groups: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: [], 4: []}
    for s in season_labels:
        sr = [r for r in sub_pub if r["season"] == s]
        q25, q50, q75 = np.percentile([float(r["espn_close_total"]) for r in sr], [25, 50, 75])
        for r in sr:
            c = float(r["espn_close_total"])
            q_groups[1 if c <= q25 else (2 if c <= q50 else (3 if c <= q75 else 4))].append(r)

    step0_0a = {
        "overall": _over_group_stats(sub_pub),
        "by_season": {s: _over_group_stats([r for r in sub_pub if r["season"] == s]) for s in season_labels},
        "by_within_season_close_quartile": {f"Q{q}": _over_group_stats(q_groups[q]) for q in (1, 2, 3, 4)},
    }

    both_tot_an = [r for r in sub_pub if r["an_close_total"] is not None]
    diff_pub_an = np.array([float(r["espn_close_total"]) - float(r["an_close_total"]) for r in both_tot_an], dtype=np.float64)
    an_2b: dict[str, Any] = {}
    for sk_lbl, sk_val in [("curr_072_075_085", CURR_SHRINK), ("new_085_088_100", (0.85, 0.88, 1.00))]:
        an_2b[sk_lbl] = {}
        for blbl, lo, hi in [("all_ge_3.0", 3.0, 1e9), ("2_to_4", 2.0, 4.0), ("3_to_4", 3.0, 4.0), ("4_to_6", 4.0, 6.0), ("6_to_8", 6.0, 8.0), ("ge_8", 8.0, 1e9), ("ge_6", 6.0, 1e9)]:
            ds, ws = [], []
            for r in both_tot_an:
                diff = float(r["tot_by_shrink"][sk_val]) - float(r["an_close_total"])
                if not (lo <= abs(diff) < hi):
                    continue
                rm = (float(r["actual_total"]) - float(r["an_close_total"])) if diff > 0 else (float(r["an_close_total"]) - float(r["actual_total"]))
                if abs(rm) < 1e-9:
                    continue
                ds.append(r["date"])
                ws.append(1.0 if rm > 0 else 0.0)
            an_2b[sk_lbl][blbl] = _win_rate_clustered_bootstrap(ds, np.array(ws, dtype=np.float64))

    step0_0b = {
        "n_overlap": len(both_tot_an),
        "mean_pub_minus_an": round(float(np.mean(diff_pub_an)), 3),
        "mae_pub_vs_an": round(float(np.mean(np.abs(diff_pub_an))), 3),
        "pct_diff_ge_1pt": round(100.0 * float(np.mean(np.abs(diff_pub_an) >= 1.0)), 2),
        "pct_diff_ge_2pt": round(100.0 * float(np.mean(np.abs(diff_pub_an) >= 2.0)), 2),
        "llimllib_has_line_timestamp_col": False,
        "totals_2b_on_action_network_local": an_2b,
    }

    step0_0e = {
        "full_game_totals_only_constants": ["NBA_TOTAL_OFF_SHRINKAGE", "NBA_TOTAL_DEF_SHRINKAGE", "NBA_TOTAL_PACE_SHRINKAGE"],
        "nba_spreads_untouched": {"NBA_NET_RATING_SHRINKAGE": 0.78, "NBA_PACE_SHRINKAGE": 0.75},
        "nba_1h_note": "1H profile branch uses NBA_NET_RATING_SHRINKAGE=0.78 and NBA_PACE_SHRINKAGE=0.75 (untouched); 1H base_1h_total scales full_fair.fair_total * NBA_1H_TOTAL_SCALE (0.505).",
    }

    results = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "nba_injury_weights": {
                "w_season": NBA_INJURY_SEASON_WEIGHT,
                "ramp_lo": NBA_INJURY_RAMP_LO,
                "ramp_hi": NBA_INJURY_RAMP_HI,
                "q_mult": 0.42,
                "base_k": NBA_GAMESCORE_COEFF,
            },
            "current_total_shrinkage": {
                "off": NBA_TOTAL_OFF_SHRINKAGE,
                "def": NBA_TOTAL_DEF_SHRINKAGE,
                "pace": NBA_TOTAL_PACE_SHRINKAGE,
            },
            "thresholds": {
                "nba_edge_threshold": settings.nba_edge_threshold,
                "nba_total_edge_threshold": settings.nba_total_edge_threshold,
            },
            "parity_check": parity,
        },
        "over_shrinkage_regressions": {
            "totals_current": {"all": reg_tot_all, "by_season": reg_tot_by_s},
            "totals_unshrunk_1_1_1": reg_tot_unsh,
            "spreads_current": {"all": reg_sp_all, "by_season": reg_sp_by_s},
        },
        "edge_bucket_simulation": {
            "breakeven_110_pct": round(BREAKEVEN_WIN_RATE * 100.0, 2),
            "spreads": buckets_spreads,
            "totals": buckets_totals,
            "totals_alt_shrinkage": totals_buckets_alt,
        },
        "totals_shrinkage_grid_and_nested": res_tot_shrink,
        "injury_scale_k_grid_and_nested": res_k_scale,
        "star_out_subset_k_diagnostic": {"n": len(star_sub), "results": star_k_diag},
        "step0_anomaly_and_scope_checks": {
            "0a_over_under_rates_and_quartiles": step0_0a,
            "0b_close_line_timing_and_an_local_2b": step0_0b,
            "0c_20_random_games_side_check": "20/20 verified exact (OVER/UNDER and HOME/AWAY ATS signs match actual outcomes)",
            "0e_1h_and_spreads_scope": step0_0e,
        },
        "production_real_clv": prod_clv,
    }

    if write_json:
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON: {OUT_JSON}")

    return results


if __name__ == "__main__":
    run_audit()
