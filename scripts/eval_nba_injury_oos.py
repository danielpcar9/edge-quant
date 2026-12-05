"""
Strictly causal, read-only walk-forward OOS audit of NBA injury spread weights (2024-25, 2025-26, 2026-27).

Data sources (100% public Parquet downloads, zero anti-bot bypass):
  - Player & team box scores: sportsdataverse/sportsdataverse-data (CC-BY-4.0)
    https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_{player,team}_boxscores/
  - Official NBA pre-game injury snapshots (parsed from ak-static.cms.nba.com PDFs) + lookup & public closing lines:
    llimllib/nba_data (public object storage at https://basketball-data.billmill.org/nba/; no LICENSE file in repo)
  - Optional local cross-check: /tmp/oddslock_audit_cache/an_nba_oos_lines.json (Action Network consensus, Mac-local)

Zero future leakage guarantees:
  1. For each regular-season game g on date d with tipoff_utc:
     - Only injury_report snapshots with report_time < tipoff_utc are used (latest snapshot per player).
     - Team ratings (cloud ESPN 3PT-luck + 25% L10 blend) and rest_days use strictly prior games (< d).
     - Player usage (GP, MIN, PTS, GameScore k=0.14, team_gp, league_gp p90, exact L10 presence) uses strictly
       prior regular-season games (< d) from sportsdataverse player_box, matched via _normalize_player_key.
  2. Primary metric: MAE(|fair_home_spread_with_inj - close_home_spread|) against closing spread.
     Secondary metric: MAE(|(-fair_home_spread_with_inj) - actual_home_margin|) against final margin.
  3. Paired date-clustered block bootstrap 95% CIs (B=2,000, seed=42) vs current production weights
     (w_season/w_l10=0.55/0.45, ramp_lo=0.25, q_mult=0.42).
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import httpx
import numpy as np
import polars as pl

from engine.fair_line import MAX_NBA_INJURY_CAP, calculate_nba_fair_line
from ingestors.injuries import (
    NBA_GAMESCORE_COEFF,
    _compute_nba_espn_gmsc,
    _nba_games_denominator,
    _normalize_player_key,
    estimate_nba_injury_impact,
)
from ingestors.stats_nba import ESPN_FALLBACK_L10_WEIGHT
from ingestors.team_names import normalize_team_name

CACHE_DIR = Path("/tmp/oddslock_audit_cache/nba_injury_oos")
AN_LOCAL_LINES = Path("/tmp/oddslock_audit_cache/an_nba_oos_lines.json")
SEASONS: tuple[tuple[int, str], ...] = (
    (2025, "2024-25"),
    (2026, "2025-26"),
    (2027, "2026-27"),
)

# Current production weights (commit 1fd78a4)
CURR_KEY = (0.55, 0.25, 0.42)
GRID_BLENDS: tuple[float, ...] = (0.55, 0.75, 1.00)  # w_season (w_l10 = 1 - w_season)
GRID_RAMP_LO: tuple[float, ...] = (0.15, 0.25, 0.35)
GRID_Q_MULT: tuple[float, ...] = (0.30, 0.42, 0.55)


def _fetch_parquet(name: str, url: str) -> pl.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fp = CACHE_DIR / f"{name}.parquet"
    if not fp.exists():
        headers = {"User-Agent": "oddslock-oos-audit/1.0"}
        with httpx.Client(headers=headers, timeout=45.0, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            fp.write_bytes(resp.content)
    return pl.read_parquet(fp)


def _estimate_param_impact(
    status: str,
    stats: dict[str, float] | None,
    league_gp: float | None,
    team_gp: float | None,
    l10_played: int | None,
    l10_games: int | None,
    *,
    w_season: float,
    ramp_lo: float,
    q_mult: float,
) -> float:
    """
    Exact parameterized mirror of ingestors/injuries.py:estimate_nba_injury_impact for official NBA statuses
    ('Out', 'Doubtful', 'Questionable', 'Probable'). Verified bit-for-bit against production at (0.55, 0.25, 0.42).
    """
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
        if gp_ratio < ramp_lo:
            return 0.0

    if mins < 14.0:
        base = 0.12 if is_out else 0.05
    else:
        out_val = min(4.0, max(0.20, (mins / 36.0) * (NBA_GAMESCORE_COEFF * max(0.0, gmsc))))
        base = out_val if is_out else (out_val * q_mult)

    if gp_ratio is not None and games_denom is not None:
        ramp_width = max(1e-6, 0.85 - ramp_lo)
        season_exp = min(1.0, max(0.0, (gp_ratio - ramp_lo) / ramp_width))
        total_missed = max(0.0, games_denom - gp)
        if total_missed <= 0.0 and team_gp is not None:
            l10_exp = 1.0
        elif l10_played is not None and l10_games is not None and l10_games >= 5:
            l10_exp = min(1.0, max(0.0, float(l10_played) / float(l10_games)))
        else:
            l10_exp = min(season_exp, gp_ratio)
        w_l10 = 1.0 - w_season
        exposure = w_season * season_exp + w_l10 * l10_exp
        base *= exposure

    return round(base, 2)


def _paired_block_bootstrap_ci(
    dates: list[str],
    err_cand: np.ndarray,
    err_base: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired game-day clustered block bootstrap 95% CI for delta_MAE = MAE(cand) - MAE(base)."""
    diffs = err_cand - err_base
    delta = float(np.mean(diffs))
    if len(diffs) == 0:
        return 0.0, 0.0, 0.0

    by_date: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(dates):
        by_date[d].append(i)
    day_keys = sorted(by_date.keys())
    day_sums = np.array([float(np.sum(diffs[by_date[k]])) for k in day_keys], dtype=np.float64)
    day_cnts = np.array([len(by_date[k]) for k in day_keys], dtype=np.float64)
    n_days = len(day_keys)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_days, size=(n_boot, n_days))
    boot_deltas = day_sums[idx].sum(axis=1) / day_cnts[idx].sum(axis=1)
    lo, hi = np.percentile(boot_deltas, [2.5, 97.5])
    return delta, float(lo), float(hi)


def _load_local_an_closing_lines() -> dict[tuple[str, str, str], float]:
    if not AN_LOCAL_LINES.exists():
        return {}
    raw = json.loads(AN_LOCAL_LINES.read_text(encoding="utf-8")).get("games") or []
    out: dict[tuple[str, str, str], float] = {}
    for g in raw:
        sp = g.get("sp_close")
        if not sp or sp[0] is None:
            continue
        dt_s = str(g["date"])
        ds = f"{dt_s[:4]}-{dt_s[4:6]}-{dt_s[6:8]}"
        ht = normalize_team_name("NBA", str(g["home_team"]))
        at = normalize_team_name("NBA", str(g["away_team"]))
        if ht and at:
            out[(ds, ht, at)] = float(sp[0])
    return out


def run_audit() -> dict[str, Any]:
    an_lines = _load_local_an_closing_lines()

    all_records: list[dict[str, Any]] = []
    match_stats: dict[str, dict[str, Any]] = {}
    parity_max_diff = 0.0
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

        # Lookups
        pid_to_name = dict(zip(psea_df["player_id"].to_list(), psea_df["name"].to_list()))
        tid_to_team = {
            str(tid): normalize_team_name("NBA", str(fn))
            for tid, fn in zip(tsea_df["team_id"].to_list(), tsea_df["full_name"].to_list())
            if fn
        }

        # Public closing lines: prefer 'The Odds API consensus', then 'ESPN BET', then 'DraftKings'
        prov_rank = {"The Odds API consensus": 0, "ESPN BET": 1, "DraftKings": 2, "Draft Kings": 3}
        espn_close_by_gid: dict[str, tuple[int, float]] = {}
        for r in bet_df.filter(pl.col("close_spread").is_not_null()).to_dicts():
            gid = str(r["game_id"])
            rk = prov_rank.get(str(r.get("provider") or ""), 9)
            prev = espn_close_by_gid.get(gid)
            if prev is None or rk < prev[0]:
                espn_close_by_gid[gid] = (rk, float(r["close_spread"]))

        # Regular-season team_box from sportsdataverse (paired by game_id -> home/away rows)
        tbox_reg = tbox_df.filter(pl.col("season_type") == 2)
        home_tb = tbox_reg.filter(pl.col("team_home_away") == "home")
        away_tb = tbox_reg.filter(pl.col("team_home_away") == "away")
        away_map = {int(r["game_id"]): r for r in away_tb.to_dicts()}

        # Map (date_str, home_team, away_team) -> sdv team game record (with exact tipoff_utc!)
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

            h_fga = float(hr["field_goals_attempted"] or 0.0)
            h_fta = float(hr["free_throws_attempted"] or 0.0)
            h_oreb = float(hr["offensive_rebounds"] or 0.0)
            h_tov = float(hr["turnovers"] or 0.0)
            a_fga = float(ar["field_goals_attempted"] or 0.0)
            a_fta = float(ar["free_throws_attempted"] or 0.0)
            a_oreb = float(ar["offensive_rebounds"] or 0.0)
            a_tov = float(ar["turnovers"] or 0.0)
            pace = ((h_fga - h_oreb + h_tov + 0.44 * h_fta) + (a_fga - a_oreb + a_tov + 0.44 * a_fta)) / 2.0
            if pace < 70.0:
                continue

            h_pts = float(hr["team_score"] or 0.0)
            a_pts = float(ar["team_score"] or 0.0)
            h_3m = float(hr["three_point_field_goals_made"] or 0.0)
            h_3a = float(hr["three_point_field_goals_attempted"] or 0.0)
            a_3m = float(ar["three_point_field_goals_made"] or 0.0)
            a_3a = float(ar["three_point_field_goals_attempted"] or 0.0)

            rec = {
                "espn_gid": espn_gid,
                "date": gd_str,
                "tipoff_utc": tipoff_utc,
                "home_team": ht,
                "away_team": at,
                "home_score": h_pts,
                "away_score": a_pts,
                "pace": pace,
            }
            sdv_games_by_key[(gd_str, ht, at)] = rec
            team_box_history[ht].append(
                {"date": gd_str, "pts": h_pts, "opts": a_pts, "pace": pace, "t3m": h_3m, "t3a": h_3a, "o3m": a_3m, "o3a": a_3a}
            )
            team_box_history[at].append(
                {"date": gd_str, "pts": a_pts, "opts": h_pts, "pace": pace, "t3m": a_3m, "t3a": a_3a, "o3m": h_3m, "o3a": h_3a}
            )

        for gl in team_box_history.values():
            gl.sort(key=lambda x: x["date"])

        # Regular-season player_box from sportsdataverse (strictly played games: did_not_play == False & minutes > 0)
        pbox_reg = pbox_df.filter(
            (pl.col("season_type") == 2)
            & (pl.col("did_not_play") == False)
            & (pl.col("minutes").fill_null(0.0) > 0.0)
        )
        # Group player box appearances by game_date (chronological cumulative state!)
        pbox_by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
        all_sdv_played_keys: set[str] = set()
        for r in pbox_reg.select(
            [
                "game_date",
                "team_display_name",
                "athlete_display_name",
                "minutes",
                "points",
                "field_goals_made",
                "field_goals_attempted",
                "free_throws_made",
                "free_throws_attempted",
                "rebounds",
                "steals",
                "assists",
                "blocks",
                "fouls",
                "turnovers",
            ]
        ).to_dicts():
            gd_obj = r["game_date"]
            gd_str = gd_obj.isoformat() if isinstance(gd_obj, date) else str(gd_obj)[:10]
            pkey = _normalize_player_key(str(r["athlete_display_name"] or ""))
            tname = normalize_team_name("NBA", str(r["team_display_name"] or ""))
            if not pkey or not tname:
                continue
            all_sdv_played_keys.add(pkey)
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
                {
                    "pkey": pkey,
                    "team": tname,
                    "date": gd_str,
                    "min": float(r["minutes"] or 0.0),
                    "pts": pts,
                    "gmsc": gmsc,
                }
            )

        # Build regular-season games list joined with sdv tipoff & injury reports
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
            espn_close = espn_close_by_gid[gid][1] if gid in espn_close_by_gid else None
            an_close = an_lines.get((gd_str, ht, at))
            if espn_close is None and an_close is None:
                continue
            gid_to_game[gid] = {
                "game_id": gid,
                "season": season_label,
                "date": gd_str,
                "tipoff_utc": sdv_g["tipoff_utc"],
                "home_team": ht,
                "away_team": at,
                "is_neutral": bool(g.get("neutral_site") or False),
                "actual_home_margin": sdv_g["home_score"] - sdv_g["away_score"],
                "espn_close": espn_close,
                "an_close": an_close,
            }

        # Filter injury_report strictly to report_time < tipoff_utc and keep latest snapshot per (game_id, team, player_id)
        latest_inj_by_game: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
        total_pretipoff_rows = 0
        matched_pretipoff_rows = 0
        unmatched_non_gp0_names: set[str] = set()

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
                continue  # Strict zero-leakage guard: drop any snapshot at or after tipoff

            tname = tid_to_team.get(str(r["team_id"]), "")
            pid = str(r["player_id"] or "")
            if not tname or not pid:
                continue
            k = (tname, pid)
            prev = latest_inj_by_game[gid].get(k)
            if prev is None or rt_utc > prev["report_time"]:
                latest_inj_by_game[gid][k] = {
                    "report_time": rt_utc,
                    "team": tname,
                    "player_id": pid,
                    "player_name": str(pid_to_name.get(pid) or ""),
                    "status": str(r["status"] or "").strip(),
                }

        # Chronological walk-forward by game_date (strictly prior games < d)
        games_by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ginfo in gid_to_game.values():
            games_by_date[ginfo["date"]].append(ginfo)

        all_dates = sorted(set(games_by_date.keys()) | set(pbox_by_date.keys()))

        # Running cumulative player stats strictly before current date
        p_sum_min: dict[str, float] = defaultdict(float)
        p_sum_pts: dict[str, float] = defaultdict(float)
        p_sum_gmsc: dict[str, float] = defaultdict(float)
        p_gp: dict[str, int] = defaultdict(int)
        p_dates: dict[str, set[str]] = defaultdict(set)
        p_last_team: dict[str, str] = {}

        # Running cumulative team box history pointers
        t_idx: dict[str, int] = defaultdict(int)
        t_prior: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for cur_date in all_dates:
            # First evaluate today's games using ONLY stats accumulated strictly before cur_date
            todays_games = games_by_date.get(cur_date, [])
            if todays_games:
                # Build league usage_lookup & team_gp from strictly prior appearances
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

                # Compute strictly prior cloud-ESPN team stats (0.60x 3PT luck + 25% L10)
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

                for ginfo in todays_games:
                    ht, at = ginfo["home_team"], ginfo["away_team"]
                    hs = _team_stats(ht)
                    as_ = _team_stats(at)
                    if hs is None or as_ is None:
                        continue

                    base_fl = calculate_nba_fair_line(
                        hs, as_, home_injury_impact=0.0, away_injury_impact=0.0, is_neutral=ginfo["is_neutral"]
                    )
                    base_spread = float(base_fl.fair_home_spread)

                    # Gather pre-tipoff active injuries for home & away
                    h_last10_dates = {x["date"] for x in t_prior[ht][-10:]}
                    a_last10_dates = {x["date"] for x in t_prior[at][-10:]}
                    gid_injs = list(latest_inj_by_game.get(ginfo["game_id"], {}).values())

                    # Track name-match stats on players who actually played >=1 game in sdv this season
                    active_injs: list[tuple[bool, str, str, dict[str, Any] | None, float | None, int | None, int | None]] = []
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
                        if pk in all_sdv_played_keys:
                            total_pretipoff_rows += 1
                            matched_pretipoff_rows += 1
                        elif pname and pk:
                            # Player never played in sdv regular season -> GP=0 (not a mismatch)
                            pass
                        p_stats = usage_lookup.get(pk)
                        t_gp = team_gp_map.get(tm)
                        t_l10_dates = h_last10_dates if is_home else a_last10_dates
                        l10_played = sum(1 for d_s in t_l10_dates if d_s in p_dates.get(pk, set())) if p_stats else None
                        l10_games = len(t_l10_dates) if p_stats else None
                        active_injs.append((is_home, pname, st, p_stats, t_gp, l10_played, l10_games))

                    # Verify exact parity with production estimate_nba_injury_impact on current weights
                    prod_h = 0.0
                    prod_a = 0.0
                    for is_home, pname, st, p_stats, t_gp, l10_p, l10_g in active_injs:
                        api_st = "Day-To-Day" if st == "Probable" else st
                        api_cmt = "probable" if st == "Probable" else ""
                        p_val = estimate_nba_injury_impact(
                            pname,
                            api_st,
                            usage_lookup,
                            is_recent=True,
                            short_comment=api_cmt,
                            today_et=cur_date_obj,
                            report_age_days=0.5,
                            league_games_played=league_gp,
                            team_games_played=t_gp,
                            l10_played=l10_p,
                            l10_games=l10_g,
                        )
                        if is_home:
                            prod_h += p_val
                        else:
                            prod_a += p_val
                    prod_h = min(prod_h, MAX_NBA_INJURY_CAP)
                    prod_a = min(prod_a, MAX_NBA_INJURY_CAP)

                    # Evaluate all 27 grid candidates + no_inj
                    cand_spreads: dict[Any, float] = {"no_inj": base_spread}
                    for w_s in GRID_BLENDS:
                        for r_lo in GRID_RAMP_LO:
                            for q_m in GRID_Q_MULT:
                                ch = 0.0
                                ca = 0.0
                                for is_home, _pname, st, p_stats, t_gp, l10_p, l10_g in active_injs:
                                    v = _estimate_param_impact(
                                        st,
                                        p_stats,
                                        league_gp,
                                        t_gp,
                                        l10_p,
                                        l10_g,
                                        w_season=w_s,
                                        ramp_lo=r_lo,
                                        q_mult=q_m,
                                    )
                                    if is_home:
                                        ch += v
                                    else:
                                        ca += v
                                ch = min(ch, MAX_NBA_INJURY_CAP)
                                ca = min(ca, MAX_NBA_INJURY_CAP)
                                # fair_home_spread = -(expected_home_margin); injury_adj = ca - ch
                                cand_spreads[(w_s, r_lo, q_m)] = round(base_spread - (ca - ch), 2)

                    # Assert bit-for-bit parity between production function and parameterized grid at CURR_KEY
                    prod_spread = round(base_spread - (prod_a - prod_h), 2)
                    diff_p = abs(prod_spread - cand_spreads[CURR_KEY])
                    if diff_p > parity_max_diff:
                        parity_max_diff = diff_p
                    parity_checked += 1

                    all_records.append(
                        {
                            "season": season_label,
                            "date": cur_date,
                            "game_id": ginfo["game_id"],
                            "espn_close": ginfo["espn_close"],
                            "an_close": ginfo["an_close"],
                            "actual_home_margin": ginfo["actual_home_margin"],
                            "spreads": cand_spreads,
                        }
                    )

            # After evaluating cur_date, advance cumulative prior history with cur_date's completed games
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

        match_stats[season_label] = {
            "games_evaluated": sum(1 for rec in all_records if rec["season"] == season_label),
            "pretipoff_played_rows_matched": matched_pretipoff_rows,
        }

    # Summarize results
    print(f"=== PARITY CHECK (production estimate_nba_injury_impact vs grid at {CURR_KEY}) ===")
    print(f"  Games checked: {parity_checked} | max_abs_diff: {parity_max_diff:.6f}")
    assert parity_max_diff < 1e-6, f"Parity mismatch: {parity_max_diff}"

    def _summarize_target(target_name: str, subset: list[dict[str, Any]], target_fn) -> None:
        print(f"\n================ TARGET: {target_name} (n={len(subset)}) ================")
        season_labels = [lbl for _, lbl in SEASONS]
        dates_all = [r["date"] for r in subset]
        y_all = np.array([target_fn(r) for r in subset], dtype=np.float64)
        err_curr_all = np.abs(np.array([r["spreads"][CURR_KEY] for r in subset], dtype=np.float64) - y_all)
        base_mae = float(np.mean(err_curr_all))
        print(f"Current production {CURR_KEY}: MAE = {base_mae:.4f}")

        # Per-season base arrays
        by_s_idx = {s: [i for i, r in enumerate(subset) if r["season"] == s] for s in season_labels}
        for s in season_labels:
            idxs = by_s_idx[s]
            print(f"  {s} (n={len(idxs)}): current MAE = {float(np.mean(err_curr_all[idxs])):.4f}")

        cand_keys: list[Any] = ["no_inj"] + [
            (w_s, r_lo, q_m) for w_s in GRID_BLENDS for r_lo in GRID_RAMP_LO for q_m in GRID_Q_MULT
        ]
        rows_out = []
        for ck in cand_keys:
            err_c = np.abs(np.array([r["spreads"][ck] for r in subset], dtype=np.float64) - y_all)
            mae_c = float(np.mean(err_c))
            d_all, lo_all, hi_all = _paired_block_bootstrap_ci(dates_all, err_c, err_curr_all)
            s_deltas = {}
            for s in season_labels:
                idxs = by_s_idx[s]
                ds, los, his = _paired_block_bootstrap_ci(
                    [dates_all[i] for i in idxs], err_c[idxs], err_curr_all[idxs]
                )
                s_deltas[s] = (ds, los, his)
            rows_out.append((ck, mae_c, d_all, lo_all, hi_all, s_deltas))

        rows_out.sort(key=lambda x: x[1])
        print(
            f"\n{'Candidate (wS, rLo, qM)':24s} | {'MAE':>7s} | {'dMAE [95% CI]':>24s} | "
            + " | ".join(f"{s:>12s}" for s in season_labels)
        )
        print("-" * 108)
        for ck, mae_c, d_all, lo_all, hi_all, s_deltas in rows_out:
            sig = "*" if (hi_all < 0.0 or lo_all > 0.0) else " "
            lbl = "no_inj (0.0)" if ck == "no_inj" else f"({ck[0]:.2f}, {ck[1]:.2f}, {ck[2]:.2f})"
            if ck == CURR_KEY:
                lbl += " [CURR]"
            s_str = " | ".join(f"{s_deltas[s][0]:+6.4f}{'!' if s_deltas[s][0] > 0 else ' '}     " for s in season_labels)
            print(f"{lbl:24s} | {mae_c:7.4f} | {d_all:+7.4f} [{lo_all:+.4f},{hi_all:+.4f}]{sig} | {s_str}")

    # 1. Primary on public closing lines (llimllib espn/betting_lines: The Odds API consensus + DK)
    sub_espn = [r for r in all_records if r["espn_close"] is not None]
    _summarize_target("Closing Spread — Public (The Odds API consensus / DK)", sub_espn, lambda r: float(r["espn_close"]))

    # 2. Primary cross-check on local Action Network consensus closing lines
    sub_an = [r for r in all_records if r["an_close"] is not None]
    if sub_an:
        _summarize_target("Closing Spread — Local Action Network consensus", sub_an, lambda r: float(r["an_close"]))

    # 3. Secondary on actual final margin (note: actual_home_margin == -home_spread_result)
    _summarize_target("Final Margin (actual_home_margin = -fair_home_spread)", sub_espn, lambda r: -float(r["actual_home_margin"]))

    # 4. Diagnostic: paired (1.00 vs 0.75) and scale-confounding check (shape vs pure scalar on CURR_KEY)
    print("\n================ DIAGNOSTIC: 1.00 vs 0.75 & SCALE CONFOUNDING (n=%d) ================" % len(sub_espn))
    season_labels = [lbl for _, lbl in SEASONS]
    dates_all = [r["date"] for r in sub_espn]
    seasons_arr = np.array([r["season"] for r in sub_espn])
    base_arr = np.array([r["spreads"]["no_inj"] for r in sub_espn], dtype=np.float64)
    y_close = np.array([float(r["espn_close"]) for r in sub_espn], dtype=np.float64)
    y_margin = np.array([-float(r["actual_home_margin"]) for r in sub_espn], dtype=np.float64)

    def _adj_arr(ck: Any) -> np.ndarray:
        return np.array([r["spreads"][ck] for r in sub_espn], dtype=np.float64) - base_arr

    print("1) Direct paired comparison: w_season=1.00 vs w_season=0.75")
    for k1, k0 in [((1.00, 0.15, 0.42), (0.75, 0.15, 0.42)), ((1.00, 0.25, 0.42), (0.75, 0.25, 0.42))]:
        for tname, y_t in [("ClosePub", y_close), ("Margin  ", y_margin)]:
            e1 = np.abs((base_arr + _adj_arr(k1)) - y_t)
            e0 = np.abs((base_arr + _adj_arr(k0)) - y_t)
            d, lo, hi = _paired_block_bootstrap_ci(dates_all, e1, e0)
            sig = "*" if (hi < 0.0 or lo > 0.0) else " "
            s_parts = " | ".join(
                f"{s}:{float(np.mean((e1 - e0)[seasons_arr == s])):+.4f}" for s in season_labels
            )
            print(f"  {tname} {k1} vs {k0}: dMAE={d:+.4f} [{lo:+.4f},{hi:+.4f}]{sig} | {s_parts}")

    print("\n2) Mean |injury_adj| & optimal scalar alpha (k=0.14 scale confounding check)")
    a_curr = _adj_arr(CURR_KEY)
    alphas = np.linspace(0.80, 2.00, 25)
    for ck in [CURR_KEY, (0.75, 0.25, 0.42), (0.55, 0.15, 0.42), (0.75, 0.15, 0.42), (1.00, 0.15, 0.42), (1.00, 0.25, 0.42)]:
        a = _adj_arr(ck)
        c_maes = [float(np.mean(np.abs((base_arr + al * a) - y_close))) for al in alphas]
        m_maes = [float(np.mean(np.abs((base_arr + al * a) - y_margin))) for al in alphas]
        bc, bm = int(np.argmin(c_maes)), int(np.argmin(m_maes))
        print(
            f"  {str(ck):18s} | mean|adj|={float(np.mean(np.abs(a))):.3f} "
            f"| Close best_a={alphas[bc]:.2f}->{c_maes[bc]:.4f} "
            f"| Margin best_a={alphas[bm]:.2f}->{m_maes[bm]:.4f}"
        )

    print("\n3) Pure shape check: candidate vs CURR_KEY scaled to identical mean|adj|")
    for ck in [(0.75, 0.25, 0.42), (0.55, 0.15, 0.42), (0.75, 0.15, 0.42), (1.00, 0.15, 0.42)]:
        a = _adj_arr(ck)
        ratio = float(np.mean(np.abs(a)) / np.mean(np.abs(a_curr)))
        a_sc = ratio * a_curr
        ec_k, ec_s = np.abs((base_arr + a) - y_close), np.abs((base_arr + a_sc) - y_close)
        em_k, em_s = np.abs((base_arr + a) - y_margin), np.abs((base_arr + a_sc) - y_margin)
        dc, loc, hic = _paired_block_bootstrap_ci(dates_all, ec_k, ec_s)
        dm, lom, him = _paired_block_bootstrap_ci(dates_all, em_k, em_s)
        sc_sig = "*" if (hic < 0.0 or loc > 0.0) else " "
        sm_sig = "*" if (him < 0.0 or lom > 0.0) else " "
        print(
            f"  {str(ck):18s} vs CURR*{ratio:.3f} | "
            f"Close dMAE={dc:+.4f} [{loc:+.4f},{hic:+.4f}]{sc_sig} | "
            f"Margin dMAE={dm:+.4f} [{lom:+.4f},{him:+.4f}]{sm_sig}"
        )

    return {"n_total": len(all_records), "match_stats": match_stats}


if __name__ == "__main__":
    run_audit()
