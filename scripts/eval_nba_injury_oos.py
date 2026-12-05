"""
Strictly causal, read-only walk-forward OOS audit of NBA injury weights — Spreads & Totals (2024-25, 2025-26, 2026-27).

Data sources (100% public Parquet downloads, zero anti-bot bypass):
  - Player & team box scores: sportsdataverse/sportsdataverse-data (CC-BY-4.0)
    https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_{player,team}_boxscores/
  - Official NBA pre-game injury snapshots (parsed from ak-static.cms.nba.com PDFs) + lookup & public closing lines:
    llimllib/nba_data (public object storage at https://basketball-data.billmill.org/nba/; no LICENSE file in repo)
  - Optional local cross-check (NOT committed): /tmp/oddslock_audit_cache/an_nba_oos_lines.json (Action Network consensus)

Official NBA injury report status mapping -> ingestors/injuries.py:estimate_nba_injury_impact:
  - "Out"          -> status="Out", short_comment=""             -> is_out=True  (1.00x out_value, scaled by exposure)
  - "Doubtful"     -> status="Doubtful", short_comment=""        -> is_out=True  (1.00x out_value, scaled by exposure;
                                                                    production line 697 treats Out & Doubtful identically)
  - "Questionable" -> status="Questionable", short_comment=""    -> is_out=False (q_mult * out_value, 0.42x in prod,
                                                                    scaled by exposure)
  - "Probable"     -> status="Day-To-Day", short_comment="probable" -> flat 0.10 pts (line 663; ESPN API lacks a
                                                                    standalone "Probable" status and encodes it in comment)
  - "Available"    -> excluded (not in NBA_ACTIVE_STATUSES)      -> 0.00 pts (active player)

Production-vs-audit timing caveat:
  - This audit uses the latest official NBA PDF snapshot strictly before tipoff (report_time < tipoff_utc).
  - Production ingests ESPN injury notes hours before tipoff (with Day-To-Day text parsing), so real-world production
    gains are directionally consistent but expected to be slightly smaller than the pre-tipoff ceiling.

Scope of ramp_lo = 0.15 (NBA-ONLY):
  - Moving ramp_lo from 0.25 to 0.15 moves BOTH the NBA zero-cutoff (gp_ratio < ramp_lo -> 0.0) AND the lower bound
    of the linear ramp [ramp_lo, 0.85] -> [0.0, 1.0], as well as the NBA L10 gamelog prefetch threshold
    (ingestors/injuries.py:_prefetch_nba_l10_presence).
  - NFL (estimate_nfl_injury_impact, cutoff 0.25 / ramp [0.25, 0.50]) and NHL (estimate_nhl_injury_impact, cutoff 0.25 /
    ramp [0.25, 0.50]) are completely separate and MUST remain untouched.

Zero future leakage guarantees:
  1. For each regular-season game g on date d with tipoff_utc:
     - Only injury_report snapshots with report_time < tipoff_utc are used (latest snapshot per player).
     - Team ratings (cloud ESPN 3PT-luck + 25% L10 blend), rest_days, dynamic league_avg_rtg, league_avg_pace, and
       dynamic league_avg_game_injury (centered 0.40 total drag via compute_nba_league_avg_game_injury_from_rows) use
       strictly prior dates (< d).
     - Player usage (GP, MIN, PTS, GameScore k=0.14, team_gp, league_gp p90, exact L10 presence) uses strictly
       prior regular-season games (< d) from sportsdataverse player_box, matched via _normalize_player_key.
  2. Nested walk-forward selection: for each test season S in {2025-26, 2026-27}, hyperparameters are chosen strictly
     on prior seasons (< S) and evaluated out-of-sample on S.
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

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import httpx
import numpy as np
import polars as pl

from engine.fair_line import (
    MAX_NBA_INJURY_CAP,
    NBA_NUM_TEAMS,
    calculate_nba_fair_line,
    compute_nba_league_avg_game_injury_from_rows,
)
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
OUT_JSON = _ROOT / "validation" / "nba_injury_oos_results.json"

SEASONS: tuple[tuple[int, str], ...] = (
    (2025, "2024-25"),
    (2026, "2025-26"),
    (2027, "2026-27"),
)

# Current production weights (commit 1fd78a4 / 4ec20ce)
CURR_KEY: tuple[float, float, float] = (0.55, 0.25, 0.42)
GRID_BLENDS: tuple[float, ...] = (0.55, 0.75, 1.00)  # w_season (w_l10 = 1 - w_season)
GRID_RAMP_LO: tuple[float, ...] = (0.15, 0.25, 0.35)
GRID_Q_MULT: tuple[float, ...] = (0.30, 0.42, 0.55)
GRID_KEYS: list[tuple[float, float, float]] = [
    (w_s, r_lo, q_m) for w_s in GRID_BLENDS for r_lo in GRID_RAMP_LO for q_m in GRID_Q_MULT
]

STATUS_MAPPING_DOC: dict[str, dict[str, Any]] = {
    "Out": {
        "production_status": "Out",
        "production_short_comment": "",
        "is_out": True,
        "effect": "1.00x out_value (min>=14) or 0.12 (min<14), scaled by exposure",
    },
    "Doubtful": {
        "production_status": "Doubtful",
        "production_short_comment": "",
        "is_out": True,
        "effect": "1.00x out_value (identical to Out; ingestors/injuries.py:697 treats Out/Doubtful as is_out=True), scaled by exposure",
    },
    "Questionable": {
        "production_status": "Questionable",
        "production_short_comment": "",
        "is_out": False,
        "effect": "q_mult * out_value (0.42x in prod) or 0.05 (min<14), scaled by exposure",
    },
    "Probable": {
        "production_status": "Day-To-Day",
        "production_short_comment": "probable",
        "is_out": False,
        "effect": "Flat 0.10 pts (ingestors/injuries.py:663; ESPN API encodes Probable via Day-To-Day + comment)",
    },
    "Available": {
        "production_status": "Excluded (not in NBA_ACTIVE_STATUSES)",
        "production_short_comment": "",
        "is_out": False,
        "effect": "0.00 pts (active player, ignored)",
    },
}

RAMP_LO_SCOPE_DOC: dict[str, Any] = {
    "nba_zero_cutoff_moves_with_ramp_lo": True,
    "nba_affected_locations": [
        "ingestors/injuries.py:estimate_nba_injury_impact (gp_ratio < ramp_lo -> 0.0)",
        "ingestors/injuries.py:estimate_nba_injury_impact (season_exp ramp [ramp_lo, 0.85] -> [0.0, 1.0])",
        "ingestors/injuries.py:_prefetch_nba_l10_presence (gp / denom < ramp_lo prefetch threshold)",
    ],
    "nfl_untouched": "estimate_nfl_injury_impact keeps gp_ratio < 0.25 and ramp [0.25, 0.50]",
    "nhl_untouched": "estimate_nhl_injury_impact keeps gp_ratio < 0.25 and ramp [0.25, 0.50]",
}


def _key_str(ck: Any) -> str:
    if ck == "no_inj":
        return "no_inj"
    return f"({ck[0]:.2f}, {ck[1]:.2f}, {ck[2]:.2f})"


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
    Note: ramp_lo controls BOTH the zero-cutoff (gp_ratio < ramp_lo -> 0.0) and the ramp floor [ramp_lo, 0.85].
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


def _load_local_an_closing_lines() -> dict[tuple[str, str, str], dict[str, float | None]]:
    if not AN_LOCAL_LINES.exists():
        return {}
    raw = json.loads(AN_LOCAL_LINES.read_text(encoding="utf-8")).get("games") or []
    out: dict[tuple[str, str, str], dict[str, float | None]] = {}
    for g in raw:
        sp = g.get("sp_close")
        tot = g.get("tot_close")
        sp_val = float(sp[0]) if (sp and sp[0] is not None) else None
        tot_val = float(tot[0]) if (tot and tot[0] is not None) else None
        if sp_val is None and tot_val is None:
            continue
        dt_s = str(g["date"])
        ds = f"{dt_s[:4]}-{dt_s[4:6]}-{dt_s[6:8]}"
        ht = normalize_team_name("NBA", str(g["home_team"]))
        at = normalize_team_name("NBA", str(g["away_team"]))
        if ht and at:
            out[(ds, ht, at)] = {"spread": sp_val, "total": tot_val}
    return out


SENSITIVITY_EXCLUDE_REASON_TOKENS: tuple[str, ...] = (
    "g league",
    "two-way",
    "not with team",
    "league suspension",
)


def _dist_summary(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0, "mean": 0.0, "p10": 0.0, "p50": 0.0, "p90": 0.0}
    arr = np.array(vals, dtype=np.float64)
    p10, p50, p90 = np.percentile(arr, [10, 50, 90])
    return {
        "n": len(vals),
        "mean": round(float(np.mean(arr)), 3),
        "p10": round(float(p10), 3),
        "p50": round(float(p50), 3),
        "p90": round(float(p90), 3),
    }


def _run_pass(
    *,
    exclude_reason_tokens: tuple[str, ...] = (),
    label: str = "full",
    verbose: bool = True,
) -> dict[str, Any]:
    an_lines = _load_local_an_closing_lines()

    all_records: list[dict[str, Any]] = []
    match_stats: dict[str, dict[str, Any]] = {}
    parity_spread_max_diff = 0.0
    parity_total_max_diff = 0.0
    parity_checked = 0
    center_samples: dict[Any, list[float]] = defaultdict(list)
    day_center_clamped: dict[Any, list[float]] = defaultdict(list)
    day_center_raw: dict[Any, list[float]] = defaultdict(list)
    excluded_active_rows_total = 0
    kept_active_rows_total = 0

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
        pgl_df = _fetch_parquet(
            f"player_game_logs_{season_yr}",
            f"https://basketball-data.billmill.org/nba/stats/player_game_logs/season={season_yr}/data.parquet",
        )

        # Lookups
        pid_to_name = dict(zip(psea_df["player_id"].to_list(), psea_df["name"].to_list()))
        reg_games = games_df.filter(pl.col("game_type") == "regular_season")
        reg_gids_set = {str(g) for g in reg_games["game_id"].to_list()}
        played_pids = {
            str(pid)
            for gid, pid, m in zip(
                pgl_df["game_id"].to_list(), pgl_df["player_id"].to_list(), pgl_df["min"].to_list()
            )
            if str(gid) in reg_gids_set and m is not None and float(m) > 0.0
        }
        tid_to_team = {
            str(tid): normalize_team_name("NBA", str(fn))
            for tid, fn in zip(tsea_df["team_id"].to_list(), tsea_df["full_name"].to_list())
            if fn
        }

        # Public closing lines (spread & total): prefer 'The Odds API consensus', then 'ESPN BET', then 'DraftKings'
        prov_rank = {"The Odds API consensus": 0, "ESPN BET": 1, "DraftKings": 2, "Draft Kings": 3}
        espn_close_spread_by_gid: dict[str, tuple[int, float]] = {}
        espn_close_total_by_gid: dict[str, tuple[int, float]] = {}
        for r in bet_df.to_dicts():
            gid = str(r["game_id"])
            rk = prov_rank.get(str(r.get("provider") or ""), 9)
            if r.get("close_spread") is not None:
                prev = espn_close_spread_by_gid.get(gid)
                if prev is None or rk < prev[0]:
                    espn_close_spread_by_gid[gid] = (rk, float(r["close_spread"]))
            if r.get("close_total") is not None:
                prev_t = espn_close_total_by_gid.get(gid)
                if prev_t is None or rk < prev_t[0]:
                    espn_close_total_by_gid[gid] = (rk, float(r["close_total"]))

        # Regular-season team_box from sportsdataverse (paired by game_id -> home/away rows)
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

        # Season player-level name-match rate (played players in llimllib player_seasons vs sportsdataverse player_box)
        played_unmatched: list[str] = []
        played_matched = 0
        for pid in played_pids:
            nm = str(pid_to_name.get(pid) or "")
            if _normalize_player_key(nm) in all_sdv_played_keys:
                played_matched += 1
            else:
                played_unmatched.append(nm)

        # Build regular-season games list joined with sdv tipoff & closing lines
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
            espn_close = espn_close_spread_by_gid[gid][1] if gid in espn_close_spread_by_gid else None
            espn_close_tot = espn_close_total_by_gid[gid][1] if gid in espn_close_total_by_gid else None
            an_entry = an_lines.get((gd_str, ht, at)) or {}
            an_close = an_entry.get("spread")
            an_close_tot = an_entry.get("total")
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
                "espn_close": espn_close,
                "espn_close_total": espn_close_tot,
                "an_close": an_close,
                "an_close_total": an_close_tot,
            }

        # Filter injury_report strictly to report_time < tipoff_utc and keep latest snapshot per (game_id, team, player_id)
        latest_inj_by_game: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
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
                reason_text = f"{r.get('reason') or ''} {r.get('detail') or ''}".strip()
                latest_inj_by_game[gid][k] = {
                    "report_time": rt_utc,
                    "team": tname,
                    "player_id": pid,
                    "player_name": str(pid_to_name.get(pid) or ""),
                    "status": str(r["status"] or "").strip(),
                    "reason_text": reason_text,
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

        # Strictly causal running team injury sums per candidate (< cur_date) for dynamic league_avg_game_injury
        last_team_inj_by_cand: dict[Any, dict[str, float]] = {ck: {} for ck in GRID_KEYS}

        played_inj_rows_total = 0
        played_inj_rows_matched = 0

        for cur_date in all_dates:
            todays_games = games_by_date.get(cur_date, [])
            pending_team_inj_by_cand: dict[Any, dict[str, float]] = {ck: {} for ck in GRID_KEYS}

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

                # Strictly prior dynamic league mean OffRtg & Pace (matching get_nba_league_averages)
                all_ts_today = {tm: st for tm in t_prior.keys() if (st := _team_stats(tm)) is not None}
                lg_avg_rtg = (
                    round(sum(s["off_metric"] for s in all_ts_today.values()) / len(all_ts_today), 2)
                    if all_ts_today
                    else None
                )
                lg_avg_pace = (
                    round(sum(s["pace_or_tempo"] for s in all_ts_today.values()) / len(all_ts_today), 2)
                    if all_ts_today
                    else None
                )

                # Strictly prior dynamic league_avg_game_injury per candidate (matching compute_nba_league_avg_game_injury_from_rows)
                lg_inj_center_by_cand: dict[Any, float | None] = {
                    ck: compute_nba_league_avg_game_injury_from_rows(
                        [{"team_sum": v} for v in last_team_inj_by_cand[ck].values()]
                    )
                    for ck in GRID_KEYS
                }
                lg_inj_raw_by_cand: dict[Any, float | None] = {
                    ck: (
                        round(
                            2.0
                            * sum(min(max(0.0, float(v)), MAX_NBA_INJURY_CAP) for v in last_team_inj_by_cand[ck].values())
                            / NBA_NUM_TEAMS,
                            3,
                        )
                        if last_team_inj_by_cand[ck]
                        else None
                    )
                    for ck in GRID_KEYS
                }
                recorded_day_center = False

                for ginfo in todays_games:
                    ht, at = ginfo["home_team"], ginfo["away_team"]
                    h_last10_dates = {x["date"] for x in t_prior[ht][-10:]}
                    a_last10_dates = {x["date"] for x in t_prior[at][-10:]}
                    gid_injs = list(latest_inj_by_game.get(ginfo["game_id"], {}).values())

                    active_injs: list[
                        tuple[bool, str, str, dict[str, Any] | None, float | None, int | None, int | None]
                    ] = []
                    for entry in gid_injs:
                        st = entry["status"]
                        if st not in ("Out", "Doubtful", "Questionable", "Probable"):
                            continue
                        tm = entry["team"]
                        if tm != ht and tm != at:
                            continue
                        if exclude_reason_tokens:
                            rt_low = entry.get("reason_text", "").lower()
                            if any(tok in rt_low for tok in exclude_reason_tokens):
                                excluded_active_rows_total += 1
                                continue
                        kept_active_rows_total += 1
                        is_home = tm == ht
                        pname = entry["player_name"]
                        pk = _normalize_player_key(pname)
                        if entry["player_id"] in played_pids:
                            played_inj_rows_total += 1
                            if pk in all_sdv_played_keys:
                                played_inj_rows_matched += 1
                        p_stats = usage_lookup.get(pk)
                        t_gp = team_gp_map.get(tm)
                        t_l10_dates = h_last10_dates if is_home else a_last10_dates
                        l10_played = sum(1 for d_s in t_l10_dates if d_s in p_dates.get(pk, set())) if p_stats else None
                        l10_games = len(t_l10_dates) if p_stats else None
                        active_injs.append((is_home, pname, st, p_stats, t_gp, l10_played, l10_games))

                    # Compute candidate team injury sums for ALL regular-season games (to keep running 30-team state fresh)
                    cand_team_sums: dict[tuple[float, float, float], tuple[float, float]] = {}
                    for ck in GRID_KEYS:
                        w_s, r_lo, q_m = ck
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
                        cand_team_sums[ck] = (ch, ca)
                        pending_team_inj_by_cand[ck][ht] = ch
                        pending_team_inj_by_cand[ck][at] = ca

                    # Evaluate game once both teams have >= 10 prior games and at least one closing spread exists
                    hs = all_ts_today.get(ht)
                    as_ = all_ts_today.get(at)
                    if hs is None or as_ is None:
                        continue
                    if ginfo["espn_close"] is None and ginfo["an_close"] is None:
                        continue

                    if not recorded_day_center:
                        recorded_day_center = True
                        for ck_d in (CURR_KEY, (0.75, 0.15, 0.42), (1.00, 0.15, 0.42)):
                            if lg_inj_center_by_cand[ck_d] is not None:
                                day_center_clamped[ck_d].append(float(lg_inj_center_by_cand[ck_d]))
                            if lg_inj_raw_by_cand[ck_d] is not None:
                                day_center_raw[ck_d].append(float(lg_inj_raw_by_cand[ck_d]))

                    # Verify exact parity with production estimate_nba_injury_impact + calculate_nba_fair_line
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

                    prod_fl = calculate_nba_fair_line(
                        hs,
                        as_,
                        home_injury_impact=prod_h,
                        away_injury_impact=prod_a,
                        is_neutral=ginfo["is_neutral"],
                        league_avg_rtg=lg_avg_rtg,
                        league_avg_pace=lg_avg_pace,
                        league_avg_game_injury=lg_inj_center_by_cand[CURR_KEY],
                    )

                    base_fl = calculate_nba_fair_line(
                        hs,
                        as_,
                        home_injury_impact=0.0,
                        away_injury_impact=0.0,
                        is_neutral=ginfo["is_neutral"],
                        league_avg_rtg=lg_avg_rtg,
                        league_avg_pace=lg_avg_pace,
                        league_avg_game_injury=None,
                    )
                    cand_spreads: dict[Any, float] = {"no_inj": float(base_fl.fair_home_spread)}
                    cand_totals: dict[Any, float] = {"no_inj": float(base_fl.fair_total)}

                    for ck in GRID_KEYS:
                        ch, ca = cand_team_sums[ck]
                        c_center = lg_inj_center_by_cand[ck]
                        if c_center is not None:
                            center_samples[ck].append(c_center)
                        fl = calculate_nba_fair_line(
                            hs,
                            as_,
                            home_injury_impact=ch,
                            away_injury_impact=ca,
                            is_neutral=ginfo["is_neutral"],
                            league_avg_rtg=lg_avg_rtg,
                            league_avg_pace=lg_avg_pace,
                            league_avg_game_injury=c_center,
                        )
                        cand_spreads[ck] = float(fl.fair_home_spread)
                        cand_totals[ck] = float(fl.fair_total)

                    diff_sp = abs(float(prod_fl.fair_home_spread) - cand_spreads[CURR_KEY])
                    diff_tot = abs(float(prod_fl.fair_total) - cand_totals[CURR_KEY])
                    if diff_sp > parity_spread_max_diff:
                        parity_spread_max_diff = diff_sp
                    if diff_tot > parity_total_max_diff:
                        parity_total_max_diff = diff_tot
                    parity_checked += 1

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
                            "spreads": cand_spreads,
                            "totals": cand_totals,
                        }
                    )

            # Commit cur_date's team injury sums into strictly prior state for future dates (> cur_date)
            for ck in GRID_KEYS:
                last_team_inj_by_cand[ck].update(pending_team_inj_by_cand[ck])

            # Advance cumulative player & team box history with cur_date's completed games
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
            "played_players_matched": played_matched,
            "played_players_total": len(played_pids),
            "played_players_match_rate": round(played_matched / max(1, len(played_pids)), 6),
            "played_players_unmatched": sorted(played_unmatched),
            "pretipoff_played_inj_rows_matched": played_inj_rows_matched,
            "pretipoff_played_inj_rows_total": played_inj_rows_total,
            "pretipoff_played_inj_rows_match_rate": round(
                played_inj_rows_matched / max(1, played_inj_rows_total), 6
            ),
        }

    # Parity assertions
    print(f"=== PARITY CHECK (production estimate_nba_injury_impact + calculate_nba_fair_line at {CURR_KEY}) ===")
    print(
        f"  Games checked: {parity_checked} | spread_max_abs_diff: {parity_spread_max_diff:.6f} "
        f"| total_max_abs_diff: {parity_total_max_diff:.6f}"
    )
    assert parity_spread_max_diff < 1e-6, f"Spread parity mismatch: {parity_spread_max_diff}"
    assert parity_total_max_diff < 1e-6, f"Total parity mismatch: {parity_total_max_diff}"

    season_labels = [lbl for _, lbl in SEASONS]
    cand_keys_all: list[Any] = ["no_inj"] + list(GRID_KEYS)

    def _summarize_target(
        target_name: str,
        subset: list[dict[str, Any]],
        pred_field: str,
        target_fn,
    ) -> dict[str, Any]:
        print(f"\n================ TARGET: {target_name} (n={len(subset)}) ================")
        dates_all = [r["date"] for r in subset]
        y_all = np.array([target_fn(r) for r in subset], dtype=np.float64)
        err_curr_all = np.abs(np.array([r[pred_field][CURR_KEY] for r in subset], dtype=np.float64) - y_all)
        base_mae = float(np.mean(err_curr_all))
        print(f"Current production {CURR_KEY}: MAE = {base_mae:.4f}")

        by_s_idx = {s: [i for i, r in enumerate(subset) if r["season"] == s] for s in season_labels}
        per_season_base: dict[str, dict[str, Any]] = {}
        for s in season_labels:
            idxs = by_s_idx[s]
            s_mae = float(np.mean(err_curr_all[idxs])) if idxs else 0.0
            per_season_base[s] = {"n": len(idxs), "current_mae": round(s_mae, 4)}
            print(f"  {s} (n={len(idxs)}): current MAE = {s_mae:.4f}")

        rows_out = []
        for ck in cand_keys_all:
            err_c = np.abs(np.array([r[pred_field][ck] for r in subset], dtype=np.float64) - y_all)
            mae_c = float(np.mean(err_c))
            d_all, lo_all, hi_all = _paired_block_bootstrap_ci(dates_all, err_c, err_curr_all)
            s_deltas: dict[str, tuple[float, float, float]] = {}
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
        json_rows = []
        for ck, mae_c, d_all, lo_all, hi_all, s_deltas in rows_out:
            sig = "*" if (hi_all < 0.0 or lo_all > 0.0) else " "
            lbl = "no_inj (0.0)" if ck == "no_inj" else _key_str(ck)
            if ck == CURR_KEY:
                lbl += " [CURR]"
            s_str = " | ".join(
                f"{s_deltas[s][0]:+6.4f}{'!' if s_deltas[s][0] > 0 else ' '}     " for s in season_labels
            )
            print(f"{lbl:24s} | {mae_c:7.4f} | {d_all:+7.4f} [{lo_all:+.4f},{hi_all:+.4f}]{sig} | {s_str}")
            json_rows.append(
                {
                    "candidate": _key_str(ck),
                    "mae": round(mae_c, 4),
                    "dmae": round(d_all, 4),
                    "ci_95": [round(lo_all, 4), round(hi_all, 4)],
                    "significant": bool(hi_all < 0.0 or lo_all > 0.0),
                    "by_season": {
                        s: {
                            "dmae": round(s_deltas[s][0], 4),
                            "ci_95": [round(s_deltas[s][1], 4), round(s_deltas[s][2], 4)],
                        }
                        for s in season_labels
                    },
                }
            )
        return {
            "target": target_name,
            "n": len(subset),
            "current_mae": round(base_mae, 4),
            "per_season_base": per_season_base,
            "candidates": json_rows,
        }

    # 1. Full-grid Spread targets
    sub_sp_pub = [r for r in all_records if r["espn_close"] is not None]
    sub_sp_an = [r for r in all_records if r["an_close"] is not None]
    res_sp_pub = _summarize_target(
        "Closing Spread — Public (The Odds API consensus / DK)", sub_sp_pub, "spreads", lambda r: float(r["espn_close"])
    )
    res_sp_an = (
        _summarize_target(
            "Closing Spread — Local Action Network consensus", sub_sp_an, "spreads", lambda r: float(r["an_close"])
        )
        if sub_sp_an
        else None
    )
    res_margin = _summarize_target(
        "Final Margin (actual_home_margin = -fair_home_spread)",
        sub_sp_pub,
        "spreads",
        lambda r: -float(r["actual_home_margin"]),
    )

    # 2. Full-grid Total targets (centered 0.40 injury drag with dynamic causal league_avg_game_injury)
    sub_tot_pub = [r for r in all_records if r["espn_close_total"] is not None]
    sub_tot_an = [r for r in all_records if r["an_close_total"] is not None]
    res_tot_pub = _summarize_target(
        "Closing Total — Public (The Odds API consensus / DK)",
        sub_tot_pub,
        "totals",
        lambda r: float(r["espn_close_total"]),
    )
    res_tot_an = (
        _summarize_target(
            "Closing Total — Local Action Network consensus",
            sub_tot_an,
            "totals",
            lambda r: float(r["an_close_total"]),
        )
        if sub_tot_an
        else None
    )
    res_tot_actual = _summarize_target(
        "Actual Final Total (home_score + away_score)",
        sub_tot_pub,
        "totals",
        lambda r: float(r["actual_total"]),
    )

    # 3. STRICT NESTED WALK-FORWARD SELECTION (train strictly on seasons < S, test strictly OOS on S in {2025-26, 2026-27})
    print("\n================ STRICT NESTED WALK-FORWARD SELECTION (OOS: 2025-26 & 2026-27) ================")
    nested_schemes: list[tuple[str, list[tuple[float, float, float]]]] = [
        ("unconstrained_27grid", list(GRID_KEYS)),
        ("q_fixed_042_9grid", [ck for ck in GRID_KEYS if ck[2] == 0.42]),
        ("fixed_075_015_042", [(0.75, 0.15, 0.42)]),
    ]
    eval_targets: list[tuple[str, str, list[dict[str, Any]], Any]] = [
        ("spread_close_pub", "spreads", sub_sp_pub, lambda r: float(r["espn_close"])),
        ("spread_close_an", "spreads", sub_sp_an, lambda r: float(r["an_close"])),
        ("final_margin", "spreads", sub_sp_pub, lambda r: -float(r["actual_home_margin"])),
        ("total_close_pub", "totals", sub_tot_pub, lambda r: float(r["espn_close_total"])),
        ("total_close_an", "totals", sub_tot_an, lambda r: float(r["an_close_total"])),
        ("actual_final_total", "totals", sub_tot_pub, lambda r: float(r["actual_total"])),
    ]

    nested_out: dict[str, Any] = {}
    test_seasons = ["2025-26", "2026-27"]
    for scheme_name, pool_keys in nested_schemes:
        selected_by_season: dict[str, tuple[float, float, float]] = {}
        train_info: dict[str, Any] = {}
        for s_idx_pos, test_s in enumerate(test_seasons):
            prior_seasons = season_labels[: s_idx_pos + 1]  # ["2024-25"] for 2025-26; ["2024-25","2025-26"] for 2026-27
            train_recs = [r for r in sub_sp_pub if r["season"] in prior_seasons]
            y_tr = np.array([float(r["espn_close"]) for r in train_recs], dtype=np.float64)
            best_ck = min(
                pool_keys,
                key=lambda ck: float(
                    np.mean(np.abs(np.array([r["spreads"][ck] for r in train_recs], dtype=np.float64) - y_tr))
                ),
            )
            best_tr_mae = float(
                np.mean(np.abs(np.array([r["spreads"][best_ck] for r in train_recs], dtype=np.float64) - y_tr))
            )
            selected_by_season[test_s] = best_ck
            train_info[test_s] = {
                "train_seasons": prior_seasons,
                "train_n": len(train_recs),
                "selected_candidate": _key_str(best_ck),
                "train_spread_close_pub_mae": round(best_tr_mae, 4),
            }

        print(f"\n--- Nested Scheme: {scheme_name} ---")
        for ts in test_seasons:
            ti = train_info[ts]
            print(
                f"  Test {ts}: trained on {ti['train_seasons']} (n={ti['train_n']}) -> selected {ti['selected_candidate']} "
                f"(train MAE={ti['train_spread_close_pub_mae']:.4f})"
            )

        scheme_metrics: dict[str, Any] = {}
        for tkey, pred_field, sub_all, tfn in eval_targets:
            oos_recs = [r for r in sub_all if r["season"] in test_seasons]
            if not oos_recs:
                continue
            dates_oos = [r["date"] for r in oos_recs]
            y_oos = np.array([tfn(r) for r in oos_recs], dtype=np.float64)
            err_sel = np.abs(
                np.array([r[pred_field][selected_by_season[r["season"]]] for r in oos_recs], dtype=np.float64) - y_oos
            )
            err_cur = np.abs(np.array([r[pred_field][CURR_KEY] for r in oos_recs], dtype=np.float64) - y_oos)
            d_all, lo_all, hi_all = _paired_block_bootstrap_ci(dates_oos, err_sel, err_cur)
            sig = "*" if (hi_all < 0.0 or lo_all > 0.0) else " "

            per_s_out: dict[str, Any] = {}
            per_s_strs = []
            for ts in test_seasons:
                idxs = [i for i, r in enumerate(oos_recs) if r["season"] == ts]
                ds, los, his = _paired_block_bootstrap_ci(
                    [dates_oos[i] for i in idxs], err_sel[idxs], err_cur[idxs]
                )
                per_s_out[ts] = {
                    "n": len(idxs),
                    "selected": _key_str(selected_by_season[ts]),
                    "mae": round(float(np.mean(err_sel[idxs])), 4),
                    "current_mae": round(float(np.mean(err_cur[idxs])), 4),
                    "dmae": round(ds, 4),
                    "ci_95": [round(los, 4), round(his, 4)],
                    "significant": bool(his < 0.0 or los > 0.0),
                }
                per_s_strs.append(f"{ts}:{ds:+.4f} [{los:+.4f},{his:+.4f}]")

            print(
                f"  {tkey:18s} (n={len(oos_recs):4d}): MAE={float(np.mean(err_sel)):7.4f} (curr={float(np.mean(err_cur)):7.4f}) "
                f"dMAE={d_all:+.4f} [{lo_all:+.4f},{hi_all:+.4f}]{sig} | " + " | ".join(per_s_strs)
            )
            scheme_metrics[tkey] = {
                "n": len(oos_recs),
                "mae": round(float(np.mean(err_sel)), 4),
                "current_mae": round(float(np.mean(err_cur)), 4),
                "dmae": round(d_all, 4),
                "ci_95": [round(lo_all, 4), round(hi_all, 4)],
                "significant": bool(hi_all < 0.0 or lo_all > 0.0),
                "by_season": per_s_out,
            }

        nested_out[scheme_name] = {
            "selection": train_info,
            "metrics": scheme_metrics,
        }

    # 4. Diagnostics: paired (1.00 vs 0.75) and scale-confounding / pure-shape check
    print(f"\n================ DIAGNOSTIC: 1.00 vs 0.75 & SCALE CONFOUNDING (n={len(sub_sp_pub)}) ================")
    dates_all = [r["date"] for r in sub_sp_pub]
    seasons_arr = np.array([r["season"] for r in sub_sp_pub])
    base_arr = np.array([r["spreads"]["no_inj"] for r in sub_sp_pub], dtype=np.float64)
    y_close = np.array([float(r["espn_close"]) for r in sub_sp_pub], dtype=np.float64)
    y_margin = np.array([-float(r["actual_home_margin"]) for r in sub_sp_pub], dtype=np.float64)

    def _adj_arr(ck: Any) -> np.ndarray:
        return np.array([r["spreads"][ck] for r in sub_sp_pub], dtype=np.float64) - base_arr

    paired_diag: list[dict[str, Any]] = []
    print("1) Direct paired comparison: w_season=1.00 vs w_season=0.75")
    for k1, k0 in [((1.00, 0.15, 0.42), (0.75, 0.15, 0.42)), ((1.00, 0.25, 0.42), (0.75, 0.25, 0.42))]:
        for tname, y_t in [("ClosePub", y_close), ("Margin", y_margin)]:
            e1 = np.abs((base_arr + _adj_arr(k1)) - y_t)
            e0 = np.abs((base_arr + _adj_arr(k0)) - y_t)
            d, lo, hi = _paired_block_bootstrap_ci(dates_all, e1, e0)
            sig = "*" if (hi < 0.0 or lo > 0.0) else " "
            by_s = {s: round(float(np.mean((e1 - e0)[seasons_arr == s])), 4) for s in season_labels}
            s_parts = " | ".join(f"{s}:{by_s[s]:+.4f}" for s in season_labels)
            print(f"  {tname:8s} {k1} vs {k0}: dMAE={d:+.4f} [{lo:+.4f},{hi:+.4f}]{sig} | {s_parts}")
            paired_diag.append(
                {
                    "target": tname,
                    "cand": _key_str(k1),
                    "ref": _key_str(k0),
                    "dmae": round(d, 4),
                    "ci_95": [round(lo, 4), round(hi, 4)],
                    "significant": bool(hi < 0.0 or lo > 0.0),
                    "by_season": by_s,
                }
            )

    print("\n2) Mean |injury_adj|, mean dynamic total center, & pure-shape check vs scaled CURR_KEY")
    a_curr = _adj_arr(CURR_KEY)
    shape_diag: list[dict[str, Any]] = []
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
        avg_ctr = float(np.mean(center_samples[ck])) if center_samples[ck] else 0.0
        print(
            f"  {_key_str(ck):18s} vs CURR*{ratio:.3f} (avg_tot_center={avg_ctr:.3f}) | "
            f"Close dMAE={dc:+.4f} [{loc:+.4f},{hic:+.4f}]{sc_sig} | "
            f"Margin dMAE={dm:+.4f} [{lom:+.4f},{him:+.4f}]{sm_sig}"
        )
        shape_diag.append(
            {
                "candidate": _key_str(ck),
                "mean_abs_adj": round(float(np.mean(np.abs(a))), 4),
                "scale_ratio_vs_curr": round(ratio, 4),
                "mean_dynamic_total_center": round(avg_ctr, 3),
                "pure_shape_close_dmae": round(dc, 4),
                "pure_shape_close_ci_95": [round(loc, 4), round(hic, 4)],
                "pure_shape_margin_dmae": round(dm, 4),
                "pure_shape_margin_ci_95": [round(lom, 4), round(him, 4)],
            }
        )

    avg_center_curr = round(float(np.mean(center_samples[CURR_KEY])), 3) if center_samples[CURR_KEY] else 0.0
    center_distributions = {
        _key_str(ck_d): {
            "clamped_1_0_to_2_4_per_day": _dist_summary(day_center_clamped[ck_d]),
            "raw_unclamped_per_day": _dist_summary(day_center_raw[ck_d]),
        }
        for ck_d in (CURR_KEY, (0.75, 0.15, 0.42), (1.00, 0.15, 0.42))
    }
    print(f"\n=== CENTER DISTRIBUTION ({label}) ===")
    print(
        f"  active rows kept={kept_active_rows_total} | excluded={excluded_active_rows_total} "
        f"({100.0 * excluded_active_rows_total / max(1, kept_active_rows_total + excluded_active_rows_total):.1f}%)"
    )
    for k_lbl, dists in center_distributions.items():
        c_d = dists["clamped_1_0_to_2_4_per_day"]
        r_d = dists["raw_unclamped_per_day"]
        print(
            f"  {k_lbl:18s} | clamped[1.0,2.4]: p10={c_d['p10']:.3f} p50={c_d['p50']:.3f} p90={c_d['p90']:.3f} (mean={c_d['mean']:.3f}) "
            f"| raw: p10={r_d['p10']:.3f} p50={r_d['p50']:.3f} p90={r_d['p90']:.3f} (mean={r_d['mean']:.3f})"
        )

    return {
        "label": label,
        "exclude_reason_tokens": list(exclude_reason_tokens),
        "active_rows_kept": kept_active_rows_total,
        "active_rows_excluded": excluded_active_rows_total,
        "parity_check": {
            "games_checked": parity_checked,
            "spread_max_abs_diff": round(parity_spread_max_diff, 6),
            "total_max_abs_diff": round(parity_total_max_diff, 6),
        },
        "mean_dynamic_total_center_current": avg_center_curr,
        "center_distributions": center_distributions,
        "match_stats": match_stats,
        "nested_walkforward": nested_out,
        "full_grid_spreads": {
            "close_public": res_sp_pub,
            "close_action_network": res_sp_an,
            "final_margin": res_margin,
        },
        "full_grid_totals": {
            "close_public": res_tot_pub,
            "close_action_network": res_tot_an,
            "actual_final_total": res_tot_actual,
        },
        "diagnostics": {
            "paired_100_vs_075": paired_diag,
            "pure_shape_vs_scaled_curr": shape_diag,
        },
    }


def run_audit(write_json: bool = True) -> dict[str, Any]:
    print("############################################################################")
    print("# PASS 1: FULL OFFICIAL NBA INJURY REPORTS (UNFILTERED)")
    print("############################################################################")
    full_pass = _run_pass(exclude_reason_tokens=(), label="full_official_report", verbose=True)

    print("\n############################################################################")
    print("# PASS 2: SENSITIVITY (EXCLUDING G League / Two-Way / Not With Team / League Suspension)")
    print("############################################################################")
    sens_pass = _run_pass(
        exclude_reason_tokens=SENSITIVITY_EXCLUDE_REASON_TOKENS,
        label="excl_gleague_twoway_nwt_susp",
        verbose=True,
    )

    results = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "current_production_weights": {"w_season": 0.55, "w_l10": 0.45, "ramp_lo": 0.25, "ramp_hi": 0.85, "q_mult": 0.42},
            "data_sources": {
                "boxscores": "sportsdataverse/sportsdataverse-data (CC-BY-4.0)",
                "official_injury_reports_and_public_lines": "llimllib/nba_data (public Parquet, no LICENSE file in repo; parsed from official ak-static.cms.nba.com PDFs; public closing lines from The Odds API consensus / DraftKings)",
                "local_crosscheck": "Action Network consensus local cache (NOT committed to repo)",
            },
            "status_mapping": STATUS_MAPPING_DOC,
            "ramp_lo_scope": RAMP_LO_SCOPE_DOC,
            "timing_caveat": "Audit uses latest official NBA PDF snapshot with report_time < tipoff_utc; production reads ESPN notes hours before tipoff, so realized production gains are directionally consistent but slightly smaller.",
            "parity_check": full_pass["parity_check"],
            "mean_dynamic_total_center_current": full_pass["mean_dynamic_total_center_current"],
            "center_distributions_unfiltered": full_pass["center_distributions"],
            "center_distributions_sensitivity_filtered": sens_pass["center_distributions"],
            "match_stats": full_pass["match_stats"],
        },
        "nested_walkforward": full_pass["nested_walkforward"],
        "full_grid_spreads": full_pass["full_grid_spreads"],
        "full_grid_totals": full_pass["full_grid_totals"],
        "diagnostics": full_pass["diagnostics"],
        "sensitivity_excl_gleague_twoway_nwt_susp": {
            "exclude_reason_tokens": sens_pass["exclude_reason_tokens"],
            "active_rows_kept": sens_pass["active_rows_kept"],
            "active_rows_excluded": sens_pass["active_rows_excluded"],
            "parity_check": sens_pass["parity_check"],
            "center_distributions": sens_pass["center_distributions"],
            "nested_walkforward": sens_pass["nested_walkforward"],
            "full_grid_spreads": sens_pass["full_grid_spreads"],
            "full_grid_totals": sens_pass["full_grid_totals"],
            "diagnostics": sens_pass["diagnostics"],
        },
    }

    if write_json:
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote results JSON: {OUT_JSON}")

    return results


if __name__ == "__main__":
    run_audit()
