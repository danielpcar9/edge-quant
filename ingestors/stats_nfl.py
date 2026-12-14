"""NFL daily batch stats ingestor using nflverse 2026 PBP parquet (with nfl_data_py fallback)."""

from __future__ import annotations

import io
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import polars as pl
from curl_cffi import requests as cffi_requests

from config.settings import settings
from db.database import db_session
from engine.ridge_ratings import (
    nfl_franchise_key,
    nfl_preseason_prior,
    nfl_total_team_ratings,
    solve_nfl_bayesian_epa,
    solve_nfl_points_ratings,
)
from ingestors.team_names import normalize_team_name

logger = logging.getLogger(__name__)

NFLVERSE_PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.parquet"
NFLVERSE_GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"


def current_nfl_season(now: datetime | None = None) -> int:
    """Return the active NFL season year (Sept-Feb belongs to the Sept start year)."""
    dt = now or datetime.now(timezone.utc)
    return dt.year if dt.month >= 9 else dt.year - 1


def nfl_next_game_rest_map(schedules_df: pd.DataFrame | None, now: datetime | None = None) -> dict[str, int]:
    """
    nflverse home_rest / away_rest of each team's next game (today included). `gameday` is an ET calendar date, so
    'today' is the ET date, never the runner's UTC date: after 00:00 UTC (7 PM ET) a UTC 'today' already skipped
    SNF/MNF and loaded next week's rest for those teams.
    """
    rest_map: dict[str, int] = {}
    if schedules_df is None or schedules_df.empty or "gameday" not in schedules_df.columns:
        return rest_map
    sched = schedules_df.copy()
    sched["gameday_dt"] = pd.to_datetime(sched["gameday"], errors="coerce")
    ref = now or datetime.now(timezone.utc)
    today = pd.Timestamp(ref.astimezone(ZoneInfo("America/New_York")).date())
    upcoming = sched[sched["gameday_dt"] >= today].sort_values("gameday_dt")
    for _, row in upcoming.iterrows():
        home = str(row.get("home_team", ""))
        away = str(row.get("away_team", ""))
        if home and home not in rest_map and pd.notna(row.get("home_rest")):
            rest_map[home] = int(row["home_rest"])
        if away and away not in rest_map and pd.notna(row.get("away_rest")):
            rest_map[away] = int(row["away_rest"])
    return rest_map


def compute_nfl_team_metrics(
    pbp_df: pd.DataFrame | pl.DataFrame,
    schedules_df: pd.DataFrame | None = None,
    recent_games: int = settings.nfl_recent_games,
    recent_weight: float = settings.nfl_recent_weight,
    season_weight: float = settings.nfl_season_weight,
) -> list[dict[str, Any]]:
    """Compute weighted NFL EPA/play (60% last 4 games, 40% season) and success rate."""
    if pbp_df is None:
        return []

    if isinstance(pbp_df, pl.DataFrame):
        if pbp_df.is_empty():
            return []
        lf = pbp_df
    else:
        if pbp_df.empty:
            return []
        required_cols = {"posteam", "defteam", "epa", "play_type", "game_id", "week"}
        missing = required_cols - set(pbp_df.columns)
        if missing:
            raise ValueError(f"Missing required PBP columns: {sorted(missing)}")
        cols = list(required_cols | ({"success", "game_date"} & set(pbp_df.columns)))
        lf = pl.from_pandas(pbp_df[cols])

    plays = lf.filter(
        pl.col("play_type").is_in(["pass", "run"])
        & pl.col("epa").is_not_null()
        & pl.col("posteam").is_not_null()
        & pl.col("defteam").is_not_null()
    )

    if "success" not in plays.columns:
        plays = plays.with_columns((pl.col("epa") > 0).cast(pl.Float64).alias("success"))
    else:
        plays = plays.with_columns(pl.col("success").cast(pl.Float64))

    off_games = (
        plays.group_by(["posteam", "game_id", "week"])
        .agg(
            pl.col("epa").mean().alias("off_epa"),
            pl.col("success").mean().alias("off_sr"),
            pl.len().alias("plays_count"),
        )
        .sort(["posteam", "week", "game_id"])
    )

    def_games = (
        plays.group_by(["defteam", "game_id", "week"])
        .agg(
            pl.col("epa").mean().alias("def_epa"),
            pl.col("success").mean().alias("def_sr"),
        )
        .sort(["defteam", "week", "game_id"])
    )

    rest_map = nfl_next_game_rest_map(schedules_df)

    teams = sorted(
        set(off_games["posteam"].unique().to_list())
        | set(def_games["defteam"].unique().to_list())
    )

    # Opponent-adjusted Bayesian Ridge EPA (controls for Strength of Schedule!)
    matchup_games = (
        plays.group_by(["posteam", "defteam", "game_id", "week"])
        .agg(pl.col("epa").mean().alias("epa"))
        .sort(["week", "game_id"])
    )
    max_week = int(matchup_games["week"].max()) if matchup_games.height > 0 else 1
    ridge_inputs = [
        {
            "off_team": str(r["posteam"]),
            "def_team": str(r["defteam"]),
            "epa": float(r["epa"]),
            "weight": 2.0 if int(r["week"]) > max_week - recent_games else 1.0,
        }
        for r in matchup_games.to_dicts()
    ]
    # Only apply schedule-adjusted Ridge when we have a real multi-team league (>= 4 teams)
    # Mild alpha=1.0 prevents double-shrinkage on top of fair_line.py's NFL_EPA_SHRINKAGE
    ridge_epa = solve_nfl_bayesian_epa(ridge_inputs, alpha=1.0) if len(teams) >= 4 else {}

    now_iso = datetime.now(timezone.utc).isoformat()
    records: list[dict[str, Any]] = []

    for abbr in teams:
        t_off = off_games.filter(pl.col("posteam") == abbr)
        t_def = def_games.filter(pl.col("defteam") == abbr)
        if t_off.height == 0 or t_def.height == 0:
            continue

        season_off_epa = float(t_off["off_epa"].mean())
        recent_off_epa = float(t_off.tail(recent_games)["off_epa"].mean())
        raw_weighted_off = recent_weight * recent_off_epa + season_weight * season_off_epa

        season_def_epa = float(t_def["def_epa"].mean())
        recent_def_epa = float(t_def.tail(recent_games)["def_epa"].mean())
        raw_weighted_def = recent_weight * recent_def_epa + season_weight * season_def_epa

        if abbr in ridge_epa:
            sos_off, sos_def = ridge_epa[abbr]
            # Blend 65% opponent-adjusted Bayesian Ridge + 35% raw weighted form for smooth SOS correction
            weighted_off_epa = 0.65 * sos_off + 0.35 * raw_weighted_off
            weighted_def_epa = 0.65 * sos_def + 0.35 * raw_weighted_def
        else:
            weighted_off_epa = raw_weighted_off
            weighted_def_epa = raw_weighted_def

        season_sr = float(t_off["off_sr"].mean())
        recent_sr = float(t_off.tail(recent_games)["off_sr"].mean())
        weighted_sr = recent_weight * recent_sr + season_weight * season_sr

        avg_plays = float(t_off["plays_count"].mean())
        net_epa = weighted_off_epa - weighted_def_epa

        records.append(
            {
                "sport": "NFL",
                "team": normalize_team_name("NFL", abbr),
                "updated_at": now_iso,
                "off_metric": round(weighted_off_epa, 4),
                "def_metric": round(weighted_def_epa, 4),
                "net_metric": round(net_epa, 4),
                "success_rate": round(weighted_sr, 4),
                "pace_or_tempo": round(avg_plays, 2),
                "rest_days": rest_map.get(abbr, 7),
                "injury_flag": 0,
            }
        )

    return records


def _nfl_game_epa_sums(pbp_df: pd.DataFrame | pl.DataFrame | None) -> dict[tuple[str, str], float]:
    """Per (game_id, offense franchise) sum of pass/run EPA from nflverse play-by-play (points scale)."""
    if pbp_df is None:
        return {}
    lf = pbp_df if isinstance(pbp_df, pl.DataFrame) else pl.from_pandas(pbp_df)
    if lf.is_empty() or not {"game_id", "posteam", "epa", "play_type"}.issubset(set(lf.columns)):
        return {}
    plays = lf.filter(
        pl.col("play_type").is_in(["pass", "run"]) & pl.col("epa").is_not_null() & pl.col("posteam").is_not_null()
    )
    return {
        (str(r["game_id"]), nfl_franchise_key(r["posteam"])): float(r["epa_sum"])
        for r in plays.group_by(["game_id", "posteam"]).agg(pl.col("epa").sum().alias("epa_sum")).to_dicts()
    }


def _nfl_schedule_rows(schedules_df: pd.DataFrame, season: int) -> list[dict[str, Any]]:
    sub = schedules_df[schedules_df["season"] == season]
    rows: list[dict[str, Any]] = []
    for r in sub.to_dict("records"):
        hs, as_ = r.get("home_score"), r.get("away_score")
        completed = hs is not None and as_ is not None and pd.notna(hs) and pd.notna(as_)
        spread = r.get("spread_line")
        rows.append(
            {
                "game_id": str(r.get("game_id") or ""),
                "week": r.get("week"),
                "home_team": nfl_franchise_key(r.get("home_team")),
                "away_team": nfl_franchise_key(r.get("away_team")),
                "home_score": float(hs) if completed else None,
                "away_score": float(as_) if completed else None,
                "spread_line": float(spread) if spread is not None and pd.notna(spread) else None,
                "is_neutral": str(r.get("location") or "Home").strip().lower() == "neutral",
                "completed": completed,
            }
        )
    return rows


def compute_nfl_points_ratings(
    schedules_df: pd.DataFrame | None,
    pbp_df: pd.DataFrame | pl.DataFrame | None,
    target_season: int,
) -> dict[str, float]:
    """
    Opponent-adjusted NFL spread power ratings in points (nested-OOS validated, see engine/ridge_ratings.py):
    ridge on target-season results (0.5 margin + 0.5 * 1.2 * offensive EPA-sum differential, half-life 16 weeks)
    shrunk toward a preseason prior = 0.9 x previous-season rating (50% margin ridge, 50% closing-spread ridge).
    Week 1 (no completed games yet) returns the pure preseason prior. Returns {team_name: rating}, {} on failure.
    """
    if schedules_df is None or schedules_df.empty:
        return {}
    if not {"season", "week", "home_team", "away_team", "home_score", "away_score"}.issubset(schedules_df.columns):
        return {}
    try:
        prev_rows = [r for r in _nfl_schedule_rows(schedules_df, target_season - 1) if r["completed"]]
        cur_rows = [r for r in _nfl_schedule_rows(schedules_df, target_season) if r["completed"]]
        epa = _nfl_game_epa_sums(pbp_df)
        for r in cur_rows:
            r["home_epa_sum"] = epa.get((r["game_id"], r["home_team"]))
            r["away_epa_sum"] = epa.get((r["game_id"], r["away_team"]))
        prior = nfl_preseason_prior(prev_rows)
        if not cur_rows and not prior:
            return {}
        target_week = max((int(r["week"]) for r in cur_rows), default=0) + 1
        ratings = solve_nfl_points_ratings(cur_rows, prior, target_week=target_week)
    except Exception as exc:  # pragma: no cover - defensive: legacy EPA spread formula takes over
        logger.warning("NFL points ridge failed (falling back to EPA spread formula): %s", exc)
        return {}
    out: dict[str, float] = {}
    for abbr, val in ratings.items():
        name = normalize_team_name("NFL", abbr)
        if name:
            out[name] = round(float(val), 3)
    return out


def _nfl_game_epa_split(pbp_df: pd.DataFrame | pl.DataFrame | None) -> dict[tuple[str, str], dict[str, float]]:
    """Per (game_id, offense franchise) sums of pass-play and run-play EPA from nflverse play-by-play."""
    if pbp_df is None:
        return {}
    lf = pbp_df if isinstance(pbp_df, pl.DataFrame) else pl.from_pandas(pbp_df)
    if lf.is_empty() or not {"game_id", "posteam", "epa", "play_type"}.issubset(set(lf.columns)):
        return {}
    plays = lf.filter(
        pl.col("play_type").is_in(["pass", "run"]) & pl.col("epa").is_not_null() & pl.col("posteam").is_not_null()
    )
    out: dict[tuple[str, str], dict[str, float]] = {}
    for r in plays.group_by(["game_id", "posteam", "play_type"]).agg(pl.col("epa").sum().alias("s")).to_dicts():
        out.setdefault((str(r["game_id"]), nfl_franchise_key(r["posteam"])), {})[str(r["play_type"])] = float(r["s"])
    return out


# Previous-season pass/run EPA splits are frozen: cache them per process (one ~20 MB download per season)
_PREV_SEASON_EPA_SPLIT_CACHE: dict[int, dict[tuple[str, str], dict[str, float]]] = {}


def _fetch_nflverse_epa_split(season: int) -> dict[tuple[str, str], dict[str, float]]:
    if season in _PREV_SEASON_EPA_SPLIT_CACHE:
        return _PREV_SEASON_EPA_SPLIT_CACHE[season]
    try:
        resp = cffi_requests.get(NFLVERSE_PBP_URL.format(season=season), impersonate="chrome", timeout=45)
        if resp.status_code != 200:
            logger.warning("nflverse PBP parquet HTTP %s for season %s (totals prior)", resp.status_code, season)
            return {}
        df = pl.read_parquet(io.BytesIO(resp.content), columns=["game_id", "posteam", "epa", "play_type"])
    except Exception as exc:
        logger.warning("nflverse PBP download failed for season %s (totals prior): %s", season, exc)
        return {}
    split = _nfl_game_epa_split(df)
    if split:
        _PREV_SEASON_EPA_SPLIT_CACHE[season] = split
    return split


def compute_nfl_total_ratings(
    schedules_df: pd.DataFrame | None,
    pbp_df: pd.DataFrame | pl.DataFrame | None,
    target_season: int,
    prev_epa_split: dict[tuple[str, str], dict[str, float]] | None = None,
) -> tuple[dict[str, tuple[float, float]], float] | None:
    """
    NFL totals ratings in points (nested-OOS validated, engine/ridge_ratings.py:nfl_total_team_ratings): ridge on
    points scored + pass EPA + rush EPA per (game, offense), half-life 16 weeks, shrunk toward 0.9 x the previous
    season's ratings. Returns ({team_name: (total_off_rating, total_def_rating)}, hfa_term) or None on failure
    (the legacy EPA totals formula then takes over).
    """
    if schedules_df is None or schedules_df.empty:
        return None
    if not {"season", "week", "home_team", "away_team", "home_score", "away_score"}.issubset(schedules_df.columns):
        return None
    try:
        split = _nfl_game_epa_split(pbp_df)
        if prev_epa_split is None:
            prev_ids = {r["game_id"] for r in _nfl_schedule_rows(schedules_df, target_season - 1)}
            has_prev = any(k[0] in prev_ids for k in split)
            prev_epa_split = split if has_prev else _fetch_nflverse_epa_split(target_season - 1)

        def _rows(season: int, sp: dict[tuple[str, str], dict[str, float]]) -> list[dict[str, Any]]:
            rows = [r for r in _nfl_schedule_rows(schedules_df, season) if r["completed"]]
            for r in rows:
                h = sp.get((r["game_id"], r["home_team"]), {})
                a = sp.get((r["game_id"], r["away_team"]), {})
                r["home_pass_epa"], r["home_rush_epa"] = h.get("pass"), h.get("run")
                r["away_pass_epa"], r["away_rush_epa"] = a.get("pass"), a.get("run")
            return rows

        cur_rows = _rows(target_season, split)
        prev_rows = _rows(target_season - 1, prev_epa_split or {})
        if not cur_rows and not prev_rows:
            return None
        target_week = max((int(r["week"]) for r in cur_rows), default=0) + 1
        res = nfl_total_team_ratings(cur_rows, prev_rows, target_week=target_week)
    except Exception as exc:  # pragma: no cover - defensive: legacy EPA totals formula takes over
        logger.warning("NFL totals ridge failed (falling back to EPA totals formula): %s", exc)
        return None
    if res is None:
        return None
    ratings, hfa_term = res
    out: dict[str, tuple[float, float]] = {}
    for abbr, val in ratings.items():
        name = normalize_team_name("NFL", abbr)
        if name:
            out[name] = val
    return out, hfa_term


def compute_nfl_half_profiles(pbp_df: pd.DataFrame | pl.DataFrame) -> list[dict[str, Any]]:
    """
    Derive team-level 1H EPA, Q1-Q4 scoring shares, TD/FG drive mix, and first-score rate
    directly from nflverse play-by-play data (shrunk cleanly toward NFL empirical priors).
    """
    if pbp_df is None:
        return []
    lf = pbp_df if isinstance(pbp_df, pl.DataFrame) else pl.from_pandas(pbp_df)
    if lf.is_empty():
        return []

    cols_set = set(lf.columns)
    if not {"posteam", "defteam", "epa", "play_type", "game_id"}.issubset(cols_set):
        return []

    has_qtr = "qtr" in cols_set
    now_iso = datetime.now(timezone.utc).isoformat()

    # 1. Real 1H offensive & defensive EPA/play (qtr in 1, 2)
    off_1h_map: dict[str, tuple[float, float]] = {}
    def_1h_map: dict[str, float] = {}
    if has_qtr:
        plays_1h = lf.filter(
            pl.col("play_type").is_in(["pass", "run"])
            & pl.col("epa").is_not_null()
            & pl.col("posteam").is_not_null()
            & pl.col("defteam").is_not_null()
            & pl.col("qtr").is_not_null()
            & pl.col("qtr").cast(pl.Int64).is_in([1, 2])
        )
        if plays_1h.height > 0:
            g_off = (
                plays_1h.group_by(["posteam", "game_id"])
                .agg(pl.col("epa").mean().alias("epa_1h"), pl.len().alias("plays_1h"))
                .group_by("posteam")
                .agg(pl.col("epa_1h").mean().alias("off_1h"), pl.col("plays_1h").mean().alias("pace_1h"))
            )
            for r in g_off.to_dicts():
                off_1h_map[str(r["posteam"])] = (float(r["off_1h"]), float(r["pace_1h"]))
            g_def = (
                plays_1h.group_by(["defteam", "game_id"])
                .agg(pl.col("epa").mean().alias("epa_1h"))
                .group_by("defteam")
                .agg(pl.col("epa_1h").mean().alias("def_1h"))
            )
            for r in g_def.to_dicts():
                def_1h_map[str(r["defteam"])] = float(r["def_1h"])

    # 1b. Full-game Success Rate, Explosive Play Rate, and Red Zone TD% (DVOA-proxy features for Quiniela v2)
    off_sr_map: dict[str, float] = {}
    def_sr_map: dict[str, float] = {}
    off_exp_map: dict[str, float] = {}
    def_exp_map: dict[str, float] = {}
    rz_td_map: dict[str, float] = {}
    def_rz_td_map: dict[str, float] = {}

    scrim_all = lf.filter(
        pl.col("play_type").is_in(["pass", "run"])
        & pl.col("epa").is_not_null()
        & pl.col("posteam").is_not_null()
        & pl.col("defteam").is_not_null()
    )
    if scrim_all.height > 0:
        if "success" in cols_set:
            for r in scrim_all.group_by("posteam").agg(pl.col("success").mean().alias("sr")).to_dicts():
                if r["sr"] is not None:
                    off_sr_map[str(r["posteam"])] = float(r["sr"])
            for r in scrim_all.group_by("defteam").agg(pl.col("success").mean().alias("sr")).to_dicts():
                if r["sr"] is not None:
                    def_sr_map[str(r["defteam"])] = float(r["sr"])
        if "yards_gained" in cols_set:
            exp_expr = (
                ((pl.col("play_type") == "pass") & (pl.col("yards_gained") >= 20))
                | ((pl.col("play_type") == "run") & (pl.col("yards_gained") >= 10))
            ).cast(pl.Float64)
            for r in scrim_all.group_by("posteam").agg(exp_expr.mean().alias("exp")).to_dicts():
                if r["exp"] is not None:
                    off_exp_map[str(r["posteam"])] = float(r["exp"])
            for r in scrim_all.group_by("defteam").agg(exp_expr.mean().alias("exp")).to_dicts():
                if r["exp"] is not None:
                    def_exp_map[str(r["defteam"])] = float(r["exp"])
        if {"yardline_100", "drive", "touchdown"}.issubset(cols_set):
            rz_plays = scrim_all.filter(pl.col("yardline_100").is_not_null() & (pl.col("yardline_100") <= 20))
            if rz_plays.height > 0:
                rz_off = (
                    rz_plays.group_by(["posteam", "game_id", "drive"])
                    .agg((pl.col("touchdown").fill_null(0).max() > 0).cast(pl.Float64).alias("scored_td"))
                    .group_by("posteam")
                    .agg(pl.col("scored_td").mean().alias("rz_td"), pl.len().alias("n_rz"))
                )
                for r in rz_off.to_dicts():
                    n_rz = float(r["n_rz"] or 0)
                    raw_rz = float(r["rz_td"] or 0.575)
                    # Empirical Bayes shrink toward NFL 57.5% RZ TD rate (pseudo=10 drives)
                    rz_td_map[str(r["posteam"])] = (raw_rz * n_rz + 10.0 * 0.575) / (n_rz + 10.0)

                rz_def = (
                    rz_plays.group_by(["defteam", "game_id", "drive"])
                    .agg((pl.col("touchdown").fill_null(0).max() > 0).cast(pl.Float64).alias("scored_td"))
                    .group_by("defteam")
                    .agg(pl.col("scored_td").mean().alias("rz_td"), pl.len().alias("n_rz"))
                )
                for r in rz_def.to_dicts():
                    n_rz = float(r["n_rz"] or 0)
                    raw_rz = float(r["rz_td"] or 0.575)
                    def_rz_td_map[str(r["defteam"])] = (raw_rz * n_rz + 10.0 * 0.575) / (n_rz + 10.0)

    # 2. Quarter scoring shares, TDs/game, TD vs FG scoring mix, and first-score rate
    prior_q = (0.205, 0.295, 0.215, 0.285)
    q_pts_by_team: dict[str, list[float]] = {}
    td_count_by_team: dict[str, int] = {}
    fg_count_by_team: dict[str, int] = {}
    games_by_team: dict[str, set[str]] = {}
    first_scores_by_team: dict[str, int] = {}

    has_scoring = {"sp", "posteam_score", "posteam_score_post"}.issubset(cols_set) and has_qtr
    if has_scoring:
        # Track all games per team
        if {"home_team", "away_team"}.issubset(cols_set):
            for r in lf.select(["game_id", "home_team", "away_team"]).unique().to_dicts():
                gid = str(r["game_id"])
                for t in (r.get("home_team"), r.get("away_team")):
                    if t:
                        games_by_team.setdefault(str(t), set()).add(gid)

        sp_cols = [c for c in ("game_id", "qtr", "posteam", "defteam", "sp", "touchdown", "field_goal_result", "posteam_score", "posteam_score_post", "defteam_score", "defteam_score_post") if c in cols_set]
        scoring_rows = lf.filter(pl.col("sp").is_not_null() & (pl.col("sp").cast(pl.Int64) == 1)).select(sp_cols).to_dicts()
        seen_first_game: set[str] = set()

        for row in scoring_rows:
            gid = str(row["game_id"])
            qtr = int(row["qtr"]) if row.get("qtr") is not None else 0
            pos = str(row["posteam"]) if row.get("posteam") else ""
            dfn = str(row["defteam"]) if row.get("defteam") else ""
            if pos:
                games_by_team.setdefault(pos, set()).add(gid)
            if dfn:
                games_by_team.setdefault(dfn, set()).add(gid)

            pos_delta = max(0, int((row.get("posteam_score_post") or 0) - (row.get("posteam_score") or 0)))
            def_delta = max(0, int((row.get("defteam_score_post") or 0) - (row.get("defteam_score") or 0)))
            scorer = pos if pos_delta > 0 else (dfn if def_delta > 0 else pos)
            pts_added = pos_delta if pos_delta > 0 else def_delta

            if scorer and 1 <= qtr <= 4 and pts_added > 0:
                arr = q_pts_by_team.setdefault(scorer, [0.0, 0.0, 0.0, 0.0])
                arr[qtr - 1] += float(pts_added)
                # Opponent also contributes to game-level quarter scoring tempo
                opp = dfn if scorer == pos else pos
                if opp:
                    arr_o = q_pts_by_team.setdefault(opp, [0.0, 0.0, 0.0, 0.0])
                    arr_o[qtr - 1] += float(pts_added) * 0.5

            if scorer and gid not in seen_first_game and pts_added > 0:
                seen_first_game.add(gid)
                first_scores_by_team[scorer] = first_scores_by_team.get(scorer, 0) + 1

            is_td = bool(row.get("touchdown") == 1)
            is_fg = str(row.get("field_goal_result") or "").lower() == "made"
            if is_td and scorer:
                td_count_by_team[scorer] = td_count_by_team.get(scorer, 0) + 1
            elif is_fg and pos:
                fg_count_by_team[pos] = fg_count_by_team.get(pos, 0) + 1

    all_abbrs = sorted(set(off_1h_map.keys()) | set(def_1h_map.keys()) | set(games_by_team.keys()))
    profiles: list[dict[str, Any]] = []
    for abbr in all_abbrs:
        off_1h, pace_1h = off_1h_map.get(abbr, (0.0, 32.5))
        def_1h = def_1h_map.get(abbr, 0.0)
        net_1h = off_1h - def_1h
        n_games = max(1, len(games_by_team.get(abbr, set())))

        # Empirical Bayes shrinkage for quarter shares (pseudo-count = 120 pts)
        raw_q = q_pts_by_team.get(abbr, [0.0, 0.0, 0.0, 0.0])
        raw_sum = sum(raw_q)
        pseudo_pts = 140.0
        q_shares = [
            round((raw_q[i] + pseudo_pts * prior_q[i]) / (raw_sum + pseudo_pts), 4)
            for i in range(4)
        ]
        # Normalize exactly to 1.0
        qs_tot = sum(q_shares)
        if qs_tot > 0:
            q_shares = [round(v / qs_tot, 4) for v in q_shares]

        tds = td_count_by_team.get(abbr, 0)
        fgs = fg_count_by_team.get(abbr, 0)
        # Shrink TD/FG drive share toward NFL empirical ~62% TD / 38% FG (pseudo = 15 drives)
        td_share = round((tds + 15.0 * 0.62) / (tds + fgs + 15.0), 4)
        fg_share = round(1.0 - td_share, 4)
        # Shrink TDs/game toward NFL average ~2.55 TDs/team/game (pseudo = 4 games)
        td_pg = round((tds + 4.0 * 2.55) / (n_games + 4.0), 3)
        # Shrink first-score rate toward 0.50 (pseudo = 6 games)
        fs_cnt = first_scores_by_team.get(abbr, 0)
        first_rate = round((fs_cnt + 6.0 * 0.50) / (n_games + 6.0), 4)

        profiles.append(
            {
                "sport": "NFL",
                "team": normalize_team_name("NFL", abbr),
                "updated_at": now_iso,
                "off_1h": round(off_1h, 4),
                "def_1h": round(def_1h, 4),
                "net_1h": round(net_1h, 4),
                "pace_1h": round(pace_1h, 2),
                "q1_share": q_shares[0],
                "q2_share": q_shares[1],
                "q3_share": q_shares[2],
                "q4_share": q_shares[3],
                "td_per_game": td_pg,
                "td_drive_share": td_share,
                "fg_drive_share": fg_share,
                "first_score_rate": first_rate,
                "off_sr": round(off_sr_map.get(abbr, 0.45), 4),
                "def_sr": round(def_sr_map.get(abbr, 0.45), 4),
                "off_explosive": round(off_exp_map.get(abbr, 0.115), 4),
                "def_explosive": round(def_exp_map.get(abbr, 0.115), 4),
                "rz_td_rate": round(rz_td_map.get(abbr, 0.575), 4),
                "def_rz_td_rate": round(def_rz_td_map.get(abbr, 0.575), 4),
            }
        )
    return profiles


def _fetch_nflverse_pbp_parquet(season: int) -> pl.DataFrame | None:
    """Download official nflverse play-by-play parquet directly into Polars."""
    url = NFLVERSE_PBP_URL.format(season=season)
    cols = [
        "posteam",
        "defteam",
        "epa",
        "play_type",
        "game_id",
        "week",
        "success",
        "yards_gained",
        "yardline_100",
        "drive",
        "qtr",
        "sp",
        "touchdown",
        "field_goal_result",
        "home_team",
        "away_team",
        "posteam_score",
        "posteam_score_post",
        "defteam_score",
        "defteam_score_post",
    ]
    try:
        logger.info("Downloading nflverse PBP parquet for season %s...", season)
        resp = cffi_requests.get(url, impersonate="chrome", timeout=45)
        if resp.status_code != 200:
            logger.warning("nflverse PBP parquet HTTP %s for season %s", resp.status_code, season)
            return None
        return pl.read_parquet(io.BytesIO(resp.content), columns=cols)
    except Exception as exc:
        logger.warning("Direct nflverse PBP parquet download failed (%s): %s", season, exc)
        return None


def _fetch_nflverse_schedules(season: int, include_prior: bool = False) -> pd.DataFrame | None:
    try:
        resp = cffi_requests.get(NFLVERSE_GAMES_URL, impersonate="chrome", timeout=20)
        if resp.status_code == 200:
            df = pd.read_csv(io.BytesIO(resp.content))
            if "season" in df.columns:
                if include_prior:
                    return df[df["season"].isin([season - 1, season])]
                return df[df["season"] == season]
            return df
    except Exception as exc:
        logger.warning("Could not load nflverse schedules CSV: %s", exc)
    return None


def extract_nfl_recent_games(
    schedules_df: pd.DataFrame | None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Extract the most recent `limit` completed NFL games per team from nflverse schedules."""
    if schedules_df is None or schedules_df.empty or limit <= 0:
        return []
    required = {"home_team", "away_team", "home_score", "away_score"}
    if not required.issubset(schedules_df.columns):
        return []

    done = schedules_df[schedules_df["home_score"].notna() & schedules_df["away_score"].notna()].copy()
    if done.empty:
        return []

    date_col = "gameday" if "gameday" in done.columns else ("game_date" if "game_date" in done.columns else None)
    if not date_col:
        return []
    done["_gd"] = pd.to_datetime(done[date_col], errors="coerce").dt.strftime("%Y-%m-%d")
    done = done[done["_gd"].notna()]
    if done.empty:
        return []

    sort_cols = ["_gd"]
    if "week" in done.columns:
        sort_cols.append("week")
    if "game_id" in done.columns:
        sort_cols.append("game_id")
    done = done.sort_values(sort_cols, ascending=True)

    now_iso = datetime.now(timezone.utc).isoformat()
    by_team: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}

    for _, row in done.iterrows():
        home_team = normalize_team_name("NFL", str(row["home_team"]))
        away_team = normalize_team_name("NFL", str(row["away_team"]))
        if not home_team or not away_team:
            continue
        try:
            hs = int(round(float(row["home_score"])))
            as_ = int(round(float(row["away_score"])))
        except (TypeError, ValueError):
            continue
        gd = str(row["_gd"])
        by_team.setdefault(home_team, {})[(gd, away_team)] = {
            "sport": "NFL",
            "team": home_team,
            "game_date": gd,
            "opponent": away_team,
            "is_home": 1,
            "team_score": hs,
            "opp_score": as_,
            "updated_at": now_iso,
        }
        by_team.setdefault(away_team, {})[(gd, home_team)] = {
            "sport": "NFL",
            "team": away_team,
            "game_date": gd,
            "opponent": home_team,
            "is_home": 0,
            "team_score": as_,
            "opp_score": hs,
            "updated_at": now_iso,
        }

    records: list[dict[str, Any]] = []
    for team, entries in by_team.items():
        ordered = sorted(entries.values(), key=lambda r: (r["game_date"], r["opponent"]), reverse=True)[:limit]
        records.extend(ordered)
    return records


def ingest_nfl_stats(season: int | None = None, db_path: Path | None = None) -> int:
    """Download current NFL play-by-play data (nflverse parquet / nfl_data_py) and persist to team_stats."""
    target_season = season or current_nfl_season()
    pbp_data: pl.DataFrame | pd.DataFrame | None = None
    schedules_df: pd.DataFrame | None = None

    for candidate in (target_season, target_season - 1):
        pbp_data = _fetch_nflverse_pbp_parquet(candidate)
        if pbp_data is not None and not pbp_data.is_empty():
            # Always the TARGET season (+ prior) so week 1 still gets the preseason prior from the previous season
            schedules_df = _fetch_nflverse_schedules(target_season, include_prior=True)
            break

        try:
            import nfl_data_py as nfl

            logger.info("Falling back to nfl_data_py.import_pbp_data([%s])...", candidate)
            pbp_df = nfl.import_pbp_data([candidate], downcast=True)
            if pbp_df is not None and not pbp_df.empty:
                pbp_data = pbp_df
                try:
                    schedules_df = nfl.import_schedules([target_season - 1, target_season])
                except Exception:
                    pass
                break
        except Exception as exc:
            logger.warning("nfl_data_py fallback failed for %s: %s", candidate, exc)

    if pbp_data is None:
        logger.error("Unable to fetch NFL PBP data.")
        return 0

    records = compute_nfl_team_metrics(pbp_data, schedules_df=schedules_df)
    if not records:
        return 0
    # Spread power rating in points (off/def EPA above still feed the totals formula unchanged)
    power = compute_nfl_points_ratings(schedules_df, pbp_data, target_season)
    for rec in records:
        rec["power_rating"] = power.get(rec["team"])
    # Totals ratings in points (points + pass/rush EPA ridge with preseason prior); legacy formula when None
    totals = compute_nfl_total_ratings(schedules_df, pbp_data, target_season)
    tot_map, tot_hfa = totals if totals else ({}, None)
    for rec in records:
        tr = tot_map.get(rec["team"])
        rec["total_off_rating"] = tr[0] if tr else None
        rec["total_def_rating"] = tr[1] if tr else None
        rec["total_hfa_term"] = tot_hfa if tr else None
    half_profiles = compute_nfl_half_profiles(pbp_data)
    recent_games = extract_nfl_recent_games(schedules_df, limit=10)

    with db_session(db_path=db_path) as conn:
        conn.executemany(
            """
            INSERT INTO team_stats (
                sport, team, updated_at, off_metric, def_metric,
                pace_or_tempo, rest_days, injury_flag, net_metric, success_rate, power_rating,
                total_off_rating, total_def_rating, total_hfa_term
            ) VALUES (
                :sport, :team, :updated_at, :off_metric, :def_metric,
                :pace_or_tempo, :rest_days, :injury_flag, :net_metric, :success_rate, :power_rating,
                :total_off_rating, :total_def_rating, :total_hfa_term
            )
            """,
            records,
        )
        if half_profiles:
            conn.execute("DELETE FROM team_half_profiles WHERE sport = 'NFL'")
            conn.executemany(
                """
                INSERT INTO team_half_profiles (
                    sport, team, updated_at, off_1h, def_1h, net_1h, pace_1h,
                    q1_share, q2_share, q3_share, q4_share,
                    td_per_game, td_drive_share, fg_drive_share, first_score_rate,
                    off_sr, def_sr, off_explosive, def_explosive, rz_td_rate, def_rz_td_rate
                ) VALUES (
                    :sport, :team, :updated_at, :off_1h, :def_1h, :net_1h, :pace_1h,
                    :q1_share, :q2_share, :q3_share, :q4_share,
                    :td_per_game, :td_drive_share, :fg_drive_share, :first_score_rate,
                    :off_sr, :def_sr, :off_explosive, :def_explosive, :rz_td_rate, :def_rz_td_rate
                )
                """,
                half_profiles,
            )
        if recent_games:
            conn.execute("DELETE FROM team_recent_games WHERE sport = 'NFL'")
            conn.executemany(
                """
                INSERT INTO team_recent_games (
                    sport, team, game_date, opponent, is_home, team_score, opp_score, updated_at
                ) VALUES (
                    :sport, :team, :game_date, :opponent, :is_home, :team_score, :opp_score, :updated_at
                )
                """,
                recent_games,
            )

    logger.info(
        "Inserted %d live NFL team_stats (%d with points-ridge power_rating, %d with totals ridge) + "
        "%d team_half_profiles + %d recent games rows (season %s).",
        len(records),
        sum(1 for r in records if r.get("power_rating") is not None),
        sum(1 for r in records if r.get("total_off_rating") is not None),
        len(half_profiles),
        len(recent_games),
        target_season,
    )
    return len(records)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    count = ingest_nfl_stats()
    print(f"NFL team stats ingested: {count}")
