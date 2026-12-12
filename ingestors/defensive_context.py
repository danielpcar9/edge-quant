"""Informational Defense-vs-Position (NFL) and Defensive Matchup Profile (NBA) ingestor in Spanish.

Strictly informational visual context — never used as an input to fair_line.py, probability.py, or evaluator.py.
"""

from __future__ import annotations

import io
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl
from curl_cffi import requests as cffi_requests

from db.database import db_session, init_db
from ingestors.matchup_stats import (
    NFL_MATCHUP_PBP_COLS,
    compute_nfl_matchup_stats,
    ingest_nba_matchup_stats,
    ingest_nhl_matchup_stats,
    replace_matchup_stats,
)
from ingestors.stats_nba import current_nba_season_str
from ingestors.stats_nfl import NFLVERSE_PBP_URL, current_nfl_season
from ingestors.team_names import normalize_team_name

logger = logging.getLogger(__name__)

NFLVERSE_ROSTER_URL = "https://github.com/nflverse/nflverse-data/releases/download/rosters/roster_{season}.parquet"

NFL_PBP_CONTEXT_COLS = [
    "defteam",
    "game_id",
    "season_type",
    "play_type",
    "pass_attempt",
    "complete_pass",
    "passing_yards",
    "pass_touchdown",
    "rush_attempt",
    "rushing_yards",
    "rush_touchdown",
    "receiving_yards",
    "receiver_player_id",
    "rusher_player_id",
    "passer_player_id",
    "sack",
    "interception",
    "field_goal_result",
]

MAX_VULN_RANK = 8
MAX_STRENGTH_RANK = 6
MAX_BULLETS_PER_TEAM = 8


def _format_spanish_bullet(category: str, rank: int, phrase: str) -> str:
    if category == "vulnerability":
        if rank == 1:
            return f"Permiten más {phrase}"
        return f"Permiten el {rank}° más de {phrase}"
    return f"Son #{rank} {phrase}"


def _rank_metric_rows(
    sport: str,
    team_values: dict[str, float],
    *,
    metric_key: str,
    category: str,
    phrase: str,
    unit_suffix: str,
    decimals: int = 1,
    higher_is_rank1: bool = True,
    max_rank: int = MAX_VULN_RANK,
    updated_at: str,
) -> list[dict[str, Any]]:
    if not team_values:
        return []
    ordered = sorted(team_values.items(), key=lambda kv: kv[1], reverse=higher_is_rank1)
    out: list[dict[str, Any]] = []
    for idx, (team, val) in enumerate(ordered[:max_rank], start=1):
        out.append(
            {
                "sport": sport,
                "team": team,
                "category": category,
                "metric_key": metric_key,
                "rank": idx,
                "value": round(float(val), decimals),
                "unit_label": f"{val:.{decimals}f} {unit_suffix}".strip(),
                "label_es": _format_spanish_bullet(category, idx, phrase),
                "updated_at": updated_at,
            }
        )
    return out


def compute_nfl_defensive_context(
    pbp_df: pl.DataFrame,
    roster_df: pl.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Compute per-game NFL Defense vs Position (QB/RB/WR/TE) & sacks/INTs rankings in Spanish."""
    if pbp_df is None or pbp_df.is_empty():
        return []

    df = pbp_df
    if "season_type" in df.columns:
        reg = df.filter(pl.col("season_type") == "REG")
        if reg.height > 0:
            df = reg

    df = df.filter(pl.col("defteam").is_not_null() & pl.col("game_id").is_not_null())
    if df.is_empty():
        return []

    # Build gsis_id -> normalized offensive position group (QB, RB, WR, TE)
    pos_map: dict[str, str] = {}
    if roster_df is not None and not roster_df.is_empty():
        id_col = "gsis_id" if "gsis_id" in roster_df.columns else None
        pos_col = "position" if "position" in roster_df.columns else None
        if id_col and pos_col:
            for row in roster_df.select([id_col, pos_col]).drop_nulls().iter_rows():
                pid, raw_pos = str(row[0]), str(row[1]).upper()
                if raw_pos == "FB":
                    raw_pos = "RB"
                if raw_pos in ("QB", "RB", "WR", "TE"):
                    pos_map[pid] = raw_pos

    games_per_team_df = df.group_by("defteam").agg(pl.col("game_id").n_unique().alias("gp"))
    gp_map: dict[str, int] = {
        str(r["defteam"]): max(1, int(r["gp"])) for r in games_per_team_df.to_dicts()
    }
    teams = sorted(gp_map.keys())
    if len(teams) < 4:
        return []

    def _per_game_map(agg_df: pl.DataFrame, col_name: str) -> dict[str, float]:
        totals = {str(r["defteam"]): float(r[col_name] or 0.0) for r in agg_df.to_dicts()}
        return {
            normalize_team_name("NFL", t): totals.get(t, 0.0) / gp_map[t]
            for t in teams
        }

    # Passing vs QB
    pass_plays = df.filter(pl.col("play_type") == "pass")
    qb_pass_agg = pass_plays.group_by("defteam").agg(
        pl.col("passing_yards").fill_null(0).sum().alias("pass_yds"),
        pl.col("pass_touchdown").fill_null(0).sum().alias("pass_tds"),
        pl.col("sack").fill_null(0).sum().alias("sacks"),
        pl.col("interception").fill_null(0).sum().alias("ints"),
    )

    # Field goals allowed
    fg_agg = df.filter(pl.col("field_goal_result") == "made").group_by("defteam").agg(
        pl.len().alias("fg_made")
    )

    # Positional rushing & receiving splits
    rush_plays = df.filter(pl.col("rush_attempt") == 1)
    rec_plays = df.filter(pl.col("complete_pass") == 1)

    if pos_map:
        rush_with_pos = rush_plays.with_columns(
            pl.col("rusher_player_id").replace_strict(pos_map, default="OTHER").alias("rush_pos")
        )
        rec_with_pos = rec_plays.with_columns(
            pl.col("receiver_player_id").replace_strict(pos_map, default="OTHER").alias("rec_pos")
        )
    else:
        rush_with_pos = rush_plays.with_columns(pl.lit("RB").alias("rush_pos"))
        rec_with_pos = rec_plays.with_columns(pl.lit("WR").alias("rec_pos"))

    def _pos_agg(frame: pl.DataFrame, pos_col: str, target_pos: str, sum_col: str | None = None) -> dict[str, float]:
        sub = frame.filter(pl.col(pos_col) == target_pos)
        if sum_col is None:
            agg = sub.group_by("defteam").agg(pl.len().alias("val"))
        else:
            agg = sub.group_by("defteam").agg(pl.col(sum_col).fill_null(0).sum().alias("val"))
        return _per_game_map(agg, "val")

    now_iso = datetime.now(timezone.utc).isoformat()
    all_rows: list[dict[str, Any]] = []

    vuln_specs: list[tuple[str, dict[str, float], str, str, int]] = [
        ("qb_pass_yds", _per_game_map(qb_pass_agg, "pass_yds"), "yardas por pase a QB", "yds/p", 1),
        ("qb_pass_tds", _per_game_map(qb_pass_agg, "pass_tds"), "TDs por pase a QB", "TD/p", 2),
        ("qb_rush_yds", _pos_agg(rush_with_pos, "rush_pos", "QB", "rushing_yards"), "yardas terrestres a QB", "yds/p", 1),
        ("rb_rush_yds", _pos_agg(rush_with_pos, "rush_pos", "RB", "rushing_yards"), "yardas terrestres a RB", "yds/p", 1),
        ("rb_rush_tds", _pos_agg(rush_with_pos, "rush_pos", "RB", "rush_touchdown"), "TDs terrestres a RB", "TD/p", 2),
        ("rb_rec_yds", _pos_agg(rec_with_pos, "rec_pos", "RB", "receiving_yards"), "yardas por recepción a RB", "yds/p", 1),
        ("wr_rec_yds", _pos_agg(rec_with_pos, "rec_pos", "WR", "receiving_yards"), "yardas por recepción a WR", "yds/p", 1),
        ("wr_rec", _pos_agg(rec_with_pos, "rec_pos", "WR", None), "recepciones a WR", "rec/p", 1),
        ("wr_rec_tds", _pos_agg(rec_with_pos, "rec_pos", "WR", "pass_touchdown"), "TDs por recepción a WR", "TD/p", 2),
        ("te_rec_yds", _pos_agg(rec_with_pos, "rec_pos", "TE", "receiving_yards"), "yardas por recepción a TE", "yds/p", 1),
        ("te_rec", _pos_agg(rec_with_pos, "rec_pos", "TE", None), "recepciones a TE", "rec/p", 1),
        ("te_rec_tds", _pos_agg(rec_with_pos, "rec_pos", "TE", "pass_touchdown"), "TDs por recepción a TE", "TD/p", 2),
        ("fg_allowed", _per_game_map(fg_agg, "fg_made"), "goles de campo", "FG/p", 2),
    ]

    for key, values, phrase, unit, dec in vuln_specs:
        all_rows.extend(
            _rank_metric_rows(
                "NFL",
                values,
                metric_key=key,
                category="vulnerability",
                phrase=phrase,
                unit_suffix=unit,
                decimals=dec,
                higher_is_rank1=True,
                max_rank=MAX_VULN_RANK,
                updated_at=now_iso,
            )
        )

    strength_specs: list[tuple[str, dict[str, float], str, str, int]] = [
        ("sacks", _per_game_map(qb_pass_agg, "sacks"), "en capturas (sacks)", "sacks/p", 1),
        ("interceptions", _per_game_map(qb_pass_agg, "ints"), "en intercepciones", "INT/p", 2),
    ]
    for key, values, phrase, unit, dec in strength_specs:
        all_rows.extend(
            _rank_metric_rows(
                "NFL",
                values,
                metric_key=key,
                category="strength",
                phrase=phrase,
                unit_suffix=unit,
                decimals=dec,
                higher_is_rank1=True,
                max_rank=MAX_STRENGTH_RANK,
                updated_at=now_iso,
            )
        )

    return _cap_per_team(all_rows, MAX_BULLETS_PER_TEAM)


def compute_nba_defensive_context(
    opp_df: pd.DataFrame,
    misc_df: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Compute per-game NBA Defensive Matchup rankings (points, 3PM, paint, rebounds, assists, TOV) in Spanish."""
    if opp_df is None or opp_df.empty:
        return []

    def _col_map(frame: pd.DataFrame, col: str) -> dict[str, float]:
        if col not in frame.columns or "TEAM_NAME" not in frame.columns:
            return {}
        out: dict[str, float] = {}
        for _, r in frame.iterrows():
            val = r.get(col)
            if pd.notna(val):
                out[normalize_team_name("NBA", str(r["TEAM_NAME"]))] = float(val)
        return out

    now_iso = datetime.now(timezone.utc).isoformat()
    all_rows: list[dict[str, Any]] = []

    vuln_specs: list[tuple[str, dict[str, float], str, str]] = [
        ("opp_pts", _col_map(opp_df, "OPP_PTS"), "puntos por partido", "pts/p"),
        ("opp_fg3m", _col_map(opp_df, "OPP_FG3M"), "triples por partido", "3PM/p"),
        ("opp_reb", _col_map(opp_df, "OPP_REB"), "rebotes al rival", "reb/p"),
        ("opp_ast", _col_map(opp_df, "OPP_AST"), "asistencias al rival", "ast/p"),
        ("opp_fta", _col_map(opp_df, "OPP_FTA"), "tiros libres al rival", "FTA/p"),
    ]
    if misc_df is not None and not misc_df.empty:
        vuln_specs.extend(
            [
                ("opp_pts_paint", _col_map(misc_df, "OPP_PTS_PAINT"), "puntos en la pintura", "pts/p"),
                ("opp_pts_fb", _col_map(misc_df, "OPP_PTS_FB"), "puntos en contraataque", "pts/p"),
                ("opp_pts_2nd", _col_map(misc_df, "OPP_PTS_2ND_CHANCE"), "puntos de segunda oportunidad", "pts/p"),
            ]
        )

    for key, values, phrase, unit in vuln_specs:
        all_rows.extend(
            _rank_metric_rows(
                "NBA",
                values,
                metric_key=key,
                category="vulnerability",
                phrase=phrase,
                unit_suffix=unit,
                decimals=1,
                higher_is_rank1=True,
                max_rank=MAX_VULN_RANK,
                updated_at=now_iso,
            )
        )

    strength_specs: list[tuple[str, dict[str, float], str, str, bool]] = [
        ("forced_tov", _col_map(opp_df, "OPP_TOV"), "forzando pérdidas", "TOV/p", True),
        ("low_opp_pts", _col_map(opp_df, "OPP_PTS"), "permitiendo menos puntos", "pts/p", False),
        ("low_opp_fg3m", _col_map(opp_df, "OPP_FG3M"), "defendiendo el triple", "3PM/p", False),
    ]
    if misc_df is not None and not misc_df.empty:
        strength_specs.append(
            ("low_opp_paint", _col_map(misc_df, "OPP_PTS_PAINT"), "protegiendo la pintura", "pts/p", False)
        )

    for key, values, phrase, unit, higher_best in strength_specs:
        all_rows.extend(
            _rank_metric_rows(
                "NBA",
                values,
                metric_key=key,
                category="strength",
                phrase=phrase,
                unit_suffix=unit,
                decimals=1,
                higher_is_rank1=higher_best,
                max_rank=MAX_STRENGTH_RANK,
                updated_at=now_iso,
            )
        )

    return _cap_per_team(all_rows, MAX_BULLETS_PER_TEAM)


def _cap_per_team(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    by_team: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_team.setdefault(r["team"], []).append(r)

    capped: list[dict[str, Any]] = []
    for team_rows in by_team.values():
        team_rows.sort(key=lambda r: (r["rank"], 0 if r["category"] == "vulnerability" else 1, r["metric_key"]))
        capped.extend(team_rows[:limit])
    return capped


def _replace_sport_context(sport: str, rows: list[dict[str, Any]], db_path: Path | None = None) -> int:
    if not rows:
        return 0
    init_db(db_path=db_path)
    with db_session(db_path=db_path) as conn:
        conn.execute("DELETE FROM team_defensive_context WHERE sport = ?", (sport.upper(),))
        conn.executemany(
            """
            INSERT INTO team_defensive_context (
                sport, team, category, metric_key, rank, value, unit_label, label_es, updated_at
            ) VALUES (
                :sport, :team, :category, :metric_key, :rank, :value, :unit_label, :label_es, :updated_at
            )
            """,
            rows,
        )
    return len(rows)


def ingest_nfl_defensive_context(season: int | None = None, db_path: Path | None = None) -> int:
    """Download nflverse PBP + rosters and store Spanish NFL Defense-vs-Position context."""
    target_season = season or current_nfl_season()
    pbp_df: pl.DataFrame | None = None
    roster_df: pl.DataFrame | None = None

    for candidate in (target_season, target_season - 1):
        try:
            pbp_resp = cffi_requests.get(NFLVERSE_PBP_URL.format(season=candidate), impersonate="chrome", timeout=45)
            if pbp_resp.status_code != 200:
                continue
            schema = pl.read_parquet_schema(io.BytesIO(pbp_resp.content))
            wanted = list(dict.fromkeys([*NFL_PBP_CONTEXT_COLS, *NFL_MATCHUP_PBP_COLS]))
            cols = [c for c in wanted if c in schema]
            pbp_df = pl.read_parquet(io.BytesIO(pbp_resp.content), columns=cols)

            ros_resp = cffi_requests.get(NFLVERSE_ROSTER_URL.format(season=candidate), impersonate="chrome", timeout=25)
            if ros_resp.status_code == 200:
                roster_df = pl.read_parquet(io.BytesIO(ros_resp.content), columns=["gsis_id", "position"])
            break
        except Exception as exc:
            logger.warning("NFL defensive context fetch failed for %s: %s", candidate, exc)

    if pbp_df is None or pbp_df.is_empty():
        return 0

    rows = compute_nfl_defensive_context(pbp_df, roster_df=roster_df)
    stored = _replace_sport_context("NFL", rows, db_path=db_path)
    logger.info("Stored %d NFL defensive context bullets across teams.", stored)
    try:
        n_matchup = replace_matchup_stats("NFL", compute_nfl_matchup_stats(pbp_df), db_path=db_path)
        logger.info("Stored %d NFL matchup stat rows.", n_matchup)
    except Exception as exc:  # informational only: never break the defensive context refresh
        logger.warning("NFL matchup stats failed (keeping existing rows): %s", exc)
    return stored


def ingest_nba_defensive_context(season: str | None = None, db_path: Path | None = None) -> int:
    """Fetch NBA Opponent + Misc PerGame team stats via nba_api and store Spanish defensive context."""
    from nba_api.stats.endpoints import LeagueDashTeamStats

    target_season = season or current_nba_season_str()
    try:
        opp_ep = LeagueDashTeamStats(
            season=target_season,
            measure_type_detailed_defense="Opponent",
            per_mode_detailed="PerGame",
            timeout=30,
        )
        opp_df = opp_ep.get_data_frames()[0]

        time.sleep(0.65)
        misc_ep = LeagueDashTeamStats(
            season=target_season,
            measure_type_detailed_defense="Misc",
            per_mode_detailed="PerGame",
            timeout=30,
        )
        misc_df = misc_ep.get_data_frames()[0]
    except Exception as exc:
        logger.warning("NBA defensive context fetch failed for %s: %s", target_season, exc)
        return 0

    rows = compute_nba_defensive_context(opp_df, misc_df=misc_df)
    stored = _replace_sport_context("NBA", rows, db_path=db_path)
    logger.info("Stored %d NBA defensive context bullets across teams.", stored)
    return stored


def compute_nhl_defensive_context(
    mp_teams: dict[str, dict[str, float]],
    nhl_summary: dict[str, dict[str, float]] | None = None,
) -> list[dict[str, Any]]:
    """Compute informational NHL defensive matchup rankings (GA, xGA, SA, HD shots, PK%) in Spanish."""
    if not mp_teams and not nhl_summary:
        return []
    ns = nhl_summary or {}
    now_iso = datetime.now(timezone.utc).isoformat()
    all_rows: list[dict[str, Any]] = []

    ga_map = (
        {t: v["ga60"] for t, v in mp_teams.items()}
        if mp_teams
        else {t: v["ga_pg"] for t, v in ns.items()}
    )
    sa_map = (
        {t: v["sa60"] for t, v in mp_teams.items()}
        if mp_teams
        else {t: v["sa_pg"] for t, v in ns.items()}
    )
    xga_map = {t: v["xga60"] for t, v in mp_teams.items()} if mp_teams else {}
    hd_sa_map = {t: v["hd_sa_pg"] for t, v in mp_teams.items() if v.get("hd_sa_pg", 0.0) > 0} if mp_teams else {}
    pk_map = {t: v["pk_pct"] for t, v in ns.items() if v.get("pk_pct", 0.0) > 0} if ns else {}

    vuln_specs: list[tuple[str, dict[str, float], str, str, int, bool]] = [
        ("nhl_ga", ga_map, "goles por partido", "g/p", 2, True),
        ("nhl_xga", xga_map, "goles esperados en contra (xGA)", "xGA/60", 2, True),
        ("nhl_sa", sa_map, "tiros a puerta al rival", "tiros/p", 1, True),
        ("nhl_hd_sa", hd_sa_map, "tiros de alto peligro", "HD/p", 1, True),
        ("nhl_weak_pk", pk_map, "efectividad en Penalty Kill (peor PK%)", "% PK", 1, False),
    ]
    for key, values, phrase, unit, dec, higher_is_worse in vuln_specs:
        if not values:
            continue
        all_rows.extend(
            _rank_metric_rows(
                "NHL",
                values,
                metric_key=key,
                category="vulnerability",
                phrase=phrase,
                unit_suffix=unit,
                decimals=dec,
                higher_is_rank1=higher_is_worse,
                max_rank=MAX_VULN_RANK,
                updated_at=now_iso,
            )
        )

    strength_specs: list[tuple[str, dict[str, float], str, str, int, bool]] = [
        ("nhl_low_ga", ga_map, "permitiendo menos goles", "g/p", 2, False),
        ("nhl_low_xga", xga_map, "en defensa por xGA", "xGA/60", 2, False),
        ("nhl_low_sa", sa_map, "limitando tiros a puerta", "tiros/p", 1, False),
        ("nhl_best_pk", pk_map, "en Penalty Kill (PK%)", "% PK", 1, True),
    ]
    for key, values, phrase, unit, dec, higher_best in strength_specs:
        if not values:
            continue
        all_rows.extend(
            _rank_metric_rows(
                "NHL",
                values,
                metric_key=key,
                category="strength",
                phrase=phrase,
                unit_suffix=unit,
                decimals=dec,
                higher_is_rank1=higher_best,
                max_rank=MAX_STRENGTH_RANK,
                updated_at=now_iso,
            )
        )

    return _cap_per_team(all_rows, MAX_BULLETS_PER_TEAM)


def ingest_nhl_defensive_context(db_path: Path | None = None) -> int:
    """Fetch NHL defensive stats (MoneyPuck + NHL API) and store Spanish defensive context bullets."""
    from ingestors.stats_nhl import (
        _fetch_moneypuck_teams,
        _fetch_nhl_api_team_summary,
        current_nhl_season_id,
        current_nhl_season_year,
    )

    try:
        mp_teams = _fetch_moneypuck_teams(current_nhl_season_year())
        nhl_summary = _fetch_nhl_api_team_summary(current_nhl_season_id())
    except Exception as exc:
        logger.warning("NHL defensive context fetch failed: %s", exc)
        return 0

    rows = compute_nhl_defensive_context(mp_teams, nhl_summary)
    stored = _replace_sport_context("NHL", rows, db_path=db_path)
    logger.info("Stored %d NHL defensive context bullets across teams.", stored)
    return stored


def ingest_defensive_context(db_path: Path | None = None) -> dict[str, int]:
    """Refresh informational NFL, NBA, and NHL defensive matchup context in SQLite."""
    out = {
        "NFL": ingest_nfl_defensive_context(db_path=db_path),
        "NBA": ingest_nba_defensive_context(db_path=db_path),
        "NHL": ingest_nhl_defensive_context(db_path=db_path),
    }
    # Unit-vs-unit matchup stats (NFL rows are written inside the NFL ingest, reusing its PBP download)
    for sport, fn in (("NBA_matchup", ingest_nba_matchup_stats), ("NHL_matchup", ingest_nhl_matchup_stats)):
        try:
            out[sport] = fn(db_path=db_path)
        except Exception as exc:
            logger.warning("%s refresh failed (keeping existing rows): %s", sport, exc)
            out[sport] = 0
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    res = ingest_defensive_context()
    print("Defensive context ingested:", res)
