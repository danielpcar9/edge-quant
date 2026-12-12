"""Informational unit-vs-unit matchup stats (offense vs opposing defense) with league percentiles.

Purely descriptive: nothing here feeds fair lines, thresholds, guards or priors. Each team gets one row per
(unit, metric): ``unit = 'off'`` is what the team produces with the ball/puck, ``unit = 'def'`` is what its
defense concedes (or, for team-level metrics like special-teams EPA, the team's own value). ``pct`` is the
league percentile for that unit where 100 is always the best of the league, whether the stat is better high
or low, so ``off_pct - def_pct`` reads directly as the offense's (positive) or defense's (negative) edge.

Sources (0 extra HTTP calls for NFL; 1 ESPN call for NBA; MoneyPuck + NHL API rows already fetched for NHL):
  * NFL: nflverse play-by-play (same parquet download as the defensive context).
  * NBA: ESPN ``statistics/byteam`` team (offensive[0]) and opponent (offensive[1]) per-game totals (cloud-safe).
  * NHL: MoneyPuck season team rows by situation + official NHL API summary (PP% / PK%).
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

from db.database import db_session, init_db
from ingestors.team_names import normalize_team_name

logger = logging.getLogger(__name__)

# (metric_key, off_higher_is_better, def_higher_is_better)
NFL_MATCHUP_SPECS: tuple[tuple[str, bool, bool], ...] = (
    ("epa_play", True, False),
    ("success_rate", True, False),
    ("yards_per_play", True, False),
    ("points_per_drive", True, False),
    ("explosive_rate", True, False),
    ("points_pg", True, False),
    ("epa_dropback", True, False),
    ("pass_success_rate", True, False),
    ("yards_per_dropback", True, False),
    ("pass_yards_pg", True, False),
    ("sack_rate", False, True),
    ("int_rate", False, True),
    ("epa_carry", True, False),
    ("rush_success_rate", True, False),
    ("yards_per_carry", True, False),
    ("rush_yards_pg", True, False),
    ("stuff_rate", False, True),
    ("third_down_rate", True, False),
    ("rz_td_rate", True, False),
    ("turnovers_pg", False, True),
    ("penalty_yards_pg", False, False),
    ("st_epa_pg", True, True),
)

NBA_MATCHUP_SPECS: tuple[tuple[str, bool, bool], ...] = (
    ("off_rtg", True, False),
    ("pts_pg", True, False),
    ("efg_pct", True, False),
    ("ts_pct", True, False),
    ("fg3_pct", True, False),
    ("fg2_pct", True, False),
    ("fg3m_pg", True, False),
    ("ft_rate", True, False),
    ("tov_pct", False, True),
    ("oreb_pct", True, False),
    ("ast_rate", True, False),
)

NHL_MATCHUP_SPECS: tuple[tuple[str, bool, bool], ...] = (
    ("gf60", True, False),
    ("xgf60", True, False),
    ("sog60", True, False),
    ("hd_shots60", True, False),
    ("shooting_pct", True, False),
    ("xgf60_5v5", True, False),
    ("cf60_5v5", True, False),
    ("hdxg60_5v5", True, False),
    ("gf60_5v5", True, False),
    ("pp_pct", True, False),
    ("pp_xgf60", True, False),
)

MATCHUP_SPECS_BY_SPORT: dict[str, tuple[tuple[str, bool, bool], ...]] = {
    "NFL": NFL_MATCHUP_SPECS,
    "NBA": NBA_MATCHUP_SPECS,
    "NHL": NHL_MATCHUP_SPECS,
}

MIN_MATCHUP_TEAMS = 8


def league_percentiles(values: dict[str, float], higher_is_better: bool) -> dict[str, int]:
    """Rank-based percentile 0..100 (100 = best of the league), ties share their average rank."""
    clean = {t: float(v) for t, v in values.items() if v is not None and math.isfinite(float(v))}
    n = len(clean)
    if n == 0:
        return {}
    if n == 1:
        return {t: 50 for t in clean}
    # Sort worst -> best
    ordered = sorted(clean.items(), key=lambda kv: kv[1], reverse=not higher_is_better)
    out: dict[str, int] = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and ordered[j + 1][1] == ordered[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0
        p = int(round(100.0 * avg_rank / (n - 1)))
        for k in range(i, j + 1):
            out[ordered[k][0]] = p
        i = j + 1
    return out


def build_matchup_rows(
    sport: str,
    off_values: dict[str, dict[str, float]],
    def_values: dict[str, dict[str, float]],
    games: dict[str, int] | None = None,
    updated_at: str | None = None,
) -> list[dict[str, Any]]:
    """Turn {metric: {team: value}} maps into percentile rows for both units using the sport spec."""
    sp = sport.upper()
    specs = MATCHUP_SPECS_BY_SPORT[sp]
    now_iso = updated_at or datetime.now(timezone.utc).isoformat()
    gp = games or {}
    rows: list[dict[str, Any]] = []
    for key, off_hib, def_hib in specs:
        for unit, source, hib in (("off", off_values, off_hib), ("def", def_values, def_hib)):
            vals = {t: v for t, v in (source.get(key) or {}).items() if v is not None and math.isfinite(float(v))}
            if len(vals) < MIN_MATCHUP_TEAMS:
                continue
            pcts = league_percentiles(vals, hib)
            for team, v in vals.items():
                rows.append(
                    {
                        "sport": sp,
                        "team": team,
                        "unit": unit,
                        "metric_key": key,
                        "value": round(float(v), 4),
                        "pct": int(pcts[team]),
                        "games": int(gp[team]) if team in gp else None,
                        "updated_at": now_iso,
                    }
                )
    return rows


def _ratio(num: dict[str, float], den: dict[str, float]) -> dict[str, float]:
    return {t: num.get(t, 0.0) / d for t, d in den.items() if d and d > 0}


# ---------------------------------------------------------------------------------------------------------------
# NFL (nflverse play-by-play)
# ---------------------------------------------------------------------------------------------------------------

NFL_MATCHUP_PBP_COLS = (
    "posteam",
    "defteam",
    "game_id",
    "season_type",
    "play_type",
    "epa",
    "success",
    "yards_gained",
    "qb_dropback",
    "qb_scramble",
    "pass_attempt",
    "sack",
    "interception",
    "fumble_lost",
    "passing_yards",
    "rushing_yards",
    "third_down_converted",
    "third_down_failed",
    "yardline_100",
    "fixed_drive",
    "posteam_score",
    "posteam_score_post",
    "penalty",
    "penalty_team",
    "penalty_yards",
    "home_team",
    "away_team",
    "total_home_score",
    "total_away_score",
)

_NFL_ST_PLAY_TYPES = ("kickoff", "punt", "field_goal", "extra_point")


def compute_nfl_matchup_stats(pbp_df: pl.DataFrame | None) -> list[dict[str, Any]]:
    """Offense / defense unit stats per NFL team from nflverse play-by-play (regular season when present)."""
    if pbp_df is None or pbp_df.is_empty():
        return []
    cols = set(pbp_df.columns)
    if not {"posteam", "defteam", "game_id", "play_type", "epa"}.issubset(cols):
        return []
    df = pbp_df
    if "season_type" in cols:
        reg = df.filter(pl.col("season_type") == "REG")
        if reg.height > 0:
            df = reg

    def _col(name: str, default: float = 0.0) -> pl.Expr:
        if name in cols:
            return pl.col(name).cast(pl.Float64, strict=False).fill_null(default)
        return pl.lit(default, dtype=pl.Float64)

    scrim = df.filter(
        pl.col("play_type").is_in(["pass", "run"])
        & pl.col("epa").is_not_null()
        & pl.col("posteam").is_not_null()
        & pl.col("defteam").is_not_null()
    ).with_columns(
        _col("epa").alias("_epa"),
        (_col("success") if "success" in cols else (pl.col("epa") > 0).cast(pl.Float64)).alias("_succ"),
        _col("yards_gained").alias("_yds"),
        (
            _col("qb_dropback") if "qb_dropback" in cols else (pl.col("play_type") == "pass").cast(pl.Float64)
        ).alias("_db"),
        _col("qb_scramble").alias("_scr"),
        _col("pass_attempt").alias("_pa"),
        _col("sack").alias("_sack"),
        _col("interception").alias("_int"),
        _col("fumble_lost").alias("_fl"),
        _col("passing_yards").alias("_pyds"),
        _col("rushing_yards").alias("_ryds"),
        _col("third_down_converted").alias("_3c"),
        _col("third_down_failed").alias("_3f"),
    )
    if scrim.is_empty():
        return []
    scrim = scrim.with_columns(
        ((pl.col("play_type") == "run") & (pl.col("_scr") < 0.5)).cast(pl.Float64).alias("_rush"),
        (
            ((pl.col("play_type") == "pass") & (pl.col("_yds") >= 20))
            | ((pl.col("play_type") == "run") & (pl.col("_yds") >= 10))
        )
        .cast(pl.Float64)
        .alias("_exp"),
    )

    off_values: dict[str, dict[str, float]] = {}
    def_values: dict[str, dict[str, float]] = {}

    def _agg(side: str) -> dict[str, dict[str, float]]:
        g = scrim.group_by(side).agg(
            pl.col("game_id").n_unique().alias("games"),
            pl.len().alias("plays"),
            pl.col("_epa").mean().alias("epa_play"),
            pl.col("_succ").mean().alias("success_rate"),
            pl.col("_yds").mean().alias("yards_per_play"),
            pl.col("_exp").mean().alias("explosive_rate"),
            pl.col("_db").sum().alias("dropbacks"),
            (pl.col("_epa") * pl.col("_db")).sum().alias("db_epa"),
            (pl.col("_succ") * pl.col("_db")).sum().alias("db_succ"),
            (pl.col("_yds") * pl.col("_db")).sum().alias("db_yds"),
            pl.col("_pyds").sum().alias("pass_yds"),
            (pl.col("_sack") * pl.col("_db")).sum().alias("sacks"),
            pl.col("_pa").sum().alias("pass_att"),
            pl.col("_int").sum().alias("ints"),
            pl.col("_rush").sum().alias("rushes"),
            (pl.col("_epa") * pl.col("_rush")).sum().alias("rush_epa"),
            (pl.col("_succ") * pl.col("_rush")).sum().alias("rush_succ"),
            (pl.col("_yds") * pl.col("_rush")).sum().alias("rush_yds_designed"),
            ((pl.col("_yds") <= 0).cast(pl.Float64) * pl.col("_rush")).sum().alias("stuffs"),
            (pl.col("_ryds") * pl.col("_rush")).sum().alias("rush_yds"),
            pl.col("_3c").sum().alias("third_conv"),
            pl.col("_3f").sum().alias("third_fail"),
            (pl.col("_int") + pl.col("_fl")).sum().alias("giveaways"),
        )
        out: dict[str, dict[str, float]] = {}
        for r in g.to_dicts():
            team = normalize_team_name("NFL", str(r[side]))
            if not team:
                continue
            games = max(1.0, float(r["games"] or 0))
            dbs = float(r["dropbacks"] or 0.0)
            rushes = float(r["rushes"] or 0.0)
            pass_att = float(r["pass_att"] or 0.0)
            thirds = float(r["third_conv"] or 0.0) + float(r["third_fail"] or 0.0)
            vals: dict[str, float] = {
                "games": games,
                "epa_play": float(r["epa_play"]),
                "success_rate": float(r["success_rate"]),
                "yards_per_play": float(r["yards_per_play"]),
                "explosive_rate": float(r["explosive_rate"]),
                "pass_yards_pg": float(r["pass_yds"]) / games,
                "rush_yards_pg": float(r["rush_yds"]) / games,
                "turnovers_pg": float(r["giveaways"]) / games,
            }
            if dbs > 0:
                vals["epa_dropback"] = float(r["db_epa"]) / dbs
                vals["pass_success_rate"] = float(r["db_succ"]) / dbs
                vals["yards_per_dropback"] = float(r["db_yds"]) / dbs
                vals["sack_rate"] = float(r["sacks"]) / dbs
            if pass_att > 0:
                vals["int_rate"] = float(r["ints"]) / pass_att
            if rushes > 0:
                vals["epa_carry"] = float(r["rush_epa"]) / rushes
                vals["rush_success_rate"] = float(r["rush_succ"]) / rushes
                vals["yards_per_carry"] = float(r["rush_yds_designed"]) / rushes
                vals["stuff_rate"] = float(r["stuffs"]) / rushes
            if thirds > 0:
                vals["third_down_rate"] = float(r["third_conv"]) / thirds
            out[team] = vals
        return out

    off_raw = _agg("posteam")
    def_raw = _agg("defteam")
    games_map = {t: int(v["games"]) for t, v in off_raw.items()}
    for key in (
        "epa_play",
        "success_rate",
        "yards_per_play",
        "explosive_rate",
        "pass_yards_pg",
        "rush_yards_pg",
        "turnovers_pg",
        "epa_dropback",
        "pass_success_rate",
        "yards_per_dropback",
        "sack_rate",
        "int_rate",
        "epa_carry",
        "rush_success_rate",
        "yards_per_carry",
        "stuff_rate",
        "third_down_rate",
    ):
        off_values[key] = {t: v[key] for t, v in off_raw.items() if key in v}
        def_values[key] = {t: v[key] for t, v in def_raw.items() if key in v}

    # Drives: points per drive and red-zone TD rate (offensive points only, from the score delta within the drive)
    if {"fixed_drive", "posteam_score", "posteam_score_post"}.issubset(cols):
        drives = (
            df.filter(pl.col("posteam").is_not_null() & pl.col("defteam").is_not_null() & pl.col("fixed_drive").is_not_null())
            .group_by(["game_id", "posteam", "defteam", "fixed_drive"])
            .agg(
                pl.col("play_type").is_in(["pass", "run"]).any().alias("has_scrim"),
                (pl.col("posteam_score_post").max() - pl.col("posteam_score").min()).alias("pts"),
                (
                    pl.col("yardline_100").min() if "yardline_100" in cols else pl.lit(None, dtype=pl.Float64)
                ).alias("min_yl"),
            )
            .filter(pl.col("has_scrim"))
            .with_columns(pl.col("pts").cast(pl.Float64, strict=False).fill_null(0.0).clip(0.0, 8.0).alias("pts"))
        )
        rz = drives.filter(pl.col("min_yl").is_not_null() & (pl.col("min_yl") <= 20))
        for side, target in (("posteam", off_values), ("defteam", def_values)):
            ppd = drives.group_by(side).agg(pl.col("pts").mean().alias("ppd"))
            target["points_per_drive"] = {
                normalize_team_name("NFL", str(r[side])): float(r["ppd"]) for r in ppd.to_dicts() if r["ppd"] is not None
            }
            rz_g = rz.group_by(side).agg((pl.col("pts") >= 6).cast(pl.Float64).mean().alias("rz"))
            target["rz_td_rate"] = {
                normalize_team_name("NFL", str(r[side])): float(r["rz"]) for r in rz_g.to_dicts() if r["rz"] is not None
            }

    # Points per game (scored / allowed) from the final score of each game
    if {"home_team", "away_team", "total_home_score", "total_away_score"}.issubset(cols):
        finals = (
            df.group_by("game_id")
            .agg(
                pl.col("home_team").first(),
                pl.col("away_team").first(),
                pl.col("total_home_score").max().alias("hs"),
                pl.col("total_away_score").max().alias("as"),
            )
            .to_dicts()
        )
        pf: dict[str, list[float]] = {}
        pa: dict[str, list[float]] = {}
        for r in finals:
            if r["hs"] is None or r["as"] is None or not r["home_team"] or not r["away_team"]:
                continue
            h = normalize_team_name("NFL", str(r["home_team"]))
            a = normalize_team_name("NFL", str(r["away_team"]))
            pf.setdefault(h, []).append(float(r["hs"]))
            pa.setdefault(h, []).append(float(r["as"]))
            pf.setdefault(a, []).append(float(r["as"]))
            pa.setdefault(a, []).append(float(r["hs"]))
        off_values["points_pg"] = {t: sum(v) / len(v) for t, v in pf.items() if v}
        def_values["points_pg"] = {t: sum(v) / len(v) for t, v in pa.items() if v}

    # Penalty yards per game: committed by the offense (posteam) / by the defense (defteam)
    if {"penalty", "penalty_team", "penalty_yards"}.issubset(cols):
        pen = df.filter(
            (pl.col("penalty").cast(pl.Float64, strict=False).fill_null(0.0) > 0) & pl.col("penalty_team").is_not_null()
        ).with_columns(pl.col("penalty_yards").cast(pl.Float64, strict=False).fill_null(0.0).alias("_pen"))
        for side, target in (("posteam", off_values), ("defteam", def_values)):
            sub = pen.filter(pl.col("penalty_team") == pl.col(side)).group_by(side).agg(pl.col("_pen").sum().alias("y"))
            totals = {normalize_team_name("NFL", str(r[side])): float(r["y"] or 0.0) for r in sub.to_dicts()}
            target["penalty_yards_pg"] = {t: totals.get(t, 0.0) / g for t, g in games_map.items() if g > 0}

    # Special-teams EPA per game (team-level: same value for both units, 100 = best)
    st = df.filter(pl.col("play_type").is_in(list(_NFL_ST_PLAY_TYPES)) & pl.col("epa").is_not_null())
    if st.height > 0:
        st_sum: dict[str, float] = {}
        for side, sign in (("posteam", 1.0), ("defteam", -1.0)):
            g = st.filter(pl.col(side).is_not_null()).group_by(side).agg(pl.col("epa").sum().alias("e"))
            for r in g.to_dicts():
                team = normalize_team_name("NFL", str(r[side]))
                st_sum[team] = st_sum.get(team, 0.0) + sign * float(r["e"] or 0.0)
        st_pg = {t: st_sum.get(t, 0.0) / g for t, g in games_map.items() if g > 0}
        off_values["st_epa_pg"] = st_pg
        def_values["st_epa_pg"] = dict(st_pg)

    return build_matchup_rows("NFL", off_values, def_values, games=games_map)


# ---------------------------------------------------------------------------------------------------------------
# NBA (ESPN statistics/byteam: team = offensive[0], opponent = offensive[1])
# ---------------------------------------------------------------------------------------------------------------


def _nba_unit_stats(tm: dict[str, float], opp: dict[str, float], tm_reb: float | None, opp_reb: float | None) -> dict[str, float]:
    """Per-game box totals of one side (``tm``) against the other (``opp``) -> rate stats of ``tm``."""
    out: dict[str, float] = {}
    pts, fgm, fga = tm.get("avgPoints"), tm.get("avgFieldGoalsMade"), tm.get("avgFieldGoalsAttempted")
    fg3m, fg3a = tm.get("avgThreePointFieldGoalsMade"), tm.get("avgThreePointFieldGoalsAttempted")
    ftm, fta = tm.get("avgFreeThrowsMade"), tm.get("avgFreeThrowsAttempted")
    oreb, tov, ast = tm.get("avgOffensiveRebounds"), tm.get("avgTurnovers"), tm.get("avgAssists")
    if None in (pts, fgm, fga, fta, oreb, tov) or not fga:
        return out
    poss = fga - oreb + tov + 0.44 * fta
    if poss <= 0:
        return out
    out["pts_pg"] = pts
    out["off_rtg"] = 100.0 * pts / poss
    out["tov_pct"] = tov / poss
    out["ts_pct"] = pts / (2.0 * (fga + 0.44 * fta))
    if fg3m is not None:
        out["efg_pct"] = (fgm + 0.5 * fg3m) / fga
        out["fg3m_pg"] = fg3m
        if fg3a:
            out["fg3_pct"] = fg3m / fg3a
            if fga - fg3a > 0:
                out["fg2_pct"] = (fgm - fg3m) / (fga - fg3a)
    if ftm is not None:
        out["ft_rate"] = ftm / fga
    if ast is not None and fgm:
        out["ast_rate"] = ast / fgm
    opp_oreb = opp.get("avgOffensiveRebounds")
    if opp_reb is not None and opp_oreb is not None:
        opp_dreb = opp_reb - opp_oreb
        if oreb + opp_dreb > 0:
            out["oreb_pct"] = oreb / (oreb + opp_dreb)
    return out


def compute_nba_matchup_stats(byteam_payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    """NBA offense (team) / defense (opponent vs team) rate stats from an ESPN byteam payload."""
    if not byteam_payload:
        return []
    names: dict[str, list[str]] = {}
    for c in byteam_payload.get("categories", []) or []:
        if isinstance(c, dict) and c.get("name") and c.get("names") and c["name"] not in names:
            names[c["name"]] = list(c["names"])
    off_keys = names.get("offensive")
    gen_keys = names.get("general")
    if not off_keys:
        return []

    def _pf(v: Any) -> float | None:
        try:
            return float(str(v).replace(",", "").replace("+", "").strip())
        except (TypeError, ValueError):
            return None

    off_values: dict[str, dict[str, float]] = {}
    def_values: dict[str, dict[str, float]] = {}
    games: dict[str, int] = {}
    for tb in byteam_payload.get("teams", []) or []:
        team = normalize_team_name("NBA", str((tb.get("team") or {}).get("displayName") or ""))
        if not team:
            continue
        cats = tb.get("categories", []) or []
        off_cats = [c for c in cats if c.get("name") == "offensive" and c.get("totals")]
        gen_cats = [c for c in cats if c.get("name") == "general" and c.get("totals")]
        if len(off_cats) < 2:
            continue
        tm = {k: _pf(v) for k, v in zip(off_keys, off_cats[0]["totals"])}
        opp = {k: _pf(v) for k, v in zip(off_keys, off_cats[1]["totals"])}
        tm_reb = opp_reb = None
        if gen_keys and len(gen_cats) >= 2:
            tg = {k: _pf(v) for k, v in zip(gen_keys, gen_cats[0]["totals"])}
            og = {k: _pf(v) for k, v in zip(gen_keys, gen_cats[1]["totals"])}
            tm_reb, opp_reb = tg.get("avgRebounds"), og.get("avgRebounds")
            gp = tg.get("gamesPlayed")
            if gp:
                games[team] = int(gp)
        for key, v in _nba_unit_stats(tm, opp, tm_reb, opp_reb).items():
            off_values.setdefault(key, {})[team] = v
        for key, v in _nba_unit_stats(opp, tm, opp_reb, tm_reb).items():
            def_values.setdefault(key, {})[team] = v
    return build_matchup_rows("NBA", off_values, def_values, games=games)


def fetch_espn_nba_byteam_payload() -> dict[str, Any] | None:
    from curl_cffi import requests as cffi_requests

    from ingestors.stats_nba import ESPN_NBA_TEAM_STATS_URL

    try:
        resp = cffi_requests.get(ESPN_NBA_TEAM_STATS_URL, impersonate="chrome", timeout=15)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        logger.warning("ESPN NBA byteam fetch for matchup stats failed: %s", exc)
        return None


# ---------------------------------------------------------------------------------------------------------------
# NHL (MoneyPuck situational team rows + NHL API summary)
# ---------------------------------------------------------------------------------------------------------------


def _f(row: dict[str, Any] | None, key: str) -> float | None:
    if not row:
        return None
    try:
        v = float(str(row.get(key)).strip())
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def compute_nhl_matchup_stats(
    mp_rows: dict[str, dict[str, dict[str, Any]]] | None,
    nhl_summary: dict[str, dict[str, float]] | None = None,
) -> list[dict[str, Any]]:
    """NHL offense (For) / defense (Against) per-60 rates from MoneyPuck rows ``{team: {situation: csv_row}}``."""
    off_values: dict[str, dict[str, float]] = {}
    def_values: dict[str, dict[str, float]] = {}
    games: dict[str, int] = {}

    def _put(key: str, team: str, off: float | None, dfn: float | None) -> None:
        if off is not None and math.isfinite(off):
            off_values.setdefault(key, {})[team] = off
        if dfn is not None and math.isfinite(dfn):
            def_values.setdefault(key, {})[team] = dfn

    for team, sits in (mp_rows or {}).items():
        all_r = sits.get("all")
        ice = _f(all_r, "iceTime")
        if not all_r or not ice or ice <= 0:
            continue
        hrs = ice / 3600.0
        gp = _f(all_r, "games_played")
        if gp:
            games[team] = int(gp)

        def per60(row: dict[str, Any] | None, key: str, h: float) -> float | None:
            v = _f(row, key)
            return v / h if (v is not None and h > 0) else None

        _put("gf60", team, per60(all_r, "goalsFor", hrs), per60(all_r, "goalsAgainst", hrs))
        _put("xgf60", team, per60(all_r, "xGoalsFor", hrs), per60(all_r, "xGoalsAgainst", hrs))
        _put("sog60", team, per60(all_r, "shotsOnGoalFor", hrs), per60(all_r, "shotsOnGoalAgainst", hrs))
        _put("hd_shots60", team, per60(all_r, "highDangerShotsFor", hrs), per60(all_r, "highDangerShotsAgainst", hrs))
        sf, gf = _f(all_r, "shotsOnGoalFor"), _f(all_r, "goalsFor")
        sa, ga = _f(all_r, "shotsOnGoalAgainst"), _f(all_r, "goalsAgainst")
        _put(
            "shooting_pct",
            team,
            (gf / sf) if (sf and gf is not None) else None,
            (ga / sa) if (sa and ga is not None) else None,
        )

        s5 = sits.get("5on5")
        h5 = (_f(s5, "iceTime") or 0.0) / 3600.0
        if s5 and h5 > 0:
            _put("xgf60_5v5", team, per60(s5, "xGoalsFor", h5), per60(s5, "xGoalsAgainst", h5))
            _put("cf60_5v5", team, per60(s5, "shotAttemptsFor", h5), per60(s5, "shotAttemptsAgainst", h5))
            _put("hdxg60_5v5", team, per60(s5, "highDangerxGoalsFor", h5), per60(s5, "highDangerxGoalsAgainst", h5))
            _put("gf60_5v5", team, per60(s5, "goalsFor", h5), per60(s5, "goalsAgainst", h5))

        pp = sits.get("5on4")
        pk = sits.get("4on5")
        hpp = (_f(pp, "iceTime") or 0.0) / 3600.0
        hpk = (_f(pk, "iceTime") or 0.0) / 3600.0
        _put(
            "pp_xgf60",
            team,
            per60(pp, "xGoalsFor", hpp) if hpp > 0 else None,
            per60(pk, "xGoalsAgainst", hpk) if hpk > 0 else None,
        )

    for team, s in (nhl_summary or {}).items():
        pp_pct = s.get("pp_pct")
        pk_pct = s.get("pk_pct")
        _put(
            "pp_pct",
            team,
            float(pp_pct) / 100.0 if pp_pct is not None else None,
            (100.0 - float(pk_pct)) / 100.0 if pk_pct is not None else None,
        )
        if team not in games and s.get("gp"):
            games[team] = int(s["gp"])

    if not off_values:
        return []
    return build_matchup_rows("NHL", off_values, def_values, games=games)


# ---------------------------------------------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------------------------------------------


def replace_matchup_stats(sport: str, rows: list[dict[str, Any]], db_path: Path | None = None) -> int:
    """Atomically replace one sport's matchup rows (keeps existing rows when the new batch is empty)."""
    if not rows:
        return 0
    init_db(db_path=db_path)
    with db_session(db_path=db_path) as conn:
        conn.execute("DELETE FROM team_matchup_stats WHERE sport = ?", (sport.upper(),))
        conn.executemany(
            """
            INSERT INTO team_matchup_stats (sport, team, unit, metric_key, value, pct, games, updated_at)
            VALUES (:sport, :team, :unit, :metric_key, :value, :pct, :games, :updated_at)
            """,
            rows,
        )
    return len(rows)


def load_team_matchup_stats(conn: Any, sport: str, team: str) -> dict[str, Any] | None:
    """Compact API payload ``{"off": {key: [value, pct]}, "def": {...}, "games": n}`` or None."""
    try:
        rows = conn.execute(
            """
            SELECT unit, metric_key, value, pct, games
            FROM team_matchup_stats
            WHERE sport = ? AND team = ?
            """,
            (sport.upper(), team),
        ).fetchall()
    except Exception:
        return None
    if not rows:
        return None
    out: dict[str, Any] = {"off": {}, "def": {}, "games": None}
    for r in rows:
        unit = r["unit"]
        if unit not in ("off", "def"):
            continue
        out[unit][r["metric_key"]] = [round(float(r["value"]), 4), int(r["pct"])]
        if r["games"] is not None:
            out["games"] = max(int(r["games"]), out["games"] or 0)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Ingest entry points (NFL is computed inside ingest_nfl_defensive_context to reuse its PBP download)
# ---------------------------------------------------------------------------------------------------------------


def ingest_nba_matchup_stats(db_path: Path | None = None) -> int:
    """One ESPN byteam call -> NBA matchup rows (cloud-safe; stats.nba.com is never touched)."""
    rows = compute_nba_matchup_stats(fetch_espn_nba_byteam_payload())
    stored = replace_matchup_stats("NBA", rows, db_path=db_path)
    logger.info("Stored %d NBA matchup stat rows.", stored)
    return stored


def fetch_moneypuck_team_rows(season_year: int) -> dict[str, dict[str, dict[str, Any]]]:
    """Raw MoneyPuck team CSV rows ``{team: {situation: row}}`` (falls back to S-1 below 20 teams)."""
    import csv
    import io

    from curl_cffi import requests as cffi_requests

    from ingestors.stats_nhl import MONEYPUCK_TEAMS_URL

    for yr in (season_year, season_year - 1):
        try:
            resp = cffi_requests.get(MONEYPUCK_TEAMS_URL.format(season=yr), impersonate="chrome", timeout=20)
            if resp.status_code != 200 or len(resp.text) < 200:
                continue
            out: dict[str, dict[str, dict[str, Any]]] = {}
            for row in csv.DictReader(io.StringIO(resp.text)):
                team = normalize_team_name("NHL", str(row.get("team") or row.get("name") or "").strip())
                sit = str(row.get("situation") or "").strip()
                if team and sit:
                    out.setdefault(team, {})[sit] = row
            if len(out) >= 20:
                return out
        except Exception as exc:
            logger.warning("MoneyPuck team rows fetch failed for %d: %s", yr, exc)
    return {}


def ingest_nhl_matchup_stats(db_path: Path | None = None) -> int:
    """MoneyPuck situational team rows + NHL API summary -> NHL matchup rows."""
    from ingestors.stats_nhl import _fetch_nhl_api_team_summary, current_nhl_season_id, current_nhl_season_year

    mp_rows = fetch_moneypuck_team_rows(current_nhl_season_year())
    summary = _fetch_nhl_api_team_summary(current_nhl_season_id())
    rows = compute_nhl_matchup_stats(mp_rows, summary)
    stored = replace_matchup_stats("NHL", rows, db_path=db_path)
    logger.info("Stored %d NHL matchup stat rows.", stored)
    return stored
