"""
Data audit for the NBA "fine fatigue" candidate (pre-registered in validation/nba_fatigue_fine_gate.md).

Read-only. Answers the first question of the gate before any market data is touched: is there per-player minutes,
overtime and schedule-density data for 2024-25 .. 2026-27, and is it known before the line is taken?

Source: sportsdataverse ESPN NBA player box scores (GitHub release parquet, one file per season):
  https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_player_boxscores/player_box_{S}.parquet
Columns used: game_id, season_type, game_date_time (scheduled tip with UTC offset), team_id, team_abbreviation,
athlete_id, minutes, starter, did_not_play.

Derived per team-game (regular season, season_type == 2; every season type counts for the schedule history):
  - starter_min: sum of the five starters' minutes.
  - n_ot: round((sum of minutes of players who played - 240) / 25), only when every player who played has minutes
    and |residual| <= 0.2; otherwise taken from the opponent's box (same game, same periods); else NULL.
  - prev game: the team's previous game by tip time; available at time T only if its estimated end
    (prev tip + 140 min + 15 min per OT) is <= T. Reported for T = tip (close metrics) and T = tip - 18 h
    (opener entry, the project's `preopen` convention).
  - games in 4 / 7 ET days ending on the game day (schedule: always public before the season).

Writes validation/nba_fatigue_data_audit.json. Network: GitHub only (cached under /tmp/oddslock_audit_cache).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import polars as pl

_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = Path("/tmp/oddslock_audit_cache/nba_fatigue")
OUT_JSON = _ROOT / "validation" / "nba_fatigue_data_audit.json"
SEASONS: tuple[tuple[int, str], ...] = ((2025, "2024-25"), (2026, "2025-26"), (2027, "2026-27"))
URL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_player_boxscores/player_box_{s}.parquet"
GAME_MINUTES_EST = 140  # scheduled tip -> final buzzer, regulation (conservative: real games average ~135 min)
OT_MINUTES_EST = 15
PREOPEN_HOURS = 18.0
B2B_MAX_GAP_H = 36.0


def load_player_box(season_yr: int) -> pl.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fp = CACHE_DIR / f"player_box_{season_yr}.parquet"
    if not fp.exists():
        r = httpx.get(URL.format(s=season_yr), follow_redirects=True, timeout=120.0)
        r.raise_for_status()
        fp.write_bytes(r.content)
    return pl.read_parquet(fp)


def team_games(pb: pl.DataFrame) -> pl.DataFrame:
    """One row per (game, team) with starters' minutes, n_ot, previous-game timing and schedule density."""
    pb = pb.with_columns(pl.col("game_date_time").dt.convert_time_zone("UTC").alias("tip"))
    played = ~pl.col("did_not_play")
    tg = pb.group_by(["game_id", "team_id"]).agg(
        pl.col("season_type").first(),
        pl.col("tip").first(),
        pl.col("team_abbreviation").first().alias("team"),
        pl.col("team_display_name").first().alias("team_display_name"),
        pl.col("game_date").first().alias("game_date"),
        pl.col("minutes").filter(played).sum().alias("min_sum"),
        pl.col("minutes").filter(played).is_null().sum().alias("n_null_min"),
        pl.col("starter").sum().alias("n_starters"),
        pl.col("minutes").filter(pl.col("starter")).sum().alias("starter_min"),
    )
    ot_raw = (pl.col("min_sum") - 240) / 25
    tg = tg.with_columns(
        pl.when((pl.col("n_null_min") == 0) & ((ot_raw - ot_raw.round(0)).abs() <= 0.2) & (ot_raw.round(0) >= 0))
        .then(ot_raw.round(0).cast(pl.Int32))
        .otherwise(None)
        .alias("n_ot_own")
    )
    opp = tg.select("game_id", pl.col("team_id").alias("opp_id"), pl.col("n_ot_own").alias("n_ot_opp"))
    tg = (
        tg.join(opp, on="game_id")
        .filter(pl.col("opp_id") != pl.col("team_id"))
        .with_columns(pl.coalesce("n_ot_own", "n_ot_opp").alias("n_ot"))
    )
    tg = tg.sort(["team_id", "tip"]).with_columns(
        pl.col("tip").shift(1).over("team_id").alias("prev_tip"),
        pl.col("n_ot").shift(1).over("team_id").alias("prev_n_ot"),
        pl.col("starter_min").shift(1).over("team_id").alias("prev_starter_min"),
        pl.col("n_null_min").shift(1).over("team_id").alias("prev_n_null_min"),
    )
    tg = tg.with_columns(
        ((pl.col("tip") - pl.col("prev_tip")).dt.total_minutes() / 60.0).alias("gap_h"),
        (
            pl.col("prev_tip")
            + pl.duration(minutes=GAME_MINUTES_EST)
            + pl.duration(minutes=OT_MINUTES_EST) * pl.col("prev_n_ot").fill_null(1)
        ).alias("prev_end_est"),
        pl.col("tip").dt.convert_time_zone("America/New_York").dt.date().alias("et_date"),
    )
    tg = tg.with_columns(((pl.col("tip") - pl.col("prev_end_est")).dt.total_minutes() / 60.0).alias("hrs_known"))
    dates = tg.select("team_id", "et_date")
    dens = (
        tg.select("game_id", "team_id", "et_date")
        .join(dates.rename({"et_date": "d2"}), on="team_id")
        .with_columns((pl.col("et_date") - pl.col("d2")).dt.total_days().alias("lag"))
        .group_by(["game_id", "team_id"])
        .agg(
            ((pl.col("lag") >= 0) & (pl.col("lag") <= 3)).sum().alias("games_in_4d"),
            ((pl.col("lag") >= 0) & (pl.col("lag") <= 6)).sum().alias("games_in_7d"),
        )
    )
    return tg.join(dens, on=["game_id", "team_id"])


def _pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 2) if d else 0.0


def audit_season(tg: pl.DataFrame) -> dict[str, Any]:
    rs = tg.filter(pl.col("season_type") == 2)
    n = rs.height
    b2b = rs.filter(pl.col("gap_h") < B2B_MAX_GAP_H)
    nb = b2b.height
    agree = rs.filter(pl.col("n_ot_own").is_not_null() & pl.col("n_ot_opp").is_not_null())
    return {
        "games": rs["game_id"].n_unique(),
        "team_games": n,
        "first_tip_utc": str(rs["tip"].min()),
        "last_tip_utc": str(rs["tip"].max()),
        "pct_minutes_complete": _pct(rs.filter(pl.col("n_null_min") == 0).height, n),
        "pct_exactly_5_starters": _pct(rs.filter(pl.col("n_starters") == 5).height, n),
        "pct_n_ot_known": _pct(rs.filter(pl.col("n_ot").is_not_null()).height, n),
        "pct_n_ot_own_vs_opp_agree": _pct(agree.filter(pl.col("n_ot_own") == pl.col("n_ot_opp")).height, agree.height),
        "n_ot_distribution": {str(k): v for k, v in rs["n_ot"].value_counts().sort("n_ot").rows()},
        "b2b_team_games": nb,
        "b2b_prev_was_ot": b2b.filter(pl.col("prev_n_ot") > 0).height,
        "b2b_prev_starter_min_known_pct": _pct(b2b.filter(pl.col("prev_n_null_min") == 0).height, nb),
        "b2b_prev_known_at_tip_pct": _pct(b2b.filter(pl.col("hrs_known") >= 0).height, nb),
        "b2b_prev_known_at_tip_minus_18h_pct": _pct(b2b.filter(pl.col("hrs_known") >= PREOPEN_HOURS).height, nb),
        "b2b_hours_known_before_tip_min_median": [
            round(float(b2b["hrs_known"].min()), 2) if nb else None,
            round(float(b2b["hrs_known"].median()), 2) if nb else None,
        ],
        "starter_min_p01_p50_p99": [float(rs["starter_min"].quantile(q)) for q in (0.01, 0.5, 0.99)],
        "b2b_prev_starter_min_p10_p50_p90": [float(b2b["prev_starter_min"].quantile(q)) for q in (0.1, 0.5, 0.9)] if nb else [],
        "three_in_four_team_games": rs.filter(pl.col("games_in_4d") >= 3).height,
        "games_in_7d_distribution": {str(k): v for k, v in rs["games_in_7d"].value_counts().sort("games_in_7d").rows()},
    }


def run(write_json: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {
        "source": URL.format(s="{S}"),
        "assumptions": {
            "prev_end_estimate": f"prev scheduled tip + {GAME_MINUTES_EST} min + {OT_MINUTES_EST} min per OT (unknown OT counted as 1)",
            "preopen_cutoff_hours_before_tip": PREOPEN_HOURS,
            "b2b_definition": f"previous game tip < {B2B_MAX_GAP_H:.0f} h before this tip",
            "tip_time": "game_date_time is the scheduled tip, not the real start",
        },
        "seasons": {},
    }
    for yr, lbl in SEASONS:
        out["seasons"][lbl] = audit_season(team_games(load_player_box(yr)))
    if write_json:
        OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    json.dump(run(), sys.stdout, indent=2, ensure_ascii=False)
    print()
