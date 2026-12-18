"""
Walk-forward training, feature ablation, and out-of-sample calibration for NFL Noviquiniela v2.

Downloads 7 seasons (2019-2025, ~1,960 games) of free nflverse schedules + play-by-play data,
computes strictly pre-game lagging features (zero leakage):
  - No-vig market lines (devigged moneyline prob, closing spread, total, dome/wind/div)
  - Opponent-adjusted EPA/play (free DVOA proxy)
  - Offensive & defensive Success Rate (EPA > 0)
  - Red Zone TD% (inside 20)
  - Explosive Play Rate (pass >= 20 yds or run >= 10 yds)
  - 1H EPA/play, Pace, Quarter scoring shares (Q1-Q4), TD/FG scoring mix, First-score rate

Evaluates 4 model families per question under strict chronological walk-forward validation
(train on seasons < S, test on season S for S in 2021..2025). Reported v2 metrics use NESTED
feature selection: the feature set scored on season S is chosen only from walk-forward
predictions of seasons < S (2020 is a selection-only warm-up fold). Each question is compared
with a fixed market-only baseline and a class-frequency prior via paired bootstrap 95% CIs, and
winning_margin also reports a with/without moneyline-anchoring ablation. The production model is
pinned per question in PRODUCTION_FEATURE_SETS (validated with paired CIs vs every candidate, see
`production_vs_candidates`); unpinned questions fall back to the legacy pooled 2021-2025 log-loss
choice. `--eval-only` writes only the report and leaves the live artifact unchanged:
  1. v1_old_parametric   (Student-t df=7, 85/15 model-heavy anchor, uncalibrated)
  2. M0_market_novig     (Market no-vig parametric baseline)
  3. M1_discrete_nfl     (Market no-vig + empirical NFL key-number discrete kernel)
  4. M2_calibrated_v2    (Per-question L2-regularized multinomial / discrete / NegBin + ablation)

Outputs calibrated artifact to config/quiniela_calibration.json.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALIBRATION_OUT = REPO_ROOT / "config" / "quiniela_calibration.json"
DEFAULT_EVAL_REPORT_OUT = REPO_ROOT / "validation" / "quiniela_walkforward_eval.json"
DEFAULT_CACHE_DIR = Path("/tmp/edge_quant_nflverse_cache")

GAMES_CSV_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
PBP_URL_TEMPLATE = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.parquet"

SEASONS = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
TEST_SEASONS = [2021, 2022, 2023, 2024, 2025]
# Extra walk-forward fold used ONLY to choose feature sets for the first test season (2021):
# it is never scored in the reported OOS metrics.
SELECTION_WARMUP_SEASONS = [2020]
EVAL_SEASONS = SELECTION_WARMUP_SEASONS + TEST_SEASONS

# PRODUCTION model per question. `None` keeps the legacy rule (lowest pooled 2021-2025 log-loss,
# which peeks at the test seasons). A name pins the production model to a candidate that was
# validated by the nested walk-forward + paired bootstrap CI vs the legacy choice (see the
# `production_vs_legacy_pooled` block of the report). Override from the CLI with
# `--production-override question=feature_set` to evaluate other candidates.
PRODUCTION_FEATURE_SETS: dict[str, str | None] = {
    "winning_margin": "market_novig_key_nums",
    "ht_ft": "market_novig",
    "total_tds": "market_novig",
    "total_points": "market_gaussian",
    "total_points_1h": "market_novig_key_totals",
    "first_score": "market_only",
    "highest_quarter": "empirical_prior_only",
    "total_fgs": "market_novig",
}

# Market-only full-game total variants (no extra features): (apply mean bias, apply key-total multipliers)
TP_MARKET_VARIANTS: dict[str, tuple[bool, bool]] = {
    "market_key_totals_zero_bias": (False, True),
    "market_bias_only": (True, False),
    "market_gaussian": (False, False),
}

PBP_COLS = [
    "game_id",
    "season",
    "week",
    "season_type",
    "home_team",
    "away_team",
    "posteam",
    "defteam",
    "qtr",
    "play_type",
    "epa",
    "success",
    "yards_gained",
    "yardline_100",
    "sp",
    "touchdown",
    "field_goal_result",
    "safety",
    "posteam_score",
    "posteam_score_post",
    "defteam_score",
    "defteam_score_post",
    "total_home_score",
    "total_away_score",
    "drive",
]

# Team abbreviation normalization across 2019-2025 (OAK->LV, WAS->WAS, LA->LA)
TEAM_NORM = {"OAK": "LV", "STL": "LA", "SD": "LAC"}


def _norm_team(t: str | None) -> str:
    if not t:
        return ""
    s = str(t).strip().upper()
    return TEAM_NORM.get(s, s)


def _american_to_implied(odds: float | None) -> float | None:
    if odds is None or not math.isfinite(odds) or odds == 0:
        return None
    if odds < 0:
        return (-odds) / (-odds + 100.0)
    return 100.0 / (odds + 100.0)


def _devig_two_way(home_odds: float | None, away_odds: float | None) -> float | None:
    ph = _american_to_implied(home_odds)
    pa = _american_to_implied(away_odds)
    if ph is None or pa is None or (ph + pa) <= 0:
        return None
    # Power-method approximation (Shin/power devig is sharper on favorites than naive multiplicative)
    tot = ph + pa
    p_mult = ph / tot
    # Solve p_h^k + p_a^k = 1 via 8 bisection/Newton steps for exact power devig
    lo, hi = 0.5, 2.0
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        val = (ph**mid) + (pa**mid)
        if val > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    p_pow = ph**k
    return float(0.5 * p_pow + 0.5 * p_mult)


def _download_cached(url: str, dest: Path) -> bytes:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return dest.read_bytes()
    print(f"  Downloading {url} ...", flush=True)
    r = httpx.get(url, timeout=90.0, follow_redirects=True)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return r.content


def build_historical_dataset(cache_dir: Path) -> list[dict[str, Any]]:
    """Extract per-game targets & per-game team stats from 2019-2025 nflverse, then compute strictly pre-game lagging features."""
    dataset_cache = cache_dir / "nfl_quiniela_games_2019_2025.json"
    if dataset_cache.exists() and dataset_cache.stat().st_size > 10_000:
        cached = json.loads(dataset_cache.read_text(encoding="utf-8"))
        if cached and "total_fgs" in cached[0]:
            print(f"Loading cached historical dataset from {dataset_cache}", flush=True)
            return cached

    games_bytes = _download_cached(GAMES_CSV_URL, cache_dir / "games.csv")
    games_df = pl.read_csv(io.BytesIO(games_bytes), infer_schema_length=5000, null_values=["NA", ""])
    games_df = games_df.filter(
        pl.col("season").is_in(SEASONS)
        & pl.col("home_score").is_not_null()
        & pl.col("away_score").is_not_null()
        & pl.col("spread_line").is_not_null()
        & pl.col("total_line").is_not_null()
    )
    games_meta: dict[str, dict[str, Any]] = {}
    for row in games_df.to_dicts():
        games_meta[str(row["game_id"])] = row

    # Extract per-game targets + raw single-game team metrics from each season's PBP parquet
    raw_games: list[dict[str, Any]] = []
    for season in SEASONS:
        pbp_bytes = _download_cached(
            PBP_URL_TEMPLATE.format(season=season),
            cache_dir / f"play_by_play_{season}.parquet",
        )
        pbp = pl.read_parquet(io.BytesIO(pbp_bytes))
        avail = [c for c in PBP_COLS if c in pbp.columns]
        pbp = pbp.select(avail)

        # Group by game_id efficiently using partition_by
        for gdf in pbp.partition_by("game_id", maintain_order=True):
            gid = str(gdf["game_id"][0])
            meta = games_meta.get(gid)
            if not meta:
                continue

            home = _norm_team(meta["home_team"])
            away = _norm_team(meta["away_team"])
            home_score = int(meta["home_score"])
            away_score = int(meta["away_score"])
            week = int(meta["week"])
            gameday = str(meta.get("gameday") or f"{season}-09-01")
            spread_home_fav = float(meta["spread_line"])  # nflverse: + = home favored
            total_line = float(meta["total_line"])
            home_ml = float(meta["home_moneyline"]) if meta.get("home_moneyline") is not None else None
            away_ml = float(meta["away_moneyline"]) if meta.get("away_moneyline") is not None else None
            ml_prob = _devig_two_way(home_ml, away_ml)
            if ml_prob is None:
                # Logistic fallback from closing spread
                ml_prob = 1.0 / (1.0 + math.exp(-spread_home_fav / 5.5))

            roof = str(meta.get("roof") or "outdoors").lower()
            is_dome = 1 if roof in ("dome", "closed") else 0
            wind = float(meta["wind"]) if meta.get("wind") is not None else 0.0
            temp = float(meta["temp"]) if meta.get("temp") is not None else 65.0
            div_game = int(meta.get("div_game") or 0)

            # Extract halftime score, quarter scores, total TDs, first score from scoring plays
            q_home = [0, 0, 0, 0]
            q_away = [0, 0, 0, 0]
            total_tds = 0
            first_score_cls: int | None = None  # 0=AWAY TD, 1=AWAY FG, 2=HOME TD, 3=HOME FG, 4=OTHER
            first_scorer_team: str | None = None
            home_td_cnt = 0
            away_td_cnt = 0
            home_fg_cnt = 0
            away_fg_cnt = 0

            # Halftime score from max total_home_score / total_away_score in qtr <= 2
            q12 = gdf.filter(pl.col("qtr").is_not_null() & (pl.col("qtr").cast(pl.Int64) <= 2))
            if q12.height > 0 and "total_home_score" in gdf.columns:
                h1_home = int(q12["total_home_score"].drop_nulls().max() or 0)
                h1_away = int(q12["total_away_score"].drop_nulls().max() or 0)
            else:
                h1_home, h1_away = 0, 0

            sp_rows = gdf.filter(pl.col("sp").is_not_null() & (pl.col("sp").cast(pl.Int64) == 1)).to_dicts()
            for r in sp_rows:
                q = int(r["qtr"]) if r.get("qtr") is not None else 0
                pos = _norm_team(r.get("posteam"))
                dfn = _norm_team(r.get("defteam"))
                pos_d = max(0, int((r.get("posteam_score_post") or 0) - (r.get("posteam_score") or 0)))
                def_d = max(0, int((r.get("defteam_score_post") or 0) - (r.get("defteam_score") or 0)))
                scorer = pos if pos_d > 0 else (dfn if def_d > 0 else "")
                pts = pos_d if pos_d > 0 else def_d

                if 1 <= q <= 4 and pts > 0:
                    if scorer == home:
                        q_home[q - 1] += pts
                    elif scorer == away:
                        q_away[q - 1] += pts

                is_td = bool(r.get("touchdown") == 1)
                is_fg = str(r.get("field_goal_result") or "").lower() == "made"
                is_safety = bool(r.get("safety") == 1)
                if is_td:
                    total_tds += 1
                    if scorer == home:
                        home_td_cnt += 1
                    elif scorer == away:
                        away_td_cnt += 1
                elif is_fg:
                    if pos == home:
                        home_fg_cnt += 1
                    elif pos == away:
                        away_fg_cnt += 1

                if first_score_cls is None and pts > 0 and scorer:
                    first_scorer_team = scorer
                    if is_safety or (not is_td and not is_fg):
                        first_score_cls = 4
                    elif scorer == away and is_td:
                        first_score_cls = 0
                    elif scorer == away and is_fg:
                        first_score_cls = 1
                    elif scorer == home and is_td:
                        first_score_cls = 2
                    elif scorer == home and is_fg:
                        first_score_cls = 3
                    else:
                        first_score_cls = 4

            if first_score_cls is None:
                first_score_cls = 4

            q_tot = [q_home[i] + q_away[i] for i in range(4)]
            max_q = max(q_tot)
            winners = [i for i, v in enumerate(q_tot) if v == max_q]
            hq_cls = winners[0] if len(winners) == 1 else 4  # 0..3 = Q1..Q4, 4 = EMPATE

            # Single-game play-level team stats (strictly accumulated AFTER game for FUTURE games only!)
            scrim = gdf.filter(
                pl.col("play_type").is_in(["pass", "run"])
                & pl.col("epa").is_not_null()
                & pl.col("posteam").is_not_null()
                & pl.col("defteam").is_not_null()
            )
            team_game_stats: dict[str, dict[str, float]] = {}
            for team_code in (home, away):
                # Match raw abbrs in PBP
                off_df = scrim.filter(pl.col("posteam").map_elements(_norm_team, return_dtype=pl.Utf8) == team_code)
                def_df = scrim.filter(pl.col("defteam").map_elements(_norm_team, return_dtype=pl.Utf8) == team_code)
                n_off = off_df.height
                n_def = def_df.height
                if n_off == 0 or n_def == 0:
                    continue

                off_epa = float(off_df["epa"].mean() or 0.0)
                def_epa = float(def_df["epa"].mean() or 0.0)
                off_sr = float(off_df["success"].mean() or 0.45) if "success" in off_df.columns else 0.45
                def_sr = float(def_df["success"].mean() or 0.45) if "success" in def_df.columns else 0.45

                # Explosive play rate: pass >= 20 yds OR run >= 10 yds
                off_exp = float(
                    off_df.filter(
                        ((pl.col("play_type") == "pass") & (pl.col("yards_gained") >= 20))
                        | ((pl.col("play_type") == "run") & (pl.col("yards_gained") >= 10))
                    ).height
                    / max(1, n_off)
                )
                def_exp = float(
                    def_df.filter(
                        ((pl.col("play_type") == "pass") & (pl.col("yards_gained") >= 20))
                        | ((pl.col("play_type") == "run") & (pl.col("yards_gained") >= 10))
                    ).height
                    / max(1, n_def)
                )

                # Red zone TD efficiency (drives entering <= 20 yds that score a TD)
                off_rz = off_df.filter(pl.col("yardline_100").is_not_null() & (pl.col("yardline_100") <= 20))
                if off_rz.height > 0 and "drive" in off_rz.columns:
                    rz_drives = max(1, off_rz["drive"].n_unique())
                    rz_tds = int(off_rz["touchdown"].fill_null(0).sum() or 0)
                    rz_td_rate = min(1.0, rz_tds / rz_drives)
                else:
                    rz_td_rate = 0.56

                def_rz = def_df.filter(pl.col("yardline_100").is_not_null() & (pl.col("yardline_100") <= 20))
                if def_rz.height > 0 and "drive" in def_rz.columns:
                    def_rz_drives = max(1, def_rz["drive"].n_unique())
                    def_rz_tds = int(def_rz["touchdown"].fill_null(0).sum() or 0)
                    def_rz_td_rate = min(1.0, def_rz_tds / def_rz_drives)
                else:
                    def_rz_td_rate = 0.56

                # 1H EPA
                off_1h_df = off_df.filter(pl.col("qtr").is_not_null() & (pl.col("qtr").cast(pl.Int64) <= 2))
                def_1h_df = def_df.filter(pl.col("qtr").is_not_null() & (pl.col("qtr").cast(pl.Int64) <= 2))
                off_1h_epa = float(off_1h_df["epa"].mean() or off_epa) if off_1h_df.height > 0 else off_epa
                def_1h_epa = float(def_1h_df["epa"].mean() or def_epa) if def_1h_df.height > 0 else def_epa

                is_h = team_code == home
                team_game_stats[team_code] = {
                    "off_epa": off_epa,
                    "def_epa": def_epa,
                    "off_sr": off_sr,
                    "def_sr": def_sr,
                    "off_exp": off_exp,
                    "def_exp": def_exp,
                    "rz_td_rate": rz_td_rate,
                    "def_rz_td_rate": def_rz_td_rate,
                    "off_1h_epa": off_1h_epa,
                    "def_1h_epa": def_1h_epa,
                    "plays": float(n_off),
                    "tds": float(home_td_cnt if is_h else away_td_cnt),
                    "fgs": float(home_fg_cnt if is_h else away_fg_cnt),
                    "scored_first": 1.0 if first_scorer_team == team_code else 0.0,
                    "q1_pts": float(q_home[0] + 0.5 * q_away[0] if is_h else q_away[0] + 0.5 * q_home[0]),
                    "q2_pts": float(q_home[1] + 0.5 * q_away[1] if is_h else q_away[1] + 0.5 * q_home[1]),
                    "q3_pts": float(q_home[2] + 0.5 * q_away[2] if is_h else q_away[2] + 0.5 * q_home[2]),
                    "q4_pts": float(q_home[3] + 0.5 * q_away[3] if is_h else q_away[3] + 0.5 * q_home[3]),
                }

            if home not in team_game_stats or away not in team_game_stats:
                continue

            raw_games.append(
                {
                    "game_id": gid,
                    "season": season,
                    "week": week,
                    "gameday": gameday,
                    "home": home,
                    "away": away,
                    # Targets
                    "home_score": home_score,
                    "away_score": away_score,
                    "margin_ft": home_score - away_score,
                    "total_ft": home_score + away_score,
                    "margin_1h": h1_home - h1_away,
                    "total_1h": h1_home + h1_away,
                    "total_tds": total_tds,
                    "total_fgs": home_fg_cnt + away_fg_cnt,
                    "first_score_cls": first_score_cls,
                    "hq_cls": hq_cls,
                    "q_tot": q_tot,
                    # Market & Context
                    "mkt_home_margin": spread_home_fav,  # + means home favored
                    "mkt_total": total_line,
                    "mkt_home_win_prob": round(ml_prob, 5),
                    "is_dome": is_dome,
                    "wind": wind,
                    "temp": temp,
                    "div_game": div_game,
                    # Post-game stats (ONLY fed into history AFTER emitting this row!)
                    "_post": team_game_stats,
                }
            )
        print(f"  Season {season}: accumulated {len(raw_games)} games so far", flush=True)

    # Sort strictly chronologically so lagging features have ZERO future leakage
    raw_games.sort(key=lambda g: (g["season"], g["week"], g["gameday"], g["game_id"]))

    # Exponentially weighted pre-game team state (with offseason regression to league mean)
    PRIORS = {
        "off_epa": 0.0,
        "def_epa": 0.0,
        "off_sr": 0.450,
        "def_sr": 0.450,
        "off_exp": 0.115,
        "def_exp": 0.115,
        "rz_td_rate": 0.575,
        "def_rz_td_rate": 0.575,
        "off_1h_epa": 0.0,
        "def_1h_epa": 0.0,
        "plays": 63.0,
        "tds": 2.55,
        "fgs": 1.60,
        "scored_first": 0.50,
        "q1_pts": 6.8,
        "q2_pts": 9.8,
        "q3_pts": 7.1,
        "q4_pts": 9.4,
    }
    team_state: dict[str, dict[str, float]] = {}
    team_games_seen: dict[str, int] = {}
    prev_season = None

    dataset: list[dict[str, Any]] = []
    for g in raw_games:
        if prev_season is not None and g["season"] != prev_season:
            # Offseason mean-reversion (keep 40% carry-over from prior season, regress 60% to league prior)
            for tc, st in team_state.items():
                for k, pr in PRIORS.items():
                    st[k] = 0.40 * st[k] + 0.60 * pr
                team_games_seen[tc] = min(team_games_seen.get(tc, 0), 4)
        prev_season = g["season"]

        h = g["home"]
        a = g["away"]
        hs = team_state.get(h, dict(PRIORS))
        as_ = team_state.get(a, dict(PRIORS))

        # Opponent-adjusted EPA (DVOA proxy): team off_epa - opp def_epa already captured in matchup diff,
        # plus we track cumulative opponent-adjusted strength directly when updating below.
        h_q_sum = max(1.0, hs["q1_pts"] + hs["q2_pts"] + hs["q3_pts"] + hs["q4_pts"])
        a_q_sum = max(1.0, as_["q1_pts"] + as_["q2_pts"] + as_["q3_pts"] + as_["q4_pts"])
        q_shares = [
            round(0.5 * (hs[f"q{qi}_pts"] / h_q_sum + as_[f"q{qi}_pts"] / a_q_sum), 4)
            for qi in (1, 2, 3, 4)
        ]

        h_td_share = (hs["tds"] + 1.8) / max(1.0, hs["tds"] + hs["fgs"] + 3.0)
        a_td_share = (as_["tds"] + 1.8) / max(1.0, as_["tds"] + as_["fgs"] + 3.0)

        # Model fair spread (matching engine/fair_line.py formula) for v1 comparison & feature
        net_epa_diff = (hs["off_epa"] - hs["def_epa"]) - (as_["off_epa"] - as_["def_epa"])
        pace_avg = 0.5 * (hs["plays"] + as_["plays"])
        fair_home_margin = net_epa_diff * pace_avg * 0.55 + 1.8
        fair_total = 44.5 + ((hs["off_epa"] + as_["def_epa"]) + (as_["off_epa"] + hs["def_epa"])) * pace_avg * 0.35

        row = {k: v for k, v in g.items() if k != "_post"}
        row["features"] = {
            "mkt_home_margin": g["mkt_home_margin"],
            "mkt_total": g["mkt_total"],
            "mkt_home_win_prob": g["mkt_home_win_prob"],
            "abs_mkt_margin": abs(g["mkt_home_margin"]),
            "fair_home_margin": round(fair_home_margin, 3),
            "fair_total": round(fair_total, 3),
            "net_epa_diff": round(net_epa_diff, 5),
            "sum_off_epa": round(hs["off_epa"] + as_["off_epa"] + hs["def_epa"] + as_["def_epa"], 5),
            "net_sr_diff": round((hs["off_sr"] - hs["def_sr"]) - (as_["off_sr"] - as_["def_sr"]), 5),
            "sum_sr": round(hs["off_sr"] + as_["off_sr"] + hs["def_sr"] + as_["def_sr"], 5),
            "net_exp_diff": round((hs["off_exp"] - hs["def_exp"]) - (as_["off_exp"] - as_["def_exp"]), 5),
            "sum_exp": round(hs["off_exp"] + as_["off_exp"] + hs["def_exp"] + as_["def_exp"], 5),
            "sum_rz_td": round(0.5 * (hs["rz_td_rate"] + as_["def_rz_td_rate"] + as_["rz_td_rate"] + hs["def_rz_td_rate"]), 5),
            "home_rz_td": round(0.5 * (hs["rz_td_rate"] + as_["def_rz_td_rate"]), 5),
            "away_rz_td": round(0.5 * (as_["rz_td_rate"] + hs["def_rz_td_rate"]), 5),
            "net_1h_epa_diff": round((hs["off_1h_epa"] - hs["def_1h_epa"]) - (as_["off_1h_epa"] - as_["def_1h_epa"]), 5),
            "sum_1h_epa": round(hs["off_1h_epa"] + as_["off_1h_epa"] + hs["def_1h_epa"] + as_["def_1h_epa"], 5),
            "pace_avg": round(pace_avg, 2),
            "sum_td_pg": round(hs["tds"] + as_["tds"], 3),
            "home_td_share": round(h_td_share, 4),
            "away_td_share": round(a_td_share, 4),
            "home_first_score_rate": round(hs["scored_first"], 4),
            "away_first_score_rate": round(as_["scored_first"], 4),
            "q1_share": q_shares[0],
            "q2_share": q_shares[1],
            "q3_share": q_shares[2],
            "q4_share": q_shares[3],
            "is_dome": float(g["is_dome"]),
            "wind_high": 1.0 if g["wind"] >= 15.0 else 0.0,
            "div_game": float(g["div_game"]),
        }
        dataset.append(row)

        # NOW update pre-game state with actual post-game observations (strictly causal!)
        # Opponent-adjusted EPA update: subtract opponent's pre-game defensive/offensive quality!
        h_post = g["_post"][h]
        a_post = g["_post"][a]
        h_opp_def_pre = as_["def_epa"]
        h_opp_off_pre = as_["off_epa"]
        a_opp_def_pre = hs["def_epa"]
        a_opp_off_pre = hs["off_epa"]

        for tc, post, opp_def, opp_off in (
            (h, h_post, h_opp_def_pre, h_opp_off_pre),
            (a, a_post, a_opp_def_pre, a_opp_off_pre),
        ):
            cur = dict(team_state.get(tc, PRIORS))
            n_prev = team_games_seen.get(tc, 0)
            alpha = max(0.16, 1.0 / (n_prev + 3.0))  # Smooth empirical Bayes EWMA
            adj_post = dict(post)
            # Opponent-adjust EPA (DVOA-style)
            adj_post["off_epa"] = post["off_epa"] - opp_def
            adj_post["def_epa"] = post["def_epa"] - opp_off
            for k in PRIORS:
                cur[k] = (1.0 - alpha) * cur[k] + alpha * adj_post[k]
            team_state[tc] = cur
            team_games_seen[tc] = n_prev + 1

    cache_dir.mkdir(parents=True, exist_ok=True)
    dataset_cache.write_text(json.dumps(dataset), encoding="utf-8")
    print(f"Saved {len(dataset)} games to {dataset_cache}", flush=True)
    return dataset


# =============================================================================
# Pure-NumPy L2-Regularized Multinomial Logistic Regression + Metrics
# =============================================================================

def _softmax(z: np.ndarray) -> np.ndarray:
    z_shift = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z_shift)
    return e / np.sum(e, axis=1, keepdims=True)


def multiclass_log_loss(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y_true)), y_true], 1e-9, 1.0)
    return float(-np.mean(np.log(p)))


def multiclass_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    n, k = probs.shape
    onehot = np.zeros((n, k), dtype=np.float64)
    onehot[np.arange(n), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def top1_accuracy(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean(np.argmax(probs, axis=1) == y_true))


def bootstrap_logloss_diff_ci(
    y_true: np.ndarray,
    probs_new: np.ndarray,
    probs_base: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean_delta, ci_lo, ci_hi) where negative delta means probs_new beats probs_base."""
    ll_new = -np.log(np.clip(probs_new[np.arange(len(y_true)), y_true], 1e-9, 1.0))
    ll_base = -np.log(np.clip(probs_base[np.arange(len(y_true)), y_true], 1e-9, 1.0))
    diff = ll_new - ll_base
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = np.mean(diff[idx], axis=1)
    return (
        float(np.mean(diff)),
        float(np.percentile(boot_means, 2.5)),
        float(np.percentile(boot_means, 97.5)),
    )


def class_prior(labels: list[int] | np.ndarray, n_classes: int) -> np.ndarray:
    """Laplace-smoothed empirical class frequencies (no-information baseline)."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=n_classes).astype(np.float64) + 1.0
    return counts / float(np.sum(counts))


def pooled_feature_selection(
    y: np.ndarray,
    seasons: np.ndarray,
    preds_by_set: dict[str, np.ndarray],
    test_seasons: list[int],
) -> str:
    """Legacy rule: pick the set with the lowest log-loss over ALL test seasons pooled.
    Fine for choosing the production model, but optimistic if its score is reported as OOS."""
    mask = np.isin(seasons, test_seasons)
    return min(preds_by_set.keys(), key=lambda k: multiclass_log_loss(y[mask], preds_by_set[k][mask]))


def nested_feature_selection(
    y: np.ndarray,
    seasons: np.ndarray,
    preds_by_set: dict[str, np.ndarray],
    test_seasons: list[int],
) -> dict[int, str]:
    """For each test season S, choose the feature set using ONLY walk-forward predictions of
    seasons < S (each made by a model trained on even earlier seasons). Season S never
    influences its own model choice."""
    chosen: dict[int, str] = {}
    for s in test_seasons:
        past = seasons < s
        if not np.any(past):
            raise ValueError(f"No prior walk-forward season available to select features for {s}")
        chosen[int(s)] = min(
            preds_by_set.keys(),
            key=lambda k: multiclass_log_loss(y[past], preds_by_set[k][past]),
        )
    return chosen


def apply_selection(
    seasons: np.ndarray,
    preds_by_set: dict[str, np.ndarray],
    chosen: dict[int, str],
) -> np.ndarray:
    """Stack the predictions of the per-season chosen set, in row order, for the chosen seasons."""
    mask = np.isin(seasons, list(chosen.keys()))
    sample = next(iter(preds_by_set.values()))
    out = np.zeros_like(sample)
    for s, name in chosen.items():
        cur = seasons == s
        out[cur] = preds_by_set[name][cur]
    return out[mask]


def paired_logloss_comparison(
    y: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    name_a: str,
    name_b: str,
) -> dict[str, Any]:
    """Log-loss of two prediction sets on the same games plus a paired bootstrap 95% CI of (a - b).
    Negative delta means `a` is better; the gain is significant only if the CI excludes 0."""
    delta, lo, hi = bootstrap_logloss_diff_ci(y, probs_a, probs_b)
    return {
        f"logloss_{name_a}": round(multiclass_log_loss(y, probs_a), 5),
        f"logloss_{name_b}": round(multiclass_log_loss(y, probs_b), 5),
        "delta": round(delta, 5),
        "ci95": [round(lo, 5), round(hi, 5)],
        "significant": bool(hi < 0.0 or lo > 0.0),
    }


class QuestionEval:
    """Walk-forward predictions of one question over EVAL_SEASONS, scored on TEST_SEASONS only.

    - `pooled_best`: legacy choice (best pooled OOS log-loss); its score is not an honest OOS estimate.
    - `production_name`: the live model (`production_name` argument if given, else `pooled_best`).
    - `v2_nested`: per test season, the set chosen using only earlier seasons (honest OOS).
    """

    def __init__(
        self,
        y: list[int],
        seasons: list[int],
        v1_preds: list[np.ndarray],
        market_preds: list[np.ndarray],
        prior_preds: list[np.ndarray],
        preds_by_set: dict[str, list[np.ndarray]],
        test_seasons: list[int] = TEST_SEASONS,
        production_name: str | None = None,
        production_preds: list[np.ndarray] | None = None,
    ) -> None:
        self.y_all = np.asarray(y, dtype=np.int64)
        self.seasons = np.asarray(seasons, dtype=np.int64)
        self.test_seasons = list(test_seasons)
        self.mask = np.isin(self.seasons, self.test_seasons)
        self.y_test = self.y_all[self.mask]
        self.seasons_test = self.seasons[self.mask]
        self.v1 = np.vstack(v1_preds)[self.mask]
        self.market = np.vstack(market_preds)[self.mask]
        self.prior = np.vstack(prior_preds)[self.mask]
        self.preds_by_set = {k: np.vstack(v) for k, v in preds_by_set.items()}
        self.pooled_best = pooled_feature_selection(self.y_all, self.seasons, self.preds_by_set, self.test_seasons)
        self.v2_pooled = self.preds_by_set[self.pooled_best][self.mask]
        if production_name is not None and production_name not in self.preds_by_set:
            raise ValueError(f"Unknown production feature set {production_name!r}; options: {list(self.preds_by_set)}")
        self.production_name = production_name or self.pooled_best
        self.production = (
            np.vstack(production_preds)[self.mask]
            if production_preds is not None
            else self.preds_by_set[self.production_name][self.mask]
        )
        self.nested_choice = nested_feature_selection(self.y_all, self.seasons, self.preds_by_set, self.test_seasons)
        self.v2_nested = apply_selection(self.seasons, self.preds_by_set, self.nested_choice)
        self.extra: dict[str, Any] = {}


class MultinomialLogReg:
    """Fast, exact pure-NumPy L2-regularized multinomial logistic regression via Adam + L-BFGS-like Newton polish."""

    def __init__(self, n_classes: int, l2: float = 2.0) -> None:
        self.n_classes = n_classes
        self.l2 = l2
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.W_: np.ndarray | None = None
        self.b_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultinomialLogReg":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        n, d = X.shape
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        Xs = (X - self.mean_) / self.std_

        K = self.n_classes
        onehot = np.zeros((n, K), dtype=np.float64)
        onehot[np.arange(n), y] = 1.0

        # Initialize bias to log empirical class priors
        priors = np.clip(np.mean(onehot, axis=0), 1e-4, 1.0)
        W = np.zeros((d, K), dtype=np.float64)
        b = np.log(priors) - np.mean(np.log(priors))

        # Backtracking gradient descent with Nesterov momentum (convex -> unique global minimum!)
        lr = 0.6
        vW = np.zeros_like(W)
        vb = np.zeros_like(b)
        lam = self.l2 / max(1, n)

        for it in range(500):
            W_look = W + 0.85 * vW
            b_look = b + 0.85 * vb
            logits = Xs @ W_look + b_look
            P = _softmax(logits)
            diff = (P - onehot) / n
            gW = Xs.T @ diff + lam * W_look
            gb = np.sum(diff, axis=0)
            vW = 0.85 * vW - lr * gW
            vb = 0.85 * vb - lr * gb
            W += vW
            b += vb
            if it > 20 and np.max(np.abs(gW)) < 1e-6 and np.max(np.abs(gb)) < 1e-6:
                break

        self.W_ = W
        self.b_ = b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None and self.W_ is not None and self.b_ is not None
        Xs = (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_
        return _softmax(Xs @ self.W_ + self.b_)

    def to_dict(self, feature_names: list[str]) -> dict[str, Any]:
        assert self.mean_ is not None and self.std_ is not None and self.W_ is not None and self.b_ is not None
        return {
            "feature_names": feature_names,
            "mean": [round(float(v), 6) for v in self.mean_],
            "std": [round(float(v), 6) for v in self.std_],
            "W": [[round(float(v), 6) for v in row] for row in self.W_],
            "b": [round(float(v), 6) for v in self.b_],
            "l2": self.l2,
        }


class RidgeRegressor:
    """Closed-form L2-regularized linear regression (exact optimal market + stats blend)."""

    def __init__(self, l2: float = 10.0) -> None:
        self.l2 = l2
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegressor":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        Xs = (X - self.mean_) / self.std_
        self.b_ = float(np.mean(y))
        yc = y - self.b_
        d = Xs.shape[1]
        self.w_ = np.linalg.solve(Xs.T @ Xs + self.l2 * np.eye(d), Xs.T @ yc)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None and self.w_ is not None
        Xs = (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_
        return Xs @ self.w_ + self.b_

    def to_dict(self, feature_names: list[str]) -> dict[str, Any]:
        assert self.mean_ is not None and self.std_ is not None and self.w_ is not None
        return {
            "feature_names": feature_names,
            "mean": [round(float(v), 6) for v in self.mean_],
            "std": [round(float(v), 6) for v in self.std_],
            "w": [round(float(v), 6) for v in self.w_],
            "b": round(float(self.b_), 6),
            "l2": self.l2,
        }


# =============================================================================
# Empirical Discrete NFL Key-Number Distribution (supports ANY weekly cutoffs!)
# =============================================================================

def fit_nfl_margin_key_multipliers(train_rows: list[dict[str, Any]], max_abs: int = 45) -> dict[str, Any]:
    """
    Learn NFL integer-margin key-number frequency multipliers directly from historical games.
    For each integer m in [-max_abs..max_abs], computes observed frequency / smooth normal density
    (shrunk via Dirichlet prior toward 1.0 so rare margins don't overfit, while key numbers
    ±3, ±7, ±6, ±10, ±4, ±14 capture their exact real-world NFL probability spikes!).
    """
    margins = np.array([r["margin_ft"] for r in train_rows], dtype=np.int64)
    mus = np.array([r["mkt_home_margin"] for r in train_rows], dtype=np.float64)
    sigma = float(np.std(margins - mus))

    # Symmetric multipliers on |m| (since key numbers 3, 7, 6, 10, 4, 14 apply equally to home or away!)
    obs_abs = np.zeros(max_abs + 1, dtype=np.float64)
    exp_abs = np.zeros(max_abs + 1, dtype=np.float64)
    grid = np.arange(-max_abs, max_abs + 1, dtype=np.float64)

    for m_val, mu_val in zip(margins, mus):
        am = min(max_abs, abs(int(m_val)))
        obs_abs[am] += 1.0
        # Smooth continuous Gaussian density over integers
        dens = np.exp(-0.5 * ((grid - mu_val) / sigma) ** 2)
        dens /= np.sum(dens)
        for g_idx, g_val in enumerate(grid):
            exp_abs[int(abs(g_val))] += dens[g_idx]

    # Empirical Bayes shrinkage (pseudo-count = 18 expected games per |m|)
    pseudo = 18.0
    mult = np.ones(max_abs + 1, dtype=np.float64)
    for k in range(max_abs + 1):
        if k == 0:
            # OT ties in NFL (~0.3% of all games)
            mult[k] = max(0.02, (obs_abs[k] + 0.5) / (exp_abs[k] + 15.0))
        else:
            mult[k] = (obs_abs[k] + pseudo) / (exp_abs[k] + pseudo)

    return {
        "sigma_margin": round(sigma, 3),
        "abs_margin_multipliers": [round(float(v), 4) for v in mult],
    }


def predict_margin_pmf(mu: float, sigma: float, abs_mult: list[float], resolve_ties: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Exact discrete PMF over integer margins [-max_abs..max_abs] with real NFL key-number spikes."""
    max_abs = len(abs_mult) - 1
    grid = np.arange(-max_abs, max_abs + 1, dtype=np.int64)
    mult_arr = np.array([abs_mult[abs(int(m))] for m in grid], dtype=np.float64)
    raw = np.exp(-0.5 * ((grid - mu) / sigma) ** 2) * mult_arr
    if resolve_ties:
        # Redistribute tiny OT-tie mass proportionally to ±3 / ±6
        zero_idx = max_abs
        tie_mass = raw[zero_idx]
        raw[zero_idx] = 0.0
        p_home_ot = 0.5 + min(0.12, max(-0.12, mu * 0.015))
        raw[zero_idx + 3] += tie_mass * p_home_ot * 0.67
        raw[zero_idx + 6] += tie_mass * p_home_ot * 0.33
        raw[zero_idx - 3] += tie_mass * (1.0 - p_home_ot) * 0.67
        raw[zero_idx - 6] += tie_mass * (1.0 - p_home_ot) * 0.33
    pmf = raw / np.sum(raw)
    return grid, pmf


def anchor_margin_pmf_to_win_prob(
    grid: np.ndarray,
    pmf: np.ndarray,
    target_home_prob: float,
) -> np.ndarray:
    """Anchor total positive (home win) vs negative (away win) mass to no-vig mkt_home_win_prob
    while preserving conditional NFL key-number shape within each side."""
    t_home = float(min(0.97, max(0.03, target_home_prob)))
    t_away = 1.0 - t_home
    out = np.asarray(pmf, dtype=np.float64).copy()
    pos_mask = grid > 0
    neg_mask = grid < 0
    pos_sum = float(np.sum(out[pos_mask]))
    neg_sum = float(np.sum(out[neg_mask]))
    if pos_sum > 1e-12 and neg_sum > 1e-12:
        tie_mass = float(np.sum(out[grid == 0]))
        non_tie = max(1e-9, 1.0 - tie_mass)
        out[pos_mask] *= (t_home * non_tie) / pos_sum
        out[neg_mask] *= (t_away * non_tie) / neg_sum
        out /= float(np.sum(out))
    return out


class ResidualRidgeRegressor:
    """
    Market-anchored residual Ridge regression:
      y_hat = anchor + bias + Ridge(extra_features)
    Preserves the exact 1.00 no-vig market slope (zero shrinkage bias on the market anchor!)
    while allowing statistical features (Success Rate, EPA, Red Zone TD%, Pace, Dome/Wind)
    to contribute additive corrections only when they genuinely improve out-of-sample Log-Loss.
    """

    def __init__(self, anchor_scale: float = 1.0, l2: float = 250.0) -> None:
        self.anchor_scale = anchor_scale
        self.l2 = l2
        self.bias_: float = 0.0
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.w_: np.ndarray | None = None

    def fit(self, anchor: np.ndarray, X_extra: np.ndarray | None, y: np.ndarray) -> "ResidualRidgeRegressor":
        anchor = np.asarray(anchor, dtype=np.float64) * self.anchor_scale
        y = np.asarray(y, dtype=np.float64)
        resid = y - anchor
        self.bias_ = float(np.mean(resid))
        if X_extra is None or X_extra.shape[1] == 0:
            self.mean_ = np.zeros(0, dtype=np.float64)
            self.std_ = np.ones(0, dtype=np.float64)
            self.w_ = np.zeros(0, dtype=np.float64)
            return self
        X = np.asarray(X_extra, dtype=np.float64)
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        Xs = (X - self.mean_) / self.std_
        rc = resid - self.bias_
        d = Xs.shape[1]
        self.w_ = np.linalg.solve(Xs.T @ Xs + self.l2 * np.eye(d), Xs.T @ rc)
        return self

    def predict(self, anchor: np.ndarray, X_extra: np.ndarray | None = None) -> np.ndarray:
        base = np.asarray(anchor, dtype=np.float64) * self.anchor_scale + self.bias_
        if self.w_ is None or len(self.w_) == 0 or X_extra is None:
            return base
        assert self.mean_ is not None and self.std_ is not None
        Xs = (np.asarray(X_extra, dtype=np.float64) - self.mean_) / self.std_
        return base + Xs @ self.w_

    def to_dict(self, anchor_name: str, extra_feature_names: list[str]) -> dict[str, Any]:
        assert self.mean_ is not None and self.std_ is not None and self.w_ is not None
        return {
            "anchor_name": anchor_name,
            "anchor_scale": round(float(self.anchor_scale), 6),
            "bias": round(float(self.bias_), 6),
            "feature_names": extra_feature_names,
            "mean": [round(float(v), 6) for v in self.mean_],
            "std": [round(float(v), 6) for v in self.std_],
            "w": [round(float(v), 6) for v in self.w_],
            "l2": self.l2,
        }


def fit_nfl_total_key_multipliers(
    train_rows: list[dict[str, Any]],
    key_col: str,
    anchor_scale: float = 1.0,
    max_pts: int = 90,
    zero_bias: bool = False,
) -> dict[str, Any]:
    """Fit empirical NFL integer-total key-number multipliers & residual std (captures 37, 41, 44, 47, 51 & 1H 17, 20, 24 spikes)."""
    totals = np.array([r[key_col] for r in train_rows], dtype=np.int64)
    mus = np.array([r["mkt_total"] * anchor_scale for r in train_rows], dtype=np.float64)
    bias = 0.0 if zero_bias else float(np.mean(totals - mus))
    sigma = float(np.sqrt(np.mean((totals - (mus + bias)) ** 2))) if zero_bias else float(np.std(totals - (mus + bias)))

    grid = np.arange(0, max_pts + 1, dtype=np.float64)
    obs = np.zeros(max_pts + 1, dtype=np.float64)
    exp = np.zeros(max_pts + 1, dtype=np.float64)
    for t_val, mu_val in zip(totals, mus + bias):
        obs[min(max_pts, max(0, int(t_val)))] += 1.0
        dens = np.exp(-0.5 * ((grid - mu_val) / sigma) ** 2)
        dens /= np.sum(dens)
        exp += dens

    # Empirical Bayes shrinkage (stronger shrinkage on wider full-game total range)
    pseudo = 75.0 if max_pts > 70 else 28.0
    mult = np.ones(max_pts + 1, dtype=np.float64)
    for k in range(max_pts + 1):
        if k in (1, 4):
            mult[k] = 0.01  # Virtually impossible NFL total
        elif k in (2, 5):
            mult[k] = 0.05  # Safety-only ultra-rare total
        else:
            mult[k] = (obs[k] + pseudo) / (exp[k] + pseudo)

    return {
        "bias": round(bias, 3),
        "sigma": round(sigma, 3),
        "max_pts": max_pts,
        "total_multipliers": [round(float(v), 4) for v in mult],
    }


def predict_total_pmf(
    mu: float,
    sigma: float,
    total_mult: list[float] | None = None,
    max_pts: int = 90,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact discrete PMF over integer totals [0..max_pts] with calibrated NFL key-total multipliers."""
    if total_mult is not None:
        max_pts = len(total_mult) - 1
        weight = np.asarray(total_mult, dtype=np.float64)
    else:
        weight = np.ones(max_pts + 1, dtype=np.float64)
        weight[1] = 0.01
        weight[2] = 0.05
        weight[4] = 0.01
        weight[5] = 0.05
    grid = np.arange(0, max_pts + 1, dtype=np.int64)
    raw = np.exp(-0.5 * ((grid - mu) / sigma) ** 2) * weight
    pmf = raw / np.sum(raw)
    return grid, pmf


def negbin_pmf(k_vals: np.ndarray, mean: float, r_disp: float) -> np.ndarray:
    """Negative Binomial PMF (handles NFL TD overdispersion cleanly vs rigid Poisson!)."""
    mean = max(0.5, float(mean))
    p = r_disp / (r_disp + mean)
    log_p = np.zeros(len(k_vals), dtype=np.float64)
    for i, k in enumerate(k_vals):
        ki = int(k)
        log_coeff = math.lgamma(ki + r_disp) - math.lgamma(r_disp) - math.lgamma(ki + 1)
        log_p[i] = log_coeff + r_disp * math.log(p) + ki * math.log(1.0 - p)
    probs = np.exp(log_p)
    return probs


def cmp_pmf(k_vals: np.ndarray, mean: float, nu: float) -> np.ndarray:
    """Mean-parameterized Conway-Maxwell-Poisson (CMP) PMF: P(K=k) ∝ λ^k / (k!)^ν.
    Captures NFL TD/FG underdispersion (ν > 1) cleanly while matching E[K] = mean exactly."""
    mu = max(0.5, float(mean))
    nu_c = min(4.0, max(0.5, float(nu)))
    k_max = int(k_vals[-1])
    k_ext_max = max(k_max, 24)
    k_ext = np.arange(0, k_ext_max + 1, dtype=np.float64)
    log_fact = np.array([math.lgamma(int(k) + 1) for k in k_ext], dtype=np.float64)

    # Asymptotic CMP starting point for log(λ) given target mean μ and dispersion ν
    log_lam = nu_c * math.log(max(0.25, mu + (nu_c - 1.0) / (2.0 * nu_c)))
    probs_ext = np.empty_like(k_ext)
    for _ in range(15):
        lu = k_ext * log_lam - nu_c * log_fact
        lu -= float(np.max(lu))
        w = np.exp(lu)
        probs_ext = w / float(np.sum(w))
        e_k = float(np.sum(k_ext * probs_ext))
        err = e_k - mu
        if abs(err) < 1e-7:
            break
        var_k = float(np.sum(((k_ext - e_k) ** 2) * probs_ext))
        step = max(-2.0, min(2.0, err / max(1e-6, var_k)))
        log_lam -= step

    out = probs_ext[: len(k_vals)].copy()
    if k_ext_max > k_max:
        out[-1] += float(np.sum(probs_ext[len(k_vals) :]))
    out /= float(np.sum(out))
    return out


def fit_cmp_nu(y_arr: np.ndarray, mu_arr: np.ndarray, max_k: int) -> float:
    """Fit CMP dispersion parameter ν by discrete MLE strictly inside the training fold."""
    y_int = np.clip(np.asarray(y_arr, dtype=np.int64), 0, max_k)
    mu_vec = np.maximum(0.5, np.asarray(mu_arr, dtype=np.float64))
    k_ext_max = max(max_k, 24)
    k_ext = np.arange(0, k_ext_max + 1, dtype=np.float64)
    log_fact = np.array([math.lgamma(int(k) + 1) for k in k_ext], dtype=np.float64)
    n_rows = len(y_int)
    row_idx = np.arange(n_rows, dtype=np.int64)

    def eval_nll(nu_val: float) -> float:
        log_lam = nu_val * np.log(np.maximum(0.25, mu_vec + (nu_val - 1.0) / (2.0 * nu_val)))
        probs = np.empty((n_rows, len(k_ext)), dtype=np.float64)
        for _ in range(12):
            lu = log_lam[:, None] * k_ext[None, :] - nu_val * log_fact[None, :]
            lu -= np.max(lu, axis=1, keepdims=True)
            w = np.exp(lu)
            probs = w / np.sum(w, axis=1, keepdims=True)
            e_k = probs @ k_ext
            err = e_k - mu_vec
            if float(np.max(np.abs(err))) < 1e-6:
                break
            var_k = np.sum(((k_ext[None, :] - e_k[:, None]) ** 2) * probs, axis=1)
            step = np.clip(err / np.maximum(1e-6, var_k), -2.0, 2.0)
            log_lam -= step
        if k_ext_max > max_k:
            p_trunc = probs[:, : max_k + 1].copy()
            p_trunc[:, -1] += np.sum(probs[:, max_k + 1 :], axis=1)
        else:
            p_trunc = probs
        p_y = np.maximum(1e-12, p_trunc[row_idx, y_int])
        return float(-np.mean(np.log(p_y)))

    coarse_grid = np.arange(0.80, 2.21, 0.05)
    best_nu = float(min(coarse_grid, key=eval_nll))
    fine_grid = np.arange(max(0.75, best_nu - 0.05), min(2.25, best_nu + 0.051), 0.01)
    best_nu = float(min(fine_grid, key=eval_nll))
    return round(best_nu, 3)


# =============================================================================
# Target Binning Helpers (Default Noviquiniela Classes)
# =============================================================================

def bin_winning_margin(m: int) -> int:
    # For rare OT ties (m==0), assign closest non-tie bucket (home 1-4 or away 1-4)
    if m <= -10:
        return 2
    if m <= -5:
        return 1
    if m <= -1:
        return 0
    if m == 0:
        return 3
    if m <= 4:
        return 3
    if m <= 9:
        return 4
    return 5


def bin_ht_ft(m1h: int, mft: int) -> int:
    if m1h < 0 and mft < 0:
        return 0  # AWAY-AWAY
    if m1h < 0 and mft > 0:
        return 1  # AWAY-HOME
    if m1h > 0 and mft < 0:
        return 2  # HOME-AWAY
    if m1h > 0 and mft > 0:
        return 3  # HOME-HOME
    return 4  # OTROS (HT tie or FT tie)


def bin_total_tds(tds: int) -> int:
    if tds <= 2:
        return 0
    if tds == 3:
        return 1
    if tds == 4:
        return 2
    if tds == 5:
        return 3
    if tds == 6:
        return 4
    return 5


def bin_total_fgs(fgs: int) -> int:
    if fgs <= 0:
        return 0
    if fgs == 1:
        return 1
    if fgs == 2:
        return 2
    if fgs == 3:
        return 3
    if fgs == 4:
        return 4
    return 5


def bin_total_pts(tot: int) -> int:
    if tot <= 34:
        return 0
    if tot <= 41:
        return 1
    if tot <= 48:
        return 2
    if tot <= 55:
        return 3
    return 4


def bin_total_1h(tot1h: int) -> int:
    if tot1h <= 17:
        return 0
    if tot1h <= 21:
        return 1
    if tot1h <= 25:
        return 2
    if tot1h <= 29:
        return 3
    return 4


def _pmf_to_wm_6(grid: np.ndarray, pmf: np.ndarray) -> np.ndarray:
    return np.array(
        [
            float(np.sum(pmf[(grid <= -1) & (grid >= -4)])),
            float(np.sum(pmf[(grid <= -5) & (grid >= -9)])),
            float(np.sum(pmf[grid <= -10])),
            float(np.sum(pmf[(grid >= 1) & (grid <= 4)])),
            float(np.sum(pmf[(grid >= 5) & (grid <= 9)])),
            float(np.sum(pmf[grid >= 10])),
        ],
        dtype=np.float64,
    )


def _pmf_to_5bands(grid: np.ndarray, pmf: np.ndarray, cuts: tuple[int, int, int, int]) -> np.ndarray:
    c1, c2, c3, c4 = cuts
    return np.array(
        [
            float(np.sum(pmf[grid <= c1])),
            float(np.sum(pmf[(grid > c1) & (grid <= c2)])),
            float(np.sum(pmf[(grid > c2) & (grid <= c3)])),
            float(np.sum(pmf[(grid > c3) & (grid <= c4)])),
            float(np.sum(pmf[grid > c4])),
        ],
        dtype=np.float64,
    )


def _extract_X(rows: list[dict[str, Any]], names: list[str]) -> np.ndarray:
    return np.array([[float(r["features"][k]) for k in names] for r in rows], dtype=np.float64)


# =============================================================================
# Walk-Forward Experiment & Calibration Per Question
# =============================================================================

def run_walk_forward_and_calibrate(
    dataset: list[dict[str, Any]],
    production_overrides: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    prod_sets: dict[str, str | None] = {**PRODUCTION_FEATURE_SETS, **(production_overrides or {})}
    unknown = set(prod_sets) - set(PRODUCTION_FEATURE_SETS)
    if unknown:
        raise ValueError(f"Unknown question(s) in production overrides: {sorted(unknown)}")
    print(f"\nRunning strict chronological walk-forward validation on {TEST_SEASONS}...", flush=True)

    # Filter out rare tie games for winning_margin (1,950+ decisive games)
    test_mask_seasons = set(TEST_SEASONS)
    n_oos = sum(1 for r in dataset if r["season"] in test_mask_seasons)
    print(f"Total dataset: {len(dataset)} games | Out-of-sample walk-forward test games: {n_oos}", flush=True)

    # -------------------------------------------------------------------------
    # 1. WINNING MARGIN (Market-Anchored Residual Ridge + NFL Key-Number Multipliers)
    # -------------------------------------------------------------------------
    wm_extra_sets: dict[str, list[str]] = {
        "market_novig_key_nums": [],
        "market_epa": ["net_epa_diff"],
        "market_epa_sr": ["net_epa_diff", "net_sr_diff"],
        "market_full_dvoa_proxy": ["net_epa_diff", "net_sr_diff", "net_exp_diff", "div_game"],
    }

    wm_oos_y: list[int] = []
    wm_seasons: list[int] = []
    wm_preds_v1: list[np.ndarray] = []
    wm_preds_m0: list[np.ndarray] = []
    wm_preds_prior: list[np.ndarray] = []
    wm_preds_by_set: dict[str, list[np.ndarray]] = {k: [] for k in wm_extra_sets}
    # Same models WITHOUT the moneyline win-prob anchoring (ablation)
    wm_preds_by_set_noanchor: dict[str, list[np.ndarray]] = {k: [] for k in wm_extra_sets}

    for s in EVAL_SEASONS:
        tr = [r for r in dataset if r["season"] < s]
        te = [r for r in dataset if r["season"] == s]
        key_fit = fit_nfl_margin_key_multipliers(tr)
        sigma_tr = key_fit["sigma_margin"]
        mult_tr = key_fit["abs_margin_multipliers"]
        prior_tr = class_prior([bin_winning_margin(r["margin_ft"]) for r in tr], 6)

        anc_tr = np.array([r["mkt_home_margin"] for r in tr], dtype=np.float64)
        y_tr_margin = np.array([r["margin_ft"] for r in tr], dtype=np.float64)
        ridge_models = {}
        for fname, fcols in wm_extra_sets.items():
            X_ex = _extract_X(tr, fcols) if fcols else None
            ridge_models[fname] = ResidualRidgeRegressor(anchor_scale=1.0, l2=300.0).fit(anc_tr, X_ex, y_tr_margin)

        for r in te:
            wm_oos_y.append(bin_winning_margin(r["margin_ft"]))
            wm_seasons.append(s)
            wm_preds_prior.append(prior_tr)
            mu_v1 = 0.85 * r["features"]["fair_home_margin"] + 0.15 * r["mkt_home_margin"]
            g_v1, p_v1 = predict_margin_pmf(mu_v1, 13.5, [1.0] * 46, resolve_ties=True)
            wm_preds_v1.append(_pmf_to_wm_6(g_v1, p_v1))

            g_m0, p_m0 = predict_margin_pmf(r["mkt_home_margin"], sigma_tr, [1.0] * 46, resolve_ties=True)
            wm_preds_m0.append(_pmf_to_wm_6(g_m0, p_m0))

            anc_te = np.array([r["mkt_home_margin"]], dtype=np.float64)
            for fname, fcols in wm_extra_sets.items():
                X_ex_te = _extract_X([r], fcols) if fcols else None
                mu_hat = float(ridge_models[fname].predict(anc_te, X_ex_te)[0])
                g_k, p_k = predict_margin_pmf(mu_hat, sigma_tr, mult_tr, resolve_ties=True)
                wm_preds_by_set_noanchor[fname].append(_pmf_to_wm_6(g_k, p_k))
                p_k = anchor_margin_pmf_to_win_prob(g_k, p_k, r["mkt_home_win_prob"])
                wm_preds_by_set[fname].append(_pmf_to_wm_6(g_k, p_k))

    wm_eval = QuestionEval(
        wm_oos_y, wm_seasons, wm_preds_v1, wm_preds_m0, wm_preds_prior, wm_preds_by_set,
        production_name=prod_sets["winning_margin"],
    )
    wm_best_name = wm_eval.production_name
    # Anchoring ablation: identical nested feature choices, with vs. without win-prob anchoring
    wm_noanchor_by_set = {k: np.vstack(v) for k, v in wm_preds_by_set_noanchor.items()}
    wm_noanchor_nested = apply_selection(wm_eval.seasons, wm_noanchor_by_set, wm_eval.nested_choice)
    wm_eval.extra["anchor_ablation"] = paired_logloss_comparison(
        wm_eval.y_test, wm_eval.v2_nested, wm_noanchor_nested, "anchored", "unanchored"
    )

    final_margin_keys = fit_nfl_margin_key_multipliers(dataset)
    wm_best_cols = wm_extra_sets[wm_best_name]
    final_margin_ridge = ResidualRidgeRegressor(anchor_scale=1.0, l2=300.0).fit(
        np.array([r["mkt_home_margin"] for r in dataset], dtype=np.float64),
        _extract_X(dataset, wm_best_cols) if wm_best_cols else None,
        np.array([r["margin_ft"] for r in dataset], dtype=np.float64),
    )

    # -------------------------------------------------------------------------
    # 2. HT / FT DOUBLE RESULT (5 classes: AA, AH, HA, HH, OTROS — captures real ~10.5% HT ties!)
    # -------------------------------------------------------------------------
    htft_feature_sets = {
        "market_novig": ["mkt_home_margin", "mkt_home_win_prob", "mkt_total", "abs_mkt_margin"],
        "market_1h_epa": ["mkt_home_margin", "mkt_home_win_prob", "mkt_total", "abs_mkt_margin", "net_1h_epa_diff", "net_epa_diff"],
        "market_epa_sr": ["mkt_home_margin", "mkt_home_win_prob", "mkt_total", "abs_mkt_margin", "net_1h_epa_diff", "net_epa_diff", "net_sr_diff", "is_dome"],
    }

    htft_oos_y: list[int] = []
    htft_seasons: list[int] = []
    htft_win_probs: list[float] = []
    htft_preds_v1: list[np.ndarray] = []
    htft_preds_prior: list[np.ndarray] = []
    htft_preds_by_set: dict[str, list[np.ndarray]] = {k: [] for k in htft_feature_sets}

    for s in EVAL_SEASONS:
        tr = [r for r in dataset if r["season"] < s]
        te = [r for r in dataset if r["season"] == s]
        y_tr = np.array([bin_ht_ft(r["margin_1h"], r["margin_ft"]) for r in tr], dtype=np.int64)
        prior_tr = class_prior(y_tr, 5)
        models = {
            fname: MultinomialLogReg(n_classes=5, l2=55.0).fit(_extract_X(tr, fcols), y_tr)
            for fname, fcols in htft_feature_sets.items()
        }
        rng_v1 = np.random.default_rng(1000 + s)
        for r in te:
            htft_oos_y.append(bin_ht_ft(r["margin_1h"], r["margin_ft"]))
            htft_seasons.append(s)
            htft_win_probs.append(float(r["features"]["mkt_home_win_prob"]))
            htft_preds_prior.append(prior_tr)
            mu_full = 0.85 * r["features"]["fair_home_margin"] + 0.15 * r["mkt_home_margin"]
            mu_1h = mu_full * 0.53
            h1 = np.rint(rng_v1.normal(mu_1h, 9.6, size=4000))
            h2 = np.rint(rng_v1.normal(mu_full - mu_1h, 9.5, size=4000))
            ft = h1 + h2
            aa = np.mean((h1 < 0) & (ft < 0))
            ah = np.mean((h1 < 0) & (ft > 0))
            ha = np.mean((h1 > 0) & (ft < 0))
            hh = np.mean((h1 > 0) & (ft > 0))
            ot = max(1e-4, 1.0 - (aa + ah + ha + hh))
            htft_preds_v1.append(np.array([aa, ah, ha, hh, ot]))

            for fname, fcols in htft_feature_sets.items():
                htft_preds_by_set[fname].append(models[fname].predict_proba(_extract_X([r], fcols))[0])

    # Market baseline = fixed market-only multinomial (unconstrained yardstick).
    # Production = simple_proportional coherence projection (Daniel's 2026-12-18 product honesty decision;
    # Gate 1 edge gate remained REJECTED).
    from engine.quiniela import _enforce_htft_simple_proportional

    htft_prod_name = prod_sets["ht_ft"]
    htft_preds_prod = [
        _enforce_htft_simple_proportional(p, ph)
        for p, ph in zip(htft_preds_by_set[htft_prod_name], htft_win_probs)
    ]
    htft_eval = QuestionEval(
        htft_oos_y, htft_seasons, htft_preds_v1, htft_preds_by_set["market_novig"], htft_preds_prior, htft_preds_by_set,
        production_name=htft_prod_name,
        production_preds=htft_preds_prod,
    )
    htft_best_name = htft_eval.production_name

    final_htft_model = MultinomialLogReg(n_classes=5, l2=55.0).fit(
        _extract_X(dataset, htft_feature_sets[htft_best_name]),
        np.array([bin_ht_ft(r["margin_1h"], r["margin_ft"]) for r in dataset], dtype=np.int64),
    )

    # -------------------------------------------------------------------------
    # 3. TOTAL TOUCHDOWNS (Market-Anchored Residual Ridge + In-Fold CMP MLE, sum_rz_td pruned)
    # -------------------------------------------------------------------------
    td_extra_sets: dict[str, list[str]] = {
        "market_novig": [],
        "market_td_pg": ["sum_td_pg"],
        "market_epa_sr": ["sum_td_pg", "sum_off_epa", "sum_sr", "sum_exp", "is_dome", "wind_high"],
    }

    td_oos_y: list[int] = []
    td_seasons: list[int] = []
    td_preds_prior: list[np.ndarray] = []
    td_preds_v1: list[np.ndarray] = []
    td_preds_m0_pois: list[np.ndarray] = []
    td_preds_by_set: dict[str, list[np.ndarray]] = {k: [] for k in td_extra_sets}
    k_td_grid = np.arange(0, 18, dtype=np.int64)

    def td_dist_to_6(probs_k: np.ndarray) -> np.ndarray:
        out = np.array(
            [
                float(np.sum(probs_k[0:3])),
                float(probs_k[3]),
                float(probs_k[4]),
                float(probs_k[5]),
                float(probs_k[6]),
                float(max(1e-6, 1.0 - np.sum(probs_k[0:7]))),
            ],
            dtype=np.float64,
        )
        return out / np.sum(out)

    def fit_nb_r(y_arr: np.ndarray, mu_arr: np.ndarray) -> float:
        resid_var = float(np.mean((y_arr - mu_arr) ** 2))
        mean_mu = float(np.mean(mu_arr))
        excess = resid_var - mean_mu
        if excess <= 0.05:
            return 200.0
        return float(min(200.0, max(3.0, (mean_mu**2) / excess)))

    for s in EVAL_SEASONS:
        tr = [r for r in dataset if r["season"] < s]
        te = [r for r in dataset if r["season"] == s]
        y_tr_td = np.array([r["total_tds"] for r in tr], dtype=np.float64)
        prior_tr = class_prior([bin_total_tds(int(v)) for v in y_tr_td], 6)
        anc_tr_tot = np.array([r["mkt_total"] for r in tr], dtype=np.float64)
        td_ratio_tr = float(np.sum(y_tr_td) / max(1.0, np.sum(anc_tr_tot)))  # ~ 1 / 8.95

        ridge_td = {}
        nu_td_by_set = {}
        for fname, fcols in td_extra_sets.items():
            X_ex = _extract_X(tr, fcols) if fcols else None
            m = ResidualRidgeRegressor(anchor_scale=td_ratio_tr, l2=250.0).fit(anc_tr_tot, X_ex, y_tr_td)
            ridge_td[fname] = m
            mu_tr_td = np.maximum(1.8, m.predict(anc_tr_tot, X_ex))
            nu_td_by_set[fname] = fit_cmp_nu(y_tr_td, mu_tr_td, max_k=int(k_td_grid[-1]))

        for r in te:
            td_oos_y.append(bin_total_tds(r["total_tds"]))
            td_seasons.append(s)
            td_preds_prior.append(prior_tr)
            eff_tot_v1 = 0.85 * r["features"]["fair_total"] + 0.15 * r["mkt_total"]
            lam_v1 = 0.75 * (eff_tot_v1 / 7.85) + 0.25 * r["features"]["sum_td_pg"]
            td_preds_v1.append(td_dist_to_6(negbin_pmf(k_td_grid, lam_v1, 200.0)))

            lam_m0 = r["mkt_total"] * td_ratio_tr
            td_preds_m0_pois.append(td_dist_to_6(negbin_pmf(k_td_grid, lam_m0, 200.0)))

            anc_te = np.array([r["mkt_total"]], dtype=np.float64)
            for fname, fcols in td_extra_sets.items():
                X_ex_te = _extract_X([r], fcols) if fcols else None
                lam_hat = max(1.8, float(ridge_td[fname].predict(anc_te, X_ex_te)[0]))
                td_preds_by_set[fname].append(td_dist_to_6(cmp_pmf(k_td_grid, lam_hat, nu_td_by_set[fname])))

    td_eval = QuestionEval(
        td_oos_y, td_seasons, td_preds_v1, td_preds_m0_pois, td_preds_prior, td_preds_by_set,
        production_name=prod_sets["total_tds"],
    )
    td_best_name = td_eval.production_name

    y_all_td = np.array([r["total_tds"] for r in dataset], dtype=np.float64)
    anc_all_tot = np.array([r["mkt_total"] for r in dataset], dtype=np.float64)
    td_ratio_all = float(np.sum(y_all_td) / max(1.0, np.sum(anc_all_tot)))
    td_best_cols = td_extra_sets[td_best_name]
    X_all_td = _extract_X(dataset, td_best_cols) if td_best_cols else None
    final_td_ridge = ResidualRidgeRegressor(anchor_scale=td_ratio_all, l2=250.0).fit(
        anc_all_tot,
        X_all_td,
        y_all_td,
    )
    mu_all_td = np.maximum(1.8, final_td_ridge.predict(anc_all_tot, X_all_td))
    final_td_nu = fit_cmp_nu(y_all_td, mu_all_td, max_k=int(k_td_grid[-1]))
    final_td_r = fit_nb_r(y_all_td, mu_all_td)

    # -------------------------------------------------------------------------
    # 4. TOTAL POINTS (Full Game — UNTOUCHED) + 5. TOTAL POINTS 1H (Zero-Bias 0.495*mkt_total + Key Multipliers)
    # -------------------------------------------------------------------------
    tot_extra_sets: dict[str, list[str]] = {
        "market_novig_key_totals": [],
        "market_epa_pace": ["sum_off_epa", "pace_avg", "is_dome", "wind_high"],
        "market_full_dvoa_proxy": ["sum_off_epa", "sum_sr", "sum_exp", "sum_rz_td", "pace_avg", "is_dome", "wind_high"],
    }
    tp1h_extra_sets: dict[str, list[str]] = {
        "market_novig_key_totals": [],
    }

    tp_oos_y: list[int] = []
    tp_seasons: list[int] = []
    tp_preds_prior: list[np.ndarray] = []
    tp_preds_v1: list[np.ndarray] = []
    tp_preds_m0: list[np.ndarray] = []
    tp_preds_by_set: dict[str, list[np.ndarray]] = {k: [] for k in [*tot_extra_sets, *TP_MARKET_VARIANTS]}

    tp1h_oos_y: list[int] = []
    tp1h_preds_prior: list[np.ndarray] = []
    tp1h_preds_v1: list[np.ndarray] = []
    tp1h_preds_m0: list[np.ndarray] = []
    tp1h_preds_by_set: dict[str, list[np.ndarray]] = {k: [] for k in tp1h_extra_sets}

    for s in EVAL_SEASONS:
        tr = [r for r in dataset if r["season"] < s]
        te = [r for r in dataset if r["season"] == s]
        y_tr_ft = np.array([r["total_ft"] for r in tr], dtype=np.float64)
        prior_tr_ft = class_prior([bin_total_pts(int(r["total_ft"])) for r in tr], 5)
        prior_tr_1h = class_prior([bin_total_1h(int(r["total_1h"])) for r in tr], 5)
        anc_tr_tot = np.array([r["mkt_total"] for r in tr], dtype=np.float64)

        ft_key_fit = fit_nfl_total_key_multipliers(tr, "total_ft", anchor_scale=1.0, max_pts=90)
        ft_key_fit_zb = fit_nfl_total_key_multipliers(tr, "total_ft", anchor_scale=1.0, max_pts=90, zero_bias=True)
        h1_key_fit = fit_nfl_total_key_multipliers(tr, "total_1h", anchor_scale=0.495, max_pts=65, zero_bias=True)
        sig_ft = ft_key_fit["sigma"]
        sig_1h = h1_key_fit["sigma"]
        mult_ft = ft_key_fit["total_multipliers"]
        mult_1h = h1_key_fit["total_multipliers"]

        ridge_ft = {
            k: ResidualRidgeRegressor(anchor_scale=1.0, l2=300.0).fit(anc_tr_tot, _extract_X(tr, c) if c else None, y_tr_ft)
            for k, c in tot_extra_sets.items()
        }

        for r in te:
            tp_oos_y.append(bin_total_pts(r["total_ft"]))
            tp1h_oos_y.append(bin_total_1h(r["total_1h"]))
            tp_seasons.append(s)
            tp_preds_prior.append(prior_tr_ft)
            tp1h_preds_prior.append(prior_tr_1h)

            mu_v1_ft = 0.85 * r["features"]["fair_total"] + 0.15 * r["mkt_total"]
            g_v1, p_v1 = predict_total_pmf(mu_v1_ft, 13.7, None, 90)
            tp_preds_v1.append(_pmf_to_5bands(g_v1, p_v1, (34, 41, 48, 55)))

            g_m0, p_m0 = predict_total_pmf(r["mkt_total"], sig_ft, None, 90)
            tp_preds_m0.append(_pmf_to_5bands(g_m0, p_m0, (34, 41, 48, 55)))

            g_v1h, p_v1h = predict_total_pmf(mu_v1_ft * 0.49, 9.8, None, 65)
            tp1h_preds_v1.append(_pmf_to_5bands(g_v1h, p_v1h, (17, 21, 25, 29)))

            g_m0h, p_m0h = predict_total_pmf(r["mkt_total"] * 0.495, sig_1h, None, 65)
            tp1h_preds_m0.append(_pmf_to_5bands(g_m0h, p_m0h, (17, 21, 25, 29)))

            anc_te = np.array([r["mkt_total"]], dtype=np.float64)
            for fname, fcols in tot_extra_sets.items():
                X_ex_te = _extract_X([r], fcols) if fcols else None
                mu_ft = float(ridge_ft[fname].predict(anc_te, X_ex_te)[0])
                gf, pf = predict_total_pmf(mu_ft, sig_ft, mult_ft, 90)
                tp_preds_by_set[fname].append(_pmf_to_5bands(gf, pf, (34, 41, 48, 55)))
            # Market-only variants (bias and/or key-total multipliers switched off)
            for vname, (use_bias, use_mult) in TP_MARKET_VARIANTS.items():
                vfit = ft_key_fit if use_bias else ft_key_fit_zb
                mu_v = float(r["mkt_total"]) + (float(vfit["bias"]) if use_bias else 0.0)
                gv, pv = predict_total_pmf(mu_v, vfit["sigma"], vfit["total_multipliers"] if use_mult else None, 90)
                tp_preds_by_set[vname].append(_pmf_to_5bands(gv, pv, (34, 41, 48, 55)))

            # Zero-bias 1H market anchor (0.495 * mkt_total) + calibrated 1H key-total multipliers
            mu_1h = 0.495 * float(r["mkt_total"])
            gh, ph = predict_total_pmf(mu_1h, sig_1h, mult_1h, 65)
            tp1h_preds_by_set["market_novig_key_totals"].append(_pmf_to_5bands(gh, ph, (17, 21, 25, 29)))

    tp_eval = QuestionEval(
        tp_oos_y, tp_seasons, tp_preds_v1, tp_preds_m0, tp_preds_prior, tp_preds_by_set,
        production_name=prod_sets["total_points"],
    )
    tp_best_name = tp_eval.production_name

    tp1h_eval = QuestionEval(
        tp1h_oos_y, tp_seasons, tp1h_preds_v1, tp1h_preds_m0, tp1h_preds_prior, tp1h_preds_by_set,
        production_name=prod_sets["total_points_1h"],
    )
    tp1h_best_name = tp1h_eval.production_name

    y_all_ft = np.array([r["total_ft"] for r in dataset], dtype=np.float64)
    tp_best_cols = tot_extra_sets.get(tp_best_name, [])
    tp_use_bias, tp_use_mult = TP_MARKET_VARIANTS.get(tp_best_name, (True, True))
    final_tot_ft_keys = fit_nfl_total_key_multipliers(
        dataset, "total_ft", anchor_scale=1.0, max_pts=90, zero_bias=not tp_use_bias
    )
    final_tot_1h_keys = fit_nfl_total_key_multipliers(dataset, "total_1h", anchor_scale=0.495, max_pts=65, zero_bias=True)
    final_tot_ft_ridge = ResidualRidgeRegressor(anchor_scale=1.0, l2=300.0).fit(
        anc_all_tot,
        _extract_X(dataset, tp_best_cols) if tp_best_cols else None,
        y_all_ft,
    )
    if not tp_use_bias:
        final_tot_ft_ridge.bias_ = 0.0  # pure market anchor: mu = mkt_total
    if not tp_use_mult:
        # Omitted multipliers -> engine `_build_total_pmf` falls back to the same default weights
        # as `predict_total_pmf(..., None)` (only the impossible totals 1, 2, 4, 5 are damped).
        final_tot_ft_keys.pop("total_multipliers")
    final_tot_ft_keys["key_multipliers"] = tp_use_mult
    final_tot_1h_ridge_dict = {
        "anchor_name": "mkt_total",
        "anchor_scale": 0.495,
        "bias": 0.0,
        "feature_names": [],
        "mean": [],
        "std": [],
        "w": [],
        "l2": 300.0,
    }
    final_tot_ft_sigma = final_tot_ft_keys["sigma"]
    final_tot_1h_sigma = final_tot_1h_keys["sigma"]

    # -------------------------------------------------------------------------
    # 6. FIRST SCORE OF GAME (5 classes: AWAY TD, AWAY FG, HOME TD, HOME FG, OTROS)
    # -------------------------------------------------------------------------
    fs_feature_sets = {
        "market_only": ["mkt_home_margin", "mkt_home_win_prob", "mkt_total"],
        "market_td_mix": ["mkt_home_margin", "mkt_home_win_prob", "mkt_total", "home_td_share", "away_td_share", "home_rz_td", "away_rz_td"],
        "market_full_dvoa_proxy": [
            "mkt_home_margin", "mkt_home_win_prob", "mkt_total",
            "home_td_share", "away_td_share", "home_rz_td", "away_rz_td",
            "home_first_score_rate", "away_first_score_rate",
            "net_epa_diff", "net_sr_diff", "is_dome", "wind_high",
        ],
    }

    fs_oos_y: list[int] = []
    fs_seasons: list[int] = []
    fs_preds_prior: list[np.ndarray] = []
    fs_preds_v1: list[np.ndarray] = []
    fs_preds_by_set: dict[str, list[np.ndarray]] = {k: [] for k in fs_feature_sets}

    for s in EVAL_SEASONS:
        tr = [r for r in dataset if r["season"] < s]
        te = [r for r in dataset if r["season"] == s]
        y_tr = np.array([r["first_score_cls"] for r in tr], dtype=np.int64)
        prior_tr = class_prior(y_tr, 5)
        models = {
            fname: MultinomialLogReg(n_classes=5, l2=180.0).fit(_extract_X(tr, fcols), y_tr)
            for fname, fcols in fs_feature_sets.items()
        }
        for r in te:
            fs_oos_y.append(r["first_score_cls"])
            fs_seasons.append(s)
            fs_preds_prior.append(prior_tr)
            f = r["features"]
            # v1 heuristic
            p_win_v1 = 1.0 / (1.0 + math.exp(-(0.85 * f["fair_home_margin"] + 0.15 * f["mkt_home_margin"]) / 5.5))
            hist_fs = f["home_first_score_rate"] / max(0.01, f["home_first_score_rate"] + f["away_first_score_rate"])
            p_h = min(0.75, max(0.25, 0.45 * p_win_v1 + 0.35 * 0.50 + 0.20 * hist_fs))
            p_a = 1.0 - p_h
            fs_preds_v1.append(np.array([
                0.982 * p_a * f["away_td_share"],
                0.982 * p_a * (1.0 - f["away_td_share"]),
                0.982 * p_h * f["home_td_share"],
                0.982 * p_h * (1.0 - f["home_td_share"]),
                0.018,
            ]))
            for fname, fcols in fs_feature_sets.items():
                fs_preds_by_set[fname].append(models[fname].predict_proba(_extract_X([r], fcols))[0])

    fs_eval = QuestionEval(
        fs_oos_y, fs_seasons, fs_preds_v1, fs_preds_by_set["market_only"], fs_preds_prior, fs_preds_by_set,
        production_name=prod_sets["first_score"],
    )
    fs_best_name = fs_eval.production_name

    final_fs_model = MultinomialLogReg(n_classes=5, l2=180.0).fit(
        _extract_X(dataset, fs_feature_sets[fs_best_name]),
        np.array([r["first_score_cls"] for r in dataset], dtype=np.int64),
    )

    # -------------------------------------------------------------------------
    # 7. HIGHEST SCORING QUARTER (5 classes: Q1, Q2, Q3, Q4, EMPATE)
    # -------------------------------------------------------------------------
    hq_feature_sets = {
        "empirical_prior_only": ["mkt_total", "abs_mkt_margin"],
        "market_qshares": ["mkt_total", "abs_mkt_margin", "q1_share", "q2_share", "q3_share", "q4_share"],
        "market_full_dvoa_proxy": ["mkt_total", "abs_mkt_margin", "q1_share", "q2_share", "q3_share", "q4_share", "sum_exp", "pace_avg", "is_dome", "wind_high"],
    }

    hq_oos_y: list[int] = []
    hq_seasons: list[int] = []
    hq_preds_prior: list[np.ndarray] = []
    hq_preds_v1: list[np.ndarray] = []
    hq_preds_by_set: dict[str, list[np.ndarray]] = {k: [] for k in hq_feature_sets}

    for s in EVAL_SEASONS:
        tr = [r for r in dataset if r["season"] < s]
        te = [r for r in dataset if r["season"] == s]
        y_tr = np.array([r["hq_cls"] for r in tr], dtype=np.int64)
        prior_tr = class_prior(y_tr, 5)
        models = {
            fname: MultinomialLogReg(n_classes=5, l2=80.0).fit(_extract_X(tr, fcols), y_tr)
            for fname, fcols in hq_feature_sets.items()
        }
        rng_hq = np.random.default_rng(2000 + s)
        for r in te:
            hq_oos_y.append(r["hq_cls"])
            hq_seasons.append(s)
            hq_preds_prior.append(prior_tr)
            f = r["features"]
            # v1 discrete TD(7)/FG(3) simulation
            qs = [f["q1_share"], f["q2_share"], f["q3_share"], f["q4_share"]]
            avg_td = 0.5 * (f["home_td_share"] + f["away_td_share"])
            avg_pts = 7.0 * avg_td + 3.0 * (1.0 - avg_td)
            q_mat = np.zeros((4, 3000), dtype=np.int32)
            for qi in range(4):
                ns = rng_hq.poisson(max(0.35, (f["mkt_total"] * qs[qi]) / avg_pts), size=3000)
                nt = rng_hq.binomial(ns, avg_td)
                q_mat[qi] = nt * 7 + (ns - nt) * 3
            mx = np.max(q_mat, axis=0)
            ism = q_mat == mx
            nm = np.sum(ism, axis=0)
            hq_preds_v1.append(np.array([
                float(np.mean((nm == 1) & ism[0])),
                float(np.mean((nm == 1) & ism[1])),
                float(np.mean((nm == 1) & ism[2])),
                float(np.mean((nm == 1) & ism[3])),
                float(np.mean(nm >= 2)),
            ]))
            for fname, fcols in hq_feature_sets.items():
                hq_preds_by_set[fname].append(models[fname].predict_proba(_extract_X([r], fcols))[0])

    # "empirical_prior_only" is in fact market-only (mkt_total + |spread|), the fixed market yardstick
    hq_eval = QuestionEval(
        hq_oos_y, hq_seasons, hq_preds_v1, hq_preds_by_set["empirical_prior_only"], hq_preds_prior, hq_preds_by_set,
        production_name=prod_sets["highest_quarter"],
    )
    hq_best_name = hq_eval.production_name

    final_hq_model = MultinomialLogReg(n_classes=5, l2=80.0).fit(
        _extract_X(dataset, hq_feature_sets[hq_best_name]),
        np.array([r["hq_cls"] for r in dataset], dtype=np.int64),
    )

    # -------------------------------------------------------------------------
    # 8. TOTAL FIELD GOALS (0, 1, 2, 3, 4, 5+ — Recent3Y Window + Residual Ridge + In-Fold CMP MLE, sum_rz_td pruned)
    # -------------------------------------------------------------------------
    fg_extra_sets: dict[str, list[str]] = {
        "empirical_prior_only": [],
        "market_novig": ["mkt_total", "abs_mkt_margin"],
        "market_dome_wind": ["mkt_total", "abs_mkt_margin", "is_dome", "wind_high"],
        "market_td_dome_wind": [
            "mkt_total",
            "abs_mkt_margin",
            "home_td_share",
            "away_td_share",
            "is_dome",
            "wind_high",
        ],
    }

    fg_oos_y: list[int] = []
    fg_seasons: list[int] = []
    fg_preds_prior: list[np.ndarray] = []
    fg_preds_v1: list[np.ndarray] = []
    fg_preds_m0: list[np.ndarray] = []
    fg_preds_by_set: dict[str, list[np.ndarray]] = {k: [] for k in fg_extra_sets}
    k_fg_grid = np.arange(0, 13, dtype=np.int64)

    def fg_dist_to_6(probs_k: np.ndarray) -> np.ndarray:
        out = np.array(
            [
                float(probs_k[0]),
                float(probs_k[1]),
                float(probs_k[2]),
                float(probs_k[3]),
                float(probs_k[4]),
                float(max(1e-6, 1.0 - np.sum(probs_k[0:5]))),
            ],
            dtype=np.float64,
        )
        return out / np.sum(out)

    for s in EVAL_SEASONS:
        # Recent3Y rolling causal window (captures NFL kicker range / FG secular drift)
        tr = [r for r in dataset if (s - 3) <= r["season"] < s]
        te = [r for r in dataset if r["season"] == s]
        y_tr_fg = np.array([r["total_fgs"] for r in tr], dtype=np.float64)
        prior_tr = class_prior([bin_total_fgs(int(v)) for v in y_tr_fg], 6)
        anc_tr_zero = np.zeros(len(tr), dtype=np.float64)

        ridge_fg = {}
        nu_fg_by_set = {}
        for fname, fcols in fg_extra_sets.items():
            X_ex = _extract_X(tr, fcols) if fcols else None
            m = ResidualRidgeRegressor(anchor_scale=0.0, l2=300.0).fit(anc_tr_zero, X_ex, y_tr_fg)
            ridge_fg[fname] = m
            mu_tr_fg = np.maximum(1.0, m.predict(anc_tr_zero, X_ex))
            nu_fg_by_set[fname] = fit_cmp_nu(y_tr_fg, mu_tr_fg, max_k=int(k_fg_grid[-1]))

        for r in te:
            fg_oos_y.append(bin_total_fgs(r["total_fgs"]))
            fg_seasons.append(s)
            fg_preds_prior.append(prior_tr)
            # Naive scoring-identity Poisson baseline: (total - 6.95*(total/8.98)) / 3
            lam_v1 = max(1.2, (r["mkt_total"] - 6.95 * (r["mkt_total"] / 8.98)) / 3.0)
            fg_preds_v1.append(fg_dist_to_6(negbin_pmf(k_fg_grid, lam_v1, 200.0)))

            anc_te_zero = np.zeros(1, dtype=np.float64)
            X_m0 = _extract_X([r], fg_extra_sets["market_novig"])
            lam_m0 = max(1.0, float(ridge_fg["market_novig"].predict(anc_te_zero, X_m0)[0]))
            fg_preds_m0.append(fg_dist_to_6(negbin_pmf(k_fg_grid, lam_m0, 200.0)))

            for fname, fcols in fg_extra_sets.items():
                X_ex_te = _extract_X([r], fcols) if fcols else None
                lam_hat = max(1.0, float(ridge_fg[fname].predict(anc_te_zero, X_ex_te)[0]))
                fg_preds_by_set[fname].append(fg_dist_to_6(cmp_pmf(k_fg_grid, lam_hat, nu_fg_by_set[fname])))

    fg_eval = QuestionEval(
        fg_oos_y, fg_seasons, fg_preds_v1, fg_preds_m0, fg_preds_prior, fg_preds_by_set,
        production_name=prod_sets["total_fgs"],
    )
    fg_best_name = fg_eval.production_name

    fg_recent_seasons = sorted(SEASONS)[-3:]
    fg_recent_ds = [r for r in dataset if r["season"] in set(fg_recent_seasons)]
    y_recent_fg = np.array([r["total_fgs"] for r in fg_recent_ds], dtype=np.float64)
    anc_recent_zero = np.zeros(len(fg_recent_ds), dtype=np.float64)
    fg_best_cols = fg_extra_sets[fg_best_name]
    X_recent_fg = _extract_X(fg_recent_ds, fg_best_cols) if fg_best_cols else None
    final_fg_ridge = ResidualRidgeRegressor(anchor_scale=0.0, l2=300.0).fit(
        anc_recent_zero,
        X_recent_fg,
        y_recent_fg,
    )
    mu_recent_fg = np.maximum(1.0, final_fg_ridge.predict(anc_recent_zero, X_recent_fg))
    final_fg_nu = fit_cmp_nu(y_recent_fg, mu_recent_fg, max_k=int(k_fg_grid[-1]))
    final_fg_r = fit_nb_r(y_recent_fg, mu_recent_fg)

    # -------------------------------------------------------------------------
    # Compile Walk-Forward Evaluation Report
    #   - v2 = NESTED selection (feature set for season S chosen on seasons < S only)
    #   - market = fixed market-only baseline (never selected), prior = class frequencies
    #   - paired bootstrap 95% CIs vs market, vs prior and vs v1
    # -------------------------------------------------------------------------
    def summarize_q(qkey: str, label_es: str, ev: QuestionEval, production_feature_set: str) -> dict[str, Any]:
        y = ev.y_test
        v2 = ev.v2_nested
        ll_v1 = multiclass_log_loss(y, ev.v1)
        ll_mkt = multiclass_log_loss(y, ev.market)
        ll_prior = multiclass_log_loss(y, ev.prior)
        ll_v2 = multiclass_log_loss(y, v2)
        ll_v2_pooled = multiclass_log_loss(y, ev.v2_pooled)
        delta_v1, v1_lo, v1_hi = bootstrap_logloss_diff_ci(y, v2, ev.v1)
        delta_mkt, mkt_lo, mkt_hi = bootstrap_logloss_diff_ci(y, v2, ev.market)
        delta_mp, mp_lo, mp_hi = bootstrap_logloss_diff_ci(y, ev.market, ev.prior)
        # Production model vs market. If production is the pooled choice its score is optimistic by
        # selection, so a non-significant or positive delta here is a strong warning sign.
        delta_prod, prod_lo, prod_hi = bootstrap_logloss_diff_ci(y, ev.production, ev.market)
        # Pinned production model vs the legacy pooled choice (identical when not pinned)
        prod_vs_legacy = paired_logloss_comparison(y, ev.production, ev.v2_pooled, "production", "legacy_pooled")
        by_season = {}
        for s in ev.test_seasons:
            m = ev.seasons_test == s
            by_season[str(s)] = {
                "n": int(np.sum(m)),
                "selected_features": ev.nested_choice[int(s)],
                "logloss_v2": round(multiclass_log_loss(y[m], v2[m]), 4),
                "logloss_market": round(multiclass_log_loss(y[m], ev.market[m]), 4),
                "logloss_production": round(multiclass_log_loss(y[m], ev.production[m]), 4),
                "logloss_legacy_pooled": round(multiclass_log_loss(y[m], ev.v2_pooled[m]), 4),
            }
        ablation_scores = {
            k: round(multiclass_log_loss(y, arr[ev.mask]), 5) for k, arr in ev.preds_by_set.items()
        }
        # Paired production-minus-candidate comparison for every candidate (negative delta = production better)
        production_vs_candidates = {
            k: paired_logloss_comparison(y, ev.production, arr[ev.mask], "production", "candidate")
            for k, arr in ev.preds_by_set.items()
            if k != ev.production_name
        }
        sig = "SIG" if mkt_hi < 0.0 else ("worse" if mkt_lo > 0.0 else "n.s.")
        print(
            f"  {qkey:16s} | n={len(y):4d} | prior={ll_prior:.4f} mkt={ll_mkt:.4f} v2_nested={ll_v2:.4f} "
            f"(pooled-sel {ll_v2_pooled:.4f}) | Δvs_mkt={delta_mkt:+.4f} CI [{mkt_lo:+.4f}, {mkt_hi:+.4f}] {sig} | "
            f"Δvs_v1={delta_v1:+.4f} | picks={[ev.nested_choice[s] for s in ev.test_seasons]}",
            flush=True,
        )
        print(
            f"  {'':16s} | production={ev.production_name} ({multiclass_log_loss(y, ev.production):.5f}) "
            f"Δvs_mkt={delta_prod:+.5f} CI [{prod_lo:+.5f}, {prod_hi:+.5f}] | vs legacy {ev.pooled_best} "
            f"Δ={prod_vs_legacy['delta']:+.5f} CI [{prod_vs_legacy['ci95'][0]:+.5f}, {prod_vs_legacy['ci95'][1]:+.5f}]",
            flush=True,
        )
        out = {
            "question_key": qkey,
            "label_es": label_es,
            "n_oos": int(len(y)),
            "evaluation": "nested_walk_forward",
            "logloss_prior": round(ll_prior, 4),
            "logloss_v1": round(ll_v1, 4),
            "logloss_market": round(ll_mkt, 4),
            "logloss_v2": round(ll_v2, 4),
            "logloss_v2_pooled_selection": round(ll_v2_pooled, 4),
            "production_feature_set": ev.production_name,
            "legacy_pooled_feature_set": ev.pooled_best,
            "logloss_production": round(multiclass_log_loss(y, ev.production), 5),
            "production_delta_vs_market": round(delta_prod, 4),
            "production_ci95_vs_market": [round(prod_lo, 4), round(prod_hi, 4)],
            "production_vs_legacy_pooled": prod_vs_legacy,
            "logloss_delta_vs_market": round(delta_mkt, 4),
            "logloss_ci95_vs_market": [round(mkt_lo, 4), round(mkt_hi, 4)],
            "beats_market_significant": bool(prod_hi < 0.0),
            "logloss_delta_market_vs_prior": round(delta_mp, 4),
            "logloss_ci95_market_vs_prior": [round(mp_lo, 4), round(mp_hi, 4)],
            "logloss_delta_vs_v1": round(delta_v1, 4),
            "logloss_ci95_vs_v1": [round(v1_lo, 4), round(v1_hi, 4)],
            "brier_v1": round(multiclass_brier(y, ev.v1), 4),
            "brier_market": round(multiclass_brier(y, ev.market), 4),
            "brier_v2": round(multiclass_brier(y, v2), 4),
            "brier_production": round(multiclass_brier(y, ev.production), 4),
            "hit_rate_v1_pct": round(top1_accuracy(y, ev.v1) * 100.0, 1),
            "hit_rate_market_pct": round(top1_accuracy(y, ev.market) * 100.0, 1),
            "hit_rate_v2_pct": round(top1_accuracy(y, v2) * 100.0, 1),
            "hit_rate_production_pct": round(top1_accuracy(y, ev.production) * 100.0, 1),
            "winner_features": production_feature_set,
            "by_season": by_season,
            "ablation_logloss": ablation_scores,
            "production_vs_candidates": production_vs_candidates,
        }
        out.update(ev.extra)
        return out

    def summarize_first_to_score(ev_fs: QuestionEval) -> dict[str, Any]:
        """Collapse 5-class first_score OOS predictions (excluding safeties/OTHER=4) into 2-class away/home."""
        y_all = ev_fs.y_test
        keep = y_all != 4
        y_bin = np.where(y_all[keep] >= 2, 1, 0).astype(np.int64)

        def _collapse(p5: np.ndarray) -> np.ndarray:
            p_sub = p5[keep]
            p2 = np.column_stack([p_sub[:, 0] + p_sub[:, 1], p_sub[:, 2] + p_sub[:, 3]])
            denom = np.maximum(1e-12, p2.sum(axis=1, keepdims=True))
            return p2 / denom

        p_v1 = _collapse(ev_fs.v1)
        p_mkt = _collapse(ev_fs.market)
        p_v2 = _collapse(ev_fs.v2_nested)
        p_prod = _collapse(ev_fs.production)
        p_prior = _collapse(ev_fs.prior)

        ll_prior = multiclass_log_loss(y_bin, p_prior)
        ll_v1 = multiclass_log_loss(y_bin, p_v1)
        ll_mkt = multiclass_log_loss(y_bin, p_mkt)
        ll_v2 = multiclass_log_loss(y_bin, p_v2)
        ll_prod = multiclass_log_loss(y_bin, p_prod)
        delta_v1, v1_lo, v1_hi = bootstrap_logloss_diff_ci(y_bin, p_v2, p_v1)
        delta_mkt, mkt_lo, mkt_hi = bootstrap_logloss_diff_ci(y_bin, p_v2, p_mkt)
        delta_prod, prod_lo, prod_hi = bootstrap_logloss_diff_ci(y_bin, p_prod, p_mkt)

        return {
            "question_key": "first_to_score",
            "label_es": "Quién anota primero",
            "n_oos": int(len(y_bin)),
            "evaluation": "nested_walk_forward",
            "logloss_prior": round(ll_prior, 4),
            "logloss_v1": round(ll_v1, 4),
            "logloss_market": round(ll_mkt, 4),
            "logloss_v2": round(ll_v2, 4),
            "logloss_production": round(ll_prod, 5),
            "production_feature_set": ev_fs.production_name,
            "production_delta_vs_market": round(delta_prod, 4),
            "production_ci95_vs_market": [round(prod_lo, 4), round(prod_hi, 4)],
            "logloss_delta_vs_market": round(delta_mkt, 4),
            "logloss_ci95_vs_market": [round(mkt_lo, 4), round(mkt_hi, 4)],
            "beats_market_significant": bool(prod_hi < 0.0),
            "logloss_delta_vs_v1": round(delta_v1, 4),
            "logloss_ci95_vs_v1": [round(v1_lo, 4), round(v1_hi, 4)],
            "brier_v1": round(multiclass_brier(y_bin, p_v1), 4),
            "brier_market": round(multiclass_brier(y_bin, p_mkt), 4),
            "brier_v2": round(multiclass_brier(y_bin, p_v2), 4),
            "brier_production": round(multiclass_brier(y_bin, p_prod), 4),
            "hit_rate_v1_pct": round(top1_accuracy(y_bin, p_v1) * 100.0, 1),
            "hit_rate_market_pct": round(top1_accuracy(y_bin, p_mkt) * 100.0, 1),
            "hit_rate_v2_pct": round(top1_accuracy(y_bin, p_v2) * 100.0, 1),
            "hit_rate_production_pct": round(top1_accuracy(y_bin, p_prod) * 100.0, 1),
            "winner_features": ev_fs.production_name,
        }

    print(
        f"\n=== NESTED WALK-FORWARD OUT-OF-SAMPLE RESULTS (NFL {TEST_SEASONS[0]}-{TEST_SEASONS[-1]}, "
        f"selection warm-up {SELECTION_WARMUP_SEASONS}) ===",
        flush=True,
    )
    report = {
        "winning_margin": summarize_q("winning_margin", "Ganador y margen", wm_eval, wm_best_name),
        "ht_ft": summarize_q("ht_ft", "Medio tiempo / Final", htft_eval, htft_best_name),
        "total_tds": summarize_q("total_tds", "Total de touchdowns", td_eval, td_best_name),
        "total_points": summarize_q("total_points", "Total de puntos", tp_eval, tp_best_name),
        "total_points_1h": summarize_q("total_points_1h", "Puntos en 1H", tp1h_eval, tp1h_best_name),
        "first_score": summarize_q("first_score", "Primera anotación", fs_eval, fs_best_name),
        "first_to_score": summarize_first_to_score(fs_eval),
        "highest_quarter": summarize_q("highest_quarter", "Cuarto con más puntos", hq_eval, hq_best_name),
        "total_fgs": summarize_q("total_fgs", "Total de goles de campo (FG)", fg_eval, fg_best_name),
    }
    wm_anchor = report["winning_margin"]["anchor_ablation"]
    print(
        f"  anchor ablation (winning_margin): anchored={wm_anchor['logloss_anchored']:.5f} "
        f"unanchored={wm_anchor['logloss_unanchored']:.5f} Δ={wm_anchor['delta']:+.5f} "
        f"CI [{wm_anchor['ci95'][0]:+.5f}, {wm_anchor['ci95'][1]:+.5f}]",
        flush=True,
    )

    # Joint 6-question log-loss sum (expected log joint probability of getting all 6 right!)
    core6 = ["winning_margin", "ht_ft", "total_tds", "total_points", "first_score", "highest_quarter"]
    joint_ll_v1 = sum(report[k]["logloss_v1"] for k in core6)
    joint_ll_mkt = sum(report[k]["logloss_market"] for k in core6)
    joint_ll_v2 = sum(report[k]["logloss_v2"] for k in core6)
    joint_ll_v2_pooled = sum(report[k]["logloss_v2_pooled_selection"] for k in core6)
    joint_mult = math.exp(joint_ll_v1 - joint_ll_v2)
    joint_mult_mkt = math.exp(joint_ll_mkt - joint_ll_v2)
    print(
        f"\nJOINT 6-QUESTION LOG-LOSS: v1={joint_ll_v1:.4f} | market={joint_ll_mkt:.4f} | v2_nested={joint_ll_v2:.4f} "
        f"(pooled-sel {joint_ll_v2_pooled:.4f}) | gain vs v1 {joint_mult:.3f}x, vs market {joint_mult_mkt:.3f}x",
        flush=True,
    )

    # Empirical NFL key-number check printout
    m_arr = final_margin_keys["abs_margin_multipliers"]
    print(
        f"NFL Key-Number Multipliers learned (n={len(dataset)}): "
        f"|3|={m_arr[3]:.2f}x, |7|={m_arr[7]:.2f}x, |6|={m_arr[6]:.2f}x, |10|={m_arr[10]:.2f}x, "
        f"|4|={m_arr[4]:.2f}x, |14|={m_arr[14]:.2f}x vs |2|={m_arr[2]:.2f}x, |5|={m_arr[5]:.2f}x, |9|={m_arr[9]:.2f}x",
        flush=True,
    )
    print(
        f"CMP dispersion nu_td={final_td_nu:.3f}, nu_fg={final_fg_nu:.3f} (Recent3Y={fg_recent_seasons}) | "
        f"sigma_ft={final_tot_ft_sigma}, sigma_1h={final_tot_1h_sigma}",
        flush=True,
    )

    artifact = {
        "version": "2.0",
        "trained_seasons": SEASONS,
        "oos_test_seasons": TEST_SEASONS,
        "total_training_games": len(dataset),
        "oos_test_games": n_oos,
        "mc_simulations": 1_000_000,
        "joint_summary": {
            "core6_logloss_v1": round(joint_ll_v1, 4),
            "core6_logloss_market": round(joint_ll_mkt, 4),
            "core6_logloss_v2": round(joint_ll_v2, 4),
            "core6_logloss_v2_pooled_selection": round(joint_ll_v2_pooled, 4),
            "joint_likelihood_gain_x": round(joint_mult, 3),
            "joint_likelihood_gain_vs_market_x": round(joint_mult_mkt, 3),
        },
        "validation_report": report,
        "models": {
            "winning_margin": {
                "residual_ridge": final_margin_ridge.to_dict("mkt_home_margin", wm_best_cols),
                "win_prob_anchored": True,
                **final_margin_keys,
            },
            "ht_ft": {
                **final_htft_model.to_dict(htft_feature_sets[htft_best_name]),
                "coherence_mode": "simple_proportional",
            },
            "total_tds": {
                "residual_ridge": final_td_ridge.to_dict("mkt_total", td_best_cols),
                "cmp_nu": round(final_td_nu, 3),
                "negbin_r": round(final_td_r, 3),
            },
            "total_points": {
                "residual_ridge": final_tot_ft_ridge.to_dict("mkt_total", tp_best_cols),
                **final_tot_ft_keys,
            },
            "total_points_1h": {
                "residual_ridge": final_tot_1h_ridge_dict,
                **final_tot_1h_keys,
            },
            "first_score": final_fs_model.to_dict(fs_feature_sets[fs_best_name]),
            "highest_quarter": final_hq_model.to_dict(hq_feature_sets[hq_best_name]),
            "total_fgs": {
                "residual_ridge": final_fg_ridge.to_dict("mkt_total", fg_best_cols),
                "cmp_nu": round(final_fg_nu, 3),
                "negbin_r": round(final_fg_r, 3),
                "train_window": "recent_3y",
                "train_seasons": fg_recent_seasons,
            },
        },
    }
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & walk-forward calibrate NFL Noviquiniela v2 models.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_CALIBRATION_OUT)
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Run the nested walk-forward evaluation and write ONLY the report to --report-out "
        "(the live calibration artifact is left untouched).",
    )
    parser.add_argument("--report-out", type=Path, default=DEFAULT_EVAL_REPORT_OUT)
    parser.add_argument(
        "--production-override",
        action="append",
        default=[],
        metavar="QUESTION=FEATURE_SET",
        help="Pin a question's production model (repeatable), e.g. total_points=market_gaussian. "
        "Use QUESTION=pooled to restore the legacy pooled-log-loss choice.",
    )
    args = parser.parse_args()
    overrides: dict[str, str | None] = {}
    for item in args.production_override:
        q, sep, name = item.partition("=")
        if not sep or not q or not name:
            parser.error(f"--production-override expects QUESTION=FEATURE_SET, got {item!r}")
        overrides[q.strip()] = None if name.strip() == "pooled" else name.strip()

    t0 = time.time()
    dataset = build_historical_dataset(args.cache_dir)
    artifact = run_walk_forward_and_calibrate(dataset, overrides)
    if args.eval_only:
        report = {
            "evaluation": "nested_walk_forward",
            "test_seasons": artifact["oos_test_seasons"],
            "selection_warmup_seasons": SELECTION_WARMUP_SEASONS,
            "production_feature_sets": {q: r["production_feature_set"] for q, r in artifact["validation_report"].items()},
            "total_games": artifact["total_training_games"],
            "oos_test_games": artifact["oos_test_games"],
            "joint_summary": artifact["joint_summary"],
            "validation_report": artifact["validation_report"],
        }
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nWrote evaluation report to {args.report_out} in {time.time() - t0:.1f}s (artifact untouched)", flush=True)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote calibrated artifact to {args.out} ({args.out.stat().st_size:,} bytes) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
