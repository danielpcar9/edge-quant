"""Chronological walk-forward out-of-sample calibration backtest (NFL, NBA, NHL) for ODDSLOCK Phase 1.

Strictly adheres to `.agents/skills/model-eval/SKILL.md`:
  - Zero future leakage: all ratings/stats/profiles for game t use strictly prior games (< week / < date).
  - Uses ODDSLOCK's exact production formulas (`engine/fair_line.py`, `engine/probability.py`,
    `engine/ridge_ratings.py`, `ingestors/stats_nfl.py`, `ingestors/stats_nba.py`) without altering any
    weights, sigmas, priors, or verdict thresholds.
  - Reports bin calibration (<50%, 50-55%, 55-60%, 60-65%, 65%+), Brier Score, Log-Loss, ECE,
    MAE, and real CLV across NFL (n > 1,300), NBA (n > 5,000 pure; n > 2,000 w/ Action Network lines),
    and NHL (n > 5,000 pure; n > 1,100 w/ Action Network lines).
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import pandas as pd
import polars as pl
from curl_cffi import requests as cffi_requests

from config.settings import settings
from engine.fair_line import (
    calculate_nba_fair_line,
    calculate_nfl_fair_line,
    calculate_nhl_fair_line,
)
from engine.probability import (
    american_to_implied_prob,
    no_vig_implied_probs,
    simulate_joint_scores,
    simulate_spread_probability,
    simulate_total_probability,
)
from engine.ridge_ratings import (
    solve_nba_bayesian_net_rating,
    solve_nba_bayesian_off_def_pace,
    solve_nhl_bayesian_goal_ratings,
)
from ingestors.odds_api import (
    AN_BOOK_ID_MAP,
    _parse_an_moneyline,
    _parse_an_spread,
    _parse_an_total,
)
from ingestors.stats_nba import blend_nba_stats, compute_rest_days_from_gamelog
from ingestors.stats_nfl import compute_nfl_half_profiles, compute_nfl_team_metrics
from ingestors.team_names import normalize_team_name
from scripts.calibrate_nhl_model import _load_moneypuck_games, build_lagging_dataset
from validation.calibration import compute_block_bootstrap_delta, compute_calibration_metrics

CACHE_DIR = Path("/tmp/oddslock_audit_cache")
AN_NBA_CACHE = CACHE_DIR / "an_nba_oos_lines.json"
AN_NHL_CACHE = CACHE_DIR / "an_nhl_oos_lines_full.json"
REPORT_JSON = CACHE_DIR / "phase1_calibration_report.json"

AN_BOOK_IDS_QUERY = "15,30,68,69,71,75,123,79"


def _is_valid_two_way_vig(odds_a: float | None, odds_b: float | None) -> bool:
    """Require valid two-way odds with overround strictly in [0%, 12%] to reject corrupt AN quotes."""
    if odds_a is None or odds_b is None:
        return False
    pa = american_to_implied_prob(float(odds_a))
    pb = american_to_implied_prob(float(odds_b))
    if pa is None or pb is None:
        return False
    vig = (pa + pb) - 1.0
    return 0.0 <= vig <= 0.12


def _is_valid_nhl_puckline(line: float | None) -> bool:
    return line is not None and abs(abs(float(line)) - 1.5) < 1e-6


def _is_valid_nhl_total(line: float | None) -> bool:
    return line is not None and 5.0 <= float(line) <= 7.5


def _devig_am(odds_a: float | None, odds_b: float | None) -> float | None:
    if not _is_valid_two_way_vig(odds_a, odds_b):
        return None
    pa, _ = no_vig_implied_probs(odds_a, odds_b)
    return pa


def _american_to_decimal_profit(odds: float) -> float:
    return (odds / 100.0) if odds > 0 else (100.0 / abs(odds))


# ---------------------------------------------------------------------------
# 1. NFL Chronological Walk-Forward (2021-2026, week >= 3)
# ---------------------------------------------------------------------------
def evaluate_nfl_walkforward(seasons: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026)) -> dict[str, Any]:
    games_path = CACHE_DIR / "nfl_games.csv"
    if not games_path.exists():
        raise FileNotFoundError(f"Missing cached NFL games CSV at {games_path}")

    gdf = pl.read_csv(games_path, infer_schema_length=10000).filter(
        pl.col("season").is_in(list(seasons))
        & (pl.col("week") >= 3)
        & pl.col("home_score").is_not_null()
        & pl.col("away_score").is_not_null()
        & pl.col("spread_line").is_not_null()
        & pl.col("total_line").is_not_null()
    )

    nfl_modes: tuple[tuple[str, float | None], ...] = (
        ("pure_model", 0.0),
        ("prod_current_015", None),
        ("counterfactual_065", 0.65),
    )
    records_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {
        m_name: defaultdict(list) for m_name, _ in nfl_modes
    }
    ev_retention_at_110: dict[str, dict[str, int]] = {
        "spreads_value": {"base_ev_pos": 0, "cand_ev_pos": 0},
        "totals_value": {"base_ev_pos": 0, "cand_ev_pos": 0},
    }
    mkt_bench_ml: list[dict[str, Any]] = []
    mae_rows: list[dict[str, float]] = []

    for season in seasons:
        pbp_path = CACHE_DIR / f"pbp_{season}.parquet"
        if not pbp_path.exists():
            continue
        pbp_s = pl.read_parquet(pbp_path)
        s_games = gdf.filter(pl.col("season") == season).sort(["week", "gameday", "game_id"])
        weeks = sorted(s_games["week"].unique().to_list())

        for week in weeks:
            prior_pbp = pbp_s.filter(pl.col("week") < week)
            if prior_pbp.height < 200:
                continue

            metrics_list = compute_nfl_team_metrics(prior_pbp)
            profiles_list = compute_nfl_half_profiles(prior_pbp)
            stats_map = {m["team"]: m for m in metrics_list}
            prof_map = {p["team"]: p for p in profiles_list}
            block_key = f"{season}_W{int(week)}"

            w_games = s_games.filter(pl.col("week") == week)
            for row in w_games.iter_rows(named=True):
                ht = normalize_team_name("NFL", str(row["home_team"]))
                at = normalize_team_name("NFL", str(row["away_team"]))
                hs = stats_map.get(ht)
                as_ = stats_map.get(at)
                if not hs or not as_:
                    continue

                hs_copy = dict(hs)
                as_copy = dict(as_)
                if row.get("home_rest") is not None:
                    hs_copy["rest_days"] = int(row["home_rest"])
                if row.get("away_rest") is not None:
                    as_copy["rest_days"] = int(row["away_rest"])

                roof = str(row.get("roof") or "outdoors").lower()
                is_indoor = roof in ("dome", "closed")
                is_neutral = str(row.get("location") or "Home").lower() != "home"

                wx_parts: list[str] = []
                if not is_indoor:
                    if row.get("wind") is not None:
                        wx_parts.append(f"{int(round(float(row['wind'])))} mph")
                    if row.get("temp") is not None:
                        wx_parts.append(f"{int(round(float(row['temp'])))}°F")
                wx_cond = " | ".join(wx_parts) if wx_parts else None

                fair = calculate_nfl_fair_line(
                    hs_copy,
                    as_copy,
                    home_injury_impact=0.0,
                    away_injury_impact=0.0,
                    is_neutral=is_neutral,
                    is_indoor=is_indoor,
                    weather_condition=wx_cond,
                    home_half_profile=prof_map.get(ht),
                    away_half_profile=prof_map.get(at),
                )

                # nflverse convention verified: spread_line > 0 => home favored => fair_home_spread < 0
                mkt_home_spread = -float(row["spread_line"])
                mkt_total = float(row["total_line"])
                act_h = int(row["home_score"])
                act_a = int(row["away_score"])
                act_margin = float(act_h - act_a)
                act_total = float(act_h + act_a)

                h_sp_odds = float(row["home_spread_odds"]) if row.get("home_spread_odds") is not None else -110.0
                a_sp_odds = float(row["away_spread_odds"]) if row.get("away_spread_odds") is not None else -110.0
                ov_odds = float(row["over_odds"]) if row.get("over_odds") is not None else -110.0
                un_odds = float(row["under_odds"]) if row.get("under_odds") is not None else -110.0
                h_ml_odds = float(row["home_moneyline"]) if row.get("home_moneyline") is not None else None
                a_ml_odds = float(row["away_moneyline"]) if row.get("away_moneyline") is not None else None

                mae_rows.append(
                    {
                        "margin_err": abs(fair.expected_home_margin - act_margin),
                        "total_err": abs(float(fair.fair_total or 44.0) - act_total),
                        "spread_vs_mkt": abs(fair.fair_home_spread - mkt_home_spread),
                        "total_vs_mkt": abs(float(fair.fair_total or 44.0) - mkt_total),
                    }
                )

                # Market no-vig ML favorite benchmark (only decisive non-ties)
                ml_hp = _devig_am(h_ml_odds, a_ml_odds)
                if ml_hp is not None and act_h != act_a:
                    if ml_hp >= 50.0:
                        mkt_bench_ml.append({"cover_prob_pct": ml_hp, "push_prob_pct": 0.0, "outcome": 1 if act_h > act_a else 0})
                    else:
                        mkt_bench_ml.append({"cover_prob_pct": 100.0 - ml_hp, "push_prob_pct": 0.0, "outcome": 1 if act_a > act_h else 0})

                sp_diff = mkt_home_spread - fair.fair_home_spread
                sp_is_home = sp_diff >= 0.0
                s_fair = fair.fair_home_spread if sp_is_home else -fair.fair_home_spread
                s_mkt = mkt_home_spread if sp_is_home else -mkt_home_spread
                s_odds = h_sp_odds if sp_is_home else a_sp_odds
                sp_edge = abs(sp_diff)
                side_margin = act_margin if sp_is_home else -act_margin
                adj_sp = side_margin + s_mkt
                sp_out = "win" if adj_sp > 0 else ("loss" if adj_sp < 0 else "push")

                tot_fair = float(fair.fair_total or 44.0)
                tot_diff = tot_fair - mkt_total
                tot_side = "over" if tot_diff >= 0.0 else "under"
                t_odds = ov_odds if tot_side == "over" else un_odds
                tot_edge = abs(tot_diff)
                t_adj = (act_total - mkt_total) if tot_side == "over" else (mkt_total - act_total)
                tot_out = "win" if t_adj > 0 else ("loss" if t_adj < 0 else "push")

                if sp_edge >= settings.nfl_edge_threshold:
                    _, _, _, ev_b_110, _ = simulate_spread_probability("NFL", s_fair, s_mkt, -110.0, opening_side_line=s_mkt, prior_weight=0.15)
                    _, _, _, ev_c_110, _ = simulate_spread_probability("NFL", s_fair, s_mkt, -110.0, opening_side_line=s_mkt, prior_weight=0.65)
                    if ev_b_110 > 0:
                        ev_retention_at_110["spreads_value"]["base_ev_pos"] += 1
                    if ev_c_110 > 0:
                        ev_retention_at_110["spreads_value"]["cand_ev_pos"] += 1

                if tot_edge >= settings.nfl_total_edge_threshold:
                    _, _, _, ev_tb_110, _ = simulate_total_probability("NFL", tot_fair, mkt_total, tot_side, -110.0, opening_total=mkt_total, prior_weight=0.15)
                    _, _, _, ev_tc_110, _ = simulate_total_probability("NFL", tot_fair, mkt_total, tot_side, -110.0, opening_total=mkt_total, prior_weight=0.65)
                    if ev_tb_110 > 0:
                        ev_retention_at_110["totals_value"]["base_ev_pos"] += 1
                    if ev_tc_110 > 0:
                        ev_retention_at_110["totals_value"]["cand_ev_pos"] += 1

                for mode_name, p_weight in nfl_modes:
                    use_prior = p_weight is None or p_weight > 0.0
                    cov_p, push_p, _, _, _ = simulate_spread_probability(
                        "NFL",
                        s_fair,
                        s_mkt,
                        s_odds,
                        opening_side_line=(s_mkt if use_prior else None),
                        prior_weight=p_weight,
                    )
                    sp_rec = {
                        "cover_prob_pct": cov_p,
                        "push_prob_pct": push_p,
                        "outcome": sp_out,
                        "edge": sp_edge,
                        "season": int(season),
                        "block_key": block_key,
                    }
                    records_by_mode[mode_name]["spreads"].append(sp_rec)
                    if sp_edge >= settings.nfl_edge_threshold:
                        records_by_mode[mode_name]["spreads_value"].append(sp_rec)

                    cov_t, push_t, _, _, _ = simulate_total_probability(
                        "NFL",
                        tot_fair,
                        mkt_total,
                        tot_side,
                        t_odds,
                        opening_total=(mkt_total if use_prior else None),
                        prior_weight=p_weight,
                    )
                    tot_rec = {
                        "cover_prob_pct": cov_t,
                        "push_prob_pct": push_t,
                        "outcome": tot_out,
                        "edge": tot_edge,
                        "season": int(season),
                        "block_key": block_key,
                    }
                    records_by_mode[mode_name]["totals"].append(tot_rec)
                    if tot_edge >= settings.nfl_total_edge_threshold:
                        records_by_mode[mode_name]["totals_value"].append(tot_rec)

                    _, _, joint = simulate_joint_scores(
                        "NFL",
                        fair.fair_home_spread,
                        tot_fair,
                        opening_home_spread=(mkt_home_spread if use_prior else None),
                        opening_total=(mkt_total if use_prior else None),
                        prior_weight=p_weight,
                    )
                    if act_h != act_a:
                        fav_home = joint.home_win_prob_pct >= joint.away_win_prob_pct
                        fav_p = joint.home_win_prob_pct if fav_home else joint.away_win_prob_pct
                        fav_out = "win" if ((act_h > act_a) if fav_home else (act_a > act_h)) else "loss"
                        records_by_mode[mode_name]["moneyline_fav"].append(
                            {"cover_prob_pct": fav_p, "push_prob_pct": 0.0, "outcome": fav_out, "season": int(season), "block_key": block_key}
                        )
                        if ml_hp is not None:
                            ml_ap = 100.0 - ml_hp
                            h_edge = joint.home_win_prob_pct - ml_hp
                            a_edge = joint.away_win_prob_pct - ml_ap
                            val_home = h_edge >= a_edge
                            val_p = joint.home_win_prob_pct if val_home else joint.away_win_prob_pct
                            val_out = "win" if ((act_h > act_a) if val_home else (act_a > act_h)) else "loss"
                            records_by_mode[mode_name]["moneyline_value"].append(
                                {"cover_prob_pct": val_p, "push_prob_pct": 0.0, "outcome": val_out, "edge": max(h_edge, a_edge), "season": int(season), "block_key": block_key}
                            )

    by_season: dict[str, dict[str, Any]] = {}
    seasons_improved: dict[str, dict[str, int]] = {}
    for mkt_k in ("spreads", "spreads_value", "totals", "totals_value", "moneyline_value"):
        b_rows = records_by_mode["prod_current_015"][mkt_k]
        c_rows = records_by_mode["counterfactual_065"][mkt_k]
        by_season[mkt_k] = {}
        imp = {"brier": 0, "log_loss": 0, "ece": 0, "total_seasons": 0}
        for s in sorted({r["season"] for r in b_rows}):
            bm = compute_calibration_metrics([r for r in b_rows if r["season"] == s])
            cm = compute_calibration_metrics([r for r in c_rows if r["season"] == s])
            by_season[mkt_k][str(s)] = {"base_015": bm, "cand_065": cm}
            imp["total_seasons"] += 1
            if (cm["brier_score"] or 999) < (bm["brier_score"] or 999):
                imp["brier"] += 1
            if (cm["log_loss"] or 999) < (bm["log_loss"] or 999):
                imp["log_loss"] += 1
            if (cm["ece_pp"] or 999) < (bm["ece_pp"] or 999):
                imp["ece"] += 1
        seasons_improved[mkt_k] = imp

    bootstrap_015_to_065 = {
        "full_2021_2026": {
            mkt_k: compute_block_bootstrap_delta(
                records_by_mode["prod_current_015"][mkt_k],
                records_by_mode["counterfactual_065"][mkt_k],
            )
            for mkt_k in ("spreads", "spreads_value", "totals", "totals_value", "moneyline_value")
        },
        "oos_2023_2026": {
            mkt_k: compute_block_bootstrap_delta(
                [r for r in records_by_mode["prod_current_015"][mkt_k] if r["season"] >= 2023],
                [r for r in records_by_mode["counterfactual_065"][mkt_k] if r["season"] >= 2023],
            )
            for mkt_k in ("spreads", "spreads_value", "totals", "totals_value", "moneyline_value")
        },
    }

    ret_summary = {
        k: {
            **v,
            "retention_pct": round(100.0 * v["cand_ev_pos"] / max(1, v["base_ev_pos"]), 2),
        }
        for k, v in ev_retention_at_110.items()
    }

    return {
        "n_games": len(mae_rows),
        "seasons": f"{min(seasons)}-{max(seasons)} (week >= 3)",
        "mae": {
            "margin_mae_vs_actual": round(float(np.mean([r["margin_err"] for r in mae_rows])), 3),
            "total_mae_vs_actual": round(float(np.mean([r["total_err"] for r in mae_rows])), 3),
            "spread_mae_vs_market": round(float(np.mean([r["spread_vs_mkt"] for r in mae_rows])), 3),
            "total_mae_vs_market": round(float(np.mean([r["total_vs_mkt"] for r in mae_rows])), 3),
        },
        "market_ml_benchmark": compute_calibration_metrics(mkt_bench_ml),
        "modes": {
            mode: {k: compute_calibration_metrics(v) for k, v in d.items()}
            for mode, d in records_by_mode.items()
        },
        "counterfactual_065_summary": {
            "seasons_improved": seasons_improved,
            "ev_retention_at_110": ret_summary,
            "block_bootstrap": bootstrap_015_to_065,
            "by_season": by_season,
        },
    }


# ---------------------------------------------------------------------------
# 2. Action Network NBA Historical Opening+Closing Fetch (2024-25..2026-27)
# ---------------------------------------------------------------------------
def _fetch_an_nba_date(date_str: str) -> list[dict[str, Any]]:
    url = f"https://api.actionnetwork.com/web/v2/scoreboard/nba?date={date_str}&bookIds={AN_BOOK_IDS_QUERY}"
    for attempt in range(3):
        try:
            resp = cffi_requests.get(url, impersonate="chrome", timeout=12)
            if resp.status_code == 200:
                js = resp.json()
                out: list[dict[str, Any]] = []
                for g in js.get("games") or []:
                    if str(g.get("status", "")).lower() not in ("complete", "closed", "final"):
                        continue
                    teams = g.get("teams") or []
                    t_map = {t.get("id"): t.get("full_name") or t.get("display_name") or t.get("abbr") for t in teams}
                    ht = normalize_team_name("NBA", str(t_map.get(g.get("home_team_id"), "")))
                    at = normalize_team_name("NBA", str(t_map.get(g.get("away_team_id"), "")))
                    if not ht or not at:
                        continue
                    box = g.get("boxscore") or {}
                    hs = box.get("total_home_points")
                    as_ = box.get("total_away_points")
                    if hs is None or as_ is None:
                        continue

                    mkts = g.get("markets") or {}
                    open_mkt = mkts.get("30")
                    # Preferred sharp/consensus closing book matching AN_BOOK_ID_MAP priority
                    close_mkt = None
                    close_book = None
                    for bid, bname in AN_BOOK_ID_MAP.items():
                        if bid in mkts and mkts[bid]:
                            close_mkt = mkts[bid]
                            close_book = bname
                            break
                    if not close_mkt:
                        continue

                    o_sp = _parse_an_spread(open_mkt, period="event") if open_mkt else (None, None, None, None)
                    c_sp = _parse_an_spread(close_mkt, period="event")
                    o_tot = _parse_an_total(open_mkt, period="event", sport="NBA") if open_mkt else (None, None, None, None)
                    c_tot = _parse_an_total(close_mkt, period="event", sport="NBA")
                    o_ml = _parse_an_moneyline(open_mkt) if open_mkt else (None, None, None, None, None, None)
                    c_ml = _parse_an_moneyline(close_mkt)

                    out.append(
                        {
                            "date": date_str,
                            "home_team": ht,
                            "away_team": at,
                            "home_score": int(hs),
                            "away_score": int(as_),
                            "book": close_book,
                            "sp_open": [o_sp[0], o_sp[1], o_sp[2], o_sp[3]],
                            "sp_close": [c_sp[0], c_sp[1], c_sp[2], c_sp[3]],
                            "tot_open": [o_tot[0], o_tot[1], o_tot[3]],
                            "tot_close": [c_tot[0], c_tot[1], c_tot[3]],
                            "ml_open": [o_ml[0], o_ml[1]],
                            "ml_close": [c_ml[0], c_ml[1]],
                        }
                    )
                return out
            if resp.status_code in (403, 429):
                time.sleep(0.5 * (attempt + 1))
                continue
            return []
        except Exception:
            time.sleep(0.3 * (attempt + 1))
    return []


def _load_or_fetch_an_nba_lines(dates_needed: list[str]) -> dict[tuple[str, str, str], dict[str, Any]]:
    existing: list[dict[str, Any]] = []
    cached_dates: set[str] = set()
    if AN_NBA_CACHE.exists():
        raw = json.loads(AN_NBA_CACHE.read_text(encoding="utf-8"))
        existing = raw.get("games") or []
        cached_dates = set(raw.get("fetched_dates") or [])

    missing_dates = sorted(set(dates_needed) - cached_dates)
    if missing_dates:
        print(f"Fetching Action Network NBA historical lines for {len(missing_dates)} dates (cached once)...")
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = {pool.submit(_fetch_an_nba_date, d): d for d in missing_dates}
            for fut in as_completed(futs):
                d_str = futs[fut]
                rows = fut.result()
                existing.extend(rows)
                cached_dates.add(d_str)

        AN_NBA_CACHE.parent.mkdir(parents=True, exist_ok=True)
        AN_NBA_CACHE.write_text(
            json.dumps({"fetched_dates": sorted(cached_dates), "games": existing}),
            encoding="utf-8",
        )

    lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in existing:
        lookup[(row["date"], row["home_team"], row["away_team"])] = row
    return lookup


# ---------------------------------------------------------------------------
# 3. NBA Chronological Walk-Forward (2021-22..2026-27)
# ---------------------------------------------------------------------------
def _prepare_nba_season_games(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Pre-pair a season's gamelog rows ONCE into chronological game records."""
    rows_out: list[dict[str, Any]] = []
    for gid, grp in df.groupby("GAME_ID", sort=False):
        if len(grp) != 2:
            continue
        h_rows = grp[grp["MATCHUP"].astype(str).str.contains(" vs. ", regex=False)]
        a_rows = grp[grp["MATCHUP"].astype(str).str.contains(" @ ", regex=False)]
        if len(h_rows) != 1 or len(a_rows) != 1:
            continue
        hr = h_rows.iloc[0]
        ar = a_rows.iloc[0]
        h_poss = float(hr["FGA"]) - float(hr["OREB"]) + float(hr["TOV"]) + 0.44 * float(hr["FTA"])
        a_poss = float(ar["FGA"]) - float(ar["OREB"]) + float(ar["TOV"]) + 0.44 * float(ar["FTA"])
        game_poss = (h_poss + a_poss) / 2.0
        if game_poss < 70.0:
            continue
        mins = max(200.0, float(hr["MIN"] or 240.0))
        pace_48 = game_poss * (240.0 / mins)
        h_pts = float(hr["PTS"])
        a_pts = float(ar["PTS"])
        h_team_raw = str(hr["TEAM_NAME"])
        a_team_raw = str(ar["TEAM_NAME"])
        rows_out.append(
            {
                "game_id": str(gid),
                "date_str": str(hr["_date_str"]),
                "date_obj": datetime.strptime(str(hr["_date_str"]), "%Y-%m-%d").date(),
                "ymd": str(hr["_ymd"]),
                "h_raw": h_team_raw,
                "a_raw": a_team_raw,
                "h_can": normalize_team_name("NBA", h_team_raw),
                "a_can": normalize_team_name("NBA", a_team_raw),
                "h_pts": h_pts,
                "a_pts": a_pts,
                "margin": h_pts - a_pts,
                "h_fg3m": float(hr["FG3M"]),
                "h_fg3a": float(hr["FG3A"]),
                "a_fg3m": float(ar["FG3M"]),
                "a_fg3a": float(ar["FG3A"]),
                "game_poss": game_poss,
                "h_off": 100.0 * h_pts / game_poss,
                "a_off": 100.0 * a_pts / game_poss,
                "pace_48": pace_48,
            }
        )
    rows_out.sort(key=lambda g: (g["date_str"], g["game_id"]))
    return rows_out


def _solve_nba_prior_fast(
    prior_games: list[dict[str, Any]],
    ref_date: date,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int], dict[str, float], dict[str, tuple[float, float, float]], dict[str, int]]:
    """
    Exact fast NumPy replica of _compute_nba_agg_table + solve_nba_bayesian_net_rating
    + solve_nba_bayesian_off_def_pace + compute_rest_days_from_gamelog strictly on prior_games.
    """
    n_games = len(prior_games)
    # 1. Per-team rolling lists & accumulators + rest days + 3PT totals
    team_hist: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    last_played: dict[str, date] = {}
    fg3m_sum = 0.0
    fg3a_sum = 0.0

    for g in prior_games:
        hr, ar = g["h_raw"], g["a_raw"]
        gp = g["game_poss"]
        pace = g["pace_48"]
        hp, ap = g["h_pts"], g["a_pts"]
        team_hist[hr].append((hp, ap, gp, pace))
        team_hist[ar].append((ap, hp, gp, pace))
        last_played[hr] = g["date_obj"]
        last_played[ar] = g["date_obj"]
        fg3m_sum += g["h_fg3m"] + g["a_fg3m"]
        fg3a_sum += g["h_fg3a"] + g["a_fg3a"]

    gp_counts = {t: len(v) for t, v in team_hist.items()}
    rest_map = {
        normalize_team_name("NBA", t): max(0, min((ref_date - d).days - 1, 7))
        for t, d in last_played.items()
    }

    season_rows: list[dict[str, Any]] = []
    recent_rows: list[dict[str, Any]] = []
    for t, hist in team_hist.items():
        poss_s = sum(x[2] for x in hist)
        if poss_s > 0:
            off_s = 100.0 * sum(x[0] for x in hist) / poss_s
            def_s = 100.0 * sum(x[1] for x in hist) / poss_s
            pace_s = sum(x[3] for x in hist) / len(hist)
            season_rows.append(
                {
                    "TEAM_NAME": t,
                    "OFF_RATING": off_s,
                    "DEF_RATING": def_s,
                    "NET_RATING": off_s - def_s,
                    "PACE": pace_s,
                }
            )
        sub = hist[-10:]
        poss_r = sum(x[2] for x in sub)
        if poss_r > 0:
            off_r = 100.0 * sum(x[0] for x in sub) / poss_r
            def_r = 100.0 * sum(x[1] for x in sub) / poss_r
            pace_r = sum(x[3] for x in sub) / len(sub)
            recent_rows.append(
                {
                    "TEAM_NAME": t,
                    "OFF_RATING": off_r,
                    "DEF_RATING": def_r,
                    "NET_RATING": off_r - def_r,
                    "PACE": pace_r,
                }
            )

    teams = sorted(team_hist.keys())
    n_teams = len(teams)
    idx_map = {t: i for i, t in enumerate(teams)}

    # 2. Fast Net Rating Bayesian Ridge (alpha=1.5, three_pt_luck_weight=0.60)
    lg_3p_pct = max(0.30, min(0.42, fg3m_sum / max(1.0, fg3a_sum))) if fg3a_sum > 100.0 else 0.36
    p_net = n_teams + 1
    X_n = np.zeros((n_games, p_net), dtype=np.float64)
    y_n = np.zeros(n_games, dtype=np.float64)
    w_n = np.ones(n_games, dtype=np.float64)

    # 3. Fast Off/Def/Pace Bayesian Ridge (alpha=10.0)
    lg_rtg = float(np.mean([v for g in prior_games for v in (g["h_off"], g["a_off"])]))
    lg_pace = float(np.mean([g["pace_48"] for g in prior_games]))
    X_r = np.zeros((2 * n_games, 2 * n_teams), dtype=np.float64)
    y_r = np.zeros(2 * n_games, dtype=np.float64)
    w_r = np.ones(2 * n_games, dtype=np.float64)
    X_p = np.zeros((n_games, n_teams), dtype=np.float64)
    y_p = np.zeros(n_games, dtype=np.float64)
    w_p = np.ones(n_games, dtype=np.float64)

    for k, g in enumerate(prior_games):
        hi = idx_map[g["h_raw"]]
        ai = idx_map[g["a_raw"]]
        ratio = k / n_games

        h_luck = 3.0 * (g["h_fg3m"] - lg_3p_pct * g["h_fg3a"])
        a_luck = 3.0 * (g["a_fg3m"] - lg_3p_pct * g["a_fg3a"])
        X_n[k, hi] = 1.0
        X_n[k, ai] = -1.0
        X_n[k, -1] = 1.0
        y_n[k] = g["margin"] - 0.60 * (h_luck - a_luck)
        w_n[k] = 2.0 if ratio >= 0.55 else 1.0

        wt_odp = 1.6 if ratio >= 0.55 else 1.0
        X_r[2 * k, hi] = 1.0
        X_r[2 * k, n_teams + ai] = 1.0
        y_r[2 * k] = g["h_off"] - lg_rtg
        w_r[2 * k] = wt_odp
        X_r[2 * k + 1, ai] = 1.0
        X_r[2 * k + 1, n_teams + hi] = 1.0
        y_r[2 * k + 1] = g["a_off"] - lg_rtg
        w_r[2 * k + 1] = wt_odp

        X_p[k, hi] = 0.5
        X_p[k, ai] = 0.5
        y_p[k] = g["pace_48"] - lg_pace
        w_p[k] = wt_odp

    Xn_w = X_n * w_n[:, None]
    reg_n = np.full(p_net, 1.5, dtype=np.float64)
    reg_n[-1] = 1e-6
    beta_n = np.linalg.solve(Xn_w.T @ X_n + np.diag(reg_n), Xn_w.T @ y_n)
    net_vals = beta_n[:n_teams] - float(np.mean(beta_n[:n_teams]))
    sos_net = {t: round(float(net_vals[i]), 2) for i, t in enumerate(teams)}

    Aw_r = X_r * np.sqrt(w_r)[:, None]
    sol_r = np.linalg.solve(Aw_r.T @ Aw_r + 10.0 * np.eye(2 * n_teams), Aw_r.T @ (y_r * np.sqrt(w_r)))
    Aw_p = X_p * np.sqrt(w_p)[:, None]
    sol_p = np.linalg.solve(Aw_p.T @ Aw_p + 10.0 * np.eye(n_teams), Aw_p.T @ (y_p * np.sqrt(w_p)))
    off_vals = sol_r[:n_teams] - float(np.mean(sol_r[:n_teams])) + lg_rtg
    def_vals = sol_r[n_teams:] - float(np.mean(sol_r[n_teams:])) + lg_rtg
    pace_vals = sol_p - float(np.mean(sol_p)) + lg_pace
    sos_odp = {
        t: (round(float(off_vals[i]), 2), round(float(def_vals[i]), 2), round(float(pace_vals[i]), 2))
        for i, t in enumerate(teams)
    }

    return pd.DataFrame(season_rows), pd.DataFrame(recent_rows), rest_map, sos_net, sos_odp, gp_counts


def evaluate_nba_walkforward(
    seasons: tuple[str, ...] = ("2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27"),
) -> dict[str, Any]:
    pure_ml_fav: list[dict[str, Any]] = []
    mae_pure: list[tuple[float, float]] = []

    line_seasons = {"2024-25", "2025-26", "2026-27"}
    needed_dates: list[str] = []
    season_games_map: dict[str, list[dict[str, Any]]] = {}

    for s in seasons:
        p = CACHE_DIR / f"nba_gamelog_{s}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p, dtype={"GAME_ID": str})
        df["GAME_ID"] = df["GAME_ID"].astype(str).str.zfill(10)
        gid_s = df["GAME_ID"]
        if gid_s.str.startswith("002").any():
            df = df[gid_s.str.startswith("002")].copy()
        df["_date_str"] = pd.to_datetime(df["GAME_DATE"]).dt.strftime("%Y-%m-%d")
        df["_ymd"] = pd.to_datetime(df["GAME_DATE"]).dt.strftime("%Y%m%d")
        df = df.sort_values(["_date_str", "GAME_ID"]).reset_index(drop=True)
        paired = _prepare_nba_season_games(df)
        season_games_map[s] = paired
        if s in line_seasons:
            needed_dates.extend(g["ymd"] for g in paired)

    an_lines = _load_or_fetch_an_nba_lines(needed_dates) if needed_dates else {}

    nba_modes: tuple[tuple[str, float | None], ...] = (
        ("pure_model", 0.0),
        ("prior_015", 0.15),
        ("prod_prior_065", None),
    )
    an_records_by_anchor: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        anchor: {m_name: defaultdict(list) for m_name, _ in nba_modes}
        for anchor in ("an_open", "an_close")
    }
    an_clv: dict[str, list[float]] = defaultdict(list)
    an_mae: list[dict[str, float]] = []
    an_mkt_ml_bench: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for s, games_list in season_games_map.items():
        # Group pre-paired games by ascending date_str
        by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for g in games_list:
            by_date[g["date_str"]].append(g)

        prior_games: list[dict[str, Any]] = []
        for d_str in sorted(by_date.keys()):
            day_games = by_date[d_str]
            if len(prior_games) < 150:  # >= 150 prior games (~10 games/team burn-in)
                prior_games.extend(day_games)
                continue

            d_obj = day_games[0]["date_obj"]
            season_agg, recent_agg, rest_map, sos_net, sos_odp, gp_counts = _solve_nba_prior_fast(
                prior_games, d_obj
            )
            blended = blend_nba_stats(
                season_agg,
                recent_agg,
                rest_map=rest_map,
                sos_net_map=sos_net,
                sos_off_def_pace_map=sos_odp,
            )
            stats_by_team = {r["team"]: r for r in blended}
            if len(stats_by_team) < 20:
                prior_games.extend(day_games)
                continue
            lg_rtg = sum(float(r["off_metric"]) for r in blended) / len(blended)
            lg_pace = sum(float(r["pace_or_tempo"]) for r in blended) / len(blended)

            for g in day_games:
                if gp_counts.get(g["h_raw"], 0) < 10 or gp_counts.get(g["a_raw"], 0) < 10:
                    continue

                ht = g["h_can"]
                at = g["a_can"]
                hs = stats_by_team.get(ht)
                as_ = stats_by_team.get(at)
                if not hs or not as_:
                    continue

                fair = calculate_nba_fair_line(
                    hs,
                    as_,
                    home_injury_impact=0.0,
                    away_injury_impact=0.0,
                    league_avg_rtg=lg_rtg,
                    league_avg_pace=lg_pace,
                    league_avg_game_injury=None,
                )

                act_h = int(round(g["h_pts"]))
                act_a = int(round(g["a_pts"]))
                act_margin = float(act_h - act_a)
                act_total = float(act_h + act_a)
                mae_pure.append(
                    (
                        abs(fair.expected_home_margin - act_margin),
                        abs(float(fair.fair_total or 224.0) - act_total),
                    )
                )

                # Track A: 6-season pure model Moneyline (favorite)
                _, _, joint_pure = simulate_joint_scores(
                    "NBA",
                    fair.fair_home_spread,
                    float(fair.fair_total or 224.0),
                )
                if act_h != act_a:
                    fav_h = joint_pure.home_win_prob_pct >= joint_pure.away_win_prob_pct
                    fav_p = joint_pure.home_win_prob_pct if fav_h else joint_pure.away_win_prob_pct
                    fav_out = "win" if ((act_h > act_a) if fav_h else (act_a > act_h)) else "loss"
                    pure_ml_fav.append({"cover_prob_pct": fav_p, "push_prob_pct": 0.0, "outcome": fav_out})

                # Track B: Real Action Network lines (opening -> closing)
                ymd = g["ymd"]
                an_row = an_lines.get((ymd, ht, at))
                if not an_row:
                    continue

                sp_o_hl, sp_o_ho, _, sp_o_ao = an_row["sp_open"]
                sp_c_hl, sp_c_ho, _, sp_c_ao = an_row["sp_close"]
                tot_o, tot_o_ov, tot_o_un = an_row["tot_open"]
                tot_c, tot_c_ov, tot_c_un = an_row["tot_close"]
                ml_o_h, ml_o_a = an_row["ml_open"]
                ml_c_h, ml_c_a = an_row["ml_close"]

                if sp_o_hl is not None and tot_o is not None:
                    an_mae.append(
                        {
                            "fair_sp_vs_open": abs(fair.fair_home_spread - float(sp_o_hl)),
                            "fair_tot_vs_open": abs(float(fair.fair_total or 224.0) - float(tot_o)),
                            "fair_sp_vs_close": abs(fair.fair_home_spread - float(sp_c_hl)) if sp_c_hl is not None else np.nan,
                            "fair_tot_vs_close": abs(float(fair.fair_total or 224.0) - float(tot_c)) if tot_c is not None else np.nan,
                        }
                    )

                ml_o_hp = _devig_am(ml_o_h, ml_o_a)
                ml_c_hp = _devig_am(ml_c_h, ml_c_a)
                for b_key, bench_hp in (("an_open", ml_o_hp), ("an_close", ml_c_hp)):
                    if bench_hp is not None and act_h != act_a:
                        if bench_hp >= 50.0:
                            an_mkt_ml_bench[b_key].append({"cover_prob_pct": bench_hp, "push_prob_pct": 0.0, "outcome": 1 if act_h > act_a else 0})
                        else:
                            an_mkt_ml_bench[b_key].append({"cover_prob_pct": 100.0 - bench_hp, "push_prob_pct": 0.0, "outcome": 1 if act_a > act_h else 0})

                anchor_specs = (
                    ("an_open", sp_o_hl, sp_o_ho, sp_o_ao, tot_o, tot_o_ov, tot_o_un, ml_o_hp),
                    ("an_close", sp_c_hl, sp_c_ho, sp_c_ao, tot_c, tot_c_ov, tot_c_un, ml_c_hp),
                )
                for anchor_name, a_sp_hl, a_sp_ho, a_sp_ao, a_tot, a_tot_ov, a_tot_un, a_ml_hp in anchor_specs:
                    for mode_name, p_weight in nba_modes:
                        use_prior = p_weight is None or p_weight > 0.0
                        # 1. Spreads vs anchor line
                        if a_sp_hl is not None:
                            mkt_hl = float(a_sp_hl)
                            diff = mkt_hl - fair.fair_home_spread
                            is_h = diff >= 0.0
                            s_fair = fair.fair_home_spread if is_h else -fair.fair_home_spread
                            s_mkt = mkt_hl if is_h else -mkt_hl
                            s_odds = float(a_sp_ho if is_h else a_sp_ao) if (a_sp_ho if is_h else a_sp_ao) is not None else -110.0
                            cov_p, push_p, _, _, _ = simulate_spread_probability(
                                "NBA",
                                s_fair,
                                s_mkt,
                                s_odds,
                                opening_side_line=(s_mkt if use_prior else None),
                                prior_weight=p_weight,
                            )
                            side_m = act_margin if is_h else -act_margin
                            adj_s = side_m + s_mkt
                            sp_out = "win" if adj_s > 0 else ("loss" if adj_s < 0 else "push")
                            sp_rec = {"cover_prob_pct": cov_p, "push_prob_pct": push_p, "outcome": sp_out, "block_key": ymd}
                            an_records_by_anchor[anchor_name][mode_name]["spreads"].append(sp_rec)
                            if abs(diff) >= settings.nba_edge_threshold:
                                an_records_by_anchor[anchor_name][mode_name]["spreads_value"].append(sp_rec)
                            if anchor_name == "an_open" and mode_name == "pure_model" and sp_c_hl is not None:
                                s_close = float(sp_c_hl) if is_h else -float(sp_c_hl)
                                an_clv["spreads_all"].append(s_mkt - s_close)
                                if abs(diff) >= settings.nba_edge_threshold:
                                    an_clv["spreads_value"].append(s_mkt - s_close)

                        # 2. Totals vs anchor total
                        if a_tot is not None:
                            mkt_t = float(a_tot)
                            f_t = float(fair.fair_total or 224.0)
                            t_diff = f_t - mkt_t
                            t_side = "over" if t_diff >= 0.0 else "under"
                            t_odds = float(a_tot_ov if t_side == "over" else a_tot_un) if (a_tot_ov if t_side == "over" else a_tot_un) is not None else -110.0
                            cov_t, push_t, _, _, _ = simulate_total_probability(
                                "NBA",
                                f_t,
                                mkt_t,
                                t_side,
                                t_odds,
                                opening_total=(mkt_t if use_prior else None),
                                prior_weight=p_weight,
                            )
                            t_adj = (act_total - mkt_t) if t_side == "over" else (mkt_t - act_total)
                            t_out = "win" if t_adj > 0 else ("loss" if t_adj < 0 else "push")
                            t_rec = {"cover_prob_pct": cov_t, "push_prob_pct": push_t, "outcome": t_out, "block_key": ymd}
                            an_records_by_anchor[anchor_name][mode_name]["totals"].append(t_rec)
                            if abs(t_diff) >= settings.nba_total_edge_threshold:
                                an_records_by_anchor[anchor_name][mode_name]["totals_value"].append(t_rec)
                            if anchor_name == "an_open" and mode_name == "pure_model" and tot_c is not None:
                                c_t = float(tot_c)
                                clv_t = (c_t - mkt_t) if t_side == "over" else (mkt_t - c_t)
                                an_clv["totals_all"].append(clv_t)
                                if abs(t_diff) >= settings.nba_total_edge_threshold:
                                    an_clv["totals_value"].append(clv_t)

                        # 3. Moneyline vs anchor ML
                        if a_ml_hp is not None and act_h != act_a:
                            _, _, j_nba = simulate_joint_scores(
                                "NBA",
                                fair.fair_home_spread,
                                float(fair.fair_total or 224.0),
                                opening_home_spread=(float(a_sp_hl) if (use_prior and a_sp_hl is not None) else None),
                                opening_total=(float(a_tot) if (use_prior and a_tot is not None) else None),
                                prior_weight=p_weight,
                            )
                            fav_h = j_nba.home_win_prob_pct >= j_nba.away_win_prob_pct
                            fav_p = j_nba.home_win_prob_pct if fav_h else j_nba.away_win_prob_pct
                            fav_out = "win" if ((act_h > act_a) if fav_h else (act_a > act_h)) else "loss"
                            an_records_by_anchor[anchor_name][mode_name]["moneyline_fav"].append(
                                {"cover_prob_pct": fav_p, "push_prob_pct": 0.0, "outcome": fav_out, "block_key": ymd}
                            )

                            ml_ap = 100.0 - a_ml_hp
                            h_e = j_nba.home_win_prob_pct - a_ml_hp
                            a_e = j_nba.away_win_prob_pct - ml_ap
                            v_home = h_e >= a_e
                            v_p = j_nba.home_win_prob_pct if v_home else j_nba.away_win_prob_pct
                            v_out = "win" if ((act_h > act_a) if v_home else (act_a > act_h)) else "loss"
                            an_records_by_anchor[anchor_name][mode_name]["moneyline_value"].append(
                                {"cover_prob_pct": v_p, "push_prob_pct": 0.0, "outcome": v_out, "block_key": ymd}
                            )
                            if anchor_name == "an_open" and ml_c_hp is not None and mode_name == "prod_prior_065":
                                taken_p = a_ml_hp if v_home else ml_ap
                                close_p = ml_c_hp if v_home else (100.0 - ml_c_hp)
                                an_clv["ml_prob_clv_pp"].append(close_p - taken_p)

            prior_games.extend(day_games)

    nba_bootstrap = {
        anchor: {
            mkt_k: compute_block_bootstrap_delta(
                an_records_by_anchor[anchor]["prior_015"][mkt_k],
                an_records_by_anchor[anchor]["prod_prior_065"][mkt_k],
            )
            for mkt_k in ("spreads", "spreads_value", "totals", "totals_value", "moneyline_value")
        }
        for anchor in ("an_open", "an_close")
    }

    return {
        "pure_6season": {
            "seasons": f"{seasons[0]}..{seasons[-1]}",
            "n_games": len(mae_pure),
            "margin_mae": round(float(np.mean([r[0] for r in mae_pure])), 3),
            "total_mae": round(float(np.mean([r[1] for r in mae_pure])), 3),
            "moneyline_fav": compute_calibration_metrics(pure_ml_fav),
        },
        "with_action_network_lines": {
            "seasons": "2024-25..2026-27 (open->close)",
            "n_joined_games": len(an_mae),
            "mae": {
                "spread_vs_open": round(float(np.mean([r["fair_sp_vs_open"] for r in an_mae])), 3) if an_mae else None,
                "total_vs_open": round(float(np.mean([r["fair_tot_vs_open"] for r in an_mae])), 3) if an_mae else None,
                "spread_vs_close": round(float(np.nanmean([r["fair_sp_vs_close"] for r in an_mae])), 3) if an_mae else None,
                "total_vs_close": round(float(np.nanmean([r["fair_tot_vs_close"] for r in an_mae])), 3) if an_mae else None,
            },
            "clv": {
                k: {"n": len(vals), "avg_clv": round(float(np.mean(vals)), 3), "pos_pct": round(float(np.mean([v > 0 for v in vals])) * 100.0, 2)}
                for k, vals in an_clv.items()
                if vals
            },
            "market_ml_benchmark": compute_calibration_metrics(an_mkt_ml_bench["an_open"]),
            "market_ml_benchmarks": {
                k: compute_calibration_metrics(v) for k, v in an_mkt_ml_bench.items()
            },
            "modes": {
                mode: {k: compute_calibration_metrics(v) for k, v in d.items()}
                for mode, d in an_records_by_anchor["an_open"].items()
            },
            "by_anchor": {
                anchor: {
                    mode: {k: compute_calibration_metrics(v) for k, v in d.items()}
                    for mode, d in modes_d.items()
                }
                for anchor, modes_d in an_records_by_anchor.items()
            },
            "block_bootstrap_015_to_065": nba_bootstrap,
        },
    }


# ---------------------------------------------------------------------------
# 4. NHL Chronological Walk-Forward (MoneyPuck 2021-2026 + AN 2024-2026)
# ---------------------------------------------------------------------------
def evaluate_nhl_walkforward() -> dict[str, Any]:
    df = _load_moneypuck_games(min_season=2021)
    mp_rows = build_lagging_dataset(df)

    # Walk df directly with same >=8 game & >=40 league burn-in to attach canonical team names, dates, season, and SOS Ridge
    aligned_meta: list[dict[str, Any]] = []
    for season_key, sdf in df.group_by("season", maintain_order=True):
        s_num = int(season_key[0]) if isinstance(season_key, tuple) else int(season_key)
        team_games: dict[str, int] = defaultdict(int)
        lg_team_games = 0
        prior_matchups: list[dict[str, Any]] = []
        date_buffer: list[dict[str, Any]] = []
        cur_date: str | None = None
        cur_sos: dict[str, tuple[float, float]] = {}

        for r in sdf.iter_rows(named=True):
            ht_raw = str(r["playerTeam"])
            at_raw = str(r["opposingTeam"])
            gdate_str = str(r["gameDate"])
            if cur_date != gdate_str:
                if date_buffer:
                    prior_matchups.extend(date_buffer)
                    date_buffer.clear()
                cur_date = gdate_str
                recent_window = prior_matchups[-420:]
                cur_sos = solve_nhl_bayesian_goal_ratings(recent_window, alpha=8.0) if len(recent_window) >= 15 else {}

            ht_can = normalize_team_name("NHL", ht_raw)
            at_can = normalize_team_name("NHL", at_raw)
            if team_games[ht_raw] >= 8 and team_games[at_raw] >= 8 and lg_team_games >= 40:
                aligned_meta.append(
                    {
                        "season": s_num,
                        "date": gdate_str,
                        "home_team": ht_can,
                        "away_team": at_can,
                        "sos_h": cur_sos.get(ht_can),
                        "sos_a": cur_sos.get(at_can),
                    }
                )

            team_games[ht_raw] += 1
            team_games[at_raw] += 1
            lg_team_games += 2
            date_buffer.append(
                {
                    "home_team": ht_can,
                    "away_team": at_can,
                    "home_goals": float(r["goalsFor"]),
                    "away_goals": float(r["goalsAgainst"]),
                    "weight": 1.25,
                }
            )

    assert len(aligned_meta) == len(mp_rows), f"Aligned meta mismatch: {len(aligned_meta)} != {len(mp_rows)}"

    an_nhl_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    if AN_NHL_CACHE.exists():
        raw_an = json.loads(AN_NHL_CACHE.read_text(encoding="utf-8"))
        rows_an = raw_an.get("games", raw_an) if isinstance(raw_an, dict) else raw_an
        for r in rows_an:
            ht = normalize_team_name("NHL", str(r["home_team"]))
            at = normalize_team_name("NHL", str(r["away_team"]))
            an_nhl_lookup[(str(r["date"]), ht, at)] = r

    pure_ml_fav: list[dict[str, Any]] = []
    pure_pl_fav: list[dict[str, Any]] = []
    pure_tot_55: list[dict[str, Any]] = []
    pure_tot_60: list[dict[str, Any]] = []
    pure_tot_65: list[dict[str, Any]] = []
    mae_rows: list[tuple[float, float]] = []

    nhl_modes: tuple[tuple[str, float | None], ...] = (
        ("pure_model", 0.0),
        ("prod_current_015", None),
        ("counterfactual_060", 0.60),
    )
    an_records_by_anchor: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        anchor: {m_name: defaultdict(list) for m_name, _ in nhl_modes}
        for anchor in ("an_open", "an_close")
    }
    an_mkt_bench_by_anchor: dict[str, dict[str, list[dict[str, Any]]]] = {
        anchor: defaultdict(list) for anchor in ("an_open", "an_close")
    }
    an_clv_by_mode: dict[str, dict[str, list[float]]] = {
        m_name: defaultdict(list) for m_name, _ in nhl_modes
    }
    an_ev_picks: dict[str, dict[str, dict[str, list[float]]]] = {
        anchor: {m_name: defaultdict(list) for m_name, _ in nhl_modes}
        for anchor in ("an_open", "an_close")
    }

    xg_w = settings.nhl_xg_weight
    for d, meta in zip(mp_rows, aligned_meta):
        lg = d["lg_g"]
        xg_ratio = lg / max(1.5, d["lg_xg"])
        h_off = xg_w * (d["h_xgf"] * xg_ratio) + (1.0 - xg_w) * d["h_gf"]
        h_def = xg_w * (d["h_xga"] * xg_ratio) + (1.0 - xg_w) * d["h_ga"]
        a_off = xg_w * (d["a_xgf"] * xg_ratio) + (1.0 - xg_w) * d["a_gf"]
        a_def = xg_w * (d["a_xga"] * xg_ratio) + (1.0 - xg_w) * d["a_ga"]

        if meta["sos_h"] is not None:
            h_off = 0.65 * h_off + 0.35 * meta["sos_h"][0]
            h_def = 0.65 * h_def + 0.35 * meta["sos_h"][1]
        if meta["sos_a"] is not None:
            a_off = 0.65 * a_off + 0.35 * meta["sos_a"][0]
            a_def = 0.65 * a_def + 0.35 * meta["sos_a"][1]

        hs_dict = {
            "team": meta["home_team"],
            "off_metric": round(h_off, 3),
            "def_metric": round(h_def, 3),
            "rest_days": 0 if d["h_b2b"] == 1 else 1,
        }
        as_dict = {
            "team": meta["away_team"],
            "off_metric": round(a_off, 3),
            "def_metric": round(a_def, 3),
            "rest_days": 0 if d["a_b2b"] == 1 else 1,
        }
        fair = calculate_nhl_fair_line(
            hs_dict,
            as_dict,
            home_injury_impact=0.0,
            away_injury_impact=0.0,
            league_avg_goals=lg,
        )
        lam_h = float(fair.components["lambda_home"])
        lam_a = float(fair.components["lambda_away"])

        # Track A shootout correction: MoneyPuck sets shootout games as goalsFor == goalsAgainst
        mp_h = int(round(d["actual_h"]))
        mp_a = int(round(d["actual_a"]))
        is_so_tie = mp_h == mp_a
        act_tot_mp = mp_h + mp_a + (1 if is_so_tie else 0)

        _, _, joint_p = simulate_joint_scores(
            "NHL",
            fair.fair_home_spread,
            float(fair.fair_total or 6.1),
            lambda_home=lam_h,
            lambda_away=lam_a,
        )
        mae_rows.append(
            (
                abs((joint_p.projected_home_pts - joint_p.projected_away_pts) - (mp_h - mp_a)),
                abs(float(fair.fair_total or 6.1) - act_tot_mp),
            )
        )

        # Track A ML Favorite: exclude MoneyPuck shootout ties (winner unknown in MP)
        fav_h = joint_p.home_win_prob_pct >= joint_p.away_win_prob_pct
        if not is_so_tie:
            pure_ml_fav.append(
                {
                    "cover_prob_pct": joint_p.home_win_prob_pct if fav_h else joint_p.away_win_prob_pct,
                    "push_prob_pct": 0.0,
                    "outcome": "win" if ((mp_h > mp_a) if fav_h else (mp_a > mp_h)) else "loss",
                }
            )

        # Track A Puck Line (-1.5 favorite: shootouts are 1-goal games so -1.5 always loses)
        fav_pl_cov, _, _, _, _ = simulate_spread_probability(
            "NHL",
            fair.fair_home_spread if fav_h else -fair.fair_home_spread,
            -1.5,
            -110,
            fair_total=fair.fair_total,
            lambda_side=lam_h if fav_h else lam_a,
            lambda_opp=lam_a if fav_h else lam_h,
        )
        fav_margin = 1 if is_so_tie else ((mp_h - mp_a) if fav_h else (mp_a - mp_h))
        pure_pl_fav.append(
            {
                "cover_prob_pct": fav_pl_cov,
                "push_prob_pct": 0.0,
                "outcome": "win" if fav_margin >= 2 else "loss",
            }
        )

        # Track A Benchmark Totals 5.5, 6.0, 6.5 (+1 SO goal included in act_tot_mp)
        for ref_line, bucket in ((5.5, pure_tot_55), (6.0, pure_tot_60), (6.5, pure_tot_65)):
            t_side = "over" if float(fair.fair_total or 6.1) >= ref_line else "under"
            cov_t, push_t, _, _, _ = simulate_total_probability(
                "NHL",
                float(fair.fair_total or 6.1),
                ref_line,
                t_side,
                -110,
                lambda_home=lam_h,
                lambda_away=lam_a,
            )
            t_adj = (act_tot_mp - ref_line) if t_side == "over" else (ref_line - act_tot_mp)
            bucket.append(
                {
                    "cover_prob_pct": cov_t,
                    "push_prob_pct": push_t,
                    "outcome": "win" if t_adj > 0 else ("loss" if t_adj < 0 else "push"),
                }
            )

        # Track B: Real Action Network NHL lines (true final score w/ shootouts + strict hygiene)
        an = an_nhl_lookup.get((meta["date"], meta["home_team"], meta["away_team"]))
        if not an:
            continue
        an_h_raw = an.get("home_score")
        an_a_raw = an.get("away_score")
        if an_h_raw is None or an_a_raw is None or int(an_h_raw) == int(an_a_raw):
            continue
        an_h = int(an_h_raw)
        an_a = int(an_a_raw)
        an_tot = an_h + an_a

        ml_o_h, ml_o_a = an.get("ml_open") or (None, None)
        ml_c_h, ml_c_a = an.get("ml_close") or (None, None)
        sp_o_hl, sp_o_ho, _, sp_o_ao = an.get("sp_open") or (None, None, None, None)
        sp_c_hl, sp_c_ho, _, sp_c_ao = an.get("sp_close") or (None, None, None, None)
        tot_o_l, tot_o_ov, tot_o_un = an.get("tot_open") or (None, None, None)
        tot_c_l, tot_c_ov, tot_c_un = an.get("tot_close") or (None, None, None)

        ml_o_hp = _devig_am(ml_o_h, ml_o_a)
        ml_c_hp = _devig_am(ml_c_h, ml_c_a)
        sp_o_hp = _devig_am(sp_o_ho, sp_o_ao) if _is_valid_nhl_puckline(sp_o_hl) else None
        sp_c_hp = _devig_am(sp_c_ho, sp_c_ao) if _is_valid_nhl_puckline(sp_c_hl) else None
        tot_o_ov_p = _devig_am(tot_o_ov, tot_o_un) if _is_valid_nhl_total(tot_o_l) else None
        tot_c_ov_p = _devig_am(tot_c_ov, tot_c_un) if _is_valid_nhl_total(tot_c_l) else None

        anchor_specs = (
            ("an_open", ml_o_h, ml_o_a, ml_o_hp, sp_o_hl, sp_o_ho, sp_o_ao, sp_o_hp, tot_o_l, tot_o_ov, tot_o_un, tot_o_ov_p),
            ("an_close", ml_c_h, ml_c_a, ml_c_hp, sp_c_hl, sp_c_ho, sp_c_ao, sp_c_hp, tot_c_l, tot_c_ov, tot_c_un, tot_c_ov_p),
        )

        for anchor_name, ml_h, ml_a, ml_hp, sp_hl, sp_ho, sp_ao, sp_hp, tot_l, tot_ov, tot_un, tot_ov_p in anchor_specs:
            if ml_hp is not None:
                fav_m_h = ml_hp >= 50.0
                an_mkt_bench_by_anchor[anchor_name]["ml"].append(
                    {
                        "cover_prob_pct": ml_hp if fav_m_h else (100.0 - ml_hp),
                        "push_prob_pct": 0.0,
                        "outcome": "win" if ((an_h > an_a) if fav_m_h else (an_a > an_h)) else "loss",
                    }
                )
            if sp_hl is not None and sp_hp is not None:
                fav_sp_h = sp_hp >= 50.0
                sp_b_out = "win" if (((an_h - an_a) + float(sp_hl) > 0) if fav_sp_h else ((an_a - an_h) - float(sp_hl) > 0)) else "loss"
                an_mkt_bench_by_anchor[anchor_name]["pl"].append(
                    {
                        "cover_prob_pct": sp_hp if fav_sp_h else (100.0 - sp_hp),
                        "push_prob_pct": 0.0,
                        "outcome": sp_b_out,
                    }
                )
            if tot_l is not None and tot_ov_p is not None:
                ov_m = tot_ov_p >= 50.0
                t_adj_m = (an_tot - float(tot_l)) if ov_m else (float(tot_l) - an_tot)
                an_mkt_bench_by_anchor[anchor_name]["totals"].append(
                    {
                        "cover_prob_pct": tot_ov_p if ov_m else (100.0 - tot_ov_p),
                        "push_prob_pct": 0.0,
                        "outcome": "win" if t_adj_m > 0 else ("loss" if t_adj_m < 0 else "push"),
                    }
                )

            for mode_name, p_weight in nhl_modes:
                use_prior = p_weight is None or p_weight > 0.0
                # 1. Moneyline
                if ml_hp is not None:
                    _, _, j_nhl = simulate_joint_scores(
                        "NHL",
                        fair.fair_home_spread,
                        float(fair.fair_total or 6.1),
                        opening_total=(float(tot_l) if (use_prior and tot_l is not None and tot_ov_p is not None) else None),
                        lambda_home=lam_h,
                        lambda_away=lam_a,
                        opening_home_ml_prob=(ml_hp if use_prior else None),
                        opening_total_over_prob=(tot_ov_p if (use_prior and tot_ov_p is not None) else None),
                        prior_weight=p_weight,
                    )
                    fav_h = j_nhl.home_win_prob_pct >= j_nhl.away_win_prob_pct
                    an_records_by_anchor[anchor_name][mode_name]["moneyline_fav"].append(
                        {
                            "cover_prob_pct": j_nhl.home_win_prob_pct if fav_h else j_nhl.away_win_prob_pct,
                            "push_prob_pct": 0.0,
                            "outcome": "win" if ((an_h > an_a) if fav_h else (an_a > an_h)) else "loss",
                            "season": meta["season"],
                            "block_key": meta["date"],
                        }
                    )
                    ml_ap = 100.0 - ml_hp
                    h_e = j_nhl.home_win_prob_pct - ml_hp
                    a_e = j_nhl.away_win_prob_pct - ml_ap
                    v_h = h_e >= a_e
                    v_p = j_nhl.home_win_prob_pct if v_h else j_nhl.away_win_prob_pct
                    v_won = (an_h > an_a) if v_h else (an_a > an_h)
                    an_records_by_anchor[anchor_name][mode_name]["moneyline_value"].append(
                        {
                            "cover_prob_pct": v_p,
                            "push_prob_pct": 0.0,
                            "outcome": "win" if v_won else "loss",
                            "season": meta["season"],
                            "block_key": meta["date"],
                        }
                    )
                    v_odds = float(ml_h if v_h else ml_a) if (ml_h if v_h else ml_a) is not None else -110.0
                    v_b = _american_to_decimal_profit(v_odds)
                    v_ev = ((v_p / 100.0) * v_b - (1.0 - v_p / 100.0)) * 100.0
                    if max(h_e, a_e) >= settings.ml_edge_prob_threshold and v_ev > 0.0:
                        an_ev_picks[anchor_name][mode_name]["ml_ev"].append(v_ev)
                        an_ev_picks[anchor_name][mode_name]["ml_pnl"].append(v_b if v_won else -1.0)
                        an_ev_picks[anchor_name][mode_name]["ml_dog"].append(1.0 if v_odds > 0 else 0.0)
                        if anchor_name == "an_open" and ml_c_hp is not None:
                            t_p = ml_hp if v_h else ml_ap
                            c_p = ml_c_hp if v_h else (100.0 - ml_c_hp)
                            an_clv_by_mode[mode_name]["ml_ev_clv_pp"].append(c_p - t_p)
                    if anchor_name == "an_open" and ml_c_hp is not None:
                        t_p = ml_hp if v_h else ml_ap
                        c_p = ml_c_hp if v_h else (100.0 - ml_c_hp)
                        an_clv_by_mode[mode_name]["ml_prob_clv_pp"].append(c_p - t_p)

                # 2. Puck Line
                if sp_hl is not None and sp_hp is not None and sp_ho is not None and sp_ao is not None:
                    mkt_hl = float(sp_hl)
                    anchor_h_ml_p = ml_hp if (use_prior and ml_hp is not None) else None
                    h_cov, _, _, h_ev, _ = simulate_spread_probability(
                        "NHL",
                        fair.fair_home_spread,
                        mkt_hl,
                        float(sp_ho),
                        fair_total=fair.fair_total,
                        lambda_side=lam_h,
                        lambda_opp=lam_a,
                        opening_side_ml_prob=anchor_h_ml_p,
                        prior_weight=p_weight,
                    )
                    a_cov, _, _, a_ev, _ = simulate_spread_probability(
                        "NHL",
                        -fair.fair_home_spread,
                        -mkt_hl,
                        float(sp_ao),
                        fair_total=fair.fair_total,
                        lambda_side=lam_a,
                        lambda_opp=lam_h,
                        opening_side_ml_prob=(100.0 - anchor_h_ml_p) if anchor_h_ml_p is not None else None,
                        prior_weight=p_weight,
                    )
                    h_e = h_cov - sp_hp
                    a_e = a_cov - (100.0 - sp_hp)
                    v_h = h_e >= a_e
                    v_cov = h_cov if v_h else a_cov
                    v_ev = h_ev if v_h else a_ev
                    v_line = mkt_hl if v_h else -mkt_hl
                    v_odds = float(sp_ho if v_h else sp_ao)
                    v_margin = (an_h - an_a) if v_h else (an_a - an_h)
                    v_won = (v_margin + v_line) > 0
                    an_records_by_anchor[anchor_name][mode_name]["puckline_value"].append(
                        {
                            "cover_prob_pct": v_cov,
                            "push_prob_pct": 0.0,
                            "outcome": "win" if v_won else "loss",
                            "season": meta["season"],
                            "block_key": meta["date"],
                        }
                    )
                    if max(h_e, a_e) >= settings.nhl_puckline_edge_prob_threshold and v_ev > 0.0:
                        v_b = _american_to_decimal_profit(v_odds)
                        an_ev_picks[anchor_name][mode_name]["pl_ev"].append(v_ev)
                        an_ev_picks[anchor_name][mode_name]["pl_pnl"].append(v_b if v_won else -1.0)
                        if (
                            anchor_name == "an_open"
                            and sp_c_hl is not None
                            and abs(float(sp_c_hl) - mkt_hl) < 1e-6
                            and sp_c_hp is not None
                        ):
                            t_p = sp_hp if v_h else (100.0 - sp_hp)
                            c_p = sp_c_hp if v_h else (100.0 - sp_c_hp)
                            an_clv_by_mode[mode_name]["pl_ev_clv_pp"].append(c_p - t_p)
                    if (
                        anchor_name == "an_open"
                        and sp_c_hl is not None
                        and abs(float(sp_c_hl) - mkt_hl) < 1e-6
                        and sp_c_hp is not None
                    ):
                        t_p = sp_hp if v_h else (100.0 - sp_hp)
                        c_p = sp_c_hp if v_h else (100.0 - sp_c_hp)
                        an_clv_by_mode[mode_name]["pl_prob_clv_pp"].append(c_p - t_p)

                # 3. Totals (Option A exact PMF inversion)
                if tot_l is not None and tot_ov_p is not None and tot_ov is not None and tot_un is not None:
                    mkt_t = float(tot_l)
                    f_t = float(fair.fair_total or 6.1)
                    t_side = "over" if f_t >= mkt_t else "under"
                    t_odds = float(tot_ov if t_side == "over" else tot_un)
                    cov_t, push_t, _, _, _ = simulate_total_probability(
                        "NHL",
                        f_t,
                        mkt_t,
                        t_side,
                        t_odds,
                        opening_total=(mkt_t if use_prior else None),
                        lambda_home=lam_h,
                        lambda_away=lam_a,
                        opening_total_over_prob=(tot_ov_p if use_prior else None),
                        prior_weight=p_weight,
                    )
                    t_adj = (an_tot - mkt_t) if t_side == "over" else (mkt_t - an_tot)
                    an_records_by_anchor[anchor_name][mode_name]["totals"].append(
                        {
                            "cover_prob_pct": cov_t,
                            "push_prob_pct": push_t,
                            "outcome": "win" if t_adj > 0 else ("loss" if t_adj < 0 else "push"),
                            "season": meta["season"],
                            "block_key": meta["date"],
                        }
                    )

    seasons_improved: dict[str, dict[str, dict[str, int]]] = {}
    for anchor in ("an_open", "an_close"):
        seasons_improved[anchor] = {}
        for mkt_k in ("moneyline_value", "puckline_value", "totals"):
            b_rows = an_records_by_anchor[anchor]["prod_current_015"][mkt_k]
            c_rows = an_records_by_anchor[anchor]["counterfactual_060"][mkt_k]
            imp = {"brier": 0, "log_loss": 0, "ece": 0, "total_seasons": 0}
            for s in sorted({r["season"] for r in b_rows}):
                bm = compute_calibration_metrics([r for r in b_rows if r["season"] == s])
                cm = compute_calibration_metrics([r for r in c_rows if r["season"] == s])
                imp["total_seasons"] += 1
                if (cm["brier_score"] or 999) < (bm["brier_score"] or 999):
                    imp["brier"] += 1
                if (cm["log_loss"] or 999) < (bm["log_loss"] or 999):
                    imp["log_loss"] += 1
                if (cm["ece_pp"] or 999) < (bm["ece_pp"] or 999):
                    imp["ece"] += 1
            seasons_improved[anchor][mkt_k] = imp

    bootstrap_015_to_060 = {
        anchor: {
            "full_2024_2026": {
                mkt_k: compute_block_bootstrap_delta(
                    an_records_by_anchor[anchor]["prod_current_015"][mkt_k],
                    an_records_by_anchor[anchor]["counterfactual_060"][mkt_k],
                )
                for mkt_k in ("moneyline_value", "puckline_value", "totals")
            },
            "oos_2025_2026": {
                mkt_k: compute_block_bootstrap_delta(
                    [r for r in an_records_by_anchor[anchor]["prod_current_015"][mkt_k] if r["season"] >= 2025],
                    [r for r in an_records_by_anchor[anchor]["counterfactual_060"][mkt_k] if r["season"] >= 2025],
                )
                for mkt_k in ("moneyline_value", "puckline_value", "totals")
            },
        }
        for anchor in ("an_open", "an_close")
    }

    ev_picks_summary = {}
    for anchor in ("an_open", "an_close"):
        ev_picks_summary[anchor] = {}
        for mode_name, _ in nhl_modes:
            d_ev = an_ev_picks[anchor][mode_name]
            n_ml_slate = len(an_records_by_anchor[anchor][mode_name]["moneyline_value"])
            n_pl_slate = len(an_records_by_anchor[anchor][mode_name]["puckline_value"])
            ev_picks_summary[anchor][mode_name] = {
                "ml": {
                    "n_picks": len(d_ev["ml_ev"]),
                    "slate_pct": round(100.0 * len(d_ev["ml_ev"]) / max(1, n_ml_slate), 2),
                    "mean_ev_pct": round(float(np.mean(d_ev["ml_ev"])), 2) if d_ev["ml_ev"] else None,
                    "roi_pct": round(float(np.mean(d_ev["ml_pnl"])) * 100.0, 2) if d_ev["ml_pnl"] else None,
                    "dog_share_pct": round(float(np.mean(d_ev["ml_dog"])) * 100.0, 1) if d_ev["ml_dog"] else None,
                },
                "pl": {
                    "n_picks": len(d_ev["pl_ev"]),
                    "slate_pct": round(100.0 * len(d_ev["pl_ev"]) / max(1, n_pl_slate), 2),
                    "mean_ev_pct": round(float(np.mean(d_ev["pl_ev"])), 2) if d_ev["pl_ev"] else None,
                    "roi_pct": round(float(np.mean(d_ev["pl_pnl"])) * 100.0, 2) if d_ev["pl_pnl"] else None,
                },
            }

    return {
        "pure_5season_moneypuck": {
            "seasons": "2021..2026 (>=8 GP burn-in, SO fixed)",
            "n_games": len(mae_rows),
            "margin_mae": round(float(np.mean([r[0] for r in mae_rows])), 3),
            "total_mae": round(float(np.mean([r[1] for r in mae_rows])), 3),
            "moneyline_fav": compute_calibration_metrics(pure_ml_fav),
            "puckline_fav_minus1_5": compute_calibration_metrics(pure_pl_fav),
            "totals_5_5": compute_calibration_metrics(pure_tot_55),
            "totals_6_0": compute_calibration_metrics(pure_tot_60),
            "totals_6_5": compute_calibration_metrics(pure_tot_65),
        },
        "with_action_network_lines": {
            "seasons": "2024-25..2026-27 (open->close, clean hygiene)",
            "n_joined_games": len(an_records_by_anchor["an_open"]["pure_model"]["moneyline_fav"]),
            "clv_by_mode": {
                m_name: {
                    k: {"n": len(vals), "avg_clv": round(float(np.mean(vals)), 3), "pos_pct": round(float(np.mean([v > 0 for v in vals])) * 100.0, 2)}
                    for k, vals in clv_d.items()
                    if vals
                }
                for m_name, clv_d in an_clv_by_mode.items()
            },
            "market_benchmarks_by_anchor": {
                anchor: {k: compute_calibration_metrics(v) for k, v in d.items()}
                for anchor, d in an_mkt_bench_by_anchor.items()
            },
            "by_anchor": {
                anchor: {
                    mode: {k: compute_calibration_metrics(v) for k, v in d.items()}
                    for mode, d in modes_d.items()
                }
                for anchor, modes_d in an_records_by_anchor.items()
            },
            "seasons_improved_015_to_060": seasons_improved,
            "ev_picks_summary": ev_picks_summary,
            "block_bootstrap_015_to_060": bootstrap_015_to_060,
        },
    }


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("Running NFL walk-forward OOS calibration (2021-2026)...", flush=True)
    nfl = evaluate_nfl_walkforward()
    print("Running NBA walk-forward OOS calibration (2021-22..2026-27)...", flush=True)
    nba = evaluate_nba_walkforward()
    print("Running NHL walk-forward OOS calibration (2021..2026)...", flush=True)
    nhl = evaluate_nhl_walkforward()

    report = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "elapsed_sec": round(time.time() - t0, 2),
        "nfl": nfl,
        "nba": nba,
        "nhl": nhl,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDone in {report['elapsed_sec']}s. Full report written to {REPORT_JSON}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
