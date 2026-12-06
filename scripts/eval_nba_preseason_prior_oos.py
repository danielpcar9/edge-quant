"""
Walk-forward OOS audit: preseason (S-1) prior for the cloud NBA ESPN-results ridge.

Production cloud net_metric = blend_nba_cloud_ridge_net(byteam_net, ridge_net, team_gp) where ridge_net is
`solve_nba_espn_results_net_rating` shrunk toward 0 (league average) with alpha = 20, half-life 60d, and the
games-played ramp rho = min(1, gp / 20) phases it in because "early-season closes still anchor on preseason priors
the model lacks" (validation/nba_cloud_ridge_oos_results.json).

Candidate: the same ridge shrunk toward `c x rating(S-1)` (`nba_cloud_preseason_prior`: the same ridge fit on all
S-1 regular-season finals, no pace map, alpha 20 / half-life 60d, times carryover c), with the ramp and alpha
re-selected jointly (the ramp was a patch for the missing prior). wb = 0.50, wr = 1.20, half-life 60d,
NBA_NET_RATING_SHRINKAGE, totals (off/def), edge thresholds, guards, the 0.65 cover prior and sigma are untouched.

Zero leakage: the prior uses S-1 games only (all completed before S opens); ratings for day D use games < D
(same causal replay as scripts/eval_nba_cloud_ridge_oos.py, whose base fair line has parity 0.000 with production).

Pre-registered grid: c in {0, 0.3, 0.5, 0.7, 0.9} x ramp in {20, 10, none} x alpha in {20, 40} (30 configs);
(c=0, ramp=20, alpha=20) is production and must reproduce the cloud-ridge artifact's production metrics.
Nested walk-forward: 2025-26 selected on 2024-25, 2026-27 on 2024-26; rule minimax_segment (production rule),
pooled_mae reported alongside. Metrics vs production: MAE vs close / final, |close| >= 9, early (< Dec 16) and rest,
compression slope, and Brier / Log-Loss of P(home covers the close) via engine.probability.simulate_spread_probability
(default prior anchored to the close, production sigma), pushes excluded. Paired game-day block bootstrap B = 2,000.

Gate (ship): pooled nested 95% CI < 0 on MAE vs close, MAE vs final or Brier, with Delta <= 0 in both folds on that
metric; no MAE close / MAE final / Brier / LL significantly worse overall or in the early segment; and the
all-season selection keeps c > 0 (otherwise the change would not be a prior).
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import scripts.eval_nba_cloud_ridge_oos as cr  # noqa: E402
import scripts.eval_nba_large_edges_oos as le  # noqa: E402
from engine.fair_line import NBA_NET_RATING_SHRINKAGE, NBA_PACE_LEAGUE_AVG, NBA_PACE_SHRINKAGE  # noqa: E402
from engine.probability import simulate_spread_probability  # noqa: E402
from engine.ridge_ratings import solve_nba_espn_results_net_rating  # noqa: E402
from ingestors.stats_nba import (  # noqa: E402
    NBA_CLOUD_RIDGE_ALPHA,
    NBA_CLOUD_RIDGE_BASE_WEIGHT,
    NBA_CLOUD_RIDGE_HALF_LIFE_DAYS,
    NBA_CLOUD_RIDGE_RAMP_GAMES,
    NBA_CLOUD_RIDGE_WEIGHT,
    blend_nba_cloud_ridge_net,
)
from ingestors.team_names import normalize_team_name  # noqa: E402
from scripts.eval_nba_injury_oos import SEASONS, _fetch_parquet, _paired_block_bootstrap_ci  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nba_preseason_prior_oos_results.json"
CLOUD_RIDGE_JSON = _ROOT / "validation" / "nba_cloud_ridge_oos_results.json"

C_GRID: tuple[float, ...] = (0.0, 0.3, 0.5, 0.7, 0.9)
RAMP_GRID: tuple[float | None, ...] = (20.0, 10.0, None)
ALPHA_GRID: tuple[float, ...] = (20.0, 40.0)
PRIOR_FIT_ALPHA = 20.0
PRIOR_FIT_HALF_LIFE_DAYS = 60.0
HL = NBA_CLOUD_RIDGE_HALF_LIFE_DAYS
WB = NBA_CLOUD_RIDGE_BASE_WEIGHT
WR = NBA_CLOUD_RIDGE_WEIGHT
PROD_CFG: tuple[float, float | None, float] = (0.0, NBA_CLOUD_RIDGE_RAMP_GAMES, NBA_CLOUD_RIDGE_ALPHA)
PROD_K = 0.14
BIG_CLOSE = 9.0
EPS = 1e-6


# Candidate-only solver (decision "rejected": production engine/ridge_ratings.py is untouched). Exact copy of
# solve_nba_espn_results_net_rating plus an optional prior: penalty alpha * sum_t (r_t - prior_t)^2 (prior centered).
# With prior=None it must equal the production solver (asserted in _collect_margins and via the anchor).
def _solve_nba_ridge_with_prior(
    results: list[dict[str, object]],
    team_pace: dict[str, float] | None = None,
    alpha: float = 10.0,
    half_life_days: float | None = None,
    three_pt_luck_weight: float = 0.60,
    min_games: int = 30,
    prior: dict[str, float] | None = None,
) -> dict[str, float]:
    """
    Cloud-safe opponent-adjusted NBA Net Rating (points per 100 possessions) via weighted Bayesian Ridge
    fit on ESPN scoreboard final scores only (no stats.nba.com dependency):

        100 * (home_pts - away_pts - 3pt_luck) / game_poss = r_home - r_away + hca * (1 - is_neutral)

    `results` rows carry game_date ('YYYY-MM-DD'), home_team, away_team, home_score, away_score, is_neutral and
    optionally home_3pm/home_3pa/away_3pm/away_3pa (3PT shooting-luck regression at `three_pt_luck_weight`).
    `game_poss` is the mean of both teams' season pace from `team_pace` (league mean when unknown).
    Recency: exponential half-life in days relative to the latest game when `half_life_days` is set, else the
    production step weight (2.0x on the most recent 45% of games). Ratings are centered to sum zero.
    `prior` (optional, e.g. `nba_cloud_preseason_prior`): the ridge penalty becomes alpha * sum_t (r_t - prior_t)^2
    with the prior centered over its teams (teams absent from it shrink toward 0); None keeps the zero prior.
    """
    rows: list[tuple[str, str, str, float, float, bool, tuple[float, float, float, float] | None]] = []
    t3m_sum = t3a_sum = 0.0
    for r in results:
        try:
            ht = str(r["home_team"])
            at = str(r["away_team"])
            gd = str(r["game_date"])[:10]
            hs = float(r["home_score"])  # type: ignore[arg-type]
            as_ = float(r["away_score"])  # type: ignore[arg-type]
        except (KeyError, TypeError, ValueError):
            continue
        if not ht or not at or ht == at or not np.isfinite(hs) or not np.isfinite(as_) or hs + as_ <= 0:
            continue
        three: tuple[float, float, float, float] | None = None
        try:
            vals = tuple(float(r[k]) for k in ("home_3pm", "home_3pa", "away_3pm", "away_3pa"))  # type: ignore[arg-type]
            if all(np.isfinite(v) and v >= 0.0 for v in vals):
                three = vals  # type: ignore[assignment]
                t3m_sum += vals[0] + vals[2]
                t3a_sum += vals[1] + vals[3]
        except (KeyError, TypeError, ValueError):
            three = None
        rows.append((gd, ht, at, hs, as_, bool(r.get("is_neutral") or False), three))

    if len(rows) < min_games:
        return {}

    lg_3p = max(0.30, min(0.42, t3m_sum / t3a_sum)) if t3a_sum > 100.0 else None
    pace_map = {str(k): float(v) for k, v in (team_pace or {}).items() if v is not None and float(v) > 70.0}
    lg_pace = float(np.mean(list(pace_map.values()))) if pace_map else 100.0

    rows.sort(key=lambda x: x[0])
    teams = sorted({x[1] for x in rows} | {x[2] for x in rows})
    n = len(teams)
    if n < 4:
        return {}
    idx = {t: i for i, t in enumerate(teams)}
    m = len(rows)
    X = np.zeros((m, n + 1), dtype=np.float64)
    y = np.zeros(m, dtype=np.float64)
    w = np.ones(m, dtype=np.float64)

    last_day = np.datetime64(rows[-1][0])
    for k, (gd, ht, at, hs, as_, neutral, three) in enumerate(rows):
        margin = hs - as_
        if three_pt_luck_weight > 0.0 and lg_3p is not None and three is not None:
            h3m, h3a, a3m, a3a = three
            margin -= three_pt_luck_weight * 3.0 * ((h3m - lg_3p * h3a) - (a3m - lg_3p * a3a))
        poss = (pace_map.get(ht, lg_pace) + pace_map.get(at, lg_pace)) / 2.0
        X[k, idx[ht]] = 1.0
        X[k, idx[at]] = -1.0
        X[k, n] = 0.0 if neutral else 1.0
        y[k] = 100.0 * margin / poss
        if half_life_days is not None and half_life_days > 0:
            age = float((last_day - np.datetime64(gd)) / np.timedelta64(1, "D"))
            w[k] = 0.5 ** (age / float(half_life_days))
        else:
            w[k] = 2.0 if (k / m) >= 0.55 else 1.0

    reg = np.full(n + 1, float(alpha), dtype=np.float64)
    reg[n] = 1e-6
    A = (X * w[:, None]).T @ X + np.diag(reg)
    b = (X * w[:, None]).T @ y
    if prior:
        pv = {str(k): float(v) for k, v in prior.items() if v is not None and np.isfinite(float(v))}
        if pv:
            mu = float(np.mean(list(pv.values())))
            for t, i in idx.items():
                if t in pv:
                    b[i] += float(alpha) * (pv[t] - mu)
    beta = np.linalg.solve(A, b)
    ratings = beta[:n] - float(np.mean(beta[:n]))
    return {t: round(float(ratings[i]), 2) for i, t in enumerate(teams)}


def nba_cloud_preseason_prior(
    prev_results: list[dict[str, object]],
    carryover: float,
    alpha: float = 20.0,
    half_life_days: float | None = 60.0,
) -> dict[str, float]:
    """
    Preseason prior for the cloud NBA ridge from the PREVIOUS regular season only: the same ESPN-results ridge
    fit on all S-1 finals (no pace map: production has no S-1 pace) times `carryover`. Empty when S-1 is unusable
    or carryover <= 0 (then the ridge keeps its zero prior).
    """
    if carryover <= 0.0 or not prev_results:
        return {}
    end = _solve_nba_ridge_with_prior(prev_results, team_pace=None, alpha=alpha, half_life_days=half_life_days)
    return {t: round(float(carryover) * v, 3) for t, v in end.items()}


def _key(c: float, ramp: float | None, alpha: float) -> str:
    return f"c={c:.1f}|ramp={'none' if ramp is None else f'{ramp:g}gp'}|a={alpha:g}"


CONFIGS = [(c, rg, a) for c in C_GRID for rg in RAMP_GRID for a in ALPHA_GRID]
PROD_KEY = _key(*PROD_CFG)


def _season_games(season_yr: int) -> list[dict[str, Any]]:
    """Regular-season ESPN team-box finals (same parse as eval_nba_cloud_ridge_oos._collect_candidate_margins)."""
    tsea_df = _fetch_parquet(
        f"team_seasons_{season_yr}",
        f"https://basketball-data.billmill.org/nba/stats/team_seasons/season={season_yr}/data.parquet",
    )
    games_df = _fetch_parquet(
        f"games_{season_yr}",
        f"https://basketball-data.billmill.org/nba/stats/games/season={season_yr}/data.parquet",
    )
    tbox_df = _fetch_parquet(
        f"sdv_team_box_{season_yr}",
        f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_team_boxscores/team_box_{season_yr}.parquet",
    )
    tid_to_team = {
        str(tid): normalize_team_name("NBA", str(fn))
        for tid, fn in zip(tsea_df["team_id"].to_list(), tsea_df["full_name"].to_list())
        if fn
    }
    key_to_gid: dict[tuple[str, str, str], tuple[str, bool]] = {}
    for g in games_df.filter(pl.col("game_type") == "regular_season").to_dicts():
        gd_obj = g["game_date"]
        gd_str = gd_obj.isoformat() if isinstance(gd_obj, date) else str(gd_obj)[:10]
        ht = tid_to_team.get(str(g["home_team_id"]), "")
        at = tid_to_team.get(str(g["away_team_id"]), "")
        key_to_gid[(gd_str, ht, at)] = (str(g["game_id"]), bool(g.get("neutral_site") or False))

    tbox_reg = tbox_df.filter(pl.col("season_type") == 2)
    away_map = {int(r["game_id"]): r for r in tbox_reg.filter(pl.col("team_home_away") == "away").to_dicts()}
    games: list[dict[str, Any]] = []
    for hr in tbox_reg.filter(pl.col("team_home_away") == "home").to_dicts():
        ar = away_map.get(int(hr["game_id"]))
        if not ar:
            continue
        ht = normalize_team_name("NBA", str(hr["team_display_name"]))
        at = normalize_team_name("NBA", str(ar["team_display_name"]))
        if not ht or not at:
            continue
        gd_obj = hr["game_date"]
        gd_str = gd_obj.isoformat() if isinstance(gd_obj, date) else str(gd_obj)[:10]

        def _f(row: dict[str, Any], k: str) -> float:
            return float(row[k] or 0.0)

        pace = (
            (_f(hr, "field_goals_attempted") - _f(hr, "offensive_rebounds") + _f(hr, "turnovers") + 0.44 * _f(hr, "free_throws_attempted"))
            + (_f(ar, "field_goals_attempted") - _f(ar, "offensive_rebounds") + _f(ar, "turnovers") + 0.44 * _f(ar, "free_throws_attempted"))
        ) / 2.0
        if pace < 70.0:
            continue
        gid, neutral = key_to_gid.get((gd_str, ht, at), ("", False))
        games.append(
            {
                "gid": gid,
                "game_date": gd_str,
                "home_team": ht,
                "away_team": at,
                "home_score": _f(hr, "team_score"),
                "away_score": _f(ar, "team_score"),
                "home_3pm": _f(hr, "three_point_field_goals_made"),
                "home_3pa": _f(hr, "three_point_field_goals_attempted"),
                "away_3pm": _f(ar, "three_point_field_goals_made"),
                "away_3pa": _f(ar, "three_point_field_goals_attempted"),
                "is_neutral": neutral,
                "pace": pace,
            }
        )
    games.sort(key=lambda g: g["game_date"])
    return games


def _collect_margins() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Per game_id: causal byteam base net/pace and ridge nets for every (alpha, carryover) with the S-1 prior."""
    out: dict[str, dict[str, Any]] = {}
    prior_info: dict[str, Any] = {}
    prev_games = _season_games(SEASONS[0][0] - 1)
    for season_yr, season_label in SEASONS:
        games = _season_games(season_yr)
        if prev_games and games:
            assert max(g["game_date"] for g in prev_games) < min(g["game_date"] for g in games), "S-1 leaks into S"
        priors = {c: nba_cloud_preseason_prior(prev_games, c, PRIOR_FIT_ALPHA, PRIOR_FIT_HALF_LIFE_DAYS) for c in C_GRID}
        end_prev = nba_cloud_preseason_prior(prev_games, 1.0, PRIOR_FIT_ALPHA, PRIOR_FIT_HALF_LIFE_DAYS)
        end_cur = solve_nba_espn_results_net_rating(games, alpha=PRIOR_FIT_ALPHA, half_life_days=PRIOR_FIT_HALF_LIFE_DAYS)
        assert end_cur == _solve_nba_ridge_with_prior(
            games, alpha=PRIOR_FIT_ALPHA, half_life_days=PRIOR_FIT_HALF_LIFE_DAYS
        ), "local solver (prior=None) diverges from production"
        common = sorted(set(end_prev) & set(end_cur))
        prior_info[season_label] = {
            "n_prev_games": len(prev_games),
            "n_prior_teams": len(end_prev),
            "corr_end_prev_vs_end_season": round(
                float(np.corrcoef([end_prev[t] for t in common], [end_cur[t] for t in common])[0, 1]), 4
            ) if len(common) > 3 else None,
            "ols_slope_end_season_on_end_prev": round(
                float(np.polyfit([end_prev[t] for t in common], [end_cur[t] for t in common], 1)[0]), 4
            ) if len(common) > 3 else None,
        }

        by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for g in games:
            by_date[g["game_date"]].append(g)
        hist: dict[str, list[dict[str, Any]]] = defaultdict(list)
        played: list[dict[str, Any]] = []
        for cur_date in sorted(by_date.keys()):
            todays = by_date[cur_date]
            total_3m = sum(x["t3m"] for gl in hist.values() for x in gl)
            total_3a = sum(x["t3a"] for gl in hist.values() for x in gl)
            lg_3p = max(0.30, min(0.42, total_3m / total_3a)) if total_3a > 100.0 else None
            base = {tm: st for tm, gl in hist.items() if (st := cr._base_team_stats(gl, lg_3p)) is not None}
            if base and any(g["gid"] for g in todays):
                pace_map = {tm: v[1] for tm, v in base.items()}
                ridge = {
                    (a, c): _solve_nba_ridge_with_prior(
                        played, team_pace=pace_map, alpha=a, half_life_days=HL, prior=priors[c] or None
                    )
                    for a in ALPHA_GRID
                    for c in C_GRID
                }
                for g in todays:
                    ht, at = g["home_team"], g["away_team"]
                    if not g["gid"] or ht not in base or at not in base:
                        continue
                    out[g["gid"]] = {
                        "season": season_label,
                        "h_net": base[ht][0],
                        "a_net": base[at][0],
                        "h_pace": base[ht][1],
                        "a_pace": base[at][1],
                        "h_gp": len(hist[ht]),
                        "a_gp": len(hist[at]),
                        "ridge": {k: (v.get(ht), v.get(at)) for k, v in ridge.items()},
                    }
            for g in todays:
                hist[g["home_team"]].append(
                    {"pts": g["home_score"], "opts": g["away_score"], "pace": g["pace"], "t3m": g["home_3pm"], "t3a": g["home_3pa"], "o3m": g["away_3pm"], "o3a": g["away_3pa"]}
                )
                hist[g["away_team"]].append(
                    {"pts": g["away_score"], "opts": g["home_score"], "pace": g["pace"], "t3m": g["away_3pm"], "t3a": g["away_3pa"], "o3m": g["home_3pm"], "o3a": g["home_3pa"]}
                )
                played.append(g)
        prev_games = games
    return out, prior_info


def _cand_fair(pre_ridge_fair: float, m: dict[str, Any], c: float, ramp: float | None, alpha: float) -> float:
    """Pre-ridge production fair (v3 injuries, HCA, B2B) with the net_metric term swapped to the candidate ridge."""
    rh, ra = m["ridge"][(alpha, c)]
    h_net, a_net = m["h_net"], m["a_net"]
    if rh is None or ra is None:
        return pre_ridge_fair
    c_h = blend_nba_cloud_ridge_net(h_net, rh, m["h_gp"], base_weight=WB, ridge_weight=WR, ramp_games=ramp)
    c_a = blend_nba_cloud_ridge_net(a_net, ra, m["a_gp"], base_weight=WB, ridge_weight=WR, ramp_games=ramp)
    avg_pace = (m["h_pace"] + m["a_pace"]) / 2.0
    rp = NBA_PACE_SHRINKAGE * avg_pace + (1.0 - NBA_PACE_SHRINKAGE) * NBA_PACE_LEAGUE_AVG
    delta = ((c_h - c_a) - (h_net - a_net)) * NBA_NET_RATING_SHRINKAGE * (rp / 100.0)
    return round(pre_ridge_fair - delta, 2)


_COVER_CACHE: dict[tuple[float, float], float] = {}


def _p_home_cover(fair: float, close: float) -> float:
    """P(home covers the close | no push) from the production Student-t model (prior anchored to the close)."""
    k = (fair, close)
    if k not in _COVER_CACHE:
        cov, push, _, _, _ = simulate_spread_probability("NBA", fair, close, -110.0, opening_side_line=close)
        p = cov / max(EPS, 100.0 - push)
        _COVER_CACHE[k] = min(1.0 - EPS, max(EPS, p))
    return _COVER_CACHE[k]


def _losses(rows: list[dict[str, Any]], key: str) -> dict[str, np.ndarray]:
    close = np.array([r["close"] for r in rows])
    fair = np.array([r[key] for r in rows])
    actual = np.array([-r["actual_home_margin"] for r in rows])
    brier = np.full(len(rows), np.nan)
    ll = np.full(len(rows), np.nan)
    for i, r in enumerate(rows):
        y = r["home_cover"]
        if y is None:
            continue
        p = _p_home_cover(float(r[key]), float(r["close"]))
        brier[i] = (p - y) ** 2
        ll[i] = -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return {
        "mae_vs_close": np.abs(fair - close),
        "mae_vs_final": np.abs(fair - actual),
        "brier_cover_close": brier,
        "log_loss_cover_close": ll,
    }


def _paired(rows: list[dict[str, Any]], cand: str, base: str) -> dict[str, Any]:
    if not rows:
        return {}
    lc, lb = _losses(rows, cand), _losses(rows, base)
    out: dict[str, Any] = {"n": len(rows)}
    for m in lc:
        ok = ~np.isnan(lc[m])
        dates = [r["date"] for r, o in zip(rows, ok) if o]
        d, lo, hi = _paired_block_bootstrap_ci(dates, lc[m][ok], lb[m][ok])
        out[m] = {
            "n": int(ok.sum()),
            "cand": round(float(np.mean(lc[m][ok])), 5),
            "base": round(float(np.mean(lb[m][ok])), 5),
            "delta": round(d, 5),
            "ci_95": [round(lo, 5), round(hi, 5)],
            "significant": bool(hi < 0.0 or lo > 0.0),
        }
    return out


def _segment_rows(rows: list[dict[str, Any]], seg: str) -> list[dict[str, Any]]:
    return [r for r in rows if cr._segment(r["date"]) == seg]


def run_audit(write_json: bool = True) -> dict[str, Any]:
    t0 = time.time()
    le.CURR_SHRINK = cr.PROD_TOTAL_SHRINK
    base_recs, parity = le._collect_causal_dataset()
    margins, prior_info = _collect_margins()

    rows: list[dict[str, Any]] = []
    for r in base_recs:
        m = margins.get(r["game_id"])
        close = r["espn_close"] if r["espn_close"] is not None else r["an_close"]
        if m is None or close is None:
            continue
        pre = float(r["sp_by_k"][PROD_K])
        margin = float(r["actual_home_margin"])
        ats = margin + float(close)
        row = {
            "season": r["season"],
            "date": r["date"],
            "close": float(close),
            "actual_home_margin": margin,
            "home_cover": None if abs(ats) < 1e-9 else (1 if ats > 0 else 0),
            "gp_min": min(m["h_gp"], m["a_gp"]),
        }
        for cfg in CONFIGS:
            row[_key(*cfg)] = _cand_fair(pre, m, *cfg)
        rows.append(row)

    # Anchor: production arm must equal the cloud-ridge artifact's production in-sample metrics.
    ref = json.loads(CLOUD_RIDGE_JSON.read_text(encoding="utf-8"))["production_config"]["in_sample_metrics"]
    prod_mae_close = round(float(np.mean([abs(r[PROD_KEY] - r["close"]) for r in rows])), 4)
    prod_mae_final = round(float(np.mean([abs(r[PROD_KEY] + r["actual_home_margin"]) for r in rows])), 4)
    anchor = {
        "n_rows": len(rows),
        "ref_n": ref["n"],
        "prod_mae_vs_close": prod_mae_close,
        "ref_mae_vs_close": ref["mae_vs_close"],
        "prod_mae_vs_final": prod_mae_final,
        "ref_mae_vs_final": ref["mae_vs_final"],
    }
    anchor["match"] = bool(
        len(rows) == ref["n"] and prod_mae_close == ref["mae_vs_close"] and prod_mae_final == ref["mae_vs_final"]
    )
    assert anchor["match"], f"production arm does not reproduce the cloud-ridge artifact: {anchor}"

    seasons = [lbl for _, lbl in SEASONS]
    by_season = {s: [r for r in rows if r["season"] == s] for s in seasons}
    keys = [_key(*c) for c in CONFIGS]

    def _mae(rs: list[dict[str, Any]], key: str) -> float:
        return float(np.mean([abs(r[key] - r["close"]) for r in rs])) if rs else float("inf")

    def _seg_deltas(rs: list[dict[str, Any]], key: str) -> dict[str, float]:
        segs: dict[str, list[float]] = defaultdict(list)
        for r in rs:
            segs[f"{r['season']}|{cr._segment(r['date'])}"].append(abs(r[key] - r["close"]) - abs(r[PROD_KEY] - r["close"]))
        return {k: round(float(np.mean(v)), 4) for k, v in sorted(segs.items())}

    def _select(train: list[dict[str, Any]], rule: str) -> str:
        if rule == "pooled_mae":
            return min(keys, key=lambda k: (round(_mae(train, k), 6), k != PROD_KEY))
        return min(keys, key=lambda k: (round(max(_seg_deltas(train, k).values()), 3), round(_mae(train, k), 6), k != PROD_KEY))

    def _nested(rule: str) -> dict[str, Any]:
        col = f"nested_{rule}"
        per_season: dict[str, Any] = {}
        oos: list[dict[str, Any]] = []
        for i, s in enumerate(seasons[1:], start=1):
            train = [r for ss in seasons[:i] for r in by_season[ss]]
            bk = _select(train, rule)
            test = by_season[s]
            for r in test:
                r[col] = r[bk]
            oos.extend(test)
            per_season[s] = {
                "selected_on": seasons[:i],
                "selected_config": bk,
                "train_segment_deltas_vs_prod": _seg_deltas(train, bk),
                "test_vs_prod": _paired(test, col, PROD_KEY),
                "test_vs_prod_early": _paired(_segment_rows(test, "early"), col, PROD_KEY),
            }
        return {
            "per_season": per_season,
            "pooled_vs_prod": _paired(oos, col, PROD_KEY),
            "pooled_vs_prod_early": _paired(_segment_rows(oos, "early"), col, PROD_KEY),
            "pooled_vs_prod_rest": _paired(_segment_rows(oos, "rest"), col, PROD_KEY),
            "pooled_vs_prod_big_close": _paired([r for r in oos if abs(r["close"]) >= BIG_CLOSE], col, PROD_KEY),
            "pooled_vs_prod_gp_lt_30": _paired([r for r in oos if r["gp_min"] < 30], col, PROD_KEY),
            "pooled_metrics_prod": cr._metrics(oos, PROD_KEY),
            "pooled_metrics_nested": cr._metrics(oos, col),
        }

    nested_minimax = _nested("minimax_segment")
    nested_pooled = _nested("pooled_mae")
    full_key = _select(rows, "minimax_segment")
    full_cfg = CONFIGS[keys.index(full_key)]

    # Gate on the production rule (minimax_segment).
    ship_candidates = ("mae_vs_close", "mae_vs_final", "brier_cover_close")
    all_metrics = ("mae_vs_close", "mae_vs_final", "brier_cover_close", "log_loss_cover_close")
    pooled = nested_minimax["pooled_vs_prod"]
    early = nested_minimax["pooled_vs_prod_early"]
    improved = [m for m in ship_candidates if pooled[m]["significant"] and pooled[m]["delta"] < 0]
    folds_ok = [
        m for m in improved
        if all(v["test_vs_prod"][m]["delta"] <= 0.0 for v in nested_minimax["per_season"].values())
    ]
    worse = [f"pooled.{m}" for m in all_metrics if pooled[m]["significant"] and pooled[m]["delta"] > 0] + [
        f"early.{m}" for m in all_metrics if early[m]["significant"] and early[m]["delta"] > 0
    ]
    reasons: list[str] = []
    if not improved:
        reasons.append("no significant nested improvement in MAE vs close, MAE vs final or Brier")
    if improved and not folds_ok:
        reasons.append("significant pooled gain is not <= 0 in both test folds")
    if worse:
        reasons.append(f"significantly worse: {worse}")
    if full_cfg[0] <= 0.0:
        reasons.append("all-season selection keeps c = 0 (no preseason prior)")
    decision = "ship" if (folds_ok and not worse and full_cfg[0] > 0.0) else "rejected"
    if decision == "ship":
        reasons = ["all gate conditions met"]

    result = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": (
            "Preseason (S-1) prior for the cloud NBA ESPN-results ridge: shrink toward carryover x end-of-S-1 ridge "
            "instead of 0; only net_metric (spreads) changes, totals untouched"
        ),
        "decision": decision,
        "selected_constants": {
            "prior_carryover": full_cfg[0],
            "ramp_games": full_cfg[1],
            "alpha": full_cfg[2],
            "prior_fit_alpha": PRIOR_FIT_ALPHA,
            "prior_fit_half_life_days": PRIOR_FIT_HALF_LIFE_DAYS,
            "half_life_days": HL,
            "base_weight": WB,
            "ridge_weight": WR,
        } if decision == "ship" else None,
        "gate": {
            "rule": "minimax_segment",
            "improved_vs_production": improved,
            "consistent_both_folds": folds_ok,
            "worse_vs_production": worse,
            "all_season_selection": full_key,
            "reasons": reasons,
        },
        "finding": (
            "The S-1 prior moves the fair line toward the close (MAE vs close falls, mostly early season) but away from "
            "the outcome (MAE vs final and cover Brier/Log-Loss worse): early-season closes over-anchor on last season, "
            "so copying that anchor adds no predictive value. Production keeps the zero prior and the 20-game ramp."
        ) if decision == "rejected" else None,
        "production_arm": PROD_KEY,
        "parity_vs_production": parity,
        "anchor_vs_cloud_ridge_artifact": anchor,
        "prior_diagnostics": prior_info,
        "grid": {
            "carryover_c": list(C_GRID),
            "ramp_games": ["none" if r is None else r for r in RAMP_GRID],
            "alpha": list(ALPHA_GRID),
            "fixed": {"half_life_days": HL, "base_weight": WB, "ridge_weight": WR},
        },
        "bootstrap": {"method": "paired game-day block", "B": 2000, "seed": 42},
        "early_season_definition": "game date before Dec 16 of the season",
        "n_games_by_season": {s: len(v) for s, v in by_season.items()},
        "nested_minimax_segment": nested_minimax,
        "nested_pooled_mae": nested_pooled,
        "all_season": {
            "selected_minimax": full_key,
            "segment_deltas_vs_prod": {k: _seg_deltas(rows, k) for k in keys},
            "pooled_mae_vs_close": {k: round(_mae(rows, k), 4) for k in keys},
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    for r in rows:  # keep row dicts free of nested columns between runs
        r.pop("nested_minimax_segment", None)
        r.pop("nested_pooled_mae", None)
    if write_json:
        OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_audit(write_json="--no-write" not in sys.argv)
    print(json.dumps({k: res[k] for k in ("decision", "selected_constants", "gate", "anchor_vs_cloud_ridge_artifact", "prior_diagnostics")}, indent=1))
    for rule in ("nested_minimax_segment", "nested_pooled_mae"):
        nm = res[rule]
        print(rule, {s: v["selected_config"] for s, v in nm["per_season"].items()})
        for part in ("pooled_vs_prod", "pooled_vs_prod_early", "pooled_vs_prod_rest", "pooled_vs_prod_gp_lt_30"):
            print(" ", part, {m: (v["delta"], v["ci_95"]) for m, v in nm[part].items() if isinstance(v, dict)})
