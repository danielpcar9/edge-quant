"""
Nested walk-forward OOS audit: rebuild the NFL full-game fair TOTAL with an opponent-adjusted ridge
(points / pass EPA / rush EPA), a preseason prior and a single exponential recency.

Production (`engine/fair_line.py:calculate_nfl_fair_line`):

    fair_total = 43.6 + 1.9 indoor + 17.5 (off_h + off_a) + 6.5 (def_h + def_a)      <- "strength" block
                 + 0.22 (plays - 62) + rz_adj + inj_total_adj + weather_adj + rest_total_adj   <- offsets

`off_metric` / `def_metric` (ingestors/stats_nfl.py:compute_nfl_team_metrics) apply recency three times (2x weight
on the last 4 weeks in the EPA ridge, 65/35 ridge vs raw blend, raw = 0.60 L4 + 0.40 season), have no preseason
prior (week 1 starts from the previous season's raw form) and mix pass and rush EPA.

Candidate: per (game, offense) row, `y = mu + off[offense] + def[defense] + h * is_home` (h = 0 at neutral sites),
solved as a weighted ridge for each target separately:

    pts  = points scored by the offense
    pass = sum of the offense's pass-play EPA
    rush = sum of the offense's run-play EPA
    epa  = pass + rush (no-split control)

Recency is applied ONCE (exponential half-life in weeks, incremental like `eval_nfl_ratings_oos.replay_season`);
off/def shrink with `alpha` toward the preseason prior `rho x` (end-of-S-1 ratings of the same target), mu and h
shrink weakly toward their end-of-S-1 values. Ratings for week w use only games of weeks < w (+ the S-1 prior).
Mapping to the total, fit IN-FOLD (training seasons only) by OLS:

    total = a + b_ind indoor + sum_k b_k (yhat_k,home_off + yhat_k,away_off) + offsets

with offsets = the production pace + rz + injury + weather + rest terms (fixed, subtracted from the target).
Pre-registered grid: feature_set {pass_rush, pts+pass_rush, epa, pts} x hl {8, 16, 32, inf} x alpha {4, 8, 16}
x rho {0, 0.5, 0.9} = 144 configs. Two target arms: A (mapping fit vs final total), B (vs closing total).
Nested walk-forward: for each S in 2021..2026 select (config, mapping) on 2018..S-1 by MAE vs the closing total,
freeze, score S (REG + POST, completed games with a closing total). Paired season-week block bootstrap B = 4,000.

Metrics vs production: total MAE vs close / final, Brier / Log-Loss of P(over the close) (engine.probability,
production prior/sigma), 1H total MAE vs the real 1H total (production 1H path: x 0.49, 30% profile blend), totals
CLV on the Action Network opener subset (production threshold 2.0). Spreads / moneyline are untouched.

Gate (per arm): pooled nested 95% CI < 0 on total MAE (close or final) or over Brier, or CI > 0 on totals CLV;
Delta <= 0 on that metric in >= 4/6 test seasons; and nothing significantly worse (total MAE, over Brier / LL,
1H MAE, CLV). If both arms pass, the lower over Brier ships. Otherwise `rejected`.

Data: nflverse games.csv / play-by-play / injuries (CC-BY-4.0) via scripts/eval_nfl_ratings_oos.py caches.
Output: validation/nfl_totals_ridge_oos_results.json
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import scripts.eval_nfl_ratings_oos as nr  # noqa: E402
import scripts.eval_nfl_rest_oos as er  # noqa: E402
from engine.fair_line import (  # noqa: E402
    FIRST_HALF_PROFILE_WEIGHT,
    NFL_1H_TOTAL_SCALE,
    NFL_TOTAL_DEF_EPA_WEIGHT,
    NFL_TOTAL_INDOOR_BOOST,
    NFL_TOTAL_OFF_EPA_WEIGHT,
    NFL_TOTAL_OUTDOOR_BASE,
    calculate_first_half_fair_line,
    calculate_nfl_fair_line,
    nfl_rest_adjustments,
)
from ingestors.stats_nfl import compute_nfl_half_profiles, compute_nfl_team_metrics  # noqa: E402
from engine.ridge_ratings import nfl_franchise_key  # noqa: E402
from ingestors.team_names import normalize_team_name  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nfl_totals_ridge_oos_results.json"
COMP_VERSION = 1
FIT_FIRST_SEASON = 2018
TEST_SEASONS: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026)
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "pass_rush": ("pass", "rush"),
    "pts_pass_rush": ("pts", "pass", "rush"),
    "epa": ("epa",),
    "pts": ("pts",),
}
HL_GRID: tuple[float | None, ...] = (8.0, 16.0, 32.0, None)
ALPHA_GRID: tuple[float, ...] = (4.0, 8.0, 16.0)
RHO_GRID: tuple[float, ...] = (0.0, 0.5, 0.9)
# Edge-of-grid extension (pre-registered 2026-12-10, `--extended`): production picked alpha = 4, the lowest value.
EXT_ALPHA_GRID: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0)
EXT_OUT_JSON = _ROOT / "validation" / "nfl_totals_ridge_grid_ext_oos_results.json"
MU_H_PENALTY = 1.0  # weak shrinkage of league mean / home term toward their end-of-S-1 values
TARGETS: tuple[str, ...] = ("pts", "pass", "rush", "epa")


# ---------------------------------------------------------------------------------------------------------------
# Data: production total components (pace / rz / injury / weather), per-offense targets, real 1H totals
# ---------------------------------------------------------------------------------------------------------------
def _components_prep(force: bool = False) -> dict[str, dict[str, Any]]:
    """Per game: production fair total + its offsets, 1H fair total, real 1H total, per-offense pass/rush EPA."""
    cache = nr.CACHE_DIR / f"nfl_totals_components_v{COMP_VERSION}.json"
    if cache.exists() and not force:
        return json.loads(cache.read_text())
    prep = {g["game_id"]: g for g in nr.prepare_dataset()["games"]}
    games_all = nr._load_games()
    out: dict[str, dict[str, Any]] = {}
    for season in nr.ALL_SEASONS:
        t0 = time.time()
        g = games_all.filter(pl.col("season") == season).sort(["week", "gameday", "game_id"])
        pbp = nr._load_pbp(season)
        plays = pbp.filter(
            pl.col("play_type").is_in(["pass", "run"]) & pl.col("epa").is_not_null() & pl.col("posteam").is_not_null()
        )
        split: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
        for r in plays.group_by(["game_id", "posteam", "play_type"]).agg(pl.col("epa").sum().alias("s")).to_dicts():
            split[(str(r["game_id"]), nfl_franchise_key(r["posteam"]))][str(r["play_type"])] = float(r["s"])
        h1 = {
            str(r["game_id"]): float(r["t"])
            for r in pbp.filter(pl.col("qtr") <= 2)
            .group_by("game_id")
            .agg((pl.col("total_home_score") + pl.col("total_away_score")).max().alias("t"))
            .to_dicts()
            if r["t"] is not None
        }
        prev_pbp: pl.DataFrame | None = None
        for week in sorted(int(w) for w in g["week"].unique().to_list()):
            prior_pbp = pbp.filter(pl.col("week") < week)
            if prior_pbp.height < 200:
                if prev_pbp is None and season - 1 in nr.ALL_SEASONS:
                    prev_pbp = nr._load_pbp(season - 1)
                prior_pbp = prev_pbp if prev_pbp is not None else prior_pbp
            has_prior = prior_pbp is not None and prior_pbp.height >= 200
            stats_map = {m["team"]: m for m in compute_nfl_team_metrics(prior_pbp)} if has_prior else {}
            prof_map = {p["team"]: p for p in compute_nfl_half_profiles(prior_pbp)} if has_prior else {}
            for row in g.filter(pl.col("week") == week).iter_rows(named=True):
                gid = str(row["game_id"])
                pg = prep.get(gid)
                if pg is None:
                    continue
                h_abbr, a_abbr = nfl_franchise_key(row["home_team"]), nfl_franchise_key(row["away_team"])
                ht, at = normalize_team_name("NFL", h_abbr), normalize_team_name("NFL", a_abbr)
                hs, as_ = stats_map.get(ht), stats_map.get(at)
                roof = str(row.get("roof") or "outdoors").lower()
                is_indoor = roof in ("dome", "closed")
                wx: list[str] = []
                if not is_indoor:
                    if row.get("wind") is not None:
                        wx.append(f"{int(round(float(row['wind'])))} mph")
                    if row.get("temp") is not None:
                        wx.append(f"{int(round(float(row['temp'])))}°F")
                rec: dict[str, Any] = {
                    "is_indoor": bool(is_indoor),
                    "home_pass": split.get((gid, h_abbr), {}).get("pass"),
                    "home_rush": split.get((gid, h_abbr), {}).get("run"),
                    "away_pass": split.get((gid, a_abbr), {}).get("pass"),
                    "away_rush": split.get((gid, a_abbr), {}).get("run"),
                    "act_1h_total": h1.get(gid),
                }
                if hs and as_:
                    ph, pa = prof_map.get(ht), prof_map.get(at)
                    f1 = calculate_nfl_fair_line(
                        dict(hs), dict(as_), pg["inj_h"], pg["inj_a"],
                        is_neutral=bool(pg["is_neutral"]), is_indoor=is_indoor,
                        weather_condition=" | ".join(wx) if wx else None,
                        home_half_profile=ph, away_half_profile=pa,
                    )
                    h1f = calculate_first_half_fair_line(f1, ph, pa)
                    c = f1.components
                    strength = (
                        NFL_TOTAL_OUTDOOR_BASE
                        + (NFL_TOTAL_INDOOR_BOOST if is_indoor else 0.0)
                        + (float(hs["off_metric"]) + float(as_["off_metric"])) * NFL_TOTAL_OFF_EPA_WEIGHT
                        + (float(hs["def_metric"]) + float(as_["def_metric"])) * NFL_TOTAL_DEF_EPA_WEIGHT
                    )
                    prof_1h = bool(ph and pa and ph.get("net_1h") is not None and pa.get("net_1h") is not None)
                    rec.update(
                        fair_total=float(f1.fair_total),
                        fair_total_1h=float(h1f.fair_total),
                        prof_1h=prof_1h,
                        strength=strength,
                        pace_adj=float(c["pace_adj"]),
                        rz_adj=float(c["rz_adj"]),
                        inj_total_adj=float(c["inj_total_adj"]),
                        weather_adj=float(c["weather_adj"]),
                    )
                out[gid] = rec
        print(f"components {season}: {sum(1 for _ in g.iter_rows())} games ({time.time() - t0:.0f}s)", flush=True)
    cache.write_text(json.dumps(out))
    return out


def _build() -> tuple[dict[int, list[dict[str, Any]]], list[str], dict[str, Any]]:
    data = nr.prepare_dataset()
    comps = _components_prep()
    rest = {
        str(r["game_id"]): (r.get("home_rest"), r.get("away_rest"))
        for r in nr._load_games().select(["game_id", "home_rest", "away_rest"]).to_dicts()
    }
    an_open: dict[tuple[int, int, str], float] = {}
    if er.AN_TOTALS_OPEN.exists():
        for x in json.loads(er.AN_TOTALS_OPEN.read_text())["games"]:
            if x.get("open_total") is not None:
                an_open[(int(x["season"]), int(x["week"]), normalize_team_name("NFL", str(x["home"])))] = float(x["open_total"])
    by_season: dict[int, list[dict[str, Any]]] = defaultdict(list)
    parity_diffs: list[float] = []
    for g in data["games"]:
        c = comps.get(g["game_id"], {})
        hr, ar = rest.get(g["game_id"], (None, None))
        _, rest_t = nfl_rest_adjustments(hr, ar)
        x = dict(g)
        x.update(
            is_indoor=bool(c.get("is_indoor", False)),
            home_pass=c.get("home_pass"), home_rush=c.get("home_rush"),
            away_pass=c.get("away_pass"), away_rush=c.get("away_rush"),
            act_1h_total=c.get("act_1h_total"),
            rest_total_adj=rest_t,
            an_open_total=an_open.get((int(g["season"]), int(g["week"]), normalize_team_name("NFL", g["home_team"]))),
        )
        if "fair_total" in c and g.get("base_inj_total") is not None:
            parity_diffs.append(abs(c["fair_total"] - float(g["base_inj_total"])))
            offsets = c["pace_adj"] + c["rz_adj"] + c["inj_total_adj"] + c["weather_adj"] + rest_t
            x.update(
                offsets=offsets,
                prod_total=round(c["fair_total"] + rest_t, 1),
                prod_total_1h=c["fair_total_1h"] + (1.0 - (FIRST_HALF_PROFILE_WEIGHT if c["prof_1h"] else 0.0)) * NFL_1H_TOTAL_SCALE * rest_t,
                h1_factor=(1.0 - (FIRST_HALF_PROFILE_WEIGHT if c["prof_1h"] else 0.0)) * NFL_1H_TOTAL_SCALE,
                strength=c["strength"],
            )
        by_season[int(g["season"])].append(x)
    for s in by_season:
        by_season[s].sort(key=lambda z: (z["week"], z["game_id"]))
    teams = sorted({g["home_team"] for g in data["games"]} | {g["away_team"] for g in data["games"]})
    parity = {
        "components_vs_prep_base_inj_total_max_abs_pts": round(float(max(parity_diffs)), 4) if parity_diffs else None,
        "n": len(parity_diffs),
    }
    return by_season, teams, parity


# ---------------------------------------------------------------------------------------------------------------
# Totals ridge (off/def per team + league mean + home term), causal replay with a single exponential recency
# ---------------------------------------------------------------------------------------------------------------
def _target_rows(g: dict[str, Any], target: str) -> list[tuple[str, str, float, float]]:
    """(offense, defense, is_home, y) rows for one completed game; empty when the target is missing."""
    if not g["completed"]:
        return []
    home_flag = 0.0 if g["is_neutral"] else 1.0
    vals: dict[str, tuple[float | None, float | None]] = {
        "pts": (g["home_score"], g["away_score"]),
        "pass": (g["home_pass"], g["away_pass"]),
        "rush": (g["home_rush"], g["away_rush"]),
        "epa": (
            None if g["home_pass"] is None or g["home_rush"] is None else g["home_pass"] + g["home_rush"],
            None if g["away_pass"] is None or g["away_rush"] is None else g["away_pass"] + g["away_rush"],
        ),
    }
    yh, ya = vals[target]
    if yh is None or ya is None:
        return []
    return [(g["home_team"], g["away_team"], home_flag, float(yh)), (g["away_team"], g["home_team"], 0.0, float(ya))]


def _add_rows(S: np.ndarray, b: np.ndarray, rows: list[tuple[str, str, float, float]], idx: dict[str, int], n: int, w: float) -> None:
    for off, de, hf, y in rows:
        x = np.zeros(2 * n + 2)
        x[idx[off]] = 1.0
        x[n + idx[de]] = 1.0
        x[2 * n] = 1.0
        x[2 * n + 1] = hf
        S += w * np.outer(x, x)
        b += w * y * x


def solve_end_of_season(games: list[dict[str, Any]], target: str, idx: dict[str, int], alpha: float, hl: float | None) -> np.ndarray | None:
    """End-of-season ratings (zero prior for off/def, near-free mu/h), recency relative to the last week."""
    n = len(idx)
    done = [g for g in games if g["completed"]]
    if not done:
        return None
    last = max(int(g["week"]) for g in done)
    d = 1.0 if hl is None else 0.5 ** (1.0 / hl)
    S = np.zeros((2 * n + 2, 2 * n + 2))
    b = np.zeros(2 * n + 2)
    for g in done:
        _add_rows(S, b, _target_rows(g, target), idx, n, d ** (last - int(g["week"])))
    pen = np.full(2 * n + 2, alpha)
    pen[2 * n:] = 1e-3
    theta = np.linalg.solve(S + np.diag(pen), b)
    return theta


def prior_vector(prev_theta: np.ndarray | None, rho: float, n: int) -> np.ndarray:
    p = np.zeros(2 * n + 2)
    if prev_theta is None:
        return p
    o, de = prev_theta[:n], prev_theta[n:2 * n]
    p[:n] = rho * (o - o.mean())
    p[n:2 * n] = rho * (de - de.mean())
    p[2 * n] = prev_theta[2 * n] + o.mean() + de.mean()
    p[2 * n + 1] = prev_theta[2 * n + 1]
    return p


def replay_totals(games: list[dict[str, Any]], target: str, idx: dict[str, int], prior: np.ndarray, alpha: float, hl: float | None) -> np.ndarray:
    """Predicted (home offense + away offense) target sum for each game, fit only on earlier weeks."""
    n = len(idx)
    d = 1.0 if hl is None else 0.5 ** (1.0 / hl)
    S = np.zeros((2 * n + 2, 2 * n + 2))
    b = np.zeros(2 * n + 2)
    pen = np.full(2 * n + 2, alpha)
    pen[2 * n:] = MU_H_PENALTY
    P = np.diag(pen)
    by_week: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for g in games:
        by_week[int(g["week"])].append(g)
    preds: dict[str, float] = {}
    prev_week: int | None = None
    for wk in sorted(by_week):
        if prev_week is not None:
            gap = wk - prev_week
            S *= d ** gap
            b *= d ** gap
            w = d ** (wk - 1 - prev_week)
            for g in by_week[prev_week]:
                _add_rows(S, b, _target_rows(g, target), idx, n, w)
        th = np.linalg.solve(S + P, b + pen * prior)
        for g in by_week[wk]:
            hi, ai = idx[g["home_team"]], idx[g["away_team"]]
            hf = 0.0 if g["is_neutral"] else 1.0
            preds[g["game_id"]] = 2 * th[2 * n] + th[hi] + th[n + ai] + th[ai] + th[n + hi] + hf * th[2 * n + 1]
        prev_week = wk
    return np.array([preds[g["game_id"]] for g in games])


# ---------------------------------------------------------------------------------------------------------------
# Mapping, nested selection and metrics
# ---------------------------------------------------------------------------------------------------------------
def _design(rows: list[dict[str, Any]], feats: tuple[str, ...], key: str) -> np.ndarray:
    return np.column_stack([np.ones(len(rows)), [1.0 if r["is_indoor"] else 0.0 for r in rows]] + [[r[key][f] for r in rows] for f in feats])


def fit_mapping(rows: list[dict[str, Any]], feats: tuple[str, ...], key: str, target: str) -> np.ndarray:
    X = _design(rows, feats, key)
    y = np.array([(r["act_total"] if target == "final" else r["total_line"]) - r["offsets"] for r in rows])
    return np.linalg.lstsq(X, y, rcond=None)[0]


def _predict(rows: list[dict[str, Any]], feats: tuple[str, ...], key: str, coef: np.ndarray) -> np.ndarray:
    return _design(rows, feats, key) @ coef + np.array([r["offsets"] for r in rows])


def _metric_arrays(rows: list[dict[str, Any]], tk: str) -> dict[str, np.ndarray]:
    n = len(rows)
    out = {k: np.full(n, np.nan) for k in ("total_mae_vs_close", "total_mae_vs_final", "over_brier", "over_logloss", "total_1h_mae_vs_final")}
    for i, r in enumerate(rows):
        t = r[tk]
        out["total_mae_vs_final"][i] = abs(t - r["act_total"])
        out["total_mae_vs_close"][i] = abs(t - r["total_line"])
        ou = r["act_total"] - r["total_line"]
        if abs(ou) > 1e-9:
            b, ll = er._bl(er._p_over(t, r["total_line"]), 1 if ou > 0 else 0)
            out["over_brier"][i], out["over_logloss"][i] = b, ll
        if r.get("act_1h_total") is not None:
            t1 = r["prod_total_1h"] + r["h1_factor"] * (t - r["prod_total"])
            out["total_1h_mae_vs_final"][i] = abs(t1 - r["act_1h_total"])
    return out


def _compare(rows: list[dict[str, Any]], tk: str, base_tk: str = "prod_total") -> dict[str, Any]:
    lc, lb = _metric_arrays(rows, tk), _metric_arrays(rows, base_tk)
    blocks = [r["block"] for r in rows]
    out: dict[str, Any] = {"n_games": len(rows)}
    for k in lc:
        ok = ~np.isnan(lc[k]) & ~np.isnan(lb[k])
        if not ok.any():
            continue
        d, lo, hi = nr._block_ci([b for b, o in zip(blocks, ok) if o], lc[k][ok] - lb[k][ok])
        out[k] = {
            "n": int(ok.sum()),
            "cand": round(float(np.mean(lc[k][ok])), 5),
            "base": round(float(np.mean(lb[k][ok])), 5),
            "delta": d,
            "ci_95": [lo, hi],
            "significant": bool(hi < 0.0 or lo > 0.0),
        }
    return out


def _phase_a(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"production_by_season": {}}
    for s in sorted({r["season"] for r in rows}):
        rs = [r for r in rows if r["season"] == s]
        f = np.array([r["prod_total"] for r in rs])
        c = np.array([r["total_line"] for r in rs])
        a = np.array([r["act_total"] for r in rs])
        out["production_by_season"][str(s)] = {
            "n": len(rs),
            "mae_vs_close": round(float(np.mean(np.abs(f - c))), 3),
            "mae_vs_final": round(float(np.mean(np.abs(f - a))), 3),
            "close_mae_vs_final": round(float(np.mean(np.abs(c - a))), 3),
            "bias_close_minus_fair": round(float(np.mean(c - f)), 3),
            "slope_close_on_fair": round(nr._slope(f, c), 3),
        }
    pts = np.array([[r["home_score"], r["home_pass"], r["home_rush"]] for r in rows if r["home_pass"] is not None and r["home_rush"] is not None]
                   + [[r["away_score"], r["away_pass"], r["away_rush"]] for r in rows if r["away_pass"] is not None and r["away_rush"] is not None])
    out["per_offense_game_corr_with_points"] = {
        "pass_epa_sum": round(float(np.corrcoef(pts[:, 0], pts[:, 1])[0, 1]), 3),
        "rush_epa_sum": round(float(np.corrcoef(pts[:, 0], pts[:, 2])[0, 1]), 3),
        "n": int(len(pts)),
    }
    # Effective weight of the last 4 games in production (season ~ week 10): ridge 2x on L4 (65%) + raw 0.6 L4 / 0.4 season (35%)
    n_g = 9
    ridge_l4 = 4 * 2.0 / (4 * 2.0 + (n_g - 4) * 1.0)
    raw_l4 = 0.60 + 0.40 * 4 / n_g
    d16 = 0.5 ** (1 / 16.0)
    wts = np.array([d16 ** k for k in range(n_g)])
    out["recency_weight_on_last_4_of_9_games"] = {
        "production_triple": round(0.65 * ridge_l4 + 0.35 * raw_l4, 3),
        "exponential_hl16": round(float(wts[:4].sum() / wts.sum()), 3),
        "uniform": round(4 / n_g, 3),
    }
    return out


def _engine_parity(by_season: dict[int, list[dict[str, Any]]], teams: list[str], probes: tuple[tuple[int, int], ...] = ((2021, 1), (2022, 9), (2024, 14), (2025, 5), (2026, 12))) -> dict[str, Any]:
    """Max |script replay strength - engine.ridge_ratings.nfl_total_team_ratings strength| at the shipped constants."""
    from engine.ridge_ratings import (
        NFL_TOTAL_RIDGE_ALPHA,
        NFL_TOTAL_RIDGE_CARRYOVER,
        NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS,
        NFL_TOTAL_RIDGE_MAPPING,
        NFL_TOTAL_RIDGE_TARGETS,
        nfl_total_team_ratings,
    )

    idx = {t: i for i, t in enumerate(teams)}

    def conv(gs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            dict(home_team=g["home_team"], away_team=g["away_team"], week=g["week"], is_neutral=g["is_neutral"],
                 home_score=g["home_score"], away_score=g["away_score"], home_pass_epa=g["home_pass"],
                 away_pass_epa=g["away_pass"], home_rush_epa=g["home_rush"], away_rush_epa=g["away_rush"])
            for g in gs if g["completed"]
        ]

    diffs: list[float] = []
    for s, wk in probes:
        preds: dict[str, dict[str, float]] = {}
        for t in NFL_TOTAL_RIDGE_TARGETS:
            end = solve_end_of_season(by_season[s - 1], t, idx, NFL_TOTAL_RIDGE_ALPHA, NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS)
            pri = prior_vector(end, NFL_TOTAL_RIDGE_CARRYOVER, len(idx))
            pr = replay_totals(by_season[s], t, idx, pri, NFL_TOTAL_RIDGE_ALPHA, NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS)
            preds[t] = {g["game_id"]: float(v) for g, v in zip(by_season[s], pr)}
        res = nfl_total_team_ratings(conv([g for g in by_season[s] if g["week"] < wk]), conv(by_season[s - 1]), target_week=wk)
        assert res is not None
        rt, hterm = res
        for g in (g for g in by_season[s] if g["week"] == wk):
            script = sum(NFL_TOTAL_RIDGE_MAPPING[t] * preds[t][g["game_id"]] for t in NFL_TOTAL_RIDGE_TARGETS)
            h, a = g["home_team"], g["away_team"]
            eng = rt[h][0] + rt[a][0] + rt[h][1] + rt[a][1] + (0.0 if g["is_neutral"] else hterm)
            diffs.append(abs(script - eng))
    return {"engine_vs_script_strength_max_abs_pts": round(float(max(diffs)), 4), "n_probe_games": len(diffs)}


def run(write_json: bool = True) -> dict[str, Any]:
    t0 = time.time()
    by_season, teams, parity = _build()
    assert parity["components_vs_prep_base_inj_total_max_abs_pts"] is not None and parity["components_vs_prep_base_inj_total_max_abs_pts"] <= 0.05, parity
    idx = {t: i for i, t in enumerate(teams)}

    # 1) causal replays for every (target, hl, alpha, rho)
    feats_store: dict[tuple[str, float | None, float, float], dict[str, float]] = {}
    for target in TARGETS:
        for hl in HL_GRID:
            for alpha in ALPHA_GRID:
                end_cache = {s: solve_end_of_season(by_season[s - 1], target, idx, alpha, hl) for s in range(FIT_FIRST_SEASON, 2027)}
                for rho in RHO_GRID:
                    store: dict[str, float] = {}
                    for s in range(FIT_FIRST_SEASON, 2027):
                        pri = prior_vector(end_cache[s], rho, len(idx))
                        pr = replay_totals(by_season[s], target, idx, pri, alpha, hl)
                        for g, p in zip(by_season[s], pr):
                            store[g["game_id"]] = float(p)
                    feats_store[(target, hl, alpha, rho)] = store
        print(f"replays {target} done ({time.time() - t0:.0f}s)", flush=True)

    rows: list[dict[str, Any]] = []
    for s in range(FIT_FIRST_SEASON, 2027):
        for g in by_season[s]:
            if not g["completed"] or g.get("prod_total") is None or g["total_line"] is None:
                continue
            r = dict(g)
            r["block"] = f"{s}_W{int(g['week']):02d}"
            r["act_total"] = g["home_score"] + g["away_score"]
            rows.append(r)
    phase_a = _phase_a(rows)

    configs = [(fs, hl, a, rho) for fs in FEATURE_SETS for hl in HL_GRID for a in ALPHA_GRID for rho in RHO_GRID]

    def _feat_key(cfg: tuple[str, float | None, float, float]) -> str:
        fs, hl, a, rho = cfg
        key = f"F|{fs}|{hl}|{a}|{rho}"
        if key not in rows[0]:
            for r in rows:
                r[key] = {t: feats_store[(t, hl, a, rho)][r["game_id"]] for t in FEATURE_SETS[fs]}
        return key

    arms = {"A_outcome": "final", "B_market": "close"}
    results: dict[str, Any] = {}
    test_rows = [r for r in rows if r["season"] in TEST_SEASONS]

    def _nested(arm: str, target: str, cfgs: list[tuple[str, float | None, float, float]], out_key: str) -> dict[str, Any]:
        folds: dict[str, Any] = {}
        for s in TEST_SEASONS:
            train = [r for r in rows if FIT_FIRST_SEASON <= r["season"] < s]
            best = None
            for cfg in cfgs:
                key = _feat_key(cfg)
                feats = FEATURE_SETS[cfg[0]]
                coef = fit_mapping(train, feats, key, target)
                mae = float(np.mean(np.abs(_predict(train, feats, key, coef) - np.array([r["total_line"] for r in train]))))
                if best is None or mae < best[0]:
                    best = (mae, cfg, coef)
            assert best is not None
            _, cfg, coef = best
            key = _feat_key(cfg)
            test = [r for r in rows if r["season"] == s]
            pred = _predict(test, FEATURE_SETS[cfg[0]], key, coef)
            for r, p in zip(test, pred):
                r[out_key] = round(float(p), 1)
            folds[str(s)] = {
                "config": {"feature_set": cfg[0], "half_life_weeks": cfg[1], "alpha": cfg[2], "rho": cfg[3]},
                "train_mae_vs_close": round(best[0], 4),
                "mapping": dict(zip(["intercept", "indoor"] + list(FEATURE_SETS[cfg[0]]), [round(float(c), 4) for c in coef])),
            }
        return folds

    ship_metrics = ("total_mae_vs_close", "total_mae_vs_final", "over_brier")
    harm_metrics = ship_metrics + ("over_logloss", "total_1h_mae_vs_final")
    for arm, target in arms.items():
        tk = f"{arm}_total"
        folds = _nested(arm, target, configs, tk)
        pooled = _compare(test_rows, tk)
        per_season = {str(s): _compare([r for r in test_rows if r["season"] == s], tk) for s in TEST_SEASONS}
        clv = er._clv_delta(test_rows, tk, "prod_total")
        improved = [m for m in ship_metrics if m in pooled and pooled[m]["significant"] and pooled[m]["delta"] < 0]
        if clv.get("significant") and clv["delta"] > 0:
            improved.append("totals_clv")
        consistent = [
            m for m in improved
            if m == "totals_clv" or sum(1 for v in per_season.values() if m in v and v[m]["delta"] <= 0.0) >= 4
        ]
        worse = [m for m in harm_metrics if m in pooled and pooled[m]["significant"] and pooled[m]["delta"] > 0]
        if clv.get("significant") and clv["delta"] < 0:
            worse.append("totals_clv")
        # Ablation: is the pass / rush split worth it? Same nested procedure with the feature set pinned.
        ablation: dict[str, Any] = {}
        for fs in FEATURE_SETS:
            ak = f"{arm}_abl_{fs}"
            _nested(arm, target, [c for c in configs if c[0] == fs], ak)
            ablation[fs] = {
                m: v for m, v in _compare(test_rows, ak).items() if m in ("total_mae_vs_close", "total_mae_vs_final", "over_brier")
            }
        split_vs_epa = _compare(test_rows, f"{arm}_abl_pass_rush", f"{arm}_abl_epa")
        results[arm] = {
            "fit_target": target,
            "folds": folds,
            "pooled_vs_prod": pooled,
            "per_season_vs_prod": per_season,
            "weeks_1_2_vs_prod": _compare([r for r in test_rows if r["week"] <= 2], tk),
            "weeks_3plus_vs_prod": _compare([r for r in test_rows if r["week"] >= 3], tk),
            "totals_clv_an_open": clv,
            "ablation_feature_set_pinned_vs_prod": ablation,
            "ablation_pass_rush_vs_epa": {
                m: v for m, v in split_vs_epa.items() if m in ("n_games", "total_mae_vs_close", "total_mae_vs_final", "over_brier", "over_logloss")
            },
            "gate": {"improved": improved, "consistent_4_of_6": consistent, "worse": worse, "passes": bool(consistent and not worse)},
        }
        print(f"{arm}: gate {results[arm]['gate']} ({time.time() - t0:.0f}s)", flush=True)

    passing = [a for a in arms if results[a]["gate"]["passes"]]
    if passing:
        sel = min(passing, key=lambda a: results[a]["pooled_vs_prod"]["over_brier"]["cand"])
        decision = "ship"
        train_all = [r for r in rows if r["season"] >= FIT_FIRST_SEASON]
        best = None
        for cfg in configs:
            key = _feat_key(cfg)
            coef = fit_mapping(train_all, FEATURE_SETS[cfg[0]], key, arms[sel])
            mae = float(np.mean(np.abs(_predict(train_all, FEATURE_SETS[cfg[0]], key, coef) - np.array([r["total_line"] for r in train_all]))))
            if best is None or mae < best[0]:
                best = (mae, cfg, coef)
        assert best is not None
        engine_parity = _engine_parity(by_season, teams)
        assert engine_parity["engine_vs_script_strength_max_abs_pts"] <= 0.01, engine_parity
        parity.update(engine_parity)
        consts = {
            "config": {"feature_set": best[1][0], "half_life_weeks": best[1][1], "alpha": best[1][2], "rho": best[1][3]},
            "mapping": dict(zip(["intercept", "indoor"] + list(FEATURE_SETS[best[1][0]]), [round(float(c), 4) for c in best[2]])),
        }
    else:
        sel, decision, consts = None, "rejected", None

    reasons = []
    for a in arms:
        g = results[a]["gate"]
        if not g["passes"]:
            reasons.append(f"{a}: improved={g['improved']}, consistent={g['consistent_4_of_6']}, worse={g['worse']}")
    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": (
            "NFL full-game totals rebuilt with an opponent-adjusted ridge (points / pass EPA / rush EPA), preseason "
            "prior (rho x end-of-S-1 ratings) and a single exponential recency, replacing the triple-recency "
            "EPA strength block; pace / rz / injury / weather / rest offsets kept; nested walk-forward 2021-2026"
        ),
        "decision": decision,
        "selected_arm": sel,
        "selected_constants": consts,
        "gate": {"passing_arms": passing, "reasons": reasons if decision == "rejected" else ["all gate conditions met"]},
        "parity": parity,
        "baseline": "production fair_total (calculate_nfl_fair_line replay with injuries, weather, half profiles) + rest_total_adj",
        "grid": {
            "feature_sets": {k: list(v) for k, v in FEATURE_SETS.items()},
            "half_life_weeks": list(HL_GRID), "alpha": list(ALPHA_GRID), "rho": list(RHO_GRID),
            "mu_h_penalty": MU_H_PENALTY, "n_configs": len(configs),
        },
        "test_seasons": list(TEST_SEASONS),
        "phase_a": phase_a,
        "arms": results,
        "runtime_s": round(time.time() - t0, 1),
    }
    out = nr._clean_json(out)
    if write_json:
        OUT_JSON.write_text(json.dumps(out, indent=2))
        print(f"wrote {OUT_JSON}")
    return out


def run_extended(write_json: bool = True) -> dict[str, Any]:
    """Edge-of-grid extension for the shipped B_market arm (alpha {1, 2} added).

    Candidate = nested walk-forward over the extended grid (mapping fit in-fold vs the close). Baseline = the same
    nested procedure with the production config pinned (only the mapping is refit in-fold), so both sides are
    equally out-of-sample; the exact production fair total (fixed all-season mapping) is reported as a secondary
    reference. Gate identical to `run`: a significant pooled gain on total MAE close/final or over Brier (or totals
    CLV) that holds (delta <= 0) in >= 4 of 6 test seasons, and nothing significantly worse.
    """
    global ALPHA_GRID
    from engine.ridge_ratings import (
        NFL_TOTAL_RIDGE_ALPHA,
        NFL_TOTAL_RIDGE_CARRYOVER,
        NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS,
        NFL_TOTAL_RIDGE_MAPPING,
        NFL_TOTAL_RIDGE_TARGETS,
    )

    ALPHA_GRID = EXT_ALPHA_GRID
    t0 = time.time()
    by_season, teams, parity = _build()
    idx = {t: i for i, t in enumerate(teams)}
    feats_store: dict[tuple[str, float | None, float, float], dict[str, float]] = {}
    for target in TARGETS:
        for hl in HL_GRID:
            for alpha in ALPHA_GRID:
                end_cache = {s: solve_end_of_season(by_season[s - 1], target, idx, alpha, hl) for s in range(FIT_FIRST_SEASON, 2027)}
                for rho in RHO_GRID:
                    store: dict[str, float] = {}
                    for s in range(FIT_FIRST_SEASON, 2027):
                        pri = prior_vector(end_cache[s], rho, len(idx))
                        for g, p in zip(by_season[s], replay_totals(by_season[s], target, idx, pri, alpha, hl)):
                            store[g["game_id"]] = float(p)
                    feats_store[(target, hl, alpha, rho)] = store
        print(f"replays {target} done ({time.time() - t0:.0f}s)", flush=True)

    rows: list[dict[str, Any]] = []
    for s in range(FIT_FIRST_SEASON, 2027):
        for g in by_season[s]:
            if not g["completed"] or g.get("prod_total") is None or g["total_line"] is None:
                continue
            r = dict(g)
            r["block"] = f"{s}_W{int(g['week']):02d}"
            r["act_total"] = g["home_score"] + g["away_score"]
            rows.append(r)
    test_rows = [r for r in rows if r["season"] in TEST_SEASONS]
    configs = [(fs, hl, a, rho) for fs in FEATURE_SETS for hl in HL_GRID for a in ALPHA_GRID for rho in RHO_GRID]
    prod_cfg = ("pts_pass_rush", NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS, NFL_TOTAL_RIDGE_ALPHA, NFL_TOTAL_RIDGE_CARRYOVER)
    assert FEATURE_SETS[prod_cfg[0]] == tuple(NFL_TOTAL_RIDGE_TARGETS), NFL_TOTAL_RIDGE_TARGETS

    def _feat_key(cfg: tuple[str, float | None, float, float]) -> str:
        fs, hl, a, rho = cfg
        key = f"F|{fs}|{hl}|{a}|{rho}"
        if key not in rows[0]:
            for r in rows:
                r[key] = {t: feats_store[(t, hl, a, rho)][r["game_id"]] for t in FEATURE_SETS[fs]}
        return key

    def _nested(cfgs: list[tuple[str, float | None, float, float]], out_key: str) -> dict[str, Any]:
        folds: dict[str, Any] = {}
        for s in TEST_SEASONS:
            train = [r for r in rows if FIT_FIRST_SEASON <= r["season"] < s]
            best = None
            for cfg in cfgs:
                key = _feat_key(cfg)
                coef = fit_mapping(train, FEATURE_SETS[cfg[0]], key, "close")
                mae = float(np.mean(np.abs(_predict(train, FEATURE_SETS[cfg[0]], key, coef) - np.array([r["total_line"] for r in train]))))
                if best is None or mae < best[0]:
                    best = (mae, cfg, coef)
            assert best is not None
            _, cfg, coef = best
            test = [r for r in rows if r["season"] == s]
            for r, p in zip(test, _predict(test, FEATURE_SETS[cfg[0]], _feat_key(cfg), coef)):
                r[out_key] = round(float(p), 1)
            folds[str(s)] = {
                "config": {"feature_set": cfg[0], "half_life_weeks": cfg[1], "alpha": cfg[2], "rho": cfg[3]},
                "train_mae_vs_close": round(best[0], 4),
            }
        return folds

    # Exact production strength (fixed shipped mapping) for reference
    pk = _feat_key(prod_cfg)
    coef_prod = np.array([NFL_TOTAL_RIDGE_MAPPING["intercept"], NFL_TOTAL_RIDGE_MAPPING["indoor"]] + [NFL_TOTAL_RIDGE_MAPPING[t] for t in FEATURE_SETS[prod_cfg[0]]])
    for r, p in zip(test_rows, _predict(test_rows, FEATURE_SETS[prod_cfg[0]], pk, coef_prod)):
        r["prod_fixed_total"] = round(float(p), 1)

    folds_prod = _nested([prod_cfg], "prod_nested_total")
    folds_ext = _nested(configs, "ext_total")
    pooled = _compare(test_rows, "ext_total", "prod_nested_total")
    per_season = {str(s): _compare([r for r in test_rows if r["season"] == s], "ext_total", "prod_nested_total") for s in TEST_SEASONS}
    clv = er._clv_delta(test_rows, "ext_total", "prod_nested_total")
    ship_metrics = ("total_mae_vs_close", "total_mae_vs_final", "over_brier")
    harm_metrics = ship_metrics + ("over_logloss", "total_1h_mae_vs_final")
    improved = [m for m in ship_metrics if m in pooled and pooled[m]["significant"] and pooled[m]["delta"] < 0]
    if clv.get("significant") and clv["delta"] > 0:
        improved.append("totals_clv")
    consistent = [m for m in improved if m == "totals_clv" or sum(1 for v in per_season.values() if m in v and v[m]["delta"] <= 0.0) >= 4]
    worse = [m for m in harm_metrics if m in pooled and pooled[m]["significant"] and pooled[m]["delta"] > 0]
    if clv.get("significant") and clv["delta"] < 0:
        worse.append("totals_clv")
    passes = bool(consistent and not worse)
    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": (
            "Edge-of-grid extension of the NFL totals ridge audit (alpha {1, 2} added to {4, 8, 16}); B_market arm "
            "only. Candidate = nested walk-forward over the extended grid; baseline = nested with the production "
            "config pinned (mapping refit in-fold)."
        ),
        "decision": "ship" if passes else "rejected",
        "gate": {"improved": improved, "consistent_4_of_6": consistent, "worse": worse, "passes": passes},
        "parity": parity,
        "production_config": {"feature_set": prod_cfg[0], "half_life_weeks": prod_cfg[1], "alpha": prod_cfg[2], "rho": prod_cfg[3]},
        "grid": {"feature_sets": {k: list(v) for k, v in FEATURE_SETS.items()}, "half_life_weeks": list(HL_GRID), "alpha": list(ALPHA_GRID), "rho": list(RHO_GRID), "n_configs": len(configs)},
        "folds_extended": folds_ext,
        "folds_production_pinned": folds_prod,
        "pooled_ext_vs_prod_nested": pooled,
        "per_season_ext_vs_prod_nested": per_season,
        "totals_clv_an_open": clv,
        "reference_prod_nested_vs_prod_fixed_mapping": _compare(test_rows, "prod_nested_total", "prod_fixed_total"),
        "runtime_s": round(time.time() - t0, 1),
    }
    out = nr._clean_json(out)
    if write_json:
        EXT_OUT_JSON.write_text(json.dumps(out, indent=2))
        print(f"wrote {EXT_OUT_JSON}")
    return out


if __name__ == "__main__" and "--extended" in sys.argv[1:]:
    res = run_extended()
    print(json.dumps({k: res[k] for k in ("decision", "gate", "folds_extended")}, indent=1))
    print({m: (x["delta"], x["ci_95"]) for m, x in res["pooled_ext_vs_prod_nested"].items() if isinstance(x, dict)})
    print("clv", res["totals_clv_an_open"])
    for s, v in res["per_season_ext_vs_prod_nested"].items():
        print(s, {m: x["delta"] for m, x in v.items() if isinstance(x, dict)})
elif __name__ == "__main__":
    res = run()
    print(json.dumps({k: res[k] for k in ("decision", "selected_arm", "gate", "parity")}, indent=2))
    for arm, v in res["arms"].items():
        print(arm, {m: (x["delta"], x["ci_95"]) for m, x in v["pooled_vs_prod"].items() if isinstance(x, dict)})
        print(arm, "clv", v["totals_clv_an_open"])
        print(arm, "split vs epa", v["ablation_pass_rush_vs_epa"])
