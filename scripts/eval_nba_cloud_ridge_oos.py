"""
Walk-forward OOS audit: opponent-adjusted cloud NBA Net Rating ridge fit on ESPN scoreboard results.

Production (Render) cannot reach stats.nba.com, so cloud NBA ratings are plain ESPN `byteam` season averages
(3PT-luck regressed, 25% L10 blend) with NO strength-of-schedule adjustment. This audit replays 2024-27 regular
seasons strictly causally (ratings for day D use only games completed before D) and compares:

  * BASE: exact production cloud ratings (parity-checked against `calculate_nba_fair_line`, max diff 0.000,
          via scripts/eval_nba_large_edges_oos.py:_collect_causal_dataset including v3 injuries), and
  * CAND: net_metric = wb * BASE net + wr * ridge, where ridge = `solve_nba_espn_results_net_rating` fit on
          final scores + 3PM/3PA only (exactly the fields the ESPN scoreboard exposes). NBA_NET_RATING_SHRINKAGE
          (0.78) is untouched; off_metric/def_metric are untouched, so full-game and 1H totals are bit-identical.
          The ridge is a Bayesian (shrunk) estimate, so its calibrated weight wr can exceed 1.0. A games-played ramp
          (rho = min(1, gp / ramp)) phases the ridge in, since early-season closes still anchor on preseason priors.

Selection is nested walk-forward (2025-26 picked on 2024-25, 2026-27 picked on 2024-26) by MAE vs the public
closing spread. Reports MAE vs close, MAE vs final margin, the compression slope (close - fair) ~ close
(overall and |close| >= 9) and paired game-day block-bootstrap 95% CIs.

Data: sportsdataverse ESPN team box (CC-BY-4.0) + basketball-data.billmill.org ESPN betting lines/games.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import scripts.eval_nba_large_edges_oos as le  # noqa: E402
from engine.fair_line import NBA_NET_RATING_SHRINKAGE, NBA_PACE_LEAGUE_AVG, NBA_PACE_SHRINKAGE  # noqa: E402
from engine.ridge_ratings import solve_nba_espn_results_net_rating  # noqa: E402
from ingestors.stats_nba import ESPN_FALLBACK_L10_WEIGHT, blend_nba_cloud_ridge_net  # noqa: E402
from ingestors.team_names import normalize_team_name  # noqa: E402
from scripts.eval_nba_injury_oos import SEASONS, _fetch_parquet, _paired_block_bootstrap_ci  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nba_cloud_ridge_oos_results.json"
PROD_TOTAL_SHRINK: tuple[float, float, float] = (0.85, 0.88, 1.00)
PROD_K = 0.14

ALPHA_GRID: tuple[float, ...] = (10.0, 20.0, 40.0)
WEIGHTING_GRID: tuple[float | None, ...] = (None, 60.0, 90.0)  # None = step weight (2x last 45%)
BASE_W_GRID: tuple[float, ...] = (0.30, 0.40, 0.50, 0.60)
RIDGE_W_GRID: tuple[float, ...] = (0.90, 1.20, 1.50, 1.80)
RAMP_GRID: tuple[float | None, ...] = (None, 20.0, 30.0, 40.0)  # None = full weight from the first fit
BIG_CLOSE = 9.0


def _cfg_key(alpha: float, hl: float | None, wb: float, wr: float, ramp: float | None) -> str:
    return (
        f"a={alpha:g}|hl={'step' if hl is None else f'{hl:g}d'}|wb={wb:.2f}|wr={wr:.2f}"
        f"|ramp={'none' if ramp is None else f'{ramp:g}gp'}"
    )


def _base_team_stats(gl: list[dict[str, Any]], lg_3p: float | None) -> tuple[float, float] | None:
    """Exact mirror of the production cloud ESPN fallback (returns rounded net_metric, pace_or_tempo)."""
    if len(gl) < 10:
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
    return round(round(off_r, 2) - round(def_r, 2), 2), round(pace, 2)


def _collect_candidate_margins() -> dict[str, dict[str, Any]]:
    """Per NBA game_id: causal base net/pace per side and ridge nets for every (alpha, half-life)."""
    out: dict[str, dict[str, Any]] = {}
    for season_yr, season_label in SEASONS:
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
        by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for g in games:
            by_date[g["game_date"]].append(g)

        hist: dict[str, list[dict[str, Any]]] = defaultdict(list)
        prior: list[dict[str, Any]] = []
        for cur_date in sorted(by_date.keys()):
            todays = by_date[cur_date]
            total_3m = sum(x["t3m"] for gl in hist.values() for x in gl)
            total_3a = sum(x["t3a"] for gl in hist.values() for x in gl)
            lg_3p = max(0.30, min(0.42, total_3m / total_3a)) if total_3a > 100.0 else None
            base = {tm: st for tm, gl in hist.items() if (st := _base_team_stats(gl, lg_3p)) is not None}
            if base and any(g["gid"] for g in todays):
                pace_map = {tm: v[1] for tm, v in base.items()}
                ridge = {
                    (a, hl): solve_nba_espn_results_net_rating(prior, team_pace=pace_map, alpha=a, half_life_days=hl)
                    for a in ALPHA_GRID
                    for hl in WEIGHTING_GRID
                }
                for g in todays:
                    ht, at = g["home_team"], g["away_team"]
                    if not g["gid"] or ht not in base or at not in base:
                        continue
                    out[g["gid"]] = {
                        "season": season_label,
                        "home_team": ht,
                        "away_team": at,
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
                prior.append(g)
    return out


def _cand_fair(
    base_fair: float, m: dict[str, Any], alpha: float, hl: float | None, wb: float, wr: float, ramp: float | None
) -> float:
    """Production fair spread (incl. v3 injuries, HCA, B2B) with only the net_metric term swapped."""
    rh, ra = m["ridge"][(alpha, hl)]
    h_net, a_net = m["h_net"], m["a_net"]
    if rh is None or ra is None:
        return base_fair
    c_h = blend_nba_cloud_ridge_net(h_net, rh, m["h_gp"], base_weight=wb, ridge_weight=wr, ramp_games=ramp)
    c_a = blend_nba_cloud_ridge_net(a_net, ra, m["a_gp"], base_weight=wb, ridge_weight=wr, ramp_games=ramp)
    avg_pace = (m["h_pace"] + m["a_pace"]) / 2.0
    rp = NBA_PACE_SHRINKAGE * avg_pace + (1.0 - NBA_PACE_SHRINKAGE) * NBA_PACE_LEAGUE_AVG
    delta = ((c_h - c_a) - (h_net - a_net)) * NBA_NET_RATING_SHRINKAGE * (rp / 100.0)
    return round(base_fair - delta, 2)


def _segment(d: str) -> str:
    mo, dd = d[5:7], d[8:10]
    return "early" if (mo in ("10", "11") or (mo == "12" and dd < "16")) else "rest"


def _metrics(rows: list[dict[str, Any]], fair_key: str) -> dict[str, Any]:
    close = np.array([r["close"] for r in rows])
    fair = np.array([r[fair_key] for r in rows])
    actual = np.array([-r["actual_home_margin"] for r in rows])  # home-spread convention
    big = np.abs(close) >= BIG_CLOSE
    dates = [r["date"] for r in rows]
    slope = le._ols_clustered_bootstrap(dates, close, close - fair)
    slope_big = le._ols_clustered_bootstrap([d for d, b in zip(dates, big) if b], close[big], (close - fair)[big]) if big.sum() > 20 else None
    return {
        "n": len(rows),
        "mae_vs_close": round(float(np.mean(np.abs(fair - close))), 4),
        "mae_vs_close_big": round(float(np.mean(np.abs(fair - close)[big])), 4) if big.any() else None,
        "mae_vs_final": round(float(np.mean(np.abs(fair - actual))), 4),
        "close_mae_vs_final": round(float(np.mean(np.abs(close - actual))), 4),
        "slope_close_minus_fair_on_close": slope["slope"],
        "slope_ci_95": slope["slope_ci_95"],
        "slope_big": slope_big["slope"] if slope_big else None,
        "mean_abs_fair": round(float(np.mean(np.abs(fair))), 3),
        "mean_abs_close": round(float(np.mean(np.abs(close))), 3),
    }


def _paired(rows: list[dict[str, Any]], cand_key: str, base_key: str, target: str) -> dict[str, Any]:
    if not rows:
        return {}
    dates = [r["date"] for r in rows]
    tgt = np.array([r["close"] if target == "close" else -r["actual_home_margin"] for r in rows])
    e_c = np.abs(np.array([r[cand_key] for r in rows]) - tgt)
    e_b = np.abs(np.array([r[base_key] for r in rows]) - tgt)
    d, lo, hi = _paired_block_bootstrap_ci(dates, e_c, e_b)
    return {"delta_mae": round(d, 4), "ci_95": [round(lo, 4), round(hi, 4)], "significant": bool(hi < 0.0 or lo > 0.0)}


def run_audit(write_json: bool = True) -> dict[str, Any]:
    le.CURR_SHRINK = PROD_TOTAL_SHRINK  # production totals shrinkage after 67385eb
    base_recs, parity = le._collect_causal_dataset()
    margins = _collect_candidate_margins()

    configs = [
        (a, hl, wb, wr, rg)
        for a in ALPHA_GRID
        for hl in WEIGHTING_GRID
        for wb in BASE_W_GRID
        for wr in RIDGE_W_GRID
        for rg in RAMP_GRID
    ]
    rows: list[dict[str, Any]] = []
    for r in base_recs:
        m = margins.get(r["game_id"])
        close = r["espn_close"] if r["espn_close"] is not None else r["an_close"]
        if m is None or close is None:
            continue
        base_fair = float(r["sp_by_k"][PROD_K])
        row = {
            "season": r["season"],
            "date": r["date"],
            "close": float(close),
            "actual_home_margin": float(r["actual_home_margin"]),
            "base": base_fair,
        }
        for cfg in configs:
            row[_cfg_key(*cfg)] = _cand_fair(base_fair, m, *cfg)
        rows.append(row)

    seasons = [lbl for _, lbl in SEASONS]
    by_season = {s: [r for r in rows if r["season"] == s] for s in seasons}
    cfg_keys = [_cfg_key(*c) for c in configs]

    def _mae(rs: list[dict[str, Any]], key: str) -> float:
        return float(np.mean([abs(r[key] - r["close"]) for r in rs])) if rs else float("inf")

    def _seg_deltas(rs: list[dict[str, Any]], key: str, target: str = "close") -> dict[str, float]:
        segs: dict[str, list[float]] = defaultdict(list)
        for r in rs:
            t = r["close"] if target == "close" else -r["actual_home_margin"]
            segs[f"{r['season']}|{_segment(r['date'])}"].append(abs(r[key] - t) - abs(r["base"] - t))
        return {k: round(float(np.mean(v)), 4) for k, v in sorted(segs.items())}

    def _neighbors(cfg: tuple[float, float | None, float, float, float | None]) -> list[str]:
        grids = (ALPHA_GRID, WEIGHTING_GRID, BASE_W_GRID, RIDGE_W_GRID, RAMP_GRID)
        out: list[str] = []
        for dim, grid in enumerate(grids):
            i = list(grid).index(cfg[dim])
            for j in (i - 1, i + 1):
                if 0 <= j < len(grid):
                    nb = list(cfg)
                    nb[dim] = grid[j]
                    out.append(_cfg_key(*nb))  # type: ignore[arg-type]
        return out

    def _select(train: list[dict[str, Any]], rule: str) -> str:
        if rule == "pooled_mae":
            return min(cfg_keys, key=lambda k: _mae(train, k))
        # minimax: best worst (season x early/rest) segment delta-MAE on the training seasons, tie-break pooled MAE
        return min(cfg_keys, key=lambda k: (round(max(_seg_deltas(train, k).values()), 3), _mae(train, k)))

    def _nested(rule: str) -> dict[str, Any]:
        per_season: dict[str, Any] = {}
        oos_rows: list[dict[str, Any]] = []
        col = f"nested_{rule}"
        for i, s in enumerate(seasons[1:], start=1):
            train = [r for ss in seasons[:i] for r in by_season[ss]]
            bk = _select(train, rule)
            test = by_season[s]
            for r in test:
                r[col] = r[bk]
            oos_rows.extend(test)
            early = [r for r in test if _segment(r["date"]) == "early"]
            per_season[s] = {
                "selected_on": seasons[:i],
                "selected_config": bk,
                "train_mae_base": round(_mae(train, "base"), 4),
                "train_mae_selected": round(_mae(train, bk), 4),
                "test_base": _metrics(test, "base"),
                "test_nested": _metrics(test, col),
                "paired_vs_close": _paired(test, col, "base", "close"),
                "paired_vs_final": _paired(test, col, "base", "final"),
                "paired_vs_close_early_season": _paired(early, col, "base", "close"),
            }
        big = [r for r in oos_rows if abs(r["close"]) >= BIG_CLOSE]
        return {
            "per_season": per_season,
            "pooled": {
                "base": _metrics(oos_rows, "base"),
                "nested": _metrics(oos_rows, col),
                "paired_vs_close": _paired(oos_rows, col, "base", "close"),
                "paired_vs_final": _paired(oos_rows, col, "base", "final"),
                "paired_vs_close_big_spreads": _paired(big, col, "base", "close"),
                "paired_vs_final_big_spreads": _paired(big, col, "base", "final"),
            },
        }

    nested_pooled = _nested("pooled_mae")
    nested_minimax = _nested("minimax_segment")
    prod_key = _select(rows, "minimax_segment")
    prod_cfg = configs[cfg_keys.index(prod_key)]
    ranking = sorted(cfg_keys, key=lambda k: _mae(rows, k))[:10]

    result = {
        "description": (
            "Cloud NBA opponent-adjusted ridge (ESPN scoreboard scores + 3PM/3PA) vs production cloud ESPN byteam "
            "ratings; only net_metric (spreads) changes, totals untouched"
        ),
        "parity_vs_production": parity,
        "n_games": len(rows),
        "early_season_definition": "game date before Dec 16 of the season",
        "grid": {
            "alpha": list(ALPHA_GRID),
            "half_life_days": ["step" if h is None else h for h in WEIGHTING_GRID],
            "base_net_weight_wb": list(BASE_W_GRID),
            "ridge_net_weight_wr": list(RIDGE_W_GRID),
            "ramp_games": ["none" if r is None else r for r in RAMP_GRID],
        },
        "selection_rules": {
            "pooled_mae": "min pooled MAE vs close on training seasons (pre-registered rule)",
            "minimax_segment": (
                "min of the worst (season x early/rest) delta-MAE vs close on training seasons, tie-break pooled MAE. "
                "Adopted (together with the games-played ramp grid) after the pooled rule on the ramp-free grid picked "
                "an alpha=40/wr=1.80 config that worsened the early-season 2026-27 test (+0.166, CI incl. 0); early-"
                "season closes still anchor on preseason priors the model lacks. Production uses this rule on all seasons."
            ),
        },
        "nested_walk_forward_pooled_rule": nested_pooled,
        "nested_walk_forward_minimax_rule": nested_minimax,
        "production_config": {
            "selected_on": seasons,
            "rule": "minimax_segment",
            "key": prod_key,
            "alpha": prod_cfg[0],
            "half_life_days": prod_cfg[1],
            "base_weight": prod_cfg[2],
            "ridge_weight": prod_cfg[3],
            "ramp_games": prod_cfg[4],
            "in_sample_segment_deltas_vs_close": _seg_deltas(rows, prod_key),
            "in_sample_segment_deltas_vs_final": _seg_deltas(rows, prod_key, "final"),
            "in_sample_metrics": _metrics(rows, prod_key),
            "per_season_paired_vs_close": {s: _paired(by_season[s], prod_key, "base", "close") for s in seasons},
            "per_season_paired_vs_final": {s: _paired(by_season[s], prod_key, "base", "final") for s in seasons},
            "grid_neighbors_segment_deltas_vs_close": {k: _seg_deltas(rows, k) for k in _neighbors(prod_cfg)},
        },
        "all_seasons_base": _metrics(rows, "base"),
        "top10_pooled_delta_mae_vs_close_by_segment": {k: _seg_deltas(rows, k) for k in ranking},
    }
    if write_json:
        OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_audit(write_json="--no-write" not in sys.argv)
    print(json.dumps({k: res[k] for k in ("n_games", "parity_vs_production", "nested_walk_forward_pooled_rule", "nested_walk_forward_minimax_rule", "production_config")}, indent=1))
