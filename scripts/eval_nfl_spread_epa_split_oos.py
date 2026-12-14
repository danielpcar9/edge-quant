"""
Nested walk-forward OOS audit: split the offensive EPA term of the NFL points ridge (spreads / Moneyline) into
pass-play and run-play EPA with separate scales.

Production (`engine/ridge_ratings.py:solve_nfl_points_ratings`, pooled EPA):
    y_g = lam * margin + (1 - lam) * k * (home_off_epa_sum - away_off_epa_sum)            lam = 0.5, k = 1.2
Candidate (pass / run split; pass + run == the pooled sum, so kp = kr = k reproduces production exactly):
    y_g = lam * margin + (1 - lam) * (kp * d_pass_epa + kr * d_run_epa)
with d_pass_epa = home pass-play EPA sum - away pass-play EPA sum (same for run plays), from the production
`ingestors/stats_nfl.py:_nfl_game_epa_split`. Everything else is pinned to production: half-life 16 weeks,
alpha 8, preseason prior 0.9 x (50% margin ridge + 50% closing-spread ridge; the prior uses no EPA), HFA 1.5,
injuries 0.5 x (cap 4.5) and the NFL rest differential (`nfl_rest_adjustments`). Totals are untouched (both arms
share the same fair total, which only enters the Moneyline simulation).

Pre-registered grid: lam {0.25, 0.5, 0.75} x kp {0.8, 1.0, 1.2, 1.5, 1.8} x kr {0.0, 0.4, 0.8, 1.0, 1.2, 1.5, 1.8}.
Pooled control = the kp == kr subset (re-tunes lam / k without the split), so a gain is attributed to the split
only when the split also beats the re-tuned pooled control.

Nested walk-forward: for each test season S in 2021..2026 the config is chosen on 2018..S-1 by MAE vs the nflverse
closing spread (the objective that selected production), frozen and scored on S (REG + POST, completed games
with a closing line). Paired season-week block bootstrap B = 4,000.

Gate: pooled nested 95% CI < 0 vs production on at least one of spread MAE vs close / vs final, MSE vs final,
ML Brier, cover Brier; Delta <= 0 in >= 4/6 test seasons; the same metric also significantly better than the
pooled control; and no spread MAE / MSE / Brier / Log-Loss significantly worse vs production. Otherwise rejected.

Data: nflverse games.csv / play-by-play / injuries (CC-BY-4.0) via scripts/eval_nfl_ratings_oos.py caches.
Output: validation/nfl_spread_epa_split_oos_results.json
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import scripts.eval_nfl_ratings_oos as nr  # noqa: E402
import scripts.eval_nfl_rest_oos as rs  # noqa: E402
from config.settings import settings  # noqa: E402
from engine.fair_line import MAX_NFL_INJURY_CAP, NFL_INJURY_SPREAD_WEIGHT, nfl_rest_adjustments  # noqa: E402
from engine.ridge_ratings import (  # noqa: E402
    NFL_POINTS_EPA_SCALE,
    NFL_POINTS_HFA,
    NFL_POINTS_MARGIN_WEIGHT,
    NFL_POINTS_RIDGE_ALPHA,
    NFL_POINTS_RIDGE_HALF_LIFE_WEEKS,
    NFL_PRESEASON_CARRYOVER,
    NFL_PRESEASON_MARKET_WEIGHT,
    nfl_preseason_prior,
)
from ingestors.stats_nfl import _nfl_game_epa_split  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nfl_spread_epa_split_oos_results.json"
FIT_FIRST_SEASON = 2018
TEST_SEASONS: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026)
LAM_GRID: tuple[float, ...] = (0.25, 0.5, 0.75)
KP_GRID: tuple[float, ...] = (0.8, 1.0, 1.2, 1.5, 1.8)
KR_GRID: tuple[float, ...] = (0.0, 0.4, 0.8, 1.0, 1.2, 1.5, 1.8)
PROD_CFG = (NFL_POINTS_MARGIN_WEIGHT, NFL_POINTS_EPA_SCALE, NFL_POINTS_EPA_SCALE)
SHIP_METRICS = ("spread_mae_vs_close", "spread_mae_vs_final", "spread_mse_vs_final", "ml_brier", "cover_brier")
HARM_METRICS = SHIP_METRICS + ("ml_logloss", "cover_logloss")


def replay_split(sa: nr.SeasonArrays, prior: dict[str, float], lam: float, kp: float, kr: float) -> np.ndarray:
    """`nr.replay_season` with the pass / run split target (production alpha / half-life / HFA)."""
    alpha, hl, hfa = NFL_POINTS_RIDGE_ALPHA, NFL_POINTS_RIDGE_HALF_LIFE_WEEKS, NFL_POINTS_HFA
    n = sa.n
    d = 1.0 if hl is None else 0.5 ** (1.0 / hl)
    S = np.zeros((n, n), dtype=np.float64)
    bvec = np.zeros(n, dtype=np.float64)
    p = nr._prior_vec(prior, sa.idx, n)
    preds = np.full(len(sa.games), np.nan, dtype=np.float64)
    prev_week: int | None = None
    for wk in sa.weeks:
        if prev_week is not None:
            gap = wk - prev_week
            S *= d ** gap
            bvec *= d ** gap
            for gi in sa.by_week[prev_week]:
                g = sa.games[gi]
                if not g["completed"]:
                    continue
                y = g["home_score"] - g["away_score"]
                if lam < 1.0 and g.get("d_pass") is not None and g.get("d_run") is not None:
                    y = lam * y + (1.0 - lam) * (kp * g["d_pass"] + kr * g["d_run"])
                y -= 0.0 if g["is_neutral"] else hfa
                w = d ** (wk - 1 - prev_week)
                hi, ai = sa.idx[g["home_team"]], sa.idx[g["away_team"]]
                S[hi, hi] += w
                S[ai, ai] += w
                S[hi, ai] -= w
                S[ai, hi] -= w
                bvec[hi] += w * y
                bvec[ai] -= w * y
        r = np.linalg.solve(S + alpha * np.eye(n), bvec + alpha * p)
        for gi in sa.by_week[wk]:
            g = sa.games[gi]
            preds[gi] = r[sa.idx[g["home_team"]]] - r[sa.idx[g["away_team"]]] + (0.0 if g["is_neutral"] else hfa)
        prev_week = wk
    return preds


def _configs() -> list[tuple[float, float, float]]:
    return list(itertools.product(LAM_GRID, KP_GRID, KR_GRID))


def _cfg(c: tuple[float, float, float]) -> dict[str, float]:
    return {"margin_weight": c[0], "pass_epa_scale": c[1], "run_epa_scale": c[2]}


def _attach_split(games: list[dict[str, Any]]) -> dict[str, Any]:
    """Attach home - away pass / run EPA differentials (production splitter) and check pass + run == pooled."""
    by_season: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for g in games:
        by_season[g["season"]].append(g)
    worst = 0.0
    missing = 0
    for s, gs in by_season.items():
        split = _nfl_game_epa_split(nr._load_pbp(s).select(["game_id", "posteam", "epa", "play_type"]))
        for g in gs:
            h = split.get((g["game_id"], g["home_team"]))
            a = split.get((g["game_id"], g["away_team"]))
            if h is None or a is None:
                g["d_pass"] = g["d_run"] = None
                missing += int(g["completed"])
                continue
            g["d_pass"] = h.get("pass", 0.0) - a.get("pass", 0.0)
            g["d_run"] = h.get("run", 0.0) - a.get("run", 0.0)
            if g["home_epa_sum"] is not None and g["away_epa_sum"] is not None:
                worst = max(worst, abs((g["d_pass"] + g["d_run"]) - (g["home_epa_sum"] - g["away_epa_sum"])))
    return {"pass_plus_run_vs_pooled_max_abs": round(worst, 9), "completed_games_without_split": missing}


def run(write_json: bool = True) -> dict[str, Any]:
    t0 = time.time()
    data = nr.prepare_dataset()
    games = data["games"]
    split_check = _attach_split(games)
    by_season: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for g in games:
        by_season[g["season"]].append(g)
    teams = sorted({g["home_team"] for g in games} | {g["away_team"] for g in games})
    sa_map = {s: nr.SeasonArrays(sorted(gs, key=lambda x: (x["week"], x["game_id"])), teams) for s, gs in by_season.items()}
    rest = {
        str(r["game_id"]): (r.get("home_rest"), r.get("away_rest"))
        for r in nr._load_games().select(["game_id", "home_rest", "away_rest"]).to_dicts()
    }

    hl, a, rho, mu, hfa = (
        NFL_POINTS_RIDGE_HALF_LIFE_WEEKS, NFL_POINTS_RIDGE_ALPHA, NFL_PRESEASON_CARRYOVER,
        NFL_PRESEASON_MARKET_WEIGHT, NFL_POINTS_HFA,
    )
    priors: dict[int, dict[str, float]] = {}
    for s in range(FIT_FIRST_SEASON, 2027):
        prev = [g for g in by_season.get(s - 1, []) if g["completed"]]
        m_r = nfl_preseason_prior(prev, 1.0, 0.0, alpha=a, half_life_weeks=hl, hfa=hfa)
        k_r = nfl_preseason_prior(prev, 1.0, 1.0, alpha=a, half_life_weeks=hl, hfa=hfa)
        priors[s] = {t: rho * ((1.0 - mu) * m_r.get(t, 0.0) + mu * k_r.get(t, m_r.get(t, 0.0))) for t in set(m_r) | set(k_r)}

    configs = _configs()
    assert PROD_CFG in configs, PROD_CFG
    ci_prod = configs.index(PROD_CFG)

    # Parity: split replay at kp = kr = k == pooled production replay == production ingestion + fair line.
    replay_parity = 0.0
    pooled_store: dict[tuple[int, int], np.ndarray] = {}
    for s in range(FIT_FIRST_SEASON, 2027):
        pooled = nr.replay_season(sa_map[s], priors[s], a, hl, NFL_POINTS_MARGIN_WEIGHT, NFL_POINTS_EPA_SCALE, hfa)
        split = replay_split(sa_map[s], priors[s], *PROD_CFG)
        replay_parity = max(replay_parity, float(np.nanmax(np.abs(pooled - split))))
        pooled_store[(0, s)] = pooled
    e2e = nr._production_parity(games_all_df=nr._load_games(), season_arrays=sa_map, preds=pooled_store, ci=0)
    parity = {
        **split_check,
        "split_replay_at_kp_eq_kr_vs_pooled_replay_max_abs": round(replay_parity, 9),
        "production_end_to_end_parity_max_abs_pts": e2e,
    }
    print("parity", parity, flush=True)
    assert replay_parity < 1e-6 and e2e <= 0.01, parity

    eval_idx: dict[int, np.ndarray] = {}
    close_arr: dict[int, np.ndarray] = {}
    adj: dict[int, np.ndarray] = {}
    for s in range(FIT_FIRST_SEASON, 2027):
        sa = sa_map[s]
        eval_idx[s] = np.array([i for i, g in enumerate(sa.games) if g["completed"] and g["spread_line"] is not None])
        close_arr[s] = np.array([sa.games[i]["spread_line"] for i in eval_idx[s]], dtype=np.float64)
        adj_s = []
        for i in eval_idx[s]:
            g = sa.games[i]
            inj = NFL_INJURY_SPREAD_WEIGHT * (min(g["inj_a"], MAX_NFL_INJURY_CAP) - min(g["inj_h"], MAX_NFL_INJURY_CAP))
            hr, ar = rest.get(g["game_id"], (None, None))
            adj_s.append(inj + nfl_rest_adjustments(hr, ar)[0])
        adj[s] = np.array(adj_s, dtype=np.float64)

    preds: dict[tuple[int, int], np.ndarray] = {}
    abs_err: dict[int, np.ndarray] = {s: np.zeros(len(configs)) for s in eval_idx}
    for ci, c in enumerate(configs):
        for s in eval_idx:
            pr = replay_split(sa_map[s], priors[s], *c)[eval_idx[s]] + adj[s]
            preds[(ci, s)] = pr
            abs_err[s][ci] = float(np.sum(np.abs(pr - close_arr[s])))
    n_eval = {s: len(eval_idx[s]) for s in eval_idx}
    pooled_ids = [i for i, c in enumerate(configs) if c[1] == c[2]]

    def pick(inner: list[int], allowed: list[int]) -> int:
        tot = sum(abs_err[s] for s in inner) / sum(n_eval[s] for s in inner)
        return min(allowed, key=lambda i: (tot[i], i))

    rows: list[dict[str, Any]] = []
    folds: dict[str, Any] = {}
    for S in TEST_SEASONS:
        inner = list(range(FIT_FIRST_SEASON, S))
        ci_split = pick(inner, list(range(len(configs))))
        ci_pool = pick(inner, pooled_ids)
        tot = sum(abs_err[s] for s in inner) / sum(n_eval[s] for s in inner)
        folds[str(S)] = {
            "tuned_on": [inner[0], inner[-1]],
            "split_config": _cfg(configs[ci_split]),
            "pooled_control_config": _cfg(configs[ci_pool]),
            "inner_mae_vs_close": {
                "split": round(float(tot[ci_split]), 4),
                "pooled_control": round(float(tot[ci_pool]), 4),
                "production": round(float(tot[ci_prod]), 4),
            },
        }
        print(f"fold {S}: {folds[str(S)]}", flush=True)
        sa = sa_map[S]
        for j, i in enumerate(eval_idx[S]):
            g = sa.games[i]
            rows.append({
                "g": g,
                "season": S,
                "week": int(g["week"]),
                "block": f"{S}_W{int(g['week']):02d}",
                "act_margin": g["home_score"] - g["away_score"],
                "act_total": g["home_score"] + g["away_score"],
                "spread_line": g["spread_line"],
                "total_line": g["total_line"],
                "total": g["base_inj_total"],
                "prod": float(preds[(ci_prod, S)][j]),
                "split": float(preds[(ci_split, S)][j]),
                "pooled": float(preds[(ci_pool, S)][j]),
            })

    def compare(rs_rows: list[dict[str, Any]], cand: str, base: str) -> dict[str, Any]:
        out = rs._compare(rs_rows, (cand, "total"), (base, "total"))
        for k in [k for k in out if k.startswith("total_") or k.startswith("over_")]:
            out.pop(k)  # totals are shared by every arm
        blocks = [r["block"] for r in rs_rows]
        dc = np.array([(r[cand] - r["act_margin"]) ** 2 - (r[base] - r["act_margin"]) ** 2 for r in rs_rows])
        d, lo, hi = nr._block_ci(blocks, dc)
        out["spread_mse_vs_final"] = {
            "n": len(rs_rows),
            "cand": round(float(np.mean([(r[cand] - r["act_margin"]) ** 2 for r in rs_rows])), 4),
            "base": round(float(np.mean([(r[base] - r["act_margin"]) ** 2 for r in rs_rows])), 4),
            "delta": d, "ci_95": [lo, hi], "significant": bool(hi < 0.0 or lo > 0.0),
        }
        return out

    def ats(rs_rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
        gs = [r["g"] for r in rs_rows]
        return nr._value_side_stats(gs, np.array([r[key] for r in rs_rows]), settings.nfl_edge_threshold)

    wk3 = [r for r in rows if r["week"] >= 3]
    pooled_vs_prod = compare(rows, "split", "prod")
    split_vs_control = compare(rows, "split", "pooled")
    control_vs_prod = compare(rows, "pooled", "prod")
    per_season = {str(S): compare([r for r in rows if r["season"] == S], "split", "prod") for S in TEST_SEASONS}

    improved = [m for m in SHIP_METRICS if pooled_vs_prod[m]["significant"] and pooled_vs_prod[m]["delta"] < 0]
    consistent = [m for m in improved if sum(1 for v in per_season.values() if v[m]["delta"] <= 0.0) >= 4]
    attributable = [m for m in consistent if split_vs_control[m]["significant"] and split_vs_control[m]["delta"] < 0]
    worse = [m for m in HARM_METRICS if pooled_vs_prod[m]["significant"] and pooled_vs_prod[m]["delta"] > 0]
    passes = bool(attributable and not worse)

    tot_all = sum(abs_err[s] for s in range(FIT_FIRST_SEASON, 2027)) / sum(n_eval.values())
    ci_all = int(np.argmin(tot_all))
    top = np.argsort(tot_all)[:10]
    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": (
            "NFL points ridge (spreads / Moneyline): pooled offensive EPA vs pass / run EPA split with separate "
            "scales; nested walk-forward 2021-2026 by MAE vs the closing spread"
        ),
        "decision": "ship" if passes else "rejected",
        "gate": {
            "improved_vs_production": improved,
            "consistent_4_of_6": consistent,
            "also_better_than_pooled_control": attributable,
            "worse_vs_production": worse,
            "passes": passes,
        },
        "parity": parity,
        "production_config": _cfg(PROD_CFG),
        "pinned": {
            "half_life_weeks": hl, "alpha": a, "carryover": rho, "market_weight": mu, "hfa": hfa,
            "injury_weight": NFL_INJURY_SPREAD_WEIGHT, "injury_cap": MAX_NFL_INJURY_CAP, "rest": "NFL_REST_COEFS",
        },
        "grid": {"margin_weight": list(LAM_GRID), "pass_epa_scale": list(KP_GRID), "run_epa_scale": list(KR_GRID)},
        "n_configs": len(configs),
        "folds": folds,
        "n_test": len(rows),
        "split_vs_production": pooled_vs_prod,
        "split_vs_pooled_control": split_vs_control,
        "pooled_control_vs_production": control_vs_prod,
        "split_vs_production_weeks_ge3": compare(wk3, "split", "prod"),
        "per_season_split_vs_production": {
            S: {m: {"delta": v[m]["delta"], "ci_95": v[m]["ci_95"]} for m in SHIP_METRICS} for S, v in per_season.items()
        },
        "ats_value_side_vs_close": {
            "threshold": settings.nfl_edge_threshold,
            "production": ats(rows, "prod"),
            "split": ats(rows, "split"),
            "pooled_control": ats(rows, "pooled"),
        },
        "all_seasons_2018_2026_pick": {
            **_cfg(configs[ci_all]),
            "mae_vs_close": round(float(tot_all[ci_all]), 4),
            "production_mae_vs_close": round(float(tot_all[ci_prod]), 4),
        },
        "top10_all_seasons": [{**_cfg(configs[int(i)]), "mae_vs_close": round(float(tot_all[int(i)]), 4)} for i in top],
        "bootstrap": {"method": "paired season-week block", "B": 4000, "seed": 7},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if write_json:
        OUT_JSON.write_text(json.dumps(nr._clean_json(out), indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run(write_json="--no-write" not in sys.argv)
    summary = {k: res[k] for k in ("decision", "gate", "parity", "folds", "n_test", "all_seasons_2018_2026_pick")}
    print(json.dumps(nr._clean_json(summary), indent=1))
    for name in ("split_vs_production", "split_vs_pooled_control", "pooled_control_vs_production", "split_vs_production_weeks_ge3"):
        print(name, {m: (v["base"], v["cand"], v["delta"], v["ci_95"]) for m, v in res[name].items() if isinstance(v, dict)})
    print("ats", json.dumps(nr._clean_json(res["ats_value_side_vs_close"])))
