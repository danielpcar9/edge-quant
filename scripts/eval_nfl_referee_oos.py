"""
Nested walk-forward OOS audit: does the NFL referee (crew chief) add a shrunk, causal adjustment to the full-game
fair TOTAL on top of production?

Baseline = production fair total (`engine/fair_line.py:calculate_nfl_fair_line`), rebuilt game by game: NFL Totals
Ridge (pts / pass EPA / rush EPA, `NFL_TOTAL_RIDGE_*` constants and `NFL_TOTAL_RIDGE_MAPPING`, causal replay with the
end-of-S-1 prior) + the production pace / rz / injury / weather / rest offsets. Parity vs
`engine.ridge_ratings.nfl_total_team_ratings` is checked at the shipped constants.

Referee data: nflverse games.csv `referee` (crew chief; aliases merged). Games without a referee get no adjustment.

Crew effect, strictly causal (only games with gameday < the current gameday, from 2018 on):

    L      = sum_j w_j r_j / sum_j w_j                                   (league mean residual, all prior games)
    e_c    = sum_{j in c} w_j (r_j - L) / (sum_{j in c} w_j + k)         (shrunk, centered crew deviation)
    w_j    = 0.5 ** ((d - d_j) / (365 * hl_seasons))                     (hl = None -> w_j = 1)

Arms (each with its own nested selection over k x hl x scale on 2018..S-1, test S in 2021..2026):

    A_outcome      r = final total - baseline,  total = base + s * e_c,  select by MAE vs final
    B_market       r = closing total - baseline, total = base + s * e_c, select by MAE vs close
    C_pen_final    r = penalty flags per game (play-by-play), total = base + beta * e_c, beta OLS in-fold vs final
    C_pen_close    same, beta OLS in-fold vs the closing total

Grid: k {10, 20, 40, 80, 160, 320} x hl {1, 2, 4, None} seasons x scale {0.5, 1.0} (A/B; C fits beta) = 48 / 24.
Placebo control: the same nested procedure with crew labels permuted within season (seed 7), per arm.
Bias control (reported, not gated): base + s * L (no crew identity).

Metrics vs baseline on test games: total MAE vs close / final, Brier / Log-Loss of P(over the close) (production
engine.probability prior / sigma), 1H total MAE vs the real 1H (production 1H path), totals CLV at the Action
Network opener (production threshold `nfl_total_edge_threshold`). Paired season-week block bootstrap B = 4,000.
Penalty diagnostic: OOS MAE of the game penalty count, crew rate vs league mean.

Gate (per arm, Bonferroni over the 4 arms -> 98.75% CI): CI < 0 on total MAE vs close or final, or CI > 0 on totals
CLV; Delta <= 0 on that metric in >= 4/6 test seasons; nothing significantly worse at 95% (MAE, over Brier / LL,
1H MAE, CLV); and significantly better than its placebo on the same metric (98.75%). Otherwise `rejected`.

Data: nflverse games.csv / play-by-play (CC-BY-4.0) via scripts/eval_nfl_ratings_oos.py caches.
Output: validation/nfl_referee_oos_results.json
"""

from __future__ import annotations

import datetime as dt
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
import scripts.eval_nfl_totals_ridge_oos as rt  # noqa: E402
from config.settings import settings  # noqa: E402
from engine.ridge_ratings import (  # noqa: E402
    NFL_TOTAL_RIDGE_ALPHA,
    NFL_TOTAL_RIDGE_CARRYOVER,
    NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS,
    NFL_TOTAL_RIDGE_MAPPING,
    NFL_TOTAL_RIDGE_TARGETS,
)

OUT_JSON = _ROOT / "validation" / "nfl_referee_oos_results.json"
HIST_FIRST_SEASON = 2018
TEST_SEASONS: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026)
K_GRID: tuple[float, ...] = (10.0, 20.0, 40.0, 80.0, 160.0, 320.0)
HL_GRID: tuple[float | None, ...] = (1.0, 2.0, 4.0, None)
SCALE_GRID: tuple[float, ...] = (0.5, 1.0)
N_ARMS = 4
CI_BONF = (100.0 * 0.05 / N_ARMS / 2.0, 100.0 - 100.0 * 0.05 / N_ARMS / 2.0)
CI_95 = (2.5, 97.5)
REFEREE_ALIASES = {
    "Ronald Torbert": "Ron Torbert",
    "Bradley Rogers": "Brad Rogers",
    "John Perry": "John Parry",
    "Adrian Hall": "Adrian Hill",
}


def canonical_referee(name: Any) -> str | None:
    if name is None:
        return None
    s = " ".join(str(name).split())
    if not s or s.lower() in ("nan", "none"):
        return None
    return REFEREE_ALIASES.get(s, s)


# ---------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------
def _penalties_by_game() -> dict[str, int]:
    out: dict[str, int] = {}
    for s in range(HIST_FIRST_SEASON, 2027):
        p = nr._load_pbp(s).select(["game_id", "penalty"])
        agg = p.group_by("game_id").agg((pl.col("penalty").fill_null(0) == 1).sum().alias("n"))
        for gid, n in agg.iter_rows():
            out[str(gid)] = int(n)
    return out


def _build() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_season, teams, parity = rt._build()
    assert parity["components_vs_prep_base_inj_total_max_abs_pts"] is not None and parity["components_vs_prep_base_inj_total_max_abs_pts"] <= 0.05, parity
    idx = {t: i for i, t in enumerate(teams)}
    ridge: dict[str, float] = {}
    for s in range(HIST_FIRST_SEASON, 2027):
        preds: dict[str, np.ndarray] = {}
        for t in NFL_TOTAL_RIDGE_TARGETS:
            end = rt.solve_end_of_season(by_season[s - 1], t, idx, NFL_TOTAL_RIDGE_ALPHA, NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS)
            pri = rt.prior_vector(end, NFL_TOTAL_RIDGE_CARRYOVER, len(idx))
            preds[t] = rt.replay_totals(by_season[s], t, idx, pri, NFL_TOTAL_RIDGE_ALPHA, NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS)
        for i, g in enumerate(by_season[s]):
            ridge[g["game_id"]] = float(
                NFL_TOTAL_RIDGE_MAPPING["intercept"]
                + (NFL_TOTAL_RIDGE_MAPPING["indoor"] if g["is_indoor"] else 0.0)
                + sum(NFL_TOTAL_RIDGE_MAPPING[t] * float(preds[t][i]) for t in NFL_TOTAL_RIDGE_TARGETS)
            )
    parity.update(rt._engine_parity(by_season, teams))
    assert parity["engine_vs_script_strength_max_abs_pts"] <= 0.01, parity

    refs = {str(r["game_id"]): canonical_referee(r["referee"]) for r in nr._load_games().select(["game_id", "referee"]).to_dicts()}
    pens = _penalties_by_game()
    rows: list[dict[str, Any]] = []
    for s in range(HIST_FIRST_SEASON, 2027):
        for g in by_season[s]:
            if not g["completed"] or g.get("offsets") is None or g["total_line"] is None:
                continue
            r = dict(g)
            r["block"] = f"{s}_W{int(g['week']):02d}"
            r["act_total"] = g["home_score"] + g["away_score"]
            r["ridge_total"] = round(ridge[g["game_id"]] + g["offsets"], 1)
            r["referee"] = refs.get(g["game_id"])
            r["penalties"] = pens.get(g["game_id"])
            r["day"] = dt.date.fromisoformat(str(g["gameday"])[:10]).toordinal()
            rows.append(r)
    rows.sort(key=lambda z: (z["day"], z["game_id"]))
    parity["n_rows"] = len(rows)
    parity["referee_coverage_by_season"] = {
        str(s): round(float(np.mean([r["referee"] is not None for r in rows if r["season"] == s])), 4) for s in range(HIST_FIRST_SEASON, 2027)
    }
    parity["penalty_coverage"] = round(float(np.mean([r["penalties"] is not None for r in rows])), 4)
    return rows, parity


# ---------------------------------------------------------------------------------------------------------------
# Causal shrunk crew effects
# ---------------------------------------------------------------------------------------------------------------
def crew_effects(
    days: np.ndarray, crews: list[str | None], resid: np.ndarray, k: float, hl_seasons: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """(e_c, L) per row using only rows with day < the row's day. resid NaN rows never contribute."""
    n = len(days)
    e = np.zeros(n)
    league = np.zeros(n)
    ok = ~np.isnan(resid)
    crew_codes = {c: i for i, c in enumerate(sorted({c for c in crews if c is not None}))}
    cc = np.array([crew_codes[c] if c is not None else -1 for c in crews])
    for d in np.unique(days):
        cur = np.where(days == d)[0]
        prev = np.where((days < d) & ok)[0]
        if len(prev) == 0:
            continue
        w = np.ones(len(prev)) if hl_seasons is None else 0.5 ** ((d - days[prev]) / (365.0 * hl_seasons))
        L = float(np.sum(w * resid[prev]) / np.sum(w))
        league[cur] = L
        dev = w * (resid[prev] - L)
        for i in cur:
            if cc[i] < 0:
                continue
            m = cc[prev] == cc[i]
            if m.any():
                e[i] = float(np.sum(dev[m]) / (np.sum(w[m]) + k))
    return e, league


# ---------------------------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------------------------
def _block_ci(blocks: list[str], diffs: np.ndarray, pct: tuple[float, float], n_boot: int = 4000, seed: int = 7) -> tuple[float, float, float]:
    by: dict[str, list[int]] = defaultdict(list)
    for i, b in enumerate(blocks):
        by[b].append(i)
    keys = sorted(by)
    sums = np.array([float(np.sum(diffs[by[k]])) for k in keys])
    cnts = np.array([len(by[k]) for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = sums[ix].sum(axis=1) / cnts[ix].sum(axis=1)
    lo, hi = np.percentile(boots, pct)
    return round(float(np.mean(diffs)), 5), round(float(lo), 5), round(float(hi), 5)


def _metric_arrays(rows: list[dict[str, Any]], tk: str) -> dict[str, np.ndarray]:
    # rt._metric_arrays anchors the 1H path on r["prod_total"] (legacy) -> exact for any total key.
    return rt._metric_arrays(rows, tk)


def _compare(rows: list[dict[str, Any]], tk: str, base_tk: str) -> dict[str, Any]:
    lc, lb = _metric_arrays(rows, tk), _metric_arrays(rows, base_tk)
    blocks = [r["block"] for r in rows]
    out: dict[str, Any] = {"n_games": len(rows)}
    for k in lc:
        ok = ~np.isnan(lc[k]) & ~np.isnan(lb[k])
        if not ok.any():
            continue
        bl = [b for b, o in zip(blocks, ok) if o]
        d = lc[k][ok] - lb[k][ok]
        delta, lo, hi = _block_ci(bl, d, CI_95)
        _, blo, bhi = _block_ci(bl, d, CI_BONF)
        out[k] = {
            "n": int(ok.sum()), "cand": round(float(np.mean(lc[k][ok])), 5), "base": round(float(np.mean(lb[k][ok])), 5),
            "delta": delta, "ci_95": [lo, hi], "significant": bool(hi < 0.0 or lo > 0.0),
            "ci_bonf": [blo, bhi], "significant_bonf": bool(bhi < 0.0 or blo > 0.0),
        }
    return out


def _clv(rows: list[dict[str, Any]], tk: str, base_tk: str) -> dict[str, Any]:
    out = er._clv_delta(rows, tk, base_tk)
    if "ci_95" not in out:
        return out
    c, b = er._totals_clv(rows, tk), er._totals_clv(rows, base_tk)
    bl = sorted(set(c["blocks"]) | set(b["blocks"]))
    ix_of = {k: i for i, k in enumerate(bl)}

    def _sums(d: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        s_, n_ = np.zeros(len(bl)), np.zeros(len(bl))
        for v, k in zip(d["vals"], d["blocks"]):
            s_[ix_of[k]] += v
            n_[ix_of[k]] += 1
        return s_, n_

    cs, cn = _sums(c)
    bs, bn = _sums(b)
    rng = np.random.default_rng(7)
    ix = rng.integers(0, len(bl), size=(4000, len(bl)))
    boots = cs[ix].sum(1) / np.maximum(1, cn[ix].sum(1)) - bs[ix].sum(1) / np.maximum(1, bn[ix].sum(1))
    lo, hi = np.percentile(boots, CI_BONF)
    out["ci_bonf"] = [round(float(lo), 4), round(float(hi), 4)]
    out["significant_bonf"] = bool(lo > 0 or hi < 0)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Nested walk-forward
# ---------------------------------------------------------------------------------------------------------------
def run(write_json: bool = True) -> dict[str, Any]:
    t0 = time.time()
    rows, parity = _build()
    print(f"rows {len(rows)} parity {parity} ({time.time() - t0:.0f}s)", flush=True)
    days = np.array([r["day"] for r in rows])
    crews = [r["referee"] for r in rows]
    rng = np.random.default_rng(7)
    placebo: list[str | None] = list(crews)
    for s in range(HIST_FIRST_SEASON, 2027):
        ix = [i for i, r in enumerate(rows) if r["season"] == s and r["referee"] is not None]
        perm = rng.permutation(ix)
        for i, j in zip(ix, perm):
            placebo[i] = crews[j]
    base = np.array([r["ridge_total"] for r in rows])
    final = np.array([float(r["act_total"]) for r in rows])
    close = np.array([float(r["total_line"]) for r in rows])
    pens = np.array([float(r["penalties"]) if r["penalties"] is not None else np.nan for r in rows])
    seasons = np.array([r["season"] for r in rows])
    residuals = {"final": final - base, "close": close - base, "pen": pens}

    cache: dict[tuple[str, bool, float, float | None], tuple[np.ndarray, np.ndarray]] = {}

    def eff(src: str, plac: bool, k: float, hl: float | None) -> tuple[np.ndarray, np.ndarray]:
        key = (src, plac, k, hl)
        if key not in cache:
            cache[key] = crew_effects(days, placebo if plac else crews, residuals[src], k, hl)
        return cache[key]

    arms = {
        "A_outcome": ("final", "final", "scale"),
        "B_market": ("close", "close", "scale"),
        "C_pen_final": ("pen", "final", "beta"),
        "C_pen_close": ("pen", "close", "beta"),
    }
    target_arr = {"final": final, "close": close}

    def nested(src: str, target: str, mode: str, plac: bool) -> tuple[np.ndarray, dict[str, Any]]:
        pred = base.copy()
        folds: dict[str, Any] = {}
        for s in TEST_SEASONS:
            tr = (seasons >= HIST_FIRST_SEASON) & (seasons < s)
            te = seasons == s
            y = target_arr[target]
            best = None
            for k in K_GRID:
                for hl in HL_GRID:
                    e, _ = eff(src, plac, k, hl)
                    if mode == "scale":
                        cands = [(sc, sc) for sc in SCALE_GRID]
                    else:
                        x = e[tr]
                        yy = (y - base)[tr]
                        beta = float(np.dot(x, yy) / np.dot(x, x)) if np.dot(x, x) > 0 else 0.0
                        cands = [(beta, None)]
                    for coef, sc in cands:
                        mae = float(np.mean(np.abs(base[tr] + coef * e[tr] - y[tr])))
                        if best is None or mae < best[0]:
                            best = (mae, k, hl, coef, sc)
            assert best is not None
            _, k, hl, coef, sc = best
            e, _ = eff(src, plac, k, hl)
            pred[te] = np.round(base[te] + coef * e[te], 1)
            folds[str(s)] = {
                "k": k, "half_life_seasons": hl, ("scale" if mode == "scale" else "beta_pts_per_flag"): round(coef, 4),
                "train_mae": round(best[0], 4),
                "test_effect_sd_pts": round(float(np.std(coef * e[te])), 4),
                "test_effect_max_abs_pts": round(float(np.max(np.abs(coef * e[te]))), 4),
            }
        return pred, folds

    test_mask = np.isin(seasons, TEST_SEASONS)
    test_rows = [r for r, m in zip(rows, test_mask) if m]
    results: dict[str, Any] = {}
    ship = ("total_mae_vs_close", "total_mae_vs_final")
    harm = ("total_mae_vs_close", "total_mae_vs_final", "over_brier", "over_logloss", "total_1h_mae_vs_final")
    for arm, (src, target, mode) in arms.items():
        tk, pk = f"{arm}_total", f"{arm}_placebo_total"
        pred, folds = nested(src, target, mode, False)
        ppred, pfolds = nested(src, target, mode, True)
        for r, p, q in zip(rows, pred, ppred):
            r[tk], r[pk] = float(p), float(q)
        pooled = _compare(test_rows, tk, "ridge_total")
        vs_placebo = _compare(test_rows, tk, pk)
        per_season = {str(s): _compare([r for r in test_rows if r["season"] == s], tk, "ridge_total") for s in TEST_SEASONS}
        clv = _clv(test_rows, tk, "ridge_total")
        clv_pl = _clv(test_rows, tk, pk)
        improved = [m for m in ship if m in pooled and pooled[m]["significant_bonf"] and pooled[m]["delta"] < 0]
        if clv.get("significant_bonf") and clv["delta"] > 0:
            improved.append("totals_clv")
        consistent = [
            m for m in improved
            if m == "totals_clv" or sum(1 for v in per_season.values() if m in v and v[m]["delta"] <= 0.0) >= 4
        ]
        beats_placebo = [
            m for m in consistent
            if (m == "totals_clv" and clv_pl.get("significant_bonf") and clv_pl["delta"] > 0)
            or (m != "totals_clv" and vs_placebo.get(m, {}).get("significant_bonf") and vs_placebo[m]["delta"] < 0)
        ]
        worse = [m for m in harm if m in pooled and pooled[m]["significant"] and pooled[m]["delta"] > 0]
        if clv.get("significant") and clv["delta"] < 0:
            worse.append("totals_clv")
        ref_rows = [r for r in test_rows if r["referee"] is not None]
        results[arm] = {
            "residual_source": src, "fit_target": target, "mode": mode,
            "folds": folds, "placebo_folds": pfolds,
            "pooled_vs_prod": pooled,
            "pooled_vs_prod_refereed_games": _compare(ref_rows, tk, "ridge_total"),
            "per_season_vs_prod": per_season,
            "vs_placebo": vs_placebo,
            "totals_clv_an_open": clv, "totals_clv_vs_placebo": clv_pl,
            "gate": {"improved": improved, "consistent_4_of_6": consistent, "beats_placebo": beats_placebo, "worse": worse,
                     "passes": bool(beats_placebo and not worse)},
        }
        print(f"{arm}: {results[arm]['gate']} ({time.time() - t0:.0f}s)", flush=True)

    # Bias-only control (no crew identity), nested over hl x scale, per residual target (reported only).
    bias_ctrl: dict[str, Any] = {}
    for target in ("final", "close"):
        pred = base.copy()
        folds = {}
        for s in TEST_SEASONS:
            tr = (seasons >= HIST_FIRST_SEASON) & (seasons < s)
            te = seasons == s
            best = None
            for hl in HL_GRID:
                _, L = eff(target, False, K_GRID[0], hl)
                for sc in SCALE_GRID:
                    mae = float(np.mean(np.abs(base[tr] + sc * L[tr] - target_arr[target][tr])))
                    if best is None or mae < best[0]:
                        best = (mae, hl, sc)
            assert best is not None
            _, L = eff(target, False, K_GRID[0], best[1])
            pred[te] = np.round(base[te] + best[2] * L[te], 1)
            folds[str(s)] = {"half_life_seasons": best[1], "scale": best[2]}
        key = f"bias_{target}_total"
        for r, p in zip(rows, pred):
            r[key] = float(p)
        bias_ctrl[target] = {"folds": folds, "pooled_vs_prod": _compare(test_rows, key, "ridge_total"),
                             "totals_clv_an_open": _clv(test_rows, key, "ridge_total")}

    # Penalty diagnostic: does the shrunk crew penalty rate predict the game penalty count OOS?
    pen_diag: dict[str, Any] = {}
    okp = test_mask & ~np.isnan(pens) & np.array([c is not None for c in crews])
    blocks = [r["block"] for r, m in zip(rows, okp) if m]
    for k in (20.0, 80.0):
        for plac in (False, True):
            e, L = eff("pen", plac, k, None)
            d = np.abs(L[okp] + e[okp] - pens[okp]) - np.abs(L[okp] - pens[okp])
            delta, lo, hi = _block_ci(blocks, d, CI_95)
            pen_diag[f"k{int(k)}{'_placebo' if plac else ''}"] = {
                "n": int(okp.sum()), "mae_crew": round(float(np.mean(np.abs(L[okp] + e[okp] - pens[okp]))), 4),
                "mae_league": round(float(np.mean(np.abs(L[okp] - pens[okp]))), 4), "delta": delta, "ci_95": [lo, hi],
                "corr_effect_vs_dev": round(float(np.corrcoef(e[okp], pens[okp] - L[okp])[0, 1]), 4),
            }
    pen_diag["corr_game_penalties_vs_total_resid_final"] = round(
        float(np.corrcoef(pens[okp], (final - base)[okp])[0, 1]), 4)

    passing = [a for a in arms if results[a]["gate"]["passes"]]
    decision = "ship" if passing else "rejected"
    reasons = [
        f"{a}: improved={results[a]['gate']['improved']}, consistent={results[a]['gate']['consistent_4_of_6']}, "
        f"beats_placebo={results[a]['gate']['beats_placebo']}, worse={results[a]['gate']['worse']}"
        for a in arms if not results[a]["gate"]["passes"]
    ]
    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": (
            "NFL referee (crew chief) effect on full-game totals: shrunk causal crew deviation of the total residual "
            "(final / close) or of the penalty rate, on top of the production NFL Totals Ridge fair total; nested "
            "walk-forward 2021-2026 with a within-season permuted-crew placebo"
        ),
        "decision": decision,
        "passing_arms": passing,
        "reasons": reasons if decision == "rejected" else ["all gate conditions met"],
        "baseline": "production fair_total: NFL Totals Ridge (shipped constants + mapping) + pace/rz/injury/weather/rest offsets",
        "parity": parity,
        "grid": {"k": list(K_GRID), "half_life_seasons": list(HL_GRID), "scale": list(SCALE_GRID),
                 "n_configs_scale_arms": len(K_GRID) * len(HL_GRID) * len(SCALE_GRID),
                 "n_configs_beta_arms": len(K_GRID) * len(HL_GRID)},
        "gate_rule": {"ship_metrics": list(ship) + ["totals_clv"], "bonferroni_arms": N_ARMS, "ci_bonf_pct": list(CI_BONF),
                      "harm_metrics_95": list(harm) + ["totals_clv"], "min_seasons": "4/6", "placebo": "within-season permuted crews"},
        "test_seasons": list(TEST_SEASONS),
        "n_test_games": len(test_rows),
        "n_test_refereed_games": int(sum(1 for r in test_rows if r["referee"] is not None)),
        "arms": results,
        "bias_control": bias_ctrl,
        "penalty_diagnostic": pen_diag,
        "runtime_s": round(time.time() - t0, 1),
    }
    out = nr._clean_json(out)
    if write_json:
        OUT_JSON.write_text(json.dumps(out, indent=2))
        print(f"wrote {OUT_JSON}")
    return out


if __name__ == "__main__":
    res = run()
    print(json.dumps({k: res[k] for k in ("decision", "passing_arms", "reasons")}, indent=2))
    for arm, v in res["arms"].items():
        print(arm, {m: (x["delta"], x["ci_95"], x["ci_bonf"]) for m, x in v["pooled_vs_prod"].items() if isinstance(x, dict)})
        print(arm, "clv", {k: v["totals_clv_an_open"].get(k) for k in ("cand_n", "delta", "ci_95", "ci_bonf")})
    print("bias", {t: {m: (x["delta"], x["ci_95"]) for m, x in v["pooled_vs_prod"].items() if isinstance(x, dict)} for t, v in res["bias_control"].items()})
    print("pen", res["penalty_diagnostic"])
