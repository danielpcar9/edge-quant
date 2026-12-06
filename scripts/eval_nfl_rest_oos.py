"""
Nested walk-forward OOS audit: NFL rest differential (bye / mini-bye / short week) on spreads and totals.

Production `calculate_nfl_fair_line` ignores rest (`rest_adjustment = 0.0`). Candidate, added ON TOP of the
production fair line (points ridge + HFA 1.5 + 0.5x injuries; the calibrated totals formula):

    category(rest) = bye (>= 13 days) | mini (10-12, e.g. after TNF) | short (<= 5, TNF) | normal (6-9 / unknown)
    margin_adj = b_bye (bye_h - bye_a) + b_mini (mini_h - mini_a) + b_short (short_h - short_a)
    total_adj  = g_bye (bye_h + bye_a) + g_mini (mini_h + mini_a) + g_short (short_h + short_a)

`home_rest` / `away_rest` are the nflverse schedule days since each team's previous game (the same source the
production ingestor stores in team_stats.rest_days), known before kickoff: no leakage.

Coefficients: OLS on the TRAINING seasons only of the production residual on the rest dummies, with an intercept
that is estimated but never applied (so the base model's general bias cannot leak into the rest terms).
Two pre-registered arms: A (outcome) target = final - fair, B (market) target = close - fair.
Nested walk-forward: for each test season S in 2021..2026 fit on 2018..S-1, freeze, score S (REG + POST, completed
games with a closing line). Paired season-week block bootstrap (B = 4,000).

Metrics vs production: spread / total MAE vs close and vs final; Brier / Log-Loss of the moneyline
(`_ml_records`, production 0.65 prior on the closes), of P(home covers the close) and of P(over the close)
(engine.probability, production prior/sigma); totals CLV on the Action Network opener subset.

Gate (per arm): pooled nested 95% CI < 0 on at least one MAE (spread/total, close/final) or Brier (ML, cover, over),
or CI > 0 on totals CLV; Delta <= 0 on that metric in >= 4/6 test seasons; and no MAE / Brier / LL significantly
worse. If both arms pass, the one with the lower pooled ML + cover Brier ships. Otherwise `rejected`.

Data: nflverse games.csv / play-by-play / injuries (CC-BY-4.0) via scripts/eval_nfl_ratings_oos.py caches.
Output: validation/nfl_rest_oos_results.json
"""

from __future__ import annotations

import json
import math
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
from config.settings import settings  # noqa: E402
from engine.fair_line import (  # noqa: E402
    MAX_NFL_INJURY_CAP,
    NFL_INJURY_SPREAD_WEIGHT,
    NFL_REST_CATEGORIES,
    NFL_REST_COEFS,
    nfl_rest_adjustments,
    nfl_rest_category,
)
from engine.probability import simulate_spread_probability, simulate_total_probability  # noqa: E402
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
from ingestors.team_names import normalize_team_name  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nfl_rest_oos_results.json"
AN_TOTALS_OPEN = Path("/tmp/oddslock_audit_cache/an_nfl_totals_open_by_week.json")
FIT_FIRST_SEASON = 2018
TEST_SEASONS: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026)
CATS: tuple[str, ...] = NFL_REST_CATEGORIES
EPS = 1e-6


def rest_features(home_rest: Any, away_rest: Any) -> tuple[np.ndarray, np.ndarray]:
    """(spread features h - a, total features h + a) over CATS."""
    ch, ca = nfl_rest_category(home_rest), nfl_rest_category(away_rest)
    h = np.array([1.0 if ch == c else 0.0 for c in CATS])
    a = np.array([1.0 if ca == c else 0.0 for c in CATS])
    return h - a, h + a


def _ols_slopes(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """OLS with an intercept that is estimated but dropped; columns with no variation get 0."""
    keep = np.array([np.any(X[:, j] != 0.0) for j in range(X.shape[1])])
    out = np.zeros(X.shape[1])
    if not keep.any():
        return out
    A = np.column_stack([np.ones(len(y)), X[:, keep]])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    out[keep] = beta[1:]
    return out


def fit_coefs(rows: list[dict[str, Any]], target: str) -> dict[str, float]:
    """target 'final' (outcome residual) or 'close' (market residual) of the production fair line."""
    sp = [r for r in rows if r["spread_line"] is not None]
    Xs = np.array([r["f_spread"] for r in sp])
    ys = np.array([(r["act_margin"] if target == "final" else r["spread_line"]) - r["prod_margin"] for r in sp])
    tt = [r for r in rows if r["total_line"] is not None and r["prod_total"] is not None]
    Xt = np.array([r["f_total"] for r in tt])
    yt = np.array([(r["act_total"] if target == "final" else r["total_line"]) - r["prod_total"] for r in tt])
    bs, bt = _ols_slopes(Xs, ys), _ols_slopes(Xt, yt)
    out = {f"margin_{c}": round(float(bs[i]), 3) for i, c in enumerate(CATS)}
    out.update({f"total_{c}": round(float(bt[i]), 3) for i, c in enumerate(CATS)})
    return out


_P_CACHE: dict[tuple[str, float, float], float] = {}


def _p_cover_home(margin: float, close: float) -> float:
    key = ("c", round(margin, 2), close)
    if key in _P_CACHE:
        return _P_CACHE[key]
    cov, push, _, _, _ = simulate_spread_probability("NFL", round(-margin, 2), -close, -110.0, opening_side_line=-close)
    _P_CACHE[key] = min(1.0 - EPS, max(EPS, cov / max(EPS, 100.0 - push)))
    return _P_CACHE[key]


def _p_over(total: float, line: float) -> float:
    key = ("o", round(total, 2), line)
    if key in _P_CACHE:
        return _P_CACHE[key]
    ov, push, _, _, _ = simulate_total_probability("NFL", round(total, 2), line, "over", -110.0, opening_total=line)
    _P_CACHE[key] = min(1.0 - EPS, max(EPS, ov / max(EPS, 100.0 - push)))
    return _P_CACHE[key]


def _bl(p: float, y: int) -> tuple[float, float]:
    return (p - y) ** 2, -(y * math.log(p) + (1 - y) * math.log(1.0 - p))


def _losses(rows: list[dict[str, Any]], mk: str, tk: str) -> dict[str, np.ndarray]:
    """Per-row losses for one arm (margin key mk, total key tk); NaN where undefined."""
    n = len(rows)
    out = {k: np.full(n, np.nan) for k in (
        "spread_mae_vs_close", "spread_mae_vs_final", "total_mae_vs_close", "total_mae_vs_final",
        "cover_brier", "cover_logloss", "over_brier", "over_logloss",
    )}
    for i, r in enumerate(rows):
        m, t = r[mk], r[tk]
        out["spread_mae_vs_final"][i] = abs(m - r["act_margin"])
        if r["spread_line"] is not None:
            out["spread_mae_vs_close"][i] = abs(m - r["spread_line"])
            ats = r["act_margin"] - r["spread_line"]
            if abs(ats) > 1e-9:
                b, ll = _bl(_p_cover_home(m, r["spread_line"]), 1 if ats > 0 else 0)
                out["cover_brier"][i], out["cover_logloss"][i] = b, ll
        if t is not None:
            out["total_mae_vs_final"][i] = abs(t - r["act_total"])
            if r["total_line"] is not None:
                out["total_mae_vs_close"][i] = abs(t - r["total_line"])
                ou = r["act_total"] - r["total_line"]
                if abs(ou) > 1e-9:
                    b, ll = _bl(_p_over(t, r["total_line"]), 1 if ou > 0 else 0)
                    out["over_brier"][i], out["over_logloss"][i] = b, ll
    return out


_ML_CACHE: dict[tuple[str, float, float], tuple[float, int] | None] = {}


def _ml_losses(rows: list[dict[str, Any]], mk: str, tk: str) -> dict[str, np.ndarray]:
    n = len(rows)
    br, ll = np.full(n, np.nan), np.full(n, np.nan)
    for i, r in enumerate(rows):
        g = r["g"]
        if r[tk] is None:
            continue
        key = (g["game_id"], round(float(r[mk]), 4), round(float(r[tk]), 4))
        if key not in _ML_CACHE:
            recs = nr._ml_records([g], np.array([r[mk]]), [r[tk]])
            _ML_CACHE[key] = (recs[0][0], recs[0][1]) if recs else None
        hit = _ML_CACHE[key]
        if hit is not None:
            br[i], ll[i] = _bl(min(1 - EPS, max(EPS, hit[0])), hit[1])
    return {"ml_brier": br, "ml_logloss": ll}


def _compare(rows: list[dict[str, Any]], cand: tuple[str, str], base: tuple[str, str]) -> dict[str, Any]:
    lc = {**_losses(rows, *cand), **_ml_losses(rows, *cand)}
    lb = {**_losses(rows, *base), **_ml_losses(rows, *base)}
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


def _totals_clv(rows: list[dict[str, Any]], tk: str) -> dict[str, Any]:
    """CLV (pts) of the totals lean at the AN opener when |fair - open| >= nfl_total_edge_threshold."""
    vals, blocks = [], []
    for r in rows:
        op, cl, t = r.get("an_open_total"), r["total_line"], r[tk]
        if op is None or cl is None or t is None or abs(t - op) < settings.nfl_total_edge_threshold:
            continue
        vals.append((cl - op) if t > op else (op - cl))
        blocks.append(r["block"])
    return {"n": len(vals), "mean_clv_pts": round(float(np.mean(vals)), 4) if vals else None, "vals": vals, "blocks": blocks}


def _clv_delta(rows: list[dict[str, Any]], cand_tk: str, base_tk: str, n_boot: int = 4000, seed: int = 7) -> dict[str, Any]:
    c, b = _totals_clv(rows, cand_tk), _totals_clv(rows, base_tk)
    if c["n"] < 30 or b["n"] < 30:
        return {"cand_n": c["n"], "base_n": b["n"], "note": "n/a (fewer than 30 picks)"}
    bl = sorted(set(c["blocks"]) | set(b["blocks"]))
    idx = {k: i for i, k in enumerate(bl)}

    def _sums(d: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        s, n = np.zeros(len(bl)), np.zeros(len(bl))
        for v, k in zip(d["vals"], d["blocks"]):
            s[idx[k]] += v
            n[idx[k]] += 1
        return s, n

    cs, cn = _sums(c)
    bs, bn = _sums(b)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(bl), size=(n_boot, len(bl)))
    boots = cs[ix].sum(1) / np.maximum(1, cn[ix].sum(1)) - bs[ix].sum(1) / np.maximum(1, bn[ix].sum(1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    d = float(np.mean(c["vals"]) - np.mean(b["vals"]))
    return {
        "cand_n": c["n"], "base_n": b["n"], "cand_mean": c["mean_clv_pts"], "base_mean": b["mean_clv_pts"],
        "delta": round(d, 4), "ci_95": [round(float(lo), 4), round(float(hi), 4)], "significant": bool(lo > 0 or hi < 0),
    }


def _build_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = nr.prepare_dataset()
    games = data["games"]
    by_season: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for g in games:
        by_season[g["season"]].append(g)
    teams = sorted({g["home_team"] for g in games} | {g["away_team"] for g in games})
    sa_map = {s: nr.SeasonArrays(sorted(gs, key=lambda x: (x["week"], x["game_id"])), teams) for s, gs in by_season.items()}

    hl, a, rho, mu, lam, k, hfa = (
        NFL_POINTS_RIDGE_HALF_LIFE_WEEKS, NFL_POINTS_RIDGE_ALPHA, NFL_PRESEASON_CARRYOVER, NFL_PRESEASON_MARKET_WEIGHT,
        NFL_POINTS_MARGIN_WEIGHT, NFL_POINTS_EPA_SCALE, NFL_POINTS_HFA,
    )
    rest = {
        str(r["game_id"]): (r.get("home_rest"), r.get("away_rest"))
        for r in nr._load_games().select(["game_id", "home_rest", "away_rest"]).to_dicts()
    }
    an_open: dict[tuple[int, int, str], float] = {}
    if AN_TOTALS_OPEN.exists():
        for x in json.loads(AN_TOTALS_OPEN.read_text())["games"]:
            if x.get("open_total") is not None:
                an_open[(int(x["season"]), int(x["week"]), normalize_team_name("NFL", str(x["home"])))] = float(x["open_total"])

    preds_store: dict[tuple[int, int], np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    for s in range(FIT_FIRST_SEASON, 2027):
        prev = [g for g in by_season.get(s - 1, []) if g["completed"]]
        m_r = nfl_preseason_prior(prev, 1.0, 0.0, alpha=a, half_life_weeks=hl, hfa=hfa)
        k_r = nfl_preseason_prior(prev, 1.0, 1.0, alpha=a, half_life_weeks=hl, hfa=hfa)
        pri = {t: rho * ((1.0 - mu) * m_r.get(t, 0.0) + mu * k_r.get(t, m_r.get(t, 0.0))) for t in set(m_r) | set(k_r)}
        sa = sa_map[s]
        pr = nr.replay_season(sa, pri, a, hl, lam, k, hfa)
        preds_store[(0, s)] = pr
        for gi, g in enumerate(sa.games):
            if not g["completed"] or g["base_inj_total"] is None and g["total_line"] is None:
                continue
            hr, ar = rest.get(g["game_id"], (None, None))
            fs, ft = rest_features(hr, ar)
            inj = NFL_INJURY_SPREAD_WEIGHT * (min(g["inj_a"], MAX_NFL_INJURY_CAP) - min(g["inj_h"], MAX_NFL_INJURY_CAP))
            rows.append({
                "g": g,
                "season": s,
                "block": f"{s}_W{int(g['week']):02d}",
                "home_rest": hr,
                "away_rest": ar,
                "cat_h": nfl_rest_category(hr),
                "cat_a": nfl_rest_category(ar),
                "f_spread": fs,
                "f_total": ft,
                "prod_margin": float(pr[gi]) + inj,
                "prod_total": g["base_inj_total"],
                "act_margin": g["home_score"] - g["away_score"],
                "act_total": g["home_score"] + g["away_score"],
                "spread_line": g["spread_line"],
                "total_line": g["total_line"],
                "an_open_total": an_open.get((s, int(g["week"]), normalize_team_name("NFL", g["home_team"]))),
            })
    parity = nr._production_parity(games_all_df=nr._load_games(), season_arrays=sa_map, preds=preds_store, ci=0)
    return rows, {"production_end_to_end_parity_max_abs_pts": parity}


def _phase_a(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Raw residual means of the production fair line by rest differential (all 2018-2026 games)."""
    out: dict[str, Any] = {}
    for label, sel in (
        ("home_bye_vs_normal", lambda r: r["cat_h"] == "bye" and r["cat_a"] == "normal"),
        ("away_bye_vs_normal", lambda r: r["cat_a"] == "bye" and r["cat_h"] == "normal"),
        ("home_mini_vs_normal", lambda r: r["cat_h"] == "mini" and r["cat_a"] == "normal"),
        ("away_mini_vs_normal", lambda r: r["cat_a"] == "mini" and r["cat_h"] == "normal"),
        ("both_short", lambda r: r["cat_h"] == "short" and r["cat_a"] == "short"),
        ("rest_equal", lambda r: r["cat_h"] == r["cat_a"]),
    ):
        rs = [r for r in rows if sel(r)]
        if len(rs) < 10:
            out[label] = {"n": len(rs)}
            continue
        blocks = [r["block"] for r in rs]
        ent: dict[str, Any] = {"n": len(rs)}
        for name, f in (
            ("margin_final_minus_fair", lambda r: r["act_margin"] - r["prod_margin"]),
            ("margin_close_minus_fair", lambda r: (r["spread_line"] - r["prod_margin"]) if r["spread_line"] is not None else None),
            ("total_final_minus_fair", lambda r: (r["act_total"] - r["prod_total"]) if r["prod_total"] is not None else None),
            ("total_close_minus_fair", lambda r: (r["total_line"] - r["prod_total"]) if r["prod_total"] is not None and r["total_line"] is not None else None),
        ):
            v = [(f(r), b) for r, b in zip(rs, blocks) if f(r) is not None]
            if len(v) >= 10:
                d, lo, hi = nr._block_ci([b for _, b in v], np.array([x for x, _ in v]))
                ent[name] = {"mean": d, "ci_95": [lo, hi]}
        out[label] = ent
    return out


def run(write_json: bool = True) -> dict[str, Any]:
    t0 = time.time()
    rows, parity = _build_rows()
    assert parity["production_end_to_end_parity_max_abs_pts"] <= 0.01, parity
    phase_a = _phase_a(rows)

    arms = {"A_outcome": "final", "B_market": "close"}
    folds: dict[str, dict[str, Any]] = {arm: {} for arm in arms}
    test_rows = [r for r in rows if r["season"] in TEST_SEASONS]
    for s in TEST_SEASONS:
        train = [r for r in rows if FIT_FIRST_SEASON <= r["season"] < s]
        for arm, target in arms.items():
            coefs = fit_coefs(train, target)
            folds[arm][str(s)] = coefs
            for r in rows:
                if r["season"] == s:
                    ma, ta = nfl_rest_adjustments(r["home_rest"], r["away_rest"], coefs)
                    r[f"{arm}_margin"] = r["prod_margin"] + ma
                    r[f"{arm}_total"] = (r["prod_total"] + ta) if r["prod_total"] is not None else None

    base = ("prod_margin", "prod_total")
    ship_metrics = (
        "spread_mae_vs_close", "spread_mae_vs_final", "total_mae_vs_close", "total_mae_vs_final",
        "ml_brier", "cover_brier", "over_brier",
    )
    harm_metrics = ship_metrics + ("ml_logloss", "cover_logloss", "over_logloss")
    results: dict[str, Any] = {}
    for arm in arms:
        cand = (f"{arm}_margin", f"{arm}_total")
        pooled = _compare(test_rows, cand, base)
        rest_diff = [r for r in test_rows if r["cat_h"] != "normal" or r["cat_a"] != "normal"]
        per_season = {str(s): _compare([r for r in test_rows if r["season"] == s], cand, base) for s in TEST_SEASONS}
        clv = _clv_delta(test_rows, cand[1], base[1])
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
        results[arm] = {
            "fit_target": arms[arm],
            "fold_coefs": folds[arm],
            "pooled_vs_prod": pooled,
            "pooled_vs_prod_rest_affected": _compare(rest_diff, cand, base),
            "per_season_vs_prod": per_season,
            "totals_clv_an_open": clv,
            "gate": {
                "improved": improved,
                "consistent_4_of_6": consistent,
                "worse": worse,
                "passes": bool(consistent and not worse),
            },
        }

    passing = [a for a in arms if results[a]["gate"]["passes"]]
    if passing:
        sel = min(passing, key=lambda a: results[a]["pooled_vs_prod"]["ml_brier"]["cand"] + results[a]["pooled_vs_prod"]["cover_brier"]["cand"])
        decision = "ship"
        consts = fit_coefs([r for r in rows if r["season"] >= FIT_FIRST_SEASON], arms[sel])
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
            "NFL rest differential (bye >= 13d, mini-bye 10-12d, short <= 5d) added on top of the production fair "
            "spread/total; OLS on the production residual (intercept dropped), nested walk-forward 2021-2026"
        ),
        "decision": decision,
        "selected_arm": sel,
        "selected_constants": consts,
        "gate": {"passing_arms": passing, "reasons": reasons if decision == "rejected" else ["all gate conditions met"]},
        "parity": parity,
        "production_arm_note": (
            "baseline = production before the rest term (replayed ratings carry no schedule rest, i.e. 7/7 -> 0 adj)"
        ),
        "engine_constants_match_selected": bool(consts is not None and consts == NFL_REST_COEFS),
        "n_rows_2018_2026": len(rows),
        "n_test_rows": len(test_rows),
        "rest_category_counts_test": {
            c: sum(1 for r in test_rows if r["cat_h"] == c) + sum(1 for r in test_rows if r["cat_a"] == c)
            for c in (*CATS, "normal")
        },
        "phase_a_residuals_2018_2026": phase_a,
        "arms": results,
        "bootstrap": {"method": "paired season-week block", "B": 4000, "seed": 7},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if write_json:
        OUT_JSON.write_text(json.dumps(nr._clean_json(out), indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run(write_json="--no-write" not in sys.argv)
    print(json.dumps(nr._clean_json({k: res[k] for k in ("decision", "selected_arm", "selected_constants", "gate", "parity", "n_test_rows")}), indent=1))
    for arm, v in res["arms"].items():
        print(arm, v["fold_coefs"])
        print("  pooled", {m: (x["delta"], x["ci_95"]) for m, x in v["pooled_vs_prod"].items() if isinstance(x, dict)})
        print("  clv", {k: v["totals_clv_an_open"].get(k) for k in ("cand_n", "delta", "ci_95")})
