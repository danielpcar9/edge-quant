"""Nested walk-forward audit of the NBA first-half total: scale `NBA_1H_TOTAL_SCALE` and 1H total sigma, vs AN 1H lines.

Pre-registered 2026-12-10, before any result was seen (report "Puntos de mejora del modelo", point #3):

* Production (Render has no `team_half_profiles`): 1H fair total = round(NBA_1H_TOTAL_SCALE (0.50) x full-game fair
  total, 1) (`calculate_first_half_fair_line`), priced by `simulate_total_probability(period="1h")` = Student-t
  (df 12) with `TOTAL_STD_1H_BY_SPORT["NBA"] = 13.8` (sigma_full / sqrt(2)) and the 0.65 prior at the line.
  The full-game fair total is the exact current production replay of `scripts/eval_nba_injury_split_oos.py` (cloud
  totals SOS + shipped off/def injury split, parity 0.0 asserted there); the 1H mirror is checked against
  `calculate_first_half_fair_line` (max diff 0.0) and the over-probability mirror against
  `simulate_total_probability(period="1h")`.
* Market: Action Network first-half totals (opener = book 30, closer = consensus-first, production G2 parser
  `_parse_an_total(period="firsthalf", sport="NBA")`), `scripts/fetch_an_nba_1h_lines.py`. Real 1H total = ESPN
  linescores Q1 + Q2 (AN boxscore as fallback).
* Arm S (scale): s in S_GRID = {0.480, 0.485, ..., 0.510}, nested pick = min training MAE vs the AN 1H closing total.
* Arm V (sigma, scale fixed at production): sigma in V_GRID = {11.0, 11.5, ..., 15.5} plus 13.8, nested pick = min
  training over Brier at the AN 1H close (production pricing, no-push).
* Arm SV: s picked as in S, then sigma picked as in V given that s (same training data).
* Folds: train 2024-25 -> test 2025-26, train 2024-26 -> test 2026-27. Paired deltas vs production, game-day block
  bootstrap B = 4,000.
* Metrics: MAE vs the AN 1H close, MAE vs the real 1H total, over Brier and Log-Loss at the AN 1H close, CLV at the
  AN 1H opener for fair-only triggers |fair - open| >= nba_1h_total_edge_threshold (secondary: live 1H totals also
  need 2/3 market confirmation), and the OVER share of those triggers.
* Gate (per arm): ship iff a pooled metric among {MAE close, MAE final, over Brier} (sigma arm: {Brier, Log-Loss})
  improves significantly, it is not worse in either test season, and none of {MAE close, MAE final, Brier,
  Log-Loss, CLV} is significantly worse.

Usage: .venv/bin/python scripts/fetch_an_nba_1h_lines.py && .venv/bin/python scripts/eval_nba_1h_scale_sigma_oos.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.settings import settings  # noqa: E402
from engine.fair_line import NBA_1H_TOTAL_SCALE, FairLineResult, calculate_first_half_fair_line  # noqa: E402
from engine.probability import (  # noqa: E402
    OPENING_PRIOR_WEIGHT_BY_SPORT,
    STUDENT_T_DF_BY_SPORT,
    TOTAL_STD_1H_BY_SPORT,
    _student_t_cdf_exact,
    simulate_total_probability,
)
from scripts.eval_fair_expansion_oos import _boot_diff  # noqa: E402  (game-day block bootstrap, B = 4,000)
from scripts.fetch_an_nba_1h_lines import AN_NBA_1H_CACHE  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nba_1h_scale_sigma_oos_results.json"
S_GRID: tuple[float, ...] = (0.480, 0.485, 0.490, 0.495, 0.500, 0.505, 0.510)
V_GRID: tuple[float, ...] = (11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 13.8, 14.0, 14.5, 15.0, 15.5)
PROD_S = float(NBA_1H_TOTAL_SCALE)
PROD_V = float(TOTAL_STD_1H_BY_SPORT["NBA"])
DF = float(STUDENT_T_DF_BY_SPORT["NBA"])
PW = float(OPENING_PRIOR_WEIGHT_BY_SPORT["NBA"])
EPS = 1e-6


def p_over(fair: float, line: float, sigma: float) -> float:
    """No-push over probability exactly as simulate_total_probability(period='1h') prices it, with sigma swapped."""
    eff = (1.0 - PW) * float(fair) + PW * float(line)
    scale = sigma * math.sqrt((DF - 2.0) / DF)
    m = round(float(line), 6)
    p_win = 1.0 - _student_t_cdf_exact((math.floor(m) + 0.5 - eff) / scale, DF)
    p_loss = _student_t_cdf_exact((math.ceil(m) - 0.5 - eff) / scale, DF)
    return min(1.0 - EPS, max(EPS, p_win / (p_win + p_loss)))


def fair_1h(full: float, s: float) -> float:
    return round(full * s, 1)


def _attach_an(rows: list[dict[str, Any]]) -> dict[str, Any]:
    raw = json.loads(AN_NBA_1H_CACHE.read_text())["games"]
    an = {(g["date_an"], g["home_team"], g["away_team"]): g for g in raw}
    hit = miss = h1_fallback = h1_diff = 0
    for r in rows:
        d0 = date.fromisoformat(r["date"])
        g = None
        for dd in (0, -1, 1):
            g = an.get(((d0 + timedelta(days=dd)).strftime("%Y%m%d"), r["home_team"], r["away_team"]))
            if g:
                break
        r["c1h"] = r["o1h"] = None
        if not g or not g.get("tot_1h_close"):
            miss += 1
            continue
        hit += 1
        r["c1h"] = float(g["tot_1h_close"][0])
        r["o1h"] = float(g["tot_1h_open"][0]) if g.get("tot_1h_open") and g["tot_1h_open"][0] is not None else None
        an_h1 = (g["home_1h"] + g["away_1h"]) if g.get("home_1h") is not None and g.get("away_1h") is not None else None
        if r["h1"] is None and an_h1 is not None:
            r["h1"] = float(an_h1)
            h1_fallback += 1
        elif r["h1"] is not None and an_h1 is not None and abs(r["h1"] - an_h1) > 0.5:
            h1_diff += 1
    return {"matched_with_1h_close": hit, "unmatched": miss, "h1_from_an_boxscore": h1_fallback, "h1_espn_vs_an_mismatch": h1_diff}


def _parity(rows: list[dict[str, Any]]) -> dict[str, Any]:
    d_fair = 0.0
    for r in rows:
        stub = FairLineResult(sport="NBA", home_team=r["home_team"], away_team=r["away_team"], fair_home_spread=0.0,
                              expected_home_margin=0.0, fair_total=r["full"], home_rest_days=1, away_rest_days=1,
                              rest_adjustment=0.0, components={})
        d_fair = max(d_fair, abs(calculate_first_half_fair_line(stub).fair_total - fair_1h(r["full"], PROD_S)))
    d_p = 0.0
    for r in rows[:400]:
        ov, push, _, _, _ = simulate_total_probability("NBA", fair_1h(r["full"], PROD_S), r["c1h"], "over", -110.0,
                                                       opening_total=r["c1h"], period="1h")
        # simulate_total_probability returns win/push in pct rounded to 0.1: compare the un-normalised win pct
        f = fair_1h(r["full"], PROD_S)
        eff = (1.0 - PW) * f + PW * r["c1h"]
        sc = PROD_V * math.sqrt((DF - 2.0) / DF)
        p_win = 1.0 - _student_t_cdf_exact((math.floor(round(r["c1h"], 6)) + 0.5 - eff) / sc, DF)
        d_p = max(d_p, abs(ov - round(p_win * 100.0, 1)))
    assert d_fair == 0.0, d_fair
    assert d_p == 0.0, d_p
    return {"fair_1h_vs_calculate_first_half_fair_line_max_abs": d_fair, "p_over_win_pct_vs_simulate_total_probability_max_abs": d_p}


def _losses(rows: list[dict[str, Any]], s: float, v: float) -> dict[str, np.ndarray]:
    n = len(rows)
    out = {k: np.zeros(n) for k in ("mae_vs_close_1h", "mae_vs_final_1h", "over_brier", "over_log_loss", "clv", "clv_m", "over")}
    out["bl_m"] = np.zeros(n)
    out["fin_m"] = np.zeros(n)
    thr = float(settings.nba_1h_total_edge_threshold)
    for i, r in enumerate(rows):
        f = fair_1h(r["full"], s)
        out["mae_vs_close_1h"][i] = abs(f - r["c1h"])
        if r["h1"] is not None:
            out["mae_vs_final_1h"][i] = abs(f - r["h1"])
            out["fin_m"][i] = 1.0
            if r["h1"] != r["c1h"]:
                y = 1.0 if r["h1"] > r["c1h"] else 0.0
                p = p_over(f, r["c1h"], v)
                out["over_brier"][i] = (p - y) ** 2
                out["over_log_loss"][i] = -(y * math.log(p) + (1 - y) * math.log(1 - p))
                out["bl_m"][i] = 1.0
        if r["o1h"] is not None and abs(f - r["o1h"]) >= thr:
            ov = f > r["o1h"]
            out["clv"][i] = (r["c1h"] - r["o1h"]) if ov else (r["o1h"] - r["c1h"])
            out["clv_m"][i] = 1.0
            out["over"][i] = 1.0 if ov else 0.0
    return out


def _paired(rows: list[dict[str, Any]], cand: tuple[float, float], base: tuple[float, float]) -> dict[str, Any]:
    dates = [r["date"] for r in rows]
    lc, lb = _losses(rows, *cand), _losses(rows, *base)
    one = np.ones(len(rows))
    out: dict[str, Any] = {"n": len(rows)}
    out["mae_vs_close_1h"] = _boot_diff(dates, lc["mae_vs_close_1h"], one, lb["mae_vs_close_1h"], one)
    out["mae_vs_final_1h"] = _boot_diff(dates, lc["mae_vs_final_1h"], lc["fin_m"], lb["mae_vs_final_1h"], lb["fin_m"])
    for k in ("over_brier", "over_log_loss"):
        out[k] = _boot_diff(dates, lc[k], lc["bl_m"], lb[k], lb["bl_m"])
    out["clv_at_open_1h_pts"] = _boot_diff(dates, lc["clv"], lc["clv_m"], lb["clv"], lb["clv_m"])
    for lab, l_ in (("cand", lc), ("base", lb)):
        t = l_["clv_m"].sum()
        out[f"over_share_pct_{lab}"] = round(100.0 * float(l_["over"].sum() / t), 2) if t else None
        out[f"mean_clv_{lab}"] = round(float(l_["clv"].sum() / t), 4) if t else None
    return out


def _mean(rows: list[dict[str, Any]], key: str, s: float, v: float) -> float:
    l_ = _losses(rows, s, v)
    if key in ("over_brier", "over_log_loss"):
        return float(l_[key].sum() / max(1.0, l_["bl_m"].sum()))
    return float(l_[key].mean())


def _gate(pooled: dict[str, Any], per: list[dict[str, Any]], ship: tuple[str, ...]) -> dict[str, Any]:
    harm = ("mae_vs_close_1h", "mae_vs_final_1h", "over_brier", "over_log_loss", "clv_at_open_1h_pts")

    def good(m: str, d: float) -> bool:
        return d > 0 if m.startswith("clv") else d < 0

    gains = [m for m in ship if pooled[m]["significant"] and good(m, pooled[m]["delta"])]
    worse = [m for m in harm if pooled[m]["significant"] and pooled[m]["delta"] is not None and not good(m, pooled[m]["delta"])]
    consistent = [m for m in gains if all(p[m]["delta"] is not None and (p[m]["delta"] <= 0 if not m.startswith("clv") else p[m]["delta"] >= 0) for p in per)]
    reasons = [] if gains else ["no significant pooled gain"]
    reasons += [f"{m}: worse in a test season" for m in gains if m not in consistent]
    if worse:
        reasons.append(f"significantly worse: {worse}")
    ok = bool(consistent and not worse)
    return {"decision": "ship" if ok else "rejected", "significant_gains": gains, "consistent_gains": consistent,
            "significantly_worse": worse, "reasons": reasons or ["all gate conditions met"]}


def analyse(rows_all: list[dict[str, Any]]) -> dict[str, Any]:
    from scripts.eval_nba_injury_oos import SEASONS

    for r in rows_all:
        r["full"] = float(r["pinned"])
    cover = _attach_an(rows_all)
    rows = [r for r in rows_all if r["c1h"] is not None]
    parity = _parity(rows)
    seasons = [lbl for _, lbl in SEASONS]
    by_s = {s: [r for r in rows if r["season"] == s] for s in seasons}
    base = (PROD_S, PROD_V)
    arms: dict[str, Any] = {"S_scale": [], "V_sigma": [], "SV_scale_then_sigma": []}
    picks: dict[str, dict[str, tuple[float, float]]] = {a: {} for a in arms}
    diag = []
    for i, s in enumerate(seasons[1:], start=1):
        train = [r for ss in seasons[:i] for r in by_s[ss]]
        mae_s = {x: round(_mean(train, "mae_vs_close_1h", x, PROD_V), 5) for x in S_GRID}
        s_sel = min(S_GRID, key=lambda x: (mae_s[x], abs(x - PROD_S)))
        br_v = {x: round(_mean(train, "over_brier", PROD_S, x), 6) for x in V_GRID}
        v_sel = min(V_GRID, key=lambda x: (br_v[x], abs(x - PROD_V)))
        br_sv = {x: round(_mean(train, "over_brier", s_sel, x), 6) for x in V_GRID}
        sv_sel = min(V_GRID, key=lambda x: (br_sv[x], abs(x - PROD_V)))
        picks["S_scale"][s] = (s_sel, PROD_V)
        picks["V_sigma"][s] = (PROD_S, v_sel)
        picks["SV_scale_then_sigma"][s] = (s_sel, sv_sel)
        tr_h = [r for r in train if r["h1"] is not None]
        diag.append({
            "test_season": s, "train_seasons": seasons[:i],
            "train_mae_vs_close_1h_by_scale": mae_s, "train_over_brier_by_sigma": br_v,
            "train_over_brier_by_sigma_given_scale": br_sv,
            "train_h1_share_of_full_actual": round(float(np.mean([r["h1"] / r["final"] for r in tr_h])), 4),
            "train_close1h_over_full_fair": round(float(np.mean([r["c1h"] / r["full"] for r in train])), 4),
            "train_sd_actual1h_minus_close1h": round(float(np.std([r["h1"] - r["c1h"] for r in tr_h])), 3),
        })
    test_seasons = seasons[1:]
    results: dict[str, Any] = {}
    for arm, ship in (("S_scale", ("mae_vs_close_1h", "mae_vs_final_1h", "over_brier")),
                      ("V_sigma", ("over_brier", "over_log_loss")),
                      ("SV_scale_then_sigma", ("mae_vs_close_1h", "mae_vs_final_1h", "over_brier"))):
        per = []
        for s in test_seasons:
            per.append({"test_season": s, "selected": {"scale": picks[arm][s][0], "sigma": picks[arm][s][1]},
                        **_paired(by_s[s], picks[arm][s], base)})
        # pooled: each test row scored with its own fold's pick
        test = [r for s in test_seasons for r in by_s[s]]
        dates = [r["date"] for r in test]
        lc = {k: np.concatenate([_losses(by_s[s], *picks[arm][s])[k] for s in test_seasons]) for k in _losses(test[:1], *base)}
        lb = _losses(test, *base)
        one = np.ones(len(test))
        pooled: dict[str, Any] = {"n": len(test)}
        pooled["mae_vs_close_1h"] = _boot_diff(dates, lc["mae_vs_close_1h"], one, lb["mae_vs_close_1h"], one)
        pooled["mae_vs_final_1h"] = _boot_diff(dates, lc["mae_vs_final_1h"], lc["fin_m"], lb["mae_vs_final_1h"], lb["fin_m"])
        for k in ("over_brier", "over_log_loss"):
            pooled[k] = _boot_diff(dates, lc[k], lc["bl_m"], lb[k], lb["bl_m"])
        pooled["clv_at_open_1h_pts"] = _boot_diff(dates, lc["clv"], lc["clv_m"], lb["clv"], lb["clv_m"])
        for lab, l_ in (("cand", lc), ("base", lb)):
            t = l_["clv_m"].sum()
            pooled[f"over_share_pct_{lab}"] = round(100.0 * float(l_["over"].sum() / t), 2) if t else None
            pooled[f"mean_clv_{lab}"] = round(float(l_["clv"].sum() / t), 4) if t else None
        results[arm] = {"folds": per, "pooled_vs_production": pooled, "gate": _gate(pooled, per, ship)}
    # Descriptive (not a selection): production level stats on the test seasons
    test = [r for s in test_seasons for r in by_s[s]]
    th = [r for r in test if r["h1"] is not None]
    descriptive = {
        "test_mean_fair1h_minus_close1h": round(float(np.mean([fair_1h(r["full"], PROD_S) - r["c1h"] for r in test])), 3),
        "test_mean_fair1h_minus_actual1h": round(float(np.mean([fair_1h(r["full"], PROD_S) - r["h1"] for r in th])), 3),
        "test_mean_close1h_minus_actual1h": round(float(np.mean([r["c1h"] - r["h1"] for r in th])), 3),
        "test_sd_actual1h_minus_close1h": round(float(np.std([r["h1"] - r["c1h"] for r in th])), 3),
    }
    return {"coverage": cover, "parity": parity, "n_rows": len(rows), "selection_diagnostics": diag,
            "descriptive_production": descriptive, "arms": results}


def main() -> None:
    import scripts.eval_nba_injury_split_oos as sp

    t0 = time.time()
    sp.ROWS_HOOK = analyse
    try:
        res = sp.run_audit(write_json=False)
    finally:
        sp.ROWS_HOOK = None
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "description": __doc__.strip().splitlines()[0],
        "preregistration": __doc__.strip().split("\n\n")[1],
        "production": {"NBA_1H_TOTAL_SCALE": PROD_S, "TOTAL_STD_1H_NBA": PROD_V, "df": DF, "prior_weight": PW,
                       "nba_1h_total_edge_threshold": float(settings.nba_1h_total_edge_threshold)},
        "grids": {"scale": list(S_GRID), "sigma": list(V_GRID)},
        "bootstrap": {"unit": "game day", "B": 4000, "seed": 7},
        **res,
        "decisions": {a: r["gate"]["decision"] for a, r in res["arms"].items()},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("coverage", "parity", "n_rows", "descriptive_production", "decisions")}, indent=1))
    for d in out["selection_diagnostics"]:
        print(d)
    for a, r in out["arms"].items():
        print("==", a, r["gate"], [(f["test_season"], f["selected"]) for f in r["folds"]])
        for m, v in r["pooled_vs_production"].items():
            print(f"  {m}: {v['delta']} {v['ci_95']}{' *' if v['significant'] else ''}" if isinstance(v, dict) else f"  {m}: {v}")
        for f in r["folds"]:
            print("   ", f["test_season"], {m: v["delta"] for m, v in f.items() if isinstance(v, dict) and "delta" in v})
    print(f"wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
