"""
Regression check (bug fix, not a tuning run): the NFL 1H spread must inherit the full rest term (x 0.53).

Until 2026-12-22 `calculate_first_half_fair_line` left `rest_adjustment` out of the 30% 1H-profile margin, so only
0.70 x 0.53 = 0.371 of the full-game rest term reached the 1H line. This script compares both formulas against the
Action Network 1H close. Nothing is selected or fitted here.

- Full-game margin: causal production replay of scripts/eval_nfl_rest_oos.py (points ridge + 0.5x injuries).
- Rest coefficients: main arm = the walk-forward fold coefficients of the shipped arm in
  validation/nfl_rest_oos_results.json (fitted on seasons < S); second arm = the pinned production NFL_REST_COEFS.
- 1H profiles: `compute_nfl_half_profiles` on plays before the game's week (previous season when there are < 200).
- Both lines come from the engine itself. OLD = the same call with rest_adjustment = 0 (base margin still carries the
  rest term), which is exactly the pre-fix formula; NEW = the fixed engine.
- Closes and real 1H scores: scripts/fetch_an_nfl_lines.py (AN has 1H closes for 2023-2026, 2025 from week 11).

Rule, written before the first run. The fix ships unless the new line is SERIOUSLY worse on the main arm:
95% season-week bootstrap CI (B = 4,000) of delta MAE vs close entirely above 0, pooled or on rest-affected games, or
pooled point delta above +0.05 pts. MAE vs the real 1H margin and cover Brier are reported, not decisive.

Usage: .venv/bin/python scripts/fetch_an_nfl_lines.py && .venv/bin/python scripts/eval_nfl_1h_rest_inherit_oos.py
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import polars as pl  # noqa: E402

import scripts.eval_nfl_ratings_oos as nr  # noqa: E402
import scripts.eval_nfl_rest_oos as ro  # noqa: E402
from engine.fair_line import FairLineResult, calculate_first_half_fair_line, nfl_rest_adjustments  # noqa: E402
from engine.probability import simulate_spread_probability  # noqa: E402
from ingestors.stats_nfl import compute_nfl_half_profiles  # noqa: E402
from ingestors.team_names import normalize_team_name  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nfl_1h_rest_inherit_oos_results.json"
AN_LINES = Path("/tmp/oddslock_audit_cache/an_nfl_lines.json")
SEASONS = (2023, 2024, 2025, 2026)
SERIOUS_POINT_DELTA = 0.05


def _profiles_by_week(season: int) -> tuple[int, dict[int, dict[str, dict[str, Any]]]]:
    pbp = nr._load_pbp(season)
    out: dict[int, dict[str, dict[str, Any]]] = {}
    for week in range(1, 19):
        prior = pbp.filter(pl.col("week") < week)
        if prior.height < 200:
            prior = nr._load_pbp(season - 1)
        out[week] = {p["team"]: p for p in compute_nfl_half_profiles(prior)}
    return season, out


def _first_half_margins(r: dict[str, Any], rest_adj: float, ph: Any, pa: Any) -> tuple[float, float]:
    """(old, new) expected 1H home margin from the engine."""
    g = r["g"]
    inj = nr_injury_adjustment(g)
    full = FairLineResult(
        sport="NFL", home_team=g["home_team"], away_team=g["away_team"],
        fair_home_spread=-(r["prod_margin"] + rest_adj), expected_home_margin=r["prod_margin"] + rest_adj,
        fair_total=r["prod_total"], home_rest_days=7, away_rest_days=7, rest_adjustment=rest_adj,
        components={}, injury_adjustment=inj, is_neutral=bool(g["is_neutral"]),
    )
    new = calculate_first_half_fair_line(full, ph, pa).expected_home_margin
    old = calculate_first_half_fair_line(replace(full, rest_adjustment=0.0), ph, pa).expected_home_margin
    return old, new


def nr_injury_adjustment(g: dict[str, Any]) -> float:
    return ro.NFL_INJURY_SPREAD_WEIGHT * (min(g["inj_a"], ro.MAX_NFL_INJURY_CAP) - min(g["inj_h"], ro.MAX_NFL_INJURY_CAP))


def _brier(margin: float, home_line: float, act: float) -> float:
    ats = act + home_line
    if abs(ats) < 1e-9:
        return float("nan")
    cov, push, *_ = simulate_spread_probability("NFL", -margin, home_line, -110.0, opening_side_line=home_line, period="1h")
    return (cov / max(1e-6, 100.0 - push) - (1.0 if ats > 0 else 0.0)) ** 2


def _delta(rows: list[dict[str, Any]], arm: str, metric: str) -> dict[str, Any]:
    old = np.array([r[arm]["old"][metric] for r in rows])
    new = np.array([r[arm]["new"][metric] for r in rows])
    ok = ~np.isnan(old) & ~np.isnan(new)
    d, lo, hi = nr._block_ci([r["block"] for r, o in zip(rows, ok) if o], new[ok] - old[ok])
    return {"n": int(ok.sum()), "old": round(float(old[ok].mean()), 5), "new": round(float(new[ok].mean()), 5),
            "delta": d, "ci_95": [lo, hi], "significant": bool(lo > 0 or hi < 0)}


def run() -> dict[str, Any]:
    rows_all, parity = ro._build_rows()
    assert parity["production_end_to_end_parity_max_abs_pts"] <= 0.01, parity
    folds = json.loads(ro.OUT_JSON.read_text())
    fold_coefs = folds["arms"][folds["selected_arm"]]["fold_coefs"]
    an = {
        (g["season"], g["week"], g["home_team"]): g
        for g in json.loads(AN_LINES.read_text())["games"]
        if g.get("sp_1h_close") and g.get("home_1h") is not None and g.get("away_1h") is not None
    }
    with ThreadPoolExecutor(4) as ex:
        profiles = dict(ex.map(_profiles_by_week, SEASONS))

    rows: list[dict[str, Any]] = []
    for r in rows_all:
        g = r["g"]
        ht, at = normalize_team_name("NFL", g["home_team"]), normalize_team_name("NFL", g["away_team"])
        line = an.get((r["season"], int(g["week"]), ht))
        if r["season"] not in SEASONS or g["game_type"] != "REG" or line is None or r["prod_total"] is None:
            continue
        assert line["away_team"] == at, (line, at)
        prof = profiles[r["season"]][int(g["week"])]
        close, act = float(line["sp_1h_close"][0]), float(line["home_1h"]) - float(line["away_1h"])
        rec: dict[str, Any] = {"season": r["season"], "block": r["block"], "rest_affected": r["cat_h"] != r["cat_a"]}
        for arm, coefs in (("walk_forward_coefs", fold_coefs[str(r["season"])]), ("production_coefs", None)):
            rest_adj, _ = nfl_rest_adjustments(r["home_rest"], r["away_rest"], coefs)
            old, new = _first_half_margins(r, rest_adj, prof.get(ht), prof.get(at))
            rec[arm] = {
                k: {"mae_vs_close": abs(m + close), "mae_vs_real_1h": abs(m - act), "cover_brier": _brier(m, close, act)}
                for k, m in (("old", old), ("new", new))
            }
            rec[arm]["shift"] = new - old
        rows.append(rec)

    metrics = ("mae_vs_close", "mae_vs_real_1h", "cover_brier")
    affected = [r for r in rows if r["rest_affected"]]
    res: dict[str, Any] = {}
    for arm in ("walk_forward_coefs", "production_coefs"):
        shifts = np.abs([r[arm]["shift"] for r in affected])
        res[arm] = {
            "pooled": {m: _delta(rows, arm, m) for m in metrics},
            "rest_affected": {m: _delta(affected, arm, m) for m in metrics},
            "mae_vs_close_by_season": {
                str(s): _delta([r for r in rows if r["season"] == s], arm, "mae_vs_close") for s in SEASONS
            },
            "line_shift_rest_affected_pts": {"mean_abs": round(float(shifts.mean()), 3), "max_abs": round(float(shifts.max()), 3)},
        }
    main = res["walk_forward_coefs"]
    serious = (
        main["pooled"]["mae_vs_close"]["ci_95"][0] > 0
        or main["rest_affected"]["mae_vs_close"]["ci_95"][0] > 0
        or main["pooled"]["mae_vs_close"]["delta"] > SERIOUS_POINT_DELTA
    )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "description": __doc__.strip().splitlines()[0],
        "rule": "ship unless delta MAE vs AN 1H close is significantly > 0 (pooled or rest-affected) or > +0.05 pooled",
        "decision": "blocked_seriously_worse" if serious else "ship_bug_fix",
        "n_games": len(rows),
        "n_rest_affected": len(affected),
        "n_by_season": {str(s): sum(r["season"] == s for r in rows) for s in SEASONS},
        "parity": parity,
        "arms": res,
        "bootstrap": {"B": 4000, "cluster": "season-week"},
    }


if __name__ == "__main__":
    out = run()
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))
