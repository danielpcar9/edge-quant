"""
NBA totals audit T1 / T2 (gates pre-registered in validation/gemini_audit_lote1.md section 7, before running).

  T1 (`--change shrink`): post-SOS totals shrinkage (off, def) in {(0.85, 0.88) prod, (0.90, 0.92), (0.95, 0.96),
      (1.00, 1.00)}; pace shrinkage stays 1.00.
  T2 (`--change center`): cap of the league injury center NBA_INJURY_CENTER_MAX in {2.4 prod, 2.8, 3.2, 3.6, none}
      (min 1.0 fixed); the raw center 2*sum(capped team impacts)/30 is rebuilt from the replay's causal pool.

Baseline PROD_NBA_TOTAL_v6 = current production (SOS alpha 5 / step / w 1.0 / ramp 10, shrink 0.85/0.88/1.00, single
0.40 injury drag, center clamp [1.0, 2.4], B2B 0, 1H 0.50), replayed by scripts/eval_nba_injury_split_oos.py (row
`base`, parity 0.0 vs calculate_nba_fair_line). Close-entry metrics use preclose injuries (`< tip`); CLV at the ESPN
opener uses preopen injuries (`<= tip - 18h`, fair and league pool both preopen). Nested walk-forward (select on
2024-25 -> test 2025-26, 2024-26 -> 2026-27) by training MAE vs close on preclose rows; paired game-day bootstrap
B = 4,000, seed 7.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402

import engine.fair_line as fl  # noqa: E402
import scripts.eval_nba_injury_split_oos as split  # noqa: E402
import scripts.eval_nba_injury_split_preopen_oos as pre  # noqa: E402
import scripts.eval_nba_totals_sos_oos as sos  # noqa: E402
from config.settings import settings  # noqa: E402

CLOSE_METRICS = ("mae_vs_close", "mae_vs_final", "over_brier", "over_log_loss", "mae_1h_vs_final_1h")
MIN_TEST_GAMES = 1000
MIN_TEST_GAMES_PER_SEASON = 150
MIN_CLV_BETS = 100

SHRINK_GRID: list[tuple[float, float]] = [(0.85, 0.88), (0.90, 0.92), (0.95, 0.96), (1.00, 1.00)]
CAP_GRID: list[float | None] = [2.4, 2.8, 3.2, 3.6, None]
OUT = {
    "shrink": _ROOT / "validation" / "nba_totals_shrink_postsos_oos_results.json",
    "center": _ROOT / "validation" / "nba_totals_center_cap_oos_results.json",
}


def _center(raw: float | None, cap: float | None) -> float | None:
    """compute_nba_league_avg_game_injury_from_rows with a configurable cap (None = no cap)."""
    if raw is None or raw <= 0.0:
        return None
    hi = cap if cap is not None else float("inf")
    return round(max(fl.NBA_INJURY_CENTER_MIN, min(hi, raw)), 3)


def _fair(ctx: dict[str, Any], off_sh: float, def_sh: float, center: float | None) -> float:
    """Mirror of calculate_nba_fair_line fair_total (single 0.40 drag) with shrinkage and center as parameters."""
    hs, as_, kw = ctx["hs"], ctx["as"], ctx["kw"]
    h_off, h_def, a_off, a_def = ctx["ratings"]
    lp = kw.get("league_avg_pace")
    l_pace = float(lp) if lp is not None else fl.NBA_PACE_LEAGUE_AVG
    l_rtg = float(ctx["lg"]) if ctx["lg"] is not None else fl.NBA_RATING_LEAGUE_AVG
    avg_pace = (float(hs.get("pace_or_tempo") or l_pace) + float(as_.get("pace_or_tempo") or l_pace)) / 2.0
    total_pace = fl.NBA_TOTAL_PACE_SHRINKAGE * avg_pace + (1.0 - fl.NBA_TOTAL_PACE_SHRINKAGE) * l_pace
    hca = 0.0 if kw.get("is_neutral") else settings.nba_home_court_advantage
    e_h = ((l_rtg + off_sh * (h_off - l_rtg) + l_rtg + def_sh * (a_def - l_rtg)) / 2.0) * (total_pace / 100.0) + hca / 2.0
    e_a = ((l_rtg + off_sh * (a_off - l_rtg) + l_rtg + def_sh * (h_def - l_rtg)) / 2.0) * (total_pace / 100.0) - hca / 2.0
    h_rest = int(hs.get("rest_days") if hs.get("rest_days") is not None else 1)
    a_rest = int(as_.get("rest_days") if as_.get("rest_days") is not None else 1)
    b2b = (fl.NBA_B2B_HOME_TOTAL_PENALTY if h_rest == 0 else 0.0) + (fl.NBA_B2B_AWAY_TOTAL_PENALTY if a_rest == 0 else 0.0)
    c = float(center) if center is not None else 0.0
    inj = max(fl.NBA_INJURY_TOTAL_NEG_CAP, min(fl.NBA_INJURY_TOTAL_CAP, (ctx["h_inj"] + ctx["a_inj"] - c) * fl.NBA_INJURY_TOTAL_WEIGHT))
    return round(e_h + e_a - b2b - inj, 1)


def _arms(change: str) -> tuple[list[str], str, Callable[[dict[str, Any], str], float]]:
    if change == "shrink":
        keys = [f"shrink|off={o:.2f}|def={d:.2f}" for o, d in SHRINK_GRID]
        cfg = dict(zip(keys, SHRINK_GRID))
        prod = keys[0]

        def f(ctx: dict[str, Any], k: str) -> float:
            o, d = cfg[k]
            return _fair(ctx, o, d, _center(ctx["raw_center"], fl.NBA_INJURY_CENTER_MAX))

        return keys, prod, f
    keys = [f"cap={'none' if c is None else f'{c:.1f}'}" for c in CAP_GRID]
    cfg2 = dict(zip(keys, CAP_GRID))
    prod = keys[0]

    def g(ctx: dict[str, Any], k: str) -> float:
        return _fair(ctx, fl.NBA_TOTAL_OFF_SHRINKAGE, fl.NBA_TOTAL_DEF_SHRINKAGE, _center(ctx["raw_center"], cfg2[k]))

    return keys, prod, g


def _engine_fair(ctx: dict[str, Any]) -> float:
    hs = {**ctx["hs"], "off_metric": ctx["ratings"][0], "def_metric": ctx["ratings"][1]}
    as_ = {**ctx["as"], "off_metric": ctx["ratings"][2], "def_metric": ctx["ratings"][3]}
    kw = {**ctx["kw"], "league_avg_rtg": ctx["lg"]}
    return float(fl.calculate_nba_fair_line(hs, as_, **kw).fair_total)


def run(change: str, write_json: bool = True) -> dict[str, Any]:
    assert (fl.NBA_INJURY_TOTAL_OFF_WEIGHT, fl.NBA_INJURY_TOTAL_DEF_WEIGHT) == (0.40, 0.40), "baseline must be v6"
    keys, prod, fn = _arms(change)
    seasons = [lbl for _, lbl in split.SEASONS]
    rows_pc, par_pc = pre._split_rows(0.0)
    rows_po, par_po = pre._split_rows(pre.PREOPEN_HOURS)
    fail: list[str] = []
    parity: dict[str, Any] = {}

    for lbl, rows, par in (("preclose", rows_pc, par_pc), ("preopen_18h", rows_po, par_po)):
        mirror = engine = center_diff = 0.0
        n_raw = 0
        for x in rows:
            ctx = x["_ctx"]
            for k in keys:
                x[k] = fn(ctx, k)
            mirror = max(mirror, abs(x[prod] - x["base"]), abs(x["pinned"] - x["base"]))
            engine = max(engine, abs(_engine_fair(ctx) - x["base"]))
            c_prod = ctx["kw"].get("league_avg_game_injury")
            c_rec = _center(ctx["raw_center"], fl.NBA_INJURY_CENTER_MAX)
            if ctx["raw_center"] is not None:
                n_raw += 1
            center_diff = max(center_diff, 0.0 if c_prod == c_rec else abs(float(c_prod or 0.0) - float(c_rec or 0.0)) + (1.0 if (c_prod is None) != (c_rec is None) else 0.0))
        parity[lbl] = {
            "rows_checked": len(rows),
            "prod_arm_vs_replay_base_max_diff": mirror,
            "calculate_nba_fair_line_vs_replay_base_max_diff": engine,
            "rebuilt_center_vs_production_max_diff": center_diff,
            "rows_with_raw_center": n_raw,
            "production_replay": par,
        }
        if len(rows) < 1 or mirror != 0.0 or engine != 0.0 or center_diff != 0.0:
            fail.append(f"{lbl}: parity failed ({mirror}, {engine}, {center_diff}, rows={len(rows)})")
        if int(par.get("games_checked", 0)) < 1 or par.get("total_max_abs_diff", 1.0) != 0.0:
            fail.append(f"{lbl}: production replay parity not verified")

    idx_po = {pre._key(x): x for x in rows_po}
    if sorted(idx_po) != sorted(pre._key(x) for x in rows_pc):
        fail.append("preopen replay games differ from preclose")

    by_season = {s: [x for x in rows_pc if x["season"] == s] for s in seasons}

    def _mae(rs: list[dict[str, Any]], k: str) -> float:
        return float(np.mean([abs(x[k] - x["close"]) for x in rs]))

    folds = []
    for i, s in enumerate(seasons[1:], start=1):
        train = [x for ss in seasons[:i] for x in by_season[ss]]
        k_sel = min(keys, key=lambda k: (round(_mae(train, k), 6), keys.index(k)))
        for x in by_season[s]:
            x["nested"] = x[k_sel]
            idx_po[pre._key(x)]["nested"] = idx_po[pre._key(x)][k_sel]
        folds.append({"test_season": s, "selected": k_sel, "train_mae_vs_close": {k: round(_mae(train, k), 4) for k in keys}})

    test_pc = [x for x in rows_pc if x["season"] in seasons[1:]]
    test_po = [x for x in rows_po if x["season"] in seasons[1:]]
    if len(test_pc) < MIN_TEST_GAMES:
        fail.append(f"n_test {len(test_pc)} < {MIN_TEST_GAMES}")
    for s in seasons[1:]:
        n_s = len(by_season[s])
        if n_s < MIN_TEST_GAMES_PER_SEASON:
            fail.append(f"{s}: {n_s} test games < {MIN_TEST_GAMES_PER_SEASON}")

    main = pre._cmp(test_pc, test_po, "nested", prod)
    per_season = {
        s: pre._cmp([x for x in test_pc if x["season"] == s], [x for x in test_po if x["season"] == s], "nested", prod)
        for s in seasons[1:]
    }
    pinned = {k: pre._cmp(test_pc, test_po, k, prod) for k in keys if k != prod}
    for m in CLOSE_METRICS:
        if main[m].get("n", main["n"]) == 0:
            fail.append(f"{m}: n = 0")
    clv = main["clv_at_open_preopen"]
    if min(clv.get("n_bets_cand", 0), clv.get("n_bets_base", 0)) < MIN_CLV_BETS:
        fail.append(f"preopen CLV bets < {MIN_CLV_BETS} ({clv.get('n_bets_cand')}, {clv.get('n_bets_base')})")

    sel = [f["selected"] for f in folds]
    differs = any(k != prod for k in sel)
    consistent = abs(keys.index(sel[0]) - keys.index(sel[1])) <= 1
    gains = [m for m in ("mae_vs_close", "mae_vs_final") if main[m]["ci_95"][1] < 0.0]
    worse = [m for m in CLOSE_METRICS if main[m]["ci_95"][0] > 0.0]
    if clv.get("ci_95") and clv["ci_95"][1] < 0.0:
        worse.append("clv_at_open_preopen")
    seasons_ok = [m for m in gains if all(per_season[s][m]["delta"] <= 0.0 for s in seasons[1:])]
    notes = []
    if not differs:
        notes.append("(1) both folds select production -> no change")
    elif not consistent:
        notes.append(f"(1) folds disagree beyond adjacency: {sel}")
    if not gains:
        notes.append("(2) no significant gain on MAE vs close or vs final")
    if worse:
        notes.append(f"(2/3) significantly worse: {worse}")
    if gains and not seasons_ok:
        notes.append("(4) gain metric not <= 0 in both test seasons")
    if fail:
        decision = "FAIL_PRECONDITIONS"
    elif differs and consistent and gains and not worse and seasons_ok:
        decision = "SHIP_CANDIDATE_PENDING_APPROVAL"
    else:
        decision = "REJECTED"

    extra: dict[str, Any] = {}
    if change == "center":
        desc = {}
        for s in seasons:
            raws = sorted({(x["date"], x["_ctx"]["raw_center"]) for x in by_season[s] if x["_ctx"]["raw_center"] is not None})
            vals = np.array([v for _, v in raws])
            if len(vals):
                desc[s] = {
                    "days": len(vals),
                    "p10_p50_p90": [round(float(v), 3) for v in np.percentile(vals, [10, 50, 90])],
                    "pct_days_saturated_at_2.4": round(100.0 * float(np.mean(vals > fl.NBA_INJURY_CENTER_MAX)), 1),
                    "max": round(float(vals.max()), 3),
                }
        extra["raw_center_descriptive"] = desc
        extra["pct_test_games_center_changed_by_selection"] = round(
            100.0 * float(np.mean([x["nested"] != x[prod] for x in test_pc])), 2
        )

    out: dict[str, Any] = {
        "change": change,
        "gate_reference": "validation/gemini_audit_lote1.md section 7 (T1/T2), pre-registered before running",
        "baseline": "PROD_NBA_TOTAL_v6",
        "production_key": prod,
        "grid": keys,
        "cutoffs": {"close_metrics": "report_time < tipoff", "clv": f"report_time <= tipoff - {pre.PREOPEN_HOURS:g}h"},
        "parity": parity,
        "n_games": len(rows_pc),
        "n_test_games": len(test_pc),
        "n_test_by_season": {s: len(by_season[s]) for s in seasons[1:]},
        "folds": folds,
        "nested_vs_production": main,
        "per_test_season_nested_vs_production": per_season,
        "pinned_grid_points_vs_production_not_nested": pinned,
        "gate": {"selected": sel, "differs_from_production": differs, "folds_consistent": consistent,
                 "significant_gains": gains, "significantly_worse": worse, "gains_ok_both_seasons": seasons_ok,
                 "precondition_failures": fail},
        "decision": decision,
        "gate_notes": notes,
        **extra,
    }
    if write_json:
        OUT[change].write_text(json.dumps(out, indent=2, default=str) + "\n")
    return out


def _print(out: dict[str, Any]) -> None:
    print("parity", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "production_replay"} for k, v in out["parity"].items()}))
    print("n", out["n_games"], out["n_test_games"], out["n_test_by_season"])
    for f in out["folds"]:
        print(f)
    m = out["nested_vs_production"]
    for k in CLOSE_METRICS:
        print(f"  {k}: {m[k]['delta']:+.5f} {m[k]['ci_95']}{' *' if m[k]['significant'] else ''}")
    print("  clv preopen:", m["clv_at_open_preopen"])
    for s, c in out["per_test_season_nested_vs_production"].items():
        print(s, c["n"], {k: c[k]["delta"] for k in CLOSE_METRICS}, "clv", c["clv_at_open_preopen"].get("delta_clv_pts"))
    for k, c in out["pinned_grid_points_vs_production_not_nested"].items():
        print("pinned", k, {kk: (c[kk]["delta"], c[kk]["significant"]) for kk in CLOSE_METRICS}, "clv", c["clv_at_open_preopen"].get("delta_clv_pts"), c["clv_at_open_preopen"].get("ci_95"))
    if "raw_center_descriptive" in out:
        print("center", out["raw_center_descriptive"], out["pct_test_games_center_changed_by_selection"])
    print("GATE", out["gate"], "->", out["decision"], out["gate_notes"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--change", choices=("shrink", "center"), required=True)
    _print(run(ap.parse_args().change))
