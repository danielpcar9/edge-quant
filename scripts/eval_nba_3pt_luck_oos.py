"""
Walk-forward OOS audit: 3PT shooting-luck regression weight of the cloud NBA spread ratings (net_metric).

Production regresses `0.60 x` of each team's 3PT make deviation from the league 3P% (in points per 100) in BOTH
inputs of the cloud net_metric (spreads / Moneyline):
  * the ESPN `byteam` base net (`ingestors/stats_nba.py`, hard-coded 0.60 on off/def), and
  * the ESPN-results Net ridge (`solve_nba_espn_results_net_rating(three_pt_luck_weight=0.60)`),
blended as `blend_nba_cloud_ridge_net` (wb 0.50, wr 1.20, ramp 20 gp, alpha 20, half-life 60d). The 0.60 was never
part of a nested walk-forward grid.

Candidate: the luck weight L used for net_metric only (totals off/def, the totals SOS ridge, injuries, HCA, B2B,
NBA_NET_RATING_SHRINKAGE, thresholds, guards, the 0.65 cover prior and sigma are untouched).
Pre-registered arms:
  * joint    : L_base = L_ridge = L, L in {0.0, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0}            (7 configs)
  * separate : L_base x L_ridge over the same grid                                         (49 configs)
(0.6, 0.6) is production and must reproduce the production metrics of the complete 2025-26 season in
validation/nba_preseason_prior_oos_results.json exactly (2026-27 is still in progress).

Zero leakage: same causal replay as scripts/eval_nba_preseason_prior_oos.py (ratings and league 3P% for day D use
only games < D). Nested walk-forward: 2025-26 selected on 2024-25, 2026-27 on 2024-26, production rule
minimax_segment (pooled_mae reported alongside). Metrics vs production: MAE vs close / final, |close| >= 9, early
(< Dec 16) and rest, Brier / Log-Loss of P(home covers the close) (production Student-t, prior anchored to the close,
pushes excluded). Paired game-day block bootstrap B = 4,000.

Gate (per arm): pooled nested 95% CI < 0 on MAE vs close, MAE vs final or cover Brier with Delta <= 0 in both
folds; nothing (MAE close / final, Brier, LL) significantly worse pooled or early-season. If both arms pass, the
joint arm ships (fewer parameters). Otherwise rejected.

Data: sportsdataverse ESPN team box (CC-BY-4.0) + basketball-data.billmill.org ESPN betting lines / games.
Output: validation/nba_3pt_luck_oos_results.json
"""

from __future__ import annotations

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

import scripts.eval_nba_cloud_ridge_oos as cr  # noqa: E402
import scripts.eval_nba_large_edges_oos as le  # noqa: E402
import scripts.eval_nba_preseason_prior_oos as pp  # noqa: E402
from engine.fair_line import NBA_NET_RATING_SHRINKAGE, NBA_PACE_LEAGUE_AVG, NBA_PACE_SHRINKAGE  # noqa: E402
from engine.ridge_ratings import solve_nba_espn_results_net_rating  # noqa: E402
from ingestors.stats_nba import (  # noqa: E402
    ESPN_FALLBACK_L10_WEIGHT,
    NBA_CLOUD_RIDGE_ALPHA,
    NBA_CLOUD_RIDGE_BASE_WEIGHT,
    NBA_CLOUD_RIDGE_HALF_LIFE_DAYS,
    NBA_CLOUD_RIDGE_RAMP_GAMES,
    NBA_CLOUD_RIDGE_WEIGHT,
    blend_nba_cloud_ridge_net,
)
from scripts.eval_nba_injury_oos import SEASONS, _paired_block_bootstrap_ci  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nba_3pt_luck_oos_results.json"
PRESEASON_JSON = _ROOT / "validation" / "nba_preseason_prior_oos_results.json"
L_GRID: tuple[float, ...] = (0.0, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0)
PROD_L = 0.6
PROD_K = 0.14
BIG_CLOSE = 9.0
N_BOOT = 4000
METRICS = ("mae_vs_close", "mae_vs_final", "brier_cover_close", "log_loss_cover_close")
SHIP = ("mae_vs_close", "mae_vs_final", "brier_cover_close")


def _key(lb: float, lr: float) -> str:
    return f"Lb={lb:.2f}|Lr={lr:.2f}"


PROD_KEY = _key(PROD_L, PROD_L)
ARMS: dict[str, list[tuple[float, float]]] = {
    "joint": [(x, x) for x in L_GRID],
    "separate": [(b, r) for b in L_GRID for r in L_GRID],
}


def base_team_stats_luck(gl: list[dict[str, Any]], lg_3p: float | None, luck: float) -> tuple[float, float] | None:
    """`cr._base_team_stats` (exact production cloud byteam mirror) with the 3PT-luck weight as a parameter."""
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
        off_r -= luck * 3.0 * (t3m - lg_3p * t3a) * (100.0 / pace)
        def_r -= luck * 3.0 * (o3m - lg_3p * o3a) * (100.0 / pace)
    l10 = gl[-10:]
    r_off = 100.0 * (sum(x["pts"] for x in l10) / len(l10)) / pace
    r_def = 100.0 * (sum(x["opts"] for x in l10) / len(l10)) / pace
    w = ESPN_FALLBACK_L10_WEIGHT
    off_r = (1.0 - w) * off_r + w * r_off
    def_r = (1.0 - w) * def_r + w * r_def
    return round(round(off_r, 2) - round(def_r, 2), 2), round(pace, 2)


def _collect_margins() -> dict[str, dict[str, Any]]:
    """Per game_id: causal production byteam net (L = 0.60), byteam nets and ridge nets for every L."""
    out: dict[str, dict[str, Any]] = {}
    worst_base = 0.0
    for season_yr, season_label in SEASONS:
        games = pp._season_games(season_yr)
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
            prod_base = {tm: st for tm, gl in hist.items() if (st := cr._base_team_stats(gl, lg_3p)) is not None}
            if prod_base and any(g["gid"] for g in todays):
                base_l = {
                    lv: {tm: base_team_stats_luck(gl, lg_3p, lv) for tm, gl in hist.items() if len(gl) >= 10}
                    for lv in L_GRID
                }
                for tm, st in prod_base.items():
                    worst_base = max(worst_base, abs(st[0] - base_l[PROD_L][tm][0]))  # type: ignore[index]
                pace_map = {tm: v[1] for tm, v in prod_base.items()}
                ridge_l = {
                    lv: solve_nba_espn_results_net_rating(
                        played,
                        team_pace=pace_map,
                        alpha=NBA_CLOUD_RIDGE_ALPHA,
                        half_life_days=NBA_CLOUD_RIDGE_HALF_LIFE_DAYS,
                        three_pt_luck_weight=lv,
                    )
                    for lv in L_GRID
                }
                for g in todays:
                    ht, at = g["home_team"], g["away_team"]
                    if not g["gid"] or ht not in prod_base or at not in prod_base:
                        continue
                    out[g["gid"]] = {
                        "season": season_label,
                        "h_net": prod_base[ht][0],
                        "a_net": prod_base[at][0],
                        "h_pace": prod_base[ht][1],
                        "a_pace": prod_base[at][1],
                        "h_gp": len(hist[ht]),
                        "a_gp": len(hist[at]),
                        "base": {lv: (base_l[lv][ht][0], base_l[lv][at][0]) for lv in L_GRID},  # type: ignore[index]
                        "ridge": {lv: (ridge_l[lv].get(ht), ridge_l[lv].get(at)) for lv in L_GRID},
                    }
            for g in todays:
                hist[g["home_team"]].append(
                    {"pts": g["home_score"], "opts": g["away_score"], "pace": g["pace"], "t3m": g["home_3pm"], "t3a": g["home_3pa"], "o3m": g["away_3pm"], "o3a": g["away_3pa"]}
                )
                hist[g["away_team"]].append(
                    {"pts": g["away_score"], "opts": g["home_score"], "pace": g["pace"], "t3m": g["away_3pm"], "t3a": g["away_3pa"], "o3m": g["home_3pm"], "o3a": g["home_3pa"]}
                )
                played.append(g)
    assert worst_base == 0.0, f"parametrized byteam mirror diverges from production at L=0.60: {worst_base}"
    return out


def _cand_fair(pre_ridge_fair: float, m: dict[str, Any], lb: float, lr: float) -> float:
    """Pre-ridge production fair (v3 injuries, HCA, B2B) with net_metric swapped to the (L_base, L_ridge) blend."""
    hb, ab = m["base"][lb]
    rh, ra = m["ridge"][lr]
    h_net, a_net = m["h_net"], m["a_net"]
    if rh is None or ra is None:
        c_h, c_a = hb, ab
    else:
        kw = dict(base_weight=NBA_CLOUD_RIDGE_BASE_WEIGHT, ridge_weight=NBA_CLOUD_RIDGE_WEIGHT, ramp_games=NBA_CLOUD_RIDGE_RAMP_GAMES)
        c_h = blend_nba_cloud_ridge_net(hb, rh, m["h_gp"], **kw)
        c_a = blend_nba_cloud_ridge_net(ab, ra, m["a_gp"], **kw)
    avg_pace = (m["h_pace"] + m["a_pace"]) / 2.0
    rp = NBA_PACE_SHRINKAGE * avg_pace + (1.0 - NBA_PACE_SHRINKAGE) * NBA_PACE_LEAGUE_AVG
    delta = ((c_h - c_a) - (h_net - a_net)) * NBA_NET_RATING_SHRINKAGE * (rp / 100.0)
    return round(pre_ridge_fair - delta, 2)


def _paired(rows: list[dict[str, Any]], cand: str, base: str) -> dict[str, Any]:
    if not rows:
        return {}
    lc, lb = pp._losses(rows, cand), pp._losses(rows, base)
    out: dict[str, Any] = {"n": len(rows)}
    for m in lc:
        ok = ~np.isnan(lc[m])
        dates = [r["date"] for r, o in zip(rows, ok) if o]
        d, lo, hi = _paired_block_bootstrap_ci(dates, lc[m][ok], lb[m][ok], n_boot=N_BOOT)
        out[m] = {
            "n": int(ok.sum()),
            "cand": round(float(np.mean(lc[m][ok])), 5),
            "base": round(float(np.mean(lb[m][ok])), 5),
            "delta": round(d, 5),
            "ci_95": [round(lo, 5), round(hi, 5)],
            "significant": bool(hi < 0.0 or lo > 0.0),
        }
    return out


def run_audit(write_json: bool = True) -> dict[str, Any]:
    t0 = time.time()
    le.CURR_SHRINK = cr.PROD_TOTAL_SHRINK
    base_recs, parity = le._collect_causal_dataset()
    margins = _collect_margins()
    all_cfgs = sorted({c for cfgs in ARMS.values() for c in cfgs})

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
        }
        for cfg in all_cfgs:
            row[_key(*cfg)] = _cand_fair(pre, m, *cfg)
        rows.append(row)

    # Anchor on the COMPLETE 2025-26 season (2026-27 is still in progress, so its row count grows): the production
    # arm must reproduce the preseason-prior artifact's production test metrics for 2025-26 exactly.
    ref = json.loads(PRESEASON_JSON.read_text(encoding="utf-8"))
    ref_n = ref["n_games_by_season"]
    ref_t = ref["nested_minimax_segment"]["per_season"]["2025-26"]["test_vs_prod"]
    r26 = [r for r in rows if r["season"] == "2025-26"]
    anchor = {
        "n_by_season": {s: sum(1 for r in rows if r["season"] == s) for _, s in SEASONS},
        "ref_n_by_season": ref_n,
        "prod_2025_26_mae_vs_close": round(float(np.mean([abs(r[PROD_KEY] - r["close"]) for r in r26])), 5),
        "ref_2025_26_mae_vs_close": ref_t["mae_vs_close"]["base"],
        "prod_2025_26_mae_vs_final": round(float(np.mean([abs(r[PROD_KEY] + r["actual_home_margin"]) for r in r26])), 5),
        "ref_2025_26_mae_vs_final": ref_t["mae_vs_final"]["base"],
    }
    anchor["match"] = bool(
        anchor["n_by_season"]["2024-25"] == ref_n["2024-25"]
        and len(r26) == ref_n["2025-26"]
        and abs(anchor["prod_2025_26_mae_vs_close"] - anchor["ref_2025_26_mae_vs_close"]) < 1e-5
        and abs(anchor["prod_2025_26_mae_vs_final"] - anchor["ref_2025_26_mae_vs_final"]) < 1e-5
    )
    print("anchor", anchor, flush=True)
    assert anchor["match"], f"production arm does not reproduce the preseason-prior artifact: {anchor}"

    seasons = [lbl for _, lbl in SEASONS]
    by_season = {s: [r for r in rows if r["season"] == s] for s in seasons}

    def _mae(rs: list[dict[str, Any]], key: str) -> float:
        return float(np.mean([abs(r[key] - r["close"]) for r in rs])) if rs else float("inf")

    def _seg_deltas(rs: list[dict[str, Any]], key: str) -> dict[str, float]:
        segs: dict[str, list[float]] = defaultdict(list)
        for r in rs:
            segs[f"{r['season']}|{cr._segment(r['date'])}"].append(abs(r[key] - r["close"]) - abs(r[PROD_KEY] - r["close"]))
        return {k: round(float(np.mean(v)), 4) for k, v in sorted(segs.items())}

    def _select(train: list[dict[str, Any]], keys: list[str], rule: str) -> str:
        if rule == "pooled_mae":
            return min(keys, key=lambda k: (round(_mae(train, k), 6), k != PROD_KEY))
        return min(keys, key=lambda k: (round(max(_seg_deltas(train, k).values()), 3), round(_mae(train, k), 6), k != PROD_KEY))

    def _nested(keys: list[str], rule: str) -> dict[str, Any]:
        col = f"nested_{rule}"
        per_season: dict[str, Any] = {}
        oos: list[dict[str, Any]] = []
        for i, s in enumerate(seasons[1:], start=1):
            train = [r for ss in seasons[:i] for r in by_season[ss]]
            bk = _select(train, keys, rule)
            test = by_season[s]
            for r in test:
                r[col] = r[bk]
            oos.extend(test)
            per_season[s] = {
                "selected_on": seasons[:i],
                "selected_config": bk,
                "train_mae_vs_close": {"selected": round(_mae(train, bk), 4), "production": round(_mae(train, PROD_KEY), 4)},
                "test_vs_prod": _paired(test, col, PROD_KEY),
                "test_vs_prod_early": _paired([r for r in test if cr._segment(r["date"]) == "early"], col, PROD_KEY),
            }
        res = {
            "per_season": per_season,
            "pooled_vs_prod": _paired(oos, col, PROD_KEY),
            "pooled_vs_prod_early": _paired([r for r in oos if cr._segment(r["date"]) == "early"], col, PROD_KEY),
            "pooled_vs_prod_rest": _paired([r for r in oos if cr._segment(r["date"]) == "rest"], col, PROD_KEY),
            "pooled_vs_prod_big_close": _paired([r for r in oos if abs(r["close"]) >= BIG_CLOSE], col, PROD_KEY),
        }
        for r in rows:
            r.pop(col, None)
        return res

    arms_out: dict[str, Any] = {}
    for arm, cfgs in ARMS.items():
        keys = [_key(*c) for c in cfgs]
        nm = _nested(keys, "minimax_segment")
        npool = _nested(keys, "pooled_mae")
        pooled, early = nm["pooled_vs_prod"], nm["pooled_vs_prod_early"]
        improved = [m for m in SHIP if pooled[m]["significant"] and pooled[m]["delta"] < 0]
        folds_ok = [m for m in improved if all(v["test_vs_prod"][m]["delta"] <= 0.0 for v in nm["per_season"].values())]
        worse = [f"pooled.{m}" for m in METRICS if pooled[m]["significant"] and pooled[m]["delta"] > 0] + [
            f"early.{m}" for m in METRICS if early[m]["significant"] and early[m]["delta"] > 0
        ]
        arms_out[arm] = {
            "configs": keys,
            "nested_minimax_segment": nm,
            "nested_pooled_mae": npool,
            "all_season_selection_minimax": _select(rows, keys, "minimax_segment"),
            "all_season_mae_vs_close": {k: round(_mae(rows, k), 4) for k in keys},
            "gate": {
                "improved_vs_production": improved,
                "consistent_both_folds": folds_ok,
                "worse_vs_production": worse,
                "passes": bool(folds_ok and not worse),
            },
        }

    passing = [a for a in ARMS if arms_out[a]["gate"]["passes"]]
    sel_arm = "joint" if "joint" in passing else (passing[0] if passing else None)
    result = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": (
            "3PT shooting-luck regression weight for the cloud NBA net_metric (byteam base + ESPN-results ridge); "
            "spreads / Moneyline only, totals untouched"
        ),
        "decision": "ship" if sel_arm else "rejected",
        "selected_arm": sel_arm,
        "selected_config": arms_out[sel_arm]["all_season_selection_minimax"] if sel_arm else None,
        "production_arm": PROD_KEY,
        "parity_vs_production": parity,
        "anchor_vs_cloud_ridge_artifact": anchor,
        "grid": {"luck_weight": list(L_GRID), "arms": {a: len(c) for a, c in ARMS.items()}},
        "fixed": {
            "alpha": NBA_CLOUD_RIDGE_ALPHA, "half_life_days": NBA_CLOUD_RIDGE_HALF_LIFE_DAYS,
            "base_weight": NBA_CLOUD_RIDGE_BASE_WEIGHT, "ridge_weight": NBA_CLOUD_RIDGE_WEIGHT,
            "ramp_games": NBA_CLOUD_RIDGE_RAMP_GAMES, "net_shrinkage": NBA_NET_RATING_SHRINKAGE,
        },
        "bootstrap": {"method": "paired game-day block", "B": N_BOOT},
        "early_season_definition": "game date before Dec 16 of the season",
        "n_games_by_season": {s: len(v) for s, v in by_season.items()},
        "arms": arms_out,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if write_json:
        OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_audit(write_json="--no-write" not in sys.argv)
    print(json.dumps({k: res[k] for k in ("decision", "selected_arm", "selected_config", "anchor_vs_cloud_ridge_artifact", "n_games_by_season")}, indent=1))
    for arm, v in res["arms"].items():
        print(arm, "gate", v["gate"], "all-season", v["all_season_selection_minimax"])
        for rule in ("nested_minimax_segment", "nested_pooled_mae"):
            nm = v[rule]
            print(" ", rule, {s: x["selected_config"] for s, x in nm["per_season"].items()})
            for part in ("pooled_vs_prod", "pooled_vs_prod_early", "pooled_vs_prod_rest", "pooled_vs_prod_big_close"):
                print("   ", part, {m: (x["delta"], x["ci_95"]) for m, x in nm[part].items() if isinstance(x, dict)})
        print("  all-season MAE vs close", v["all_season_mae_vs_close"] if arm == "joint" else "")
