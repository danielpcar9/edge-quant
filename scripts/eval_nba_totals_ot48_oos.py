"""
NBA totals audit T3 (gate pre-registered in validation/gemini_audit_lote1.md section 7, before running):
normalize overtime to 48 minutes in the cloud totals SOS ridge.

Candidate: in the SOS design (`build_nba_off_def_design`) every game with n_ot overtime periods has its points and its
3PT-luck inputs (3PM, 3PA) scaled by f = 48 / (48 + 5 n_ot); the design target y is then re-leveled by a constant so
its causal mean equals the unnormalized design's mean (expected league OT stays in the level; only per-team OT noise is
removed). n_ot = ESPN linescore periods - 4 (sdv schedule). Binary arm (no selection).

Baseline PROD_NBA_TOTAL_v6 (row `base` of scripts/eval_nba_injury_split_oos.py, parity 0.0 vs production). Close
metrics with preclose injuries, CLV at the ESPN opener with preopen (<= tip - 18h). Test 2025-26 + 2026-27 (same
seasons as the nested audits; the candidate has no tuned parameter), paired game-day bootstrap B = 4,000, seed 7.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

import engine.fair_line as fl  # noqa: E402
import scripts.eval_nba_injury_split_oos as split  # noqa: E402
import scripts.eval_nba_injury_split_preopen_oos as pre  # noqa: E402
import scripts.eval_nba_large_edges_oos as le  # noqa: E402
import scripts.eval_nba_totals_sos_oos as sos  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nba_totals_ot48_oos_results.json"
CLOSE_METRICS = pre.CLOSE_METRICS
MIN_TEST_GAMES = 1000
MIN_TEST_GAMES_PER_SEASON = 150
MIN_CLV_BETS = 100
_ORIG_BUILD = sos.build_nba_off_def_design
_STATS: dict[str, int] = {"games": 0, "ot_games": 0, "n_ot_missing": 0}


def _ot_build(force_f1: bool):
    def _build(results: list[dict[str, Any]], team_pace: dict[str, float] | None = None, three_pt_luck_weight: float = 0.60) -> dict[str, Any]:
        raw = _ORIG_BUILD(results, team_pace, three_pt_luck_weight)
        scaled = []
        for g in results:
            n_ot = g.get("n_ot")
            f = 1.0 if (force_f1 or not n_ot) else 48.0 / (48.0 + 5.0 * float(n_ot))
            scaled.append(
                {**g, "home_score": g["home_score"] * f, "away_score": g["away_score"] * f,
                 "home_3pm": g["home_3pm"] * f, "home_3pa": g["home_3pa"] * f,
                 "away_3pm": g["away_3pm"] * f, "away_3pa": g["away_3pa"] * f}
            )
        des = _ORIG_BUILD(scaled, team_pace, three_pt_luck_weight)
        y_raw = np.asarray(raw["y"], dtype=np.float64)
        y_n = np.asarray(des["y"], dtype=np.float64)
        if len(y_n):
            des["y"] = y_n + (float(y_raw.mean()) - float(y_n.mean()))
        return des

    return _build


def _rows(cutoff_h: float, mode: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """mode: 'prod' (cached production replay), 'ot48' or 'f1' (patched design, fresh ratings replay)."""
    if mode == "prod":
        return pre._split_rows(cutoff_h)
    le.INJURY_CUTOFF_HOURS_BEFORE_TIP = cutoff_h
    split.ROWS_HOOK = lambda rows: rows
    sos.build_nba_off_def_design = _ot_build(force_f1=(mode == "f1"))  # type: ignore[assignment]
    sos._capture_production = pre._capture_with_parity  # type: ignore[assignment]
    try:
        rows = split.run_audit(write_json=False)
    finally:
        split.ROWS_HOOK = None
        le.INJURY_CUTOFF_HOURS_BEFORE_TIP = 0.0
        sos.build_nba_off_def_design = _ORIG_BUILD  # type: ignore[assignment]
        sos._capture_production = pre._ORIG_CAPTURE  # type: ignore[assignment]
    return rows, dict(pre._PARITY["last"])


def run(write_json: bool = True) -> dict[str, Any]:
    seasons = [lbl for _, lbl in split.SEASONS]
    fail: list[str] = []
    out_rows: dict[str, list[dict[str, Any]]] = {}
    parities: dict[str, Any] = {}
    for lbl, h in (("preclose", 0.0), ("preopen_18h", pre.PREOPEN_HOURS)):
        prod, par_p = _rows(h, "prod")
        cand, par_c = _rows(h, "ot48")
        f1, _par_f = _rows(h, "f1")
        ip, ic, i1 = ({pre._key(x): x for x in rs} for rs in (prod, cand, f1))
        if not (sorted(ip) == sorted(ic) == sorted(i1)):
            fail.append(f"{lbl}: game sets differ")
        f1_diff = max((abs(i1[k]["base"] - ip[k]["base"]) for k in ip), default=1.0)
        moved = sum(1 for k in ip if ic[k]["base"] != ip[k]["base"])
        for k, x in ip.items():
            x["ot48"] = ic[k]["base"]
        parities[lbl] = {
            "rows": len(ip),
            "f1_vs_production_max_diff": f1_diff,
            "games_with_changed_fair_total": moved,
            "production_replay": par_p,
            "candidate_replay": par_c,
        }
        if len(ip) < 1 or f1_diff != 0.0:
            fail.append(f"{lbl}: f=1 does not reproduce production ({f1_diff})")
        for par in (par_p, par_c):
            if int(par.get("games_checked", 0)) < 1 or par.get("total_max_abs_diff", 1.0) != 0.0:
                fail.append(f"{lbl}: production replay parity not verified")
        out_rows[lbl] = prod

    # OT coverage (games in the ratings replay with known periods)
    ot_cov: dict[str, Any] = {}
    for season_yr, season_label in sos.SEASONS:
        sched = sos._fetch_parquet(
            f"sdv_schedule_{season_yr}",
            f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_schedules/nba_schedule_{season_yr}.parquet",
        )
        n = n_ot = 0
        for r in sched.filter((pl.col("season_type") == 2) & pl.col("home_linescores").is_not_null()).select(["home_linescores", "away_linescores"]).to_dicts():
            hv = sos._VAL_RE.findall(str(r["home_linescores"]))
            av = sos._VAL_RE.findall(str(r["away_linescores"]))
            if len(hv) >= 4 and len(hv) == len(av):
                n += 1
                n_ot += int(len(hv) > 4)
        ot_cov[season_label] = {"games_with_periods": n, "ot_games": n_ot, "pct_ot": round(100.0 * n_ot / n, 2) if n else None}
    if sum(v["ot_games"] for v in ot_cov.values()) < 1:
        fail.append("0 overtime games found")

    test_pc = [x for x in out_rows["preclose"] if x["season"] in seasons[1:]]
    test_po = [x for x in out_rows["preopen_18h"] if x["season"] in seasons[1:]]
    n_by = {s: sum(1 for x in test_pc if x["season"] == s) for s in seasons[1:]}
    if len(test_pc) < MIN_TEST_GAMES:
        fail.append(f"n_test {len(test_pc)} < {MIN_TEST_GAMES}")
    for s, n in n_by.items():
        if n < MIN_TEST_GAMES_PER_SEASON:
            fail.append(f"{s}: {n} < {MIN_TEST_GAMES_PER_SEASON}")
    main = pre._cmp(test_pc, test_po, "ot48", "base")
    per_season = {
        s: pre._cmp([x for x in test_pc if x["season"] == s], [x for x in test_po if x["season"] == s], "ot48", "base")
        for s in seasons[1:]
    }
    clv = main["clv_at_open_preopen"]
    if min(clv.get("n_bets_cand", 0), clv.get("n_bets_base", 0)) < MIN_CLV_BETS:
        fail.append("preopen CLV bets < 100")
    gains = [m for m in ("mae_vs_close", "mae_vs_final") if main[m]["ci_95"][1] < 0.0]
    worse = [m for m in CLOSE_METRICS if main[m]["ci_95"][0] > 0.0]
    if clv.get("ci_95") and clv["ci_95"][1] < 0.0:
        worse.append("clv_at_open_preopen")
    seasons_ok = [m for m in gains if all(per_season[s][m]["delta"] <= 0.0 for s in seasons[1:])]
    notes = []
    if not gains:
        notes.append("(2) no significant gain on MAE vs close or vs final")
    if worse:
        notes.append(f"(2/3) significantly worse: {worse}")
    if gains and not seasons_ok:
        notes.append("(4) gain metric not <= 0 in both test seasons")
    if fail:
        decision = "FAIL_PRECONDITIONS"
    elif gains and not worse and seasons_ok:
        decision = "SHIP_CANDIDATE_PENDING_APPROVAL"
    else:
        decision = "REJECTED"
    out = {
        "change": "ot48_sos_ridge",
        "gate_reference": "validation/gemini_audit_lote1.md section 7 (T3), pre-registered before running",
        "baseline": "PROD_NBA_TOTAL_v6",
        "parity": parities,
        "overtime_coverage": ot_cov,
        "n_test_games": len(test_pc),
        "n_test_by_season": n_by,
        "candidate_vs_production": main,
        "per_test_season": per_season,
        "gate": {"significant_gains": gains, "significantly_worse": worse, "gains_ok_both_seasons": seasons_ok, "precondition_failures": fail},
        "decision": decision,
        "gate_notes": notes,
        "production_constants_untouched": {"NBA_TOTAL_OFF_SHRINKAGE": fl.NBA_TOTAL_OFF_SHRINKAGE, "NBA_TOTAL_DEF_SHRINKAGE": fl.NBA_TOTAL_DEF_SHRINKAGE, "NBA_INJURY_CENTER_MAX": fl.NBA_INJURY_CENTER_MAX},
    }
    if write_json:
        OUT_JSON.write_text(json.dumps(out, indent=2, default=str) + "\n")
    return out


if __name__ == "__main__":
    o = run()
    print("parity", json.dumps({k: {kk: vv for kk, vv in v.items() if "replay" not in kk} for k, v in o["parity"].items()}))
    print("ot", o["overtime_coverage"], "n", o["n_test_games"], o["n_test_by_season"])
    m = o["candidate_vs_production"]
    for k in CLOSE_METRICS:
        print(f"  {k}: {m[k]['delta']:+.5f} {m[k]['ci_95']}{' *' if m[k]['significant'] else ''}")
    print("  clv preopen:", m["clv_at_open_preopen"])
    for s, c in o["per_test_season"].items():
        print(s, c["n"], {k: c[k]["delta"] for k in CLOSE_METRICS})
    print("GATE", o["gate"], "->", o["decision"], o["gate_notes"])
