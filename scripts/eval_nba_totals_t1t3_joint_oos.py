"""
NBA totals joint gate T1 + T3 (pre-registered in validation/gemini_audit_lote1.md section 8, before running).

Baseline PROD_NBA_TOTAL_v7 = production after T1 (SOS ridge, Off/Def/Pace shrink 1.00/1.00/1.00, single 0.40 injury
drag, center clamp [1.0, 2.4], B2B 0, 1H 0.50). Candidate = v7 + OT48 (T3 of section 7: overtime scaled to 48 minutes
inside the SOS design, y re-leveled to the raw mean). Nested walk-forward: each fold chooses between {v7, v7+OT48} by
training MAE vs close (preclose injuries); select on 2024-25 -> test 2025-26, on 2024-26 -> test 2026-27. Close
metrics with preclose injuries, CLV at the ESPN opener with preopen injuries (<= tip - 18h). Paired game-day bootstrap
B = 4,000, seed 7. The 1H MAE is reported in its own block (and blocks if significantly worse).
Informational only: v7+OT48 vs PROD_NBA_TOTAL_v6 (0.85/0.88 shrink) as a component guard.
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

import engine.fair_line as fl  # noqa: E402
import scripts.eval_nba_injury_split_oos as split  # noqa: E402
import scripts.eval_nba_injury_split_preopen_oos as pre  # noqa: E402
import scripts.eval_nba_large_edges_oos as le  # noqa: E402
import scripts.eval_nba_totals_ot48_oos as ot  # noqa: E402
import scripts.eval_nba_totals_sos_oos as sos  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nba_totals_t1t3_joint_oos_results.json"
GATE_METRICS = ("mae_vs_close", "mae_vs_final", "over_brier", "over_log_loss")
H1_METRIC = "mae_1h_vs_final_1h"
V7_SHRINK = (1.00, 1.00)
V6_SHRINK = (0.85, 0.88)
_SHRINK_MODULES = (fl, split, sos, le)


def _set_shrink(off: float, dfn: float) -> None:
    for mod in _SHRINK_MODULES:
        if hasattr(mod, "NBA_TOTAL_OFF_SHRINKAGE"):
            mod.NBA_TOTAL_OFF_SHRINKAGE = off  # type: ignore[attr-defined]
            mod.NBA_TOTAL_DEF_SHRINKAGE = dfn  # type: ignore[attr-defined]


def _parity_ok(par: dict[str, Any]) -> bool:
    return int(par.get("games_checked", 0)) >= 1 and par.get("total_max_abs_diff", 1.0) == 0.0


def run(write_json: bool = True) -> dict[str, Any]:
    seasons = [lbl for _, lbl in split.SEASONS]
    fail: list[str] = []
    consts = {
        "NBA_TOTAL_OFF_SHRINKAGE": fl.NBA_TOTAL_OFF_SHRINKAGE,
        "NBA_TOTAL_DEF_SHRINKAGE": fl.NBA_TOTAL_DEF_SHRINKAGE,
        "NBA_TOTAL_PACE_SHRINKAGE": fl.NBA_TOTAL_PACE_SHRINKAGE,
        "NBA_INJURY_TOTAL_OFF_WEIGHT": fl.NBA_INJURY_TOTAL_OFF_WEIGHT,
        "NBA_INJURY_TOTAL_DEF_WEIGHT": fl.NBA_INJURY_TOTAL_DEF_WEIGHT,
        "NBA_INJURY_CENTER_MAX": fl.NBA_INJURY_CENTER_MAX,
        "NBA_TOTAL_MODEL_VERSION": fl.NBA_TOTAL_MODEL_VERSION,
    }
    if (consts["NBA_TOTAL_OFF_SHRINKAGE"], consts["NBA_TOTAL_DEF_SHRINKAGE"]) != V7_SHRINK or consts["NBA_TOTAL_PACE_SHRINKAGE"] != 1.0:
        fail.append(f"production shrink is not v7 1.00/1.00/1.00: {consts}")
    if (consts["NBA_INJURY_TOTAL_OFF_WEIGHT"], consts["NBA_INJURY_TOTAL_DEF_WEIGHT"]) != (0.40, 0.40):
        fail.append("production injury weights are not 0.40/0.40")
    for mod in (split, sos, le):
        if (getattr(mod, "NBA_TOTAL_OFF_SHRINKAGE", None), getattr(mod, "NBA_TOTAL_DEF_SHRINKAGE", None)) != V7_SHRINK:
            fail.append(f"{mod.__name__} mirror does not read the v7 shrink")

    out_rows: dict[str, list[dict[str, Any]]] = {}
    parities: dict[str, Any] = {}
    for lbl, h in (("preclose", 0.0), ("preopen_18h", pre.PREOPEN_HOURS)):
        _set_shrink(*V7_SHRINK)
        v7, par_v7 = ot._rows(h, "prod")
        cand, par_c = ot._rows(h, "ot48")
        f1, _par_f = ot._rows(h, "f1")
        _set_shrink(*V6_SHRINK)
        try:
            v6, par_v6 = ot._rows(h, "prod")
        finally:
            _set_shrink(*V7_SHRINK)
        i7, ic, i1, i6 = ({pre._key(x): x for x in rs} for rs in (v7, cand, f1, v6))
        if not (sorted(i7) == sorted(ic) == sorted(i1) == sorted(i6)):
            fail.append(f"{lbl}: game sets differ")
        f1_diff = max((abs(i1[k]["base"] - i7[k]["base"]) for k in i7), default=1.0)
        moved = sum(1 for k in i7 if ic[k]["base"] != i7[k]["base"])
        v6_moved = sum(1 for k in i7 if i6[k]["base"] != i7[k]["base"])
        for k, x in i7.items():
            x["ot48"] = ic[k]["base"]
            x["v6"] = i6[k]["base"]
        parities[lbl] = {
            "rows": len(i7),
            "f1_vs_v7_max_diff": f1_diff,
            "games_with_changed_fair_total_ot48": moved,
            "games_with_changed_fair_total_v6_vs_v7": v6_moved,
            "v7_replay": par_v7,
            "candidate_replay": par_c,
            "v6_replay": par_v6,
        }
        if len(i7) < 1 or f1_diff != 0.0:
            fail.append(f"{lbl}: OT48 with f=1 does not reproduce v7 ({f1_diff})")
        for name, par in (("v7", par_v7), ("ot48", par_c), ("v6", par_v6)):
            if not _parity_ok(par):
                fail.append(f"{lbl}: {name} replay parity vs calculate_nba_fair_line not verified ({par})")
        if v6_moved < 1:
            fail.append(f"{lbl}: v6 shrink did not change any fair total (patch not applied)")
        out_rows[lbl] = v7

    rows_pc, rows_po = out_rows["preclose"], out_rows["preopen_18h"]
    by_season = {s: [x for x in rows_pc if x["season"] == s] for s in seasons}
    idx_po = {pre._key(x): x for x in rows_po}

    def _mae(rs: list[dict[str, Any]], k: str) -> float:
        return float(np.mean([abs(x[k] - x["close"]) for x in rs]))

    folds = []
    for i, s in enumerate(seasons[1:], start=1):
        train = [x for ss in seasons[:i] for x in by_season[ss]]
        if not train:
            fail.append(f"fold {s}: 0 training rows")
            continue
        tr = {k: round(_mae(train, k), 6) for k in ("base", "ot48")}
        pick = "ot48" if tr["ot48"] < tr["base"] else "base"  # ties keep production
        for x in by_season[s]:
            x["nested"] = x[pick]
            idx_po[pre._key(x)]["nested"] = idx_po[pre._key(x)][pick]
        folds.append({"test_season": s, "selected": "v7+OT48" if pick == "ot48" else "v7", "train_mae_vs_close": {"v7": tr["base"], "v7+OT48": tr["ot48"]}, "n_train": len(train)})

    test_pc = [x for x in rows_pc if x["season"] in seasons[1:]]
    test_po = [x for x in rows_po if x["season"] in seasons[1:]]
    n_by = {s: sum(1 for x in test_pc if x["season"] == s) for s in seasons[1:]}
    if len(test_pc) < ot.MIN_TEST_GAMES:
        fail.append(f"n_test {len(test_pc)} < {ot.MIN_TEST_GAMES}")
    for s, n in n_by.items():
        if n < ot.MIN_TEST_GAMES_PER_SEASON:
            fail.append(f"{s}: {n} < {ot.MIN_TEST_GAMES_PER_SEASON}")
    if any("nested" not in x for x in test_pc + test_po):
        fail.append("test rows without a nested selection")

    nested = pre._cmp(test_pc, test_po, "nested", "base")
    pinned = pre._cmp(test_pc, test_po, "ot48", "base")
    per_season = {
        s: pre._cmp([x for x in test_pc if x["season"] == s], [x for x in test_po if x["season"] == s], "nested", "base")
        for s in seasons[1:]
    }
    info_vs_v6 = {
        "v7_plus_ot48_vs_v6": pre._cmp(test_pc, test_po, "ot48", "v6"),
        "v7_vs_v6_t1_recheck": pre._cmp(test_pc, test_po, "base", "v6"),
    }
    if int(nested.get("n", 0)) < 1:
        fail.append("0 test rows compared")
    clv = nested["clv_at_open_preopen"]
    if min(clv.get("n_bets_cand", 0), clv.get("n_bets_base", 0)) < ot.MIN_CLV_BETS:
        fail.append(f"preopen CLV bets < {ot.MIN_CLV_BETS}")

    both_ot48 = len(folds) == 2 and all(f["selected"] == "v7+OT48" for f in folds)
    gains = [m for m in ("mae_vs_close", "mae_vs_final") if nested[m]["ci_95"][1] < 0.0]
    worse = [m for m in GATE_METRICS if nested[m]["ci_95"][0] > 0.0]
    if clv.get("ci_95") and clv["ci_95"][1] < 0.0:
        worse.append("clv_at_open_preopen")
    h1_worse = nested[H1_METRIC]["ci_95"][0] > 0.0
    if h1_worse:
        worse.append(H1_METRIC)
    seasons_ok = [m for m in gains if all(per_season[s][m]["delta"] <= 0.0 for s in seasons[1:])]
    notes = []
    if not both_ot48:
        notes.append("(1) not both folds select v7+OT48 -> no change")
    if not gains:
        notes.append("(2) no significant gain on MAE vs close or vs final")
    if worse:
        notes.append(f"(2/3/1H) significantly worse: {worse}")
    if gains and not seasons_ok:
        notes.append("(4) gain metric not <= 0 in both test seasons")
    if fail:
        decision = "FAIL_PRECONDITIONS"
    elif both_ot48 and gains and not worse and seasons_ok:
        decision = "SHIP_CANDIDATE_PENDING_APPROVAL"
    else:
        decision = "REJECTED"
    out = {
        "change": "joint_t1_t3_ot48_on_top_of_v7",
        "gate_reference": "validation/gemini_audit_lote1.md section 8, pre-registered before running",
        "baseline": "PROD_NBA_TOTAL_v7",
        "production_constants": consts,
        "parity": parities,
        "n_test_games": len(test_pc),
        "n_test_by_season": n_by,
        "folds": folds,
        "nested_vs_v7": {k: v for k, v in nested.items() if k != H1_METRIC},
        "mae_1h_block": {"nested_vs_v7": nested[H1_METRIC], "per_test_season": {s: per_season[s][H1_METRIC] for s in per_season}},
        "per_test_season_nested_vs_v7": per_season,
        "pinned_v7_plus_ot48_vs_v7_not_nested": pinned,
        "informational_vs_v6": info_vs_v6,
        "gate": {
            "both_folds_select_ot48": both_ot48,
            "significant_gains": gains,
            "significantly_worse": worse,
            "gains_ok_both_seasons": seasons_ok,
            "precondition_failures": fail,
        },
        "decision": decision,
        "gate_notes": notes,
    }
    if write_json:
        OUT_JSON.write_text(json.dumps(out, indent=2, default=str) + "\n")
    return out


if __name__ == "__main__":
    o = run()
    print("parity", json.dumps({k: {kk: vv for kk, vv in v.items() if "replay" not in kk} for k, v in o["parity"].items()}))
    print("folds", o["folds"])
    print("n", o["n_test_games"], o["n_test_by_season"])
    m = o["nested_vs_v7"]
    for k in GATE_METRICS:
        print(f"  {k}: {m[k]['delta']:+.5f} {m[k]['ci_95']}{' *' if m[k]['significant'] else ''}")
    print("  1H:", o["mae_1h_block"]["nested_vs_v7"])
    print("  clv preopen:", m["clv_at_open_preopen"])
    for s, c in o["per_test_season_nested_vs_v7"].items():
        print(s, c["n"], {k: c[k]["delta"] for k in GATE_METRICS + (H1_METRIC,)})
    print("GATE", o["gate"], "->", o["decision"], o["gate_notes"])
