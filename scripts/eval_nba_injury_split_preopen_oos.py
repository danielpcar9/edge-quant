"""
E-02R: re-validate the shipped NBA totals injury off/def split (w_off = 0.60, w_def = 0.0) without the
preclose-injury / opener-entry leak (gate pre-registered in validation/gemini_audit_lote1.md, section 6).

The original audit (`scripts/eval_nba_injury_split_oos.py`) fed the replay the latest injury report strictly before
tipoff (preclose) and then measured CLV from the ESPN opener: the fair line already knew injury news the opener did
not, and the close priced it in, so the CLV was inflated. Its only split-specific gain was that CLV.

Here the same harness is replayed twice (identical grid, folds, selection rule and bootstrap):
  * preclose (`le.INJURY_CUTOFF_HOURS_BEFORE_TIP = 0`)  -> close-entry metrics (MAE close/final, over Brier/LL, 1H MAE)
  * preopen  (`le.INJURY_CUTOFF_HOURS_BEFORE_TIP = 18`) -> CLV at the ESPN opener (fair and league pool both preopen)
The nested config is selected on the preclose training rows (MAE vs close) and applied unchanged to the preopen rows.

Arms: PROD_V5_SPLIT_060_000 (production, pinned), LEGACY_SINGLE_040 (previous production, the original gate's
baseline), NESTED_SPLIT (24-config grid), NESTED_CTL (single re-tuned weight).
Report-only: preclose vs preopen CLV per arm (leak magnitude), 24h sensitivity, SOS CLV re-expressed with preopen.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import scripts.eval_nba_injury_split_oos as split  # noqa: E402
import scripts.eval_nba_large_edges_oos as le  # noqa: E402
import scripts.eval_nba_totals_sos_oos as sos  # noqa: E402
from config.settings import settings  # noqa: E402
from engine.fair_line import NBA_INJURY_TOTAL_DEF_WEIGHT, NBA_INJURY_TOTAL_OFF_WEIGHT  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nba_injury_split_preopen_oos_results.json"
ORIG_JSON = _ROOT / "validation" / "nba_injury_split_oos_results.json"
PREOPEN_HOURS = 18.0
SENSITIVITY_HOURS = 24.0
MIN_TEST_GAMES = 1000
MIN_TEST_GAMES_PER_SEASON = 300
MIN_CLV_BETS = 100

PROD = "pinned"  # PROD_V5_SPLIT_060_000 (exact production fair total, see eval_nba_injury_split_oos.py)
LEGACY = "base"  # LEGACY_SINGLE_040 (single centered 0.40 drag, bit-identical to the pre-split production)
ARM_NAMES = {PROD: "PROD_V5_SPLIT_060_000", LEGACY: "LEGACY_SINGLE_040", "nested_split": "NESTED_SPLIT", "nested_ctl": "NESTED_CTL"}
CLOSE_METRICS = ("mae_vs_close", "mae_vs_final", "over_brier", "over_log_loss", "mae_1h_vs_final_1h")

_REPLAY_CACHE: dict[str, Any] = {}
_PARITY: dict[str, Any] = {}


def _cached_replay_ratings() -> Any:
    """The SOS rating replay does not depend on injuries: compute it once per process."""
    if "r" not in _REPLAY_CACHE:
        _REPLAY_CACHE["r"] = _ORIG_REPLAY()
    return _REPLAY_CACHE["r"]


_ORIG_REPLAY = sos._replay_ratings
_ORIG_CAPTURE = sos._capture_production


def _capture_with_parity() -> Any:
    recs, calls, parity = _ORIG_CAPTURE()
    _PARITY["last"] = parity
    return recs, calls, parity


def _split_rows(cutoff_h: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    le.INJURY_CUTOFF_HOURS_BEFORE_TIP = cutoff_h
    split.ROWS_HOOK = lambda rows: rows
    sos._replay_ratings = _cached_replay_ratings  # type: ignore[assignment]
    sos._capture_production = _capture_with_parity  # type: ignore[assignment]
    try:
        rows = split.run_audit(write_json=False)
    finally:
        split.ROWS_HOOK = None
        le.INJURY_CUTOFF_HOURS_BEFORE_TIP = 0.0
        sos._replay_ratings = _ORIG_REPLAY  # type: ignore[assignment]
        sos._capture_production = _ORIG_CAPTURE  # type: ignore[assignment]
    return rows, dict(_PARITY["last"])


def _sos_rows(cutoff_h: float) -> tuple[list[dict[str, Any]], str]:
    le.INJURY_CUTOFF_HOURS_BEFORE_TIP = cutoff_h
    sos.ROWS_HOOK = lambda rows, key: (rows, key)
    sos._replay_ratings = _cached_replay_ratings  # type: ignore[assignment]
    try:
        out = sos.run_audit(write_json=False)
    finally:
        sos.ROWS_HOOK = None
        le.INJURY_CUTOFF_HOURS_BEFORE_TIP = 0.0
        sos._replay_ratings = _ORIG_REPLAY  # type: ignore[assignment]
    return out


def _key(r: dict[str, Any]) -> tuple[str, str, str]:
    return (r["date"], r["home_team"], r["away_team"])


def _nested(rows_pc: list[dict[str, Any]], others: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Exact replica of eval_nba_injury_split_oos.py nested selection (preclose training rows, MAE vs close)."""
    import numpy as np

    seasons = [lbl for _, lbl in split.SEASONS]
    by_season = {s: [x for x in rows_pc if x["season"] == s] for s in seasons}
    split_keys = [f"split|w_off={wo:.2f}|w_def={wd:+.2f}" for wo in split.W_OFF_GRID for wd in split.W_DEF_GRID]
    ctl_keys = [f"ctl|w={w:.2f}" for w in split.W_CTL_GRID]

    def _mae(rs: list[dict[str, Any]], k: str) -> float:
        return float(np.mean([abs(x[k] - x["close"]) for x in rs]))

    def _sel(train: list[dict[str, Any]], pool: list[str]) -> str:
        return min(pool, key=lambda k: (round(_mae(train, k), 6), k))

    idx = [{_key(x): x for x in o} for o in others]
    folds = []
    for i, s in enumerate(seasons[1:], start=1):
        train = [x for ss in seasons[:i] for x in by_season[ss]]
        k_s, k_c = _sel(train, split_keys), _sel(train, ctl_keys)
        for x in by_season[s]:
            x["nested_split"], x["nested_ctl"] = x[k_s], x[k_c]
            for ix in idx:
                y = ix[_key(x)]
                y["nested_split"], y["nested_ctl"] = y[k_s], y[k_c]
        folds.append({"test_season": s, "selected_split": k_s, "selected_ctl": k_c})
    return folds


def _cmp(rows_pc: list[dict[str, Any]], rows_po: list[dict[str, Any]], kc: str, kb: str) -> dict[str, Any]:
    blk = sos._paired_block(rows_pc, kc, kb)
    out = {m: blk[m] for m in CLOSE_METRICS}
    out["n"] = blk["n"]
    out["clv_at_open_preopen"] = sos._clv_delta_ci(rows_po, kc, kb)
    out["clv_at_open_preclose_leaky"] = blk["clv_at_open"]
    return out


def run(write_json: bool = True) -> dict[str, Any]:
    seasons = [lbl for _, lbl in split.SEASONS]
    rows_pc, par_pc = _split_rows(0.0)
    rows_po, par_po = _split_rows(PREOPEN_HOURS)
    rows_24, par_24 = _split_rows(SENSITIVITY_HOURS)
    fail: list[str] = []

    # ---- alignment: identical games in every replay ------------------------------------------------------------
    keys_pc = [_key(x) for x in rows_pc]
    for name, rs in (("preopen", rows_po), ("preopen24", rows_24)):
        if sorted(keys_pc) != sorted(_key(x) for x in rs):
            fail.append(f"{name} replay games differ from preclose")
        mism = sum(
            1
            for a, b in zip(sorted(rows_pc, key=_key), sorted(rs, key=_key))
            if (a["close"], a["final"], a["open"], a["oc_close"]) != (b["close"], b["final"], b["open"], b["oc_close"])
        )
        if mism:
            fail.append(f"{name}: {mism} games with different close/final/open")
    folds = _nested(rows_pc, [rows_po, rows_24])

    test_pc = [x for x in rows_pc if x["season"] in seasons[1:]]
    test_po = [x for x in rows_po if x["season"] in seasons[1:]]
    test_24 = [x for x in rows_24 if x["season"] in seasons[1:]]

    # ---- parity 1: cutoff 0 reproduces the shipped artifact exactly -------------------------------------------
    orig = json.loads(ORIG_JSON.read_text())
    rep = sos._paired_block(test_pc, "nested_split", LEGACY)
    o_p = orig["nested_pooled_split_vs_production"]
    parity_artifact = {
        "n_games": [len(rows_pc), orig["n_games"]],
        "n_test_games": [len(test_pc), orig["n_test_games"]],
        "folds": [[f["selected_split"], f["selected_ctl"]] for f in folds],
        "folds_artifact": [[f["selected_split"], f["selected_ctl"]] for f in orig["folds"]],
        "pooled_deltas_max_abs_diff": max(abs(rep[m]["delta"] - o_p[m]["delta"]) for m in CLOSE_METRICS),
        "clv_delta": [rep["clv_at_open"].get("delta_clv_pts"), o_p["clv_at_open"].get("delta_clv_pts")],
    }
    ok_art = (
        parity_artifact["n_games"][0] == parity_artifact["n_games"][1]
        and parity_artifact["n_test_games"][0] == parity_artifact["n_test_games"][1]
        and parity_artifact["folds"] == parity_artifact["folds_artifact"]
        and parity_artifact["pooled_deltas_max_abs_diff"] < 1e-9
        and parity_artifact["clv_delta"][0] == parity_artifact["clv_delta"][1]
    )
    parity_artifact["passes"] = ok_art
    if not ok_art:
        fail.append("cutoff-0 replay does not reproduce validation/nba_injury_split_oos_results.json")

    # ---- parity 2: preopen replay vs production engine (asserted inside the replays; must have checked rows) ---
    for name, par in (("preclose", par_pc), ("preopen", par_po), ("preopen24", par_24)):
        if int(par.get("games_checked", 0)) < 1 or par.get("total_max_abs_diff", 1.0) != 0.0 or par.get("spread_max_abs_diff", 1.0) != 0.0:
            fail.append(f"{name}: production replay parity not verified ({par})")
    n_inj_po = sum(1 for x in rows_po if x["inj_tot"] > 0.0)
    if n_inj_po < 1:
        fail.append("preopen replay has 0 games with injuries")

    # ---- minimums -------------------------------------------------------------------------------------------------
    if len(test_pc) < MIN_TEST_GAMES:
        fail.append(f"n_test {len(test_pc)} < {MIN_TEST_GAMES}")
    for s in seasons[1:]:
        n_s = sum(1 for x in test_pc if x["season"] == s)
        if n_s < MIN_TEST_GAMES_PER_SEASON:
            fail.append(f"{s}: {n_s} test games < {MIN_TEST_GAMES_PER_SEASON}")

    # ---- comparisons ----------------------------------------------------------------------------------------------
    pairs = {
        "nested_split_vs_legacy": ("nested_split", LEGACY),
        "nested_ctl_vs_legacy": ("nested_ctl", LEGACY),
        "nested_split_vs_nested_ctl": ("nested_split", "nested_ctl"),
        "prod_vs_legacy": (PROD, LEGACY),
    }
    comps = {n: _cmp(test_pc, test_po, a, b) for n, (a, b) in pairs.items()}
    per_season = {
        s: _cmp([x for x in test_pc if x["season"] == s], [x for x in test_po if x["season"] == s], "nested_split", LEGACY)
        for s in seasons[1:]
    }
    for n, c in comps.items():
        for m in CLOSE_METRICS:
            if c[m].get("n", c["n"]) == 0:
                fail.append(f"{n}.{m}: n = 0")
        clv = c["clv_at_open_preopen"]
        if min(clv.get("n_bets_cand", 0), clv.get("n_bets_base", 0)) < MIN_CLV_BETS:
            fail.append(f"{n}: preopen CLV bets < {MIN_CLV_BETS} ({clv.get('n_bets_cand')}, {clv.get('n_bets_base')})")

    # ---- gate (pre-registered, same rule as the original audit) ---------------------------------------------------
    main = comps["nested_split_vs_legacy"]
    vs_ctl = comps["nested_split_vs_nested_ctl"]
    gains = [m for m in ("mae_vs_close", "mae_vs_final", "over_brier") if main[m]["ci_95"][1] < 0.0]
    clv = main["clv_at_open_preopen"]
    if clv.get("ci_95") and clv["ci_95"][0] > 0.0:
        gains.append("clv_at_open_preopen")

    def _season_ok(m: str) -> bool:
        if m == "clv_at_open_preopen":
            return all(per_season[s][m].get("delta_clv_pts", -1.0) >= 0.0 for s in seasons[1:])
        return all(per_season[s][m]["delta"] <= 0.0 for s in seasons[1:])

    def _beats_ctl(m: str) -> bool:
        if m == "clv_at_open_preopen":
            ci = vs_ctl[m].get("ci_95")
            return bool(ci and ci[0] > 0.0)
        return vs_ctl[m]["ci_95"][1] < 0.0

    def _worse(c: dict[str, Any]) -> list[str]:
        w = [m for m in CLOSE_METRICS if c[m]["ci_95"][0] > 0.0]
        ci = c["clv_at_open_preopen"].get("ci_95")
        if ci and ci[1] < 0.0:
            w.append("clv_at_open_preopen")
        return w

    passing = [m for m in gains if _season_ok(m) and _beats_ctl(m)]
    worse = _worse(main)
    prod_worse = _worse(comps["prod_vs_legacy"])
    notes = []
    if not gains:
        notes.append("(a) no significant nested gain vs LEGACY_SINGLE_040 on MAE close/final, Brier or preopen CLV")
    for m in gains:
        if not _season_ok(m):
            notes.append(f"(b) {m}: not better in both test seasons")
        if not _beats_ctl(m):
            notes.append(f"(b) {m}: NESTED_SPLIT does not significantly beat NESTED_CTL")
    if worse:
        notes.append(f"(c) NESTED_SPLIT significantly worse: {worse}")
    if prod_worse:
        notes.append(f"(d) PROD_V5_SPLIT_060_000 significantly worse than legacy: {prod_worse}")
    if fail:
        decision = "FAIL_PRECONDITIONS"
    elif passing and not worse and not prod_worse:
        decision = "KEEP_SPLIT"
    else:
        decision = "REJECTED_RECOMMEND_REVERT_TO_LEGACY_0.40"

    # ---- report-only ---------------------------------------------------------------------------------------------
    leak = {}
    for arm in (PROD, LEGACY, "nested_split", "nested_ctl"):
        b_pc = sos._clv_bets(test_pc, arm)
        b_po = sos._clv_bets(test_po, arm)
        b_24 = sos._clv_bets(test_24, arm)
        leak[ARM_NAMES[arm]] = {
            "preclose_leaky": {"n": len(b_pc), "clv_pts": round(sum(v for _, v, _ in b_pc) / max(1, len(b_pc)), 4)},
            "preopen_18h": {"n": len(b_po), "clv_pts": round(sum(v for _, v, _ in b_po) / max(1, len(b_po)), 4)},
            "preopen_24h": {"n": len(b_24), "clv_pts": round(sum(v for _, v, _ in b_24) / max(1, len(b_24)), 4)},
        }
    sens_24 = {n: sos._clv_delta_ci(test_24, a, b) for n, (a, b) in pairs.items()}
    coverage = {
        lbl: {
            "games_with_injuries_preclose": sum(1 for x in rs if x["inj_tot"] > 0.0),
            "mean_inj_tot": round(sum(x["inj_tot"] for x in rs) / len(rs), 4),
            "n": len(rs),
        }
        for lbl, rs in (("preclose", rows_pc), ("preopen_18h", rows_po), ("preopen_24h", rows_24))
    }

    # SOS CLV re-expressed (production SOS vs pre-SOS byteam, both with the legacy single drag as in that audit)
    sos_out = {}
    for lbl, h in (("preclose_leaky", 0.0), ("preopen_18h", PREOPEN_HOURS)):
        srows, pkey = _sos_rows(h)
        st = [x for x in srows if x["season"] in seasons[1:]]
        sos_out[lbl] = sos._clv_delta_ci(st, pkey, "base")
    sos_out["config"] = pkey
    sos_out["original_artifact"] = json.loads((_ROOT / "validation" / "nba_totals_sos_oos_results.json").read_text())[
        "nested_pooled_sos_vs_production"
    ]["clv_at_open"]

    out: dict[str, Any] = {
        "description": __doc__.strip().splitlines()[0],
        "gate_reference": "validation/gemini_audit_lote1.md section 6 (E-02R), pre-registered before running",
        "arms": ARM_NAMES,
        "cutoffs": {"close_metrics": "report_time < tipoff", "clv": f"report_time <= tipoff - {PREOPEN_HOURS:g}h"},
        "production_weights": {"w_off": NBA_INJURY_TOTAL_OFF_WEIGHT, "w_def": NBA_INJURY_TOTAL_DEF_WEIGHT},
        "clv_threshold_pts": float(settings.nba_total_edge_threshold),
        "parity": {
            "cutoff0_vs_shipped_artifact": parity_artifact,
            "production_replay": {"preclose": par_pc, "preopen_18h": par_po, "preopen_24h": par_24},
            "games_with_injuries_preopen": n_inj_po,
        },
        "n_games": len(rows_pc),
        "n_test_games": len(test_pc),
        "folds": folds,
        "comparisons": comps,
        "per_test_season_nested_split_vs_legacy": per_season,
        "gate": {
            "significant_gains": gains,
            "passing_metrics": passing,
            "nested_split_significantly_worse": worse,
            "prod_significantly_worse_than_legacy": prod_worse,
            "precondition_failures": fail,
        },
        "decision": decision,
        "gate_notes": notes,
        "report_only": {
            "clv_by_arm_leak_magnitude": leak,
            "sensitivity_24h_clv": sens_24,
            "injury_coverage": coverage,
            "sos_clv_reexpressed": sos_out,
        },
    }
    if write_json:
        OUT_JSON.write_text(json.dumps(out, indent=2, default=str) + "\n")
    return out


def _print(out: dict[str, Any]) -> None:
    print("parity", json.dumps(out["parity"]["cutoff0_vs_shipped_artifact"]))
    print("folds", out["folds"])
    for n, c in out["comparisons"].items():
        print(n, "n", c["n"])
        for m in CLOSE_METRICS:
            print(f"  {m}: {c[m]['delta']:+.5f} {c[m]['ci_95']}{' *' if c[m]['significant'] else ''}")
        print("  clv preopen:", c["clv_at_open_preopen"])
        print("  clv preclose (leaky):", c["clv_at_open_preclose_leaky"])
    for s, c in out["per_test_season_nested_split_vs_legacy"].items():
        print(s, c["n"], {m: c[m]["delta"] for m in CLOSE_METRICS}, "clv_po", c["clv_at_open_preopen"].get("delta_clv_pts"))
    print("leak", json.dumps(out["report_only"]["clv_by_arm_leak_magnitude"]))
    print("sens24", json.dumps(out["report_only"]["sensitivity_24h_clv"]))
    print("coverage", out["report_only"]["injury_coverage"])
    print("sos", json.dumps(out["report_only"]["sos_clv_reexpressed"]))
    print("GATE", out["gate"], "->", out["decision"], out["gate_notes"])


if __name__ == "__main__":
    _print(run(write_json=True))
