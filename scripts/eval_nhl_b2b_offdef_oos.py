"""
NHL B2B offense/defense rebalance with the margin held fixed (gate §12.5 of `validation/gemini_audit_lote1.md`,
pre-registered 2026-12-14 before running; supersedes §11 and G3; does not reopen NHL-1).

Production (`engine/fair_line.py:569-574, 632-633, 642-643`): a team on a B2B gets `pen` (0.24 unconfirmed goalie,
0.12 skater-only) as `−1.00·pen` on its own regulation lambda and `+0.35·pen` on the opponent's. Candidates keep
`b_off + b_def = 1.35` (margin `1.35·pen` unchanged) and move only the total `(2·b_def − 1.35)·pen`:
`b_def ∈ {0, 0.175, 0.35 (prod), 0.50, 0.675, 0.85, 1.00, 1.175, 1.35}`, `b_off = 1.35 − b_def`.

Harness: Track 3 production replica (situational 5v5/PP/PK + LIN40_r90 S-1 prior, zero 32d SOS) built by
`scripts/eval_nhl_goalie_fatigue_oos.build_track3_rows_and_ratings` with NO goalie data (pen = 0.24 always),
Action Network 2024-25..2026-27, causal ratings/injuries at lag = 2 (leak-free AN opener horizon, NHL-1); lag = 1 is
sensitivity only. Baseline `PROD_NHL_B2B_v1` = b_def 0.35 with 0.0 parity vs `calculate_nhl_fair_line` on every
row and vs the Track 3 arrays (lag 1). Nested folds: select on 2024-25 → test 2025-26; 2024-26 → test 2026-27.
Selection = min training OVER Log-Loss (pure model exact PMF at the AN closing total, pushes excluded), ties → prod.
Totals trigger = the production fair-only rule (`engine/evaluator.py:418-500`): edge vs the raw opener line
`>= round(0.35 × 1.5, 2)` (= 0.52 in floating point, exactly as production), no adverse move (opener entry),
`compute_total_verdict` (exact PMF, prior 0.60 anchored at the opener no-vig) not SKIP. CLV = E-01
`line_clv_symmetric` (goals) opener → AN close. Game-day bootstrap B = 4,000, seed 7.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.settings import settings  # noqa: E402
from engine.fair_line import (  # noqa: E402
    NHL_MARGIN_SKILL_SCALE,
    NHL_REG_SCALE,
    calculate_nhl_fair_line,
)
from engine.probability import (  # noqa: E402
    OPENING_PRIOR_WEIGHT_BY_SPORT,
    american_to_decimal_profit,
    compute_total_verdict,
    expected_nhl_final_goals,
)
from ingestors.team_names import normalize_team_name  # noqa: E402
from scripts.calibrate_nhl_model import _load_moneypuck_games  # noqa: E402
from scripts.eval_nhl_goalie_fatigue_oos import build_track3_rows_and_ratings  # noqa: E402
from scripts.eval_nhl_lambda_dispersion_oos import nhl_exact_probs  # noqa: E402
from scripts.eval_nhl_preseason_prior_oos import (  # noqa: E402
    AN_NHL_CACHE,
    _ensure_nhl_player_gamelogs,
    _lambdas_and_fair_total,
    build_causal_nhl_injuries,
    build_daily_states,
    eval_track3_situational_b13107b_composition,
)
from scripts.eval_nhl_special_teams_oos import _load_situational  # noqa: E402
from validation.clv_tracker import line_clv_symmetric  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nhl_b2b_offdef_rebalance_oos_results.json"
BASELINE = "PROD_NHL_B2B_v1"
GRID = (0.0, 0.175, 0.35, 0.50, 0.675, 0.85, 1.00, 1.175, 1.35)
PROD_BDEF = 0.35
MARGIN_SUM = 1.35
FOLDS = (((2024,), 2025), ((2024, 2025), 2026))
B = 4000
SEED = 7
MIN_B2B_TEST_GAMES = 300
MIN_B2B_TEST_TRIGGERS = 30
TIER2_EDGE = round(settings.nhl_total_edge_threshold * settings.tier2_edge_multiplier, 2)  # evaluator.py:466
PW = float(OPENING_PRIOR_WEIGHT_BY_SPORT["NHL"])

# metric key -> (direction: +1 if higher is better, -1 if lower is better)
PRIMARY = {"tot_mae_novig_close": -1, "tot_clv_e01": +1}
OUTCOME = {"tot_mae_final": -1, "over_brier": -1, "over_ll": -1}
GUARDS = {"margin_mae_close": -1, "ml_brier": -1, "ml_ll": -1, "pl_brier": -1, "pl_ll": -1,
          "ml_clv_pp": +1, "pl_clv_pp": +1, "tot_clv_e01_b2b": +1}


def lambdas(r: dict[str, Any], b_def: float, rounded: bool = True) -> tuple[float, float, float]:
    """Production `calculate_nhl_fair_line` lambdas with the B2B split as a parameter (b_def = 0.35 → production)."""
    b_off = round(MARGIN_SUM - b_def, 6)
    pen = settings.nhl_b2b_penalty
    hb = pen if r["hb"] else 0.0
    ab = pen if r["ab"] else 0.0
    ho, hd, ao, ad = r["ho"], r["hd"], r["ao"], r["ad"]
    base_tot = (ho + ad + ao + hd) / 2.0
    base_m = NHL_MARGIN_SKILL_SCALE * (((ho - hd) - (ao - ad)) / 2.0)
    hia = settings.nhl_home_ice_advantage
    if b_def == PROD_BDEF:  # literal production expression (fair_line.py:629-648), no float re-association
        exp_h = (base_tot + base_m) / 2.0 + (hia / 2.0) - hb + 0.35 * ab - 0.55 * r["hi"] + 0.45 * r["ai"]
        exp_a = (base_tot - base_m) / 2.0 - (hia / 2.0) - ab + 0.35 * hb - 0.55 * r["ai"] + 0.45 * r["hi"]
    else:
        exp_h = (base_tot + base_m) / 2.0 + (hia / 2.0) - b_off * hb + b_def * ab - 0.55 * r["hi"] + 0.45 * r["ai"]
        exp_a = (base_tot - base_m) / 2.0 - (hia / 2.0) - b_off * ab + b_def * hb - 0.55 * r["ai"] + 0.45 * r["hi"]
    if not rounded:
        return exp_h * NHL_REG_SCALE, exp_a * NHL_REG_SCALE, float("nan")
    lh = round(max(1.35, min(5.20, exp_h * NHL_REG_SCALE)), 3)
    la = round(max(1.35, min(5.20, exp_a * NHL_REG_SCALE)), 3)
    ft = round(max(4.5, expected_nhl_final_goals(lh, la)), 2)
    return lh, la, ft


def _ll(p: float, y: float) -> float:
    p = min(1.0 - 1e-6, max(1e-6, p))
    return -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))


def totals_trigger(r: dict[str, Any], lh: float, la: float, ft: float) -> str | None:
    """Production fair-only tier-2 totals rule at the AN opener (evaluator.py:418-500)."""
    to = r["to"]
    if to is None or r["tovo"] is None:
        return None
    line = float(to[0])
    over_edge = round(ft - line, 2)
    under_edge = round(line - ft, 2)
    side, edge = ("over", over_edge) if over_edge >= under_edge else ("under", under_edge)
    if not (edge >= settings.nhl_total_edge_threshold and edge >= TIER2_EDGE):
        return None
    pm = compute_total_verdict(
        sport="NHL", fair_total=ft, market_total=line, side=side, side_odds=float(to[1] if side == "over" else to[2]),
        tier=2, fair_edge_ok=True, opening_total=line, injury_shock=False,
        any_team_injured=bool(r["hi"] >= 0.22 or r["ai"] >= 0.22), rlm_detected=False, sharp_money_detected=False,
        lambda_home=lh, lambda_away=la, opening_total_over_prob=r["tovo"],
    )
    return None if pm.verdict == "SKIP" else side


def per_game(r: dict[str, Any], b_def: float) -> dict[str, float]:
    lh, la, ft = lambdas(r, b_def)
    ah, aa = r["ah"], r["aa"]
    act = float(ah + aa)
    o: dict[str, float] = {"lh": lh, "la": la, "ft": ft, "margin": lh - la}
    # P1 / outcome
    o["tot_mae_novig_close"], o["tot_mae_novig_close_m"] = (abs(ft - r["true_ct"]), 1.0) if r.get("true_ct") is not None else (0.0, 0.0)
    o["tot_mae_final"], o["tot_mae_final_m"] = abs(ft - act), 1.0
    tc = r.get("tc")
    o["over_brier"] = o["over_ll"] = o["over_m"] = 0.0
    if tc is not None and act != float(tc[0]):
        _, _, pov, pun = nhl_exact_probs(lh, la, -1.5, float(tc[0]))
        p = pov / max(1e-12, pov + pun)
        y = 1.0 if act > float(tc[0]) else 0.0
        o["over_brier"], o["over_ll"], o["over_m"] = (p - y) ** 2, _ll(p, y), 1.0
    # Guards: margin, pure ML / PL (home −1.5) calibration
    o["margin_mae_close"], o["margin_mae_close_m"] = (abs((lh - la) - r["cm_ex"]), 1.0) if r.get("cm_ex") is not None else (0.0, 0.0)
    ph, ppl, _, _ = nhl_exact_probs(lh, la, -1.5, 6.0)
    yh = 1.0 if ah > aa else 0.0
    ypl = 1.0 if ah - aa >= 2 else 0.0
    o["ml_brier"], o["ml_ll"], o["ml_m"] = (ph - yh) ** 2, _ll(ph, yh), 1.0
    o["pl_brier"], o["pl_ll"], o["pl_m"] = (ppl - ypl) ** 2, _ll(ppl, ypl), 1.0
    # ML / PL CLV in pp (Track 3 rule, eval_nhl_preseason_prior_oos.py:1349-1400)
    s0 = lh + la
    o["ml_clv_pp"] = o["ml_clv_pp_m"] = o["pl_clv_pp"] = o["pl_clv_pp_m"] = 0.0
    mho, mhc = r.get("mho"), r.get("mhc")
    if mho is not None:
        om = ((mho - 50.0) / 100.0) / 0.165
        bm = (1.0 - PW) * (lh - la) + PW * om
        lhm, lam = (s0 + bm) / 2.0, (s0 - bm) / 2.0
        if r.get("ors") is not None and PW > 0.0:
            sc = ((1.0 - PW) * s0 + PW * r["ors"]) / s0
            lhm *= sc
            lam *= sc
        p_h, _, _, _ = nhl_exact_probs(max(1.2, min(5.5, lhm)), max(1.2, min(5.5, lam)), -1.5, 6.0)
        hp, ap = p_h * 100.0, (1.0 - p_h) * 100.0
        he, ae = hp - mho, ap - (100.0 - mho)
        vh = he >= ae
        vp = (hp if vh else ap) / 100.0
        vb = american_to_decimal_profit(float(r["mlo"][0] if vh else r["mlo"][1]))
        if max(he, ae) >= settings.ml_edge_prob_threshold and (vp * vb - (1.0 - vp)) > 0.0 and mhc is not None:
            o["ml_clv_pp"], o["ml_clv_pp_m"] = ((mhc - mho) if vh else (mho - mhc)), 1.0
        spo, spc = r.get("spo"), r.get("spc")
        if spo is not None:
            pho, phc = r["pho"], r.get("phc")
            _, ppl2, _, _ = nhl_exact_probs(max(1.2, min(5.5, (s0 + bm) / 2.0)), max(1.2, min(5.5, (s0 - bm) / 2.0)), float(spo[0]), 6.0)
            hc, ac = ppl2 * 100.0, (1.0 - ppl2) * 100.0
            he2, ae2 = hc - pho, ac - (100.0 - pho)
            vh2 = he2 >= ae2
            vc = (hc if vh2 else ac) / 100.0
            vb2 = american_to_decimal_profit(float(spo[1] if vh2 else spo[3]))
            if (max(he2, ae2) >= settings.nhl_puckline_edge_prob_threshold and (vc * vb2 - (1.0 - vc)) > 0.0
                    and spc is not None and phc is not None and abs(float(spc[0]) - float(spo[0])) < 1e-6):
                o["pl_clv_pp"], o["pl_clv_pp_m"] = ((phc - pho) if vh2 else (pho - phc)), 1.0
    # P2: totals CLV E-01 for the production trigger
    o["tot_clv_e01"] = o["tot_clv_e01_m"] = o["tot_clv_e01_b2b"] = o["tot_clv_e01_b2b_m"] = 0.0
    o["trig"] = o["trig_over"] = 0.0
    side = totals_trigger(r, lh, la, ft)
    if side is not None:
        o["trig"], o["trig_over"] = 1.0, 1.0 if side == "over" else 0.0
        to = r["to"]
        if tc is not None:
            so, oo = (to[1], to[2]) if side == "over" else (to[2], to[1])
            sc_, oc_ = (tc[1], tc[2]) if side == "over" else (tc[2], tc[1])
            clv = line_clv_symmetric(float(to[0]), so, oo, float(tc[0]), sc_, oc_, sport="NHL", is_total=True,
                                     is_over=(side == "over"))[1]
            o["tot_clv_e01"], o["tot_clv_e01_m"] = clv, 1.0
            if r["hb"] or r["ab"]:
                o["tot_clv_e01_b2b"], o["tot_clv_e01_b2b_m"] = clv, 1.0
    return o


METRICS = list(PRIMARY) + list(OUTCOME) + list(GUARDS)


def _mask_key(k: str) -> str:
    return {"over_brier": "over_m", "over_ll": "over_m", "ml_brier": "ml_m", "ml_ll": "ml_m",
            "pl_brier": "pl_m", "pl_ll": "pl_m"}.get(k, f"{k}_m")


def evaluate(rows: list[dict[str, Any]], b_def: float) -> dict[str, np.ndarray]:
    per = [per_game(r, b_def) for r in rows]
    return {k: np.array([p[k] for p in per], dtype=np.float64) for k in per[0]}


def _boot_delta(c: dict[str, np.ndarray], b: dict[str, np.ndarray], key: str, idx: np.ndarray, days: np.ndarray,
                rng: np.random.Generator) -> dict[str, Any]:
    mk = _mask_key(key)
    vc, mc, vb, mb = c[key][idx], c[mk][idx], b[key][idx], b[mk][idx]
    if mc.sum() == 0 or mb.sum() == 0:
        return {"n_cand": int(mc.sum()), "n_base": int(mb.sum()), "delta": None, "ci95": None}
    d = days[idx]
    ud, inv = np.unique(d, return_inverse=True)
    sums = [np.bincount(inv, weights=x, minlength=len(ud)) for x in (vc * mc, mc, vb * mb, mb)]
    delta = sums[0].sum() / sums[1].sum() - sums[2].sum() / sums[3].sum()
    reps = np.empty(B)
    for i in range(B):
        w = np.bincount(rng.integers(0, len(ud), len(ud)), minlength=len(ud))
        a0, a1, a2, a3 = (float(w @ s) for s in sums)
        reps[i] = (a0 / a1 if a1 > 0 else np.nan) - (a2 / a3 if a3 > 0 else np.nan)
    reps = reps[~np.isnan(reps)]
    return {"n_cand": int(mc.sum()), "n_base": int(mb.sum()), "base_mean": round(sums[2].sum() / sums[3].sum(), 5),
            "cand_mean": round(sums[0].sum() / sums[1].sum(), 5), "delta": round(float(delta), 5),
            "ci95": [round(float(np.percentile(reps, 2.5)), 5), round(float(np.percentile(reps, 97.5)), 5)]}


def _sig(res: dict[str, Any], direction: int) -> str:
    if res["ci95"] is None:
        return "n/a"
    lo, hi = res["ci95"]
    if direction < 0:
        return "better" if hi < 0 else ("worse" if lo > 0 else "ns")
    return "better" if lo > 0 else ("worse" if hi < 0 else "ns")


def parity(rows: list[dict[str, Any]], base: dict[str, np.ndarray]) -> dict[str, Any]:
    max_lam = max_ft = max_m = max_h = 0.0
    for i, r in enumerate(rows):
        fair = calculate_nhl_fair_line(
            {"team": r["home_team"], "off_metric": r["ho_raw"], "def_metric": r["hd_raw"], "rest_days": 0 if r["hb"] else 1},
            {"team": r["away_team"], "off_metric": r["ao_raw"], "def_metric": r["ad_raw"], "rest_days": 0 if r["ab"] else 1},
            home_injury_impact=r["hi"], away_injury_impact=r["ai"], league_avg_goals=r["lg"],
        )
        max_lam = max(max_lam, abs(base["lh"][i] - fair.components["lambda_home"]), abs(base["la"][i] - fair.components["lambda_away"]))
        max_ft = max(max_ft, abs(base["ft"][i] - float(fair.fair_total)))
        max_m = max(max_m, abs(base["margin"][i] - (fair.components["lambda_home"] - fair.components["lambda_away"])))
        lh0, la0, ft0 = _lambdas_and_fair_total(r["ho_raw"], r["hd_raw"], r["ao_raw"], r["ad_raw"], r["lg"], r["hb"], r["ab"], r["hi"], r["ai"])
        max_h = max(max_h, abs(lh0 - base["lh"][i]), abs(la0 - base["la"][i]), abs(ft0 - base["ft"][i]))
    return {"n_rows_checked": len(rows), "max_abs_diff_lambda_vs_calculate_nhl_fair_line": max_lam,
            "max_abs_diff_fair_total_vs_calculate_nhl_fair_line": max_ft, "max_abs_diff_margin_vs_calculate_nhl_fair_line": max_m,
            "max_abs_diff_vs_track3_lambdas_and_fair_total": max_h}


def track3_parity(rows_l1: list[dict[str, Any]], an_lookup: dict, inj_l1: dict, df_home) -> dict[str, Any]:  # type: ignore[no-untyped-def]
    """Lag-1 rows reproduce `eval_track3_situational_b13107b_composition` (the harness all NHL gates use)."""
    import polars as pl
    days, _ = build_daily_states(df_home.filter(pl.col("season") >= 2023), lag_days=1, compute_full_sos=False)
    box: dict[str, Any] = {}
    eval_track3_situational_b13107b_composition(days, an_lookup, inj_l1, arrays_out=box)
    ref = box["production"]
    assert ref["n"] == len(rows_l1), (ref["n"], len(rows_l1))
    ev = evaluate(rows_l1, PROD_BDEF)
    act = np.array([float(r["ah"] + r["aa"]) for r in rows_l1])
    d_final = float(np.abs(ref["mae_final"] - np.abs(ev["ft"] - act)).max())
    d_br = float(np.abs(ref["pure_br"] - ev["ml_brier"]).max())
    return {"n_rows": len(rows_l1), "max_abs_diff_mae_final": d_final, "max_abs_diff_pure_ml_brier": d_br}


def run_lag(rows: list[dict[str, Any]], rng: np.random.Generator) -> dict[str, Any]:
    seasons = np.array([r["season"] for r in rows])
    days = np.array([r["date"] for r in rows])
    b2b = np.array([1 if (r["hb"] or r["ab"]) else 0 for r in rows])
    evs = {bd: evaluate(rows, bd) for bd in GRID}
    base = evs[PROD_BDEF]
    # Margin invariant: unrounded lambdas identical margin for every arm (production rounds each lambda to 3 decimals)
    unr = {bd: np.array([lambdas(r, bd, rounded=False)[0] - lambdas(r, bd, rounded=False)[1] for r in rows]) for bd in GRID}
    clamp = np.array([any(not (1.35 < v < 5.20) for bd in GRID for v in lambdas(r, bd, rounded=False)[:2]) for r in rows])
    margin_inv = {
        "max_abs_dmargin_unrounded_all_arms": float(max(np.abs(unr[bd] - unr[PROD_BDEF]).max() for bd in GRID)),
        "max_abs_dmargin_rounded_all_arms_no_clamp": float(max(np.abs(evs[bd]["margin"] - base["margin"])[~clamp].max() for bd in GRID)),
        "n_rows_touching_lambda_clamp": int(clamp.sum()),
    }
    folds = []
    test_idx_all: list[np.ndarray] = []
    sel_per_row = np.full(len(rows), np.nan)
    for train_s, test_s in FOLDS:
        tr = np.isin(seasons, train_s)
        te = seasons == test_s
        train_ll = {}
        for bd in GRID:
            m = evs[bd]["over_m"][tr]
            train_ll[bd] = float((evs[bd]["over_ll"][tr] * m).sum() / m.sum())
        best = min(GRID, key=lambda bd: (round(train_ll[bd], 12), 0 if bd == PROD_BDEF else 1))
        folds.append({"train_seasons": list(train_s), "test_season": test_s, "selected_b_def": best,
                      "train_over_ll": {f"{k:.3f}": round(v, 6) for k, v in train_ll.items()},
                      "n_test": int(te.sum()), "n_test_b2b": int((te & (b2b == 1)).sum())})
        test_idx_all.append(np.where(te)[0])
        sel_per_row[te] = best
    test_idx = np.concatenate(test_idx_all)
    # Nested candidate = each test row evaluated with its fold's selection
    cand = {k: base[k].copy() for k in base}
    for bd in GRID:
        m = sel_per_row == bd
        for k in cand:
            cand[k][m] = evs[bd][k][m]
    nested: dict[str, Any] = {}
    for key in METRICS:
        nested[key] = _boot_delta(cand, base, key, test_idx, days, rng)
    per_season = {}
    for _, test_s in FOLDS:
        idx = np.where(seasons == test_s)[0]
        per_season[str(test_s)] = {key: _boot_delta(cand, base, key, idx, days, rng) for key in PRIMARY}
    fixed = {}
    for bd in GRID:
        if bd == PROD_BDEF:
            continue
        fixed[f"{bd:.3f}"] = {key: {kk: vv for kk, vv in _boot_delta(evs[bd], base, key, test_idx, days, rng).items() if kk in ("delta", "ci95")}
                              for key in ("tot_mae_novig_close", "tot_mae_final", "over_ll", "tot_clv_e01")}
    trig = {}
    for lab, ev in (("baseline", base), ("nested_candidate", cand)):
        t = ev["trig"][test_idx] > 0
        trig[lab] = {"n_triggers": int(t.sum()), "pct_over": round(100.0 * ev["trig_over"][test_idx][t].mean(), 1) if t.any() else None,
                     "n_b2b_triggers": int((t & (b2b[test_idx] == 1)).sum())}
    return {"margin_invariant": margin_inv, "folds": folds, "nested_vs_baseline": nested,
            "per_test_season_primary": per_season, "fixed_arms_vs_baseline_informative": fixed,
            "triggers_descriptive": trig, "n_test": int(len(test_idx)), "n_test_b2b": int((b2b[test_idx] == 1).sum())}


def decide(res: dict[str, Any], par: dict[str, Any]) -> dict[str, Any]:
    l2 = res
    reasons: list[str] = []
    if par["n_rows_checked"] == 0 or any(v != 0.0 for k, v in par.items() if k.startswith("max_abs")):
        return {"decision": "FAIL", "reasons": ["parity != 0.0 or 0 rows"]}
    nv = l2["nested_vs_baseline"]
    if any((nv[k]["n_cand"] == 0 or nv[k]["n_base"] == 0) for k in nv):
        return {"decision": "FAIL", "reasons": ["a metric has n = 0"]}
    if l2["n_test_b2b"] < MIN_B2B_TEST_GAMES:
        return {"decision": "INCONCLUSIVE", "reasons": [f"n_test_b2b {l2['n_test_b2b']} < {MIN_B2B_TEST_GAMES}"]}
    if l2["triggers_descriptive"]["baseline"]["n_b2b_triggers"] < MIN_B2B_TEST_TRIGGERS:
        return {"decision": "INCONCLUSIVE", "reasons": ["fewer than 30 B2B test triggers in the baseline"]}
    sel = [f["selected_b_def"] for f in l2["folds"]]
    if any(s == PROD_BDEF for s in sel):
        reasons.append(f"a fold selected production b_def 0.35 (selections {sel})")
    if len(set(sel)) > 1:
        reasons.append(f"folds disagree (selections {sel})")
    passed_primary = [k for k, dirn in PRIMARY.items() if _sig(nv[k], dirn) == "better"]
    if not passed_primary:
        reasons.append("no primary metric significantly better (95% CI)")
    for k, dirn in OUTCOME.items():
        dl = nv[k]["delta"]
        if dl is not None and dl * dirn < 0:
            reasons.append(f"outcome metric {k} point estimate worse ({dl})")
        if _sig(nv[k], dirn) == "worse":
            reasons.append(f"outcome metric {k} significantly worse")
    for k, dirn in GUARDS.items():
        if _sig(nv[k], dirn) == "worse":
            reasons.append(f"guard {k} significantly worse")
    for k in passed_primary:
        for s, blk in l2["per_test_season_primary"].items():
            dl = blk[k]["delta"]
            if dl is not None and dl * PRIMARY[k] < 0:
                reasons.append(f"primary {k} against the change in test season {s} ({dl})")
    return {"decision": "IMPLEMENT" if not reasons else "REJECTED", "reasons": reasons, "selections": sel,
            "primary_passed": passed_primary}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    args = ap.parse_args()
    t0 = time.time()
    df_home = _load_moneypuck_games(min_season=2020)
    sit_df = _load_situational(min_season=2020)
    s_df, g_df = _ensure_nhl_player_gamelogs()
    an_raw = json.loads(AN_NHL_CACHE.read_text(encoding="utf-8"))
    an_games = an_raw.get("games", an_raw) if isinstance(an_raw, dict) else an_raw
    an_lookup = {(str(r["date"]), normalize_team_name("NHL", str(r["home_team"])), normalize_team_name("NHL", str(r["away_team"]))): r
                 for r in an_games}
    inj = {lag: build_causal_nhl_injuries(s_df, g_df, lag_days=lag)[0] for lag in (1, 2)}
    rows = {lag: build_track3_rows_and_ratings(df_home, sit_df, an_lookup, inj[lag], {}, lag_days=lag, min_season=2024,
                                               require_an=True)[0] for lag in (1, 2)}
    print({lag: len(v) for lag, v in rows.items()}, f"{time.time() - t0:.0f}s", flush=True)
    t3 = track3_parity(rows[1], an_lookup, inj[1], df_home)
    print("track3 parity", t3, flush=True)
    out: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gate": "validation/gemini_audit_lote1.md §12.5 (pre-registered 2026-12-14, before running)",
        "baseline": BASELINE, "grid_b_def": list(GRID), "b_off": "1.35 - b_def", "pen_harness": settings.nhl_b2b_penalty,
        "tier2_edge_threshold_production": TIER2_EDGE, "folds": [{"train": list(a), "test": b} for a, b in FOLDS],
        "selection": "min training OVER log-loss (pure exact PMF at AN close total, pushes excluded), ties -> production",
        "bootstrap": {"unit": "game-day", "B": B, "seed": SEED}, "track3_parity_lag1": t3,
    }
    for lag in (2, 1):
        rng = np.random.default_rng(SEED)
        base = evaluate(rows[lag], PROD_BDEF)
        par = parity(rows[lag], base)
        print(f"lag {lag} parity", par, flush=True)
        res = run_lag(rows[lag], rng)
        res["parity_vs_production"] = par
        res["decision"] = decide(res, par)
        out[f"lag{lag}" + ("_primary" if lag == 2 else "_sensitivity")] = res
        print(f"lag {lag}", json.dumps(res["folds"]), json.dumps(res["decision"]), f"{time.time() - t0:.0f}s", flush=True)
    assert out["track3_parity_lag1"]["max_abs_diff_mae_final"] == 0.0 and out["track3_parity_lag1"]["max_abs_diff_pure_ml_brier"] == 0.0
    dec = dict(out["lag2_primary"]["decision"])
    if dec["decision"] == "IMPLEMENT" and out["lag1_sensitivity"]["decision"]["decision"] != "IMPLEMENT":
        dec["note_lag1"] = "lag 1 sensitivity does not pass (informative; lag 2 decides)"
    out["decision"] = dec
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print("DECISION", json.dumps(dec), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
