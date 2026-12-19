"""Unit tests for the pre-registered NBA fine-fatigue gate harness (scripts/eval_nba_fatigue_fine_oos.py)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

import scripts.eval_nba_fatigue_fine_oos as g

TIP = datetime(2026, 1, 10, 0, 30, tzinfo=UTC)


def _tg(gap_h: float | None = 23.5, end_h_before_tip: float = 21.0, starter_min: float = 170.0, n_ot: int | None = 1,
        n_null: int = 0, g4: int = 2) -> dict:
    return {
        "gap_h": gap_h,
        "prev_end_est": TIP - timedelta(hours=end_h_before_tip),
        "prev_starter_min": starter_min,
        "prev_n_ot": n_ot,
        "prev_n_null_min": n_null,
        "games_in_4d": g4,
    }


def test_b2b_known_at_cutoff_uses_minutes_and_overtime():
    fx = g.fatigue_features(_tg(), TIP - timedelta(hours=18))
    assert fx == {"x_min": 2.0, "x_ot": 1.0, "x_34": 0.0}


def test_previous_game_not_finished_by_cutoff_counts_as_no_fatigue():
    fx = g.fatigue_features(_tg(end_h_before_tip=17.0), TIP - timedelta(hours=18))
    assert fx["x_min"] == 0.0 and fx["x_ot"] == 0.0
    assert g.fatigue_features(_tg(end_h_before_tip=17.0), TIP)["x_min"] == 2.0


def test_no_b2b_and_missing_minutes():
    assert g.fatigue_features(_tg(gap_h=48.0), TIP)["x_min"] == 0.0
    assert g.fatigue_features(_tg(gap_h=None), TIP)["x_ot"] == 0.0
    fx = g.fatigue_features(_tg(n_null=1, n_ot=None), TIP)
    assert fx["x_min"] == 0.0 and fx["x_ot"] == 0.0


def test_three_in_four_is_schedule_only():
    assert g.fatigue_features(_tg(gap_h=48.0, g4=3), TIP)["x_34"] == 1.0
    assert g.fatigue_features(_tg(gap_h=48.0, g4=2), TIP)["x_34"] == 0.0


def _row(season: str = "2025-26", h: dict | None = None, a: dict | None = None, **kw) -> dict:
    z = {k: 0.0 for k in g.FEATURES}
    r = {"season": season, "date": "2026-01-09", "prod_sp_pc": -3.0, "prod_tot_pc": 228.0, "prod_sp_po": -3.0, "prod_tot_po": 228.0,
         "margin": 5.0, "total": 230.0, "h_pc": h or dict(z), "a_pc": a or dict(z), "h_po": h or dict(z), "a_po": a or dict(z)}
    r.update(kw)
    return r


def test_design_sign_and_zero_coefficients_reproduce_production():
    r = _row(h={"x_min": 2.0, "x_ot": 1.0, "x_34": 0.0}, a={"x_min": 0.5, "x_ot": 0.0, "x_34": 1.0})
    assert list(g.design(r, "spread", "pc")) == [1.5, 1.0, -1.0]
    assert list(g.design(r, "total", "pc")) == [2.5, 1.0, 1.0]
    assert g.cand_fair(r, "spread", "pc", np.zeros(3)) == -3.0
    assert g.cand_fair(r, "spread", "pc", np.array([1.0, 0.0, 0.0])) == pytest.approx(-1.5)


def test_fit_ols_recovers_coefficients_without_intercept():
    rng = np.random.default_rng(0)
    true = np.array([0.4, 1.0, 0.6])
    rows = []
    for _ in range(400):
        h = {"x_min": float(rng.normal()), "x_ot": float(rng.integers(0, 2)), "x_34": float(rng.integers(0, 2))}
        r = _row(h=h)
        r["c_sp"] = r["prod_sp_pc"] + float(g.design(r, "spread", "pc") @ true)
        rows.append(r)
    assert np.allclose(g.fit_ols(rows, "spread"), true, atol=1e-9)


def test_value_side_clv_e01_signs():
    # Fair -8 vs opener -5: home is the value side; the close -7 means +2 points of CLV at symmetric prices.
    r = {"o_sp": -5.0, "o_sp_h": -110.0, "o_sp_a": -110.0, "c_sp": -7.0, "c_sp_h": -110.0, "c_sp_a": -110.0}
    assert g._value_side_clv(r, "spread", -8.0) == pytest.approx(2.0)
    # Fair -2 vs opener -5: away is the value side; the same move costs 2 points.
    assert g._value_side_clv(r, "spread", -2.0) == pytest.approx(-2.0)
    # Edge below the production threshold: no bet.
    assert g._value_side_clv(r, "spread", -6.0) is None
    t = {"o_tot": 225.0, "o_ov": -110.0, "o_un": -110.0, "c_tot": 228.0, "c_ov": -110.0, "c_un": -110.0}
    assert g._value_side_clv(t, "total", 229.0) == pytest.approx(3.0)
    assert g._value_side_clv(t, "total", 221.0) == pytest.approx(-3.0)


def _blk(delta: float, lo: float, hi: float) -> dict:
    return {"delta": delta, "ci_95": [lo, hi], "significant": lo > 0 or hi < 0}


def test_gate_rules():
    ok = {"mae_vs_close": _blk(-0.05, -0.08, -0.02), "mae_vs_final": _blk(0.0, -0.03, 0.03), "clv_e01": _blk(0.05, 0.01, 0.09)}
    folds = {"2025-26": dict(ok), "2026-27": dict(ok)}
    assert g.gate_market(ok, folds, [])[0] == "PASS"
    close_only = {**ok, "clv_e01": _blk(0.01, -0.02, 0.04)}
    assert g.gate_market(close_only, {"2025-26": close_only}, [])[0] == "PASS_CLOSE_ONLY"
    no_gain = {**ok, "mae_vs_close": _blk(-0.01, -0.03, 0.01)}
    assert g.gate_market(no_gain, folds, [])[0] == "REJECTED"
    bad_fold = {**ok, "mae_vs_final": _blk(0.05, 0.01, 0.09)}
    assert g.gate_market(ok, {"2025-26": ok, "2026-27": bad_fold}, [])[0] == "REJECTED"
    assert g.gate_market(ok, folds, ["no lines"])[0] == "FAIL_PRECONDITIONS"
