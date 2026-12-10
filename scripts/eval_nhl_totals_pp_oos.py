"""Nested walk-forward audit: NHL totals edge in probability points (pp) instead of goals vs the line number.

Pre-registered 2026-12-10 (before any result was seen):

* Production rule (baseline, exact replica of `evaluate_arm` in `scripts/eval_nhl_lambda_dispersion_oos.py`, parity
  asserted to 0.0): side = OVER if fair_total >= line else UNDER; trigger when |fair_total - line| >=
  `settings.nhl_total_edge_threshold` (0.35 goals) and EV > 0 at the opener's real price. The goal edge ignores the
  price, so juice on 5.5 / 6.5 never enters the trigger.
* Candidate rule: edge_pp(side) = 100 * P_noPush(side) - no-vig implied prob of the same side at the opener, with
  P from the exact Poisson+OT/EN engine (`nhl_exact_probs`) on the same production lambdas and the same 0.60 prior
  toward the market total that production uses for EV/Kelly; side = larger edge; trigger when edge_pp >= T and
  EV > 0. Grid T in {1, 2, 3, 4, 5} pp.
* Selection (nested): T maximising the mean same-line no-vig totals CLV (pp) on the training seasons among T with
  >= 50 training picks (ties -> larger T). Folds: 2024 -> 2025, 2024-25 -> 2026.
* Gate: ship iff the pooled nested CLV delta vs production is significantly > 0 (game-day bootstrap B = 4,000),
  it holds (delta >= 0) in both test seasons, it stays significant at lag = 2 days, and none of totals CLV, ROI at
  real odds, triggered Brier or triggered Log-Loss is significantly worse.

Ratings / lambdas come from the NHL special-teams harness with the shipped `NHL_SIT_*` config (causal MoneyPuck
rows `< gameDate`, Action Network opener/closer via `scripts/fetch_an_nhl_oos_lines.py`). Only the totals decision
rule differs between the arms; thresholds elsewhere, guards, priors and sigma are untouched.

Usage: .venv/bin/python scripts/eval_nhl_totals_pp_oos.py
"""

from __future__ import annotations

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

import scripts.eval_nhl_lambda_dispersion_oos as nh  # noqa: E402
import scripts.eval_nhl_special_teams_oos as st  # noqa: E402
from config.settings import settings  # noqa: E402
from engine.probability import american_to_decimal_profit, expected_nhl_final_goals  # noqa: E402
from ingestors.team_names import normalize_team_name  # noqa: E402
from scripts.calibrate_nhl_model import _load_moneypuck_games  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nhl_totals_pp_oos_results.json"
T_GRID: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0)
MIN_TRAIN_PICKS = 50
B_BOOT = 4000
TEST_SEASONS: tuple[int, ...] = (2025, 2026)
PROD_KW = {"k_m": 2.0, "reg_scale": nh.PROD_REG_SCALE, "pw": nh.PROD_PRIOR_W}
TOT_KEYS = ("tot_clv", "tot_clv_m", "tot_pnl", "tot_pnl_m", "tot_ov", "tot_ov_m", "t_br", "t_ll", "t_m")


def _lambdas(r: dict[str, Any], k_m: float, reg_scale: float) -> tuple[float, float, float]:
    """Mirror of the lambda block of `nh.evaluate_arm` (k_t = 1, no legacy drag)."""
    lg = r["lg"]
    tot_dev = ((r["ho"] - lg) + (r["ao"] - lg) + (r["hd"] - lg) + (r["ad"] - lg)) / 2.0
    m_skill = ((r["ho"] - r["hd"]) - (r["ao"] - r["ad"])) / 2.0
    tot_part = 2.0 * lg + tot_dev
    m_part = k_m * m_skill
    hb = settings.nhl_b2b_penalty if r["hb"] else 0.0
    ab = settings.nhl_b2b_penalty if r["ab"] else 0.0
    hi, ai = r["hi"], r["ai"]
    hia = settings.nhl_home_ice_advantage
    exp_h = (tot_part + m_part) / 2.0 + hia / 2.0 - hb + 0.35 * ab - 0.55 * hi + 0.45 * ai
    exp_a = (tot_part - m_part) / 2.0 - hia / 2.0 - ab + 0.35 * hb - 0.55 * ai + 0.45 * hi
    lh0 = round(max(1.35, min(5.20, exp_h * reg_scale)), 3)
    la0 = round(max(1.35, min(5.20, exp_a * reg_scale)), 3)
    ft = round(max(4.5, expected_nhl_final_goals(lh0, la0)), 2)
    return lh0, la0, ft


def evaluate_totals(rows: list[dict[str, Any]], rule: str, t_pp: float | None = None) -> dict[str, np.ndarray]:
    """Per-game totals arrays for `rule` in {"prod", "pp"} (pp uses threshold `t_pp`)."""
    n = len(rows)
    out = {k: np.zeros(n) for k in TOT_KEYS}
    pw = PROD_KW["pw"]
    for i, r in enumerate(rows):
        if r["to"] is None or r["tovo"] is None or r["ors"] is None:
            continue
        lh0, la0, ft = _lambdas(r, PROD_KW["k_m"], PROD_KW["reg_scale"])
        s0 = lh0 + la0
        mt = r["to"][0]
        sc = ((1.0 - pw) * s0 + pw * r["ors"]) / s0
        _, _, pov, pun = nh.nhl_exact_probs(lh0 * sc, la0 * sc, -1.5, mt)
        if rule == "prod":
            ts = "over" if ft >= mt else "under"
            trig_edge = abs(ft - mt) >= settings.nhl_total_edge_threshold
        else:
            p_ov_np = pov / max(1e-9, pov + pun)
            e_ov = 100.0 * p_ov_np - r["tovo"]
            e_un = 100.0 * (1.0 - p_ov_np) - (100.0 - r["tovo"])
            ts = "over" if e_ov >= e_un else "under"
            trig_edge = max(e_ov, e_un) >= float(t_pp)
        pw_p = pov if ts == "over" else pun
        pl_p = pun if ts == "over" else pov
        vo = r["to"][1] if ts == "over" else r["to"][2]
        vb = american_to_decimal_profit(vo)
        if not (trig_edge and pw_p * vb - pl_p > 0.0):
            continue
        act = float(r["ah"] + r["aa"])
        tadj = (act - mt) if ts == "over" else (mt - act)
        out["tot_ov"][i], out["tot_ov_m"][i] = (1.0 if ts == "over" else 0.0), 1.0
        if tadj != 0:
            out["tot_pnl"][i], out["tot_pnl_m"][i] = (vb if tadj > 0 else -1.0), 1.0
            p = min(max(pw_p / max(1e-9, pw_p + pl_p), 1e-6), 1 - 1e-6)
            y = 1.0 if tadj > 0 else 0.0
            out["t_br"][i] = (p - y) ** 2
            out["t_ll"][i] = -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))
            out["t_m"][i] = 1.0
        if r["tc"] is not None and r["tovc"] is not None and abs(r["tc"][0] - mt) < 1e-6:
            out["tot_clv"][i] = (r["tovc"] - r["tovo"]) if ts == "over" else ((100.0 - r["tovc"]) - (100.0 - r["tovo"]))
            out["tot_clv_m"][i] = 1.0
    return out


def _mean(ev: dict[str, np.ndarray], v: str, m: str) -> float | None:
    c = ev[m].sum()
    return float((ev[v] * ev[m]).sum() / c) if c else None


def summarize(c: dict[str, np.ndarray], b: dict[str, np.ndarray], dates: list[str]) -> dict[str, Any]:
    groups, picks = nh._make_day_boot(dates, n_boot=B_BOOT, seed=nh.SEED)
    out: dict[str, Any] = {"n_games": len(dates)}
    for name, v, m, mult in (("clv_novig_same_line_pp", "tot_clv", "tot_clv_m", 1.0), ("roi_real_odds_pct", "tot_pnl", "tot_pnl_m", 100.0),
                             ("brier_triggered", "t_br", "t_m", 1.0), ("log_loss_triggered", "t_ll", "t_m", 1.0)):
        out[name] = {
            "cand": nh._boot_mean(c[v], c[m], groups, picks, mult),
            "base": nh._boot_mean(b[v], b[m], groups, picks, mult),
            "delta": nh._boot_diff(c[v], c[m], b[v], b[m], groups, picks, mult),
        }
    for lab, ev in (("cand", c), ("base", b)):
        k = ev["tot_ov_m"].sum()
        out[f"n_picks_{lab}"] = int(k)
        out[f"over_share_pct_{lab}"] = round(100.0 * float((ev["tot_ov"] * ev["tot_ov_m"]).sum() / k), 2) if k else None
    return out


def run_nested(rows: list[dict[str, Any]]) -> dict[str, Any]:
    folds, parts_c, parts_b, dates = [], [], [], []
    for test in TEST_SEASONS:
        tr = [r for r in rows if r["season"] < test]
        te = [r for r in rows if r["season"] == test]
        scores = []
        for t in T_GRID:
            ev = evaluate_totals(tr, "pp", t)
            scores.append({"T": t, "n_train_picks": int(ev["tot_ov_m"].sum()), "train_clv_pp": _mean(ev, "tot_clv", "tot_clv_m")})
        ok = [s for s in scores if s["n_train_picks"] >= MIN_TRAIN_PICKS and s["train_clv_pp"] is not None]
        sel = max(ok, key=lambda s: (s["train_clv_pp"], s["T"]))["T"] if ok else max(T_GRID)
        c_ev, b_ev = evaluate_totals(te, "pp", sel), evaluate_totals(te, "prod")
        d = [r["date"] for r in te]
        folds.append({"test_season": test, "n_test": len(te), "selected_T": sel, "train_scores": scores,
                      "test_vs_production": summarize(c_ev, b_ev, d)})
        parts_c.append(c_ev)
        parts_b.append(b_ev)
        dates += d
    cat = lambda ps: {k: np.concatenate([p[k] for p in ps]) for k in TOT_KEYS}  # noqa: E731
    return {"folds": folds, "pooled_vs_production": summarize(cat(parts_c), cat(parts_b), dates)}


def _gate(lag1: dict[str, Any], lag2: dict[str, Any]) -> dict[str, Any]:
    p = lag1["pooled_vs_production"]
    clv = p["clv_novig_same_line_pp"]["delta"]
    gain = bool(clv["significant"] and clv["delta"] > 0)
    seasons_ok = all((f["test_vs_production"]["clv_novig_same_line_pp"]["delta"]["delta"] or -1.0) >= 0.0 for f in lag1["folds"])
    c2 = lag2["pooled_vs_production"]["clv_novig_same_line_pp"]["delta"]
    robust = bool(c2["significant"] and c2["delta"] > 0)
    worse = []
    for m, good in (("clv_novig_same_line_pp", +1), ("roi_real_odds_pct", +1), ("brier_triggered", -1), ("log_loss_triggered", -1)):
        dd = p[m]["delta"]
        if dd["significant"] and dd["delta"] * good < 0:
            worse.append(m)
    reasons = []
    if not gain:
        reasons.append("totals CLV delta not significantly > 0")
    if not seasons_ok:
        reasons.append("CLV delta < 0 in a test season")
    if not robust:
        reasons.append("CLV gain not significant at lag 2")
    if worse:
        reasons.append(f"significantly worse: {worse}")
    ship = gain and seasons_ok and robust and not worse
    return {"decision": "ship" if ship else "rejected", "clv_gain": gain, "both_seasons": seasons_ok,
            "robust_lag2": robust, "worse": worse, "reasons": reasons or ["all gate conditions met"]}


def main() -> None:
    t0 = time.time()
    s_df, g_df = nh._ensure_nhl_player_gamelogs()
    df_home = _load_moneypuck_games(min_season=2024)
    hist = st.SituationalHistory(st._load_situational(min_season=2024))
    an_raw = json.loads(nh.AN_NHL_CACHE.read_text(encoding="utf-8"))
    an_games = an_raw.get("games", an_raw) if isinstance(an_raw, dict) else an_raw
    an_lookup = {(str(r["date"]), normalize_team_name("NHL", str(r["home_team"])), normalize_team_name("NHL", str(r["away_team"]))): r
                 for r in an_games}
    runs: dict[str, Any] = {}
    for label, lag in (("lag1", 1), ("lag2", 2)):
        rows = st._load_rows(lag, True, s_df, g_df, df_home, an_lookup)
        # Parity: the production-rule replica must equal the harness's totals arrays exactly
        ref = nh.evaluate_arm(rows, **PROD_KW)
        mine = evaluate_totals(rows, "prod")
        parity = max(float(np.abs(ref[k] - mine[k]).max()) for k in ("tot_clv", "tot_clv_m", "tot_pnl", "tot_pnl_m", "tot_ov", "tot_ov_m"))
        assert parity == 0.0, parity
        ctx = st.build_context(df_home, lag_days=lag)
        st.attach_situational(rows, ctx, hist)
        rows = [r for r in rows if r["_h_sit"] and r["_a_sit"]]
        rows = st.variant_rows(rows, st.PROD_SIT)  # shipped NHL_SIT_* ratings
        res = run_nested(rows)
        res["n_rows"] = len(rows)
        res["parity_prod_rule_vs_harness_max_abs"] = parity
        runs[label] = res
        print(f"[{label}] rows={len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    gate = _gate(runs["lag1"], runs["lag2"])
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "description": __doc__.strip().splitlines()[0],
        "preregistration": __doc__.strip().split("\n\n")[1],
        "grid_T_pp": list(T_GRID),
        "selection": f"max training mean totals CLV (pp) among T with >= {MIN_TRAIN_PICKS} training picks; ties -> larger T",
        "bootstrap": {"unit": "game day", "B": B_BOOT, "seed": nh.SEED},
        "production_rule": {"nhl_total_edge_threshold_goals": settings.nhl_total_edge_threshold, "prior_weight": nh.PROD_PRIOR_W},
        "runs": runs,
        "gate": gate,
        "decision": gate["decision"],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(st._clean(out), indent=2) + "\n", encoding="utf-8")
    p = runs["lag1"]["pooled_vs_production"]
    for m in ("clv_novig_same_line_pp", "roi_real_odds_pct", "brier_triggered", "log_loss_triggered"):
        print(m, "cand", p[m]["cand"]["mean"], "base", p[m]["base"]["mean"], "delta", p[m]["delta"])
    print("picks", p["n_picks_cand"], p["n_picks_base"], "over%", p["over_share_pct_cand"], p["over_share_pct_base"])
    print("folds", [(f["test_season"], f["selected_T"]) for f in runs["lag1"]["folds"]])
    print("lag2 clv", runs["lag2"]["pooled_vs_production"]["clv_novig_same_line_pp"]["delta"])
    print("GATE", json.dumps(gate))
    print(f"wrote {OUT_JSON} ({out['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
