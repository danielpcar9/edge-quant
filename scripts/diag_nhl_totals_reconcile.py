"""
Reconciliation of the NHL totals OVER-lean diagnosis (§10) with Gemini's read-only report (§12 of
`validation/gemini_audit_lote1.md`). Diagnostic only: no model, threshold, prior, sigma or guard is changed.

1. Re-prices the 17 live NHL totals signals (`clv.json`, cut at 2026-12-14T19:00Z) with the CURRENT production
   verdict (`compute_total_verdict`, exact PMF since M-02 `e4e7d5c`) at the real entry price, with both the
   live fair at signal time and the Track 3 replica fair (current model). The export has no opposite price, so it
   is rebuilt from the side price with a total hold of 3.0 / 4.5 / 5.2% (NHL consensus totals range, §2).
   Regimes by signal timestamp: A = before the current fair model (`35f9f95` LIN40_r90, 2026-12-06 20:57Z),
   B = current fair + Monte Carlo pricing, C = after M-02 (2026-12-14 07:11Z).
2. Re-measures Gemini's B2B trigger claims on the Track 3 replica (AN opener, lag 1): trigger share, side, same-line
   pp CLV and the E-01 symmetric line CLV (`line_clv_symmetric`), game-day bootstrap B = 4,000.
3. Poisson+OT/EN asymmetry at the 0.525-goal edge boundary.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import scripts.diag_nhl_totals_over_lean as dg  # noqa: E402
import scripts.eval_nhl_preseason_prior_oos as pp  # noqa: E402
from engine.probability import (  # noqa: E402
    american_to_implied_prob,
    compute_total_verdict,
    expected_nhl_final_goals,
    nhl_final_goal_pmf,
    no_vig_implied_probs,
)
from validation.clv_tracker import line_clv_symmetric  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nhl_totals_over_lean_reconciliation.json"
T_FAIR = datetime(2026, 12, 6, 20, 57, tzinfo=timezone.utc)  # 35f9f95 S-1 prior LIN40_r90 (current fair regime)
T_M02 = datetime(2026, 12, 14, 7, 11, tzinfo=timezone.utc)  # e4e7d5c exact PMF replaces Monte Carlo
T_CUT = datetime(2026, 12, 14, 19, 0, tzinfo=timezone.utc)
HOLDS = (0.03, 0.045, 0.052)
B = 4000


def _american(p: float) -> float:
    return -100.0 * p / (1.0 - p) if p >= 0.5 else 100.0 * (1.0 - p) / p


def _scale_to(lh: float, la: float, target: float) -> tuple[float, float]:
    lo, hi = 0.5, 1.5
    for _ in range(60):
        m = (lo + hi) / 2.0
        lo, hi = (m, hi) if expected_nhl_final_goals(lh * m, la * m) < target else (lo, m)
    return lh * m, la * m


def _ev(ft: float, lh: float, la: float, line: float, side: str, s_odds: float, hold: float) -> tuple[float, float, float]:
    o_odds = _american(1.0 + hold - float(american_to_implied_prob(s_odds)))
    ov, un = (s_odds, o_odds) if side == "over" else (o_odds, s_odds)
    pm = compute_total_verdict(
        sport="NHL", fair_total=ft, market_total=line, side=side, side_odds=s_odds, tier=2, fair_edge_ok=True,
        opening_total=line, injury_shock=False, any_team_injured=False, rlm_detected=False,
        sharp_money_detected=False, lambda_home=lh, lambda_away=la,
        opening_total_over_prob=no_vig_implied_probs(ov, un)[0],
    )
    return round(pm.ev_pct, 2), round(pm.cover_prob_pct, 2), round(pm.implied_prob_pct, 2)


def _boot_mean(vals: np.ndarray, days: np.ndarray, rng: np.random.Generator) -> list[float]:
    ud = np.unique(days)
    grp = {u: np.where(days == u)[0] for u in ud}
    ms = [vals[np.concatenate([grp[u] for u in rng.choice(ud, len(ud))])].mean() for _ in range(B)]
    return [round(float(np.percentile(ms, 2.5)), 3), round(float(np.percentile(ms, 97.5)), 3)]


def live_signals(games: list[dict[str, Any]]) -> dict[str, Any]:
    clv = dg._get_json(dg.CLV_URL)
    idx = {(g["date"], g["home"], g["away"]): g for g in games}
    rows = []
    for r in clv["by_market"]["totals"]["recent_signals"]:
        ts = datetime.fromisoformat(r["timestamp"].replace("Z", "+00:00"))
        ts = ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
        if r["sport"] != "NHL" or ts >= T_CUT:
            continue
        away, home = [x.strip() for x in r["matchup"].split("@")]
        et = datetime.fromisoformat(r["commence_time"].replace("Z", "+00:00")).astimezone(ZoneInfo("America/New_York"))
        g = None
        for dd in (et.date(), et.date() - timedelta(days=1)):
            g = idx.get((dd.strftime("%Y%m%d"), pp.normalize_team_name("NHL", home), pp.normalize_team_name("NHL", away)))
            if g:
                break
        assert g is not None, r["matchup"]
        side, line = r["recommended_side"].split()[0].lower(), float(r["market_line_at_signal"])
        regime = "A_retired_fair_mc" if ts < T_FAIR else ("B_current_fair_mc" if ts < T_M02 else "C_post_m02_exact")
        row: dict[str, Any] = {"timestamp": r["timestamp"][:16], "regime": regime, "signal": r["recommended_side"],
                               "side_odds": r["side_odds"], "tier": r["tier"], "rlm": r["rlm_detected"],
                               "outcome": r["outcome"], "live_fair": r["fair_line"], "replica_fair": g["ft"]}
        for lab, ft in (("live", float(r["fair_line"])), ("replica", float(g["ft"]))):
            lh, la = _scale_to(g["lh"], g["la"], ft)
            edge = round((ft - line) if side == "over" else (line - ft), 2)
            evs = {f"{h:.3f}": _ev(ft, lh, la, line, side, float(r["side_odds"]), h) for h in HOLDS}
            row[lab] = {"edge": edge, "edge_ok_0525": edge >= 0.525,
                        "ev_pct_by_hold": {k: v[0] for k, v in evs.items()},
                        "cover_vs_implied_hold_0.045": [evs["0.045"][1], evs["0.045"][2]],
                        "fires_today_by_hold": {k: bool(edge >= 0.525 and v[0] > 0.0) for k, v in evs.items()}}
        rows.append(row)
    summ: dict[str, Any] = {}
    for reg in ("A_retired_fair_mc", "B_current_fair_mc", "C_post_m02_exact"):
        rr = [x for x in rows if x["regime"] == reg]
        ov = [x for x in rr if x["signal"].startswith("OVER")]
        summ[reg] = {"n": len(rr), "n_over": len(ov), "n_under": len(rr) - len(ov),
                     "over_fire_today_live_fair": {f"{h:.3f}": sum(x["live"]["fires_today_by_hold"][f"{h:.3f}"] for x in ov) for h in HOLDS},
                     "over_fire_today_replica_fair": {f"{h:.3f}": sum(x["replica"]["fires_today_by_hold"][f"{h:.3f}"] for x in ov) for h in HOLDS},
                     "mean_live_minus_replica_fair": round(float(np.mean([x["live_fair"] - x["replica_fair"] for x in rr])), 3) if rr else None}
    return {"n": len(rows), "by_regime": summ, "rows": sorted(rows, key=lambda x: x["timestamp"])}


def b2b_claims(games: list[dict[str, Any]]) -> dict[str, Any]:
    rng = np.random.default_rng(7)
    out: dict[str, Any] = {}
    for thr in (0.35, 0.525):
        for seasons in ((2025, 2026), (2024, 2025, 2026)):
            rec = []
            for g in games:
                if g["season"] not in seasons:
                    continue
                s, _ = dg._trigger(g, thr)
                if not s:
                    continue
                o, c = g["tot_open"], g["tot_close"]
                b2b = int(bool(g["h_b2b"] or g["a_b2b"]))
                pp_clv, e01 = None, None
                if c[0] is not None and pp._valid_vig(c[1], c[2]):
                    if float(c[0]) == float(o[0]):
                        tovo, tovc = pp.no_vig_implied_probs(o[1], o[2])[0], pp.no_vig_implied_probs(c[1], c[2])[0]
                        pp_clv = (tovc - tovo) if s == "over" else (tovo - tovc)
                    so, oo = (o[1], o[2]) if s == "over" else (o[2], o[1])
                    sc, oc = (c[1], c[2]) if s == "over" else (c[2], c[1])
                    e01 = line_clv_symmetric(float(o[0]), so, oo, float(c[0]), sc, oc, sport="NHL", is_total=True,
                                             is_over=(s == "over"))[1]
                rec.append((g["date"], b2b, s, pp_clv, e01, None if c[0] is None else float(c[0]) == float(o[0])))
            blk: dict[str, Any] = {"n_triggers": len(rec), "n_over": sum(1 for r in rec if r[2] == "over")}
            for lab, bv in (("b2b", 1), ("no_b2b", 0)):
                sub = [r for r in rec if r[1] == bv]
                ppv = [r for r in sub if r[3] is not None]
                ev = [r for r in sub if r[4] is not None]
                blk[lab] = {
                    "n": len(sub), "share_pct": round(100.0 * len(sub) / len(rec), 1) if rec else None,
                    "n_over": sum(1 for r in sub if r[2] == "over"),
                    "clv_pp_same_line": {"n": len(ppv), "mean": round(float(np.mean([r[3] for r in ppv])), 3) if ppv else None,
                                         "ci95": _boot_mean(np.array([r[3] for r in ppv]), np.array([r[0] for r in ppv]), rng) if ppv else None},
                    "clv_e01_goals": {"n": len(ev), "mean": round(float(np.mean([r[4] for r in ev])), 3) if ev else None,
                                      "ci95": _boot_mean(np.array([r[4] for r in ev]), np.array([r[0] for r in ev]), rng) if ev else None,
                                      "same_line_mean": round(float(np.mean([r[4] for r in ev if r[5]])), 3) if any(r[5] for r in ev) else None,
                                      "line_moved_n": sum(1 for r in ev if not r[5]),
                                      "line_moved_mean": round(float(np.mean([r[4] for r in ev if not r[5]])), 3) if any(not r[5] for r in ev) else None},
                }
            ev_all = [r for r in rec if r[4] is not None]
            if ev_all:
                days = np.array([r[0] for r in ev_all])
                v = np.array([r[4] for r in ev_all])
                bb = np.array([r[1] for r in ev_all])
                ud = np.unique(days)
                grp = {u: np.where(days == u)[0] for u in ud}
                diffs = []
                for _ in range(B):
                    ix = np.concatenate([grp[u] for u in rng.choice(ud, len(ud))])
                    if (bb[ix] == 1).any() and (bb[ix] == 0).any():
                        diffs.append(v[ix][bb[ix] == 1].mean() - v[ix][bb[ix] == 0].mean())
                blk["e01_b2b_minus_no_b2b"] = {"mean": round(float(v[bb == 1].mean() - v[bb == 0].mean()), 3),
                                               "ci95": [round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)]}
            out[f"thr_{thr}|seasons_{'_'.join(map(str, seasons))}"] = blk
    return out


def asymmetry() -> dict[str, Any]:
    def lam_for(ft: float) -> float:
        lo, hi = 1.0, 5.0
        for _ in range(60):
            m = (lo + hi) / 2.0
            lo, hi = (m, hi) if expected_nhl_final_goals(m, m) < ft else (lo, m)
        return m

    res = {}
    for ft, line, side in ((6.025, 5.5, "over"), (5.975, 6.5, "under"), (6.15, 5.5, "over"), (6.15, 6.5, "under")):
        lam = lam_for(ft)
        h, a, p = nhl_final_goal_pmf(lam, lam)
        tot = np.asarray(h) + np.asarray(a)
        p = np.asarray(p)
        pw = float(p[tot > line].sum() if side == "over" else p[tot < line].sum())
        res[f"fair_{ft}|{side}_{line}"] = {"p_win_pct": round(100.0 * pw, 2), "breakeven_american": round(_american(pw))}
    return res


def run() -> dict[str, Any]:
    games = dg.replica_games()
    res = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "regime_boundaries_utc": {"current_fair_35f9f95": T_FAIR.isoformat(), "exact_pmf_m02_e4e7d5c": T_M02.isoformat(),
                                  "signals_cut": T_CUT.isoformat()},
        "opposite_price_rebuilt_with_total_hold": list(HOLDS),
        "live_signals": live_signals(games),
        "b2b_trigger_claims": b2b_claims(games),
        "poisson_ot_en_asymmetry_equal_lambdas": asymmetry(),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps(r["live_signals"]["by_regime"], indent=1))
    print(json.dumps(r["b2b_trigger_claims"], indent=1)[:5000])
    print(json.dumps(r["poisson_ot_en_asymmetry_equal_lambdas"], indent=1))
