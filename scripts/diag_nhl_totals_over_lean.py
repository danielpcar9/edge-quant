"""
Diagnostic (no model change): why live NHL totals signals lean OVER while the historical replica leans UNDER.

Replica = Track 3 of `scripts/eval_nhl_preseason_prior_oos.py` (production situational ratings + LIN40_r90 S-1
prior, live rating parity asserted there), AN opener/closer from `scripts/fetch_an_nhl_oos_lines.py`. Per game we
capture the production lambdas / fair total and compare, by season and for the same calendar window as the live
signals:
  - level and dispersion of the fair total vs the AN opener / closing total and the final score,
  - the line population (5.5 / 6.0 / 6.5 ...),
  - the triggers under the replica rule (|fair - opener| >= 0.35 and EV > 0) and under the production fair-only
    rule (`evaluate_total_matchup`: tier-2 fair-only needs |fair - line| >= 0.35 x 1.5 = 0.525 and EV > 0),
  - the live NHL totals signals (clv.json `by_market.totals.recent_signals`) matched game by game.

Output: validation/nhl_totals_over_lean_diagnostic.json
"""

from __future__ import annotations

import json
import sys
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import scripts.eval_nhl_preseason_prior_oos as pp  # noqa: E402
from config.settings import settings  # noqa: E402
from engine.probability import OPENING_PRIOR_WEIGHT_BY_SPORT, american_to_decimal_profit, american_to_implied_prob  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nhl_totals_over_lean_diagnostic.json"
CLV_URL = "https://edge-quant.eldanypalomo.workers.dev/data/clv.json"
TOTALS_URL = "https://edge-quant.eldanypalomo.workers.dev/data/totals.json"


def _get_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "oddslock-diagnostic"})
    with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - fixed public URL
        return json.loads(r.read().decode("utf-8"))


def replica_games() -> list[dict[str, Any]]:
    df_all = pp._load_moneypuck_games(min_season=2023)
    s_df, g_df = pp._ensure_nhl_player_gamelogs()
    inj, _ = pp.build_causal_nhl_injuries(s_df, g_df, lag_days=1)
    days, _ = pp.build_daily_states(df_all.filter(pl.col("season") >= 2023), lag_days=1, compute_full_sos=False)
    an_raw = json.loads(pp.AN_NHL_CACHE.read_text(encoding="utf-8"))
    an_games = an_raw.get("games", an_raw) if isinstance(an_raw, dict) else an_raw
    an_lookup = {(str(r["date"]), pp.normalize_team_name("NHL", str(r["home_team"])), pp.normalize_team_name("NHL", str(r["away_team"]))): r
                 for r in an_games}

    calls: list[tuple[float, float, float, int, int]] = []
    orig = pp._lambdas_and_fair_total

    def wrapped(ho, hd, ao, ad, lg, h_b2b, a_b2b, h_inj=0.0, a_inj=0.0):  # type: ignore[no-untyped-def]
        out = orig(ho, hd, ao, ad, lg, h_b2b, a_b2b, h_inj, a_inj)
        calls.append((out[0], out[1], out[2], int(bool(h_b2b)), int(bool(a_b2b))))
        return out

    pp._lambdas_and_fair_total = wrapped
    try:
        box: dict[str, Any] = {}
        pp.eval_track3_situational_b13107b_composition(days, an_lookup, inj, arrays_out=box)
    finally:
        pp._lambdas_and_fair_total = orig

    seq: list[dict[str, Any]] = []
    for dr in days:
        if dr["season"] < 2024:
            continue
        for g in dr["games"]:
            an = an_lookup.get((dr["date"], g["home_team"], g["away_team"]))
            if not an or an.get("home_score") is None or an.get("away_score") is None or an["home_score"] == an["away_score"]:
                continue
            seq.append({"season": dr["season"], "date": dr["date"], "home": g["home_team"], "away": g["away_team"], "an": an})
    assert len(seq) == len(calls) == box["production"]["n"], (len(seq), len(calls), box["production"]["n"])
    out = []
    for s, (lh, la, ft, hb, ab) in zip(seq, calls):
        an = s["an"]
        out.append({
            "season": s["season"], "date": s["date"], "home": s["home"], "away": s["away"],
            "lh": lh, "la": la, "ft": ft, "h_b2b": hb, "a_b2b": ab,
            "tot_open": an["tot_open"], "tot_close": an["tot_close"],
            "final": float(an["home_score"]) + float(an["away_score"]),
        })
    return out


def _revig(o_over: float, o_under: float, hold: float) -> tuple[float, float]:
    """Same no-vig probabilities as (o_over, o_under), re-priced with a fixed total hold (proportional)."""
    pov = pp.no_vig_implied_probs(o_over, o_under)[0] / 100.0  # helper returns percent
    out = []
    for q in (pov, 1.0 - pov):
        imp = q * (1.0 + hold)
        out.append(-100.0 * imp / (1.0 - imp) if imp >= 0.5 else 100.0 * (1.0 - imp) / imp)
    return out[0], out[1]


def _trigger(g: dict[str, Any], thr: float, which: str = "open", hold: float | None = None) -> tuple[str | None, float | None]:
    """(side, entry line) when the rule triggers at the opener (or closer), with production EV at the real price.

    `hold` re-prices the same no-vig line with a fixed total hold (price-sensitivity check only)."""
    t = g["tot_open"] if which == "open" else g["tot_close"]
    if t[0] is None or not (5.0 <= float(t[0]) <= 7.5) or not pp._valid_vig(t[1], t[2]):
        return None, None
    if hold is not None:
        t = [t[0], *_revig(float(t[1]), float(t[2]), hold)]
    mt = float(t[0])
    tovo = pp.no_vig_implied_probs(t[1], t[2])[0]
    ors = pp.invert_nhl_reg_sum_for_total(mt, tovo, 0.5) if tovo is not None else None
    if ors is None:
        return None, None
    ft = g["ft"]
    ts = "over" if ft >= mt else "under"
    s0 = g["lh"] + g["la"]
    pw = float(OPENING_PRIOR_WEIGHT_BY_SPORT["NHL"])
    sc = ((1.0 - pw) * s0 + pw * ors) / s0
    _, _, pov, pun = pp.nhl_exact_probs(g["lh"] * sc, g["la"] * sc, -1.5, mt)
    pw_p, pl_p = (pov, pun) if ts == "over" else (pun, pov)
    vb = american_to_decimal_profit(float(t[1] if ts == "over" else t[2]))
    if abs(ft - mt) >= thr and (pw_p * vb - pl_p) > 0.0:
        return ts, mt
    return None, None


def _block(gs: list[dict[str, Any]]) -> dict[str, Any]:
    if not gs:
        return {"n": 0}
    ft = np.array([g["ft"] for g in gs])
    op = np.array([float(g["tot_open"][0]) if g["tot_open"][0] is not None else np.nan for g in gs])
    cl = np.array([float(g["tot_close"][0]) if g["tot_close"][0] is not None else np.nan for g in gs])
    fin = np.array([g["final"] for g in gs])
    ok = ~np.isnan(cl)
    slope = float(np.polyfit(cl[ok], ft[ok], 1)[0]) if ok.sum() > 10 else None
    out: dict[str, Any] = {
        "n": len(gs),
        "fair_mean": round(float(ft.mean()), 3), "fair_sd": round(float(ft.std()), 3),
        "open_line_mean": round(float(np.nanmean(op)), 3), "close_line_mean": round(float(np.nanmean(cl)), 3),
        "close_line_sd": round(float(np.nanstd(cl)), 3),
        "final_mean": round(float(fin.mean()), 3),
        "fair_minus_close_mean": round(float(np.nanmean(ft - cl)), 3),
        "slope_fair_on_close": round(slope, 3) if slope is not None else None,
        "open_line_share": {f"{k:.1f}": round(v / len(gs), 3) for k, v in sorted(Counter(op[~np.isnan(op)].tolist()).items())},
        "share_fair_ge_6": round(float(np.mean(ft >= 6.0)), 3),
    }
    for name, thr in (("replica_rule_0.35", settings.nhl_total_edge_threshold),
                      ("prod_fair_only_0.525", round(settings.nhl_total_edge_threshold * settings.tier2_edge_multiplier, 2))):
        sides = Counter()
        lines = Counter()
        for g in gs:
            s, mt = _trigger(g, thr)
            if s:
                sides[s] += 1
                lines[f"{s}@{mt:.1f}"] += 1
        n_t = sum(sides.values())
        out[name] = {"n_triggers": n_t, "pct_over": round(100.0 * sides["over"] / n_t, 1) if n_t else None,
                     "by_side_line": dict(sorted(lines.items()))}
    # Price sensitivity of the production fair-only rule: same fair, same line, different entry price
    thr = round(settings.nhl_total_edge_threshold * settings.tier2_edge_multiplier, 2)
    holds = []
    for g in gs:
        t = g["tot_open"]
        if t[0] is not None and pp._valid_vig(t[1], t[2]):
            a, b = american_to_implied_prob(float(t[1])), american_to_implied_prob(float(t[2]))
            holds.append(a + b - 1.0)
    ps: dict[str, Any] = {"an_open_mean_hold_pct": round(100.0 * float(np.mean(holds)), 2) if holds else None}
    for name, which, hold in (("an_open_price", "open", None), ("an_close_line_price", "close", None),
                              ("an_open_line_hold_4.5pct", "open", 0.045), ("an_open_line_hold_3pct", "open", 0.03),
                              ("an_open_line_hold_0pct", "open", 0.0)):
        lines = Counter()
        res: dict[str, list[float]] = defaultdict(list)
        for g in gs:
            s, mt = _trigger(g, thr, which=which, hold=hold)
            if s:
                lines[f"{s}@{mt:.1f}"] += 1
                t = g["tot_open"] if which == "open" else g["tot_close"]
                if hold is not None:
                    t = [t[0], *_revig(float(t[1]), float(t[2]), hold)]
                price = float(t[1] if s == "over" else t[2])
                won = g["final"] > mt if s == "over" else g["final"] < mt
                push = g["final"] == mt
                res[s].append(0.0 if push else (american_to_decimal_profit(price) if won else -1.0))
        n_t = sum(lines.values())
        n_over = sum(v for k, v in lines.items() if k.startswith("over"))
        ps[name] = {"n_triggers": n_t, "pct_over": round(100.0 * n_over / n_t, 1) if n_t else None,
                    "by_side_line": dict(sorted(lines.items())),
                    "outcome_by_side": {k: {"n": len(v), "win_pct": round(100.0 * float(np.mean([x > 0 for x in v])), 1),
                                            "roi_pct": round(100.0 * float(np.mean(v)), 1)} for k, v in sorted(res.items())}}
    out["price_sensitivity_fair_only_0.525"] = ps
    return out


def run() -> dict[str, Any]:
    games = replica_games()
    by_season = defaultdict(list)
    for g in games:
        by_season[g["season"]].append(g)
    res: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "replica": "Track 3 production (situational + LIN40_r90), AN opener/closer, lag 1",
        "by_season": {str(s): _block(v) for s, v in sorted(by_season.items())},
    }
    # Same calendar window as the live signals (2026-27 season, Nov 30 - Dec 13 ET)
    win = [g for g in games if g["season"] == 2026 and "20261130" <= g["date"] <= "20261213"]
    res["window_2026_11_30_to_12_13"] = _block(win)
    early = defaultdict(list)
    for g in games:
        m = int(g["date"][4:6])
        early[(g["season"], "oct_dec" if m >= 10 else "jan_apr")].append(g)
    res["by_season_part"] = {f"{s}_{p}": _block(v) for (s, p), v in sorted(early.items())}

    # Live signals matched game by game
    clv = _get_json(CLV_URL)
    sigs = [r for r in clv["by_market"]["totals"]["recent_signals"] if r["sport"] == "NHL"]
    idx = {(g["date"], g["home"], g["away"]): g for g in games}
    matched = []
    for r in sigs:
        away, home = [x.strip() for x in r["matchup"].split("@")]
        et = datetime.fromisoformat(r["commence_time"].replace("Z", "+00:00")).astimezone(ZoneInfo("America/New_York"))
        g = None
        for d in (et.date(), et.date() - timedelta(days=1), et.date() + timedelta(days=1)):
            g = idx.get((d.strftime("%Y%m%d"), pp.normalize_team_name("NHL", home), pp.normalize_team_name("NHL", away)))
            if g:
                break
        matched.append({
            "date_et": et.date().isoformat(), "matchup": r["matchup"], "side": r["recommended_side"],
            "live_fair": r["fair_line"], "taken": r["market_line_at_signal"], "clv_pts": r["clv_points"],
            "rlm": r["rlm_detected"], "tier": r["tier"],
            "replica_fair": g["ft"] if g else None,
            "replica_open": g["tot_open"][0] if g else None, "replica_close": g["tot_close"][0] if g else None,
            "final": g["final"] if g else None,
            "replica_side_0.525": (_trigger(g, 0.525)[0] if g else None),
        })
    m = [x for x in matched if x["replica_fair"] is not None]
    res["live_signals"] = {
        "n": len(sigs), "n_matched": len(m),
        "pct_over": round(100.0 * sum(1 for x in sigs if x["recommended_side"].startswith("OVER")) / len(sigs), 1) if sigs else None,
        "taken_line_by_side": dict(Counter(f"{x['recommended_side']}" for x in sigs)),
        "live_fair_mean": round(float(np.mean([x["fair_line"] for x in sigs])), 3) if sigs else None,
        "matched_live_minus_replica_fair_mean": round(float(np.mean([x["live_fair"] - x["replica_fair"] for x in m])), 3) if m else None,
        "rows": matched,
    }
    tot = _get_json(TOTALS_URL)
    slate = [r for r in tot["signals"] if r["sport"] == "NHL"]
    res["live_slate"] = {
        "n": len(slate),
        "fair_mean": round(float(np.mean([r["fair_total"] for r in slate])), 3) if slate else None,
        "fair_sd": round(float(np.std([r["fair_total"] for r in slate])), 3) if slate else None,
        "line_share": dict(Counter(f"{r['current_line']:.1f}" for r in slate)),
        "lean": dict(Counter(r["recommended_side"].split()[0] for r in slate)),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: v for k, v in r.items() if k != "live_signals"}, indent=1)[:6000])
    ls = r["live_signals"]
    print({k: v for k, v in ls.items() if k != "rows"})
    for x in ls["rows"]:
        print(x)
