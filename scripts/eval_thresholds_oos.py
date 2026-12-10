"""Nested walk-forward validation of edge thresholds that never had an OOS selection (report point #5).

Pre-registered 2026-12-10, before any result was seen. Same rule as `scripts/eval_nba_spread_anchor_oos.py`
(threshold picked by mean CLV on the training seasons), plus a Brier guard:

* Thresholds and pre-registered grids (production value included in every grid):
    - nhl_puckline_edge_prob_threshold = 3.0 pp   grid {1, 2, 3, 4, 5, 6}
    - ml_edge_prob_threshold = 3.0 pp (NHL / NBA / NFL Moneyline)   grid {1, 2, 3, 4, 5, 6}
    - nhl_total_edge_threshold = 0.35 goals        grid {0.15, 0.25, 0.35, 0.45, 0.55, 0.65}
    - nfl_1h_edge_threshold = 1.0 pts              grid {0.5, 1.0, 1.5, 2.0, 2.5, 3.0}
    - nfl_1h_total_edge_threshold = 1.5 pts        grid {0.5, 1.0, 1.5, 2.0, 2.5, 3.0}
* Trigger = the production fair-edge rule at the entry (opener) price/line: the side with the larger edge, edge >=
  T and (where production requires it) EV > 0 at the real entry price. Market confirmation (RLM / Sharp) and
  the fair-only guards are not replayed, so this measures the fair pillar the threshold controls.
* Selection (nested walk-forward): T with the highest mean training CLV among T with >= MIN_TRAIN_TRIGGERS
  training triggers; ties -> the T closest to production.
* Metrics (paired vs production on the same test slate, day / season-week block bootstrap B = 4,000): mean CLV
  of the triggered picks (pp for puck line / Moneyline / NHL totals, points for NFL 1H), ROI at real entry odds
  where prices exist, Brier and Log-Loss of the triggered picks (model probability of the chosen side).
* Gate (keep production unless): the pooled CLV delta is significantly > 0, it is >= 0 in every test season, and
  none of ROI, triggered Brier (the Brier guard) or triggered Log-Loss is significantly worse. NHL also requires the
  CLV gain to stay significant with ratings lagged 2 days, as the other NHL harnesses do.

Markets and data:
* NHL (puck line, Moneyline, totals): the current production replica (situational 5v5/PP/PK ratings + LIN40_r90
  S-1 prior, live rating parity 0.0) of `scripts/eval_nhl_preseason_prior_oos.py` Track 3, Action Network
  opener/closer (`scripts/fetch_an_nhl_oos_lines.py`); test 2025, 2026 (MoneyPuck seasons).
* NBA Moneyline: causal raw fair spread at the opener (`scripts/eval_nba_market_blend_oos.py` dataset, as the
  spread-anchor audit), ESPN BET / DraftKings opener and closer Moneyline (billmill betting lines, one provider per
  game); win prob = production closed form of `simulate_joint_scores` (Student-t, prior 0.65 at the opener spread),
  edge = model win prob - no-vig opener prob, EV > 0 at the opener price; test 2026-27 (opener ML only from 2025-26).
* NFL Moneyline, 1H spreads and 1H totals: Action Network opener (book 30) / closer (consensus first) via
  `scripts/fetch_an_nfl_lines.py`; production margin (points ridge + injuries + rest, `scripts/eval_nfl_rest_oos.py`)
  and full total (totals ridge + rest), 1H lines through `calculate_first_half_fair_line` with the causal team 1H
  profiles; seasons with an AN opener only (see the artifact for counts).

Usage: .venv/bin/python scripts/eval_thresholds_oos.py [--only nhl|nba_ml|nfl]
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.settings import settings  # noqa: E402

OUT_JSON = _ROOT / "validation" / "thresholds_oos_results.json"
B_BOOT = 4000
SEED = 7
MIN_TRAIN_TRIGGERS = 30
GRID_PP: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
GRID_NHL_TOT: tuple[float, ...] = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65)
GRID_NFL_1H: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
KEYS = ("clv", "clv_m", "pnl", "pnl_m", "br", "ll", "bl_m", "side", "side_m")

Ev = Callable[[list[dict[str, Any]], float], dict[str, np.ndarray]]


# --------------------------------------------------------------------------------------------- generic machinery
def _blocks(dates: list[str]) -> tuple[list[np.ndarray], np.ndarray]:
    idx: dict[str, list[int]] = {}
    for i, d in enumerate(dates):
        idx.setdefault(d, []).append(i)
    groups = [np.array(v, dtype=np.int64) for v in idx.values()]
    picks = np.random.default_rng(SEED).integers(0, len(groups), size=(B_BOOT, len(groups)))
    return groups, picks


def _bdiff(va, ma, vb, mb, groups, picks, mult: float = 1.0) -> dict[str, Any]:
    sa = np.array([(va * ma)[g].sum() for g in groups])
    ca = np.array([ma[g].sum() for g in groups], dtype=float)
    sb = np.array([(vb * mb)[g].sum() for g in groups])
    cb = np.array([mb[g].sum() for g in groups], dtype=float)
    out: dict[str, Any] = {"n_cand": int(ca.sum()), "n_base": int(cb.sum())}
    if ca.sum() == 0 or cb.sum() == 0:
        return {**out, "cand": None, "base": None, "delta": None, "ci_95": None, "significant": False}
    bs = (sa[picks].sum(1) / np.maximum(ca[picks].sum(1), 1.0) - sb[picks].sum(1) / np.maximum(cb[picks].sum(1), 1.0)) * mult
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {**out, "cand": round(float(sa.sum() / ca.sum()) * mult, 5), "base": round(float(sb.sum() / cb.sum()) * mult, 5),
            "delta": round(float(sa.sum() / ca.sum() - sb.sum() / cb.sum()) * mult, 5),
            "ci_95": [round(float(lo), 5), round(float(hi), 5)], "significant": bool(lo > 0 or hi < 0)}


def _summ(c: dict[str, np.ndarray], b: dict[str, np.ndarray], dates: list[str]) -> dict[str, Any]:
    g, p = _blocks(dates)
    out = {
        "clv": _bdiff(c["clv"], c["clv_m"], b["clv"], b["clv_m"], g, p),
        "roi_pct": _bdiff(c["pnl"], c["pnl_m"], b["pnl"], b["pnl_m"], g, p, 100.0),
        "brier_triggered": _bdiff(c["br"], c["bl_m"], b["br"], b["bl_m"], g, p),
        "log_loss_triggered": _bdiff(c["ll"], c["bl_m"], b["ll"], b["bl_m"], g, p),
    }
    for lab, ev in (("cand", c), ("base", b)):
        k = ev["side_m"].sum()
        out[f"n_triggers_{lab}"] = int(k)
        out[f"side_share_pct_{lab}"] = round(100.0 * float((ev["side"] * ev["side_m"]).sum() / k), 2) if k else None
    return out


def nested(rows: list[dict[str, Any]], test_seasons: list[Any], grid: tuple[float, ...], prod_t: float, ev: Ev) -> dict[str, Any]:
    folds, pc, pb, dates = [], [], [], []
    for s in test_seasons:
        tr = [r for r in rows if r["season"] < s]
        te = [r for r in rows if r["season"] == s]
        if not tr or not te:
            continue
        scores = []
        for t in grid:
            e = ev(tr, t)
            n = int(e["clv_m"].sum())
            scores.append({"T": t, "n_train_clv": n, "n_train_triggers": int(e["side_m"].sum()),
                           "train_clv": round(float((e["clv"] * e["clv_m"]).sum() / n), 5) if n else None})
        ok = [x for x in scores if x["n_train_clv"] >= MIN_TRAIN_TRIGGERS and x["train_clv"] is not None]
        sel = max(ok, key=lambda x: (x["train_clv"], -abs(x["T"] - prod_t)))["T"] if ok else prod_t
        c, b = ev(te, sel), ev(te, prod_t)
        d = [r["date"] for r in te]
        folds.append({"test_season": s, "n_train": len(tr), "n_test": len(te), "selected_T": sel, "train_scores": scores,
                      "test_vs_production": _summ(c, b, d)})
        pc.append(c)
        pb.append(b)
        dates += d
    if not folds:
        return {"folds": [], "note": "no train/test split with data"}
    cat = lambda ps: {k: np.concatenate([x[k] for x in ps]) for k in KEYS}  # noqa: E731
    return {"folds": folds, "pooled_vs_production": _summ(cat(pc), cat(pb), dates), "n_test_rows": len(dates)}


def gate(res: dict[str, Any], robust: dict[str, Any] | None = None) -> dict[str, Any]:
    if not res.get("folds"):
        return {"decision": "keep", "reasons": ["no OOS split"]}
    p = res["pooled_vs_production"]
    gain = bool(p["clv"]["significant"] and (p["clv"]["delta"] or 0) > 0)
    seasons_ok = all((f["test_vs_production"]["clv"]["delta"] or 0.0) >= 0.0 for f in res["folds"])
    worse = [m for m, good in (("roi_pct", 1), ("brier_triggered", -1), ("log_loss_triggered", -1))
             if p[m]["significant"] and p[m]["delta"] * good < 0]
    rob_ok = True
    if robust is not None:
        rc = robust["pooled_vs_production"]["clv"]
        rob_ok = bool(rc["significant"] and (rc["delta"] or 0) > 0)
    reasons = []
    if not gain:
        reasons.append("pooled CLV delta not significantly > 0")
    if not seasons_ok:
        reasons.append("CLV delta < 0 in a test season")
    if robust is not None and not rob_ok:
        reasons.append("CLV gain not significant at lag 2")
    if worse:
        reasons.append(f"significantly worse: {worse}")
    ship = gain and seasons_ok and rob_ok and not worse
    sel = sorted({f["selected_T"] for f in res["folds"]})
    return {"decision": "change" if ship else "keep", "selected_T_by_fold": [f["selected_T"] for f in res["folds"]],
            "distinct_picks": sel, "reasons": reasons or ["all gate conditions met"]}


def _z(n: int) -> dict[str, np.ndarray]:
    return {k: np.zeros(n) for k in KEYS}


# --------------------------------------------------------------------------------------------- NHL
def run_nhl() -> dict[str, Any]:
    """Current production NHL (situational 5v5/PP/PK + LIN40_r90 S-1 prior, Track 3 of
    `scripts/eval_nhl_preseason_prior_oos.py`, live rating parity asserted there) at the AN opener."""
    import polars as pl

    import scripts.eval_nhl_preseason_prior_oos as pp

    base_settings = pp.settings
    fields = {"nhl_puckline": ("pl", "nhl_puckline_edge_prob_threshold", GRID_PP),
              "nhl_moneyline": ("ml", "ml_edge_prob_threshold", GRID_PP),
              "nhl_totals": ("tot", "nhl_total_edge_threshold", GRID_NHL_TOT)}
    df_all = pp._load_moneypuck_games(min_season=2023)
    s_df, g_df = pp._ensure_nhl_player_gamelogs()
    an_raw = json.loads(pp.AN_NHL_CACHE.read_text(encoding="utf-8"))
    an_games = an_raw.get("games", an_raw) if isinstance(an_raw, dict) else an_raw
    an_lookup = {(str(r["date"]), pp.normalize_team_name("NHL", str(r["home_team"])), pp.normalize_team_name("NHL", str(r["away_team"]))): r
                 for r in an_games}

    def _ll(p: np.ndarray, y: np.ndarray) -> np.ndarray:
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))

    out: dict[str, Any] = {"harness": "scripts/eval_nhl_preseason_prior_oos.py Track 3 (production: situational + LIN40_r90)"}
    runs: dict[str, dict[str, Any]] = {k: {} for k in fields}
    parity: dict[str, float] = {}
    for lag in (1, 2):
        inj, _ = pp.build_causal_nhl_injuries(s_df, g_df, lag_days=lag)
        days, _ = pp.build_daily_states(df_all.filter(pl.col("season") >= 2023), lag_days=lag, compute_full_sos=False)
        arrs: dict[float, dict[str, Any]] = {}
        n_grid = len(GRID_PP)
        for j in range(n_grid):
            kw = {f: g[j] for _n, (_p, f, g) in fields.items()}
            pp.settings = dataclasses.replace(base_settings, **kw)
            try:
                box: dict[str, Any] = {}
                pp.eval_track3_situational_b13107b_composition(days, an_lookup, inj, arrays_out=box)
            finally:
                pp.settings = base_settings
            arrs[j] = box["production"]
        box = {}
        pp.eval_track3_situational_b13107b_composition(days, an_lookup, inj, arrays_out=box)
        ref = box["production"]
        prod_j = {name: g.index(float(getattr(settings, f))) for name, (_p, f, g) in fields.items()}
        for name, (prefix, f, g) in fields.items():
            a = arrs[prod_j[name]]
            parity[f"lag{lag}_{name}"] = max(float(np.abs(np.asarray(ref[k]) - np.asarray(a[k])).max())
                                            for k in ref if k.startswith(prefix + "_") and isinstance(ref[k], np.ndarray))
            assert parity[f"lag{lag}_{name}"] == 0.0, parity
        seasons = np.asarray(ref["seasons"])
        dates = list(ref["dates"])
        rows = [{"season": int(seasons[i]), "date": dates[i], "i": i} for i in range(len(dates))]

        def ev_factory(prefix: str, grid: tuple[float, ...]) -> Ev:
            def ev(rs: list[dict[str, Any]], t: float) -> dict[str, np.ndarray]:
                a = arrs[grid.index(t)]
                ix = np.array([r["i"] for r in rs], dtype=np.int64)
                if prefix == "tot":
                    # triggered = pnl_m (decided) or clv_m; side = OVER share is not stored here -> report trigger count only
                    trig = np.maximum(a["tot_pnl_m"], a["tot_clv_m"])[ix]
                    return {"clv": a["tot_clv"][ix], "clv_m": a["tot_clv_m"][ix], "pnl": a["tot_pnl"][ix], "pnl_m": a["tot_pnl_m"][ix],
                            "br": a["tot_br"][ix], "ll": _ll(a["tot_p"], a["tot_y"])[ix], "bl_m": a["tot_pnl_m"][ix],
                            "side": np.zeros(len(ix)), "side_m": trig}
                trig = a[f"{prefix}_t_m"][ix]
                return {"clv": a[f"{prefix}_clv"][ix], "clv_m": a[f"{prefix}_clv_m"][ix], "pnl": a[f"{prefix}_pnl"][ix],
                        "pnl_m": a[f"{prefix}_pnl_m"][ix], "br": a[f"{prefix}_t_br"][ix], "ll": _ll(a[f"{prefix}_t_p"], a[f"{prefix}_t_y"])[ix],
                        "bl_m": trig, "side": np.zeros(len(ix)), "side_m": trig}
            return ev

        for name, (prefix, f, g) in fields.items():
            res = nested(rows, [2025, 2026], g, float(getattr(settings, f)), ev_factory(prefix, g))
            res["n_rows"] = len(rows)
            runs[name][f"lag{lag}"] = res
    for name, (_p, f, g) in fields.items():
        out[name] = {"threshold": f, "production": float(getattr(settings, f)), "grid": list(g),
                     "lag1": runs[name]["lag1"], "lag2_robustness": runs[name]["lag2"],
                     "gate": gate(runs[name]["lag1"], runs[name]["lag2"])}
    out["_parity_threshold_patch_vs_production_arrays_max_abs"] = parity
    return out


# --------------------------------------------------------------------------------------------- NBA Moneyline
def p_home_win(fair_home_spread: float, line_home_spread: float | None, sport: str) -> float:
    """Closed form used by `simulate_joint_scores` (full game, NBA/NFL)."""
    from engine.probability import MARGIN_STD_BY_SPORT, OPENING_PRIOR_WEIGHT_BY_SPORT, STUDENT_T_DF_BY_SPORT, _student_t_cdf_exact

    pw = OPENING_PRIOR_WEIGHT_BY_SPORT[sport]
    eff = (1.0 - pw) * fair_home_spread + pw * line_home_spread if line_home_spread is not None else fair_home_spread
    m = -eff
    df = STUDENT_T_DF_BY_SPORT[sport]
    sc = MARGIN_STD_BY_SPORT[sport] * math.sqrt((df - 2.0) / df)
    p = 1.0 - 0.5 * (_student_t_cdf_exact((0.5 - m) / sc, df) + _student_t_cdf_exact((-0.5 - m) / sc, df))
    return min(0.99, max(0.01, p))


def _ml_eval_factory(sport: str) -> Ev:
    """Moneyline trigger as `evaluate_moneyline_matchup`'s fair pillar at the entry (opener) prices."""
    from engine.probability import american_to_decimal_profit, compute_moneyline_ev, no_vig_implied_probs

    def ev(rows: list[dict[str, Any]], t: float) -> dict[str, np.ndarray]:
        out = _z(len(rows))
        for i, r in enumerate(rows):
            hp_m, _ = no_vig_implied_probs(r["ml_open_h"], r["ml_open_a"])
            if hp_m is None:
                continue
            ph = round(100.0 * r["p_home"], 1)
            sides = []
            for is_h in (False, True):  # same order as production (away, home); higher edge wins
                f = ph if is_h else round(100.0 - ph, 1)
                m = round(hp_m if is_h else 100.0 - hp_m, 1)
                o = r["ml_open_h"] if is_h else r["ml_open_a"]
                edge = round(f - m, 1)
                ok = edge >= t and (compute_moneyline_ev(f, o) or 0.0) > 0.0
                sides.append((ok, edge, is_h, f, o))
            ok, edge, is_h, f, o = max(sides, key=lambda s: (s[0], s[1]))
            if not ok:
                continue
            won = (r["home_score"] > r["away_score"]) if is_h else (r["away_score"] > r["home_score"])
            if r["home_score"] == r["away_score"]:
                continue
            y = 1.0 if won else 0.0
            p = min(max(f / 100.0, 1e-6), 1 - 1e-6)
            out["side"][i], out["side_m"][i] = (1.0 if o > 0 else 0.0), 1.0
            out["pnl"][i], out["pnl_m"][i] = (american_to_decimal_profit(o) if won else -1.0), 1.0
            out["br"][i], out["ll"][i], out["bl_m"][i] = (p - y) ** 2, -(y * math.log(p) + (1 - y) * math.log(1 - p)), 1.0
            hp_c, _ = no_vig_implied_probs(r["ml_close_h"], r["ml_close_a"]) if r.get("ml_close_h") is not None else (None, None)
            if hp_c is not None:
                out["clv"][i] = (hp_c - hp_m) if is_h else (hp_m - hp_c)
                out["clv_m"][i] = 1.0
        return out
    return ev


def run_nba_ml() -> dict[str, Any]:
    import polars as pl

    import scripts.eval_nba_market_blend_oos as ebl
    import scripts.eval_nba_spread_anchor_oos as sa
    from scripts.eval_nba_injury_oos import SEASONS, _fetch_parquet

    sa._install_an_loader(False)
    records, _ = ebl._collect_dataset()
    rank = {"ESPN BET": 0, "DraftKings": 1, "Draft Kings": 2}
    lines: dict[str, dict[str, Any]] = {}
    for yr, _lbl in SEASONS:
        bet = _fetch_parquet(f"betting_lines_{yr}", f"https://basketball-data.billmill.org/nba/espn/betting_lines/season={yr}/data.parquet")
        for b in bet.filter(pl.col("provider").is_in(list(rank))).to_dicts():
            if None in (b.get("open_home_moneyline"), b.get("open_away_moneyline"), b.get("open_spread")):
                continue
            gid = str(b["game_id"])
            rk = rank[str(b["provider"])]
            if gid not in lines or rk < lines[gid]["rk"]:
                lines[gid] = {"rk": rk, **b}
    rows = []
    for r in records:
        b = lines.get(str(r["game_id"]))
        if not b or r.get("actual_home_margin") is None:
            continue
        hs = float(r["actual_home_margin"])
        rows.append({
            "season": r["season"], "date": r["date"],
            "p_home": p_home_win(float(r["raw_preopen"]), float(b["open_spread"]), "NBA"),
            "ml_open_h": float(b["open_home_moneyline"]), "ml_open_a": float(b["open_away_moneyline"]),
            "ml_close_h": float(b["close_home_moneyline"]) if b.get("close_home_moneyline") is not None else None,
            "ml_close_a": float(b["close_away_moneyline"]) if b.get("close_away_moneyline") is not None else None,
            "home_score": hs, "away_score": 0.0, "provider": b["provider"],
        })
    # Parity: closed form vs simulate_joint_scores' home_win_prob_pct on a sample
    from engine.probability import simulate_joint_scores

    diff = 0.0
    sample = [(float(rec["raw_preopen"]), float(lines[str(rec["game_id"])]["open_spread"])) for rec in records
              if str(rec["game_id"]) in lines][:300]
    for f, o in sample:
        _, _, js = simulate_joint_scores("NBA", f, 222.0, opening_home_spread=o, n_sims=10)
        diff = max(diff, abs(js.home_win_prob_pct - round(100.0 * p_home_win(f, o, "NBA"), 1)))
    assert diff == 0.0, diff
    seasons = sorted({r["season"] for r in rows})
    res = nested(rows, seasons[1:], GRID_PP, float(settings.ml_edge_prob_threshold), _ml_eval_factory("NBA"))
    return {"threshold": "ml_edge_prob_threshold", "production": float(settings.ml_edge_prob_threshold), "grid": list(GRID_PP),
            "n_rows": len(rows), "seasons_with_opener_ml": seasons, "result": res, "gate": gate(res),
            "parity_win_prob_vs_simulate_joint_scores_max_abs_pct": diff, "side_share_meaning": "underdog share",
            "entry": "opener spread + opener ML (ESPN BET / DraftKings), causal pre-opener fair spread"}


# --------------------------------------------------------------------------------------------- NFL (AN)
NFL_ML_ROWS_HOOK: Callable[[list[dict[str, Any]]], Any] | None = None


def _nfl_prod_totals() -> dict[str, float]:
    """game_id -> production full-game fair total (shipped totals ridge + fixed mapping + offsets + rest)."""
    import scripts.eval_nfl_ratings_oos as nr
    import scripts.eval_nfl_totals_ridge_oos as tr
    from engine.fair_line import nfl_rest_adjustments
    from engine.ridge_ratings import (
        NFL_TOTAL_RIDGE_ALPHA, NFL_TOTAL_RIDGE_CARRYOVER, NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS, NFL_TOTAL_RIDGE_MAPPING,
        NFL_TOTAL_RIDGE_TARGETS,
    )

    by_season, teams, _parity = tr._build()
    idx = {t: i for i, t in enumerate(teams)}
    feats = tuple(NFL_TOTAL_RIDGE_TARGETS)
    store: dict[str, dict[str, float]] = {}
    for target in feats:
        for s in range(tr.FIT_FIRST_SEASON, 2027):
            end_ = tr.solve_end_of_season(by_season[s - 1], target, idx, NFL_TOTAL_RIDGE_ALPHA, NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS)
            pri = tr.prior_vector(end_, NFL_TOTAL_RIDGE_CARRYOVER, len(idx))
            for g, p in zip(by_season[s], tr.replay_totals(by_season[s], target, idx, pri, NFL_TOTAL_RIDGE_ALPHA, NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS)):
                store.setdefault(g["game_id"], {})[target] = float(p)
    rest = {str(r["game_id"]): (r.get("home_rest"), r.get("away_rest")) for r in nr._load_games().select(["game_id", "home_rest", "away_rest"]).to_dicts()}
    coef = np.array([NFL_TOTAL_RIDGE_MAPPING["intercept"], NFL_TOTAL_RIDGE_MAPPING["indoor"]] + [NFL_TOTAL_RIDGE_MAPPING[t] for t in feats])
    out: dict[str, float] = {}
    rows = [dict(g, F=store[g["game_id"]]) for s in range(tr.FIT_FIRST_SEASON, 2027) for g in by_season[s]
            if g.get("offsets") is not None and g["game_id"] in store]
    for r, p in zip(rows, tr._predict(rows, feats, "F", coef)):
        hr, ar = rest.get(str(r["game_id"]), (None, None))
        out[str(r["game_id"])] = round(float(p) + nfl_rest_adjustments(hr, ar)[1], 1)
    return out


def run_nfl() -> dict[str, Any]:
    import scripts.eval_nfl_ratings_oos as nr
    import scripts.eval_nfl_rest_oos as rs
    import scripts.eval_nfl_totals_ridge_oos as tr
    from engine.fair_line import MAX_NFL_INJURY_CAP, NFL_INJURY_SPREAD_WEIGHT, FairLineResult, calculate_first_half_fair_line, nfl_rest_adjustments
    from engine.probability import simulate_spread_probability, simulate_total_probability
    from ingestors.stats_nfl import compute_nfl_half_profiles
    from ingestors.team_names import normalize_team_name
    from scripts.fetch_an_nfl_lines import AN_NFL_CACHE

    an = {(g["season"], g["week"], g["home_team"]): g for g in json.loads(AN_NFL_CACHE.read_text())["games"]}
    rows_r, parity = rs._build_rows()
    totals = _nfl_prod_totals()
    seasons_an = (2024, 2025, 2026)
    prof_cache: dict[tuple[int, int], dict[str, Any]] = {}

    def profiles(season: int, week: int) -> dict[str, Any]:
        if (season, week) not in prof_cache:
            pbp = nr._load_pbp(season)
            import polars as pl

            prior = pbp.filter(pl.col("week") < week)
            if prior.height < 200:
                prior = nr._load_pbp(season - 1)
            prof_cache[(season, week)] = {p["team"]: p for p in compute_nfl_half_profiles(prior)} if prior.height >= 200 else {}
        return prof_cache[(season, week)]

    rows: list[dict[str, Any]] = []
    unmatched = 0
    for r in rows_r:
        g = r["g"]
        if r["season"] not in seasons_an or str(g.get("game_type") or "REG") != "REG":
            continue
        ht, at = normalize_team_name("NFL", g["home_team"]), normalize_team_name("NFL", g["away_team"])
        a = an.get((r["season"], int(g["week"]), ht))
        if a is None or a["away_team"] != at:
            unmatched += 1
            continue
        mr, _ = nfl_rest_adjustments(r["home_rest"], r["away_rest"])
        m = r["prod_margin"] + mr
        tot = totals.get(str(g["game_id"]))
        inj_adj = round(NFL_INJURY_SPREAD_WEIGHT * (min(g["inj_a"], MAX_NFL_INJURY_CAP) - min(g["inj_h"], MAX_NFL_INJURY_CAP)), 2)
        pm = profiles(r["season"], int(g["week"]))
        stub = FairLineResult(sport="NFL", home_team=ht, away_team=at, fair_home_spread=round(-m, 2), expected_home_margin=round(m, 2),
                              fair_total=tot, home_rest_days=7, away_rest_days=7, rest_adjustment=mr, components={},
                              injury_adjustment=inj_adj, is_neutral=bool(g["is_neutral"]))
        h1 = calculate_first_half_fair_line(stub, pm.get(ht), pm.get(at))
        sp = a.get("sp_open")
        rows.append({
            "season": r["season"], "date": f"{r['season']}_W{int(g['week']):02d}", "home_team": ht,
            "fair_sp_1h": h1.fair_home_spread, "fair_tot_1h": h1.fair_total if tot is not None else None,
            "fair_hs": round(-m, 2),
            "p_home": p_home_win(round(-m, 2), float(sp[0]) if sp else None, "NFL") if sp else None,
            "an": a,
        })

    def ev_sp(rs_: list[dict[str, Any]], t: float) -> dict[str, np.ndarray]:
        out = _z(len(rs_))
        for i, r in enumerate(rs_):
            a = r["an"]
            o, c = a.get("sp_1h_open"), a.get("sp_1h_close")
            if not o or a.get("home_1h") is None:
                continue
            line = float(o[0])
            diff = line - r["fair_sp_1h"]
            if round(abs(diff), 2) < t:
                continue
            home = diff > 0
            s_line = line if home else round(-line, 2)
            s_fair = r["fair_sp_1h"] if home else round(-r["fair_sp_1h"], 2)
            odds = o[1] if home else o[3]
            mrg = (a["home_1h"] - a["away_1h"]) if home else (a["away_1h"] - a["home_1h"])
            res = mrg + s_line
            out["side"][i], out["side_m"][i] = (1.0 if s_line > 0 else 0.0), 1.0
            if c:
                out["clv"][i] = (line - float(c[0])) if home else (float(c[0]) - line)
                out["clv_m"][i] = 1.0
            if res != 0:
                won = res > 0
                if odds is not None:
                    from engine.probability import american_to_decimal_profit

                    out["pnl"][i], out["pnl_m"][i] = (american_to_decimal_profit(float(odds)) if won else -1.0), 1.0
                cov, push, _, _, _ = simulate_spread_probability("NFL", s_fair, s_line, odds if odds is not None else -110.0,
                                                                  opening_side_line=s_line, period="1h")
                p = min(max(cov / max(1e-6, 100.0 - push), 1e-6), 1 - 1e-6)
                y = 1.0 if won else 0.0
                out["br"][i], out["ll"][i], out["bl_m"][i] = (p - y) ** 2, -(y * math.log(p) + (1 - y) * math.log(1 - p)), 1.0
        return out

    def ev_tot(rs_: list[dict[str, Any]], t: float) -> dict[str, np.ndarray]:
        from engine.probability import american_to_decimal_profit

        out = _z(len(rs_))
        for i, r in enumerate(rs_):
            a = r["an"]
            o, c = a.get("tot_1h_open"), a.get("tot_1h_close")
            if not o or r["fair_tot_1h"] is None or a.get("home_1h") is None:
                continue
            line = float(o[0])
            e_ov, e_un = round(r["fair_tot_1h"] - line, 2), round(line - r["fair_tot_1h"], 2)
            ov = e_ov >= e_un
            if max(e_ov, e_un) < t:
                continue
            odds = o[1] if ov else o[3]
            act = a["home_1h"] + a["away_1h"]
            res = (act - line) if ov else (line - act)
            out["side"][i], out["side_m"][i] = (1.0 if ov else 0.0), 1.0
            if c:
                out["clv"][i] = (float(c[0]) - line) if ov else (line - float(c[0]))
                out["clv_m"][i] = 1.0
            if res != 0:
                won = res > 0
                if odds is not None:
                    out["pnl"][i], out["pnl_m"][i] = (american_to_decimal_profit(float(odds)) if won else -1.0), 1.0
                w, push, _, _, _ = simulate_total_probability("NFL", r["fair_tot_1h"], line, "over" if ov else "under",
                                                               odds if odds is not None else -110.0, opening_total=line, period="1h")
                p = min(max(w / max(1e-6, 100.0 - push), 1e-6), 1 - 1e-6)
                y = 1.0 if won else 0.0
                out["br"][i], out["ll"][i], out["bl_m"][i] = (p - y) ** 2, -(y * math.log(p) + (1 - y) * math.log(1 - p)), 1.0
        return out

    ml_rows = []
    for r in rows:
        a = r["an"]
        if r["p_home"] is None or not a.get("ml_open") or a["ml_open"][1] is None:
            continue
        ml_rows.append({"season": r["season"], "date": r["date"], "p_home": r["p_home"],
                        "ml_open_h": float(a["ml_open"][0]), "ml_open_a": float(a["ml_open"][1]),
                        "ml_close_h": float(a["ml_close"][0]) if a.get("ml_close") and a["ml_close"][1] is not None else None,
                        "ml_close_a": float(a["ml_close"][1]) if a.get("ml_close") and a["ml_close"][1] is not None else None,
                        "home_score": float(a["home_score"]), "away_score": float(a["away_score"]),
                        "fair_hs": r["fair_hs"], "sp_close_h": float(a["sp_close"][0]) if a.get("sp_close") else None})
    if NFL_ML_ROWS_HOOK is not None:
        return NFL_ML_ROWS_HOOK(ml_rows)
    out: dict[str, Any] = {"n_rows_matched": len(rows), "unmatched_nflverse_rows": unmatched, "parity": parity,
                           "seasons": list(seasons_an), "test_seasons": [2025, 2026],
                           "coverage": {k: {s: sum(1 for r in rows if r["season"] == s and r["an"].get(k)) for s in seasons_an}
                                        for k in ("sp_1h_open", "tot_1h_open", "ml_open")}}
    for key, field, ev, rows_k, grid in (("nfl_1h_spreads", "nfl_1h_edge_threshold", ev_sp, rows, GRID_NFL_1H),
                                         ("nfl_1h_totals", "nfl_1h_total_edge_threshold", ev_tot, rows, GRID_NFL_1H),
                                         ("nfl_moneyline", "ml_edge_prob_threshold", _ml_eval_factory("NFL"), ml_rows, GRID_PP)):
        res = nested(rows_k, [2025, 2026], grid, float(getattr(settings, field)), ev)
        out[key] = {"threshold": field, "production": float(getattr(settings, field)), "grid": list(grid), "result": res, "gate": gate(res)}
    return out


def main() -> None:
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    t0 = time.time()
    out = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    out.update({
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "description": __doc__.strip().splitlines()[0],
        "preregistration": __doc__.strip().split("\n\n")[1:4],
        "selection": f"max training mean CLV among T with >= {MIN_TRAIN_TRIGGERS} training triggers; ties -> closest to production",
        "bootstrap": {"unit": "game day (NFL: season-week)", "B": B_BOOT, "seed": SEED},
    })
    if only in (None, "nhl"):
        out["nhl"] = run_nhl()
        print(f"nhl done ({time.time() - t0:.0f}s)", flush=True)
    if only in (None, "nba_ml"):
        out["nba_moneyline"] = run_nba_ml()
        print(f"nba ml done ({time.time() - t0:.0f}s)", flush=True)
    if only in (None, "nfl"):
        out["nfl"] = run_nfl()
    OUT_JSON.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    _print(out)


def _print(out: dict[str, Any]) -> None:
    def show(name: str, res: dict[str, Any], g: dict[str, Any]) -> None:
        print("==", name, g)
        if not res.get("folds"):
            return
        for f in res["folds"]:
            print("   fold", f["test_season"], "T", f["selected_T"], [(x["T"], x["n_train_clv"], x["train_clv"]) for x in f["train_scores"]])
        p = res["pooled_vs_production"]
        for m in ("clv", "roi_pct", "brier_triggered", "log_loss_triggered"):
            v = p[m]
            print(f"   {m}: cand {v['cand']} base {v['base']} d {v['delta']} {v['ci_95']}{' *' if v['significant'] else ''} n {v['n_cand']}/{v['n_base']}")
        print("   side%", p["side_share_pct_cand"], p["side_share_pct_base"])

    for k in ("nhl_puckline", "nhl_moneyline", "nhl_totals"):
        if "nhl" in out and k in out["nhl"]:
            show(k, out["nhl"][k]["lag1"], out["nhl"][k]["gate"])
            print("   lag2 clv", out["nhl"][k]["lag2_robustness"]["pooled_vs_production"]["clv"])
    if "nba_moneyline" in out:
        show("nba_moneyline", out["nba_moneyline"]["result"], out["nba_moneyline"]["gate"])
    for k, v in (out.get("nfl") or {}).items():
        if isinstance(v, dict) and "result" in v:
            show(k, v["result"], v["gate"])
    print(f"wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
