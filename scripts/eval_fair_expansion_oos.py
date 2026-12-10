"""Nested walk-forward audit of a fair-line "de-compression" layer: fair' = mu + b * (fair - mu).

Pre-registered 2026-12-10, before any result was seen (report "Puntos de mejora del modelo", point #1):

* Motivation: the fair line is compressed toward the centre (NBA (close - fair) ~ close slope 0.15-0.22, totals
  slope 0.62 pre-SOS), which tilts value sides toward underdogs / toward OVER on low totals and UNDER on high ones.
* Candidate: fair'_b = mu + b * (fair_prod - mu), b in B_GRID = {1.00, 1.10, ..., 1.60} (b = 1.00 is production, so
  the nested pick can keep production). No market line of the game enters the layer.
    - Spreads (home-spread convention): mu = -nba_home_court_advantage (a neutral model game sits at -HCA).
    - Totals: mu = mean production fair total over the training seasons of the fold (fixed per fold).
* Baseline: exact production fair line (NBA spreads: cloud-ridge production config on the
  `scripts/eval_nba_cloud_ridge_oos.py` replay; NBA totals: the production SOS config on the
  `scripts/eval_nba_totals_sos_oos.py` replay, parity 0.0 asserted there).
* Selection: b minimising MAE vs the closing line on the training seasons (nested: 2024-25 -> 2025-26,
  2024-26 -> 2026-27), same rule as the existing NBA harnesses.
* Metrics (paired vs production, game-day block bootstrap B = 4,000): MAE vs close, MAE vs final, cover/over Brier
  and Log-Loss at the closing line (production Student-t pricing, prior 0.65 at the line), CLV at the ESPN opener
  for |fair - open| >= the production edge threshold, and the underdog / OVER share of those triggers.
* Gate: ship iff a pooled metric among {MAE close, MAE final, Brier, CLV} improves significantly, that metric does
  not get worse in either test season, and none of {MAE close, MAE final, Brier, Log-Loss, CLV} is significantly
  worse. Moving toward the close while worsening vs the final / Brier (the rejected NBA S-1 prior) fails the gate.

NFL (`--nfl`, same grid, selection and gate; test 2021-2026, season-week bootstrap B = 4,000, a gain must hold in
>= 4 of 6 test seasons as in the shipped NFL harnesses): spreads/ML on the `scripts/eval_nfl_rest_oos.py` replay
(points ridge + injuries + shipped rest adjustment, mu = +NFL_POINTS_HFA home-margin convention, 0 at neutral sites;
no spread opener -> no CLV), totals on the `scripts/eval_nfl_totals_ridge_oos.py` replay (shipped ridge config and
fixed mapping + shipped rest total adjustment; AN opener cache absent -> no CLV). NHL margin dispersion was already
selected by its own nested walk-forward (NHL_MARGIN_SKILL_SCALE = 2.0, k_m grid 1.0-2.25) and is out of scope.

Usage: .venv/bin/python scripts/eval_fair_expansion_oos.py && .venv/bin/python scripts/eval_fair_expansion_oos.py --nfl
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.settings import settings  # noqa: E402
from engine.probability import (  # noqa: E402
    MARGIN_STD_BY_SPORT,
    OPENING_PRIOR_WEIGHT_BY_SPORT,
    STUDENT_T_DF_BY_SPORT,
    _student_t_cdf_exact,
)

OUT_JSON = _ROOT / "validation" / "fair_expansion_oos_results.json"
B_GRID: tuple[float, ...] = (1.00, 1.10, 1.20, 1.30, 1.40, 1.50, 1.60)
B_BOOT = 4000
SEED = 7
ROLL_MU_GAMES = 300
PROV_RANK = {"The Odds API consensus": 0, "ESPN BET": 1, "DraftKings": 2, "Draft Kings": 3}


# --------------------------------------------------------------------------------------------- statistics
def _groups(dates: list[str]) -> list[np.ndarray]:
    idx: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(dates):
        idx[d].append(i)
    return [np.array(v, dtype=np.int64) for v in idx.values()]


def _boot_diff(dates: list[str], va: np.ndarray, ma: np.ndarray, vb: np.ndarray, mb: np.ndarray) -> dict[str, Any]:
    """mean(va | ma) - mean(vb | mb) with a game-day block bootstrap (B = 4,000)."""
    g = _groups(dates)
    sa = np.array([(va * ma)[x].sum() for x in g])
    ca = np.array([ma[x].sum() for x in g], dtype=float)
    sb = np.array([(vb * mb)[x].sum() for x in g])
    cb = np.array([mb[x].sum() for x in g], dtype=float)
    if ca.sum() == 0 or cb.sum() == 0:
        return {"delta": None, "ci_95": None, "significant": False, "n_cand": int(ca.sum()), "n_base": int(cb.sum())}
    rng = np.random.default_rng(SEED)
    pk = rng.integers(0, len(g), size=(B_BOOT, len(g)))
    bs = sa[pk].sum(1) / np.maximum(ca[pk].sum(1), 1.0) - sb[pk].sum(1) / np.maximum(cb[pk].sum(1), 1.0)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {
        "delta": round(float(sa.sum() / ca.sum() - sb.sum() / cb.sum()), 5),
        "ci_95": [round(float(lo), 5), round(float(hi), 5)],
        "significant": bool(lo > 0 or hi < 0),
        "n_cand": int(ca.sum()),
        "n_base": int(cb.sum()),
    }


def _p_home_cover(fair: float, line: float) -> float | None:
    """No-push home cover prob at `line` as production prices NBA spreads (Student-t, prior 0.65 at the line)."""
    sigma, df, pw = MARGIN_STD_BY_SPORT["NBA"], STUDENT_T_DF_BY_SPORT["NBA"], OPENING_PRIOR_WEIGHT_BY_SPORT["NBA"]
    eff = (1.0 - pw) * float(fair) + pw * float(line)
    scale = sigma * math.sqrt((df - 2.0) / df)
    neg = round(-float(line), 6)
    p_win = 1.0 - _student_t_cdf_exact((math.floor(neg) + 0.5 + eff) / scale, df)
    p_loss = _student_t_cdf_exact((math.ceil(neg) - 0.5 + eff) / scale, df)
    den = p_win + p_loss
    return p_win / den if den > 0 else None


# --------------------------------------------------------------------------------------------- generic nested driver
def _nested(
    rows: list[dict[str, Any]],
    seasons: list[str],
    mu_of: Callable[[list[dict[str, Any]]], float | None],
    paired: Callable[[list[dict[str, Any]], str, str], dict[str, Any]],
    ship_metrics: tuple[str, ...],
    harm_metrics: tuple[str, ...],
    min_consistent: int | None = None,
    out_key: str = "exp",
    first_test: int = 1,
) -> dict[str, Any]:
    """rows carry 'prod', 'close', 'season' (and 'mu' when mu_of returns None); adds `out_key` (nested pick).

    A significant pooled gain must hold (delta not worse) in >= `min_consistent` test seasons (default: all).
    """
    by_s = {s: [r for r in rows if r["season"] == s] for s in seasons}
    folds = []
    for i, s in enumerate(seasons[first_test:], start=first_test):
        train = [r for ss in seasons[:i] for r in by_s[ss]]
        mu = mu_of(train)

        def _m(r: dict[str, Any]) -> float:
            return float(r["mu"]) if mu is None else mu

        def mae(rs: list[dict[str, Any]], b: float) -> float:
            return float(np.mean([abs(_m(r) + b * (r["prod"] - _m(r)) - r["close"]) for r in rs]))

        scores = {b: round(mae(train, b), 5) for b in B_GRID}
        b_sel = min(B_GRID, key=lambda b: (scores[b], b))
        for r in by_s[s]:
            r[out_key] = round(_m(r) + b_sel * (r["prod"] - _m(r)), 2)
        folds.append({"test_season": s, "train_seasons": seasons[:i], "mu": "per game" if mu is None else round(mu, 3),
                      "selected_b": b_sel, "train_mae_vs_close_by_b": scores,
                      "test_vs_production": paired(by_s[s], out_key, "prod")})
    test = [r for s in seasons[first_test:] for r in by_s[s]]
    pooled = paired(test, out_key, "prod")

    def _good(m: str, d: dict[str, Any]) -> bool:  # improvement direction: CLV up, everything else down
        return d["delta"] is not None and ((d["delta"] > 0) if m.startswith("clv") else (d["delta"] < 0))

    gains = [m for m in ship_metrics if pooled[m]["significant"] and _good(m, pooled[m])]
    worse = [m for m in harm_metrics if pooled[m]["significant"] and not _good(m, pooled[m])]
    need = len(folds) if min_consistent is None else min_consistent
    consistent = [
        m for m in gains
        if sum(1 for f in folds if m in f["test_vs_production"] and f["test_vs_production"][m]["delta"] is not None
               and ((f["test_vs_production"][m]["delta"] >= 0) if m.startswith("clv") else (f["test_vs_production"][m]["delta"] <= 0)))
        >= need
    ]
    reasons = []
    if not gains:
        reasons.append("no significant pooled gain")
    for m in gains:
        if m not in consistent:
            reasons.append(f"{m}: not better in >= {need} of {len(folds)} test seasons")
    if worse:
        reasons.append(f"significantly worse: {worse}")
    decision = "ship" if consistent and not worse else "rejected"
    return {"n_test": len(test), "folds": folds, "pooled_vs_production": pooled,
            "gate": {"significant_gains": gains, "consistent_gains": consistent, "significantly_worse": worse,
                     "reasons": reasons or ["all gate conditions met"]}, "decision": decision}


# --------------------------------------------------------------------------------------------- NBA spreads
def _espn_spread_open_close() -> dict[str, tuple[float, float]]:
    from scripts.eval_nba_injury_oos import SEASONS, _fetch_parquet

    out: dict[str, tuple[int, float, float]] = {}
    for yr, _ in SEASONS:
        bet = _fetch_parquet(f"betting_lines_{yr}", f"https://basketball-data.billmill.org/nba/espn/betting_lines/season={yr}/data.parquet")
        for r in bet.to_dicts():
            if r.get("open_spread") is None or r.get("close_spread") is None:
                continue
            gid, rk = str(r["game_id"]), PROV_RANK.get(str(r.get("provider") or ""), 9)
            if gid not in out or rk < out[gid][0]:
                out[gid] = (rk, float(r["open_spread"]), float(r["close_spread"]))
    return {g: (v[1], v[2]) for g, v in out.items()}


def _paired_spreads(rows: list[dict[str, Any]], kc: str, kb: str) -> dict[str, Any]:
    dates = [r["date"] for r in rows]
    n = len(rows)
    one = np.ones(n)
    c = np.array([r[kc] for r in rows])
    b = np.array([r[kb] for r in rows])
    close = np.array([r["close"] for r in rows])
    final = np.array([-r["actual_home_margin"] for r in rows])
    out: dict[str, Any] = {"n": n}
    out["mae_vs_close"] = _boot_diff(dates, np.abs(c - close), one, np.abs(b - close), one)
    out["mae_vs_final"] = _boot_diff(dates, np.abs(c - final), one, np.abs(b - final), one)
    br_c, br_b, ll_c, ll_b, m = (np.zeros(n) for _ in range(5))
    for i, r in enumerate(rows):
        cover = -r["actual_home_margin"] < r["close"]  # home covers when the home margin beats -close
        if -r["actual_home_margin"] == r["close"]:
            continue
        y = 1.0 if cover else 0.0
        pc = min(max(_p_home_cover(c[i], r["close"]) or 0.5, 1e-6), 1 - 1e-6)
        pb = min(max(_p_home_cover(b[i], r["close"]) or 0.5, 1e-6), 1 - 1e-6)
        br_c[i], br_b[i] = (pc - y) ** 2, (pb - y) ** 2
        ll_c[i] = -(y * math.log(pc) + (1 - y) * math.log(1 - pc))
        ll_b[i] = -(y * math.log(pb) + (1 - y) * math.log(1 - pb))
        m[i] = 1.0
    out["cover_brier"] = _boot_diff(dates, br_c, m, br_b, m)
    out["cover_log_loss"] = _boot_diff(dates, ll_c, m, ll_b, m)
    thr = float(settings.nba_edge_threshold)
    clv = {k: (np.zeros(n), np.zeros(n), np.zeros(n)) for k in (kc, kb)}  # value, mask, dog
    for i, r in enumerate(rows):
        if r.get("open") is None:
            continue
        for k in (kc, kb):
            f = r[k]
            if abs(f - r["open"]) < thr:
                continue
            home = f < r["open"]
            clv[k][0][i] = (r["open"] - r["oc_close"]) if home else (r["oc_close"] - r["open"])
            clv[k][1][i] = 1.0
            side_line = r["open"] if home else -r["open"]
            clv[k][2][i] = 1.0 if side_line > 0 else 0.0
    out["clv_at_open_pts"] = _boot_diff(dates, clv[kc][0], clv[kc][1], clv[kb][0], clv[kb][1])
    for lab, k in (("cand", kc), ("base", kb)):
        t = clv[k][1].sum()
        out[f"underdog_share_pct_{lab}"] = round(100.0 * float(clv[k][2].sum() / t), 2) if t else None
    return out


def run_nba_spreads() -> dict[str, Any]:
    import scripts.eval_nba_cloud_ridge_oos as cr
    import scripts.eval_nba_large_edges_oos as le
    from ingestors.stats_nba import (
        NBA_CLOUD_RIDGE_ALPHA,
        NBA_CLOUD_RIDGE_BASE_WEIGHT,
        NBA_CLOUD_RIDGE_HALF_LIFE_DAYS,
        NBA_CLOUD_RIDGE_RAMP_GAMES,
        NBA_CLOUD_RIDGE_WEIGHT,
    )
    from scripts.eval_nba_injury_oos import SEASONS

    le.CURR_SHRINK = cr.PROD_TOTAL_SHRINK
    base_recs, parity = le._collect_causal_dataset()
    margins = cr._collect_candidate_margins()
    oc = _espn_spread_open_close()
    prod_cfg = (NBA_CLOUD_RIDGE_ALPHA, NBA_CLOUD_RIDGE_HALF_LIFE_DAYS, NBA_CLOUD_RIDGE_BASE_WEIGHT, NBA_CLOUD_RIDGE_WEIGHT, NBA_CLOUD_RIDGE_RAMP_GAMES)
    rows = []
    for r in base_recs:
        m = margins.get(r["game_id"])
        close = r["espn_close"] if r["espn_close"] is not None else r["an_close"]
        if m is None or close is None:
            continue
        o = oc.get(str(r["game_id"]))
        rows.append({
            "season": r["season"], "date": r["date"], "close": float(close),
            "actual_home_margin": float(r["actual_home_margin"]),
            "prod": cr._cand_fair(float(r["sp_by_k"][cr.PROD_K]), m, *prod_cfg),
            "open": o[0] if o else None, "oc_close": o[1] if o else None,
        })
    corr = float(np.corrcoef([r["prod"] for r in rows if r["open"] is not None], [r["open"] for r in rows if r["open"] is not None])[0, 1])
    assert corr > 0.5, corr  # sign convention of the ESPN opener matches the home-spread fair line
    hca = float(settings.nba_home_court_advantage)
    res = _nested(
        rows, [lbl for _, lbl in SEASONS], lambda _train: -hca, _paired_spreads,
        ship_metrics=("mae_vs_close", "mae_vs_final", "cover_brier", "clv_at_open_pts"),
        harm_metrics=("mae_vs_close", "mae_vs_final", "cover_brier", "cover_log_loss", "clv_at_open_pts"),
    )
    res["parity"] = {"production_replay": parity, "fair_vs_espn_open_corr": round(corr, 4)}
    res["mu"] = f"-nba_home_court_advantage = {-hca}"
    res["n_rows"] = len(rows)
    return res


# --------------------------------------------------------------------------------------------- NBA totals
def run_nba_totals() -> dict[str, Any]:
    import scripts.eval_nba_totals_sos_oos as sos
    from scripts.eval_nba_injury_oos import SEASONS

    def hook(rows: list[dict[str, Any]], prod_key: str) -> dict[str, Any]:
        for r in rows:
            r["prod"] = r[prod_key]

        def paired(rs: list[dict[str, Any]], kc: str, kb: str) -> dict[str, Any]:
            p = sos._paired_block(rs, kc, kb)  # MAE close/final, over Brier/LL, 1H MAE, CLV at the ESPN opener (B = 4,000)
            out = {k: {"delta": v["delta"], "ci_95": v["ci_95"], "significant": v["significant"]}
                   for k, v in p.items() if isinstance(v, dict) and "delta" in v and k != "clv_at_open"}
            clv = p["clv_at_open"]
            out["clv_at_open_pts"] = {"delta": clv.get("delta_clv_pts"), "ci_95": clv.get("ci_95"),
                                      "significant": bool(clv.get("significant")), "n_cand": clv.get("n_bets_cand"),
                                      "n_base": clv.get("n_bets_base")}
            thr = float(settings.nba_total_edge_threshold)
            for lab, k in (("cand", kc), ("base", kb)):
                trig = [r for r in rs if r["open"] is not None and abs(r[k] - r["open"]) >= thr]
                out[f"over_share_pct_{lab}"] = round(100.0 * sum(r[k] > r["open"] for r in trig) / len(trig), 2) if trig else None
            out["n"] = len(rs)
            return out

        ship = ("mae_vs_close", "mae_vs_final", "over_brier", "clv_at_open_pts")
        harm = ("mae_vs_close", "mae_vs_final", "over_brier", "over_log_loss", "mae_1h_vs_final_1h", "clv_at_open_pts")
        seasons = [lbl for _, lbl in SEASONS]
        res = _nested(rows, seasons, lambda train: float(np.mean([r["prod"] for r in train])), paired, ship, harm)
        # Post-hoc sensitivity (NOT pre-registered, cannot ship on its own): the pre-registered mu (training-season mean)
        # ignores league-level drift between seasons, so re-centre on a causal rolling mean of the production fair
        # total (last ROLL_MU_GAMES games up to and including the game day; fair lines are pre-game information).
        order = sorted(range(len(rows)), key=lambda i: rows[i]["date"])
        by_day: dict[str, list[int]] = defaultdict(list)
        for i in order:
            by_day[rows[i]["date"]].append(i)
        hist: list[float] = []
        for d in sorted(by_day):
            hist.extend(rows[i]["prod"] for i in by_day[d])
            m = float(np.mean(hist[-ROLL_MU_GAMES:]))
            for i in by_day[d]:
                rows[i]["mu"] = m
        res["sensitivity_rolling_mu"] = _nested(rows, seasons, lambda _t: None, paired, ship, harm, out_key="exp_roll")
        res["sensitivity_rolling_mu"]["note"] = f"post-hoc, causal rolling mean of the last {ROLL_MU_GAMES} production fair totals"
        res["production_config"] = prod_key
        res["mu"] = "mean production fair total over the fold's training seasons"
        res["n_rows"] = len(rows)
        return res

    assert sos.N_BOOT == B_BOOT, sos.N_BOOT
    sos.ROWS_HOOK = hook
    try:
        return sos.run_audit(write_json=False)
    finally:
        sos.ROWS_HOOK = None


# --------------------------------------------------------------------------------------------- NFL
NFL_TEST_SEASONS: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026)
NFL_MIN_CONSISTENT = 4  # same consistency rule as the shipped NFL harnesses (>= 4 of 6 test seasons)


def _nfl_compare_factory(compare: Callable[..., dict[str, Any]], pair: Callable[[str], Any]) -> Callable[[list[dict[str, Any]], str, str], dict[str, Any]]:
    def paired(rs: list[dict[str, Any]], kc: str, kb: str) -> dict[str, Any]:
        out = compare(rs, pair(kc), pair(kb))
        return {k: v for k, v in out.items() if not isinstance(v, dict) or "delta" in v}
    return paired


def run_nfl_spreads() -> dict[str, Any]:
    """Spread/ML margin from `scripts/eval_nfl_rest_oos.py` (points ridge + injuries + shipped rest adjustment)."""
    import scripts.eval_nfl_rest_oos as rs
    from engine.fair_line import nfl_rest_adjustments
    from engine.ridge_ratings import NFL_POINTS_HFA

    rows, parity = rs._build_rows()
    assert parity["production_end_to_end_parity_max_abs_pts"] <= 0.01, parity
    rows = [r for r in rows if r["spread_line"] is not None]
    for r in rows:
        ma, _ = nfl_rest_adjustments(r["home_rest"], r["away_rest"])
        r["prod"] = r["prod_margin"] + ma  # production margin incl. shipped NFL_REST_COEFS (home-margin convention)
        r["close"] = float(r["spread_line"])  # nflverse spread_line = expected home margin
        r["mu"] = 0.0 if r["g"]["is_neutral"] else NFL_POINTS_HFA
        r["date"] = r["block"]
    paired = _nfl_compare_factory(rs._compare, lambda k: (k, "prod_total"))
    seasons = sorted({r["season"] for r in rows})
    res = _nested(
        rows, seasons, lambda _t: None, paired,
        ship_metrics=("spread_mae_vs_close", "spread_mae_vs_final", "cover_brier", "ml_brier"),
        harm_metrics=("spread_mae_vs_close", "spread_mae_vs_final", "cover_brier", "cover_logloss", "ml_brier", "ml_logloss"),
        min_consistent=NFL_MIN_CONSISTENT, first_test=seasons.index(NFL_TEST_SEASONS[0]),
    )
    res["parity"] = parity
    res["mu"] = f"home margin convention: +NFL_POINTS_HFA = {NFL_POINTS_HFA} (0 at neutral sites)"
    res["notes"] = ["no spread opener in nflverse games.csv: spread CLV not measurable here",
                    "ML Brier/LL use the harness total (identical in both arms)"]
    res["n_rows"] = len(rows)
    return res


def run_nfl_totals() -> dict[str, Any]:
    """Fair total = shipped NFL totals ridge (fixed production mapping) + offsets + shipped rest total adjustment."""
    import scripts.eval_nfl_rest_oos as rs
    import scripts.eval_nfl_ratings_oos as nr
    import scripts.eval_nfl_totals_ridge_oos as tr
    from engine.fair_line import nfl_rest_adjustments
    from engine.ridge_ratings import (
        NFL_TOTAL_RIDGE_ALPHA,
        NFL_TOTAL_RIDGE_CARRYOVER,
        NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS,
        NFL_TOTAL_RIDGE_MAPPING,
        NFL_TOTAL_RIDGE_TARGETS,
    )

    by_season, teams, parity = tr._build()
    idx = {t: i for i, t in enumerate(teams)}
    feats = tuple(NFL_TOTAL_RIDGE_TARGETS)
    store: dict[str, dict[str, float]] = defaultdict(dict)
    for target in feats:
        for s in range(tr.FIT_FIRST_SEASON, 2027):
            end = tr.solve_end_of_season(by_season[s - 1], target, idx, NFL_TOTAL_RIDGE_ALPHA, NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS)
            pri = tr.prior_vector(end, NFL_TOTAL_RIDGE_CARRYOVER, len(idx))
            for g, p in zip(by_season[s], tr.replay_totals(by_season[s], target, idx, pri, NFL_TOTAL_RIDGE_ALPHA, NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS)):
                store[g["game_id"]][target] = float(p)
    rest = {str(r["game_id"]): (r.get("home_rest"), r.get("away_rest"))
            for r in nr._load_games().select(["game_id", "home_rest", "away_rest"]).to_dicts()}
    rows: list[dict[str, Any]] = []
    for s in range(tr.FIT_FIRST_SEASON, 2027):
        for g in by_season[s]:
            if not g["completed"] or g.get("prod_total") is None or g["total_line"] is None:
                continue
            r = dict(g)
            r["block"] = r["date"] = f"{s}_W{int(g['week']):02d}"
            r["act_total"] = g["home_score"] + g["away_score"]
            r["F"] = store[g["game_id"]]
            rows.append(r)
    coef = np.array([NFL_TOTAL_RIDGE_MAPPING["intercept"], NFL_TOTAL_RIDGE_MAPPING["indoor"]] + [NFL_TOTAL_RIDGE_MAPPING[t] for t in feats])
    for r, p in zip(rows, tr._predict(rows, feats, "F", coef)):
        hr, ar = rest.get(str(r["game_id"]), (None, None))
        r["prod"] = round(float(p) + nfl_rest_adjustments(hr, ar)[1], 2)
        r["close"] = float(r["total_line"])

    def paired(rs_: list[dict[str, Any]], kc: str, kb: str) -> dict[str, Any]:
        out = tr._compare(rs_, kc, kb)
        out = {k: v for k, v in out.items() if not isinstance(v, dict) or "delta" in v}
        thr = float(settings.nfl_total_edge_threshold)
        for lab, k in (("cand", kc), ("base", kb)):
            trig = [x for x in rs_ if abs(x[k] - x["close"]) >= thr]
            out[f"over_share_pct_vs_close_{lab}"] = round(100.0 * sum(x[k] > x["close"] for x in trig) / len(trig), 2) if trig else None
        return out

    seasons = sorted({r["season"] for r in rows})
    res = _nested(
        rows, seasons, lambda train: float(np.mean([r["prod"] for r in train])), paired,
        ship_metrics=("total_mae_vs_close", "total_mae_vs_final", "over_brier"),
        harm_metrics=("total_mae_vs_close", "total_mae_vs_final", "over_brier", "over_logloss", "total_1h_mae_vs_final"),
        min_consistent=NFL_MIN_CONSISTENT, first_test=seasons.index(NFL_TEST_SEASONS[0]),
    )
    res["parity"] = parity
    res["mu"] = "mean production fair total over the fold's training seasons"
    res["notes"] = ["AN totals opener cache absent in this environment: totals CLV not measured; "
                    "the over share is measured vs the closing total"]
    res["n_rows"] = len(rows)
    return res


def main_nfl() -> None:
    t0 = time.time()
    out = json.loads(OUT_JSON.read_text())
    out["nfl_spreads"] = run_nfl_spreads()
    print(f"nfl spreads done ({time.time() - t0:.0f}s)", flush=True)
    out["nfl_totals"] = run_nfl_totals()
    out["bootstrap_nfl"] = {"unit": "season-week", "B": 4000, "seed": 7}
    out["decisions"].update({k: out[k]["decision"] for k in ("nfl_spreads", "nfl_totals")})
    OUT_JSON.write_text(json.dumps(nr_clean(out), indent=2, default=str) + "\n", encoding="utf-8")
    _print(out, ("nfl_spreads", "nfl_totals"))


def nr_clean(o: Any) -> Any:
    import scripts.eval_nfl_ratings_oos as nr

    return nr._clean_json(o)


def _print(out: dict[str, Any], keys: tuple[str, ...]) -> None:
    for k in keys:
        r = out[k]
        print("==", k, r["decision"], r["gate"])
        print("  folds", [(f["test_season"], f["selected_b"]) for f in r["folds"]])
        for m, v in r["pooled_vs_production"].items():
            if isinstance(v, dict):
                print(f"  {m}: {v['delta']} {v['ci_95']}{' *' if v['significant'] else ''}")
            else:
                print(f"  {m}: {v}")
        if "sensitivity_rolling_mu" in r:
            sr = r["sensitivity_rolling_mu"]
            print("  [sensitivity rolling mu]", sr["decision"], sr["gate"], [(f["test_season"], f["selected_b"]) for f in sr["folds"]])
            for m, v in sr["pooled_vs_production"].items():
                if isinstance(v, dict):
                    print(f"    {m}: {v['delta']} {v['ci_95']}{' *' if v['significant'] else ''}")
    print(f"wrote {OUT_JSON}")


def main() -> None:
    t0 = time.time()
    out: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "description": __doc__.strip().splitlines()[0],
        "preregistration": __doc__.strip().split("\n\n")[1],
        "b_grid": list(B_GRID),
        "bootstrap": {"unit": "game day", "B": B_BOOT, "seed": SEED},
        "nba_spreads": run_nba_spreads(),
    }
    print(f"nba spreads done ({time.time() - t0:.0f}s)", flush=True)
    out["nba_totals"] = run_nba_totals()
    out["decisions"] = {k: out[k]["decision"] for k in ("nba_spreads", "nba_totals")}
    out["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    _print(out, ("nba_spreads", "nba_totals"))


if __name__ == "__main__":
    if "--nfl" in sys.argv[1:]:
        main_nfl()
    else:
        main()
