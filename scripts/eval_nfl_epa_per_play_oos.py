"""
Pre-registered gate (validation/nfl_epa_per_play_gate.md): nflverse EPA per play as an extra input of the NFL model.

Baselines: spreads `PROD_NFL_SPREAD_v1` (v1_points_ridge_rest_inj050), totals `PROD_NFL_TOTAL_v2`
(v2_ridge_passrush_rest_posinj). Candidate = baseline + OLS correction (residual vs the close, seasons < S only) on
four opponent-adjusted per-play ratings per team: off / def EPA per pass and per rush, built with the production
totals ridge solver and constants (half-life 16 weeks once, alpha 4, 0.9 x previous season). One config, no grid.

Decision per market: MAE vs close and E-01 CLV must BOTH improve with a 95% game-day bootstrap CI excluding zero, no
ugly fold, no guard significantly worse. CLV uses the ESPN BET opener of 2023-2024 only (see the gate, section 1).

Data: nflverse (CC-BY-4.0) through the caches of scripts/eval_nfl_ratings_oos.py; ESPN core API odds.
Output: validation/nfl_epa_per_play_oos_results.json
Usage: .venv/bin/python scripts/eval_nfl_epa_per_play_oos.py [--no-write]
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import scripts.eval_nfl_ratings_oos as nr  # noqa: E402
import scripts.eval_nfl_rest_oos as rs  # noqa: E402
import scripts.eval_nfl_totals_injury_parity_oos as tp  # noqa: E402
from config.settings import settings  # noqa: E402
from engine.fair_line import MAX_NFL_INJURY_CAP, NFL_INJURY_SPREAD_WEIGHT, nfl_rest_adjustments  # noqa: E402
from engine.model_versions import NFL_SIDE_MODEL_VERSION, NFL_TOTAL_MODEL_VERSION  # noqa: E402
from engine.ridge_ratings import (  # noqa: E402
    NFL_POINTS_EPA_SCALE,
    NFL_POINTS_HFA,
    NFL_POINTS_MARGIN_WEIGHT,
    NFL_POINTS_RIDGE_ALPHA,
    NFL_POINTS_RIDGE_HALF_LIFE_WEEKS,
    NFL_TOTAL_RIDGE_ALPHA,
    NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS,
    NFL_TOTAL_RIDGE_MU_H_PENALTY,
    NFL_TOTAL_RIDGE_TARGETS,
    nfl_franchise_key,
    nfl_preseason_prior,
    nfl_total_preseason_prior,
    solve_nfl_total_ratings,
)
from validation.clv_tracker import line_clv_symmetric  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nfl_epa_per_play_oos_results.json"
ESPN_CACHE = Path("/tmp/oddslock_audit_cache/espn_nfl_odds_raw.json")
ESPN_URL = "https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/events/{e}/competitions/{e}/odds?limit=50"
FIRST, LAST = 2018, 2026
TEST: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026)
CLV_SEASONS: tuple[int, ...] = (2023, 2024)
KINDS: tuple[str, ...] = ("pass", "rush")
FEATURES: tuple[str, ...] = ("off_epa_pass", "def_epa_pass", "off_epa_rush", "def_epa_rush")
B, SEED = 4000, 7
MIN_FOLD = 150
UGLY_MAE, UGLY_CLV = 0.05, -0.25


# ----------------------------------------------------------------------------------------------------- features
def per_play(pbp: pl.DataFrame) -> dict[tuple[str, str], dict[str, float]]:
    """(game_id, offense) -> EPA per pass play / per run play; same play filter as `_nfl_game_epa_split`."""
    plays = pbp.filter(
        pl.col("play_type").is_in(["pass", "run"]) & pl.col("epa").is_not_null() & pl.col("posteam").is_not_null()
    )
    out: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    agg = plays.group_by(["game_id", "posteam", "play_type"]).agg(pl.col("epa").sort().mean().alias("m"))
    for r in agg.to_dicts():
        out[(str(r["game_id"]), nfl_franchise_key(r["posteam"]))]["pass" if r["play_type"] == "pass" else "rush"] = float(r["m"])
    return out


def rate_rows(games: list[dict[str, Any]], rates: dict[tuple[str, str], dict[str, float]]) -> list[dict[str, Any]]:
    """Schedule rows in the shape of the production solver, with per-play rates in the pass / rush EPA fields."""
    out = []
    for g in games:
        if not g["completed"]:
            continue
        h, a = rates.get((g["game_id"], g["home_team"]), {}), rates.get((g["game_id"], g["away_team"]), {})
        out.append(dict(
            home_team=g["home_team"], away_team=g["away_team"], week=g["week"], is_neutral=g["is_neutral"],
            home_score=g["home_score"], away_score=g["away_score"], home_pass_epa=h.get("pass"), away_pass_epa=a.get("pass"),
            home_rush_epa=h.get("rush"), away_rush_epa=a.get("rush"),
        ))
    return out


def serve(cur: list[dict[str, Any]], prev: list[dict[str, Any]], week: int, teams: list[str]) -> dict[str, list[float]]:
    """What a live sync would compute: the production solver on the rows available for `week`."""
    sol = {k: solve_nfl_total_ratings(cur, k, nfl_total_preseason_prior(prev, k), target_week=week, teams=teams) for k in KINDS}
    return {t: [sol[k][s][t] for k in KINDS for s in ("off", "def")] for t in teams}  # type: ignore[index]


def replay(cur: list[dict[str, Any]], prev: list[dict[str, Any]], weeks: list[int], teams: list[str]) -> dict[int, dict[str, list[float]]]:
    """Independent incremental replay of the same ridge (one decayed normal matrix per season)."""
    n, ix = len(teams), {t: i for i, t in enumerate(teams)}
    d = 0.5 ** (1.0 / NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS)
    pen = np.r_[np.full(2 * n, NFL_TOTAL_RIDGE_ALPHA), np.full(2, NFL_TOTAL_RIDGE_MU_H_PENALTY)]
    out: dict[int, dict[str, list[float]]] = {w: {t: [0.0] * 4 for t in teams} for w in weeks}
    for j, k in enumerate(KINDS):
        pr = nfl_total_preseason_prior(prev, k)
        p = np.zeros(2 * n + 2)
        for t in teams:
            p[ix[t]], p[n + ix[t]] = pr["off"].get(t, 0.0), pr["def"].get(t, 0.0)  # type: ignore[union-attr]
        p[-2], p[-1] = pr["mu"], pr["hfa"]  # type: ignore[assignment]
        S, b, last = np.zeros((2 * n + 2, 2 * n + 2)), np.zeros(2 * n + 2), None
        for w in weeks:
            if last is not None:
                S, b = S * d ** (w - last), b * d ** (w - last)
                for g in (x for x in cur if x["week"] == last and x[f"home_{k}_epa"] is not None and x[f"away_{k}_epa"] is not None):
                    for o, de, hf, y in ((g["home_team"], g["away_team"], 0.0 if g["is_neutral"] else 1.0, g[f"home_{k}_epa"]),
                                         (g["away_team"], g["home_team"], 0.0, g[f"away_{k}_epa"])):
                        x = np.zeros(2 * n + 2)
                        x[[ix[o], n + ix[de], 2 * n]] = 1.0
                        x[-1] = hf
                        S += d ** (w - 1 - last) * np.outer(x, x)
                        b += d ** (w - 1 - last) * y * x
            th = np.linalg.solve(S + np.diag(pen), b + pen * p)
            for t in teams:
                out[w][t][2 * j], out[w][t][2 * j + 1] = float(th[ix[t]]), float(th[n + ix[t]])
            last = w
    return out


def features(by_season: dict[int, list[dict[str, Any]]], teams: list[str]) -> tuple[dict[tuple[int, int], dict[str, list[float]]], dict[str, Any]]:
    feats: dict[tuple[int, int], dict[str, list[float]]] = {}
    chk = {"train_serve_max_abs": 0.0, "train_serve_team_weeks": 0, "poison_max_abs": 0.0, "poison_team_weeks": 0,
           "date_pairs_checked": 0, "date_violations": 0}
    cols = ["game_id", "posteam", "play_type", "epa", "week"]
    pbp = {s: nr._load_pbp(s).select(cols) for s in range(FIRST - 1, LAST + 1)}
    full = {s: rate_rows(by_season[s], per_play(pbp[s])) for s in pbp}
    for s in range(FIRST, LAST + 1):
        weeks = sorted({int(g["week"]) for g in by_season[s]})
        rep = replay(full[s], full[s - 1], weeks, teams)
        for w in weeks:
            feats[(s, w)] = rep[w]
            cut = rate_rows([g for g in by_season[s] if g["week"] < w], per_play(pbp[s].filter(pl.col("week") < w)))
            live = serve(cut, full[s - 1], w, teams)
            bad = pbp[s].with_columns(pl.when(pl.col("week") >= w).then(pl.lit(1e6)).otherwise(pl.col("epa")).alias("epa"))
            poisoned = rate_rows(by_season[s], per_play(bad))
            pois = replay(poisoned, full[s - 1], [x for x in weeks if x <= w], teams)[w]
            for t in teams:
                chk["train_serve_max_abs"] = max(chk["train_serve_max_abs"], float(np.max(np.abs(np.subtract(live[t], rep[w][t])))))
                chk["poison_max_abs"] = max(chk["poison_max_abs"], float(np.max(np.abs(np.subtract(pois[t], rep[w][t])))))
            chk["train_serve_team_weeks"] += len(teams)
            chk["poison_team_weeks"] += len(teams)
            used = [g["gameday"] for g in by_season[s] if g["week"] < w and g["completed"]]
            if used:
                for g in by_season[s]:
                    if g["week"] == w:
                        chk["date_pairs_checked"] += 1
                        chk["date_violations"] += int(max(used) >= g["gameday"])
    return feats, chk


# ----------------------------------------------------------------------------------------------------- ESPN lines
def _espn_raw() -> dict[str, Any]:
    if ESPN_CACHE.exists():
        return json.loads(ESPN_CACHE.read_text())
    rows = [r for r in nr._load_games().to_dicts() if r["season"] >= 2023 and r["home_score"] is not None and r["espn"]]

    def get(r: dict[str, Any]) -> tuple[str, Any]:
        for k in range(4):
            try:
                with urllib.request.urlopen(ESPN_URL.format(e=r["espn"]), timeout=25) as resp:
                    return str(r["game_id"]), json.load(resp).get("items", [])
            except Exception:
                time.sleep(1.5 * (k + 1))
        return str(r["game_id"]), []

    with ThreadPoolExecutor(6) as ex:
        out = dict(ex.map(get, rows))
    ESPN_CACHE.parent.mkdir(parents=True, exist_ok=True)
    ESPN_CACHE.write_text(json.dumps(out))
    return out


def _num(x: Any) -> float | None:
    s = str((x or {}).get("american") or (x or {}).get("alternateDisplayValue") or "").upper().replace("+", "")
    if s in ("EVEN", "PK"):
        return 100.0 if s == "EVEN" else 0.0
    try:
        return float(s)
    except ValueError:
        return None


def espn_lines() -> dict[str, dict[str, dict[str, float | None]]]:
    out = {}
    for gid, items in _espn_raw().items():
        it = next((i for i in items if str(i["provider"]["id"]) == "58"), None)
        if it is None:
            continue
        h, a = it.get("homeTeamOdds") or {}, it.get("awayTeamOdds") or {}
        out[gid] = {
            st: {"hs": _num((h.get(st) or {}).get("pointSpread")), "hp": _num((h.get(st) or {}).get("spread")),
                 "ap": _num((a.get(st) or {}).get("spread")), "t": _num((it.get(st) or {}).get("total")),
                 "ov": _num((it.get(st) or {}).get("over")), "un": _num((it.get(st) or {}).get("under"))}
            for st in ("open", "close")
        }
    return out


def _clv(line: dict[str, dict[str, float | None]] | None, fair: float, market: str) -> float | None | str:
    """E-01 CLV of the arm's lean at the opener; None = no trigger, 'na' = opener / close without both prices."""
    ks = ("hs", "hp", "ap") if market == "spread" else ("t", "ov", "un")
    if line is None or any(line[st][k] is None for st in ("open", "close") for k in ks):
        return "na"
    o, c = ([float(line[st][k]) for k in ks] for st in ("open", "close"))  # type: ignore[arg-type]
    if market == "spread":
        edge = fair + o[0]
        if abs(edge) < settings.nfl_edge_threshold - 1e-9:
            return None
        if edge > 0:
            return line_clv_symmetric(o[0], o[1], o[2], c[0], c[1], c[2], "NFL")[1]
        return line_clv_symmetric(-o[0], o[2], o[1], -c[0], c[2], c[1], "NFL")[1]
    edge = fair - o[0]
    if abs(edge) < settings.nfl_total_edge_threshold - 1e-9:
        return None
    ov = edge > 0
    s, p = (1, 2) if ov else (2, 1)
    return line_clv_symmetric(o[0], o[s], o[p], c[0], c[s], c[p], "NFL", is_total=True, is_over=ov)[1]


# ----------------------------------------------------------------------------------------------------- bootstrap
def boot_ratio(blocks: list[str], cnum: np.ndarray, cden: np.ndarray, bnum: np.ndarray, bden: np.ndarray) -> tuple[float, float, float]:
    """Paired block bootstrap of sum(cnum)/sum(cden) - sum(bnum)/sum(bden)."""
    keys, inv = np.unique(np.array(blocks), return_inverse=True)
    A = np.array([np.bincount(inv, weights=v, minlength=len(keys)) for v in (cnum, cden, bnum, bden)])
    ix = np.random.default_rng(SEED).integers(0, len(keys), size=(B, len(keys)))
    s = A[:, ix].sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        bt = s[0] / s[1] - s[2] / s[3]
    lo, hi = np.nanpercentile(bt, [2.5, 97.5])
    return float(cnum.sum() / cden.sum() - bnum.sum() / bden.sum()), float(lo), float(hi)


def cmp_loss(rows: list[dict[str, Any]], lc: np.ndarray, lb: np.ndarray) -> dict[str, Any]:
    ok = ~np.isnan(lc) & ~np.isnan(lb)
    one = np.ones(int(ok.sum()))
    r = [x for x, o in zip(rows, ok) if o]
    d, lo, hi = boot_ratio([x["day"] for x in r], lc[ok], one, lb[ok], one)
    _, wlo, whi = boot_ratio([x["block"] for x in r], lc[ok], one, lb[ok], one)
    return {"n": len(r), "base": round(float(lb[ok].mean()), 5), "cand": round(float(lc[ok].mean()), 5), "delta": round(d, 5),
            "ci_95": [round(lo, 5), round(hi, 5)], "ci_95_week_blocks": [round(wlo, 5), round(whi, 5)],
            "sig_better": hi < 0.0, "sig_worse": lo > 0.0}


def cmp_clv(rows: list[dict[str, Any]], cand: str, base: str, market: str) -> dict[str, Any]:
    v = [(_clv(r["espn"], r[cand], market), _clv(r["espn"], r[base], market)) for r in rows]
    keep = [i for i, x in enumerate(v) if x[0] != "na"]
    if not keep:
        return {"n_games": 0}
    r = [rows[i] for i in keep]
    m = np.array([[np.nan if x is None else float(x) for x in v[i]] for i in keep])
    num, den = np.nan_to_num(m), (~np.isnan(m)).astype(float)
    a = (num[:, 0], den[:, 0], num[:, 1], den[:, 1])
    d, lo, hi = boot_ratio([x["day"] for x in r], *a)
    _, wlo, whi = boot_ratio([x["block"] for x in r], *a)
    return {"n_games": len(r), "n_triggers_base": int(den[:, 1].sum()), "n_triggers_cand": int(den[:, 0].sum()),
            "base": round(float(np.nanmean(m[:, 1])), 4), "cand": round(float(np.nanmean(m[:, 0])), 4), "delta": round(d, 4),
            "ci_95": [round(lo, 4), round(hi, 4)], "ci_95_week_blocks": [round(wlo, 4), round(whi, 4)],
            "sig_better": lo > 0.0, "sig_worse": hi < 0.0}


# ----------------------------------------------------------------------------------------------------- run
def load_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    games = nr.prepare_dataset()["games"]
    by_season: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for g in games:
        by_season[g["season"]].append(g)
    teams = sorted({g["home_team"] for g in games})
    sched = {str(r["game_id"]): r for r in nr._load_games().select(["game_id", "home_rest", "away_rest", "weekday"]).to_dicts()}

    feats, chk = features(by_season, teams)
    tot_rows, tot_par, _ = tp.build()
    tot = {r["game_id"]: r for r in tot_rows}
    espn = espn_lines()

    sa_map, preds = {}, {}
    for s in range(FIRST, LAST + 1):
        sa_map[s] = nr.SeasonArrays(sorted(by_season[s], key=lambda x: (x["week"], x["game_id"])), teams)
        prior = nfl_preseason_prior([g for g in by_season[s - 1] if g["completed"]])
        preds[(0, s)] = nr.replay_season(sa_map[s], prior, NFL_POINTS_RIDGE_ALPHA, NFL_POINTS_RIDGE_HALF_LIFE_WEEKS,
                                         NFL_POINTS_MARGIN_WEIGHT, NFL_POINTS_EPA_SCALE, NFL_POINTS_HFA)
    spread_par = nr._production_parity(nr._load_games(), sa_map, preds, 0)

    monday: dict[tuple[int, int], set[str]] = defaultdict(set)
    for g in games:
        if sched[g["game_id"]]["weekday"] == "Monday":
            monday[(g["season"], g["week"])] |= {g["home_team"], g["away_team"]}
    rows: list[dict[str, Any]] = []
    skipped = Counter()
    for s in range(FIRST, LAST + 1):
        for i, g in enumerate(sa_map[s].games):
            if not g["completed"]:
                continue
            t = tot.get(g["game_id"])
            if g["spread_line"] is None or g["total_line"] is None or t is None:
                skipped[str(s)] += 1
                continue
            rest = nfl_rest_adjustments(sched[g["game_id"]]["home_rest"], sched[g["game_id"]]["away_rest"])[0]
            inj = NFL_INJURY_SPREAD_WEIGHT * (min(g["inj_a"], MAX_NFL_INJURY_CAP) - min(g["inj_h"], MAX_NFL_INJURY_CAP))
            m0 = float(preds[(0, s)][i])
            fh, fa = np.array(feats[(s, g["week"])][g["home_team"]]), np.array(feats[(s, g["week"])][g["away_team"]])
            c = t["comp"]
            rows.append({
                "g": g, "game_id": g["game_id"], "season": s, "week": g["week"], "day": g["gameday"], "block": f"{s}_W{g['week']:02d}",
                "act_margin": g["home_score"] - g["away_score"], "act_total": g["home_score"] + g["away_score"],
                "spread_line": g["spread_line"], "total_line": g["total_line"],
                "x_spread": fh - fa, "x_total": np.r_[1.0, fh + fa],
                "z_spread": np.array([m0 - (0.0 if g["is_neutral"] else NFL_POINTS_HFA)]),
                "z_total": np.array([1.0, float(t["is_indoor"])] + [t["F"][k] for k in NFL_TOTAL_RIDGE_TARGETS]),
                "m_prod": m0 + inj + rest, "m_prod_entry": m0 + rest,
                "t_raw": t["strength"] + sum(c.values()), "t_raw_entry": t["strength"] + c["pace_adj"] + c["rz_adj"] + c["rest_total_adj"],
                "t_prod": t["prod_total"], "espn": espn.get(g["game_id"]) if s in CLV_SEASONS else None,
                "after_monday": bool({g["home_team"], g["away_team"]} & monday.get((s, g["week"] - 1), set())),
            })
    null_total = max(abs(round(r["t_raw"], 1) - r["t_prod"]) for r in rows)
    pre = {
        "spread_end_to_end_max_abs": spread_par,
        "total_vs_engine_max_abs": tot_par["p1_component_sum_vs_engine_max_abs"], "total_games_checked": tot_par["p1_games_checked"],
        "null_candidate_total_max_abs": null_total, **chk, "completed_games_skipped_by_season": dict(skipped),
    }
    pre["pass"] = bool(
        spread_par <= 0.01 and tot_par["p1_component_sum_vs_engine_max_abs"] == 0.0 and tot_par["p1_games_checked"] > 0 and null_total == 0.0
        and chk["train_serve_max_abs"] <= 1e-9 and chk["train_serve_team_weeks"] > 0 and chk["poison_max_abs"] == 0.0
        and chk["poison_team_weeks"] > 0 and chk["date_violations"] == 0 and chk["date_pairs_checked"] > 0
    )
    return rows, pre


def fit_apply(rows: list[dict[str, Any]], xk: str, market: str, out: str) -> dict[str, list[float]]:
    line, prod = ("spread_line", "m_prod") if market == "spread" else ("total_line", "t_raw")
    coefs = {}
    for S in TEST:
        tr = [r for r in rows if r["season"] < S]
        b = np.linalg.lstsq(np.array([r[xk] for r in tr]), np.array([r[line] - r[prod] for r in tr]), rcond=None)[0]
        coefs[str(S)] = [round(float(v), 4) for v in b]
        for r in rows:
            if r["season"] == S:
                adj = float(r[xk] @ b)
                r[out] = r[prod] + adj if market == "spread" else round(r[prod] + adj, 1)
                r[out + "_entry"] = r[prod + "_entry"] + adj if market == "spread" else round(r[prod + "_entry"] + adj, 1)
    return coefs


def evaluate(rows: list[dict[str, Any]], market: str, cand: str) -> dict[str, Any]:
    base = "m_prod" if market == "spread" else "t_prod"

    def losses(k: str) -> dict[str, np.ndarray]:
        L = rs._losses(rows, k, "t_prod") if market == "spread" else rs._losses(rows, "m_prod", k)
        pre = ("spread_", "cover_") if market == "spread" else ("total_", "over_")
        L = {a: v for a, v in L.items() if a.startswith(pre)}
        if market == "spread":
            L.update(rs._ml_losses(rows, k, "t_prod"))
        return L

    lc, lb = losses(cand), losses(base)
    primary = f"{market}_mae_vs_close"
    season = np.array([r["season"] for r in rows])
    folds = {}
    for S in TEST:
        ix = np.where(season == S)[0]
        rs_ = [rows[i] for i in ix]
        folds[str(S)] = {"n": len(rs_), "mae_vs_close": cmp_loss(rs_, lc[primary][ix], lb[primary][ix]),
                         "mae_vs_final": cmp_loss(rs_, lc[f"{market}_mae_vs_final"][ix], lb[f"{market}_mae_vs_final"][ix])}
        if S in CLV_SEASONS:
            folds[str(S)]["clv_e01"] = cmp_clv(rs_, cand + "_entry", "m_prod_entry" if market == "spread" else "t_prod_entry", market)
    clv_rows = [r for r in rows if r["season"] in CLV_SEASONS]
    be = "m_prod_entry" if market == "spread" else "t_prod_entry"
    return {"primary": primary, "metrics": {k: cmp_loss(rows, lc[k], lb[k]) for k in lc}, "clv_e01": cmp_clv(clv_rows, cand + "_entry", be, market),
            "clv_e01_excluding_teams_after_monday": cmp_clv([r for r in clv_rows if not r["after_monday"]], cand + "_entry", be, market), "folds": folds}


def decide(res: dict[str, Any], pre_ok: bool) -> dict[str, Any]:
    mae, clv, f = res["metrics"][res["primary"]], res["clv_e01"], res["folds"]
    guards = [k for k, v in res["metrics"].items() if k != res["primary"] and v["sig_worse"]]
    rules = {
        "1_mae_vs_close_ci_below_0": mae["sig_better"],
        "2_clv_e01_ci_above_0": clv["sig_better"],
        "3_mae_folds": sum(v["mae_vs_close"]["delta"] <= 0 for v in f.values()) >= 4
        and all(v["mae_vs_close"]["delta"] <= UGLY_MAE and not v["mae_vs_close"]["sig_worse"] for v in f.values()),
        "4_clv_folds": all(f[str(s)]["clv_e01"]["delta"] >= UGLY_CLV and not f[str(s)]["clv_e01"]["sig_worse"] for s in CLV_SEASONS),
        "5_no_guard_sig_worse": not guards,
    }
    minimum = all(v["n"] >= MIN_FOLD for v in f.values()) and all(f[str(s)]["clv_e01"]["n_games"] >= MIN_FOLD for s in CLV_SEASONS)
    verdict = "FAIL_PRECONDITIONS" if not (pre_ok and minimum) else ("PROMOTE" if all(rules.values()) else "REJECTED")
    return {"verdict": verdict, "rules": rules, "minimums_ok": minimum, "guards_sig_worse": guards}


def main() -> None:
    t0 = time.time()
    rows, pre = load_rows()
    for r in rows:
        r["t_prod_entry"] = round(r["t_raw_entry"], 1)
    print("preconditions", json.dumps(nr._clean_json(pre)), f"{time.time() - t0:.0f}s", flush=True)
    out: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gate": "validation/nfl_epa_per_play_gate.md",
        "baselines": {"spread": f"PROD_NFL_SPREAD_v1 ({NFL_SIDE_MODEL_VERSION})", "total": f"PROD_NFL_TOTAL_v2 ({NFL_TOTAL_MODEL_VERSION})"},
        "features": list(FEATURES), "preconditions": pre, "bootstrap": {"unit": "game day", "B": B, "seed": SEED},
        "n_train_first_fold": sum(r["season"] < TEST[0] for r in rows),
    }
    for market, tag in (("spread", "m"), ("total", "t")):
        coefs = fit_apply(rows, f"x_{market}", market, f"{tag}_cand")
        ctrl = fit_apply(rows, f"z_{market}", market, f"{tag}_ctrl")
        test = [r for r in rows if r["season"] in TEST]
        res = evaluate(test, market, f"{tag}_cand")
        c = evaluate(test, market, f"{tag}_ctrl")
        out[market] = {"decision": decide(res, pre["pass"]), "coef_by_fold": coefs, **res,
                       "control_recalibration": {"coef_by_fold": ctrl, "metrics": c["metrics"], "clv_e01": c["clv_e01"]}}
    out["elapsed_sec"] = round(time.time() - t0, 1)
    if "--no-write" not in sys.argv:
        OUT_JSON.write_text(json.dumps(nr._clean_json(out), indent=2, default=bool) + "\n", encoding="utf-8")
    for m in ("spread", "total"):
        r = out[m]
        print(f"\n== {m}: {r['decision']}")
        for k, v in {**r["metrics"], "clv_e01": r["clv_e01"], "clv_no_monday": r["clv_e01_excluding_teams_after_monday"]}.items():
            print(f"  {k:22s} n={v.get('n', v.get('n_games'))} base={v['base']} cand={v['cand']} d={v['delta']} ci={v['ci_95']} wk={v['ci_95_week_blocks']}")
        for s, v in r["folds"].items():
            print(" ", s, v["n"], {k: (x["base"], x["cand"], x["delta"], x["ci_95"], x.get("n_triggers_base"), x.get("n_triggers_cand"), x.get("n_games")) for k, x in v.items() if k != "n"}, r["coef_by_fold"][s])
        cc = r["control_recalibration"]
        print("  control", {k: (v["delta"], v["ci_95"]) for k, v in {**cc["metrics"], "clv": cc["clv_e01"]}.items()})


if __name__ == "__main__":
    main()
