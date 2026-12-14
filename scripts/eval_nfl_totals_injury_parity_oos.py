"""
Pre-registered gate §9 (validation/gemini_audit_lote1.md): NFL full-game totals with REAL positional injury parity,
plus pace / red-zone ablations.

Baseline `PROD_NFL_TOTAL_v2` = production as it runs live: `calculate_nfl_fair_line` with the NFL totals ridge ratings
(`engine.ridge_ratings.nfl_total_team_ratings`, production constants and mapping), `rest_days`, pace, red zone,
weather and the position-aware injury term `compute_nfl_injury_total_adjustment` fed with per-player rows
(`home_injuries` / `away_injuries`). The previous totals harness (`eval_nfl_totals_ridge_oos.py:165`) never passed the
rows, so its injury term was the binary fallback `-1.5 if h_inj >= 3 or a_inj >= 3` (`engine/fair_line.py:447-448`).

Injury rows: nflverse official weekly report (Out / Doubtful / Questionable), production `estimate_nfl_injury_impact`
with the causal QB usage, order-independent QB dedup (`ingestors/injuries.py:1446-1458`).

Arms (mapping refit in-fold by OLS vs the closing total on seasons < S; ratings pinned):
  a-i  (= R0) production offsets with the real positional injury term (constant center == refit intercept)
  a-ii dynamic center: inj - c_w, c_w = mean positional term over all games of week w (sensitivity: lagged c_{w-1})
  (a)  nested choice {a-i, a-ii} by training MAE vs close; a-ii is the candidate only if chosen in >= 4/6 folds
  (b)  R0 without pace_adj; (c) R0 without rz_adj; (d) R0 without both
  info R0 without the injury term; the legacy harness total (v1)

Nested walk-forward: test S in 2021..2026, train 2018..S-1 (REG + POST, completed, closing total). Paired season-week
block bootstrap B = 4,000, seed 7; Bonferroni CI (98.75 %, 4 arms) for the gain claim. CLV is not measured (no
leak-free historical entry: games.csv only has the close and AN NFL openers predate the week's injury reports).

Output: validation/nfl_totals_injury_parity_oos_results.json
"""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import scripts.eval_nfl_ratings_oos as nr  # noqa: E402
import scripts.eval_nfl_rest_oos as er  # noqa: E402
import scripts.eval_nfl_totals_ridge_oos as tr  # noqa: E402
from config.settings import settings  # noqa: E402
from engine import fair_line as fl  # noqa: E402
from engine.fair_line import (  # noqa: E402
    _safe_rest_days,
    calculate_first_half_fair_line,
    calculate_nfl_fair_line,
    compute_nfl_injury_total_adjustment,
    nfl_rest_adjustments,
)
from engine.ridge_ratings import (  # noqa: E402
    NFL_TOTAL_RIDGE_MAPPING,
    NFL_TOTAL_RIDGE_TARGETS,
    nfl_franchise_key,
    nfl_total_team_ratings,
)
from ingestors.game_context import compute_nfl_extreme_weather_total_adj  # noqa: E402
from ingestors.injuries import estimate_nfl_injury_impact  # noqa: E402
from ingestors.stats_nfl import compute_nfl_half_profiles, compute_nfl_team_metrics  # noqa: E402
from ingestors.team_names import normalize_team_name  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nfl_totals_injury_parity_oos_results.json"
BASELINE = "PROD_NFL_TOTAL_v2"
FIT_FIRST_SEASON = 2018
TEST_SEASONS: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026)
N_BOOT = 4000
SEED = 7
N_ARMS = 4
BONF_Q = 0.05 / N_ARMS
GAIN_METRICS: tuple[str, ...] = ("total_mae_vs_close", "total_mae_vs_final", "over_brier", "over_logloss")
GUARD_METRICS: tuple[str, ...] = GAIN_METRICS + ("total_1h_mae_vs_final",)
EXPECTED_CONSTANTS: dict[str, Any] = {
    "NFL_TOTAL_RIDGE_MAPPING": {"intercept": 30.2762, "indoor": 0.9425, "pts": 0.3099, "pass": 0.2846, "rush": 0.1165},
    "inj_total": {"off": -0.55, "def": 0.30, "lo": -3.5, "hi": 2.0},
    "pace": {"base": 62.0, "weight": 0.22},
    "rz": {"lg": 0.56, "off_w": 12.0, "def_w": 2.5},
}
UNIT_MAPPINGS = {t: {k: (1.0 if k == t else 0.0) for k in NFL_TOTAL_RIDGE_TARGETS} for t in NFL_TOTAL_RIDGE_TARGETS}


# ---------------------------------------------------------------------------------------------------------------
# Injury rows (production per-player records) and production replica of the total components
# ---------------------------------------------------------------------------------------------------------------
def nfl_injury_rows(rows: list[dict[str, Any]], qb_usage: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Per-player team_injuries-like rows: production estimator + order-independent QB dedup (max QB + 0.25)."""
    recs: list[dict[str, Any]] = []
    best_qb = 0.0
    best_idx: int | None = None
    for r in rows:
        raw = str(r.get("position") or "").upper()
        pos = nr.INJ_POS_MAP.get(raw, raw)
        imp = estimate_nfl_injury_impact(
            pos,
            str(r.get("report_status") or ""),
            "",
            True,
            injury_type=str(r.get("report_primary_injury") or ""),
            player_name=str(r.get("full_name") or ""),
            report_age_days=None,
            team_qb_usage=qb_usage,
        )
        if pos == "QB" and imp >= 1.0:
            if imp <= best_qb:
                imp = 0.25
            else:
                if best_idx is not None:
                    recs[best_idx]["impact_points"] = 0.25
                best_qb = imp
                best_idx = len(recs)
        recs.append({"player_name": str(r.get("full_name") or ""), "position": pos, "impact_points": imp})
    return recs


def _pace_adj(hs: dict[str, Any], as_: dict[str, Any]) -> float:
    hp = float(hs.get("pace_or_tempo") or settings.nfl_avg_plays_per_game)
    ap = float(as_.get("pace_or_tempo") or settings.nfl_avg_plays_per_game)
    eff = 0.5 * settings.nfl_avg_plays_per_game + 0.5 * ((hp + ap) / 2.0)
    return (eff - fl.NFL_TOTAL_PACE_BASE) * fl.NFL_TOTAL_PACE_WEIGHT


def _rz_adj(ph: dict[str, Any] | None, pa: dict[str, Any] | None) -> float:
    rz = 0.0
    if ph and pa:
        if ph.get("rz_td_rate") is not None and pa.get("rz_td_rate") is not None:
            d = (float(ph["rz_td_rate"]) + float(pa["rz_td_rate"])) / 2.0 - fl.NFL_TOTAL_RZ_LEAGUE_AVG
            rz += max(-2.5, min(2.5, d * fl.NFL_TOTAL_RZ_OFF_WEIGHT))
        if ph.get("def_rz_td_rate") is not None and pa.get("def_rz_td_rate") is not None:
            d = (float(ph["def_rz_td_rate"]) + float(pa["def_rz_td_rate"])) / 2.0 - fl.NFL_TOTAL_RZ_LEAGUE_AVG
            rz += max(-1.0, min(1.0, d * fl.NFL_TOTAL_RZ_DEF_WEIGHT))
    return rz


def _conv(gs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        dict(home_team=g["home_team"], away_team=g["away_team"], week=g["week"], is_neutral=g["is_neutral"],
             home_score=g["home_score"], away_score=g["away_score"], home_pass_epa=g["home_pass"],
             away_pass_epa=g["away_pass"], home_rush_epa=g["home_rush"], away_rush_epa=g["away_rush"])
        for g in gs if g["completed"]
    ]


def _check_constants() -> dict[str, Any]:
    got = {
        "NFL_TOTAL_RIDGE_MAPPING": dict(NFL_TOTAL_RIDGE_MAPPING),
        "pace": {"base": fl.NFL_TOTAL_PACE_BASE, "weight": fl.NFL_TOTAL_PACE_WEIGHT},
        "rz": {"lg": fl.NFL_TOTAL_RZ_LEAGUE_AVG, "off_w": fl.NFL_TOTAL_RZ_OFF_WEIGHT, "def_w": fl.NFL_TOTAL_RZ_DEF_WEIGHT},
    }
    # Injury weights / caps probed through the production function itself.
    off = compute_nfl_injury_total_adjustment([{"position": "WR", "impact_points": 1.0}], [])
    de = compute_nfl_injury_total_adjustment([{"position": "CB", "impact_points": 1.0}], [])
    lo = compute_nfl_injury_total_adjustment([{"position": "QB", "impact_points": 100.0}], [])
    hi = compute_nfl_injury_total_adjustment([{"position": "CB", "impact_points": 100.0}], [])
    got["inj_total"] = {"off": off, "def": de, "lo": lo, "hi": hi}
    ok = all(
        (abs(float(got[k][kk]) - float(v)) == 0.0) for k, d in EXPECTED_CONSTANTS.items() for kk, v in d.items()
    )
    return {"ok": bool(ok), "read": got, "expected": EXPECTED_CONSTANTS}


# ---------------------------------------------------------------------------------------------------------------
# Causal replay of production
# ---------------------------------------------------------------------------------------------------------------
def build() -> tuple[list[dict[str, Any]], dict[str, Any], dict[int, dict[int, list[float]]]]:
    t0 = time.time()
    prep = {g["game_id"]: g for g in nr.prepare_dataset()["games"]}
    by_season, _teams, legacy_parity = tr._build()
    by_gid = {g["game_id"]: g for s in by_season for g in by_season[s]}
    games_all = nr._load_games()
    rest = {
        str(r["game_id"]): (r.get("home_rest"), r.get("away_rest"))
        for r in games_all.select(["game_id", "home_rest", "away_rest"]).to_dicts()
    }
    par: dict[str, Any] = {
        "p1_component_sum_vs_engine_max_abs": 0.0, "p1_components_rounded_mismatch": 0, "p1_games_checked": 0,
        "p2_legacy_vs_old_harness_max_abs": 0.0, "p2_games_checked": 0,
        "p3_rows_vs_team_impact_max_abs": 0.0, "p3_team_games_checked": 0,
        "strength_script_vs_engine_max_abs": 0.0,
        "ratings_missing": 0,
    }
    out: list[dict[str, Any]] = []
    week_inj: dict[int, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for season in range(FIT_FIRST_SEASON, 2027):
        ts = time.time()
        g = games_all.filter(pl.col("season") == season).sort(["week", "gameday", "game_id"])
        pbp = nr._load_pbp(season)
        pbp_reg_qb = pbp.filter((pl.col("season_type") == "REG") & pl.col("posteam").is_not_null()).select(
            ["posteam", "week", "passer_player_name", "qb_dropback"]
        )
        inj = nr._load_injuries(season)
        inj_by: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
        if inj is not None:
            for r in inj.filter(pl.col("report_status").is_in(["Out", "Doubtful", "Questionable"])).to_dicts():
                if r.get("week") is None:
                    continue
                inj_by[(int(r["week"]), nfl_franchise_key(r.get("team")))].append(r)
        prev_games = _conv(by_season.get(season - 1, []))
        prev_pbp: pl.DataFrame | None = None
        for week in sorted(int(w) for w in g["week"].unique().to_list()):
            prior_pbp = pbp.filter(pl.col("week") < week)
            if prior_pbp.height < 200:
                if prev_pbp is None and season - 1 in nr.ALL_SEASONS:
                    prev_pbp = nr._load_pbp(season - 1)
                prior_pbp = prev_pbp if prev_pbp is not None else prior_pbp
            has_prior = prior_pbp is not None and prior_pbp.height >= 200
            stats_map = {m["team"]: m for m in compute_nfl_team_metrics(prior_pbp)} if has_prior else {}
            prof_map = {p["team"]: p for p in compute_nfl_half_profiles(prior_pbp)} if has_prior else {}
            qbu = nr._qb_usage_before(pbp_reg_qb, week)
            cur = _conv([x for x in by_season[season] if x["week"] < week])
            prod_r = nfl_total_team_ratings(cur, prev_games, target_week=week)
            unit_r = {t: nfl_total_team_ratings(cur, prev_games, target_week=week, mapping=UNIT_MAPPINGS[t]) for t in NFL_TOTAL_RIDGE_TARGETS}
            for row in g.filter(pl.col("week") == week).iter_rows(named=True):
                gid = str(row["game_id"])
                pg, bg = prep.get(gid), by_gid.get(gid)
                if pg is None or bg is None:
                    continue
                h_abbr, a_abbr = nfl_franchise_key(row["home_team"]), nfl_franchise_key(row["away_team"])
                ht, at = normalize_team_name("NFL", h_abbr), normalize_team_name("NFL", a_abbr)
                hs, as_ = stats_map.get(ht), stats_map.get(at)
                if not (hs and as_):
                    continue
                roof = str(row.get("roof") or "outdoors").lower()
                is_indoor = roof in ("dome", "closed")
                wx: list[str] = []
                if not is_indoor:
                    if row.get("wind") is not None:
                        wx.append(f"{int(round(float(row['wind'])))} mph")
                    if row.get("temp") is not None:
                        wx.append(f"{int(round(float(row['temp'])))}°F")
                wcond = " | ".join(wx) if wx else None
                ph, pa = prof_map.get(ht), prof_map.get(at)
                neutral = bool(pg["is_neutral"])

                # P2: same call as the old harness (no rows, no ridge stats) + its external rest term
                f_leg = calculate_nfl_fair_line(
                    dict(hs), dict(as_), pg["inj_h"], pg["inj_a"], is_neutral=neutral, is_indoor=is_indoor,
                    weather_condition=wcond, home_half_profile=ph, away_half_profile=pa,
                )
                hr, ar = rest.get(gid, (None, None))
                _, rest_t_ext = nfl_rest_adjustments(hr, ar)
                leg_total = round(float(f_leg.fair_total) + rest_t_ext, 1)
                if bg.get("prod_total") is not None:
                    par["p2_legacy_vs_old_harness_max_abs"] = max(par["p2_legacy_vs_old_harness_max_abs"], abs(leg_total - float(bg["prod_total"])))
                    par["p2_games_checked"] += 1

                if prod_r is None or any(unit_r[t] is None for t in NFL_TOTAL_RIDGE_TARGETS):
                    par["ratings_missing"] += 1
                    continue
                rt, hterm = prod_r
                rows_h = nfl_injury_rows(inj_by.get((week, h_abbr), []), qbu.get(h_abbr))
                rows_a = nfl_injury_rows(inj_by.get((week, a_abbr), []), qbu.get(a_abbr))
                for rows_t, ref in ((rows_h, pg["inj_h"]), (rows_a, pg["inj_a"])):
                    s_rows = round(sum(x["impact_points"] for x in rows_t if x["impact_points"] > 0.0), 3)
                    par["p3_rows_vs_team_impact_max_abs"] = max(par["p3_rows_vs_team_impact_max_abs"], abs(s_rows - float(ref)))
                    par["p3_team_games_checked"] += 1

                hrest, arest = _safe_rest_days(hr, 7), _safe_rest_days(ar, 7)
                hs2 = dict(hs, total_off_rating=rt[h_abbr][0], total_def_rating=rt[h_abbr][1], total_hfa_term=hterm, rest_days=hrest)
                as2 = dict(as_, total_off_rating=rt[a_abbr][0], total_def_rating=rt[a_abbr][1], total_hfa_term=hterm, rest_days=arest)
                f_prod = calculate_nfl_fair_line(
                    hs2, as2, pg["inj_h"], pg["inj_a"], is_neutral=neutral, is_indoor=is_indoor,
                    weather_condition=wcond, home_half_profile=ph, away_half_profile=pa,
                    home_injuries=rows_h, away_injuries=rows_a,
                )
                tot_vals = [hs2["total_off_rating"], hs2["total_def_rating"], as2["total_off_rating"], as2["total_def_rating"]]
                strength = (
                    NFL_TOTAL_RIDGE_MAPPING["intercept"]
                    + (NFL_TOTAL_RIDGE_MAPPING["indoor"] if is_indoor else 0.0)
                    + sum(float(v) for v in tot_vals)
                    + (0.0 if neutral else float(hterm))
                )
                comp = {
                    "pace_adj": _pace_adj(hs2, as2),
                    "rz_adj": _rz_adj(ph, pa),
                    "inj_total_adj": compute_nfl_injury_total_adjustment(rows_h, rows_a),
                    "weather_adj": compute_nfl_extreme_weather_total_adj(is_indoor=is_indoor, weather_condition=wcond),
                    "rest_total_adj": nfl_rest_adjustments(hrest, arest)[1],
                }
                rep = round(strength + sum(comp.values()), 1)
                par["p1_component_sum_vs_engine_max_abs"] = max(par["p1_component_sum_vs_engine_max_abs"], abs(rep - float(f_prod.fair_total)))
                par["p1_games_checked"] += 1
                ec = f_prod.components
                if any(round(comp[k], 2) != round(float(ec[k]), 2) for k in ("pace_adj", "rz_adj", "inj_total_adj", "weather_adj")) or \
                        round(comp["rest_total_adj"], 3) != round(float(ec["rest_total_adj"]), 3) or round(strength, 2) != float(ec["strength_total"]):
                    par["p1_components_rounded_mismatch"] += 1
                F = {}
                for t in NFL_TOTAL_RIDGE_TARGETS:
                    ru, hu = unit_r[t]  # type: ignore[misc]
                    F[t] = ru[h_abbr][0] + ru[a_abbr][0] + ru[h_abbr][1] + ru[a_abbr][1] + (0.0 if neutral else hu)
                s_pin = (
                    NFL_TOTAL_RIDGE_MAPPING["intercept"] + (NFL_TOTAL_RIDGE_MAPPING["indoor"] if is_indoor else 0.0)
                    + sum(NFL_TOTAL_RIDGE_MAPPING[t] * F[t] for t in NFL_TOTAL_RIDGE_TARGETS)
                )
                par["strength_script_vs_engine_max_abs"] = max(par["strength_script_vs_engine_max_abs"], abs(s_pin - strength))
                week_inj[season][week].append(comp["inj_total_adj"])
                completed = bg["completed"] and bg.get("total_line") is not None
                out.append({
                    "game_id": gid, "season": season, "week": week, "block": f"{season}_W{week:02d}",
                    "completed": bool(completed),
                    "total_line": float(bg["total_line"]) if bg.get("total_line") is not None else None,
                    "act_total": (float(bg["home_score"]) + float(bg["away_score"])) if bg["completed"] else None,
                    "act_1h_total": bg.get("act_1h_total"),
                    "is_indoor": bool(is_indoor), "F": F, "strength": strength, "s_pin": s_pin, "comp": comp,
                    "prod_total": float(f_prod.fair_total),
                    "prod_total_1h": float(calculate_first_half_fair_line(f_prod, ph, pa).fair_total),
                    "legacy_total": float(bg["prod_total"]) if bg.get("prod_total") is not None else None,
                    "_f": f_prod, "_ph": ph, "_pa": pa,
                })
        print(f"season {season}: {sum(1 for r in out if r['season'] == season)} games ({time.time() - ts:.0f}s)", flush=True)
    par["legacy_components_vs_prep"] = legacy_parity
    par["build_s"] = round(time.time() - t0, 1)
    return out, par, week_inj


# ---------------------------------------------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------------------------------------------
def _offsets(r: dict[str, Any], arm: str, center: float) -> float:
    c = r["comp"]
    pace = 0.0 if arm in ("b", "d") else c["pace_adj"]
    rz = 0.0 if arm in ("c", "d") else c["rz_adj"]
    inj = 0.0 if arm == "noinj" else c["inj_total_adj"] - center
    return pace + rz + inj + c["weather_adj"] + c["rest_total_adj"]


def _X(rs: list[dict[str, Any]]) -> np.ndarray:
    return np.column_stack(
        [np.ones(len(rs)), [1.0 if r["is_indoor"] else 0.0 for r in rs]] + [[r["F"][t] for r in rs] for t in NFL_TOTAL_RIDGE_TARGETS]
    )


def _arm_totals(train: list[dict[str, Any]], test: list[dict[str, Any]], arm: str, cen: dict[str, float]) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Refit the mapping on `train` (vs close), return (test totals, train totals in-sample, coefficients)."""
    y = np.array([r["total_line"] - _offsets(r, arm, cen[r["game_id"]]) for r in train])
    coef = np.linalg.lstsq(_X(train), y, rcond=None)[0]

    def pred(rs: list[dict[str, Any]]) -> np.ndarray:
        refit = _X(rs) @ coef
        return np.array([
            round(r["strength"] + (refit[i] - r["s_pin"]) + _offsets(r, arm, cen[r["game_id"]]), 1) for i, r in enumerate(rs)
        ])

    return pred(test), pred(train), [round(float(c), 5) for c in coef]


def _losses(rs: list[dict[str, Any]], tot: np.ndarray, tot_1h: np.ndarray) -> dict[str, np.ndarray]:
    n = len(rs)
    out = {k: np.full(n, np.nan) for k in GUARD_METRICS}
    for i, r in enumerate(rs):
        t = float(tot[i])
        out["total_mae_vs_close"][i] = abs(t - r["total_line"])
        out["total_mae_vs_final"][i] = abs(t - r["act_total"])
        ou = r["act_total"] - r["total_line"]
        if abs(ou) > 1e-9:
            b, ll = er._bl(er._p_over(t, r["total_line"]), 1 if ou > 0 else 0)
            out["over_brier"][i], out["over_logloss"][i] = b, ll
        if r.get("act_1h_total") is not None:
            out["total_1h_mae_vs_final"][i] = abs(float(tot_1h[i]) - float(r["act_1h_total"]))
    return out


def _tot_1h(rs: list[dict[str, Any]], tot: np.ndarray) -> np.ndarray:
    return np.array([
        float(calculate_first_half_fair_line(dataclasses.replace(r["_f"], fair_total=float(tot[i])), r["_ph"], r["_pa"]).fair_total)
        for i, r in enumerate(rs)
    ])


def _block_ci(blocks: list[str], diffs: np.ndarray) -> dict[str, Any]:
    by: dict[str, list[int]] = defaultdict(list)
    for i, b in enumerate(blocks):
        by[b].append(i)
    keys = sorted(by)
    sums = np.array([float(np.sum(diffs[by[k]])) for k in keys])
    cnts = np.array([len(by[k]) for k in keys], dtype=np.float64)
    rng = np.random.default_rng(SEED)
    ix = rng.integers(0, len(keys), size=(N_BOOT, len(keys)))
    boots = sums[ix].sum(axis=1) / cnts[ix].sum(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    blo, bhi = np.percentile(boots, [100 * BONF_Q / 2, 100 * (1 - BONF_Q / 2)])
    return {
        "delta": round(float(np.mean(diffs)), 5),
        "ci_95": [round(float(lo), 5), round(float(hi), 5)],
        "ci_bonf_98_75": [round(float(blo), 5), round(float(bhi), 5)],
    }


def compare(rs: list[dict[str, Any]], la: dict[str, np.ndarray], lb: dict[str, np.ndarray]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    blocks = [r["block"] for r in rs]
    seasons = np.array([r["season"] for r in rs])
    for k in GUARD_METRICS:
        ok = ~np.isnan(la[k]) & ~np.isnan(lb[k])
        n = int(ok.sum())
        if n == 0:
            out[k] = {"n": 0}
            continue
        d = la[k][ok] - lb[k][ok]
        res = _block_ci([b for b, o in zip(blocks, ok) if o], d)
        res.update(
            n=n,
            cand=round(float(np.mean(la[k][ok])), 5),
            base=round(float(np.mean(lb[k][ok])), 5),
            sig_worse_95=bool(res["ci_95"][0] > 0.0),
            sig_better_95=bool(res["ci_95"][1] < 0.0),
            sig_better_bonf=bool(res["ci_bonf_98_75"][1] < 0.0),
            by_season={str(s): round(float(np.mean(d[seasons[ok] == s])), 5) for s in TEST_SEASONS if (seasons[ok] == s).any()},
        )
        out[k] = res
    return out


def rule1(c: dict[str, Any]) -> list[str]:
    """Metrics with a Bonferroni-significant gain and delta <= 0 in >= 4/6 test seasons."""
    gains = []
    for k in GAIN_METRICS:
        m = c.get(k, {})
        if m.get("n", 0) and m["sig_better_bonf"] and sum(1 for v in m["by_season"].values() if v <= 0.0) >= 4:
            gains.append(k)
    return gains


def rule2(c: dict[str, Any]) -> bool:
    return all(c.get(k, {}).get("n", 0) > 0 and not c[k]["sig_worse_95"] for k in GUARD_METRICS)


def rule3(c: dict[str, Any]) -> bool:
    sig = [k for k in GAIN_METRICS if c.get(k, {}).get("n", 0) and c[k]["sig_better_bonf"]]
    if sig == ["total_mae_vs_close"]:
        return all(c[k]["delta"] <= 0.0 for k in ("total_mae_vs_final", "over_brier", "over_logloss"))
    return True


def _summary(rs: list[dict[str, Any]], tot: np.ndarray) -> dict[str, Any]:
    close = np.array([r["total_line"] for r in rs])
    return {
        "bias_fair_minus_close": round(float(np.mean(tot - close)), 3),
        "pct_over_vs_close": round(float(100.0 * np.mean(tot > close)), 1),
    }


def run(write_json: bool = True) -> dict[str, Any]:
    t0 = time.time()
    games, par, week_inj = build()
    consts = _check_constants()
    rows = [r for r in games if r["completed"] and r["act_total"] is not None]
    test_rows = [r for r in rows if r["season"] in TEST_SEASONS]
    by_test = {s: sum(1 for r in test_rows if r["season"] == s) for s in TEST_SEASONS}
    inj_nonzero = {s: sum(1 for r in test_rows if r["season"] == s and r["comp"]["inj_total_adj"] != 0.0) for s in TEST_SEASONS}

    parity_ok = (
        par["p1_games_checked"] >= 1 and par["p1_component_sum_vs_engine_max_abs"] == 0.0 and par["p1_components_rounded_mismatch"] == 0
        and par["p2_games_checked"] >= 1 and par["p2_legacy_vs_old_harness_max_abs"] == 0.0
        and par["p3_team_games_checked"] >= 1 and par["p3_rows_vs_team_impact_max_abs"] == 0.0
        and consts["ok"]
    )
    minimums_ok = len(test_rows) >= 1000 and all(v >= 150 for v in by_test.values()) and all(v >= 1 for v in inj_nonzero.values())

    # centers
    same_week = {(s, w): float(np.mean(v)) for s in week_inj for w, v in week_inj[s].items()}
    zero = {r["game_id"]: 0.0 for r in games}
    cen_same = {r["game_id"]: same_week[(r["season"], r["week"])] for r in games}

    def cen_lag(train_mean: float) -> dict[str, float]:
        out = {}
        for r in games:
            prev = [w for w in week_inj[r["season"]] if w < r["week"]]
            out[r["game_id"]] = same_week[(r["season"], max(prev))] if prev else train_mean
        return out

    arms = ("a_i", "a_ii", "a_ii_lag", "b", "c", "d", "noinj")
    arm_code = {"a_i": "a_i", "a_ii": "a_ii", "a_ii_lag": "a_ii", "b": "b", "c": "c", "d": "d", "noinj": "noinj"}
    test_tot = {a: np.zeros(len(test_rows)) for a in arms}
    folds: dict[str, Any] = {}
    pos = {r["game_id"]: i for i, r in enumerate(test_rows)}
    nested_a = np.zeros(len(test_rows))
    a_choice: dict[str, str] = {}
    for s in TEST_SEASONS:
        train = [r for r in rows if FIT_FIRST_SEASON <= r["season"] < s]
        test = [r for r in test_rows if r["season"] == s]
        train_mean = float(np.mean([r["comp"]["inj_total_adj"] for r in train]))
        cens = {"a_i": zero, "a_ii": cen_same, "a_ii_lag": cen_lag(train_mean), "b": zero, "c": zero, "d": zero, "noinj": zero}
        fold: dict[str, Any] = {"n_train": len(train), "n_test": len(test), "train_mean_inj": round(train_mean, 4), "arms": {}}
        train_mae: dict[str, float] = {}
        for a in arms:
            pt, ptr, coef = _arm_totals(train, test, arm_code[a], cens[a])
            for r, v in zip(test, pt):
                test_tot[a][pos[r["game_id"]]] = v
            train_mae[a] = float(np.mean(np.abs(ptr - np.array([r["total_line"] for r in train]))))
            fold["arms"][a] = {"coef_intercept_indoor_pts_pass_rush": coef, "train_mae_vs_close": round(train_mae[a], 5)}
        choice = "a_ii" if train_mae["a_ii"] < train_mae["a_i"] else "a_i"
        a_choice[str(s)] = choice
        for r in test:
            nested_a[pos[r["game_id"]]] = test_tot[choice][pos[r["game_id"]]]
        fold["a_nested_choice"] = choice
        folds[str(s)] = fold
    n_aii = sum(1 for v in a_choice.values() if v == "a_ii")
    a_candidate = "a_nested" if n_aii >= 4 else "a_i"
    test_tot["a_nested"] = nested_a

    prod = np.array([r["prod_total"] for r in test_rows])
    prod_1h = np.array([r["prod_total_1h"] for r in test_rows])
    L = {"PROD": _losses(test_rows, prod, prod_1h)}
    for a, tot in test_tot.items():
        L[a] = _losses(test_rows, tot, _tot_1h(test_rows, tot))
    leg_rows = [r for r in test_rows if r["legacy_total"] is not None]

    cmp_vs_prod = {a: compare(test_rows, L[a], L["PROD"]) for a in L if a != "PROD"}
    cmp_vs_r0 = {a: compare(test_rows, L[a], L["a_i"]) for a in ("a_ii", "a_ii_lag", "b", "c", "d")}

    def gate(arm: str) -> dict[str, Any]:
        key = a_candidate if arm == "a" else arm
        c = cmp_vs_prod[key]
        g1 = rule1(c)
        res: dict[str, Any] = {"evaluated": key, "rule1_gain_metrics": g1, "rule1": bool(g1), "rule2": rule2(c), "rule3": rule3(c)}
        r0 = cmp_vs_prod["a_i"]
        comp: dict[str, Any] = {"r0_vs_prod_rule2": rule2(r0), "r0_vs_prod_rule3": rule3(r0)}
        if arm == "a" and key == "a_nested":
            c2 = cmp_vs_r0["a_ii"]
            comp["a_ii_vs_a_i_no_sig_worse"] = all(not c2[k].get("sig_worse_95", False) for k in GUARD_METRICS)
            gm = g1[0] if g1 else "total_mae_vs_close"
            comp["lag_same_sign"] = bool(np.sign(cmp_vs_r0["a_ii_lag"][gm]["delta"]) == np.sign(c2[gm]["delta"]))
        if arm in ("b", "c", "d"):
            comp[f"{arm}_vs_r0_no_sig_worse"] = all(not cmp_vs_r0[arm][k].get("sig_worse_95", False) for k in GUARD_METRICS)
        if arm == "d":
            for sub in ("b", "c"):
                comp[f"{sub}_vs_r0_no_sig_worse"] = all(not cmp_vs_r0[sub][k].get("sig_worse_95", False) for k in GUARD_METRICS)
        res["component_guard"] = comp
        res["rule4"] = all(bool(v) for v in comp.values())
        res["passes"] = bool(res["rule1"] and res["rule2"] and res["rule3"] and res["rule4"])
        return res

    gates = {arm: gate(arm) for arm in ("a", "b", "c", "d")}
    passing = [a for a, g in gates.items() if g["passes"]]
    if not parity_ok:
        decision = "FAIL_PRECONDITIONS"
    elif not minimums_ok:
        decision = "FAIL_MINIMUMS"
    elif not passing:
        decision = "rejected"
    else:
        best = min(passing, key=lambda a: cmp_vs_prod[gates[a]["evaluated"]]["over_brier"]["cand"])
        decision = f"SHIP_CANDIDATE_PENDING_APPROVAL:{best}"

    result = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gate_doc": "validation/gemini_audit_lote1.md §9",
        "baseline": BASELINE,
        "decision": decision,
        "passing_arms": passing,
        "parity": {**par, "constants": consts, "ok": bool(parity_ok)},
        "minimums": {"n_test": len(test_rows), "by_test_season": by_test, "inj_nonzero_by_test_season": inj_nonzero, "ok": bool(minimums_ok)},
        "injury_term": {
            "mean_all_rows": round(float(np.mean([r["comp"]["inj_total_adj"] for r in rows])), 4),
            "mean_test_rows": round(float(np.mean([r["comp"]["inj_total_adj"] for r in test_rows])), 4),
            "pct_nonzero_test": round(100.0 * float(np.mean([r["comp"]["inj_total_adj"] != 0.0 for r in test_rows])), 1),
        },
        "a_selection": {"by_fold": a_choice, "n_a_ii": n_aii, "candidate": a_candidate},
        "gates": gates,
        "vs_prod": cmp_vs_prod,
        "vs_r0": cmp_vs_r0,
        "summary": {"PROD": _summary(test_rows, prod), **{a: _summary(test_rows, t) for a, t in test_tot.items()}},
        "legacy_v1_info": {
            "n": len(leg_rows),
            "vs_prod": compare(leg_rows, _losses(leg_rows, np.array([r["legacy_total"] for r in leg_rows]), np.array([np.nan] * len(leg_rows))),
                               _losses(leg_rows, np.array([r["prod_total"] for r in leg_rows]), np.array([np.nan] * len(leg_rows)))),
        },
        "folds": folds,
        "clv": "not measured: no leak-free historical entry (games.csv close only; AN NFL openers predate the week's injury reports)",
        "runtime_s": round(time.time() - t0, 1),
    }
    if write_json:
        OUT_JSON.write_text(json.dumps(result, indent=2, default=float) + "\n")
    return result


if __name__ == "__main__":
    res = run()
    print(json.dumps({k: res[k] for k in ("decision", "passing_arms", "a_selection", "minimums", "injury_term")}, indent=2))
    print(json.dumps({k: v for k, v in res["parity"].items() if k != "legacy_components_vs_prep"}, indent=2, default=str))
    for a, g in res["gates"].items():
        print(a, json.dumps(g))
    for a, c in res["vs_prod"].items():
        print(a, {k: (v.get("delta"), v.get("ci_95"), v.get("ci_bonf_98_75")) for k, v in c.items()})
