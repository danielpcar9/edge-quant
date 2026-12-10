"""
Nested walk-forward OOS audit: NHL 5v5 + special-teams (MoneyPuck by situation) team ratings vs production.

Production (`ingestors/stats_nhl.py:ingest_nhl_stats`) builds off/def goal rates from the pooled `all` situation:
    off = 0.50 * xGF/60 * xg_ratio + 0.50 * GF/60      (then 0.65 * season + 0.35 * 32-day SOS ridge)
The candidate decomposes the same per-60 rates by situation (5on5, 5on4 = PP, 4on5 = PK, other = EN/4v4/3v3),
each with its own xG-vs-goals weight and shrinkage toward the league mean, plus shrinkage of the PP/PK ice-time
shares (penalty drawing/taking), and re-aggregates to per-60 of all-situations time:
    off = sum_s share_s * rate_for_s,   def = sum_s share_s * rate_against_s
With every weight = 0.50 and every shrinkage = 1.0 it is algebraically the pooled formula (anchor test), so the grid
contains the aggregation-only control (C). Everything downstream is untouched: 0.65/0.35 SOS blend, NHL_OFF/DEF
shrinkage 0.85/0.80, NHL_MARGIN_SKILL_SCALE 2.0, NHL_REG_SCALE 0.953, prior weight 0.60, thresholds and guards.

Arms (all scored with `evaluate_arm(k_m=2.0, reg_scale=0.953, pw=0.60)` on the same causal rows):
  0 = production baseline (the rows of `build_causal_dataset`, parity-checked against
      validation/nhl_lambda_dispersion_oos_results.json),
  C = pooled all-situations from season totals (the live ingest aggregation; isolates aggregation effects),
  S = situational grid (pre-registered): w_5v5 in {0.50, 0.65, 0.80}, k_pp in {0.5, 0.75, 1.0},
      k_pk in {0.5, 0.75, 1.0}, k_pen in {0.5, 1.0}; w_st = w_other = 0.50, k_5v5 = 1.
Zero leakage: every team aggregate uses only games on dates <= gameDate - lag_days (lag 1; sensitivity lag 2 and
no injuries); entry at the Action Network opener. Nested: train 2024 -> test 2025, train 2024+2025 -> test 2026,
selection = min combined PL+ML Brier on train (CLV-with-Brier-guard variant reported). Game-day block bootstrap
B = 2,000 (seed 42).

Gate (ship only if, nested pooled OOS S vs 0): PL or ML CLV with the full 95% CI > 0, or PL/ML/totals Brier with the
full 95% CI < 0; and no market's CLV/Brier/Log-Loss significantly worse; the same improving metric stays
significant at lag 2; and S also beats C on it (the gain is not aggregation-only).

Data: MoneyPuck all_teams.csv (game by game, by situation), Action Network NHL open/close cache, NHL API game logs
(causal injuries) -- the same sources as scripts/eval_nhl_lambda_dispersion_oos.py.
Output: validation/nhl_special_teams_oos_results.json
"""

from __future__ import annotations

import argparse
import bisect
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import scripts.eval_nhl_lambda_dispersion_oos as nh  # noqa: E402
from config.settings import settings  # noqa: E402
from engine.fair_line import NHL_DEF_SHRINKAGE, NHL_OFF_SHRINKAGE  # noqa: E402
from engine.ridge_ratings import solve_nhl_bayesian_goal_ratings  # noqa: E402
from ingestors.stats_nhl import (  # noqa: E402
    NHL_SITUATIONS,
    compute_nhl_situational_rates,
    nhl_league_situational_means,
)
from ingestors.team_names import normalize_team_name  # noqa: E402
from scripts.calibrate_nhl_model import CACHE_PATH, _load_moneypuck_games  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nhl_special_teams_oos_results.json"
SITS: tuple[str, ...] = NHL_SITUATIONS
PROD_ARM = {"k_m": 2.0, "reg_scale": nh.PROD_REG_SCALE, "pw": nh.PROD_PRIOR_W}
LAMBDA_ARTIFACT = _ROOT / "validation" / "nhl_lambda_dispersion_oos_results.json"

W5_GRID: tuple[float, ...] = (0.50, 0.65, 0.80)
KPP_GRID: tuple[float, ...] = (0.5, 0.75, 1.0)
KPK_GRID: tuple[float, ...] = (0.5, 0.75, 1.0)
KPEN_GRID: tuple[float, ...] = (0.5, 1.0)
# Edge-of-grid extension (pre-registered 2026-12-10, `--extended`): production picked w_5v5 = 0.80 (highest) and
# k_pp = k_pk = 0.50 (lowest). Baseline becomes the shipped config instead of the pooled pre-situational rebuild.
EXT_W5_GRID: tuple[float, ...] = (0.50, 0.65, 0.80, 0.90, 1.00)
EXT_K_GRID: tuple[float, ...] = (0.25, 0.35, 0.5, 0.75, 1.0)
EXT_OUT_JSON = _ROOT / "validation" / "nhl_special_teams_grid_ext_oos_results.json"
PROD_SIT = {"w_5v5": 0.80, "w_st": 0.50, "w_other": 0.50, "k_pp": 0.5, "k_pk": 0.5, "k_pen": 1.0}
BASE_KEY: str | None = None  # None = pooled rebuild (original audit); else a variant key used as the baseline
W_ST = 0.50
W_OTHER = 0.50
ANCHOR = {"w_5v5": 0.50, "w_st": 0.50, "w_other": 0.50, "k_pp": 1.0, "k_pk": 1.0, "k_pen": 1.0}


# --------------------------------------------------------------------------------------------- causal context
def _load_situational(min_season: int = 2024) -> pl.DataFrame:
    _load_moneypuck_games(min_season=min_season)  # ensures the cache file exists
    return (
        pl.scan_csv(CACHE_PATH)
        .select(["season", "gameId", "playerTeam", "gameDate", "situation", "iceTime",
                 "flurryScoreVenueAdjustedxGoalsFor", "flurryScoreVenueAdjustedxGoalsAgainst", "goalsFor", "goalsAgainst",
                 "playoffGame"])
        .filter((pl.col("season") >= min_season) & (pl.col("playoffGame") == 0) & pl.col("situation").is_in(list(SITS)))
        .collect()
    )


class SituationalHistory:
    """Per (season, team) cumulative situational totals, queried as of a cutoff date (inclusive)."""

    def __init__(self, sit_df: pl.DataFrame):
        per: dict[tuple[int, str], dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(lambda: np.zeros(20)))
        idx = {s: i for i, s in enumerate(SITS)}
        for r in sit_df.iter_rows(named=True):
            key = (int(r["season"]), str(r["playerTeam"]))
            d = datetime.strptime(str(r["gameDate"]), "%Y%m%d").date()
            vec = per[key][d]
            o = 5 * idx[str(r["situation"])]
            vec[o:o + 5] += (float(r["iceTime"]), float(r["flurryScoreVenueAdjustedxGoalsFor"]),
                             float(r["flurryScoreVenueAdjustedxGoalsAgainst"]), float(r["goalsFor"]), float(r["goalsAgainst"]))
        self.dates: dict[tuple[int, str], list[Any]] = {}
        self.cum: dict[tuple[int, str], np.ndarray] = {}
        for key, by_d in per.items():
            ds = sorted(by_d)
            self.dates[key] = ds
            self.cum[key] = np.cumsum(np.array([by_d[d] for d in ds]), axis=0)

    def as_of(self, season: int, team: str, cutoff: Any) -> dict[str, dict[str, float]] | None:
        key = (season, team)
        if key not in self.dates:
            return None
        i = bisect.bisect_right(self.dates[key], cutoff)
        if i == 0:
            return None
        v = self.cum[key][i - 1]
        return {s: {"ice": v[5 * j], "xgf": v[5 * j + 1], "xga": v[5 * j + 2], "gf": v[5 * j + 3], "ga": v[5 * j + 4]}
                for j, s in enumerate(SITS)}


def build_context(df_home: pl.DataFrame, lag_days: int) -> dict[tuple[int, str], dict[str, Any]]:
    """Replay of build_causal_dataset's per-date state (32-day SOS, per-game-mean team_agg, league avgs) + raw names."""
    ctx: dict[tuple[int, str], dict[str, Any]] = {}
    for season_key, sdf in df_home.group_by("season", maintain_order=True):
        s_num = int(season_key[0]) if isinstance(season_key, tuple) else int(season_key)
        by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in sdf.iter_rows(named=True):
            by_date[str(r["gameDate"])].append(r)
        team_hist: dict[str, list[tuple[Any, float, float, float, float]]] = defaultdict(list)
        all_matchups: list[tuple[Any, str, str, float, float]] = []
        for d8 in sorted(by_date.keys()):
            gdt = datetime.strptime(d8, "%Y%m%d").date()
            cutoff = gdt - timedelta(days=lag_days)
            cutoff_32 = cutoff - timedelta(days=31)
            cutoff_12 = cutoff - timedelta(days=11)
            win32 = [
                {"home_team": m[1], "away_team": m[2], "home_goals": m[3], "away_goals": m[4],
                 "weight": 1.5 if m[0] >= cutoff_12 else 1.0}
                for m in all_matchups if cutoff_32 <= m[0] <= cutoff
            ]
            cur_sos = solve_nhl_bayesian_goal_ratings(win32, alpha=8.0) if len(win32) >= 15 else {}
            lg_gf = lg_xg = 0.0
            lg_n = 0
            team_agg: dict[str, tuple[int, float, float, float, float]] = {}
            for t, hlist in team_hist.items():
                sub = [x for x in hlist if x[0] <= cutoff]
                if sub:
                    n = len(sub)
                    team_agg[t] = (n, sum(x[1] for x in sub) / n, sum(x[2] for x in sub) / n,
                                   sum(x[3] for x in sub) / n, sum(x[4] for x in sub) / n)
                    lg_gf += sum(x[1] + x[2] for x in sub)
                    lg_xg += sum(x[3] + x[4] for x in sub)
                    lg_n += 2 * n
            ctx[(s_num, d8)] = {
                "cutoff": cutoff, "sos": cur_sos, "team_agg": team_agg,
                "lg": (lg_gf / lg_n) if lg_n >= 40 else None, "lg_xg": (lg_xg / lg_n) if lg_n >= 40 else None,
                "raw": {(normalize_team_name("NHL", str(r["playerTeam"])), normalize_team_name("NHL", str(r["opposingTeam"]))):
                        (str(r["playerTeam"]), str(r["opposingTeam"])) for r in by_date[d8]},
            }
            for r in by_date[d8]:
                ht_raw, at_raw = str(r["playerTeam"]), str(r["opposingTeam"])
                ht_can, at_can = normalize_team_name("NHL", ht_raw), normalize_team_name("NHL", at_raw)
                ice_hrs = max(0.85, float(r["iceTime"]) / 3600.0)
                team_hist[ht_raw].append((gdt, float(r["goalsFor"]) / ice_hrs, float(r["goalsAgainst"]) / ice_hrs,
                                          float(r["flurryScoreVenueAdjustedxGoalsFor"]) / ice_hrs,
                                          float(r["flurryScoreVenueAdjustedxGoalsAgainst"]) / ice_hrs))
                team_hist[at_raw].append((gdt, float(r["goalsAgainst"]) / ice_hrs, float(r["goalsFor"]) / ice_hrs,
                                          float(r["flurryScoreVenueAdjustedxGoalsAgainst"]) / ice_hrs,
                                          float(r["flurryScoreVenueAdjustedxGoalsFor"]) / ice_hrs))
                gf, ga, ice = float(r["goalsFor"]), float(r["goalsAgainst"]), float(r["iceTime"])
                rh, ra = (float(min(gf, ga)), float(min(gf, ga))) if (ice > 3605.0 and gf != ga) else (gf, ga)
                all_matchups.append((gdt, ht_can, at_can, rh, ra))
    return ctx


def attach_situational(rows: list[dict[str, Any]], ctx: dict[tuple[int, str], dict[str, Any]], hist: SituationalHistory) -> dict[str, Any]:
    """Verify baseline parity row by row and attach the causal situational inputs (team totals, league means, SOS)."""
    xg_w = settings.nhl_xg_weight
    max_diff = 0.0
    league_cache: dict[tuple[int, str], tuple[dict[str, Any], float]] = {}
    for r in rows:
        c = ctx[(r["season"], r["date"])]
        h_raw, a_raw = c["raw"][(r["home_team"], r["away_team"])]
        lg, lg_xg = c["lg"], c["lg_xg"]
        xg_ratio = lg / max(1.5, float(lg_xg or lg))
        for side, raw, can in (("h", h_raw, r["home_team"]), ("a", a_raw, r["away_team"])):
            _, gf, ga, xgf, xga = c["team_agg"][raw]
            off = xg_w * (xgf * xg_ratio) + (1.0 - xg_w) * gf
            dfn = xg_w * (xga * xg_ratio) + (1.0 - xg_w) * ga
            sos = c["sos"].get(can)
            if sos is not None:
                off, dfn = 0.65 * off + 0.35 * sos[0], 0.65 * dfn + 0.35 * sos[1]
            max_diff = max(max_diff, abs(round(off, 3) - r[f"{side}_off_raw"]), abs(round(dfn, 3) - r[f"{side}_def_raw"]))
            r[f"_{side}_sos"] = sos
            r[f"_{side}_sit"] = hist.as_of(r["season"], raw, c["cutoff"])
        key = (r["season"], r["date"])
        if key not in league_cache:
            teams = {t: hist.as_of(r["season"], t, c["cutoff"]) for t in c["team_agg"]}
            league_cache[key] = nhl_league_situational_means({t: v for t, v in teams.items() if v})
        r["_league"], r["_xg_ratio_live"] = league_cache[key]
    return {"baseline_rebuild_max_abs_diff": round(max_diff, 6)}


def variant_rows(rows: list[dict[str, Any]], params: dict[str, float]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        new = dict(r)
        lg = r["lg"]
        vals = {}
        for side in ("h", "a"):
            rates = compute_nhl_situational_rates(r[f"_{side}_sit"], r["_league"], r["_xg_ratio_live"], **params) if r[f"_{side}_sit"] else None
            if rates is None:
                vals[side] = (r[f"{side}_off_raw"], r[f"{side}_def_raw"])
                continue
            off, dfn = rates
            sos = r[f"_{side}_sos"]
            if sos is not None:
                off, dfn = 0.65 * off + 0.35 * sos[0], 0.65 * dfn + 0.35 * sos[1]
            vals[side] = (round(off, 3), round(dfn, 3))
        new["ho"] = lg + NHL_OFF_SHRINKAGE * (vals["h"][0] - lg)
        new["hd"] = lg + NHL_DEF_SHRINKAGE * (vals["h"][1] - lg)
        new["ao"] = lg + NHL_OFF_SHRINKAGE * (vals["a"][0] - lg)
        new["ad"] = lg + NHL_DEF_SHRINKAGE * (vals["a"][1] - lg)
        out.append(new)
    return out


# --------------------------------------------------------------------------------------------- evaluation
def _grid() -> list[dict[str, float]]:
    return [{"w_5v5": w5, "w_st": W_ST, "w_other": W_OTHER, "k_pp": kpp, "k_pk": kpk, "k_pen": kpen}
            for w5 in W5_GRID for kpp in KPP_GRID for kpk in KPK_GRID for kpen in KPEN_GRID]


def _cfg_key(p: dict[str, float]) -> str:
    return f"w5={p['w_5v5']:.2f}|kpp={p['k_pp']:.2f}|kpk={p['k_pk']:.2f}|kpen={p['k_pen']:.2f}"


def _mmean(ev: dict[str, np.ndarray], key: str, mask: str) -> float:
    m = ev[mask] > 0
    return float(ev[key][m].mean()) if m.any() else float("nan")


def _comb_brier(ev: dict[str, np.ndarray]) -> float:
    return 0.5 * (_mmean(ev, "pl_br", "pl_m") + _mmean(ev, "ml_br", "ml_m"))


def _comb_clv(ev: dict[str, np.ndarray]) -> float:
    return 0.5 * (_mmean(ev, "pl_clv", "pl_clv_m") + _mmean(ev, "ml_clv", "ml_clv_m"))


def _cat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def run_nested(rows: list[dict[str, Any]], variants: dict[str, list[dict[str, Any]]], criterion: str) -> dict[str, Any]:
    grid = _grid()
    anchor_key = _cfg_key(ANCHOR)
    folds, parts_s, parts_b, parts_c, dates = [], [], [], [], []
    for test in (2025, 2026):
        tr_idx = [i for i, r in enumerate(rows) if r["season"] < test]
        te_idx = [i for i, r in enumerate(rows) if r["season"] == test]
        base_rows = variants[BASE_KEY] if BASE_KEY else rows
        base_tr = nh.evaluate_arm([base_rows[i] for i in tr_idx], **PROD_ARM)
        base_br = _comb_brier(base_tr)
        scores = []
        for p in grid:
            ev = nh.evaluate_arm([variants[_cfg_key(p)][i] for i in tr_idx], **PROD_ARM)
            scores.append((p, _comb_brier(ev), _comb_clv(ev)))
        if criterion == "min_combined_brier":
            sel = min(scores, key=lambda x: x[1])[0]
        else:
            ok = [x for x in scores if x[1] <= base_br + 1e-6]
            sel = max(ok, key=lambda x: x[2])[0] if ok else ANCHOR
        te_rows = [rows[i] for i in te_idx]
        s_ev = nh.evaluate_arm([variants[_cfg_key(sel)][i] for i in te_idx], **PROD_ARM)
        b_ev = nh.evaluate_arm([base_rows[i] for i in te_idx], **PROD_ARM)
        c_ev = nh.evaluate_arm([variants[anchor_key][i] for i in te_idx], **PROD_ARM)
        d = [r["date"] for r in te_rows]
        folds.append({
            "train_seasons": sorted({rows[i]["season"] for i in tr_idx}), "test_season": test, "n_test": len(te_idx),
            "selected": sel, "train_baseline_combined_brier": round(base_br, 6),
            "train_grid_top5": [{"cfg": _cfg_key(p), "combined_brier": round(b, 6), "combined_clv_pp": round(c, 4)}
                                for p, b, c in sorted(scores, key=lambda x: x[1])[:5]],
            "test_S_vs_baseline": nh.summarize_arm_vs_base(s_ev, b_ev, d),
        })
        parts_s.append(s_ev)
        parts_b.append(b_ev)
        parts_c.append(c_ev)
        dates += d
    S, Bv, C = _cat(parts_s), _cat(parts_b), _cat(parts_c)
    return {
        "criterion": criterion,
        "folds": folds,
        "pooled_S_vs_baseline": nh.summarize_arm_vs_base(S, Bv, dates),
        "pooled_S_vs_C": nh.summarize_arm_vs_base(S, C, dates),
        "pooled_C_vs_baseline": nh.summarize_arm_vs_base(C, Bv, dates),
    }


IMPROVE_KEYS = (("puckline", "clv_novig_same_line_pp", +1), ("moneyline", "clv_novig_same_line_pp", +1),
                ("puckline", "brier_full_slate", -1), ("moneyline", "brier_full_slate", -1), ("totals", "brier_full_slate", -1))
WORSE_KEYS = IMPROVE_KEYS + (("puckline", "log_loss_full_slate", -1), ("moneyline", "log_loss_full_slate", -1),
                             ("totals", "clv_novig_same_line_pp", +1))


def _sig_dir(summary: dict[str, Any], market: str, metric: str, good_sign: int) -> int:
    d = (summary.get(market) or {}).get("delta_vs_baseline", {}).get(metric) or {}
    if not d.get("significant") or d.get("delta") is None:
        return 0
    return 1 if (d["delta"] * good_sign) > 0 else -1


def gate(primary: dict[str, Any], lag2: dict[str, Any]) -> dict[str, Any]:
    vs0, vsC, lag2_vs0 = primary["pooled_S_vs_baseline"], primary["pooled_S_vs_C"], lag2["pooled_S_vs_baseline"]
    improved = [f"{m}.{k}" for m, k, s in IMPROVE_KEYS if _sig_dir(vs0, m, k, s) == 1]
    worse = [f"{m}.{k}" for m, k, s in WORSE_KEYS if _sig_dir(vs0, m, k, s) == -1]
    robust = [x for x in improved if _sig_dir(lag2_vs0, *x.split("."), dict((f"{m}.{k}", s) for m, k, s in IMPROVE_KEYS)[x]) == 1]
    beats_c = [x for x in improved if _sig_dir(vsC, *x.split("."), dict((f"{m}.{k}", s) for m, k, s in IMPROVE_KEYS)[x]) == 1]
    ship_metrics = sorted(set(robust) & set(beats_c))
    ship = bool(ship_metrics) and not worse
    reasons = []
    if not improved:
        reasons.append("no CLV/Brier metric significantly better than production (nested pooled S vs 0)")
    if worse:
        reasons.append(f"significantly worse: {worse}")
    if improved and not robust:
        reasons.append("improvement not significant at lag 2")
    if improved and not beats_c:
        reasons.append("improvement not significant vs the aggregation-only control C")
    return {"decision": "ship" if ship else "rejected", "improved_vs_production": improved, "worse_vs_production": worse,
            "robust_at_lag2": robust, "beats_aggregation_control": beats_c, "ship_metrics": ship_metrics,
            "reasons": reasons or ["all gate conditions met"]}


def _clean(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def _parity_vs_lambda_artifact(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Production arm on the lambda artifact's window (2026 truncated to its row count) vs the stored numbers."""
    art = json.loads(LAMBDA_ARTIFACT.read_text())
    n26 = int(art["dataset"]["by_season"]["2026"])
    idx26 = set([i for i, r in enumerate(rows) if r["season"] == 2026][:n26])
    keep = [r for i, r in enumerate(rows) if r["season"] < 2026 or i in idx26]
    ev = nh.evaluate_arm(keep, **PROD_ARM)
    ref = art["candidates_vs_baseline_full_3seasons"]["disp_km_2_00_additive_net"]["puckline"]
    got = {"n_rows": len(keep), "pl_n": int((ev["pl_m"] > 0).sum()), "pl_brier": round(_mmean(ev, "pl_br", "pl_m"), 4),
           "pl_log_loss": round(_mmean(ev, "pl_ll", "pl_m"), 4), "pl_triggered_n": int((ev["pl_t_m"] > 0).sum())}
    exp = {"n_rows": int(art["dataset"]["n_rows"]), "pl_n": ref["brier_full_slate"]["n"], "pl_brier": ref["brier_full_slate"]["mean"],
           "pl_log_loss": ref["log_loss_full_slate"]["mean"], "pl_triggered_n": ref["brier_triggered"]["n"]}
    return {"recomputed": got, "lambda_artifact": exp, "match": got == exp}


def _load_rows(lag_days: int, apply_injuries: bool, s_df, g_df, df_home, an_lookup) -> list[dict[str, Any]]:
    inj = nh.build_causal_nhl_injuries(s_df, g_df, lag_days=lag_days)[0] if apply_injuries else {}
    rows, _ = nh.build_causal_dataset(df_home, an_lookup, inj, lag_days=lag_days, apply_injuries=apply_injuries)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--extended", action="store_true", help="edge-of-grid extension; baseline = shipped NHL_SIT_* config")
    args = ap.parse_args()
    global W5_GRID, KPP_GRID, KPK_GRID, BASE_KEY
    if args.extended:
        from ingestors.stats_nhl import NHL_SIT_K_PEN, NHL_SIT_K_PK, NHL_SIT_K_PP, NHL_SIT_W_5V5, NHL_SIT_W_OTHER, NHL_SIT_W_ST

        live = {"w_5v5": NHL_SIT_W_5V5, "w_st": NHL_SIT_W_ST, "w_other": NHL_SIT_W_OTHER, "k_pp": NHL_SIT_K_PP, "k_pk": NHL_SIT_K_PK, "k_pen": NHL_SIT_K_PEN}
        assert live == PROD_SIT, live
        W5_GRID, KPP_GRID, KPK_GRID = EXT_W5_GRID, EXT_K_GRID, EXT_K_GRID
        BASE_KEY = _cfg_key(PROD_SIT)
        nh.B_BOOT = 4000  # pre-registered protocol for the extension: game-day bootstrap B = 4,000
    if args.out is None:
        args.out = EXT_OUT_JSON if args.extended else OUT_JSON
    t0 = time.time()

    s_df, g_df = nh._ensure_nhl_player_gamelogs()
    df_home = _load_moneypuck_games(min_season=2024)
    sit_df = _load_situational(min_season=2024)
    hist = SituationalHistory(sit_df)
    an_raw = json.loads(nh.AN_NHL_CACHE.read_text(encoding="utf-8"))
    an_games = an_raw.get("games", an_raw) if isinstance(an_raw, dict) else an_raw
    an_lookup = {(str(r["date"]), normalize_team_name("NHL", str(r["home_team"])), normalize_team_name("NHL", str(r["away_team"]))): r
                 for r in an_games}

    out: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "description": __doc__.strip().splitlines()[0],
        "production_arm": {**PROD_ARM, "nhl_off_shrinkage": NHL_OFF_SHRINKAGE, "nhl_def_shrinkage": NHL_DEF_SHRINKAGE,
                           "sos_blend": "0.65 season + 0.35 32-day ridge", "xg_weight": settings.nhl_xg_weight},
        "grid": {"w_5v5": W5_GRID, "k_pp": KPP_GRID, "k_pk": KPK_GRID, "k_pen": KPEN_GRID, "w_st": W_ST, "w_other": W_OTHER,
                 "anchor_C": ANCHOR},
        "bootstrap": {"unit": "game day", "B": nh.B_BOOT, "seed": nh.SEED},
        "baseline": ("shipped special-teams config " + BASE_KEY) if BASE_KEY else "pooled all-situations rebuild",
    }

    runs: dict[str, Any] = {}
    for label, lag, inj in (("lag1", 1, True), ("lag2", 2, True), ("no_injuries", 1, False)):
        rows = _load_rows(lag, inj, s_df, g_df, df_home, an_lookup)
        ctx = build_context(df_home, lag_days=lag)
        parity = attach_situational(rows, ctx, hist)
        assert parity["baseline_rebuild_max_abs_diff"] < 1e-9, parity
        lambda_parity = _parity_vs_lambda_artifact(rows) if label == "lag1" else None
        n_before = len(rows)
        rows = [r for r in rows if r["_h_sit"] and r["_a_sit"]]
        variants = {_cfg_key(p): variant_rows(rows, p) for p in _grid()}
        res: dict[str, Any] = {"n_rows": len(rows), "dropped_missing_situational": n_before - len(rows),
                               "by_season": {str(s): sum(1 for r in rows if r["season"] == s) for s in (2024, 2025, 2026)},
                               "baseline_rebuild": parity}
        if label == "lag1":
            res["parity_vs_lambda_artifact"] = lambda_parity
            assert lambda_parity["match"], lambda_parity
            res["nested_min_combined_brier"] = run_nested(rows, variants, "min_combined_brier")
            res["nested_max_clv_brier_guard"] = run_nested(rows, variants, "max_clv_with_brier_guard")
            # Final constants = same criterion on all seasons (reported; production only if the gate passes).
            full = [(p, _comb_brier(nh.evaluate_arm(variants[_cfg_key(p)], **PROD_ARM))) for p in _grid()]
            res["full_3season_selection"] = {"selected": min(full, key=lambda x: x[1])[0],
                                             "baseline_combined_brier": round(_comb_brier(nh.evaluate_arm(rows, **PROD_ARM)), 6),
                                             "top5": [{"cfg": _cfg_key(p), "combined_brier": round(b, 6)} for p, b in sorted(full, key=lambda x: x[1])[:5]]}
        else:
            res["nested_min_combined_brier"] = run_nested(rows, variants, "min_combined_brier")
        runs[label] = res
        print(f"[{label}] rows={len(rows)} ({time.time() - t0:.0f}s)", flush=True)

    out["runs"] = runs
    out["gate"] = gate(runs["lag1"]["nested_min_combined_brier"], runs["lag2"]["nested_min_combined_brier"])
    out["decision"] = out["gate"]["decision"]
    out["selected_constants"] = runs["lag1"]["full_3season_selection"]["selected"] if out["decision"] == "ship" else None
    out["elapsed_sec"] = round(time.time() - t0, 1)
    args.out.write_text(json.dumps(_clean(out), indent=2) + "\n", encoding="utf-8")

    p = runs["lag1"]["nested_min_combined_brier"]["pooled_S_vs_baseline"]
    for mk in ("puckline", "moneyline", "totals"):
        d = p[mk]["delta_vs_baseline"]
        print(mk, {k: (v.get("delta"), v.get("ci_95"), v.get("significant")) for k, v in d.items() if isinstance(v, dict) and "delta" in v})
    print("folds:", [(f["test_season"], _cfg_key(f["selected"])) for f in runs["lag1"]["nested_min_combined_brier"]["folds"]])
    print("gate:", json.dumps(out["gate"]))
    print(f"wrote {args.out} ({out['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
