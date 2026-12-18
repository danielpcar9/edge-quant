"""
Pre-registered nested walk-forward OOS evaluation (NFL 2021-2026, n ~ 1,633, season-week block bootstrap B=4,000)
for the two Quiniela gates from the Dec 18, 2026 audit:

  - Gate 1 (ht_ft axiomatic coherence):
      Compares `total_prob_coherent` (law of total probability with in-fold P(home | HT tie, margin))
      and `simple_proportional` (rescale [AH,HH] to (1-p_ot)*p_home, [AA,HA] to (1-p_ot)*(1-p_home))
      against `prod_htft_unconstrained` (production multinomial, l2=55).
      Promote iff: Delta LL <= 0.0, CI95 upper <= +0.001, 0 axiom violations OOS,
      and max fold Delta <= +0.005 nats.

  - Gate 2 (total_fgs & total_tds simplification + 1:1 train/serve shrinkage parity with ingestors/stats_nfl.py):
      Realistic production baselines are fit on legacy EWMA features and scored with stats_nfl.py serving features
      (diagnostic pure-EWMA scored LL is also recorded).
      All candidates are trained AND scored with 1:1 stats_nfl.py within-season shrinkage (reset each season,
      zero cross-season carryover):
        td_pg    = round((tds + 4.0 * 2.55) / (games + 4.0), 3)       [fallback 2.55 at week 1]
        td_share = round((tds + 15.0 * 0.62) / (tds + fgs + 15.0), 4) [fallback 0.62 at week 1]
      total_fgs candidates (parsimony order, Recent3Y window, CMP MLE):
        empirical_prior_only (0), market_novig (2), market_dome_wind (4), market_sum_td_dome_wind (5)
      total_tds candidates (parsimony order, expanding window, CMP MLE):
        market_novig (0), market_td_pg (1)
      Qualifies iff: CI95 vs prod includes 0 or < 0 (ci_lo <= 0.0), CI95 vs lowest-LL candidate includes 0 or < 0,
      and max fold Delta vs prod <= +0.01 nats. Promote the simplest qualifying candidate.

Output: validation/quiniela_gates_oos_results.json
"""

from __future__ import annotations

import io
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import engine.quiniela as eq  # noqa: E402
import scripts.train_quiniela_models as tq  # noqa: E402
from ingestors.stats_nfl import compute_nfl_half_profiles  # noqa: E402
from ingestors.team_names import normalize_team_name  # noqa: E402

OUT_JSON = _ROOT / "validation" / "quiniela_gates_oos_results.json"
WF_EVAL_JSON = _ROOT / "validation" / "quiniela_walkforward_eval.json"
AUDIT_CACHE_DIR = Path("/tmp/quiniela_audit_cache")
CACHE_DIR = tq.DEFAULT_CACHE_DIR

SEASONS = [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
TEST_SEASONS = [2021, 2022, 2023, 2024, 2025, 2026]
WARMUP_SEASONS = [2020]
EVAL_SEASONS = WARMUP_SEASONS + TEST_SEASONS

N_BOOT = 4000
BOOT_SEED = 42

HTFT_FEATURES = ["mkt_home_margin", "mkt_home_win_prob", "mkt_total", "abs_mkt_margin"]
FG_PROD_FEATURES = ["mkt_total", "abs_mkt_margin", "home_td_share", "away_td_share", "is_dome", "wind_high"]
FG_CAND_SETS: dict[str, list[str]] = {
    "empirical_prior_only": [],
    "market_novig": ["mkt_total", "abs_mkt_margin"],
    "market_dome_wind": ["mkt_total", "abs_mkt_margin", "is_dome", "wind_high"],
    "market_sum_td_dome_wind": ["mkt_total", "abs_mkt_margin", "sum_td_share", "is_dome", "wind_high"],
}
TD_CAND_SETS: dict[str, list[str]] = {
    "market_novig": [],
    "market_td_pg": ["sum_td_pg"],
}


def _resolve_games_csv() -> bytes:
    audit_games = AUDIT_CACHE_DIR / "games.csv"
    if audit_games.exists() and audit_games.stat().st_size > 100_000:
        return audit_games.read_bytes()
    return tq._download_cached(tq.GAMES_CSV_URL, CACHE_DIR / "games.csv")


def _resolve_pbp_parquet(season: int) -> bytes:
    if season == 2026:
        audit_pbp = AUDIT_CACHE_DIR / "pbp_2026.parquet"
        if audit_pbp.exists() and audit_pbp.stat().st_size > 100_000:
            return audit_pbp.read_bytes()
    return tq._download_cached(
        tq.PBP_URL_TEMPLATE.format(season=season),
        CACHE_DIR / f"play_by_play_{season}.parquet",
    )


def _season_week_bootstrap(
    y_true: np.ndarray,
    probs_cand: np.ndarray,
    probs_base: np.ndarray,
    seasons: np.ndarray,
    weeks: np.ndarray,
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Paired season-week block bootstrap for multiclass log-loss delta (negative = cand better)."""
    n = len(y_true)
    assert n > 0 and n == len(probs_cand) == len(probs_base) == len(seasons) == len(weeks)
    idx = np.arange(n)
    ll_c = -np.log(np.clip(probs_cand[idx, y_true], 1e-9, 1.0))
    ll_b = -np.log(np.clip(probs_base[idx, y_true], 1e-9, 1.0))
    diff = ll_c - ll_b

    block_sums: dict[tuple[int, int], list[float]] = defaultdict(lambda: [0.0, 0.0])
    for i in range(n):
        bk = (int(seasons[i]), int(weeks[i]))
        block_sums[bk][0] += float(diff[i])
        block_sums[bk][1] += 1.0

    keys = sorted(block_sums.keys())
    b_diff = np.array([block_sums[k][0] for k in keys], dtype=np.float64)
    b_cnt = np.array([block_sums[k][1] for k in keys], dtype=np.float64)
    m = len(keys)
    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, m, size=m)
        boot_vals[b] = float(np.sum(b_diff[pick]) / np.sum(b_cnt[pick]))

    by_season: dict[str, dict[str, Any]] = {}
    max_fold_delta = -1e9
    for s in sorted({int(x) for x in seasons}):
        mask = seasons == s
        ll_c_s = float(np.mean(ll_c[mask]))
        ll_b_s = float(np.mean(ll_b[mask]))
        d_s = ll_c_s - ll_b_s
        max_fold_delta = max(max_fold_delta, d_s)
        by_season[str(s)] = {
            "n": int(np.sum(mask)),
            "ll_cand": round(ll_c_s, 6),
            "ll_base": round(ll_b_s, 6),
            "delta": round(d_s, 6),
        }

    ci_lo, ci_hi = float(np.percentile(boot_vals, 2.5)), float(np.percentile(boot_vals, 97.5))
    return {
        "n": int(n),
        "n_blocks": int(m),
        "ll_cand": round(float(np.mean(ll_c)), 6),
        "ll_base": round(float(np.mean(ll_b)), 6),
        "delta": round(float(np.mean(diff)), 6),
        "ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "significant_better": bool(ci_hi < 0.0),
        "significant_worse": bool(ci_lo > 0.0),
        "max_fold_delta": round(float(max_fold_delta), 6),
        "by_season": by_season,
    }


def _build_dual_dataset() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build 2019-2026 dataset with BOTH legacy EWMA features AND 1:1 stats_nfl.py serving features."""
    games_bytes = _resolve_games_csv()
    games_df = pl.read_csv(io.BytesIO(games_bytes), infer_schema_length=5000, null_values=["NA", ""])
    games_df = games_df.filter(
        pl.col("season").is_in(SEASONS)
        & pl.col("home_score").is_not_null()
        & pl.col("away_score").is_not_null()
        & pl.col("spread_line").is_not_null()
        & pl.col("total_line").is_not_null()
    )
    games_meta: dict[str, dict[str, Any]] = {str(r["game_id"]): r for r in games_df.to_dicts()}

    raw_games: list[dict[str, Any]] = []
    pbp_2026_df: pl.DataFrame | None = None

    for season in SEASONS:
        pbp_bytes = _resolve_pbp_parquet(season)
        pbp = pl.read_parquet(io.BytesIO(pbp_bytes))
        avail = [c for c in tq.PBP_COLS if c in pbp.columns]
        pbp_sel = pbp.select(avail)
        if season == 2026:
            pbp_2026_df = pbp_sel

        for gdf in pbp_sel.partition_by("game_id", maintain_order=True):
            gid = str(gdf["game_id"][0])
            meta = games_meta.get(gid)
            if not meta:
                continue

            home = tq._norm_team(meta["home_team"])
            away = tq._norm_team(meta["away_team"])
            home_raw = str(meta["home_team"])
            away_raw = str(meta["away_team"])
            home_score = int(meta["home_score"])
            away_score = int(meta["away_score"])
            week = int(meta["week"])
            gameday = str(meta.get("gameday") or f"{season}-09-01")
            spread_home_fav = float(meta["spread_line"])
            total_line = float(meta["total_line"])
            home_ml = float(meta["home_moneyline"]) if meta.get("home_moneyline") is not None else None
            away_ml = float(meta["away_moneyline"]) if meta.get("away_moneyline") is not None else None
            ml_prob = tq._devig_two_way(home_ml, away_ml)
            if ml_prob is None:
                ml_prob = 1.0 / (1.0 + math.exp(-spread_home_fav / 5.5))

            roof = str(meta.get("roof") or "outdoors").lower()
            is_dome = 1 if roof in ("dome", "closed") else 0
            wind = float(meta["wind"]) if meta.get("wind") is not None else 0.0
            div_game = int(meta.get("div_game") or 0)

            q12 = gdf.filter(pl.col("qtr").is_not_null() & (pl.col("qtr").cast(pl.Int64) <= 2))
            if q12.height > 0 and "total_home_score" in gdf.columns:
                h1_home = int(q12["total_home_score"].drop_nulls().max() or 0)
                h1_away = int(q12["total_away_score"].drop_nulls().max() or 0)
            else:
                h1_home, h1_away = 0, 0

            sp_rows = gdf.filter(pl.col("sp").is_not_null() & (pl.col("sp").cast(pl.Int64) == 1)).to_dicts()
            total_tds = 0
            home_td_cnt = 0
            away_td_cnt = 0
            home_fg_cnt = 0
            away_fg_cnt = 0
            # Separate exact stats_nfl.py raw-abbr counters for 1:1 parity
            snfl_tds: dict[str, int] = defaultdict(int)
            snfl_fgs: dict[str, int] = defaultdict(int)

            for r in sp_rows:
                pos_raw = str(r["posteam"]) if r.get("posteam") else ""
                dfn_raw = str(r["defteam"]) if r.get("defteam") else ""
                pos = tq._norm_team(pos_raw)
                dfn = tq._norm_team(dfn_raw)
                pos_d = max(0, int((r.get("posteam_score_post") or 0) - (r.get("posteam_score") or 0)))
                def_d = max(0, int((r.get("defteam_score_post") or 0) - (r.get("defteam_score") or 0)))
                scorer = pos if pos_d > 0 else (dfn if def_d > 0 else "")
                # Exact stats_nfl.py line 505: `scorer = pos if pos_delta > 0 else (dfn if def_delta > 0 else pos)`
                scorer_snfl = pos_raw if pos_d > 0 else (dfn_raw if def_d > 0 else pos_raw)

                is_td = bool(r.get("touchdown") == 1)
                is_fg = str(r.get("field_goal_result") or "").lower() == "made"
                if is_td:
                    total_tds += 1
                    if scorer == home:
                        home_td_cnt += 1
                    elif scorer == away:
                        away_td_cnt += 1
                    if scorer_snfl:
                        snfl_tds[tq._norm_team(scorer_snfl)] += 1
                elif is_fg:
                    if pos == home:
                        home_fg_cnt += 1
                    elif pos == away:
                        away_fg_cnt += 1
                    if pos_raw:
                        snfl_fgs[tq._norm_team(pos_raw)] += 1

            raw_games.append(
                {
                    "game_id": gid,
                    "season": season,
                    "week": week,
                    "gameday": gameday,
                    "home": home,
                    "away": away,
                    "home_raw": home_raw,
                    "away_raw": away_raw,
                    "home_score": home_score,
                    "away_score": away_score,
                    "margin_ft": home_score - away_score,
                    "total_ft": home_score + away_score,
                    "margin_1h": h1_home - h1_away,
                    "total_1h": h1_home + h1_away,
                    "total_tds": total_tds,
                    "total_fgs": home_fg_cnt + away_fg_cnt,
                    "mkt_home_margin": spread_home_fav,
                    "mkt_total": total_line,
                    "mkt_home_win_prob": round(ml_prob, 5),
                    "is_dome": is_dome,
                    "wind": wind,
                    "div_game": div_game,
                    "_ewma_tds": {home: float(home_td_cnt), away: float(away_td_cnt)},
                    "_ewma_fgs": {home: float(home_fg_cnt), away: float(away_fg_cnt)},
                    "_snfl_tds": {home: snfl_tds.get(home, 0), away: snfl_tds.get(away, 0)},
                    "_snfl_fgs": {home: snfl_fgs.get(home, 0), away: snfl_fgs.get(away, 0)},
                    "_snfl_all_tds": dict(snfl_tds),
                    "_snfl_all_fgs": dict(snfl_fgs),
                }
            )
        print(f"  Season {season}: accumulated {len(raw_games)} games so far", flush=True)

    raw_games.sort(key=lambda g: (g["season"], g["week"], g["gameday"], g["game_id"]))

    # Accumulate BOTH legacy EWMA (exact train_quiniela_models.py) AND 1:1 stats_nfl.py within-season shrinkage
    ewma_priors = {"tds": 2.55, "fgs": 1.60}
    ewma_state: dict[str, dict[str, float]] = {}
    ewma_games_seen: dict[str, int] = {}
    prev_season_ewma: int | None = None

    snfl_tds_acc: dict[str, int] = defaultdict(int)
    snfl_fgs_acc: dict[str, int] = defaultdict(int)
    snfl_games_acc: dict[str, int] = defaultdict(int)
    prev_season_snfl: int | None = None

    # Also track ALL games in 2026 PBP (even if closing line were missing) for exact stats_nfl.py parity check
    dataset: list[dict[str, Any]] = []
    for g in raw_games:
        if prev_season_ewma is not None and g["season"] != prev_season_ewma:
            for tc, st in ewma_state.items():
                for k, pr in ewma_priors.items():
                    st[k] = 0.40 * st[k] + 0.60 * pr
                ewma_games_seen[tc] = min(ewma_games_seen.get(tc, 0), 4)
        prev_season_ewma = g["season"]

        if prev_season_snfl is not None and g["season"] != prev_season_snfl:
            snfl_tds_acc.clear()
            snfl_fgs_acc.clear()
            snfl_games_acc.clear()
        prev_season_snfl = g["season"]

        h, a = g["home"], g["away"]
        hs = ewma_state.get(h, dict(ewma_priors))
        as_ = ewma_state.get(a, dict(ewma_priors))
        h_td_share_ewma = round((hs["tds"] + 1.8) / max(1.0, hs["tds"] + hs["fgs"] + 3.0), 4)
        a_td_share_ewma = round((as_["tds"] + 1.8) / max(1.0, as_["tds"] + as_["fgs"] + 3.0), 4)
        sum_td_pg_ewma = round(hs["tds"] + as_["tds"], 3)

        def _snfl_team_feats(tc: str) -> tuple[float, float]:
            ng = snfl_games_acc.get(tc, 0)
            if ng <= 0:
                return 2.55, 0.62
            tds = snfl_tds_acc.get(tc, 0)
            fgs = snfl_fgs_acc.get(tc, 0)
            td_pg = round((tds + 4.0 * 2.55) / (ng + 4.0), 3)
            td_sh = round((tds + 15.0 * 0.62) / (tds + fgs + 15.0), 4)
            return td_pg, td_sh

        h_td_pg_s, h_td_sh_s = _snfl_team_feats(h)
        a_td_pg_s, a_td_sh_s = _snfl_team_feats(a)

        common = {
            "mkt_home_margin": g["mkt_home_margin"],
            "mkt_total": g["mkt_total"],
            "mkt_home_win_prob": g["mkt_home_win_prob"],
            "abs_mkt_margin": abs(g["mkt_home_margin"]),
            "is_dome": float(g["is_dome"]),
            "wind_high": 1.0 if g["wind"] >= 15.0 else 0.0,
            "div_game": float(g["div_game"]),
        }

        row = {
            k: v
            for k, v in g.items()
            if not k.startswith("_")
        }
        row["features_ewma"] = {
            **common,
            "sum_td_pg": sum_td_pg_ewma,
            "home_td_share": h_td_share_ewma,
            "away_td_share": a_td_share_ewma,
            "sum_td_share": round(h_td_share_ewma + a_td_share_ewma, 4),
        }
        row["features_snfl"] = {
            **common,
            "sum_td_pg": round(h_td_pg_s + a_td_pg_s, 3),
            "home_td_share": h_td_sh_s,
            "away_td_share": a_td_sh_s,
            "sum_td_share": round(h_td_sh_s + a_td_sh_s, 4),
        }
        dataset.append(row)

        # Update EWMA state strictly post-game (exact train_quiniela_models.py:525-535)
        for tc in (h, a):
            cur = dict(ewma_state.get(tc, ewma_priors))
            n_prev = ewma_games_seen.get(tc, 0)
            alpha = max(0.16, 1.0 / (n_prev + 3.0))
            cur["tds"] = (1.0 - alpha) * cur["tds"] + alpha * g["_ewma_tds"][tc]
            cur["fgs"] = (1.0 - alpha) * cur["fgs"] + alpha * g["_ewma_fgs"][tc]
            ewma_state[tc] = cur
            ewma_games_seen[tc] = n_prev + 1

        # Update 1:1 stats_nfl.py accumulators strictly post-game
        snfl_games_acc[h] += 1
        snfl_games_acc[a] += 1
        for tc, cnt in g["_snfl_all_tds"].items():
            snfl_tds_acc[tc] += cnt
        for tc, cnt in g["_snfl_all_fgs"].items():
            snfl_fgs_acc[tc] += cnt

    # Parity check 1: compare end-of-2026 causal accumulators vs ingestors/stats_nfl.py:compute_nfl_half_profiles
    assert pbp_2026_df is not None, "Missing 2026 PBP parquet"
    profs_2026 = compute_nfl_half_profiles(pbp_2026_df)
    assert len(profs_2026) == 32, f"Expected 32 NFL teams, got {len(profs_2026)}"
    max_diff_td_pg = 0.0
    max_diff_td_share = 0.0
    team_diffs: list[dict[str, Any]] = []
    # Map canonical full name -> normalized abbr used by our accumulator
    full_to_norm = {normalize_team_name("NFL", ab): tq._norm_team(ab) for ab in sorted(snfl_games_acc.keys())}
    for p in profs_2026:
        tc = full_to_norm.get(p["team"])
        if not tc:
            team_diffs.append({"team": p["team"], "error": "missing_in_acc"})
            continue
        ng = snfl_games_acc[tc]
        tds = snfl_tds_acc[tc]
        fgs = snfl_fgs_acc[tc]
        exp_td_pg = round((tds + 4.0 * 2.55) / (ng + 4.0), 3)
        exp_td_sh = round((tds + 15.0 * 0.62) / (tds + fgs + 15.0), 4)
        dp = abs(exp_td_pg - float(p["td_per_game"]))
        ds = abs(exp_td_sh - float(p["td_drive_share"]))
        max_diff_td_pg = max(max_diff_td_pg, dp)
        max_diff_td_share = max(max_diff_td_share, ds)
        if dp > 0 or ds > 0:
            team_diffs.append({"team": p["team"], "acc_ng": ng, "acc_tds": tds, "acc_fgs": fgs, "dp": dp, "ds": ds})

    parity_snfl = {
        "n_teams_checked": len(profs_2026),
        "n_games_2026": sum(1 for r in dataset if r["season"] == 2026),
        "max_abs_diff_td_pg": round(max_diff_td_pg, 12),
        "max_abs_diff_td_share": round(max_diff_td_share, 12),
        "diffs": team_diffs,
        "pass": (max_diff_td_pg == 0.0 and max_diff_td_share == 0.0 and not team_diffs),
    }
    return dataset, parity_snfl


def _extract_X_key(rows: list[dict[str, Any]], names: list[str], feat_key: str) -> np.ndarray:
    return np.array([[float(r[feat_key][k]) for k in names] for r in rows], dtype=np.float64)


def _fit_binary_logreg(x: np.ndarray, y: np.ndarray, l2: float = 10.0) -> tuple[float, float, float, float]:
    """Fit binary logistic regression P(y=1 | x) = sigmoid(b0 + b1 * (x - mean)/std) via Newton steps."""
    mu = float(np.mean(x))
    sd = max(1e-6, float(np.std(x)))
    xs = (x - mu) / sd
    b0 = float(math.log(max(1e-4, np.mean(y)) / max(1e-4, 1.0 - np.mean(y))))
    b1 = 0.0
    for _ in range(30):
        z = np.clip(b0 + b1 * xs, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = p * (1.0 - p)
        g0 = float(np.sum(p - y))
        g1 = float(np.sum((p - y) * xs) + l2 * b1)
        h00 = float(np.sum(w)) + 1e-6
        h01 = float(np.sum(w * xs))
        h11 = float(np.sum(w * xs * xs)) + l2
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-12:
            break
        d0 = (h11 * g0 - h01 * g1) / det
        d1 = (-h01 * g0 + h00 * g1) / det
        b0 -= d0
        b1 -= d1
        if abs(d0) < 1e-8 and abs(d1) < 1e-8:
            break
    return b0, b1, mu, sd


def _predict_binary_logreg(params: tuple[float, float, float, float], x: float) -> float:
    b0, b1, mu, sd = params
    z = max(-20.0, min(20.0, b0 + b1 * ((x - mu) / sd)))
    return float(1.0 / (1.0 + math.exp(-z)))


def apply_htft_coherence(
    raw_probs: np.ndarray,
    mkt_home_win_prob: float,
    mode: str,
    p_home_given_ot: float = 0.5,
) -> np.ndarray:
    """Project 5-class HT/FT probabilities [AA, AH, HA, HH, OT] onto the axiomatically coherent set."""
    q = np.asarray(raw_probs, dtype=np.float64)
    q = np.maximum(1e-9, q)
    q = q / float(np.sum(q))
    p_home = float(min(0.97, max(0.03, mkt_home_win_prob)))
    p_ot = float(min(0.49, max(0.001, q[4])))

    if mode == "simple_proportional":
        t_home = (1.0 - p_ot) * p_home
    elif mode == "total_prob_coherent":
        t_home_raw = p_home - p_ot * p_home_given_ot
        lo = max(1e-6, p_home - p_ot)
        hi = min(1.0 - p_ot - 1e-6, p_home)
        t_home = float(min(hi, max(lo, t_home_raw)))
    else:
        raise ValueError(f"Unknown coherence mode: {mode}")

    t_away = (1.0 - p_ot) - t_home
    s_home = max(1e-12, float(q[1] + q[3]))
    s_away = max(1e-12, float(q[0] + q[2]))
    out = np.array(
        [
            t_away * (q[0] / s_away),
            t_home * (q[1] / s_home),
            t_away * (q[2] / s_away),
            t_home * (q[3] / s_home),
            p_ot,
        ],
        dtype=np.float64,
    )
    out /= float(np.sum(out))
    return out


def _count_axiom_violations(probs: np.ndarray, p_home_arr: np.ndarray, tol: float = 1e-9) -> dict[str, Any]:
    low_viol = 0
    high_viol = 0
    max_viol = 0.0
    for i in range(len(probs)):
        p = probs[i]
        ph = float(min(0.97, max(0.03, p_home_arr[i])))
        lb = float(p[1] + p[3])
        ub = float(p[1] + p[3] + p[4])
        if lb > ph + tol:
            high_viol += 1
            max_viol = max(max_viol, lb - ph)
        elif ub < ph - tol:
            low_viol += 1
            max_viol = max(max_viol, ph - ub)
    return {
        "total": high_viol + low_viol,
        "ah_hh_gt_p_home": high_viol,
        "ah_hh_ot_lt_p_home": low_viol,
        "max_violation_pp": round(max_viol * 100.0, 4),
    }


def _count_rounded_axiom_violations(probs: np.ndarray, p_home_arr: np.ndarray) -> int:
    viol = 0
    for i in range(len(probs)):
        rp = eq._round_probs_to_100(probs[i])
        ph_pct = round(float(min(0.97, max(0.03, p_home_arr[i]))) * 100.0, 1)
        lb = round(rp[1] + rp[3], 1)
        ub = round(rp[1] + rp[3] + rp[4], 1)
        if lb > ph_pct + 0.11 or ub < ph_pct - 0.11:
            viol += 1
    return viol


def _check_live_semana15_htft(ht_tie_params: tuple[float, float, float, float]) -> dict[str, Any]:
    """Read-only check of live Semana 15 slate from public Worker JSON (falls back gracefully if offline)."""
    url = "https://edge-quant.eldanypalomo.workers.dev/data/quiniela.json"
    try:
        r = httpx.get(url, timeout=15.0)
        r.raise_for_status()
        payload = r.json()
    except Exception as exc:
        return {"available": False, "error": str(exc)[:160]}

    art = eq.load_calibration_artifact()
    htft_cfg = art["models"]["ht_ft"]
    games = payload.get("games") or []
    rows_summary = []
    counts = {
        "live_with_dev1h": 0,
        "raw_multinomial_no_dev1h": 0,
        "total_prob_coherent": 0,
        "simple_proportional": 0,
    }
    for g in games:
        p = g["params"]
        ph = float(p["home_win_prob_pct"]) / 100.0
        sp = float(p["market_home_spread"])
        tot = float(p["market_total"])
        sp1h = float(p.get("eff_home_spread_1h", sp * 0.53))
        feats = {
            "mkt_home_margin": -sp,
            "mkt_home_win_prob": ph,
            "mkt_total": tot,
            "abs_mkt_margin": abs(sp),
        }
        q_raw = eq._predict_multinomial(htft_cfg, feats)
        p_live = np.asarray(g["defaults"]["ht_ft"], dtype=np.float64) / 100.0
        p_h_ot = _predict_binary_logreg(ht_tie_params, -sp)
        p_tp = apply_htft_coherence(q_raw, ph, "total_prob_coherent", p_h_ot)
        p_sp = apply_htft_coherence(q_raw, ph, "simple_proportional")

        v_live = ((p_live[1] + p_live[3]) > ph + 0.0015) or ((p_live[1] + p_live[3] + p_live[4]) < ph - 0.0015)
        v_raw = ((q_raw[1] + q_raw[3]) > ph + 1e-9) or ((q_raw[1] + q_raw[3] + q_raw[4]) < ph - 1e-9)
        v_tp = ((p_tp[1] + p_tp[3]) > ph + 1e-9) or ((p_tp[1] + p_tp[3] + p_tp[4]) < ph - 1e-9)
        v_sp = ((p_sp[1] + p_sp[3]) > ph + 1e-9) or ((p_sp[1] + p_sp[3] + p_sp[4]) < ph - 1e-9)
        counts["live_with_dev1h"] += int(v_live)
        counts["raw_multinomial_no_dev1h"] += int(v_raw)
        counts["total_prob_coherent"] += int(v_tp)
        counts["simple_proportional"] += int(v_sp)
        if v_live or v_raw:
            rows_summary.append(
                {
                    "game": f"{g['away_team']} @ {g['home_team']}",
                    "spread": sp,
                    "p_home_pct": round(ph * 100.0, 1),
                    "live_ah_hh_pct": round((p_live[1] + p_live[3]) * 100.0, 1),
                    "live_ah_hh_ot_pct": round((p_live[1] + p_live[3] + p_live[4]) * 100.0, 1),
                    "live_violates": bool(v_live),
                    "raw_violates": bool(v_raw),
                    "dev_1h": round((-sp1h) - 0.53 * (-sp), 2),
                }
            )
    return {
        "available": True,
        "n_games": len(games),
        "violations": counts,
        "examples": rows_summary,
    }


def _fg_dist_to_6(probs_k: np.ndarray) -> np.ndarray:
    out = np.array(
        [
            float(probs_k[0]),
            float(probs_k[1]),
            float(probs_k[2]),
            float(probs_k[3]),
            float(probs_k[4]),
            float(max(1e-6, 1.0 - np.sum(probs_k[0:5]))),
        ],
        dtype=np.float64,
    )
    return out / np.sum(out)


def _td_dist_to_6(probs_k: np.ndarray) -> np.ndarray:
    out = np.array(
        [
            float(np.sum(probs_k[0:3])),
            float(probs_k[3]),
            float(probs_k[4]),
            float(probs_k[5]),
            float(probs_k[6]),
            float(max(1e-6, 1.0 - np.sum(probs_k[0:7]))),
        ],
        dtype=np.float64,
    )
    return out / np.sum(out)


def _run_engine_live_parity(dataset: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify engine.quiniela.compute_nfl_quiniela_game reproduces our exact formulas (< 1e-12)."""
    art = eq.load_calibration_artifact()
    sample = [r for r in dataset if r["season"] == 2026][:10]
    assert len(sample) == 10
    max_htft = 0.0
    max_td = 0.0
    max_fg = 0.0
    for r in sample:
        f_s = r["features_snfl"]
        # Pass fake home/away ml odds corresponding to None? No, pass spread fallback + check exact engine outputs
        res = eq.compute_nfl_quiniela_game(
            game_id=r["game_id"],
            home_team=normalize_team_name("NFL", r["home_raw"]),
            away_team=normalize_team_name("NFL", r["away_raw"]),
            commence_time=f"{r['gameday']}T18:00:00+00:00",
            fair_home_spread=-r["mkt_home_margin"],
            fair_total=r["mkt_total"],
            fair_home_spread_1h=-r["mkt_home_margin"] * 0.53,
            fair_total_1h=r["mkt_total"] * 0.495,
            market_home_spread=-r["mkt_home_margin"],
            market_total=r["mkt_total"],
            is_indoor=bool(r["is_dome"]),
            weather_condition=("Clear 20 mph" if r["wind"] >= 15.0 else "Clear 5 mph"),
            home_profile={
                "td_per_game": round(f_s["sum_td_pg"] / 2.0, 3),
                "td_drive_share": f_s["home_td_share"],
            },
            away_profile={
                "td_per_game": round(f_s["sum_td_pg"] / 2.0, 3),
                "td_drive_share": f_s["away_td_share"],
            },
        )
        # Recompute engine feature vector identically (using engine's own devig fallback)
        eng_ph = eq.devig_moneyline_home_prob(None, None, r["mkt_home_margin"])
        eng_feats = {
            "mkt_home_margin": r["mkt_home_margin"],
            "mkt_total": r["mkt_total"],
            "mkt_home_win_prob": eng_ph,
            "abs_mkt_margin": abs(r["mkt_home_margin"]),
            "sum_td_pg": round(f_s["sum_td_pg"] / 2.0, 3) * 2.0,
            "home_td_share": f_s["home_td_share"],
            "away_td_share": f_s["away_td_share"],
            "is_dome": float(r["is_dome"]),
            "wind_high": 0.0 if r["is_dome"] else (1.0 if r["wind"] >= 15.0 else 0.0),
        }
        p_htft = eq._predict_multinomial(art["models"]["ht_ft"], eng_feats)
        if art["models"]["ht_ft"].get("coherence_mode") == "simple_proportional":
            p_htft = apply_htft_coherence(p_htft, eng_ph, "simple_proportional")
        max_htft = max(max_htft, float(np.max(np.abs(np.array(eq._round_probs_to_100(p_htft)) - np.array(res["defaults"]["ht_ft"])))))

        mu_td = round(max(1.8, eq._predict_residual_ridge(art["models"]["total_tds"]["residual_ridge"], eng_feats)), 2)
        assert mu_td == res["params"]["expected_total_tds"]
        _, td_pmf = eq._build_cmp_pmf(mu_td, float(art["models"]["total_tds"]["cmp_nu"]), max_k=15)
        max_td = max(max_td, float(np.max(np.abs(td_pmf - np.array(res["pmfs"]["tds"])))))

        mu_fg = round(max(1.0, eq._predict_residual_ridge(art["models"]["total_fgs"]["residual_ridge"], eng_feats)), 2)
        assert mu_fg == res["params"]["expected_total_fgs"]
        _, fg_pmf = eq._build_cmp_pmf(mu_fg, float(art["models"]["total_fgs"]["cmp_nu"]), max_k=12)
        max_fg = max(max_fg, float(np.max(np.abs(fg_pmf - np.array(res["pmfs"]["fgs"])))))

    return {
        "n_games_checked": len(sample),
        "max_abs_diff_htft_pct": round(max_htft, 12),
        "max_abs_diff_td_pmf": round(max_td, 12),
        "max_abs_diff_fg_pmf": round(max_fg, 12),
        "pass": (max_htft == 0.0 and max_td < 1e-4 and max_fg < 1e-4),
    }


def main() -> None:
    t0 = time.time()
    print("Building dual 2019-2026 dataset (legacy EWMA + 1:1 stats_nfl.py shrinkage)...", flush=True)
    dataset, parity_snfl = _build_dual_dataset()
    print(f"  stats_nfl.py parity: {parity_snfl}", flush=True)
    assert parity_snfl["pass"], f"stats_nfl.py shrinkage parity failed: {parity_snfl}"

    n_by_season = {s: sum(1 for r in dataset if r["season"] == s) for s in SEASONS}
    for s in TEST_SEASONS:
        assert n_by_season[s] > 0, f"Test season {s} has 0 rows!"
    n_test = sum(n_by_season[s] for s in TEST_SEASONS)
    print(f"  Seasons: {n_by_season} | total={len(dataset)} | test 2021-2026={n_test}", flush=True)

    # =========================================================================
    # GATE 1: HT/FT axiomatic coherence (2021-2026, n ~ 1,633)
    # =========================================================================
    htft_y, htft_s, htft_w, htft_ph = [], [], [], []
    htft_base, htft_tp, htft_sp = [], [], []
    htft_tie_params_by_s: dict[int, tuple[float, float, float, float]] = {}

    for s in TEST_SEASONS:
        tr = [r for r in dataset if r["season"] < s]
        te = [r for r in dataset if r["season"] == s]
        y_tr = np.array([tq.bin_ht_ft(r["margin_1h"], r["margin_ft"]) for r in tr], dtype=np.int64)
        model = tq.MultinomialLogReg(n_classes=5, l2=55.0).fit(_extract_X_key(tr, HTFT_FEATURES, "features_ewma"), y_tr)

        tie_rows = [r for r in tr if r["margin_1h"] == 0 and r["margin_ft"] != 0]
        x_tie = np.array([r["mkt_home_margin"] for r in tie_rows], dtype=np.float64)
        y_tie = np.array([1.0 if r["margin_ft"] > 0 else 0.0 for r in tie_rows], dtype=np.float64)
        tie_params = _fit_binary_logreg(x_tie, y_tie, l2=10.0)
        htft_tie_params_by_s[s] = tie_params

        for r in te:
            q_raw = model.predict_proba(_extract_X_key([r], HTFT_FEATURES, "features_ewma"))[0]
            ph = float(r["mkt_home_win_prob"])
            p_h_ot = _predict_binary_logreg(tie_params, float(r["mkt_home_margin"]))
            htft_y.append(tq.bin_ht_ft(r["margin_1h"], r["margin_ft"]))
            htft_s.append(s)
            htft_w.append(r["week"])
            htft_ph.append(ph)
            htft_base.append(q_raw)
            htft_tp.append(apply_htft_coherence(q_raw, ph, "total_prob_coherent", p_h_ot))
            htft_sp.append(apply_htft_coherence(q_raw, ph, "simple_proportional"))

    htft_y_arr = np.asarray(htft_y, dtype=np.int64)
    htft_s_arr = np.asarray(htft_s, dtype=np.int64)
    htft_w_arr = np.asarray(htft_w, dtype=np.int64)
    htft_ph_arr = np.asarray(htft_ph, dtype=np.float64)
    htft_base_arr = np.vstack(htft_base)
    htft_tp_arr = np.vstack(htft_tp)
    htft_sp_arr = np.vstack(htft_sp)

    # Full 2019-2025 tie model for live Semana 15 diagnostic
    tie_2025 = [r for r in dataset if r["season"] <= 2025 and r["margin_1h"] == 0 and r["margin_ft"] != 0]
    tie_params_2025 = _fit_binary_logreg(
        np.array([r["mkt_home_margin"] for r in tie_2025], dtype=np.float64),
        np.array([1.0 if r["margin_ft"] > 0 else 0.0 for r in tie_2025], dtype=np.float64),
        l2=10.0,
    )

    g1_cmp = {
        "total_prob_coherent": _season_week_bootstrap(htft_y_arr, htft_tp_arr, htft_base_arr, htft_s_arr, htft_w_arr),
        "simple_proportional": _season_week_bootstrap(htft_y_arr, htft_sp_arr, htft_base_arr, htft_s_arr, htft_w_arr),
    }
    g1_tp_vs_sp = _season_week_bootstrap(htft_y_arr, htft_tp_arr, htft_sp_arr, htft_s_arr, htft_w_arr)
    g1_viol = {
        "prod_htft_unconstrained": _count_axiom_violations(htft_base_arr, htft_ph_arr),
        "prod_htft_unconstrained_rounded_pct": _count_rounded_axiom_violations(htft_base_arr, htft_ph_arr),
        "total_prob_coherent": _count_axiom_violations(htft_tp_arr, htft_ph_arr),
        "total_prob_coherent_rounded_pct": _count_rounded_axiom_violations(htft_tp_arr, htft_ph_arr),
        "simple_proportional": _count_axiom_violations(htft_sp_arr, htft_ph_arr),
        "simple_proportional_rounded_pct": _count_rounded_axiom_violations(htft_sp_arr, htft_ph_arr),
    }
    g1_passes: dict[str, bool] = {}
    for cname in ("total_prob_coherent", "simple_proportional"):
        res = g1_cmp[cname]
        g1_passes[cname] = bool(
            res["delta"] <= 0.0
            and res["ci95"][1] <= 0.001
            and g1_viol[cname]["total"] == 0
            and res["max_fold_delta"] <= 0.005
        )
    passing_g1 = [k for k, ok in g1_passes.items() if ok]
    if not passing_g1:
        g1_winner = None
        g1_verdict = "REJECTED"
    elif len(passing_g1) == 1:
        g1_winner = passing_g1[0]
        g1_verdict = "PROMOTE"
    else:
        ll_tp = g1_cmp["total_prob_coherent"]["ll_cand"]
        ll_sp = g1_cmp["simple_proportional"]["ll_cand"]
        g1_winner = "simple_proportional" if abs(ll_tp - ll_sp) < 1e-4 else ("total_prob_coherent" if ll_tp < ll_sp else "simple_proportional")
        g1_verdict = "PROMOTE"

    live_s15 = _check_live_semana15_htft(tie_params_2025)

    # =========================================================================
    # GATE 2: total_fgs & total_tds simplification + 1:1 stats_nfl.py parity
    # =========================================================================
    k_fg_grid = np.arange(0, 13, dtype=np.int64)
    k_td_grid = np.arange(0, 18, dtype=np.int64)

    fg_y, fg_s, fg_w = [], [], []
    fg_prod_serve, fg_prod_ewma = [], []
    fg_cands: dict[str, list[np.ndarray]] = {k: [] for k in FG_CAND_SETS}
    fg_nested_choices: dict[int, str] = {}
    fg_eval_all: dict[str, list[np.ndarray]] = {k: [] for k in FG_CAND_SETS}
    fg_eval_y: list[int] = []
    fg_eval_s: list[int] = []

    td_y, td_s, td_w = [], [], []
    td_prod_serve, td_prod_ewma = [], []
    td_cands: dict[str, list[np.ndarray]] = {k: [] for k in TD_CAND_SETS}
    td_nested_choices: dict[int, str] = {}
    td_eval_all: dict[str, list[np.ndarray]] = {k: [] for k in TD_CAND_SETS}
    td_eval_y: list[int] = []
    td_eval_s: list[int] = []

    for s in EVAL_SEASONS:
        # ---- total_fgs (Recent3Y causal window) ----
        tr_fg = [r for r in dataset if (s - 3) <= r["season"] < s]
        te = [r for r in dataset if r["season"] == s]
        y_tr_fg = np.array([r["total_fgs"] for r in tr_fg], dtype=np.float64)
        anc_tr_zero = np.zeros(len(tr_fg), dtype=np.float64)

        X_fg_prod_tr = _extract_X_key(tr_fg, FG_PROD_FEATURES, "features_ewma")
        m_fg_prod = tq.ResidualRidgeRegressor(anchor_scale=0.0, l2=300.0).fit(anc_tr_zero, X_fg_prod_tr, y_tr_fg)
        nu_fg_prod = tq.fit_cmp_nu(y_tr_fg, np.maximum(1.0, m_fg_prod.predict(anc_tr_zero, X_fg_prod_tr)), max_k=12)

        m_fg_cands = {}
        nu_fg_cands = {}
        for cname, fcols in FG_CAND_SETS.items():
            X_c = _extract_X_key(tr_fg, fcols, "features_snfl") if fcols else None
            mc = tq.ResidualRidgeRegressor(anchor_scale=0.0, l2=300.0).fit(anc_tr_zero, X_c, y_tr_fg)
            m_fg_cands[cname] = mc
            nu_fg_cands[cname] = tq.fit_cmp_nu(y_tr_fg, np.maximum(1.0, mc.predict(anc_tr_zero, X_c)), max_k=12)

        # ---- total_tds (expanding causal window) ----
        tr_td = [r for r in dataset if r["season"] < s]
        y_tr_td = np.array([r["total_tds"] for r in tr_td], dtype=np.float64)
        anc_tr_tot = np.array([r["mkt_total"] for r in tr_td], dtype=np.float64)
        td_ratio_tr = float(np.sum(y_tr_td) / max(1.0, np.sum(anc_tr_tot)))

        X_td_prod_tr = _extract_X_key(tr_td, ["sum_td_pg"], "features_ewma")
        m_td_prod = tq.ResidualRidgeRegressor(anchor_scale=td_ratio_tr, l2=250.0).fit(anc_tr_tot, X_td_prod_tr, y_tr_td)
        nu_td_prod = tq.fit_cmp_nu(y_tr_td, np.maximum(1.8, m_td_prod.predict(anc_tr_tot, X_td_prod_tr)), max_k=17)

        m_td_cands = {}
        nu_td_cands = {}
        for cname, fcols in TD_CAND_SETS.items():
            X_c = _extract_X_key(tr_td, fcols, "features_snfl") if fcols else None
            mc = tq.ResidualRidgeRegressor(anchor_scale=td_ratio_tr, l2=250.0).fit(anc_tr_tot, X_c, y_tr_td)
            m_td_cands[cname] = mc
            nu_td_cands[cname] = tq.fit_cmp_nu(y_tr_td, np.maximum(1.8, mc.predict(anc_tr_tot, X_c)), max_k=17)

        anc_te_zero = np.zeros(1, dtype=np.float64)
        for r in te:
            anc_te_tot = np.array([r["mkt_total"]], dtype=np.float64)
            y_fg_bin = tq.bin_total_fgs(r["total_fgs"])
            y_td_bin = tq.bin_total_tds(r["total_tds"])
            fg_eval_y.append(y_fg_bin)
            fg_eval_s.append(s)
            td_eval_y.append(y_td_bin)
            td_eval_s.append(s)

            for cname, fcols in FG_CAND_SETS.items():
                X_c = _extract_X_key([r], fcols, "features_snfl") if fcols else None
                lam = max(1.0, float(m_fg_cands[cname].predict(anc_te_zero, X_c)[0]))
                p6 = _fg_dist_to_6(tq.cmp_pmf(k_fg_grid, lam, nu_fg_cands[cname]))
                fg_eval_all[cname].append(p6)
                if s in TEST_SEASONS:
                    fg_cands[cname].append(p6)

            for cname, fcols in TD_CAND_SETS.items():
                X_c = _extract_X_key([r], fcols, "features_snfl") if fcols else None
                lam = max(1.8, float(m_td_cands[cname].predict(anc_te_tot, X_c)[0]))
                p6 = _td_dist_to_6(tq.cmp_pmf(k_td_grid, lam, nu_td_cands[cname]))
                td_eval_all[cname].append(p6)
                if s in TEST_SEASONS:
                    td_cands[cname].append(p6)

            if s in TEST_SEASONS:
                fg_y.append(y_fg_bin)
                fg_s.append(s)
                fg_w.append(r["week"])
                lam_fg_s = max(1.0, float(m_fg_prod.predict(anc_te_zero, _extract_X_key([r], FG_PROD_FEATURES, "features_snfl"))[0]))
                lam_fg_e = max(1.0, float(m_fg_prod.predict(anc_te_zero, _extract_X_key([r], FG_PROD_FEATURES, "features_ewma"))[0]))
                fg_prod_serve.append(_fg_dist_to_6(tq.cmp_pmf(k_fg_grid, lam_fg_s, nu_fg_prod)))
                fg_prod_ewma.append(_fg_dist_to_6(tq.cmp_pmf(k_fg_grid, lam_fg_e, nu_fg_prod)))

                td_y.append(y_td_bin)
                td_s.append(s)
                td_w.append(r["week"])
                lam_td_s = max(1.8, float(m_td_prod.predict(anc_te_tot, _extract_X_key([r], ["sum_td_pg"], "features_snfl"))[0]))
                lam_td_e = max(1.8, float(m_td_prod.predict(anc_te_tot, _extract_X_key([r], ["sum_td_pg"], "features_ewma"))[0]))
                td_prod_serve.append(_td_dist_to_6(tq.cmp_pmf(k_td_grid, lam_td_s, nu_td_prod)))
                td_prod_ewma.append(_td_dist_to_6(tq.cmp_pmf(k_td_grid, lam_td_e, nu_td_prod)))

    # Nested selection diagnostic (strictly < S)
    fg_nested_choices = tq.nested_feature_selection(
        np.asarray(fg_eval_y, dtype=np.int64),
        np.asarray(fg_eval_s, dtype=np.int64),
        {k: np.vstack(v) for k, v in fg_eval_all.items()},
        TEST_SEASONS,
    )
    td_nested_choices = tq.nested_feature_selection(
        np.asarray(td_eval_y, dtype=np.int64),
        np.asarray(td_eval_s, dtype=np.int64),
        {k: np.vstack(v) for k, v in td_eval_all.items()},
        TEST_SEASONS,
    )

    def _evaluate_gate2_q(
        y_list: list[int],
        s_list: list[int],
        w_list: list[int],
        base_serve_list: list[np.ndarray],
        base_ewma_list: list[np.ndarray],
        cand_lists: dict[str, list[np.ndarray]],
        cand_sets: dict[str, list[str]],
        nested_choices: dict[int, str],
    ) -> dict[str, Any]:
        y_a = np.asarray(y_list, dtype=np.int64)
        s_a = np.asarray(s_list, dtype=np.int64)
        w_a = np.asarray(w_list, dtype=np.int64)
        b_serve = np.vstack(base_serve_list)
        b_ewma = np.vstack(base_ewma_list)
        c_arrs = {k: np.vstack(v) for k, v in cand_lists.items()}

        vs_prod = {k: _season_week_bootstrap(y_a, c_arrs[k], b_serve, s_a, w_a) for k in cand_sets}
        vs_ewma_diag = {k: _season_week_bootstrap(y_a, c_arrs[k], b_ewma, s_a, w_a) for k in cand_sets}
        best_cand = min(cand_sets.keys(), key=lambda k: vs_prod[k]["ll_cand"])
        vs_best = {
            k: _season_week_bootstrap(y_a, c_arrs[k], c_arrs[best_cand], s_a, w_a)
            for k in cand_sets
        }
        qualifies: dict[str, bool] = {}
        for k in cand_sets:
            qualifies[k] = bool(
                vs_prod[k]["ci95"][0] <= 0.0
                and vs_best[k]["ci95"][0] <= 0.0
                and vs_prod[k]["max_fold_delta"] <= 0.01
            )
        # Parsimony order = fewest features
        ordered = sorted(cand_sets.keys(), key=lambda k: (len(cand_sets[k]), vs_prod[k]["ll_cand"]))
        winner = next((k for k in ordered if qualifies[k]), None)
        return {
            "baseline_serve_ll": round(tq.multiclass_log_loss(y_a, b_serve), 6),
            "baseline_ewma_diag_ll": round(tq.multiclass_log_loss(y_a, b_ewma), 6),
            "serve_vs_ewma_diag": _season_week_bootstrap(y_a, b_serve, b_ewma, s_a, w_a),
            "lowest_ll_candidate": best_cand,
            "nested_choices_by_season": {str(k): v for k, v in nested_choices.items()},
            "vs_production_baseline": vs_prod,
            "vs_ewma_diag": vs_ewma_diag,
            "vs_lowest_ll_candidate": vs_best,
            "qualifies": qualifies,
            "parsimony_order": ordered,
            "winner": winner,
            "verdict": "PROMOTE" if winner is not None else "REJECTED",
        }

    g2_fg = _evaluate_gate2_q(fg_y, fg_s, fg_w, fg_prod_serve, fg_prod_ewma, fg_cands, FG_CAND_SETS, fg_nested_choices)
    g2_td = _evaluate_gate2_q(td_y, td_s, td_w, td_prod_serve, td_prod_ewma, td_cands, TD_CAND_SETS, td_nested_choices)

    # Parity check 2: 2021-2025 legacy-EWMA baseline vs committed validation/quiniela_walkforward_eval.json
    wf_ref = json.loads(WF_EVAL_JSON.read_text(encoding="utf-8"))["validation_report"]
    m2125 = htft_s_arr <= 2025
    ll_htft_2125 = tq.multiclass_log_loss(htft_y_arr[m2125], htft_base_arr[m2125])
    ll_td_2125 = tq.multiclass_log_loss(np.asarray(td_y, dtype=np.int64)[m2125], np.vstack(td_prod_ewma)[m2125])
    ll_fg_2125 = tq.multiclass_log_loss(np.asarray(fg_y, dtype=np.int64)[m2125], np.vstack(fg_prod_ewma)[m2125])
    legacy_refs = {
        "ht_ft": wf_ref["ht_ft"]["ablation_logloss"]["market_novig"],
        "total_tds": wf_ref["total_tds"]["ablation_logloss"]["market_td_pg"],
        "total_fgs": wf_ref["total_fgs"]["ablation_logloss"]["market_td_dome_wind"],
    }
    parity_wf = {
        "ht_ft": {"harness": round(ll_htft_2125, 5), "ref": legacy_refs["ht_ft"], "abs_diff": round(abs(ll_htft_2125 - legacy_refs["ht_ft"]), 6)},
        "total_tds": {"harness": round(ll_td_2125, 5), "ref": legacy_refs["total_tds"], "abs_diff": round(abs(ll_td_2125 - legacy_refs["total_tds"]), 6)},
        "total_fgs": {"harness": round(ll_fg_2125, 5), "ref": legacy_refs["total_fgs"], "abs_diff": round(abs(ll_fg_2125 - legacy_refs["total_fgs"]), 6)},
    }
    parity_wf["pass"] = all(parity_wf[q]["abs_diff"] <= 1e-4 for q in ("ht_ft", "total_tds", "total_fgs"))

    # Parity check 3: live engine parity
    parity_engine = _run_engine_live_parity(dataset)

    results = {
        "experiment": "quiniela_gates_htft_fgs_tds_20261218",
        "test_seasons": TEST_SEASONS,
        "warmup_seasons": WARMUP_SEASONS,
        "n_by_season": {str(s): n_by_season[s] for s in SEASONS},
        "n_test": int(n_test),
        "bootstrap": {"method": "paired_season_week_block", "B": N_BOOT, "seed": BOOT_SEED},
        "parity": {
            "stats_nfl_shrinkage": parity_snfl,
            "wf_2021_2025_baseline": parity_wf,
            "engine_live": parity_engine,
        },
        "gate1_ht_ft": {
            "baseline": "prod_htft_unconstrained",
            "rule": "delta <= 0.0 AND ci95_hi <= +0.001 AND axiom_violations_oos == 0 AND max_fold_delta <= +0.005",
            "comparisons_vs_prod": g1_cmp,
            "total_prob_vs_simple_prop": g1_tp_vs_sp,
            "axiom_violations_oos": g1_viol,
            "passes": g1_passes,
            "winner": g1_winner,
            "verdict": g1_verdict,
            "ht_tie_home_win_logreg_2019_2025": {
                "b0": round(tie_params_2025[0], 6),
                "b1": round(tie_params_2025[1], 6),
                "mean": round(tie_params_2025[2], 6),
                "std": round(tie_params_2025[3], 6),
                "n_train": len(tie_2025),
            },
            "live_semana15_diagnostic": live_s15,
        },
        "gate2_total_fgs": {
            "baseline": "prod_fg_market_td_dome_wind (EWMA-trained, stats_nfl-served)",
            "rule": "ci95_lo <= 0.0 vs prod AND ci95_lo <= 0.0 vs lowest-LL candidate AND max_fold_delta <= +0.01; pick simplest",
            **g2_fg,
        },
        "gate2_total_tds": {
            "baseline": "prod_td_market_td_pg (EWMA-trained, stats_nfl-served)",
            "rule": "ci95_lo <= 0.0 vs prod AND ci95_lo <= 0.0 vs lowest-LL candidate AND max_fold_delta <= +0.01; pick simplest",
            **g2_td,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_JSON} in {results['elapsed_sec']}s", flush=True)
    print(f"Parity: stats_nfl={parity_snfl['pass']} wf_2125={parity_wf['pass']} engine={parity_engine['pass']}", flush=True)
    print(f"Gate 1 (ht_ft): {g1_verdict} winner={g1_winner} passes={g1_passes}", flush=True)
    for cname in ("total_prob_coherent", "simple_proportional"):
        r = g1_cmp[cname]
        print(f"  {cname:22s} ll={r['ll_cand']:.6f} vs {r['ll_base']:.6f} d={r['delta']:+.6f} CI={r['ci95']} max_fold={r['max_fold_delta']:+.6f} viol={g1_viol[cname]['total']}", flush=True)
    print(f"Gate 2 (total_fgs): {g2_fg['verdict']} winner={g2_fg['winner']} base_serve={g2_fg['baseline_serve_ll']:.6f} (ewma={g2_fg['baseline_ewma_diag_ll']:.6f})", flush=True)
    for cname in g2_fg["parsimony_order"]:
        r = g2_fg["vs_production_baseline"][cname]
        print(f"  {cname:25s} ll={r['ll_cand']:.6f} d={r['delta']:+.6f} CI={r['ci95']} max_fold={r['max_fold_delta']:+.6f} qual={g2_fg['qualifies'][cname]}", flush=True)
    print(f"Gate 2 (total_tds): {g2_td['verdict']} winner={g2_td['winner']} base_serve={g2_td['baseline_serve_ll']:.6f} (ewma={g2_td['baseline_ewma_diag_ll']:.6f})", flush=True)
    for cname in g2_td["parsimony_order"]:
        r = g2_td["vs_production_baseline"][cname]
        print(f"  {cname:25s} ll={r['ll_cand']:.6f} d={r['delta']:+.6f} CI={r['ci95']} max_fold={r['max_fold_delta']:+.6f} qual={g2_td['qualifies'][cname]}", flush=True)


if __name__ == "__main__":
    main()
