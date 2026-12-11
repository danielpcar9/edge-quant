"""NHL-1: Empirical goalie audit & zero-leakage nested walk-forward evaluation of goalie fatigue and backup rotation.

Pre-registered protocol:
  - Zero leakage: all team ratings, injuries, goalie starts/rest/streaks, backup logistic model (p_backup), and
    training reference B2B backup rate (p_ref_b2b) use strictly prior data (<= D - lag_days, seasons < S).
  - Baseline = current production Track 3 (5v5/PP/PK situational + LIN40_r90 S-1 prior, zero 32d SOS, flat B2B
    0.24g when unconfirmed, NHL_MARGIN_SKILL_SCALE=2.0, NHL_REG_SCALE=0.953, prior=0.60, thresholds 3.0/3.0/0.35),
    verified to 0.000000 max abs diff against ingestors.stats_nhl & engine.fair_line & eval_nhl_preseason_prior_oos.
  - Pre-registered 156-config grid:
      b2b_mode in ("keep_024", "split_012")
      beta_bak in (0.0, 0.10, 0.15, 0.20, 0.25, 0.30)
      beta_fat in (0.0, 0.05, 0.10, 0.15, 0.20)
      fatigue_def in ("streak_ge3", "starts7d_ge3", "combined") [deduped when beta_fat == 0.0]
  - Nested chronological walk-forward:
      Track A (Action Network 2024..2026): folds 2024 -> 2025, 2024+2025 -> 2026 at lag=1, lag=2, no_injuries.
      Track B (MoneyPuck + NHL API pure model 2021..2026): folds 2023..2026 (p_backup OOS from 2022..2026).
  - Game-day block bootstrap B = 4,000 (seed 42).
  - Programmatic promotion gate: significant CLV gain (CI > 0) in leak-free evaluation (lag=2 if AN opener
    predates D-1), non-negative across test seasons, no worsening in MAE vs final or Brier/Log-Loss or other CLV,
    component guard, and 0.000000 production parity.

Usage: .venv/bin/python scripts/eval_nhl_goalie_fatigue_oos.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import ingestors.stats_nhl as stats_nhl  # noqa: E402
from config.settings import settings  # noqa: E402
from engine.fair_line import (  # noqa: E402
    NHL_DEF_SHRINKAGE,
    NHL_GOALIE_GSAX_WEIGHT,
    NHL_MARGIN_SKILL_SCALE,
    NHL_OFF_SHRINKAGE,
    NHL_REG_SCALE,
    calculate_nhl_fair_line,
)
from engine.probability import (  # noqa: E402
    NHL_EMPTY_NET_RATE,
    NHL_EXPECTED_OT_EN_DELTA,
    NHL_MAX_REG_GOALS,
    NHL_OT_LAMBDA_TILT,
    NHL_TIE_BOOST,
    OPENING_PRIOR_WEIGHT_BY_SPORT,
    _NHL_LOG_FACT,
    american_to_decimal_profit,
    expected_nhl_final_goals,
    invert_nhl_reg_sum_for_total,
    no_vig_implied_probs,
)
from ingestors.stats_nhl import (  # noqa: E402
    NHL_SITUATIONS,
    compute_nhl_situational_rates,
    nhl_league_situational_means,
)
from ingestors.team_names import normalize_team_name  # noqa: E402
from scripts.calibrate_nhl_model import _load_moneypuck_games  # noqa: E402
from scripts.eval_nhl_lambda_dispersion_oos import (  # noqa: E402
    AN_NHL_CACHE,
    CACHE_DIR,
    _boot_diff,
    _boot_mean,
    _ensure_nhl_player_gamelogs,
    _make_day_boot,
    _valid_vig,
    build_causal_nhl_injuries,
    invert_ml_to_margin,
    nhl_exact_probs,
)
from scripts.eval_nhl_preseason_prior_oos import (  # noqa: E402
    CAND_LG_STAB_GP,
    CAND_R,
    CAND_RHO,
    build_daily_states,
    eval_track3_situational_b13107b_composition,
)
from scripts.eval_nhl_special_teams_oos import SituationalHistory, _load_situational  # noqa: E402

GOALIE_LOGS_6S_CACHE = CACHE_DIR / "nhl_goalie_gamelogs_2021_2026.parquet"
OUT_JSON = _ROOT / "validation" / "nhl_goalie_fatigue_oos_results.json"

B_BOOT = 4000
SEED = 42

B2B_MODES: tuple[str, ...] = ("keep_024", "split_012")
BETA_BAK_GRID: tuple[float, ...] = (0.0, 0.10, 0.15, 0.20, 0.25, 0.30)
BETA_FAT_GRID: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20)
FATIGUE_DEFS: tuple[str, ...] = ("streak_ge3", "starts7d_ge3", "combined")
ROT_PEN_CAP = 0.35

PROD_ANCHOR = ("keep_024", 0.0, 0.0, "streak_ge3")

# Precomputed 13x13 Poisson+OT/EN lookup grids for exact vectorized scoring
_K_MAX = NHL_MAX_REG_GOALS
_KS = np.arange(_K_MAX + 1, dtype=np.float64)
_LOG_FACT = np.array(_NHL_LOG_FACT, dtype=np.float64)
_DIAG = np.arange(_K_MAX + 1)
_H_IDX = np.arange(_K_MAX + 1, dtype=np.int64)[:, None]
_A_IDX = np.arange(_K_MAX + 1, dtype=np.int64)[None, :]
_DIFF = _H_IDX - _A_IDX
_RT = _H_IDX + _A_IDX
_M_TIE = (_DIFF == 0)
_M_D1P = (_DIFF == 1)
_M_D1N = (_DIFF == -1)
_M_D1 = (np.abs(_DIFF) == 1)
_M_D2P = (_DIFF >= 2)
_M_DGT1 = (np.abs(_DIFF) >= 2)
_EXTRA_MAT = np.where(_DIFF == 0, 1.0, np.where(np.abs(_DIFF) == 1, NHL_EMPTY_NET_RATE, 0.0))


def _clean_json(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_json(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def _season_of_iso(gd: str) -> int:
    y, m = int(gd[:4]), int(gd[5:7])
    return y if m >= 9 else y - 1


def _build_grid() -> list[tuple[str, float, float, str]]:
    grid: list[tuple[str, float, float, str]] = []
    for b_mode in B2B_MODES:
        for b_bak in BETA_BAK_GRID:
            for b_fat in BETA_FAT_GRID:
                f_defs = (FATIGUE_DEFS[0],) if b_fat == 0.0 else FATIGUE_DEFS
                for f_def in f_defs:
                    grid.append((b_mode, b_bak, b_fat, f_def))
    return grid


def _cfg_str(cfg: tuple[str, float, float, str]) -> str:
    return f"{cfg[0]}|bak={cfg[1]:.2f}|fat={cfg[2]:.2f}|def={cfg[3]}"


# -------------------------------------------------------------------------------------- vectorized Poisson+OT/EN
def expected_nhl_final_goals_vec(lh: np.ndarray, la: np.ndarray) -> np.ndarray:
    lh_c = np.maximum(0.4, np.asarray(lh, dtype=np.float64))
    la_c = np.maximum(0.4, np.asarray(la, dtype=np.float64))
    pmf_h = np.exp(_KS[None, :] * np.log(lh_c)[:, None] - lh_c[:, None] - _LOG_FACT[None, :])
    pmf_a = np.exp(_KS[None, :] * np.log(la_c)[:, None] - la_c[:, None] - _LOG_FACT[None, :])
    joint = pmf_h[:, :, None] * pmf_a[:, None, :]
    joint[:, _DIAG, _DIAG] *= 1.0 + NHL_TIE_BOOST
    norm = joint.sum(axis=(1, 2))
    exp_tot = np.sum(joint * (_RT + _EXTRA_MAT)[None, :, :], axis=(1, 2))
    return np.where(norm > 0.0, exp_tot / norm, lh_c + la_c + NHL_EXPECTED_OT_EN_DELTA)


def expected_nhl_final_team_goals_vec(lh: np.ndarray, la: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lh_c = np.maximum(0.4, np.asarray(lh, dtype=np.float64))
    la_c = np.maximum(0.4, np.asarray(la, dtype=np.float64))
    pmf_h = np.exp(_KS[None, :] * np.log(lh_c)[:, None] - lh_c[:, None] - _LOG_FACT[None, :])
    pmf_a = np.exp(_KS[None, :] * np.log(la_c)[:, None] - la_c[:, None] - _LOG_FACT[None, :])
    joint = pmf_h[:, :, None] * pmf_a[:, None, :]
    joint[:, _DIAG, _DIAG] *= 1.0 + NHL_TIE_BOOST
    norm = joint.sum(axis=(1, 2))
    p_ot_h = np.clip(0.5 + NHL_OT_LAMBDA_TILT * (lh_c - la_c), 0.38, 0.62)
    w_tie = joint[:, _DIAG, _DIAG].sum(axis=1)
    w_d1p = np.sum(joint * _M_D1P[None, :, :], axis=(1, 2))
    w_d1n = np.sum(joint * _M_D1N[None, :, :], axis=(1, 2))
    eh_reg = np.sum(joint * _H_IDX[None, :, :], axis=(1, 2))
    ea_reg = np.sum(joint * _A_IDX[None, :, :], axis=(1, 2))
    eh = (eh_reg + w_tie * p_ot_h + w_d1p * NHL_EMPTY_NET_RATE) / norm
    ea = (ea_reg + w_tie * (1.0 - p_ot_h) + w_d1n * NHL_EMPTY_NET_RATE) / norm
    return eh, ea


def nhl_exact_probs_vec(
    lh: np.ndarray,
    la: np.ndarray,
    pl_hl: np.ndarray | float = -1.5,
    tot_l: np.ndarray | float = 6.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lh_c = np.clip(np.asarray(lh, dtype=np.float64), 0.4, 6.5)
    la_c = np.clip(np.asarray(la, dtype=np.float64), 0.4, 6.5)
    pmf_h = np.exp(_KS[None, :] * np.log(lh_c)[:, None] - lh_c[:, None] - _LOG_FACT[None, :])
    pmf_a = np.exp(_KS[None, :] * np.log(la_c)[:, None] - la_c[:, None] - _LOG_FACT[None, :])
    joint = pmf_h[:, :, None] * pmf_a[:, None, :]
    joint[:, _DIAG, _DIAG] *= 1.0 + NHL_TIE_BOOST
    norm = joint.sum(axis=(1, 2))
    p_ot_h = np.clip(0.5 + NHL_OT_LAMBDA_TILT * (lh_c - la_c), 0.38, 0.62)

    w_tie = joint[:, _DIAG, _DIAG].sum(axis=1)
    w_d1p = np.sum(joint * _M_D1P[None, :, :], axis=(1, 2))
    w_d1n = np.sum(joint * _M_D1N[None, :, :], axis=(1, 2))
    w_d2p = np.sum(joint * _M_D2P[None, :, :], axis=(1, 2))
    p_h_ml = (w_d2p + w_d1p + w_tie * p_ot_h) / norm

    pl_arr = np.broadcast_to(np.asarray(pl_hl, dtype=np.float64), lh_c.shape)
    p_h_pl = (
        w_tie * (p_ot_h * ((1.0 + pl_arr) > 0.0) + (1.0 - p_ot_h) * ((-1.0 + pl_arr) > 0.0))
        + w_d1p * (NHL_EMPTY_NET_RATE * ((2.0 + pl_arr) > 0.0) + (1.0 - NHL_EMPTY_NET_RATE) * ((1.0 + pl_arr) > 0.0))
        + w_d1n * (NHL_EMPTY_NET_RATE * ((-2.0 + pl_arr) > 0.0) + (1.0 - NHL_EMPTY_NET_RATE) * ((-1.0 + pl_arr) > 0.0))
        + np.sum(joint * (_M_DGT1[None, :, :] & ((_DIFF[None, :, :] + pl_arr[:, None, None]) > 0.0)), axis=(1, 2))
    ) / norm

    tot_arr = np.broadcast_to(np.asarray(tot_l, dtype=np.float64), lh_c.shape)[:, None, None]
    rt3 = _RT[None, :, :]
    j_tie = joint * _M_TIE[None, :, :]
    j_d1 = joint * _M_D1[None, :, :]
    j_gt1 = joint * _M_DGT1[None, :, :]
    p_ov = (
        np.sum(j_tie * ((rt3 + 1) > tot_arr), axis=(1, 2))
        + np.sum(j_d1 * (NHL_EMPTY_NET_RATE * ((rt3 + 1) > tot_arr) + (1.0 - NHL_EMPTY_NET_RATE) * (rt3 > tot_arr)), axis=(1, 2))
        + np.sum(j_gt1 * (rt3 > tot_arr), axis=(1, 2))
    ) / norm
    p_un = (
        np.sum(j_tie * ((rt3 + 1) < tot_arr), axis=(1, 2))
        + np.sum(j_d1 * (NHL_EMPTY_NET_RATE * ((rt3 + 1) < tot_arr) + (1.0 - NHL_EMPTY_NET_RATE) * (rt3 < tot_arr)), axis=(1, 2))
        + np.sum(j_gt1 * (rt3 < tot_arr), axis=(1, 2))
    ) / norm
    return p_h_ml, p_h_pl, p_ov, p_un


# -------------------------------------------------------------------------------------- logistic regression & AUC
def fit_logreg_l2(X: np.ndarray, y: np.ndarray, l2: float = 1.0, max_iter: int = 40) -> np.ndarray:
    """Pure-NumPy Newton-Raphson L2 logistic regression (intercept X[:,0] unpenalized)."""
    n, d = X.shape
    w = np.zeros(d, dtype=np.float64)
    p0 = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
    w[0] = math.log(p0 / (1.0 - p0))
    pen = np.full(d, float(l2), dtype=np.float64)
    pen[0] = 0.0
    for _ in range(max_iter):
        z = np.clip(X @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = X.T @ (p - y) + pen * w
        wt = p * (1.0 - p) + 1e-9
        H = (X * wt[:, None]).T @ X + np.diag(pen)
        step = np.linalg.solve(H, g)
        w -= step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return w


def predict_logreg(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    z = np.clip(X @ w, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def compute_roc_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.asarray(p, dtype=np.float64)
    n_pos = int((y_arr > 0.5).sum())
    n_neg = int((y_arr <= 0.5).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(p_arr, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_p = p_arr[order]
    i = 0
    n = len(sorted_p)
    while i < n:
        j = i + 1
        while j < n and sorted_p[j] == sorted_p[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_r
        i = j
    sum_pos_ranks = float(ranks[y_arr > 0.5].sum())
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return round(auc, 4)


# -------------------------------------------------------------------------------------- goalie logs & causal tracker
def load_goalie_starters(g_df: pl.DataFrame) -> tuple[dict[tuple[int, str, str], dict[str, Any]], dict[str, Any]]:
    """Extract canonical (season, date_yyyymmdd, team) -> starting goalie record + data hygiene report."""
    by_gt: dict[tuple[int, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in g_df.iter_rows(named=True):
        gd = str(r["gameDate"])
        team = normalize_team_name("NHL", str(r["teamAbbrev"] or ""))
        if not team:
            continue
        sn = _season_of_iso(gd)
        d8 = gd.replace("-", "")
        gid = int(r["gameId"])
        by_gt[(sn, d8, team, gid)].append(r)

    exact_1_starter = 0
    zero_starter = 0
    multi_starter = 0
    starters: dict[tuple[int, str, str], dict[str, Any]] = {}
    for (sn, d8, team, _gid), rows in by_gt.items():
        n_st = sum(1 for r in rows if int(r.get("gamesStarted") or 0) == 1)
        if n_st == 1:
            exact_1_starter += 1
            chosen = next(r for r in rows if int(r.get("gamesStarted") or 0) == 1)
        elif n_st > 1:
            multi_starter += 1
            chosen = max(
                [r for r in rows if int(r.get("gamesStarted") or 0) == 1],
                key=lambda r: float(r.get("timeOnIce") or 0.0),
            )
        else:
            zero_starter += 1
            chosen = max(rows, key=lambda r: float(r.get("timeOnIce") or 0.0))

        # Sum team goalie shotsAgainst and goalsAgainst across the game for accurate GSAA tracking
        tot_sa = sum(float(r.get("shotsAgainst") or 0.0) for r in rows)
        tot_ga = sum(float(r.get("goalsAgainst") or 0.0) for r in rows)
        tot_toi = sum(float(r.get("timeOnIce") or 0.0) for r in rows)
        starters[(sn, d8, team)] = {
            "season": sn,
            "date": d8,
            "gdt": datetime.strptime(d8, "%Y%m%d").date(),
            "team": team,
            "pid": int(chosen["playerId"]),
            "name": str(chosen["goalieFullName"] or ""),
            "toi_sec": float(chosen.get("timeOnIce") or 0.0),
            "shots_against": float(chosen.get("shotsAgainst") or 0.0),
            "goals_against": float(chosen.get("goalsAgainst") or 0.0),
            "team_sa": tot_sa,
            "team_ga": tot_ga,
            "team_toi": tot_toi,
            "rows": rows,
        }

    total_tg = len(by_gt)
    hygiene = {
        "total_team_games": total_tg,
        "exact_one_starter_count": exact_1_starter,
        "exact_one_starter_pct": round(100.0 * exact_1_starter / max(1, total_tg), 3),
        "zero_starter_fallback_count": zero_starter,
        "multi_starter_count": multi_starter,
        "by_season": {
            str(s): sum(1 for k in starters if k[0] == s)
            for s in sorted({k[0] for k in starters})
        },
    }
    return starters, hygiene


def build_team_schedule_dates(df_mp: pl.DataFrame) -> dict[tuple[int, str], set[date]]:
    sched: dict[tuple[int, str], set[date]] = defaultdict(set)
    for r in df_mp.iter_rows(named=True):
        s_num = int(r["season"])
        gdt = datetime.strptime(str(r["gameDate"]), "%Y%m%d").date()
        ht = normalize_team_name("NHL", str(r["playerTeam"]))
        at = normalize_team_name("NHL", str(r["opposingTeam"]))
        if ht:
            sched[(s_num, ht)].add(gdt)
        if at:
            sched[(s_num, at)].add(gdt)
    return sched


def _extract_goalie_feature_vec(f: dict[str, Any]) -> list[float]:
    base_r = min(0.85, max(0.08, float(f["team_base_backup_rate"])))
    base_logit = math.log(base_r / (1.0 - base_r))
    tb2b = int(f["team_b2b"])
    d1k = int(f["d1_known"])
    g1_yday = int(f["g1_started_last_known"])
    is_b2b_g1_yday = 1.0 if (tb2b == 1 and d1k == 1 and g1_yday == 1) else 0.0
    is_b2b_bak_yday = 1.0 if (tb2b == 1 and d1k == 1 and g1_yday == 0) else 0.0
    is_b2b_d1_unk = 1.0 if (tb2b == 1 and d1k == 0) else 0.0
    plays_tom_nonb2b = 1.0 if (tb2b == 0 and int(f["team_plays_tomorrow"]) == 1) else 0.0
    consec_c = min(float(f["g1_consec_starts"]), 6.0)
    consec_nonb2b = consec_c * (1.0 - float(tb2b))
    nonb2b_g1_rested = 1.0 if (tb2b == 0 and g1_yday == 0) else 0.0
    excess_7d_nonb2b = max(0.0, float(f["g1_starts_7d"]) - 2.0) * (1.0 - float(tb2b))
    consec_b2b_unk = consec_c * is_b2b_d1_unk
    return [
        1.0,
        base_logit,
        is_b2b_g1_yday,
        is_b2b_bak_yday,
        is_b2b_d1_unk,
        plays_tom_nonb2b,
        consec_nonb2b,
        nonb2b_g1_rested,
        excess_7d_nonb2b,
        consec_b2b_unk,
    ]


def build_causal_goalie_features(
    starters: dict[tuple[int, str, str], dict[str, Any]],
    sched: dict[tuple[int, str], set[date]],
    *,
    lag_days: int,
) -> tuple[dict[tuple[int, str, str], dict[str, Any]], dict[str, Any]]:
    """
    Build strictly causal pre-game goalie features for every (season, date_yyyymmdd, team) in 2021..2026
    using ONLY starter appearances with gameDate <= D - lag_days, plus in-fold OOS p_backup predictions.
    """
    events_by_date: list[tuple[date, dict[str, Any]]] = sorted(
        [(v["gdt"], v) for v in starters.values()],
        key=lambda x: (x[0], x[1]["team"]),
    )
    all_dates = sorted({v["gdt"] for v in starters.values()})

    # Per (season, team): pid -> [starts, toi_sec, sa, ga]
    team_g_stats: dict[tuple[int, str], dict[int, list[float]]] = defaultdict(dict)
    # Per (season, team): list of (gdt, starter_pid) ordered chronologically
    team_game_hist: dict[tuple[int, str], list[tuple[date, int]]] = defaultdict(list)
    # Global per pid: sorted list of start dates <= cutoff
    global_g_dates: dict[int, list[date]] = defaultdict(list)
    # League shots/goals per season <= cutoff
    season_sa_ga: dict[int, list[float]] = defaultdict(lambda: [0.0, 0.0])

    # Group events by date for querying before ingestion
    by_gdt: dict[date, list[dict[str, Any]]] = defaultdict(list)
    for gdt, ev in events_by_date:
        by_gdt[gdt].append(ev)

    feat_map: dict[tuple[int, str, str], dict[str, Any]] = {}
    ptr = 0
    n_ev = len(events_by_date)

    for gdt in all_dates:
        cutoff = gdt - timedelta(days=lag_days)
        while ptr < n_ev and events_by_date[ptr][0] <= cutoff:
            ev_dt, ev = events_by_date[ptr]
            sn = ev["season"]
            tm = ev["team"]
            pid = ev["pid"]
            st = team_g_stats[(sn, tm)].get(pid)
            if st is None:
                st = [0.0, 0.0, 0.0, 0.0]
                team_g_stats[(sn, tm)][pid] = st
            st[0] += 1.0
            st[1] += ev["toi_sec"]
            st[2] += ev["shots_against"]
            st[3] += ev["goals_against"]
            # Also track relief appearances in GSAA for backups
            for rr in ev["rows"]:
                r_pid = int(rr["playerId"])
                if r_pid != pid:
                    r_st = team_g_stats[(sn, tm)].get(r_pid)
                    if r_st is None:
                        r_st = [0.0, 0.0, 0.0, 0.0]
                        team_g_stats[(sn, tm)][r_pid] = r_st
                    r_st[1] += float(rr.get("timeOnIce") or 0.0)
                    r_st[2] += float(rr.get("shotsAgainst") or 0.0)
                    r_st[3] += float(rr.get("goalsAgainst") or 0.0)
            season_sa_ga[sn][0] += ev["team_sa"]
            season_sa_ga[sn][1] += ev["team_ga"]
            team_game_hist[(sn, tm)].append((ev_dt, pid))
            global_g_dates[pid].append(ev_dt)
            ptr += 1

        for ev in by_gdt[gdt]:
            sn = ev["season"]
            tm = ev["team"]
            d8 = ev["date"]
            act_pid = ev["pid"]
            t_sched = sched.get((sn, tm), set())
            team_b2b = 1 if ((gdt - timedelta(days=1)) in t_sched) else 0
            team_plays_tomorrow = 1 if ((gdt + timedelta(days=1)) in t_sched) else 0

            t_stats = team_g_stats.get((sn, tm), {})
            t_hist = team_game_hist.get((sn, tm), [])
            team_prior_starts = len(t_hist)

            # Actual goalie causal stats strictly <= cutoff (used ONLY for empirical audit)
            act_dates = global_g_dates.get(act_pid, [])
            act_last = act_dates[-1] if act_dates else None
            act_rest_days = max(0, (gdt - act_last).days - 1) if act_last is not None else None
            act_starts_7d = sum(1 for d in act_dates if d >= (gdt - timedelta(days=7)))
            act_consec = 0
            for _, hpid in reversed(t_hist):
                if hpid == act_pid:
                    act_consec += 1
                else:
                    break

            if team_prior_starts == 0 or not t_stats:
                rec = {
                    "season": sn,
                    "date": d8,
                    "team": tm,
                    "team_prior_starts": 0,
                    "g1_id": None,
                    "g1_name": None,
                    "g1_starts": 0,
                    "team_b2b": team_b2b,
                    "team_plays_tomorrow": team_plays_tomorrow,
                    "d1_known": 0,
                    "g1_started_last_known": 0,
                    "g1_consec_starts": 0,
                    "g1_missed_games": 0,
                    "g1_rest_days": None,
                    "g1_starts_7d": 0,
                    "team_base_backup_rate": 0.35,
                    "g1_gsaa60": 0.0,
                    "bak_gsaa60": 0.0,
                    "actual_pid": act_pid,
                    "actual_name": ev["name"],
                    "actual_is_backup": None,
                    "actual_g_rest_days": act_rest_days,
                    "actual_g_consec_starts": act_consec,
                    "actual_g_starts_7d": act_starts_7d,
                    "p_backup": 0.35,
                    "p_ref_b2b": 0.65,
                }
            else:
                # Primary starter: only candidates with >= 1 start on team
                started_pids = [p for p, v in t_stats.items() if v[0] >= 1.0]
                g1_id = max(started_pids, key=lambda p: (t_stats[p][0], t_stats[p][1], -p))
                g1_starts = int(t_stats[g1_id][0])
                last_team_dt, last_team_pid = t_hist[-1]
                d1_known = 1 if (team_b2b == 1 and last_team_dt == (gdt - timedelta(days=1))) else 0
                g1_started_last_known = 1 if last_team_pid == g1_id else 0

                g1_consec = 0
                for _, hpid in reversed(t_hist):
                    if hpid == g1_id:
                        g1_consec += 1
                    else:
                        break
                g1_missed = 0
                for _, hpid in reversed(t_hist):
                    if hpid != g1_id:
                        g1_missed += 1
                    else:
                        break

                g1_dates = global_g_dates.get(g1_id, [])
                g1_last = g1_dates[-1] if g1_dates else None
                g1_rest_days = max(0, (gdt - g1_last).days - 1) if g1_last is not None else None
                g1_starts_7d = sum(1 for d in g1_dates if d >= (gdt - timedelta(days=7)))
                base_bak = (
                    1.0 - (float(g1_starts) + 6.0 * 0.65) / (float(team_prior_starts) + 6.0)
                    if team_prior_starts >= 4
                    else 0.35
                )

                # Causal shrunk GSAA/60 for #1 and backup pool (audit diagnostic only)
                tot_sa, tot_ga = season_sa_ga[sn]
                lg_ga_shot = (tot_ga + 300.0 * 0.095) / (tot_sa + 300.0)
                g1_toi_h = t_stats[g1_id][1] / 3600.0
                g1_raw_gsaa = (t_stats[g1_id][2] * lg_ga_shot - t_stats[g1_id][3]) / max(0.25, g1_toi_h)
                g1_gsaa60 = max(-0.90, min(0.90, g1_raw_gsaa * (g1_toi_h / (g1_toi_h + 8.0))))

                bak_w = 0.0
                bak_acc = 0.0
                for opid, ost in t_stats.items():
                    if opid != g1_id and ost[0] >= 1.0 and ost[1] >= 600.0:
                        oi = ost[1] / 3600.0
                        oraw = (ost[2] * lg_ga_shot - ost[3]) / max(0.25, oi)
                        ogsaa = max(-0.90, min(0.90, oraw * (oi / (oi + 8.0))))
                        bak_acc += oi * ogsaa
                        bak_w += oi
                bak_gsaa60 = (bak_acc / bak_w) if bak_w > 0.0 else 0.0

                rec = {
                    "season": sn,
                    "date": d8,
                    "team": tm,
                    "team_prior_starts": team_prior_starts,
                    "g1_id": g1_id,
                    "g1_name": None,
                    "g1_starts": g1_starts,
                    "team_b2b": team_b2b,
                    "team_plays_tomorrow": team_plays_tomorrow,
                    "d1_known": d1_known,
                    "g1_started_last_known": g1_started_last_known,
                    "g1_consec_starts": g1_consec,
                    "g1_missed_games": g1_missed,
                    "g1_rest_days": g1_rest_days,
                    "g1_starts_7d": g1_starts_7d,
                    "team_base_backup_rate": base_bak,
                    "g1_gsaa60": round(g1_gsaa60, 4),
                    "bak_gsaa60": round(bak_gsaa60, 4),
                    "actual_pid": act_pid,
                    "actual_name": ev["name"],
                    "actual_is_backup": 1 if act_pid != g1_id else 0,
                    "actual_g_rest_days": act_rest_days,
                    "actual_g_consec_starts": act_consec,
                    "actual_g_starts_7d": act_starts_7d,
                    "p_backup": base_bak,
                    "p_ref_b2b": 0.65,
                }
            rec["_x"] = _extract_goalie_feature_vec(rec)
            feat_map[(sn, d8, tm)] = rec

    # Fit strictly causal in-fold L2 logistic regression on seasons < S for each test season S in 2022..2026
    elig = [
        v
        for v in feat_map.values()
        if v["team_prior_starts"] >= 4 and v["g1_missed_games"] < 4 and v["actual_is_backup"] is not None
    ]
    model_eval_by_season: dict[str, Any] = {}
    oos_y: list[float] = []
    oos_p: list[float] = []
    oos_b2b_naive: list[float] = []
    oos_const_naive: list[float] = []
    oos_s: list[int] = []

    for test_s in range(2022, 2027):
        tr_rows = [v for v in elig if v["season"] < test_s]
        if not tr_rows:
            continue
        X_tr = np.array([v["_x"] for v in tr_rows], dtype=np.float64)
        y_tr = np.array([float(v["actual_is_backup"]) for v in tr_rows], dtype=np.float64)
        w = fit_logreg_l2(X_tr, y_tr, l2=1.0)

        p_tr = predict_logreg(X_tr, w)
        b2b_tr = np.array([v["team_b2b"] == 1 for v in tr_rows], dtype=bool)
        p_ref_b2b = float(p_tr[b2b_tr].mean()) if b2b_tr.any() else 0.65
        mean_const = float(y_tr.mean())
        mean_b2b = float(y_tr[b2b_tr].mean()) if b2b_tr.any() else mean_const
        mean_nonb2b = float(y_tr[~b2b_tr].mean()) if (~b2b_tr).any() else mean_const

        # Score ALL rows of season test_s (using the frozen < test_s model)
        s_rows = [v for v in feat_map.values() if v["season"] == test_s]
        if s_rows:
            X_s = np.array([v["_x"] for v in s_rows], dtype=np.float64)
            p_s = predict_logreg(X_s, w)
            for v, p_val in zip(s_rows, p_s):
                v["p_backup"] = float(p_val)
                v["p_ref_b2b"] = p_ref_b2b

        te_elig = [v for v in elig if v["season"] == test_s]
        if te_elig:
            yt = np.array([float(v["actual_is_backup"]) for v in te_elig], dtype=np.float64)
            pt = np.array([float(v["p_backup"]) for v in te_elig], dtype=np.float64)
            pb = np.array([mean_b2b if v["team_b2b"] == 1 else mean_nonb2b for v in te_elig], dtype=np.float64)
            pc = np.full(len(yt), mean_const, dtype=np.float64)

            def _ll(yv: np.ndarray, pv: np.ndarray) -> float:
                p_c = np.clip(pv, 1e-6, 1.0 - 1e-6)
                return float(-np.mean(yv * np.log(p_c) + (1.0 - yv) * np.log(1.0 - p_c)))

            model_eval_by_season[str(test_s)] = {
                "n": len(yt),
                "actual_backup_rate": round(float(yt.mean()), 4),
                "p_ref_b2b": round(p_ref_b2b, 4),
                "logreg_brier": round(float(np.mean((pt - yt) ** 2)), 5),
                "b2b_naive_brier": round(float(np.mean((pb - yt) ** 2)), 5),
                "const_naive_brier": round(float(np.mean((pc - yt) ** 2)), 5),
                "logreg_log_loss": round(_ll(yt, pt), 5),
                "b2b_naive_log_loss": round(_ll(yt, pb), 5),
                "logreg_auc": compute_roc_auc(yt, pt),
                "b2b_naive_auc": compute_roc_auc(yt, pb),
                "coefs": [round(float(c), 4) for c in w],
            }
            oos_y.extend(yt.tolist())
            oos_p.extend(pt.tolist())
            oos_b2b_naive.extend(pb.tolist())
            oos_const_naive.extend(pc.tolist())
            oos_s.extend([test_s] * len(yt))

    # Summarize pooled 2022..2026 and 2024..2026 OOS p_backup performance
    def _pool_summary(mask_seasons: set[int]) -> dict[str, Any]:
        idx = [i for i, s in enumerate(oos_s) if s in mask_seasons]
        if not idx:
            return {"n": 0}
        yv = np.array([oos_y[i] for i in idx], dtype=np.float64)
        pv = np.array([oos_p[i] for i in idx], dtype=np.float64)
        pb = np.array([oos_b2b_naive[i] for i in idx], dtype=np.float64)
        pc = np.array([oos_const_naive[i] for i in idx], dtype=np.float64)
        p_c = np.clip(pv, 1e-6, 1.0 - 1e-6)
        pb_c = np.clip(pb, 1e-6, 1.0 - 1e-6)
        return {
            "n": len(yv),
            "actual_backup_rate": round(float(yv.mean()), 4),
            "mean_pred_p_backup": round(float(pv.mean()), 4),
            "logreg_brier": round(float(np.mean((pv - yv) ** 2)), 5),
            "b2b_naive_brier": round(float(np.mean((pb - yv) ** 2)), 5),
            "const_naive_brier": round(float(np.mean((pc - yv) ** 2)), 5),
            "logreg_log_loss": round(float(-np.mean(yv * np.log(p_c) + (1.0 - yv) * np.log(1.0 - p_c))), 5),
            "b2b_naive_log_loss": round(float(-np.mean(yv * np.log(pb_c) + (1.0 - yv) * np.log(1.0 - pb_c))), 5),
            "logreg_auc": compute_roc_auc(yv, pv),
            "b2b_naive_auc": compute_roc_auc(yv, pb),
        }

    # Precompute delta_p_bak and fatigue_load arrays
    for v in feat_map.values():
        if v["team_prior_starts"] < 4 or v["g1_missed_games"] >= 4 or v["g1_id"] is None:
            v["delta_p_bak_keep"] = 0.0
            v["delta_p_bak_split"] = 0.0
            v["fat_streak_ge3"] = 0.0
            v["fat_starts7d_ge3"] = 0.0
            v["fat_combined"] = 0.0
        else:
            pb = float(v["p_backup"])
            p_ref = float(v["p_ref_b2b"]) if v["team_b2b"] == 1 else float(v["team_base_backup_rate"])
            v["delta_p_bak_keep"] = pb - p_ref
            v["delta_p_bak_split"] = pb - float(v["team_base_backup_rate"])
            g1_b2b = 1.0 if (v["g1_rest_days"] is not None and int(v["g1_rest_days"]) == 0) else 0.0
            st_term = min(1.0, max(0.0, float(v["g1_consec_starts"]) - 2.0) / 3.0)
            s7_term = min(1.0, max(0.0, float(v["g1_starts_7d"]) - 2.0) / 2.0)
            v["fat_streak_ge3"] = (1.0 - pb) * min(1.0, g1_b2b + st_term)
            v["fat_starts7d_ge3"] = (1.0 - pb) * min(1.0, g1_b2b + s7_term)
            v["fat_combined"] = (1.0 - pb) * min(1.0, g1_b2b + 0.5 * st_term + 0.5 * s7_term)

    diag = {
        "lag_days": lag_days,
        "oos_2022_2026": _pool_summary({2022, 2023, 2024, 2025, 2026}),
        "oos_2024_2026": _pool_summary({2024, 2025, 2026}),
        "by_season": model_eval_by_season,
    }
    return feat_map, diag


# -------------------------------------------------------------------------------------- Track 3 causal builder
def build_track3_rows_and_ratings(
    df_home: pl.DataFrame,
    sit_df: pl.DataFrame,
    an_lookup: dict[tuple[str, str, str], dict[str, Any]],
    inj_map: dict[tuple[int, str, str], float],
    goalie_feat_map: dict[tuple[int, str, str], dict[str, Any]],
    *,
    lag_days: int,
    min_season: int = 2021,
    require_an: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Build strictly causal Track 3 rows (5v5/PP/PK situational + LIN40_r90 S-1 prior + zero 32d SOS),
    replicating scripts/eval_nhl_preseason_prior_oos.py Track 3 exactly, with goalie rotation features attached.
    Returns (rows, day_states_for_parity).
    """
    day_records, _ = build_daily_states(df_home, lag_days=lag_days, compute_full_sos=False)
    sit_hist = SituationalHistory(sit_df)
    raw_teams_by_s: dict[int, set[str]] = defaultdict(set)
    for s_k, raw_t in sit_hist.dates.keys():
        raw_teams_by_s[s_k].add(raw_t)

    def _get_sit_map(s_num: int, cutoff_date: date) -> dict[str, dict[str, dict[str, float]]]:
        out: dict[str, dict[str, dict[str, float]]] = {}
        for raw_t in raw_teams_by_s.get(s_num, ()):
            st = sit_hist.as_of(s_num, raw_t, cutoff_date)
            if st:
                can = normalize_team_name("NHL", raw_t)
                if can:
                    out[can] = st
        return out

    all_seasons = sorted({int(dr["season"]) for dr in day_records})
    prev_sit_rates: dict[int, dict[str, tuple[float, float, float]]] = {}
    prev_sit_lg: dict[int, float] = {}
    prev_sit_xgr: dict[int, float] = {}
    for s_num in all_seasons:
        s_prev = s_num - 1
        if s_prev in prev_sit_rates:
            continue
        sm = _get_sit_map(s_prev, date(s_prev + 1, 7, 1))
        if len(sm) >= 20:
            slg, sxgr = nhl_league_situational_means(sm)
            rates: dict[str, tuple[float, float, float]] = {}
            ws: list[float] = []
            vals: list[float] = []
            for t, st in sm.items():
                r = compute_nhl_situational_rates(st, slg, sxgr)
                if r is not None:
                    hrs = sum(st[k]["ice"] for k in NHL_SITUATIONS) / 3600.0
                    rates[t] = (r[0], r[1], hrs)
                    ws.append(hrs)
                    vals.append(0.5 * (r[0] + r[1]))
            prev_sit_rates[s_prev] = rates
            prev_sit_lg[s_prev] = float(np.average(vals, weights=ws))
            prev_sit_xgr[s_prev] = sxgr
        else:
            prev_sit_rates[s_prev] = {}
            prev_sit_lg[s_prev] = 3.05
            prev_sit_xgr[s_prev] = 1.0

    rows: list[dict[str, Any]] = []
    parity_days: list[dict[str, Any]] = []
    dropped_pl_mismatch = 0
    prev_sm_2023 = _get_sit_map(2023, date(2024, 7, 1)) if min_season <= 2024 else {}

    for dr in day_records:
        s_num = dr["season"]
        if s_num < min_season:
            continue
        d8 = dr["date"]
        cutoff = datetime.strptime(d8, "%Y%m%d").date() - timedelta(days=lag_days)
        cur_sm = _get_sit_map(s_num, cutoff)
        pr = prev_sit_rates[s_num - 1]
        plg = prev_sit_lg[s_num - 1]
        pxgr = prev_sit_xgr[s_num - 1]

        cur_tot_gp = sum(v[0] for v in dr["cur_agg"].values())
        w_lg = min(1.0, cur_tot_gp / CAND_LG_STAB_GP)
        cur_r: dict[str, tuple[float, float]] = {}
        if len(cur_sm) >= 20:
            cslg, csxgr = nhl_league_situational_means(cur_sm)
            eff_sxgr = w_lg * csxgr + (1.0 - w_lg) * pxgr
            for t, st in cur_sm.items():
                r = compute_nhl_situational_rates(st, cslg, eff_sxgr)
                if r is not None:
                    cur_r[t] = r
        else:
            tot_ice = sum(v[1] for v in dr["cur_agg"].values())
            if tot_ice > 0.0:
                clg = sum(0.5 * (v[2] + v[3]) for v in dr["cur_agg"].values()) / tot_ice
                cxg = sum(0.5 * (v[4] + v[5]) for v in dr["cur_agg"].values()) / tot_ice
                exgr = w_lg * (clg / max(1.5, cxg)) + (1.0 - w_lg) * dr["prev_mp_xgr"]
                for t, (gp, ice, gf, ga, xgf, xga) in dr["cur_agg"].items():
                    if gp > 0 and ice > 0.0:
                        cur_r[t] = (
                            0.5 * (xgf / ice) * exgr + 0.5 * (gf / ice),
                            0.5 * (xga / ice) * exgr + 0.5 * (ga / ice),
                        )

        if cur_r:
            ws_c = [dr["cur_agg"][t][1] for t in cur_r if t in dr["cur_agg"]]
            vs_c = [0.5 * (cur_r[t][0] + cur_r[t][1]) for t in cur_r if t in dr["cur_agg"]]
            clg_raw = float(np.average(vs_c, weights=ws_c)) if ws_c else plg
        else:
            clg_raw = plg
        eff_lg = w_lg * clg_raw + (1.0 - w_lg) * plg

        ratings: dict[str, tuple[float, float]] = {}
        for t in set(cur_r) | set(pr):
            po, pd = (
                (eff_lg + CAND_RHO * (pr[t][0] - plg), eff_lg + CAND_RHO * (pr[t][1] - plg))
                if t in pr
                else (eff_lg, eff_lg)
            )
            gp = dr["cur_agg"][t][0] if t in dr["cur_agg"] else 0
            if t in cur_r and gp > 0:
                wc = min(1.0, gp / CAND_R)
                o = wc * cur_r[t][0] + (1.0 - wc) * po
                d_ = wc * cur_r[t][1] + (1.0 - wc) * pd
            else:
                o, d_ = po, pd
            ratings[t] = (round(o, 3), round(d_, 3))
        lg = float(np.mean([(o + d_) / 2.0 for o, d_ in ratings.values()]))

        if require_an and lag_days == 1 and s_num == 2024:
            parity_days.append(
                {
                    "date": d8,
                    "cur_agg": dr["cur_agg"],
                    "cur_sm": cur_sm,
                    "prev_sm_2023": prev_sm_2023,
                    "ratings": ratings,
                    "lg": lg,
                }
            )

        for g in dr["games"]:
            ht, at = g["home_team"], g["away_team"]
            an = an_lookup.get((d8, ht, at)) if require_an else None
            if require_an:
                if not an or an.get("home_score") is None or an.get("away_score") is None or an["home_score"] == an["away_score"]:
                    continue
                ah, aa = int(an["home_score"]), int(an["away_score"])
            else:
                ah, aa = int(g["ah"]), int(g["aa"])
                if ah == aa:
                    continue

            ho_r, hd_r = ratings.get(ht, (lg, lg))
            ao_r, ad_r = ratings.get(at, (lg, lg))
            ho = lg + NHL_OFF_SHRINKAGE * (ho_r - lg)
            ao = lg + NHL_OFF_SHRINKAGE * (ao_r - lg)
            hd = lg + NHL_DEF_SHRINKAGE * (hd_r - lg)
            ad = lg + NHL_DEF_SHRINKAGE * (ad_r - lg)

            hi = inj_map.get((s_num, d8, ht), 0.0) if inj_map else 0.0
            ai = inj_map.get((s_num, d8, at), 0.0) if inj_map else 0.0

            hgf = goalie_feat_map.get((s_num, d8, ht))
            agf = goalie_feat_map.get((s_num, d8, at))

            row: dict[str, Any] = {
                "season": s_num,
                "date": d8,
                "home_team": ht,
                "away_team": at,
                "min_gp": g["min_gp"],
                "lg": lg,
                "ho_raw": ho_r,
                "hd_raw": hd_r,
                "ao_raw": ao_r,
                "ad_raw": ad_r,
                "ho": ho,
                "hd": hd,
                "ao": ao,
                "ad": ad,
                "hb": int(g["h_b2b"]),
                "ab": int(g["a_b2b"]),
                "hi": float(hi),
                "ai": float(ai),
                "ah": ah,
                "aa": aa,
                "h_gf": hgf,
                "a_gf": agf,
            }

            if require_an and an is not None:
                mlo, mlc = an["ml_open"], an["ml_close"]
                spo, spc = an["sp_open"], an["sp_close"]
                to, tc = an["tot_open"], an["tot_close"]

                mho = no_vig_implied_probs(mlo[0], mlo[1])[0] if _valid_vig(mlo[0], mlo[1]) else None
                mhc = no_vig_implied_probs(mlc[0], mlc[1])[0] if _valid_vig(mlc[0], mlc[1]) else None
                pl_o_raw = spo[0] is not None and abs(abs(float(spo[0])) - 1.5) < 1e-6 and _valid_vig(spo[1], spo[3])
                pl_mismatch = bool(
                    pl_o_raw and mho is not None and ((float(spo[0]) == -1.5 and mho < 44.0) or (float(spo[0]) == 1.5 and mho > 56.0))
                )
                if pl_mismatch:
                    dropped_pl_mismatch += 1
                pl_o_ok = pl_o_raw and not pl_mismatch
                pl_c_ok = spc[0] is not None and abs(abs(float(spc[0])) - 1.5) < 1e-6 and _valid_vig(spc[1], spc[3])
                tot_o_ok = to[0] is not None and 5.0 <= float(to[0]) <= 7.5 and _valid_vig(to[1], to[2])
                tot_c_ok = tc[0] is not None and 5.0 <= float(tc[0]) <= 7.5 and _valid_vig(tc[1], tc[2])

                tovo = no_vig_implied_probs(to[1], to[2])[0] if tot_o_ok else None
                tovc = no_vig_implied_probs(tc[1], tc[2])[0] if tot_c_ok else None
                ors = invert_nhl_reg_sum_for_total(float(to[0]), tovo, 0.5) if (tot_o_ok and tovo is not None) else None
                crs = invert_nhl_reg_sum_for_total(float(tc[0]), tovc, 0.5) if (tot_c_ok and tovc is not None) else None
                true_ct = expected_nhl_final_goals(crs / 2.0, crs / 2.0) if crs is not None else None
                true_ot = expected_nhl_final_goals(ors / 2.0, ors / 2.0) if ors is not None else None
                om_ex = invert_ml_to_margin(mho, ors or 5.85) if mho is not None else None
                cm_ex = invert_ml_to_margin(mhc, crs or 5.85) if mhc is not None else None

                row.update(
                    {
                        "mlo": [float(mlo[0]), float(mlo[1])] if mho is not None else None,
                        "mho": float(mho) if mho is not None else None,
                        "mhc": float(mhc) if mhc is not None else None,
                        "spo": [float(spo[0]), float(spo[1]), float(spo[2]), float(spo[3])] if pl_o_ok else None,
                        "spc": [float(spc[0]), float(spc[1]), float(spc[2]), float(spc[3])] if pl_c_ok else None,
                        "pho": float(no_vig_implied_probs(spo[1], spo[3])[0]) if pl_o_ok else None,
                        "phc": float(no_vig_implied_probs(spc[1], spc[3])[0]) if pl_c_ok else None,
                        "to": [float(to[0]), float(to[1]), float(to[2])] if tot_o_ok else None,
                        "tc": [float(tc[0]), float(tc[1]), float(tc[2])] if tot_c_ok else None,
                        "tovo": float(tovo) if tovo is not None else None,
                        "tovc": float(tovc) if tovc is not None else None,
                        "ors": float(ors) if ors is not None else None,
                        "crs": float(crs) if crs is not None else None,
                        "true_ot": float(true_ot) if true_ot is not None else None,
                        "true_ct": float(true_ct) if true_ct is not None else None,
                        "om_ex": float(om_ex) if om_ex is not None else None,
                        "cm_ex": float(cm_ex) if cm_ex is not None else None,
                    }
                )
            rows.append(row)

    return rows, parity_days


# -------------------------------------------------------------------------------------- precomputed vectorized buffers
def prepare_an_buffers(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Precompute invariant market & goalie feature arrays for ultra-fast vectorized grid evaluation."""
    n = len(rows)
    lg = np.array([r["lg"] for r in rows], dtype=np.float64)
    ho = np.array([r["ho"] for r in rows], dtype=np.float64)
    hd = np.array([r["hd"] for r in rows], dtype=np.float64)
    ao = np.array([r["ao"] for r in rows], dtype=np.float64)
    ad = np.array([r["ad"] for r in rows], dtype=np.float64)
    hb = np.array([r["hb"] for r in rows], dtype=np.float64)
    ab = np.array([r["ab"] for r in rows], dtype=np.float64)
    hi = np.array([r["hi"] for r in rows], dtype=np.float64)
    ai = np.array([r["ai"] for r in rows], dtype=np.float64)
    ah = np.array([r["ah"] for r in rows], dtype=np.float64)
    aa = np.array([r["aa"] for r in rows], dtype=np.float64)

    base_tot = (ho + ad + ao + hd) / 2.0
    base_m = NHL_MARGIN_SKILL_SCALE * (((ho - hd) - (ao - ad)) / 2.0)
    hia = settings.nhl_home_ice_advantage
    base_exp_h = (base_tot + base_m) / 2.0 + (hia / 2.0) - 0.55 * hi + 0.45 * ai
    base_exp_a = (base_tot - base_m) / 2.0 - (hia / 2.0) - 0.55 * ai + 0.45 * hi

    def _gf_arr(side_key: str, field: str, default: float = 0.0) -> np.ndarray:
        return np.array(
            [float(r[side_key][field]) if r[side_key] is not None else default for r in rows],
            dtype=np.float64,
        )

    mho = np.array([r["mho"] if r["mho"] is not None else np.nan for r in rows], dtype=np.float64)
    mhc = np.array([r["mhc"] if r["mhc"] is not None else np.nan for r in rows], dtype=np.float64)
    mlo0 = np.array([r["mlo"][0] if r["mlo"] is not None else np.nan for r in rows], dtype=np.float64)
    mlo1 = np.array([r["mlo"][1] if r["mlo"] is not None else np.nan for r in rows], dtype=np.float64)

    spo0 = np.array([r["spo"][0] if r["spo"] is not None else np.nan for r in rows], dtype=np.float64)
    spo1 = np.array([r["spo"][1] if r["spo"] is not None else np.nan for r in rows], dtype=np.float64)
    spo3 = np.array([r["spo"][3] if r["spo"] is not None else np.nan for r in rows], dtype=np.float64)
    spc0 = np.array([r["spc"][0] if r["spc"] is not None else np.nan for r in rows], dtype=np.float64)
    pho = np.array([r["pho"] if r["pho"] is not None else np.nan for r in rows], dtype=np.float64)
    phc = np.array([r["phc"] if r["phc"] is not None else np.nan for r in rows], dtype=np.float64)

    to0 = np.array([r["to"][0] if r["to"] is not None else np.nan for r in rows], dtype=np.float64)
    to1 = np.array([r["to"][1] if r["to"] is not None else np.nan for r in rows], dtype=np.float64)
    to2 = np.array([r["to"][2] if r["to"] is not None else np.nan for r in rows], dtype=np.float64)
    tc0 = np.array([r["tc"][0] if r["tc"] is not None else np.nan for r in rows], dtype=np.float64)
    tovo = np.array([r["tovo"] if r["tovo"] is not None else np.nan for r in rows], dtype=np.float64)
    tovc = np.array([r["tovc"] if r["tovc"] is not None else np.nan for r in rows], dtype=np.float64)
    ors = np.array([r["ors"] if r["ors"] is not None else np.nan for r in rows], dtype=np.float64)
    true_ct = np.array([r["true_ct"] if r["true_ct"] is not None else np.nan for r in rows], dtype=np.float64)
    cm_ex = np.array([r["cm_ex"] if r["cm_ex"] is not None else np.nan for r in rows], dtype=np.float64)

    # Precompute decimal profit multipliers
    def _vb(odds_arr: np.ndarray) -> np.ndarray:
        safe = np.where(np.isnan(odds_arr) | (odds_arr == 0.0), -110.0, odds_arr)
        return np.where(safe < 0.0, 100.0 / np.abs(safe), safe / 100.0)

    return {
        "n": n,
        "seasons": np.array([r["season"] for r in rows], dtype=np.int64),
        "dates": [r["date"] for r in rows],
        "hb": hb,
        "ab": ab,
        "ah": ah,
        "aa": aa,
        "base_exp_h": base_exp_h,
        "base_exp_a": base_exp_a,
        "h_dp_keep": _gf_arr("h_gf", "delta_p_bak_keep"),
        "a_dp_keep": _gf_arr("a_gf", "delta_p_bak_keep"),
        "h_dp_split": _gf_arr("h_gf", "delta_p_bak_split"),
        "a_dp_split": _gf_arr("a_gf", "delta_p_bak_split"),
        "h_fat_streak_ge3": _gf_arr("h_gf", "fat_streak_ge3"),
        "a_fat_streak_ge3": _gf_arr("a_gf", "fat_streak_ge3"),
        "h_fat_starts7d_ge3": _gf_arr("h_gf", "fat_starts7d_ge3"),
        "a_fat_starts7d_ge3": _gf_arr("a_gf", "fat_starts7d_ge3"),
        "h_fat_combined": _gf_arr("h_gf", "fat_combined"),
        "a_fat_combined": _gf_arr("a_gf", "fat_combined"),
        "h_gsaa_gap": np.array(
            [
                max(-0.35, min(0.35, (r["h_gf"]["g1_gsaa60"] - r["h_gf"]["bak_gsaa60"]) * NHL_GOALIE_GSAX_WEIGHT))
                if (r["h_gf"] is not None and r["h_gf"]["team_prior_starts"] >= 4 and r["h_gf"]["g1_missed_games"] < 4)
                else 0.0
                for r in rows
            ],
            dtype=np.float64,
        ),
        "a_gsaa_gap": np.array(
            [
                max(-0.35, min(0.35, (r["a_gf"]["g1_gsaa60"] - r["a_gf"]["bak_gsaa60"]) * NHL_GOALIE_GSAX_WEIGHT))
                if (r["a_gf"] is not None and r["a_gf"]["team_prior_starts"] >= 4 and r["a_gf"]["g1_missed_games"] < 4)
                else 0.0
                for r in rows
            ],
            dtype=np.float64,
        ),
        "h_d1_g1_yday": np.array(
            [1 if (r["hb"] == 1 and r["h_gf"] and r["h_gf"]["d1_known"] == 1 and r["h_gf"]["g1_started_last_known"] == 1) else 0 for r in rows],
            dtype=np.int64,
        ),
        "h_d1_bak_yday": np.array(
            [1 if (r["hb"] == 1 and r["h_gf"] and r["h_gf"]["d1_known"] == 1 and r["h_gf"]["g1_started_last_known"] == 0) else 0 for r in rows],
            dtype=np.int64,
        ),
        "a_d1_g1_yday": np.array(
            [1 if (r["ab"] == 1 and r["a_gf"] and r["a_gf"]["d1_known"] == 1 and r["a_gf"]["g1_started_last_known"] == 1) else 0 for r in rows],
            dtype=np.int64,
        ),
        "a_d1_bak_yday": np.array(
            [1 if (r["ab"] == 1 and r["a_gf"] and r["a_gf"]["d1_known"] == 1 and r["a_gf"]["g1_started_last_known"] == 0) else 0 for r in rows],
            dtype=np.int64,
        ),
        "mho": mho,
        "mhc": mhc,
        "mlo0": mlo0,
        "mlo1": mlo1,
        "ml_vb0": _vb(mlo0),
        "ml_vb1": _vb(mlo1),
        "ml_valid": ~np.isnan(mho),
        "ml_c_valid": ~np.isnan(mhc),
        "spo0": spo0,
        "spo1": spo1,
        "spo3": spo3,
        "spc0": spc0,
        "pho": pho,
        "phc": phc,
        "pl_vb0": _vb(spo1),
        "pl_vb1": _vb(spo3),
        "pl_valid": (~np.isnan(spo0)) & (~np.isnan(pho)) & (~np.isnan(mho)),
        "pl_c_valid": (~np.isnan(spc0)) & (~np.isnan(phc)) & (~np.isnan(spo0)) & (np.abs(spc0 - spo0) < 1e-6),
        "to0": to0,
        "to1": to1,
        "to2": to2,
        "tc0": tc0,
        "tovo": tovo,
        "tovc": tovc,
        "ors": ors,
        "tot_vb_ov": _vb(to1),
        "tot_vb_un": _vb(to2),
        "tot_valid": (~np.isnan(to0)) & (~np.isnan(tovo)) & (~np.isnan(ors)),
        "tot_c_valid": (~np.isnan(tc0)) & (~np.isnan(tovc)) & (~np.isnan(to0)) & (np.abs(tc0 - to0) < 1e-6),
        "true_ct": true_ct,
        "true_ct_valid": ~np.isnan(true_ct),
        "cm_ex": cm_ex,
        "cm_ex_valid": ~np.isnan(cm_ex),
        "tc_valid": ~np.isnan(tc0),
    }


def evaluate_an_config_vec(
    buf: dict[str, Any],
    b2b_mode: str,
    beta_bak: float,
    beta_fat: float,
    fatigue_def: str,
    *,
    gsaa_diag: bool = False,
) -> dict[str, np.ndarray]:
    """Evaluate a single config across all games in `buf` identically to production Track 3."""
    n = buf["n"]
    pw = float(OPENING_PRIOR_WEIGHT_BY_SPORT["NHL"])
    b2b_pen = settings.nhl_b2b_penalty if b2b_mode == "keep_024" else settings.nhl_b2b_skater_only_penalty
    hb_pen = np.where(buf["hb"] > 0.5, b2b_pen, 0.0)
    ab_pen = np.where(buf["ab"] > 0.5, b2b_pen, 0.0)

    if b2b_mode == "keep_024":
        h_dp, a_dp = buf["h_dp_keep"], buf["a_dp_keep"]
    else:
        h_dp, a_dp = buf["h_dp_split"], buf["a_dp_split"]
    h_fat = buf[f"h_fat_{fatigue_def}"]
    a_fat = buf[f"a_fat_{fatigue_def}"]

    if gsaa_diag:
        h_rot = np.clip(h_dp * buf["h_gsaa_gap"] + beta_fat * h_fat, -ROT_PEN_CAP, ROT_PEN_CAP)
        a_rot = np.clip(a_dp * buf["a_gsaa_gap"] + beta_fat * a_fat, -ROT_PEN_CAP, ROT_PEN_CAP)
    else:
        h_rot = np.clip(beta_bak * h_dp + beta_fat * h_fat, -ROT_PEN_CAP, ROT_PEN_CAP)
        a_rot = np.clip(beta_bak * a_dp + beta_fat * a_fat, -ROT_PEN_CAP, ROT_PEN_CAP)

    exp_h = buf["base_exp_h"] - hb_pen + 0.35 * ab_pen + a_rot
    exp_a = buf["base_exp_a"] - ab_pen + 0.35 * hb_pen + h_rot

    lh0 = np.round(np.clip(exp_h * NHL_REG_SCALE, 1.35, 5.20), 3)
    la0 = np.round(np.clip(exp_a * NHL_REG_SCALE, 1.35, 5.20), 3)
    s0 = lh0 + la0
    raw_m = lh0 - la0
    ft = np.round(np.maximum(4.5, expected_nhl_final_goals_vec(lh0, la0)), 2)

    ah, aa = buf["ah"], buf["aa"]
    act_tot = ah + aa
    act_m = ah - aa
    y_home = (ah > aa).astype(np.float64)

    # Pure model ML
    ph_p, _, _, _ = nhl_exact_probs_vec(lh0, la0, -1.5, 6.0)
    pure_br = (ph_p - y_home) ** 2
    pure_ll = -(y_home * np.log(np.maximum(1e-6, ph_p)) + (1.0 - y_home) * np.log(np.maximum(1e-6, 1.0 - ph_p)))

    mae_cm = np.where(buf["cm_ex_valid"], np.abs(raw_m - buf["cm_ex"]), 0.0)
    mae_cm_m = buf["cm_ex_valid"].astype(np.float64)
    mae_true_ct = np.where(buf["true_ct_valid"], np.abs(ft - buf["true_ct"]), 0.0)
    mae_true_ct_m = buf["true_ct_valid"].astype(np.float64)
    mae_final = np.abs(ft - act_tot)
    mae_final_m = np.ones(n, dtype=np.float64)
    mae_final_margin = np.abs(raw_m - act_m)
    mae_final_margin_m = np.ones(n, dtype=np.float64)

    # 1. Moneyline
    mho = buf["mho"]
    om = ((np.where(buf["ml_valid"], mho, 50.0) - 50.0) / 100.0) / 0.165
    bm = (1.0 - pw) * raw_m + pw * om
    lhm = (s0 + bm) / 2.0
    lam = (s0 - bm) / 2.0
    has_ors = (~np.isnan(buf["ors"])) & (pw > 0.0)
    sc_ml = np.where(has_ors, ((1.0 - pw) * s0 + pw * np.where(has_ors, buf["ors"], s0)) / s0, 1.0)
    lhm = np.clip(lhm * sc_ml, 1.2, 5.5)
    lam = np.clip(lam * sc_ml, 1.2, 5.5)
    ph, _, _, _ = nhl_exact_probs_vec(lhm, lam, -1.5, 6.0)
    hp, ap = ph * 100.0, (1.0 - ph) * 100.0
    he = hp - np.where(buf["ml_valid"], mho, 50.0)
    ae = ap - (100.0 - np.where(buf["ml_valid"], mho, 50.0))
    vh_ml = he >= ae
    vp_ml = np.where(vh_ml, hp, ap) / 100.0
    y_ml = np.where(vh_ml, ah > aa, aa > ah).astype(np.float64)
    ml_m = buf["ml_valid"].astype(np.float64)
    ml_br = np.where(buf["ml_valid"], (vp_ml - y_ml) ** 2, 0.0)
    ml_ll = np.where(
        buf["ml_valid"],
        -(y_ml * np.log(np.maximum(1e-6, vp_ml)) + (1.0 - y_ml) * np.log(np.maximum(1e-6, 1.0 - vp_ml))),
        0.0,
    )
    vb_ml = np.where(vh_ml, buf["ml_vb0"], buf["ml_vb1"])
    vev_ml = vp_ml * vb_ml - (1.0 - vp_ml)
    trig_ml = buf["ml_valid"] & (np.maximum(he, ae) >= settings.ml_edge_prob_threshold) & (vev_ml > 0.0)
    ml_pnl = np.where(trig_ml, np.where(y_ml > 0.5, vb_ml, -1.0), 0.0)
    ml_pnl_m = trig_ml.astype(np.float64)
    ml_t_br = np.where(trig_ml, (vp_ml - y_ml) ** 2, 0.0)
    ml_t_ll = np.where(
        trig_ml,
        -(y_ml * np.log(np.maximum(1e-6, vp_ml)) + (1.0 - y_ml) * np.log(np.maximum(1e-6, 1.0 - vp_ml))),
        0.0,
    )
    ml_t_m = trig_ml.astype(np.float64)
    ml_clv_ok = trig_ml & buf["ml_c_valid"]
    ml_clv_raw = np.where(vh_ml, buf["mhc"] - mho, (100.0 - buf["mhc"]) - (100.0 - mho))
    ml_clv = np.where(ml_clv_ok, ml_clv_raw, 0.0)
    ml_clv_m = ml_clv_ok.astype(np.float64)

    # 2. Puck Line
    lhp = np.clip((s0 + bm) / 2.0, 1.2, 5.5)
    lap = np.clip((s0 - bm) / 2.0, 1.2, 5.5)
    pl_line = np.where(buf["pl_valid"], buf["spo0"], -1.5)
    _, ppl, _, _ = nhl_exact_probs_vec(lhp, lap, pl_line, 6.0)
    hc, ac = ppl * 100.0, (1.0 - ppl) * 100.0
    pho_s = np.where(buf["pl_valid"], buf["pho"], 50.0)
    he_pl = hc - pho_s
    ae_pl = ac - (100.0 - pho_s)
    vh_pl = he_pl >= ae_pl
    vc_pl = np.where(vh_pl, hc, ac) / 100.0
    vl_pl = np.where(vh_pl, pl_line, -pl_line)
    y_pl = (np.where(vh_pl, ah - aa, aa - ah) + vl_pl > 0.0).astype(np.float64)
    pl_m = buf["pl_valid"].astype(np.float64)
    pl_br = np.where(buf["pl_valid"], (vc_pl - y_pl) ** 2, 0.0)
    pl_ll = np.where(
        buf["pl_valid"],
        -(y_pl * np.log(np.maximum(1e-6, vc_pl)) + (1.0 - y_pl) * np.log(np.maximum(1e-6, 1.0 - vc_pl))),
        0.0,
    )
    vb_pl = np.where(vh_pl, buf["pl_vb0"], buf["pl_vb1"])
    vev_pl = vc_pl * vb_pl - (1.0 - vc_pl)
    trig_pl = buf["pl_valid"] & (np.maximum(he_pl, ae_pl) >= settings.nhl_puckline_edge_prob_threshold) & (vev_pl > 0.0)
    pl_pnl = np.where(trig_pl, np.where(y_pl > 0.5, vb_pl, -1.0), 0.0)
    pl_pnl_m = trig_pl.astype(np.float64)
    pl_t_br = np.where(trig_pl, (vc_pl - y_pl) ** 2, 0.0)
    pl_t_ll = np.where(
        trig_pl,
        -(y_pl * np.log(np.maximum(1e-6, vc_pl)) + (1.0 - y_pl) * np.log(np.maximum(1e-6, 1.0 - vc_pl))),
        0.0,
    )
    pl_t_m = trig_pl.astype(np.float64)
    pl_clv_ok = trig_pl & buf["pl_c_valid"]
    pl_clv_raw = np.where(vh_pl, buf["phc"] - pho_s, (100.0 - buf["phc"]) - (100.0 - pho_s))
    pl_clv = np.where(pl_clv_ok, pl_clv_raw, 0.0)
    pl_clv_m = pl_clv_ok.astype(np.float64)

    # 3. Totals
    mt = np.where(buf["tot_valid"], buf["to0"], 6.0)
    sc_t = np.where(buf["tot_valid"], ((1.0 - pw) * s0 + pw * np.where(buf["tot_valid"], buf["ors"], s0)) / s0, 1.0)
    _, _, pov, pun = nhl_exact_probs_vec(lh0 * sc_t, la0 * sc_t, -1.5, mt)
    ts_over = ft >= mt
    pw_p = np.where(ts_over, pov, pun)
    pl_p = np.where(ts_over, pun, pov)
    vb_tot = np.where(ts_over, buf["tot_vb_ov"], buf["tot_vb_un"])
    vev_tot = pw_p * vb_tot - pl_p
    tadj = np.where(ts_over, act_tot - mt, mt - act_tot)
    no_push = buf["tot_valid"] & (tadj != 0.0)
    np_p = pw_p / np.maximum(1e-6, pw_p + pl_p)
    y_tot = (tadj > 0.0).astype(np.float64)
    tot_m = no_push.astype(np.float64)
    tot_br = np.where(no_push, (np_p - y_tot) ** 2, 0.0)
    tot_ll = np.where(
        no_push,
        -(y_tot * np.log(np.maximum(1e-6, np_p)) + (1.0 - y_tot) * np.log(np.maximum(1e-6, 1.0 - np_p))),
        0.0,
    )
    trig_tot = buf["tot_valid"] & (np.abs(ft - mt) >= settings.nhl_total_edge_threshold) & (vev_tot > 0.0)
    tot_pnl = np.where(trig_tot & no_push, np.where(tadj > 0.0, vb_tot, -1.0), 0.0)
    tot_pnl_m = (trig_tot & no_push).astype(np.float64)
    tot_t_br = np.where(trig_tot & no_push, (np_p - y_tot) ** 2, 0.0)
    tot_t_ll = np.where(
        trig_tot & no_push,
        -(y_tot * np.log(np.maximum(1e-6, np_p)) + (1.0 - y_tot) * np.log(np.maximum(1e-6, 1.0 - np_p))),
        0.0,
    )
    tot_t_m = (trig_tot & no_push).astype(np.float64)
    tot_clv_ok = trig_tot & buf["tot_c_valid"]
    tovo_s = np.where(buf["tot_valid"], buf["tovo"], 50.0)
    tot_clv_raw = np.where(ts_over, buf["tovc"] - tovo_s, (100.0 - buf["tovc"]) - (100.0 - tovo_s))
    tot_clv = np.where(tot_clv_ok, tot_clv_raw, 0.0)
    tot_clv_m = tot_clv_ok.astype(np.float64)

    return {
        "lh0": lh0,
        "la0": la0,
        "ft": ft,
        "raw_m": raw_m,
        "pure_br": pure_br,
        "pure_ll": pure_ll,
        "mae_cm": mae_cm,
        "mae_cm_m": mae_cm_m,
        "mae_true_ct": mae_true_ct,
        "mae_true_ct_m": mae_true_ct_m,
        "mae_final": mae_final,
        "mae_final_m": mae_final_m,
        "mae_final_margin": mae_final_margin,
        "mae_final_margin_m": mae_final_margin_m,
        "ml_br": ml_br,
        "ml_ll": ml_ll,
        "ml_m": ml_m,
        "ml_t_br": ml_t_br,
        "ml_t_ll": ml_t_ll,
        "ml_t_m": ml_t_m,
        "ml_pnl": ml_pnl,
        "ml_pnl_m": ml_pnl_m,
        "ml_clv": ml_clv,
        "ml_clv_m": ml_clv_m,
        "pl_br": pl_br,
        "pl_ll": pl_ll,
        "pl_m": pl_m,
        "pl_t_br": pl_t_br,
        "pl_t_ll": pl_t_ll,
        "pl_t_m": pl_t_m,
        "pl_pnl": pl_pnl,
        "pl_pnl_m": pl_pnl_m,
        "pl_clv": pl_clv,
        "pl_clv_m": pl_clv_m,
        "tot_br": tot_br,
        "tot_ll": tot_ll,
        "tot_m": tot_m,
        "tot_t_br": tot_t_br,
        "tot_t_ll": tot_t_ll,
        "tot_t_m": tot_t_m,
        "tot_pnl": tot_pnl,
        "tot_pnl_m": tot_pnl_m,
        "tot_clv": tot_clv,
        "tot_clv_m": tot_clv_m,
    }


def summarize_an_eval(
    cand: dict[str, np.ndarray],
    base: dict[str, np.ndarray] | None,
    dates: list[str],
    idx_mask: np.ndarray,
) -> dict[str, Any]:
    sel = np.where(idx_mask)[0]
    sub_dates = [dates[i] for i in sel]
    if not sub_dates:
        return {"n_games": 0}
    groups, picks = _make_day_boot(sub_dates, n_boot=B_BOOT, seed=SEED)
    ones = np.ones(len(sub_dates), dtype=np.float64)

    def _sub(d: dict[str, np.ndarray], k: str) -> np.ndarray:
        return d[k][sel]

    side_clv_sum_c = _sub(cand, "ml_clv") * _sub(cand, "ml_clv_m") + _sub(cand, "pl_clv") * _sub(cand, "pl_clv_m")
    side_clv_cm = _sub(cand, "ml_clv_m") + _sub(cand, "pl_clv_m")
    side_clv_val_c = np.where(side_clv_cm > 0.0, side_clv_sum_c / np.maximum(side_clv_cm, 1.0), 0.0)

    out: dict[str, Any] = {
        "n_games": len(sub_dates),
        "n_game_days": len(groups),
        "mae_vs_close_margin": _boot_mean(_sub(cand, "mae_cm"), _sub(cand, "mae_cm_m"), groups, picks),
        "mae_vs_novig_close_total": _boot_mean(_sub(cand, "mae_true_ct"), _sub(cand, "mae_true_ct_m"), groups, picks),
        "mae_vs_final_total": _boot_mean(_sub(cand, "mae_final"), _sub(cand, "mae_final_m"), groups, picks),
        "mae_vs_final_margin": _boot_mean(_sub(cand, "mae_final_margin"), _sub(cand, "mae_final_margin_m"), groups, picks),
        "pure_ml_brier": _boot_mean(_sub(cand, "pure_br"), ones, groups, picks),
        "pure_ml_log_loss": _boot_mean(_sub(cand, "pure_ll"), ones, groups, picks),
        "side_clv_pp": _boot_mean(side_clv_val_c, side_clv_cm, groups, picks),
        "ml_clv_pp": _boot_mean(_sub(cand, "ml_clv"), _sub(cand, "ml_clv_m"), groups, picks),
        "pl_clv_pp": _boot_mean(_sub(cand, "pl_clv"), _sub(cand, "pl_clv_m"), groups, picks),
        "tot_clv_pp": _boot_mean(_sub(cand, "tot_clv"), _sub(cand, "tot_clv_m"), groups, picks),
        "ml_brier": _boot_mean(_sub(cand, "ml_br"), _sub(cand, "ml_m"), groups, picks),
        "pl_brier": _boot_mean(_sub(cand, "pl_br"), _sub(cand, "pl_m"), groups, picks),
        "tot_brier": _boot_mean(_sub(cand, "tot_br"), _sub(cand, "tot_m"), groups, picks),
        "ml_t_brier": _boot_mean(_sub(cand, "ml_t_br"), _sub(cand, "ml_t_m"), groups, picks),
        "pl_t_brier": _boot_mean(_sub(cand, "pl_t_br"), _sub(cand, "pl_t_m"), groups, picks),
        "tot_t_brier": _boot_mean(_sub(cand, "tot_t_br"), _sub(cand, "tot_t_m"), groups, picks),
        "ml_roi_pct": _boot_mean(_sub(cand, "ml_pnl"), _sub(cand, "ml_pnl_m"), groups, picks, 100.0),
        "pl_roi_pct": _boot_mean(_sub(cand, "pl_pnl"), _sub(cand, "pl_pnl_m"), groups, picks, 100.0),
        "tot_roi_pct": _boot_mean(_sub(cand, "tot_pnl"), _sub(cand, "tot_pnl_m"), groups, picks, 100.0),
    }
    if base is not None:
        side_clv_sum_b = _sub(base, "ml_clv") * _sub(base, "ml_clv_m") + _sub(base, "pl_clv") * _sub(base, "pl_clv_m")
        side_clv_bm = _sub(base, "ml_clv_m") + _sub(base, "pl_clv_m")
        side_clv_val_b = np.where(side_clv_bm > 0.0, side_clv_sum_b / np.maximum(side_clv_bm, 1.0), 0.0)
        out["delta_vs_prod"] = {
            "mae_vs_close_margin": _boot_diff(_sub(cand, "mae_cm"), _sub(cand, "mae_cm_m"), _sub(base, "mae_cm"), _sub(base, "mae_cm_m"), groups, picks),
            "mae_vs_novig_close_total": _boot_diff(_sub(cand, "mae_true_ct"), _sub(cand, "mae_true_ct_m"), _sub(base, "mae_true_ct"), _sub(base, "mae_true_ct_m"), groups, picks),
            "mae_vs_final_total": _boot_diff(_sub(cand, "mae_final"), _sub(cand, "mae_final_m"), _sub(base, "mae_final"), _sub(base, "mae_final_m"), groups, picks),
            "mae_vs_final_margin": _boot_diff(_sub(cand, "mae_final_margin"), _sub(cand, "mae_final_margin_m"), _sub(base, "mae_final_margin"), _sub(base, "mae_final_margin_m"), groups, picks),
            "pure_ml_brier": _boot_diff(_sub(cand, "pure_br"), ones, _sub(base, "pure_br"), ones, groups, picks),
            "pure_ml_log_loss": _boot_diff(_sub(cand, "pure_ll"), ones, _sub(base, "pure_ll"), ones, groups, picks),
            "side_clv_pp": _boot_diff(side_clv_val_c, side_clv_cm, side_clv_val_b, side_clv_bm, groups, picks),
            "ml_clv_pp": _boot_diff(_sub(cand, "ml_clv"), _sub(cand, "ml_clv_m"), _sub(base, "ml_clv"), _sub(base, "ml_clv_m"), groups, picks),
            "pl_clv_pp": _boot_diff(_sub(cand, "pl_clv"), _sub(cand, "pl_clv_m"), _sub(base, "pl_clv"), _sub(base, "pl_clv_m"), groups, picks),
            "tot_clv_pp": _boot_diff(_sub(cand, "tot_clv"), _sub(cand, "tot_clv_m"), _sub(base, "tot_clv"), _sub(base, "tot_clv_m"), groups, picks),
            "ml_brier": _boot_diff(_sub(cand, "ml_br"), _sub(cand, "ml_m"), _sub(base, "ml_br"), _sub(base, "ml_m"), groups, picks),
            "pl_brier": _boot_diff(_sub(cand, "pl_br"), _sub(cand, "pl_m"), _sub(base, "pl_br"), _sub(base, "pl_m"), groups, picks),
            "tot_brier": _boot_diff(_sub(cand, "tot_br"), _sub(cand, "tot_m"), _sub(base, "tot_br"), _sub(base, "tot_m"), groups, picks),
            "ml_t_brier": _boot_diff(_sub(cand, "ml_t_br"), _sub(cand, "ml_t_m"), _sub(base, "ml_t_br"), _sub(base, "ml_t_m"), groups, picks),
            "pl_t_brier": _boot_diff(_sub(cand, "pl_t_br"), _sub(cand, "pl_t_m"), _sub(base, "pl_t_br"), _sub(base, "pl_t_m"), groups, picks),
            "tot_t_brier": _boot_diff(_sub(cand, "tot_t_br"), _sub(cand, "tot_t_m"), _sub(base, "tot_t_br"), _sub(base, "tot_t_m"), groups, picks),
            "ml_roi_pct": _boot_diff(_sub(cand, "ml_pnl"), _sub(cand, "ml_pnl_m"), _sub(base, "ml_pnl"), _sub(base, "ml_pnl_m"), groups, picks, 100.0),
            "pl_roi_pct": _boot_diff(_sub(cand, "pl_pnl"), _sub(cand, "pl_pnl_m"), _sub(base, "pl_pnl"), _sub(base, "pl_pnl_m"), groups, picks, 100.0),
            "tot_roi_pct": _boot_diff(_sub(cand, "tot_pnl"), _sub(cand, "tot_pnl_m"), _sub(base, "tot_pnl"), _sub(base, "tot_pnl_m"), groups, picks, 100.0),
        }
    return out


# -------------------------------------------------------------------------------------- Track A nested walk-forward
def run_track_a_nested(
    buf: dict[str, Any],
    grid_evals: dict[tuple[str, float, float, str], dict[str, np.ndarray]],
    arm_configs: list[tuple[str, float, float, str]],
    criterion: str,
    *,
    with_subgroups: bool = False,
) -> dict[str, Any]:
    dates = buf["dates"]
    seasons = buf["seasons"]
    prod_ev = grid_evals[PROD_ANCHOR]
    folds: list[dict[str, Any]] = []
    oos_idx_parts: list[np.ndarray] = []
    cand_parts: list[dict[str, np.ndarray]] = []
    base_parts: list[dict[str, np.ndarray]] = []
    oos_dates: list[str] = []

    def _mmean(arr: np.ndarray, mask: np.ndarray, idx: np.ndarray) -> float:
        m = mask[idx] > 0.5
        return float(arr[idx][m].mean()) if m.any() else 0.0

    for test_s in (2025, 2026):
        tr_idx = np.where(seasons < test_s)[0]
        te_idx = np.where(seasons == test_s)[0]
        base_pure_br = float(prod_ev["pure_br"][tr_idx].mean())
        base_tot_br = _mmean(prod_ev["tot_br"], prod_ev["tot_m"], tr_idx)

        scored: list[tuple[tuple[str, float, float, str], float, float]] = []
        for cfg in arm_configs:
            ev = grid_evals[cfg]
            pure_br = float(ev["pure_br"][tr_idx].mean())
            tot_br = _mmean(ev["tot_br"], ev["tot_m"], tr_idx)
            comb_br = 0.5 * (pure_br + tot_br)

            clv_num = float(
                (ev["ml_clv"][tr_idx] * ev["ml_clv_m"][tr_idx]).sum()
                + (ev["pl_clv"][tr_idx] * ev["pl_clv_m"][tr_idx]).sum()
                + (ev["tot_clv"][tr_idx] * ev["tot_clv_m"][tr_idx]).sum()
            )
            clv_den = float(
                ev["ml_clv_m"][tr_idx].sum() + ev["pl_clv_m"][tr_idx].sum() + ev["tot_clv_m"][tr_idx].sum()
            )
            mean_clv = clv_num / max(1.0, clv_den)
            scored.append((cfg, comb_br, mean_clv))

        if criterion == "min_combined_brier":
            sel = min(scored, key=lambda x: (x[1], -x[2]))[0]
        else:
            ok = [
                x
                for x in scored
                if float(grid_evals[x[0]]["pure_br"][tr_idx].mean()) <= base_pure_br + 1e-7
                and _mmean(grid_evals[x[0]]["tot_br"], grid_evals[x[0]]["tot_m"], tr_idx) <= base_tot_br + 1e-7
            ]
            sel = max(ok, key=lambda x: (x[2], -x[1]))[0] if ok else PROD_ANCHOR

        sel_ev = grid_evals[sel]
        te_cand = {k: v[te_idx] for k, v in sel_ev.items()}
        te_base = {k: v[te_idx] for k, v in prod_ev.items()}
        te_dates = [dates[i] for i in te_idx]
        te_all_mask = np.ones(len(te_idx), dtype=bool)
        folds.append(
            {
                "test_season": test_s,
                "n_train": len(tr_idx),
                "n_test": len(te_idx),
                "selected_config": _cfg_str(sel),
                "selected_tuple": list(sel),
                "train_top5": [
                    {"cfg": _cfg_str(c), "comb_brier": round(b, 6), "mean_clv_pp": round(cl, 4)}
                    for c, b, cl in sorted(
                        scored,
                        key=(lambda x: (x[1], -x[2])) if criterion == "min_combined_brier" else (lambda x: (-x[2], x[1])),
                    )[:5]
                ],
                "test_vs_prod": summarize_an_eval(te_cand, te_base, te_dates, te_all_mask),
            }
        )
        oos_idx_parts.append(te_idx)
        cand_parts.append(te_cand)
        base_parts.append(te_base)
        oos_dates.extend(te_dates)

    pooled_cand = {k: np.concatenate([p[k] for p in cand_parts]) for k in cand_parts[0]}
    pooled_base = {k: np.concatenate([p[k] for p in base_parts]) for k in base_parts[0]}
    oos_idx = np.concatenate(oos_idx_parts)
    m_all = np.ones(len(oos_dates), dtype=bool)
    out: dict[str, Any] = {
        "criterion": criterion,
        "folds": folds,
        "pooled_oos_2025_2026": summarize_an_eval(pooled_cand, pooled_base, oos_dates, m_all),
    }
    if with_subgroups:
        hb = buf["hb"][oos_idx] > 0.5
        ab = buf["ab"][oos_idx] > 0.5
        any_b2b = hb | ab
        g1_yday = (buf["h_d1_g1_yday"][oos_idx] > 0) | (buf["a_d1_g1_yday"][oos_idx] > 0)
        bak_yday = (buf["h_d1_bak_yday"][oos_idx] > 0) | (buf["a_d1_bak_yday"][oos_idx] > 0)
        out["subgroups_oos"] = {
            "b2b_games": summarize_an_eval(pooled_cand, pooled_base, oos_dates, any_b2b),
            "non_b2b_games": summarize_an_eval(pooled_cand, pooled_base, oos_dates, ~any_b2b),
            "b2b_g1_started_yday": summarize_an_eval(pooled_cand, pooled_base, oos_dates, g1_yday),
            "b2b_backup_started_yday": summarize_an_eval(pooled_cand, pooled_base, oos_dates, bak_yday),
        }
    return out


# -------------------------------------------------------------------------------------- Track B (6-season pure model)
def prepare_pure_buffers(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    ho = np.array([r["ho"] for r in rows], dtype=np.float64)
    hd = np.array([r["hd"] for r in rows], dtype=np.float64)
    ao = np.array([r["ao"] for r in rows], dtype=np.float64)
    ad = np.array([r["ad"] for r in rows], dtype=np.float64)
    hb = np.array([r["hb"] for r in rows], dtype=np.float64)
    ab = np.array([r["ab"] for r in rows], dtype=np.float64)
    ah = np.array([r["ah"] for r in rows], dtype=np.float64)
    aa = np.array([r["aa"] for r in rows], dtype=np.float64)
    base_tot = (ho + ad + ao + hd) / 2.0
    base_m = NHL_MARGIN_SKILL_SCALE * (((ho - hd) - (ao - ad)) / 2.0)
    hia = settings.nhl_home_ice_advantage

    def _gf_arr(side_key: str, field: str) -> np.ndarray:
        return np.array([float(r[side_key][field]) if r[side_key] is not None else 0.0 for r in rows], dtype=np.float64)

    return {
        "n": n,
        "seasons": np.array([r["season"] for r in rows], dtype=np.int64),
        "dates": [r["date"] for r in rows],
        "hb": hb,
        "ab": ab,
        "ah": ah,
        "aa": aa,
        "base_exp_h": (base_tot + base_m) / 2.0 + hia / 2.0,
        "base_exp_a": (base_tot - base_m) / 2.0 - hia / 2.0,
        "h_dp_keep": _gf_arr("h_gf", "delta_p_bak_keep"),
        "a_dp_keep": _gf_arr("a_gf", "delta_p_bak_keep"),
        "h_dp_split": _gf_arr("h_gf", "delta_p_bak_split"),
        "a_dp_split": _gf_arr("a_gf", "delta_p_bak_split"),
        "h_fat_streak_ge3": _gf_arr("h_gf", "fat_streak_ge3"),
        "a_fat_streak_ge3": _gf_arr("a_gf", "fat_streak_ge3"),
        "h_fat_starts7d_ge3": _gf_arr("h_gf", "fat_starts7d_ge3"),
        "a_fat_starts7d_ge3": _gf_arr("a_gf", "fat_starts7d_ge3"),
        "h_fat_combined": _gf_arr("h_gf", "fat_combined"),
        "a_fat_combined": _gf_arr("a_gf", "fat_combined"),
    }


def evaluate_pure_config_vec(
    buf: dict[str, Any], b2b_mode: str, beta_bak: float, beta_fat: float, fatigue_def: str
) -> dict[str, np.ndarray]:
    b2b_pen = settings.nhl_b2b_penalty if b2b_mode == "keep_024" else settings.nhl_b2b_skater_only_penalty
    hb_pen = np.where(buf["hb"] > 0.5, b2b_pen, 0.0)
    ab_pen = np.where(buf["ab"] > 0.5, b2b_pen, 0.0)
    h_dp, a_dp = (buf["h_dp_keep"], buf["a_dp_keep"]) if b2b_mode == "keep_024" else (buf["h_dp_split"], buf["a_dp_split"])
    h_rot = np.clip(beta_bak * h_dp + beta_fat * buf[f"h_fat_{fatigue_def}"], -ROT_PEN_CAP, ROT_PEN_CAP)
    a_rot = np.clip(beta_bak * a_dp + beta_fat * buf[f"a_fat_{fatigue_def}"], -ROT_PEN_CAP, ROT_PEN_CAP)
    exp_h = buf["base_exp_h"] - hb_pen + 0.35 * ab_pen + a_rot
    exp_a = buf["base_exp_a"] - ab_pen + 0.35 * hb_pen + h_rot
    lh = np.round(np.clip(exp_h * NHL_REG_SCALE, 1.35, 5.20), 3)
    la = np.round(np.clip(exp_a * NHL_REG_SCALE, 1.35, 5.20), 3)
    ft = np.round(np.maximum(4.5, expected_nhl_final_goals_vec(lh, la)), 2)
    ph, _, _, _ = nhl_exact_probs_vec(lh, la, -1.5, 6.0)
    y = (buf["ah"] > buf["aa"]).astype(np.float64)
    return {
        "lh": lh,
        "la": la,
        "ft": ft,
        "ml_br": (ph - y) ** 2,
        "ml_ll": -(y * np.log(np.maximum(1e-6, ph)) + (1.0 - y) * np.log(np.maximum(1e-6, 1.0 - ph))),
        "mae_final_total": np.abs(ft - (buf["ah"] + buf["aa"])),
        "mae_final_margin": np.abs((lh - la) - (buf["ah"] - buf["aa"])),
    }


def summarize_pure_eval(
    cand: dict[str, np.ndarray], base: dict[str, np.ndarray], dates: list[str], mask: np.ndarray
) -> dict[str, Any]:
    sel = np.where(mask)[0]
    sub_dates = [dates[i] for i in sel]
    if not sub_dates:
        return {"n_games": 0}
    groups, picks = _make_day_boot(sub_dates, n_boot=B_BOOT, seed=SEED)
    ones = np.ones(len(sub_dates), dtype=np.float64)
    out: dict[str, Any] = {"n_games": len(sub_dates), "n_game_days": len(groups)}
    deltas: dict[str, Any] = {}
    for k in ("ml_br", "ml_ll", "mae_final_total", "mae_final_margin"):
        out[k] = _boot_mean(cand[k][sel], ones, groups, picks)
        deltas[k] = _boot_diff(cand[k][sel], ones, base[k][sel], ones, groups, picks)
    out["delta_vs_prod"] = deltas
    return out


def run_track_b_nested(
    buf: dict[str, Any],
    grid: list[tuple[str, float, float, str]],
) -> dict[str, Any]:
    evals = {cfg: evaluate_pure_config_vec(buf, *cfg) for cfg in grid}
    prod_ev = evals[PROD_ANCHOR]
    seasons = buf["seasons"]
    dates = buf["dates"]

    folds: list[dict[str, Any]] = []
    cand_parts: list[dict[str, np.ndarray]] = []
    base_parts: list[dict[str, np.ndarray]] = []
    oos_dates: list[str] = []
    oos_b2b: list[np.ndarray] = []

    # Test on 2023..2026 so every training season (>= 2022) has strictly OOS p_backup
    for test_s in (2023, 2024, 2025, 2026):
        tr_idx = np.where((seasons >= 2022) & (seasons < test_s))[0]
        te_idx = np.where(seasons == test_s)[0]
        sel = min(grid, key=lambda c: float(evals[c]["ml_br"][tr_idx].mean()))
        te_cand = {k: v[te_idx] for k, v in evals[sel].items()}
        te_base = {k: v[te_idx] for k, v in prod_ev.items()}
        te_dates = [dates[i] for i in te_idx]
        folds.append(
            {
                "test_season": test_s,
                "n_test": len(te_idx),
                "selected": _cfg_str(sel),
                "delta_vs_prod": summarize_pure_eval(te_cand, te_base, te_dates, np.ones(len(te_idx), dtype=bool))["delta_vs_prod"],
            }
        )
        cand_parts.append(te_cand)
        base_parts.append(te_base)
        oos_dates.extend(te_dates)
        oos_b2b.append((buf["hb"][te_idx] > 0.5) | (buf["ab"][te_idx] > 0.5))

    pc = {k: np.concatenate([p[k] for p in cand_parts]) for k in cand_parts[0]}
    pb = {k: np.concatenate([p[k] for p in base_parts]) for k in base_parts[0]}
    b2b_m = np.concatenate(oos_b2b)
    return {
        "folds": folds,
        "pooled_oos_2023_2026": summarize_pure_eval(pc, pb, oos_dates, np.ones(len(oos_dates), dtype=bool)),
        "pooled_oos_b2b_only": summarize_pure_eval(pc, pb, oos_dates, b2b_m),
    }


# -------------------------------------------------------------------------------------- audits & diagnostics
def run_empirical_goalie_audit(
    pure_rows: list[dict[str, Any]],
    pure_prod_ev: dict[str, np.ndarray],
    gf_lag1: dict[tuple[int, str, str], dict[str, Any]],
) -> dict[str, Any]:
    """Empirical 2021..2026 audit of backup rates, goals allowed, and excess GA/win-rate by goalie regime."""
    eh, ea = expected_nhl_final_team_goals_vec(pure_prod_ev["lh"], pure_prod_ev["la"])
    ph, _, _, _ = nhl_exact_probs_vec(pure_prod_ev["lh"], pure_prod_ev["la"], -1.5, 6.0)

    team_games: list[dict[str, Any]] = []
    for i, r in enumerate(pure_rows):
        s_num, d8 = r["season"], r["date"]
        ah, aa = float(r["ah"]), float(r["aa"])
        y_h = 1.0 if ah > aa else 0.0
        for side, tm, ga, exp_ga, y_w, pw in (
            ("h", r["home_team"], aa, float(ea[i]), y_h, float(ph[i])),
            ("a", r["away_team"], ah, float(eh[i]), 1.0 - y_h, 1.0 - float(ph[i])),
        ):
            gf = gf_lag1.get((s_num, d8, tm))
            if not gf:
                continue
            team_games.append(
                {
                    "season": s_num,
                    "date": d8,
                    "team": tm,
                    "ga": ga,
                    "excess_ga": ga - exp_ga,
                    "win_minus_p": y_w - pw,
                    **gf,
                }
            )

    def _agg_subset(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        baks = [x["actual_is_backup"] for x in sub if x["actual_is_backup"] is not None]
        return {
            "n": len(sub),
            "p_backup": round(float(np.mean(baks)), 4) if baks else None,
            "mean_ga": round(float(np.mean([x["ga"] for x in sub])), 4),
            "mean_excess_ga": round(float(np.mean([x["excess_ga"] for x in sub])), 4),
            "win_minus_prod_p_pp": round(100.0 * float(np.mean([x["win_minus_p"] for x in sub])), 2),
        }

    elig = [x for x in team_games if x["team_prior_starts"] >= 4 and x["g1_missed_games"] < 4]
    by_regime = {
        "non_b2b_normal": _agg_subset([x for x in elig if x["team_b2b"] == 0 and x["team_plays_tomorrow"] == 0]),
        "non_b2b_plays_tomorrow": _agg_subset([x for x in elig if x["team_b2b"] == 0 and x["team_plays_tomorrow"] == 1]),
        "b2b_all": _agg_subset([x for x in elig if x["team_b2b"] == 1]),
        "b2b_g1_started_yday": _agg_subset(
            [x for x in elig if x["team_b2b"] == 1 and x["d1_known"] == 1 and x["g1_started_last_known"] == 1]
        ),
        "b2b_backup_started_yday": _agg_subset(
            [x for x in elig if x["team_b2b"] == 1 and x["d1_known"] == 1 and x["g1_started_last_known"] == 0]
        ),
        "non_b2b_consec_ge3": _agg_subset([x for x in elig if x["team_b2b"] == 0 and x["g1_consec_starts"] >= 3]),
        "non_b2b_starts7d_ge3": _agg_subset([x for x in elig if x["team_b2b"] == 0 and x["g1_starts_7d"] >= 3]),
    }

    by_g1_consec_nonb2b = {
        k: _agg_subset(
            [
                x
                for x in elig
                if x["team_b2b"] == 0 and ((x["g1_consec_starts"] >= 5) if k == "5+" else (x["g1_consec_starts"] == int(k)))
            ]
        )
        for k in ("0", "1", "2", "3", "4", "5+")
    }
    by_g1_starts7d_nonb2b = {
        k: _agg_subset(
            [
                x
                for x in elig
                if x["team_b2b"] == 0 and ((x["g1_starts_7d"] >= 4) if k == "4+" else (x["g1_starts_7d"] == int(k)))
            ]
        )
        for k in ("0", "1", "2", "3", "4+")
    }

    # Actual starter outcome splits (when #1 is healthy)
    by_actual_role = {
        "actual_starter_g1": _agg_subset([x for x in elig if x["actual_is_backup"] == 0]),
        "actual_backup_not_g1": _agg_subset([x for x in elig if x["actual_is_backup"] == 1]),
    }
    elig_all_roles = [x for x in team_games if x["team_prior_starts"] >= 4]
    by_actual_rest = {
        k: _agg_subset(
            [
                x
                for x in elig_all_roles
                if x["actual_g_rest_days"] is not None
                and ((x["actual_g_rest_days"] >= 3) if k == "3+" else (x["actual_g_rest_days"] == int(k)))
            ]
        )
        for k in ("0", "1", "2", "3+")
    }
    by_actual_consec = {
        k: _agg_subset(
            [
                x
                for x in elig_all_roles
                if ((x["actual_g_consec_starts"] >= 5) if k == "5+" else (x["actual_g_consec_starts"] == int(k)))
            ]
        )
        for k in ("0", "1", "2", "3", "4", "5+")
    }
    by_actual_starts7d = {
        k: _agg_subset(
            [
                x
                for x in elig_all_roles
                if ((x["actual_g_starts_7d"] >= 4) if k == "4+" else (x["actual_g_starts_7d"] == int(k)))
            ]
        )
        for k in ("0", "1", "2", "3", "4+")
    }

    elig_g1_only = [x for x in elig if x["actual_is_backup"] == 0]
    by_actual_g1_rest = {
        k: _agg_subset(
            [
                x
                for x in elig_g1_only
                if x["actual_g_rest_days"] is not None
                and ((x["actual_g_rest_days"] >= 3) if k == "3+" else (x["actual_g_rest_days"] == int(k)))
            ]
        )
        for k in ("0", "1", "2", "3+")
    }
    by_actual_g1_consec = {
        k: _agg_subset(
            [
                x
                for x in elig_g1_only
                if ((x["actual_g_consec_starts"] >= 5) if k == "5+" else (x["actual_g_consec_starts"] == int(k)))
            ]
        )
        for k in ("0", "1", "2", "3", "4", "5+")
    }
    by_actual_g1_starts7d = {
        k: _agg_subset(
            [
                x
                for x in elig_g1_only
                if ((x["actual_g_starts_7d"] >= 4) if k == "4+" else (x["actual_g_starts_7d"] == int(k)))
            ]
        )
        for k in ("0", "1", "2", "3", "4+")
    }

    return {
        "n_team_games_2021_2026": len(team_games),
        "n_eligible_healthy_g1": len(elig),
        "causal_regime_splits": by_regime,
        "non_b2b_by_g1_consec_starts": by_g1_consec_nonb2b,
        "non_b2b_by_g1_starts_7d": by_g1_starts7d_nonb2b,
        "actual_starter_vs_backup": by_actual_role,
        "actual_starter_by_rest_days": by_actual_rest,
        "actual_starter_by_consec_starts": by_actual_consec,
        "actual_starter_by_starts_7d": by_actual_starts7d,
        "actual_g1_by_rest_days": by_actual_g1_rest,
        "actual_g1_by_consec_starts": by_actual_g1_consec,
        "actual_g1_by_starts_7d": by_actual_g1_starts7d,
    }


def run_an_opener_timing_diagnostic(an_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Test whether Action Network book 30 openers predates yesterday's (D-1) starting goalie outcome.
    If close - open moves significantly against B2B teams where #1 started yesterday (vs backup started yesterday),
    book 30 opened BEFORE D-1 games settled, making lag=2 the leak-free opener-CLV test.
    """
    b2b_entries: list[dict[str, Any]] = []
    for r in an_rows:
        if r["mho"] is None or r["mhc"] is None:
            continue
        tot_move = (r["true_ct"] - r["true_ot"]) if (r["true_ct"] is not None and r["true_ot"] is not None) else None
        for is_home, b2b_flag, gf in ((True, r["hb"], r["h_gf"]), (False, r["ab"], r["a_gf"])):
            if not b2b_flag or not gf or gf["team_prior_starts"] < 4 or gf["g1_missed_games"] >= 4 or gf["d1_known"] != 1:
                continue
            open_p = float(r["mho"]) if is_home else (100.0 - float(r["mho"]))
            close_p = float(r["mhc"]) if is_home else (100.0 - float(r["mhc"]))
            b2b_entries.append(
                {
                    "date": r["date"],
                    "g1_yday": int(gf["g1_started_last_known"]),
                    "ml_move_pp": close_p - open_p,
                    "tot_move": tot_move,
                }
            )

    def _grp_stats(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        ds = [x["date"] for x in sub]
        groups, picks = _make_day_boot(ds, n_boot=B_BOOT, seed=SEED)
        ml_v = np.array([x["ml_move_pp"] for x in sub], dtype=np.float64)
        ones = np.ones(len(sub), dtype=np.float64)
        tm_v = np.array([x["tot_move"] if x["tot_move"] is not None else 0.0 for x in sub], dtype=np.float64)
        tm_m = np.array([1.0 if x["tot_move"] is not None else 0.0 for x in sub], dtype=np.float64)
        return {
            "n": len(sub),
            "ml_close_minus_open_pp": _boot_mean(ml_v, ones, groups, picks),
            "tot_close_minus_open_g": _boot_mean(tm_v, tm_m, groups, picks),
        }

    g1_y = [x for x in b2b_entries if x["g1_yday"] == 1]
    bak_y = [x for x in b2b_entries if x["g1_yday"] == 0]
    s_g1 = _grp_stats(g1_y)
    s_bak = _grp_stats(bak_y)

    # Paired day-clustered diff (bak_yday - g1_yday) over all B2B dates
    diff_ml = None
    diff_tot = None
    if g1_y and bak_y:
        all_ds = [x["date"] for x in b2b_entries]
        groups, picks = _make_day_boot(all_ds, n_boot=B_BOOT, seed=SEED)
        is_bak = np.array([x["g1_yday"] == 0 for x in b2b_entries], dtype=np.float64)
        is_g1 = 1.0 - is_bak
        ml_v = np.array([x["ml_move_pp"] for x in b2b_entries], dtype=np.float64)
        tm_v = np.array([x["tot_move"] if x["tot_move"] is not None else 0.0 for x in b2b_entries], dtype=np.float64)
        tm_m = np.array([1.0 if x["tot_move"] is not None else 0.0 for x in b2b_entries], dtype=np.float64)
        diff_ml = _boot_diff(ml_v, is_bak, ml_v, is_g1, groups, picks)
        diff_tot = _boot_diff(tm_v, is_bak * tm_m, tm_v, is_g1 * tm_m, groups, picks)

    predates = bool(
        (diff_ml and diff_ml.get("significant") and (diff_ml.get("delta") or 0.0) > 0.0)
        or (
            s_g1.get("ml_close_minus_open_pp", {}).get("ci_95")
            and s_g1["ml_close_minus_open_pp"]["ci_95"][1] < 0.0
        )
    )
    return {
        "n_b2b_team_games_d1_known": len(b2b_entries),
        "b2b_g1_started_yday": s_g1,
        "b2b_backup_started_yday": s_bak,
        "diff_bak_yday_minus_g1_yday_ml_pp": diff_ml,
        "diff_bak_yday_minus_g1_yday_tot_g": diff_tot,
        "an_opener_predates_d1": predates,
    }


# -------------------------------------------------------------------------------------- parity & gate
def verify_parity(
    an_rows: list[dict[str, Any]],
    an_buf: dict[str, Any],
    parity_days: list[dict[str, Any]],
    df_home: pl.DataFrame,
    sit_df: pl.DataFrame,
    an_lookup: dict[tuple[str, str, str], dict[str, Any]],
    inj_lag1: dict[tuple[int, str, str], float],
) -> dict[str, Any]:
    """Verify 0.000000 parity vs live stats_nhl, engine.fair_line, scalar Poisson+OT/EN, and Track 3 harness."""
    # 1. Vectorized Poisson+OT/EN vs scalar nhl_exact_probs & expected_nhl_final_goals
    prod_ev = evaluate_an_config_vec(an_buf, *PROD_ANCHOR)
    sample_idx = np.linspace(0, an_buf["n"] - 1, min(500, an_buf["n"]), dtype=int)
    lh_s = prod_ev["lh0"][sample_idx]
    la_s = prod_ev["la0"][sample_idx]
    ft_vec = expected_nhl_final_goals_vec(lh_s, la_s)
    ml_v, pl_v, ov_v, un_v = nhl_exact_probs_vec(lh_s, la_s, -1.5, 6.5)
    max_ft_diff = max(abs(float(ft_vec[k]) - expected_nhl_final_goals(float(lh_s[k]), float(la_s[k]))) for k in range(len(sample_idx)))
    max_prob_diff = 0.0
    for k in range(len(sample_idx)):
        sm, sp, so, su = nhl_exact_probs(float(lh_s[k]), float(la_s[k]), -1.5, 6.5)
        max_prob_diff = max(
            max_prob_diff,
            abs(float(ml_v[k]) - sm),
            abs(float(pl_v[k]) - sp),
            abs(float(ov_v[k]) - so),
            abs(float(un_v[k]) - su),
        )

    # 2. Live calculate_nhl_fair_line parity across sample days
    max_lam_live = 0.0
    max_ft_live = 0.0
    for i in sample_idx[:150]:
        r = an_rows[int(i)]
        fair = calculate_nhl_fair_line(
            {"team": r["home_team"], "off_metric": r["ho_raw"], "def_metric": r["hd_raw"], "rest_days": 0 if r["hb"] else 1},
            {"team": r["away_team"], "off_metric": r["ao_raw"], "def_metric": r["ad_raw"], "rest_days": 0 if r["ab"] else 1},
            home_injury_impact=r["hi"],
            away_injury_impact=r["ai"],
            league_avg_goals=r["lg"],
        )
        max_lam_live = max(
            max_lam_live,
            abs(float(prod_ev["lh0"][i]) - fair.components["lambda_home"]),
            abs(float(prod_ev["la0"][i]) - fair.components["lambda_away"]),
        )
        max_ft_live = max(max_ft_live, abs(float(prod_ev["ft"][i]) - float(fair.fair_total or 0.0)))

    # 3. Track 3 harness array parity (against eval_nhl_preseason_prior_oos.eval_track3_situational_b13107b_composition)
    day_records_23, _ = build_daily_states(df_home.filter(pl.col("season") >= 2023), lag_days=1, compute_full_sos=False)
    box: dict[str, Any] = {}
    eval_track3_situational_b13107b_composition(day_records_23, an_lookup, inj_lag1, arrays_out=box)
    ref = box["production"]
    assert len(ref["dates"]) == an_buf["n"], f"len mismatch: {len(ref['dates'])} vs {an_buf['n']}"
    track3_diffs = {
        k: round(float(np.abs(ref[k] - prod_ev[k]).max()), 9)
        for k in ("pure_br", "pure_ll", "mae_cm", "mae_true_ct", "mae_final", "ml_clv", "ml_pnl", "ml_br", "pl_clv", "pl_pnl", "pl_br", "tot_clv", "tot_pnl", "tot_br")
    }
    max_track3_diff = max(track3_diffs.values())

    # 4. Live compute_nhl_team_ratings parity check on 4 sampled 2024 days (gp==0, early, mid, late)
    _ = sit_df
    max_sit_off = 0.0
    max_sit_def = 0.0
    n_sit_checked = 0
    if parity_days:
        idxs = [0, min(12, len(parity_days) - 1), min(60, len(parity_days) - 1), len(parity_days) - 1]
        for idx in idxs:
            pd = parity_days[idx]
            cur_sm = pd["cur_sm"]
            prev_sm = pd["prev_sm_2023"]
            cur_mp = {
                t: {
                    "gp": float(gp),
                    "ice_hrs": float(ice),
                    "gf60": gf / ice,
                    "ga60": ga / ice,
                    "xgf60": xgf / ice,
                    "xga60": xga / ice,
                    "sf60": 29.5,
                    "sa60": 29.5,
                    "xg_pct": 0.50,
                    "sits": cur_sm.get(t),
                }
                for t, (gp, ice, gf, ga, xgf, xga) in pd["cur_agg"].items()
                if gp > 0 and ice > 0.0
            }
            prev_mp = {
                t: {
                    "gp": 82.0,
                    "ice_hrs": sum(st[k]["ice"] for k in NHL_SITUATIONS) / 3600.0,
                    "gf60": sum(st[k]["gf"] for k in NHL_SITUATIONS) / (sum(st[k]["ice"] for k in NHL_SITUATIONS) / 3600.0),
                    "ga60": sum(st[k]["ga"] for k in NHL_SITUATIONS) / (sum(st[k]["ice"] for k in NHL_SITUATIONS) / 3600.0),
                    "xgf60": sum(st[k]["xgf"] for k in NHL_SITUATIONS) / (sum(st[k]["ice"] for k in NHL_SITUATIONS) / 3600.0),
                    "xga60": sum(st[k]["xga"] for k in NHL_SITUATIONS) / (sum(st[k]["ice"] for k in NHL_SITUATIONS) / 3600.0),
                    "sf60": 29.5,
                    "sa60": 29.5,
                    "xg_pct": 0.50,
                    "sits": st,
                }
                for t, st in prev_sm.items()
            }
            prod_rows = stats_nhl.compute_nhl_team_ratings(cur_mp=cur_mp, prev_mp=prev_mp, xg_w=settings.nhl_xg_weight)
            prod_map = {r["team"]: (r["off_metric"], r["def_metric"]) for r in prod_rows}
            for t, (eo, ed) in pd["ratings"].items():
                if t in prod_map:
                    max_sit_off = max(max_sit_off, abs(eo - prod_map[t][0]))
                    max_sit_def = max(max_sit_def, abs(ed - prod_map[t][1]))
                    n_sit_checked += 1

    assert max_ft_diff < 1e-12 and max_prob_diff < 1e-12, (max_ft_diff, max_prob_diff)
    assert max_lam_live == 0.0 and max_ft_live == 0.0, (max_lam_live, max_ft_live)
    assert max_track3_diff == 0.0, track3_diffs
    assert max_sit_off == 0.0 and max_sit_def == 0.0, (max_sit_off, max_sit_def)

    return {
        "vec_vs_scalar_expected_goals_max_diff": max_ft_diff,
        "vec_vs_scalar_probs_max_diff": max_prob_diff,
        "prod_anchor_vs_calculate_nhl_fair_line_lambda_diff": max_lam_live,
        "prod_anchor_vs_calculate_nhl_fair_line_total_diff": max_ft_live,
        "prod_anchor_vs_track3_harness_max_diff": max_track3_diff,
        "live_compute_nhl_team_ratings_off_max_diff": max_sit_off,
        "live_compute_nhl_team_ratings_def_max_diff": max_sit_def,
        "n_situational_team_days_checked": n_sit_checked,
        "track3_array_diffs": track3_diffs,
    }


def evaluate_gate(
    *,
    an_opener_predates_d1: bool,
    primary_lag1: dict[str, Any],
    primary_lag2: dict[str, Any],
    bak_only_lag1: dict[str, Any],
    bak_only_lag2: dict[str, Any],
    fat_only_lag1: dict[str, Any],
    fat_only_lag2: dict[str, Any],
    parity: dict[str, Any],
) -> dict[str, Any]:
    """Programmatic promotion gate enforcing zero-leakage CLV significance, non-degradation, and component guard."""
    leak_free_run = primary_lag2 if an_opener_predates_d1 else primary_lag1
    pooled = leak_free_run["pooled_oos_2025_2026"]
    d = pooled["delta_vs_prod"]

    clv_markets = ("ml_clv_pp", "pl_clv_pp", "tot_clv_pp", "side_clv_pp")
    sig_pos_clv = [m for m in clv_markets if d[m]["significant"] and (d[m]["delta"] or 0.0) > 0.0]
    sig_neg_clv = [m for m in clv_markets if d[m]["significant"] and (d[m]["delta"] or 0.0) < 0.0]

    seasons_non_neg = []
    for m in sig_pos_clv:
        if all((f["test_vs_prod"]["delta_vs_prod"][m]["delta"] or -1.0) >= 0.0 for f in leak_free_run["folds"]):
            seasons_non_neg.append(m)

    worse_outcomes = [
        m
        for m in ("mae_vs_final_total", "mae_vs_final_margin")
        if d[m]["significant"] and (d[m]["delta"] or 0.0) > 0.0
    ]
    worse_brier = [
        m
        for m in ("pure_ml_brier", "pure_ml_log_loss", "ml_brier", "pl_brier", "tot_brier")
        if d[m]["significant"] and (d[m]["delta"] or 0.0) > 0.0
    ]

    # Component guard: neither active component may significantly degrade outcomes/Brier alone
    def _comp_worse(run_obj: dict[str, Any]) -> list[str]:
        cd = run_obj["pooled_oos_2025_2026"]["delta_vs_prod"]
        return [
            m
            for m in ("mae_vs_final_total", "mae_vs_final_margin", "pure_ml_brier", "ml_brier", "pl_brier", "tot_brier")
            if cd[m]["significant"] and (cd[m]["delta"] or 0.0) > 0.0
        ]

    bak_run = bak_only_lag2 if an_opener_predates_d1 else bak_only_lag1
    fat_run = fat_only_lag2 if an_opener_predates_d1 else fat_only_lag1
    comp_bak_worse = _comp_worse(bak_run)
    comp_fat_worse = _comp_worse(fat_run)
    sel_tuples = [f["selected_tuple"] for f in leak_free_run["folds"]]
    uses_bak = any(t[0] == "split_012" or t[1] > 0.0 for t in sel_tuples)
    uses_fat = any(t[2] > 0.0 for t in sel_tuples)
    comp_guard_ok = not (uses_bak and comp_bak_worse) and not (uses_fat and comp_fat_worse)

    parity_ok = parity["prod_anchor_vs_track3_harness_max_diff"] == 0.0

    # Also check lag1 CLV if an_opener_predates_d1 was False (lag2 also required for lag1 runs)
    lag2_also_ok = True
    if not an_opener_predates_d1 and seasons_non_neg:
        d2 = primary_lag2["pooled_oos_2025_2026"]["delta_vs_prod"]
        lag2_also_ok = any(d2[m]["significant"] and (d2[m]["delta"] or 0.0) > 0.0 for m in seasons_non_neg)

    ship = bool(
        seasons_non_neg
        and not sig_neg_clv
        and not worse_outcomes
        and not worse_brier
        and comp_guard_ok
        and parity_ok
        and lag2_also_ok
    )
    reasons: list[str] = []
    if not sig_pos_clv:
        reasons.append("no significantly positive CLV in leak-free OOS run")
    elif not seasons_non_neg:
        reasons.append("CLV gain negative in at least one test season")
    if sig_neg_clv:
        reasons.append(f"significantly negative CLV: {sig_neg_clv}")
    if worse_outcomes:
        reasons.append(f"significantly worse outcome MAE: {worse_outcomes}")
    if worse_brier:
        reasons.append(f"significantly worse Brier/LL: {worse_brier}")
    if not comp_guard_ok:
        reasons.append(f"component guard triggered (bak={comp_bak_worse}, fat={comp_fat_worse})")
    if not lag2_also_ok:
        reasons.append("CLV gain did not hold at lag_days=2")
    if not parity_ok:
        reasons.append("production parity check failed")

    return {
        "decision": "ship" if ship else "rejected",
        "leak_free_run_used": "lag2" if an_opener_predates_d1 else "lag1",
        "sig_positive_clv_markets": sig_pos_clv,
        "seasons_non_neg_clv_markets": seasons_non_neg,
        "sig_negative_clv_markets": sig_neg_clv,
        "worse_outcomes": worse_outcomes,
        "worse_brier": worse_brier,
        "component_guard_ok": comp_guard_ok,
        "parity_ok": parity_ok,
        "reasons": reasons or ["all gate conditions met"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    args = parser.parse_args()

    t0 = time.time()
    if not AN_NHL_CACHE.exists():
        raise FileNotFoundError(f"Missing Action Network cache: {AN_NHL_CACHE}")
    if not GOALIE_LOGS_6S_CACHE.exists():
        raise FileNotFoundError(f"Missing 2021-2026 goalie logs cache: {GOALIE_LOGS_6S_CACHE}")

    print("Loading MoneyPuck, Action Network, and NHL goalie/skater caches...")
    df_home = _load_moneypuck_games(min_season=2020)
    sit_df = _load_situational(min_season=2020)
    s_df, g_df_24 = _ensure_nhl_player_gamelogs()
    g_df_6s = pl.read_parquet(GOALIE_LOGS_6S_CACHE)

    an_raw = json.loads(AN_NHL_CACHE.read_text(encoding="utf-8"))
    an_games = an_raw.get("games", an_raw) if isinstance(an_raw, dict) else an_raw
    an_lookup = {
        (str(r["date"]), normalize_team_name("NHL", str(r["home_team"])), normalize_team_name("NHL", str(r["away_team"]))): r
        for r in an_games
    }

    starters, hygiene = load_goalie_starters(g_df_6s)
    sched = build_team_schedule_dates(df_home.filter(pl.col("season") >= 2021))
    print(f"Goalie starters loaded: {hygiene['total_team_games']} team-games ({hygiene['exact_one_starter_pct']}% exact 1 starter)")

    gf_lag1, p_bak_diag1 = build_causal_goalie_features(starters, sched, lag_days=1)
    gf_lag2, p_bak_diag2 = build_causal_goalie_features(starters, sched, lag_days=2)
    print(f"p_backup OOS 2022-26 (lag1): Brier={p_bak_diag1['oos_2022_2026']['logreg_brier']} AUC={p_bak_diag1['oos_2022_2026']['logreg_auc']}")
    print(f"p_backup OOS 2022-26 (lag2): Brier={p_bak_diag2['oos_2022_2026']['logreg_brier']} AUC={p_bak_diag2['oos_2022_2026']['logreg_auc']}")

    inj_lag1, _ = build_causal_nhl_injuries(s_df, g_df_24, lag_days=1)
    inj_lag2, _ = build_causal_nhl_injuries(s_df, g_df_24, lag_days=2)

    print("Building Track A (Action Network 2024..2026) and Track B (MoneyPuck 2021..2026) datasets...")
    an_rows_l1, parity_days = build_track3_rows_and_ratings(
        df_home, sit_df, an_lookup, inj_lag1, gf_lag1, lag_days=1, min_season=2024, require_an=True
    )
    an_rows_l2, _ = build_track3_rows_and_ratings(
        df_home, sit_df, an_lookup, inj_lag2, gf_lag2, lag_days=2, min_season=2024, require_an=True
    )
    an_rows_ni, _ = build_track3_rows_and_ratings(
        df_home, sit_df, an_lookup, {}, gf_lag1, lag_days=1, min_season=2024, require_an=True
    )

    pure_rows_l1, _ = build_track3_rows_and_ratings(
        df_home, sit_df, an_lookup, {}, gf_lag1, lag_days=1, min_season=2021, require_an=False
    )
    pure_rows_l2, _ = build_track3_rows_and_ratings(
        df_home, sit_df, an_lookup, {}, gf_lag2, lag_days=2, min_season=2021, require_an=False
    )

    an_buf_l1 = prepare_an_buffers(an_rows_l1)
    an_buf_l2 = prepare_an_buffers(an_rows_l2)
    an_buf_ni = prepare_an_buffers(an_rows_ni)
    pure_buf_l1 = prepare_pure_buffers(pure_rows_l1)
    pure_buf_l2 = prepare_pure_buffers(pure_rows_l2)

    # Parity verification (must be 0.000000)
    parity = verify_parity(an_rows_l1, an_buf_l1, parity_days, df_home, sit_df, an_lookup, inj_lag1)
    print(f"Parity verified: max Track 3 diff = {parity['prod_anchor_vs_track3_harness_max_diff']}")

    # Audits
    pure_prod_ev_l1 = evaluate_pure_config_vec(pure_buf_l1, *PROD_ANCHOR)
    emp_audit = run_empirical_goalie_audit(pure_rows_l1, pure_prod_ev_l1, gf_lag1)
    opener_timing = run_an_opener_timing_diagnostic(an_rows_l1)
    print(f"AN opener predates D-1: {opener_timing['an_opener_predates_d1']} | diff_bak_minus_g1_ml_pp={opener_timing['diff_bak_yday_minus_g1_yday_ml_pp']}")

    # Pre-registered 156-config grid
    grid = _build_grid()
    arm_full = grid
    arm_bak = [c for c in grid if c[2] == 0.0]
    arm_fat = [c for c in grid if c[0] == "keep_024" and c[1] == 0.0]
    assert len(grid) == 156 and len(arm_bak) == 12 and len(arm_fat) == 13

    print("Evaluating 156-config grid across lag=1, lag=2, and no_injuries...")
    ev_l1 = {cfg: evaluate_an_config_vec(an_buf_l1, *cfg) for cfg in grid}
    ev_l2 = {cfg: evaluate_an_config_vec(an_buf_l2, *cfg) for cfg in grid}
    ev_ni = {cfg: evaluate_an_config_vec(an_buf_ni, *cfg) for cfg in grid}

    track_a = {
        "lag1": {
            "full_candidate_1_min_brier": run_track_a_nested(an_buf_l1, ev_l1, arm_full, "min_combined_brier", with_subgroups=True),
            "full_candidate_1_max_clv": run_track_a_nested(an_buf_l1, ev_l1, arm_full, "max_clv_brier_guard"),
            "backup_prob_only_min_brier": run_track_a_nested(an_buf_l1, ev_l1, arm_bak, "min_combined_brier"),
            "goalie_fatigue_only_min_brier": run_track_a_nested(an_buf_l1, ev_l1, arm_fat, "min_combined_brier"),
        },
        "lag2": {
            "full_candidate_1_min_brier": run_track_a_nested(an_buf_l2, ev_l2, arm_full, "min_combined_brier", with_subgroups=True),
            "full_candidate_1_max_clv": run_track_a_nested(an_buf_l2, ev_l2, arm_full, "max_clv_brier_guard"),
            "backup_prob_only_min_brier": run_track_a_nested(an_buf_l2, ev_l2, arm_bak, "min_combined_brier"),
            "goalie_fatigue_only_min_brier": run_track_a_nested(an_buf_l2, ev_l2, arm_fat, "min_combined_brier"),
        },
        "no_injuries": {
            "full_candidate_1_min_brier": run_track_a_nested(an_buf_ni, ev_ni, arm_full, "min_combined_brier"),
        },
    }

    print("Evaluating Track B (6-season MoneyPuck + NHL API pure-model)...")
    track_b = {
        "lag1": run_track_b_nested(pure_buf_l1, grid),
        "lag2": run_track_b_nested(pure_buf_l2, grid),
    }

    # Audit-only diagnostic ablation: causal GSAA/60 backup quality gap
    gsaa_diag_l1_split = evaluate_an_config_vec(an_buf_l1, "split_012", 0.0, 0.0, "streak_ge3", gsaa_diag=True)
    gsaa_diag_l2_split = evaluate_an_config_vec(an_buf_l2, "split_012", 0.0, 0.0, "streak_ge3", gsaa_diag=True)
    m_oos_l1 = an_buf_l1["seasons"] >= 2025
    m_oos_l2 = an_buf_l2["seasons"] >= 2025
    gsaa_diagnostic = {
        "note": "Audit-only diagnostic ablation (not a production candidate): delta_p_bak * causal_GSAA_gap under split_012",
        "lag1_oos_2025_2026": summarize_an_eval(
            {k: v[m_oos_l1] for k, v in gsaa_diag_l1_split.items()},
            {k: v[m_oos_l1] for k, v in ev_l1[PROD_ANCHOR].items()},
            [an_buf_l1["dates"][i] for i in np.where(m_oos_l1)[0]],
            np.ones(int(m_oos_l1.sum()), dtype=bool),
        ),
        "lag2_oos_2025_2026": summarize_an_eval(
            {k: v[m_oos_l2] for k, v in gsaa_diag_l2_split.items()},
            {k: v[m_oos_l2] for k, v in ev_l2[PROD_ANCHOR].items()},
            [an_buf_l2["dates"][i] for i in np.where(m_oos_l2)[0]],
            np.ones(int(m_oos_l2.sum()), dtype=bool),
        ),
    }

    gate_verdict = evaluate_gate(
        an_opener_predates_d1=opener_timing["an_opener_predates_d1"],
        primary_lag1=track_a["lag1"]["full_candidate_1_min_brier"],
        primary_lag2=track_a["lag2"]["full_candidate_1_min_brier"],
        bak_only_lag1=track_a["lag1"]["backup_prob_only_min_brier"],
        bak_only_lag2=track_a["lag2"]["backup_prob_only_min_brier"],
        fat_only_lag1=track_a["lag1"]["goalie_fatigue_only_min_brier"],
        fat_only_lag2=track_a["lag2"]["goalie_fatigue_only_min_brier"],
        parity=parity,
    )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_sec": round(time.time() - t0, 2),
        "bootstrap": {"method": "game_day_block_bootstrap", "B": B_BOOT, "seed": SEED},
        "production_audit": {
            "already_in_production": [
                "nhl_team_goalies (MoneyPuck season-aggregate gsax_per_60, is_starter, games_played, icetime_sec, save_pct)",
                "nhl_game_goalies (fetch_nhl_confirmed_goalies: is_confirmed=1 ONLY when NHL boxscore/landing sets starter=True ~30m pre-puck-drop; 60/60 rows in data/sports_mvp.db have is_confirmed=0)",
                "team B2B (team_stats.rest_days + get_game_rest_days: flat 0.24g unconfirmed / 0.12g skater-only when confirmed)",
                "pos='G' injury lookup against nhl_team_goalies (gp <= 0 zeroed; excluded when is_confirmed=1)",
            ],
            "missing_in_production": [
                "Per-game NHL API goalie game logs (api.nhle.com/stats/rest/en/goalie/summary?isGame=true)",
                "Goalie days of rest (goalie_rest_days)",
                "Consecutive team starts by #1 starter (consec_starts) and recent workload (starts_7d)",
                "Causal backup probability (p_backup on B2B & rotation, splitting starter-first vs backup-first B2B and upcoming B2B Game 1)",
            ],
            "nhl_api_data_hygiene": hygiene,
        },
        "empirical_goalie_audit_2021_2026": emp_audit,
        "p_backup_model_oos": {"lag1": p_bak_diag1, "lag2": p_bak_diag2},
        "an_opener_timing_diagnostic": opener_timing,
        "grid_spec": {
            "n_configs": len(grid),
            "b2b_modes": list(B2B_MODES),
            "beta_bak": list(BETA_BAK_GRID),
            "beta_fat": list(BETA_FAT_GRID),
            "fatigue_defs": list(FATIGUE_DEFS),
            "prod_anchor": _cfg_str(PROD_ANCHOR),
        },
        "track_a_action_network_2024_2026": {
            "n_rows_lag1": an_buf_l1["n"],
            "n_rows_lag2": an_buf_l2["n"],
            "by_season": {str(s): int((an_buf_l1["seasons"] == s).sum()) for s in (2024, 2025, 2026)},
            **track_a,
        },
        "track_b_moneypuck_pure_2021_2026": track_b,
        "audit_only_gsaa_diagnostic": gsaa_diagnostic,
        "production_parity": parity,
        "gate_verdict": gate_verdict,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_clean_json(payload), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({args.out.stat().st_size:,} bytes) in {payload['elapsed_sec']}s")
    print("GATE VERDICT:", json.dumps(gate_verdict, indent=2))


if __name__ == "__main__":
    main()
