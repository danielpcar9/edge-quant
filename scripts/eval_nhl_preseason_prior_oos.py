"""
Chronological OOS evaluation & pre-registered promotion gate for the NHL S-1 preseason prior
(linear ramp LIN40_r90) + removal of the 32-day SOS Ridge blend, against current production (dbf2fd1).

Zero-leakage causal design:
  - Track 1 (MoneyPuck 10 seasons 2017-2026, n~11,466; S-1 priors from 2013..2025):
      * Exact iceTime-weighted per-60 season stats (matching MoneyPuck teams.csv), strictly <= D - lag_days.
      * Baseline B0_exact = HEAD dbf2fd1 (no S-1 prior; silent S-1 fallback when <20 teams played;
        0.65 * MP + 0.35 * 32d regulation-only SOS Ridge alpha=8.0 with 1.5x <=12d; post-SOS league avg;
        NHL_MARGIN_SKILL_SCALE=2.0, NHL_REG_SCALE=0.953, NHL_OFF/DEF_SHRINKAGE=0.85/0.80).
      * Candidate LIN40_r90 = strict single-season cur_mp + S-1 prev_mp with linear ramp w_cur = min(1, gp / 40),
        carryover rho = 0.90 toward stabilized league average (w_lg = min(1, cur_tot_gp / 64)), w_sos = 0.0.
      * Includes 4-way decomposition (drop 32d SOS only, league-mean shrink only, keep 32d SOS + S-1, LIN40_r90),
        nested chronological walk-forward (train 2014..S-1 -> test S for S in 2017..2026 by min ML Log-Loss),
        full-season SOS Ridge ablation (alpha=64, w=0.25 with S-1 prior), non-COVID sensitivity (ex 2020-2021),
        and degraded NHL API goals-only fallback (no S-1 vs LIN40_r90).
  - Track 2 (Action Network real market 2024-2026, n~2,984; completed seasons 2024+2025, n~2,570):
      * Strictly pre-open entry (book 30 open, book 15 close), causal NHL skater/goalie injuries (< D),
        production constants held FIXED (k_m=2.0, NHL_REG_SCALE=0.953, pw=0.60, thresholds 3.0/3.0/0.35, guards).
      * Game-day block-bootstrap 95% CIs (B=2,000, seed=42) on CLV (no-vig same-line pp), ROI (real odds),
        Brier, ECE, MAE vs closing margin, MAE vs no-vig closing total, and MAE vs final total.
      * Regime splits (2024+2025 full, ALL 2024-2026, gp<8, gp>=8, gp>=40, post-break 4 Nations/Olympics,
        per-season 2024/2025/2026) and sensitivities (lag_days=2 strict evening-before-open, no_injuries).
  - Pre-registered promotion gate evaluated programmatically; changes ship ONLY if all gate criteria pass.

Outputs:
  validation/nhl_preseason_prior_oos_results.json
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

from config.settings import settings  # noqa: E402
from engine.fair_line import (  # noqa: E402
    NHL_DEF_SHRINKAGE,
    NHL_MARGIN_SKILL_SCALE,
    NHL_OFF_SHRINKAGE,
    NHL_REG_SCALE,
    calculate_nhl_fair_line,
)
from engine.probability import (  # noqa: E402
    OPENING_PRIOR_WEIGHT_BY_SPORT,
    american_to_decimal_profit,
    expected_nhl_final_goals,
    invert_nhl_reg_sum_for_total,
    no_vig_implied_probs,
)
from engine.ridge_ratings import solve_nhl_bayesian_goal_ratings  # noqa: E402
from ingestors.team_names import normalize_team_name  # noqa: E402
from scripts.calibrate_nhl_model import _load_moneypuck_games  # noqa: E402
from scripts.eval_nhl_lambda_dispersion_oos import (  # noqa: E402
    AN_NHL_CACHE,
    _boot_diff,
    _boot_ece,
    _boot_mean,
    _ensure_nhl_player_gamelogs,
    _make_day_boot,
    _valid_vig,
    build_causal_nhl_injuries,
    invert_ml_to_margin,
    nhl_exact_probs,
)

OUT_JSON = _ROOT / "validation" / "nhl_preseason_prior_oos_results.json"

B_BOOT = 2000
SEED = 42

CAND_R = 40.0
CAND_RHO = 0.90
CAND_LG_STAB_GP = 64.0
CAND_W_SOS = 0.0

NESTED_R_GRID: tuple[float, ...] = (15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0)
NESTED_RHO_GRID: tuple[float, ...] = (0.70, 0.80, 0.85, 0.90, 0.95, 1.00)

# Post-international-break windows where 32d SOS sample collapses (4 Nations 2025 & Olympics 2026)
POST_BREAK_WINDOWS: tuple[tuple[str, str], ...] = (
    ("20250222", "20250325"),
    ("20260225", "20260328"),
)


# -------------------------------------------------------------------------------------- rating formulas
def _team_rates_from_agg(
    team_agg: dict[str, tuple[int, float, float, float, float, float]],
    xg_w: float,
    goals_only: bool = False,
) -> tuple[dict[str, tuple[float, float, int]], float, float]:
    """
    Convert iceTime-weighted sums (gp, ice_hrs, gf, ga, xgf, xga) into per-60 rates matching MoneyPuck teams.csv.
    Returns ({team: (off_rate, def_rate, gp)}, lg_gf, xg_ratio).
    """
    if not team_agg:
        return {}, 3.05, 1.0
    tot_ice = sum(v[1] for v in team_agg.values())
    if tot_ice <= 0.0:
        return {}, 3.05, 1.0
    tot_g = sum(0.5 * (v[2] + v[3]) for v in team_agg.values())
    tot_xg = sum(0.5 * (v[4] + v[5]) for v in team_agg.values())
    lg_gf = tot_g / tot_ice
    lg_xg = tot_xg / tot_ice
    xg_ratio = (lg_gf / max(1.5, lg_xg)) if not goals_only else 1.0
    out: dict[str, tuple[float, float, int]] = {}
    for t, (gp, ice, gf, ga, xgf, xga) in team_agg.items():
        if gp <= 0 or ice <= 0.0:
            continue
        gf60 = gf / ice
        ga60 = ga / ice
        if goals_only:
            out[t] = (gf60, ga60, gp)
        else:
            xgf60 = xgf / ice
            xga60 = xga / ice
            off = xg_w * (xgf60 * xg_ratio) + (1.0 - xg_w) * gf60
            def_ = xg_w * (xga60 * xg_ratio) + (1.0 - xg_w) * ga60
            out[t] = (off, def_, gp)
    return out, lg_gf, xg_ratio


def _blend_ratings_for_day(
    cur_agg: dict[str, tuple[int, float, float, float, float, float]],
    prev_rates: dict[str, tuple[float, float, int]],
    prev_lg: float,
    prev_xg_ratio: float,
    sos32: dict[str, tuple[float, float]],
    full_sos: dict[str, tuple[float, float]],
    *,
    mode: str,
    ramp_r: float = CAND_R,
    rho: float = CAND_RHO,
    w_sos32: float = 0.0,
    w_full_sos: float = 0.0,
    hyperbolic: bool = False,
    goals_only: bool = False,
    xg_w: float = 0.50,
) -> tuple[dict[str, tuple[float, float]], float]:
    """
    Compute per-team (off_metric, def_metric) and post-blend league average goals for a given game day.
    Modes:
      - 'baseline_b0_exact': reproduces HEAD dbf2fd1 (silent S-1 fallback when <20 teams; 35% 32d SOS Ridge).
      - 'prior': strict single-season cur_agg + S-1 prev_rates with linear (or hyperbolic) ramp and optional SOS.
      - 'no_prior_goals_only': degraded NHL API baseline (no S-1 prior, goals-only).
    """
    if mode == "baseline_b0_exact":
        use_cur = len(cur_agg) >= 20
        if use_cur:
            cur_rates, cur_lg, _ = _team_rates_from_agg(cur_agg, xg_w=xg_w, goals_only=goals_only)
        else:
            cur_rates, cur_lg = prev_rates, prev_lg
        all_teams = sorted(set(cur_rates.keys()) | set(prev_rates.keys()))
        res: dict[str, tuple[float, float]] = {}
        for t in all_teams:
            if t in cur_rates:
                off, def_, _ = cur_rates[t]
            elif t in prev_rates:
                # Matches stale team_stats SQLite row before team's first game
                off, def_, _ = prev_rates[t]
            else:
                off, def_ = cur_lg, cur_lg
            if w_sos32 > 0.0 and t in sos32:
                so, sd = sos32[t]
                off = (1.0 - w_sos32) * off + w_sos32 * so
                def_ = (1.0 - w_sos32) * def_ + w_sos32 * sd
            res[t] = (round(off, 3), round(def_, 3))
        lg_out = float(np.mean([(o + d) / 2.0 for o, d in res.values()])) if res else 3.05
        return res, lg_out

    if mode == "no_prior_goals_only":
        cur_rates, cur_lg, _ = _team_rates_from_agg(cur_agg, xg_w=0.0, goals_only=True)
        all_teams = sorted(set(cur_rates.keys()) | set(prev_rates.keys()))
        res = {}
        for t in all_teams:
            if t in cur_rates:
                off, def_, _ = cur_rates[t]
            elif t in prev_rates:
                off, def_, _ = prev_rates[t]
            else:
                off, def_ = cur_lg, cur_lg
            res[t] = (round(off, 3), round(def_, 3))
        lg_out = float(np.mean([(o + d) / 2.0 for o, d in res.values()])) if res else 3.05
        return res, lg_out

    # Strict single-season current + S-1 prior mode
    cur_tot_gp = sum(v[0] for v in cur_agg.values())
    cur_tot_ice = sum(v[1] for v in cur_agg.values())
    if cur_tot_ice > 0.0:
        cur_lg_pool = sum(0.5 * (v[2] + v[3]) for v in cur_agg.values()) / cur_tot_ice
        cur_lg_xg = sum(0.5 * (v[4] + v[5]) for v in cur_agg.values()) / cur_tot_ice
        cur_xg_ratio_raw = (cur_lg_pool / max(1.5, cur_lg_xg)) if not goals_only else 1.0
    else:
        cur_lg_pool = prev_lg
        cur_lg_xg = prev_lg
        cur_xg_ratio_raw = prev_xg_ratio

    w_lg = min(1.0, cur_tot_gp / CAND_LG_STAB_GP) if prev_rates else 1.0
    eff_xg_ratio = (w_lg * cur_xg_ratio_raw + (1.0 - w_lg) * prev_xg_ratio) if not goals_only else 1.0
    cur_lg_raw = (
        (xg_w * (cur_lg_xg * eff_xg_ratio) + (1.0 - xg_w) * cur_lg_pool)
        if (cur_tot_ice > 0.0 and not goals_only)
        else cur_lg_pool
    )
    eff_lg = w_lg * cur_lg_raw + (1.0 - w_lg) * prev_lg

    all_teams = sorted(set(cur_agg.keys()) | set(prev_rates.keys()))
    res = {}
    for t in all_teams:
        if t in prev_rates:
            po, pd, _ = prev_rates[t]
            prior_off = eff_lg + rho * (po - prev_lg)
            prior_def = eff_lg + rho * (pd - prev_lg)
        else:
            prior_off = eff_lg
            prior_def = eff_lg

        if t in cur_agg and cur_agg[t][0] > 0 and cur_agg[t][1] > 0.0:
            gp, ice, gf, ga, xgf, xga = cur_agg[t]
            gf60, ga60 = gf / ice, ga / ice
            if goals_only:
                cur_off, cur_def = gf60, ga60
            else:
                cur_off = xg_w * ((xgf / ice) * eff_xg_ratio) + (1.0 - xg_w) * gf60
                cur_def = xg_w * ((xga / ice) * eff_xg_ratio) + (1.0 - xg_w) * ga60
            w_cur = (gp / (gp + ramp_r)) if hyperbolic else min(1.0, gp / ramp_r)
            off = w_cur * cur_off + (1.0 - w_cur) * prior_off
            def_ = w_cur * cur_def + (1.0 - w_cur) * prior_def
        else:
            off, def_ = prior_off, prior_def

        if w_sos32 > 0.0 and t in sos32:
            so, sd = sos32[t]
            off = (1.0 - w_sos32) * off + w_sos32 * so
            def_ = (1.0 - w_sos32) * def_ + w_sos32 * sd
        if w_full_sos > 0.0 and t in full_sos:
            so, sd = full_sos[t]
            off = (1.0 - w_full_sos) * off + w_full_sos * so
            def_ = (1.0 - w_full_sos) * def_ + w_full_sos * sd

        res[t] = (round(off, 3), round(def_, 3))

    lg_out = float(np.mean([(o + d) / 2.0 for o, d in res.values()])) if res else 3.05
    return res, lg_out


def _lambdas_and_fair_total(
    ho_raw: float,
    hd_raw: float,
    ao_raw: float,
    ad_raw: float,
    lg: float,
    h_b2b: int,
    a_b2b: int,
    h_inj: float = 0.0,
    a_inj: float = 0.0,
) -> tuple[float, float, float]:
    """Production calculate_nhl_fair_line lambda/total computation (k_m=2.0, reg_scale=0.953, 0.85/0.80)."""
    ho = lg + NHL_OFF_SHRINKAGE * (ho_raw - lg)
    ao = lg + NHL_OFF_SHRINKAGE * (ao_raw - lg)
    hd = lg + NHL_DEF_SHRINKAGE * (hd_raw - lg)
    ad = lg + NHL_DEF_SHRINKAGE * (ad_raw - lg)
    base_tot = (ho + ad + ao + hd) / 2.0
    base_m = NHL_MARGIN_SKILL_SCALE * (((ho - hd) - (ao - ad)) / 2.0)
    hia = settings.nhl_home_ice_advantage
    hb = settings.nhl_b2b_penalty if h_b2b else 0.0
    ab = settings.nhl_b2b_penalty if a_b2b else 0.0
    exp_h = (base_tot + base_m) / 2.0 + (hia / 2.0) - hb + 0.35 * ab - 0.55 * h_inj + 0.45 * a_inj
    exp_a = (base_tot - base_m) / 2.0 - (hia / 2.0) - ab + 0.35 * hb - 0.55 * a_inj + 0.45 * h_inj
    lh = round(max(1.35, min(5.20, exp_h * NHL_REG_SCALE)), 3)
    la = round(max(1.35, min(5.20, exp_a * NHL_REG_SCALE)), 3)
    ft = round(max(4.5, expected_nhl_final_goals(lh, la)), 2)
    return lh, la, ft


# -------------------------------------------------------------------------------------- causal daily state builder
def build_daily_states(
    df: pl.DataFrame,
    lag_days: int = 1,
    compute_full_sos: bool = False,
) -> tuple[list[dict[str, Any]], dict[int, dict[str, tuple[float, float, int]]]]:
    """
    Build strictly causal daily snapshots across seasons 2013..2026:
      - For every game day D, cur_agg contains ONLY games played on dates <= D - lag_days.
      - sos32 uses 32-day regulation-only matchups <= D - lag_days with 1.5x weight on <=12d (alpha=8.0).
      - Optional full_sos uses full-season regulation-only matchups <= D - lag_days (alpha=64.0) with S-1 prior.
    Returns (day_records, season_final_rates_mp).
    """
    xg_w = settings.nhl_xg_weight
    day_records: list[dict[str, Any]] = []
    season_final_mp: dict[int, tuple[dict[str, tuple[float, float, int]], float, float]] = {}
    season_final_go: dict[int, tuple[dict[str, tuple[float, float, int]], float, float]] = {}

    for season_key, sdf in df.group_by("season", maintain_order=True):
        s_num = int(season_key[0]) if isinstance(season_key, tuple) else int(season_key)
        by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in sdf.iter_rows(named=True):
            by_date[str(r["gameDate"])].append(r)

        prev_mp_rates, prev_mp_lg, prev_mp_xgr = season_final_mp.get(s_num - 1, ({}, 3.05, 1.0))
        prev_go_rates, prev_go_lg, prev_go_xgr = season_final_go.get(s_num - 1, ({}, 3.05, 1.0))

        # History stored as list of (date, ice_hrs, gf, ga, xgf, xga)
        team_hist: dict[str, list[tuple[date, float, float, float, float, float]]] = defaultdict(list)
        last_date: dict[str, date] = {}
        all_matchups: list[tuple[date, str, str, float, float]] = []

        for d8 in sorted(by_date.keys()):
            gdt = datetime.strptime(d8, "%Y%m%d").date()
            cutoff = gdt - timedelta(days=lag_days)

            cur_agg: dict[str, tuple[int, float, float, float, float, float]] = {}
            for t, hlist in team_hist.items():
                sub = [x for x in hlist if x[0] <= cutoff]
                if sub:
                    cur_agg[t] = (
                        len(sub),
                        sum(x[1] for x in sub),
                        sum(x[2] for x in sub),
                        sum(x[3] for x in sub),
                        sum(x[4] for x in sub),
                        sum(x[5] for x in sub),
                    )

            sos32: dict[str, tuple[float, float]] = {}
            full_sos: dict[str, tuple[float, float]] = {}
            if s_num >= 2014:
                cutoff_32 = cutoff - timedelta(days=31)
                cutoff_12 = cutoff - timedelta(days=11)
                win32 = [
                    {
                        "home_team": m[1],
                        "away_team": m[2],
                        "home_goals": m[3],
                        "away_goals": m[4],
                        "weight": 1.5 if m[0] >= cutoff_12 else 1.0,
                    }
                    for m in all_matchups
                    if cutoff_32 <= m[0] <= cutoff
                ]
                if len(win32) >= 15:
                    sos32 = solve_nhl_bayesian_goal_ratings(win32, alpha=8.0)

                if compute_full_sos:
                    win_full = [
                        {
                            "home_team": m[1],
                            "away_team": m[2],
                            "home_goals": m[3],
                            "away_goals": m[4],
                            "weight": 1.0,
                        }
                        for m in all_matchups
                        if m[0] <= cutoff
                    ]
                    if len(win_full) >= 15:
                        full_sos = solve_nhl_bayesian_goal_ratings(win_full, alpha=64.0)

            games_today: list[dict[str, Any]] = []
            for r in by_date[d8]:
                ht = normalize_team_name("NHL", str(r["playerTeam"]))
                at = normalize_team_name("NHL", str(r["opposingTeam"]))
                if not ht or not at:
                    continue
                h_gp = cur_agg[ht][0] if ht in cur_agg else 0
                a_gp = cur_agg[at][0] if at in cur_agg else 0
                h_b2b = 1 if (ht in last_date and (gdt - last_date[ht]).days == 1) else 0
                a_b2b = 1 if (at in last_date and (gdt - last_date[at]).days == 1) else 0
                games_today.append(
                    {
                        "home_team": ht,
                        "away_team": at,
                        "h_gp": h_gp,
                        "a_gp": a_gp,
                        "min_gp": min(h_gp, a_gp),
                        "h_b2b": h_b2b,
                        "a_b2b": a_b2b,
                        "ah": int(round(float(r["goalsFor"]))),
                        "aa": int(round(float(r["goalsAgainst"]))),
                    }
                )

            if s_num >= 2014 and games_today:
                day_records.append(
                    {
                        "season": s_num,
                        "date": d8,
                        "cur_agg": cur_agg,
                        "prev_mp_rates": prev_mp_rates,
                        "prev_mp_lg": prev_mp_lg,
                        "prev_mp_xgr": prev_mp_xgr,
                        "prev_go_rates": prev_go_rates,
                        "prev_go_lg": prev_go_lg,
                        "sos32": sos32,
                        "full_sos": full_sos,
                        "games": games_today,
                    }
                )

            # Update causal history AFTER scoring today's games
            for r in by_date[d8]:
                ht = normalize_team_name("NHL", str(r["playerTeam"]))
                at = normalize_team_name("NHL", str(r["opposingTeam"]))
                if not ht or not at:
                    continue
                ice_hrs = max(0.85, float(r["iceTime"]) / 3600.0)
                gf = float(r["goalsFor"])
                ga = float(r["goalsAgainst"])
                xgf = float(r["flurryScoreVenueAdjustedxGoalsFor"])
                xga = float(r["flurryScoreVenueAdjustedxGoalsAgainst"])
                team_hist[ht].append((gdt, ice_hrs, gf, ga, xgf, xga))
                team_hist[at].append((gdt, ice_hrs, ga, gf, xga, xgf))
                last_date[ht] = gdt
                last_date[at] = gdt
                ice = float(r["iceTime"])
                rh, ra = (float(min(gf, ga)), float(min(gf, ga))) if (ice > 3605.0 and gf != ga) else (gf, ga)
                all_matchups.append((gdt, ht, at, rh, ra))

        # Final end-of-season S rates for S+1 prior
        final_agg = {
            t: (
                len(hlist),
                sum(x[1] for x in hlist),
                sum(x[2] for x in hlist),
                sum(x[3] for x in hlist),
                sum(x[4] for x in hlist),
                sum(x[5] for x in hlist),
            )
            for t, hlist in team_hist.items()
            if hlist
        }
        season_final_mp[s_num] = _team_rates_from_agg(final_agg, xg_w=xg_w, goals_only=False)
        season_final_go[s_num] = _team_rates_from_agg(final_agg, xg_w=0.0, goals_only=True)

    return day_records, {s: v[0] for s, v in season_final_mp.items()}


# -------------------------------------------------------------------------------------- Track 1: MoneyPuck 10-season
def eval_moneypuck_arm(
    day_records: list[dict[str, Any]],
    *,
    min_season: int = 2017,
    mode: str = "prior",
    ramp_r: float = CAND_R,
    rho: float = CAND_RHO,
    w_sos32: float = 0.0,
    w_full_sos: float = 0.0,
    hyperbolic: bool = False,
    goals_only: bool = False,
    season_params: dict[int, tuple[float, float]] | None = None,
    ml_ll_only: bool = False,
) -> dict[str, Any]:
    """Evaluate a pure-model arm across MoneyPuck games (no market odds required)."""
    xg_w = settings.nhl_xg_weight
    dates: list[str] = []
    seasons: list[int] = []
    min_gps: list[int] = []
    ml_br: list[float] = []
    ml_ll: list[float] = []
    pl_br: list[float] = []
    tot_mae: list[float] = []
    mgn_mae: list[float] = []

    for dr in day_records:
        s_num = dr["season"]
        if s_num < min_season:
            continue
        r_use, rho_use = season_params[s_num] if season_params is not None else (ramp_r, rho)
        prev_rates = dr["prev_go_rates"] if goals_only else dr["prev_mp_rates"]
        prev_lg = dr["prev_go_lg"] if goals_only else dr["prev_mp_lg"]
        prev_xgr = 1.0 if goals_only else dr["prev_mp_xgr"]
        ratings, lg = _blend_ratings_for_day(
            dr["cur_agg"],
            prev_rates,
            prev_lg,
            prev_xgr,
            dr["sos32"],
            dr["full_sos"],
            mode=mode,
            ramp_r=r_use,
            rho=rho_use,
            w_sos32=w_sos32,
            w_full_sos=w_full_sos,
            hyperbolic=hyperbolic,
            goals_only=goals_only,
            xg_w=xg_w,
        )
        for g in dr["games"]:
            ah, aa = g["ah"], g["aa"]
            if ah == aa:
                continue
            ho, hd = ratings.get(g["home_team"], (lg, lg))
            ao, ad = ratings.get(g["away_team"], (lg, lg))
            ho_s = lg + NHL_OFF_SHRINKAGE * (ho - lg)
            ao_s = lg + NHL_OFF_SHRINKAGE * (ao - lg)
            hd_s = lg + NHL_DEF_SHRINKAGE * (hd - lg)
            ad_s = lg + NHL_DEF_SHRINKAGE * (ad - lg)
            base_tot = (ho_s + ad_s + ao_s + hd_s) / 2.0
            base_m = NHL_MARGIN_SKILL_SCALE * (((ho_s - hd_s) - (ao_s - ad_s)) / 2.0)
            hia = settings.nhl_home_ice_advantage
            hb = settings.nhl_b2b_penalty if g["h_b2b"] else 0.0
            ab = settings.nhl_b2b_penalty if g["a_b2b"] else 0.0
            lh = round(max(1.35, min(5.20, ((base_tot + base_m) / 2.0 + (hia / 2.0) - hb + 0.35 * ab) * NHL_REG_SCALE)), 3)
            la = round(max(1.35, min(5.20, ((base_tot - base_m) / 2.0 - (hia / 2.0) - ab + 0.35 * hb) * NHL_REG_SCALE)), 3)
            ph, ph2, _, _ = nhl_exact_probs(lh, la, -1.5, 6.0)
            y = 1.0 if ah > aa else 0.0
            seasons.append(s_num)
            ml_ll.append(-(y * math.log(max(1e-6, ph)) + (1.0 - y) * math.log(max(1e-6, 1.0 - ph))))
            if ml_ll_only:
                continue
            ft = round(max(4.5, expected_nhl_final_goals(lh, la)), 2)
            _, pa2, _, _ = nhl_exact_probs(la, lh, -1.5, 6.0)
            yh2 = 1.0 if (ah - aa) >= 2 else 0.0
            ya2 = 1.0 if (aa - ah) >= 2 else 0.0

            dates.append(dr["date"])
            min_gps.append(g["min_gp"])
            ml_br.append((ph - y) ** 2)
            pl_br.append(0.5 * ((ph2 - yh2) ** 2 + (pa2 - ya2) ** 2))
            tot_mae.append(abs(ft - float(ah + aa)))
            mgn_mae.append(abs((lh - la) - float(ah - aa)))

    return {
        "dates": dates,
        "seasons": np.array(seasons, dtype=np.int64),
        "min_gp": np.array(min_gps, dtype=np.int64),
        "ml_br": np.array(ml_br, dtype=np.float64),
        "ml_ll": np.array(ml_ll, dtype=np.float64),
        "pl_br": np.array(pl_br, dtype=np.float64),
        "tot_mae": np.array(tot_mae, dtype=np.float64),
        "mgn_mae": np.array(mgn_mae, dtype=np.float64),
    }


def summarize_mp_vs_base(
    cand: dict[str, Any],
    base: dict[str, Any] | None,
    idx_mask: np.ndarray,
) -> dict[str, Any]:
    """Summarize MoneyPuck pure-model arm on boolean mask with game-day block bootstrap."""
    m = idx_mask.astype(np.float64)
    sel_idx = np.where(idx_mask)[0]
    dates = [cand["dates"][i] for i in sel_idx]
    if not dates:
        return {"n": 0}
    groups, picks = _make_day_boot(dates, n_boot=B_BOOT, seed=SEED)
    ones = np.ones(len(dates), dtype=np.float64)

    out: dict[str, Any] = {
        "n": len(dates),
        "n_game_days": len(groups),
        "ml_brier": _boot_mean(cand["ml_br"][sel_idx], ones, groups, picks),
        "ml_log_loss": _boot_mean(cand["ml_ll"][sel_idx], ones, groups, picks),
        "pl_brier": _boot_mean(cand["pl_br"][sel_idx], ones, groups, picks),
        "total_mae": _boot_mean(cand["tot_mae"][sel_idx], ones, groups, picks),
        "margin_mae": _boot_mean(cand["mgn_mae"][sel_idx], ones, groups, picks),
    }
    if base is not None:
        out["delta_vs_base"] = {
            "ml_brier": _boot_diff(cand["ml_br"][sel_idx], ones, base["ml_br"][sel_idx], ones, groups, picks),
            "ml_log_loss": _boot_diff(cand["ml_ll"][sel_idx], ones, base["ml_ll"][sel_idx], ones, groups, picks),
            "pl_brier": _boot_diff(cand["pl_br"][sel_idx], ones, base["pl_br"][sel_idx], ones, groups, picks),
            "total_mae": _boot_diff(cand["tot_mae"][sel_idx], ones, base["tot_mae"][sel_idx], ones, groups, picks),
            "margin_mae": _boot_diff(cand["mgn_mae"][sel_idx], ones, base["mgn_mae"][sel_idx], ones, groups, picks),
        }
        # Per-season win counts on ML Brier
        s_arr = cand["seasons"][sel_idx]
        uniq_s = sorted(int(x) for x in np.unique(s_arr))
        by_s = {}
        wins = 0
        for s in uniq_s:
            sm = s_arr == s
            dc = float(cand["ml_br"][sel_idx][sm].mean() - base["ml_br"][sel_idx][sm].mean())
            if dc < 0.0:
                wins += 1
            by_s[str(s)] = round(dc, 5)
        out["seasons_improved_ml_brier"] = f"{wins}/{len(uniq_s)}"
        out["seasons_improved_count"] = wins
        out["seasons_total_count"] = len(uniq_s)
        out["delta_ml_brier_by_season"] = by_s
    _ = m
    return out


def run_nested_mp_walkforward(day_records: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Strictly nested chronological walk-forward across seasons 2017..2026:
      For each test season S in 2017..2026:
        Evaluate grid (R in NESTED_R_GRID, rho in NESTED_RHO_GRID, w_sos=0) on train = 2014..S-1
        Pick argmin(ML Log-Loss) on train -> freeze -> score strictly OOS on season S.
    """
    # Pre-evaluate every grid point across 2014..2026 once (strictly causal per day)
    grid_evals: dict[tuple[float, float], dict[str, Any]] = {}
    for r_val in NESTED_R_GRID:
        for rho_val in NESTED_RHO_GRID:
            grid_evals[(r_val, rho_val)] = eval_moneypuck_arm(
                day_records, min_season=2014, mode="prior", ramp_r=r_val, rho=rho_val, w_sos32=0.0, ml_ll_only=True
            )

    folds: list[dict[str, Any]] = []
    chosen_by_season: dict[int, tuple[float, float]] = {}
    for test_s in range(2017, 2027):
        best_pair = (CAND_R, CAND_RHO)
        best_ll = 1e9
        for pair, ev in grid_evals.items():
            tr_m = ev["seasons"] < test_s
            ll = float(ev["ml_ll"][tr_m].mean())
            if ll < best_ll:
                best_ll = ll
                best_pair = pair
        chosen_by_season[test_s] = best_pair
        folds.append(
            {
                "test_season": test_s,
                "train_seasons": f"2014..{test_s - 1}",
                "selected_R": best_pair[0],
                "selected_rho": best_pair[1],
                "train_ml_log_loss": round(best_ll, 6),
            }
        )

    nested_arm = eval_moneypuck_arm(day_records, min_season=2017, mode="prior", season_params=chosen_by_season)
    return {"folds": folds, "arm": nested_arm}


# -------------------------------------------------------------------------------------- Track 2: Action Network OOS
def eval_an_arm(
    day_records: list[dict[str, Any]],
    an_lookup: dict[tuple[str, str, str], dict[str, Any]],
    inj_map: dict[tuple[int, str, str], float],
    *,
    apply_injuries: bool = True,
    mode: str = "prior",
    ramp_r: float = CAND_R,
    rho: float = CAND_RHO,
    w_sos32: float = 0.0,
    w_full_sos: float = 0.0,
    hyperbolic: bool = False,
) -> dict[str, Any]:
    """Evaluate an arm on real Action Network open/close markets (2024-2026) with production constants fixed."""
    xg_w = settings.nhl_xg_weight
    pw = float(OPENING_PRIOR_WEIGHT_BY_SPORT["NHL"])  # 0.60 untouched

    records: list[dict[str, Any]] = []
    dropped_pl_mismatch = 0

    for dr in day_records:
        s_num = dr["season"]
        if s_num < 2024:
            continue
        d8 = dr["date"]
        ratings, lg = _blend_ratings_for_day(
            dr["cur_agg"],
            dr["prev_mp_rates"],
            dr["prev_mp_lg"],
            dr["prev_mp_xgr"],
            dr["sos32"],
            dr["full_sos"],
            mode=mode,
            ramp_r=ramp_r,
            rho=rho,
            w_sos32=w_sos32,
            w_full_sos=w_full_sos,
            hyperbolic=hyperbolic,
            xg_w=xg_w,
        )
        for g in dr["games"]:
            ht, at = g["home_team"], g["away_team"]
            an = an_lookup.get((d8, ht, at))
            if not an or an.get("home_score") is None or an.get("away_score") is None or an["home_score"] == an["away_score"]:
                continue
            ho, hd = ratings.get(ht, (lg, lg))
            ao, ad = ratings.get(at, (lg, lg))
            h_inj = inj_map.get((s_num, d8, ht), 0.0) if apply_injuries else 0.0
            a_inj = inj_map.get((s_num, d8, at), 0.0) if apply_injuries else 0.0
            lh0, la0, ft = _lambdas_and_fair_total(ho, hd, ao, ad, lg, g["h_b2b"], g["a_b2b"], h_inj, a_inj)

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
            om_ex = invert_ml_to_margin(mho, ors or 5.85) if mho is not None else None
            cm_ex = invert_ml_to_margin(mhc, crs or 5.85) if mhc is not None else None

            ah, aa = int(an["home_score"]), int(an["away_score"])
            act_tot = float(ah + aa)
            s0 = lh0 + la0

            # Pure model ML probability (before market blend)
            ph_pure, _, _, _ = nhl_exact_probs(lh0, la0, -1.5, 6.0)
            y_home = 1.0 if ah > aa else 0.0

            rec: dict[str, Any] = {
                "season": s_num,
                "date": d8,
                "min_gp": g["min_gp"],
                "raw_m": lh0 - la0,
                "om_ex": om_ex,
                "cm_ex": cm_ex,
                "mae_cm": abs((lh0 - la0) - cm_ex) if cm_ex is not None else 0.0,
                "mae_cm_m": 1.0 if cm_ex is not None else 0.0,
                "pure_br": (ph_pure - y_home) ** 2,
                "pure_ll": -(y_home * math.log(max(1e-6, ph_pure)) + (1.0 - y_home) * math.log(max(1e-6, 1.0 - ph_pure))),
                "mae_close_line": abs(ft - float(tc[0])) if tot_c_ok else 0.0,
                "mae_close_line_m": 1.0 if tot_c_ok else 0.0,
                "mae_true_ct": abs(ft - true_ct) if true_ct is not None else 0.0,
                "mae_true_ct_m": 1.0 if true_ct is not None else 0.0,
                "mae_final": abs(ft - act_tot),
                "mae_final_m": 1.0,
                # Moneyline defaults
                "ml_clv": 0.0, "ml_clv_m": 0.0, "ml_pnl": 0.0, "ml_pnl_m": 0.0,
                "ml_br": 0.0, "ml_ll": 0.0, "ml_m": 0.0, "ml_p": 0.0, "ml_y": 0.0,
                "ml_t_br": 0.0, "ml_t_m": 0.0, "ml_t_p": 0.0, "ml_t_y": 0.0,
                "ml_rlm_proxy": 0.0,
                # Puck line defaults
                "pl_clv": 0.0, "pl_clv_m": 0.0, "pl_pnl": 0.0, "pl_pnl_m": 0.0,
                "pl_br": 0.0, "pl_ll": 0.0, "pl_m": 0.0, "pl_p": 0.0, "pl_y": 0.0,
                "pl_t_br": 0.0, "pl_t_m": 0.0, "pl_t_p": 0.0, "pl_t_y": 0.0,
                "pl_rlm_proxy": 0.0,
                # Totals defaults
                "tot_clv": 0.0, "tot_clv_m": 0.0, "tot_pnl": 0.0, "tot_pnl_m": 0.0,
                "tot_br": 0.0, "tot_m": 0.0, "tot_p": 0.0, "tot_y": 0.0,
            }

            # 1. Moneyline (production linear / 0.165 prior + total reg_sum anchor, pw=0.60)
            if mho is not None:
                om = ((mho - 50.0) / 100.0) / 0.165
                bm = (1.0 - pw) * (lh0 - la0) + pw * om
                lhm, lam = (s0 + bm) / 2.0, (s0 - bm) / 2.0
                if ors is not None and pw > 0.0:
                    sc = ((1.0 - pw) * s0 + pw * ors) / s0
                    lhm *= sc
                    lam *= sc
                lhm, lam = max(1.2, min(5.5, lhm)), max(1.2, min(5.5, lam))
                ph, _, _, _ = nhl_exact_probs(lhm, lam, -1.5, 6.0)
                hp, ap = ph * 100.0, (1.0 - ph) * 100.0
                he, ae = hp - mho, ap - (100.0 - mho)
                vh = he >= ae
                vp = (hp if vh else ap) / 100.0
                vwon = (ah > aa) if vh else (aa > ah)
                y = 1.0 if vwon else 0.0
                rec["ml_br"] = (vp - y) ** 2
                rec["ml_ll"] = -(y * math.log(max(1e-6, vp)) + (1.0 - y) * math.log(max(1e-6, 1.0 - vp)))
                rec["ml_p"], rec["ml_y"], rec["ml_m"] = vp, y, 1.0

                vo = float(mlo[0] if vh else mlo[1])
                vb = american_to_decimal_profit(vo)
                vev = vp * vb - (1.0 - vp)
                if max(he, ae) >= settings.ml_edge_prob_threshold and vev > 0.0:
                    rec["ml_pnl"] = vb if vwon else -1.0
                    rec["ml_pnl_m"] = 1.0
                    rec["ml_t_br"] = (vp - y) ** 2
                    rec["ml_t_p"], rec["ml_t_y"], rec["ml_t_m"] = vp, y, 1.0
                    if mhc is not None:
                        clv = (mhc - mho) if vh else ((100.0 - mhc) - (100.0 - mho))
                        rec["ml_clv"] = clv
                        rec["ml_clv_m"] = 1.0
                        if clv >= 3.5:
                            rec["ml_rlm_proxy"] = 1.0

            # 2. Puck Line (production pw=0.60, no opening_total anchor)
            if pl_o_ok and mho is not None:
                pho = float(no_vig_implied_probs(spo[1], spo[3])[0])
                phc = float(no_vig_implied_probs(spc[1], spc[3])[0]) if pl_c_ok else None
                om = ((mho - 50.0) / 100.0) / 0.165
                bm = (1.0 - pw) * (lh0 - la0) + pw * om
                lhp, lap = max(1.2, min(5.5, (s0 + bm) / 2.0)), max(1.2, min(5.5, (s0 - bm) / 2.0))
                _, ppl, _, _ = nhl_exact_probs(lhp, lap, float(spo[0]), 6.0)
                hc, ac = ppl * 100.0, (1.0 - ppl) * 100.0
                he, ae = hc - pho, ac - (100.0 - pho)
                vh = he >= ae
                vc = (hc if vh else ac) / 100.0
                vl = float(spo[0]) if vh else -float(spo[0])
                vo = float(spo[1]) if vh else float(spo[3])
                vwon = (((ah - aa) if vh else (aa - ah)) + vl) > 0
                y = 1.0 if vwon else 0.0
                rec["pl_br"] = (vc - y) ** 2
                rec["pl_ll"] = -(y * math.log(max(1e-6, vc)) + (1.0 - y) * math.log(max(1e-6, 1.0 - vc)))
                rec["pl_p"], rec["pl_y"], rec["pl_m"] = vc, y, 1.0

                vb = american_to_decimal_profit(vo)
                vev = vc * vb - (1.0 - vc)
                if max(he, ae) >= settings.nhl_puckline_edge_prob_threshold and vev > 0.0:
                    rec["pl_pnl"] = vb if vwon else -1.0
                    rec["pl_pnl_m"] = 1.0
                    rec["pl_t_br"] = (vc - y) ** 2
                    rec["pl_t_p"], rec["pl_t_y"], rec["pl_t_m"] = vc, y, 1.0
                    if pl_c_ok and phc is not None and abs(float(spc[0]) - float(spo[0])) < 1e-6:
                        clv = (phc - pho) if vh else ((100.0 - phc) - (100.0 - pho))
                        rec["pl_clv"] = clv
                        rec["pl_clv_m"] = 1.0
                        if clv >= 3.5:
                            rec["pl_rlm_proxy"] = 1.0

            # 3. Totals
            if tot_o_ok and tovo is not None and ors is not None:
                mt = float(to[0])
                ts = "over" if ft >= mt else "under"
                sc = ((1.0 - pw) * s0 + pw * ors) / s0
                _, _, pov, pun = nhl_exact_probs(lh0 * sc, la0 * sc, -1.5, mt)
                pw_p = pov if ts == "over" else pun
                pl_p = pun if ts == "over" else pov
                vo = float(to[1] if ts == "over" else to[2])
                vb = american_to_decimal_profit(vo)
                vev = pw_p * vb - pl_p
                tadj = (act_tot - mt) if ts == "over" else (mt - act_tot)
                if tadj != 0:
                    np_p = pw_p / max(1e-6, pw_p + pl_p)
                    y = 1.0 if tadj > 0 else 0.0
                    rec["tot_br"] = (np_p - y) ** 2
                    rec["tot_p"], rec["tot_y"], rec["tot_m"] = np_p, y, 1.0
                if abs(ft - mt) >= settings.nhl_total_edge_threshold and vev > 0.0:
                    if tadj != 0:
                        rec["tot_pnl"] = vb if tadj > 0 else -1.0
                        rec["tot_pnl_m"] = 1.0
                    if tot_c_ok and tovc is not None and abs(float(tc[0]) - mt) < 1e-6:
                        rec["tot_clv"] = (tovc - tovo) if ts == "over" else ((100.0 - tovc) - (100.0 - tovo))
                        rec["tot_clv_m"] = 1.0

            records.append(rec)

    # Convert to columnar numpy arrays for fast bootstrap
    n = len(records)
    arr: dict[str, Any] = {
        "n": n,
        "dropped_pl_mismatch": dropped_pl_mismatch,
        "dates": [r["date"] for r in records],
        "seasons": np.array([r["season"] for r in records], dtype=np.int64),
        "min_gp": np.array([r["min_gp"] for r in records], dtype=np.int64),
        "om_ex": np.array([r["om_ex"] if r["om_ex"] is not None else np.nan for r in records], dtype=np.float64),
        "cm_ex": np.array([r["cm_ex"] if r["cm_ex"] is not None else np.nan for r in records], dtype=np.float64),
    }
    num_keys = [k for k in records[0].keys() if k not in ("season", "date", "min_gp", "om_ex", "cm_ex")] if records else []
    for k in num_keys:
        arr[k] = np.array([float(r[k]) for r in records], dtype=np.float64)
    return arr


def summarize_an_vs_base(
    cand: dict[str, Any],
    base: dict[str, Any] | None,
    idx_mask: np.ndarray,
) -> dict[str, Any]:
    """Summarize Action Network arm on a boolean mask with game-day block-bootstrap 95% CIs."""
    sel = np.where(idx_mask)[0]
    dates = [cand["dates"][i] for i in sel]
    if not dates:
        return {"n_games": 0}
    groups, picks = _make_day_boot(dates, n_boot=B_BOOT, seed=SEED)
    ones = np.ones(len(dates), dtype=np.float64)

    def _sub(d: dict[str, Any], key: str) -> np.ndarray:
        return d[key][sel]

    # Dispersion diagnostics vs open & close
    raw_m = _sub(cand, "raw_m")
    om_ex = _sub(cand, "om_ex")
    cm_ex = _sub(cand, "cm_ex")
    ok_o = ~np.isnan(om_ex)
    ok_c = ~np.isnan(cm_ex)
    std_r_open = round(float(raw_m[ok_o].std() / om_ex[ok_o].std()), 4) if ok_o.sum() >= 10 else None
    std_r_close = round(float(raw_m[ok_c].std() / cm_ex[ok_c].std()), 4) if ok_c.sum() >= 10 else None
    corr_close = round(float(np.corrcoef(raw_m[ok_c], cm_ex[ok_c])[0, 1]), 4) if ok_c.sum() >= 10 else None

    res: dict[str, Any] = {
        "n_games": len(dates),
        "n_game_days": len(groups),
        "raw_model": {
            "corr_vs_close_margin": corr_close,
            "std_ratio_vs_open_margin": std_r_open,
            "std_ratio_vs_close_margin": std_r_close,
            "mae_vs_close_margin": _boot_mean(_sub(cand, "mae_cm"), _sub(cand, "mae_cm_m"), groups, picks),
            "pure_ml_brier": _boot_mean(_sub(cand, "pure_br"), ones, groups, picks),
            "pure_ml_log_loss": _boot_mean(_sub(cand, "pure_ll"), ones, groups, picks),
        },
        "puckline": {},
        "moneyline": {},
        "totals": {},
    }
    if base is not None:
        res["raw_model"]["delta_vs_base"] = {
            "mae_vs_close_margin": _boot_diff(
                _sub(cand, "mae_cm"), _sub(cand, "mae_cm_m"), _sub(base, "mae_cm"), _sub(base, "mae_cm_m"), groups, picks
            ),
            "pure_ml_brier": _boot_diff(_sub(cand, "pure_br"), ones, _sub(base, "pure_br"), ones, groups, picks),
            "pure_ml_log_loss": _boot_diff(_sub(cand, "pure_ll"), ones, _sub(base, "pure_ll"), ones, groups, picks),
        }

    for section, prefix in (("puckline", "pl"), ("moneyline", "ml"), ("totals", "tot")):
        sd: dict[str, Any] = {
            "clv_novig_same_line_pp": _boot_mean(_sub(cand, f"{prefix}_clv"), _sub(cand, f"{prefix}_clv_m"), groups, picks, 1.0),
            "roi_real_odds_pct": _boot_mean(_sub(cand, f"{prefix}_pnl"), _sub(cand, f"{prefix}_pnl_m"), groups, picks, 100.0),
            "total_units": round(float((_sub(cand, f"{prefix}_pnl") * _sub(cand, f"{prefix}_pnl_m")).sum()), 2),
            "brier_full_slate": _boot_mean(_sub(cand, f"{prefix}_br"), _sub(cand, f"{prefix}_m"), groups, picks),
        }
        ece_abs, ece_diff = _boot_ece(
            _sub(cand, f"{prefix}_p"), _sub(cand, f"{prefix}_y"), _sub(cand, f"{prefix}_m"),
            groups, picks,
            pb=_sub(base, f"{prefix}_p") if base is not None else None,
            yb=_sub(base, f"{prefix}_y") if base is not None else None,
            mb=_sub(base, f"{prefix}_m") if base is not None else None,
        )
        sd["ece_full_slate_pp"] = ece_abs
        if prefix in ("pl", "ml"):
            sd["brier_triggered"] = _boot_mean(_sub(cand, f"{prefix}_t_br"), _sub(cand, f"{prefix}_t_m"), groups, picks)
            tece_abs, tece_diff = _boot_ece(
                _sub(cand, f"{prefix}_t_p"), _sub(cand, f"{prefix}_t_y"), _sub(cand, f"{prefix}_t_m"),
                groups, picks,
                pb=_sub(base, f"{prefix}_t_p") if base is not None else None,
                yb=_sub(base, f"{prefix}_t_y") if base is not None else None,
                mb=_sub(base, f"{prefix}_t_m") if base is not None else None,
            )
            sd["ece_triggered_pp"] = tece_abs
            sd["rlm_proxy_fav_move_ge35pp_n"] = int(_sub(cand, f"{prefix}_rlm_proxy").sum())
            tm = _sub(cand, f"{prefix}_t_m") > 0.5
            if tm.any():
                pred_pct = round(float(_sub(cand, f"{prefix}_t_p")[tm].mean()) * 100.0, 2)
                act_pct = round(float(_sub(cand, f"{prefix}_t_y")[tm].mean()) * 100.0, 2)
                sd["triggered_pred_win_pct"] = pred_pct
                sd["triggered_actual_win_pct"] = act_pct
                sd["triggered_actual_minus_pred_pp"] = round(act_pct - pred_pct, 2)
        else:
            sd["mae_vs_close_total_line"] = _boot_mean(
                _sub(cand, "mae_close_line"), _sub(cand, "mae_close_line_m"), groups, picks
            )
            sd["mae_vs_novig_close_total"] = _boot_mean(
                _sub(cand, "mae_true_ct"), _sub(cand, "mae_true_ct_m"), groups, picks
            )
            sd["mae_vs_final_total"] = _boot_mean(_sub(cand, "mae_final"), _sub(cand, "mae_final_m"), groups, picks)

        if base is not None:
            deltas: dict[str, Any] = {
                "clv_novig_same_line_pp": _boot_diff(
                    _sub(cand, f"{prefix}_clv"), _sub(cand, f"{prefix}_clv_m"),
                    _sub(base, f"{prefix}_clv"), _sub(base, f"{prefix}_clv_m"), groups, picks, 1.0,
                ),
                "roi_real_odds_pct": _boot_diff(
                    _sub(cand, f"{prefix}_pnl"), _sub(cand, f"{prefix}_pnl_m"),
                    _sub(base, f"{prefix}_pnl"), _sub(base, f"{prefix}_pnl_m"), groups, picks, 100.0,
                ),
                "brier_full_slate": _boot_diff(
                    _sub(cand, f"{prefix}_br"), _sub(cand, f"{prefix}_m"),
                    _sub(base, f"{prefix}_br"), _sub(base, f"{prefix}_m"), groups, picks,
                ),
                "ece_full_slate_pp": ece_diff,
            }
            if prefix in ("pl", "ml"):
                deltas["brier_triggered"] = _boot_diff(
                    _sub(cand, f"{prefix}_t_br"), _sub(cand, f"{prefix}_t_m"),
                    _sub(base, f"{prefix}_t_br"), _sub(base, f"{prefix}_t_m"), groups, picks,
                )
                deltas["ece_triggered_pp"] = tece_diff
            else:
                deltas["mae_vs_close_total_line"] = _boot_diff(
                    _sub(cand, "mae_close_line"), _sub(cand, "mae_close_line_m"),
                    _sub(base, "mae_close_line"), _sub(base, "mae_close_line_m"), groups, picks,
                )
                deltas["mae_vs_novig_close_total"] = _boot_diff(
                    _sub(cand, "mae_true_ct"), _sub(cand, "mae_true_ct_m"),
                    _sub(base, "mae_true_ct"), _sub(base, "mae_true_ct_m"), groups, picks,
                )
                deltas["mae_vs_final_total"] = _boot_diff(
                    _sub(cand, "mae_final"), _sub(cand, "mae_final_m"),
                    _sub(base, "mae_final"), _sub(base, "mae_final_m"), groups, picks,
                )
            sd["delta_vs_base"] = deltas

        res[section] = sd

    return res


def verify_production_parity(day_records: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Verify 1:1 parity against ingestors.stats_nhl.compute_nhl_team_ratings + engine.fair_line.calculate_nhl_fair_line
    across gp==0, gp 1..7, gp 8..39, and gp>=40 days (if implemented in ingestors/stats_nhl.py).
    """
    import ingestors.stats_nhl as stats_nhl

    if not hasattr(stats_nhl, "compute_nhl_team_ratings"):
        return {
            "implemented_in_production": False,
            "max_off_abs_diff": None,
            "max_def_abs_diff": None,
            "max_lambda_abs_diff": None,
        }

    # Pick representative days across all GP regimes in 2024-2025
    s2024 = [dr for dr in day_records if dr["season"] == 2024]
    sample_days = [s2024[0], s2024[3], s2024[12], s2024[45], s2024[100], s2024[-1]] if len(s2024) > 100 else s2024[:5]

    max_off = max_def = max_lam = 0.0
    n_teams = n_games = 0
    xg_w = settings.nhl_xg_weight

    def _to_mp_dict(agg: dict[str, tuple[int, float, float, float, float, float]]) -> dict[str, dict[str, float]]:
        out = {}
        for t, (gp, ice, gf, ga, xgf, xga) in agg.items():
            if gp <= 0 or ice <= 0.0:
                continue
            out[t] = {
                "gp": float(gp),
                "ice_hrs": float(ice),
                "gf60": gf / ice,
                "ga60": ga / ice,
                "xgf60": xgf / ice,
                "xga60": xga / ice,
                "sf60": 29.5,
                "sa60": 29.5,
                "xg_pct": 0.50,
            }
        return out

    def _prev_rates_to_mp_dict(prev_rates: dict[str, tuple[float, float, int]], prev_lg: float) -> dict[str, dict[str, float]]:
        # Construct synthetic prev_mp with exact off/def when xgf60 == gf60 (so xg_ratio == 1.0)
        out = {}
        for t, (po, pd, gp) in prev_rates.items():
            out[t] = {
                "gp": float(gp),
                "ice_hrs": float(gp),
                "gf60": po,
                "ga60": pd,
                "xgf60": po,
                "xga60": pd,
                "sf60": 29.5,
                "sa60": 29.5,
                "xg_pct": 0.50,
            }
        _ = prev_lg
        return out

    for dr in sample_days:
        eval_ratings, eval_lg = _blend_ratings_for_day(
            dr["cur_agg"],
            dr["prev_mp_rates"],
            dr["prev_mp_lg"],
            1.0,  # synthetic prev_mp has xg_ratio == 1.0
            {},
            {},
            mode="prior",
            ramp_r=CAND_R,
            rho=CAND_RHO,
            w_sos32=0.0,
            xg_w=xg_w,
        )
        # Re-evaluate eval_ratings using exact same cur_mp / prev_mp inputs passed to production helper
        cur_mp = _to_mp_dict(dr["cur_agg"])
        prev_mp = _prev_rates_to_mp_dict(dr["prev_mp_rates"], dr["prev_mp_lg"])
        prod_rows = stats_nhl.compute_nhl_team_ratings(cur_mp=cur_mp, prev_mp=prev_mp, xg_w=xg_w)
        prod_map = {r["team"]: (r["off_metric"], r["def_metric"]) for r in prod_rows}
        prod_lg = float(np.mean([(o + d) / 2.0 for o, d in prod_map.values()]))

        # Compare against exact same prev_mp (note prev_lg computed from prev_mp weighted by gp)
        prev_agg_syn = {
            t: (int(v["gp"]), float(v["ice_hrs"]), v["gf60"] * v["ice_hrs"], v["ga60"] * v["ice_hrs"], v["xgf60"] * v["ice_hrs"], v["xga60"] * v["ice_hrs"])
            for t, v in prev_mp.items()
        }
        prev_rates_syn, prev_lg_syn, prev_xgr_syn = _team_rates_from_agg(prev_agg_syn, xg_w=xg_w)
        eval_ratings, eval_lg = _blend_ratings_for_day(
            dr["cur_agg"], prev_rates_syn, prev_lg_syn, prev_xgr_syn, {}, {}, mode="prior", ramp_r=CAND_R, rho=CAND_RHO, w_sos32=0.0, xg_w=xg_w
        )
        for t, (eo, ed) in eval_ratings.items():
            po, pd = prod_map[t]
            max_off = max(max_off, abs(eo - po))
            max_def = max(max_def, abs(ed - pd))
            n_teams += 1

        for g in dr["games"]:
            ht, at = g["home_team"], g["away_team"]
            ho, hd = prod_map[ht]
            ao, ad = prod_map[at]
            fair = calculate_nhl_fair_line(
                {"team": ht, "off_metric": ho, "def_metric": hd, "rest_days": 0 if g["h_b2b"] else 1},
                {"team": at, "off_metric": ao, "def_metric": ad, "rest_days": 0 if g["a_b2b"] else 1},
                league_avg_goals=prod_lg,
            )
            lh, la, _ = _lambdas_and_fair_total(
                eval_ratings[ht][0], eval_ratings[ht][1], eval_ratings[at][0], eval_ratings[at][1], eval_lg, g["h_b2b"], g["a_b2b"]
            )
            max_lam = max(max_lam, abs(lh - fair.components["lambda_home"]), abs(la - fair.components["lambda_away"]))
            n_games += 1

    return {
        "implemented_in_production": True,
        "live_ramp_games": float(getattr(stats_nhl, "NHL_PRESEASON_PRIOR_RAMP_GAMES", -1.0)),
        "live_carryover": float(getattr(stats_nhl, "NHL_PRESEASON_PRIOR_CARRYOVER", -1.0)),
        "live_lg_stabilize_team_games": float(getattr(stats_nhl, "NHL_LEAGUE_AVG_STABILIZE_TEAM_GAMES", -1.0)),
        "live_sos_ridge_weight": float(getattr(stats_nhl, "NHL_SOS_RIDGE_WEIGHT", -1.0)),
        "n_teams_checked": n_teams,
        "n_games_checked": n_games,
        "max_off_abs_diff": round(max_off, 6),
        "max_def_abs_diff": round(max_def, 6),
        "max_lambda_abs_diff": round(max_lam, 6),
    }


def eval_track3_situational_b13107b_composition(
    day_records: list[dict[str, Any]],
    an_lookup: dict[tuple[str, str, str], dict[str, Any]],
    inj_map: dict[tuple[int, str, str], float],
    arrays_out: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Track 3: Evaluate LIN40_r90 + zero 32d SOS directly ON TOP OF HEAD b13107b (d60ef70 situational 5v5 + PP/PK ratings),
    and verify 0.000000 live situational parity against ingestors.stats_nhl.compute_nhl_team_ratings.
    """
    import ingestors.stats_nhl as stats_nhl
    from ingestors.stats_nhl import NHL_SITUATIONS, compute_nhl_situational_rates, nhl_league_situational_means
    from scripts.eval_nhl_special_teams_oos import SituationalHistory, _load_situational

    sit_df = _load_situational(min_season=2023)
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

    prev_sit_maps: dict[int, dict[str, dict[str, dict[str, float]]]] = {}
    prev_sit_rates: dict[int, dict[str, tuple[float, float, float]]] = {}
    prev_sit_lg: dict[int, float] = {}
    prev_sit_xgr: dict[int, float] = {}
    for s_prev in (2023, 2024, 2025):
        sm = _get_sit_map(s_prev, date(s_prev + 1, 7, 1))
        prev_sit_maps[s_prev] = sm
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

    def _run_sit(with_prior: bool) -> dict[str, Any]:
        pw = float(OPENING_PRIOR_WEIGHT_BY_SPORT["NHL"])
        recs: list[dict[str, Any]] = []
        for dr in day_records:
            s_num = dr["season"]
            if s_num < 2024:
                continue
            d8 = dr["date"]
            cutoff = datetime.strptime(d8, "%Y%m%d").date() - timedelta(days=1)
            cur_sm = _get_sit_map(s_num, cutoff)
            pr = prev_sit_rates[s_num - 1]
            plg = prev_sit_lg[s_num - 1]
            pxgr = prev_sit_xgr[s_num - 1]

            if not with_prior:
                if len(cur_sm) >= 20:
                    cslg, csxgr = nhl_league_situational_means(cur_sm)
                    base_r = {
                        t: r
                        for t, st in cur_sm.items()
                        if (r := compute_nhl_situational_rates(st, cslg, csxgr)) is not None
                    }
                else:
                    base_r = {t: (v[0], v[1]) for t, v in pr.items()}
                ratings: dict[str, tuple[float, float]] = {}
                for t in set(base_r) | set(pr):
                    o, d_ = base_r.get(t, (pr[t][0], pr[t][1]) if t in pr else (plg, plg))
                    if t in dr["sos32"]:
                        so, sd = dr["sos32"][t]
                        o = 0.65 * o + 0.35 * so
                        d_ = 0.65 * d_ + 0.35 * sd
                    ratings[t] = (round(o, 3), round(d_, 3))
                lg = float(np.mean([(o + d_) / 2.0 for o, d_ in ratings.values()]))
            else:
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
                ratings = {}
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

            for g in dr["games"]:
                ht, at = g["home_team"], g["away_team"]
                an = an_lookup.get((d8, ht, at))
                if not an or an.get("home_score") is None or an.get("away_score") is None or an["home_score"] == an["away_score"]:
                    continue
                ho, hd = ratings.get(ht, (lg, lg))
                ao, ad = ratings.get(at, (lg, lg))
                hi = inj_map.get((s_num, d8, ht), 0.0)
                ai = inj_map.get((s_num, d8, at), 0.0)
                lh0, la0, ft = _lambdas_and_fair_total(ho, hd, ao, ad, lg, g["h_b2b"], g["a_b2b"], hi, ai)
                mlo, mlc = an["ml_open"], an["ml_close"]
                spo, spc = an["sp_open"], an["sp_close"]
                to, tc = an["tot_open"], an["tot_close"]
                mho = no_vig_implied_probs(mlo[0], mlo[1])[0] if _valid_vig(mlo[0], mlo[1]) else None
                mhc = no_vig_implied_probs(mlc[0], mlc[1])[0] if _valid_vig(mlc[0], mlc[1]) else None
                pl_o_raw = spo[0] is not None and abs(abs(float(spo[0])) - 1.5) < 1e-6 and _valid_vig(spo[1], spo[3])
                pl_o_ok = pl_o_raw and not (
                    mho is not None and ((float(spo[0]) == -1.5 and mho < 44.0) or (float(spo[0]) == 1.5 and mho > 56.0))
                )
                pl_c_ok = spc[0] is not None and abs(abs(float(spc[0])) - 1.5) < 1e-6 and _valid_vig(spc[1], spc[3])
                tot_o_ok = to[0] is not None and 5.0 <= float(to[0]) <= 7.5 and _valid_vig(to[1], to[2])
                tot_c_ok = tc[0] is not None and 5.0 <= float(tc[0]) <= 7.5 and _valid_vig(tc[1], tc[2])
                tovo = no_vig_implied_probs(to[1], to[2])[0] if tot_o_ok else None
                tovc = no_vig_implied_probs(tc[1], tc[2])[0] if tot_c_ok else None
                ors = invert_nhl_reg_sum_for_total(float(to[0]), tovo, 0.5) if (tot_o_ok and tovo is not None) else None
                crs = invert_nhl_reg_sum_for_total(float(tc[0]), tovc, 0.5) if (tot_c_ok and tovc is not None) else None
                true_ct = expected_nhl_final_goals(crs / 2.0, crs / 2.0) if crs is not None else None
                om_ex = invert_ml_to_margin(mho, ors or 5.85) if mho is not None else None
                cm_ex = invert_ml_to_margin(mhc, crs or 5.85) if mhc is not None else None
                ah, aa = int(an["home_score"]), int(an["away_score"])
                act_tot = float(ah + aa)
                ph_p, _, _, _ = nhl_exact_probs(lh0, la0, -1.5, 6.0)
                y_h = 1.0 if ah > aa else 0.0
                s0 = lh0 + la0

                rec: dict[str, Any] = {
                    "season": s_num, "date": d8, "min_gp": g["min_gp"], "raw_m": lh0 - la0,
                    "om_ex": om_ex, "cm_ex": cm_ex,
                    "mae_cm": abs((lh0 - la0) - cm_ex) if cm_ex is not None else 0.0,
                    "mae_cm_m": 1.0 if cm_ex is not None else 0.0,
                    "pure_br": (ph_p - y_h) ** 2,
                    "pure_ll": -(y_h * math.log(max(1e-6, ph_p)) + (1.0 - y_h) * math.log(max(1e-6, 1.0 - ph_p))),
                    "mae_close_line": abs(ft - float(tc[0])) if tot_c_ok else 0.0,
                    "mae_close_line_m": 1.0 if tot_c_ok else 0.0,
                    "mae_true_ct": abs(ft - true_ct) if true_ct is not None else 0.0,
                    "mae_true_ct_m": 1.0 if true_ct is not None else 0.0,
                    "mae_final": abs(ft - act_tot), "mae_final_m": 1.0,
                    "ml_clv": 0.0, "ml_clv_m": 0.0, "ml_pnl": 0.0, "ml_pnl_m": 0.0,
                    "ml_br": 0.0, "ml_ll": 0.0, "ml_m": 0.0, "ml_p": 0.0, "ml_y": 0.0,
                    "ml_t_br": 0.0, "ml_t_m": 0.0, "ml_t_p": 0.0, "ml_t_y": 0.0, "ml_rlm_proxy": 0.0,
                    "pl_clv": 0.0, "pl_clv_m": 0.0, "pl_pnl": 0.0, "pl_pnl_m": 0.0,
                    "pl_br": 0.0, "pl_ll": 0.0, "pl_m": 0.0, "pl_p": 0.0, "pl_y": 0.0,
                    "pl_t_br": 0.0, "pl_t_m": 0.0, "pl_t_p": 0.0, "pl_t_y": 0.0, "pl_rlm_proxy": 0.0,
                    "tot_clv": 0.0, "tot_clv_m": 0.0, "tot_pnl": 0.0, "tot_pnl_m": 0.0,
                    "tot_br": 0.0, "tot_m": 0.0, "tot_p": 0.0, "tot_y": 0.0,
                }
                if mho is not None:
                    om = ((mho - 50.0) / 100.0) / 0.165
                    bm = (1.0 - pw) * (lh0 - la0) + pw * om
                    lhm, lam = (s0 + bm) / 2.0, (s0 - bm) / 2.0
                    if ors is not None and pw > 0.0:
                        sc = ((1.0 - pw) * s0 + pw * ors) / s0
                        lhm *= sc
                        lam *= sc
                    ph, _, _, _ = nhl_exact_probs(max(1.2, min(5.5, lhm)), max(1.2, min(5.5, lam)), -1.5, 6.0)
                    hp, ap = ph * 100.0, (1.0 - ph) * 100.0
                    he, ae = hp - mho, ap - (100.0 - mho)
                    vh = he >= ae
                    vp = (hp if vh else ap) / 100.0
                    y = 1.0 if ((ah > aa) if vh else (aa > ah)) else 0.0
                    rec["ml_br"], rec["ml_p"], rec["ml_y"], rec["ml_m"] = (vp - y) ** 2, vp, y, 1.0
                    vo = float(mlo[0] if vh else mlo[1])
                    vb = american_to_decimal_profit(vo)
                    if max(he, ae) >= settings.ml_edge_prob_threshold and (vp * vb - (1.0 - vp)) > 0.0:
                        rec["ml_pnl"] = vb if y > 0.5 else -1.0
                        rec["ml_pnl_m"] = 1.0
                        rec["ml_t_br"], rec["ml_t_p"], rec["ml_t_y"], rec["ml_t_m"] = (vp - y) ** 2, vp, y, 1.0
                        if mhc is not None:
                            clv = (mhc - mho) if vh else ((100.0 - mhc) - (100.0 - mho))
                            rec["ml_clv"], rec["ml_clv_m"] = clv, 1.0
                            if clv >= 3.5:
                                rec["ml_rlm_proxy"] = 1.0
                if pl_o_ok and mho is not None:
                    pho = float(no_vig_implied_probs(spo[1], spo[3])[0])
                    phc = float(no_vig_implied_probs(spc[1], spc[3])[0]) if pl_c_ok else None
                    om = ((mho - 50.0) / 100.0) / 0.165
                    bm = (1.0 - pw) * (lh0 - la0) + pw * om
                    _, ppl, _, _ = nhl_exact_probs(
                        max(1.2, min(5.5, (s0 + bm) / 2.0)), max(1.2, min(5.5, (s0 - bm) / 2.0)), float(spo[0]), 6.0
                    )
                    hc, ac = ppl * 100.0, (1.0 - ppl) * 100.0
                    he, ae = hc - pho, ac - (100.0 - pho)
                    vh = he >= ae
                    vc = (hc if vh else ac) / 100.0
                    vl = float(spo[0]) if vh else -float(spo[0])
                    vo = float(spo[1] if vh else spo[3])
                    y = 1.0 if ((((ah - aa) if vh else (aa - ah)) + vl) > 0) else 0.0
                    rec["pl_br"], rec["pl_p"], rec["pl_y"], rec["pl_m"] = (vc - y) ** 2, vc, y, 1.0
                    vb = american_to_decimal_profit(vo)
                    if max(he, ae) >= settings.nhl_puckline_edge_prob_threshold and (vc * vb - (1.0 - vc)) > 0.0:
                        rec["pl_pnl"] = vb if y > 0.5 else -1.0
                        rec["pl_pnl_m"] = 1.0
                        rec["pl_t_br"], rec["pl_t_p"], rec["pl_t_y"], rec["pl_t_m"] = (vc - y) ** 2, vc, y, 1.0
                        if pl_c_ok and phc is not None and abs(float(spc[0]) - float(spo[0])) < 1e-6:
                            clv = (phc - pho) if vh else ((100.0 - phc) - (100.0 - pho))
                            rec["pl_clv"], rec["pl_clv_m"] = clv, 1.0
                            if clv >= 3.5:
                                rec["pl_rlm_proxy"] = 1.0
                if tot_o_ok and tovo is not None and ors is not None:
                    mt = float(to[0])
                    ts = "over" if ft >= mt else "under"
                    sc = ((1.0 - pw) * s0 + pw * ors) / s0
                    _, _, pov, pun = nhl_exact_probs(lh0 * sc, la0 * sc, -1.5, mt)
                    pw_p = pov if ts == "over" else pun
                    pl_p = pun if ts == "over" else pov
                    vo = float(to[1] if ts == "over" else to[2])
                    vb = american_to_decimal_profit(vo)
                    tadj = (act_tot - mt) if ts == "over" else (mt - act_tot)
                    if tadj != 0:
                        np_p = pw_p / max(1e-6, pw_p + pl_p)
                        y = 1.0 if tadj > 0 else 0.0
                        rec["tot_br"], rec["tot_p"], rec["tot_y"], rec["tot_m"] = (np_p - y) ** 2, np_p, y, 1.0
                    if abs(ft - mt) >= settings.nhl_total_edge_threshold and (pw_p * vb - pl_p) > 0.0:
                        if tadj != 0:
                            rec["tot_pnl"] = vb if tadj > 0 else -1.0
                            rec["tot_pnl_m"] = 1.0
                        if tot_c_ok and tovc is not None and abs(float(tc[0]) - mt) < 1e-6:
                            rec["tot_clv"] = (tovc - tovo) if ts == "over" else ((100.0 - tovc) - (100.0 - tovo))
                            rec["tot_clv_m"] = 1.0
                recs.append(rec)

        arr: dict[str, Any] = {
            "n": len(recs),
            "dates": [r["date"] for r in recs],
            "seasons": np.array([r["season"] for r in recs], dtype=np.int64),
            "min_gp": np.array([r["min_gp"] for r in recs], dtype=np.int64),
            "om_ex": np.array([r["om_ex"] if r["om_ex"] is not None else np.nan for r in recs], dtype=np.float64),
            "cm_ex": np.array([r["cm_ex"] if r["cm_ex"] is not None else np.nan for r in recs], dtype=np.float64),
        }
        for k in recs[0]:
            if k not in ("season", "date", "min_gp", "om_ex", "cm_ex"):
                arr[k] = np.array([float(r[k]) for r in recs], dtype=np.float64)
        return arr

    if arrays_out is not None:
        # Per-game arrays of the current production configuration only (used by scripts/eval_thresholds_oos.py)
        arrays_out["production"] = _run_sit(True)
        return {}, {}
    b_sit = _run_sit(False)
    c_sit = _run_sit(True)
    m_full2 = np.isin(b_sit["seasons"], [2024, 2025])
    m_all = np.ones(b_sit["n"], dtype=bool)
    track3 = {
        "baseline_b13107b_situational_2024_2025": summarize_an_vs_base(b_sit, None, m_full2),
        "lin40_r90_vs_b13107b_completed_2024_2025": summarize_an_vs_base(c_sit, b_sit, m_full2),
        "lin40_r90_vs_b13107b_all_2024_2026": summarize_an_vs_base(c_sit, b_sit, m_all),
    }

    # Live situational parity check against ingestors.stats_nhl.compute_nhl_team_ratings
    max_so = max_sd = 0.0
    n_sit_checked = 0
    s2024 = [dr for dr in day_records if dr["season"] == 2024]
    for dr in [s2024[0], s2024[12], s2024[60], s2024[-1]]:
        d8 = dr["date"]
        cutoff = datetime.strptime(d8, "%Y%m%d").date() - timedelta(days=1)
        cur_sm = _get_sit_map(2024, cutoff)
        prev_sm = prev_sit_maps[2023]
        cur_mp = {
            t: {
                "gp": float(gp), "ice_hrs": float(ice), "gf60": gf / ice, "ga60": ga / ice,
                "xgf60": xgf / ice, "xga60": xga / ice, "sf60": 29.5, "sa60": 29.5, "xg_pct": 0.50,
                "sits": cur_sm.get(t),
            }
            for t, (gp, ice, gf, ga, xgf, xga) in dr["cur_agg"].items()
            if gp > 0 and ice > 0.0
        }
        prev_mp = {
            t: {
                "gp": 82.0, "ice_hrs": sum(st[k]["ice"] for k in NHL_SITUATIONS) / 3600.0,
                "gf60": sum(st[k]["gf"] for k in NHL_SITUATIONS) / (sum(st[k]["ice"] for k in NHL_SITUATIONS) / 3600.0),
                "ga60": sum(st[k]["ga"] for k in NHL_SITUATIONS) / (sum(st[k]["ice"] for k in NHL_SITUATIONS) / 3600.0),
                "xgf60": sum(st[k]["xgf"] for k in NHL_SITUATIONS) / (sum(st[k]["ice"] for k in NHL_SITUATIONS) / 3600.0),
                "xga60": sum(st[k]["xga"] for k in NHL_SITUATIONS) / (sum(st[k]["ice"] for k in NHL_SITUATIONS) / 3600.0),
                "sf60": 29.5, "sa60": 29.5, "xg_pct": 0.50, "sits": st,
            }
            for t, st in prev_sm.items()
        }
        prod_rows = stats_nhl.compute_nhl_team_ratings(cur_mp=cur_mp, prev_mp=prev_mp, xg_w=0.50)
        prod_map = {r["team"]: (r["off_metric"], r["def_metric"]) for r in prod_rows}
        # Compare with Track 3 situational calculation on exact same inputs
        cur_tot_gp = sum(v["gp"] for v in cur_mp.values())
        w_lg = min(1.0, cur_tot_gp / CAND_LG_STAB_GP)
        pr = prev_sit_rates[2023]
        plg = prev_sit_lg[2023]
        pxgr = prev_sit_xgr[2023]
        cur_r: dict[str, tuple[float, float]] = {}
        if len(cur_sm) >= 20:
            cslg, csxgr = nhl_league_situational_means(cur_sm)
            eff_sxgr = w_lg * csxgr + (1.0 - w_lg) * pxgr
            for t, st in cur_sm.items():
                r = compute_nhl_situational_rates(st, cslg, eff_sxgr)
                if r is not None:
                    cur_r[t] = r
        clg_raw = (
            float(np.average([0.5 * (cur_r[t][0] + cur_r[t][1]) for t in cur_r], weights=[cur_mp[t]["ice_hrs"] for t in cur_r]))
            if cur_r
            else plg
        )
        eff_lg = w_lg * clg_raw + (1.0 - w_lg) * plg
        for t in set(cur_mp) | set(prev_mp):
            po, pd = (eff_lg + CAND_RHO * (pr[t][0] - plg), eff_lg + CAND_RHO * (pr[t][1] - plg))
            gp = cur_mp[t]["gp"] if t in cur_mp else 0.0
            if t in cur_r and gp > 0.0:
                wc = min(1.0, gp / CAND_R)
                eo = round(wc * cur_r[t][0] + (1.0 - wc) * po, 3)
                ed = round(wc * cur_r[t][1] + (1.0 - wc) * pd, 3)
            else:
                eo, ed = round(po, 3), round(pd, 3)
            max_so = max(max_so, abs(eo - prod_map[t][0]))
            max_sd = max(max_sd, abs(ed - prod_map[t][1]))
            n_sit_checked += 1

    sit_parity = {
        "n_situational_teams_checked": n_sit_checked,
        "max_sit_off_abs_diff": round(max_so, 6),
        "max_sit_def_abs_diff": round(max_sd, 6),
    }
    return track3, sit_parity


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-registered zero-leakage OOS evaluation for NHL S-1 preseason prior.")
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    args = parser.parse_args()

    t0 = time.time()
    df_all = _load_moneypuck_games(min_season=2013)
    s_df, g_df = _ensure_nhl_player_gamelogs()
    inj_lag1, inj_diag1 = build_causal_nhl_injuries(s_df, g_df, lag_days=1)
    inj_lag2, inj_diag2 = build_causal_nhl_injuries(s_df, g_df, lag_days=2)

    if not AN_NHL_CACHE.exists():
        raise FileNotFoundError(f"Missing cached Action Network NHL lines at {AN_NHL_CACHE}")
    an_raw = json.loads(AN_NHL_CACHE.read_text(encoding="utf-8"))
    an_games = an_raw.get("games", an_raw) if isinstance(an_raw, dict) else an_raw
    an_lookup = {
        (str(r["date"]), normalize_team_name("NHL", str(r["home_team"])), normalize_team_name("NHL", str(r["away_team"]))): r
        for r in an_games
    }

    print("Building causal daily states (2013..2026, lag=1 & lag=2)...")
    days_lag1, _ = build_daily_states(df_all, lag_days=1, compute_full_sos=True)
    days_lag2, _ = build_daily_states(df_all.filter(pl.col("season") >= 2023), lag_days=2, compute_full_sos=False)

    # ---------------- Track 1: MoneyPuck 10 seasons (2017..2026) ----------------
    print("Evaluating Track 1 (MoneyPuck 2017..2026)...")
    mp_b0 = eval_moneypuck_arm(days_lag1, min_season=2017, mode="baseline_b0_exact", w_sos32=0.35)
    mp_a1 = eval_moneypuck_arm(days_lag1, min_season=2017, mode="baseline_b0_exact", w_sos32=0.0)
    mp_a2 = eval_moneypuck_arm(days_lag1, min_season=2017, mode="prior", ramp_r=20.0, rho=0.0, w_sos32=0.0)
    mp_f1 = eval_moneypuck_arm(days_lag1, min_season=2017, mode="prior", ramp_r=CAND_R, rho=CAND_RHO, w_sos32=0.35)
    mp_lin40 = eval_moneypuck_arm(days_lag1, min_season=2017, mode="prior", ramp_r=CAND_R, rho=CAND_RHO, w_sos32=0.0)
    mp_lin30 = eval_moneypuck_arm(days_lag1, min_season=2017, mode="prior", ramp_r=30.0, rho=0.90, w_sos32=0.0)
    mp_lin25 = eval_moneypuck_arm(days_lag1, min_season=2017, mode="prior", ramp_r=25.0, rho=0.85, w_sos32=0.0)
    mp_lin50 = eval_moneypuck_arm(days_lag1, min_season=2017, mode="prior", ramp_r=50.0, rho=1.00, w_sos32=0.0)
    mp_eb20 = eval_moneypuck_arm(days_lag1, min_season=2017, mode="prior", ramp_r=20.0, rho=0.90, w_sos32=0.0, hyperbolic=True)
    mp_fullsos = eval_moneypuck_arm(days_lag1, min_season=2017, mode="prior", ramp_r=CAND_R, rho=CAND_RHO, w_full_sos=0.25)

    # Degraded NHL API fallback (goals-only)
    mp_go_base = eval_moneypuck_arm(days_lag1, min_season=2017, mode="no_prior_goals_only", goals_only=True)
    mp_go_lin40 = eval_moneypuck_arm(
        days_lag1, min_season=2017, mode="prior", ramp_r=CAND_R, rho=CAND_RHO, w_sos32=0.0, goals_only=True
    )

    # Nested chronological walk-forward (2017..2026)
    nested_mp = run_nested_mp_walkforward(days_lag1)

    m_all = np.ones(len(mp_b0["dates"]), dtype=bool)
    m_non_covid = ~np.isin(mp_b0["seasons"], [2020, 2021])
    m_gp0 = mp_b0["min_gp"] == 0
    m_gp1_7 = (mp_b0["min_gp"] >= 1) & (mp_b0["min_gp"] <= 7)
    m_gp8_24 = (mp_b0["min_gp"] >= 8) & (mp_b0["min_gp"] <= 24)
    m_gp25p = mp_b0["min_gp"] >= 25

    track1 = {
        "seasons": "2017..2026",
        "baseline_b0_exact": {
            "all": summarize_mp_vs_base(mp_b0, None, m_all),
            "gp_eq_0": summarize_mp_vs_base(mp_b0, None, m_gp0),
            "gp_1_to_7": summarize_mp_vs_base(mp_b0, None, m_gp1_7),
            "gp_8_to_24": summarize_mp_vs_base(mp_b0, None, m_gp8_24),
            "gp_ge_25": summarize_mp_vs_base(mp_b0, None, m_gp25p),
        },
        "lin40_r90_vs_b0_exact": {
            "all": summarize_mp_vs_base(mp_lin40, mp_b0, m_all),
            "non_covid_ex_2020_2021": summarize_mp_vs_base(mp_lin40, mp_b0, m_non_covid),
            "gp_eq_0": summarize_mp_vs_base(mp_lin40, mp_b0, m_gp0),
            "gp_1_to_7": summarize_mp_vs_base(mp_lin40, mp_b0, m_gp1_7),
            "gp_8_to_24": summarize_mp_vs_base(mp_lin40, mp_b0, m_gp8_24),
            "gp_ge_25": summarize_mp_vs_base(mp_lin40, mp_b0, m_gp25p),
        },
        "decomposition_and_ablations_vs_b0_exact": {
            "a1_drop_sos32_only_all": summarize_mp_vs_base(mp_a1, mp_b0, m_all),
            "a1_drop_sos32_only_gp_1_to_7": summarize_mp_vs_base(mp_a1, mp_b0, m_gp1_7),
            "a1_drop_sos32_only_gp_ge_25": summarize_mp_vs_base(mp_a1, mp_b0, m_gp25p),
            "a2_league_mean_shrink_only_all": summarize_mp_vs_base(mp_a2, mp_b0, m_all),
            "f1_lin40_r90_keep_sos32_all": summarize_mp_vs_base(mp_f1, mp_b0, m_all),
            "lin30_r90_all": summarize_mp_vs_base(mp_lin30, mp_b0, m_all),
            "lin25_r85_all": summarize_mp_vs_base(mp_lin25, mp_b0, m_all),
            "lin50_r100_all": summarize_mp_vs_base(mp_lin50, mp_b0, m_all),
            "eb20_r90_all": summarize_mp_vs_base(mp_eb20, mp_b0, m_all),
        },
        "genuine_s1_signal_lin40_vs_league_mean_shrink": summarize_mp_vs_base(mp_lin40, mp_a2, m_all),
        "full_season_sos_a64_w25_vs_lin40_r90": summarize_mp_vs_base(mp_fullsos, mp_lin40, m_all),
        "nested_walkforward_2017_2026": {
            "folds": nested_mp["folds"],
            "pooled_oos_vs_b0_exact": summarize_mp_vs_base(nested_mp["arm"], mp_b0, m_all),
            "pooled_oos_vs_lin40_r90": summarize_mp_vs_base(nested_mp["arm"], mp_lin40, m_all),
        },
        "degraded_nhl_api_goals_only": {
            "baseline_no_s1": summarize_mp_vs_base(mp_go_base, None, m_all),
            "lin40_r90_vs_no_s1": summarize_mp_vs_base(mp_go_lin40, mp_go_base, m_all),
        },
    }

    # ---------------- Track 2: Action Network OOS (2024..2026) ----------------
    print("Evaluating Track 2 (Action Network 2024..2026)...")
    an_b0 = eval_an_arm(days_lag1, an_lookup, inj_lag1, mode="baseline_b0_exact", w_sos32=0.35)
    an_a1 = eval_an_arm(days_lag1, an_lookup, inj_lag1, mode="baseline_b0_exact", w_sos32=0.0)
    an_a2 = eval_an_arm(days_lag1, an_lookup, inj_lag1, mode="prior", ramp_r=20.0, rho=0.0, w_sos32=0.0)
    an_lin40 = eval_an_arm(days_lag1, an_lookup, inj_lag1, mode="prior", ramp_r=CAND_R, rho=CAND_RHO, w_sos32=0.0)
    an_lin30 = eval_an_arm(days_lag1, an_lookup, inj_lag1, mode="prior", ramp_r=30.0, rho=0.90, w_sos32=0.0)
    an_lin25 = eval_an_arm(days_lag1, an_lookup, inj_lag1, mode="prior", ramp_r=25.0, rho=0.85, w_sos32=0.0)
    an_eb20 = eval_an_arm(days_lag1, an_lookup, inj_lag1, mode="prior", ramp_r=20.0, rho=0.90, w_sos32=0.0, hyperbolic=True)
    an_fullsos = eval_an_arm(days_lag1, an_lookup, inj_lag1, mode="prior", ramp_r=CAND_R, rho=CAND_RHO, w_full_sos=0.25)

    # Sensitivities (lag_days=2 and no_injuries)
    an_b0_l2 = eval_an_arm(days_lag2, an_lookup, inj_lag2, mode="baseline_b0_exact", w_sos32=0.35)
    an_lin40_l2 = eval_an_arm(days_lag2, an_lookup, inj_lag2, mode="prior", ramp_r=CAND_R, rho=CAND_RHO, w_sos32=0.0)
    an_b0_ni = eval_an_arm(days_lag1, an_lookup, {}, apply_injuries=False, mode="baseline_b0_exact", w_sos32=0.35)
    an_lin40_ni = eval_an_arm(days_lag1, an_lookup, {}, apply_injuries=False, mode="prior", ramp_r=CAND_R, rho=CAND_RHO, w_sos32=0.0)

    an_all = np.ones(an_b0["n"], dtype=bool)
    an_full2 = np.isin(an_b0["seasons"], [2024, 2025])
    an_early = an_b0["min_gp"] < 8
    an_eval = an_b0["min_gp"] >= 8
    an_late = an_b0["min_gp"] >= 40
    an_post_break = np.array(
        [any(lo <= d <= hi for lo, hi in POST_BREAK_WINDOWS) for d in an_b0["dates"]], dtype=bool
    )
    an_l2_all = np.ones(an_b0_l2["n"], dtype=bool)

    by_season_an = {}
    for s in (2024, 2025, 2026):
        sm = an_b0["seasons"] == s
        by_season_an[str(s)] = {
            "baseline_b0_exact": summarize_an_vs_base(an_b0, None, sm),
            "lin40_r90_vs_b0_exact": summarize_an_vs_base(an_lin40, an_b0, sm),
        }

    track2 = {
        "n_total": an_b0["n"],
        "dropped_sign_inverted_pl_open": an_b0["dropped_pl_mismatch"],
        "baseline_b0_exact": {
            "completed_seasons_2024_2025": summarize_an_vs_base(an_b0, None, an_full2),
            "all_2024_2026": summarize_an_vs_base(an_b0, None, an_all),
            "early_gp_lt_8": summarize_an_vs_base(an_b0, None, an_early),
            "eval_gp_ge_8": summarize_an_vs_base(an_b0, None, an_eval),
            "late_gp_ge_40": summarize_an_vs_base(an_b0, None, an_late),
            "post_break_4nations_olympics": summarize_an_vs_base(an_b0, None, an_post_break),
        },
        "lin40_r90_vs_b0_exact": {
            "completed_seasons_2024_2025": summarize_an_vs_base(an_lin40, an_b0, an_full2),
            "all_2024_2026": summarize_an_vs_base(an_lin40, an_b0, an_all),
            "early_gp_lt_8": summarize_an_vs_base(an_lin40, an_b0, an_early),
            "eval_gp_ge_8": summarize_an_vs_base(an_lin40, an_b0, an_eval),
            "late_gp_ge_40": summarize_an_vs_base(an_lin40, an_b0, an_late),
            "post_break_4nations_olympics": summarize_an_vs_base(an_lin40, an_b0, an_post_break),
        },
        "by_season": by_season_an,
        "ablations_completed_2024_2025": {
            "a1_drop_sos32_only_vs_b0": summarize_an_vs_base(an_a1, an_b0, an_full2),
            "a2_league_mean_shrink_only_vs_b0": summarize_an_vs_base(an_a2, an_b0, an_full2),
            "lin40_r90_vs_league_mean_shrink": summarize_an_vs_base(an_lin40, an_a2, an_full2),
            "lin30_r90_vs_lin40_r90": summarize_an_vs_base(an_lin30, an_lin40, an_full2),
            "lin25_r85_vs_lin40_r90": summarize_an_vs_base(an_lin25, an_lin40, an_full2),
            "eb20_r90_vs_lin40_r90": summarize_an_vs_base(an_eb20, an_lin40, an_full2),
            "full_sos_a64_w25_vs_lin40_r90": summarize_an_vs_base(an_fullsos, an_lin40, an_full2),
        },
        "sensitivities_all_2024_2026": {
            "lag2_evening_before_open": summarize_an_vs_base(an_lin40_l2, an_b0_l2, an_l2_all),
            "no_injuries": summarize_an_vs_base(an_lin40_ni, an_b0_ni, an_all),
        },
    }

    # ---------------- Track 3: Situational b13107b (d60ef70) composition ----------------
    print("Evaluating Track 3 (Situational b13107b composition 2024..2026)...")
    track3_sit, sit_parity = eval_track3_situational_b13107b_composition(days_lag1, an_lookup, inj_lag1)

    # ---------------- Pre-Registered Promotion Gate ----------------
    mp_main = track1["lin40_r90_vs_b0_exact"]["all"]
    mp_nc = track1["lin40_r90_vs_b0_exact"]["non_covid_ex_2020_2021"]
    mp_s1 = track1["genuine_s1_signal_lin40_vs_league_mean_shrink"]
    mp_nest = track1["nested_walkforward_2017_2026"]["pooled_oos_vs_b0_exact"]
    mp_go = track1["degraded_nhl_api_goals_only"]["lin40_r90_vs_no_s1"]

    an_f2 = track2["lin40_r90_vs_b0_exact"]["completed_seasons_2024_2025"]
    an_a = track2["lin40_r90_vs_b0_exact"]["all_2024_2026"]
    an_l2 = track2["sensitivities_all_2024_2026"]["lag2_evening_before_open"]
    an_ni = track2["sensitivities_all_2024_2026"]["no_injuries"]
    sit_f2 = track3_sit["lin40_r90_vs_b13107b_completed_2024_2025"]

    seasons_an_mae_ok = all(
        by_season_an[str(s)]["lin40_r90_vs_b0_exact"]["raw_model"]["delta_vs_base"]["mae_vs_close_margin"]["delta"] < 0.0
        for s in (2024, 2025, 2026)
    )
    gate_checks = {
        "mp_10s_ml_brier_sig_improved": bool(
            mp_main["delta_vs_base"]["ml_brier"]["significant"]
            and mp_main["delta_vs_base"]["ml_brier"]["delta"] < 0.0
            and mp_main["seasons_improved_count"] >= 8
        ),
        "mp_non_covid_ml_brier_sig_improved": bool(
            mp_nc["delta_vs_base"]["ml_brier"]["significant"]
            and mp_nc["delta_vs_base"]["ml_brier"]["delta"] < 0.0
            and mp_nc["seasons_improved_count"] >= 7
        ),
        "mp_10s_pl_brier_sig_improved": bool(
            mp_main["delta_vs_base"]["pl_brier"]["significant"]
            and mp_main["delta_vs_base"]["pl_brier"]["delta"] < 0.0
        ),
        "mp_genuine_s1_beats_league_mean_shrink": bool(
            mp_s1["delta_vs_base"]["ml_brier"]["significant"]
            and mp_s1["delta_vs_base"]["ml_brier"]["delta"] < 0.0
        ),
        "mp_nested_walkforward_sig_improved": bool(
            mp_nest["delta_vs_base"]["ml_brier"]["significant"]
            and mp_nest["delta_vs_base"]["ml_brier"]["delta"] < 0.0
            and mp_nest["delta_vs_base"]["pl_brier"]["significant"]
            and mp_nest["delta_vs_base"]["pl_brier"]["delta"] < 0.0
        ),
        "mp_degraded_nhl_api_sig_improved": bool(
            mp_go["delta_vs_base"]["ml_brier"]["significant"]
            and mp_go["delta_vs_base"]["ml_brier"]["delta"] < 0.0
        ),
        "an_2024_2025_mae_close_margin_sig_improved": bool(
            an_f2["raw_model"]["delta_vs_base"]["mae_vs_close_margin"]["significant"]
            and an_f2["raw_model"]["delta_vs_base"]["mae_vs_close_margin"]["delta"] < 0.0
            and seasons_an_mae_ok
        ),
        "an_2024_2025_pure_ml_brier_sig_improved": bool(
            an_f2["raw_model"]["delta_vs_base"]["pure_ml_brier"]["significant"]
            and an_f2["raw_model"]["delta_vs_base"]["pure_ml_brier"]["delta"] < 0.0
        ),
        "an_2024_2025_pl_and_ml_clv_sig_improved": bool(
            an_f2["puckline"]["delta_vs_base"]["clv_novig_same_line_pp"]["significant"]
            and an_f2["puckline"]["delta_vs_base"]["clv_novig_same_line_pp"]["delta"] > 0.0
            and an_f2["moneyline"]["delta_vs_base"]["clv_novig_same_line_pp"]["significant"]
            and an_f2["moneyline"]["delta_vs_base"]["clv_novig_same_line_pp"]["delta"] > 0.0
        ),
        "an_all_2024_2026_clv_and_mae_sig_improved": bool(
            an_a["raw_model"]["delta_vs_base"]["mae_vs_close_margin"]["significant"]
            and an_a["puckline"]["delta_vs_base"]["clv_novig_same_line_pp"]["significant"]
            and an_a["puckline"]["delta_vs_base"]["clv_novig_same_line_pp"]["delta"] > 0.0
            and an_a["moneyline"]["delta_vs_base"]["clv_novig_same_line_pp"]["significant"]
            and an_a["moneyline"]["delta_vs_base"]["clv_novig_same_line_pp"]["delta"] > 0.0
        ),
        "an_totals_novig_mae_no_regression": bool(
            an_f2["totals"]["delta_vs_base"]["mae_vs_novig_close_total"]["delta"] <= 0.0
            and an_a["totals"]["delta_vs_base"]["mae_vs_novig_close_total"]["delta"] <= 0.0
        ),
        "an_lag2_and_no_injuries_robust": bool(
            an_l2["raw_model"]["delta_vs_base"]["mae_vs_close_margin"]["significant"]
            and an_l2["puckline"]["delta_vs_base"]["clv_novig_same_line_pp"]["significant"]
            and an_l2["moneyline"]["delta_vs_base"]["clv_novig_same_line_pp"]["significant"]
            and an_ni["raw_model"]["delta_vs_base"]["mae_vs_close_margin"]["significant"]
            and an_ni["puckline"]["delta_vs_base"]["clv_novig_same_line_pp"]["significant"]
            and an_ni["moneyline"]["delta_vs_base"]["clv_novig_same_line_pp"]["significant"]
        ),
        "an_on_top_of_d60ef70_situational_sig_improved": bool(
            sit_f2["raw_model"]["delta_vs_base"]["mae_vs_close_margin"]["significant"]
            and sit_f2["raw_model"]["delta_vs_base"]["mae_vs_close_margin"]["delta"] < 0.0
            and sit_f2["raw_model"]["delta_vs_base"]["pure_ml_brier"]["significant"]
            and sit_f2["raw_model"]["delta_vs_base"]["pure_ml_brier"]["delta"] < 0.0
            and sit_f2["puckline"]["delta_vs_base"]["clv_novig_same_line_pp"]["significant"]
            and sit_f2["puckline"]["delta_vs_base"]["clv_novig_same_line_pp"]["delta"] > 0.0
            and sit_f2["moneyline"]["delta_vs_base"]["clv_novig_same_line_pp"]["significant"]
            and sit_f2["moneyline"]["delta_vs_base"]["clv_novig_same_line_pp"]["delta"] > 0.0
            and sit_f2["totals"]["delta_vs_base"]["mae_vs_novig_close_total"]["significant"]
            and sit_f2["totals"]["delta_vs_base"]["mae_vs_novig_close_total"]["delta"] < 0.0
        ),
    }
    gate_passed = all(gate_checks.values())

    parity = verify_production_parity(days_lag1)
    parity.update(sit_parity)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "bootstrap": {"method": "game_day_block_bootstrap", "B": B_BOOT, "seed": SEED},
        "unchanged_invariants": {
            "NHL_OFF_SHRINKAGE": NHL_OFF_SHRINKAGE,
            "NHL_DEF_SHRINKAGE": NHL_DEF_SHRINKAGE,
            "NHL_MARGIN_SKILL_SCALE": NHL_MARGIN_SKILL_SCALE,
            "NHL_REG_SCALE": NHL_REG_SCALE,
            "OPENING_PRIOR_WEIGHT_NHL": float(OPENING_PRIOR_WEIGHT_BY_SPORT["NHL"]),
            "nhl_puckline_edge_prob_threshold": settings.nhl_puckline_edge_prob_threshold,
            "ml_edge_prob_threshold": settings.ml_edge_prob_threshold,
            "nhl_total_edge_threshold": settings.nhl_total_edge_threshold,
            "goalie_prior_changed": False,
        },
        "selected_production_constants": {
            "NHL_PRESEASON_PRIOR_RAMP_GAMES": CAND_R,
            "NHL_PRESEASON_PRIOR_CARRYOVER": CAND_RHO,
            "NHL_LEAGUE_AVG_STABILIZE_TEAM_GAMES": CAND_LG_STAB_GP,
            "NHL_SOS_RIDGE_WEIGHT": CAND_W_SOS,
            "ramp_type": "linear",
        },
        "promotion_gate": {
            "passed": gate_passed,
            "checks": gate_checks,
        },
        "causal_injury_diagnostics": {"lag1": inj_diag1, "lag2": inj_diag2},
        "track1_moneypuck_10seasons": track1,
        "track2_action_network_2024_2026": track2,
        "track3_on_top_of_d60ef70_situational": track3_sit,
        "production_parity_check": parity,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {args.out} ({args.out.stat().st_size:,} bytes) in {payload['elapsed_sec']}s")
    print(f"PROMOTION GATE PASSED: {gate_passed} ({sum(gate_checks.values())}/{len(gate_checks)})")
    for k, v in gate_checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")


if __name__ == "__main__":
    main()
