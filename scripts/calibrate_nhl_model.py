"""Chronological walk-forward out-of-sample calibration for the ODDSLOCK NHL goal-scoring & Poisson+OT/EN model.

Downloads MoneyPuck game-by-game team data (all_teams.csv, cached in /tmp) and runs strict
pre-game lagging features (no future leakage) across NHL regular seasons 2021-2026:
  - Train/tune on seasons 2021..2024
  - Strictly out-of-sample validation on seasons 2025 & 2026

Calibrates:
  1. Blend weights between xG (flurry/score/venue-adjusted) and actual goals + shrinkage toward league mean
  2. Home-Ice Advantage (HIA) in goals & Back-to-Back (B2B) goal penalty
  3. Poisson + OT/SO + Empty-Net Goal (ENG) probability calibration for ML, Puck Line (±1.5), and O/U totals
"""

from __future__ import annotations

import math
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
from curl_cffi import requests as cffi_requests

MONEYPUCK_ALL_TEAMS_URL = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv"
CACHE_PATH = Path(tempfile.gettempdir()) / "moneypuck_all_teams_cache.csv"


def _load_moneypuck_games(min_season: int = 2021) -> pl.DataFrame:
    if not CACHE_PATH.exists() or CACHE_PATH.stat().st_size < 10_000_000:
        print(f"Downloading MoneyPuck all_teams.csv to {CACHE_PATH} ...")
        resp = cffi_requests.get(MONEYPUCK_ALL_TEAMS_URL, impersonate="chrome", timeout=90)
        resp.raise_for_status()
        CACHE_PATH.write_bytes(resp.content)

    cols = [
        "season",
        "gameId",
        "playerTeam",
        "opposingTeam",
        "home_or_away",
        "gameDate",
        "situation",
        "iceTime",
        "xGoalsFor",
        "xGoalsAgainst",
        "flurryScoreVenueAdjustedxGoalsFor",
        "flurryScoreVenueAdjustedxGoalsAgainst",
        "goalsFor",
        "goalsAgainst",
        "shotsOnGoalFor",
        "shotsOnGoalAgainst",
        "playoffGame",
    ]
    df = (
        pl.scan_csv(CACHE_PATH)
        .select(cols)
        .filter(
            (pl.col("season") >= min_season)
            & (pl.col("playoffGame") == 0)
            & (pl.col("situation") == "all")
            & (pl.col("home_or_away") == "HOME")
        )
        .sort(["season", "gameDate", "gameId"])
        .collect()
    )
    return df


def _poisson_pmf_vec(lam: np.ndarray, max_k: int = 12) -> np.ndarray:
    """Return shape (N, max_k+1) exact Poisson PMF matrix."""
    ks = np.arange(max_k + 1, dtype=np.float64)[None, :]
    log_fact = np.array([math.lgamma(k + 1) for k in range(max_k + 1)], dtype=np.float64)[None, :]
    lam_col = np.clip(lam[:, None], 0.2, 10.0)
    return np.exp(ks * np.log(lam_col) - lam_col - log_fact)


def _eval_poisson_ot_en(
    lam_h: np.ndarray,
    lam_a: np.ndarray,
    actual_h: np.ndarray,
    actual_a: np.ndarray,
    actual_ot: np.ndarray,
    en_rate: float = 0.30,
    tie_boost: float = 0.28,
) -> dict[str, float]:
    """
    Analytical evaluation of regulation Poisson with score-effects tie adjustment (Dixon-Coles style
    transfer from 1-goal/2-goal tails into regulation ties to match empirical ~22-24% NHL OT rate),
    OT/SO resolution (+1 goal to OT winner), and Empty-Net Goal (ENG) probability on 1-goal regulation leads.
    """
    max_k = 12
    pmf_h = _poisson_pmf_vec(lam_h, max_k)
    pmf_a = _poisson_pmf_vec(lam_a, max_k)
    joint = pmf_h[:, :, None] * pmf_a[:, None, :]

    # Apply Dixon-Coles / score-effects tie inflation: increase diagonal (ties) by (1 + tie_boost)
    # and renormalize each game's joint PMF so probabilities sum to 1.0 cleanly.
    if tie_boost > 0.0:
        diag_idx = np.arange(max_k + 1)
        joint[:, diag_idx, diag_idx] *= 1.0 + tie_boost
        joint /= np.sum(joint, axis=(1, 2), keepdims=True)

    h_idx = np.arange(max_k + 1)[:, None]
    a_idx = np.arange(max_k + 1)[None, :]
    diff = h_idx - a_idx
    tot = h_idx + a_idx

    p_reg_h_win_2p = np.sum(joint[:, diff >= 2], axis=1)
    p_reg_h_win_1 = np.sum(joint[:, diff == 1], axis=1)
    p_reg_tie = np.sum(joint[:, diff == 0], axis=1)
    p_reg_a_win_1 = np.sum(joint[:, diff == -1], axis=1)
    p_reg_a_win_2p = np.sum(joint[:, diff <= -2], axis=1)

    # OT/SO win split: gently tilted toward team with higher lambda
    p_ot_h = np.clip(0.5 + 0.08 * (lam_h - lam_a), 0.38, 0.62)

    p_home_ml = np.clip(p_reg_h_win_2p + p_reg_h_win_1 + p_reg_tie * p_ot_h, 0.01, 0.99)

    # Puck Line -1.5 (win by 2+): reg win by 2+ OR reg win by 1 + ENG
    p_home_pl = np.clip(p_reg_h_win_2p + p_reg_h_win_1 * en_rate, 0.01, 0.99)
    p_away_pl = np.clip(p_reg_a_win_2p + p_reg_a_win_1 * en_rate, 0.01, 0.99)

    # Expected final total from adjusted joint PMF + OT (+1 on ties) + ENG (+1 on 1-goal games with prob en_rate)
    exp_reg_tot = np.sum(joint * tot[None, :, :], axis=(1, 2))
    exp_final_tot = exp_reg_tot + p_reg_tie + (p_reg_h_win_1 + p_reg_a_win_1) * en_rate

    decided = actual_h != actual_a
    y_ml = (actual_h[decided] > actual_a[decided]).astype(np.float64)
    p_ml_d = p_home_ml[decided]

    y_h_pl = ((actual_h - actual_a) >= 2).astype(np.float64)
    y_a_pl = ((actual_a - actual_h) >= 2).astype(np.float64)

    ml_logloss = -float(np.mean(y_ml * np.log(p_ml_d) + (1.0 - y_ml) * np.log(1.0 - p_ml_d)))
    ml_brier = float(np.mean((p_ml_d - y_ml) ** 2))
    pl_brier = 0.5 * (
        float(np.mean((p_home_pl - y_h_pl) ** 2)) + float(np.mean((p_away_pl - y_a_pl) ** 2))
    )
    actual_tot = actual_h + actual_a + (actual_h == actual_a).astype(np.float64)
    tot_mae = float(np.mean(np.abs(exp_final_tot - actual_tot)))
    margin_mae = float(np.mean(np.abs((lam_h - lam_a) - (actual_h - actual_a))))

    return {
        "n_games": int(len(actual_h)),
        "ml_logloss": round(ml_logloss, 5),
        "ml_brier": round(ml_brier, 5),
        "pl_brier": round(pl_brier, 5),
        "pred_h_pl_rate": round(float(np.mean(p_home_pl)) * 100.0, 2),
        "actual_h_pl_rate": round(float(np.mean(y_h_pl)) * 100.0, 2),
        "pred_a_pl_rate": round(float(np.mean(p_away_pl)) * 100.0, 2),
        "actual_a_pl_rate": round(float(np.mean(y_a_pl)) * 100.0, 2),
        "pred_ot_rate": round(float(np.mean(p_reg_tie)) * 100.0, 2),
        "actual_ot_rate": round(float(np.mean(actual_ot)) * 100.0, 2),
        "tot_mae": round(tot_mae, 4),
        "margin_mae": round(margin_mae, 4),
        "pred_avg_tot": round(float(np.mean(exp_final_tot)), 3),
        "actual_avg_tot": round(float(np.mean(actual_tot)), 3),
    }


def build_lagging_dataset(df: pl.DataFrame) -> list[dict]:
    """Build strictly pre-game lagging features for every NHL regular-season game."""
    rows_out: list[dict] = []
    for season, sdf in df.group_by("season", maintain_order=True):
        season_int = int(season[0]) if isinstance(season, tuple) else int(season)
        # Per-team running history within this season (strictly prior games only)
        team_hist: dict[str, list[dict]] = defaultdict(list)
        last_date: dict[str, datetime] = {}

        # Also track running league averages strictly from prior games in the season
        lg_gf_sum = 0.0
        lg_xgf_sum = 0.0
        lg_team_games = 0

        for r in sdf.iter_rows(named=True):
            ht = str(r["playerTeam"])
            at = str(r["opposingTeam"])
            gdate = datetime.strptime(str(r["gameDate"]), "%Y%m%d")

            h_rest = (gdate - last_date[ht]).days - 1 if ht in last_date else 3
            a_rest = (gdate - last_date[at]).days - 1 if at in last_date else 3
            h_b2b = 1 if h_rest == 0 else 0
            a_b2b = 1 if a_rest == 0 else 0

            h_hist = team_hist[ht]
            a_hist = team_hist[at]

            # Only score games once both teams have >= 8 games in the season (standard early-season burn-in)
            if len(h_hist) >= 8 and len(a_hist) >= 8 and lg_team_games >= 40:
                lg_g = lg_gf_sum / lg_team_games
                lg_xg = lg_xgf_sum / lg_team_games

                def _agg(hist: list[dict], key: str, last_n: int | None = None) -> float:
                    sub = hist[-last_n:] if last_n else hist
                    return sum(x[key] for x in sub) / len(sub)

                rows_out.append(
                    {
                        "season": season_int,
                        "lg_g": lg_g,
                        "lg_xg": lg_xg,
                        "h_gp": len(h_hist),
                        "a_gp": len(a_hist),
                        "h_b2b": h_b2b,
                        "a_b2b": a_b2b,
                        "h_gf": _agg(h_hist, "gf60"),
                        "h_ga": _agg(h_hist, "ga60"),
                        "h_xgf": _agg(h_hist, "xgf60"),
                        "h_xga": _agg(h_hist, "xga60"),
                        "h_gf_l10": _agg(h_hist, "gf60", 10),
                        "h_ga_l10": _agg(h_hist, "ga60", 10),
                        "h_xgf_l10": _agg(h_hist, "xgf60", 10),
                        "h_xga_l10": _agg(h_hist, "xga60", 10),
                        "a_gf": _agg(a_hist, "gf60"),
                        "a_ga": _agg(a_hist, "ga60"),
                        "a_xgf": _agg(a_hist, "xgf60"),
                        "a_xga": _agg(a_hist, "xga60"),
                        "a_gf_l10": _agg(a_hist, "gf60", 10),
                        "a_ga_l10": _agg(a_hist, "ga60", 10),
                        "a_xgf_l10": _agg(a_hist, "xgf60", 10),
                        "a_xga_l10": _agg(a_hist, "xga60", 10),
                        "actual_h": float(r["goalsFor"]),
                        "actual_a": float(r["goalsAgainst"]),
                        "actual_ot": 1.0 if float(r["iceTime"]) > 3605.0 else 0.0,
                    }
                )

            # Update histories AFTER recording pre-game features (zero leakage)
            ice_hrs = max(0.85, float(r["iceTime"]) / 3600.0)
            h_gf60 = float(r["goalsFor"]) / ice_hrs
            h_ga60 = float(r["goalsAgainst"]) / ice_hrs
            h_xgf60 = float(r["flurryScoreVenueAdjustedxGoalsFor"]) / ice_hrs
            h_xga60 = float(r["flurryScoreVenueAdjustedxGoalsAgainst"]) / ice_hrs

            team_hist[ht].append({"gf60": h_gf60, "ga60": h_ga60, "xgf60": h_xgf60, "xga60": h_xga60})
            team_hist[at].append({"gf60": h_ga60, "ga60": h_gf60, "xgf60": h_xga60, "xga60": h_xgf60})
            last_date[ht] = gdate
            last_date[at] = gdate
            lg_gf_sum += h_gf60 + h_ga60
            lg_xgf_sum += h_xgf60 + h_xga60
            lg_team_games += 2

    return rows_out


def predict_lambdas(
    data: list[dict],
    *,
    xg_weight: float,
    recent_weight: float,
    off_shrink: float,
    def_shrink: float,
    hia: float,
    b2b_pen: float,
    reg_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(data)
    lam_h = np.zeros(n)
    lam_a = np.zeros(n)
    act_h = np.zeros(n)
    act_a = np.zeros(n)
    act_ot = np.zeros(n)

    for i, d in enumerate(data):
        lg = d["lg_g"]
        # Blend xG (rescaled to league goal mean so xG scale drift doesn't bias totals) with actual goals
        xg_ratio = lg / max(1.5, d["lg_xg"])

        def _rate(g_s: float, g_r: float, xg_s: float, xg_r: float) -> float:
            g_b = (1.0 - recent_weight) * g_s + recent_weight * g_r
            xg_b = ((1.0 - recent_weight) * xg_s + recent_weight * xg_r) * xg_ratio
            return xg_weight * xg_b + (1.0 - xg_weight) * g_b

        h_off = lg + off_shrink * (_rate(d["h_gf"], d["h_gf_l10"], d["h_xgf"], d["h_xgf_l10"]) - lg)
        h_def = lg + def_shrink * (_rate(d["h_ga"], d["h_ga_l10"], d["h_xga"], d["h_xga_l10"]) - lg)
        a_off = lg + off_shrink * (_rate(d["a_gf"], d["a_gf_l10"], d["a_xgf"], d["a_xgf_l10"]) - lg)
        a_def = lg + def_shrink * (_rate(d["a_ga"], d["a_ga_l10"], d["a_xga"], d["a_xga_l10"]) - lg)

        # Multiplicative/additive goal expectation per team
        exp_h = ((h_off + a_def) / 2.0) + (hia / 2.0) - (b2b_pen * d["h_b2b"]) + (0.35 * b2b_pen * d["a_b2b"])
        exp_a = ((a_off + h_def) / 2.0) - (hia / 2.0) - (b2b_pen * d["a_b2b"]) + (0.35 * b2b_pen * d["h_b2b"])

        lam_h[i] = max(1.2, exp_h * reg_scale)
        lam_a[i] = max(1.2, exp_a * reg_scale)
        act_h[i] = d["actual_h"]
        act_a[i] = d["actual_a"]
        act_ot[i] = d["actual_ot"]

    return lam_h, lam_a, act_h, act_a, act_ot


def main() -> None:
    df = _load_moneypuck_games(min_season=2021)
    print(f"Loaded {df.height} NHL regular-season games (2021..2026).")
    dataset = build_lagging_dataset(df)
    train = [d for d in dataset if d["season"] <= 2024]
    test_25 = [d for d in dataset if d["season"] == 2025]
    test_26 = [d for d in dataset if d["season"] == 2026]
    test_oos = test_25 + test_26
    print(f"Train (2021-2024): {len(train)} games | OOS Test (2025): {len(test_25)} | OOS Test (2026): {len(test_26)}")

    # 1. Baseline: naive league average (no team skill, only static HIA=0.20)
    base_lam_h, base_lam_a, ah, aa, aot = predict_lambdas(
        test_oos, xg_weight=0.5, recent_weight=0.0, off_shrink=0.0, def_shrink=0.0, hia=0.20, b2b_pen=0.0, reg_scale=0.96
    )
    baseline_res = _eval_poisson_ot_en(base_lam_h, base_lam_a, ah, aa, aot, en_rate=0.32, tie_boost=0.35)
    print("\n[Baseline OOS 2025-2026 (League Avg Only)]:", baseline_res)

    # 2. Grid search strictly on TRAIN (2021-2024) minimizing combined ML logloss + total MAE + PL Brier
    best_cfg = None
    best_loss = 999.0
    for xg_w in (0.50, 0.65, 0.80):
        for rec_w in (0.15, 0.25, 0.35):
            for off_s in (0.55, 0.70, 0.85):
                for def_s in (0.50, 0.65, 0.80):
                    for hia in (0.16, 0.22, 0.28):
                        for b2b in (0.12, 0.18, 0.24):
                            lh, la, th, ta, tot_ot = predict_lambdas(
                                train,
                                xg_weight=xg_w,
                                recent_weight=rec_w,
                                off_shrink=off_s,
                                def_shrink=def_s,
                                hia=hia,
                                b2b_pen=b2b,
                                reg_scale=0.96,
                            )
                            res = _eval_poisson_ot_en(lh, la, th, ta, tot_ot, en_rate=0.32, tie_boost=0.35)
                            loss = res["ml_logloss"] + 0.10 * res["tot_mae"] + 0.5 * res["pl_brier"]
                            if loss < best_loss:
                                best_loss = loss
                                best_cfg = {
                                    "xg_weight": xg_w,
                                    "recent_weight": rec_w,
                                    "off_shrink": off_s,
                                    "def_shrink": def_s,
                                    "hia": hia,
                                    "b2b_pen": b2b,
                                }

    # Fine-tune reg_scale, en_rate & tie_boost strictly on TRAIN so avg total, OT rate, and PL rates calibrate cleanly
    best_sim = None
    best_sim_err = 999.0
    for reg_s in (0.94, 0.96, 0.975, 0.99, 1.00):
        for en_r in (0.20, 0.25, 0.30, 0.35):
            for tb in (0.25, 0.35, 0.42, 0.50):
                lh, la, th, ta, tot_ot = predict_lambdas(train, reg_scale=reg_s, **best_cfg)
                res = _eval_poisson_ot_en(lh, la, th, ta, tot_ot, en_rate=en_r, tie_boost=tb)
                tot_bias = abs(res["pred_avg_tot"] - res["actual_avg_tot"])
                ot_bias = abs(res["pred_ot_rate"] - res["actual_ot_rate"]) / 100.0
                pl_bias = (
                    abs(res["pred_h_pl_rate"] - res["actual_h_pl_rate"])
                    + abs(res["pred_a_pl_rate"] - res["actual_a_pl_rate"])
                ) / 100.0
                err = (
                    res["ml_logloss"]
                    + 0.20 * res["tot_mae"]
                    + 0.6 * res["pl_brier"]
                    + 0.25 * tot_bias
                    + 0.8 * ot_bias
                    + 0.8 * pl_bias
                )
                if err < best_sim_err:
                    best_sim_err = err
                    best_sim = {"reg_scale": reg_s, "en_rate": en_r, "tie_boost": tb, "train_res": res}

    print("\n[Best Train (2021-2024) Config]:", best_cfg, {k: v for k, v in best_sim.items() if k != "train_res"})
    print("[Train Metrics]:", best_sim["train_res"])

    # 3. Strictly Out-of-Sample Evaluation on 2025, 2026, and Combined 2025-2026
    for label, subset in (("OOS 2025", test_25), ("OOS 2026", test_26), ("OOS Combined 2025-2026", test_oos)):
        if not subset:
            continue
        lh, la, th, ta, tot_ot = predict_lambdas(subset, reg_scale=best_sim["reg_scale"], **best_cfg)
        res = _eval_poisson_ot_en(lh, la, th, ta, tot_ot, en_rate=best_sim["en_rate"], tie_boost=best_sim["tie_boost"])
        print(f"[{label}]:", res)


if __name__ == "__main__":
    main()
