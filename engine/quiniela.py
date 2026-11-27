"""Quantitative NFL Noviquiniela probability engine driven by EDGE.QUANT full-game, 1H, and PBP models."""

from __future__ import annotations

import zlib
from typing import Any

import numpy as np

from engine.probability import (
    DEFAULT_SIMULATIONS,
    MARGIN_STD_1H_BY_SPORT,
    MARGIN_STD_BY_SPORT,
    OPENING_PRIOR_WEIGHT,
    STUDENT_T_DF_BY_SPORT,
    TOTAL_STD_1H_BY_SPORT,
    TOTAL_STD_BY_SPORT,
    _student_t_sample,
)

# Empirical NFL priors (out-of-sample constants calibrated on 285-game nflverse PBP)
NFL_DEFAULT_QUARTER_SHARES = (0.205, 0.295, 0.215, 0.285)
NFL_AVG_PTS_PER_TD_GAME_RATIO = 8.98  # Empirical 45.96 pts / 5.12 TDs (accounts for FGs, XPs, 2pt, safeties)
NFL_FIRST_SCORE_OTHER_PROB = 0.018  # Safety / defensive anomaly / rare outcome


def _round_probs_to_100(raw_probs: list[float]) -> list[float]:
    """Round probability percentages to 1 decimal place while summing cleanly to 100.0."""
    if not raw_probs:
        return []
    total = sum(raw_probs)
    if total <= 0:
        eq = round(100.0 / len(raw_probs), 1)
        return [eq for _ in raw_probs]
    scaled = [round((p / total) * 100.0, 1) for p in raw_probs]
    diff = round(100.0 - sum(scaled), 1)
    if diff != 0.0:
        max_idx = max(range(len(scaled)), key=lambda i: scaled[i])
        scaled[max_idx] = round(max(0.0, scaled[max_idx] + diff), 1)
    return scaled


def compute_nfl_quiniela_game(
    *,
    game_id: str,
    home_team: str,
    away_team: str,
    commence_time: str,
    fair_home_spread: float,
    fair_total: float,
    fair_home_spread_1h: float,
    fair_total_1h: float,
    opening_home_spread: float | None = None,
    opening_total: float | None = None,
    opening_home_spread_1h: float | None = None,
    opening_total_1h: float | None = None,
    home_profile: dict[str, Any] | None = None,
    away_profile: dict[str, Any] | None = None,
    n_sims: int = DEFAULT_SIMULATIONS,
) -> dict[str, Any]:
    """
    Build coherent NFL Noviquiniela probabilities for a single scheduled NFL matchup:
      1. Winning margin bands (default 1-4 / 5-9 / 10+)
      2. Halftime / Full-time double result (HT/FT via correlated 1H + 2H)
      3. Total touchdowns (0-2 / 3 / 4 / 5 / 6 / 7+)
      4. Total points (0-34 / 35-41 / 42-48 / 49-55 / 56+)
      5. First-half total points (0-17 / 18-21 / 22-25 / 26-29 / 30+)
      6. First score of the game (Away TD / Away FG / Home TD / Home FG / Otros)
      7. Highest scoring quarter (1.° / 2.° / 3.° / 4.° / Empate)
    Also returns exact underlying model parameters so the frontend can recompute custom ranges live.
    """
    eff_spread = (
        (1.0 - OPENING_PRIOR_WEIGHT) * float(fair_home_spread) + OPENING_PRIOR_WEIGHT * float(opening_home_spread)
        if opening_home_spread is not None
        else float(fair_home_spread)
    )
    eff_total = (
        (1.0 - OPENING_PRIOR_WEIGHT) * float(fair_total) + OPENING_PRIOR_WEIGHT * float(opening_total)
        if opening_total is not None
        else float(fair_total)
    )
    eff_spread_1h = (
        (1.0 - OPENING_PRIOR_WEIGHT) * float(fair_home_spread_1h) + OPENING_PRIOR_WEIGHT * float(opening_home_spread_1h)
        if opening_home_spread_1h is not None
        else float(fair_home_spread_1h)
    )
    eff_total_1h = (
        (1.0 - OPENING_PRIOR_WEIGHT) * float(fair_total_1h) + OPENING_PRIOR_WEIGHT * float(opening_total_1h)
        if opening_total_1h is not None
        else float(fair_total_1h)
    )

    mu_full = -eff_spread
    mu_1h = -eff_spread_1h
    mu_2h = mu_full - mu_1h

    df = STUDENT_T_DF_BY_SPORT["NFL"]
    sigma_full = MARGIN_STD_BY_SPORT["NFL"]
    sigma_1h = MARGIN_STD_1H_BY_SPORT["NFL"]
    # Variance split: Var(H1 + H2) = Var(H1) + Var(H2) => sigma_2h = sqrt(max(25, sigma_full^2 - sigma_1h^2))
    sigma_2h = float(np.sqrt(max(25.0, sigma_full**2 - sigma_1h**2)))
    sigma_tot_full = TOTAL_STD_BY_SPORT["NFL"]
    sigma_tot_1h = TOTAL_STD_1H_BY_SPORT["NFL"]

    seed_str = f"quiniela_nfl:{game_id}:{eff_spread:.2f}:{eff_total:.2f}:{eff_spread_1h:.2f}:{eff_total_1h:.2f}"
    rng = np.random.default_rng(zlib.crc32(seed_str.encode("utf-8")) & 0xFFFFFFFF)

    # Correlated 1H + 2H margins (exact FT = H1 + H2)
    h1_margin = np.rint(_student_t_sample(rng, mu_1h, sigma_1h, df, n_sims))
    h2_margin = np.rint(_student_t_sample(rng, mu_2h, sigma_2h, df, n_sims))
    ft_margin = h1_margin + h2_margin

    # Overtime tie resolution for winning-margin & ML probabilities (NFL OT almost never ends tied, ~0.4%)
    ot_ties = ft_margin == 0
    ft_margin_resolved = ft_margin.copy()
    if np.any(ot_ties):
        n_ties = int(np.sum(ot_ties))
        p_home_ot = 0.5 + min(0.12, max(-0.12, mu_full * 0.015))
        ot_home_wins = rng.random(n_ties) < p_home_ot
        ot_mags = rng.choice(np.array([3.0, 3.0, 6.0]), size=n_ties)
        ft_margin_resolved[ot_ties] = np.where(ot_home_wins, ot_mags, -ot_mags)

    p_home_win = float(np.mean(ft_margin_resolved > 0))
    p_away_win = 1.0 - p_home_win

    # Full-game & 1H total simulations
    sim_tot_full = np.maximum(6.0, np.rint(_student_t_sample(rng, eff_total, sigma_tot_full, df, n_sims)))
    sim_tot_1h = np.maximum(0.0, np.rint(_student_t_sample(rng, eff_total_1h, sigma_tot_1h, df, n_sims)))

    # 1. Winning margin (default Noviquiniela bands: 1-4, 5-9, 10+)
    wm_raw = [
        float(np.mean((ft_margin_resolved <= -1) & (ft_margin_resolved >= -4))),
        float(np.mean((ft_margin_resolved <= -5) & (ft_margin_resolved >= -9))),
        float(np.mean(ft_margin_resolved <= -10)),
        float(np.mean((ft_margin_resolved >= 1) & (ft_margin_resolved <= 4))),
        float(np.mean((ft_margin_resolved >= 5) & (ft_margin_resolved <= 9))),
        float(np.mean(ft_margin_resolved >= 10)),
    ]
    wm_pcts = _round_probs_to_100(wm_raw)

    # 2. Halftime / Full-time (HT/FT): AWAY-AWAY, AWAY-HOME, HOME-AWAY, HOME-HOME, OTROS (HT tie or FT tie)
    aa = (h1_margin < 0) & (ft_margin_resolved < 0)
    ah = (h1_margin < 0) & (ft_margin_resolved > 0)
    ha = (h1_margin > 0) & (ft_margin_resolved < 0)
    hh = (h1_margin > 0) & (ft_margin_resolved > 0)
    otros = ~(aa | ah | ha | hh)  # Primarily HT ties (h1_margin == 0)
    htft_pcts = _round_probs_to_100(
        [
            float(np.mean(aa)),
            float(np.mean(ah)),
            float(np.mean(ha)),
            float(np.mean(hh)),
            float(np.mean(otros)),
        ]
    )

    # 3. Total Touchdowns (anchored to eff_total + team TD profiles from nflverse PBP)
    base_tds_from_total = max(2.2, eff_total / NFL_AVG_PTS_PER_TD_GAME_RATIO)
    h_td_pg = float(home_profile["td_per_game"]) if (home_profile and home_profile.get("td_per_game")) else 2.55
    a_td_pg = float(away_profile["td_per_game"]) if (away_profile and away_profile.get("td_per_game")) else 2.55
    expected_total_tds = round(0.75 * base_tds_from_total + 0.25 * (h_td_pg + a_td_pg), 2)
    sim_tds = rng.poisson(lam=expected_total_tds, size=n_sims)
    td_pcts = _round_probs_to_100(
        [
            float(np.mean(sim_tds <= 2)),
            float(np.mean(sim_tds == 3)),
            float(np.mean(sim_tds == 4)),
            float(np.mean(sim_tds == 5)),
            float(np.mean(sim_tds == 6)),
            float(np.mean(sim_tds >= 7)),
        ]
    )

    # 4. Total points (default Noviquiniela bands: 0-34, 35-41, 42-48, 49-55, 56+)
    tp_pcts = _round_probs_to_100(
        [
            float(np.mean(sim_tot_full <= 34)),
            float(np.mean((sim_tot_full >= 35) & (sim_tot_full <= 41))),
            float(np.mean((sim_tot_full >= 42) & (sim_tot_full <= 48))),
            float(np.mean((sim_tot_full >= 49) & (sim_tot_full <= 55))),
            float(np.mean(sim_tot_full >= 56)),
        ]
    )

    # 5. First-half total points (default bands: 0-17, 18-21, 22-25, 26-29, 30+)
    tp1h_pcts = _round_probs_to_100(
        [
            float(np.mean(sim_tot_1h <= 17)),
            float(np.mean((sim_tot_1h >= 18) & (sim_tot_1h <= 21))),
            float(np.mean((sim_tot_1h >= 22) & (sim_tot_1h <= 25))),
            float(np.mean((sim_tot_1h >= 26) & (sim_tot_1h <= 29))),
            float(np.mean(sim_tot_1h >= 30)),
        ]
    )

    # 6. First score of the game (Away TD, Away FG, Home TD, Home FG, Otros)
    h_td_share = float(home_profile["td_drive_share"]) if (home_profile and home_profile.get("td_drive_share")) else 0.62
    a_td_share = float(away_profile["td_drive_share"]) if (away_profile and away_profile.get("td_drive_share")) else 0.62
    h_fs_rate = float(home_profile["first_score_rate"]) if (home_profile and home_profile.get("first_score_rate")) else 0.50
    a_fs_rate = float(away_profile["first_score_rate"]) if (away_profile and away_profile.get("first_score_rate")) else 0.50

    # First-score probability leans smoothly toward stronger team (45% ML prob + 35% 0.50 coin-toss + 20% historical rate)
    hist_home_fs = h_fs_rate / max(0.01, h_fs_rate + a_fs_rate)
    p_home_first = min(0.75, max(0.25, 0.45 * p_home_win + 0.35 * 0.50 + 0.20 * hist_home_fs))
    p_away_first = 1.0 - p_home_first

    non_other = 1.0 - NFL_FIRST_SCORE_OTHER_PROB
    fs_pcts = _round_probs_to_100(
        [
            non_other * p_away_first * a_td_share,
            non_other * p_away_first * (1.0 - a_td_share),
            non_other * p_home_first * h_td_share,
            non_other * p_home_first * (1.0 - h_td_share),
            NFL_FIRST_SCORE_OTHER_PROB,
        ]
    )

    # 7. Highest scoring quarter (1.°, 2.°, 3.°, 4.°, EMPATE) via discrete NFL TD(7)/FG(3) scoring events
    if home_profile and away_profile and home_profile.get("q2_share") and away_profile.get("q2_share"):
        q_raw = [
            (float(home_profile["q1_share"]) + float(away_profile["q1_share"])) / 2.0,
            (float(home_profile["q2_share"]) + float(away_profile["q2_share"])) / 2.0,
            (float(home_profile["q3_share"]) + float(away_profile["q3_share"])) / 2.0,
            (float(home_profile["q4_share"]) + float(away_profile["q4_share"])) / 2.0,
        ]
        q_sum = sum(q_raw)
        q_shares = [round(v / q_sum, 4) for v in q_raw] if q_sum > 0 else list(NFL_DEFAULT_QUARTER_SHARES)
    else:
        q_shares = list(NFL_DEFAULT_QUARTER_SHARES)

    avg_td_share = (h_td_share + a_td_share) / 2.0
    avg_pts_per_score = 7.0 * avg_td_share + 3.0 * (1.0 - avg_td_share)
    q_scores = np.zeros((4, n_sims), dtype=np.int32)
    for qi in range(4):
        lam_scores = max(0.35, (eff_total * q_shares[qi]) / avg_pts_per_score)
        n_scores = rng.poisson(lam=lam_scores, size=n_sims)
        n_tds_q = rng.binomial(n_scores, avg_td_share)
        n_fgs_q = n_scores - n_tds_q
        q_scores[qi] = n_tds_q * 7 + n_fgs_q * 3

    max_q_val = np.max(q_scores, axis=0)
    is_max = q_scores == max_q_val
    num_max = np.sum(is_max, axis=0)
    hq_pcts = _round_probs_to_100(
        [
            float(np.mean((num_max == 1) & is_max[0])),
            float(np.mean((num_max == 1) & is_max[1])),
            float(np.mean((num_max == 1) & is_max[2])),
            float(np.mean((num_max == 1) & is_max[3])),
            float(np.mean(num_max >= 2)),
        ]
    )

    proj_home = round((eff_total + mu_full) / 2.0, 1)
    proj_away = round((eff_total - mu_full) / 2.0, 1)
    proj_home_1h = round((eff_total_1h + mu_1h) / 2.0, 1)
    proj_away_1h = round((eff_total_1h - mu_1h) / 2.0, 1)

    return {
        "game_id": game_id,
        "sport": "NFL",
        "home_team": home_team,
        "away_team": away_team,
        "commence_time": commence_time,
        "params": {
            "eff_home_spread": round(eff_spread, 2),
            "eff_total": round(eff_total, 1),
            "eff_home_spread_1h": round(eff_spread_1h, 2),
            "eff_total_1h": round(eff_total_1h, 1),
            "projected_home_pts": proj_home,
            "projected_away_pts": proj_away,
            "projected_home_1h": proj_home_1h,
            "projected_away_1h": proj_away_1h,
            "home_win_prob_pct": round(p_home_win * 100.0, 1),
            "away_win_prob_pct": round(p_away_win * 100.0, 1),
            "expected_total_tds": expected_total_tds,
            "home_td_drive_share": round(h_td_share, 4),
            "away_td_drive_share": round(a_td_share, 4),
            "home_first_score_prob": round(p_home_first, 4),
            "quarter_shares": q_shares,
        },
        "defaults": {
            "winning_margin": wm_pcts,
            "ht_ft": htft_pcts,
            "total_tds": td_pcts,
            "total_points": tp_pcts,
            "total_points_1h": tp1h_pcts,
            "first_score": fs_pcts,
            "highest_quarter": hq_pcts,
        },
    }
