"""Joint Student-t (NFL/NBA) & Poisson+OT/Empty-Net (NHL) Monte Carlo (10,000 trials) score simulation deriving Moneyline, Spread/Puck Line, Over/Under, EV%, 0.25x Kelly, and 3-pillar confluence."""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import numpy as np

# Empirically calibrated NHL Poisson+OT/Empty-Net constants (walk-forward 2021-2024 -> 2025-2026 OOS)
NHL_TIE_BOOST = 0.42
NHL_EMPTY_NET_RATE = 0.35
NHL_OT_LAMBDA_TILT = 0.08
NHL_MAX_REG_GOALS = 12

# Empirical long-term standard deviations (out-of-sample constants, never fit to current data)
# NBA calibrated to 2024-27 regular-season OOS margin RMSE (~13.5-14.4 pts)
MARGIN_STD_BY_SPORT: dict[str, float] = {
    "NFL": 13.5,
    "NBA": 13.8,
}

TOTAL_STD_BY_SPORT: dict[str, float] = {
    "NFL": 13.8,
    "NBA": 19.5,
}

# Empirical First-Half (1H) standard deviations (~sigma_full / sqrt(2))
MARGIN_STD_1H_BY_SPORT: dict[str, float] = {
    "NFL": 9.6,
    "NBA": 9.8,
}

TOTAL_STD_1H_BY_SPORT: dict[str, float] = {
    "NFL": 9.8,
    "NBA": 13.8,
}

# Student-t degrees of freedom (heavier tails in NFL for blowouts, mild tails in NBA)
STUDENT_T_DF_BY_SPORT: dict[str, float] = {
    "NFL": 8.0,
    "NBA": 12.0,
}

DEFAULT_SIMULATIONS = 10_000
QUARTER_KELLY_MULTIPLIER = 0.25
MAX_KELLY_UNITS = 1.5
# Bayesian prior anchored strictly to the OPENING line (never current line) for Monte Carlo probability smoothing.
# NBA uses a stronger market prior (0.65) calibrated to empirical model-vs-market convergence so EV% and Kelly stay honest.
OPENING_PRIOR_WEIGHT = 0.15
OPENING_PRIOR_WEIGHT_BY_SPORT: dict[str, float] = {
    "NFL": 0.15,
    "NBA": 0.65,
    "NHL": 0.15,
}


@dataclass(frozen=True)
class JointSimulationResult:
    simulations: int
    projected_home_pts: float
    projected_away_pts: float
    home_win_prob_pct: float
    away_win_prob_pct: float
    home_fair_ml_odds: int
    away_fair_ml_odds: int


@dataclass(frozen=True)
class ProbabilityMetrics:
    simulations: int
    side_odds: float
    implied_prob_pct: float
    cover_prob_pct: float
    push_prob_pct: float
    ev_pct: float
    kelly_units: float
    confluence_score: int  # 0, 1, 2, or 3 (Línea Real + Sharp Money + RLM)
    confluence_pillars: dict[str, bool]
    confluence_label: str
    confidence_score: int  # 0..95 composite conviction score
    confidence_tier: str  # 'very_high' | 'high' | 'medium' | 'low'
    confidence_label: str
    verdict: str  # 'PICK' | 'MAYBE' | 'SKIP'
    verdict_reason: str


def american_to_decimal_profit(odds: float) -> float:
    """Return net profit multiplier `b` per 1 unit staked (e.g., -110 -> 0.9091, +105 -> 1.05)."""
    if odds == 0:
        return 100.0 / 110.0
    if odds < 0:
        return 100.0 / abs(odds)
    return odds / 100.0


def prob_to_american_odds(prob: float) -> int:
    """Convert win probability (0..1) to vig-free American Moneyline odds."""
    p = min(0.99, max(0.01, prob))
    if p >= 0.5:
        return int(round(-100.0 * p / (1.0 - p)))
    return int(round(100.0 * (1.0 - p) / p))


def american_to_implied_prob(odds: float | None) -> float | None:
    """Convert American odds to raw implied probability (0..1)."""
    if odds is None or odds == 0:
        return None
    if odds < 0:
        return abs(odds) / (abs(odds) + 100.0)
    return 100.0 / (odds + 100.0)


def no_vig_implied_probs(home_odds: float | None, away_odds: float | None) -> tuple[float | None, float | None]:
    """Return vig-free (home_prob_pct, away_prob_pct) in 0..100 scale from two-way American odds."""
    ph = american_to_implied_prob(home_odds)
    pa = american_to_implied_prob(away_odds)
    if ph is None or pa is None or (ph + pa) <= 0:
        return None, None
    tot = ph + pa
    return round((ph / tot) * 100.0, 2), round((pa / tot) * 100.0, 2)


def compute_moneyline_ev(win_prob_pct: float, market_odds: float | None) -> float | None:
    """Compute Moneyline EV% given simulated win probability (%) and American market odds."""
    if market_odds is None or market_odds == 0:
        return None
    p_win = min(0.995, max(0.005, win_prob_pct / 100.0))
    b = american_to_decimal_profit(float(market_odds))
    ev = (p_win * b) - (1.0 - p_win)
    return round(ev * 100.0, 2)


def _nhl_lambdas_from_spread_total(
    fair_home_spread: float,
    fair_total: float,
    opening_home_spread: float | None = None,
    opening_total: float | None = None,
    lambda_home: float | None = None,
    lambda_away: float | None = None,
    opening_home_ml_prob: float | None = None,
) -> tuple[float, float]:
    """Derive coherent regulation (lambda_home, lambda_away) for NHL Poisson+OT/EN simulation."""
    if lambda_home is not None and lambda_away is not None:
        lh = float(lambda_home)
        la = float(lambda_away)
    else:
        # Reverse-map expected final total (~reg_sum + 0.36 OT/EN) and margin into regulation lambdas
        reg_sum = max(3.6, float(fair_total) - 0.36)
        margin = -float(fair_home_spread)
        lh = (reg_sum + margin) / 2.0
        la = (reg_sum - margin) / 2.0

    # Gentle 15% Bayesian prior anchored strictly to OPENING Moneyline probability (never current line)
    # Maps opening win prob delta (~17% win prob per goal of lambda margin in NHL)
    if opening_home_ml_prob is not None and 5.0 <= opening_home_ml_prob <= 95.0:
        open_margin_est = ((float(opening_home_ml_prob) - 50.0) / 100.0) / 0.165
        cur_margin = lh - la
        cur_sum = lh + la
        blended_margin = (1.0 - OPENING_PRIOR_WEIGHT) * cur_margin + OPENING_PRIOR_WEIGHT * open_margin_est
        lh = (cur_sum + blended_margin) / 2.0
        la = (cur_sum - blended_margin) / 2.0

    # Gentle 15% Bayesian prior on opening total if provided (strictly opening line, never current)
    if opening_total is not None and opening_total > 2.5:
        open_reg_sum = max(3.6, float(opening_total) - 0.36)
        cur_sum = max(2.0, lh + la)
        blended_sum = (1.0 - OPENING_PRIOR_WEIGHT) * cur_sum + OPENING_PRIOR_WEIGHT * open_reg_sum
        scale = blended_sum / cur_sum
        lh *= scale
        la *= scale

    return max(1.20, min(5.50, lh)), max(1.20, min(5.50, la))


def simulate_nhl_joint_goals(
    lambda_home: float,
    lambda_away: float,
    opening_total: float | None = None,
    opening_home_ml_prob: float | None = None,
    n_sims: int = DEFAULT_SIMULATIONS,
) -> tuple[np.ndarray, np.ndarray, JointSimulationResult]:
    """
    10,000-trial discrete NHL Monte Carlo using calibrated Dixon-Coles tie-boosted Poisson
    + Empty-Net Goal (ENG on 1-goal regulation leads) + OT/SO resolution (+1 goal to winner).
    Produces coherent final (home_goals, away_goals) arrays for ML, Puck Line (±1.5), and O/U.
    """
    lh, la = _nhl_lambdas_from_spread_total(
        fair_home_spread=-(lambda_home - lambda_away),
        fair_total=(lambda_home + lambda_away) + 0.36,
        opening_total=opening_total,
        lambda_home=lambda_home,
        lambda_away=lambda_away,
        opening_home_ml_prob=opening_home_ml_prob,
    )

    k_max = NHL_MAX_REG_GOALS
    ks = np.arange(k_max + 1, dtype=np.float64)
    log_fact = np.array([math.lgamma(k + 1) for k in range(k_max + 1)], dtype=np.float64)
    pmf_h = np.exp(ks * math.log(lh) - lh - log_fact)
    pmf_a = np.exp(ks * math.log(la) - la - log_fact)
    joint = np.outer(pmf_h, pmf_a)
    diag = np.arange(k_max + 1)
    joint[diag, diag] *= 1.0 + NHL_TIE_BOOST
    joint /= np.sum(joint)

    flat_cdf = np.cumsum(joint.ravel())
    flat_cdf[-1] = 1.0

    seed_bytes = f"nhl_joint:{lh:.3f}:{la:.3f}".encode("utf-8")
    rng = np.random.default_rng(zlib.crc32(seed_bytes) & 0xFFFFFFFF)

    u = rng.random(n_sims)
    flat_idx = np.searchsorted(flat_cdf, u, side="right")
    flat_idx = np.minimum(flat_idx, (k_max + 1) * (k_max + 1) - 1)
    home_goals = (flat_idx // (k_max + 1)).astype(np.float64)
    away_goals = (flat_idx % (k_max + 1)).astype(np.float64)

    # 1. Empty-Net Goal on 1-goal regulation leads
    reg_diff = home_goals - away_goals
    u_en = rng.random(n_sims)
    home_eng = (reg_diff == 1) & (u_en < NHL_EMPTY_NET_RATE)
    away_eng = (reg_diff == -1) & (u_en < NHL_EMPTY_NET_RATE)
    home_goals = home_goals + home_eng.astype(np.float64)
    away_goals = away_goals + away_eng.astype(np.float64)

    # 2. Overtime / Shootout resolution on regulation ties (+1 goal to OT/SO winner)
    ties = reg_diff == 0
    p_ot_h = min(0.62, max(0.38, 0.5 + NHL_OT_LAMBDA_TILT * (lh - la)))
    u_ot = rng.random(n_sims)
    home_ot_win = ties & (u_ot < p_ot_h)
    away_ot_win = ties & (~home_ot_win)
    home_goals = home_goals + home_ot_win.astype(np.float64)
    away_goals = away_goals + away_ot_win.astype(np.float64)

    p_home = min(0.99, max(0.01, float(np.mean(home_goals > away_goals))))
    p_away = 1.0 - p_home

    summary = JointSimulationResult(
        simulations=n_sims,
        projected_home_pts=round(float(np.mean(home_goals)), 2),
        projected_away_pts=round(float(np.mean(away_goals)), 2),
        home_win_prob_pct=round(p_home * 100.0, 1),
        away_win_prob_pct=round(p_away * 100.0, 1),
        home_fair_ml_odds=prob_to_american_odds(p_home),
        away_fair_ml_odds=prob_to_american_odds(p_away),
    )
    return home_goals, away_goals, summary


def _student_t_sample(rng: np.random.Generator, loc: float, sigma: float, df: float, size: int) -> np.ndarray:
    """Draw variance-matched Student-t samples so Var(X) == sigma^2 while preserving heavy tails."""
    scale = sigma * np.sqrt((df - 2.0) / df)
    return loc + scale * rng.standard_t(df=df, size=size)


def _ev_and_kelly(p_win: float, p_push: float, p_loss: float, odds: float) -> tuple[float, float, float, float, float]:
    b = american_to_decimal_profit(odds)
    implied_prob = 1.0 / (1.0 + b)
    ev = (p_win * b) - p_loss
    ev_pct = round(ev * 100.0, 2)
    full_kelly_fraction = max(0.0, ev / b) if b > 0 else 0.0
    kelly_units = round(min(MAX_KELLY_UNITS, QUARTER_KELLY_MULTIPLIER * full_kelly_fraction * 100.0), 2)
    return (
        round(p_win * 100.0, 1),
        round(p_push * 100.0, 1),
        round(implied_prob * 100.0, 1),
        ev_pct,
        kelly_units,
    )


def simulate_joint_scores(
    sport: str,
    fair_home_spread: float,
    fair_total: float,
    opening_home_spread: float | None = None,
    opening_total: float | None = None,
    n_sims: int = DEFAULT_SIMULATIONS,
    period: str = "full",
    lambda_home: float | None = None,
    lambda_away: float | None = None,
    opening_home_ml_prob: float | None = None,
) -> tuple[np.ndarray, np.ndarray, JointSimulationResult]:
    """
    Jointly simulate 10,000 coherent (home_pts, away_pts) score pairs via Student-t (NFL/NBA)
    or calibrated Poisson+OT/Empty-Net (NHL). Derives Moneyline win probabilities, fair ML odds,
    and projected scores from one unified simulation.
    """
    sport_upper = sport.upper()
    if sport_upper == "NHL":
        lh, la = _nhl_lambdas_from_spread_total(
            fair_home_spread=fair_home_spread,
            fair_total=fair_total,
            opening_home_spread=opening_home_spread,
            opening_total=opening_total,
            lambda_home=lambda_home,
            lambda_away=lambda_away,
            opening_home_ml_prob=opening_home_ml_prob,
        )
        return simulate_nhl_joint_goals(lh, la, opening_total=None, n_sims=n_sims)
    df = STUDENT_T_DF_BY_SPORT.get(sport_upper, 10.0)
    is_1h = period == "1h"
    sigma_m = (
        MARGIN_STD_1H_BY_SPORT.get(sport_upper, 9.0)
        if is_1h
        else MARGIN_STD_BY_SPORT.get(sport_upper, 12.5)
    )
    sigma_t = (
        TOTAL_STD_1H_BY_SPORT.get(sport_upper, 11.5)
        if is_1h
        else TOTAL_STD_BY_SPORT.get(sport_upper, 16.0)
    )

    prior_w = OPENING_PRIOR_WEIGHT_BY_SPORT.get(sport_upper, OPENING_PRIOR_WEIGHT)
    eff_spread = (
        (1.0 - prior_w) * float(fair_home_spread) + prior_w * float(opening_home_spread)
        if opening_home_spread is not None
        else float(fair_home_spread)
    )
    eff_total = (
        (1.0 - prior_w) * float(fair_total) + prior_w * float(opening_total)
        if opening_total is not None
        else float(fair_total)
    )
    expected_home_margin = -eff_spread

    seed_prefix = "joint_1h" if is_1h else "joint"
    seed_bytes = f"{seed_prefix}:{sport_upper}:{eff_spread:.2f}:{eff_total:.2f}".encode("utf-8")
    rng = np.random.default_rng(zlib.crc32(seed_bytes) & 0xFFFFFFFF)

    sim_margin = _student_t_sample(rng, expected_home_margin, sigma_m, df, n_sims)
    min_total = (3.0 if sport_upper == "NFL" else 65.0) if is_1h else (10.0 if sport_upper == "NFL" else 140.0)
    sim_total = np.maximum(
        min_total,
        _student_t_sample(rng, eff_total, sigma_t, df, n_sims),
    )

    home_pts = np.maximum(0.0, np.rint((sim_total + sim_margin) / 2.0))
    away_pts = np.maximum(0.0, np.rint((sim_total - sim_margin) / 2.0))

    # Overtime tie resolution (50/50 split on regulation ties -> exact ML win probabilities)
    ties = home_pts == away_pts
    n_ties = int(np.sum(ties))
    home_wins = float(np.sum(home_pts > away_pts)) + 0.5 * n_ties
    p_home = min(0.99, max(0.01, home_wins / n_sims))
    p_away = 1.0 - p_home

    summary = JointSimulationResult(
        simulations=n_sims,
        projected_home_pts=round(float(np.mean(home_pts)), 1),
        projected_away_pts=round(float(np.mean(away_pts)), 1),
        home_win_prob_pct=round(p_home * 100.0, 1),
        away_win_prob_pct=round(p_away * 100.0, 1),
        home_fair_ml_odds=prob_to_american_odds(p_home),
        away_fair_ml_odds=prob_to_american_odds(p_away),
    )
    return home_pts, away_pts, summary


def simulate_spread_probability(
    sport: str,
    side_fair_line: float,
    side_market_line: float,
    side_odds: float | None = -110.0,
    opening_side_line: float | None = None,
    n_sims: int = DEFAULT_SIMULATIONS,
    period: str = "full",
    fair_total: float | None = None,
    lambda_side: float | None = None,
    lambda_opp: float | None = None,
    opening_side_ml_prob: float | None = None,
) -> tuple[float, float, float, float, float]:
    """Run 10,000 Student-t (NFL/NBA) or Poisson+OT/EN (NHL) Monte Carlo trials for Spread/Puck Line coverage."""
    sport_upper = sport.upper()
    odds = float(side_odds) if side_odds is not None and side_odds != 0 else -110.0
    if sport_upper == "NHL":
        lh, la = _nhl_lambdas_from_spread_total(
            fair_home_spread=side_fair_line,
            fair_total=fair_total if fair_total is not None else 6.1,
            lambda_home=lambda_side,
            lambda_away=lambda_opp,
            opening_home_ml_prob=opening_side_ml_prob,
        )
        side_goals, opp_goals, _ = simulate_nhl_joint_goals(lh, la, n_sims=n_sims)
        ats_result = (side_goals - opp_goals) + float(side_market_line)
        return _ev_and_kelly(
            float(np.mean(ats_result > 0)),
            float(np.mean(ats_result == 0)),
            float(np.mean(ats_result < 0)),
            odds,
        )
    is_1h = period == "1h"
    sigma = (
        MARGIN_STD_1H_BY_SPORT.get(sport_upper, 9.0)
        if is_1h
        else MARGIN_STD_BY_SPORT.get(sport_upper, 12.5)
    )
    df = STUDENT_T_DF_BY_SPORT.get(sport_upper, 10.0)

    prior_w = OPENING_PRIOR_WEIGHT_BY_SPORT.get(sport_upper, OPENING_PRIOR_WEIGHT)
    effective_fair = (
        (1.0 - prior_w) * float(side_fair_line) + prior_w * float(opening_side_line)
        if opening_side_line is not None
        else float(side_fair_line)
    )
    expected_side_margin = -effective_fair
    seed_prefix = "spread_1h_t" if is_1h else "spread_t"
    seed_bytes = f"{seed_prefix}:{sport_upper}:{effective_fair:.2f}:{side_market_line:.2f}".encode("utf-8")
    rng = np.random.default_rng(zlib.crc32(seed_bytes) & 0xFFFFFFFF)

    int_margins = np.rint(_student_t_sample(rng, expected_side_margin, sigma, df, n_sims))
    ats_result = int_margins + float(side_market_line)

    return _ev_and_kelly(
        float(np.mean(ats_result > 0)),
        float(np.mean(ats_result == 0)),
        float(np.mean(ats_result < 0)),
        odds,
    )


def simulate_total_probability(
    sport: str,
    fair_total: float,
    market_total: float,
    side: str,  # 'over' | 'under'
    side_odds: float | None = -110.0,
    opening_total: float | None = None,
    n_sims: int = DEFAULT_SIMULATIONS,
    period: str = "full",
    lambda_home: float | None = None,
    lambda_away: float | None = None,
) -> tuple[float, float, float, float, float]:
    """Run 10,000 Student-t (NFL/NBA) or Poisson+OT/EN (NHL) Monte Carlo trials for Over/Under Total coverage."""
    sport_upper = sport.upper()
    odds = float(side_odds) if side_odds is not None and side_odds != 0 else -110.0
    if sport_upper == "NHL":
        lh, la = _nhl_lambdas_from_spread_total(
            fair_home_spread=0.0,
            fair_total=fair_total,
            opening_total=opening_total,
            lambda_home=lambda_home,
            lambda_away=lambda_away,
        )
        home_g, away_g, _ = simulate_nhl_joint_goals(lh, la, n_sims=n_sims)
        tot_g = home_g + away_g
        diff = (tot_g - float(market_total)) if side.lower() == "over" else (float(market_total) - tot_g)
        return _ev_and_kelly(
            float(np.mean(diff > 0)),
            float(np.mean(diff == 0)),
            float(np.mean(diff < 0)),
            odds,
        )
    is_1h = period == "1h"
    sigma = (
        TOTAL_STD_1H_BY_SPORT.get(sport_upper, 11.5)
        if is_1h
        else TOTAL_STD_BY_SPORT.get(sport_upper, 16.0)
    )
    df = STUDENT_T_DF_BY_SPORT.get(sport_upper, 10.0)

    prior_w = OPENING_PRIOR_WEIGHT_BY_SPORT.get(sport_upper, OPENING_PRIOR_WEIGHT)
    effective_fair = (
        (1.0 - prior_w) * float(fair_total) + prior_w * float(opening_total)
        if opening_total is not None
        else float(fair_total)
    )
    seed_prefix = "total_1h_t" if is_1h else "total_t"
    seed_bytes = f"{seed_prefix}:{sport_upper}:{side}:{effective_fair:.2f}:{market_total:.2f}".encode("utf-8")
    rng = np.random.default_rng(zlib.crc32(seed_bytes) & 0xFFFFFFFF)

    int_totals = np.rint(_student_t_sample(rng, effective_fair, sigma, df, n_sims))
    if side.lower() == "over":
        diff = int_totals - float(market_total)
    else:
        diff = float(market_total) - int_totals

    return _ev_and_kelly(
        float(np.mean(diff > 0)),
        float(np.mean(diff == 0)),
        float(np.mean(diff < 0)),
        odds,
    )


def _evaluate_confluence_and_verdict(
    *,
    cover_pct: float,
    push_pct: float,
    implied_pct: float,
    ev_pct: float,
    kelly_u: float,
    odds: float,
    tier: int,
    fair_edge_ok: bool,
    rlm_detected: bool,
    sharp_money_detected: bool,
    injury_shock: bool,
    recommended_side_injured: bool,
    opposing_market_team: str | None,
    opposing_signals_label: str | None,
    n_sims: int,
) -> ProbabilityMetrics:
    pillars = {
        "fair_line": bool(fair_edge_ok),
        "sharp_money": bool(sharp_money_detected),
        "rlm": bool(rlm_detected),
    }
    score = int(pillars["fair_line"]) + int(pillars["sharp_money"]) + int(pillars["rlm"])
    pos_ev = max(0.0, float(ev_pct))

    if injury_shock:
        verdict = "SKIP"
        confidence_tier = "low"
        confidence_score = 0
        confidence_label = "Bloqueada"
        label = f"{score}/3 · Bloqueada (Injury Shock)"
        reason = "Bloqueada por Injury Shock (movimiento abrupto en <15 min)"
        kelly_u = 0.0
    elif score == 3 and ev_pct > 0.0 and not opposing_signals_label:
        verdict = "PICK"
        confidence_tier = "very_high"
        confidence_score = int(min(95, round(88.0 + min(7.0, pos_ev * 0.6))))
        confidence_label = "Confianza Muy Alta · EV+"
        label = f"3/3 · Confianza Muy Alta · EV+ ({confidence_score}%)"
        if recommended_side_injured:
            reason = f"Confluencia completa 3/3 (+{ev_pct:.1f}% EV) — confirmar alineación por lesión antes de entrar (1.0u)"
        else:
            reason = f"Confluencia completa 3/3: Línea Real + Sharp + RLM (+{ev_pct:.1f}% EV) · Apuesta recomendada 1.0u"
    elif score == 2 and not opposing_signals_label:
        if not pillars["fair_line"]:
            verdict = "PICK"
            confidence_tier = "high"
            confidence_score = 72
            confidence_label = "Confianza Alta · Mercado"
            label = f"2/3 · Confianza Alta · Solo Mercado ({confidence_score}%)"
            reason = "Sharp Money + RLM coinciden en este lado (sin ventaja en Línea Real) · Apuesta media unidad (0.5u)"
            if kelly_u <= 0.0:
                kelly_u = 0.5
        elif ev_pct > 0.0:
            missing = "RLM" if not pillars["rlm"] else "Sharp Money"
            verdict = "PICK"
            confidence_tier = "high"
            confidence_score = int(min(84, round(74.0 + min(10.0, pos_ev * 0.8))))
            confidence_label = "Confianza Alta · EV+"
            label = f"2/3 · Confianza Alta · EV+ ({confidence_score}%)"
            if recommended_side_injured:
                reason = f"2 de 3 pilares (+{ev_pct:.1f}% EV, falta {missing}) · Revisar lesión antes de entrar (0.75u)"
            else:
                reason = f"2 de 3 pilares a favor (+{ev_pct:.1f}% EV, falta {missing}) · Pick recomendado (0.75u)"
        else:
            verdict = "MAYBE"
            confidence_tier = "medium"
            confidence_score = 58
            confidence_label = "Hay valor · 0.5u"
            label = f"2/3 · Hay valor en línea · 0.5u ({confidence_score}%)"
            reason = "2 de 3 pilares a favor pero el momio actual reduce el EV · Evalúa media unidad (0.5u) o mejor momio"
            kelly_u = min(kelly_u, 0.5) if kelly_u > 0 else 0.0
    elif tier == 0 or ev_pct <= 0.0 or opposing_signals_label:
        verdict = "SKIP"
        confidence_tier = "low"
        if opposing_signals_label:
            confidence_score = 32
        elif score == 1:
            confidence_score = 42
        else:
            confidence_score = 25 if ev_pct > 0.0 else 18
        confidence_label = "Pasar"
        label = f"{score}/3 · Pasar"
        if opposing_market_team and opposing_signals_label:
            reason = f"Conflicto: {opposing_signals_label} a favor de {opposing_market_team}"
        else:
            reason = "Sin confluencia suficiente o ventaja demasiado pequeña"
        kelly_u = 0.0
    else:
        verdict = "MAYBE"
        confidence_tier = "medium"
        confidence_score = int(min(68, round(56.0 + min(12.0, pos_ev * 0.9))))
        confidence_label = "Hay valor · 0.5u"
        label = f"1/3 · Hay valor · Media unidad ({confidence_score}%)"
        reason = f"Hay valor estadístico (+{ev_pct:.1f}% EV en Línea Real, sin RLM/Sharp) · Apuesta media unidad (0.5u)"

    return ProbabilityMetrics(
        simulations=n_sims,
        side_odds=odds,
        implied_prob_pct=implied_pct,
        cover_prob_pct=cover_pct,
        push_prob_pct=push_pct,
        ev_pct=ev_pct,
        kelly_units=kelly_u,
        confluence_score=score,
        confluence_pillars=pillars,
        confluence_label=label,
        confidence_score=confidence_score,
        confidence_tier=confidence_tier,
        confidence_label=confidence_label,
        verdict=verdict,
        verdict_reason=reason,
    )


def compute_signal_verdict(
    sport: str,
    side_fair_line: float,
    side_market_line: float,
    side_odds: float | None,
    tier: int,
    injury_shock: bool,
    recommended_side_injured: bool,
    rlm_detected: bool,
    sharp_money_detected: bool,
    fair_edge_ok: bool | None = None,
    opening_side_line: float | None = None,
    opposing_market_team: str | None = None,
    opposing_signals_label: str | None = None,
    n_sims: int = DEFAULT_SIMULATIONS,
    period: str = "full",
    fair_total: float | None = None,
    lambda_side: float | None = None,
    lambda_opp: float | None = None,
    opening_side_ml_prob: float | None = None,
) -> ProbabilityMetrics:
    """Compute spread/puck-line probability, 3-pillar confluence (3/3, 2/3, 1/3), and PICK/MAYBE/SKIP verdict."""
    odds = float(side_odds) if side_odds is not None and side_odds != 0 else -110.0
    cover_pct, push_pct, implied_pct, ev_pct, kelly_u = simulate_spread_probability(
        sport=sport,
        side_fair_line=side_fair_line,
        side_market_line=side_market_line,
        side_odds=odds,
        opening_side_line=opening_side_line,
        n_sims=n_sims,
        period=period,
        fair_total=fair_total,
        lambda_side=lambda_side,
        lambda_opp=lambda_opp,
        opening_side_ml_prob=opening_side_ml_prob,
    )
    edge_ok = fair_edge_ok if fair_edge_ok is not None else (tier in (1, 2))
    return _evaluate_confluence_and_verdict(
        cover_pct=cover_pct,
        push_pct=push_pct,
        implied_pct=implied_pct,
        ev_pct=ev_pct,
        kelly_u=kelly_u,
        odds=odds,
        tier=tier,
        fair_edge_ok=edge_ok,
        rlm_detected=rlm_detected,
        sharp_money_detected=sharp_money_detected,
        injury_shock=injury_shock,
        recommended_side_injured=recommended_side_injured,
        opposing_market_team=opposing_market_team,
        opposing_signals_label=opposing_signals_label,
        n_sims=n_sims,
    )


def compute_total_verdict(
    sport: str,
    fair_total: float,
    market_total: float,
    side: str,  # 'over' | 'under'
    side_odds: float | None,
    tier: int,
    fair_edge_ok: bool,
    injury_shock: bool,
    any_team_injured: bool,
    rlm_detected: bool,
    sharp_money_detected: bool,
    opening_total: float | None = None,
    opposing_side_label: str | None = None,
    opposing_signals_label: str | None = None,
    n_sims: int = DEFAULT_SIMULATIONS,
    period: str = "full",
    lambda_home: float | None = None,
    lambda_away: float | None = None,
) -> ProbabilityMetrics:
    """Compute Over/Under probability, 3-pillar confluence (3/3, 2/3, 1/3), and PICK/MAYBE/SKIP verdict."""
    odds = float(side_odds) if side_odds is not None and side_odds != 0 else -110.0
    cover_pct, push_pct, implied_pct, ev_pct, kelly_u = simulate_total_probability(
        sport=sport,
        fair_total=fair_total,
        market_total=market_total,
        side=side,
        side_odds=odds,
        opening_total=opening_total,
        n_sims=n_sims,
        period=period,
        lambda_home=lambda_home,
        lambda_away=lambda_away,
    )
    return _evaluate_confluence_and_verdict(
        cover_pct=cover_pct,
        push_pct=push_pct,
        implied_pct=implied_pct,
        ev_pct=ev_pct,
        kelly_u=kelly_u,
        odds=odds,
        tier=tier,
        fair_edge_ok=fair_edge_ok,
        rlm_detected=rlm_detected,
        sharp_money_detected=sharp_money_detected,
        injury_shock=injury_shock,
        recommended_side_injured=any_team_injured,
        opposing_market_team=opposing_side_label,
        opposing_signals_label=opposing_signals_label,
        n_sims=n_sims,
    )


def compute_moneyline_verdict(
    win_prob_pct: float,
    side_odds: float | None,
    tier: int,
    fair_edge_ok: bool,
    injury_shock: bool,
    recommended_side_injured: bool,
    rlm_detected: bool,
    sharp_money_detected: bool,
    opposing_market_team: str | None = None,
    opposing_signals_label: str | None = None,
    n_sims: int = DEFAULT_SIMULATIONS,
) -> ProbabilityMetrics:
    """Compute Moneyline EV, 0.25x Kelly, 3-pillar confluence, and PICK/MAYBE/SKIP verdict across NFL/NBA/NHL."""
    odds = float(side_odds) if side_odds is not None and side_odds != 0 else -110.0
    p_win = min(0.99, max(0.01, win_prob_pct / 100.0))
    cover_pct, push_pct, implied_pct, ev_pct, kelly_u = _ev_and_kelly(p_win, 0.0, 1.0 - p_win, odds)
    return _evaluate_confluence_and_verdict(
        cover_pct=cover_pct,
        push_pct=push_pct,
        implied_pct=implied_pct,
        ev_pct=ev_pct,
        kelly_u=kelly_u,
        odds=odds,
        tier=tier,
        fair_edge_ok=fair_edge_ok,
        rlm_detected=rlm_detected,
        sharp_money_detected=sharp_money_detected,
        injury_shock=injury_shock,
        recommended_side_injured=recommended_side_injured,
        opposing_market_team=opposing_market_team,
        opposing_signals_label=opposing_signals_label,
        n_sims=n_sims,
    )
