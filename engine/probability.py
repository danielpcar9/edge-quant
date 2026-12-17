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
# Exact net expected OT/SO + 1-goal Empty-Net increment of the discrete Poisson+OT/EN model over (lam_h + lam_a)
# near NHL league average (~+0.223 OT/SO + 0.100 1-goal ENG - 0.035 tie-boost shift = +0.288 ~ 0.29).
NHL_EXPECTED_OT_EN_DELTA = 0.29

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
# Bayesian prior anchored to the live consensus line (never stale opening lines after injuries/steam)
# for probability smoothing. Walk-forward OOS calibrated priors (Entrega B): NFL=0.65, NBA=0.65, NHL=0.60.
OPENING_PRIOR_WEIGHT = 0.15
OPENING_PRIOR_WEIGHT_BY_SPORT: dict[str, float] = {
    "NFL": 0.65,
    "NBA": 0.65,
    "NHL": 0.60,
}
_NHL_LOG_FACT: tuple[float, ...] = tuple(math.lgamma(k + 1) for k in range(NHL_MAX_REG_GOALS + 1))


def _student_t_cdf_exact(t: float, df: float) -> float:
    """Closed-form exact Student-t CDF for integer df (no SciPy dependency)."""
    if df > 200.0:
        return max(0.0, min(1.0, 0.5 * (1.0 + math.erf(t / math.sqrt(2.0)))))
    n = max(1, int(round(df)))
    if n % 2 == 0:
        m = n // 2
        denom = t * t + n
        x = t / math.sqrt(denom)
        one_minus_x2 = n / denom
        term = 1.0
        acc = 1.0
        for k in range(1, m):
            term *= ((2 * k - 1) / (2 * k)) * one_minus_x2
            acc += term
        return max(0.0, min(1.0, 0.5 + 0.5 * x * acc))

    theta = math.atan(t / math.sqrt(n))
    if n == 1:
        return max(0.0, min(1.0, 0.5 + theta / math.pi))
    cos_th = math.cos(theta)
    sin_th = math.sin(theta)
    cos2 = cos_th * cos_th
    term = 1.0
    acc = 1.0
    for k in range(1, (n - 1) // 2):
        term *= ((2 * k) / (2 * k + 1)) * cos2
        acc += term
    return max(0.0, min(1.0, 0.5 + (theta + sin_th * cos_th * acc) / math.pi))


def expected_nhl_final_goals(lambda_home: float, lambda_away: float) -> float:
    """
    Exact discrete expectation E[H_final + A_final] under the calibrated tie-boosted regulation Poisson
    + OT/SO (+1 on regulation ties) + Empty-Net (+1 on NHL_EMPTY_NET_RATE of 1-goal regulation leads) PMF.
    Matches simulate_nhl_joint_goals and nhl_total_over_prob_exact 1:1 with zero OT/EN double-counting.
    """
    lh = max(0.4, float(lambda_home))
    la = max(0.4, float(lambda_away))
    log_lh = math.log(lh)
    log_la = math.log(la)
    pmf_h = [math.exp(k * log_lh - lh - _NHL_LOG_FACT[k]) for k in range(NHL_MAX_REG_GOALS + 1)]
    pmf_a = [math.exp(k * log_la - la - _NHL_LOG_FACT[k]) for k in range(NHL_MAX_REG_GOALS + 1)]

    norm = 0.0
    exp_tot = 0.0
    tie_mult = 1.0 + NHL_TIE_BOOST
    for h in range(NHL_MAX_REG_GOALS + 1):
        ph = pmf_h[h]
        for a in range(NHL_MAX_REG_GOALS + 1):
            w = ph * pmf_a[a] * (tie_mult if h == a else 1.0)
            norm += w
            d = abs(h - a)
            extra = 1.0 if d == 0 else (NHL_EMPTY_NET_RATE if d == 1 else 0.0)
            exp_tot += w * (h + a + extra)
    return (exp_tot / norm) if norm > 0.0 else (lh + la + NHL_EXPECTED_OT_EN_DELTA)


def nhl_total_over_prob_exact(reg_sum: float, share_h: float, total_line: float) -> float:
    """Return conditional no-push Over probability under the exact NHL Poisson+OT/EN PMF."""
    safe_sum = max(1.0, float(reg_sum))
    sh = min(0.75, max(0.25, float(share_h)))
    lh = max(0.4, safe_sum * sh)
    la = max(0.4, safe_sum * (1.0 - sh))
    log_lh = math.log(lh)
    log_la = math.log(la)
    pmf_h = [math.exp(k * log_lh - lh - _NHL_LOG_FACT[k]) for k in range(NHL_MAX_REG_GOALS + 1)]
    pmf_a = [math.exp(k * log_la - la - _NHL_LOG_FACT[k]) for k in range(NHL_MAX_REG_GOALS + 1)]

    line = float(total_line)
    p_over = 0.0
    p_under = 0.0
    tie_mult = 1.0 + NHL_TIE_BOOST
    for h in range(NHL_MAX_REG_GOALS + 1):
        ph = pmf_h[h]
        for a in range(NHL_MAX_REG_GOALS + 1):
            w = ph * pmf_a[a] * (tie_mult if h == a else 1.0)
            d = h - a
            rt = h + a
            if d == 0:
                ft = rt + 1
                if ft > line:
                    p_over += w
                elif ft < line:
                    p_under += w
            elif d == 1 or d == -1:
                ft_en = rt + 1
                if ft_en > line:
                    p_over += w * NHL_EMPTY_NET_RATE
                elif ft_en < line:
                    p_under += w * NHL_EMPTY_NET_RATE
                if rt > line:
                    p_over += w * (1.0 - NHL_EMPTY_NET_RATE)
                elif rt < line:
                    p_under += w * (1.0 - NHL_EMPTY_NET_RATE)
            else:
                if rt > line:
                    p_over += w
                elif rt < line:
                    p_under += w

    denom = p_over + p_under
    return (p_over / denom) if denom > 0.0 else 0.5


def invert_nhl_reg_sum_for_total(
    total_line: float,
    over_prob_pct: float | None = None,
    share_h: float = 0.5,
) -> float:
    """Invert (total_line, no_vig_over_prob_pct) to exact regulation Poisson sum via bisection."""
    target = min(0.92, max(0.08, (float(over_prob_pct) if over_prob_pct is not None else 50.0) / 100.0))
    lo, hi = 2.4, 11.0
    for _ in range(26):
        mid = 0.5 * (lo + hi)
        if nhl_total_over_prob_exact(mid, share_h, total_line) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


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
    odds_missing: bool = False  # True when the side had no real market price (forced SKIP, never -110)
    fair_missing: bool = False  # True when no model fair line exists (forced SKIP, never pick'em 0.0 / 50/50)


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


def model_projected_scores(
    fair_home_spread: float | None,
    fair_total: float | None,
    decimals: int = 1,
) -> tuple[float | None, float | None]:
    """Pure-model (home, away) score implied by the fair spread and fair total, with no market prior.

    Display only: the simulated projected scores and win probabilities keep blending the live line
    (OPENING_PRIOR_WEIGHT_BY_SPORT) exactly as before.
    """
    if fair_home_spread is None or fair_total is None:
        return None, None
    s, t = float(fair_home_spread), float(fair_total)
    if not (math.isfinite(s) and math.isfinite(t)):
        return None, None
    return round(max(0.0, (t - s) / 2.0), decimals), round(max(0.0, (t + s) / 2.0), decimals)


def _nhl_lambdas_from_spread_total(
    fair_home_spread: float,
    fair_total: float,
    opening_home_spread: float | None = None,
    opening_total: float | None = None,
    lambda_home: float | None = None,
    lambda_away: float | None = None,
    opening_home_ml_prob: float | None = None,
    opening_total_over_prob: float | None = None,
    prior_weight: float | None = None,
) -> tuple[float, float]:
    """Derive coherent regulation (lambda_home, lambda_away) for NHL Poisson+OT/EN simulation."""
    if lambda_home is not None and lambda_away is not None:
        lh = float(lambda_home)
        la = float(lambda_away)
    else:
        # Reverse-map expected final total (~reg_sum + NHL_EXPECTED_OT_EN_DELTA) and margin into regulation lambdas
        reg_sum = max(3.6, float(fair_total) - NHL_EXPECTED_OT_EN_DELTA)
        margin = -float(fair_home_spread)
        lh = (reg_sum + margin) / 2.0
        la = (reg_sum - margin) / 2.0

    prior_w = (
        float(prior_weight)
        if prior_weight is not None
        else OPENING_PRIOR_WEIGHT_BY_SPORT.get("NHL", OPENING_PRIOR_WEIGHT)
    )

    # Bayesian prior anchored to live Moneyline probability (~16.5% win prob per goal of lambda margin in NHL)
    if opening_home_ml_prob is not None and 5.0 <= opening_home_ml_prob <= 95.0:
        open_margin_est = ((float(opening_home_ml_prob) - 50.0) / 100.0) / 0.165
        cur_margin = lh - la
        cur_sum = lh + la
        blended_margin = (1.0 - prior_w) * cur_margin + prior_w * open_margin_est
        lh = (cur_sum + blended_margin) / 2.0
        la = (cur_sum - blended_margin) / 2.0

    # Option A: Exact Poisson+OT/EN PMF inversion of (total_line, no_vig_over_prob_pct)
    if opening_total is not None and opening_total > 2.5:
        cur_sum = max(2.0, lh + la)
        share_h = min(0.75, max(0.25, lh / cur_sum))
        open_reg_sum = invert_nhl_reg_sum_for_total(
            float(opening_total),
            over_prob_pct=opening_total_over_prob,
            share_h=share_h,
        )
        blended_sum = (1.0 - prior_w) * cur_sum + prior_w * open_reg_sum
        scale = blended_sum / cur_sum
        lh *= scale
        la *= scale

    return max(1.20, min(5.50, lh)), max(1.20, min(5.50, la))


def nhl_final_goal_pmf(lambda_home: float, lambda_away: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact discrete PMF of the FINAL NHL score (home_goals, away_goals, prob) under the calibrated tie-boosted
    regulation Poisson (Dixon-Coles NHL_TIE_BOOST, 0..NHL_MAX_REG_GOALS each) + Empty-Net (+1 to the leader on
    NHL_EMPTY_NET_RATE of 1-goal regulation leads) + OT/SO (+1 to the winner on regulation ties, home share
    clamp(0.5 + NHL_OT_LAMBDA_TILT * (lh - la), 0.38, 0.62)). Same states and weights as
    `nhl_total_over_prob_exact` / `expected_nhl_final_goals` and `frontend/src/utils/lineModel.ts`
    (`evaluateNhlDiscreteLine`); probabilities sum to 1 and no final state is a tie.
    """
    lh = float(lambda_home)
    la = float(lambda_away)
    k_max = NHL_MAX_REG_GOALS
    ks = np.arange(k_max + 1, dtype=np.float64)
    log_fact = np.array([math.lgamma(k + 1) for k in range(k_max + 1)], dtype=np.float64)
    pmf_h = np.exp(ks * math.log(lh) - lh - log_fact)
    pmf_a = np.exp(ks * math.log(la) - la - log_fact)
    joint = np.outer(pmf_h, pmf_a)
    diag = np.arange(k_max + 1)
    joint[diag, diag] *= 1.0 + NHL_TIE_BOOST
    joint /= np.sum(joint)

    p_ot_h = min(0.62, max(0.38, 0.5 + NHL_OT_LAMBDA_TILT * (lh - la)))
    hs: list[float] = []
    as_: list[float] = []
    ps: list[float] = []
    for h in range(k_max + 1):
        for a in range(k_max + 1):
            w = float(joint[h, a])
            d = h - a
            if d == 0:
                hs += [h + 1.0, float(h)]
                as_ += [float(a), a + 1.0]
                ps += [w * p_ot_h, w * (1.0 - p_ot_h)]
            elif d == 1:
                hs += [h + 1.0, float(h)]
                as_ += [float(a), float(a)]
                ps += [w * NHL_EMPTY_NET_RATE, w * (1.0 - NHL_EMPTY_NET_RATE)]
            elif d == -1:
                hs += [float(h), float(h)]
                as_ += [a + 1.0, float(a)]
                ps += [w * NHL_EMPTY_NET_RATE, w * (1.0 - NHL_EMPTY_NET_RATE)]
            else:
                hs.append(float(h))
                as_.append(float(a))
                ps.append(w)
    return np.array(hs), np.array(as_), np.array(ps)


def _pmf_win_push_loss(result: np.ndarray, probs: np.ndarray) -> tuple[float, float, float]:
    """(P(result > 0), P(result == 0), P(result < 0)) of a settled-bet margin over the exact PMF."""
    p_win = float(np.sum(probs[result > 1e-9]))
    p_loss = float(np.sum(probs[result < -1e-9]))
    return p_win, max(0.0, 1.0 - p_win - p_loss), p_loss


def simulate_nhl_joint_goals(
    lambda_home: float,
    lambda_away: float,
    opening_total: float | None = None,
    opening_home_ml_prob: float | None = None,
    n_sims: int = DEFAULT_SIMULATIONS,
    opening_total_over_prob: float | None = None,
    prior_weight: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, JointSimulationResult]:
    """
    Exact (no Monte Carlo) NHL joint final-score distribution: calibrated Dixon-Coles tie-boosted Poisson
    + Empty-Net Goal (ENG on 1-goal regulation leads) + OT/SO resolution (+1 goal to winner), after the
    market prior of `_nhl_lambdas_from_spread_total`. Returns (home_goals, away_goals, probs, summary): the
    support of the final-score PMF and its probabilities (ALWAYS weight by `probs`; never take plain means).
    `n_sims` is kept for call compatibility only (the result is exact and deterministic).
    """
    _ = n_sims
    lh, la = _nhl_lambdas_from_spread_total(
        fair_home_spread=-(lambda_home - lambda_away),
        fair_total=(lambda_home + lambda_away) + NHL_EXPECTED_OT_EN_DELTA,
        opening_total=opening_total,
        lambda_home=lambda_home,
        lambda_away=lambda_away,
        opening_home_ml_prob=opening_home_ml_prob,
        opening_total_over_prob=opening_total_over_prob,
        prior_weight=prior_weight,
    )
    home_goals, away_goals, probs = nhl_final_goal_pmf(lh, la)
    p_home = min(0.99, max(0.01, float(np.sum(probs[home_goals > away_goals]))))
    p_away = 1.0 - p_home

    summary = JointSimulationResult(
        simulations=0,
        projected_home_pts=round(float(np.dot(probs, home_goals)), 2),
        projected_away_pts=round(float(np.dot(probs, away_goals)), 2),
        home_win_prob_pct=round(p_home * 100.0, 1),
        away_win_prob_pct=round(p_away * 100.0, 1),
        home_fair_ml_odds=prob_to_american_odds(p_home),
        away_fair_ml_odds=prob_to_american_odds(p_away),
    )
    return home_goals, away_goals, probs, summary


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
    opening_total_over_prob: float | None = None,
    prior_weight: float | None = None,
) -> tuple[np.ndarray, np.ndarray, JointSimulationResult]:
    """
    Jointly evaluate coherent (home_pts, away_pts) score pairs via Student-t (NFL/NBA)
    or calibrated Poisson+OT/Empty-Net (NHL). Derives Moneyline win probabilities (exact
    Student-t CDF with 50/50 tie split for NFL/NBA), fair ML odds, and projected scores.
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
            opening_total_over_prob=opening_total_over_prob,
            prior_weight=prior_weight,
        )
        home_g, away_g, _probs, nhl_summary = simulate_nhl_joint_goals(lh, la, opening_total=None, n_sims=n_sims)
        return home_g, away_g, nhl_summary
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

    prior_w = (
        float(prior_weight)
        if prior_weight is not None
        else OPENING_PRIOR_WEIGHT_BY_SPORT.get(sport_upper, OPENING_PRIOR_WEIGHT)
    )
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

    # Exact Student-t CDF Moneyline probability (50/50 split on integer-rounded 0-margin ties)
    scale_m = sigma_m * math.sqrt((df - 2.0) / df)
    p_home_exact = 1.0 - 0.5 * (
        _student_t_cdf_exact((0.5 - expected_home_margin) / scale_m, df)
        + _student_t_cdf_exact((-0.5 - expected_home_margin) / scale_m, df)
    )
    p_home = min(0.99, max(0.01, p_home_exact))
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
    prior_weight: float | None = None,
) -> tuple[float, float, float, float, float]:
    """Compute Spread (exact Student-t CDF for NFL/NBA) or Puck Line (exact Poisson+OT/EN PMF for NHL) cover probability."""
    sport_upper = sport.upper()
    odds = float(side_odds) if side_odds is not None and side_odds != 0 else -110.0
    if sport_upper == "NHL":
        lh, la = _nhl_lambdas_from_spread_total(
            fair_home_spread=side_fair_line,
            fair_total=fair_total if fair_total is not None else 6.1,
            lambda_home=lambda_side,
            lambda_away=lambda_opp,
            opening_home_ml_prob=opening_side_ml_prob,
            prior_weight=prior_weight,
        )
        side_goals, opp_goals, probs, _ = simulate_nhl_joint_goals(lh, la, n_sims=n_sims)
        ats_result = (side_goals - opp_goals) + float(side_market_line)
        return _ev_and_kelly(*_pmf_win_push_loss(ats_result, probs), odds)
    is_1h = period == "1h"
    sigma = (
        MARGIN_STD_1H_BY_SPORT.get(sport_upper, 9.0)
        if is_1h
        else MARGIN_STD_BY_SPORT.get(sport_upper, 12.5)
    )
    df = STUDENT_T_DF_BY_SPORT.get(sport_upper, 10.0)

    prior_w = (
        float(prior_weight)
        if prior_weight is not None
        else OPENING_PRIOR_WEIGHT_BY_SPORT.get(sport_upper, OPENING_PRIOR_WEIGHT)
    )
    effective_fair = (
        (1.0 - prior_w) * float(side_fair_line) + prior_w * float(opening_side_line)
        if opening_side_line is not None
        else float(side_fair_line)
    )
    expected_side_margin = -effective_fair
    scale = sigma * math.sqrt((df - 2.0) / df)
    neg_line = round(-float(side_market_line), 6)
    win_cut = math.floor(neg_line) + 0.5
    loss_cut = math.ceil(neg_line) - 0.5
    p_win = 1.0 - _student_t_cdf_exact((win_cut - expected_side_margin) / scale, df)
    p_loss = _student_t_cdf_exact((loss_cut - expected_side_margin) / scale, df)
    p_push = max(0.0, 1.0 - p_win - p_loss)

    return _ev_and_kelly(p_win, p_push, p_loss, odds)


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
    opening_total_over_prob: float | None = None,
    prior_weight: float | None = None,
) -> tuple[float, float, float, float, float]:
    """Compute Over/Under Total probability via exact Student-t CDF (NFL/NBA) or Poisson+OT/EN (NHL)."""
    sport_upper = sport.upper()
    odds = float(side_odds) if side_odds is not None and side_odds != 0 else -110.0
    if sport_upper == "NHL":
        lh, la = _nhl_lambdas_from_spread_total(
            fair_home_spread=0.0,
            fair_total=fair_total,
            opening_total=opening_total,
            lambda_home=lambda_home,
            lambda_away=lambda_away,
            opening_total_over_prob=opening_total_over_prob,
            prior_weight=prior_weight,
        )
        home_g, away_g, probs, _ = simulate_nhl_joint_goals(lh, la, n_sims=n_sims)
        tot_g = home_g + away_g
        diff = (tot_g - float(market_total)) if side.lower() == "over" else (float(market_total) - tot_g)
        return _ev_and_kelly(*_pmf_win_push_loss(diff, probs), odds)
    is_1h = period == "1h"
    sigma = (
        TOTAL_STD_1H_BY_SPORT.get(sport_upper, 11.5)
        if is_1h
        else TOTAL_STD_BY_SPORT.get(sport_upper, 16.0)
    )
    df = STUDENT_T_DF_BY_SPORT.get(sport_upper, 10.0)

    prior_w = (
        float(prior_weight)
        if prior_weight is not None
        else OPENING_PRIOR_WEIGHT_BY_SPORT.get(sport_upper, OPENING_PRIOR_WEIGHT)
    )
    effective_fair = (
        (1.0 - prior_w) * float(fair_total) + prior_w * float(opening_total)
        if opening_total is not None
        else float(fair_total)
    )
    scale = sigma * math.sqrt((df - 2.0) / df)
    mkt_tot = round(float(market_total), 6)
    over_cut = math.floor(mkt_tot) + 0.5
    under_cut = math.ceil(mkt_tot) - 0.5
    if side.lower() == "over":
        p_win = 1.0 - _student_t_cdf_exact((over_cut - effective_fair) / scale, df)
        p_loss = _student_t_cdf_exact((under_cut - effective_fair) / scale, df)
    else:
        p_win = _student_t_cdf_exact((under_cut - effective_fair) / scale, df)
        p_loss = 1.0 - _student_t_cdf_exact((over_cut - effective_fair) / scale, df)
    p_push = max(0.0, 1.0 - p_win - p_loss)

    return _ev_and_kelly(p_win, p_push, p_loss, odds)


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
    odds_missing: bool = False,
    fair_missing: bool = False,
) -> ProbabilityMetrics:
    pillars = {
        "fair_line": False if fair_missing else bool(fair_edge_ok),
        "sharp_money": bool(sharp_money_detected),
        "rlm": bool(rlm_detected),
    }
    score = int(pillars["fair_line"]) + int(pillars["sharp_money"]) + int(pillars["rlm"])
    pos_ev = max(0.0, float(ev_pct))

    if odds_missing:
        # Never price a pick at an assumed -110: without the real side price EV/Kelly are unknown -> SKIP
        verdict = "SKIP"
        confidence_tier = "low"
        confidence_score = 0
        confidence_label = "Sin momio"
        label = f"{score}/3 · Sin momio real"
        reason = "Sin momio real del lado en el mercado (no se asume -110) · Pasar"
        ev_pct = 0.0
        kelly_u = 0.0
    elif fair_missing:
        # Never assume pick'em (0.0 / 50/50) when no model fair line is available -> SKIP (EV/Kelly 0)
        verdict = "SKIP"
        confidence_tier = "low"
        confidence_score = 0
        confidence_label = "Sin línea del modelo"
        label = f"{score}/3 · Sin línea del modelo"
        reason = "Sin rating/fair disponible del modelo (no se asume pick'em 50/50) · Pasar"
        ev_pct = 0.0
        kelly_u = 0.0
    elif injury_shock:
        verdict = "SKIP"
        confidence_tier = "low"
        confidence_score = 0
        confidence_label = "Bloqueada"
        label = f"{score}/3 · Bloqueada (Injury Shock)"
        reason = "Bloqueada por Injury Shock (movimiento abrupto en <15 min)"
        kelly_u = 0.0
    elif score == 3 and not opposing_signals_label:
        if ev_pct > 0.0:
            verdict = "PICK"
            confidence_tier = "very_high"
            confidence_score = int(min(95, round(88.0 + min(7.0, pos_ev * 0.6))))
            confidence_label = "Confianza Muy Alta · EV+"
            label = f"3/3 · Confianza Muy Alta · EV+ ({confidence_score}%)"
            if recommended_side_injured:
                reason = f"Confluencia completa 3/3 (+{ev_pct:.1f}% EV) — confirmar alineación por lesión antes de entrar (1.0u)"
            else:
                reason = f"Confluencia completa 3/3: Línea Real + Sharp + RLM (+{ev_pct:.1f}% EV) · Apuesta recomendada 1.0u"
        else:
            verdict = "MAYBE"
            confidence_tier = "medium"
            confidence_score = 62
            confidence_label = "Hay valor · 0.5u"
            label = f"3/3 · Hay valor en línea · 0.5u ({confidence_score}%)"
            reason = "3 de 3 pilares a favor pero el momio actual reduce el EV · Evalúa media unidad (0.5u) o mejor momio"
            kelly_u = 0.0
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
            # Stake is the tier-1 0.75u that /api/signals/active and signals_log both carry for 2/3 with the fair
            # pillar (only the copy said 0.5u); stake and verdict are unchanged.
            confidence_label = "Hay valor · 0.75u"
            label = f"2/3 · Hay valor en línea · 0.75u ({confidence_score}%)"
            reason = "2 de 3 pilares a favor pero el momio actual reduce el EV · Evalúa mejor momio (0.75u)"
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
        odds_missing=bool(odds_missing),
        fair_missing=bool(fair_missing),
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
    prior_weight: float | None = None,
    fair_missing: bool = False,
) -> ProbabilityMetrics:
    """Compute spread/puck-line probability, 3-pillar confluence (3/3, 2/3, 1/3), and PICK/MAYBE/SKIP verdict."""
    odds_missing = side_odds is None or side_odds == 0
    # Placeholder only keeps cover-prob math defined; odds_missing forces SKIP (EV/Kelly never use -110)
    odds = float(side_odds) if side_odds is not None and side_odds != 0 else -110.0
    if fair_missing:
        b = american_to_decimal_profit(odds)
        implied_pct = round((1.0 / (1.0 + b)) * 100.0, 1)
        cover_pct, push_pct, ev_pct, kelly_u = implied_pct, 0.0, 0.0, 0.0
    else:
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
            prior_weight=prior_weight,
        )
    edge_ok = False if fair_missing else (fair_edge_ok if fair_edge_ok is not None else (tier in (1, 2)))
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
        # NHL is priced from the exact final-score PMF (M-02): nothing is simulated
        n_sims=0 if str(sport).upper() == "NHL" else n_sims,
        odds_missing=odds_missing,
        fair_missing=fair_missing,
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
    opening_total_over_prob: float | None = None,
    prior_weight: float | None = None,
    fair_missing: bool = False,
) -> ProbabilityMetrics:
    """Compute Over/Under probability, 3-pillar confluence (3/3, 2/3, 1/3), and PICK/MAYBE/SKIP verdict."""
    odds_missing = side_odds is None or side_odds == 0
    # Placeholder only keeps cover-prob math defined; odds_missing forces SKIP (EV/Kelly never use -110)
    odds = float(side_odds) if side_odds is not None and side_odds != 0 else -110.0
    if fair_missing:
        b = american_to_decimal_profit(odds)
        implied_pct = round((1.0 / (1.0 + b)) * 100.0, 1)
        cover_pct, push_pct, ev_pct, kelly_u = implied_pct, 0.0, 0.0, 0.0
    else:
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
            opening_total_over_prob=opening_total_over_prob,
            prior_weight=prior_weight,
        )
    return _evaluate_confluence_and_verdict(
        cover_pct=cover_pct,
        push_pct=push_pct,
        implied_pct=implied_pct,
        ev_pct=ev_pct,
        kelly_u=kelly_u,
        odds=odds,
        tier=tier,
        fair_edge_ok=False if fair_missing else fair_edge_ok,
        rlm_detected=rlm_detected,
        sharp_money_detected=sharp_money_detected,
        injury_shock=injury_shock,
        recommended_side_injured=any_team_injured,
        opposing_market_team=opposing_side_label,
        opposing_signals_label=opposing_signals_label,
        # NHL is priced from the exact final-score PMF (M-02): nothing is simulated
        n_sims=0 if str(sport).upper() == "NHL" else n_sims,
        odds_missing=odds_missing,
        fair_missing=fair_missing,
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
    fair_missing: bool = False,
) -> ProbabilityMetrics:
    """Compute Moneyline EV, 0.25x Kelly, 3-pillar confluence, and PICK/MAYBE/SKIP verdict across NFL/NBA/NHL."""
    odds_missing = side_odds is None or side_odds == 0
    # Placeholder only keeps cover-prob math defined; odds_missing forces SKIP (EV/Kelly never use -110)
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
        fair_edge_ok=False if fair_missing else fair_edge_ok,
        rlm_detected=rlm_detected,
        sharp_money_detected=sharp_money_detected,
        injury_shock=injury_shock,
        recommended_side_injured=recommended_side_injured,
        opposing_market_team=opposing_market_team,
        opposing_signals_label=opposing_signals_label,
        n_sims=n_sims,
        odds_missing=odds_missing,
        fair_missing=fair_missing,
    )
