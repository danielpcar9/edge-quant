"""Decision matrix combining Statistical Edge + RLM / Sharp Money, staking, logging, and Telegram alerts."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from config.settings import settings
from db.database import db_session
from engine.fair_line import (
    FairLineResult,
    calculate_first_half_fair_line,
    compute_fair_line_for_game,
    get_latest_team_half_profile,
)
from engine.market_signals import (
    MarketSignalResult,
    analyze_game_market,
    analyze_moneyline_market,
)
from engine.model_versions import signal_model_version
from engine.probability import (
    compute_moneyline_ev,
    compute_moneyline_verdict,
    compute_signal_verdict,
    compute_total_verdict,
    no_vig_implied_probs,
    simulate_joint_scores,
    simulate_spread_probability,
)
from ingestors.odds_api import parse_utc
from ingestors.stats_nba import nba_ot48_status

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvaluatedSignal:
    game_id: str
    sport: str
    home_team: str
    away_team: str
    commence_time: str
    fair_line: float  # For recommended side
    market_line_at_signal: float  # For recommended side
    fair_home_spread: float
    market_home_line: float
    stat_edge: float
    rlm_detected: bool
    sharp_money_detected: bool
    recommended_side: str  # Team name + side (e.g., "Kansas City Chiefs -3.5")
    side_key: str  # 'home' | 'away'
    stake_units: float
    tier: int  # 1 or 2
    bookmaker: str
    injury_shock_blocked: bool
    notes: str
    market: str = "spreads"
    side_odds: float | None = None  # Real American odds of the recommended side at signal time (graded ROI)
    opp_odds: float | None = None  # Real American odds of the opposite side at signal time (no-vig CLV)
    model_version: str | None = None  # Version of the signal's market model, set by run_signal_evaluation


def _valid_odds(odds: float | None) -> float | None:
    """Return float American odds, or None when missing/zero (never assume -110 for missing prices)."""
    if odds is None:
        return None
    try:
        val = float(odds)
    except (TypeError, ValueError):
        return None
    return val if val != 0.0 else None


def evaluate_matchup(
    game: dict[str, Any],
    fair: FairLineResult | None,
    market: MarketSignalResult,
    market_type: str = "spreads",
    current_home_ml_prob: float | None = None,
) -> EvaluatedSignal | None:
    """
    Apply Decision Matrix:
      - stat_edge = abs(fair_home_spread - market_home_line)
      - If fair_home_spread < market_home_line => value on HOME
      - If fair_home_spread > market_home_line => value on AWAY
      - Block automatic signal if NBA injury_shock == True
      - Tier 1 (1.0u): stat_edge >= threshold AND (rlm on our side OR sharp_money on our side)
      - Tier 2 (0.5u): stat_edge >= threshold * 1.5 AND market NOT moving against our side
    """
    if fair is None:
        return None
    sport = str(game["sport"]).upper()
    is_1h = market_type == "spreads_1h"
    lam_h = fair.components.get("lambda_home") if sport == "NHL" else None
    lam_a = fair.components.get("lambda_away") if sport == "NHL" else None
    lam_side: float | None = None
    lam_opp: float | None = None
    open_side_ml_p: float | None = None
    side_odds: float | None = None
    opp_odds: float | None = None
    fair_edge_ok = False

    if (sport == "NHL" and is_1h) or market.stale_consensus:
        return None

    # 2/3 "solo mercado" (RLM + Sharp Money on one side, fair pillar off): same rule as /api/signals/active, so every
    # spread the app shows as actionable is logged to signals_log and audited by CLV (M-03 gate sample).
    is_market_only, market_only_sig = _evaluate_spread_market_only(
        game, fair, market, market_type, current_home_ml_prob
    )
    if is_market_only:
        return market_only_sig

    if sport == "NHL":
        # NHL Puck Line (±1.5): evaluate edge in no-vig probability % (model cover prob - no-vig market prob)
        threshold = settings.nhl_puckline_edge_prob_threshold
        home_m_line = market.current_home_line
        away_m_line = round(-home_m_line, 2)
        h_odds_raw = _valid_odds(market.current_home_odds)
        a_odds_raw = _valid_odds(market.current_away_odds)
        if h_odds_raw is None or a_odds_raw is None:
            # Never assume -110 on a puck line: without both real prices there is no no-vig market prob -> SKIP
            return None
        h_odds, a_odds = h_odds_raw, a_odds_raw
        mkt_hp, mkt_ap = no_vig_implied_probs(h_odds, a_odds)
        if mkt_hp is None or mkt_ap is None:
            return None

        open_h_ml_p = current_home_ml_prob
        open_a_ml_p = (100.0 - current_home_ml_prob) if current_home_ml_prob is not None else None
        h_cov, _, _, h_ev, _ = simulate_spread_probability(
            "NHL", fair.fair_home_spread, home_m_line, h_odds,
            fair_total=fair.fair_total, lambda_side=lam_h, lambda_opp=lam_a,
            opening_side_ml_prob=open_h_ml_p,
        )
        a_cov, _, _, a_ev, _ = simulate_spread_probability(
            "NHL", round(-fair.fair_home_spread, 2), away_m_line, a_odds,
            fair_total=fair.fair_total, lambda_side=lam_a, lambda_opp=lam_h,
            opening_side_ml_prob=open_a_ml_p,
        )
        # Same rounding as /api/signals/active (market prob to 0.1 pp, edge to 0.1 pp), so a side sitting on the 3.0 pp
        # threshold gets the same verdict in the UI and in signals_log (55.0 vs 52.04 -> 3.0, not 2.96)
        h_edge = round(h_cov - round(mkt_hp, 1), 1)
        a_edge = round(a_cov - round(100.0 - mkt_hp, 1), 1)

        if h_edge >= a_edge:
            side_key = "home"
            side_team = str(game["home_team"])
            side_market_line = home_m_line
            side_fair_line = fair.fair_home_spread
            stat_edge = h_edge
            side_odds = h_odds
            opp_odds = a_odds
            lam_side, lam_opp = lam_h, lam_a
            open_side_ml_p = open_h_ml_p
            fair_edge_ok = (stat_edge >= threshold) and (h_ev > 0.0)
            market_moving_against = market.prob_move_pct is not None and market.prob_move_pct <= -settings.rlm_nhl_prob_min_move
        else:
            side_key = "away"
            side_team = str(game["away_team"])
            side_market_line = away_m_line
            side_fair_line = round(-fair.fair_home_spread, 2)
            stat_edge = a_edge
            side_odds = a_odds
            opp_odds = h_odds
            lam_side, lam_opp = lam_a, lam_h
            open_side_ml_p = open_a_ml_p
            fair_edge_ok = (stat_edge >= threshold) and (a_ev > 0.0)
            market_moving_against = market.prob_move_pct is not None and market.prob_move_pct >= settings.rlm_nhl_prob_min_move

        if not fair_edge_ok:
            return None
    else:
        if is_1h:
            threshold = settings.nfl_1h_edge_threshold if sport == "NFL" else settings.nba_1h_edge_threshold
            adverse_move_limit = 0.5
        else:
            threshold = settings.nfl_edge_threshold if sport == "NFL" else settings.nba_edge_threshold
            adverse_move_limit = 1.0

        diff = market.current_home_line - fair.fair_home_spread
        stat_edge = round(abs(diff), 2)
        if stat_edge < threshold:
            return None

        if diff > 0:
            side_key = "home"
            side_team = str(game["home_team"])
            side_market_line = market.current_home_line
            side_fair_line = fair.fair_home_spread
            side_odds = _valid_odds(market.current_home_odds)
            opp_odds = _valid_odds(market.current_away_odds)
            market_moving_against = market.line_move >= adverse_move_limit  # Moving away from home
        else:
            side_key = "away"
            side_team = str(game["away_team"])
            side_market_line = round(-market.current_home_line, 2)
            side_fair_line = round(-fair.fair_home_spread, 2)
            side_odds = _valid_odds(market.current_away_odds)
            opp_odds = _valid_odds(market.current_home_odds)
            market_moving_against = market.line_move <= -adverse_move_limit  # Moving toward home (against away)
        # Same as /api/signals/active: no real price on the side -> no fair pillar
        fair_edge_ok = side_odds is not None

    rlm_confirms = market.rlm_detected and market.rlm_side == side_key
    sharp_confirms = market.sharp_money_detected and market.sharp_side == side_key
    # RLM / Sharp Money on the OTHER side: /api/signals/active shows the side as SKIP (opposing_signals_label), so it
    # is never logged either (same rule as the totals and Moneyline evaluators)
    opp_key = "away" if side_key == "home" else "home"
    opp_has_market = bool(
        (market.rlm_detected and market.rlm_side == opp_key)
        or (market.sharp_money_detected and market.sharp_side == opp_key)
    )

    formatted_line = f"{side_market_line:+.1f}"
    rec_label = f"{side_team} {formatted_line}"

    if market.injury_shock:
        logger.warning(
            "Signal BLOCKED by NBA Injury Shock filter for %s (%s): move=%.1f pts",
            game["game_id"],
            rec_label,
            market.line_move,
        )
        return EvaluatedSignal(
            game_id=str(game["game_id"]),
            sport=sport,
            home_team=str(game["home_team"]),
            away_team=str(game["away_team"]),
            commence_time=str(game["commence_time"]),
            fair_line=side_fair_line,
            market_line_at_signal=side_market_line,
            fair_home_spread=fair.fair_home_spread,
            market_home_line=market.current_home_line,
            stat_edge=stat_edge,
            rlm_detected=rlm_confirms,
            sharp_money_detected=sharp_confirms,
            recommended_side=rec_label,
            side_key=side_key,
            stake_units=0.0,
            tier=0,
            bookmaker=market.bookmaker,
            injury_shock_blocked=True,
            notes="Blocked: NBA Injury Shock (>2.5 pts move within 15 min)",
            market=market_type,
            side_odds=side_odds,
            opp_odds=opp_odds,
        )

    # Full-game NFL/NBA adverse-move crash guard, 1:1 with api/server.py (sp_adverse_crash): a side the market
    # moved >= 1.5 pts against without RLM needs all 3 pillars.
    score = int(fair_edge_ok) + int(rlm_confirms) + int(sharp_confirms)
    sp_adverse_crash = (
        sport != "NHL"
        and not is_1h
        and not rlm_confirms
        and (
            (side_key == "home" and market.line_move >= 1.5)
            or (side_key == "away" and market.line_move <= -1.5)
        )
    )
    if sp_adverse_crash and score < 3:
        return None
    if opp_has_market:
        return None

    tier = 0
    stake = 0.0
    notes_parts: list[str] = []

    tier2_threshold = (
        settings.nba_tier2_edge_threshold
        if (sport == "NBA" and not is_1h)
        else round(threshold * settings.tier2_edge_multiplier, 2)
    )

    if fair_edge_ok and stat_edge >= threshold and (rlm_confirms or sharp_confirms):
        tier = 1
        # 3/3 -> full stake, 2/3 (fair + one market pillar) -> 0.75u, 1:1 with /api/signals/active and the totals /
        # Moneyline evaluators
        stake = settings.tier1_stake_units if (rlm_confirms and sharp_confirms) else 0.75
        if rlm_confirms:
            notes_parts.append("RLM confirmed")
        if sharp_confirms:
            notes_parts.append(f"Sharp Money +{market.money_diff_pct:.0f}%" if market.money_diff_pct else "Sharp Money confirmed")
        if market.key_number_crossed:
            notes_parts.append(f"Crossed NFL Key #{int(market.key_number_crossed)}")
    elif (
        side_markets_allow_tier2_fair_only(sport)
        and fair_edge_ok
        and stat_edge >= tier2_threshold
        and not market_moving_against
    ):
        tier = 2
        stake = settings.tier2_stake_units
        notes_parts.append("Pure Statistical Edge (no adverse market move)")
    else:
        return None

    rec_side_injured = (side_key == "home" and bool(fair.home_injury_flag)) or (
        side_key == "away" and bool(fair.away_injury_flag)
    )
    prob = compute_signal_verdict(
        sport=sport,
        side_fair_line=side_fair_line,
        side_market_line=side_market_line,
        side_odds=side_odds,
        tier=tier,
        injury_shock=False,
        recommended_side_injured=rec_side_injured,
        rlm_detected=rlm_confirms,
        sharp_money_detected=sharp_confirms,
        fair_edge_ok=fair_edge_ok,
        opening_side_line=side_market_line if sport != "NHL" else None,
        period="1h" if is_1h else "full",
        fair_total=fair.fair_total if sport == "NHL" else None,
        lambda_side=lam_side if sport == "NHL" else None,
        lambda_opp=lam_opp if sport == "NHL" else None,
        opening_side_ml_prob=open_side_ml_p if sport == "NHL" else None,
    )
    if prob.verdict == "SKIP":
        return None

    if fair.home_injury_flag or fair.away_injury_flag:
        rec_side_injured = (side_key == "home" and fair.home_injury_flag) or (side_key == "away" and fair.away_injury_flag)
        if rec_side_injured:
            notes_parts.append(f"Injury Flag on pick (net adj {fair.injury_adjustment:+.1f} pts)")
        else:
            notes_parts.append(f"Opponent Injury Flag (net adj {fair.injury_adjustment:+.1f} pts)")

    return EvaluatedSignal(
        game_id=str(game["game_id"]),
        sport=sport,
        home_team=str(game["home_team"]),
        away_team=str(game["away_team"]),
        commence_time=str(game["commence_time"]),
        fair_line=side_fair_line,
        market_line_at_signal=side_market_line,
        fair_home_spread=fair.fair_home_spread,
        market_home_line=market.current_home_line,
        stat_edge=stat_edge,
        rlm_detected=rlm_confirms,
        sharp_money_detected=sharp_confirms,
        recommended_side=rec_label,
        side_key=side_key,
        stake_units=stake,
        tier=tier,
        bookmaker=market.bookmaker,
        injury_shock_blocked=False,
        notes="; ".join(notes_parts),
        market=market_type,
        side_odds=side_odds,
        opp_odds=opp_odds,
    )


def _evaluate_spread_market_only(
    game: dict[str, Any],
    fair: FairLineResult,
    market: MarketSignalResult,
    market_type: str,
    current_home_ml_prob: float | None,
) -> tuple[bool, EvaluatedSignal | None]:
    """
    Spread / 1H spread / puck-line 2/3 "solo mercado" side, 1:1 with /api/signals/active (M-03 parity).

    The API ranks the two sides by `_side_sort_key`, so a side where RLM AND Sharp Money both point always leads
    (score 2 beats a lone fair-only side). When that side's fair pillar is off (edge below threshold, the model on the
    other side, or no real price) and there is no Injury Shock, the API shows it as tier 2 / 0.5u with the verdict of
    `compute_signal_verdict` (fair_edge_ok=False). This returns `(True, signal_or_None)` for exactly that case so it
    is logged like the totals / Moneyline market-only signals, and `(False, None)` otherwise (the fair-based path
    below then applies unchanged). No threshold, weight, prior, sigma or guard is changed: only logging.
    """
    if not (
        market.rlm_detected
        and market.sharp_money_detected
        and market.rlm_side in ("home", "away")
        and market.rlm_side == market.sharp_side
    ):
        return False, None
    if market.injury_shock:
        return False, None

    sport = str(game["sport"]).upper()
    is_1h = market_type == "spreads_1h"
    side_key = str(market.rlm_side)
    is_h = side_key == "home"
    side_team = str(game["home_team"] if is_h else game["away_team"])
    side_market_line = market.current_home_line if is_h else round(-market.current_home_line, 2)
    side_fair_line = fair.fair_home_spread if is_h else round(-fair.fair_home_spread, 2)
    h_odds = _valid_odds(market.current_home_odds)
    a_odds = _valid_odds(market.current_away_odds)
    side_odds = h_odds if is_h else a_odds
    opp_odds = a_odds if is_h else h_odds
    lam_h = fair.components.get("lambda_home") if sport == "NHL" else None
    lam_a = fair.components.get("lambda_away") if sport == "NHL" else None
    lam_side = (lam_h if is_h else lam_a) if sport == "NHL" else None
    lam_opp = (lam_a if is_h else lam_h) if sport == "NHL" else None
    open_side_ml_p: float | None = None
    # Price the verdict is computed with: None -> odds_missing -> SKIP (never logged), exactly like the API
    verdict_odds = side_odds

    if sport == "NHL":
        threshold = settings.nhl_puckline_edge_prob_threshold
        if current_home_ml_prob is not None:
            open_side_ml_p = current_home_ml_prob if is_h else (100.0 - current_home_ml_prob)
        mkt_hp = no_vig_implied_probs(h_odds, a_odds)[0] if (h_odds is not None and a_odds is not None) else None
        if side_odds is None or opp_odds is None or mkt_hp is None:
            # Same as the API: a puck line needs BOTH real prices (no-vig market prob); otherwise the fair pillar is
            # off and the verdict is SKIP (odds missing)
            stat_edge = 0.0
            fair_ok = False
            verdict_odds = None
        else:
            cov, _, _, ev_p, _ = simulate_spread_probability(
                "NHL", side_fair_line, side_market_line, side_odds,
                fair_total=fair.fair_total, lambda_side=lam_side, lambda_opp=lam_opp,
                opening_side_ml_prob=open_side_ml_p,
            )
            m_prob = round(mkt_hp if is_h else (100.0 - mkt_hp), 1)
            stat_edge = round(cov - m_prob, 1)
            fair_ok = (stat_edge >= threshold) and (ev_p > 0.0)
    else:
        if is_1h:
            threshold = settings.nfl_1h_edge_threshold if sport == "NFL" else settings.nba_1h_edge_threshold
        else:
            threshold = settings.nfl_edge_threshold if sport == "NFL" else settings.nba_edge_threshold
        stat_edge = round(side_market_line - side_fair_line, 2)
        fair_ok = side_odds is not None and stat_edge >= threshold

    if fair_ok:
        # 3/3 confluence: handled by the fair-based path of evaluate_matchup
        return False, None

    rec_side_injured = bool(fair.home_injury_flag if is_h else fair.away_injury_flag)
    prob = compute_signal_verdict(
        sport=sport,
        side_fair_line=side_fair_line,
        side_market_line=side_market_line,
        side_odds=verdict_odds,
        tier=2,
        injury_shock=False,
        recommended_side_injured=rec_side_injured,
        rlm_detected=True,
        sharp_money_detected=True,
        fair_edge_ok=False,
        opening_side_line=side_market_line if sport != "NHL" else None,
        period="1h" if is_1h else "full",
        fair_total=fair.fair_total if sport == "NHL" else None,
        lambda_side=lam_side,
        lambda_opp=lam_opp,
        opening_side_ml_prob=open_side_ml_p if sport == "NHL" else None,
    )
    if prob.verdict == "SKIP":
        return True, None

    return True, EvaluatedSignal(
        game_id=str(game["game_id"]),
        sport=sport,
        home_team=str(game["home_team"]),
        away_team=str(game["away_team"]),
        commence_time=str(game["commence_time"]),
        fair_line=side_fair_line,
        market_line_at_signal=side_market_line,
        fair_home_spread=fair.fair_home_spread,
        market_home_line=market.current_home_line,
        stat_edge=stat_edge,
        rlm_detected=True,
        sharp_money_detected=True,
        recommended_side=f"{side_team} {side_market_line:+.1f}",
        side_key=side_key,
        # /api/signals/active: score 2 without the fair pillar -> tier 2 / 0.5u (same as totals / Moneyline)
        stake_units=0.5,
        tier=2,
        bookmaker=market.bookmaker,
        injury_shock_blocked=False,
        notes=prob.verdict_reason,
        market=market_type,
        side_odds=side_odds,
        opp_odds=opp_odds,
    )


NFL_FAIR_ONLY_BLOCK_NOTE = "NFL requiere confirmación de mercado (RLM o Sharp Money): señal solo-modelo 1/3 → Pasar"
NHL_FAIR_ONLY_BLOCK_NOTE = "NHL requiere confirmación de mercado (RLM o Sharp Money): señal solo-modelo 1/3 → Pasar"
FAIR_ONLY_BLOCKED_SPORTS: tuple[str, ...] = ("NFL", "NHL")


def fair_only_block_note(sport: str) -> str:
    """Explicit SKIP reason for a fair-only 1/3 spread/puck-line/Moneyline side in a market-confirmation sport."""
    return NHL_FAIR_ONLY_BLOCK_NOTE if str(sport).upper() == "NHL" else NFL_FAIR_ONLY_BLOCK_NOTE


def side_markets_allow_tier2_fair_only(sport: str) -> bool:
    """
    NFL spreads (full-game & 1H), NFL Moneyline, NHL puck lines and NHL Moneyline require >=1 market confirmation
    pillar (RLM or Sharp Money, 2/3+) for MAYBE/PICK; a fair-only 1/3 side is always SKIP (never staked or logged
    to signals_log). Edge thresholds are unchanged (NHL's are to be set by the local NHL walk-forward).
    NFL evidence:
    - Walk-forward OOS (scripts/eval_calibration_walkforward.py::evaluate_nfl_walkforward, nflverse 2021-2026,
      weeks >= 3, production 0.65 prior): the model value side covered 47.65% (n=959; 50-55% bin 47.3% n=588,
      55-60% bin 47.75% n=333) vs the 52.4% breakeven, and model ML Brier 0.2132 / LogLoss 0.6147 was worse than
      the market's 0.2095 / 0.606 (value side predicted 40.3%, hit 34.4%).
    - Production (clv.json / clv_1h.json, real-odds grading): NFL stats-only spreads n=3, avg CLV -1.55 pts;
      NFL 1H spreads n=7, all stats-only, 2-5, -1.56u (ROI -44.8%).
    NHL evidence (production, same-line no-vig pp CLV + real-odds grading after 2a8195f):
    - Stats-only puck lines n=24: avg CLV -0.44 pp, 11-12, ROI -17.3%; stats-only Moneyline n=19: -0.38 pp,
      6-12, ROI -18.6%.
    - Live calibration (/api/validation/calibration): NHL spreads n=22 Brier 0.281 (worse than a coin flip),
      ECE 27.2 pp (65%+ bin predicted 68%, hit 37.5%); NHL Moneyline n=22 Brier 0.243, ECE 21.9 pp.
    NBA spreads/Moneyline and all totals rules are unchanged.
    """
    return str(sport).upper() not in FAIR_ONLY_BLOCKED_SPORTS


def totals_allow_tier2_fair_only(sport: str, is_1h: bool = False) -> bool:
    """
    NBA totals (both full-game and 1H) require >=1 market confirmation pillar (RLM or Sharp Money, 2/3+) for MAYBE/PICK.
    - Full-game OOS audit (validation/nba_large_edges_oos_results.json, n=2,313) showed fair-only 1/3 NBA totals
      lose against closing lines across all 3 seasons (46.7% WR overall, 44.1% on >=6 pt edges).
    - 1H audit (validation/nba_1h_totals_oos_results.json): on Render (no NBA team_half_profiles), 1H totals are
      strictly full_fair.fair_total * NBA_1H_TOTAL_SCALE, and production 1H CLV (n=20, 90% OVER, 50% +CLV,
      MAE vs closing 6.36 pts) shows no 1/3 fair-only edge.
    Spreads (full & 1H), NFL (full & 1H), and NHL remain unchanged.
    """
    _ = is_1h
    return sport.upper() != "NBA"


def evaluate_total_matchup(
    game: dict[str, Any],
    fair: FairLineResult | None,
    market: MarketSignalResult,
    market_type: str = "totals",
) -> EvaluatedSignal | None:
    """Apply the 3-pillar decision matrix to Over/Under (totals or totals_1h) for strict pre-game CLV logging."""
    sport = str(game["sport"]).upper()
    is_1h = market_type == "totals_1h"
    if sport == "NHL" and is_1h:
        return None
    if fair is None or fair.fair_total is None:
        return None
    period = "1h" if is_1h else "full"

    if sport == "NHL":
        threshold = settings.nhl_total_edge_threshold
    elif is_1h:
        threshold = settings.nfl_1h_total_edge_threshold if sport == "NFL" else settings.nba_1h_total_edge_threshold
    else:
        threshold = settings.nfl_total_edge_threshold if sport == "NFL" else settings.nba_total_edge_threshold

    m_line = market.current_home_line
    fair_tot = float(fair.fair_total)
    lam_h = fair.components.get("lambda_home") if sport == "NHL" else None
    lam_a = fair.components.get("lambda_away") if sport == "NHL" else None

    def _side_info(s_key: str) -> dict[str, Any]:
        is_ov = s_key == "over"
        edge = round((fair_tot - m_line) if is_ov else (m_line - fair_tot), 2)
        s_odds = _valid_odds(market.current_home_odds if is_ov else market.current_away_odds)
        # Same as /api/signals/active: no real price on the side -> no fair pillar
        fair_ok = s_odds is not None and edge >= threshold
        sharp_ok = bool(market.sharp_money_detected and market.sharp_side == s_key)
        rlm_ok = bool(market.rlm_detected and market.rlm_side == s_key)
        return {
            "key": s_key,
            "label": f"{'OVER' if is_ov else 'UNDER'} {m_line:.1f}",
            "edge": edge,
            "fair_ok": fair_ok,
            "sharp_ok": sharp_ok,
            "rlm_ok": rlm_ok,
            "score": int(fair_ok) + int(sharp_ok) + int(rlm_ok),
            "market_score": int(sharp_ok) + int(rlm_ok),
            "odds": s_odds,
        }

    sides = sorted(
        [_side_info("over"), _side_info("under")],
        key=lambda s: (
            s["score"] if s["score"] >= 2 else 0,
            s["edge"] >= 0.0,
            s["score"],
            s["edge"],
            s["market_score"],
        ),
        reverse=True,
    )
    lead, opp = sides[0], sides[1]
    side_key = lead["key"]
    opp_has_market = opp["sharp_ok"] or opp["rlm_ok"]
    tot_adverse = 0.5 if sport == "NHL" else (1.0 if is_1h else 1.5)
    market_against = (side_key == "over" and market.line_move <= -tot_adverse) or (
        side_key == "under" and market.line_move >= tot_adverse
    )

    if market.injury_shock or market.stale_consensus or opp_has_market:
        return None
    if lead["score"] == 3:
        tier, stake = 1, settings.tier1_stake_units
    elif lead["score"] == 2:
        tier = 1 if lead["fair_ok"] else 2
        stake = 0.75 if lead["fair_ok"] else 0.5
    elif (
        totals_allow_tier2_fair_only(sport, is_1h)
        and lead["fair_ok"]
        and lead["edge"] >= round(threshold * settings.tier2_edge_multiplier, 2)
        and not market_against
    ):
        tier, stake = 2, settings.tier2_stake_units
    else:
        return None

    tot_over_novig = (
        no_vig_implied_probs(market.current_home_odds, market.current_away_odds)[0]
        if sport == "NHL"
        else None
    )
    prob = compute_total_verdict(
        sport=sport,
        fair_total=fair_tot,
        market_total=m_line,
        side=side_key,
        side_odds=lead["odds"],
        tier=tier,
        fair_edge_ok=lead["fair_ok"],
        opening_total=m_line,
        injury_shock=False,
        any_team_injured=bool(fair.home_injury_flag or fair.away_injury_flag),
        rlm_detected=lead["rlm_ok"],
        sharp_money_detected=lead["sharp_ok"],
        period=period,
        lambda_home=lam_h,
        lambda_away=lam_a,
        opening_total_over_prob=tot_over_novig,
    )
    if prob.verdict == "SKIP":
        return None

    return EvaluatedSignal(
        game_id=str(game["game_id"]),
        sport=sport,
        home_team=str(game["home_team"]),
        away_team=str(game["away_team"]),
        commence_time=str(game["commence_time"]),
        fair_line=fair_tot,
        market_line_at_signal=m_line,
        fair_home_spread=fair.fair_home_spread,
        market_home_line=m_line,
        stat_edge=lead["edge"],
        rlm_detected=lead["rlm_ok"],
        sharp_money_detected=lead["sharp_ok"],
        recommended_side=lead["label"],
        side_key=side_key,
        stake_units=stake,
        tier=tier,
        bookmaker=market.bookmaker,
        injury_shock_blocked=False,
        notes=prob.verdict_reason,
        market=market_type,
        side_odds=lead["odds"],
        opp_odds=opp["odds"],
    )


def evaluate_moneyline_matchup(
    game: dict[str, Any],
    fair: FairLineResult | None,
    ml_market: MarketSignalResult,
    ml_snaps: list[dict[str, Any]],
    spread_market: MarketSignalResult | None = None,
    total_market: MarketSignalResult | None = None,
) -> EvaluatedSignal | None:
    """
    Apply the 3-pillar decision matrix to full-game Moneyline (NFL/NBA/NHL) for strict pre-game CLV logging.
    Derives strictly from the same `fair.fair_home_spread` (NFL: -(pr_h - pr_a + 1.5 + 0.5*(a_inj - h_inj)))
    and live spread prior as `evaluate_matchup`; returns None when `fair is None` (never falls back to pick'em).
    """
    if fair is None:
        return None
    sport = str(game["sport"]).upper()
    default_tot = 6.1 if sport == "NHL" else (45.0 if sport == "NFL" else 222.0)
    fair_tot = float(fair.fair_total) if fair.fair_total is not None else default_tot
    lam_h = fair.components.get("lambda_home") if sport == "NHL" else None
    lam_a = fair.components.get("lambda_away") if sport == "NHL" else None

    tot_over_novig = (
        no_vig_implied_probs(total_market.current_home_odds, total_market.current_away_odds)[0]
        if (total_market and sport == "NHL")
        else None
    )
    _, _, joint_sim = simulate_joint_scores(
        sport=sport,
        fair_home_spread=fair.fair_home_spread,
        fair_total=fair_tot,
        opening_home_spread=spread_market.current_home_line if (spread_market and sport != "NHL") else None,
        opening_total=total_market.current_home_line if total_market else None,
        period="full",
        lambda_home=lam_h,
        lambda_away=lam_a,
        opening_home_ml_prob=ml_market.current_home_prob if sport == "NHL" else None,
        opening_total_over_prob=tot_over_novig,
    )

    h_odds_raw = _valid_odds(ml_market.current_home_odds)
    a_odds_raw = _valid_odds(ml_market.current_away_odds)
    if ml_market.current_home_prob is None or h_odds_raw is None or a_odds_raw is None:
        # Never assume -110 / 50%: a Moneyline without both real prices cannot be priced -> SKIP
        return None
    curr_hp = float(ml_market.current_home_prob)
    h_odds, a_odds = h_odds_raw, a_odds_raw
    ml_threshold = settings.ml_edge_prob_threshold

    def _fmt_am(o: float) -> str:
        r = int(round(o))
        return f"+{r}" if r > 0 else f"{r}"

    def _ml_side(s_key: str) -> dict[str, Any]:
        is_h = s_key == "home"
        team = str(game["home_team"] if is_h else game["away_team"])
        m_prob = round(curr_hp if is_h else (100.0 - curr_hp), 1)
        f_prob = joint_sim.home_win_prob_pct if is_h else joint_sim.away_win_prob_pct
        s_odds = h_odds if is_h else a_odds
        edge = round(f_prob - m_prob, 1)
        ev_p = compute_moneyline_ev(f_prob, s_odds) or 0.0
        fair_ok = (edge >= ml_threshold) and (ev_p > 0.0)
        sharp_ok = bool(ml_market.sharp_money_detected and ml_market.sharp_side == s_key)
        rlm_ok = bool(ml_market.rlm_detected and ml_market.rlm_side == s_key)
        return {
            "key": s_key,
            "label": f"{team} ML ({_fmt_am(s_odds)})",
            "m_prob": m_prob,
            "f_prob": f_prob,
            "odds": s_odds,
            "edge": edge,
            "fair_ok": fair_ok,
            "sharp_ok": sharp_ok,
            "rlm_ok": rlm_ok,
            "score": int(fair_ok) + int(sharp_ok) + int(rlm_ok),
            "injured": bool(fair.home_injury_flag if is_h else fair.away_injury_flag),
        }

    sides = sorted(
        [_ml_side("away"), _ml_side("home")],
        key=lambda s: (
            s["score"] if s["score"] >= 2 else 0,
            s["edge"] >= 0.0,
            s["score"],
            s["edge"],
            int(s["sharp_ok"]) + int(s["rlm_ok"]),
        ),
        reverse=True,
    )
    lead, opp = sides[0], sides[1]
    side_key = lead["key"]
    opp_has_market = opp["sharp_ok"] or opp["rlm_ok"]
    ml_injury_shock = bool(ml_market.injury_shock or (spread_market and spread_market.injury_shock))

    ml_probs_series = [
        p
        for p in (no_vig_implied_probs(s["home_odds"], s["away_odds"])[0] for s in ml_snaps)
        if p is not None
    ]
    intraday_drop_home = (curr_hp - max(ml_probs_series)) if ml_probs_series else 0.0
    intraday_rise_home = (curr_hp - min(ml_probs_series)) if ml_probs_series else 0.0
    sp_move = spread_market.line_move if (spread_market and sport != "NHL") else 0.0
    sp_adverse_limit = 1.5 if sport in ("NBA", "NFL") else 99.0
    pm = ml_market.prob_move_pct or 0.0
    market_against = (
        (side_key == "home" and (pm <= -settings.rlm_ml_prob_min_move or intraday_drop_home <= -3.0 or sp_move >= sp_adverse_limit))
        or (side_key == "away" and (pm >= settings.rlm_ml_prob_min_move or intraday_rise_home >= 3.0 or sp_move <= -sp_adverse_limit))
    )

    if ml_injury_shock or ml_market.stale_consensus or opp_has_market or (market_against and not lead["rlm_ok"]):
        return None
    if lead["score"] == 3:
        tier, stake = 1, settings.tier1_stake_units
    elif lead["score"] == 2:
        tier = 1 if lead["fair_ok"] else 2
        stake = 0.75 if lead["fair_ok"] else 0.5
    elif (
        side_markets_allow_tier2_fair_only(sport)
        and lead["fair_ok"]
        and lead["edge"] >= round(ml_threshold * settings.tier2_edge_multiplier, 1)
        and not market_against
    ):
        tier, stake = 2, settings.tier2_stake_units
    else:
        return None

    prob = compute_moneyline_verdict(
        win_prob_pct=lead["f_prob"],
        side_odds=lead["odds"],
        tier=tier,
        fair_edge_ok=lead["fair_ok"],
        injury_shock=False,
        recommended_side_injured=lead["injured"],
        rlm_detected=lead["rlm_ok"],
        sharp_money_detected=lead["sharp_ok"],
    )
    if prob.verdict == "SKIP":
        return None

    return EvaluatedSignal(
        game_id=str(game["game_id"]),
        sport=sport,
        home_team=str(game["home_team"]),
        away_team=str(game["away_team"]),
        commence_time=str(game["commence_time"]),
        fair_line=lead["f_prob"],
        market_line_at_signal=lead["m_prob"],
        fair_home_spread=fair.fair_home_spread,
        market_home_line=curr_hp,
        stat_edge=lead["edge"],
        rlm_detected=lead["rlm_ok"],
        sharp_money_detected=lead["sharp_ok"],
        recommended_side=lead["label"],
        side_key=side_key,
        stake_units=stake,
        tier=tier,
        bookmaker=ml_market.bookmaker,
        injury_shock_blocked=False,
        notes=prob.verdict_reason,
        market="moneyline",
        side_odds=lead["odds"],
        opp_odds=opp["odds"],
    )


def send_telegram_alert(signal: EvaluatedSignal) -> bool:
    """Send a formatted Telegram Bot API alert for Tier 1 / Tier 2 signals."""
    if signal.injury_shock_blocked or signal.stake_units <= 0:
        return False

    if not settings.telegram_bot_token or not settings.telegram_chat_id:
        logger.info("[Telegram disabled] Alert ready: Tier %d | %s | Edge %.2f pts", signal.tier, signal.recommended_side, signal.stat_edge)
        return False

    market_only = signal.tier == 2 and signal.rlm_detected and signal.sharp_money_detected
    if signal.tier == 1:
        tier_badge = "TIER 1 (EDGE + SHARP)"
    elif market_only:
        tier_badge = "TIER 2 (MARKET ONLY: RLM + SHARP)"
    else:
        tier_badge = "TIER 2 (STAT EDGE)"
    flags = []
    if signal.rlm_detected:
        flags.append("RLM")
    if signal.sharp_money_detected:
        flags.append("SHARP MONEY")
    flags_str = " + ".join(flags) if flags else "Stats Only"

    text = (
        f"*{signal.sport} | {tier_badge}*\n"
        f"{signal.away_team} @ {signal.home_team}\n\n"
        f"*Pick:* `{signal.recommended_side}` ({signal.bookmaker.upper()})\n"
        f"*Fair Line:* `{signal.fair_line:+.1f}` | *Edge:* `{signal.stat_edge:+.2f} pts`\n"
        f"*Signals:* {flags_str}\n"
        f"*Stake:* `{signal.stake_units:.1f}u`\n"
        f"_Notes: {signal.notes}_"
    )

    url = f"https://api.telegram.org/bot{settings.telegram_bot_token}/sendMessage"
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(
                url,
                json={
                    "chat_id": settings.telegram_chat_id,
                    "text": text,
                    "parse_mode": "Markdown",
                },
            )
            resp.raise_for_status()
        logger.info("Telegram alert dispatched for %s (%s).", signal.game_id, signal.recommended_side)
        return True
    except Exception as exc:
        logger.error("Failed to send Telegram alert: %s", exc)
        return False


def persist_signal(signal: EvaluatedSignal, db_path: Path | None = None) -> int | None:
    """Persist at most ONE active signal per (game_id, market) in signals_log so CLV audits never double-count."""
    now_iso = datetime.now(timezone.utc).isoformat()
    mkt = signal.market or "spreads"
    with db_session(db_path=db_path) as conn:
        if not signal.injury_shock_blocked and signal.stake_units > 0:
            existing = conn.execute(
                """
                SELECT id FROM signals_log
                WHERE game_id = ?
                  AND COALESCE(market, 'spreads') = ?
                  AND injury_shock_blocked = 0
                  AND stake_units > 0
                ORDER BY timestamp ASC, id ASC LIMIT 1
                """,
                (signal.game_id, mkt),
            ).fetchone()
            if existing:
                return None
        else:
            existing = conn.execute(
                """
                SELECT id FROM signals_log
                WHERE game_id = ?
                  AND COALESCE(market, 'spreads') = ?
                  AND injury_shock_blocked = 1
                LIMIT 1
                """,
                (signal.game_id, mkt),
            ).fetchone()
            if existing:
                return None

        cur = conn.execute(
            """
            INSERT INTO signals_log (
                game_id, timestamp, fair_line, market_line_at_signal,
                stat_edge, rlm_detected, sharp_money_detected,
                recommended_side, stake_units, tier, bookmaker,
                injury_shock_blocked, notes, market, side_odds, opp_odds, model_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                signal.game_id,
                now_iso,
                signal.fair_line,
                signal.market_line_at_signal,
                signal.stat_edge,
                1 if signal.rlm_detected else 0,
                1 if signal.sharp_money_detected else 0,
                signal.recommended_side,
                signal.stake_units,
                signal.tier,
                signal.bookmaker,
                1 if signal.injury_shock_blocked else 0,
                signal.notes,
                mkt,
                signal.side_odds,
                signal.opp_odds,
                signal.model_version,
            ),
        )
        return int(cur.lastrowid)


def _with_model_version(signal: EvaluatedSignal, full_fair: FairLineResult, nba_ot48_active: bool) -> EvaluatedSignal:
    """Tag a signal with the version of its own market's model (full-game components, also for 1H signals)."""
    version = signal_model_version(
        signal.sport, signal.market, full_fair.components, nba_ot48_active=nba_ot48_active
    )
    return replace(signal, model_version=version)


def run_signal_evaluation(
    sport: str | None = None,
    send_alerts: bool = True,
    db_path: Path | None = None,
) -> list[EvaluatedSignal]:
    """Evaluate all upcoming pre-tipoff games for NFL/NBA/NHL (full-game spreads + 1H spreads), persist new signals."""
    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.isoformat()
    with db_session(db_path=db_path, read_only=False) as conn:
        if sport:
            rows = conn.execute(
                """
                SELECT * FROM games
                WHERE sport = ? AND status = 'scheduled' AND commence_time > ?
                ORDER BY commence_time ASC
                """,
                (sport.upper(), now_iso),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM games
                WHERE status = 'scheduled' AND commence_time > ?
                ORDER BY commence_time ASC
                """,
                (now_iso,),
            ).fetchall()
        games = [
            dict(r)
            for r in rows
            if parse_utc(str(r["commence_time"])) > now_utc
        ]
        ot48_active = bool(nba_ot48_status(conn)["active"])

    generated: list[EvaluatedSignal] = []
    for game in games:
        fair = compute_fair_line_for_game(
            game["sport"],
            game["home_team"],
            game["away_team"],
            db_path=db_path,
            is_neutral=bool(game.get("is_neutral", 0)),
            is_indoor=bool(game.get("is_indoor", 0)),
            weather_condition=game.get("weather_condition"),
            game_id=game["game_id"],
            commence_time=game.get("commence_time"),
        )
        if not fair:
            continue

        ml_res = analyze_moneyline_market(game["game_id"], game["sport"], db_path=db_path)
        nhl_curr_ml_hp = (
            ml_res[0].current_home_prob
            if (ml_res and str(game["sport"]).upper() == "NHL")
            else None
        )

        # 1. Full-game spreads evaluation
        market = analyze_game_market(game["game_id"], game["sport"], db_path=db_path, market="spreads")
        if market:
            sig = evaluate_matchup(
                game,
                fair,
                market,
                market_type="spreads",
                current_home_ml_prob=nhl_curr_ml_hp,
            )
            if sig:
                sig = _with_model_version(sig, fair, ot48_active)
                row_id = persist_signal(sig, db_path=db_path)
                if row_id is not None:
                    generated.append(sig)
                    if send_alerts and not sig.injury_shock_blocked:
                        send_telegram_alert(sig)

        # 2. Full-game Over/Under (totals) evaluation
        tot_market = analyze_game_market(game["game_id"], game["sport"], db_path=db_path, market="totals")
        if tot_market:
            sig_tot = evaluate_total_matchup(game, fair, tot_market, market_type="totals")
            if sig_tot:
                sig_tot = _with_model_version(sig_tot, fair, ot48_active)
                row_id_tot = persist_signal(sig_tot, db_path=db_path)
                if row_id_tot is not None:
                    generated.append(sig_tot)

        # 3. Full-game Moneyline evaluation
        if ml_res:
            ml_mkt, ml_snaps = ml_res
            sig_ml = evaluate_moneyline_matchup(
                game,
                fair,
                ml_mkt,
                ml_snaps,
                spread_market=market,
                total_market=tot_market,
            )
            if sig_ml:
                sig_ml = _with_model_version(sig_ml, fair, ot48_active)
                row_id_ml = persist_signal(sig_ml, db_path=db_path)
                if row_id_ml is not None:
                    generated.append(sig_ml)

        # 4. First-half (1H) spreads & totals evaluation (NFL & NBA only — NHL has 3 periods)
        if str(game["sport"]).upper() != "NHL":
            h_prof = get_latest_team_half_profile(game["sport"], game["home_team"], db_path=db_path)
            a_prof = get_latest_team_half_profile(game["sport"], game["away_team"], db_path=db_path)
            fair_1h = calculate_first_half_fair_line(fair, h_prof, a_prof)

            market_1h = analyze_game_market(game["game_id"], game["sport"], db_path=db_path, market="spreads_1h")
            if market_1h:
                sig_1h = evaluate_matchup(game, fair_1h, market_1h, market_type="spreads_1h")
                if sig_1h:
                    sig_1h = _with_model_version(sig_1h, fair, ot48_active)
                    row_id_1h = persist_signal(sig_1h, db_path=db_path)
                    if row_id_1h is not None:
                        generated.append(sig_1h)

            tot_market_1h = analyze_game_market(game["game_id"], game["sport"], db_path=db_path, market="totals_1h")
            if tot_market_1h:
                sig_tot_1h = evaluate_total_matchup(game, fair_1h, tot_market_1h, market_type="totals_1h")
                if sig_tot_1h:
                    sig_tot_1h = _with_model_version(sig_tot_1h, fair, ot48_active)
                    row_id_tot_1h = persist_signal(sig_tot_1h, db_path=db_path)
                    if row_id_tot_1h is not None:
                        generated.append(sig_tot_1h)

    logger.info("Signal evaluation complete. New signals logged: %d", len(generated))
    return generated


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    sigs = run_signal_evaluation()
    for s in sigs:
        print(f"[Tier {s.tier}] {s.sport} {s.recommended_side} | Fair {s.fair_line:+.1f} | Edge {s.stat_edge:.2f} | Stake {s.stake_units}u")
