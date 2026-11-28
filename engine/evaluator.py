"""Decision matrix combining Statistical Edge + RLM / Sharp Money, staking, logging, and Telegram alerts."""

from __future__ import annotations

import logging
from dataclasses import dataclass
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
from engine.market_signals import MarketSignalResult, analyze_game_market
from engine.probability import no_vig_implied_probs, simulate_spread_probability
from ingestors.odds_api import parse_utc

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


def evaluate_matchup(
    game: dict[str, Any],
    fair: FairLineResult,
    market: MarketSignalResult,
    market_type: str = "spreads",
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
    sport = str(game["sport"]).upper()
    is_1h = market_type == "spreads_1h"

    if sport == "NHL":
        # NHL Puck Line (±1.5): evaluate edge in no-vig probability % (model cover prob - no-vig market prob)
        if is_1h:
            return None
        threshold = settings.nhl_puckline_edge_prob_threshold
        home_m_line = market.current_home_line
        away_m_line = round(-home_m_line, 2)
        h_odds = market.current_home_odds if market.current_home_odds is not None else -110.0
        a_odds = market.current_away_odds if market.current_away_odds is not None else -110.0
        mkt_hp, mkt_ap = no_vig_implied_probs(h_odds, a_odds)
        if mkt_hp is None or mkt_ap is None:
            mkt_hp, mkt_ap = 50.0, 50.0

        lam_h = fair.components.get("lambda_home")
        lam_a = fair.components.get("lambda_away")
        h_cov, _, _, _, _ = simulate_spread_probability(
            "NHL", fair.fair_home_spread, home_m_line, h_odds,
            fair_total=fair.fair_total, lambda_side=lam_h, lambda_opp=lam_a,
        )
        a_cov, _, _, _, _ = simulate_spread_probability(
            "NHL", round(-fair.fair_home_spread, 2), away_m_line, a_odds,
            fair_total=fair.fair_total, lambda_side=lam_a, lambda_opp=lam_h,
        )
        h_edge = round(h_cov - mkt_hp, 2)
        a_edge = round(a_cov - mkt_ap, 2)

        if h_edge >= a_edge:
            side_key = "home"
            side_team = str(game["home_team"])
            side_market_line = home_m_line
            side_fair_line = fair.fair_home_spread
            stat_edge = h_edge
            market_moving_against = (market.prob_move_pct is not None and market.prob_move_pct <= -settings.rlm_nhl_prob_min_move) or market.line_move >= 1.0
        else:
            side_key = "away"
            side_team = str(game["away_team"])
            side_market_line = away_m_line
            side_fair_line = round(-fair.fair_home_spread, 2)
            stat_edge = a_edge
            market_moving_against = (market.prob_move_pct is not None and market.prob_move_pct >= settings.rlm_nhl_prob_min_move) or market.line_move <= -1.0

        if stat_edge < threshold:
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
            market_moving_against = market.line_move >= adverse_move_limit  # Moving away from home
        else:
            side_key = "away"
            side_team = str(game["away_team"])
            side_market_line = round(-market.current_home_line, 2)
            side_fair_line = round(-fair.fair_home_spread, 2)
            market_moving_against = market.line_move <= -adverse_move_limit  # Moving toward home (against away)

    rlm_confirms = market.rlm_detected and market.rlm_side == side_key
    sharp_confirms = market.sharp_money_detected and market.sharp_side == side_key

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
        )

    tier = 0
    stake = 0.0
    notes_parts: list[str] = []

    tier2_threshold = (
        settings.nba_tier2_edge_threshold
        if (sport == "NBA" and not is_1h)
        else round(threshold * settings.tier2_edge_multiplier, 2)
    )

    if stat_edge >= threshold and (rlm_confirms or sharp_confirms):
        tier = 1
        stake = settings.tier1_stake_units
        if rlm_confirms:
            notes_parts.append("RLM confirmed")
        if sharp_confirms:
            notes_parts.append(f"Sharp Money +{market.money_diff_pct:.0f}%" if market.money_diff_pct else "Sharp Money confirmed")
        if market.key_number_crossed:
            notes_parts.append(f"Crossed NFL Key #{int(market.key_number_crossed)}")
    elif stat_edge >= tier2_threshold and not market_moving_against:
        tier = 2
        stake = settings.tier2_stake_units
        notes_parts.append("Pure Statistical Edge (no adverse market move)")
    else:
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
    )


def send_telegram_alert(signal: EvaluatedSignal) -> bool:
    """Send a formatted Telegram Bot API alert for Tier 1 / Tier 2 signals."""
    if signal.injury_shock_blocked or signal.stake_units <= 0:
        return False

    if not settings.telegram_bot_token or not settings.telegram_chat_id:
        logger.info("[Telegram disabled] Alert ready: Tier %d | %s | Edge %.2f pts", signal.tier, signal.recommended_side, signal.stat_edge)
        return False

    tier_badge = "TIER 1 (EDGE + SHARP)" if signal.tier == 1 else "TIER 2 (STAT EDGE)"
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
        f"*Fair Line:* `{signal.fair_line:+.1f}` | *Edge:* `+{signal.stat_edge:.2f} pts`\n"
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
                injury_shock_blocked, notes, market
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            ),
        )
        return int(cur.lastrowid)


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
        )
        if not fair:
            continue

        # 1. Full-game spreads evaluation
        market = analyze_game_market(game["game_id"], game["sport"], db_path=db_path, market="spreads")
        if market:
            sig = evaluate_matchup(game, fair, market, market_type="spreads")
            if sig:
                row_id = persist_signal(sig, db_path=db_path)
                if row_id is not None:
                    generated.append(sig)
                    if send_alerts and not sig.injury_shock_blocked:
                        send_telegram_alert(sig)

        # 2. First-half (1H) spreads evaluation (NFL & NBA only — NHL has 3 periods)
        if str(game["sport"]).upper() != "NHL":
            market_1h = analyze_game_market(game["game_id"], game["sport"], db_path=db_path, market="spreads_1h")
            if market_1h:
                h_prof = get_latest_team_half_profile(game["sport"], game["home_team"], db_path=db_path)
                a_prof = get_latest_team_half_profile(game["sport"], game["away_team"], db_path=db_path)
                fair_1h = calculate_first_half_fair_line(fair, h_prof, a_prof)
                sig_1h = evaluate_matchup(game, fair_1h, market_1h, market_type="spreads_1h")
                if sig_1h:
                    row_id_1h = persist_signal(sig_1h, db_path=db_path)
                    if row_id_1h is not None:
                        generated.append(sig_1h)

    logger.info("Signal evaluation complete. New signals logged: %d", len(generated))
    return generated


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    sigs = run_signal_evaluation()
    for s in sigs:
        print(f"[Tier {s.tier}] {s.sport} {s.recommended_side} | Fair {s.fair_line:+.1f} | Edge {s.stat_edge:.2f} | Stake {s.stake_units}u")
