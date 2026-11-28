"""Market signal detection: Reverse Line Movement (RLM), Sharp Money Discrepancy, and NBA Injury Shock filter."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from config.settings import settings
from db.database import db_session
from ingestors.odds_api import parse_utc


@dataclass(frozen=True)
class MarketSignalResult:
    bookmaker: str
    opening_home_line: float
    current_home_line: float
    line_move: float  # current_home_line - opening_home_line (negative => move toward home)
    rlm_detected: bool
    rlm_side: str | None  # 'home' | 'away' | None
    sharp_money_detected: bool
    sharp_side: str | None  # 'home' | 'away' | None
    home_bets_pct: float | None
    away_bets_pct: float | None
    home_money_pct: float | None
    away_money_pct: float | None
    money_diff_pct: float | None
    injury_shock: bool
    key_number_crossed: float | None


def crossed_nfl_key_number(opening_line: float, current_line: float) -> float | None:
    """Return key number (3.0 or 7.0) if spread moved onto or across +-3 or +-7."""
    if opening_line == current_line:
        return None
    low = min(opening_line, current_line)
    high = max(opening_line, current_line)
    for key in settings.nfl_key_numbers:
        for signed_key in (-key, key):
            if low < signed_key < high:
                return key
            if (opening_line < signed_key == current_line) or (opening_line > signed_key == current_line):
                return key
            if (current_line < signed_key == opening_line) or (current_line > signed_key == opening_line):
                return key
    return None


def detect_nba_injury_shock(snapshots: list[dict[str, Any]], threshold_points: float | None = None) -> bool:
    """
    Anti-Noise Filter (NBA):
    If line moves > threshold within <= 15 minutes, flag injury_shock = True
    (indicates breaking injury news rather than quiet sharp money).
    """
    if len(snapshots) < 2:
        return False

    limit = threshold_points if threshold_points is not None else settings.nba_injury_shock_points
    ordered = sorted(snapshots, key=lambda s: parse_utc(str(s["timestamp"])))
    latest = ordered[-1]
    latest_ts = parse_utc(str(latest["timestamp"]))
    latest_line = float(latest["home_line"])
    window = timedelta(minutes=settings.nba_injury_shock_minutes)

    for prev in reversed(ordered[:-1]):
        prev_ts = parse_utc(str(prev["timestamp"]))
        if latest_ts - prev_ts <= window:
            if abs(latest_line - float(prev["home_line"])) > limit:
                return True
        else:
            break
    return False


def evaluate_market_signals(
    sport: str,
    snapshots: list[dict[str, Any]],
    latest_split: dict[str, Any] | None = None,
    bookmaker: str = "pinnacle",
    period: str = "full",
) -> MarketSignalResult | None:
    """Compute RLM, Sharp Money discrepancy, and Injury Shock from ordered snapshots + splits."""
    valid = [s for s in snapshots if s.get("home_line") is not None]
    if not valid:
        return None

    ordered = sorted(valid, key=lambda s: parse_utc(str(s["timestamp"])))
    opening_row = next((s for s in ordered if s.get("is_opening")), ordered[0])
    current_row = ordered[-1]

    opening_line = float(opening_row["home_line"])
    current_line = float(current_row["home_line"])
    line_move = round(current_line - opening_line, 2)

    sport_upper = sport.upper()
    is_1h = period == "1h"
    if sport_upper == "NFL":
        if is_1h:
            key_crossed = 3.0 if (min(opening_line, current_line) <= 3.0 <= max(opening_line, current_line) or min(opening_line, current_line) <= -3.0 <= max(opening_line, current_line)) and opening_line != current_line else None
        else:
            key_crossed = crossed_nfl_key_number(opening_line, current_line)
    else:
        key_crossed = None
    shock_limit = settings.nba_1h_injury_shock_points if is_1h else settings.nba_injury_shock_points
    injury_shock = detect_nba_injury_shock(ordered, threshold_points=shock_limit) if sport_upper == "NBA" else False

    home_bets = float(latest_split["home_bets_pct"]) if latest_split and latest_split.get("home_bets_pct") is not None else None
    away_bets = float(latest_split["away_bets_pct"]) if latest_split and latest_split.get("away_bets_pct") is not None else None
    home_money = float(latest_split["home_money_pct"]) if latest_split and latest_split.get("home_money_pct") is not None else None
    away_money = float(latest_split["away_money_pct"]) if latest_split and latest_split.get("away_money_pct") is not None else None
    if (home_bets or 0.0) + (away_bets or 0.0) <= 0.0:
        home_bets = away_bets = None
    if (home_money or 0.0) + (away_money or 0.0) <= 0.0:
        home_money = away_money = None

    # RLM Detection
    rlm_detected = False
    rlm_side: str | None = None
    if is_1h:
        min_move = settings.rlm_nfl_1h_min_move if sport_upper == "NFL" else settings.rlm_nba_1h_min_move
    else:
        min_move = settings.rlm_nfl_min_move if sport_upper == "NFL" else settings.rlm_nba_min_move
    move_magnitude = abs(line_move)
    significant_move = (move_magnitude >= min_move) or (sport_upper == "NFL" and key_crossed is not None and move_magnitude >= 0.5)

    if significant_move:
        if line_move < 0 and home_bets is not None and home_bets <= settings.rlm_public_max_pct:
            # Line moved toward HOME despite <=40% public tickets on HOME
            rlm_detected = True
            rlm_side = "home"
        elif line_move > 0 and away_bets is not None and away_bets <= settings.rlm_public_max_pct:
            # Line moved toward AWAY despite <=40% public tickets on AWAY
            rlm_detected = True
            rlm_side = "away"
    elif len(ordered) >= 3:
        # Peak/trough reversal RLM: detects strong post-opening reversal (>= min_move + 0.5)
        # even when current line happens to return near book 30's early opener.
        post_lines = [float(s["home_line"]) for s in ordered[1:]]
        swing_min = min_move + 0.5
        drop_from_high = current_line - max(post_lines)  # negative => moved toward HOME
        rise_from_low = current_line - min(post_lines)   # positive => moved toward AWAY
        if drop_from_high <= -swing_min and home_bets is not None and home_bets <= settings.rlm_public_max_pct:
            rlm_detected = True
            rlm_side = "home"
        elif rise_from_low >= swing_min and away_bets is not None and away_bets <= settings.rlm_public_max_pct:
            rlm_detected = True
            rlm_side = "away"

    # Sharp Money Discrepancy (% Money - % Bets >= 10% AND % Money >= 55% AND % Bets <= 50%)
    sharp_money_detected = False
    sharp_side: str | None = None
    money_diff_pct: float | None = None

    home_diff = (home_money - home_bets) if (home_money is not None and home_bets is not None) else None
    away_diff = (away_money - away_bets) if (away_money is not None and away_bets is not None) else None

    if home_diff is not None and away_diff is not None:
        home_qualifies = (
            home_diff >= settings.sharp_money_diff_min_pct
            and home_money is not None
            and home_money >= settings.sharp_money_min_pct
            and home_bets is not None
            and home_bets <= settings.sharp_tickets_max_pct
        )
        away_qualifies = (
            away_diff >= settings.sharp_money_diff_min_pct
            and away_money is not None
            and away_money >= settings.sharp_money_min_pct
            and away_bets is not None
            and away_bets <= settings.sharp_tickets_max_pct
        )
        if home_qualifies and (not away_qualifies or home_diff >= away_diff):
            sharp_money_detected = True
            sharp_side = "home"
            money_diff_pct = round(home_diff, 1)
        elif away_qualifies:
            sharp_money_detected = True
            sharp_side = "away"
            money_diff_pct = round(away_diff, 1)
        else:
            money_diff_pct = round(max(home_diff, away_diff), 1)

    return MarketSignalResult(
        bookmaker=bookmaker,
        opening_home_line=opening_line,
        current_home_line=current_line,
        line_move=line_move,
        rlm_detected=rlm_detected,
        rlm_side=rlm_side,
        sharp_money_detected=sharp_money_detected,
        sharp_side=sharp_side,
        home_bets_pct=home_bets,
        away_bets_pct=away_bets,
        home_money_pct=home_money,
        away_money_pct=away_money,
        money_diff_pct=money_diff_pct,
        injury_shock=injury_shock,
        key_number_crossed=key_crossed,
    )


def analyze_game_market(
    game_id: str,
    sport: str,
    db_path: Path | None = None,
    market: str = "spreads",
) -> MarketSignalResult | None:
    """Load snapshots (preferring Pinnacle, then Circa, then any book) + latest public splits from SQLite."""
    with db_session(db_path=db_path, read_only=False) as conn:
        chosen_book = None
        snapshots: list[dict[str, Any]] = []

        for candidate in (*settings.sharp_bookmakers, *settings.odds_bookmakers):
            rows = conn.execute(
                """
                SELECT * FROM odds_snapshots
                WHERE game_id = ? AND bookmaker = ? AND market = ?
                ORDER BY timestamp ASC, id ASC
                """,
                (game_id, candidate, market),
            ).fetchall()
            if rows:
                chosen_book = candidate
                snapshots = [dict(r) for r in rows]
                break

        if not snapshots:
            rows = conn.execute(
                """
                SELECT * FROM odds_snapshots
                WHERE game_id = ? AND market = ?
                ORDER BY timestamp ASC, id ASC
                """,
                (game_id, market),
            ).fetchall()
            if rows:
                chosen_book = str(rows[-1]["bookmaker"])
                snapshots = [dict(r) for r in rows if r["bookmaker"] == chosen_book]

        if not snapshots:
            return None

        split_row = conn.execute(
            """
            SELECT * FROM public_splits
            WHERE game_id = ? AND market = ?
            ORDER BY timestamp DESC, id DESC
            LIMIT 1
            """,
            (game_id, market),
        ).fetchone()
        latest_split = dict(split_row) if split_row else None

    period = "1h" if market.endswith("_1h") else "full"
    if market in ("totals", "totals_1h"):
        return evaluate_total_market_signals(
            sport=sport,
            snapshots=snapshots,
            latest_split=latest_split,
            bookmaker=chosen_book or "pinnacle",
            period=period,
        )
    return evaluate_market_signals(
        sport=sport,
        snapshots=snapshots,
        latest_split=latest_split,
        bookmaker=chosen_book or "pinnacle",
        period=period,
    )


def evaluate_total_market_signals(
    sport: str,
    snapshots: list[dict[str, Any]],
    latest_split: dict[str, Any] | None = None,
    bookmaker: str = "pinnacle",
    period: str = "full",
) -> MarketSignalResult | None:
    """
    Evaluate Over/Under (totals) RLM, Sharp Money discrepancy, and Injury Shock.
    Convention:
      - home_line = total line (e.g., 215.5 or 48.5)
      - home_bets_pct / home_money_pct = OVER %
      - away_bets_pct / away_money_pct = UNDER %
      - rlm_side / sharp_side = 'over' | 'under' | None
    """
    valid = [s for s in snapshots if s.get("home_line") is not None]
    if not valid:
        return None

    ordered = sorted(valid, key=lambda s: parse_utc(str(s["timestamp"])))
    opening_row = next((s for s in ordered if s.get("is_opening")), ordered[0])
    current_row = ordered[-1]

    opening_total = float(opening_row["home_line"])
    current_total = float(current_row["home_line"])
    line_move = round(current_total - opening_total, 2)  # + => toward Over, - => toward Under

    sport_upper = sport.upper()
    is_1h = period == "1h"
    shock_limit = settings.nba_1h_total_injury_shock_points if is_1h else settings.nba_total_injury_shock_points
    injury_shock = (
        detect_nba_injury_shock(ordered, threshold_points=shock_limit)
        if sport_upper == "NBA"
        else False
    )

    over_bets = float(latest_split["home_bets_pct"]) if latest_split and latest_split.get("home_bets_pct") is not None else None
    under_bets = float(latest_split["away_bets_pct"]) if latest_split and latest_split.get("away_bets_pct") is not None else None
    over_money = float(latest_split["home_money_pct"]) if latest_split and latest_split.get("home_money_pct") is not None else None
    under_money = float(latest_split["away_money_pct"]) if latest_split and latest_split.get("away_money_pct") is not None else None
    if (over_bets or 0.0) + (under_bets or 0.0) <= 0.0:
        over_bets = under_bets = None
    if (over_money or 0.0) + (under_money or 0.0) <= 0.0:
        over_money = under_money = None

    if is_1h:
        min_move = settings.rlm_nfl_1h_total_min_move if sport_upper == "NFL" else settings.rlm_nba_1h_total_min_move
    else:
        min_move = settings.rlm_nfl_total_min_move if sport_upper == "NFL" else settings.rlm_nba_total_min_move
    rlm_detected = False
    rlm_side: str | None = None

    if abs(line_move) >= min_move:
        if line_move > 0 and over_bets is not None and over_bets <= settings.rlm_public_max_pct:
            # Total moved UP (toward OVER) despite <=40% public tickets on OVER
            rlm_detected = True
            rlm_side = "over"
        elif line_move < 0 and under_bets is not None and under_bets <= settings.rlm_public_max_pct:
            # Total moved DOWN (toward UNDER) despite <=40% public tickets on UNDER
            rlm_detected = True
            rlm_side = "under"
    elif len(ordered) >= 3:
        # Peak/trough reversal RLM (e.g., total peaked at 41.5 then fell to 39.5 vs 78% OVER tickets)
        post_totals = [float(s["home_line"]) for s in ordered[1:]]
        swing_min = min_move + 0.5
        drop_from_peak = current_total - max(post_totals)    # negative => sharp push toward UNDER
        rise_from_trough = current_total - min(post_totals)  # positive => sharp push toward OVER
        if drop_from_peak <= -swing_min and under_bets is not None and under_bets <= settings.rlm_public_max_pct:
            rlm_detected = True
            rlm_side = "under"
        elif rise_from_trough >= swing_min and over_bets is not None and over_bets <= settings.rlm_public_max_pct:
            rlm_detected = True
            rlm_side = "over"

    sharp_money_detected = False
    sharp_side: str | None = None
    money_diff_pct: float | None = None

    over_diff = (over_money - over_bets) if (over_money is not None and over_bets is not None) else None
    under_diff = (under_money - under_bets) if (under_money is not None and under_bets is not None) else None

    if over_diff is not None and under_diff is not None:
        over_qualifies = (
            over_diff >= settings.sharp_money_diff_min_pct
            and over_money is not None
            and over_money >= settings.sharp_money_min_pct
            and over_bets is not None
            and over_bets <= settings.sharp_tickets_max_pct
        )
        under_qualifies = (
            under_diff >= settings.sharp_money_diff_min_pct
            and under_money is not None
            and under_money >= settings.sharp_money_min_pct
            and under_bets is not None
            and under_bets <= settings.sharp_tickets_max_pct
        )
        if over_qualifies and (not under_qualifies or over_diff >= under_diff):
            sharp_money_detected = True
            sharp_side = "over"
            money_diff_pct = round(over_diff, 1)
        elif under_qualifies:
            sharp_money_detected = True
            sharp_side = "under"
            money_diff_pct = round(under_diff, 1)
        else:
            money_diff_pct = round(max(over_diff, under_diff), 1)

    return MarketSignalResult(
        bookmaker=bookmaker,
        opening_home_line=opening_total,
        current_home_line=current_total,
        line_move=line_move,
        rlm_detected=rlm_detected,
        rlm_side=rlm_side,
        sharp_money_detected=sharp_money_detected,
        sharp_side=sharp_side,
        home_bets_pct=over_bets,
        away_bets_pct=under_bets,
        home_money_pct=over_money,
        away_money_pct=under_money,
        money_diff_pct=money_diff_pct,
        injury_shock=injury_shock,
        key_number_crossed=None,
    )
