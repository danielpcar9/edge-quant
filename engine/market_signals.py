"""Market signal detection: Reverse Line Movement (RLM), Sharp Money Discrepancy, and NBA Injury Shock filter."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from typing import Any

from config.settings import settings
from db.database import db_session
from engine.probability import no_vig_implied_probs
from ingestors.odds_api import _sanitize_split_pair, parse_utc


@dataclass(frozen=True)
class MarketSignalResult:
    bookmaker: str
    opening_home_line: float
    current_home_line: float
    line_move: float  # current_home_line - opening_home_line (negative => move toward home for spreads)
    rlm_detected: bool
    rlm_side: str | None  # 'home' | 'away' | 'over' | 'under' | None
    sharp_money_detected: bool
    sharp_side: str | None  # 'home' | 'away' | 'over' | 'under' | None
    home_bets_pct: float | None
    away_bets_pct: float | None
    home_money_pct: float | None
    away_money_pct: float | None
    money_diff_pct: float | None
    injury_shock: bool
    key_number_crossed: float | None
    opening_home_prob: float | None = None
    current_home_prob: float | None = None
    prob_move_pct: float | None = None  # + => moved toward home/over, - => moved toward away/under
    opening_home_odds: float | None = None
    opening_away_odds: float | None = None
    current_home_odds: float | None = None
    current_away_odds: float | None = None
    # True when the consensus lagged the books and the current line is a real book quote instead: never a signal
    stale_consensus: bool = False


# Stale consensus guard: Action Network's consensus can lag the books for a sync or more after late news (DAL @ GS
# 2026-12-22: Curry out, five books at 223.5/222.5, consensus still 227.5). It is stale when at least
# STALE_CONSENSUS_MIN_BOOKS books, and most of those quoted at or after the consensus' own last row, sit this far
# from it on the same side.
STALE_CONSENSUS_MIN_BOOKS = 3
STALE_CONSENSUS_LINE_PTS = 1.0
STALE_CONSENSUS_ML_PP = 3.0  # Moneyline: percentage points of no-vig probability (about one NBA point)
STALE_CONSENSUS_REASON = "Línea en movimiento: consenso atrasado frente a las casas · Pasar"


def live_quote_if_consensus_stale(
    sport: str,
    market: str,
    consensus_row: dict[str, Any],
    book_rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Return the real book quote closest to the books' median when the consensus is stale, else None."""
    if sport.upper() == "NHL" and market == "spreads":
        return None  # puck lines flip between -1.5 and +1.5 at normal prices
    is_ml = market == "moneyline"

    def _value(row: dict[str, Any]) -> float | None:
        prob = no_vig_implied_probs(row.get("home_odds"), row.get("away_odds"))[0]
        if is_ml or prob is None:
            return prob
        return float(row["home_line"]) if row.get("home_line") is not None else None

    base = _value(consensus_row) if is_ml else consensus_row.get("home_line")
    if base is None:
        return None
    since = parse_utc(str(consensus_row["timestamp"]))
    latest: dict[str, dict[str, Any]] = {}
    for row in sorted(book_rows, key=lambda r: parse_utc(str(r["timestamp"]))):
        if row["bookmaker"] != "consensus" and _value(row) is not None:
            latest[str(row["bookmaker"])] = row
    fresh = [r for r in latest.values() if parse_utc(str(r["timestamp"])) >= since]
    limit = STALE_CONSENSUS_ML_PP if is_ml else STALE_CONSENSUS_LINE_PTS
    above = [r for r in fresh if _value(r) - base >= limit]
    below = [r for r in fresh if base - _value(r) >= limit]
    moved = max(above, below, key=len)
    if len(moved) < STALE_CONSENSUS_MIN_BOOKS or 2 * len(moved) <= len(fresh):
        return None
    mid = median(_value(r) for r in moved)
    order = {b: i for i, b in enumerate(settings.odds_bookmakers)}
    return min(moved, key=lambda r: (abs(_value(r) - mid), order.get(r["bookmaker"], len(order)), r["bookmaker"]))


def with_live_quote(
    conn: Any,
    game_id: str,
    market: str,
    book: str | None,
    snapshots: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Append the live book quote to a stale consensus series (in memory only: stored rows are never changed).

    Shared by engine/evaluator.py and api/server.py loaders so both price the same line; the appended row carries
    `stale_consensus`, which every evaluator turns into SKIP.
    """
    if book != "consensus" or not snapshots:
        return snapshots
    game = conn.execute("SELECT sport FROM games WHERE game_id = ? AND status = 'scheduled'", (game_id,)).fetchone()
    if not game:
        return snapshots
    if market == "moneyline":
        rows = conn.execute(
            "SELECT * FROM moneyline_odds WHERE game_id = ? AND bookmaker != 'consensus' AND quality_flag IS NULL ORDER BY id",
            (game_id,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM odds_snapshots WHERE game_id = ? AND bookmaker != 'consensus' AND market = ? ORDER BY id",
            (game_id, market),
        ).fetchall()
    last = max(snapshots, key=lambda s: (parse_utc(str(s["timestamp"])), int(s["id"])))
    quote = live_quote_if_consensus_stale(str(game["sport"]), market, last, [dict(r) for r in rows])
    if quote is None:
        return snapshots
    fields = ("timestamp", "bookmaker", "home_line", "home_odds", "away_line", "away_odds")
    live = {
        **last,
        **{k: quote[k] for k in fields if k in quote},
        "id": max(int(last["id"]), int(quote["id"])) + 1,  # sorts after a consensus row of the same sync
        "is_opening": 0,
        "is_closing": 0,
        "stale_consensus": True,
    }
    return [*snapshots, live]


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


def _money_supports_rlm(
    side_bets_pct: float | None,
    side_money_pct: float | None,
) -> bool:
    """Guardrail 1 (M >= B): when money splits are present, require side_money_pct >= side_bets_pct."""
    if side_bets_pct is None:
        return False
    if side_money_pct is None:
        return True
    return side_money_pct >= side_bets_pct


def _live_contradicts_open_rlm(
    ordered: list[dict[str, Any]],
    opening_row: dict[str, Any],
    current_line: float,
    expected_move_sign: int,
    contra_threshold: float = 0.5,
) -> bool:
    """
    Guardrail 2 (no_live_contra): reject open -> curr RLM when post-opening live snapshots (s1 -> sN)
    moved >= contra_threshold (0.5 pts) in the opposite direction of expected_move_sign (-1 down, +1 up).
    """
    live_rows = [s for s in ordered if s is not opening_row and not s.get("is_opening")]
    if len(live_rows) < 2:
        return False
    first_live_line = float(live_rows[0]["home_line"])
    live_move = round(current_line - first_live_line, 2)
    return (live_move * expected_move_sign) <= -contra_threshold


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

    home_bets, away_bets = _sanitize_split_pair(
        latest_split.get("home_bets_pct") if latest_split else None,
        latest_split.get("away_bets_pct") if latest_split else None,
    )
    home_money, away_money = _sanitize_split_pair(
        latest_split.get("home_money_pct") if latest_split else None,
        latest_split.get("away_money_pct") if latest_split else None,
    )

    # Compute no-vig probability movement (essential for NHL Puck Line ±1.5 where juice moves instead of handicap)
    curr_hp, _ = no_vig_implied_probs(current_row.get("home_odds"), current_row.get("away_odds"))
    if opening_line == current_line:
        open_hp, _ = no_vig_implied_probs(opening_row.get("home_odds"), opening_row.get("away_odds"))
    else:
        # When an NHL puck line flips favorite (-1.5 <-> +1.5), do NOT compare the
        # opposite handicap's probability against the current handicap. Anchor opening_home_prob
        # to the earliest snapshot that shares current_line (falling back to curr_hp).
        same_line_open = next(
            (s for s in ordered if float(s["home_line"]) == current_line),
            current_row,
        )
        open_hp, _ = no_vig_implied_probs(same_line_open.get("home_odds"), same_line_open.get("away_odds"))
    prob_move: float | None = None
    if open_hp is not None and curr_hp is not None and opening_line == current_line:
        prob_move = round(curr_hp - open_hp, 2)

    # RLM Detection
    rlm_detected = False
    rlm_side: str | None = None
    if sport_upper == "NHL":
        # NHL Puck Line: require genuine implied no-vig probability movement on the same line
        # (never treat -1.5 <-> +1.5 favorite flips as RLM; OOS 2025-26 Flip RLM went 24.1% ATS / -32.9% ROI)
        if prob_move is not None and abs(prob_move) >= settings.rlm_nhl_prob_min_move:
            if (
                prob_move > 0
                and home_bets is not None
                and home_bets <= settings.rlm_public_max_pct
                and _money_supports_rlm(home_bets, home_money)
            ):
                rlm_detected = True
                rlm_side = "home"
            elif (
                prob_move < 0
                and away_bets is not None
                and away_bets <= settings.rlm_public_max_pct
                and _money_supports_rlm(away_bets, away_money)
            ):
                rlm_detected = True
                rlm_side = "away"
        elif len(ordered) >= 3 and curr_hp is not None:
            same_line_probs = [
                no_vig_implied_probs(s.get("home_odds"), s.get("away_odds"))[0]
                for s in ordered[1:]
                if float(s["home_line"]) == current_line
            ]
            valid_probs = [p for p in same_line_probs if p is not None]
            if valid_probs:
                swing_min = settings.rlm_nhl_prob_min_move + 1.0
                rise_from_low = curr_hp - min(valid_probs)
                drop_from_high = curr_hp - max(valid_probs)
                if (
                    rise_from_low >= swing_min
                    and home_bets is not None
                    and home_bets <= settings.rlm_public_max_pct
                    and _money_supports_rlm(home_bets, home_money)
                ):
                    rlm_detected = True
                    rlm_side = "home"
                elif (
                    drop_from_high <= -swing_min
                    and away_bets is not None
                    and away_bets <= settings.rlm_public_max_pct
                    and _money_supports_rlm(away_bets, away_money)
                ):
                    rlm_detected = True
                    rlm_side = "away"
    else:
        if is_1h:
            min_move = settings.rlm_nfl_1h_min_move if sport_upper == "NFL" else settings.rlm_nba_1h_min_move
        else:
            min_move = settings.rlm_nfl_min_move if sport_upper == "NFL" else settings.rlm_nba_min_move
        move_magnitude = abs(line_move)
        significant_move = (move_magnitude >= min_move) or (
            sport_upper == "NFL" and key_crossed is not None and move_magnitude >= 0.5
        )

        if significant_move:
            if (
                line_move < 0
                and home_bets is not None
                and home_bets <= settings.rlm_public_max_pct
                and _money_supports_rlm(home_bets, home_money)
                and not _live_contradicts_open_rlm(ordered, opening_row, current_line, expected_move_sign=-1)
            ):
                # Line moved toward HOME despite <=45% public tickets on HOME (money supports & live agrees)
                rlm_detected = True
                rlm_side = "home"
            elif (
                line_move > 0
                and away_bets is not None
                and away_bets <= settings.rlm_public_max_pct
                and _money_supports_rlm(away_bets, away_money)
                and not _live_contradicts_open_rlm(ordered, opening_row, current_line, expected_move_sign=1)
            ):
                # Line moved toward AWAY despite <=45% public tickets on AWAY (money supports & live agrees)
                rlm_detected = True
                rlm_side = "away"
        elif len(ordered) >= 3:
            # Peak/trough reversal RLM: detects strong post-opening reversal (>= min_move + 0.5)
            # even when current line happens to return near book 30's early opener.
            post_lines = [float(s["home_line"]) for s in ordered[1:]]
            swing_min = min_move + 0.5
            drop_from_high = current_line - max(post_lines)  # negative => moved toward HOME
            rise_from_low = current_line - min(post_lines)   # positive => moved toward AWAY
            if (
                drop_from_high <= -swing_min
                and home_bets is not None
                and home_bets <= settings.rlm_public_max_pct
                and _money_supports_rlm(home_bets, home_money)
            ):
                rlm_detected = True
                rlm_side = "home"
            elif (
                rise_from_low >= swing_min
                and away_bets is not None
                and away_bets <= settings.rlm_public_max_pct
                and _money_supports_rlm(away_bets, away_money)
            ):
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
        opening_home_prob=open_hp,
        current_home_prob=curr_hp,
        prob_move_pct=prob_move,
        opening_home_odds=float(opening_row["home_odds"]) if opening_row.get("home_odds") is not None else None,
        opening_away_odds=float(opening_row["away_odds"]) if opening_row.get("away_odds") is not None else None,
        current_home_odds=float(current_row["home_odds"]) if current_row.get("home_odds") is not None else None,
        current_away_odds=float(current_row["away_odds"]) if current_row.get("away_odds") is not None else None,
        stale_consensus=bool(current_row.get("stale_consensus")),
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
        snapshots = with_live_quote(conn, game_id, market, chosen_book, snapshots)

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


def analyze_moneyline_market(
    game_id: str,
    sport: str,
    db_path: Path | None = None,
) -> tuple[MarketSignalResult, list[dict[str, Any]]] | None:
    """Load moneyline_odds snapshots (preferring sharp books) + latest moneyline public splits."""
    with db_session(db_path=db_path, read_only=False) as conn:
        chosen_book = None
        snapshots: list[dict[str, Any]] = []
        for candidate in (*settings.sharp_bookmakers, *settings.odds_bookmakers):
            rows = conn.execute(
                """
                SELECT * FROM moneyline_odds
                WHERE game_id = ? AND bookmaker = ? AND home_odds IS NOT NULL AND away_odds IS NOT NULL AND quality_flag IS NULL
                ORDER BY timestamp ASC, id ASC
                """,
                (game_id, candidate),
            ).fetchall()
            if rows:
                chosen_book = candidate
                snapshots = [dict(r) for r in rows]
                break

        if not snapshots:
            rows = conn.execute(
                """
                SELECT * FROM moneyline_odds
                WHERE game_id = ? AND home_odds IS NOT NULL AND away_odds IS NOT NULL AND quality_flag IS NULL
                ORDER BY timestamp ASC, id ASC
                """,
                (game_id,),
            ).fetchall()
            if rows:
                chosen_book = str(rows[-1]["bookmaker"])
                snapshots = [dict(r) for r in rows if r["bookmaker"] == chosen_book]

        if not snapshots:
            return None
        snapshots = with_live_quote(conn, game_id, "moneyline", chosen_book, snapshots)

        split_row = conn.execute(
            """
            SELECT * FROM public_splits
            WHERE game_id = ? AND market = 'moneyline'
            ORDER BY timestamp DESC, id DESC
            LIMIT 1
            """,
            (game_id,),
        ).fetchone()
        latest_split = dict(split_row) if split_row else None

    res = evaluate_moneyline_market_signals(
        sport=sport,
        ml_snapshots=snapshots,
        latest_split=latest_split,
        bookmaker=chosen_book or "consensus",
    )
    if not res:
        return None
    return res, snapshots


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

    over_bets, under_bets = _sanitize_split_pair(
        latest_split.get("home_bets_pct") if latest_split else None,
        latest_split.get("away_bets_pct") if latest_split else None,
    )
    over_money, under_money = _sanitize_split_pair(
        latest_split.get("home_money_pct") if latest_split else None,
        latest_split.get("away_money_pct") if latest_split else None,
    )

    open_ov_p, _ = no_vig_implied_probs(opening_row.get("home_odds"), opening_row.get("away_odds"))
    curr_ov_p, _ = no_vig_implied_probs(current_row.get("home_odds"), current_row.get("away_odds"))
    tot_prob_move = (
        round(curr_ov_p - open_ov_p, 2)
        if (open_ov_p is not None and curr_ov_p is not None and opening_total == current_total)
        else None
    )

    if is_1h:
        min_move = settings.rlm_nfl_1h_total_min_move if sport_upper == "NFL" else settings.rlm_nba_1h_total_min_move
    elif sport_upper == "NHL":
        min_move = settings.rlm_nhl_total_min_move
    else:
        min_move = settings.rlm_nfl_total_min_move if sport_upper == "NFL" else settings.rlm_nba_total_min_move
    rlm_detected = False
    rlm_side: str | None = None
    total_pub_max = settings.rlm_total_public_max_pct

    if abs(line_move) >= min_move:
        if (
            line_move > 0
            and over_bets is not None
            and over_bets <= total_pub_max
            and _money_supports_rlm(over_bets, over_money)
            and not _live_contradicts_open_rlm(ordered, opening_row, current_total, expected_move_sign=1)
        ):
            # Total moved UP (toward OVER) despite <=40% public tickets on OVER (money supports & live agrees)
            rlm_detected = True
            rlm_side = "over"
        elif (
            line_move < 0
            and under_bets is not None
            and under_bets <= total_pub_max
            and _money_supports_rlm(under_bets, under_money)
            and not _live_contradicts_open_rlm(ordered, opening_row, current_total, expected_move_sign=-1)
        ):
            # Total moved DOWN (toward UNDER) despite <=40% public tickets on UNDER (money supports & live agrees)
            rlm_detected = True
            rlm_side = "under"
    elif sport_upper == "NHL" and tot_prob_move is not None and abs(tot_prob_move) >= 4.0:
        # NHL Totals juice-driven RLM when total line stays at 6.0/6.5 but odds shift >=4% implied prob
        if (
            tot_prob_move > 0
            and over_bets is not None
            and over_bets <= total_pub_max
            and _money_supports_rlm(over_bets, over_money)
        ):
            rlm_detected = True
            rlm_side = "over"
        elif (
            tot_prob_move < 0
            and under_bets is not None
            and under_bets <= total_pub_max
            and _money_supports_rlm(under_bets, under_money)
        ):
            rlm_detected = True
            rlm_side = "under"
    elif len(ordered) >= 3:
        # Peak/trough reversal RLM (e.g., total peaked at 41.5 then fell to 39.5 vs 78% OVER tickets)
        post_totals = [float(s["home_line"]) for s in ordered[1:]]
        swing_min = min_move + (0.0 if sport_upper == "NHL" else 0.5)
        drop_from_peak = current_total - max(post_totals)    # negative => sharp push toward UNDER
        rise_from_trough = current_total - min(post_totals)  # positive => sharp push toward OVER
        if (
            drop_from_peak <= -swing_min
            and under_bets is not None
            and under_bets <= total_pub_max
            and _money_supports_rlm(under_bets, under_money)
        ):
            rlm_detected = True
            rlm_side = "under"
        elif (
            rise_from_trough >= swing_min
            and over_bets is not None
            and over_bets <= total_pub_max
            and _money_supports_rlm(over_bets, over_money)
        ):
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
        opening_home_prob=open_ov_p,
        current_home_prob=curr_ov_p,
        prob_move_pct=tot_prob_move,
        opening_home_odds=float(opening_row["home_odds"]) if opening_row.get("home_odds") is not None else None,
        opening_away_odds=float(opening_row["away_odds"]) if opening_row.get("away_odds") is not None else None,
        current_home_odds=float(current_row["home_odds"]) if current_row.get("home_odds") is not None else None,
        current_away_odds=float(current_row["away_odds"]) if current_row.get("away_odds") is not None else None,
        stale_consensus=bool(current_row.get("stale_consensus")),
    )


def evaluate_moneyline_market_signals(
    sport: str,
    ml_snapshots: list[dict[str, Any]],
    latest_split: dict[str, Any] | None = None,
    bookmaker: str = "consensus",
) -> MarketSignalResult | None:
    """
    Evaluate Moneyline (ML) RLM and Sharp Money across NFL, NBA, and NHL using no-vig implied win probability.
    Convention:
      - opening_home_line / current_home_line = no-vig home win probability (0..100%)
      - line_move / prob_move_pct = current_home_prob - opening_home_prob (+ => moved toward HOME, - => toward AWAY)
    """
    valid = [
        s for s in ml_snapshots
        if s.get("home_odds") is not None and s.get("away_odds") is not None
    ]
    if not valid:
        return None

    ordered = sorted(valid, key=lambda s: parse_utc(str(s["timestamp"])))
    opening_row = next((s for s in ordered if s.get("is_opening")), ordered[0])
    current_row = ordered[-1]

    open_hp, _ = no_vig_implied_probs(opening_row["home_odds"], opening_row["away_odds"])
    curr_hp, _ = no_vig_implied_probs(current_row["home_odds"], current_row["away_odds"])
    if open_hp is None or curr_hp is None:
        return None

    prob_move = round(curr_hp - open_hp, 2)

    # Prefer valid public_splits (market='moneyline'), falling back to embedded splits on current_row
    home_bets, away_bets = _sanitize_split_pair(
        latest_split.get("home_bets_pct") if latest_split else None,
        latest_split.get("away_bets_pct") if latest_split else None,
    )
    if home_bets is not None and away_bets is not None:
        home_money, away_money = _sanitize_split_pair(
            latest_split.get("home_money_pct") if latest_split else None,
            latest_split.get("away_money_pct") if latest_split else None,
        )
    else:
        home_bets, away_bets = _sanitize_split_pair(
            current_row.get("home_bets_pct"),
            current_row.get("away_bets_pct"),
        )
        if home_bets is not None and away_bets is not None:
            home_money, away_money = _sanitize_split_pair(
                current_row.get("home_money_pct"),
                current_row.get("away_money_pct"),
            )
        else:
            home_money = away_money = None

    min_prob_move = settings.rlm_ml_prob_min_move
    rlm_detected = False
    rlm_side: str | None = None

    if abs(prob_move) >= min_prob_move:
        if prob_move > 0 and home_bets is not None and home_bets <= settings.rlm_public_max_pct:
            rlm_detected = True
            rlm_side = "home"
        elif prob_move < 0 and away_bets is not None and away_bets <= settings.rlm_public_max_pct:
            rlm_detected = True
            rlm_side = "away"
    elif len(ordered) >= 3:
        post_probs = [
            no_vig_implied_probs(s["home_odds"], s["away_odds"])[0]
            for s in ordered[1:]
        ]
        valid_probs = [p for p in post_probs if p is not None]
        if valid_probs:
            swing_min = min_prob_move + 1.0
            rise_from_low = curr_hp - min(valid_probs)
            drop_from_high = curr_hp - max(valid_probs)
            if rise_from_low >= swing_min and home_bets is not None and home_bets <= settings.rlm_public_max_pct:
                rlm_detected = True
                rlm_side = "home"
            elif drop_from_high <= -swing_min and away_bets is not None and away_bets <= settings.rlm_public_max_pct:
                rlm_detected = True
                rlm_side = "away"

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

    # Anti-noise NBA injury shock: >6.5% no-vig win prob swing within <=15 minutes (~2.5 pts spread equivalent)
    injury_shock = False
    if sport.upper() == "NBA" and len(ordered) >= 2:
        latest_ts = parse_utc(str(ordered[-1]["timestamp"]))
        window = timedelta(minutes=settings.nba_injury_shock_minutes)
        for prev in reversed(ordered[:-1]):
            prev_ts = parse_utc(str(prev["timestamp"]))
            if latest_ts - prev_ts <= window:
                prev_hp, _ = no_vig_implied_probs(prev["home_odds"], prev["away_odds"])
                if prev_hp is not None and abs(curr_hp - prev_hp) > 6.5:
                    injury_shock = True
                    break
            else:
                break

    return MarketSignalResult(
        bookmaker=bookmaker,
        opening_home_line=open_hp,
        current_home_line=curr_hp,
        line_move=prob_move,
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
        key_number_crossed=None,
        opening_home_prob=open_hp,
        current_home_prob=curr_hp,
        prob_move_pct=prob_move,
        opening_home_odds=float(opening_row["home_odds"]),
        opening_away_odds=float(opening_row["away_odds"]),
        current_home_odds=float(current_row["home_odds"]),
        current_away_odds=float(current_row["away_odds"]),
        stale_consensus=bool(current_row.get("stale_consensus")),
    )
