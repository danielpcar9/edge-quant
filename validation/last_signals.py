"""
Last signal shown before kickoff, one row per (game, market), next to the frozen first signal of signals_log.

signals_log keeps only the FIRST actionable signal of each (game, market) so CLV audits never double-count or drift.
When a card later flips side or drops to SKIP, that audit no longer matches what the user saw when betting. Every
sync captures here exactly what the published cards say (while commence_time > now) and the row freezes at kickoff.

Reporting only: never feed these rows into the model, thresholds, CLV aggregates or the pre-registered gates
(minutes before kickoff their CLV is ~0 by construction, so none is computed).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from db.database import db_session
from ingestors.odds_api import parse_utc
from validation.clv_tracker import side_key_for_signal

logger = logging.getLogger(__name__)

# Side markets of one game that answer the same question (which team): a flip can surface in the other one
_SIBLING_MARKET = {"spreads": "moneyline", "moneyline": "spreads"}


def is_actionable(row: dict[str, Any]) -> bool:
    """Same rule as the audited signals: a PICK/MAYBE with a stake."""
    return row["verdict"] in ("PICK", "MAYBE") and float(row["stake_units"] or 0.0) > 0


def capture_last_signals(
    payloads: Iterable[dict[str, Any]],
    db_path: Path | None = None,
    now: datetime | None = None,
) -> int:
    """
    Upsert the state of every published card. A SKIP is stored only when it replaces something the user may have
    followed (an earlier capture or a signals_log row), so the table never fills with games that had no signal.
    """
    now_utc = now or datetime.now(timezone.utc)
    captured = 0
    with db_session(db_path=db_path) as conn:
        known = {(r[0], r[1]) for r in conn.execute("SELECT game_id, market FROM last_signals")}
        known |= {
            (r[0], r[1])
            for r in conn.execute(
                "SELECT game_id, COALESCE(market, 'spreads') FROM signals_log "
                "WHERE injury_shock_blocked = 0 AND stake_units > 0"
            )
        }
        for payload in payloads:
            for sig in payload.get("signals", []):
                if parse_utc(str(sig["commence_time"])) <= now_utc:
                    continue  # frozen at kickoff
                verdict = "SKIP" if sig.get("injury_shock") else str(sig["verdict"])
                row = {"verdict": verdict, "stake_units": sig.get("stake_units")}
                if not is_actionable(row):
                    verdict = "SKIP"
                    if (sig["game_id"], sig["market"]) not in known:
                        continue
                pillars = sig.get("confluence_pillars") or {}
                conn.execute(
                    """
                    INSERT INTO last_signals (
                        game_id, market, captured_at, verdict, side_key, recommended_side, fair_line, market_line,
                        side_odds, stake_units, tier, rlm_detected, sharp_money_detected, bookmaker
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(game_id, market) DO UPDATE SET
                        captured_at = excluded.captured_at, verdict = excluded.verdict, side_key = excluded.side_key,
                        recommended_side = excluded.recommended_side, fair_line = excluded.fair_line,
                        market_line = excluded.market_line, side_odds = excluded.side_odds,
                        stake_units = excluded.stake_units, tier = excluded.tier,
                        rlm_detected = excluded.rlm_detected, sharp_money_detected = excluded.sharp_money_detected,
                        bookmaker = excluded.bookmaker
                    """,
                    (
                        sig["game_id"],
                        sig["market"],
                        now_utc.isoformat(),
                        verdict,
                        sig["side_key"],
                        sig["recommended_side"],
                        sig["side_fair_line"],
                        sig["side_market_line"],
                        None if sig.get("odds_missing") else sig.get("side_odds"),
                        0.0 if verdict == "SKIP" else float(sig["stake_units"]),
                        int(sig.get("tier") or 0),
                        int(bool(pillars.get("rlm"))),
                        int(bool(pillars.get("sharp_money"))),
                        sig.get("bookmaker"),
                    ),
                )
                captured += 1
    return captured


def load_last_signals(conn: Any, market: str) -> dict[str, dict[str, Any]]:
    """Frozen rows of finished games for one market, by game_id (captured strictly before kickoff)."""
    rows = conn.execute(
        """
        SELECT l.*, l.market_line AS market_line_at_signal, g.sport, g.home_team, g.away_team, g.commence_time,
               g.status, g.home_score, g.away_score, g.home_score_1h, g.away_score_1h
        FROM last_signals l JOIN games g ON g.game_id = l.game_id
        WHERE l.market = ? AND g.status = 'final'
        """,
        (market,),
    ).fetchall()
    return {
        str(r["game_id"]): dict(r)
        for r in rows
        if parse_utc(str(r["captured_at"])) < parse_utc(str(r["commence_time"]))
    }


def state_at_start(
    first: dict[str, Any],
    market: str,
    own: dict[str, dict[str, Any]],
    sibling: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, Any] | None] | None:
    """
    How a first signal arrived at kickoff: ("same" | "changed" | "other_market", row on the card) or ("skip", None).
    None when the game was never captured (it predates the record): unknown, never guessed.
    """
    last = own.get(str(first["game_id"]))
    if last is None:
        return None
    if is_actionable(last):
        first_key = side_key_for_signal(
            market, str(first["recommended_side"]), str(first["home_team"]), str(first["away_team"])
        )
        return ("same" if last["side_key"] == first_key else "changed"), last
    other = sibling.get(str(first["game_id"]))
    if other is not None and is_actionable(other):
        return "other_market", other
    return "skip", None


def sibling_market(market: str) -> str | None:
    return _SIBLING_MARKET.get(market)
