"""Real-time odds snapshot ingestor: The Odds API + live Action Network v2 schedule & odds fallback."""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from curl_cffi import requests as cffi_requests

from config.settings import settings
from db.database import db_session
from ingestors.moneyline_guard import (
    ML_SOURCE_AN_FINAL_BACKFILL,
    ML_SOURCE_AN_OPENING,
    ML_SOURCE_AN_PREGAME,
    detect_flipped_books,
    home_novig_prob_pct,
)
from ingestors.team_names import normalize_team_name

logger = logging.getLogger(__name__)

# Action Network v2 book IDs -> canonical bookmaker keys
# 30 = market opening line, 15 = sharp consensus, 68 = DraftKings, 69 = FanDuel, 71 = BetRivers, 49 = Caesars
AN_BOOK_ID_MAP: dict[str, str] = {
    "15": "consensus",
    "68": "draftkings",
    "69": "fanduel",
    "75": "betmgm",
    "71": "betrivers",
    "49": "caesars",
}


def parse_utc(ts_str: str) -> datetime:
    """Parse ISO-8601 UTC timestamp string into aware datetime."""
    dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _extract_market_lines(
    market_key: str,
    outcomes: list[dict[str, Any]],
    home_team: str,
    away_team: str,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Return (home_line, home_odds, away_line, away_odds) for spreads or totals."""
    if market_key == "spreads":
        home_line = home_odds = away_line = away_odds = None
        for o in outcomes:
            name = str(o.get("name", ""))
            point = o.get("point")
            price = o.get("price")
            if name == home_team:
                home_line = float(point) if point is not None else None
                home_odds = float(price) if price is not None else None
            elif name == away_team:
                away_line = float(point) if point is not None else None
                away_odds = float(price) if price is not None else None
        return home_line, home_odds, away_line, away_odds

    if market_key == "totals":
        over_line = over_odds = under_line = under_odds = None
        for o in outcomes:
            label = str(o.get("name", "")).lower()
            point = o.get("point")
            price = o.get("price")
            if label == "over":
                over_line = float(point) if point is not None else None
                over_odds = float(price) if price is not None else None
            elif label == "under":
                under_line = float(point) if point is not None else None
                under_odds = float(price) if price is not None else None
        return over_line, over_odds, under_line, under_odds

    return None, None, None, None


def persist_odds_events(
    sport: str,
    events: list[dict[str, Any]],
    captured_at: datetime | None = None,
    db_path: Path | None = None,
) -> int:
    """Persist Odds API events as append-only time-series snapshots with opening/closing flags."""
    now = captured_at or datetime.now(timezone.utc)
    now_iso = now.isoformat()
    inserted = 0

    with db_session(db_path=db_path) as conn:
        for ev in events:
            game_id = str(ev["id"])
            raw_home = str(ev["home_team"])
            raw_away = str(ev["away_team"])
            home_team = normalize_team_name(sport, raw_home)
            away_team = normalize_team_name(sport, raw_away)
            commence_str = str(ev["commence_time"])
            commence_dt = parse_utc(commence_str)
            minutes_to_start = (commence_dt - now).total_seconds() / 60.0

            status = ev.get("status") or ("scheduled" if minutes_to_start > 0 else "live")
            home_score = ev.get("home_score")
            away_score = ev.get("away_score")

            conn.execute(
                """
                INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, home_score, away_score)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(game_id) DO UPDATE SET
                    commence_time = excluded.commence_time,
                    status = CASE
                        WHEN games.status = 'final' THEN 'final'
                        ELSE excluded.status
                    END,
                    home_score = COALESCE(excluded.home_score, games.home_score),
                    away_score = COALESCE(excluded.away_score, games.away_score)
                """,
                (game_id, sport.upper(), home_team, away_team, commence_dt.isoformat(), status, home_score, away_score),
            )

            in_closing_window = 0.0 <= minutes_to_start <= float(settings.closing_window_minutes)

            for bm in ev.get("bookmakers", []):
                book_key = str(bm.get("key", "")).lower()
                for mkt in bm.get("markets", []):
                    mkt_key = str(mkt.get("key", "")).lower()
                    if mkt_key not in settings.odds_markets:
                        continue

                    home_line, home_odds, away_line, away_odds = _extract_market_lines(
                        mkt_key,
                        mkt.get("outcomes", []),
                        raw_home,
                        raw_away,
                    )
                    if home_line is None and away_line is None:
                        continue

                    has_prior = conn.execute(
                        """
                        SELECT 1 FROM odds_snapshots
                        WHERE game_id = ? AND bookmaker = ? AND market = ?
                        LIMIT 1
                        """,
                        (game_id, book_key, mkt_key),
                    ).fetchone()
                    is_opening = 0 if has_prior else 1

                    is_closing = 1 if in_closing_window else 0
                    if is_closing:
                        conn.execute(
                            """
                            UPDATE odds_snapshots
                            SET is_closing = 0
                            WHERE game_id = ? AND bookmaker = ? AND market = ? AND is_closing = 1
                            """,
                            (game_id, book_key, mkt_key),
                        )

                    conn.execute(
                        """
                        INSERT INTO odds_snapshots (
                            game_id, timestamp, bookmaker, market,
                            home_line, home_odds, away_line, away_odds,
                            is_opening, is_closing
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            game_id,
                            now_iso,
                            book_key,
                            mkt_key,
                            home_line,
                            home_odds,
                            away_line,
                            away_odds,
                            is_opening,
                            is_closing,
                        ),
                    )
                    inserted += 1

    return inserted


def _is_pregame_main_an_outcome(entry: dict[str, Any]) -> bool:
    """Keep only pregame main-game outcomes; exclude in-game live lines, alt markets, and props."""
    if bool(entry.get("is_live")):
        return False
    if bool(entry.get("is_alt_market")):
        return False
    event_type = entry.get("event_type")
    if event_type not in (None, "", "game"):
        return False
    if int(entry.get("player_id") or 0) != 0:
        return False
    if int(entry.get("competitor_id") or 0) != 0:
        return False
    return True


def _is_plausible_an_total(sport: str, period: str, total_line: float | None) -> bool:
    """Reject corrupt bookmaker prop/quarter/live leaks (e.g. BetMGM NBA 19.5 or Caesars NHL 3.5/4.5/8.5)."""
    if total_line is None:
        return False
    sp = sport.upper()
    is_1h = period == "firsthalf"
    if sp == "NBA":
        return (65.0 <= total_line <= 180.0) if is_1h else (140.0 <= total_line <= 320.0)
    if sp == "NFL":
        return (10.0 <= total_line <= 50.0) if is_1h else (20.0 <= total_line <= 85.0)
    if sp == "NHL":
        return False if is_1h else (5.0 <= total_line <= 7.5)
    return total_line > 0.0


def _parse_an_spread(
    market_obj: dict[str, Any],
    period: str = "event",
) -> tuple[float | None, float | None, float | None, float | None]:
    spreads = ((market_obj or {}).get(period) or {}).get("spread") or []
    homes: list[tuple[float, float | None, Any]] = []
    aways: list[tuple[float, float | None, Any]] = []
    for s in spreads:
        if not isinstance(s, dict) or not _is_pregame_main_an_outcome(s):
            continue
        side = str(s.get("side", "")).lower()
        val = s.get("value")
        if val is None:
            continue
        try:
            val_f = float(val)
        except (TypeError, ValueError):
            continue
        odds = s.get("odds")
        odds_f = float(odds) if odds is not None else None
        pair_key = s.get("line_id") or s.get("market_id")
        if side == "home":
            homes.append((val_f, odds_f, pair_key))
        elif side == "away":
            aways.append((val_f, odds_f, pair_key))

    if homes and aways:
        # Require symmetric home_line + away_line == 0 (prefer matching line_id/market_id when present)
        for hl, ho, hk in homes:
            if hk is not None:
                for al, ao, ak in aways:
                    if ak == hk and abs(hl + al) < 1e-6:
                        return hl, ho, al, ao
        for hl, ho, _ in homes:
            for al, ao, _ in aways:
                if abs(hl + al) < 1e-6:
                    return hl, ho, al, ao
        return None, None, None, None

    if homes and not aways:
        hl, ho, _ = homes[0]
        return hl, ho, -hl, None
    if aways and not homes:
        al, ao, _ = aways[0]
        return -al, None, al, ao
    return None, None, None, None


def _parse_an_total(
    market_obj: dict[str, Any],
    period: str = "event",
    sport: str | None = None,
) -> tuple[float | None, float | None, float | None, float | None]:
    totals = ((market_obj or {}).get(period) or {}).get("total") or []
    overs: list[tuple[float, float | None, Any]] = []
    unders: list[tuple[float, float | None, Any]] = []
    for t in totals:
        if not isinstance(t, dict) or not _is_pregame_main_an_outcome(t):
            continue
        side = str(t.get("side", "")).lower()
        val = t.get("value")
        if val is None:
            continue
        try:
            val_f = float(val)
        except (TypeError, ValueError):
            continue
        if sport is not None and not _is_plausible_an_total(sport, period, val_f):
            continue
        odds = t.get("odds")
        odds_f = float(odds) if odds is not None else None
        pair_key = t.get("line_id") or t.get("market_id")
        if side == "over":
            overs.append((val_f, odds_f, pair_key))
        elif side == "under":
            unders.append((val_f, odds_f, pair_key))

    # Require symmetric over_line == under_line (prefer matching line_id/market_id when present)
    for ov_l, ov_o, ov_k in overs:
        if ov_k is not None:
            for un_l, un_o, un_k in unders:
                if un_k == ov_k and abs(ov_l - un_l) < 1e-6:
                    return ov_l, ov_o, un_l, un_o
    for ov_l, ov_o, _ in overs:
        for un_l, un_o, _ in unders:
            if abs(ov_l - un_l) < 1e-6:
                return ov_l, ov_o, un_l, un_o
    return None, None, None, None


def _extract_an_first_half_scores(boxscore: dict[str, Any]) -> tuple[int | None, int | None]:
    """Sum Q1 + Q2 points from Action Network boxscore.linescore to record exact 1H scores."""
    linescore = boxscore.get("linescore")
    if not isinstance(linescore, list) or len(linescore) < 2:
        return None, None
    h1_home = 0
    h1_away = 0
    found = 0
    for q in linescore:
        if not isinstance(q, dict):
            continue
        q_id = q.get("id")
        abbr = str(q.get("abbr", "")).strip()
        if q_id in (1, 2) or abbr in ("1", "2"):
            hp = q.get("home_points")
            ap = q.get("away_points")
            if hp is not None and ap is not None:
                h1_home += int(hp)
                h1_away += int(ap)
                found += 1
    if found >= 2:
        return h1_home, h1_away
    return None, None


def _sanitize_split_pair(a: float | None, b: float | None) -> tuple[float | None, float | None]:
    """
    Strict split-pair integrity guard (P0 G1+):
    Require both sides to be non-None, finite, strictly positive (> 0.0), and sum within [98.0, 102.0].
    Rejects 0%/0% placeholders, partial X%/0% or X%/None scrapes (including 98%/0% and 99%/0%),
    mid-update feed tears (e.g. 46%/41% = 87%), and degenerate 0%/100% single-side handles.
    """
    if a is None or b is None:
        return None, None
    try:
        fa = float(a)
        fb = float(b)
    except (TypeError, ValueError):
        return None, None
    if not (math.isfinite(fa) and math.isfinite(fb)):
        return None, None
    if fa <= 0.0 or fb <= 0.0 or fa >= 100.0 or fb >= 100.0:
        return None, None
    if not (98.0 <= (fa + fb) <= 102.0):
        return None, None
    return fa, fb


def _an_moneyline_side_conflict(
    market_obj: dict[str, Any] | None,
    home_team_id: Any = None,
    away_team_id: Any = None,
) -> bool:
    """
    True when any pre-game main moneyline outcome carries the *other* team's ``team_id`` for its ``side``
    (home labelled with the away team id or vice versa). Missing/zero/unknown ids cannot be checked (False).
    """
    if home_team_id in (None, 0, "") or away_team_id in (None, 0, "") or home_team_id == away_team_id:
        return False
    mls = ((market_obj or {}).get("event") or {}).get("moneyline") or []
    for m in mls:
        if not isinstance(m, dict) or not _is_pregame_main_an_outcome(m):
            continue
        tid = m.get("team_id")
        if tid in (None, 0, ""):
            continue
        side = str(m.get("side", "")).lower()
        if side == "home" and tid == away_team_id:
            return True
        if side == "away" and tid == home_team_id:
            return True
    return False


def _parse_an_moneyline(
    market_obj: dict[str, Any],
    home_team_id: Any = None,
    away_team_id: Any = None,
) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None]:
    """
    Return (home_odds, away_odds, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct).
    With ``home_team_id``/``away_team_id`` given, a book whose ``side`` contradicts its ``team_id`` is discarded
    whole (all None): its prices and splits are labelled with the wrong team.
    """
    if _an_moneyline_side_conflict(market_obj, home_team_id, away_team_id):
        return None, None, None, None, None, None
    mls = ((market_obj or {}).get("event") or {}).get("moneyline") or []
    h_odds = a_odds = h_bets = a_bets = h_money = a_money = None
    for m in mls:
        if not isinstance(m, dict) or not _is_pregame_main_an_outcome(m):
            continue
        side = str(m.get("side", "")).lower()
        odds = m.get("odds")
        bi = m.get("bet_info") or {}
        t_pct = (bi.get("tickets") or {}).get("percent")
        m_pct = (bi.get("money") or {}).get("percent")
        if side == "home":
            if odds is not None:
                h_odds = float(odds)
            if t_pct is not None:
                h_bets = float(t_pct)
            if m_pct is not None:
                h_money = float(m_pct)
        elif side == "away":
            if odds is not None:
                a_odds = float(odds)
            if t_pct is not None:
                a_bets = float(t_pct)
            if m_pct is not None:
                a_money = float(m_pct)
    h_bets, a_bets = _sanitize_split_pair(h_bets, a_bets)
    h_money, a_money = _sanitize_split_pair(h_money, a_money)
    return h_odds, a_odds, h_bets, a_bets, h_money, a_money


def _validated_an_moneyline_quotes(
    markets: dict[str, Any],
    home_team_id: Any,
    away_team_id: Any,
) -> tuple[dict[str, tuple[Any, ...]], dict[str, tuple[tuple[Any, ...], dict[str, Any]]]]:
    """
    Parse every mapped book's moneyline of one AN payload and drop flipped quotes.
    Returns ``(accepted {book: parsed_tuple}, rejected {book: (raw_tuple, details)})``.
    1) ``side`` contradicting ``team_id`` -> rejected (``side_team_id_conflict``).
    2) Same-payload cross-book guard (``ingestors.moneyline_guard.detect_flipped_books``) vs consensus
       (or the median of the other books) -> rejected (``mirror_of_reference`` / ``opposite_favorite_gross``).
    """
    accepted: dict[str, tuple[Any, ...]] = {}
    rejected: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
    for bid, book_name in AN_BOOK_ID_MAP.items():
        bm = markets.get(bid)
        if not bm:
            continue
        if _an_moneyline_side_conflict(bm, home_team_id, away_team_id):
            rejected[book_name] = (_parse_an_moneyline(bm), {"reason": "side_team_id_conflict"})
            continue
        accepted[book_name] = _parse_an_moneyline(bm, home_team_id, away_team_id)
    probs: dict[str, float] = {}
    for book_name, q in accepted.items():
        p = home_novig_prob_pct(q[0], q[1])
        if p is not None:
            probs[book_name] = p
    for book_name, details in detect_flipped_books(probs).items():
        rejected[book_name] = (accepted.pop(book_name), details)
    return accepted, rejected


def _record_ml_rejection(
    conn: Any,
    game_id: str,
    captured_at: str,
    bookmaker: str,
    raw_quote: tuple[Any, ...],
    details: dict[str, Any],
) -> None:
    """Log a discarded moneyline quote (never written to moneyline_odds) to moneyline_quote_rejections."""
    home_odds = raw_quote[0] if raw_quote else None
    away_odds = raw_quote[1] if raw_quote else None
    logger.info(
        "Discarded flipped moneyline quote %s %s (%s / %s): %s (ref=%s, delta=%s pp, mirror=%s pp)",
        game_id,
        bookmaker,
        home_odds,
        away_odds,
        details.get("reason"),
        details.get("ref_source"),
        None if details.get("delta_pp") is None else round(float(details["delta_pp"]), 2),
        None if details.get("mirror_pp") is None else round(float(details["mirror_pp"]), 2),
    )
    seen = conn.execute(
        """
        SELECT id FROM moneyline_quote_rejections
        WHERE game_id = ? AND bookmaker = ? AND reason = ?
          AND home_odds IS ? AND away_odds IS ?
        ORDER BY id DESC LIMIT 1
        """,
        (game_id, bookmaker, details.get("reason"), home_odds, away_odds),
    ).fetchone()
    if seen:
        conn.execute(
            "UPDATE moneyline_quote_rejections SET last_seen_at = ?, n_seen = n_seen + 1 WHERE id = ?",
            (captured_at, seen["id"]),
        )
        return
    conn.execute(
        """
        INSERT INTO moneyline_quote_rejections (
            game_id, captured_at, bookmaker, home_odds, away_odds, reason,
            ref_source, ref_home_prob, book_home_prob, delta_pp, mirror_pp, last_seen_at, n_seen
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
        """,
        (
            game_id,
            captured_at,
            bookmaker,
            home_odds,
            away_odds,
            details.get("reason"),
            details.get("ref_source"),
            details.get("ref_home_prob"),
            details.get("book_home_prob"),
            details.get("delta_pp"),
            details.get("mirror_pp"),
            captured_at,
        ),
    )


def _has_valid_pretip_closing(
    conn: Any,
    game_id: str,
    book_name: str,
    market_name: str,
    commence_iso: str,
    sport_upper: str,
    period_key: str,
) -> bool:
    """Return True if a valid, symmetric, plausible pre-tipoff closing snapshot already exists."""
    rows = conn.execute(
        """
        SELECT home_line, away_line FROM odds_snapshots
        WHERE game_id = ? AND bookmaker = ? AND market = ?
          AND is_closing = 1 AND timestamp <= ?
        ORDER BY timestamp DESC, id DESC
        """,
        (game_id, book_name, market_name, commence_iso),
    ).fetchall()
    is_total = market_name in ("totals", "totals_1h")
    for r in rows:
        hl = r["home_line"]
        al = r["away_line"]
        if hl is None or al is None:
            continue
        hl_f, al_f = float(hl), float(al)
        if is_total:
            if (
                abs(hl_f - al_f) < 1e-6
                and _is_plausible_an_total(sport_upper, period_key, hl_f)
                and _is_plausible_an_total(sport_upper, period_key, al_f)
            ):
                return True
        else:
            if abs(hl_f + al_f) < 1e-6:
                return True
    return False


def _has_valid_pretip_ml_closing(
    conn: Any,
    game_id: str,
    book_name: str,
    commence_iso: str,
) -> bool:
    """Return True if a valid pre-tipoff moneyline closing snapshot already exists."""
    row = conn.execute(
        """
        SELECT 1 FROM moneyline_odds
        WHERE game_id = ? AND bookmaker = ?
          AND is_closing = 1 AND timestamp <= ?
          AND home_odds IS NOT NULL AND away_odds IS NOT NULL
          AND quality_flag IS NULL
        LIMIT 1
        """,
        (game_id, book_name, commence_iso),
    ).fetchone()
    return row is not None


def fetch_action_network_live_schedule_and_odds(
    sport: str,
    date_str: str | None = None,
    db_path: Path | None = None,
) -> int:
    """
    Fetch real live NFL / NBA / NHL schedule + opening (book 30) & current lines across major books
    from Action Network v2 API via curl_cffi.
    """
    sport_upper = sport.upper()
    if sport_upper in ("NBA", "NHL"):
        if not date_str:
            # Fetch today + tomorrow US Eastern slates so next-day lines appear as soon as books post them
            et_today = datetime.now(ZoneInfo("America/New_York")).date()
            total_inserted = 0
            for offset in (0, 1):
                target_d = (et_today + timedelta(days=offset)).strftime("%Y%m%d")
                try:
                    total_inserted += fetch_action_network_live_schedule_and_odds(
                        sport_upper,
                        date_str=target_d,
                        db_path=db_path,
                    )
                except Exception as exc:
                    logger.warning("Action Network %s fetch failed for %s (continuing): %s", sport_upper, target_d, exc)
            return total_inserted
        if sport_upper == "NBA":
            url = f"https://api.actionnetwork.com/web/v2/scoreboard/nba?date={date_str}&periods=event,firsthalf"
        else:
            url = f"https://api.actionnetwork.com/web/v2/scoreboard/nhl?date={date_str}&periods=event"
    elif sport_upper == "NFL":
        url = "https://api.actionnetwork.com/web/v2/scoreboard/nfl?periods=event,firsthalf"
    else:
        raise ValueError(f"Unsupported sport: {sport}")

    resp = cffi_requests.get(url, impersonate="chrome", timeout=20)
    resp.raise_for_status()
    payload = resp.json()
    games = list(payload.get("games") or [])
    if not games:
        return 0

    # For NFL, once the current week is nearly complete (<=2 scheduled games left, e.g. Sunday night / MNF),
    # also preload next week's games that already have posted lines so Quiniela and early openers are ready immediately.
    if sport_upper == "NFL":
        remaining_sched = sum(
            1 for g in games if str(g.get("status", "scheduled")).lower() not in ("complete", "closed", "final", "inprogress", "live")
        )
        league_info = payload.get("league") or {}
        curr_week = league_info.get("current_week")
        season_type = str(league_info.get("current_season_type") or "").lower()
        if remaining_sched <= 2 and season_type == "reg" and isinstance(curr_week, int) and 1 <= curr_week < 18:
            next_week = curr_week + 1
            next_url = f"https://api.actionnetwork.com/web/v2/scoreboard/nfl?week={next_week}&periods=event,firsthalf"
            try:
                next_resp = cffi_requests.get(next_url, impersonate="chrome", timeout=20)
                next_resp.raise_for_status()
                seen_ids = {g.get("id") for g in games}
                next_games = [
                    ng
                    for ng in (next_resp.json().get("games") or [])
                    if ng.get("id") not in seen_ids and (ng.get("markets") or {})
                ]
                if next_games:
                    logger.info(
                        "Preloaded %d NFL Week %d games alongside Week %d (%d scheduled left).",
                        len(next_games),
                        next_week,
                        curr_week,
                        remaining_sched,
                    )
                    games.extend(next_games)
            except Exception as exc:
                logger.warning("Action Network NFL Week %d preload failed (continuing): %s", next_week, exc)

    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    inserted = 0

    with db_session(db_path=db_path) as conn:
        for g in games:
            raw_status = str(g.get("status", "scheduled")).lower()
            status = "final" if raw_status in ("complete", "closed", "final") else ("live" if raw_status in ("inprogress", "live") else "scheduled")

            teams = g.get("teams") or []
            if len(teams) < 2:
                continue
            home_id = g.get("home_team_id")
            away_id = g.get("away_team_id")
            t_map = {t.get("id"): t.get("full_name") or t.get("display_name") or t.get("abbr") for t in teams}
            home_team = normalize_team_name(sport_upper, str(t_map.get(home_id, "")))
            away_team = normalize_team_name(sport_upper, str(t_map.get(away_id, "")))
            if not home_team or not away_team:
                continue

            game_id = f"{sport_upper.lower()}_an_{g['id']}"
            commence_dt = parse_utc(str(g["start_time"]))
            boxscore = g.get("boxscore") or {}
            home_score = boxscore.get("total_home_points") if status == "final" else None
            away_score = boxscore.get("total_away_points") if status == "final" else None
            home_score_1h, away_score_1h = (
                _extract_an_first_half_scores(boxscore) if status in ("final", "live") else (None, None)
            )

            conn.execute(
                """
                INSERT INTO games (
                    game_id, sport, home_team, away_team, commence_time, status,
                    home_score, away_score, home_score_1h, away_score_1h
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(game_id) DO UPDATE SET
                    commence_time = excluded.commence_time,
                    status = CASE
                        WHEN games.status = 'final' THEN 'final'
                        ELSE excluded.status
                    END,
                    home_score = COALESCE(excluded.home_score, games.home_score),
                    away_score = COALESCE(excluded.away_score, games.away_score),
                    home_score_1h = COALESCE(excluded.home_score_1h, games.home_score_1h),
                    away_score_1h = COALESCE(excluded.away_score_1h, games.away_score_1h)
                """,
                (
                    game_id,
                    sport_upper,
                    home_team,
                    away_team,
                    commence_dt.isoformat(),
                    status,
                    home_score,
                    away_score,
                    home_score_1h,
                    away_score_1h,
                ),
            )

            markets = g.get("markets") or {}
            open_mkt = markets.get("30")  # Book 30 = official opening line

            # Opening timestamp placed prior to current snapshot when seeding initial history
            open_ts = (min(now, commence_dt) - timedelta(hours=24 if sport_upper == "NFL" else 10)).isoformat()
            snap_ts = (commence_dt - timedelta(minutes=3)).isoformat() if status == "final" else now_iso
            minutes_to_start = (commence_dt - now).total_seconds() / 60.0
            is_close_flag = 1 if (status == "final" or 0.0 <= minutes_to_start <= float(settings.closing_window_minutes)) else 0

            # Moneyline write mode: never store a quote fetched after the start as a pre-game row.
            #   pregame        -> scheduled and start still in the future (normal snapshots)
            #   final_backfill -> final game, only for books with no clean pre-tip row, origin-marked
            #   skip           -> live / start passed but AN still says scheduled
            if status == "scheduled" and commence_dt > now:
                ml_write_mode = "pregame"
            elif status == "final":
                ml_write_mode = "final_backfill"
            else:
                ml_write_mode = "skip"
            open_ml_ho = open_ml_ao = None
            ml_quotes: dict[str, tuple[Any, ...]] = {}
            if ml_write_mode != "skip":
                if open_mkt:
                    if _an_moneyline_side_conflict(open_mkt, home_id, away_id):
                        _record_ml_rejection(
                            conn, game_id, now_iso, "an_open_book30", _parse_an_moneyline(open_mkt),
                            {"reason": "side_team_id_conflict"},
                        )
                    else:
                        open_ml_ho, open_ml_ao, _, _, _, _ = _parse_an_moneyline(open_mkt, home_id, away_id)
                ml_quotes, ml_rejects = _validated_an_moneyline_quotes(markets, home_id, away_id)
                for rej_book, (raw_q, details) in ml_rejects.items():
                    _record_ml_rejection(conn, game_id, now_iso, rej_book, raw_q, details)

            def _upsert_market_pair(
                period_key: str,
                spread_mkt_name: str,
                total_mkt_name: str,
            ) -> None:
                nonlocal inserted
                commence_iso = commence_dt.isoformat()
                open_hl, open_ho, open_al, open_ao = (
                    _parse_an_spread(open_mkt, period=period_key) if open_mkt else (None, None, None, None)
                )
                open_ov_l, open_ov_o, open_un_l, open_un_o = (
                    _parse_an_total(open_mkt, period=period_key, sport=sport_upper)
                    if open_mkt
                    else (None, None, None, None)
                )

                for bid, book_name in AN_BOOK_ID_MAP.items():
                    bm_mkt = markets.get(bid)
                    if not bm_mkt:
                        continue

                    hl, ho, al, ao = _parse_an_spread(bm_mkt, period=period_key)
                    if hl is not None and al is not None and abs(hl + al) < 1e-6:
                        has_opening = conn.execute(
                            """
                            SELECT 1 FROM odds_snapshots
                            WHERE game_id = ? AND bookmaker = ? AND market = ? AND is_opening = 1
                            LIMIT 1
                            """,
                            (game_id, book_name, spread_mkt_name),
                        ).fetchone()

                        if not has_opening and open_hl is not None and open_al is not None and abs(open_hl + open_al) < 1e-6:
                            conn.execute(
                                """
                                INSERT INTO odds_snapshots (
                                    game_id, timestamp, bookmaker, market,
                                    home_line, home_odds, away_line, away_odds, is_opening, is_closing
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 0)
                                """,
                                (game_id, open_ts, book_name, spread_mkt_name, open_hl, open_ho, open_al, open_ao),
                            )
                            inserted += 1
                            has_opening = True

                        if status == "final" and _has_valid_pretip_closing(
                            conn, game_id, book_name, spread_mkt_name, commence_iso, sport_upper, period_key
                        ):
                            pass
                        else:
                            last_snap = conn.execute(
                                """
                                SELECT home_line, home_odds, away_line, away_odds, is_closing FROM odds_snapshots
                                WHERE game_id = ? AND bookmaker = ? AND market = ?
                                ORDER BY timestamp DESC, id DESC LIMIT 1
                                """,
                                (game_id, book_name, spread_mkt_name),
                            ).fetchone()

                            if not (
                                last_snap
                                and last_snap["home_line"] == hl
                                and last_snap["home_odds"] == ho
                                and last_snap["away_line"] == al
                                and last_snap["away_odds"] == ao
                                and int(last_snap["is_closing"]) == is_close_flag
                            ):
                                if is_close_flag:
                                    conn.execute(
                                        """
                                        UPDATE odds_snapshots SET is_closing = 0
                                        WHERE game_id = ? AND bookmaker = ? AND market = ? AND is_closing = 1
                                        """,
                                        (game_id, book_name, spread_mkt_name),
                                    )

                                conn.execute(
                                    """
                                    INSERT INTO odds_snapshots (
                                        game_id, timestamp, bookmaker, market,
                                        home_line, home_odds, away_line, away_odds, is_opening, is_closing
                                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                    """,
                                    (
                                        game_id,
                                        snap_ts,
                                        book_name,
                                        spread_mkt_name,
                                        hl,
                                        ho,
                                        al,
                                        ao,
                                        0 if has_opening else 1,
                                        is_close_flag,
                                    ),
                                )
                                inserted += 1

                    ov_l, ov_o, un_l, un_o = _parse_an_total(bm_mkt, period=period_key, sport=sport_upper)
                    if (
                        ov_l is not None
                        and un_l is not None
                        and abs(ov_l - un_l) < 1e-6
                        and _is_plausible_an_total(sport_upper, period_key, ov_l)
                        and _is_plausible_an_total(sport_upper, period_key, un_l)
                    ):
                        has_tot_open = conn.execute(
                            "SELECT 1 FROM odds_snapshots WHERE game_id = ? AND bookmaker = ? AND market = ? AND is_opening = 1 LIMIT 1",
                            (game_id, book_name, total_mkt_name),
                        ).fetchone()
                        if (
                            not has_tot_open
                            and open_ov_l is not None
                            and open_un_l is not None
                            and abs(open_ov_l - open_un_l) < 1e-6
                        ):
                            conn.execute(
                                """
                                INSERT INTO odds_snapshots (
                                    game_id, timestamp, bookmaker, market,
                                    home_line, home_odds, away_line, away_odds, is_opening, is_closing
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, 0)
                                """,
                                (game_id, open_ts, book_name, total_mkt_name, open_ov_l, open_ov_o, open_un_l, open_un_o),
                            )
                            inserted += 1
                            has_tot_open = True

                        if status == "final" and _has_valid_pretip_closing(
                            conn, game_id, book_name, total_mkt_name, commence_iso, sport_upper, period_key
                        ):
                            pass
                        else:
                            last_tot = conn.execute(
                                """
                                SELECT home_line, home_odds, away_line, away_odds, is_closing FROM odds_snapshots
                                WHERE game_id = ? AND bookmaker = ? AND market = ?
                                ORDER BY timestamp DESC, id DESC LIMIT 1
                                """,
                                (game_id, book_name, total_mkt_name),
                            ).fetchone()
                            if not (
                                last_tot
                                and last_tot["home_line"] == ov_l
                                and last_tot["home_odds"] == ov_o
                                and last_tot["away_line"] == un_l
                                and last_tot["away_odds"] == un_o
                                and int(last_tot["is_closing"]) == is_close_flag
                            ):
                                if is_close_flag:
                                    conn.execute(
                                        """
                                        UPDATE odds_snapshots SET is_closing = 0
                                        WHERE game_id = ? AND bookmaker = ? AND market = ? AND is_closing = 1
                                        """,
                                        (game_id, book_name, total_mkt_name),
                                    )
                                conn.execute(
                                    """
                                    INSERT INTO odds_snapshots (
                                        game_id, timestamp, bookmaker, market,
                                        home_line, home_odds, away_line, away_odds, is_opening, is_closing
                                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                    """,
                                    (
                                        game_id,
                                        snap_ts,
                                        book_name,
                                        total_mkt_name,
                                        ov_l,
                                        ov_o,
                                        un_l,
                                        un_o,
                                        0 if has_tot_open else 1,
                                        is_close_flag,
                                    ),
                                )
                                inserted += 1

                    # Full-game moneyline snapshot (Book 30 opening + current retail/consensus books).
                    # Quotes were validated once per game (team_id vs side + same-sync cross-book flip guard).
                    if period_key == "event" and ml_write_mode != "skip" and book_name in ml_quotes:
                        ml_ho, ml_ao, ml_hb, ml_ab, ml_hm, ml_am = ml_quotes[book_name]
                        if ml_ho is not None or ml_ao is not None:
                            ml_open_row = conn.execute(
                                """
                                SELECT id, timestamp FROM moneyline_odds
                                WHERE game_id = ? AND bookmaker = ? AND is_opening = 1 AND quality_flag IS NULL
                                ORDER BY timestamp ASC, id ASC
                                LIMIT 1
                                """,
                                (game_id, book_name),
                            ).fetchone()
                            sp_open_row = conn.execute(
                                """
                                SELECT timestamp FROM odds_snapshots
                                WHERE game_id = ? AND bookmaker = ? AND market = 'spreads' AND is_opening = 1
                                ORDER BY timestamp ASC, id ASC
                                LIMIT 1
                                """,
                                (game_id, book_name),
                            ).fetchone()
                            has_ml_open = ml_open_row is not None
                            needs_ml_open_backfill = (
                                ml_write_mode == "pregame"
                                and ml_open_row is not None
                                and sp_open_row is not None
                                and (parse_utc(str(ml_open_row["timestamp"])) - parse_utc(str(sp_open_row["timestamp"]))).total_seconds() >= 3600.0
                            )
                            if (not has_ml_open or needs_ml_open_backfill) and (open_ml_ho is not None and open_ml_ao is not None):
                                if needs_ml_open_backfill:
                                    conn.execute(
                                        """
                                        UPDATE moneyline_odds SET is_opening = 0
                                        WHERE game_id = ? AND bookmaker = ? AND is_opening = 1
                                        """,
                                        (game_id, book_name),
                                    )
                                ml_open_ts = str(sp_open_row["timestamp"]) if sp_open_row else open_ts
                                conn.execute(
                                    """
                                    INSERT INTO moneyline_odds (
                                        game_id, timestamp, bookmaker, home_odds, away_odds,
                                        is_opening, is_closing, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct,
                                        source
                                    ) VALUES (?, ?, ?, ?, ?, 1, 0, NULL, NULL, NULL, NULL, ?)
                                    """,
                                    (game_id, ml_open_ts, book_name, open_ml_ho, open_ml_ao, ML_SOURCE_AN_OPENING),
                                )
                                has_ml_open = True

                            if ml_write_mode == "final_backfill":
                                # Post-game backfill: only when this book has NO clean pre-tip row at all, stamped
                                # at commence − 3 min with an explicit origin mark (never an unmarked pre-game row).
                                has_pretip = conn.execute(
                                    """
                                    SELECT 1 FROM moneyline_odds
                                    WHERE game_id = ? AND bookmaker = ? AND timestamp <= ? AND quality_flag IS NULL
                                      AND home_odds IS NOT NULL AND away_odds IS NOT NULL
                                      AND is_opening = 0
                                    LIMIT 1
                                    """,
                                    (game_id, book_name, commence_iso),
                                ).fetchone()
                                if has_pretip or _has_valid_pretip_ml_closing(conn, game_id, book_name, commence_iso):
                                    continue
                                if ml_ho is None or ml_ao is None:
                                    continue
                                conn.execute(
                                    "UPDATE moneyline_odds SET is_closing = 0 WHERE game_id = ? AND bookmaker = ? AND is_closing = 1",
                                    (game_id, book_name),
                                )
                                conn.execute(
                                    """
                                    INSERT INTO moneyline_odds (
                                        game_id, timestamp, bookmaker, home_odds, away_odds,
                                        is_opening, is_closing, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct,
                                        source
                                    ) VALUES (?, ?, ?, ?, ?, ?, 1, NULL, NULL, NULL, NULL, ?)
                                    """,
                                    (
                                        game_id,
                                        snap_ts,
                                        book_name,
                                        ml_ho,
                                        ml_ao,
                                        0 if has_ml_open else 1,
                                        ML_SOURCE_AN_FINAL_BACKFILL,
                                    ),
                                )
                                continue

                            last_ml = conn.execute(
                                """
                                SELECT home_odds, away_odds, is_closing FROM moneyline_odds
                                WHERE game_id = ? AND bookmaker = ? AND quality_flag IS NULL
                                ORDER BY timestamp DESC, id DESC LIMIT 1
                                """,
                                (game_id, book_name),
                            ).fetchone()
                            if not (
                                last_ml
                                and last_ml["home_odds"] == ml_ho
                                and last_ml["away_odds"] == ml_ao
                                and int(last_ml["is_closing"] or 0) == is_close_flag
                            ):
                                if is_close_flag:
                                    conn.execute(
                                        """
                                        UPDATE moneyline_odds SET is_closing = 0
                                        WHERE game_id = ? AND bookmaker = ? AND is_closing = 1
                                        """,
                                        (game_id, book_name),
                                    )
                                conn.execute(
                                    """
                                    INSERT INTO moneyline_odds (
                                        game_id, timestamp, bookmaker, home_odds, away_odds,
                                        is_opening, is_closing, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct,
                                        source
                                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                    """,
                                    (
                                        game_id,
                                        snap_ts,
                                        book_name,
                                        ml_ho,
                                        ml_ao,
                                        0 if has_ml_open else 1,
                                        is_close_flag,
                                        ml_hb,
                                        ml_ab,
                                        ml_hm,
                                        ml_am,
                                        ML_SOURCE_AN_PREGAME,
                                    ),
                                )

            _upsert_market_pair("event", "spreads", "totals")
            if sport_upper != "NHL":
                _upsert_market_pair("firsthalf", "spreads_1h", "totals_1h")

    logger.info(
        "Synced live %s schedule & odds from Action Network (%d games, %d snapshots).",
        sport_upper,
        len(games),
        inserted,
    )
    return inserted


def fetch_and_store_odds(sport: str, db_path: Path | None = None) -> int:
    """
    Fetch current odds from The Odds API when ODDS_API_KEY is configured;
    otherwise sync real live schedule & opening/current lines from Action Network v2.
    """
    sport_upper = sport.upper()
    if sport_upper not in settings.odds_api_sport_keys:
        raise ValueError(f"Unsupported sport: {sport}")

    if not settings.odds_api_key or settings.odds_api_key == "your_the_odds_api_key_here":
        logger.info("ODDS_API_KEY not set — syncing real live %s schedule & odds via Action Network v2.", sport_upper)
        return fetch_action_network_live_schedule_and_odds(sport_upper, db_path=db_path)

    sport_key = settings.odds_api_sport_keys[sport_upper]
    url = f"{settings.odds_api_base_url}/sports/{sport_key}/odds"
    params = {
        "apiKey": settings.odds_api_key,
        "regions": settings.odds_regions,
        "markets": ",".join(settings.odds_markets),
        "bookmakers": ",".join(settings.odds_bookmakers),
        "oddsFormat": "american",
    }

    with httpx.Client(timeout=20.0) as client:
        resp = client.get(url, params=params)
        resp.raise_for_status()
        remaining = resp.headers.get("x-requests-remaining")
        events = resp.json()

    count = persist_odds_events(sport_upper, events, db_path=db_path)
    logger.info(
        "Stored %d %s odds snapshots across %d events (API requests remaining: %s).",
        count,
        sport_upper,
        len(events),
        remaining,
    )
    return count


def finalize_closing_lines(db_path: Path | None = None, now: datetime | None = None) -> int:
    """Ensure every started game has its last pre-commence snapshot marked is_closing=1."""
    ref_iso = (now or datetime.now(timezone.utc)).isoformat()
    updated = 0
    ml_reassigned: dict[str, int] = {}
    with db_session(db_path=db_path) as conn:
        started_games = conn.execute(
            """
            SELECT game_id, commence_time FROM games
            WHERE commence_time <= ?
            """,
            (ref_iso,),
        ).fetchall()

        for g in started_games:
            gid = g["game_id"]
            commence = g["commence_time"]
            pairs = conn.execute(
                """
                SELECT DISTINCT bookmaker, market FROM odds_snapshots
                WHERE game_id = ?
                """,
                (gid,),
            ).fetchall()

            for pair in pairs:
                bm, mkt = pair["bookmaker"], pair["market"]
                already = conn.execute(
                    """
                    SELECT 1 FROM odds_snapshots
                    WHERE game_id = ? AND bookmaker = ? AND market = ? AND is_closing = 1
                    LIMIT 1
                    """,
                    (gid, bm, mkt),
                ).fetchone()
                if already:
                    continue

                last_pre = conn.execute(
                    """
                    SELECT id FROM odds_snapshots
                    WHERE game_id = ? AND bookmaker = ? AND market = ? AND timestamp <= ?
                      AND home_line IS NOT NULL AND home_odds IS NOT NULL AND away_odds IS NOT NULL
                    ORDER BY timestamp DESC, id DESC
                    LIMIT 1
                    """,
                    (gid, bm, mkt, commence),
                ).fetchone()
                if last_pre:
                    conn.execute("UPDATE odds_snapshots SET is_closing = 1 WHERE id = ?", (last_pre["id"],))
                    updated += 1

            # Also ensure moneyline_odds has its last pre-commence snapshot marked is_closing=1
            ml_books = conn.execute(
                "SELECT DISTINCT bookmaker FROM moneyline_odds WHERE game_id = ?",
                (gid,),
            ).fetchall()
            for b_row in ml_books:
                bm = b_row["bookmaker"]
                already_ml = conn.execute(
                    """
                    SELECT 1 FROM moneyline_odds
                    WHERE game_id = ? AND bookmaker = ? AND is_closing = 1 AND quality_flag IS NULL
                    LIMIT 1
                    """,
                    (gid, bm),
                ).fetchone()
                if already_ml:
                    continue
                last_pre_ml = conn.execute(
                    """
                    SELECT id FROM moneyline_odds
                    WHERE game_id = ? AND bookmaker = ? AND timestamp <= ?
                      AND home_odds IS NOT NULL AND away_odds IS NOT NULL AND quality_flag IS NULL
                    ORDER BY timestamp DESC, id DESC
                    LIMIT 1
                    """,
                    (gid, bm, commence),
                ).fetchone()
                if last_pre_ml:
                    conn.execute("UPDATE moneyline_odds SET is_closing = 1 WHERE id = ?", (last_pre_ml["id"],))
                    updated += 1
                    hidden = conn.execute(
                        """
                        SELECT 1 FROM moneyline_odds
                        WHERE game_id = ? AND bookmaker = ? AND is_closing = 1 AND quality_flag IS NOT NULL
                        LIMIT 1
                        """,
                        (gid, bm),
                    ).fetchone()
                    if hidden:
                        key = f"{g['game_id'].split('_')[0].upper()}|{bm}"
                        ml_reassigned[key] = ml_reassigned.get(key, 0) + 1
    if ml_reassigned:
        logger.info("Moneyline closings re-assigned from flagged rows: %s", dict(sorted(ml_reassigned.items())))
    return updated


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    for s in ("NFL", "NBA", "NHL"):
        n = fetch_and_store_odds(s)
        print(f"{s} snapshots stored: {n}")
