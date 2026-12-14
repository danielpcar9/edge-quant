"""Anti-bot public betting splits scraper using curl_cffi TLS spoofing (Action Network v2 + __NEXT_DATA__)."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup
from curl_cffi import requests as cffi_requests

from db.database import db_session
from ingestors.odds_api import (
    _is_plausible_an_total,
    _is_pregame_main_an_outcome,
    _sanitize_split_pair,
)
from ingestors.team_names import normalize_team_name

logger = logging.getLogger(__name__)

ACTION_NETWORK_URLS: dict[str, str] = {
    "NFL": "https://www.actionnetwork.com/nfl/public-betting",
    "NBA": "https://www.actionnetwork.com/nba/public-betting",
    "NHL": "https://www.actionnetwork.com/nhl/public-betting",
}


def extract_next_data_json(html: str) -> dict[str, Any] | None:
    """Extract embedded Next.js __NEXT_DATA__ JSON payload without fragile CSS selectors."""
    soup = BeautifulSoup(html, "html.parser")
    script = soup.find("script", id="__NEXT_DATA__")
    if not script or not script.string:
        return None
    try:
        return json.loads(script.string)
    except json.JSONDecodeError as exc:
        logger.warning("Failed to decode __NEXT_DATA__ JSON: %s", exc)
        return None


def _walk_for_games(node: Any, collected: list[dict[str, Any]]) -> None:
    """Recursively locate Action Network-style game objects carrying teams and betting splits."""
    if isinstance(node, dict):
        if "teams" in node and ("markets" in node or "odds" in node or "betting" in node):
            collected.append(node)
        for v in node.values():
            _walk_for_games(v, collected)
    elif isinstance(node, list):
        for item in node:
            _walk_for_games(item, collected)


def _extract_pct(obj: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        val = obj.get(key)
        if val is not None:
            try:
                num = float(val)
                if 0.0 <= num <= 100.0:
                    return num
            except (TypeError, ValueError):
                continue
    return None


def parse_action_network_next_data(sport: str, next_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse team matchups and % Bets / % Money splits from Action Network __NEXT_DATA__ or v2 API JSON."""
    raw_games: list[dict[str, Any]] = []
    _walk_for_games(next_data, raw_games)

    parsed: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for game in raw_games:
        teams = game.get("teams")
        if not isinstance(teams, list) or len(teams) < 2:
            continue

        home_id = game.get("home_team_id")
        away_id = game.get("away_team_id")
        home_raw = away_raw = ""

        for t in teams:
            if not isinstance(t, dict):
                continue
            tid = t.get("id")
            name = t.get("full_name") or t.get("display_name") or t.get("abbr") or ""
            if home_id is not None and tid == home_id:
                home_raw = str(name)
            elif away_id is not None and tid == away_id:
                away_raw = str(name)

        if not home_raw or not away_raw:
            away_raw = str(teams[0].get("full_name") or teams[0].get("abbr") or "")
            home_raw = str(teams[1].get("full_name") or teams[1].get("abbr") or "")

        home_team = normalize_team_name(sport, home_raw)
        away_team = normalize_team_name(sport, away_raw)
        if not home_team or not away_team or (home_team, away_team) in seen_pairs:
            continue

        home_bets = away_bets = home_money = away_money = None

        odds_list = game.get("odds")
        if isinstance(odds_list, list) and odds_list:
            for book in odds_list:
                if not isinstance(book, dict):
                    continue
                hb = _extract_pct(book, "spread_home_public", "home_bets_pct", "ml_home_public")
                ab = _extract_pct(book, "spread_away_public", "away_bets_pct", "ml_away_public")
                hm = _extract_pct(book, "spread_home_money", "home_money_pct", "ml_home_money")
                am = _extract_pct(book, "spread_away_money", "away_money_pct", "ml_away_money")
                cand_hb, cand_ab = _sanitize_split_pair(hb, ab)
                cand_hm, cand_am = _sanitize_split_pair(hm, am)
                if cand_hb is not None and cand_ab is not None:
                    home_bets, away_bets = cand_hb, cand_ab
                    home_money, away_money = cand_hm, cand_am
                    break

        if home_bets is None and isinstance(game.get("markets"), dict):
            # Prefer book 15 (consensus) first for cleanest public splits
            markets_dict = game["markets"]
            ordered_books = ["15"] + [k for k in markets_dict.keys() if k != "15"]
            for bk in ordered_books:
                book_markets = markets_dict.get(bk)
                if not isinstance(book_markets, dict):
                    continue
                event_mkt = book_markets.get("event", {})
                spreads = event_mkt.get("spread", []) if isinstance(event_mkt, dict) else []
                cand_hb = cand_ab = cand_hm = cand_am = None
                for side in spreads:
                    if not isinstance(side, dict) or not _is_pregame_main_an_outcome(side):
                        continue
                    bet_info = side.get("bet_info", {}) or {}
                    tickets = (bet_info.get("tickets") or {}).get("percent")
                    money = (bet_info.get("money") or {}).get("percent")
                    side_label = str(side.get("side", "")).lower()
                    if side_label == "home":
                        if tickets is not None:
                            cand_hb = float(tickets)
                        if money is not None:
                            cand_hm = float(money)
                    elif side_label == "away":
                        if tickets is not None:
                            cand_ab = float(tickets)
                        if money is not None:
                            cand_am = float(money)
                cand_hb, cand_ab = _sanitize_split_pair(cand_hb, cand_ab)
                cand_hm, cand_am = _sanitize_split_pair(cand_hm, cand_am)
                if cand_hb is not None and cand_ab is not None:
                    home_bets, away_bets = cand_hb, cand_ab
                    home_money, away_money = cand_hm, cand_am
                    break

        # Also extract Over/Under (totals) splits from markets
        over_bets = under_bets = over_money = under_money = None
        if isinstance(game.get("markets"), dict):
            markets_dict = game["markets"]
            ordered_books = ["15"] + [k for k in markets_dict.keys() if k != "15"]
            for bk in ordered_books:
                book_markets = markets_dict.get(bk)
                if not isinstance(book_markets, dict):
                    continue
                event_mkt = book_markets.get("event", {})
                totals = event_mkt.get("total", []) if isinstance(event_mkt, dict) else []
                cand_ob = cand_ub = cand_om = cand_um = None
                for side in totals:
                    if not isinstance(side, dict) or not _is_pregame_main_an_outcome(side):
                        continue
                    raw_val = side.get("value")
                    if raw_val is not None:
                        try:
                            if not _is_plausible_an_total(sport, "event", float(raw_val)):
                                continue
                        except (TypeError, ValueError):
                            continue
                    bet_info = side.get("bet_info", {}) or {}
                    tickets = (bet_info.get("tickets") or {}).get("percent")
                    money = (bet_info.get("money") or {}).get("percent")
                    side_label = str(side.get("side", "")).lower()
                    if side_label == "over":
                        if tickets is not None:
                            cand_ob = float(tickets)
                        if money is not None:
                            cand_om = float(money)
                    elif side_label == "under":
                        if tickets is not None:
                            cand_ub = float(tickets)
                        if money is not None:
                            cand_um = float(money)
                cand_ob, cand_ub = _sanitize_split_pair(cand_ob, cand_ub)
                cand_om, cand_um = _sanitize_split_pair(cand_om, cand_um)
                if cand_ob is not None and cand_ub is not None:
                    over_bets, under_bets = cand_ob, cand_ub
                    over_money, under_money = cand_om, cand_um
                    break

        # Also extract Moneyline splits from markets
        ml_hb = ml_ab = ml_hm = ml_am = None
        if isinstance(game.get("markets"), dict):
            markets_dict = game["markets"]
            ordered_books = ["15"] + [k for k in markets_dict.keys() if k != "15"]
            for bk in ordered_books:
                book_markets = markets_dict.get(bk)
                if not isinstance(book_markets, dict):
                    continue
                event_mkt = book_markets.get("event", {})
                mls = event_mkt.get("moneyline", []) if isinstance(event_mkt, dict) else []
                cand_mhb = cand_mab = cand_mhm = cand_mam = None
                for side in mls:
                    if not isinstance(side, dict) or not _is_pregame_main_an_outcome(side):
                        continue
                    bet_info = side.get("bet_info", {}) or {}
                    tickets = (bet_info.get("tickets") or {}).get("percent")
                    money = (bet_info.get("money") or {}).get("percent")
                    side_label = str(side.get("side", "")).lower()
                    if side_label == "home":
                        if tickets is not None:
                            cand_mhb = float(tickets)
                        if money is not None:
                            cand_mhm = float(money)
                    elif side_label == "away":
                        if tickets is not None:
                            cand_mab = float(tickets)
                        if money is not None:
                            cand_mam = float(money)
                cand_mhb, cand_mab = _sanitize_split_pair(cand_mhb, cand_mab)
                cand_mhm, cand_mam = _sanitize_split_pair(cand_mhm, cand_mam)
                if cand_mhb is not None and cand_mab is not None:
                    ml_hb, ml_ab = cand_mhb, cand_mab
                    ml_hm, ml_am = cand_mhm, cand_mam
                    break

        an_game_id = f"{sport.lower()}_an_{game['id']}" if game.get("id") is not None else None
        emitted_for_game = False

        if ml_hb is not None and ml_ab is not None:
            parsed.append(
                {
                    "game_id": an_game_id,
                    "home_team": home_team,
                    "away_team": away_team,
                    "market": "moneyline",
                    "home_bets_pct": ml_hb,
                    "away_bets_pct": ml_ab,
                    "home_money_pct": ml_hm,
                    "away_money_pct": ml_am,
                    "source": "action_network",
                }
            )
            emitted_for_game = True

        # Extract full-game ('event') AND 1H ('firsthalf') spread/total public splits
        for period_key, sp_mkt, tot_mkt in (
            ("event", "spreads", "totals"),
            ("firsthalf", "spreads_1h", "totals_1h"),
        ):
            p_hb = p_ab = p_hm = p_am = None
            p_ob = p_ub = p_om = p_um = None

            if period_key == "event":
                p_hb, p_ab, p_hm, p_am = home_bets, away_bets, home_money, away_money
                p_ob, p_ub, p_om, p_um = over_bets, under_bets, over_money, under_money
            elif isinstance(game.get("markets"), dict):
                markets_dict = game["markets"]
                ordered_books = ["15"] + [k for k in markets_dict.keys() if k != "15"]
                for bk in ordered_books:
                    book_markets = markets_dict.get(bk)
                    if not isinstance(book_markets, dict):
                        continue
                    period_mkt = book_markets.get(period_key, {})
                    if not isinstance(period_mkt, dict):
                        continue
                    cand_hb = cand_ab = cand_hm = cand_am = None
                    for side in period_mkt.get("spread", []) or []:
                        if not isinstance(side, dict) or not _is_pregame_main_an_outcome(side):
                            continue
                        bet_info = side.get("bet_info", {}) or {}
                        tickets = (bet_info.get("tickets") or {}).get("percent")
                        money = (bet_info.get("money") or {}).get("percent")
                        side_label = str(side.get("side", "")).lower()
                        if side_label == "home":
                            if tickets is not None:
                                cand_hb = float(tickets)
                            if money is not None:
                                cand_hm = float(money)
                        elif side_label == "away":
                            if tickets is not None:
                                cand_ab = float(tickets)
                            if money is not None:
                                cand_am = float(money)
                    cand_hb, cand_ab = _sanitize_split_pair(cand_hb, cand_ab)
                    cand_hm, cand_am = _sanitize_split_pair(cand_hm, cand_am)
                    if cand_hb is not None and cand_ab is not None:
                        p_hb, p_ab = cand_hb, cand_ab
                        p_hm, p_am = cand_hm, cand_am
                        break
                for bk in ordered_books:
                    book_markets = markets_dict.get(bk)
                    if not isinstance(book_markets, dict):
                        continue
                    period_mkt = book_markets.get(period_key, {})
                    if not isinstance(period_mkt, dict):
                        continue
                    cand_ob = cand_ub = cand_om = cand_um = None
                    for side in period_mkt.get("total", []) or []:
                        if not isinstance(side, dict) or not _is_pregame_main_an_outcome(side):
                            continue
                        raw_val = side.get("value")
                        if raw_val is not None:
                            try:
                                if not _is_plausible_an_total(sport, period_key, float(raw_val)):
                                    continue
                            except (TypeError, ValueError):
                                continue
                        bet_info = side.get("bet_info", {}) or {}
                        tickets = (bet_info.get("tickets") or {}).get("percent")
                        money = (bet_info.get("money") or {}).get("percent")
                        side_label = str(side.get("side", "")).lower()
                        if side_label == "over":
                            if tickets is not None:
                                cand_ob = float(tickets)
                            if money is not None:
                                cand_om = float(money)
                        elif side_label == "under":
                            if tickets is not None:
                                cand_ub = float(tickets)
                            if money is not None:
                                cand_um = float(money)
                    cand_ob, cand_ub = _sanitize_split_pair(cand_ob, cand_ub)
                    cand_om, cand_um = _sanitize_split_pair(cand_om, cand_um)
                    if cand_ob is not None and cand_ub is not None:
                        p_ob, p_ub = cand_ob, cand_ub
                        p_om, p_um = cand_om, cand_um
                        break

            if p_hb is not None and p_ab is not None:
                parsed.append(
                    {
                        "game_id": an_game_id,
                        "home_team": home_team,
                        "away_team": away_team,
                        "market": sp_mkt,
                        "home_bets_pct": p_hb,
                        "away_bets_pct": p_ab,
                        "home_money_pct": p_hm,
                        "away_money_pct": p_am,
                        "source": "action_network",
                    }
                )
                emitted_for_game = True

            if p_ob is not None and p_ub is not None:
                parsed.append(
                    {
                        "game_id": an_game_id,
                        "home_team": home_team,
                        "away_team": away_team,
                        "market": tot_mkt,
                        "home_bets_pct": p_ob,
                        "away_bets_pct": p_ub,
                        "home_money_pct": p_om,
                        "away_money_pct": p_um,
                        "source": "action_network",
                    }
                )
                emitted_for_game = True

        if emitted_for_game:
            seen_pairs.add((home_team, away_team))

    return parsed


def persist_public_splits(
    sport: str,
    splits: list[dict[str, Any]],
    captured_at: datetime | None = None,
    db_path: Path | None = None,
) -> int:
    """Match parsed splits to scheduled pre-game games in SQLite and append valid pairs to public_splits."""
    now_iso = (captured_at or datetime.now(timezone.utc)).isoformat()
    inserted = 0

    with db_session(db_path=db_path) as conn:
        active_games = conn.execute(
            """
            SELECT game_id, home_team, away_team FROM games
            WHERE sport = ? AND status = 'scheduled'
            ORDER BY commence_time ASC
            """,
            (sport.upper(),),
        ).fetchall()

        active_game_ids = {row["game_id"] for row in active_games}
        game_lookup: dict[tuple[str, str], str] = {}
        for row in active_games:
            pair_key = (normalize_team_name(sport, row["home_team"]), normalize_team_name(sport, row["away_team"]))
            game_lookup.setdefault(pair_key, row["game_id"])

        for sp in splits:
            explicit_gid = sp.get("game_id")
            if explicit_gid and explicit_gid in active_game_ids:
                game_id = explicit_gid
            else:
                key = (sp["home_team"], sp["away_team"])
                game_id = game_lookup.get(key)
            if not game_id:
                continue

            hb, ab = _sanitize_split_pair(sp.get("home_bets_pct"), sp.get("away_bets_pct"))
            if hb is None or ab is None:
                continue
            hm, am = _sanitize_split_pair(sp.get("home_money_pct"), sp.get("away_money_pct"))
            source = sp.get("source", "action_network")
            market = sp.get("market", "spreads")
            # Append only when the split changed: every consumer reads the latest row per (game_id, market), and
            # identical consecutive rows (most syncs) only grew the KV-synced DB.
            last = conn.execute(
                """
                SELECT home_bets_pct, away_bets_pct, home_money_pct, away_money_pct
                FROM public_splits
                WHERE game_id = ? AND market = ? AND source = ?
                ORDER BY timestamp DESC, id DESC
                LIMIT 1
                """,
                (game_id, market, source),
            ).fetchone()
            if last is not None and tuple(last) == (hb, ab, hm, am):
                continue

            conn.execute(
                """
                INSERT INTO public_splits (
                    game_id, timestamp, source, market,
                    home_bets_pct, away_bets_pct,
                    home_money_pct, away_money_pct
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    game_id,
                    now_iso,
                    source,
                    market,
                    hb,
                    ab,
                    hm,
                    am,
                ),
            )
            inserted += 1

    return inserted


def scrape_public_splits(sport: str, date_str: str | None = None, db_path: Path | None = None) -> int:
    """
    Fetch real-time public betting splits via curl_cffi (Chrome TLS):
      1. Action Network v2 scoreboard JSON (today + tomorrow ET for NBA; current week for NFL)
      2. Fallback to HTML __NEXT_DATA__ JSON extraction
    """
    sport_upper = sport.upper()
    if sport_upper not in ACTION_NETWORK_URLS:
        raise ValueError(f"Unsupported sport for splits scraper: {sport}")

    splits: list[dict[str, Any]] = []

    # Primary: Action Network v2 scoreboard API (today + tomorrow ET for NBA/NHL; current week for NFL)
    if sport_upper in ("NBA", "NHL"):
        if date_str:
            target_dates = [date_str]
        else:
            et_today = datetime.now(ZoneInfo("America/New_York")).date()
            target_dates = [
                et_today.strftime("%Y%m%d"),
                (et_today + timedelta(days=1)).strftime("%Y%m%d"),
            ]
        slug = sport_upper.lower()
        periods_qs = "event,firsthalf" if sport_upper == "NBA" else "event"
        v2_urls = [
            f"https://api.actionnetwork.com/web/v2/scoreboard/{slug}?date={d}&periods={periods_qs}"
            for d in target_dates
        ]
    else:
        v2_urls = ["https://api.actionnetwork.com/web/v2/scoreboard/nfl?periods=event,firsthalf"]

    seen_split_keys: set[tuple[str | None, str, str, str]] = set()
    extra_urls: list[str] = []
    for v2_url in v2_urls:
        try:
            v2_resp = cffi_requests.get(v2_url, impersonate="chrome", timeout=20)
            if v2_resp.status_code == 200:
                v2_json = v2_resp.json()
                for sp in parse_action_network_next_data(sport_upper, v2_json):
                    dedupe_key = (sp.get("game_id"), sp["home_team"], sp["away_team"], sp["market"])
                    if dedupe_key not in seen_split_keys:
                        seen_split_keys.add(dedupe_key)
                        splits.append(sp)
                if sport_upper == "NFL" and "week=" not in v2_url:
                    raw_games = v2_json.get("games") or []
                    rem = sum(
                        1 for g in raw_games
                        if str(g.get("status", "scheduled")).lower() not in ("complete", "closed", "final", "inprogress", "live")
                    )
                    lg = v2_json.get("league") or {}
                    cw = lg.get("current_week")
                    st = str(lg.get("current_season_type") or "").lower()
                    if rem <= 2 and st == "reg" and isinstance(cw, int) and 1 <= cw < 18:
                        extra_urls.append(
                            f"https://api.actionnetwork.com/web/v2/scoreboard/nfl?week={cw + 1}&periods=event,firsthalf"
                        )
        except Exception as exc:
            logger.warning("Action Network v2 splits fetch failed for %s (%s): %s", sport_upper, v2_url, exc)

    for next_url in extra_urls:
        try:
            next_resp = cffi_requests.get(next_url, impersonate="chrome", timeout=20)
            if next_resp.status_code == 200:
                for sp in parse_action_network_next_data(sport_upper, next_resp.json()):
                    dedupe_key = (sp.get("game_id"), sp["home_team"], sp["away_team"], sp["market"])
                    if dedupe_key not in seen_split_keys:
                        seen_split_keys.add(dedupe_key)
                        splits.append(sp)
        except Exception as exc:
            logger.warning("Action Network v2 next-week splits fetch failed for %s (%s): %s", sport_upper, next_url, exc)

    # Fallback: HTML page with embedded <script id="__NEXT_DATA__">
    if not splits:
        url = ACTION_NETWORK_URLS[sport_upper]
        headers = {
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Cache-Control": "no-cache",
        }
        try:
            resp = cffi_requests.get(url, impersonate="chrome", headers=headers, timeout=20)
            resp.raise_for_status()
            next_data = extract_next_data_json(resp.text)
            if next_data:
                splits = parse_action_network_next_data(sport_upper, next_data)
        except Exception as exc:
            logger.warning("Splits HTML scrape failed for %s (%s): %s", sport_upper, url, exc)
            return 0

    if not splits:
        logger.info("Parsed 0 split entries for %s.", sport_upper)
        return 0

    stored = persist_public_splits(sport_upper, splits, db_path=db_path)
    logger.info("Scraped %d %s splits; matched & persisted %d rows.", len(splits), sport_upper, stored)
    return stored


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    for s in ("NFL", "NBA", "NHL"):
        n = scrape_public_splits(s)
        print(f"{s} splits persisted: {n}")
