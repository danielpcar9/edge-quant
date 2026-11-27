"""Situational game context ingestor: neutral site, indoor/outdoor venue, extreme NFL weather, and NBA timezones."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from curl_cffi import requests as cffi_requests

from db.database import db_session
from ingestors.team_names import normalize_team_name

logger = logging.getLogger(__name__)

ESPN_SCOREBOARD_URLS: dict[str, str] = {
    "NFL": "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard",
    "NBA": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
}

# Standard UTC offsets (winter standard time) for NBA cities to detect >=2 timezone B2B travel
NBA_TEAM_TZ_OFFSET: dict[str, int] = {
    "Atlanta Hawks": -5,
    "Boston Celtics": -5,
    "Brooklyn Nets": -5,
    "Charlotte Hornets": -5,
    "Cleveland Cavaliers": -5,
    "Detroit Pistons": -5,
    "Indiana Pacers": -5,
    "Miami Heat": -5,
    "New York Knicks": -5,
    "Orlando Magic": -5,
    "Philadelphia 76ers": -5,
    "Toronto Raptors": -5,
    "Washington Wizards": -5,
    "Chicago Bulls": -6,
    "Dallas Mavericks": -6,
    "Houston Rockets": -6,
    "Memphis Grizzlies": -6,
    "Milwaukee Bucks": -6,
    "Minnesota Timberwolves": -6,
    "New Orleans Pelicans": -6,
    "Oklahoma City Thunder": -6,
    "San Antonio Spurs": -6,
    "Denver Nuggets": -7,
    "Phoenix Suns": -7,
    "Utah Jazz": -7,
    "Golden State Warriors": -8,
    "Los Angeles Clippers": -8,
    "Los Angeles Lakers": -8,
    "Portland Trail Blazers": -8,
    "Sacramento Kings": -8,
}


def nba_timezone_delta(away_team: str, home_team: str) -> int:
    """Return absolute timezone hour difference between two NBA team cities."""
    tz_a = NBA_TEAM_TZ_OFFSET.get(normalize_team_name("NBA", away_team))
    tz_h = NBA_TEAM_TZ_OFFSET.get(normalize_team_name("NBA", home_team))
    if tz_a is None or tz_h is None:
        return 0
    return abs(tz_a - tz_h)


def compute_nfl_extreme_weather_total_adj(is_indoor: bool, weather_condition: str | None) -> float:
    """
    Extreme-only NFL outdoor weather total adjustment (negative lowers expected total).
    Indoor/domed games always return 0.0. Only extreme thresholds (rain, snow, heavy wind, extreme cold) trigger.
    """
    if is_indoor or not weather_condition:
        return 0.0
    w = weather_condition.lower()

    # Severe outdoor weather: blizzard, thunderstorm, heavy snow/rain, high wind (>15 mph)
    if any(tok in w for tok in ("blizzard", "thunderstorm", "heavy snow", "heavy rain", "high wind", "windy", "gale")):
        return -2.5

    # Moderate-to-heavy precipitation or freezing cold (<25F)
    if any(tok in w for tok in ("rain", "snow", "sleet", "freezing", "showers")):
        return -1.5

    # Check encoded temperature if format includes "°F" e.g. "18°F"
    if "°f" in w:
        try:
            temp_part = w.split("°f")[0].strip().split()[-1]
            if float(temp_part) <= 22.0:
                return -1.5
        except Exception:
            pass

    return 0.0


def parse_espn_game_context(sport: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract (home_team, away_team, is_neutral, is_indoor, weather_condition) from ESPN scoreboard JSON."""
    sport_upper = sport.upper()
    out: list[dict[str, Any]] = []

    for ev in payload.get("events", []):
        comps = ev.get("competitions") or []
        if not comps:
            continue
        comp = comps[0]
        competitors = comp.get("competitors") or []
        home_raw = away_raw = ""
        for c in competitors:
            t_name = (c.get("team") or {}).get("displayName") or ""
            if c.get("homeAway") == "home":
                home_raw = str(t_name)
            elif c.get("homeAway") == "away":
                away_raw = str(t_name)

        home_team = normalize_team_name(sport_upper, home_raw)
        away_team = normalize_team_name(sport_upper, away_raw)
        if not home_team or not away_team:
            continue

        venue = comp.get("venue") or {}
        is_neutral = bool(comp.get("neutralSite", False))
        is_indoor = bool(venue.get("indoor", sport_upper == "NBA"))

        wx = ev.get("weather") or {}
        wx_desc = str(wx.get("displayValue") or "").strip()
        temp = wx.get("temperature")
        if wx_desc and temp is not None:
            weather_str = f"{wx_desc} ({temp}°F)"
        elif wx_desc:
            weather_str = wx_desc
        else:
            weather_str = None

        out.append(
            {
                "home_team": home_team,
                "away_team": away_team,
                "is_neutral": 1 if is_neutral else 0,
                "is_indoor": 1 if is_indoor else 0,
                "weather_condition": weather_str,
            }
        )
    return out


def sync_game_context(sport: str | None = None, db_path: Path | None = None) -> int:
    """Fetch ESPN neutral-site, indoor, and weather metadata and update scheduled games in SQLite."""
    sports = [sport.upper()] if sport else ["NFL", "NBA"]
    updated = 0

    for sp in sports:
        base_url = ESPN_SCOREBOARD_URLS.get(sp)
        if not base_url:
            continue

        urls = [base_url]
        if sp == "NBA":
            et_today = datetime.now(ZoneInfo("America/New_York")).date()
            et_dates = [
                et_today.strftime("%Y%m%d"),
                (et_today + timedelta(days=1)).strftime("%Y%m%d"),
            ]
            urls = [f"{base_url}?dates={d}" for d in et_dates]

        entries: list[dict[str, Any]] = []
        for url in urls:
            try:
                resp = cffi_requests.get(url, impersonate="chrome", timeout=15)
                if resp.status_code == 200:
                    entries.extend(parse_espn_game_context(sp, resp.json()))
            except Exception as exc:
                logger.warning("Failed to fetch ESPN game context for %s (%s): %s", sp, url, exc)

        if not entries:
            continue

        with db_session(db_path=db_path) as conn:
            for item in entries:
                cur = conn.execute(
                    """
                    UPDATE games
                    SET is_neutral = ?, is_indoor = ?, weather_condition = ?
                    WHERE sport = ? AND home_team = ? AND away_team = ? AND status IN ('scheduled', 'live')
                    """,
                    (
                        item["is_neutral"],
                        item["is_indoor"],
                        item["weather_condition"],
                        sp,
                        item["home_team"],
                        item["away_team"],
                    ),
                )
                updated += cur.rowcount

    logger.info("Updated situational context (neutral/indoor/weather) for %d scheduled games.", updated)
    return updated
