"""Situational game context ingestor: neutral site, indoor/outdoor venue, extreme NFL weather, and NBA timezones."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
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
    "NHL": "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard",
}

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# Exact home stadium coordinates & roof/dome status for all 32 NFL teams
# (latitude, longitude, is_roofed_or_indoor)
NFL_STADIUMS: dict[str, tuple[float, float, bool]] = {
    "Arizona Cardinals": (33.5276, -112.2626, True),
    "Atlanta Falcons": (33.7554, -84.4008, True),
    "Baltimore Ravens": (39.2780, -76.6227, False),
    "Buffalo Bills": (42.7738, -78.7870, False),
    "Carolina Panthers": (35.2258, -80.8528, False),
    "Chicago Bears": (41.8623, -87.6167, False),
    "Cincinnati Bengals": (39.0954, -84.5160, False),
    "Cleveland Browns": (41.5061, -81.6995, False),
    "Dallas Cowboys": (32.7473, -97.0945, True),
    "Denver Broncos": (39.7439, -105.0201, False),
    "Detroit Lions": (42.3400, -83.0456, True),
    "Green Bay Packers": (44.5013, -88.0622, False),
    "Houston Texans": (29.6847, -95.4107, True),
    "Indianapolis Colts": (39.7601, -86.1639, True),
    "Jacksonville Jaguars": (30.3239, -81.6373, False),
    "Kansas City Chiefs": (39.0489, -94.4839, False),
    "Las Vegas Raiders": (36.0909, -115.1833, True),
    "Los Angeles Chargers": (33.9535, -118.3392, True),  # SoFi Stadium roofed canopy
    "Los Angeles Rams": (33.9535, -118.3392, True),      # SoFi Stadium roofed canopy
    "Miami Dolphins": (25.9580, -80.2389, False),
    "Minnesota Vikings": (44.9739, -93.2575, True),
    "New England Patriots": (42.0909, -71.2643, False),
    "New Orleans Saints": (29.9511, -90.0812, True),
    "New York Giants": (40.8128, -74.0742, False),
    "New York Jets": (40.8128, -74.0742, False),
    "Philadelphia Eagles": (39.9008, -75.1675, False),
    "Pittsburgh Steelers": (40.4468, -80.0158, False),
    "San Francisco 49ers": (37.4033, -121.9694, False),
    "Seattle Seahawks": (47.5952, -122.3316, False),
    "Tampa Bay Buccaneers": (27.9759, -82.5033, False),
    "Tennessee Titans": (36.1665, -86.7713, False),
    "Washington Commanders": (38.9076, -76.8645, False),
}

_WMO_SNOW_CODES = {71, 73, 75, 77, 85, 86}
_WMO_RAIN_CODES = {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99}
_WMO_HEAVY_CODES = {65, 75, 82, 86, 95, 96, 99}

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


# Standard UTC offsets (winter standard time) for all 32 NHL cities to detect >=2 timezone B2B travel
NHL_TEAM_TZ_OFFSET: dict[str, int] = {
    "Boston Bruins": -5,
    "Buffalo Sabres": -5,
    "Carolina Hurricanes": -5,
    "Columbus Blue Jackets": -5,
    "Detroit Red Wings": -5,
    "Florida Panthers": -5,
    "Montreal Canadiens": -5,
    "New Jersey Devils": -5,
    "New York Islanders": -5,
    "New York Rangers": -5,
    "Ottawa Senators": -5,
    "Philadelphia Flyers": -5,
    "Pittsburgh Penguins": -5,
    "Tampa Bay Lightning": -5,
    "Toronto Maple Leafs": -5,
    "Washington Capitals": -5,
    "Chicago Blackhawks": -6,
    "Dallas Stars": -6,
    "Minnesota Wild": -6,
    "Nashville Predators": -6,
    "St. Louis Blues": -6,
    "Winnipeg Jets": -6,
    "Calgary Flames": -7,
    "Colorado Avalanche": -7,
    "Edmonton Oilers": -7,
    "Utah Mammoth": -7,
    "Anaheim Ducks": -8,
    "Los Angeles Kings": -8,
    "San Jose Sharks": -8,
    "Seattle Kraken": -8,
    "Vancouver Canucks": -8,
    "Vegas Golden Knights": -8,
}


def nhl_timezone_delta(away_team: str, home_team: str) -> int:
    """Return absolute timezone hour difference between two NHL team cities."""
    tz_a = NHL_TEAM_TZ_OFFSET.get(normalize_team_name("NHL", away_team))
    tz_h = NHL_TEAM_TZ_OFFSET.get(normalize_team_name("NHL", home_team))
    if tz_a is None or tz_h is None:
        return 0
    return abs(tz_a - tz_h)


def compute_nfl_extreme_weather_total_adj(is_indoor: bool, weather_condition: str | None) -> float:
    """
    Outdoor NFL weather total adjustment (negative lowers expected total, capped at -4.5 pts).
    Indoor/roofed games always return 0.0. Supports both rich Open-Meteo kickoff forecasts
    (e.g. 'Rain (50°F · 13 mph · gusts 32 mph · 100% precip)') and legacy ESPN weather strings.
    Empirically calibrated (OOS 2023-2026): keeps sustained wind (>10 mph), real rain (>=0.5 mm/h),
    severe storms (Heavy Snow/Blizzard/Heavy Rain/Thunderstorm), and extreme cold (<=22°F);
    excludes collinear gusts (>=25 mph), light/drizzle rain, and non-severe snow.
    """
    if is_indoor or not weather_condition:
        return 0.0
    w = weather_condition.lower()
    adj = 0.0

    # Parse sustained wind (strip gusts first so gust-only strings never match sustained wind)
    w_no_gusts = re.sub(r"gusts?\s*\d+(?:\.\d+)?\s*mph", "", w)
    wind_match = re.search(r"(\d+(?:\.\d+)?)\s*mph", w_no_gusts)
    precip_match = re.search(r"(\d+)\s*%\s*precip", w)
    temp_match = re.search(r"(-?\d+(?:\.\d+)?)\s*°\s*f", w)

    wind_mph = float(wind_match.group(1)) if wind_match else None
    precip_pct = int(precip_match.group(1)) if precip_match else None
    temp_f = float(temp_match.group(1)) if temp_match else None

    if wind_mph is not None and wind_mph > 10.0:
        adj -= min(2.5, (wind_mph - 10.0) * 0.25)

    # Precipitation / storm terms (ignore ESPN light/drizzle/chance fallback strings and non-severe snow)
    has_severe_storm = any(tok in w for tok in ("blizzard", "thunderstorm", "heavy snow", "heavy rain", "gale"))
    is_light_or_chance_rain = any(
        tok in w for tok in ("light rain", "drizzle", "chance of rain", "slight chance", "light showers")
    )
    has_rain = (not is_light_or_chance_rain) and any(tok in w for tok in ("rain", "showers"))

    if has_severe_storm:
        adj -= 2.5
    elif has_rain:
        adj -= 1.8 if (precip_pct is not None and precip_pct >= 75) else 1.5
    elif wind_mph is None and any(tok in w for tok in ("high wind", "windy")):
        adj -= 2.5

    if temp_f is not None and temp_f <= 22.0:
        adj -= 1.0

    return round(max(-4.5, min(0.0, adj)), 1)


def _format_open_meteo_kickoff_weather(hourly: dict[str, Any], commence_utc: datetime) -> str | None:
    """
    Summarize Open-Meteo 3-hour kickoff window into a structured string.
    Instantaneous fields (temp, windspeed, precip_prob) use (0, 1, 2) from floor(kickoff);
    preceding-hour accumulated/max fields (precipitation, weathercode, windgusts_10m) use
    game hours (1, 2, 3) so pre-kickoff rain is never counted as in-game rain.
    """
    times = hourly.get("time") or []
    temps = hourly.get("temperature_2m") or []
    pprobs = hourly.get("precipitation_probability") or []
    precips = hourly.get("precipitation") or []
    winds = hourly.get("windspeed_10m") or []
    gusts = hourly.get("windgusts_10m") or []
    codes = hourly.get("weathercode") or []
    if not times:
        return None

    # Floor kickoff to nearest hour
    base_ts = int(commence_utc.timestamp() // 3600) * 3600
    inst_hours = {
        datetime.fromtimestamp(base_ts + h * 3600, tz=timezone.utc).strftime("%Y-%m-%dT%H:00")
        for h in (0, 1, 2)
    }
    accum_hours = {
        datetime.fromtimestamp(base_ts + h * 3600, tz=timezone.utc).strftime("%Y-%m-%dT%H:00")
        for h in (1, 2, 3)
    }
    inst_idxs = [i for i, t in enumerate(times) if t in inst_hours]
    accum_idxs = [i for i, t in enumerate(times) if t in accum_hours]
    if not inst_idxs:
        return None
    if not accum_idxs:
        accum_idxs = inst_idxs

    def _safe_vals(arr: list[Any], indices: list[int]) -> list[float]:
        return [float(arr[i]) for i in indices if i < len(arr) and arr[i] is not None]

    temp_vals = _safe_vals(temps, inst_idxs)
    wind_vals = _safe_vals(winds, inst_idxs)
    pprob_vals = _safe_vals(pprobs, accum_idxs)
    precip_vals = _safe_vals(precips, accum_idxs)
    gust_vals = _safe_vals(gusts, accum_idxs)
    code_vals = [int(codes[i]) for i in accum_idxs if i < len(codes) and codes[i] is not None]
    if not temp_vals:
        return None

    avg_temp = sum(temp_vals) / len(temp_vals)
    max_pprob = int(round(max(pprob_vals))) if pprob_vals else 0
    avg_precip = sum(precip_vals) / len(precip_vals) if precip_vals else 0.0
    avg_wind = sum(wind_vals) / len(wind_vals) if wind_vals else 0.0
    max_gust = max(gust_vals) if gust_vals else avg_wind

    has_heavy = any(c in _WMO_HEAVY_CODES for c in code_vals) and max_pprob >= 55 and avg_precip >= 0.5
    has_snow = (
        (any(c in _WMO_SNOW_CODES for c in code_vals) and max_pprob >= 45 and avg_precip >= 0.5)
        or (max_pprob >= 50 and avg_precip >= 0.5 and avg_temp <= 34.0)
    )
    has_rain = (
        not has_snow
        and max_pprob >= 50
        and avg_precip >= 0.5
    )

    if has_snow:
        label = "Heavy Snow" if has_heavy else "Snow"
    elif has_rain:
        label = "Heavy Rain" if has_heavy else "Rain"
    elif avg_wind >= 15.0 or max_gust >= 28.0:
        label = "Windy"
    else:
        label = "Cloudy" if any(c in (2, 3, 45, 48) for c in code_vals) else "Clear"

    parts = [f"{avg_temp:.0f}°F", f"{avg_wind:.0f} mph"]
    if max_gust >= 22.0:
        parts.append(f"gusts {max_gust:.0f} mph")
    if has_rain or has_snow or max_pprob >= 40:
        parts.append(f"{max_pprob}% precip")
    return f"{label} ({' · '.join(parts)})"


def fetch_open_meteo_nfl_weather(
    outdoor_games: list[dict[str, Any]],
) -> dict[str, str]:
    """
    Batch-fetch real kickoff-window weather for scheduled outdoor non-neutral NFL games
    in ONE single Open-Meteo HTTP call (free, no API key). Returns {game_id: weather_str}.
    """
    now = datetime.now(timezone.utc)
    eligible: list[tuple[str, float, float, datetime]] = []
    for g in outdoor_games:
        if g.get("is_indoor") or g.get("is_neutral"):
            continue
        stadium = NFL_STADIUMS.get(str(g.get("home_team", "")))
        if not stadium or stadium[2]:
            continue
        try:
            dt = datetime.fromisoformat(str(g["commence_time"]).replace("Z", "+00:00")).astimezone(timezone.utc)
        except Exception:
            continue
        delta_days = (dt - now).total_seconds() / 86400.0
        if -0.25 <= delta_days <= 6.8:
            eligible.append((str(g["game_id"]), stadium[0], stadium[1], dt))

    if not eligible:
        return {}

    lats = ",".join(f"{lat:.4f}" for _, lat, _, _ in eligible)
    lons = ",".join(f"{lon:.4f}" for _, _, lon, _ in eligible)
    url = (
        f"{OPEN_METEO_FORECAST_URL}?latitude={lats}&longitude={lons}"
        "&hourly=temperature_2m,precipitation_probability,precipitation,windspeed_10m,windgusts_10m,weathercode"
        "&temperature_unit=fahrenheit&windspeed_unit=mph&timezone=UTC&forecast_days=7"
    )
    try:
        resp = cffi_requests.get(url, impersonate="chrome", timeout=15)
        resp.raise_for_status()
        raw = resp.json()
    except Exception as exc:
        logger.warning("Open-Meteo NFL weather fetch failed (keeping ESPN weather): %s", exc)
        return {}

    payloads = raw if isinstance(raw, list) else [raw]
    out: dict[str, str] = {}
    for (gid, _, _, dt), loc_data in zip(eligible, payloads):
        if not isinstance(loc_data, dict):
            continue
        wx = _format_open_meteo_kickoff_weather(loc_data.get("hourly") or {}, dt)
        if wx:
            out[gid] = wx
    return out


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
        is_indoor = bool(venue.get("indoor", sport_upper in ("NBA", "NHL")))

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
    sports = [sport.upper()] if sport else ["NFL", "NBA", "NHL"]
    updated = 0

    for sp in sports:
        base_url = ESPN_SCOREBOARD_URLS.get(sp)
        if not base_url:
            continue

        urls = [base_url]
        if sp in ("NBA", "NHL"):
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
                is_indoor = item["is_indoor"]
                if sp == "NFL" and not item["is_neutral"]:
                    stadium = NFL_STADIUMS.get(item["home_team"])
                    if stadium and stadium[2]:
                        is_indoor = 1
                # Weather is a pre-kickoff input: once a game is live, ESPN's in-game reading must not replace the
                # Open-Meteo kickoff-window string the model used (it stays as the pre-game record).
                cur = conn.execute(
                    """
                    UPDATE games
                    SET is_neutral = ?, is_indoor = ?,
                        weather_condition = CASE WHEN status = 'scheduled' THEN ? ELSE weather_condition END
                    WHERE sport = ? AND home_team = ? AND away_team = ? AND status IN ('scheduled', 'live')
                    """,
                    (
                        item["is_neutral"],
                        is_indoor,
                        item["weather_condition"],
                        sp,
                        item["home_team"],
                        item["away_team"],
                    ),
                )
                updated += cur.rowcount

        # Enrich scheduled outdoor non-neutral NFL games with real kickoff-window Open-Meteo weather
        if sp == "NFL":
            with db_session(db_path=db_path, read_only=True) as conn:
                outdoor_rows = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT game_id, home_team, commence_time, is_indoor, is_neutral
                        FROM games
                        WHERE sport = 'NFL' AND status = 'scheduled' AND COALESCE(is_indoor, 0) = 0 AND COALESCE(is_neutral, 0) = 0
                        """
                    ).fetchall()
                ]
            om_weather = fetch_open_meteo_nfl_weather(outdoor_rows)
            if om_weather:
                with db_session(db_path=db_path) as conn:
                    for gid, wx_str in om_weather.items():
                        conn.execute(
                            "UPDATE games SET weather_condition = ? WHERE game_id = ?",
                            (wx_str, gid),
                        )
                logger.info("Enriched %d outdoor NFL games with Open-Meteo kickoff weather.", len(om_weather))

    logger.info("Updated situational context (neutral/indoor/weather) for %d scheduled games.", updated)
    return updated
