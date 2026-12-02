"""Canonical team name normalization for NFL, NBA, and NHL across APIs and scrapers."""

from __future__ import annotations

import re
import unicodedata

NFL_ABBR_TO_FULL: dict[str, str] = {
    "ARI": "Arizona Cardinals",
    "ATL": "Atlanta Falcons",
    "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills",
    "CAR": "Carolina Panthers",
    "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals",
    "CLE": "Cleveland Browns",
    "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos",
    "DET": "Detroit Lions",
    "GB": "Green Bay Packers",
    "HOU": "Houston Texans",
    "IND": "Indianapolis Colts",
    "JAX": "Jacksonville Jaguars",
    "JAC": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs",
    "LA": "Los Angeles Rams",
    "LAR": "Los Angeles Rams",
    "LAC": "Los Angeles Chargers",
    "LV": "Las Vegas Raiders",
    "OAK": "Las Vegas Raiders",
    "MIA": "Miami Dolphins",
    "MIN": "Minnesota Vikings",
    "NE": "New England Patriots",
    "NO": "New Orleans Saints",
    "NYG": "New York Giants",
    "NYJ": "New York Jets",
    "PHI": "Philadelphia Eagles",
    "PIT": "Pittsburgh Steelers",
    "SEA": "Seattle Seahawks",
    "SF": "San Francisco 49ers",
    "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans",
    "WAS": "Washington Commanders",
    "WSH": "Washington Commanders",
}

NBA_ABBR_TO_FULL: dict[str, str] = {
    "ATL": "Atlanta Hawks",
    "BOS": "Boston Celtics",
    "BKN": "Brooklyn Nets",
    "BRK": "Brooklyn Nets",
    "CHA": "Charlotte Hornets",
    "CHO": "Charlotte Hornets",
    "CHI": "Chicago Bulls",
    "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks",
    "DEN": "Denver Nuggets",
    "DET": "Detroit Pistons",
    "GSW": "Golden State Warriors",
    "GS": "Golden State Warriors",
    "HOU": "Houston Rockets",
    "IND": "Indiana Pacers",
    "LAC": "Los Angeles Clippers",
    "LAL": "Los Angeles Lakers",
    "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat",
    "MIL": "Milwaukee Bucks",
    "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans",
    "NO": "New Orleans Pelicans",
    "NYK": "New York Knicks",
    "NY": "New York Knicks",
    "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic",
    "PHI": "Philadelphia 76ers",
    "PHX": "Phoenix Suns",
    "PHO": "Phoenix Suns",
    "POR": "Portland Trail Blazers",
    "SAC": "Sacramento Kings",
    "SAS": "San Antonio Spurs",
    "SA": "San Antonio Spurs",
    "TOR": "Toronto Raptors",
    "UTA": "Utah Jazz",
    "UTAH": "Utah Jazz",
    "WAS": "Washington Wizards",
    "WSH": "Washington Wizards",
}

_NBA_ALIASES: dict[str, str] = {
    "LA Clippers": "Los Angeles Clippers",
    "LA Lakers": "Los Angeles Lakers",
    "NY Knicks": "New York Knicks",
}

NHL_ABBR_TO_FULL: dict[str, str] = {
    "ANA": "Anaheim Ducks",
    "BOS": "Boston Bruins",
    "BUF": "Buffalo Sabres",
    "CAR": "Carolina Hurricanes",
    "CBJ": "Columbus Blue Jackets",
    "CLB": "Columbus Blue Jackets",
    "CGY": "Calgary Flames",
    "CHI": "Chicago Blackhawks",
    "COL": "Colorado Avalanche",
    "DAL": "Dallas Stars",
    "DET": "Detroit Red Wings",
    "EDM": "Edmonton Oilers",
    "FLA": "Florida Panthers",
    "LAK": "Los Angeles Kings",
    "LA": "Los Angeles Kings",
    "MIN": "Minnesota Wild",
    "MTL": "Montreal Canadiens",
    "MON": "Montreal Canadiens",
    "NJD": "New Jersey Devils",
    "NJ": "New Jersey Devils",
    "NSH": "Nashville Predators",
    "NAS": "Nashville Predators",
    "NYI": "New York Islanders",
    "NYR": "New York Rangers",
    "OTT": "Ottawa Senators",
    "PHI": "Philadelphia Flyers",
    "PIT": "Pittsburgh Penguins",
    "SEA": "Seattle Kraken",
    "SJS": "San Jose Sharks",
    "SJ": "San Jose Sharks",
    "STL": "St. Louis Blues",
    "TBL": "Tampa Bay Lightning",
    "TB": "Tampa Bay Lightning",
    "TOR": "Toronto Maple Leafs",
    "UTA": "Utah Mammoth",
    "UTAH": "Utah Mammoth",
    "VAN": "Vancouver Canucks",
    "VGK": "Vegas Golden Knights",
    "VEG": "Vegas Golden Knights",
    "WPG": "Winnipeg Jets",
    "WIN": "Winnipeg Jets",
    "WSH": "Washington Capitals",
    "WAS": "Washington Capitals",
}

_NHL_ALIASES: dict[str, str] = {
    "LA Kings": "Los Angeles Kings",
    "NY Islanders": "New York Islanders",
    "NY Rangers": "New York Rangers",
    "NJ Devils": "New Jersey Devils",
    "SJ Sharks": "San Jose Sharks",
    "TB Lightning": "Tampa Bay Lightning",
    "St Louis Blues": "St. Louis Blues",
    "Saint Louis Blues": "St. Louis Blues",
    "Montréal Canadiens": "Montreal Canadiens",
    "Utah Hockey Club": "Utah Mammoth",
    "Utah HC": "Utah Mammoth",
    "Utah": "Utah Mammoth",
    "Arizona Coyotes": "Utah Mammoth",
    "ARI": "Utah Mammoth",
    "Maple Leafs": "Toronto Maple Leafs",
    "Blue Jackets": "Columbus Blue Jackets",
    "Red Wings": "Detroit Red Wings",
    "Golden Knights": "Vegas Golden Knights",
}


def _clean_key(name: str) -> str:
    decomposed = unicodedata.normalize("NFKD", name)
    ascii_str = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]", "", ascii_str.lower())


def _build_lookup(abbr_map: dict[str, str], extra_aliases: dict[str, str] | None = None) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for abbr, full in abbr_map.items():
        lookup[_clean_key(abbr)] = full
        lookup[_clean_key(full)] = full
        # Mascot / last token (e.g., "Chiefs", "Celtics", "Canadiens")
        mascot = full.split()[-1]
        lookup[_clean_key(mascot)] = full
    if extra_aliases:
        for alias, full in extra_aliases.items():
            lookup[_clean_key(alias)] = full
    return lookup


_NFL_LOOKUP = _build_lookup(NFL_ABBR_TO_FULL)
_NBA_LOOKUP = _build_lookup(NBA_ABBR_TO_FULL, _NBA_ALIASES)
_NHL_LOOKUP = _build_lookup(NHL_ABBR_TO_FULL, _NHL_ALIASES)


def _build_reverse_abbr(abbr_map: dict[str, str]) -> dict[str, str]:
    rev: dict[str, str] = {}
    for abbr, full in abbr_map.items():
        rev.setdefault(full, abbr)
    return rev


_REVERSE_ABBR_BY_SPORT: dict[str, dict[str, str]] = {
    "NFL": _build_reverse_abbr(NFL_ABBR_TO_FULL),
    "NBA": _build_reverse_abbr(NBA_ABBR_TO_FULL),
    "NHL": _build_reverse_abbr(NHL_ABBR_TO_FULL),
}


def get_team_abbr(sport: str, team_name: str) -> str:
    """Return compact canonical team abbreviation (e.g., 'LAL', 'KC', 'TOR') for compact API payloads."""
    canonical = normalize_team_name(sport, team_name)
    abbr = _REVERSE_ABBR_BY_SPORT.get(sport.upper(), {}).get(canonical)
    if abbr:
        return abbr
    tokens = [t for t in canonical.split() if t]
    return (tokens[-1][:3] if tokens else team_name[:3]).upper()


def normalize_team_name(sport: str, raw_name: str) -> str:
    """Normalize any abbreviation, nickname, or full team name to canonical full name."""
    if not raw_name:
        return ""
    cleaned = _clean_key(raw_name.strip())
    sport_upper = sport.upper()
    if sport_upper == "NFL":
        return _NFL_LOOKUP.get(cleaned, raw_name.strip())
    if sport_upper == "NBA":
        return _NBA_LOOKUP.get(cleaned, raw_name.strip())
    if sport_upper == "NHL":
        return _NHL_LOOKUP.get(cleaned, raw_name.strip())
    return raw_name.strip()
