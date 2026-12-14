"""Real-time NFL & NBA injury report ingestor (ESPN live feeds + NBA player usage weighting)."""

from __future__ import annotations

import logging
from collections import defaultdict
import re
import unicodedata
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from curl_cffi import requests as cffi_requests

from db.database import db_session
from ingestors.odds_api import parse_utc
from ingestors.stats_nba import current_nba_season_str
from ingestors.team_names import normalize_team_name

logger = logging.getLogger(__name__)

ESPN_INJURY_URLS: dict[str, str] = {
    "NFL": "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries",
    "NBA": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries",
    "NHL": "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries",
}

NFL_HIGH_IMPACT_POS = {"WR", "OT", "LT", "RT", "OL", "DE", "EDGE", "CB", "TE", "RB", "FB", "LB", "DT", "S", "C", "G", "OLB"}
NFL_OUT_STATUSES = {"Out", "Doubtful", "Injured Reserve"}
NFL_ACTIVE_STATUSES = {"Out", "Doubtful", "Questionable", "Injured Reserve"}
NBA_ACTIVE_STATUSES = {"Out", "Doubtful", "Day-To-Day", "Questionable", "Probable"}
NHL_ACTIVE_STATUSES = {"Out", "Doubtful", "Day-To-Day", "Questionable", "Injured Reserve"}

MAX_NFL_TEAM_INJURY_IMPACT = 4.5
MAX_NBA_TEAM_INJURY_IMPACT = 5.0
MAX_NHL_TEAM_INJURY_IMPACT = 0.75  # In expected goals (hockey scale)
# OOS-calibrated NBA injury exposure parameters (nested walk-forward validated in validation/nba_injury_oos_results.json)
NBA_INJURY_SEASON_WEIGHT = 0.75
NBA_INJURY_RAMP_LO = 0.15
NBA_INJURY_RAMP_HI = 0.85
# v5: official NBA Injury Report PDF branch (is_official_pdf: authoritative statuses, Probable = 0.1 flat, no ESPN prose
# regexes) on top of the v4 off/def totals split. Bump on every NBA injury formula, weight or source-logic change.
NBA_INJURY_MODEL_VERSION = "v6_official_pdf_single_040"  # E-02R: totals drag reverted to single 0.40
_NBA_ONGOING_ABSENCE_TOKENS = (
    "more weeks",
    "at least",
    "weeks",
    "re-evaluated",
    "surgery",
    "months",
    "indefinitely",
    "remain out",
    "six-to-eight",
    "four-to-six",
)


_PLAYER_NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
_LATIN_FOLD_TABLE = str.maketrans({"đ": "d", "ł": "l", "ø": "o", "ß": "ss"})


def _normalize_player_key(name: str) -> str:
    """Normalize player names across ESPN/NBA/NHL feeds: fold Unicode NFKD diacritics & strip generational suffixes."""
    decomposed = unicodedata.normalize("NFKD", (name or "").strip())
    folded = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower().translate(_LATIN_FOLD_TABLE)
    tokens = [t.strip(".,") for t in folded.split() if t.strip(".,")]
    while len(tokens) > 2 and tokens[-1] in _PLAYER_NAME_SUFFIXES:
        tokens.pop()
    return "".join(ch for ch in "".join(tokens) if ch.isalnum())


ESPN_NBA_PLAYER_STATS_URL = (
    "https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/statistics/byathlete"
    "?region=us&lang=en&contentorigin=espn&isqualified=false&limit=500&sort=general.avgMinutes:desc"
)
ESPN_NBA_ATHLETE_GAMELOG_URL = (
    "https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes/{athlete_id}/gamelog"
)
_ESPN_ATHLETE_ID_RE = re.compile(r"/id/(\d+)")
# (athlete_id, latest team game date) -> ET dates the player appeared in; refetched only after a new team game
_NBA_GAMELOG_CACHE: dict[tuple[str, str], frozenset[str]] = {}
_NBA_GAMELOG_CACHE_MAX = 2000

NBA_GAMESCORE_COEFF = 0.14
NBA_PTS_FALLBACK_COEFF = 0.11


def _compute_nba_espn_gmsc(
    pts: float,
    fgm: float,
    fga: float,
    ftm: float,
    fta: float,
    reb: float,
    stl: float,
    ast: float,
    blk: float,
    pf: float,
    tov: float,
) -> float:
    """100% ESPN-compatible Hollinger GameScore (0.40 * REB; corr=0.9994 vs exact, parity=1.0000 with nba_api)."""
    return (
        pts
        + 0.4 * fgm
        - 0.7 * fga
        - 0.4 * (fta - ftm)
        + 0.4 * reb
        + stl
        + 0.7 * ast
        + 0.7 * blk
        - 0.4 * pf
        - tov
    )


# Offensive / defensive GameScore split (scripts/eval_nba_injury_split_oos.py, pre-registered): the 0.40 * REB term
# is split 25/75 offense/defense so nba_api, ESPN byathlete and the OOS replay stay identical (0 extra calls).
NBA_GMSC_REB_OFF_SHARE = 0.25
NBA_FALLBACK_OFF_SHARE = 0.82  # impact-weighted league mean of injured players in the 2024-27 OOS replay (0.825)


def _compute_nba_gmsc_off_def(
    pts: float,
    fgm: float,
    fga: float,
    ftm: float,
    fta: float,
    reb: float,
    stl: float,
    ast: float,
    blk: float,
    pf: float,
    tov: float,
) -> tuple[float, float]:
    """(offensive, defensive) parts of the ESPN-compatible GameScore; they sum to `_compute_nba_espn_gmsc`."""
    off = (
        pts
        + 0.4 * fgm
        - 0.7 * fga
        - 0.4 * (fta - ftm)
        + 0.7 * ast
        - tov
        + 0.4 * NBA_GMSC_REB_OFF_SHARE * reb
    )
    dfn = stl + 0.7 * blk + 0.4 * (1.0 - NBA_GMSC_REB_OFF_SHARE) * reb - 0.4 * pf
    return off, dfn


def nba_offensive_share(stats: dict[str, Any] | None) -> float | None:
    """
    Offensive share of a player's GameScore: max(off, 0) / (max(off, 0) + max(def, 0)).
    None when the usage entry has no off/def split or both parts are <= 0 (callers use the league mean).
    """
    if not stats or stats.get("gmsc_off") is None or stats.get("gmsc_def") is None:
        return None
    o = max(float(stats["gmsc_off"]), 0.0)
    d = max(float(stats["gmsc_def"]), 0.0)
    return o / (o + d) if o + d > 0.0 else None


def _fill_nba_injury_def(records: list[dict[str, Any]]) -> None:
    """
    Set impact_def = impact * (1 - off_share) on NBA team_injuries records; players without a usable split get the
    impact-weighted league mean share of this ingest (the OOS replay uses the slate's injured-player mean).
    """
    nba = [r for r in records if r.get("sport") == "NBA"]
    known = [(float(r["impact_points"]), r["off_share"]) for r in nba if r.get("off_share") is not None]
    w = sum(v for v, _ in known)
    fallback = (sum(v * s for v, s in known) / w) if w > 0.0 else NBA_FALLBACK_OFF_SHARE
    for r in nba:
        share = r["off_share"] if r.get("off_share") is not None else fallback
        r["impact_def"] = round(float(r["impact_points"]) * (1.0 - float(share)), 4)


def _parse_espn_stat(cat_map: dict[str, str], field: str) -> float | None:
    raw = cat_map.get(field)
    if raw is None or raw == "":
        return None
    try:
        return float(str(raw).replace(",", ""))
    except (TypeError, ValueError):
        return None


def _fetch_espn_nba_player_usage() -> dict[str, dict[str, Any]]:
    """Cloud-IP-safe fallback fetching live NBA per-game MIN/PTS/GP & 100% ESPN GameScore via paginated ESPN feed (0 extra calls)."""
    max_pages = 5
    lookup: dict[str, dict[str, Any]] = {}
    try:
        for page in range(1, max_pages + 1):
            url = f"{ESPN_NBA_PLAYER_STATS_URL}&page={page}"
            resp = cffi_requests.get(url, impersonate="chrome", timeout=15)
            resp.raise_for_status()
            data = resp.json()
            cat_names = {
                c["name"]: c["names"]
                for c in data.get("categories", [])
                if isinstance(c, dict) and c.get("name") and c.get("names")
            }
            athletes = data.get("athletes") or []
            if not athletes:
                break
            for item in athletes:
                name = str((item.get("athlete") or {}).get("displayName") or "")
                key = _normalize_player_key(name)
                if not key:
                    continue
                cmap: dict[str, dict[str, str]] = {}
                for cat in item.get("categories", []):
                    cname = cat.get("name")
                    totals = cat.get("totals")
                    if cname in cat_names and totals:
                        cmap[cname] = dict(zip(cat_names[cname], totals))
                gen = cmap.get("general", {})
                off = cmap.get("offensive", {})
                dfn = cmap.get("defensive", {})
                if "avgMinutes" not in gen or "avgPoints" not in off:
                    continue
                try:
                    mins = float(str(gen["avgMinutes"]).replace(",", ""))
                    pts = float(str(off["avgPoints"]).replace(",", ""))
                    gp = float(str(gen.get("gamesPlayed", "0")).replace(",", ""))
                except (TypeError, ValueError):
                    continue
                entry: dict[str, Any] = {
                    "min": mins,
                    "pts": pts,
                    "plus_minus": 0.0,
                    "gp": gp,
                }
                athlete_obj = item.get("athlete") or {}
                team_objs = athlete_obj.get("teams") or []
                raw_team = str((team_objs[0] or {}).get("displayName") or "") if team_objs else ""
                team_name = normalize_team_name("NBA", raw_team) if raw_team else ""
                if team_name:
                    entry["team"] = team_name
                if athlete_obj.get("id"):
                    entry["espn_id"] = str(athlete_obj["id"])
                fgm = _parse_espn_stat(off, "avgFieldGoalsMade")
                fga = _parse_espn_stat(off, "avgFieldGoalsAttempted")
                ftm = _parse_espn_stat(off, "avgFreeThrowsMade")
                fta = _parse_espn_stat(off, "avgFreeThrowsAttempted")
                reb = _parse_espn_stat(gen, "avgRebounds")
                pf = _parse_espn_stat(gen, "avgFouls")
                ast = _parse_espn_stat(off, "avgAssists")
                tov = _parse_espn_stat(off, "avgTurnovers")
                stl = _parse_espn_stat(dfn, "avgSteals")
                blk = _parse_espn_stat(dfn, "avgBlocks")
                if None not in (fgm, fga, ftm, fta, reb, stl, ast, blk, pf, tov):
                    entry["gmsc"] = round(
                        _compute_nba_espn_gmsc(
                            pts, fgm, fga, ftm, fta, reb, stl, ast, blk, pf, tov  # type: ignore[arg-type]
                        ),
                        3,
                    )
                    g_off, g_def = _compute_nba_gmsc_off_def(
                        pts, fgm, fga, ftm, fta, reb, stl, ast, blk, pf, tov  # type: ignore[arg-type]
                    )
                    entry["gmsc_off"] = round(g_off, 3)
                    entry["gmsc_def"] = round(g_def, 3)
                lookup[key] = entry
            pagination = data.get("pagination") or {}
            total_pages = int(pagination.get("pages") or 1)
            if page >= total_pages:
                break
        logger.info("Loaded ESPN cloud-safe NBA player usage metrics for %d players.", len(lookup))
        return lookup
    except Exception as exc:
        logger.warning("ESPN NBA player usage fallback failed: %s", exc)
        return {}


def _fetch_nba_player_usage(season: str | None = None) -> dict[str, dict[str, Any]]:
    """Fetch current NBA season per-game MIN, PTS, and ESPN-parity GameScore (nba_api primary, ESPN cloud-safe fallback)."""
    try:
        from nba_api.stats.endpoints import LeagueDashPlayerStats

        target_season = season or current_nba_season_str()
        ep = LeagueDashPlayerStats(
            season=target_season,
            per_mode_detailed="PerGame",
            timeout=8,
        )
        df = ep.get_data_frames()[0]
        gmsc_cols = ("PTS", "FGM", "FGA", "FTM", "FTA", "REB", "STL", "AST", "BLK", "PF", "TOV")
        has_gmsc_cols = all(c in df.columns for c in gmsc_cols)
        lookup: dict[str, dict[str, Any]] = {}
        for _, row in df.iterrows():
            key = _normalize_player_key(str(row.get("PLAYER_NAME", "")))
            if key:
                pts = float(row.get("PTS") or 0.0)
                entry: dict[str, Any] = {
                    "min": float(row.get("MIN") or 0.0),
                    "pts": pts,
                    "plus_minus": float(row.get("PLUS_MINUS") or 0.0),
                    "gp": float(row.get("GP") or 0.0),
                }
                team_abbr = str(row.get("TEAM_ABBREVIATION") or "")
                team_name = normalize_team_name("NBA", team_abbr) if team_abbr else ""
                if team_name:
                    entry["team"] = team_name
                if has_gmsc_cols:
                    box = {
                        "pts": pts,
                        "fgm": float(row.get("FGM") or 0.0),
                        "fga": float(row.get("FGA") or 0.0),
                        "ftm": float(row.get("FTM") or 0.0),
                        "fta": float(row.get("FTA") or 0.0),
                        "reb": float(row.get("REB") or 0.0),
                        "stl": float(row.get("STL") or 0.0),
                        "ast": float(row.get("AST") or 0.0),
                        "blk": float(row.get("BLK") or 0.0),
                        "pf": float(row.get("PF") or 0.0),
                        "tov": float(row.get("TOV") or 0.0),
                    }
                    entry["gmsc"] = round(_compute_nba_espn_gmsc(**box), 3)
                    g_off, g_def = _compute_nba_gmsc_off_def(**box)
                    entry["gmsc_off"] = round(g_off, 3)
                    entry["gmsc_def"] = round(g_def, 3)
                lookup[key] = entry
        if lookup:
            logger.info("Loaded NBA player usage metrics for %d players (%s).", len(lookup), target_season)
            return lookup
    except Exception as exc:
        logger.warning("nba_api player usage failed (falling back to ESPN cloud-safe feed): %s", exc)
    return _fetch_espn_nba_player_usage()


def _fetch_espn_nba_player_game_dates(athlete_id: str, cache_tag: str = "") -> frozenset[str] | None:
    """ET game dates (YYYY-MM-DD) the athlete appeared in this season, from the ESPN athlete gamelog (cached)."""
    cache_key = (str(athlete_id), cache_tag)
    cached = _NBA_GAMELOG_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        resp = cffi_requests.get(
            ESPN_NBA_ATHLETE_GAMELOG_URL.format(athlete_id=athlete_id),
            impersonate="chrome",
            timeout=8,
        )
        resp.raise_for_status()
        events = (resp.json() or {}).get("events") or {}
    except Exception as exc:
        logger.debug("ESPN NBA gamelog failed for athlete %s: %s", athlete_id, exc)
        return None
    et_tz = ZoneInfo("America/New_York")
    dates: set[str] = set()
    for ev in events.values() if isinstance(events, dict) else []:
        raw = str((ev or {}).get("gameDate") or "")
        if not raw:
            continue
        try:
            dates.add(parse_utc(raw).astimezone(et_tz).date().isoformat())
        except Exception:
            continue
    result = frozenset(dates)
    if len(_NBA_GAMELOG_CACHE) >= _NBA_GAMELOG_CACHE_MAX:
        _NBA_GAMELOG_CACHE.clear()
    _NBA_GAMELOG_CACHE[cache_key] = result
    return result


def _load_nba_team_last10_dates(db_path: Path | None = None) -> dict[str, list[str]]:
    """Team -> last-10 completed game dates (ET, newest first) from team_recent_games (same window as L10 ratings)."""
    out: dict[str, list[str]] = {}
    try:
        with db_session(db_path=db_path) as conn:
            rows = conn.execute(
                "SELECT team, game_date FROM team_recent_games WHERE sport = 'NBA' ORDER BY team, game_date DESC"
            ).fetchall()
    except Exception as exc:
        logger.warning("Could not load NBA team_recent_games for L10 injury exposure: %s", exc)
        return out
    for row in rows:
        dates = out.setdefault(str(row["team"]), [])
        gd = str(row["game_date"])[:10]
        if len(dates) < 10 and gd not in dates:
            dates.append(gd)
    return out


def _nba_team_games_played(usage: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Team -> games played (max player GP on the current roster in the season usage table)."""
    team_gp: dict[str, float] = {}
    for entry in usage.values():
        team = entry.get("team")
        if not team:
            continue
        try:
            gp = float(entry.get("gp", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        if gp > team_gp.get(str(team), 0.0):
            team_gp[str(team)] = gp
    return team_gp


def _espn_athlete_id(athlete: dict[str, Any], stats: dict[str, Any] | None) -> str | None:
    """ESPN athlete id from the injury payload links (/id/<n>/), falling back to the byathlete usage entry."""
    for link in athlete.get("links") or []:
        m = _ESPN_ATHLETE_ID_RE.search(str((link or {}).get("href") or ""))
        if m:
            return m.group(1)
    if athlete.get("id"):
        return str(athlete["id"])
    if stats and stats.get("espn_id"):
        return str(stats["espn_id"])
    return None


def _prefetch_nba_l10_presence(
    payload: dict[str, Any] | None,
    usage: dict[str, dict[str, Any]],
    team_last10: dict[str, list[str]],
    max_workers: int = 6,
    official_report: Any | None = None,
    ref_now: datetime | None = None,
) -> dict[str, tuple[int, int]]:
    """
    For active NBA injuries whose player missed >= 1 team game, count how many of the team's last-10 games
    (team_recent_games) the player actually played, via 1 cached ESPN gamelog call per player.
    Supports both official NBA PDF entries and ESPN injury payloads.
    Returns {"<team>|<player_key>": (l10_played, l10_games)}; players are skipped on any failure.
    """
    from concurrent.futures import ThreadPoolExecutor

    team_gp = _nba_team_games_played(usage)
    jobs: dict[str, tuple[str, list[str]]] = {}

    def _enqueue(team: str, pkey: str, athlete: dict[str, Any] | None = None) -> None:
        dates = team_last10.get(team) if team else None
        if not team or not pkey or not dates or len(dates) < 5:
            return
        stats = usage.get(pkey)
        if not stats:
            return
        gp = float(stats.get("gp", 0.0) or 0.0)
        denom = max(team_gp.get(team, 0.0), gp)
        if gp <= 0.0 or denom < 10.0 or gp >= denom or gp / denom < NBA_INJURY_RAMP_LO:
            return
        athlete_id = _espn_athlete_id(athlete or {}, stats)
        if athlete_id:
            jobs[f"{team}|{pkey}"] = (athlete_id, dates)

    if official_report is not None:
        from ingestors.nba_injury_pdf import select_upcoming_team_entries

        selected_entries, _submitted, _nys = select_upcoming_team_entries(
            official_report, ref_now or datetime.now(timezone.utc)
        )
        for team, entries in selected_entries.items():
            for entry in entries:
                if entry.status not in NBA_ACTIVE_STATUSES:
                    continue
                _enqueue(team, entry.player_key)

    for team_entry in (payload or {}).get("injuries", []):
        team = normalize_team_name("NBA", str(team_entry.get("displayName", "")))
        if not team:
            continue
        for inj in team_entry.get("injuries", []):
            if str(inj.get("status", "")).strip() not in NBA_ACTIVE_STATUSES:
                continue
            athlete = inj.get("athlete") or {}
            pkey = _normalize_player_key(str(athlete.get("displayName") or ""))
            _enqueue(team, pkey, athlete)

    def _run(item: tuple[str, tuple[str, list[str]]]) -> tuple[str, tuple[int, int] | None]:
        key, (athlete_id, dates) = item
        played_dates = _fetch_espn_nba_player_game_dates(athlete_id, cache_tag=dates[0])
        if played_dates is None:
            return key, None
        return key, (sum(1 for d in dates if d in played_dates), len(dates))

    presence: dict[str, tuple[int, int]] = {}
    if not jobs:
        return presence
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for key, res in pool.map(_run, jobs.items()):
            if res is not None:
                presence[key] = res
    logger.info("NBA L10 injury presence from ESPN gamelogs: %d/%d players.", len(presence), len(jobs))
    return presence


_NFL_NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def _nfl_pbp_short_name(full_name: str) -> str:
    """Convert ESPN full name (e.g. 'C.J. Stroud', 'Carson Beck') to normalized nflverse PBP key ('cstroud', 'cbeck')."""
    tokens = [t.strip(".,") for t in (full_name or "").strip().split() if t.strip(".,")]
    while len(tokens) > 2 and tokens[-1].lower() in _NFL_NAME_SUFFIXES:
        tokens.pop()
    if len(tokens) < 2:
        return _normalize_player_key(full_name)
    first_alpha = next((ch.lower() for ch in tokens[0] if ch.isalpha()), "")
    last_clean = "".join(ch.lower() for ch in tokens[-1] if ch.isalnum())
    return f"{first_alpha}{last_clean}"


def _fetch_nfl_qb_usage(season: int | None = None) -> dict[str, dict[str, Any]]:
    """
    Build team-scoped NFL QB usage & games-missed lookup from nflverse play-by-play parquet (cloud-safe):
      {team_name: {"team_gp": int, "qbs": {short_key: {"gp": int, "dropbacks": int, "games_missed": int}}}}
    Uses team games played (not calendar days) so Bye weeks never falsely decay starters like Drake Maye.
    """
    import io
    import polars as pl
    from ingestors.stats_nfl import NFLVERSE_PBP_URL, current_nfl_season

    target_season = season or current_nfl_season()
    url = NFLVERSE_PBP_URL.format(season=target_season)
    cols = ["posteam", "week", "season_type", "passer_player_name", "qb_dropback"]
    try:
        resp = cffi_requests.get(url, impersonate="chrome", timeout=45)
        resp.raise_for_status()
        df = pl.read_parquet(io.BytesIO(resp.content), columns=cols)
        reg = df.filter((pl.col("season_type") == "REG") & pl.col("posteam").is_not_null())
        if reg.is_empty():
            return {}

        team_weeks_rows = (
            reg.group_by("posteam")
            .agg(pl.col("week").unique().sort().alias("weeks"))
            .to_dicts()
        )
        team_weeks_map: dict[str, list[int]] = {
            str(r["posteam"]): [int(w) for w in r["weeks"] if w is not None]
            for r in team_weeks_rows
        }

        qb_plays = reg.filter((pl.col("qb_dropback") == 1) & pl.col("passer_player_name").is_not_null())
        qb_rows = (
            qb_plays.group_by(["posteam", "passer_player_name"])
            .agg(
                pl.col("week").unique().sort().alias("weeks"),
                pl.len().alias("dropbacks"),
            )
            .to_dicts()
        )

        lookup: dict[str, dict[str, Any]] = {}
        for abbr, wks in team_weeks_map.items():
            team_name = normalize_team_name("NFL", abbr)
            if team_name:
                lookup[team_name] = {"team_gp": len(wks), "qbs": {}}

        for r in qb_rows:
            abbr = str(r["posteam"])
            team_name = normalize_team_name("NFL", abbr)
            if not team_name or team_name not in lookup:
                continue
            p_wks = [int(w) for w in r["weeks"] if w is not None]
            if not p_wks:
                continue
            t_wks = team_weeks_map.get(abbr, [])
            last_wk = max(p_wks)
            missed = sum(1 for w in t_wks if w > last_wk)
            key = _normalize_player_key(str(r["passer_player_name"]))
            prev = lookup[team_name]["qbs"].get(key)
            entry = {
                "gp": len(p_wks),
                "dropbacks": int(r["dropbacks"]),
                "games_missed": missed,
            }
            if prev is None or entry["dropbacks"] > prev["dropbacks"]:
                lookup[team_name]["qbs"][key] = entry

        logger.info("Loaded NFL QB PBP usage metrics for %d teams (%s).", len(lookup), target_season)
        return lookup
    except Exception as exc:
        logger.warning("NFL QB PBP usage fetch failed (using positional fallback): %s", exc)
        return {}


_NFL_STALE_IR_TOKENS = (
    "remains on injured reserve",
    "21-day practice window",
    "practice window",
    "eligible to come off",
    "eligible to return",
    "season-ending",
    "not expected to return",
    "offseason procedure",
    "offseason surgery",
    "progressing well",
    "walking without a limp",
    "expected to return this season",
    "weeks away",
)


def estimate_nfl_injury_impact(
    position: str,
    status: str,
    short_comment: str,
    is_recent: bool,
    injury_type: str = "",
    player_name: str = "",
    report_age_days: float | None = None,
    team_qb_usage: dict[str, Any] | None = None,
) -> float:
    """Estimate point-spread impact of an NFL player injury (0.0 to 3.0 pts) using game-based QB GP/missed decay."""
    pos = (position or "").upper()
    st = (status or "").strip()
    comment_lower = (short_comment or "").lower()
    itype_lower = (injury_type or "").strip().lower()

    if st not in NFL_ACTIVE_STATUSES:
        return 0.0

    # Healthy scratches / non-injury designations (e.g. Sunday pre-kickoff Coach's Decision & emergency 3rd QBs)
    if itype_lower in ("coach's decision", "not injury related", "rest") or any(
        tok in comment_lower for tok in ("coach's decision", "emergency third", "healthy scratch")
    ):
        return 0.0

    # Long-term IR (>14 days old) is already baked into recent 4-game EPA
    if st == "Injured Reserve":
        if "listed as questionable" in comment_lower:
            # Players returning from IR listed as Questionable carry Questionable impact, not full IR
            st = "Questionable"
        else:
            if not is_recent:
                return 0.0
            # Filter stale/rehab/returning-from-IR press notes that refresh ESPN timestamps on months-old IRs
            is_designated_return = "designated" in comment_lower and "return" in comment_lower
            if is_designated_return or any(tok in comment_lower for tok in _NFL_STALE_IR_TOKENS):
                return 0.0
            # Non-QB IR reports >= 7 days old have already spanned at least 1 game cycle on IR
            if pos != "QB" and report_age_days is not None and report_age_days >= 7.0:
                return 0.0

    is_backup_note = any(tok in comment_lower for tok in ("backup", "no. 2", "third-string", "practice squad"))

    if pos == "QB":
        if is_backup_note:
            base = 0.25 if st in NFL_OUT_STATUSES else 0.1
        elif st in ("Out", "Doubtful", "Injured Reserve"):
            base = 3.0
        elif st == "Questionable":
            base = 1.0
        else:
            base = 0.0

        # Game-based QB gp_ratio and games-missed decay (never calendar days, preserving Bye-week starters)
        if base > 0.0 and team_qb_usage and player_name:
            team_gp = int(team_qb_usage.get("team_gp") or 0)
            if team_gp >= 4:
                qbs = team_qb_usage.get("qbs") or {}
                qb_rec = qbs.get(_nfl_pbp_short_name(player_name))
                qb_gp = int(qb_rec.get("gp", 0)) if qb_rec else 0
                gp_ratio = qb_gp / team_gp
                if gp_ratio < 0.25:
                    return 0.0
                gp_scale = 1.0 if gp_ratio >= 0.50 else (gp_ratio - 0.25) / 0.25
                games_missed = int(qb_rec.get("games_missed", 0)) if qb_rec else team_gp
                if games_missed >= 4:
                    return 0.0
                missed_scale = {0: 1.0, 1: 0.75, 2: 0.45, 3: 0.20}.get(games_missed, 0.0)
                return round(base * gp_scale * missed_scale, 2)
        return base

    if pos in NFL_HIGH_IMPACT_POS:
        if st in ("Out", "Doubtful"):
            return 0.55 if is_recent else 0.25
        if st == "Injured Reserve":
            return 0.35 if is_recent else 0.0
        if st == "Questionable":
            return 0.2

    return 0.15 if (st in ("Out", "Doubtful") and is_recent) else 0.0


# Current-game OUT / DOUBTFUL wording in ESPN NBA shortComment (past-tense recaps such as
# "who was doubtful for Thursday's game" or "was not expected to play" are excluded)
_NBA_EXPLICIT_OUT_RE = re.compile(
    r"(?<!\bwas )(?<!\bwere )(?<!\bbeen )(?<!\bbeing )"
    r"\b(?:doubtful|won't play|will not play|will sit|not expected to play|unlikely to play|expected to (?:sit|miss))\b"
)
# Present-tense "ruled out" / "out for ..." (excludes past-tense recaps such as "was/sat/sitting/being out for...")
_NBA_RULED_OUT_RE = re.compile(r"(?<!\bwas )(?<!\bbeing )\bruled out\b")
_NBA_PRESENT_OUT_FOR_RE = re.compile(
    r"(?<!\bwas )(?<!\bbeen )(?<!\bsat )(?<!\bsitting )(?<!\bbeing )\bout for\b"
)


def _nba_comment_status_flags(comment_lower: str) -> tuple[bool, bool]:
    """
    Parse ESPN NBA shortComment into (explicit_comment_out, explicit_comment_questionable):
      - Every OUT token ("doubtful", "not expected to play", "unlikely to play", "expected to sit/miss",
        "ruled out", "out for") counts only in present tense AND only when it follows the last "questionable"
        (or when there is no "questionable"): "listed as questionable but is not expected to play" -> OUT.
      - Past-tense or earlier-game recaps never cancel the questionable override:
        "who was doubtful for Thursday's game, is questionable for Saturday's game",
        "not expected to play Thursday but is questionable for Saturday's game",
        "who was out for Tuesday's game, is listed as questionable" -> questionable (0.42x).
    """
    q_idx = comment_lower.rfind("questionable")
    has_q = q_idx != -1

    for pattern in (_NBA_EXPLICIT_OUT_RE, _NBA_RULED_OUT_RE, _NBA_PRESENT_OUT_FOR_RE):
        matches = list(pattern.finditer(comment_lower))
        if matches and (not has_q or matches[-1].start() > q_idx):
            return True, False

    if has_q:
        return False, True

    return False, False


def _nba_games_denominator(
    gp: float,
    league_games_played: float | None,
    team_games_played: float | None,
) -> float | None:
    """Games-missed denominator: player's team games (>= own GP) when known, else league p90; None below 10 games."""
    if team_games_played is not None and team_games_played > 0.0:
        denom = max(float(team_games_played), gp)
    elif league_games_played is not None:
        denom = float(league_games_played)
    else:
        return None
    return denom if denom >= 10.0 else None


def estimate_nba_injury_impact(
    player_name: str,
    status: str,
    usage_lookup: dict[str, dict[str, float]],
    is_recent: bool,
    short_comment: str = "",
    today_et: date | None = None,
    report_age_days: float | None = None,
    league_games_played: float | None = None,
    team_games_played: float | None = None,
    l10_played: int | None = None,
    l10_games: int | None = None,
    *,
    is_official_pdf: bool = False,
) -> float:
    """
    Estimate incremental point-spread impact of an NBA player injury without double-counting old/GP=0 absences.

    Games-missed denominator is the player's own team games (`team_games_played`, max GP on that roster),
    falling back to the league p90 GP (`league_games_played`) when the team count is unknown, so teams with
    fewer games played never invent phantom absences. `l10_played / l10_games` is the exact count of the team's
    last-10 games (as stored in team_recent_games) the player actually played, from the ESPN athlete gamelog.
    """
    st = (status or "").strip()
    if st not in NBA_ACTIVE_STATUSES:
        return 0.0

    comment_lower = (short_comment or "").lower()
    # Probable players (~85-90% play rate) carry minimal flat penalty (exact OOS-validated parity)
    if st == "Probable" or (not is_official_pdf and "probable" in comment_lower):
        return 0.1

    stats = usage_lookup.get(_normalize_player_key(player_name))

    # Players with GP=0 (or absent from a populated season usage table) have never played in the
    # team's season/L10 Net Rating — their absence is already 100% baked into team stats.
    if usage_lookup:
        if not stats or float(stats.get("gp", 0.0)) <= 0.0:
            return 0.0

    if is_official_pdf:
        # Official NBA Injury Report PDF statuses are game-specific & authoritative (never overridden by prose regexes)
        refers_to_past_game = False
        is_out = st in ("Out", "Doubtful")
    else:
        # Detect stale single-game weekday notes (yesterday/2d ago, or any non-today weekday when report >= 1.5d old)
        ref_day = today_et or datetime.now(ZoneInfo("America/New_York")).date()
        weekdays = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
        today_name = weekdays[ref_day.weekday()]
        yday_name = weekdays[(ref_day.weekday() - 1) % 7]
        two_days_ago_name = weekdays[(ref_day.weekday() - 2) % 7]

        def _mentions_day(day_name: str) -> bool:
            return (
                f"{day_name}'s game" in comment_lower
                or f"on {day_name}" in comment_lower
                or f"for {day_name}" in comment_lower
            )

        stale_weekday_hit = _mentions_day(yday_name) or _mentions_day(two_days_ago_name)
        if not stale_weekday_hit and report_age_days is not None and report_age_days >= 1.5:
            stale_weekday_hit = any(_mentions_day(d) for d in weekdays if d != today_name)
        refers_to_past_game = stale_weekday_hit and (today_name not in comment_lower)

        # ESPN often tags NBA Out/Doubtful players as "Day-To-Day" with explicit wording in shortComment,
        # and conversely sometimes leaves stale status="Out" from a prior game after upgrading shortComment to "questionable".
        explicit_comment_out, explicit_comment_questionable = _nba_comment_status_flags(comment_lower)
        explicit_out = (
            (st in ("Out", "Doubtful") and not explicit_comment_questionable)
            or explicit_comment_out
        )
        # If the note explicitly refers to a PAST game (e.g. rested Saturday on a B2B), don't assume confirmed OUT today
        is_out = explicit_out and not refers_to_past_game

    gp_ratio: float | None = None
    gp_val: float | None = None
    if stats:
        mins = float(stats["min"])
        pts = float(stats["pts"])
        gp = float(stats.get("gp", 0.0))
        gp_val = gp

        # Zero players who have missed >85% of the season (already baked into Season & L10 ratings).
        # Smooth [NBA_INJURY_RAMP_LO, NBA_INJURY_RAMP_HI] = [0.15, 0.85] ramp is applied once in the unified exposure block below.
        games_denom = _nba_games_denominator(gp, league_games_played, team_games_played)
        if games_denom is not None and gp > 0.0:
            gp_ratio = min(1.0, gp / games_denom)
            if gp_ratio < NBA_INJURY_RAMP_LO:
                return 0.0

        if mins < 14.0:
            # Deep bench outside top 6-8 rotation -> minimal spread impact
            base = 0.12 if is_out else 0.05
        else:
            # 100% ESPN-compatible GameScore (k=0.14; walk-forward OOS verified 6/6 seasons, parity=1.0000 with local)
            # with automatic fallback to 0.11 * PTS when gmsc is absent. Raw PLUS_MINUS is never used.
            gmsc_val = stats.get("gmsc")
            if gmsc_val is not None:
                out_value = (mins / 36.0) * (NBA_GAMESCORE_COEFF * max(0.0, float(gmsc_val)))
            else:
                out_value = (mins / 36.0) * (NBA_PTS_FALLBACK_COEFF * pts)
            out_value = min(4.0, max(0.20, out_value))
            base = out_value if is_out else (out_value * 0.42)
    else:
        # Fallback only when usage_lookup itself is unavailable (API outage / minimal test)
        base = 0.25 if (is_out and is_recent) else 0.0

    # Rested yesterday on a B2B usually means the player IS playing today -> small residual risk only
    if refers_to_past_game:
        if report_age_days is not None and report_age_days >= 3.0:
            return 0.0
        base *= 0.25 if "(rest)" in comment_lower or "rest" in comment_lower else 0.55

    # Ongoing/multi-week ESPN prose wording detection (skipped for authoritative game-specific official NBA PDFs)
    is_ongoing_absence = (
        False if is_official_pdf else any(tok in comment_lower for tok in _NBA_ONGOING_ABSENCE_TOKENS)
    )

    # Game-based remaining-exposure scaling (when season GP sample >= 10 games):
    #   - Single continuous linear ramp season_exp on [0.15, 0.85] -> [0.0, 1.0] (no low-GP double-discount).
    #   - L10 exposure is exact whenever available: played every team game (gp >= team games) -> 1.0, or the
    #     ESPN gamelog count of the team's last-10 games the player played (l10_played / l10_games, >= 5 games).
    #     Early-season misses followed by a full L10 are therefore never mistaken for recent absences.
    #   - Fallback for ongoing/multi-week absences (no gamelog): L10 exposure from games missed vs. the player's
    #     own team games, so ESPN timestamp renewals (report_age_days -> 0) never inflate impact.
    #   - Fallback for acute/daily notes: l10_exp = min(season_exp, gp_ratio) (continuous up to 1.0 at gp_ratio = 1.0,
    #     no jump to 1.0 at 0.85), decayed if the report is >3d old.
    if gp_ratio is not None and games_denom is not None and gp_val is not None:
        if report_age_days is not None and report_age_days >= 45.0:
            return 0.0
        season_exp = min(
            1.0,
            max(0.0, (gp_ratio - NBA_INJURY_RAMP_LO) / (NBA_INJURY_RAMP_HI - NBA_INJURY_RAMP_LO)),
        )
        total_missed = max(0.0, games_denom - gp_val)
        if total_missed <= 0.0 and team_games_played is not None:
            l10_exp = 1.0
        elif l10_played is not None and l10_games is not None and l10_games >= 5:
            l10_exp = min(1.0, max(0.0, float(l10_played) / float(l10_games)))
        elif is_ongoing_absence:
            l10_exp = min(season_exp, max(0.0, 1.0 - total_missed / 10.0))
        else:
            l10_exp = min(season_exp, gp_ratio)
            if report_age_days is not None and report_age_days > 3.0:
                est_missed_from_age = max(0.0, (report_age_days - 1.0) / 2.1)
                capped_missed = min(total_missed, est_missed_from_age)
                l10_exp = min(l10_exp, max(0.0, 1.0 - capped_missed / 10.0))
        exposure = NBA_INJURY_SEASON_WEIGHT * season_exp + (1.0 - NBA_INJURY_SEASON_WEIGHT) * l10_exp
        base *= exposure
    else:
        # Early-season (<10 GP) or usage-unavailable fallback: preserve calendar-age decay guardrails
        if report_age_days is not None:
            if report_age_days >= 12.0 or (is_ongoing_absence and report_age_days >= 7.0):
                return 0.0
            if report_age_days > 3.0:
                base *= max(0.0, 1.0 - (report_age_days - 3.0) / 9.0)
            if is_ongoing_absence:
                base *= 0.45
        elif not is_recent or is_ongoing_absence:
            base *= 0.45

    return round(base, 2)


def _fetch_nhl_player_usage() -> dict[str, dict[str, float]]:
    """Fetch full current-season NHL skater points/TOI/GP via deterministic pagination (cloud-safe)."""
    from ingestors.stats_nhl import current_nhl_season_id

    season_id = current_nhl_season_id()
    # NHL REST API caps single requests at 100 rows; include playerId tie-breaker so ties never drop/duplicate across pages
    sort_param = "%5B%7B%22property%22:%22points%22,%22direction%22:%22DESC%22%7D,%7B%22property%22:%22playerId%22,%22direction%22:%22ASC%22%7D%5D"
    page_size = 100
    max_pages = 15
    lookup: dict[str, dict[str, float]] = {}
    unique_count = 0

    try:
        for page in range(max_pages):
            start = page * page_size
            url = (
                "https://api.nhle.com/stats/rest/en/skater/summary"
                f"?isAggregate=false&isGame=false&sort={sort_param}"
                f"&start={start}&limit={page_size}&cayenneExp=seasonId={season_id}%20and%20gameTypeId=2"
            )
            resp = cffi_requests.get(url, impersonate="chrome", timeout=15)
            resp.raise_for_status()
            payload = resp.json()
            data = payload.get("data") or []
            total = int(payload.get("total") or 0)
            if not data:
                break

            for row in data:
                name = str(row.get("skaterFullName") or "").strip()
                key = _normalize_player_key(name)
                if not key:
                    continue
                gp = float(row.get("gamesPlayed") or 0.0)
                pts = float(row.get("points") or 0.0)
                toi = float(row.get("timeOnIcePerGame") or 0.0) / 60.0  # minutes per game
                pos_code = str(row.get("positionCode") or "").upper()
                pos_group = "D" if pos_code == "D" else "F"
                entry = {
                    "ppg": (pts / gp) if gp > 0 else 0.0,
                    "toi_min": toi,
                    "gp": gp,
                }
                scoped_key = f"{key}|{pos_group}"
                if scoped_key not in lookup:
                    unique_count += 1
                lookup[scoped_key] = entry
                # Plain-name fallback keeps higher-usage skater on collisions (e.g. Elias Pettersson C vs D)
                prev = lookup.get(key)
                if prev is None or (gp * toi) > (prev["gp"] * prev["toi_min"]):
                    lookup[key] = entry

            if len(data) < page_size or (total > 0 and start + len(data) >= total):
                break

        logger.info("Loaded NHL skater usage metrics for %d skaters (%s).", unique_count, season_id)
        return lookup
    except Exception as exc:
        logger.warning("NHL player usage fetch failed (using positional fallback): %s", exc)
        return {}


def _load_nhl_team_goalies_lookup(
    db_path: Path | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Load team-scoped NHL goalies from nhl_team_goalies: {team: {name_key: {gp, is_starter, gsax_per_60}}}."""
    lookup: dict[str, dict[str, dict[str, float]]] = {}
    try:
        with db_session(db_path=db_path, read_only=True) as conn:
            rows = conn.execute(
                "SELECT team, goalie_name, is_starter, games_played, gsax_per_60 FROM nhl_team_goalies"
            ).fetchall()
        for row in rows:
            team = str(row["team"] or "").strip()
            g_key = _normalize_player_key(str(row["goalie_name"] or ""))
            if not team or not g_key:
                continue
            lookup.setdefault(team, {})[g_key] = {
                "gp": float(row["games_played"] or 0.0),
                "is_starter": float(row["is_starter"] or 0.0),
                "gsax_per_60": float(row["gsax_per_60"] or 0.0),
            }
    except Exception as exc:
        logger.debug("nhl_team_goalies lookup unavailable (using comment fallback): %s", exc)
    return lookup


def estimate_nhl_injury_impact(
    player_name: str,
    position: str,
    status: str,
    usage_lookup: dict[str, dict[str, float]],
    is_recent: bool,
    short_comment: str = "",
    report_age_days: float | None = None,
    league_games_played: float | None = None,
    goalie_lookup: dict[str, dict[str, float]] | None = None,
) -> float:
    """Estimate expected-goal impact of an NHL player injury (0.00 to 0.35 goals) with NBA-parity GP/age decay."""
    st = (status or "").strip()
    if st not in NHL_ACTIVE_STATUSES:
        return 0.0

    comment_lower = (short_comment or "").lower()
    if "probable" in comment_lower:
        return 0.02

    # Long-term IR (>14 days) is already priced into season xG/goals
    if st == "Injured Reserve" and not is_recent:
        return 0.0

    pos = (position or "").upper()
    is_out = (
        st in ("Out", "Doubtful", "Injured Reserve")
        or any(tok in comment_lower for tok in ("ruled out", "won't play", "will not play", "out for", "placed on ir", "ltir"))
    )

    gp_ratio: float | None = None
    is_fresh_goalie_starter = False
    if pos == "G":
        # Validate GP > 0 in nhl_team_goalies when populated (eliminates 0-GP trade/IR ghosts like Montembeault in DET)
        if goalie_lookup:
            g_stats = goalie_lookup.get(_normalize_player_key(player_name))
            if not g_stats or float(g_stats.get("gp", 0.0)) <= 0.0:
                return 0.0
            is_starter = float(g_stats.get("is_starter", 0.0)) >= 1.0
            if is_starter:
                base = 0.28 if is_out else 0.12
                is_fresh_goalie_starter = report_age_days is not None and report_age_days < 7.0
            else:
                base = 0.08 if is_out else 0.04
        else:
            # Fallback when nhl_team_goalies is unavailable (empty DB / minimal test)
            is_backup = any(tok in comment_lower for tok in ("backup", "no. 2", "third-string"))
            base = 0.08 if is_backup else (0.28 if is_out else 0.12)
    else:
        name_key = _normalize_player_key(player_name)
        pos_group = "D" if pos == "D" else "F"
        stats = usage_lookup.get(f"{name_key}|{pos_group}") or usage_lookup.get(name_key)

        # When usage_lookup is populated, GP=0 or absent skaters have not contributed to season xG/goals
        if usage_lookup:
            if not stats or float(stats.get("gp", 0.0)) <= 0.0:
                return 0.0

        if stats:
            ppg = float(stats["ppg"])
            toi = float(stats["toi_min"])
            gp = float(stats.get("gp", 0.0))

            gp_scale = 1.0
            if league_games_played is not None and league_games_played >= 10.0 and gp > 0.0:
                gp_ratio = gp / league_games_played
                if gp_ratio < 0.25:
                    return 0.0
                if gp_ratio < 0.50:
                    gp_scale = (gp_ratio - 0.25) / 0.25

            if toi < 12.5 and ppg < 0.30:
                base = 0.02 if is_out else 0.01
            else:
                # Top-line forward (~1.0+ PPG, 20 min) -> ~0.22-0.28g; top-pair D (23+ min) -> ~0.16-0.22g
                out_val = min(0.30, max(0.04, 0.18 * ppg + 0.006 * max(0.0, toi - 12.0)))
                if pos == "D":
                    out_val = min(0.24, max(out_val, 0.012 * max(0.0, toi - 14.0)))
                base = out_val if is_out else (out_val * 0.45)
            base *= gp_scale
        else:
            # Fallback only when usage_lookup itself is unavailable (API outage / minimal test)
            base = 0.04 if (is_out and is_recent) else 0.0

    is_ongoing = any(
        tok in comment_lower
        for tok in (
            "more weeks",
            "at least",
            "weeks",
            "week-to-week",
            "re-evaluated",
            "surgery",
            "months",
            "indefinitely",
            "remain out",
            "ltir",
        )
    )
    # Mirror NBA bc0d522 invariant: fresh multi-week injury to a regular (>=75% GP or starter goalie, <7d old) skips x0.45
    is_fresh_regular_injury = (
        is_fresh_goalie_starter
        or (
            gp_ratio is not None
            and gp_ratio >= 0.75
            and report_age_days is not None
            and report_age_days < 7.0
        )
    )
    if report_age_days is not None:
        if report_age_days >= 12.0 or (is_ongoing and report_age_days >= 7.0):
            return 0.0
        if report_age_days > 3.0:
            base *= max(0.0, 1.0 - (report_age_days - 3.0) / 9.0)
        if is_ongoing and not is_fresh_regular_injury:
            base *= 0.45
    elif not is_recent or is_ongoing:
        base *= 0.45

    return round(base, 3)


def _build_nba_injury_snapshot_row(
    *,
    snapshot_date_et: str,
    captured_at: str,
    team: str,
    player_name: str,
    athlete: dict[str, Any],
    position: str,
    status: str,
    short_comment: str,
    reported_raw: str,
    report_age_days: float | None,
    stats: dict[str, Any] | None,
    team_gp: float | None,
    league_gp: float | None,
    l10_played: int | None,
    l10_games: int | None,
    impact: float,
    source: str = "espn",
    report_time: str | None = None,
    reason: str | None = None,
    is_official_pdf: bool = False,
) -> dict[str, Any]:
    """Build one raw-input calibration snapshot row for an NBA injury (official PDF or ESPN, incl. impact == 0.0)."""
    comment_lower = (short_comment or "").lower()
    if is_official_pdf:
        explicit_comment_out = status in ("Out", "Doubtful")
        explicit_comment_questionable = status == "Questionable"
        is_probable = status == "Probable"
        is_ongoing_absence = False
    else:
        explicit_comment_out, explicit_comment_questionable = _nba_comment_status_flags(comment_lower)
        is_probable = status == "Probable" or ("probable" in comment_lower)
        is_ongoing_absence = any(tok in comment_lower for tok in _NBA_ONGOING_ABSENCE_TOKENS)

    in_usage = 1 if stats is not None else 0
    mins = float(stats["min"]) if (stats is not None and stats.get("min") is not None) else None
    pts = float(stats["pts"]) if (stats is not None and stats.get("pts") is not None) else None
    gmsc = float(stats["gmsc"]) if (stats is not None and stats.get("gmsc") is not None) else None
    off_share = nba_offensive_share(stats)
    player_gp = float(stats["gp"]) if (stats is not None and stats.get("gp") is not None) else None

    # Mirror estimate_nba_injury_impact's exact L10 exposure source branch
    l10_source: str | None = None
    if (
        status in NBA_ACTIVE_STATUSES
        and not is_probable
        and stats is not None
        and player_gp is not None
        and player_gp > 0.0
        and not (report_age_days is not None and report_age_days >= 45.0)
    ):
        games_denom = _nba_games_denominator(player_gp, league_gp, team_gp)
        if games_denom is not None:
            gp_ratio = min(1.0, player_gp / games_denom)
            if gp_ratio >= NBA_INJURY_RAMP_LO:
                total_missed = max(0.0, games_denom - player_gp)
                if total_missed <= 0.0 and team_gp is not None:
                    l10_source = "played_all"
                elif l10_played is not None and l10_games is not None and l10_games >= 5:
                    l10_source = "gamelog"
                else:
                    l10_source = "fallback"

    return {
        "snapshot_date_et": snapshot_date_et,
        "captured_at": captured_at,
        "team": team,
        "player_name": player_name,
        "source": source,
        "report_time": report_time,
        "reason": reason,
        "espn_athlete_id": _espn_athlete_id(athlete, stats),
        "position": position,
        "status": status,
        "short_comment": short_comment,
        "reported_at": reported_raw or None,
        "report_age_days": round(report_age_days, 4) if report_age_days is not None else None,
        "game_id": None,
        "commence_time": None,
        "min": mins,
        "pts": pts,
        "gmsc": gmsc,
        "off_share": round(off_share, 4) if off_share is not None else None,
        "player_gp": player_gp,
        "team_gp": float(team_gp) if team_gp is not None else None,
        "league_gp": float(league_gp) if league_gp is not None else None,
        "l10_played": int(l10_played) if l10_played is not None else None,
        "l10_games": int(l10_games) if l10_games is not None else None,
        "l10_source": l10_source,
        "explicit_out": 1 if explicit_comment_out else 0,
        "explicit_questionable": 1 if explicit_comment_questionable else 0,
        "is_ongoing_absence": 1 if is_ongoing_absence else 0,
        "in_usage": in_usage,
        "impact_points": round(float(impact), 2),
        "model_version": NBA_INJURY_MODEL_VERSION,
    }


def _upsert_nba_injury_snapshots(
    conn: Any,
    snapshot_rows: list[dict[str, Any]],
    ref_now: datetime,
    replace_team_dates: set[tuple[str, str]] | None = None,
) -> int:
    """
    Persist daily NBA injury snapshots with pre-tipoff freeze:
      - Enrich each row with the team's NBA game_id and commence_time on snapshot_date_et (NULL if off-day).
      - While commence_time > ref_now (or when the team has no game that ET day): UPSERT (and for
        authoritative official-PDF `(snapshot_date_et, team)` pairs in `replace_team_dates`, replace
        stale pre-tipoff rows so dropped players, ESPN-to-PDF spelling differences, and 0-injury
        submissions never leave ghost rows behind).
      - Once commence_time <= ref_now (tipoff reached): skip both delete & upsert so pre-tipoff rows
        stay frozen and post-game injury reports never leak into that game's pre-game OOS snapshot.
    """
    if not snapshot_rows and not replace_team_dates:
        return 0

    et_tz = ZoneInfo("America/New_York")
    today_et = ref_now.astimezone(et_tz).date()
    all_dates: list[date] = [today_et]
    for row in snapshot_rows:
        try:
            all_dates.append(date.fromisoformat(str(row["snapshot_date_et"])))
        except Exception:
            pass
    for sd, _tm in replace_team_dates or ():
        try:
            all_dates.append(date.fromisoformat(str(sd)))
        except Exception:
            pass
    win_start = (min(all_dates) - timedelta(days=1)).isoformat()
    win_end = (max(all_dates) + timedelta(days=2)).isoformat()

    game_rows = conn.execute(
        """
        SELECT game_id, home_team, away_team, commence_time
        FROM games
        WHERE sport = 'NBA' AND commence_time >= ? AND commence_time <= ?
        ORDER BY commence_time ASC
        """,
        (win_start, win_end),
    ).fetchall()

    # Map (et_date_str, team) -> (game_id, commence_time_str, commence_dt_utc)
    team_games_by_et_date: dict[tuple[str, str], tuple[str, str, datetime]] = {}
    for g in game_rows:
        raw_ct = str(g["commence_time"] or "")
        if not raw_ct:
            continue
        try:
            ct_dt = parse_utc(raw_ct)
        except Exception:
            continue
        g_et_str = ct_dt.astimezone(et_tz).date().isoformat()
        gid = str(g["game_id"])
        for t_col in ("home_team", "away_team"):
            t_name = str(g[t_col] or "")
            if not t_name:
                continue
            key = (g_et_str, t_name)
            prev = team_games_by_et_date.get(key)
            if prev is None or ct_dt < prev[2]:
                team_games_by_et_date[key] = (gid, raw_ct, ct_dt)

    if replace_team_dates:
        for snap_date, team in sorted(replace_team_dates):
            game_info = team_games_by_et_date.get((snap_date, team))
            if game_info is not None and game_info[2] <= ref_now:
                # Tipoff already reached for this team's ET game -> keep pre-tipoff snapshot frozen
                continue
            # Only the official-PDF rows are replaced; ESPN rows for the same team/day are kept in parallel
            conn.execute(
                "DELETE FROM nba_injury_snapshots WHERE snapshot_date_et = ? AND team = ? AND source = 'nba_pdf'",
                (snap_date, team),
            )

    rows_to_upsert: list[dict[str, Any]] = []
    for row in snapshot_rows:
        snap_date = str(row["snapshot_date_et"])
        game_info = team_games_by_et_date.get((snap_date, str(row["team"])))
        enriched = dict(row)
        enriched.setdefault("source", "espn")
        enriched.setdefault("report_time", None)
        enriched.setdefault("reason", None)
        if game_info is not None:
            gid, ctime_str, ctime_dt = game_info
            if ctime_dt <= ref_now:
                # Tipoff already reached for this team's ET game -> freeze pre-tipoff snapshot
                continue
            enriched["game_id"] = gid
            enriched["commence_time"] = ctime_str
        else:
            enriched["game_id"] = None
            enriched["commence_time"] = None
        rows_to_upsert.append(enriched)

    if not rows_to_upsert:
        return 0

    conn.executemany(
        """
        INSERT INTO nba_injury_snapshots (
            snapshot_date_et, captured_at, team, player_name, source, report_time, reason, espn_athlete_id,
            position, status, short_comment, reported_at, report_age_days,
            game_id, commence_time, min, pts, gmsc, off_share, player_gp, team_gp, league_gp,
            l10_played, l10_games, l10_source, explicit_out, explicit_questionable,
            is_ongoing_absence, in_usage, impact_points, model_version
        ) VALUES (
            :snapshot_date_et, :captured_at, :team, :player_name, :source, :report_time, :reason, :espn_athlete_id,
            :position, :status, :short_comment, :reported_at, :report_age_days,
            :game_id, :commence_time, :min, :pts, :gmsc, :off_share, :player_gp, :team_gp, :league_gp,
            :l10_played, :l10_games, :l10_source, :explicit_out, :explicit_questionable,
            :is_ongoing_absence, :in_usage, :impact_points, :model_version
        )
        ON CONFLICT(snapshot_date_et, team, player_name, source) DO UPDATE SET
            captured_at = excluded.captured_at,
            source = excluded.source,
            report_time = excluded.report_time,
            reason = excluded.reason,
            espn_athlete_id = excluded.espn_athlete_id,
            position = excluded.position,
            status = excluded.status,
            short_comment = excluded.short_comment,
            reported_at = excluded.reported_at,
            report_age_days = excluded.report_age_days,
            game_id = excluded.game_id,
            commence_time = excluded.commence_time,
            min = excluded.min,
            pts = excluded.pts,
            gmsc = excluded.gmsc,
            off_share = excluded.off_share,
            player_gp = excluded.player_gp,
            team_gp = excluded.team_gp,
            league_gp = excluded.league_gp,
            l10_played = excluded.l10_played,
            l10_games = excluded.l10_games,
            l10_source = excluded.l10_source,
            explicit_out = excluded.explicit_out,
            explicit_questionable = excluded.explicit_questionable,
            is_ongoing_absence = excluded.is_ongoing_absence,
            in_usage = excluded.in_usage,
            impact_points = excluded.impact_points,
            model_version = excluded.model_version
        """,
        rows_to_upsert,
    )
    return len(rows_to_upsert)


def parse_espn_injuries(
    sport: str,
    payload: dict[str, Any],
    usage_lookup: dict[str, dict[str, float]] | None = None,
    now: datetime | None = None,
    goalie_lookup: dict[str, dict[str, dict[str, float]]] | None = None,
    nfl_qb_usage: dict[str, dict[str, Any]] | None = None,
    nba_l10_presence: dict[str, tuple[int, int]] | None = None,
    snapshot_sink: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """
    Parse ESPN injuries payload into normalized player injury records and per-team summary:
      team_summary[team] = {"injury_flag": 0|1, "impact_points": float, "key_count": int}
    """
    sport_upper = sport.upper()
    ref_now = now or datetime.now(timezone.utc)
    now_iso = ref_now.isoformat()
    recent_cutoff = ref_now - timedelta(days=14 if sport_upper in ("NFL", "NHL") else 7)
    usage = usage_lookup or {}

    # Derive current NBA/NHL season team games played (90th pct GP across populated league usage table)
    league_games_played: float | None = None
    if sport_upper in ("NBA", "NHL"):
        # For NHL composite keys ("name|pos"), deduplicate by sampling scoped entries when present
        scoped_vals = [v for k, v in usage.items() if "|" in k]
        gp_source = scoped_vals if (sport_upper == "NHL" and scoped_vals) else list(usage.values())
        if len(gp_source) >= 50:
            gps = sorted(float(v.get("gp", 0.0)) for v in gp_source if float(v.get("gp", 0.0)) > 0.0)
            if gps:
                league_games_played = gps[int(0.90 * (len(gps) - 1))]

    nba_team_gp = _nba_team_games_played(usage) if sport_upper == "NBA" else {}
    l10_presence = nba_l10_presence or {}

    records: list[dict[str, Any]] = []
    team_totals: dict[str, dict[str, Any]] = {}

    for team_entry in payload.get("injuries", []):
        raw_team = str(team_entry.get("displayName", ""))
        team = normalize_team_name(sport_upper, raw_team)
        if not team:
            continue

        team_impact = 0.0
        key_count = 0
        qb_flagged = False
        best_qb_impact = 0.0
        best_qb_record_idx: int | None = None
        today_et = ref_now.astimezone(ZoneInfo("America/New_York")).date()

        for inj in team_entry.get("injuries", []):
            status = str(inj.get("status", "")).strip()
            if sport_upper == "NFL":
                valid_statuses = NFL_ACTIVE_STATUSES
            elif sport_upper == "NHL":
                valid_statuses = NHL_ACTIVE_STATUSES
            else:
                valid_statuses = NBA_ACTIVE_STATUSES
            if status not in valid_statuses:
                continue

            athlete = inj.get("athlete") or {}
            player_name = str(athlete.get("displayName") or "").strip()
            if not player_name:
                continue
            position = str((athlete.get("position") or {}).get("abbreviation") or "")
            details = inj.get("details") or {}
            injury_type = str(details.get("type") or details.get("detail") or "")
            short_comment = str(inj.get("shortComment") or "").strip()
            reported_raw = str(inj.get("date") or "")

            is_recent = True
            report_age_days: float | None = None
            if reported_raw:
                try:
                    rep_dt = parse_utc(reported_raw)
                    is_recent = rep_dt >= recent_cutoff
                    report_age_days = max(0.0, (ref_now - rep_dt).total_seconds() / 86400.0)
                except Exception:
                    is_recent = True

            if sport_upper == "NFL":
                team_qbs = nfl_qb_usage.get(team) if nfl_qb_usage else None
                impact = estimate_nfl_injury_impact(
                    position,
                    status,
                    short_comment,
                    is_recent,
                    injury_type=injury_type,
                    player_name=player_name,
                    report_age_days=report_age_days,
                    team_qb_usage=team_qbs,
                )
                if position.upper() == "QB" and impact >= 1.0:
                    qb_flagged = True
                    # Never double-count 2 injured QBs regardless of ESPN array order (keep max QB + 0.25 backup)
                    if impact <= best_qb_impact:
                        impact = 0.25
                    else:
                        if best_qb_record_idx is not None:
                            prev_imp = float(records[best_qb_record_idx]["impact_points"])
                            team_impact -= prev_imp - 0.25
                            records[best_qb_record_idx]["impact_points"] = 0.25
                            if prev_imp >= 0.55:
                                key_count = max(0, key_count - 1)
                        best_qb_impact = impact
                        best_qb_record_idx = len(records)
            elif sport_upper == "NHL":
                team_goalies = goalie_lookup.get(team) if goalie_lookup else None
                impact = estimate_nhl_injury_impact(
                    player_name,
                    position,
                    status,
                    usage,
                    is_recent,
                    short_comment=short_comment,
                    report_age_days=report_age_days,
                    league_games_played=league_games_played,
                    goalie_lookup=team_goalies,
                )
            else:
                pkey = _normalize_player_key(player_name)
                l10_played, l10_games = l10_presence.get(f"{team}|{pkey}", (None, None))
                team_gp_val = nba_team_gp.get(team)
                impact = estimate_nba_injury_impact(
                    player_name,
                    status,
                    usage,
                    is_recent,
                    short_comment=short_comment,
                    today_et=today_et,
                    report_age_days=report_age_days,
                    league_games_played=league_games_played,
                    team_games_played=team_gp_val,
                    l10_played=l10_played,
                    l10_games=l10_games,
                )
                if snapshot_sink is not None:
                    snapshot_sink.append(
                        _build_nba_injury_snapshot_row(
                            snapshot_date_et=today_et.isoformat(),
                            captured_at=now_iso,
                            team=team,
                            player_name=player_name,
                            athlete=athlete,
                            position=position,
                            status=status,
                            short_comment=short_comment,
                            reported_raw=reported_raw,
                            report_age_days=report_age_days,
                            stats=usage.get(pkey),
                            team_gp=team_gp_val,
                            league_gp=league_games_played,
                            l10_played=l10_played,
                            l10_games=l10_games,
                            impact=impact,
                            source="espn",
                            report_time=None,
                            reason=injury_type or None,
                            is_official_pdf=False,
                        )
                    )

            if impact <= 0.0:
                continue

            team_impact += impact
            key_thresh = 0.14 if sport_upper == "NHL" else 0.55
            if impact >= key_thresh:
                key_count += 1

            impact_decimals = 3 if sport_upper == "NHL" else 2
            records.append(
                {
                    "sport": sport_upper,
                    "team": team,
                    "player_name": player_name,
                    "position": position,
                    "status": status,
                    "injury_type": injury_type,
                    "short_comment": short_comment[:240],
                    "reported_at": reported_raw or now_iso,
                    "impact_points": round(impact, impact_decimals),
                    "impact_def": None,
                    "off_share": (
                        nba_offensive_share(usage.get(_normalize_player_key(player_name)))
                        if sport_upper == "NBA"
                        else None
                    ),
                    "is_recent": 1 if is_recent else 0,
                    "updated_at": now_iso,
                }
            )

        if sport_upper == "NFL":
            cap = MAX_NFL_TEAM_INJURY_IMPACT
            flag_thresh = 1.5
        elif sport_upper == "NHL":
            cap = MAX_NHL_TEAM_INJURY_IMPACT
            flag_thresh = 0.22
        else:
            cap = MAX_NBA_TEAM_INJURY_IMPACT
            flag_thresh = 1.5
        capped_impact = round(min(team_impact, cap), 3 if sport_upper == "NHL" else 2)
        flag = 1 if (capped_impact >= flag_thresh or qb_flagged or key_count >= 2) else 0
        team_totals[team] = {
            "injury_flag": flag,
            "impact_points": capped_impact,
            "key_count": key_count,
        }

    if sport_upper == "NBA":
        _fill_nba_injury_def(records)
    return records, team_totals


def _nba_team_log_impacts(
    team_summary: dict[str, dict[str, Any]], records: list[dict[str, Any]]
) -> dict[str, tuple[float, int]]:
    """{team: (capped team impact_points, n players with impact > 0)} for one injury source."""
    counts: dict[str, int] = defaultdict(int)
    for rec in records:
        if float(rec.get("impact_points") or 0.0) > 0.0:
            counts[str(rec["team"])] += 1
    out = {tm: (round(float(info.get("impact_points") or 0.0), 2), int(counts.get(tm, 0))) for tm, info in team_summary.items()}
    for tm, n in counts.items():
        out.setdefault(tm, (0.0, n))
    return out


def _log_nba_injury_team_impacts(
    conn: Any,
    source_impacts: dict[str, dict[str, tuple[float, int]]],
    ref_now: datetime,
    report_time_by_source: dict[str, str | None] | None = None,
    horizon_hours: float = 48.0,
) -> int:
    """
    Append-on-change log of each source's capped team impact for the team's NEXT NBA game (commence_time > ref_now,
    within `horizon_hours`), into `nba_injury_team_log`. ESPN covers every team (a team absent from the ESPN feed has
    0.0); the official PDF covers only its submitted teams. A row is written only when (impact, n_players) differs from
    the latest logged row for (game_id, team, source), so the table stays small. Post-tipoff states are never logged.
    """
    rows = conn.execute(
        """
        SELECT game_id, home_team, away_team, commence_time FROM games
        WHERE sport = 'NBA' AND status = 'scheduled'
        """
    ).fetchall()
    next_game: dict[str, tuple[str, str, datetime]] = {}
    for r in rows:
        try:
            ct = datetime.fromisoformat(str(r["commence_time"]).replace("Z", "+00:00"))
        except Exception:
            continue
        if ct.tzinfo is None:
            ct = ct.replace(tzinfo=timezone.utc)
        if ct <= ref_now or (ct - ref_now).total_seconds() > horizon_hours * 3600.0:
            continue
        for tm in (str(r["home_team"]), str(r["away_team"])):
            prev = next_game.get(tm)
            if prev is None or ct < prev[2]:
                next_game[tm] = (str(r["game_id"]), str(r["commence_time"]), ct)

    now_iso = ref_now.isoformat()
    report_times = report_time_by_source or {}
    written = 0
    for source, impacts in sorted(source_impacts.items()):
        teams = set(next_game) if source == "espn" else set(impacts) & set(next_game)
        for tm in sorted(teams):
            gid, ctime, _ct = next_game[tm]
            impact, n_players = impacts.get(tm, (0.0, 0))
            last = conn.execute(
                """
                SELECT impact_points, n_players FROM nba_injury_team_log
                WHERE game_id = ? AND team = ? AND source = ?
                ORDER BY captured_at DESC, id DESC LIMIT 1
                """,
                (gid, tm, source),
            ).fetchone()
            if last is not None and abs(float(last["impact_points"]) - float(impact)) < 1e-9 and int(last["n_players"]) == int(n_players):
                continue
            conn.execute(
                """
                INSERT OR IGNORE INTO nba_injury_team_log (
                    game_id, team, source, captured_at, commence_time, impact_points, n_players, report_time, model_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (gid, tm, source, now_iso, ctime, float(impact), int(n_players), report_times.get(source), NBA_INJURY_MODEL_VERSION),
            )
            written += 1
    return written


def parse_nba_official_injuries(
    report: Any,
    usage_lookup: dict[str, dict[str, Any]] | None = None,
    now: datetime | None = None,
    nba_l10_presence: dict[str, tuple[int, int]] | None = None,
    snapshot_sink: list[dict[str, Any]] | None = None,
    replace_team_dates_sink: set[tuple[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], set[str]]:
    """
    Parse an official NBA Injury Report PDF (`NbaOfficialInjuryReport`) into:
      - `records`: active NBA `team_injuries` rows (impact_points > 0, with v4 `impact_def` populated)
      - `team_totals`: per-team summary for every submitted team (including 0.0 when all players are Available)
      - `covered_teams`: set of canonical team names authoritatively covered by this official PDF
        (teams marked `NOT YET SUBMITTED` are excluded so ESPN fallback can cover them).
    """
    from ingestors.nba_injury_pdf import select_upcoming_team_games

    ref_now = now or datetime.now(timezone.utc)
    now_iso = ref_now.isoformat()
    today_et = ref_now.astimezone(ZoneInfo("America/New_York")).date()
    usage = usage_lookup or {}

    league_games_played: float | None = None
    if len(usage) >= 50:
        gps = sorted(float(v.get("gp", 0.0)) for v in usage.values() if float(v.get("gp", 0.0)) > 0.0)
        if gps:
            league_games_played = gps[int(0.90 * (len(gps) - 1))]

    nba_team_gp = _nba_team_games_played(usage)
    l10_presence = nba_l10_presence or {}
    report_ts_utc: datetime = report.report_time_utc
    report_ts_iso = report_ts_utc.isoformat()
    report_age_days = max(0.0, (ref_now - report_ts_utc).total_seconds() / 86400.0)

    selected_entries, submitted_teams, _nys_teams, chosen_dates = select_upcoming_team_games(report, ref_now)

    records: list[dict[str, Any]] = []
    team_totals: dict[str, dict[str, Any]] = {}

    for team in sorted(submitted_teams):
        if replace_team_dates_sink is not None:
            replace_team_dates_sink.add((chosen_dates.get(team) or today_et.isoformat(), team))
        team_impact = 0.0
        key_count = 0
        team_gp_val = nba_team_gp.get(team)

        for entry in selected_entries.get(team, []):
            pkey = entry.player_key
            stats = usage.get(pkey)
            l10_played, l10_games = l10_presence.get(f"{team}|{pkey}", (None, None))

            impact = estimate_nba_injury_impact(
                entry.player_name,
                entry.status,
                usage,
                is_recent=True,
                short_comment=entry.reason,
                today_et=today_et,
                report_age_days=report_age_days,
                league_games_played=league_games_played,
                team_games_played=team_gp_val,
                l10_played=l10_played,
                l10_games=l10_games,
                is_official_pdf=True,
            )

            if snapshot_sink is not None:
                snapshot_sink.append(
                    _build_nba_injury_snapshot_row(
                        snapshot_date_et=entry.game_date or today_et.isoformat(),
                        captured_at=now_iso,
                        team=team,
                        player_name=entry.player_name,
                        athlete={},
                        position="",
                        status=entry.status,
                        short_comment=entry.reason,
                        reported_raw=report_ts_iso,
                        report_age_days=report_age_days,
                        stats=stats,
                        team_gp=team_gp_val,
                        league_gp=league_games_played,
                        l10_played=l10_played,
                        l10_games=l10_games,
                        impact=impact,
                        source="nba_pdf",
                        report_time=report_ts_iso,
                        reason=entry.reason or None,
                        is_official_pdf=True,
                    )
                )

            if impact <= 0.0:
                continue

            team_impact += impact
            if impact >= 0.55:
                key_count += 1

            records.append(
                {
                    "sport": "NBA",
                    "team": team,
                    "player_name": entry.player_name,
                    "position": "",
                    "status": entry.status,
                    "injury_type": entry.reason_category or "Injury/Illness",
                    "short_comment": (entry.reason or "")[:240],
                    "reported_at": report_ts_iso,
                    "impact_points": round(impact, 2),
                    "impact_def": None,
                    "off_share": nba_offensive_share(stats),
                    "is_recent": 1,
                    "updated_at": now_iso,
                }
            )

        capped_impact = round(min(team_impact, MAX_NBA_TEAM_INJURY_IMPACT), 2)
        flag = 1 if (capped_impact >= 1.5 or key_count >= 2) else 0
        team_totals[team] = {
            "injury_flag": flag,
            "impact_points": capped_impact,
            "key_count": key_count,
        }

    _fill_nba_injury_def(records)
    return records, team_totals, set(submitted_teams)


def ingest_injuries(
    sport: str | None = None,
    db_path: Path | None = None,
    now: datetime | None = None,
) -> dict[str, int]:
    """Fetch live NFL, NBA, and/or NHL injury reports, store in team_injuries, and update team_stats.injury_flag."""
    sports = [sport.upper()] if sport else ["NFL", "NBA", "NHL"]
    results: dict[str, int] = {}

    for sp in sports:
        url = ESPN_INJURY_URLS.get(sp)
        if not url:
            continue

        ref_now = now or datetime.now(timezone.utc)
        official_nba_report = None
        if sp == "NBA":
            try:
                from ingestors.nba_injury_pdf import fetch_latest_nba_injury_pdf_before

                official_nba_report = fetch_latest_nba_injury_pdf_before(
                    ref_now, http_get=cffi_requests.get
                )
            except Exception as exc:
                logger.warning("Official NBA injury PDF fetch failed (falling back to ESPN): %s", exc)
                official_nba_report = None

        payload: dict[str, Any] | None = None
        try:
            resp = cffi_requests.get(url, impersonate="chrome", timeout=20)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            if sp == "NBA" and official_nba_report is not None:
                logger.warning(
                    "ESPN NBA injury feed unavailable (%s); using official NBA PDF only (report_time=%s).",
                    exc,
                    official_nba_report.report_time_utc.isoformat(),
                )
            else:
                logger.error("Failed to fetch %s injury feed (%s): %s", sp, url, exc)
                results[sp] = 0
                continue

        goalie_lookup: dict[str, dict[str, dict[str, float]]] | None = None
        nfl_qb_usage: dict[str, dict[str, Any]] | None = None
        nba_l10_presence: dict[str, tuple[int, int]] | None = None
        nba_snapshots: list[dict[str, Any]] | None = [] if sp == "NBA" else None
        pdf_replace_team_dates: set[tuple[str, str]] = set()
        # Teams whose team_injuries rows this run is authoritative for. None = every team of the sport (the feed
        # answered); a set = only these teams (ESPN down, official NBA PDF only): every other team keeps its last
        # known rows and injury_flag instead of being wiped to 0.0 by a feed outage.
        replace_teams: set[str] | None = None
        team_log_sources: dict[str, dict[str, tuple[float, int]]] = {}
        team_log_report_time: dict[str, str | None] = {}
        if sp == "NBA":
            usage_lookup = _fetch_nba_player_usage()
            if usage_lookup:
                try:
                    nba_l10_presence = _prefetch_nba_l10_presence(
                        payload,
                        usage_lookup,
                        _load_nba_team_last10_dates(db_path=db_path),
                        official_report=official_nba_report,
                        ref_now=ref_now,
                    )
                except Exception as exc:
                    logger.warning("NBA L10 injury presence prefetch failed (using fallback exposure): %s", exc)
                    nba_l10_presence = None
        elif sp == "NHL":
            usage_lookup = _fetch_nhl_player_usage()
            goalie_lookup = _load_nhl_team_goalies_lookup(db_path=db_path)
        else:
            usage_lookup = {}
            nfl_qb_usage = _fetch_nfl_qb_usage()

        if sp == "NBA" and official_nba_report is not None:
            pdf_records, pdf_summary, pdf_covered = parse_nba_official_injuries(
                official_nba_report,
                usage_lookup=usage_lookup,
                now=ref_now,
                nba_l10_presence=nba_l10_presence,
                snapshot_sink=nba_snapshots,
                replace_team_dates_sink=pdf_replace_team_dates,
            )
            records = list(pdf_records)
            team_summary = dict(pdf_summary)
            if payload is not None:
                espn_snaps: list[dict[str, Any]] = []
                espn_records, espn_summary = parse_espn_injuries(
                    "NBA",
                    payload,
                    usage_lookup=usage_lookup,
                    now=ref_now,
                    nba_l10_presence=nba_l10_presence,
                    snapshot_sink=espn_snaps,
                )
                # Official NBA PDF is authoritative for every submitted team (incl. Available clearances);
                # ESPN fills only teams NOT YET SUBMITTED or not on the current official PDF slate.
                for rec in espn_records:
                    if rec["team"] not in pdf_covered:
                        records.append(rec)
                for tm, info in espn_summary.items():
                    if tm not in pdf_covered:
                        team_summary[tm] = info
                if nba_snapshots is not None:
                    # ESPN snapshots are persisted for EVERY team (source='espn'), in parallel with the official PDF
                    # rows, so PDF vs ESPN can be measured forward (scripts/eval_nba_injury_source_forward.py).
                    nba_snapshots.extend(espn_snaps)
                _fill_nba_injury_def(records)
                team_log_sources["espn"] = _nba_team_log_impacts(espn_summary, espn_records)
            else:
                replace_teams = set(pdf_covered) | set(pdf_summary)
            team_log_sources["nba_pdf"] = _nba_team_log_impacts(pdf_summary, pdf_records)
            team_log_report_time["nba_pdf"] = official_nba_report.report_time_utc.isoformat()
        else:
            records, team_summary = parse_espn_injuries(
                sp,
                payload or {},
                usage_lookup=usage_lookup,
                now=ref_now,
                goalie_lookup=goalie_lookup,
                nfl_qb_usage=nfl_qb_usage,
                nba_l10_presence=nba_l10_presence,
                snapshot_sink=nba_snapshots,
            )
            if sp == "NBA" and payload is not None:
                team_log_sources["espn"] = _nba_team_log_impacts(team_summary, records)

        with db_session(db_path=db_path) as conn:
            if replace_teams is None:
                conn.execute("DELETE FROM team_injuries WHERE sport = ?", (sp,))
            else:
                conn.executemany(
                    "DELETE FROM team_injuries WHERE sport = ? AND team = ?",
                    [(sp, tm) for tm in sorted(replace_teams)],
                )
            if records:
                conn.executemany(
                    """
                    INSERT INTO team_injuries (
                        sport, team, player_name, position, status,
                        injury_type, short_comment, reported_at,
                        impact_points, impact_def, is_recent, updated_at
                    ) VALUES (
                        :sport, :team, :player_name, :position, :status,
                        :injury_type, :short_comment, :reported_at,
                        :impact_points, :impact_def, :is_recent, :updated_at
                    )
                    """,
                    records,
                )

            # Reset injury_flag on the latest team_stats row of every team this run covers (a healthy team is absent
            # from team_summary and must drop a stale 1), then apply fresh flags
            if replace_teams is None:
                stale_flag_teams = [
                    r["team"]
                    for r in conn.execute(
                        "SELECT DISTINCT team FROM team_stats WHERE sport = ? AND injury_flag = 1", (sp,)
                    ).fetchall()
                ]
            else:
                stale_flag_teams = sorted(replace_teams)
            for team_name in stale_flag_teams:
                if team_name in team_summary:
                    continue
                latest = conn.execute(
                    """
                    SELECT id FROM team_stats
                    WHERE sport = ? AND team = ?
                    ORDER BY updated_at DESC, id DESC
                    LIMIT 1
                    """,
                    (sp, team_name),
                ).fetchone()
                if latest:
                    conn.execute("UPDATE team_stats SET injury_flag = 0 WHERE id = ?", (latest["id"],))
            for team_name, info in team_summary.items():
                latest = conn.execute(
                    """
                    SELECT id FROM team_stats
                    WHERE sport = ? AND team = ?
                    ORDER BY updated_at DESC, id DESC
                    LIMIT 1
                    """,
                    (sp, team_name),
                ).fetchone()
                if latest:
                    conn.execute(
                        "UPDATE team_stats SET injury_flag = ? WHERE id = ?",
                        (info["injury_flag"], latest["id"]),
                    )

            # Persist raw NBA injury calibration snapshots in the same transaction; isolated via SAVEPOINT
            if sp == "NBA" and (nba_snapshots or pdf_replace_team_dates):
                conn.execute("SAVEPOINT nba_injury_snapshots_sp")
                try:
                    snap_written = _upsert_nba_injury_snapshots(
                        conn,
                        nba_snapshots or [],
                        ref_now,
                        replace_team_dates=pdf_replace_team_dates or None,
                    )
                    conn.execute("RELEASE SAVEPOINT nba_injury_snapshots_sp")
                    logger.info(
                        "Persisted %d/%d NBA injury snapshots for %s ET.",
                        snap_written,
                        len(nba_snapshots or []),
                        ref_now.astimezone(ZoneInfo("America/New_York")).date().isoformat(),
                    )
                except Exception as exc:
                    try:
                        conn.execute("ROLLBACK TO SAVEPOINT nba_injury_snapshots_sp")
                        conn.execute("RELEASE SAVEPOINT nba_injury_snapshots_sp")
                    except Exception:
                        pass
                    logger.warning("Failed to persist NBA injury snapshots (team_injuries preserved): %s", exc)

            # Per-source team impact change log (official PDF vs ESPN), isolated via SAVEPOINT
            if sp == "NBA" and team_log_sources:
                conn.execute("SAVEPOINT nba_injury_team_log_sp")
                try:
                    n_logged = _log_nba_injury_team_impacts(conn, team_log_sources, ref_now, team_log_report_time)
                    conn.execute("RELEASE SAVEPOINT nba_injury_team_log_sp")
                    logger.info("Logged %d NBA injury team-impact changes (%s).", n_logged, ", ".join(sorted(team_log_sources)))
                except Exception as exc:
                    try:
                        conn.execute("ROLLBACK TO SAVEPOINT nba_injury_team_log_sp")
                        conn.execute("RELEASE SAVEPOINT nba_injury_team_log_sp")
                    except Exception:
                        pass
                    logger.warning("Failed to log NBA injury team impacts (team_injuries preserved): %s", exc)

        flagged_teams = sum(1 for v in team_summary.values() if v["injury_flag"] == 1)
        logger.info(
            "Ingested %d %s active injury entries across %d teams (%d teams flagged with injury_flag=1).",
            len(records),
            sp,
            len(team_summary),
            flagged_teams,
        )
        results[sp] = len(records)

    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    out = ingest_injuries()
    print(f"Injuries ingested: {out}")
