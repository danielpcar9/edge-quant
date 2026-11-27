"""NBA daily batch stats ingestor using nba_api (Net Rating, Pace, Rest Days / B2B)."""

from __future__ import annotations

import logging
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from config.settings import settings
from db.database import db_session
from engine.ridge_ratings import solve_nba_bayesian_net_rating
from ingestors.team_names import normalize_team_name

logger = logging.getLogger(__name__)


def current_nba_season_str(now: datetime | None = None) -> str:
    """Return NBA season string formatted as 'YYYY-YY' (e.g., '2026-27')."""
    dt = now or datetime.now(timezone.utc)
    start_year = dt.year if dt.month >= 10 else dt.year - 1
    end_short = str(start_year + 1)[-2:]
    return f"{start_year}-{end_short}"


def compute_rest_days_from_gamelog(
    gamelog_df: pd.DataFrame,
    reference_date: date | None = None,
) -> dict[str, int]:
    """Compute rest_days for each NBA team relative to reference_date (ET gameday; 0 = Back-to-Back)."""
    ref = reference_date or datetime.now(ZoneInfo("America/New_York")).date()
    if gamelog_df is None or gamelog_df.empty:
        return {}

    df = gamelog_df.copy()
    date_col = "GAME_DATE" if "GAME_DATE" in df.columns else None
    team_col = "TEAM_NAME" if "TEAM_NAME" in df.columns else ("TEAM_ABBREVIATION" if "TEAM_ABBREVIATION" in df.columns else None)
    if not date_col or not team_col:
        return {}

    df["_dt"] = pd.to_datetime(df[date_col], errors="coerce").dt.date
    df = df[df["_dt"].notna() & (df["_dt"] < ref)]
    if df.empty:
        return {}

    latest_by_team = df.groupby(team_col)["_dt"].max()
    rest_map: dict[str, int] = {}
    for team_raw, last_played in latest_by_team.items():
        # Played yesterday => delta=1 => 0 rest days (Back-to-Back)
        days_between = (ref - last_played).days - 1
        canonical = normalize_team_name("NBA", str(team_raw))
        rest_map[canonical] = max(0, min(days_between, 7))
    return rest_map


def blend_nba_stats(
    season_df: pd.DataFrame,
    recent_df: pd.DataFrame | None = None,
    rest_map: dict[str, int] | None = None,
    sos_net_map: dict[str, float] | None = None,
    recent_weight: float = settings.nba_recent_weight,
    season_weight: float = settings.nba_season_weight,
) -> list[dict[str, Any]]:
    """Blend full-season, last-10, and opponent-adjusted Bayesian Ridge NBA stats."""
    if season_df is None or season_df.empty:
        return []

    recent_lookup: dict[str, pd.Series] = {}
    if recent_df is not None and not recent_df.empty:
        for _, r in recent_df.iterrows():
            canonical = normalize_team_name("NBA", str(r["TEAM_NAME"]))
            recent_lookup[canonical] = r

    now_iso = datetime.now(timezone.utc).isoformat()
    rest_lookup = rest_map or {}
    sos_lookup = {normalize_team_name("NBA", k): v for k, v in (sos_net_map or {}).items()}
    records: list[dict[str, Any]] = []

    for _, row in season_df.iterrows():
        team = normalize_team_name("NBA", str(row["TEAM_NAME"]))
        s_off = float(row["OFF_RATING"])
        s_def = float(row["DEF_RATING"])
        s_net = float(row.get("NET_RATING", s_off - s_def))
        s_pace = float(row["PACE"])

        rec = recent_lookup.get(team)
        if rec is not None:
            off_rtg = recent_weight * float(rec["OFF_RATING"]) + season_weight * s_off
            def_rtg = recent_weight * float(rec["DEF_RATING"]) + season_weight * s_def
            net_rtg = recent_weight * float(rec.get("NET_RATING", float(rec["OFF_RATING"]) - float(rec["DEF_RATING"]))) + season_weight * s_net
            pace = recent_weight * float(rec["PACE"]) + season_weight * s_pace
        else:
            off_rtg, def_rtg, net_rtg, pace = s_off, s_def, s_net, s_pace

        # Apply Opponent-Adjusted Bayesian Ridge SOS correction (60% SOS Ridge + 40% raw blended NetRtg)
        if team in sos_lookup:
            adj_net = 0.60 * sos_lookup[team] + 0.40 * net_rtg
            delta = adj_net - net_rtg
            off_rtg += delta * 0.5
            def_rtg -= delta * 0.5
            net_rtg = adj_net

        records.append(
            {
                "sport": "NBA",
                "team": team,
                "updated_at": now_iso,
                "off_metric": round(off_rtg, 2),
                "def_metric": round(def_rtg, 2),
                "net_metric": round(net_rtg, 2),
                "pace_or_tempo": round(pace, 2),
                "rest_days": rest_lookup.get(team, 1),
                "injury_flag": 0,
                "success_rate": None,
            }
        )

    return records


def ingest_nba_stats(season: str | None = None, db_path: Path | None = None) -> int:
    """Download NBA LeagueDashTeamStats (season + last 10) and rest days via nba_api."""
    from nba_api.stats.endpoints import LeagueDashTeamStats, LeagueGameFinder

    target_season = season or current_nba_season_str()
    season_df = None
    recent_df = None
    first_half_df = None
    rest_map: dict[str, int] = {}

    try:
        logger.info("Fetching NBA full-season Advanced stats for %s...", target_season)
        season_ep = LeagueDashTeamStats(
            season=target_season,
            measure_type_detailed_defense="Advanced",
            timeout=30,
        )
        season_df = season_ep.get_data_frames()[0]

        time.sleep(0.75)  # Polite pacing for stats.nba.com
        logger.info("Fetching NBA last-%d-games Advanced stats...", settings.nba_recent_games)
        recent_ep = LeagueDashTeamStats(
            season=target_season,
            measure_type_detailed_defense="Advanced",
            last_n_games=settings.nba_recent_games,
            timeout=30,
        )
        recent_df = recent_ep.get_data_frames()[0]

        try:
            time.sleep(0.75)
            logger.info("Fetching NBA First Half Advanced stats for %s...", target_season)
            fh_ep = LeagueDashTeamStats(
                season=target_season,
                measure_type_detailed_defense="Advanced",
                game_segment_nullable="First Half",
                timeout=30,
            )
            first_half_df = fh_ep.get_data_frames()[0]
        except Exception as fh_exc:
            logger.warning("NBA First Half stats fetch skipped (falling back to full-game scaling): %s", fh_exc)

        time.sleep(0.75)
        logger.info("Fetching NBA recent game dates for B2B/rest calculation...")
        finder = LeagueGameFinder(
            season_nullable=target_season,
            season_type_nullable="Regular Season",
            league_id_nullable="00",
            timeout=30,
        )
        gamelog_df = finder.get_data_frames()[0]
        rest_map = compute_rest_days_from_gamelog(gamelog_df)
        sos_net_map = solve_nba_bayesian_net_rating(gamelog_df, alpha=1.5)
        logger.info("Computed opponent-adjusted Bayesian Ridge Net Ratings for %d NBA teams.", len(sos_net_map))
    except Exception as exc:
        logger.error("NBA stats ingestion error for %s: %s", target_season, exc)
        if season_df is None or season_df.empty:
            return 0
        sos_net_map = {}

    records = blend_nba_stats(season_df, recent_df=recent_df, rest_map=rest_map, sos_net_map=sos_net_map)
    if not records:
        return 0

    # Cross-check local SQLite games table so teams that just played yesterday ET are immediately flagged B2B (rest_days=0)
    et_tz = ZoneInfo("America/New_York")
    et_today = datetime.now(et_tz).date()
    et_yesterday = et_today.fromordinal(et_today.toordinal() - 1)
    with db_session(db_path=db_path) as conn:
        recent_db_games = conn.execute(
            "SELECT home_team, away_team, commence_time FROM games WHERE sport = 'NBA'"
        ).fetchall()
        played_yesterday: set[str] = set()
        for g in recent_db_games:
            try:
                g_et_date = datetime.fromisoformat(str(g["commence_time"]).replace("Z", "+00:00")).astimezone(et_tz).date()
                if g_et_date == et_yesterday:
                    played_yesterday.add(str(g["home_team"]))
                    played_yesterday.add(str(g["away_team"]))
            except Exception:
                continue

        for rec in records:
            if rec["team"] in played_yesterday:
                rec["rest_days"] = 0

        conn.executemany(
            """
            INSERT INTO team_stats (
                sport, team, updated_at, off_metric, def_metric,
                pace_or_tempo, rest_days, injury_flag, net_metric, success_rate
            ) VALUES (
                :sport, :team, :updated_at, :off_metric, :def_metric,
                :pace_or_tempo, :rest_days, :injury_flag, :net_metric, :success_rate
            )
            """,
            records,
        )

        if first_half_df is not None and not first_half_df.empty:
            now_iso = datetime.now(timezone.utc).isoformat()
            fh_records = []
            for _, row in first_half_df.iterrows():
                team = normalize_team_name("NBA", str(row["TEAM_NAME"]))
                off_1h = float(row["OFF_RATING"])
                def_1h = float(row["DEF_RATING"])
                net_1h = float(row.get("NET_RATING", off_1h - def_1h))
                pace_1h = float(row["PACE"])
                fh_records.append(
                    {
                        "sport": "NBA",
                        "team": team,
                        "updated_at": now_iso,
                        "off_1h": round(off_1h, 2),
                        "def_1h": round(def_1h, 2),
                        "net_1h": round(net_1h, 2),
                        "pace_1h": round(pace_1h, 2),
                    }
                )
            if fh_records:
                conn.execute("DELETE FROM team_half_profiles WHERE sport = 'NBA'")
                conn.executemany(
                    """
                    INSERT INTO team_half_profiles (
                        sport, team, updated_at, off_1h, def_1h, net_1h, pace_1h
                    ) VALUES (
                        :sport, :team, :updated_at, :off_1h, :def_1h, :net_1h, :pace_1h
                    )
                    """,
                    fh_records,
                )

    logger.info("Inserted %d NBA team_stats rows.", len(records))
    return len(records)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    count = ingest_nba_stats()
    print(f"NBA team stats ingested: {count}")
