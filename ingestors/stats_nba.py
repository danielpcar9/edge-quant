"""NBA daily batch stats ingestor using nba_api (Net Rating, Pace, Rest Days / B2B)."""

from __future__ import annotations

import logging
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from curl_cffi import requests as cffi_requests

from config.settings import settings
from db.database import db_session
from engine.ridge_ratings import solve_nba_bayesian_net_rating, solve_nba_bayesian_off_def_pace
from ingestors.team_names import normalize_team_name

logger = logging.getLogger(__name__)

ESPN_NBA_TEAM_STATS_URL = (
    "https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/statistics/byteam"
    "?region=us&lang=en&contentorigin=espn&limit=50"
)


def _fetch_espn_nba_team_stats(rest_map: dict[str, int] | None = None) -> list[dict[str, Any]]:
    """
    Cloud-IP-safe fallback fetching live 30-team NBA OffRtg, DefRtg, NetRtg, and Pace via ESPN byteam.
    Uses offensive[0] (team) and offensive[1] (opponent) with Dean Oliver possession derivation.
    """
    try:
        resp = cffi_requests.get(ESPN_NBA_TEAM_STATS_URL, impersonate="chrome", timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        logger.error("ESPN NBA team stats fallback failed: %s", exc)
        return []

    cat_names = {
        c["name"]: c["names"]
        for c in data.get("categories", [])
        if isinstance(c, dict) and c.get("name") and c.get("names")
    }
    off_keys = cat_names.get("offensive")
    if not off_keys:
        return []

    def _pf(val: Any) -> float:
        return float(str(val).replace(",", "").replace("+", "").strip())

    now_iso = datetime.now(timezone.utc).isoformat()
    rest_lookup = rest_map or {}
    parsed_rows: list[dict[str, Any]] = []
    for tb in data.get("teams", []):
        raw_name = str((tb.get("team") or {}).get("displayName") or "")
        team = normalize_team_name("NBA", raw_name)
        if not team:
            continue
        off_cats = [c for c in tb.get("categories", []) if c.get("name") == "offensive" and c.get("totals")]
        if len(off_cats) < 2:
            continue
        tm_off = dict(zip(off_keys, off_cats[0]["totals"]))
        opp_off = dict(zip(off_keys, off_cats[1]["totals"]))
        try:
            pts = _pf(tm_off["avgPoints"])
            fga = _pf(tm_off["avgFieldGoalsAttempted"])
            fta = _pf(tm_off["avgFreeThrowsAttempted"])
            oreb = _pf(tm_off["avgOffensiveRebounds"])
            tov = _pf(tm_off["avgTurnovers"])

            opts = _pf(opp_off["avgPoints"])
            ofga = _pf(opp_off["avgFieldGoalsAttempted"])
            ofta = _pf(opp_off["avgFreeThrowsAttempted"])
            ooreb = _pf(opp_off["avgOffensiveRebounds"])
            otov = _pf(opp_off["avgTurnovers"])
        except (KeyError, TypeError, ValueError):
            continue

        t_poss = fga - oreb + tov + 0.44 * fta
        o_poss = ofga - ooreb + otov + 0.44 * ofta
        pace = (t_poss + o_poss) / 2.0
        if pace < 70.0:
            continue

        tm_3pm = opp_3pm = tm_3pa = opp_3pa = None
        try:
            tm_3pm = _pf(tm_off["avgThreePointFieldGoalsMade"])
            tm_3pa = _pf(tm_off["avgThreePointFieldGoalsAttempted"])
            opp_3pm = _pf(opp_off["avgThreePointFieldGoalsMade"])
            opp_3pa = _pf(opp_off["avgThreePointFieldGoalsAttempted"])
        except (KeyError, TypeError, ValueError):
            pass

        parsed_rows.append(
            {
                "team": team,
                "pace": pace,
                "off_rtg": 100.0 * pts / pace,
                "def_rtg": 100.0 * opts / pace,
                "tm_3pm": tm_3pm,
                "tm_3pa": tm_3pa,
                "opp_3pm": opp_3pm,
                "opp_3pa": opp_3pa,
            }
        )

    # Apply OOS-validated 0.60x 3PT shooting-luck regression on cloud ESPN fallback (matching local Ridge)
    total_3pa = sum(r["tm_3pa"] for r in parsed_rows if r["tm_3pa"] is not None)
    total_3pm = sum(r["tm_3pm"] for r in parsed_rows if r["tm_3pm"] is not None)
    lg_3p_pct = max(0.30, min(0.42, total_3pm / total_3pa)) if total_3pa > 100.0 else None

    records: list[dict[str, Any]] = []
    for r in parsed_rows:
        off_rtg = r["off_rtg"]
        def_rtg = r["def_rtg"]
        pace = r["pace"]
        if (
            lg_3p_pct is not None
            and r["tm_3pm"] is not None
            and r["tm_3pa"] is not None
            and r["opp_3pm"] is not None
            and r["opp_3pa"] is not None
        ):
            off_3pt_luck = 3.0 * (r["tm_3pm"] - lg_3p_pct * r["tm_3pa"]) * (100.0 / pace)
            def_3pt_luck = 3.0 * (r["opp_3pm"] - lg_3p_pct * r["opp_3pa"]) * (100.0 / pace)
            off_rtg -= 0.60 * off_3pt_luck
            def_rtg -= 0.60 * def_3pt_luck

        records.append(
            {
                "sport": "NBA",
                "team": r["team"],
                "updated_at": now_iso,
                "off_metric": round(off_rtg, 2),
                "def_metric": round(def_rtg, 2),
                "net_metric": round(off_rtg - def_rtg, 2),
                "pace_or_tempo": round(pace, 2),
                "rest_days": rest_lookup.get(r["team"], 1),
                "injury_flag": 0,
                "success_rate": None,
            }
        )
    logger.info("Loaded ESPN cloud-safe NBA team stats for %d teams (3PT-luck adjusted=%s).", len(records), lg_3p_pct is not None)
    return records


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
    sos_off_def_pace_map: dict[str, tuple[float, float, float]] | None = None,
    recent_weight: float = settings.nba_recent_weight,
    season_weight: float = settings.nba_season_weight,
) -> list[dict[str, Any]]:
    """Blend full-season, last-10, and opponent-adjusted Bayesian Ridge NBA stats (NetRtg + Off/Def/Pace)."""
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
    sos_odp_lookup = {normalize_team_name("NBA", k): v for k, v in (sos_off_def_pace_map or {}).items()}
    records: list[dict[str, Any]] = []

    for _, row in season_df.iterrows():
        team = normalize_team_name("NBA", str(row["TEAM_NAME"]))
        s_off = float(row["OFF_RATING"])
        s_def = float(row["DEF_RATING"])
        s_net = float(row.get("NET_RATING", s_off - s_def))
        s_pace = float(row["PACE"])

        rec = recent_lookup.get(team)
        if rec is not None:
            # Temper noisy 10-game shooting streaks on OffRtg/DefRtg (30% L10 / 70% Season) while preserving NetRtg blend
            r_off = float(rec["OFF_RATING"])
            r_def = float(rec["DEF_RATING"])
            r_net = float(rec.get("NET_RATING", r_off - r_def))
            r_pace = float(rec["PACE"])
            off_rtg = 0.30 * r_off + 0.70 * s_off
            def_rtg = 0.30 * r_def + 0.70 * s_def
            net_rtg = recent_weight * r_net + season_weight * s_net
            pace = 0.35 * r_pace + 0.65 * s_pace
        else:
            off_rtg, def_rtg, net_rtg, pace = s_off, s_def, s_net, s_pace

        # Apply Opponent-Adjusted Bayesian Ridge Off/Def/Pace SOS correction when available
        if team in sos_odp_lookup:
            sos_off, sos_def, sos_pace = sos_odp_lookup[team]
            off_rtg = 0.50 * sos_off + 0.50 * off_rtg
            def_rtg = 0.50 * sos_def + 0.50 * def_rtg
            pace = 0.45 * sos_pace + 0.55 * pace

        # Apply Opponent-Adjusted Bayesian Ridge SOS correction on NetRtg (60% SOS Ridge + 40% blended NetRtg)
        if team in sos_lookup:
            adj_net = 0.60 * sos_lookup[team] + 0.40 * net_rtg
            delta = adj_net - (off_rtg - def_rtg)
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
    """Download NBA stats (nba_api primary + ESPN cloud-safe fallback) and rest days."""
    from nba_api.stats.endpoints import LeagueDashTeamStats, LeagueGameFinder

    target_season = season or current_nba_season_str()
    season_df = None
    recent_df = None
    first_half_df = None
    rest_map: dict[str, int] = {}
    sos_net_map: dict[str, float] = {}
    sos_odp_map: dict[str, tuple[float, float, float]] = {}

    try:
        logger.info("Fetching NBA full-season Advanced stats for %s...", target_season)
        season_ep = LeagueDashTeamStats(
            season=target_season,
            measure_type_detailed_defense="Advanced",
            timeout=10,
        )
        season_df = season_ep.get_data_frames()[0]

        time.sleep(0.5)  # Polite pacing for stats.nba.com
        logger.info("Fetching NBA last-%d-games Advanced stats...", settings.nba_recent_games)
        recent_ep = LeagueDashTeamStats(
            season=target_season,
            measure_type_detailed_defense="Advanced",
            last_n_games=settings.nba_recent_games,
            timeout=10,
        )
        recent_df = recent_ep.get_data_frames()[0]

        try:
            time.sleep(0.5)
            logger.info("Fetching NBA First Half Advanced stats for %s...", target_season)
            fh_ep = LeagueDashTeamStats(
                season=target_season,
                measure_type_detailed_defense="Advanced",
                game_segment_nullable="First Half",
                timeout=10,
            )
            first_half_df = fh_ep.get_data_frames()[0]
        except Exception as fh_exc:
            logger.warning("NBA First Half stats fetch skipped (falling back to full-game scaling): %s", fh_exc)

        time.sleep(0.5)
        logger.info("Fetching NBA recent game dates for B2B/rest & SOS calculation...")
        finder = LeagueGameFinder(
            season_nullable=target_season,
            season_type_nullable="Regular Season",
            league_id_nullable="00",
            timeout=10,
        )
        gamelog_df = finder.get_data_frames()[0]
        rest_map = compute_rest_days_from_gamelog(gamelog_df)
        sos_net_map = solve_nba_bayesian_net_rating(gamelog_df, alpha=1.5)
        sos_odp_map = solve_nba_bayesian_off_def_pace(gamelog_df, alpha=10.0)
        logger.info("Computed opponent-adjusted Bayesian Ridge Net/Off/Def/Pace for %d NBA teams.", len(sos_net_map))
    except Exception as exc:
        logger.warning("nba_api team stats error for %s (falling back to ESPN cloud-safe feed): %s", target_season, exc)

    if season_df is not None and not season_df.empty:
        records = blend_nba_stats(
            season_df,
            recent_df=recent_df,
            rest_map=rest_map,
            sos_net_map=sos_net_map,
            sos_off_def_pace_map=sos_odp_map,
        )
    else:
        records = _fetch_espn_nba_team_stats(rest_map=rest_map)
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
