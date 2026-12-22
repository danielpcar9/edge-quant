"""NBA daily batch stats ingestor using nba_api (Net Rating, Pace, Rest Days / B2B)."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from curl_cffi import requests as cffi_requests

from config.settings import settings
from db.database import db_session
from engine.ridge_ratings import (
    solve_nba_bayesian_net_rating,
    solve_nba_bayesian_off_def_pace,
    solve_nba_espn_results_net_rating,
    solve_nba_espn_results_off_def,
)
from ingestors.team_names import normalize_team_name

logger = logging.getLogger(__name__)

ESPN_NBA_TEAM_STATS_URL = (
    "https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/statistics/byteam"
    "?region=us&lang=en&contentorigin=espn&limit=50"
)
ESPN_NBA_SCOREBOARD_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={date_str}"
)


# Empirically calibrated OOS (2024-27 walk-forward, n=1,303 games):
# Blending 25% L10 recency into the cloud ESPN full-season fallback improves BOTH Spread MAE (-0.046)
# and Total MAE (-0.041) while cutting cloud-vs-local discrepancy by >50% with 0 extra HTTP calls.
ESPN_FALLBACK_L10_WEIGHT = 0.25

# Cloud opponent-adjusted Net Rating (ESPN scoreboard results ridge; see scripts/eval_nba_cloud_ridge_oos.py and
# validation/nba_cloud_ridge_oos_results.json). Only `net_metric` (spreads) is re-weighted:
#   full    = BASE_WEIGHT * espn_byteam_net + RIDGE_WEIGHT * ridge_net
#   rho     = min(1, team_games_played / RAMP_GAMES)       (early-season ramp: market still anchors on priors)
#   net     = (1 - rho) * espn_byteam_net + rho * full
# off_metric/def_metric (totals, full-game & 1H) stay untouched. RIDGE_WEIGHT may exceed 1 because the ridge is a
# shrunk Bayesian estimate; NBA_NET_RATING_SHRINKAGE (0.78) is applied afterwards in calculate_nba_fair_line.
NBA_CLOUD_RIDGE_ALPHA = 20.0
NBA_CLOUD_RIDGE_HALF_LIFE_DAYS: float | None = 60.0
NBA_CLOUD_RIDGE_BASE_WEIGHT = 0.50
NBA_CLOUD_RIDGE_WEIGHT = 1.20
NBA_CLOUD_RIDGE_RAMP_GAMES: float | None = 20.0

# Cloud NBA totals SOS (opponent-adjusted OffRtg/DefRtg ridge on the same ESPN scoreboard results; see
# scripts/eval_nba_totals_sos_oos.py and validation/nba_totals_sos_oos_results.json). Only off_metric/def_metric
# (full-game & 1H totals) are re-weighted, net_metric (spreads/ML) is pinned before and never derived from them:
#   x   = byteam_x + rho * WEIGHT * (ridge_x - byteam_x),   rho = min(1, team_games_played / RAMP_GAMES)
# HALF_LIFE_DAYS None = production step recency (2x on the most recent 45% of games). Totals shrinkage
# (1.00/1.00/1.00 since T1), the centered injury drag and NBA_1H_TOTAL_SCALE are applied afterwards in
# calculate_nba_fair_line.
NBA_CLOUD_TOTAL_RIDGE_ALPHA = 5.0
NBA_CLOUD_TOTAL_RIDGE_HALF_LIFE_DAYS: float | None = None
NBA_CLOUD_TOTAL_RIDGE_WEIGHT = 1.0
NBA_CLOUD_TOTAL_RIDGE_RAMP_GAMES: float | None = 10.0
# T3 (joint gate validation/nba_totals_t1t3_joint_oos_results.json): the totals SOS ridge scales overtime finals to
# 48 minutes (`build_nba_off_def_design(ot48=True)`) only when >= 99% of the season's stored finals carry a known
# `n_ot`, so normalized and unnormalized games are never mixed; below that every final keeps f = 1 (pre-T3 ridge).
# Pre-T3 dates are re-fetched once for the n_ot backfill, at most NBA_OT_BACKFILL_MAX_DATES per sync.
NBA_OT48_MIN_COVERAGE = 0.99
NBA_OT_BACKFILL_MAX_DATES = 20


def blend_nba_cloud_ridge_net(
    base_net: float,
    ridge_net: float,
    games_played: float | None = None,
    base_weight: float = NBA_CLOUD_RIDGE_BASE_WEIGHT,
    ridge_weight: float = NBA_CLOUD_RIDGE_WEIGHT,
    ramp_games: float | None = NBA_CLOUD_RIDGE_RAMP_GAMES,
) -> float:
    """Calibrated cloud Net Rating blending ESPN byteam net with the opponent-adjusted ridge (games-played ramp)."""
    full = base_weight * float(base_net) + ridge_weight * float(ridge_net)
    if ramp_games is None or ramp_games <= 0:
        rho = 1.0
    else:
        rho = max(0.0, min(1.0, float(games_played or 0.0) / float(ramp_games)))
    return round((1.0 - rho) * float(base_net) + rho * full, 2)


def blend_nba_cloud_total_rating(
    base_rating: float,
    ridge_rating: float,
    games_played: float | None = None,
    weight: float = NBA_CLOUD_TOTAL_RIDGE_WEIGHT,
    ramp_games: float | None = NBA_CLOUD_TOTAL_RIDGE_RAMP_GAMES,
) -> float:
    """Cloud OffRtg/DefRtg: ESPN byteam rating moved toward the SOS ridge rating (games-played ramp)."""
    if ramp_games is None or ramp_games <= 0:
        rho = 1.0
    else:
        rho = max(0.0, min(1.0, float(games_played or 0.0) / float(ramp_games)))
    return round(float(base_rating) + rho * float(weight) * (float(ridge_rating) - float(base_rating)), 2)


def _fetch_espn_nba_team_stats(
    rest_map: dict[str, int] | None = None,
    recent_games: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Cloud-IP-safe fallback fetching live 30-team NBA OffRtg, DefRtg, NetRtg, and Pace via ESPN byteam.
    Uses offensive[0] (team) and offensive[1] (opponent) with Dean Oliver possession derivation,
    0.60x 3PT shooting-luck regression, and OOS-validated 25% L10 recency blending when `recent_games` is supplied.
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

    # Group recent games (L10) per team for OOS-calibrated cloud recency blending (0 extra HTTP calls)
    recent_by_team: dict[str, list[tuple[float, float]]] = {}
    if recent_games:
        ordered_recent = sorted(
            recent_games,
            key=lambda g: str(g.get("game_date") or ""),
            reverse=True,
        )
        for g in ordered_recent:
            tm_norm = normalize_team_name("NBA", str(g.get("team") or ""))
            if not tm_norm:
                continue
            bucket = recent_by_team.setdefault(tm_norm, [])
            if len(bucket) >= 10:
                continue
            try:
                bucket.append((float(g["team_score"]), float(g["opp_score"])))
            except (KeyError, TypeError, ValueError):
                continue

    records: list[dict[str, Any]] = []
    l10_blended_count = 0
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

        team_recent = recent_by_team.get(r["team"])
        if team_recent and len(team_recent) >= 5:
            n_rec = len(team_recent)
            r_off = 100.0 * (sum(x[0] for x in team_recent) / n_rec) / pace
            r_def = 100.0 * (sum(x[1] for x in team_recent) / n_rec) / pace
            w_rec = ESPN_FALLBACK_L10_WEIGHT * min(1.0, n_rec / 10.0)
            off_rtg = (1.0 - w_rec) * off_rtg + w_rec * r_off
            def_rtg = (1.0 - w_rec) * def_rtg + w_rec * r_def
            l10_blended_count += 1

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
    logger.info(
        "Loaded ESPN cloud-safe NBA team stats for %d teams (3PT-luck adjusted=%s, L10-blended=%d).",
        len(records),
        lg_3p_pct is not None,
        l10_blended_count,
    )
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


def extract_nba_recent_games_from_gamelog(
    gamelog_df: pd.DataFrame | None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Extract the most recent `limit` NBA games per team from LeagueGameFinder dataframe."""
    if gamelog_df is None or gamelog_df.empty or limit <= 0:
        return []
    team_col = "TEAM_NAME" if "TEAM_NAME" in gamelog_df.columns else (
        "TEAM_ABBREVIATION" if "TEAM_ABBREVIATION" in gamelog_df.columns else None
    )
    if not team_col or not {"GAME_DATE", "MATCHUP", "PTS", "PLUS_MINUS"}.issubset(gamelog_df.columns):
        return []

    df = gamelog_df.copy()
    df["_gd"] = pd.to_datetime(df["GAME_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df[df["_gd"].notna() & df["PTS"].notna() & df["PLUS_MINUS"].notna()]
    if df.empty:
        return []
    df = df.sort_values("_gd", ascending=True)

    now_iso = datetime.now(timezone.utc).isoformat()
    by_team: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}

    for _, row in df.iterrows():
        team = normalize_team_name("NBA", str(row[team_col]))
        matchup = str(row.get("MATCHUP") or "").strip()
        if not team or not matchup:
            continue
        is_home = 1 if "vs." in matchup else 0
        sep = "vs." if "vs." in matchup else "@"
        if sep not in matchup:
            continue
        opp_raw = matchup.split(sep, 1)[1].strip().split()[0]
        opp_team = normalize_team_name("NBA", opp_raw)
        if not opp_team:
            continue
        try:
            pts = int(round(float(row["PTS"])))
            pm = float(row["PLUS_MINUS"])
            opp_pts = int(round(pts - pm))
        except (TypeError, ValueError):
            continue
        gd = str(row["_gd"])
        by_team.setdefault(team, {})[(gd, opp_team)] = {
            "sport": "NBA",
            "team": team,
            "game_date": gd,
            "opponent": opp_team,
            "is_home": is_home,
            "team_score": pts,
            "opp_score": opp_pts,
            "updated_at": now_iso,
        }

    records: list[dict[str, Any]] = []
    for team, entries in by_team.items():
        ordered = sorted(entries.values(), key=lambda r: (r["game_date"], r["opponent"]), reverse=True)[:limit]
        records.extend(ordered)
    return records


def _fetch_espn_nba_recent_games(
    days_back: int = 26,
    target_games: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    Cloud-safe ESPN scoreboard backfill returning:
      1. Last `target_games` completed NBA games per team for team_recent_games.
      2. Exact rest_days per team (0 = B2B) relative to ET today.
    """
    et_today = datetime.now(ZoneInfo("America/New_York")).date()
    dates = [et_today - timedelta(days=offset) for offset in range(1, days_back + 1)]
    now_iso = datetime.now(timezone.utc).isoformat()
    by_team: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    last_played: dict[str, date] = {}

    def _fetch_day(d: date) -> tuple[date, list[dict[str, Any]]]:
        try:
            resp = cffi_requests.get(
                ESPN_NBA_SCOREBOARD_URL.format(date_str=d.strftime("%Y%m%d")),
                impersonate="chrome",
                timeout=10,
            )
            if resp.status_code != 200:
                return d, []
            return d, (resp.json().get("events") or [])
        except Exception:
            return d, []

    batch_size = 6
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0, len(dates), batch_size):
            batch = dates[i : i + batch_size]
            for d, events in pool.map(_fetch_day, batch):
                gd = d.strftime("%Y-%m-%d")
                for ev in events:
                    comp = (ev.get("competitions") or [{}])[0]
                    if not (comp.get("status") or {}).get("type", {}).get("completed"):
                        continue
                    comps = comp.get("competitors") or []
                    if len(comps) != 2:
                        continue
                    home_c = next((c for c in comps if c.get("homeAway") == "home"), None)
                    away_c = next((c for c in comps if c.get("homeAway") == "away"), None)
                    if not home_c or not away_c:
                        continue
                    ht = normalize_team_name("NBA", str((home_c.get("team") or {}).get("displayName") or ""))
                    at = normalize_team_name("NBA", str((away_c.get("team") or {}).get("displayName") or ""))
                    if not ht or not at:
                        continue
                    try:
                        hs = int(round(float(home_c.get("score"))))
                        as_ = int(round(float(away_c.get("score"))))
                    except (TypeError, ValueError):
                        continue

                    if ht not in last_played or d > last_played[ht]:
                        last_played[ht] = d
                    if at not in last_played or d > last_played[at]:
                        last_played[at] = d

                    by_team.setdefault(ht, {})[(gd, at)] = {
                        "sport": "NBA",
                        "team": ht,
                        "game_date": gd,
                        "opponent": at,
                        "is_home": 1,
                        "team_score": hs,
                        "opp_score": as_,
                        "updated_at": now_iso,
                    }
                    by_team.setdefault(at, {})[(gd, ht)] = {
                        "sport": "NBA",
                        "team": at,
                        "game_date": gd,
                        "opponent": ht,
                        "is_home": 0,
                        "team_score": as_,
                        "opp_score": hs,
                        "updated_at": now_iso,
                    }
            ready_teams = sum(1 for entries in by_team.values() if len(entries) >= target_games)
            if ready_teams >= 28:
                break

    records: list[dict[str, Any]] = []
    for entries in by_team.values():
        ordered = sorted(entries.values(), key=lambda r: (r["game_date"], r["opponent"]), reverse=True)[:target_games]
        records.extend(ordered)

    rest_map = {
        team: max(0, min((et_today - played_d).days - 1, 7))
        for team, played_d in last_played.items()
    }
    logger.info("Loaded ESPN cloud-safe NBA L10 history (%d rows across %d teams).", len(records), len(by_team))
    return records, rest_map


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


def _espn_nba_season_year(d: date) -> int:
    """ESPN NBA season year (2027 for 2026-27): seasons roll over in August."""
    return d.year + 1 if d.month >= 8 else d.year


def parse_espn_nba_n_ot(comp: dict[str, Any], home_c: dict[str, Any], away_c: dict[str, Any]) -> int | None:
    """
    Overtime periods of one ESPN final = linescore periods - 4 (the T3 harness rule: >= 4 periods and the same
    count for both teams), cross-checked against `status.period`; any mismatch or missing field -> None (f = 1).
    """
    def _periods(c: dict[str, Any]) -> int | None:
        ls = c.get("linescores")
        if not isinstance(ls, list):
            return None
        return sum(1 for x in ls if isinstance(x, dict) and x.get("value") is not None)

    hp, ap = _periods(home_c), _periods(away_c)
    if hp is None or ap is None or hp < 4 or hp != ap:
        return None
    try:
        period = int((comp.get("status") or {}).get("period"))
    except (TypeError, ValueError):
        return None
    if period != hp:
        return None
    return hp - 4


def nba_ot48_coverage(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Share of stored finals with a known n_ot and whether the T3 OT/48 ridge is active (>= NBA_OT48_MIN_COVERAGE)."""
    n = len(results)
    k = sum(1 for g in results if g.get("n_ot") is not None)
    cov = (k / n) if n else 0.0
    return {"n_finals": n, "n_with_n_ot": k, "coverage": round(cov, 4), "active": bool(n) and cov >= NBA_OT48_MIN_COVERAGE}


def nba_ot48_status(conn: Any) -> dict[str, Any]:
    """`nba_ot48_coverage` of the current season's stored finals (the rule apply_nba_cloud_ridge used); errors -> inactive."""
    try:
        season = _espn_nba_season_year(datetime.now(ZoneInfo("America/New_York")).date())
        rows = conn.execute("SELECT n_ot FROM nba_game_results WHERE season = ?", (season,)).fetchall()
        return nba_ot48_coverage([dict(r) for r in rows])
    except Exception as exc:  # pragma: no cover - defensive: neither the export nor a signal may fail on this
        return {"active": False, "error": str(exc)[:120]}


def parse_espn_nba_scoreboard_results(events: list[dict[str, Any]], game_date: str) -> list[dict[str, Any]]:
    """Completed regular-season (season.type == 2) NBA finals from one ESPN scoreboard day."""

    def _stat(comp: dict[str, Any], name: str) -> int | None:
        for st in comp.get("statistics") or []:
            if st.get("name") == name:
                try:
                    return int(round(float(str(st.get("displayValue")).replace(",", ""))))
                except (TypeError, ValueError):
                    return None
        return None

    now_iso = datetime.now(timezone.utc).isoformat()
    out: list[dict[str, Any]] = []
    for ev in events or []:
        season = ev.get("season") or {}
        if int(season.get("type") or 0) != 2:
            continue
        comp = (ev.get("competitions") or [{}])[0]
        if not (comp.get("status") or {}).get("type", {}).get("completed"):
            continue
        comps = comp.get("competitors") or []
        home_c = next((c for c in comps if c.get("homeAway") == "home"), None)
        away_c = next((c for c in comps if c.get("homeAway") == "away"), None)
        if len(comps) != 2 or not home_c or not away_c:
            continue
        ht = normalize_team_name("NBA", str((home_c.get("team") or {}).get("displayName") or ""))
        at = normalize_team_name("NBA", str((away_c.get("team") or {}).get("displayName") or ""))
        if not ht or not at or ht == at:
            continue
        try:
            hs = int(round(float(home_c.get("score"))))
            as_ = int(round(float(away_c.get("score"))))
        except (TypeError, ValueError):
            continue
        if hs <= 0 or as_ <= 0:
            continue
        out.append(
            {
                "espn_event_id": str(ev.get("id") or f"{game_date}:{at}@{ht}"),
                "season": int(season.get("year") or 0),
                "game_date": game_date,
                "home_team": ht,
                "away_team": at,
                "home_score": hs,
                "away_score": as_,
                "home_3pm": _stat(home_c, "threePointFieldGoalsMade"),
                "home_3pa": _stat(home_c, "threePointFieldGoalsAttempted"),
                "away_3pm": _stat(away_c, "threePointFieldGoalsMade"),
                "away_3pa": _stat(away_c, "threePointFieldGoalsAttempted"),
                "is_neutral": 1 if comp.get("neutralSite") else 0,
                "n_ot": parse_espn_nba_n_ot(comp, home_c, away_c),
                "updated_at": now_iso,
            }
        )
    return out


def _fetch_espn_nba_scoreboard_events(d: date) -> list[dict[str, Any]] | None:
    """One ESPN scoreboard day; None on HTTP/network failure (so the date is retried next sync)."""
    try:
        resp = cffi_requests.get(
            ESPN_NBA_SCOREBOARD_URL.format(date_str=d.strftime("%Y%m%d")),
            impersonate="chrome",
            timeout=10,
        )
        if resp.status_code != 200:
            return None
        return list(resp.json().get("events") or [])
    except Exception:
        return None


def sync_espn_nba_season_results(
    db_path: Path | None = None,
    today_et: date | None = None,
    max_dates: int = 120,
    fetch_day: Any = None,
    max_ot_backfill: int = NBA_OT_BACKFILL_MAX_DATES,
) -> list[dict[str, Any]]:
    """
    Incrementally persist current-season NBA regular-season finals from the ESPN scoreboard into
    `nba_game_results` (cloud-safe, no stats.nba.com) and return every stored result for the season.
    Dates already fetched >= 2 days ago are skipped (`nba_results_fetch_log`), so after the first backfill a daily
    refresh costs 1-2 scoreboard calls. T3 n_ot backfill: dates fetched before n_ot existed (`n_ot_checked = 0`, with
    finals) are re-fetched once, at most `max_ot_backfill` per call (most recent first); a failed fetch is retried.
    """
    et_today = today_et or datetime.now(ZoneInfo("America/New_York")).date()
    season_year = _espn_nba_season_year(et_today)
    start = date(season_year - 1, 10, 1)
    fetcher = fetch_day or _fetch_espn_nba_scoreboard_events

    with db_session(db_path=db_path) as conn:
        done = {
            str(r["game_date"])
            for r in conn.execute(
                "SELECT game_date FROM nba_results_fetch_log WHERE game_date >= ?", (start.isoformat(),)
            ).fetchall()
        }
    pending: list[date] = []
    d = et_today - timedelta(days=1)
    while d >= start and len(pending) < max_dates:
        if d.isoformat() not in done or (et_today - d).days <= 2:
            pending.append(d)
        d -= timedelta(days=1)
    if max_ot_backfill > 0:
        pend_iso = {p.isoformat() for p in pending}
        with db_session(db_path=db_path) as conn:
            ot_dates = [
                str(r["game_date"])
                for r in conn.execute(
                    """
                    SELECT game_date FROM nba_results_fetch_log
                    WHERE game_date >= ? AND game_date < ? AND n_final > 0 AND n_ot_checked = 0
                    ORDER BY game_date DESC
                    """,
                    (start.isoformat(), et_today.isoformat()),
                ).fetchall()
            ]
        for gd in [x for x in ot_dates if x not in pend_iso][:max_ot_backfill]:
            pending.append(date.fromisoformat(gd))

    fetched: list[tuple[date, list[dict[str, Any]]]] = []
    if pending:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for day, events in zip(pending, pool.map(fetcher, pending)):
                if events is not None:
                    fetched.append((day, parse_espn_nba_scoreboard_results(events, day.isoformat())))

    now_iso = datetime.now(timezone.utc).isoformat()
    with db_session(db_path=db_path) as conn:
        for day, rows in fetched:
            if rows:
                conn.executemany(
                    """
                    INSERT INTO nba_game_results (
                        espn_event_id, season, game_date, home_team, away_team, home_score, away_score,
                        home_3pm, home_3pa, away_3pm, away_3pa, is_neutral, n_ot, updated_at
                    ) VALUES (
                        :espn_event_id, :season, :game_date, :home_team, :away_team, :home_score, :away_score,
                        :home_3pm, :home_3pa, :away_3pm, :away_3pa, :is_neutral, :n_ot, :updated_at
                    )
                    ON CONFLICT(espn_event_id) DO UPDATE SET
                        season = excluded.season, game_date = excluded.game_date,
                        home_team = excluded.home_team, away_team = excluded.away_team,
                        home_score = excluded.home_score, away_score = excluded.away_score,
                        home_3pm = excluded.home_3pm, home_3pa = excluded.home_3pa,
                        away_3pm = excluded.away_3pm, away_3pa = excluded.away_3pa,
                        is_neutral = excluded.is_neutral,
                        n_ot = COALESCE(excluded.n_ot, nba_game_results.n_ot),
                        updated_at = excluded.updated_at
                    """,
                    rows,
                )
            conn.execute(
                """
                INSERT INTO nba_results_fetch_log (game_date, n_final, fetched_at, n_ot_checked) VALUES (?, ?, ?, 1)
                ON CONFLICT(game_date) DO UPDATE SET
                    n_final = excluded.n_final, fetched_at = excluded.fetched_at, n_ot_checked = 1
                """,
                (day.isoformat(), len(rows), now_iso),
            )
        stored = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM nba_game_results WHERE season = ? ORDER BY game_date, espn_event_id", (season_year,)
            ).fetchall()
        ]
    logger.info(
        "ESPN NBA season results: fetched %d/%d dates, %d stored finals for season %d.",
        len(fetched),
        len(pending),
        len(stored),
        season_year,
    )
    return stored


def apply_nba_cloud_ridge(records: list[dict[str, Any]], results: list[dict[str, Any]]) -> int:
    """
    Re-weight cloud ESPN ratings with opponent-adjusted ridges fit on ESPN season results (in place):
      * net_metric (spreads/ML): Net Rating ridge blend (`blend_nba_cloud_ridge_net`);
      * off_metric/def_metric (full-game & 1H totals): SOS OffRtg/DefRtg ridge blend (`blend_nba_cloud_total_rating`).
    net_metric is pinned from the byteam off/def before they change, so totals SOS never moves spreads. Each ridge
    falls back independently to the ESPN byteam values when it cannot be fit. Returns teams whose net was adjusted.
    """
    if not records or not results:
        return 0
    team_pace = {r["team"]: float(r["pace_or_tempo"]) for r in records if r.get("pace_or_tempo") is not None}
    games_played: dict[str, int] = {}
    for g in results:
        for side in ("home_team", "away_team"):
            games_played[str(g[side])] = games_played.get(str(g[side]), 0) + 1
    for rec in records:
        if rec.get("net_metric") is None and rec.get("off_metric") is not None and rec.get("def_metric") is not None:
            rec["net_metric"] = round(float(rec["off_metric"]) - float(rec["def_metric"]), 2)

    adjusted = 0
    ridge = solve_nba_espn_results_net_rating(
        results,
        team_pace=team_pace,
        alpha=NBA_CLOUD_RIDGE_ALPHA,
        half_life_days=NBA_CLOUD_RIDGE_HALF_LIFE_DAYS,
    )
    for rec in records:
        team = rec["team"]
        if team not in ridge or rec.get("net_metric") is None:
            continue
        rec["net_metric"] = blend_nba_cloud_ridge_net(float(rec["net_metric"]), ridge[team], games_played.get(team, 0))
        adjusted += 1

    ot_cov = nba_ot48_coverage(results)
    logger.info(
        "NBA totals SOS OT/48: %d/%d finals with n_ot (%.1f%%) -> %s.",
        ot_cov["n_with_n_ot"],
        ot_cov["n_finals"],
        100.0 * ot_cov["coverage"],
        "active" if ot_cov["active"] else f"inactive (< {100.0 * NBA_OT48_MIN_COVERAGE:.0f}%, f = 1)",
    )
    try:
        off_def = solve_nba_espn_results_off_def(
            results,
            team_pace=team_pace,
            alpha=NBA_CLOUD_TOTAL_RIDGE_ALPHA,
            half_life_days=NBA_CLOUD_TOTAL_RIDGE_HALF_LIFE_DAYS,
            ot48=bool(ot_cov["active"]),
        )
    except Exception as exc:  # pragma: no cover - defensive: keep ESPN byteam off/def
        logger.warning("Cloud NBA totals SOS ridge failed (keeping ESPN byteam off/def): %s", exc)
        off_def = {}
    n_tot = 0
    for rec in records:
        rd = off_def.get(rec["team"])
        if rd is None or rec.get("off_metric") is None or rec.get("def_metric") is None:
            continue
        gp = games_played.get(rec["team"], 0)
        rec["off_metric"] = blend_nba_cloud_total_rating(float(rec["off_metric"]), rd[0], gp)
        rec["def_metric"] = blend_nba_cloud_total_rating(float(rec["def_metric"]), rd[1], gp)
        n_tot += 1
    if n_tot:
        logger.info("Applied cloud NBA totals SOS ridge off/def to %d teams.", n_tot)
    return adjusted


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
    recent_games: list[dict[str, Any]] = []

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
        recent_games = extract_nba_recent_games_from_gamelog(gamelog_df, limit=10)
        sos_net_map = solve_nba_bayesian_net_rating(gamelog_df, alpha=1.5)
        sos_odp_map = solve_nba_bayesian_off_def_pace(gamelog_df, alpha=10.0)
        logger.info("Computed opponent-adjusted Bayesian Ridge Net/Off/Def/Pace for %d NBA teams.", len(sos_net_map))
    except Exception as exc:
        logger.warning("nba_api team stats error for %s (falling back to ESPN cloud-safe feed): %s", target_season, exc)

    if not recent_games:
        espn_recent_games, espn_rest_map = _fetch_espn_nba_recent_games()
        if espn_recent_games:
            recent_games = espn_recent_games
        for team_k, days_v in espn_rest_map.items():
            rest_map.setdefault(team_k, days_v)

    if season_df is not None and not season_df.empty:
        records = blend_nba_stats(
            season_df,
            recent_df=recent_df,
            rest_map=rest_map,
            sos_net_map=sos_net_map,
            sos_off_def_pace_map=sos_odp_map,
        )
    else:
        records = _fetch_espn_nba_team_stats(rest_map=rest_map, recent_games=recent_games)
        if records:
            # Cloud (stats.nba.com blocked): opponent-adjusted ridge on persisted ESPN scoreboard season results
            try:
                season_results = sync_espn_nba_season_results(db_path=db_path)
                n_adj = apply_nba_cloud_ridge(records, season_results)
                logger.info("Applied cloud NBA ridge net/off/def to %d teams (%d results).", n_adj, len(season_results))
            except Exception as ridge_exc:
                logger.warning("Cloud NBA ridge skipped (keeping ESPN byteam net_metric): %s", ridge_exc)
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
        elif season_df is None or season_df.empty:
            # Cloud ESPN path: it never produces NBA 1H profiles, so any left by a local nba_api run (a DB pushed to KV)
            # would freeze forever and silently re-enter the cloud 1H fair line. Clear them: the cloud 1H line is the
            # validated full-game-scaled one (no team_half_profiles).
            conn.execute("DELETE FROM team_half_profiles WHERE sport = 'NBA'")

        if recent_games:
            conn.execute("DELETE FROM team_recent_games WHERE sport = 'NBA'")
            conn.executemany(
                """
                INSERT INTO team_recent_games (
                    sport, team, game_date, opponent, is_home, team_score, opp_score, updated_at
                ) VALUES (
                    :sport, :team, :game_date, :opponent, :is_home, :team_score, :opp_score, :updated_at
                )
                """,
                recent_games,
            )

    logger.info("Inserted %d NBA team_stats + %d recent games rows.", len(records), len(recent_games))
    return len(records)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    count = ingest_nba_stats()
    print(f"NBA team stats ingested: {count}")
