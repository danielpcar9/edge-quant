"""NHL daily stats, MoneyPuck situational xG/GSAx with S-1 preseason prior, B2B rest, and confirmed starting goalies ingestor."""

from __future__ import annotations

import csv
import io
import json
import logging
import unicodedata
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo

from curl_cffi import requests as cffi_requests

from config.settings import settings
from db.database import db_session, init_db
from ingestors.team_names import normalize_team_name

logger = logging.getLogger(__name__)

# Preseason S-1 prior (linear ramp LIN40_r90) + removal of 32-day SOS Ridge blend.
# Zero-leakage OOS validated in validation/nhl_preseason_prior_oos_results.json (12/12 pre-registered gate checks;
# also verified significant on top of d60ef70 5v5/special-teams situational ratings); goalies stay untouched
# (GSAx/60 YoY r=0.100).
NHL_PRESEASON_PRIOR_RAMP_GAMES = 40.0
NHL_PRESEASON_PRIOR_CARRYOVER = 0.90
NHL_LEAGUE_AVG_STABILIZE_TEAM_GAMES = 64.0
NHL_SOS_RIDGE_WEIGHT = 0.0

MONEYPUCK_TEAMS_URL = "https://moneypuck.com/moneypuck/playerData/seasonSummary/{season}/regular/teams.csv"
MONEYPUCK_GOALIES_URL = "https://moneypuck.com/moneypuck/playerData/seasonSummary/{season}/regular/goalies.csv"
NHL_STATS_REST_SUMMARY_URL = "https://api.nhle.com/stats/rest/en/{entity}/summary"
NHL_SCORE_BY_DATE_URL = "https://api-web.nhle.com/v1/score/{date_str}"
NHL_GAMECENTER_LANDING_URL = "https://api-web.nhle.com/v1/gamecenter/{nhl_game_id}/landing"
NHL_GAMECENTER_BOXSCORE_URL = "https://api-web.nhle.com/v1/gamecenter/{nhl_game_id}/boxscore"


def current_nhl_season_year(now: datetime | None = None) -> int:
    """Return NHL season start year (e.g. 2026 for the 2026-27 season)."""
    dt = now or datetime.now(timezone.utc)
    return dt.year if dt.month >= 9 else dt.year - 1


def current_nhl_season_id(now: datetime | None = None) -> str:
    yr = current_nhl_season_year(now)
    return f"{yr}{yr + 1}"


def fetch_nhl_stats_rest_summary(
    entity: str, season_id: str, *, sort_property: str = "points", start: int = 0, limit: int = 100
) -> dict[str, Any]:
    """
    One page of the official NHL stats REST `{entity}/summary` report (regular season).

    Since 2026-12-17 the API answers 400 "Unsupported request (<RULE>)" to any other query shape: season as a range
    (never `seasonId=X`), filters and params in this exact order, a sort that ends in the entity id, and limit <= 100.
    It serves this shape to any client, so no browser impersonation is used.
    """
    sort = [
        {"property": sort_property, "direction": "DESC"},
        {"property": "teamId" if entity == "team" else "playerId", "direction": "ASC"},
    ]
    cayenne = f"gameTypeId=2 and seasonId<={season_id} and seasonId>={season_id}"
    url = (
        f"{NHL_STATS_REST_SUMMARY_URL.format(entity=entity)}?isAggregate=false&isGame=false"
        f"&sort={quote(json.dumps(sort, separators=(',', ':')))}&start={start}&limit={limit}&cayenneExp={quote(cayenne)}"
    )
    return _get_nhl_stats_rest(url)


def fetch_nhl_stats_rest_game_log(
    entity: str, date_from: str, date_to: str, *, start: int = 0, limit: int = 100
) -> dict[str, Any]:
    """
    One page of the per-game `{skater|goalie}/summary` report (regular season) for games in [date_from, date_to].

    Accepted shape since 2026-12-17: the date window goes first (`gameDate<="D2 23:59:59" and gameDate>="D1"`) and is
    never combined with a season (400 SEASON_AND_DATE); same parameter order and limit <= 100 as the season report.
    A window with 10,000 or more rows is capped by the API: split it.
    """
    sort = [{"property": "gameId", "direction": "ASC"}, {"property": "playerId", "direction": "ASC"}]
    cayenne = f'gameDate<="{date_to} 23:59:59" and gameDate>="{date_from}" and gameTypeId=2'
    url = (
        f"{NHL_STATS_REST_SUMMARY_URL.format(entity=entity)}?isAggregate=false&isGame=true"
        f"&sort={quote(json.dumps(sort, separators=(',', ':')))}&start={start}&limit={limit}&cayenneExp={quote(cayenne)}"
    )
    return _get_nhl_stats_rest(url)


def _get_nhl_stats_rest(url: str) -> dict[str, Any]:
    resp = cffi_requests.get(url, timeout=15)
    if int(getattr(resp, "status_code", 200)) >= 400:
        # Keep the body: it names the rule the API rejected (raise_for_status alone logged an empty reason)
        raise RuntimeError(f"HTTP {resp.status_code} {str(resp.text)[:200]}")
    return resp.json()


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _normalize_name_key(name: str) -> str:
    folded = unicodedata.normalize("NFKD", str(name or ""))
    stripped = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return "".join(ch for ch in stripped.lower() if ch.isalnum())


def _initial_lastname_key(name: str) -> tuple[str, str] | None:
    """Return (first_initial, normalized_last_name) for matching abbreviated boxscore names like 'J. Swayman'."""
    parts = [p for p in str(name or "").strip().split() if p]
    if len(parts) < 2:
        return None
    first_k = _normalize_name_key(parts[0])
    last_k = _normalize_name_key(parts[-1])
    if not first_k or not last_k:
        return None
    return first_k[0], last_k


# NHL situational ratings (5v5 + special teams), selected by nested walk-forward OOS in
# scripts/eval_nhl_special_teams_oos.py (validation/nhl_special_teams_oos_results.json). Re-run that script before
# changing any NHL_SIT_* constant. With every weight = nhl_xg_weight (0.50) and every k = 1.0 the situational rates
# equal the pooled all-situations formula.
NHL_SITUATIONS: tuple[str, ...] = ("5on5", "5on4", "4on5", "other")
NHL_SIT_W_5V5 = 0.80  # xG weight at 5on5 (split-half reliability 5v5 xG ~0.83-0.87 vs goals ~0.46-0.72)
NHL_SIT_W_ST = 0.50  # xG weight on the power play / penalty kill
NHL_SIT_W_OTHER = 0.50  # xG weight for other situations (EN, 4v4, 3v3)
NHL_SIT_K_PP = 0.5  # shrinkage of the PP (5on4) rates toward the league mean
NHL_SIT_K_PK = 0.5  # shrinkage of the PK (4on5) rates toward the league mean (PK xGA reliability ~0)
NHL_SIT_K_PEN = 1.0  # shrinkage of the PP/PK ice-time shares (penalties drawn/taken): none


def compute_nhl_situational_rates(
    team: dict[str, dict[str, float]],
    league: dict[str, dict[str, float]],
    xg_ratio: float,
    *,
    w_5v5: float = NHL_SIT_W_5V5,
    w_st: float = NHL_SIT_W_ST,
    w_other: float = NHL_SIT_W_OTHER,
    k_pp: float = NHL_SIT_K_PP,
    k_pk: float = NHL_SIT_K_PK,
    k_pen: float = NHL_SIT_K_PEN,
) -> tuple[float, float] | None:
    """
    NHL off/def goal rates per 60 of all-situations ice time, decomposed by situation.

    team[s] = season totals {ice (seconds), xgf, xga, gf, ga} for s in NHL_SITUATIONS; league[s] = means over teams of
    the per-team per-60 rates {xgf60, xga60, gf60, ga60} and of the ice-time share {share}. Each situation's rate is
    w * xG * xg_ratio + (1 - w) * G per 60, shrunk toward the league mean (k = 1 at 5on5 and other), the PP/PK shares
    are shrunk with k_pen (5on5 absorbs the difference) and off/def = sum_s share_s * rate_s.
    Returns None when the team lacks 5on5/PP/PK ice time (callers fall back to the pooled formula).
    """
    t_all = sum(_safe_float((team.get(s) or {}).get("ice")) for s in NHL_SITUATIONS)
    if t_all <= 0.0 or any(_safe_float((team.get(s) or {}).get("ice")) <= 0.0 for s in ("5on5", "5on4", "4on5")):
        return None
    weights = {"5on5": w_5v5, "5on4": w_st, "4on5": w_st, "other": w_other}
    kappas = {"5on5": 1.0, "5on4": k_pp, "4on5": k_pk, "other": 1.0}
    shares = {s: _safe_float((team.get(s) or {}).get("ice")) / t_all for s in NHL_SITUATIONS}
    adj = dict(shares)
    for s in ("5on4", "4on5"):
        adj[s] = league[s]["share"] + k_pen * (shares[s] - league[s]["share"])
    adj["5on5"] = shares["5on5"] + (shares["5on4"] - adj["5on4"]) + (shares["4on5"] - adj["4on5"])
    off = dfn = 0.0
    for s in NHL_SITUATIONS:
        sit = team.get(s) or {}
        ice_h = _safe_float(sit.get("ice")) / 3600.0
        if ice_h <= 0.0:
            continue
        w, k = weights[s], kappas[s]
        r_for = w * (_safe_float(sit.get("xgf")) / ice_h) * xg_ratio + (1.0 - w) * _safe_float(sit.get("gf")) / ice_h
        r_ag = w * (_safe_float(sit.get("xga")) / ice_h) * xg_ratio + (1.0 - w) * _safe_float(sit.get("ga")) / ice_h
        lg_for = w * league[s]["xgf60"] * xg_ratio + (1.0 - w) * league[s]["gf60"]
        lg_ag = w * league[s]["xga60"] * xg_ratio + (1.0 - w) * league[s]["ga60"]
        off += adj[s] * (lg_for + k * (r_for - lg_for))
        dfn += adj[s] * (lg_ag + k * (r_ag - lg_ag))
    return off, dfn


def nhl_league_situational_means(
    teams: dict[str, dict[str, dict[str, float]]],
) -> tuple[dict[str, dict[str, float]], float]:
    """League means over teams of per-team per-60 rates and ice shares by situation, plus xg_ratio (mean GF60 / mean xGF60)."""
    valid = {t: v for t, v in teams.items() if v and sum(_safe_float((v.get(s) or {}).get("ice")) for s in NHL_SITUATIONS) > 0.0}
    lg: dict[str, dict[str, float]] = {}
    for s in NHL_SITUATIONS:
        acc: dict[str, list[float]] = {"xgf60": [], "xga60": [], "gf60": [], "ga60": [], "share": []}
        for v in valid.values():
            t_all = sum(_safe_float((v.get(x) or {}).get("ice")) for x in NHL_SITUATIONS)
            sit = v.get(s) or {}
            ice_h = _safe_float(sit.get("ice")) / 3600.0
            acc["share"].append(_safe_float(sit.get("ice")) / t_all)
            if ice_h > 0.0:
                for k_out, k_in in (("xgf60", "xgf"), ("xga60", "xga"), ("gf60", "gf"), ("ga60", "ga")):
                    acc[k_out].append(_safe_float(sit.get(k_in)) / ice_h)
        lg[s] = {k: (sum(vals) / len(vals) if vals else 0.0) for k, vals in acc.items()}
    gf60: list[float] = []
    xgf60: list[float] = []
    for v in valid.values():
        hrs = sum(_safe_float((v.get(s) or {}).get("ice")) for s in NHL_SITUATIONS) / 3600.0
        gf60.append(sum(_safe_float((v.get(s) or {}).get("gf")) for s in NHL_SITUATIONS) / hrs)
        xgf60.append(sum(_safe_float((v.get(s) or {}).get("xgf")) for s in NHL_SITUATIONS) / hrs)
    xg_ratio = (sum(gf60) / len(gf60)) / max(1.5, sum(xgf60) / len(xgf60)) if valid else 1.0
    return lg, xg_ratio


def _fetch_moneypuck_teams_for_season(season_year: int) -> dict[str, dict[str, Any]]:
    """
    Fetch MoneyPuck team xG, goals, shots, and situational totals (5on5/5on4/4on5/other) for a SINGLE season.
    Strict single-season fetch: NO silent fallback to season_year - 1 and NO >=20-team gate, so Day 0
    and Day 1-3 preseason prior blending never conflates S-1 rows with current-season GP.
    """
    try:
        resp = cffi_requests.get(MONEYPUCK_TEAMS_URL.format(season=season_year), impersonate="chrome", timeout=20)
        if resp.status_code != 200 or len(resp.text) < 200:
            return {}
        by_team_sit: dict[str, dict[str, dict[str, str]]] = {}
        for row in csv.DictReader(io.StringIO(resp.text)):
            raw_team = str(row.get("team") or row.get("name") or "").strip()
            sit = str(row.get("situation") or "").strip()
            if not raw_team or not sit:
                continue
            team = normalize_team_name("NHL", raw_team)
            if team:
                by_team_sit.setdefault(team, {})[sit] = row

        out: dict[str, dict[str, Any]] = {}
        for team, sits in by_team_sit.items():
            all_r = sits.get("all")
            if not all_r:
                continue
            gp = _safe_float(all_r.get("games_played"), 0.0)
            if gp <= 0.0:
                continue
            ice_hrs = max(0.85, _safe_float(all_r.get("iceTime"), gp * 3600.0) / 3600.0)
            gf60 = _safe_float(all_r.get("goalsFor")) / ice_hrs
            ga60 = _safe_float(all_r.get("goalsAgainst")) / ice_hrs
            xgf60 = _safe_float(
                all_r.get("flurryScoreVenueAdjustedxGoalsFor") or all_r.get("xGoalsFor")
            ) / ice_hrs
            xga60 = _safe_float(
                all_r.get("flurryScoreVenueAdjustedxGoalsAgainst") or all_r.get("xGoalsAgainst")
            ) / ice_hrs
            sf60 = _safe_float(all_r.get("shotsOnGoalFor")) / ice_hrs
            sa60 = _safe_float(all_r.get("shotsOnGoalAgainst")) / ice_hrs
            xg_pct = _safe_float(all_r.get("xGoalsPercentage"), 0.50)
            hd_sa_pg = _safe_float(all_r.get("highDangerShotsAgainst")) / gp

            # 5on5 + special teams context
            s5 = sits.get("5on5") or all_r
            s5_hrs = max(0.5, _safe_float(s5.get("iceTime"), ice_hrs * 3600.0 * 0.8) / 3600.0)
            xgf_5v5 = _safe_float(s5.get("flurryScoreVenueAdjustedxGoalsFor") or s5.get("xGoalsFor")) / s5_hrs
            xga_5v5 = _safe_float(s5.get("flurryScoreVenueAdjustedxGoalsAgainst") or s5.get("xGoalsAgainst")) / s5_hrs

            # Penalty Kill (4on5) goals allowed per 60
            pk_r = sits.get("4on5")
            pk_ga60 = 0.0
            if pk_r:
                pk_hrs = max(0.1, _safe_float(pk_r.get("iceTime"), 360.0) / 3600.0)
                pk_ga60 = _safe_float(pk_r.get("goalsAgainst")) / pk_hrs

            # Season totals by situation (5on5 / 5on4 PP / 4on5 PK / other) for compute_nhl_situational_rates.
            sit_totals: dict[str, dict[str, float]] | None = {}
            for s_key in NHL_SITUATIONS:
                s_row = sits.get(s_key)
                if not s_row:
                    sit_totals = None
                    break
                sit_totals[s_key] = {
                    "ice": _safe_float(s_row.get("iceTime")),
                    "xgf": _safe_float(s_row.get("flurryScoreVenueAdjustedxGoalsFor") or s_row.get("xGoalsFor")),
                    "xga": _safe_float(s_row.get("flurryScoreVenueAdjustedxGoalsAgainst") or s_row.get("xGoalsAgainst")),
                    "gf": _safe_float(s_row.get("goalsFor")),
                    "ga": _safe_float(s_row.get("goalsAgainst")),
                }

            out[team] = {
                "gp": gp,
                "ice_hrs": ice_hrs,
                "gf60": gf60,
                "ga60": ga60,
                "xgf60": xgf60,
                "xga60": xga60,
                "xgf_5v5": xgf_5v5,
                "xga_5v5": xga_5v5,
                "sf60": sf60,
                "sa60": sa60,
                "xg_pct": xg_pct,
                "hd_sa_pg": hd_sa_pg,
                "pk_ga60": pk_ga60,
                "sits": sit_totals,
            }
        if out:
            logger.info("Loaded MoneyPuck NHL team xG stats for %d teams (season %d).", len(out), season_year)
        return out
    except Exception as exc:
        logger.warning("MoneyPuck NHL teams fetch failed for %d: %s", season_year, exc)
        return {}


def _fetch_moneypuck_teams(season_year: int) -> dict[str, dict[str, Any]]:
    """Fetch MoneyPuck team xG/goals stats with S-1 fallback when <20 teams (used by defensive_context)."""
    for yr in (season_year, season_year - 1):
        out = _fetch_moneypuck_teams_for_season(yr)
        if len(out) >= 20:
            return out
    return {}


def _fetch_moneypuck_goalies(season_year: int) -> list[dict[str, Any]]:
    """Fetch MoneyPuck NHL goalie GSAx/60, Save%, and ice time across all situations."""
    now_iso = datetime.now(timezone.utc).isoformat()
    for yr in (season_year, season_year - 1):
        try:
            resp = cffi_requests.get(MONEYPUCK_GOALIES_URL.format(season=yr), impersonate="chrome", timeout=20)
            if resp.status_code != 200 or len(resp.text) < 1000:
                continue
            by_team: dict[str, list[dict[str, Any]]] = {}
            for row in csv.DictReader(io.StringIO(resp.text)):
                if str(row.get("situation") or "").strip() != "all":
                    continue
                raw_team = str(row.get("team") or "").strip()
                name = str(row.get("name") or "").strip()
                if not raw_team or not name:
                    continue
                team = normalize_team_name("NHL", raw_team)
                if not team:
                    continue
                gp = int(_safe_float(row.get("games_played"), 0.0))
                ice_sec = _safe_float(row.get("icetime"), 0.0)
                if gp <= 0 or ice_sec < 600.0:
                    continue
                xgoals = _safe_float(row.get("xGoals"), 0.0)
                goals = _safe_float(row.get("goals"), 0.0)
                ongoal = _safe_float(row.get("ongoal"), 0.0)
                ice_hrs = max(0.25, ice_sec / 3600.0)
                # Empirical Bayes shrinkage on GSAx/60 toward 0 (prior weight = 8 full games)
                raw_gsax_60 = (xgoals - goals) / ice_hrs
                shrink = ice_hrs / (ice_hrs + 8.0)
                gsax_60 = round(max(-0.90, min(0.90, raw_gsax_60 * shrink)), 3)
                save_pct = round(1.0 - (goals / ongoal), 4) if ongoal > 0 else None
                by_team.setdefault(team, []).append(
                    {
                        "team": team,
                        "goalie_name": name,
                        "is_starter": 0,
                        "games_played": gp,
                        "icetime_sec": round(ice_sec, 1),
                        "gsax_per_60": gsax_60,
                        "save_pct": save_pct,
                        "updated_at": now_iso,
                    }
                )
            records: list[dict[str, Any]] = []
            for team, glist in by_team.items():
                glist.sort(key=lambda g: g["icetime_sec"], reverse=True)
                if glist:
                    glist[0]["is_starter"] = 1
                records.extend(glist)
            if records:
                logger.info("Loaded MoneyPuck NHL goalie GSAx metrics for %d goalies (season %d).", len(records), yr)
                return records
        except Exception as exc:
            logger.warning("MoneyPuck NHL goalies fetch failed for %d: %s", yr, exc)
    return []


def _fetch_nhl_api_team_summary(season_id: str) -> dict[str, dict[str, float]]:
    """Cloud-safe official NHL REST API team summary (GF/G, GA/G, Shots, PP%, PK%)."""
    try:
        data = fetch_nhl_stats_rest_summary("team", season_id).get("data") or []
        out: dict[str, dict[str, float]] = {}
        for row in data:
            raw_team = str(row.get("teamFullName") or "").strip()
            team = normalize_team_name("NHL", raw_team)
            if not team:
                continue
            gp = _safe_float(row.get("gamesPlayed"), 0.0)
            if gp <= 0.0:
                continue
            out[team] = {
                "gp": gp,
                "gf_pg": _safe_float(row.get("goalsForPerGame"), 3.0),
                "ga_pg": _safe_float(row.get("goalsAgainstPerGame"), 3.0),
                "sf_pg": _safe_float(row.get("shotsForPerGame"), 29.0),
                "sa_pg": _safe_float(row.get("shotsAgainstPerGame"), 29.0),
                "pp_pct": _safe_float(row.get("powerPlayPct"), 0.21) * 100.0,
                "pk_pct": _safe_float(row.get("penaltyKillPct"), 0.79) * 100.0,
            }
        logger.info("Loaded official NHL API team summary for %d teams (%s).", len(out), season_id)
        return out
    except Exception as exc:
        logger.warning("NHL API team summary fetch failed: %s", exc)
        return {}


def _fetch_nhl_recent_games_and_rest(days_back: int = 30) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    Fetch recent regular-season NHL game results from api-web.nhle.com to compute:
      1. Weighted matchups for SOS Bayesian Ridge goal ratings
      2. Exact rest_days per team (0 = Back-to-Back) relative to today ET
    """
    et_today = datetime.now(ZoneInfo("America/New_York")).date()
    matchups: list[dict[str, Any]] = []
    last_played: dict[str, date] = {}
    seen_ids: set[int] = set()

    for offset in range(1, days_back + 1):
        d = et_today - timedelta(days=offset)
        d_str = d.strftime("%Y-%m-%d")
        try:
            resp = cffi_requests.get(NHL_SCORE_BY_DATE_URL.format(date_str=d_str), impersonate="chrome", timeout=10)
            if resp.status_code != 200:
                continue
            games = resp.json().get("games") or []
        except Exception:
            continue

        for g in games:
            gid = g.get("id")
            if gid in seen_ids:
                continue
            # gameType 2 = regular season, 3 = playoffs
            if g.get("gameType") not in (2, 3):
                continue
            state = str(g.get("gameState") or "").upper()
            if state not in ("OFF", "FINAL"):
                continue
            ht_raw = (g.get("homeTeam") or {}).get("abbrev") or ""
            at_raw = (g.get("awayTeam") or {}).get("abbrev") or ""
            ht = normalize_team_name("NHL", str(ht_raw))
            at = normalize_team_name("NHL", str(at_raw))
            hs = (g.get("homeTeam") or {}).get("score")
            as_ = (g.get("awayTeam") or {}).get("score")
            if not ht or not at or hs is None or as_ is None:
                continue
            seen_ids.add(gid)
            if ht not in last_played or d > last_played[ht]:
                last_played[ht] = d
            if at not in last_played or d > last_played[at]:
                last_played[at] = d
            # Recent 12 days get 1.5x weight for SOS Ridge.
            # Strip the +1 OT/SO deciding goal for regulation-only SOS Ridge inputs so OT/SO is modeled
            # strictly once by the Poisson+OT/EN engine (keep final home_goals/away_goals for L10 display).
            last_period = str(
                (g.get("gameOutcome") or {}).get("lastPeriodType")
                or (g.get("periodDescriptor") or {}).get("periodType")
                or "REG"
            ).upper()
            is_ot_so = last_period in ("OT", "SO")
            if is_ot_so and float(hs) != float(as_):
                reg_tie = float(min(float(hs), float(as_)))
                reg_hs, reg_as = reg_tie, reg_tie
            else:
                reg_hs, reg_as = float(hs), float(as_)
            wt = 1.5 if offset <= 12 else 1.0
            matchups.append(
                {
                    "game_date": d_str,
                    "home_team": ht,
                    "away_team": at,
                    "home_goals": float(hs),
                    "away_goals": float(as_),
                    "reg_home_goals": reg_hs,
                    "reg_away_goals": reg_as,
                    "is_ot_so": is_ot_so,
                    "weight": wt,
                }
            )

    rest_map: dict[str, int] = {}
    for team, played_d in last_played.items():
        rest_map[team] = max(0, min((et_today - played_d).days - 1, 7))

    return matchups, rest_map


def extract_nhl_recent_games(
    matchups: list[dict[str, Any]],
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Extract the most recent `limit` completed NHL games per team from api-web.nhle.com matchups."""
    if not matchups or limit <= 0:
        return []
    now_iso = datetime.now(timezone.utc).isoformat()
    by_team: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}

    for m in matchups:
        gd = str(m.get("game_date") or "").strip()
        ht = str(m.get("home_team") or "").strip()
        at = str(m.get("away_team") or "").strip()
        if not gd or not ht or not at:
            continue
        try:
            hs = int(round(float(m["home_goals"])))
            as_ = int(round(float(m["away_goals"])))
        except (KeyError, TypeError, ValueError):
            continue
        by_team.setdefault(ht, {})[(gd, at)] = {
            "sport": "NHL",
            "team": ht,
            "game_date": gd,
            "opponent": at,
            "is_home": 1,
            "team_score": hs,
            "opp_score": as_,
            "updated_at": now_iso,
        }
        by_team.setdefault(at, {})[(gd, ht)] = {
            "sport": "NHL",
            "team": at,
            "game_date": gd,
            "opponent": ht,
            "is_home": 0,
            "team_score": as_,
            "opp_score": hs,
            "updated_at": now_iso,
        }

    records: list[dict[str, Any]] = []
    for entries in by_team.values():
        ordered = sorted(entries.values(), key=lambda r: (r["game_date"], r["opponent"]), reverse=True)[:limit]
        records.extend(ordered)
    return records


def fetch_nhl_confirmed_goalies(db_path: Path | None = None) -> int:
    """
    Inspect today + tomorrow ET NHL games on api-web.nhle.com/v1/gamecenter/{id}/landing
    to capture confirmed starting goalies (when posted pre-game) or team #1 starter, matched
    against MoneyPuck GSAx/60 in nhl_team_goalies, and upsert into nhl_game_goalies.
    """
    init_db(db_path=db_path)
    et_today = datetime.now(ZoneInfo("America/New_York")).date()

    with db_session(db_path=db_path, read_only=True) as conn:
        sched_rows = conn.execute(
            """
            SELECT game_id, home_team, away_team, commence_time
            FROM games
            WHERE sport = 'NHL' AND status IN ('scheduled', 'live')
            """
        ).fetchall()
        goalie_rows = conn.execute(
            "SELECT team, goalie_name, is_starter, games_played, gsax_per_60, save_pct FROM nhl_team_goalies ORDER BY icetime_sec DESC"
        ).fetchall()

    if not sched_rows:
        return 0

    # Map (team, normalized_name) -> goalie stats, (team, first_initial, last_name) -> goalie stats, & team -> starter
    team_goalie_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    team_initial_last_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    team_lastname_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    team_starter: dict[str, dict[str, Any]] = {}
    for gr in goalie_rows:
        d = dict(gr)
        team = d["team"]
        gname = d["goalie_name"]
        team_goalie_lookup[(team, _normalize_name_key(gname))] = d
        il_key = _initial_lastname_key(gname)
        if il_key is not None:
            team_initial_last_lookup.setdefault((team, il_key[0], il_key[1]), d)
        last = gname.split()[-1] if gname.split() else gname
        team_lastname_lookup.setdefault((team, _normalize_name_key(last)), d)
        if team not in team_starter or int(d["is_starter"]) == 1:
            team_starter[team] = d

    # Index scheduled DB games by (home_team, away_team, et_date) and fallback (home_team, away_team)
    et_tz = ZoneInfo("America/New_York")
    db_by_pair_date: dict[tuple[str, str, date], str] = {}
    db_by_pair: dict[tuple[str, str], str] = {}
    for sr in sched_rows:
        ht, at, gid = sr["home_team"], sr["away_team"], sr["game_id"]
        db_by_pair.setdefault((ht, at), gid)
        try:
            gd = datetime.fromisoformat(str(sr["commence_time"]).replace("Z", "+00:00")).astimezone(et_tz).date()
            db_by_pair_date[(ht, at, gd)] = gid
        except Exception:
            continue

    upserts: list[dict[str, Any]] = []
    now_iso = datetime.now(timezone.utc).isoformat()

    for offset in (0, 1):
        d = et_today + timedelta(days=offset)
        try:
            sc_resp = cffi_requests.get(
                NHL_SCORE_BY_DATE_URL.format(date_str=d.strftime("%Y-%m-%d")),
                impersonate="chrome",
                timeout=12,
            )
            if sc_resp.status_code != 200:
                continue
            nhl_games = sc_resp.json().get("games") or []
        except Exception:
            continue

        for ng in nhl_games:
            nhl_gid = ng.get("id")
            ht = normalize_team_name("NHL", str((ng.get("homeTeam") or {}).get("abbrev") or ""))
            at = normalize_team_name("NHL", str((ng.get("awayTeam") or {}).get("abbrev") or ""))
            db_gid = db_by_pair_date.get((ht, at, d)) or db_by_pair.get((ht, at))
            if not db_gid or not nhl_gid:
                continue

            # Query official free NHL gamecenter endpoints for confirmed/probable goalies:
            # is_confirmed=1 ONLY when an official NHL source explicitly sets starter=True / isStarter=True
            # (boxscore playerByGameStats.*.goalies or landing matchup.goalieComparison.*.leaders).
            # leaders[0] without an explicit starter flag ALWAYS stays probable (is_confirmed=0).
            confirmed_map: dict[str, tuple[str, bool, float | None, int]] = {}
            gstate = str(ng.get("gameState") or "").upper()
            leaders_by_id: dict[int, str] = {}
            gcomp: dict[str, Any] = {}
            try:
                l_resp = cffi_requests.get(
                    NHL_GAMECENTER_LANDING_URL.format(nhl_game_id=nhl_gid),
                    impersonate="chrome",
                    timeout=10,
                )
                if l_resp.status_code == 200:
                    land = l_resp.json()
                    gstate = str(land.get("gameState") or gstate).upper()
                    matchup = land.get("matchup") or {}
                    gcomp = matchup.get("goalieComparison") or {}
                    for side_key in ("homeTeam", "awayTeam"):
                        for ld in (gcomp.get(side_key) or {}).get("leaders") or []:
                            pid = ld.get("playerId")
                            fname = (ld.get("firstName") or {}).get("default") or ""
                            lname = (ld.get("lastName") or {}).get("default") or ""
                            full_ld = f"{fname} {lname}".strip() or (ld.get("name") or {}).get("default") or ""
                            if pid is not None and full_ld:
                                leaders_by_id[int(pid)] = full_ld
            except Exception as exc:
                logger.debug("NHL gamecenter landing lookup skipped for %s: %s", nhl_gid, exc)

            # A finished game (NHL OFF/FINAL while Action Network still lists it as live) has no boxscore starter lookup
            # and would fall back to leaders/max(gamesPlayed) with is_confirmed=0, overwriting the real starter: skip it.
            if gstate in ("OFF", "FINAL"):
                continue

            # Official NHL boxscore exposes boolean `starter: true` once pregame/live starting goalies are official
            box_goalies_by_side: dict[str, list[dict[str, Any]]] = {}
            if gstate in ("PRE", "LIVE", "CRIT"):
                try:
                    b_resp = cffi_requests.get(
                        NHL_GAMECENTER_BOXSCORE_URL.format(nhl_game_id=nhl_gid),
                        impersonate="chrome",
                        timeout=10,
                    )
                    if b_resp.status_code == 200:
                        pbg = (b_resp.json() or {}).get("playerByGameStats") or {}
                        for side_key in ("homeTeam", "awayTeam"):
                            side_g = (pbg.get(side_key) or {}).get("goalies") or []
                            if isinstance(side_g, list):
                                box_goalies_by_side[side_key] = side_g
                except Exception as exc:
                    logger.debug("NHL gamecenter boxscore lookup skipped for %s: %s", nhl_gid, exc)

            for side_key, team_name in (("homeTeam", ht), ("awayTeam", at)):
                box_starter = next(
                    (bg for bg in box_goalies_by_side.get(side_key, []) if bg.get("starter") is True),
                    None,
                )
                if box_starter is not None:
                    pid = box_starter.get("playerId")
                    raw_box_name = (box_starter.get("name") or {}).get("default") or ""
                    full_g = leaders_by_id.get(int(pid), "") if pid is not None else ""
                    if not full_g and raw_box_name:
                        il_key = _initial_lastname_key(raw_box_name)
                        matched_mp = (
                            team_goalie_lookup.get((team_name, _normalize_name_key(raw_box_name)))
                            or (team_initial_last_lookup.get((team_name, il_key[0], il_key[1])) if il_key else None)
                            or team_lastname_lookup.get((team_name, _normalize_name_key(raw_box_name.split()[-1])))
                        )
                        full_g = matched_mp["goalie_name"] if matched_mp else raw_box_name
                    sv = box_starter.get("savePctg")
                    if full_g:
                        confirmed_map[team_name] = (
                            full_g,
                            True,
                            float(sv) if sv is not None else None,
                            0,
                        )
                        continue

                leaders = (gcomp.get(side_key) or {}).get("leaders") or []
                if leaders:
                    explicit = next(
                        (
                            ld
                            for ld in leaders
                            if ld.get("starter") is True or ld.get("isStarter") is True
                        ),
                        None,
                    )
                    if explicit is not None:
                        chosen = explicit
                        is_conf = True
                    elif gstate in ("PRE", "LIVE"):
                        # leaders[0] has NO official starter confirmation -> probable only (is_confirmed=0)
                        chosen = leaders[0]
                        is_conf = False
                    else:
                        chosen = max(leaders, key=lambda ld: int(ld.get("gamesPlayed") or 0))
                        is_conf = False
                    fname = (chosen.get("firstName") or {}).get("default") or ""
                    lname = (chosen.get("lastName") or {}).get("default") or ""
                    full_g = f"{fname} {lname}".strip() or (chosen.get("name") or {}).get("default") or ""
                    sv = chosen.get("savePctg")
                    gp = int(chosen.get("gamesPlayed") or 0)
                    if full_g:
                        confirmed_map[team_name] = (
                            full_g,
                            is_conf,
                            float(sv) if sv is not None else None,
                            gp,
                        )

            for team_name in (ht, at):
                if team_name in confirmed_map:
                    gname, is_conf, sv_api, gp_api = confirmed_map[team_name]
                    il_key = _initial_lastname_key(gname)
                    mp_g = (
                        team_goalie_lookup.get((team_name, _normalize_name_key(gname)))
                        or (team_initial_last_lookup.get((team_name, il_key[0], il_key[1])) if il_key else None)
                        or team_lastname_lookup.get((team_name, _normalize_name_key(gname.split()[-1])))
                    )
                    gsax_60 = float(mp_g["gsax_per_60"]) if mp_g else 0.0
                    sv_pct = float(mp_g["save_pct"]) if (mp_g and mp_g.get("save_pct") is not None) else sv_api
                    gp = int(mp_g["games_played"]) if mp_g else gp_api
                elif team_name in team_starter:
                    st_g = team_starter[team_name]
                    gname = st_g["goalie_name"]
                    is_conf = False
                    gsax_60 = float(st_g["gsax_per_60"])
                    sv_pct = st_g.get("save_pct")
                    gp = int(st_g.get("games_played") or 0)
                else:
                    continue

                upserts.append(
                    {
                        "game_id": db_gid,
                        "team": team_name,
                        "goalie_name": gname,
                        "is_confirmed": 1 if is_conf else 0,
                        "gsax_per_60": round(gsax_60, 3),
                        "save_pct": round(float(sv_pct), 4) if sv_pct is not None else None,
                        "games_played": gp,
                        "updated_at": now_iso,
                    }
                )

    if upserts:
        with db_session(db_path=db_path) as conn:
            conn.executemany(
                """
                INSERT INTO nhl_game_goalies (
                    game_id, team, goalie_name, is_confirmed, gsax_per_60, save_pct, games_played, updated_at
                ) VALUES (
                    :game_id, :team, :goalie_name, :is_confirmed, :gsax_per_60, :save_pct, :games_played, :updated_at
                )
                ON CONFLICT(game_id, team) DO UPDATE SET
                    goalie_name = excluded.goalie_name,
                    is_confirmed = excluded.is_confirmed,
                    gsax_per_60 = excluded.gsax_per_60,
                    save_pct = excluded.save_pct,
                    games_played = excluded.games_played,
                    updated_at = excluded.updated_at
                WHERE NOT (nhl_game_goalies.is_confirmed = 1 AND excluded.is_confirmed = 0)
                """,
                upserts,
            )

    logger.info("Upserted %d NHL game goalie entries.", len(upserts))
    return len(upserts)


def compute_nhl_team_ratings(
    cur_mp: dict[str, dict[str, Any]] | None = None,
    prev_mp: dict[str, dict[str, Any]] | None = None,
    cur_ns: dict[str, dict[str, float]] | None = None,
    prev_ns: dict[str, dict[str, float]] | None = None,
    *,
    rest_map: dict[str, int] | None = None,
    now_iso: str | None = None,
    xg_w: float | None = None,
    ramp_games: float = NHL_PRESEASON_PRIOR_RAMP_GAMES,
    carryover: float = NHL_PRESEASON_PRIOR_CARRYOVER,
    lg_stabilize_team_games: float = NHL_LEAGUE_AVG_STABILIZE_TEAM_GAMES,
) -> list[dict[str, Any]]:
    """
    Build NHL `team_stats` records blending current-season rates (situational 5v5/PP/PK when >=20 teams
    have situational totals, pooled all-situations fallback otherwise) with the regressed S-1 preseason
    prior via linear ramp `w_cur = min(1.0, gp / ramp_games)` toward `eff_lg + carryover * (prev_rate - prev_lg)`,
    with zero 32-day SOS Ridge blend (`NHL_SOS_RIDGE_WEIGHT = 0.0`).

    Handles Day 0 (gp==0), Day 1-3 (<20 teams), expansion teams (no S-1 -> shrink to league average),
    relocated franchises (`ARI -> Utah Mammoth` via canonical names), and degraded NHL API goals-only mode
    when current-season MoneyPuck is unavailable mid-season (`max_ns_gp >= 3.0`).
    """
    cur_mp = cur_mp or {}
    prev_mp = prev_mp or {}
    cur_ns = cur_ns or {}
    prev_ns = prev_ns or {}
    rest_lookup = rest_map or {}
    ts_iso = now_iso or datetime.now(timezone.utc).isoformat()
    xg_weight = float(settings.nhl_xg_weight if xg_w is None else xg_w)

    max_ns_gp = max((float(v.get("gp", 0.0)) for v in cur_ns.values()), default=0.0)
    use_mp = bool(cur_mp) or (bool(prev_mp) and max_ns_gp < 3.0)

    records: list[dict[str, Any]] = []
    if use_mp:
        def _mp_wt(v: dict[str, Any]) -> float:
            w = float(v.get("ice_hrs") or v.get("gp") or 1.0)
            return w if w > 0.0 else 1.0

        prev_rates: dict[str, tuple[float, float, float, float]] = {}
        prev_lg = 3.05
        prev_xg_ratio = 1.0
        prev_sit_lg: dict[str, dict[str, float]] = {}
        prev_sit_xgr = 1.0
        prev_lg_pace = 59.0
        if prev_mp:
            p_tot_w = sum(_mp_wt(v) for v in prev_mp.values())
            prev_lg_pool = sum(0.5 * (v["gf60"] + v["ga60"]) * _mp_wt(v) for v in prev_mp.values()) / p_tot_w
            prev_lg_xg = sum(0.5 * (v["xgf60"] + v["xga60"]) * _mp_wt(v) for v in prev_mp.values()) / p_tot_w
            prev_xg_ratio = prev_lg_pool / max(1.5, prev_lg_xg)
            prev_lg_pace = sum((v["sf60"] + v["sa60"]) * _mp_wt(v) for v in prev_mp.values()) / p_tot_w

            prev_sit_teams = {t: v["sits"] for t, v in prev_mp.items() if v.get("sits")}
            if len(prev_sit_teams) >= 20:
                prev_sit_lg, prev_sit_xgr = nhl_league_situational_means(prev_sit_teams)
            else:
                prev_sit_xgr = prev_xg_ratio

            lg_acc = 0.0
            for t, v in prev_mp.items():
                sit_r = (
                    compute_nhl_situational_rates(v["sits"], prev_sit_lg, prev_sit_xgr)
                    if prev_sit_lg and v.get("sits")
                    else None
                )
                if sit_r is not None:
                    po, pd = sit_r
                else:
                    po = xg_weight * (v["xgf60"] * prev_xg_ratio) + (1.0 - xg_weight) * v["gf60"]
                    pd = xg_weight * (v["xga60"] * prev_xg_ratio) + (1.0 - xg_weight) * v["ga60"]
                prev_rates[t] = (po, pd, float(v["sf60"] + v["sa60"]), float(v.get("xg_pct", 0.50)))
                lg_acc += 0.5 * (po + pd) * _mp_wt(v)
            prev_lg = lg_acc / p_tot_w

        cur_tot_gp = sum(float(v.get("gp", 0.0)) for v in cur_mp.values())
        w_lg = min(1.0, cur_tot_gp / lg_stabilize_team_games) if prev_mp else 1.0

        cur_rates: dict[str, tuple[float, float]] = {}
        if cur_mp:
            c_tot_w = sum(_mp_wt(v) for v in cur_mp.values())
            cur_lg_pool = sum(0.5 * (v["gf60"] + v["ga60"]) * _mp_wt(v) for v in cur_mp.values()) / c_tot_w
            cur_lg_xg = sum(0.5 * (v["xgf60"] + v["xga60"]) * _mp_wt(v) for v in cur_mp.values()) / c_tot_w
            cur_xg_ratio_raw = cur_lg_pool / max(1.5, cur_lg_xg)
            eff_xg_ratio = w_lg * cur_xg_ratio_raw + (1.0 - w_lg) * prev_xg_ratio

            cur_sit_teams = {t: v["sits"] for t, v in cur_mp.items() if v.get("sits")}
            if len(cur_sit_teams) >= 20:
                cur_sit_lg, cur_sit_xgr_raw = nhl_league_situational_means(cur_sit_teams)
                eff_sit_xgr = (
                    (w_lg * cur_sit_xgr_raw + (1.0 - w_lg) * prev_sit_xgr)
                    if prev_sit_lg
                    else cur_sit_xgr_raw
                )
            else:
                cur_sit_lg = {}
                eff_sit_xgr = eff_xg_ratio

            cur_lg_acc = 0.0
            cur_w_acc = 0.0
            for t, mp in cur_mp.items():
                if float(mp.get("gp", 0.0)) <= 0.0:
                    continue
                sit_r = (
                    compute_nhl_situational_rates(mp["sits"], cur_sit_lg, eff_sit_xgr)
                    if cur_sit_lg and mp.get("sits")
                    else None
                )
                if sit_r is not None:
                    co, cd = sit_r
                else:
                    co = xg_weight * (mp["xgf60"] * eff_xg_ratio) + (1.0 - xg_weight) * mp["gf60"]
                    cd = xg_weight * (mp["xga60"] * eff_xg_ratio) + (1.0 - xg_weight) * mp["ga60"]
                cur_rates[t] = (co, cd)
                wt = _mp_wt(mp)
                cur_lg_acc += 0.5 * (co + cd) * wt
                cur_w_acc += wt
            cur_lg_raw = (cur_lg_acc / cur_w_acc) if cur_w_acc > 0.0 else prev_lg
        else:
            cur_lg_raw = prev_lg

        eff_lg = w_lg * cur_lg_raw + (1.0 - w_lg) * prev_lg

        for team in sorted(set(cur_mp.keys()) | set(prev_mp.keys())):
            if team in prev_rates:
                po, pd, pp, px = prev_rates[team]
                prior_off = eff_lg + carryover * (po - prev_lg)
                prior_def = eff_lg + carryover * (pd - prev_lg)
                prior_pace = pp
                prior_xg_pct = 0.50 + carryover * (px - 0.50)
            else:
                prior_off = eff_lg
                prior_def = eff_lg
                prior_pace = prev_lg_pace
                prior_xg_pct = 0.50

            mp = cur_mp.get(team)
            gp = float(mp.get("gp", 0.0)) if mp else 0.0
            if mp and gp > 0.0 and team in cur_rates:
                cur_off, cur_def = cur_rates[team]
                w_cur = min(1.0, gp / ramp_games) if ramp_games > 0.0 else 1.0
                off_rate = w_cur * cur_off + (1.0 - w_cur) * prior_off
                def_rate = w_cur * cur_def + (1.0 - w_cur) * prior_def
                pace = w_cur * float(mp["sf60"] + mp["sa60"]) + (1.0 - w_cur) * prior_pace
                xg_pct = w_cur * float(mp.get("xg_pct", 0.50)) + (1.0 - w_cur) * prior_xg_pct
            else:
                off_rate, def_rate, pace, xg_pct = prior_off, prior_def, prior_pace, prior_xg_pct

            records.append(
                {
                    "sport": "NHL",
                    "team": team,
                    "updated_at": ts_iso,
                    "off_metric": round(off_rate, 3),
                    "def_metric": round(def_rate, 3),
                    "net_metric": round(off_rate - def_rate, 3),
                    "pace_or_tempo": round(pace, 2),
                    "rest_days": rest_lookup.get(team, 1),
                    "injury_flag": 0,
                    "success_rate": round(xg_pct, 4),
                }
            )
        return records

    # Degraded fallback mode: official NHL REST API goals-only summary (cur_ns + prev_ns S-1 prior)
    if not cur_ns and not prev_ns:
        return []

    def _ns_wt(v: dict[str, float]) -> float:
        w = float(v.get("gp") or 1.0)
        return w if w > 0.0 else 1.0

    prev_ns_lg = 3.05
    prev_ns_pace = 58.0
    if prev_ns:
        p_w = sum(_ns_wt(v) for v in prev_ns.values())
        prev_ns_lg = sum(0.5 * (v["gf_pg"] + v["ga_pg"]) * _ns_wt(v) for v in prev_ns.values()) / p_w
        prev_ns_pace = sum((v["sf_pg"] + v["sa_pg"]) * _ns_wt(v) for v in prev_ns.values()) / p_w

    cur_ns_tot_gp = sum(float(v.get("gp", 0.0)) for v in cur_ns.values())
    if cur_ns:
        c_w = sum(_ns_wt(v) for v in cur_ns.values())
        cur_ns_lg_raw = sum(0.5 * (v["gf_pg"] + v["ga_pg"]) * _ns_wt(v) for v in cur_ns.values()) / c_w
    else:
        cur_ns_lg_raw = prev_ns_lg

    w_lg = min(1.0, cur_ns_tot_gp / lg_stabilize_team_games) if prev_ns else 1.0
    eff_lg = w_lg * cur_ns_lg_raw + (1.0 - w_lg) * prev_ns_lg

    for team in sorted(set(cur_ns.keys()) | set(prev_ns.keys())):
        pns = prev_ns.get(team)
        if pns:
            prior_off = eff_lg + carryover * (float(pns["gf_pg"]) - prev_ns_lg)
            prior_def = eff_lg + carryover * (float(pns["ga_pg"]) - prev_ns_lg)
            prior_pace = float(pns["sf_pg"] + pns["sa_pg"])
            prior_xg = float(pns["sf_pg"]) / max(1.0, prior_pace)
            prior_xg_pct = 0.50 + carryover * (prior_xg - 0.50)
        else:
            prior_off = eff_lg
            prior_def = eff_lg
            prior_pace = prev_ns_pace
            prior_xg_pct = 0.50

        ns = cur_ns.get(team)
        gp = float(ns.get("gp", 0.0)) if ns else 0.0
        if ns and gp > 0.0:
            w_cur = min(1.0, gp / ramp_games) if ramp_games > 0.0 else 1.0
            off_rate = w_cur * float(ns["gf_pg"]) + (1.0 - w_cur) * prior_off
            def_rate = w_cur * float(ns["ga_pg"]) + (1.0 - w_cur) * prior_def
            cur_pace = float(ns["sf_pg"] + ns["sa_pg"])
            cur_xg_pct = float(ns["sf_pg"]) / max(1.0, cur_pace)
            pace = w_cur * cur_pace + (1.0 - w_cur) * prior_pace
            xg_pct = w_cur * cur_xg_pct + (1.0 - w_cur) * prior_xg_pct
        else:
            off_rate, def_rate, pace, xg_pct = prior_off, prior_def, prior_pace, prior_xg_pct

        records.append(
            {
                "sport": "NHL",
                "team": team,
                "updated_at": ts_iso,
                "off_metric": round(off_rate, 3),
                "def_metric": round(def_rate, 3),
                "net_metric": round(off_rate - def_rate, 3),
                "pace_or_tempo": round(pace, 2),
                "rest_days": rest_lookup.get(team, 1),
                "injury_flag": 0,
                "success_rate": round(xg_pct, 4),
            }
        )
    return records


def ingest_nhl_stats(season_year: int | None = None, db_path: Path | None = None) -> int:
    """
    Ingest live NHL team & goalie metrics (MoneyPuck situational 5v5/PP/PK xG + GSAx primary, official NHL REST API fallback)
    blended with the regressed S-1 preseason prior (LIN40_r90) and B2B rest / L10 recent games.
    """
    init_db(db_path=db_path)
    target_yr = season_year or current_nhl_season_year()
    prev_yr = target_yr - 1
    season_id = f"{target_yr}{target_yr + 1}"
    prev_season_id = f"{prev_yr}{prev_yr + 1}"

    cur_mp = _fetch_moneypuck_teams_for_season(target_yr)
    prev_mp = _fetch_moneypuck_teams_for_season(prev_yr)
    mp_goalies = _fetch_moneypuck_goalies(target_yr)
    cur_ns = _fetch_nhl_api_team_summary(season_id)
    max_ns_gp = max((float(v.get("gp", 0.0)) for v in cur_ns.values()), default=0.0)
    need_prev_ns = (not cur_mp and not prev_mp) or (not cur_mp and max_ns_gp >= 3.0)
    prev_ns = _fetch_nhl_api_team_summary(prev_season_id) if need_prev_ns else {}

    # Kept strictly for team_recent_games (L10 display requires 31-39d at p90-p95) and rest_days (B2B).
    # 32-day SOS Ridge blend is retired (NHL_SOS_RIDGE_WEIGHT = 0.0).
    recent_matchups, rest_map = _fetch_nhl_recent_games_and_rest(days_back=32)
    recent_games = extract_nhl_recent_games(recent_matchups, limit=10)

    now_iso = datetime.now(timezone.utc).isoformat()
    records = compute_nhl_team_ratings(
        cur_mp=cur_mp,
        prev_mp=prev_mp,
        cur_ns=cur_ns,
        prev_ns=prev_ns,
        rest_map=rest_map,
        now_iso=now_iso,
        xg_w=settings.nhl_xg_weight,
    )
    if not records:
        logger.warning("No NHL team stats available from MoneyPuck or NHL API.")
        return 0

    # Cross-check local SQLite games table so teams that played yesterday ET are flagged B2B (rest_days=0)
    et_tz = ZoneInfo("America/New_York")
    et_today = datetime.now(et_tz).date()
    et_yesterday = et_today - timedelta(days=1)

    with db_session(db_path=db_path) as conn:
        recent_db_games = conn.execute(
            "SELECT home_team, away_team, commence_time FROM games WHERE sport = 'NHL'"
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

        if mp_goalies:
            conn.execute("DELETE FROM nhl_team_goalies")
            conn.executemany(
                """
                INSERT INTO nhl_team_goalies (
                    team, goalie_name, is_starter, games_played, icetime_sec, gsax_per_60, save_pct, updated_at
                ) VALUES (
                    :team, :goalie_name, :is_starter, :games_played, :icetime_sec, :gsax_per_60, :save_pct, :updated_at
                )
                """,
                mp_goalies,
            )

        if recent_games:
            conn.execute("DELETE FROM team_recent_games WHERE sport = 'NHL'")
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

    logger.info(
        "Ingested %d NHL team_stats rows (S-1 prior R=%.0f/rho=%.2f, cur_mp=%d, prev_mp=%d, goalies=%d, recent=%d).",
        len(records),
        NHL_PRESEASON_PRIOR_RAMP_GAMES,
        NHL_PRESEASON_PRIOR_CARRYOVER,
        len(cur_mp),
        len(prev_mp),
        len(mp_goalies),
        len(recent_games),
    )
    return len(records)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    n = ingest_nhl_stats()
    g = fetch_nhl_confirmed_goalies()
    print(f"NHL team_stats stored: {n} | game goalies upserted: {g}")
