"""Statistical Fair Line calculator for NFL (EPA/play) and NBA (Net Rating, Pace, B2B/Travel, Neutral Site, Weather, Injuries)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config.settings import settings
from db.database import db_session
from ingestors.game_context import compute_nfl_extreme_weather_total_adj, nba_timezone_delta

MAX_NFL_INJURY_CAP = 4.5
MAX_NBA_INJURY_CAP = 5.0

# Standard Bayesian shrinkage toward league average to prevent small-sample 4-10 game noise
NBA_NET_RATING_SHRINKAGE = 0.78
NBA_PACE_LEAGUE_AVG = 99.2
NBA_PACE_SHRINKAGE = 0.75
NBA_B2B_TRAVEL_PENALTY = 0.5

NFL_EPA_SHRINKAGE = 0.78
NFL_TOTAL_EPA_SHRINKAGE = 0.65


@dataclass(frozen=True)
class FairLineResult:
    sport: str
    home_team: str
    away_team: str
    fair_home_spread: float  # Negative = Home favored, Positive = Home underdog
    expected_home_margin: float
    fair_total: float | None
    home_rest_days: int
    away_rest_days: int
    rest_adjustment: float
    components: dict[str, float]
    home_injury_flag: bool = False
    away_injury_flag: bool = False
    home_injury_impact: float = 0.0
    away_injury_impact: float = 0.0
    injury_adjustment: float = 0.0  # Positive helps Home (away injured), negative hurts Home
    is_neutral: bool = False
    travel_adjustment: float = 0.0
    weather_total_adjustment: float = 0.0


def calculate_nba_fair_line(
    home_stats: dict[str, Any],
    away_stats: dict[str, Any],
    home_injury_impact: float = 0.0,
    away_injury_impact: float = 0.0,
    is_neutral: bool = False,
) -> FairLineResult:
    """
    NBA Fair Spread & Total formula:
      - Net Rating diff regressed toward 0 (0.78x)
      - Pace regressed toward league mean 99.2 (0.75x) for totals
      - HCA = 0.0 on neutral site, else +2.5
      - B2B rest adjustment (-1.5 Home B2B / +1.5 Away B2B) + conservative -0.5 extra for Away B2B crossing >=2 timezones
      - Continuous bounded injury adjustment
    """
    home_team = str(home_stats["team"])
    away_team = str(away_stats["team"])

    home_net = float(
        home_stats["net_metric"]
        if home_stats.get("net_metric") is not None
        else float(home_stats["off_metric"]) - float(home_stats["def_metric"])
    )
    away_net = float(
        away_stats["net_metric"]
        if away_stats.get("net_metric") is not None
        else float(away_stats["off_metric"]) - float(away_stats["def_metric"])
    )

    home_pace = float(home_stats.get("pace_or_tempo") or NBA_PACE_LEAGUE_AVG)
    away_pace = float(away_stats.get("pace_or_tempo") or NBA_PACE_LEAGUE_AVG)
    avg_pace = (home_pace + away_pace) / 2.0
    regressed_pace = NBA_PACE_SHRINKAGE * avg_pace + (1.0 - NBA_PACE_SHRINKAGE) * NBA_PACE_LEAGUE_AVG

    home_rest = int(home_stats.get("rest_days") if home_stats.get("rest_days") is not None else 1)
    away_rest = int(away_stats.get("rest_days") if away_stats.get("rest_days") is not None else 1)

    rest_adj = 0.0
    if home_rest == 0:
        rest_adj -= settings.nba_b2b_penalty
    if away_rest == 0:
        rest_adj += settings.nba_b2b_penalty

    # Extra conservative travel fatigue (-0.5 pts on visitor -> +0.5 to home) only when Away is on B2B AND crosses >=2 timezones
    tz_delta = nba_timezone_delta(away_team, home_team)
    travel_adj = NBA_B2B_TRAVEL_PENALTY if (away_rest == 0 and tz_delta >= 2 and not is_neutral) else 0.0

    hca = 0.0 if is_neutral else settings.nba_home_court_advantage

    h_inj = round(min(max(0.0, home_injury_impact), MAX_NBA_INJURY_CAP), 2)
    a_inj = round(min(max(0.0, away_injury_impact), MAX_NBA_INJURY_CAP), 2)
    injury_adj = round(a_inj - h_inj, 2)

    expected_margin = (
        (home_net - away_net) * NBA_NET_RATING_SHRINKAGE * (regressed_pace / 100.0)
        + hca
        + rest_adj
        + travel_adj
        + injury_adj
    )
    fair_home_spread = round(-expected_margin, 2)

    home_off = float(home_stats["off_metric"])
    home_def = float(home_stats["def_metric"])
    away_off = float(away_stats["off_metric"])
    away_def = float(away_stats["def_metric"])
    expected_home_pts = ((home_off + away_def) / 2.0) * (regressed_pace / 100.0) + (hca / 2.0)
    expected_away_pts = ((away_off + home_def) / 2.0) * (regressed_pace / 100.0) - (hca / 2.0)
    fair_total = round(expected_home_pts + expected_away_pts - (h_inj + a_inj) * 0.35, 1)

    return FairLineResult(
        sport="NBA",
        home_team=home_team,
        away_team=away_team,
        fair_home_spread=fair_home_spread,
        expected_home_margin=round(expected_margin, 2),
        fair_total=fair_total,
        home_rest_days=home_rest,
        away_rest_days=away_rest,
        rest_adjustment=round(rest_adj, 2),
        home_injury_flag=bool(home_stats.get("injury_flag")) or h_inj >= 1.5,
        away_injury_flag=bool(away_stats.get("injury_flag")) or a_inj >= 1.5,
        home_injury_impact=h_inj,
        away_injury_impact=a_inj,
        injury_adjustment=injury_adj,
        is_neutral=is_neutral,
        travel_adjustment=round(travel_adj, 2),
        weather_total_adjustment=0.0,
        components={
            "home_net_rtg": round(home_net, 2),
            "away_net_rtg": round(away_net, 2),
            "avg_pace": round(avg_pace, 2),
            "regressed_pace": round(regressed_pace, 2),
            "hca": hca,
            "rest_adj": round(rest_adj, 2),
            "travel_adj": round(travel_adj, 2),
            "injury_adj": injury_adj,
        },
    )


def calculate_nfl_fair_line(
    home_stats: dict[str, Any],
    away_stats: dict[str, Any],
    home_injury_impact: float = 0.0,
    away_injury_impact: float = 0.0,
    is_neutral: bool = False,
    is_indoor: bool = False,
    weather_condition: str | None = None,
) -> FairLineResult:
    """
    NFL Fair Spread & Total formula:
      - Net EPA diff regressed toward 0 (0.78x) over (effective_plays / 2.0)
      - HFA = 0.0 on neutral site (e.g. Mexico City / London), else +1.8
      - Totals: 45.0 baseline + 0.25 * combined_epa * effective_plays * 0.65 - QB drag + extreme outdoor weather adj
    """
    home_net_epa = float(
        home_stats["net_metric"]
        if home_stats.get("net_metric") is not None
        else float(home_stats["off_metric"]) - float(home_stats["def_metric"])
    )
    away_net_epa = float(
        away_stats["net_metric"]
        if away_stats.get("net_metric") is not None
        else float(away_stats["off_metric"]) - float(away_stats["def_metric"])
    )

    home_plays = float(home_stats.get("pace_or_tempo") or settings.nfl_avg_plays_per_game)
    away_plays = float(away_stats.get("pace_or_tempo") or settings.nfl_avg_plays_per_game)
    avg_plays = (home_plays + away_plays) / 2.0
    effective_plays = 0.5 * settings.nfl_avg_plays_per_game + 0.5 * avg_plays

    hfa = 0.0 if is_neutral else settings.nfl_home_field_advantage

    h_inj = round(min(max(0.0, home_injury_impact), MAX_NFL_INJURY_CAP), 2)
    a_inj = round(min(max(0.0, away_injury_impact), MAX_NFL_INJURY_CAP), 2)
    injury_adj = round(a_inj - h_inj, 2)

    expected_margin = (
        (home_net_epa - away_net_epa) * NFL_EPA_SHRINKAGE * (effective_plays / 2.0)
        + hfa
        + injury_adj
    )
    fair_home_spread = round(-expected_margin, 2)

    combined_epa = (
        float(home_stats["off_metric"])
        + float(away_stats["off_metric"])
        + float(home_stats["def_metric"])
        + float(away_stats["def_metric"])
    )
    qb_total_drag = 1.5 if (h_inj >= 3.0 or a_inj >= 3.0) else 0.0
    weather_adj = compute_nfl_extreme_weather_total_adj(is_indoor=is_indoor, weather_condition=weather_condition)
    fair_total = round(
        45.0 + combined_epa * (effective_plays * 0.25) * NFL_TOTAL_EPA_SHRINKAGE - qb_total_drag + weather_adj,
        1,
    )

    return FairLineResult(
        sport="NFL",
        home_team=str(home_stats["team"]),
        away_team=str(away_stats["team"]),
        fair_home_spread=fair_home_spread,
        expected_home_margin=round(expected_margin, 2),
        fair_total=fair_total,
        home_rest_days=int(home_stats.get("rest_days") or 7),
        away_rest_days=int(away_stats.get("rest_days") or 7),
        rest_adjustment=0.0,
        home_injury_flag=bool(home_stats.get("injury_flag")) or h_inj >= 1.5,
        away_injury_flag=bool(away_stats.get("injury_flag")) or a_inj >= 1.5,
        home_injury_impact=h_inj,
        away_injury_impact=a_inj,
        injury_adjustment=injury_adj,
        is_neutral=is_neutral,
        travel_adjustment=0.0,
        weather_total_adjustment=round(weather_adj, 2),
        components={
            "home_net_epa": round(home_net_epa, 4),
            "away_net_epa": round(away_net_epa, 4),
            "effective_plays": round(effective_plays, 2),
            "hfa": hfa,
            "injury_adj": injury_adj,
            "weather_adj": round(weather_adj, 2),
        },
    )


def get_team_injury_impact(sport: str, team: str, db_path: Path | None = None) -> float:
    """Return capped total spread impact points from team_injuries for a team."""
    cap = MAX_NFL_INJURY_CAP if sport.upper() == "NFL" else MAX_NBA_INJURY_CAP
    with db_session(db_path=db_path, read_only=False) as conn:
        row = conn.execute(
            """
            SELECT COALESCE(SUM(impact_points), 0.0) AS total_impact
            FROM team_injuries
            WHERE sport = ? AND team = ?
            """,
            (sport.upper(), team),
        ).fetchone()
        total = float(row["total_impact"]) if row else 0.0
    return round(min(total, cap), 2)


# Empirical 1H scaling anchors (out-of-sample league averages)
NFL_1H_SPREAD_SCALE = 0.53
NFL_1H_TOTAL_SCALE = 0.49
NBA_1H_SPREAD_SCALE = 0.54
NBA_1H_TOTAL_SCALE = 0.51
FIRST_HALF_PROFILE_WEIGHT = 0.30  # Conservative 30% blend of team's actual 1H profile vs scaled full-game anchor


def calculate_first_half_fair_line(
    full_fair: FairLineResult,
    home_half_profile: dict[str, Any] | None = None,
    away_half_profile: dict[str, Any] | None = None,
) -> FairLineResult:
    """
    Derive First-Half (1H) Fair Spread & Total from full-game FairLineResult plus optional
    real team 1H profiles (NBA 1H NetRtg/Pace or NFL 1H EPA/play), conservatively shrunk to prevent noise.
    """
    sport = full_fair.sport.upper()
    if sport == "NBA":
        spread_scale = NBA_1H_SPREAD_SCALE
        total_scale = NBA_1H_TOTAL_SCALE
        # NBA B2B fatigue mostly hits in 2H (~65%), lighter in 1H (~35%)
        base_margin_no_rest = full_fair.expected_home_margin - full_fair.rest_adjustment - full_fair.travel_adjustment
        base_1h_margin = (
            base_margin_no_rest * spread_scale
            + (full_fair.rest_adjustment + full_fair.travel_adjustment) * 0.35
        )
        base_1h_total = (full_fair.fair_total or 224.0) * total_scale

        # Blend real NBA 1H NetRtg / Off+Def / Pace when both team profiles exist
        if (
            home_half_profile
            and away_half_profile
            and home_half_profile.get("net_1h") is not None
            and away_half_profile.get("net_1h") is not None
        ):
            h_net_1h = float(home_half_profile["net_1h"])
            a_net_1h = float(away_half_profile["net_1h"])
            h_pace_1h = float(home_half_profile.get("pace_1h") or NBA_PACE_LEAGUE_AVG)
            a_pace_1h = float(away_half_profile.get("pace_1h") or NBA_PACE_LEAGUE_AVG)
            avg_pace_1h = (h_pace_1h + a_pace_1h) / 2.0
            reg_pace_1h = NBA_PACE_SHRINKAGE * avg_pace_1h + (1.0 - NBA_PACE_SHRINKAGE) * NBA_PACE_LEAGUE_AVG
            hca_1h = 0.0 if full_fair.is_neutral else settings.nba_home_court_advantage * spread_scale
            profile_1h_margin = (
                (h_net_1h - a_net_1h) * NBA_NET_RATING_SHRINKAGE * (reg_pace_1h / 200.0)
                + hca_1h
                + (full_fair.rest_adjustment + full_fair.travel_adjustment) * 0.35
                + full_fair.injury_adjustment * spread_scale
            )
            expected_1h_margin = (
                (1.0 - FIRST_HALF_PROFILE_WEIGHT) * base_1h_margin
                + FIRST_HALF_PROFILE_WEIGHT * profile_1h_margin
            )

            h_off_1h = float(home_half_profile.get("off_1h") or 113.0)
            h_def_1h = float(home_half_profile.get("def_1h") or 113.0)
            a_off_1h = float(away_half_profile.get("off_1h") or 113.0)
            a_def_1h = float(away_half_profile.get("def_1h") or 113.0)
            prof_home_1h = ((h_off_1h + a_def_1h) / 2.0) * (reg_pace_1h / 200.0) + (hca_1h / 2.0)
            prof_away_1h = ((a_off_1h + h_def_1h) / 2.0) * (reg_pace_1h / 200.0) - (hca_1h / 2.0)
            profile_1h_total = prof_home_1h + prof_away_1h - (full_fair.home_injury_impact + full_fair.away_injury_impact) * 0.18
            expected_1h_total = (
                (1.0 - FIRST_HALF_PROFILE_WEIGHT) * base_1h_total
                + FIRST_HALF_PROFILE_WEIGHT * profile_1h_total
            )
        else:
            expected_1h_margin = base_1h_margin
            expected_1h_total = base_1h_total
    else:
        spread_scale = NFL_1H_SPREAD_SCALE
        total_scale = NFL_1H_TOTAL_SCALE
        base_1h_margin = full_fair.expected_home_margin * spread_scale
        base_1h_total = (full_fair.fair_total or 44.5) * total_scale

        if (
            home_half_profile
            and away_half_profile
            and home_half_profile.get("net_1h") is not None
            and away_half_profile.get("net_1h") is not None
        ):
            h_net_1h = float(home_half_profile["net_1h"])
            a_net_1h = float(away_half_profile["net_1h"])
            eff_plays_1h = (
                float(home_half_profile.get("pace_1h") or 32.5)
                + float(away_half_profile.get("pace_1h") or 32.5)
            ) / 2.0
            hfa_1h = 0.0 if full_fair.is_neutral else settings.nfl_home_field_advantage * spread_scale
            profile_1h_margin = (
                (h_net_1h - a_net_1h) * NFL_EPA_SHRINKAGE * (eff_plays_1h / 2.0)
                + hfa_1h
                + full_fair.injury_adjustment * spread_scale
            )
            expected_1h_margin = (
                (1.0 - FIRST_HALF_PROFILE_WEIGHT) * base_1h_margin
                + FIRST_HALF_PROFILE_WEIGHT * profile_1h_margin
            )

            # Use real Q1+Q2 scoring share when available to tilt 1H total slightly
            h_q12 = float((home_half_profile.get("q1_share") or 0.205) + (home_half_profile.get("q2_share") or 0.295))
            a_q12 = float((away_half_profile.get("q1_share") or 0.205) + (away_half_profile.get("q2_share") or 0.295))
            team_1h_share = min(0.56, max(0.42, (h_q12 + a_q12) / 2.0))
            expected_1h_total = (
                (1.0 - FIRST_HALF_PROFILE_WEIGHT) * base_1h_total
                + FIRST_HALF_PROFILE_WEIGHT * ((full_fair.fair_total or 44.5) * team_1h_share)
            )
        else:
            expected_1h_margin = base_1h_margin
            expected_1h_total = base_1h_total

    return FairLineResult(
        sport=full_fair.sport,
        home_team=full_fair.home_team,
        away_team=full_fair.away_team,
        fair_home_spread=round(-expected_1h_margin, 2),
        expected_home_margin=round(expected_1h_margin, 2),
        fair_total=round(expected_1h_total, 1),
        home_rest_days=full_fair.home_rest_days,
        away_rest_days=full_fair.away_rest_days,
        rest_adjustment=round(full_fair.rest_adjustment * 0.35, 2),
        components={
            **full_fair.components,
            "period_scale": spread_scale,
            "total_scale": total_scale,
            "has_1h_profile": 1.0 if (home_half_profile and away_half_profile) else 0.0,
        },
        home_injury_flag=full_fair.home_injury_flag,
        away_injury_flag=full_fair.away_injury_flag,
        home_injury_impact=round(full_fair.home_injury_impact * spread_scale, 2),
        away_injury_impact=round(full_fair.away_injury_impact * spread_scale, 2),
        injury_adjustment=round(full_fair.injury_adjustment * spread_scale, 2),
        is_neutral=full_fair.is_neutral,
        travel_adjustment=round(full_fair.travel_adjustment * 0.35, 2),
        weather_total_adjustment=round(full_fair.weather_total_adjustment * total_scale, 2),
    )


def get_latest_team_half_profile(
    sport: str,
    team: str,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Fetch the most recent team_half_profiles row for a given sport and team."""
    with db_session(db_path=db_path, read_only=False) as conn:
        try:
            row = conn.execute(
                """
                SELECT * FROM team_half_profiles
                WHERE sport = ? AND team = ?
                ORDER BY updated_at DESC, id DESC
                LIMIT 1
                """,
                (sport.upper(), team),
            ).fetchone()
            return dict(row) if row else None
        except Exception:
            return None


def get_latest_team_stats(sport: str, team: str, db_path: Path | None = None) -> dict[str, Any] | None:
    """Fetch the most recent team_stats row for a given sport and team."""
    with db_session(db_path=db_path, read_only=False) as conn:
        row = conn.execute(
            """
            SELECT * FROM team_stats
            WHERE sport = ? AND team = ?
            ORDER BY updated_at DESC, id DESC
            LIMIT 1
            """,
            (sport.upper(), team),
        ).fetchone()
        return dict(row) if row else None


def compute_fair_line_for_game(
    sport: str,
    home_team: str,
    away_team: str,
    db_path: Path | None = None,
    apply_injuries: bool = True,
    is_neutral: bool = False,
    is_indoor: bool = False,
    weather_condition: str | None = None,
) -> FairLineResult | None:
    """Load latest team stats & injury impacts from SQLite and calculate the fair spread/total."""
    home_stats = get_latest_team_stats(sport, home_team, db_path=db_path)
    away_stats = get_latest_team_stats(sport, away_team, db_path=db_path)
    if not home_stats or not away_stats:
        return None

    h_inj = get_team_injury_impact(sport, home_team, db_path=db_path) if apply_injuries else 0.0
    a_inj = get_team_injury_impact(sport, away_team, db_path=db_path) if apply_injuries else 0.0

    sport_upper = sport.upper()
    if sport_upper == "NBA":
        return calculate_nba_fair_line(
            home_stats,
            away_stats,
            home_injury_impact=h_inj,
            away_injury_impact=a_inj,
            is_neutral=is_neutral,
        )
    if sport_upper == "NFL":
        return calculate_nfl_fair_line(
            home_stats,
            away_stats,
            home_injury_impact=h_inj,
            away_injury_impact=a_inj,
            is_neutral=is_neutral,
            is_indoor=is_indoor,
            weather_condition=weather_condition,
        )
    raise ValueError(f"Unsupported sport: {sport}")
