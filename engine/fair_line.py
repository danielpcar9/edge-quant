"""Statistical Fair Line calculator for NFL (EPA/play), NBA (Net Rating, Pace, B2B/Travel), and NHL (xG, SOS Ridge, Goalie GSAx, B2B/Travel)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from config.settings import settings
from db.database import db_session
from engine.probability import expected_nhl_final_goals
from engine.ridge_ratings import NFL_POINTS_HFA, NFL_TOTAL_RIDGE_MAPPING
from ingestors.game_context import (
    compute_nfl_extreme_weather_total_adj,
    nba_timezone_delta,
    nhl_timezone_delta,
)

MAX_NFL_INJURY_CAP = 4.5
MAX_NBA_INJURY_CAP = 5.0
MAX_NHL_INJURY_CAP = 0.75

# Empirically calibrated NHL constants (walk-forward 2021-2024 -> 2025-2026 OOS)
NHL_LEAGUE_AVG_GOALS = 3.05
NHL_OFF_SHRINKAGE = 0.85
NHL_DEF_SHRINKAGE = 0.80
# Regulation-only (non-OT/non-EN) lambda scaling: strips the ~0.29g OT/SO + 1-goal Empty-Net increment
# already embedded in all-situations per-60 team rates so E[final | Poisson+OT/EN(lam_h, lam_a)] == exp_h + exp_a
# at league average (exact conservation of expected goals; OT and EN are modeled strictly once by Poisson+OT/EN).
NHL_REG_SCALE = 0.953
# Additive team net-rating margin scale (nested OOS validated in validation/nhl_lambda_dispersion_oos_results.json):
# removes the unintended /2.0 halving of ((h_off - h_def) - (a_off - a_def)) while leaving the expected
# regulation total sum ((h_off + a_def + a_off + h_def) / 2.0), HIA, B2B, goalies, and injuries untouched.
NHL_MARGIN_SKILL_SCALE = 2.0
NHL_GOALIE_GSAX_WEIGHT = 0.45
NHL_GOALIE_ADJ_CAP = 0.35

# Standard Bayesian shrinkage toward league average to prevent small-sample 4-10 game noise
NBA_NET_RATING_SHRINKAGE = 0.78
NBA_RATING_LEAGUE_AVG = 113.0
# Full-game NBA totals shrinkage. 0.85/0.88 was calibrated before the cloud totals SOS ridge (whose alpha already
# shrinks); T1 (2026-12-14, scripts/eval_nba_totals_t1t2_oos.py --change shrink,
# validation/nba_totals_shrink_postsos_oos_results.json, preopen-clean CLV) picks 1.00/1.00 in both folds: MAE vs close
# -0.099*, vs final -0.025*, preopen CLV +0.139*, Brier/LL/1H n.s. -> no post-SOS shrinkage.
NBA_TOTAL_OFF_SHRINKAGE = 1.00
NBA_TOTAL_DEF_SHRINKAGE = 1.00
# Bump on every NBA full-game totals formula/weight change (published in meta.json for forward measurement).
NBA_TOTAL_MODEL_VERSION = "v3_sos_ot48_noshrink_inj040"  # T3: OT/48 SOS ridge (active at >= 99% n_ot coverage)
# Below that coverage every final keeps f = 1, i.e. the model that ran is exactly the pre-T3 one: tag it as such
NBA_TOTAL_MODEL_VERSION_NO_OT48 = "v2_sos_noshrink_inj040"
NBA_PACE_LEAGUE_AVG = 99.2
NBA_PACE_SHRINKAGE = 0.75
NBA_TOTAL_PACE_SHRINKAGE = 1.00  # Full-game NBA totals use unshrunk matchup pace (0.85 over-compressed extremes)
NBA_B2B_TRAVEL_PENALTY = 0.0  # Disabled (OOS 2021-27: home-city TZ delta had 99.7% false positives on road trips)
NBA_B2B_HOME_TOTAL_PENALTY = 0.0  # Disabled (OOS 2021-27: zeroing B2B total drag improved MAE in 6/6 seasons)
NBA_B2B_AWAY_TOTAL_PENALTY = 0.0
NBA_INJURY_TOTAL_WEIGHT = 0.40
NBA_INJURY_TOTAL_CAP = 4.5
NBA_INJURY_TOTAL_NEG_CAP = -1.5
# Offense/defense split of the centered totals injury drag (scripts/eval_nba_injury_split_oos.py,
# validation/nba_injury_split_oos_results.json): drag = clamp(w_off * (TOT - c) + (w_def - w_off) *
# (DEF - c * (1 - phi)), -1.5, 4.5) = w_off * (OFF - c * phi) + w_def * (DEF - c * (1 - phi)). Used only when both
# teams' defensive parts are known; otherwise the legacy single 0.40 drag applies exactly.
# REVERTED to the single 0.40 drag (E-02R, 2026-12-14): the shipped 0.60/0.0 split's only split-specific gain was
# opener CLV measured with preclose injuries (leak). With preopen injuries the split shows no gain over the legacy
# drag nor over a re-tuned single weight (scripts/eval_nba_injury_split_preopen_oos.py,
# validation/nba_injury_split_preopen_oos_results.json), so the pre-registered rule reverts it. With equal weights
# the split formula is bit-identical to (TOT - c) * 0.40.
NBA_INJURY_TOTAL_OFF_WEIGHT = 0.40
NBA_INJURY_TOTAL_DEF_WEIGHT = 0.40
NBA_INJURY_CENTER_MIN = 1.0
NBA_INJURY_CENTER_MAX = 2.4
NBA_NUM_TEAMS = 30.0

NFL_EPA_SHRINKAGE = 0.78  # legacy EPA spread fallback only (used when team_stats.power_rating is missing)
# Spread weight on the capped (4.5/team) NFL injury impact for the points-ridge spread: the market prices injuries
# at about half the estimator's points (nested OOS, validation/nfl_ratings_oos_results.json: gamma 0.5 beat 1.0).
NFL_INJURY_SPREAD_WEIGHT = 0.5
NFL_TOTAL_EPA_SHRINKAGE = 0.65

# NFL rest differential on top of the fair spread/total (nested walk-forward 2021-2026, scripts/eval_nfl_rest_oos.py,
# validation/nfl_rest_oos_results.json): OLS of the production residual vs the closing line on rest dummies
# (intercept dropped), fit on 2018-2026. Days since the previous game (nflverse home_rest/away_rest):
#   bye >= 13, mini 10-12 (after TNF), short <= 5 (TNF), normal 6-9 or unknown (no adjustment).
#   margin += m_bye (bye_h - bye_a) + m_mini (mini_h - mini_a) + m_short (short_h - short_a)
#   total  += t_bye (bye_h + bye_a) + t_mini (mini_h + mini_a) + t_short (short_h + short_a)
NFL_REST_CATEGORIES: tuple[str, ...] = ("bye", "mini", "short")
NFL_REST_COEFS: dict[str, float] = {
    "margin_bye": 0.977,
    "margin_mini": 0.364,
    "margin_short": -1.084,
    "total_bye": 0.12,
    "total_mini": 0.162,
    "total_short": -0.025,
}


def nfl_rest_category(rest: Any) -> str:
    """bye (>= 13 days) | mini (10-12) | short (<= 5) | normal (6-9, unknown or invalid)."""
    if rest is None:
        return "normal"
    try:
        r = float(rest)
    except (TypeError, ValueError):
        return "normal"
    if r != r or r in (float("inf"), float("-inf")):
        return "normal"
    if r >= 13:
        return "bye"
    if r >= 10:
        return "mini"
    if r <= 5:
        return "short"
    return "normal"


def nfl_rest_adjustments(
    home_rest: Any, away_rest: Any, coefs: dict[str, float] | None = None
) -> tuple[float, float]:
    """(home margin adjustment, total adjustment) in points from both teams' days of rest."""
    c = NFL_REST_COEFS if coefs is None else coefs
    ch, ca = nfl_rest_category(home_rest), nfl_rest_category(away_rest)
    margin = sum(c.get(f"margin_{k}", 0.0) * ((ch == k) - (ca == k)) for k in NFL_REST_CATEGORIES)
    total = sum(c.get(f"total_{k}", 0.0) * ((ch == k) + (ca == k)) for k in NFL_REST_CATEGORIES)
    return round(float(margin), 3), round(float(total), 3)

# Empirically calibrated NFL Full-Game Total model (walk-forward Ridge on 2023-2025 nflverse PBP -> 2026 OOS)
NFL_TOTAL_OUTDOOR_BASE = 43.6
NFL_TOTAL_INDOOR_BOOST = 1.9
NFL_TOTAL_OFF_EPA_WEIGHT = 17.5  # Offense drives totals ~2.7x more strongly than defense
NFL_TOTAL_DEF_EPA_WEIGHT = 6.5
NFL_TOTAL_PACE_BASE = 62.0
NFL_TOTAL_PACE_WEIGHT = 0.22
NFL_TOTAL_RZ_LEAGUE_AVG = 0.56
NFL_TOTAL_RZ_OFF_WEIGHT = 12.0
NFL_TOTAL_RZ_DEF_WEIGHT = 2.5

_NFL_OFFENSIVE_POSITIONS = {"QB", "RB", "FB", "WR", "TE", "OT", "OG", "OL", "C", "G", "T"}
_NFL_DEFENSIVE_POSITIONS = {"DE", "DT", "DL", "NT", "LB", "ILB", "OLB", "MLB", "EDGE", "CB", "S", "FS", "SS", "DB"}


def compute_nfl_injury_total_adjustment(
    home_injuries: list[dict[str, Any]] | None,
    away_injuries: list[dict[str, Any]] | None,
) -> float:
    """
    Position-aware NFL injury adjustment for game totals:
      - Offensive injuries (QB/WR/TE/RB/OL) reduce expected scoring (-0.55x)
      - Defensive injuries (DL/LB/CB/S) slightly lift expected scoring (+0.30x)
    Bounded to [-3.5, +2.0] pts so stacked minor injuries never distort the total.
    """
    off_imp = 0.0
    def_imp = 0.0
    for inj in [*(home_injuries or []), *(away_injuries or [])]:
        pts = float(inj.get("impact_points") or 0.0)
        if pts <= 0.0:
            continue
        pos = str(inj.get("position") or "").strip().upper()
        if pos in _NFL_OFFENSIVE_POSITIONS:
            off_imp += pts
        elif pos in _NFL_DEFENSIVE_POSITIONS:
            def_imp += pts
    raw_adj = -0.55 * off_imp + 0.30 * def_imp
    return round(max(-3.5, min(2.0, raw_adj)), 2)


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


def nba_injury_total_drag(
    injury_total: float,
    league_avg_game_injury: float | None,
    injury_def_total: float | None = None,
    league_injury_off_share: float | None = None,
) -> float:
    """
    Centered NBA totals injury drag. injury_total = h_inj + a_inj (capped/rounded as the spread), injury_def_total =
    defensive part of it, league_injury_off_share = league offensive share phi of the injury pool. If either is None
    (a team's DEF unknown, or any team_injuries row with impact_def NULL) the legacy single 0.40 drag applies exactly;
    phi is never imputed.
    """
    c = float(league_avg_game_injury) if league_avg_game_injury is not None else 0.0
    if injury_def_total is None or league_injury_off_share is None:
        raw = (injury_total - c) * NBA_INJURY_TOTAL_WEIGHT
    else:
        phi = float(league_injury_off_share)
        raw = (injury_total - c) * NBA_INJURY_TOTAL_OFF_WEIGHT
        if NBA_INJURY_TOTAL_DEF_WEIGHT != NBA_INJURY_TOTAL_OFF_WEIGHT:
            raw += (NBA_INJURY_TOTAL_DEF_WEIGHT - NBA_INJURY_TOTAL_OFF_WEIGHT) * (injury_def_total - c * (1.0 - phi))
    return max(NBA_INJURY_TOTAL_NEG_CAP, min(NBA_INJURY_TOTAL_CAP, raw))


def calculate_nba_fair_line(
    home_stats: dict[str, Any],
    away_stats: dict[str, Any],
    home_injury_impact: float = 0.0,
    away_injury_impact: float = 0.0,
    is_neutral: bool = False,
    league_avg_rtg: float | None = None,
    league_avg_pace: float | None = None,
    league_avg_game_injury: float | None = None,
    home_injury_def: float | None = None,
    away_injury_def: float | None = None,
    league_injury_off_share: float | None = None,
) -> FairLineResult:
    """
    NBA Fair Spread & Total formula:
      - Spread: Net Rating diff regressed toward 0 (0.78x) * regressed_pace/100 + HCA (+1.7, 0 neutral) + B2B (±1.5) + injuries (travel_adj = 0.0)
      - Totals (calibrated on 2024-27 NBA OOS in validation/nba_large_edges_oos_results.json):
          OffRtg & DefRtg unshrunk after the SOS ridge (1.00x since T1, 2026-12-14),
          unshrunk matchup Pace (1.00x),
          zero B2B scoring drag (0.0 home / 0.0 away; improves OOS MAE 6/6 seasons), and centered bounded injury drag
          ((h_inj + a_inj - center) * 0.40, clamped to [-1.5, 4.5]), where center is dynamic league_avg_game_injury
          (or 0.0 when omitted, never hardcoded). When both teams' defensive injury parts are given, the drag is
          split offense/defense (nba_injury_total_drag; weights 0.40 / 0.40 since the E-02R revert, i.e. identical to the single drag;
          any missing DEF or phi -- e.g. an impact_def NULL row on any team -- keeps the legacy drag exactly);
          spreads/ML always use the full h_inj / a_inj.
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

    lg_pace = float(league_avg_pace) if league_avg_pace is not None else NBA_PACE_LEAGUE_AVG
    lg_rtg = float(league_avg_rtg) if league_avg_rtg is not None else NBA_RATING_LEAGUE_AVG

    home_pace = float(home_stats.get("pace_or_tempo") or lg_pace)
    away_pace = float(away_stats.get("pace_or_tempo") or lg_pace)
    avg_pace = (home_pace + away_pace) / 2.0
    regressed_pace = NBA_PACE_SHRINKAGE * avg_pace + (1.0 - NBA_PACE_SHRINKAGE) * NBA_PACE_LEAGUE_AVG
    total_pace = NBA_TOTAL_PACE_SHRINKAGE * avg_pace + (1.0 - NBA_TOTAL_PACE_SHRINKAGE) * lg_pace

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
    shrunk_home_off = lg_rtg + NBA_TOTAL_OFF_SHRINKAGE * (home_off - lg_rtg)
    shrunk_away_off = lg_rtg + NBA_TOTAL_OFF_SHRINKAGE * (away_off - lg_rtg)
    shrunk_home_def = lg_rtg + NBA_TOTAL_DEF_SHRINKAGE * (home_def - lg_rtg)
    shrunk_away_def = lg_rtg + NBA_TOTAL_DEF_SHRINKAGE * (away_def - lg_rtg)
    expected_home_pts = ((shrunk_home_off + shrunk_away_def) / 2.0) * (total_pace / 100.0) + (hca / 2.0)
    expected_away_pts = ((shrunk_away_off + shrunk_home_def) / 2.0) * (total_pace / 100.0) - (hca / 2.0)
    b2b_total_drag = (
        (NBA_B2B_HOME_TOTAL_PENALTY if home_rest == 0 else 0.0)
        + (NBA_B2B_AWAY_TOTAL_PENALTY if away_rest == 0 else 0.0)
    )
    inj_center = float(league_avg_game_injury) if league_avg_game_injury is not None else 0.0
    split_inj = home_injury_def is not None and away_injury_def is not None and league_injury_off_share is not None
    inj_def_total = (
        min(max(0.0, float(home_injury_def)), h_inj) + min(max(0.0, float(away_injury_def)), a_inj)  # type: ignore[arg-type]
        if split_inj
        else None
    )
    inj_total_drag = nba_injury_total_drag(h_inj + a_inj, league_avg_game_injury, inj_def_total, league_injury_off_share)
    fair_total = round(expected_home_pts + expected_away_pts - b2b_total_drag - inj_total_drag, 1)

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
            "b2b_total_drag": round(b2b_total_drag, 2),
            "inj_total_drag": round(inj_total_drag, 2),
            "injury_total_center": round(inj_center, 3),
            "inj_total_drag_mode": "split" if split_inj and NBA_INJURY_TOTAL_DEF_WEIGHT != NBA_INJURY_TOTAL_OFF_WEIGHT else "legacy",
            "injury_def_total": round(inj_def_total, 3) if inj_def_total is not None else None,
            "injury_league_off_share": (
                round(float(league_injury_off_share), 4) if league_injury_off_share is not None else None
            ),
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
    home_half_profile: dict[str, Any] | None = None,
    away_half_profile: dict[str, Any] | None = None,
    home_injuries: list[dict[str, Any]] | None = None,
    away_injuries: list[dict[str, Any]] | None = None,
) -> FairLineResult:
    """
    NFL Fair Spread & Total formula:
      - Spread (team_stats.power_rating present): points ridge rating diff + HFA (+1.5, 0.0 neutral)
          + 0.5 x capped injury diff (nested OOS 2021-2026, validation/nfl_ratings_oos_results.json)
      - Spread fallback (no power_rating): Net EPA diff x 0.78 x (effective_plays / 2.0) + HFA 1.8 + injury adj
      - Totals (calibrated on 2023-2025 nflverse PBP, validated OOS on 2026):
          [team_stats.total_off/def_rating present] totals ridge: 30.28 (+0.94 indoor) + off_h + off_a + def_h + def_a
          + home term (0 neutral) -- points + pass/rush EPA ridge, preseason prior, single recency (nested OOS);
          [fallback] 43.6 outdoor baseline (+1.9 indoor/roofed)
          + 17.5 * (home_off_epa + away_off_epa) + 6.5 * (home_def_epa + away_def_epa)
          + 0.22 * (effective_plays - 62.0)
          + red-zone TD efficiency adjustment (when team_half_profiles available)
          + position-aware injury total adjustment + outdoor weather drag
    """
    home_off_epa = float(home_stats["off_metric"])
    home_def_epa = float(home_stats["def_metric"])
    away_off_epa = float(away_stats["off_metric"])
    away_def_epa = float(away_stats["def_metric"])

    home_net_epa = float(
        home_stats["net_metric"]
        if home_stats.get("net_metric") is not None
        else home_off_epa - home_def_epa
    )
    away_net_epa = float(
        away_stats["net_metric"]
        if away_stats.get("net_metric") is not None
        else away_off_epa - away_def_epa
    )

    home_plays = float(home_stats.get("pace_or_tempo") or settings.nfl_avg_plays_per_game)
    away_plays = float(away_stats.get("pace_or_tempo") or settings.nfl_avg_plays_per_game)
    avg_plays = (home_plays + away_plays) / 2.0
    effective_plays = 0.5 * settings.nfl_avg_plays_per_game + 0.5 * avg_plays

    h_inj = round(min(max(0.0, home_injury_impact), MAX_NFL_INJURY_CAP), 2)
    a_inj = round(min(max(0.0, away_injury_impact), MAX_NFL_INJURY_CAP), 2)

    home_rest = _safe_rest_days(home_stats.get("rest_days"), 7)
    away_rest = _safe_rest_days(away_stats.get("rest_days"), 7)
    rest_margin_adj, rest_total_adj = nfl_rest_adjustments(home_rest, away_rest)

    home_pr = home_stats.get("power_rating")
    away_pr = away_stats.get("power_rating")
    use_points_ridge = home_pr is not None and away_pr is not None
    if use_points_ridge:
        # Opponent-adjusted points ridge with preseason prior (ingestors/stats_nfl.py:compute_nfl_points_ratings)
        hfa = 0.0 if is_neutral else NFL_POINTS_HFA
        injury_adj = round(NFL_INJURY_SPREAD_WEIGHT * (a_inj - h_inj), 2)
        expected_margin = float(home_pr) - float(away_pr) + hfa + injury_adj + rest_margin_adj
    else:
        hfa = 0.0 if is_neutral else settings.nfl_home_field_advantage
        injury_adj = round(a_inj - h_inj, 2)
        expected_margin = (
            (home_net_epa - away_net_epa) * NFL_EPA_SHRINKAGE * (effective_plays / 2.0)
            + hfa
            + injury_adj
            + rest_margin_adj
        )
    fair_home_spread = round(-expected_margin, 2)

    # Calibrated asymmetric NFL Total model (offense weighted ~2.7x stronger than defense)
    off_epa_sum = home_off_epa + away_off_epa
    def_epa_sum = home_def_epa + away_def_epa
    indoor_adj = NFL_TOTAL_INDOOR_BOOST if is_indoor else 0.0
    pace_adj = (effective_plays - NFL_TOTAL_PACE_BASE) * NFL_TOTAL_PACE_WEIGHT

    rz_adj = 0.0
    if home_half_profile and away_half_profile:
        h_rz_o = home_half_profile.get("rz_td_rate")
        a_rz_o = away_half_profile.get("rz_td_rate")
        h_rz_d = home_half_profile.get("def_rz_td_rate")
        a_rz_d = away_half_profile.get("def_rz_td_rate")
        if h_rz_o is not None and a_rz_o is not None:
            off_rz_delta = ((float(h_rz_o) + float(a_rz_o)) / 2.0) - NFL_TOTAL_RZ_LEAGUE_AVG
            rz_adj += max(-2.5, min(2.5, off_rz_delta * NFL_TOTAL_RZ_OFF_WEIGHT))
        if h_rz_d is not None and a_rz_d is not None:
            def_rz_delta = ((float(h_rz_d) + float(a_rz_d)) / 2.0) - NFL_TOTAL_RZ_LEAGUE_AVG
            rz_adj += max(-1.0, min(1.0, def_rz_delta * NFL_TOTAL_RZ_DEF_WEIGHT))

    if home_injuries is not None or away_injuries is not None:
        inj_total_adj = compute_nfl_injury_total_adjustment(home_injuries, away_injuries)
    else:
        inj_total_adj = -1.5 if (h_inj >= 3.0 or a_inj >= 3.0) else 0.0

    weather_adj = compute_nfl_extreme_weather_total_adj(is_indoor=is_indoor, weather_condition=weather_condition)
    tot_vals = [
        home_stats.get("total_off_rating"),
        home_stats.get("total_def_rating"),
        away_stats.get("total_off_rating"),
        away_stats.get("total_def_rating"),
    ]
    use_totals_ridge = all(v is not None for v in tot_vals)
    if use_totals_ridge:
        # Points + pass/rush EPA totals ridge with preseason prior (engine/ridge_ratings.py:nfl_total_team_ratings,
        # validation/nfl_totals_ridge_oos_results.json); pace / rz / injury / weather / rest offsets unchanged
        total_hfa = 0.0 if is_neutral else float(home_stats.get("total_hfa_term") or 0.0)
        indoor_adj = NFL_TOTAL_RIDGE_MAPPING["indoor"] if is_indoor else 0.0
        strength_total = NFL_TOTAL_RIDGE_MAPPING["intercept"] + indoor_adj + sum(float(v) for v in tot_vals) + total_hfa  # type: ignore[arg-type]
    else:
        strength_total = (
            NFL_TOTAL_OUTDOOR_BASE
            + indoor_adj
            + off_epa_sum * NFL_TOTAL_OFF_EPA_WEIGHT
            + def_epa_sum * NFL_TOTAL_DEF_EPA_WEIGHT
        )
    fair_total = round(
        strength_total
        + pace_adj
        + rz_adj
        + inj_total_adj
        + weather_adj
        + rest_total_adj,
        1,
    )

    return FairLineResult(
        sport="NFL",
        home_team=str(home_stats["team"]),
        away_team=str(away_stats["team"]),
        fair_home_spread=fair_home_spread,
        expected_home_margin=round(expected_margin, 2),
        fair_total=fair_total,
        home_rest_days=home_rest,
        away_rest_days=away_rest,
        rest_adjustment=rest_margin_adj,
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
            "points_ridge": 1.0 if use_points_ridge else 0.0,
            **(
                {"home_power_rating": round(float(home_pr), 3), "away_power_rating": round(float(away_pr), 3)}
                if use_points_ridge
                else {}
            ),
            "effective_plays": round(effective_plays, 2),
            "hfa": hfa,
            "injury_adj": injury_adj,
            "indoor_adj": round(indoor_adj, 2),
            "pace_adj": round(pace_adj, 2),
            "rz_adj": round(rz_adj, 2),
            "totals_ridge": 1.0 if use_totals_ridge else 0.0,
            "strength_total": round(strength_total, 2),
            "rest_margin_adj": rest_margin_adj,
            "rest_total_adj": rest_total_adj,
            "inj_total_adj": round(inj_total_adj, 2),
            "weather_adj": round(weather_adj, 2),
        },
    )


def calculate_nhl_fair_line(
    home_stats: dict[str, Any],
    away_stats: dict[str, Any],
    home_injury_impact: float = 0.0,
    away_injury_impact: float = 0.0,
    is_neutral: bool = False,
    league_avg_goals: float | None = None,
    home_goalie: dict[str, Any] | None = None,
    away_goalie: dict[str, Any] | None = None,
    home_team_starter_gsax: float | None = None,
    away_team_starter_gsax: float | None = None,
    home_injuries: list[dict[str, Any]] | None = None,
    away_injuries: list[dict[str, Any]] | None = None,
) -> FairLineResult:
    """
    Empirically calibrated NHL Expected Goals Fair Line (walk-forward 2021-2024 -> 2025-2026 OOS):
      - Shrinks team off/def goal rates (50% xG + 50% actual + SOS Ridge) toward dynamic league mean
      - Applies Home-Ice Advantage (+0.22g, 0 if neutral)
      - Applies B2B rest adjustment (full 0.24g if unconfirmed goalie on B2B; 0.12g skater fatigue + explicit
        confirmed goalie GSAx differential when confirmed starter is published via NHL API)
      - Applies B2B cross-timezone travel fatigue (-0.08g on visitor when B2B and >=2 tz)
      - Applies capped NHL skater/goalie injuries
    """
    home_team = str(home_stats["team"])
    away_team = str(away_stats["team"])
    lg = float(league_avg_goals) if league_avg_goals is not None else NHL_LEAGUE_AVG_GOALS

    h_off_raw = float(home_stats["off_metric"])
    h_def_raw = float(home_stats["def_metric"])
    a_off_raw = float(away_stats["off_metric"])
    a_def_raw = float(away_stats["def_metric"])

    h_off = lg + NHL_OFF_SHRINKAGE * (h_off_raw - lg)
    a_off = lg + NHL_OFF_SHRINKAGE * (a_off_raw - lg)
    h_def = lg + NHL_DEF_SHRINKAGE * (h_def_raw - lg)
    a_def = lg + NHL_DEF_SHRINKAGE * (a_def_raw - lg)

    home_rest = int(home_stats.get("rest_days") if home_stats.get("rest_days") is not None else 1)
    away_rest = int(away_stats.get("rest_days") if away_stats.get("rest_days") is not None else 1)

    h_conf = bool(home_goalie and home_goalie.get("is_confirmed"))
    a_conf = bool(away_goalie and away_goalie.get("is_confirmed"))

    # B2B fatigue: when confirmed goalie is known, skater fatigue is 0.12g (goalie GSAx applied explicitly below);
    # when unconfirmed on B2B, apply calibrated 0.24g total penalty (includes backup goalie downgrade).
    h_b2b_pen = (
        settings.nhl_b2b_skater_only_penalty if h_conf else settings.nhl_b2b_penalty
    ) if home_rest == 0 else 0.0
    a_b2b_pen = (
        settings.nhl_b2b_skater_only_penalty if a_conf else settings.nhl_b2b_penalty
    ) if away_rest == 0 else 0.0

    # Goalie GSAx adjustment relative to team's season baseline starter.
    # Strictly gated on official starter confirmation (is_confirmed=1) so goalie quality is counted
    # exactly once: confirmed -> h/a_goalie_adj via lambdas (G injuries excluded, B2B skater-only 0.12g);
    # unconfirmed -> h/a_goalie_adj = 0.0 (G injuries and full 0.24g B2B remain active without double-counting).
    h_goalie_adj = 0.0
    if h_conf and home_goalie and home_goalie.get("gsax_per_60") is not None:
        base_g = float(home_team_starter_gsax) if home_team_starter_gsax is not None else 0.0
        delta = float(home_goalie["gsax_per_60"]) - base_g
        h_goalie_adj = max(-NHL_GOALIE_ADJ_CAP, min(NHL_GOALIE_ADJ_CAP, delta * NHL_GOALIE_GSAX_WEIGHT))
    a_goalie_adj = 0.0
    if a_conf and away_goalie and away_goalie.get("gsax_per_60") is not None:
        base_g = float(away_team_starter_gsax) if away_team_starter_gsax is not None else 0.0
        delta = float(away_goalie["gsax_per_60"]) - base_g
        a_goalie_adj = max(-NHL_GOALIE_ADJ_CAP, min(NHL_GOALIE_ADJ_CAP, delta * NHL_GOALIE_GSAX_WEIGHT))

    tz_delta = nhl_timezone_delta(away_team, home_team)
    travel_adj = settings.nhl_b2b_travel_penalty if (away_rest == 0 and tz_delta >= 2 and not is_neutral) else 0.0

    hia = 0.0 if is_neutral else settings.nhl_home_ice_advantage

    # Avoid goalie double-counting: when nhl_game_goalies confirms the starting goalie (is_confirmed=1),
    # goalie GSAx differential is already modeled explicitly in h_goalie_adj / a_goalie_adj, so exclude
    # position=='G' injury rows from h_inj / a_inj.
    h_inj_raw = (
        sum(
            float(r.get("impact_points") or 0.0)
            for r in home_injuries
            if str(r.get("position") or "").upper() != "G"
        )
        if (h_conf and home_injuries is not None)
        else home_injury_impact
    )
    a_inj_raw = (
        sum(
            float(r.get("impact_points") or 0.0)
            for r in away_injuries
            if str(r.get("position") or "").upper() != "G"
        )
        if (a_conf and away_injuries is not None)
        else away_injury_impact
    )
    h_inj = round(min(max(0.0, h_inj_raw), MAX_NHL_INJURY_CAP), 3)
    a_inj = round(min(max(0.0, a_inj_raw), MAX_NHL_INJURY_CAP), 3)
    injury_adj = round(a_inj - h_inj, 3)

    # Expected regulation goal rates (lambda_home, lambda_away)
    # Orthogonal decomposition: preserve the regulation total sum ((h_off + a_def + a_off + h_def) / 2.0)
    # while scaling the team net-rating differential by NHL_MARGIN_SKILL_SCALE (2.0 = exact additive
    # (h_off - h_def) - (a_off - a_def), eliminating the /2.0 halving that under-dispersed NHL lambdas).
    # Injury effects on NHL totals live strictly in the lambdas (-0.10 * (h_inj + a_inj) before NHL_REG_SCALE);
    # positive goalie GSAx reduces opponent expected goals and opponent B2B slightly lifts scoring (+0.35x).
    base_total_reg = (h_off + a_def + a_off + h_def) / 2.0
    base_margin_skill = NHL_MARGIN_SKILL_SCALE * (((h_off - h_def) - (a_off - a_def)) / 2.0)
    exp_home_reg = (
        ((base_total_reg + base_margin_skill) / 2.0)
        + (hia / 2.0)
        - h_b2b_pen
        + (0.35 * a_b2b_pen)
        + (0.5 * travel_adj)
        - a_goalie_adj
        - (0.55 * h_inj)
        + (0.45 * a_inj)
    )
    exp_away_reg = (
        ((base_total_reg - base_margin_skill) / 2.0)
        - (hia / 2.0)
        - a_b2b_pen
        + (0.35 * h_b2b_pen)
        - (0.5 * travel_adj)
        - h_goalie_adj
        - (0.55 * a_inj)
        + (0.45 * h_inj)
    )

    lam_home = round(max(1.35, min(5.20, exp_home_reg * NHL_REG_SCALE)), 3)
    lam_away = round(max(1.35, min(5.20, exp_away_reg * NHL_REG_SCALE)), 3)

    # Final expected total comes directly from the exact discrete Poisson + OT/SO + Empty-Net PMF
    # applied to regulation-only (lam_home, lam_away) — zero OT/EN double-counting and 1:1 coherence with simulation.
    est_final_total = round(max(4.5, expected_nhl_final_goals(lam_home, lam_away)), 2)
    expected_margin = round(lam_home - lam_away, 3)
    fair_home_spread = round(-expected_margin, 2)
    rest_adj = round((a_b2b_pen - h_b2b_pen) * 1.35, 2)

    return FairLineResult(
        sport="NHL",
        home_team=home_team,
        away_team=away_team,
        fair_home_spread=fair_home_spread,
        expected_home_margin=round(expected_margin, 2),
        fair_total=round(est_final_total, 2),
        home_rest_days=home_rest,
        away_rest_days=away_rest,
        rest_adjustment=rest_adj,
        home_injury_flag=(
            h_inj >= 0.22
            if (h_conf and home_injuries is not None)
            else (bool(home_stats.get("injury_flag")) or h_inj >= 0.22)
        ),
        away_injury_flag=(
            a_inj >= 0.22
            if (a_conf and away_injuries is not None)
            else (bool(away_stats.get("injury_flag")) or a_inj >= 0.22)
        ),
        home_injury_impact=h_inj,
        away_injury_impact=a_inj,
        injury_adjustment=injury_adj,
        is_neutral=is_neutral,
        travel_adjustment=round(travel_adj, 2),
        weather_total_adjustment=0.0,
        components={
            "lambda_home": lam_home,
            "lambda_away": lam_away,
            "home_off_goals": round(h_off, 3),
            "home_def_goals": round(h_def, 3),
            "away_off_goals": round(a_off, 3),
            "away_def_goals": round(a_def, 3),
            "hia": round(hia, 2),
            "rest_adj": rest_adj,
            "travel_adj": round(travel_adj, 2),
            "goalie_adj": round(h_goalie_adj - a_goalie_adj, 3),
            "injury_adj": injury_adj,
        },
    )


def get_team_injury_impact(sport: str, team: str, db_path: Path | None = None) -> float:
    """Return capped total spread/goal impact from team_injuries for a team."""
    sp = sport.upper()
    if sp == "NFL":
        cap = MAX_NFL_INJURY_CAP
    elif sp == "NHL":
        cap = MAX_NHL_INJURY_CAP
    else:
        cap = MAX_NBA_INJURY_CAP
    with db_session(db_path=db_path, read_only=False) as conn:
        row = conn.execute(
            """
            SELECT COALESCE(SUM(impact_points), 0.0) AS total_impact
            FROM team_injuries
            WHERE sport = ? AND team = ?
            """,
            (sp, team),
        ).fetchone()
        total = float(row["total_impact"]) if row else 0.0
    return round(min(total, cap), 2)


# Empirical 1H scaling anchors (out-of-sample league averages)
NFL_1H_SPREAD_SCALE = 0.53
NFL_1H_TOTAL_SCALE = 0.49
NBA_1H_SPREAD_SCALE = 0.54
# Calibrated via nested walk-forward OOS (validation/nba_1h_totals_oos_results.json, n=2,313, 2024-27):
# 0.500 improves 3/3 seasons vs 0.510 (-0.129 pts overall, nested OOS -0.160 [-0.246, -0.083]) and removes
# the -1.86 pt systematic OVER bias (matching empirical NBA 1H/Full scoring share 0.5010).
NBA_1H_TOTAL_SCALE = 0.50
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
            center_1h = float(full_fair.components.get("injury_total_center") or 0.0)
            inj_1h_drag = max(
                -0.75,
                min(2.25, (full_fair.home_injury_impact + full_fair.away_injury_impact - center_1h) * 0.18),
            )
            profile_1h_total = prof_home_1h + prof_away_1h - inj_1h_drag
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
                + full_fair.rest_adjustment * spread_scale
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
        # Same share of the full-game term that the 1H margin carries (NBA B2B 0.35, NFL rest x spread scale)
        rest_adjustment=round(full_fair.rest_adjustment * (0.35 if sport == "NBA" else spread_scale), 2),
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


def get_team_injuries(sport: str, team: str, db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return active team_injuries rows (position & impact_points) for a team."""
    with db_session(db_path=db_path, read_only=False) as conn:
        rows = conn.execute(
            """
            SELECT player_name, position, status, impact_points
            FROM team_injuries
            WHERE sport = ? AND team = ?
            """,
            (sport.upper(), team),
        ).fetchall()
        return [dict(r) for r in rows]


def compute_nba_league_avg_game_injury_from_rows(rows: list[Any]) -> float | None:
    """
    Compute dynamic expected league-average combined game injury impact across 30 NBA teams:
      2.0 * (sum(min(team_sum, MAX_NBA_INJURY_CAP)) / 30.0), clamped to [1.0, 2.4].
    Returns None when team_injuries has no positive NBA injury rows (never hardcodes a fallback center).
    """
    if not rows:
        return None
    total_capped = sum(min(max(0.0, float(r["team_sum"] or 0.0)), MAX_NBA_INJURY_CAP) for r in rows)
    if total_capped <= 0.0:
        return None
    raw_center = 2.0 * (total_capped / NBA_NUM_TEAMS)
    return round(max(NBA_INJURY_CENTER_MIN, min(NBA_INJURY_CENTER_MAX, raw_center)), 3)


def compute_nba_team_injury_def_from_rows(rows: list[Any]) -> float | None:
    """
    Defensive part of a team's capped NBA injury impact: sum(impact_def) rescaled so OFF + DEF equals the
    capped/rounded team impact. 0.0 with no injuries; None when any row lacks impact_def (legacy rows -> legacy drag).
    """
    if not rows:
        return 0.0
    if any(r["impact_def"] is None for r in rows):
        return None
    raw = sum(max(0.0, float(r["impact_points"] or 0.0)) for r in rows)
    if raw <= 0.0:
        return 0.0
    capped = round(min(raw, MAX_NBA_INJURY_CAP), 2)
    dfn = sum(max(0.0, float(r["impact_def"])) for r in rows)
    return dfn * capped / raw


def compute_nba_league_injury_off_share_from_rows(rows: list[Any]) -> float | None:
    """
    League offensive share phi of the current NBA injury pool (every team's capped impact, defensive parts rescaled
    as compute_nba_team_injury_def_from_rows). None when the pool is empty or any row lacks impact_def.
    """
    by_team: dict[str, list[Any]] = {}
    for r in rows:
        by_team.setdefault(str(r["team"]), []).append(r)
    tot_pool = 0.0
    def_pool = 0.0
    for team_rows in by_team.values():
        d = compute_nba_team_injury_def_from_rows(team_rows)
        if d is None:
            return None
        tot_pool += min(sum(max(0.0, float(r["impact_points"] or 0.0)) for r in team_rows), MAX_NBA_INJURY_CAP)
        def_pool += d
    if tot_pool <= 0.0:
        return None
    return 1.0 - def_pool / tot_pool


def _nba_injury_split_rows(conn: Any, team: str | None = None) -> list[Any]:
    sql = "SELECT team, impact_points, impact_def FROM team_injuries WHERE sport = 'NBA'"
    return conn.execute(sql + (" AND team = ?" if team else ""), ((team,) if team else ())).fetchall()


def get_team_injury_def(team: str, db_path: Path | None = None) -> float | None:
    """Defensive part of an NBA team's capped injury impact (None -> legacy single totals drag)."""
    with db_session(db_path=db_path, read_only=False) as conn:
        return compute_nba_team_injury_def_from_rows(_nba_injury_split_rows(conn, team))


def get_nba_league_injury_off_share(db_path: Path | None = None) -> float | None:
    """League offensive share phi of the current NBA injury pool from team_injuries."""
    with db_session(db_path=db_path, read_only=False) as conn:
        return compute_nba_league_injury_off_share_from_rows(_nba_injury_split_rows(conn))


def get_nba_league_avg_game_injury(db_path: Path | None = None) -> float | None:
    """Compute dynamic NBA league-average combined game injury impact from team_injuries, clamped to [1.0, 2.4]."""
    with db_session(db_path=db_path, read_only=False) as conn:
        rows = conn.execute(
            """
            SELECT team, COALESCE(SUM(impact_points), 0.0) AS team_sum
            FROM team_injuries
            WHERE sport = 'NBA'
            GROUP BY team
            """
        ).fetchall()
    return compute_nba_league_avg_game_injury_from_rows(rows)


def get_nba_league_averages(db_path: Path | None = None) -> tuple[float | None, float | None]:
    """Compute current NBA league mean OffRtg and Pace across latest team_stats rows."""
    with db_session(db_path=db_path, read_only=False) as conn:
        rows = conn.execute(
            """
            SELECT t.off_metric, t.pace_or_tempo
            FROM team_stats t
            INNER JOIN (
                SELECT team, MAX(id) AS max_id
                FROM team_stats
                WHERE sport = 'NBA'
                GROUP BY team
            ) latest ON t.id = latest.max_id
            WHERE t.off_metric IS NOT NULL AND t.pace_or_tempo IS NOT NULL
            """
        ).fetchall()
    if len(rows) < 10:
        return None, None
    return (
        sum(float(r["off_metric"]) for r in rows) / len(rows),
        sum(float(r["pace_or_tempo"]) for r in rows) / len(rows),
    )


def get_nhl_league_average_goals(db_path: Path | None = None) -> float | None:
    """Compute current NHL league mean goals/60 across latest team_stats rows."""
    with db_session(db_path=db_path, read_only=False) as conn:
        rows = conn.execute(
            """
            SELECT t.off_metric
            FROM team_stats t
            INNER JOIN (
                SELECT team, MAX(id) AS max_id
                FROM team_stats
                WHERE sport = 'NHL'
                GROUP BY team
            ) latest ON t.id = latest.max_id
            WHERE t.off_metric IS NOT NULL
            """
        ).fetchall()
    if len(rows) < 10:
        return None
    return sum(float(r["off_metric"]) for r in rows) / len(rows)


def get_nhl_game_goalies(
    game_id: str | None,
    home_team: str,
    away_team: str,
    db_path: Path | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, float | None, float | None]:
    """Load (home_goalie, away_goalie, home_starter_gsax, away_starter_gsax) from nhl_game_goalies & nhl_team_goalies."""
    h_g = a_g = None
    h_base = a_base = None
    try:
        with db_session(db_path=db_path, read_only=False) as conn:
            if game_id:
                g_rows = conn.execute(
                    "SELECT * FROM nhl_game_goalies WHERE game_id = ?",
                    (game_id,),
                ).fetchall()
                for r in g_rows:
                    d = dict(r)
                    if d["team"] == home_team:
                        h_g = d
                    elif d["team"] == away_team:
                        a_g = d
            for t_name, setter in ((home_team, "h"), (away_team, "a")):
                st_row = conn.execute(
                    """
                    SELECT goalie_name, gsax_per_60, save_pct, games_played
                    FROM nhl_team_goalies
                    WHERE team = ?
                    ORDER BY is_starter DESC, icetime_sec DESC
                    LIMIT 1
                    """,
                    (t_name,),
                ).fetchone()
                if st_row:
                    if setter == "h":
                        h_base = float(st_row["gsax_per_60"])
                        if h_g is None:
                            h_g = {
                                "goalie_name": st_row["goalie_name"],
                                "is_confirmed": 0,
                                "gsax_per_60": h_base,
                                "save_pct": st_row["save_pct"],
                                "games_played": st_row["games_played"],
                            }
                    else:
                        a_base = float(st_row["gsax_per_60"])
                        if a_g is None:
                            a_g = {
                                "goalie_name": st_row["goalie_name"],
                                "is_confirmed": 0,
                                "gsax_per_60": a_base,
                                "save_pct": st_row["save_pct"],
                                "games_played": st_row["games_played"],
                            }
    except Exception:
        pass
    return h_g, a_g, h_base, a_base


def _safe_rest_days(value: Any, default: int = 1) -> int:
    """Safely parse rest_days without coercing 0 (Back-to-Back) to default."""
    return int(value) if value is not None else default


def get_game_rest_days(
    conn: Any,
    sport: str,
    team: str,
    commence_time: str | None,
    fallback_rest: int,
) -> int:
    """Compute exact per-game NBA/NHL rest_days from scheduled/played games so tomorrow's B2Bs are always caught."""
    if not commence_time:
        return fallback_rest
    try:
        et_tz = ZoneInfo("America/New_York")
        game_et_date = datetime.fromisoformat(str(commence_time).replace("Z", "+00:00")).astimezone(et_tz).date()
    except Exception:
        return fallback_rest
    rows = conn.execute(
        """
        SELECT commence_time FROM games
        WHERE sport = ? AND (home_team = ? OR away_team = ?) AND commence_time < ?
        ORDER BY commence_time DESC
        LIMIT 5
        """,
        (sport.upper(), team, team, commence_time),
    ).fetchall()
    for r in rows:
        try:
            prev_et_date = datetime.fromisoformat(str(r["commence_time"]).replace("Z", "+00:00")).astimezone(et_tz).date()
            delta_days = (game_et_date - prev_et_date).days
            if delta_days >= 1:
                return max(0, min(delta_days - 1, 7))
        except Exception:
            continue
    return fallback_rest


def compute_fair_line_for_game(
    sport: str,
    home_team: str,
    away_team: str,
    db_path: Path | None = None,
    apply_injuries: bool = True,
    is_neutral: bool = False,
    is_indoor: bool = False,
    weather_condition: str | None = None,
    game_id: str | None = None,
    commence_time: str | None = None,
) -> FairLineResult | None:
    """Load latest team stats, half profiles & injury impacts from SQLite and calculate the fair spread/total."""
    home_stats = get_latest_team_stats(sport, home_team, db_path=db_path)
    away_stats = get_latest_team_stats(sport, away_team, db_path=db_path)
    if not home_stats or not away_stats:
        return None

    h_inj = get_team_injury_impact(sport, home_team, db_path=db_path) if apply_injuries else 0.0
    a_inj = get_team_injury_impact(sport, away_team, db_path=db_path) if apply_injuries else 0.0

    sport_upper = sport.upper()
    if sport_upper in ("NBA", "NHL"):
        home_stats = dict(home_stats)
        away_stats = dict(away_stats)
        with db_session(db_path=db_path, read_only=False) as conn:
            effective_commence = commence_time
            if not effective_commence and game_id:
                row = conn.execute(
                    "SELECT commence_time FROM games WHERE game_id = ? LIMIT 1",
                    (game_id,),
                ).fetchone()
                if row and row["commence_time"]:
                    effective_commence = str(row["commence_time"])
            home_stats["rest_days"] = get_game_rest_days(
                conn,
                sport_upper,
                home_team,
                effective_commence,
                _safe_rest_days(home_stats.get("rest_days"), 1),
            )
            away_stats["rest_days"] = get_game_rest_days(
                conn,
                sport_upper,
                away_team,
                effective_commence,
                _safe_rest_days(away_stats.get("rest_days"), 1),
            )

    if sport_upper == "NBA":
        lg_rtg, lg_pace = get_nba_league_averages(db_path=db_path)
        lg_inj = get_nba_league_avg_game_injury(db_path=db_path) if apply_injuries else None
        h_def = get_team_injury_def(home_team, db_path=db_path) if apply_injuries else None
        a_def = get_team_injury_def(away_team, db_path=db_path) if apply_injuries else None
        lg_off_share = get_nba_league_injury_off_share(db_path=db_path) if apply_injuries else None
        return calculate_nba_fair_line(
            home_stats,
            away_stats,
            home_injury_impact=h_inj,
            away_injury_impact=a_inj,
            is_neutral=is_neutral,
            league_avg_rtg=lg_rtg,
            league_avg_pace=lg_pace,
            league_avg_game_injury=lg_inj,
            home_injury_def=h_def,
            away_injury_def=a_def,
            league_injury_off_share=lg_off_share,
        )
    if sport_upper == "NHL":
        lg_g = get_nhl_league_average_goals(db_path=db_path)
        h_g, a_g, h_base, a_base = get_nhl_game_goalies(game_id, home_team, away_team, db_path=db_path)
        h_inj_rows = get_team_injuries(sport_upper, home_team, db_path=db_path) if apply_injuries else []
        a_inj_rows = get_team_injuries(sport_upper, away_team, db_path=db_path) if apply_injuries else []
        return calculate_nhl_fair_line(
            home_stats,
            away_stats,
            home_injury_impact=h_inj,
            away_injury_impact=a_inj,
            is_neutral=is_neutral,
            league_avg_goals=lg_g,
            home_goalie=h_g,
            away_goalie=a_g,
            home_team_starter_gsax=h_base,
            away_team_starter_gsax=a_base,
            home_injuries=h_inj_rows,
            away_injuries=a_inj_rows,
        )
    if sport_upper == "NFL":
        h_prof = get_latest_team_half_profile(sport_upper, home_team, db_path=db_path)
        a_prof = get_latest_team_half_profile(sport_upper, away_team, db_path=db_path)
        h_inj_rows = get_team_injuries(sport_upper, home_team, db_path=db_path) if apply_injuries else []
        a_inj_rows = get_team_injuries(sport_upper, away_team, db_path=db_path) if apply_injuries else []
        return calculate_nfl_fair_line(
            home_stats,
            away_stats,
            home_injury_impact=h_inj,
            away_injury_impact=a_inj,
            is_neutral=is_neutral,
            is_indoor=is_indoor,
            weather_condition=weather_condition,
            home_half_profile=h_prof,
            away_half_profile=a_prof,
            home_injuries=h_inj_rows,
            away_injuries=a_inj_rows,
        )
    raise ValueError(f"Unsupported sport: {sport}")
