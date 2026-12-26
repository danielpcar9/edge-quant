"""End-to-end verification tests covering Steps 1 through 6 backend logic."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from api.server import create_app
from db.database import db_session, init_db
from engine.evaluator import evaluate_matchup
from engine.fair_line import calculate_nba_fair_line, calculate_nfl_fair_line
from engine.market_signals import crossed_nfl_key_number, detect_nba_injury_shock, evaluate_market_signals, evaluate_total_market_signals
from engine.probability import (
    compute_moneyline_ev,
    compute_signal_verdict,
    compute_total_verdict,
    simulate_joint_scores,
    simulate_spread_probability,
    simulate_total_probability,
)
from engine.ridge_ratings import solve_nfl_bayesian_epa
from ingestors.defensive_context import compute_nba_defensive_context, compute_nfl_defensive_context
from ingestors.game_context import compute_nfl_extreme_weather_total_adj, nba_timezone_delta
from ingestors.injuries import parse_espn_injuries
from ingestors.odds_api import persist_odds_events
from ingestors.splits_scraper import extract_next_data_json, parse_action_network_next_data
from ingestors.stats_nba import blend_nba_stats, compute_rest_days_from_gamelog
from ingestors.stats_nfl import compute_nfl_team_metrics
from scripts.export_static import export_static_json
from scripts.seed_demo import seed_demo_data
from validation.clv_tracker import compute_no_vig_closing_line, update_clv_records


def test_step1_sqlite_wal_schema(tmp_path: Path) -> None:
    db_file = tmp_path / "test_mvp.db"
    info = init_db(db_path=db_file)
    assert info["journal_mode"].lower() == "wal"
    assert set(info["tables"]) == {
        "data_quality_reports",
        "games",
        "last_signals",
        "model_predictions_log",
        "moneyline_odds",
        "moneyline_quote_rejections",
        "nba_game_results",
        "nba_injury_snapshots",
        "nba_injury_team_log",
        "nba_results_fetch_log",
        "nhl_game_goalies",
        "nhl_team_goalies",
        "odds_snapshots",
        "public_splits",
        "quiniela_snapshots",
        "signals_log",
        "team_defensive_context",
        "team_half_profiles",
        "team_injuries",
        "team_matchup_stats",
        "team_recent_games",
        "team_stats",
    }
    assert len(info["indexes"]) >= 8


def test_step2_nfl_weighted_epa_and_nba_rest() -> None:
    # Synthetic NFL PBP: 5 weeks for KC (off EPA improves sharply in last 4 games)
    rows = []
    for week, epa in [(1, -0.10), (2, 0.20), (3, 0.20), (4, 0.20), (5, 0.20)]:
        for _ in range(10):
            rows.append(
                {
                    "posteam": "KC",
                    "defteam": "BUF",
                    "epa": epa,
                    "play_type": "pass",
                    "game_id": f"2026_0{week}_KC_BUF",
                    "week": week,
                    "success": 1.0 if epa > 0 else 0.0,
                }
            )
            rows.append(
                {
                    "posteam": "BUF",
                    "defteam": "KC",
                    "epa": 0.05,
                    "play_type": "run",
                    "game_id": f"2026_0{week}_KC_BUF",
                    "week": week,
                    "success": 1.0,
                }
            )
    metrics = compute_nfl_team_metrics(pd.DataFrame(rows))
    kc = next(m for m in metrics if m["team"] == "Kansas City Chiefs")
    # Season avg = (-0.1 + 0.8)/5 = 0.14; Last 4 avg = 0.20 -> 0.6*0.20 + 0.4*0.14 = 0.176
    assert abs(kc["off_metric"] - 0.176) < 1e-3

    # NBA B2B detection
    ref_date = datetime(2026, 11, 21, tzinfo=timezone.utc).date()
    gamelog = pd.DataFrame(
        [
            {"TEAM_NAME": "Denver Nuggets", "GAME_DATE": "2026-11-20"},  # Played yesterday => 0 rest (B2B)
            {"TEAM_NAME": "Boston Celtics", "GAME_DATE": "2026-11-18"},  # 2 days rest
        ]
    )
    rest = compute_rest_days_from_gamelog(gamelog, reference_date=ref_date)
    assert rest["Denver Nuggets"] == 0
    assert rest["Boston Celtics"] == 2

    season_df = pd.DataFrame(
        [{"TEAM_NAME": "Boston Celtics", "OFF_RATING": 120.0, "DEF_RATING": 110.0, "NET_RATING": 10.0, "PACE": 98.0}]
    )
    recent_df = pd.DataFrame(
        [{"TEAM_NAME": "Boston Celtics", "OFF_RATING": 124.0, "DEF_RATING": 108.0, "NET_RATING": 16.0, "PACE": 100.0}]
    )
    blended = blend_nba_stats(season_df, recent_df, rest_map=rest)
    assert abs(blended[0]["net_metric"] - 13.6) < 0.05  # 0.6*16 + 0.4*10
    assert blended[0]["rest_days"] == 2


def test_step3_odds_opening_closing_and_splits_parser(tmp_path: Path) -> None:
    db_file = tmp_path / "test_step3.db"
    init_db(db_path=db_file)
    commence = datetime(2026, 11, 22, 18, 0, tzinfo=timezone.utc)
    event = {
        "id": "game_nfl_1",
        "home_team": "Kansas City Chiefs",
        "away_team": "Buffalo Bills",
        "commence_time": commence.isoformat(),
        "bookmakers": [
            {
                "key": "pinnacle",
                "markets": [
                    {
                        "key": "spreads",
                        "outcomes": [
                            {"name": "Kansas City Chiefs", "point": -3.0, "price": -108},
                            {"name": "Buffalo Bills", "point": 3.0, "price": -108},
                        ],
                    }
                ],
            }
        ],
    }

    # First capture (5 hours before kickoff) -> is_opening=1, is_closing=0
    persist_odds_events("NFL", [event], captured_at=commence - timedelta(hours=5), db_path=db_file)
    # Second capture (6 minutes before kickoff) -> is_opening=0, is_closing=1
    event["bookmakers"][0]["markets"][0]["outcomes"][0]["point"] = -3.5
    event["bookmakers"][0]["markets"][0]["outcomes"][1]["point"] = 3.5
    persist_odds_events("NFL", [event], captured_at=commence - timedelta(minutes=6), db_path=db_file)

    with db_session(db_path=db_file) as conn:
        snaps = conn.execute("SELECT * FROM odds_snapshots ORDER BY id ASC").fetchall()
    assert len(snaps) == 2
    assert snaps[0]["is_opening"] == 1 and snaps[0]["is_closing"] == 0
    assert snaps[1]["is_opening"] == 0 and snaps[1]["is_closing"] == 1

    # __NEXT_DATA__ parser check
    html = """
    <html><body><script id="__NEXT_DATA__" type="application/json">
    {"props":{"pageProps":{"games":[{"home_team_id":1,"away_team_id":2,"teams":[{"id":1,"full_name":"Buffalo Bills"},{"id":2,"full_name":"Kansas City Chiefs"}],"odds":[{"spread_home_public":34,"spread_away_public":66,"spread_home_money":58,"spread_away_money":42}]}]}}}
    </script></body></html>
    """
    nd = extract_next_data_json(html)
    assert nd is not None
    parsed = parse_action_network_next_data("NFL", nd)
    assert len(parsed) == 1
    assert parsed[0]["home_team"] == "Buffalo Bills"
    assert parsed[0]["home_bets_pct"] == 34.0
    assert parsed[0]["home_money_pct"] == 58.0


def test_step4_fair_line_rlm_sharp_and_injury_shock() -> None:
    # NBA Fair Line with Away B2B penalty (+1.5 to home), HCA (+1.7), and 0.78 NetRtg shrinkage
    fair = calculate_nba_fair_line(
        {"team": "Oklahoma City Thunder", "off_metric": 119.0, "def_metric": 106.0, "net_metric": 13.0, "pace_or_tempo": 100.0, "rest_days": 2},
        {"team": "Denver Nuggets", "off_metric": 117.0, "def_metric": 114.0, "net_metric": 3.0, "pace_or_tempo": 100.0, "rest_days": 0},
    )
    # (13 - 3) * 0.78 * (99.8/100) + 1.7 + 1.5 = +10.98 => fair_home_spread = -10.98
    assert fair.fair_home_spread == -10.98

    # NFL Key Number #3 check
    assert crossed_nfl_key_number(-2.5, -3.5) == 3.0
    assert crossed_nfl_key_number(+3.5, +2.5) == 3.0

    # Injury shock > 2.5 pts in <= 15 minutes
    t0 = datetime(2026, 11, 21, 18, 0, tzinfo=timezone.utc)
    shock_snaps = [
        {"timestamp": t0.isoformat(), "home_line": -6.5, "is_opening": 1},
        {"timestamp": (t0 + timedelta(minutes=10)).isoformat(), "home_line": -3.5, "is_opening": 0},
    ]
    assert detect_nba_injury_shock(shock_snaps) is True

    # Tier 1 confirmation
    game = {"game_id": "g1", "sport": "NBA", "home_team": "Oklahoma City Thunder", "away_team": "Denver Nuggets", "commence_time": t0.isoformat()}
    # Real two-way prices are required (missing odds => SKIP, never an assumed -110)
    normal_snaps = [
        {"timestamp": (t0 - timedelta(hours=5)).isoformat(), "home_line": -7.0, "home_odds": -110.0, "away_odds": -110.0, "is_opening": 1},
        {"timestamp": t0.isoformat(), "home_line": -8.5, "home_odds": -110.0, "away_odds": -110.0, "is_opening": 0},
    ]
    market = evaluate_market_signals(
        sport="NBA",
        snapshots=normal_snaps,
        latest_split={"home_bets_pct": 35.0, "away_bets_pct": 65.0, "home_money_pct": 59.0, "away_money_pct": 41.0},
    )
    assert market is not None
    assert market.rlm_detected is True and market.rlm_side == "home"
    assert market.sharp_money_detected is True and market.sharp_side == "home"
    assert market.injury_shock is False

    sig = evaluate_matchup(game, fair, market)
    assert sig is not None
    assert sig.tier == 1
    assert sig.stake_units == 1.0
    assert sig.stat_edge == 2.48


def test_step5_clv_calculation(tmp_path: Path) -> None:
    # Underdog taken at +4.5, Pinnacle closes +3.0 (-108/-108) => CLV = +1.5
    no_vig = compute_no_vig_closing_line(3.0, -108, -108, sport="NFL")
    assert no_vig == 3.0
    assert round(4.5 - no_vig, 2) == 1.5

    db_file = tmp_path / "test_clv.db"
    seed_demo_data(db_path=db_file, reset=True)
    updated = update_clv_records(db_path=db_file)
    assert updated == 0  # Already computed during seed_demo_data

    # Verify API endpoints against seeded WAL database
    app = create_app(db_path=db_file)
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_active = client.get("/api/signals/active")
    assert r_active.status_code == 200
    active_data = r_active.json()
    assert active_data["count"] == 7
    assert (active_data["summary"]["confluence_3_count"] + active_data["summary"]["confluence_2_count"]) >= 2
    assert active_data["summary"]["blocked_count"] == 1

    first_gid = active_data["signals"][0]["game_id"]
    r_hist = client.get(f"/api/odds/history/{first_gid}")
    assert r_hist.status_code == 200
    assert len(r_hist.json()["history"]) >= 3

    r_clv = client.get("/api/validation/clv")
    assert r_clv.status_code == 200
    clv_data = r_clv.json()
    assert clv_data["overall"]["count"] == 24
    assert clv_data["overall"]["positive_clv_pct"] > 55.0
    assert clv_data["breakdown"]["stats_plus_market"]["avg_clv_points"] > clv_data["breakdown"]["stats_only"]["avg_clv_points"]
    sample_recent = clv_data["recent_signals"][0]
    assert "fair_line" in sample_recent
    assert "outcome" in sample_recent and sample_recent["outcome"] in ("win", "loss", "push", None)
    assert "profit_units" in sample_recent
    assert "bookmaker" in sample_recent


def test_injury_flag_parsing_and_fair_line_adjustment() -> None:
    now = datetime(2026, 11, 21, 7, 0, tzinfo=timezone.utc)
    nfl_payload = {
        "injuries": [
            {
                "displayName": "Minnesota Vikings",
                "injuries": [
                    {
                        "status": "Out",
                        "date": "2026-11-20T20:00Z",
                        "shortComment": "Murray (hamstring) has been ruled out for Sunday night.",
                        "details": {"type": "Hamstring"},
                        "athlete": {"displayName": "Kyler Murray", "position": {"abbreviation": "QB"}},
                    }
                ],
            }
        ]
    }
    records, summary = parse_espn_injuries("NFL", nfl_payload, now=now)
    assert len(records) == 1
    assert summary["Minnesota Vikings"]["injury_flag"] == 1
    assert summary["Minnesota Vikings"]["impact_points"] == 3.0

    # NBA star weighting
    nba_payload = {
        "injuries": [
            {
                "displayName": "Boston Celtics",
                "injuries": [
                    {
                        "status": "Day-To-Day",
                        "date": "2026-11-21T01:00Z",
                        "shortComment": "Tatum (rest) is questionable.",
                        "details": {"type": "Rest"},
                        "athlete": {"displayName": "Jayson Tatum", "position": {"abbreviation": "F"}},
                    }
                ],
            }
        ]
    }
    usage = {"jaysontatum": {"min": 35.2, "pts": 27.4, "plus_minus": 8.0, "gp": 14.0}}
    nba_recs, nba_sum = parse_espn_injuries("NBA", nba_payload, usage_lookup=usage, now=now)
    assert len(nba_recs) == 1
    assert 1.1 <= nba_recs[0]["impact_points"] <= 1.8

    # Neutral site removes HFA/HCA, NBA B2B + >=2 timezones adds travel fatigue, NFL extreme outdoor weather lowers total
    nfl_home = calculate_nfl_fair_line(
        {"team": "San Francisco 49ers", "off_metric": 0.15, "def_metric": -0.05, "net_metric": 0.20, "pace_or_tempo": 64.0},
        {"team": "Minnesota Vikings", "off_metric": 0.05, "def_metric": -0.05, "net_metric": 0.10, "pace_or_tempo": 64.0},
        is_neutral=False,
        is_indoor=False,
        weather_condition="Clear (65°F)",
    )
    nfl_neutral_rain = calculate_nfl_fair_line(
        {"team": "San Francisco 49ers", "off_metric": 0.15, "def_metric": -0.05, "net_metric": 0.20, "pace_or_tempo": 64.0},
        {"team": "Minnesota Vikings", "off_metric": 0.05, "def_metric": -0.05, "net_metric": 0.10, "pace_or_tempo": 64.0},
        is_neutral=True,
        is_indoor=False,
        weather_condition="Rain (54°F)",
    )
    assert round(nfl_neutral_rain.fair_home_spread - nfl_home.fair_home_spread, 2) == 1.8
    assert nfl_neutral_rain.weather_total_adjustment == -1.5
    assert compute_nfl_extreme_weather_total_adj(is_indoor=True, weather_condition="Heavy Snow (10°F)") == 0.0
    assert nba_timezone_delta("Boston Celtics", "Golden State Warriors") == 3

    # Opening-line Bayesian prior (0.85 model + 0.15 opening) smooths extreme Monte Carlo probability
    p_pure, _, _, _, _ = simulate_spread_probability("NBA", -15.0, -5.0, -110)
    p_prior, _, _, _, _ = simulate_spread_probability("NBA", -15.0, -5.0, -110, opening_side_line=-5.0)
    assert p_prior < p_pure

    # Fair line incorporates injury adjustment cleanly
    base = calculate_nba_fair_line(
        {"team": "Sacramento Kings", "off_metric": 108.0, "def_metric": 118.0, "net_metric": -10.0, "pace_or_tempo": 100.0, "rest_days": 1},
        {"team": "Boston Celtics", "off_metric": 118.0, "def_metric": 106.0, "net_metric": 12.0, "pace_or_tempo": 100.0, "rest_days": 2},
        home_injury_impact=0.0,
        away_injury_impact=0.0,
    )
    adjusted = calculate_nba_fair_line(
        {"team": "Sacramento Kings", "off_metric": 108.0, "def_metric": 118.0, "net_metric": -10.0, "pace_or_tempo": 100.0, "rest_days": 1},
        {"team": "Boston Celtics", "off_metric": 118.0, "def_metric": 106.0, "net_metric": 12.0, "pace_or_tempo": 100.0, "rest_days": 2},
        home_injury_impact=0.0,
        away_injury_impact=2.0,
    )
    assert adjusted.injury_adjustment == 2.0
    assert adjusted.fair_home_spread == round(base.fair_home_spread - 2.0, 2)


def test_monte_carlo_ev_kelly_and_verdict() -> None:
    # Strong +3.0 pt NFL edge at -110 should yield ~58-59% cover prob, positive EV%, positive 0.25x Kelly
    cover, push, implied, ev_pct, kelly_u = simulate_spread_probability(
        sport="NFL",
        side_fair_line=-6.5,
        side_market_line=-3.5,
        side_odds=-110,
    )
    assert push == 0.0
    assert abs(implied - 52.4) < 0.2
    assert 56.0 <= cover <= 62.0
    assert ev_pct > 7.0
    assert 0.5 <= kelly_u <= 1.5

    # Tiny +0.3 pt edge at -110 is negative EV (vig eats the edge)
    _, _, _, ev_neg, kelly_zero = simulate_spread_probability(
        sport="NFL",
        side_fair_line=-3.8,
        side_market_line=-3.5,
        side_odds=-110,
    )
    assert ev_neg < 0.0
    assert kelly_zero == 0.0

    # 3-pillar confluence logic:
    # 3/3 (Fair + Sharp + RLM, EV+) -> PICK (Confianza Muy Alta · EV+, 88-95%)
    # 2/3 (Fair + Sharp, EV+)       -> PICK (Confianza Alta · EV+, 74-84%)
    # 1/3 (Fair only Tier 2, EV+)   -> MAYBE (Hay valor · 0.5u, 56-68%)
    # 0/3 / Tier 0                  -> SKIP
    v_3of3 = compute_signal_verdict("NFL", -6.5, -3.5, -110, tier=1, fair_edge_ok=True, injury_shock=False, recommended_side_injured=False, rlm_detected=True, sharp_money_detected=True)
    v_2of3 = compute_signal_verdict("NFL", -6.5, -3.5, -110, tier=1, fair_edge_ok=True, injury_shock=False, recommended_side_injured=False, rlm_detected=False, sharp_money_detected=True)
    v_1of3 = compute_signal_verdict("NFL", -6.5, -3.5, -110, tier=2, fair_edge_ok=True, injury_shock=False, recommended_side_injured=False, rlm_detected=False, sharp_money_detected=False)
    v_skip = compute_signal_verdict("NFL", -6.5, -3.5, -110, tier=0, fair_edge_ok=False, injury_shock=False, recommended_side_injured=False, rlm_detected=False, sharp_money_detected=False)
    assert v_3of3.verdict == "PICK" and v_3of3.confluence_score == 3 and v_3of3.confidence_tier == "very_high"
    assert 88 <= v_3of3.confidence_score <= 95
    assert v_2of3.verdict == "PICK" and v_2of3.confluence_score == 2 and v_2of3.confidence_tier == "high"
    assert 74 <= v_2of3.confidence_score <= 84
    assert "alta" in v_2of3.confidence_label.lower()
    assert v_1of3.verdict == "MAYBE" and v_1of3.confluence_score == 1 and v_1of3.confidence_tier == "medium"
    assert 56 <= v_1of3.confidence_score <= 68
    assert "0.5u" in v_1of3.confidence_label.lower()
    assert v_skip.verdict == "SKIP" and v_skip.kelly_units == 0.0 and v_skip.confidence_tier == "low"

    # Totals (Over / Under) RLM + Sharp + 3/3 PICK verification
    t0 = datetime(2026, 11, 21, 18, 0, tzinfo=timezone.utc)
    tot_snaps = [
        {"timestamp": (t0 - timedelta(hours=4)).isoformat(), "home_line": 218.5, "is_opening": 1},
        {"timestamp": t0.isoformat(), "home_line": 215.5, "is_opening": 0},
    ]
    tot_mkt = evaluate_total_market_signals(
        sport="NBA",
        snapshots=tot_snaps,
        latest_split={"home_bets_pct": 71.0, "away_bets_pct": 29.0, "home_money_pct": 44.0, "away_money_pct": 56.0},
    )
    assert tot_mkt is not None
    assert tot_mkt.rlm_detected is True and tot_mkt.rlm_side == "under"
    assert tot_mkt.sharp_money_detected is True and tot_mkt.sharp_side == "under"

    # Money below 55% should NOT qualify as Sharp Money even if diff >= 10%
    tot_low_money = evaluate_total_market_signals(
        sport="NBA",
        snapshots=tot_snaps,
        latest_split={"home_bets_pct": 71.0, "away_bets_pct": 29.0, "home_money_pct": 46.0, "away_money_pct": 54.0},
    )
    assert tot_low_money is not None
    assert tot_low_money.sharp_money_detected is False

    # Popular "Pros & Joes" side (>50% tickets, e.g. 72% tickets / 84% money) should NOT trigger contrarian Sharp
    tot_public_side = evaluate_total_market_signals(
        sport="NFL",
        snapshots=tot_snaps,
        latest_split={"home_bets_pct": 28.0, "away_bets_pct": 72.0, "home_money_pct": 16.0, "away_money_pct": 84.0},
    )
    assert tot_public_side is not None
    assert tot_public_side.sharp_money_detected is False

    tot_v = compute_total_verdict(
        sport="NBA",
        fair_total=210.0,
        market_total=215.5,
        side="under",
        side_odds=-110,
        tier=1,
        fair_edge_ok=True,
        injury_shock=False,
        any_team_injured=False,
        rlm_detected=True,
        sharp_money_detected=True,
    )
    assert tot_v.verdict == "PICK"
    assert tot_v.confluence_score == 3
    assert tot_v.ev_pct > 5.0

    # Joint Student-t 10,000-sim scores + Moneyline derivation
    h_pts, a_pts, j_sim = simulate_joint_scores("NBA", fair_home_spread=-6.5, fair_total=220.0)
    assert len(h_pts) == 10_000 and len(a_pts) == 10_000
    assert abs((j_sim.home_win_prob_pct + j_sim.away_win_prob_pct) - 100.0) < 0.2
    assert j_sim.home_win_prob_pct > 62.0
    assert j_sim.home_fair_ml_odds < -150
    ml_ev = compute_moneyline_ev(j_sim.home_win_prob_pct, -130)
    assert ml_ev is not None and ml_ev > 5.0

    # Opponent-adjusted Bayesian Ridge EPA (beating elite defense > beating weak defense with same raw EPA)
    ridge = solve_nfl_bayesian_epa(
        [
            {"off_team": "T1", "def_team": "ELITE_DEF", "epa": 0.10, "weight": 1.0},
            {"off_team": "T2", "def_team": "WEAK_DEF", "epa": 0.10, "weight": 1.0},
            {"off_team": "T3", "def_team": "ELITE_DEF", "epa": -0.25, "weight": 1.0},
            {"off_team": "T4", "def_team": "ELITE_DEF", "epa": -0.20, "weight": 1.0},
            {"off_team": "T3", "def_team": "WEAK_DEF", "epa": 0.25, "weight": 1.0},
            {"off_team": "T4", "def_team": "WEAK_DEF", "epa": 0.20, "weight": 1.0},
        ],
        alpha=1.0,
    )
    assert ridge["T1"][0] > ridge["T2"][0]
    assert ridge["ELITE_DEF"][1] < ridge["WEAK_DEF"][1]


def test_active_signals_lead_side_with_single_vs_double_opposing_market_signal(tmp_path: Path) -> None:
    db_file = tmp_path / "test_lead_side.db"
    init_db(db_path=db_file)
    now = datetime.now(timezone.utc)
    commence = (now + timedelta(hours=2)).isoformat()
    t_open = (now - timedelta(hours=10)).isoformat()
    t_curr = (now - timedelta(minutes=15)).isoformat()

    with db_session(db_path=db_file) as conn:
        # Game 1: Wizards fair ~+8.7 vs market +10.5 (+1.8 edge < 2.0 threshold -> 0/3),
        # while Boston has ONLY RLM (1/3). Wizards should remain lead with SKIP + conflict warning.
        conn.execute(
            """
            INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status)
            VALUES ('g_rlm_only', 'NBA', 'Washington Wizards', 'Boston Celtics', ?, 'scheduled')
            """,
            (commence,),
        )
        conn.execute(
            """
            INSERT INTO team_stats (sport, team, off_metric, def_metric, net_metric, pace_or_tempo, rest_days, injury_flag, updated_at)
            VALUES
              ('NBA', 'Washington Wizards', 111.16, 117.08, -5.96, 98.84, 1, 0, ?),
              ('NBA', 'Boston Celtics', 113.08, 104.90, 8.14, 95.55, 1, 0, ?)
            """,
            (t_open, t_open),
        )
        conn.execute(
            """
            INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing)
            VALUES
              ('g_rlm_only', ?, 'consensus', 'spreads', 5.5, -110, -5.5, -110, 1, 0),
              ('g_rlm_only', ?, 'consensus', 'spreads', 10.5, -103, -10.5, -110, 0, 0)
            """,
            (t_open, t_curr),
        )
        conn.execute(
            """
            INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct)
            VALUES ('g_rlm_only', ?, 'action_network', 'spreads', 68.0, 32.0, 64.0, 36.0)
            """,
            (t_curr,),
        )

        # Game 2: Same fair/market lines, but Boston has BOTH RLM + Sharp Money (2/3 Solo Mercado).
        # Boston should lead as MAYBE (2/3 Solo Mercado).
        conn.execute(
            """
            INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status)
            VALUES ('g_sharp_rlm', 'NBA', 'Washington Wizards', 'Boston Celtics', ?, 'scheduled')
            """,
            (commence,),
        )
        conn.execute(
            """
            INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing)
            VALUES
              ('g_sharp_rlm', ?, 'consensus', 'spreads', 5.5, -110, -5.5, -110, 1, 0),
              ('g_sharp_rlm', ?, 'consensus', 'spreads', 10.5, -103, -10.5, -110, 0, 0)
            """,
            (t_open, t_curr),
        )
        conn.execute(
            """
            INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct)
            VALUES ('g_sharp_rlm', ?, 'action_network', 'spreads', 68.0, 32.0, 42.0, 58.0)
            """,
            (t_curr,),
        )

    client = TestClient(create_app(db_path=db_file))
    resp = client.get("/api/signals/active?sport=NBA&market=spreads")
    assert resp.status_code == 200
    by_id = {s["game_id"]: s for s in resp.json()["signals"]}

    sig_rlm_only = by_id["g_rlm_only"]
    assert sig_rlm_only["recommended_team"] == "Washington Wizards"
    assert sig_rlm_only["recommended_side"] == "Washington Wizards +10.5"
    assert sig_rlm_only["stat_edge"] > 0
    assert sig_rlm_only["verdict"] == "SKIP"
    assert "RLM" in sig_rlm_only["verdict_reason"] and "Boston Celtics" in sig_rlm_only["verdict_reason"]
    assert sig_rlm_only["rlm_detected"] is True and sig_rlm_only["rlm_side"] == "away"

    sig_sharp_rlm = by_id["g_sharp_rlm"]
    assert sig_sharp_rlm["recommended_team"] == "Boston Celtics"
    assert sig_sharp_rlm["confluence_score"] == 2
    assert sig_sharp_rlm["verdict"] == "PICK"
    assert sig_sharp_rlm["confidence_tier"] == "high"
    assert sig_sharp_rlm["confidence_score"] == 72


def test_defensive_context_spanish_bullets_for_nfl_and_nba() -> None:
    import polars as pl

    pbp = pl.DataFrame(
        [
            {"defteam": "DET", "game_id": "g1", "season_type": "REG", "play_type": "pass", "pass_attempt": 1, "complete_pass": 1, "passing_yards": 300, "pass_touchdown": 3, "rush_attempt": 0, "rushing_yards": 0, "rush_touchdown": 0, "receiving_yards": 120, "receiver_player_id": "te1", "rusher_player_id": None, "passer_player_id": "qb1", "sack": 0, "interception": 0, "field_goal_result": None},
            {"defteam": "GB", "game_id": "g1", "season_type": "REG", "play_type": "pass", "pass_attempt": 1, "complete_pass": 0, "passing_yards": 150, "pass_touchdown": 0, "rush_attempt": 0, "rushing_yards": 0, "rush_touchdown": 0, "receiving_yards": 0, "receiver_player_id": None, "rusher_player_id": None, "passer_player_id": "qb2", "sack": 4, "interception": 2, "field_goal_result": None},
            {"defteam": "KC", "game_id": "g2", "season_type": "REG", "play_type": "run", "pass_attempt": 0, "complete_pass": 0, "passing_yards": 0, "pass_touchdown": 0, "rush_attempt": 1, "rushing_yards": 140, "rush_touchdown": 2, "receiving_yards": 0, "receiver_player_id": None, "rusher_player_id": "rb1", "passer_player_id": None, "sack": 0, "interception": 0, "field_goal_result": None},
            {"defteam": "BUF", "game_id": "g2", "season_type": "REG", "play_type": "pass", "pass_attempt": 1, "complete_pass": 1, "passing_yards": 200, "pass_touchdown": 1, "rush_attempt": 0, "rushing_yards": 0, "rush_touchdown": 0, "receiving_yards": 110, "receiver_player_id": "wr1", "rusher_player_id": None, "passer_player_id": "qb3", "sack": 1, "interception": 0, "field_goal_result": None},
        ]
    )
    roster = pl.DataFrame(
        [
            {"gsis_id": "te1", "position": "TE"},
            {"gsis_id": "rb1", "position": "RB"},
            {"gsis_id": "wr1", "position": "WR"},
        ]
    )
    nfl_rows = compute_nfl_defensive_context(pbp, roster_df=roster)
    det_labels = [r["label_es"] for r in nfl_rows if r["team"] == "Detroit Lions"]
    gb_labels = [r["label_es"] for r in nfl_rows if r["team"] == "Green Bay Packers"]
    assert any("TE" in lbl and "Permiten más" in lbl for lbl in det_labels)
    assert any("sacks" in lbl and "#1" in lbl for lbl in gb_labels)

    opp_df = pd.DataFrame(
        [
            {"TEAM_NAME": "Washington Wizards", "OPP_PTS": 124.5, "OPP_FG3M": 16.2, "OPP_REB": 48.0, "OPP_AST": 29.5, "OPP_FTA": 25.0, "OPP_TOV": 12.0},
            {"TEAM_NAME": "Boston Celtics", "OPP_PTS": 102.0, "OPP_FG3M": 11.0, "OPP_REB": 40.5, "OPP_AST": 22.0, "OPP_FTA": 18.0, "OPP_TOV": 17.5},
        ]
    )
    misc_df = pd.DataFrame(
        [
            {"TEAM_NAME": "Washington Wizards", "OPP_PTS_PAINT": 55.0, "OPP_PTS_FB": 18.0, "OPP_PTS_2ND_CHANCE": 16.0},
            {"TEAM_NAME": "Boston Celtics", "OPP_PTS_PAINT": 38.0, "OPP_PTS_FB": 11.0, "OPP_PTS_2ND_CHANCE": 10.5},
        ]
    )
    nba_rows = compute_nba_defensive_context(opp_df, misc_df=misc_df)
    wiz_labels = [r["label_es"] for r in nba_rows if r["team"] == "Washington Wizards"]
    bos_labels = [r["label_es"] for r in nba_rows if r["team"] == "Boston Celtics"]
    assert any("pintura" in lbl and "Permiten más" in lbl for lbl in wiz_labels)
    assert any("pérdidas" in lbl and "#1" in lbl for lbl in bos_labels)


def test_export_static_json_bundle(tmp_path: Path) -> None:
    db_file = tmp_path / "static_test.db"
    out_dir = tmp_path / "public_data"
    seed_demo_data(db_path=db_file, reset=True)
    meta = export_static_json(db_path=db_file, out_dir=out_dir)
    assert meta["mode"] == "static"
    assert meta["model_versions"] == {
        "nba_injury": "v6_official_pdf_single_040",
        "nba_injury_total_weights": {"off": 0.40, "def": 0.40},
        "nba_total": "v2_sos_noshrink_inj040",  # no OT/48 coverage: the pre-T3 ridge is the one that ran
        "nba_total_shrinkage": {"off": 1.0, "def": 1.0},
        "nba_total_ot48": {"n_finals": 0, "n_with_n_ot": 0, "coverage": 0.0, "active": False},
    }
    assert meta["spreads_count"] == 7
    assert meta["clv_count"] == 24
    for fname in ("spreads.json", "totals.json", "spreads_1h.json", "totals_1h.json", "clv.json", "clv_1h.json", "quiniela.json", "history.json", "meta.json"):
        assert (out_dir / fname).exists() and (out_dir / fname).stat().st_size > 10


def test_db_market_check_constraint_migration_is_lossless(tmp_path: Path) -> None:
    import sqlite3

    db_file = tmp_path / "legacy_schema.db"
    conn = sqlite3.connect(db_file)
    conn.executescript(
        """
        CREATE TABLE games (
            game_id TEXT PRIMARY KEY,
            sport TEXT NOT NULL,
            home_team TEXT NOT NULL,
            away_team TEXT NOT NULL,
            commence_time TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'scheduled',
            home_score INTEGER,
            away_score INTEGER
        );
        CREATE TABLE odds_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            bookmaker TEXT NOT NULL,
            market TEXT NOT NULL CHECK (market IN ('spreads', 'totals')),
            home_line REAL,
            home_odds REAL,
            away_line REAL,
            away_odds REAL,
            is_opening INTEGER NOT NULL DEFAULT 0,
            is_closing INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
        );
        CREATE TABLE public_splits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            source TEXT NOT NULL,
            market TEXT NOT NULL DEFAULT 'spreads' CHECK (market IN ('spreads', 'totals')),
            home_bets_pct REAL,
            away_bets_pct REAL,
            home_money_pct REAL,
            away_money_pct REAL,
            FOREIGN KEY (game_id) REFERENCES games(game_id) ON DELETE CASCADE
        );
        INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status)
        VALUES ('nfl_legacy_1', 'NFL', 'San Francisco 49ers', 'Seattle Seahawks', '2026-11-29T21:25:00+00:00', 'scheduled');
        INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening)
        VALUES ('nfl_legacy_1', '2026-11-26T12:00:00+00:00', 'consensus', 'spreads', -5.5, -110, 5.5, -110, 1);
        INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct)
        VALUES ('nfl_legacy_1', '2026-11-26T12:00:00+00:00', 'action_network', 'spreads', 60, 40, 55, 45);
        """
    )
    conn.commit()
    conn.close()

    # Run init_db() — must migrate CHECK constraints losslessly and allow 1H inserts
    init_db(db_path=db_file)
    with db_session(db_path=db_file) as c:
        assert c.execute("SELECT COUNT(*) FROM odds_snapshots").fetchone()[0] == 1
        assert c.execute("SELECT COUNT(*) FROM public_splits").fetchone()[0] == 1
        c.execute(
            """
            INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening)
            VALUES ('nfl_legacy_1', '2026-11-26T12:05:00+00:00', 'consensus', 'spreads_1h', -3.0, -110, 3.0, -110, 1)
            """
        )
        c.execute(
            """
            INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct)
            VALUES ('nfl_legacy_1', '2026-11-26T12:05:00+00:00', 'action_network', 'totals_1h', 52, 48, 64, 36)
            """
        )
        assert c.execute("SELECT COUNT(*) FROM odds_snapshots WHERE market = 'spreads_1h'").fetchone()[0] == 1
        assert c.execute("SELECT COUNT(*) FROM public_splits WHERE market = 'totals_1h'").fetchone()[0] == 1


def test_first_half_fair_line_probability_and_clv_grading(tmp_path: Path) -> None:
    from engine.fair_line import calculate_first_half_fair_line
    from validation.clv_tracker import update_clv_records

    full_nfl = calculate_nfl_fair_line(
        {"team": "San Francisco 49ers", "off_metric": 0.14, "def_metric": -0.06, "pace_or_tempo": 64.0},
        {"team": "Seattle Seahawks", "off_metric": 0.02, "def_metric": 0.02, "pace_or_tempo": 62.0},
    )
    h1_nfl = calculate_first_half_fair_line(
        full_fair=full_nfl,
        home_half_profile={"off_1h": 0.16, "def_1h": -0.05, "net_1h": 0.21, "pace_1h": 33.0},
        away_half_profile={"off_1h": 0.01, "def_1h": 0.03, "net_1h": -0.02, "pace_1h": 31.0},
    )
    assert abs(h1_nfl.fair_home_spread) < abs(full_nfl.fair_home_spread)
    assert 15.0 <= h1_nfl.fair_total <= 30.0

    # 1H dispersion is tighter than full-game dispersion, so the same 2.5pt edge yields higher 1H cover probability
    p_full, _, _, ev_full, _ = simulate_spread_probability("NFL", -5.5, -3.0, -110, period="full")
    p_1h, _, _, ev_1h, _ = simulate_spread_probability("NFL", -5.5, -3.0, -110, period="1h")
    assert p_1h > p_full and ev_1h > ev_full

    # Grade 1H CLV strictly against home_score_1h / away_score_1h without mixing full-game scores
    db_file = tmp_path / "clv_1h.db"
    init_db(db_path=db_file)
    with db_session(db_path=db_file) as c:
        c.execute(
            """
            INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, home_score, away_score, home_score_1h, away_score_1h)
            VALUES ('nfl_1h_test', 'NFL', 'San Francisco 49ers', 'Seattle Seahawks', '2026-11-26T18:00:00+00:00', 'final', 20, 24, 17, 7)
            """
        )
        c.execute(
            """
            INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing)
            VALUES ('nfl_1h_test', '2026-11-26T17:55:00+00:00', 'consensus', 'spreads_1h', -4.5, -110, 4.5, -110, 0, 1)
            """
        )
        c.execute(
            """
            INSERT INTO signals_log (game_id, timestamp, market, fair_line, market_line_at_signal, stat_edge, rlm_detected, sharp_money_detected, recommended_side, tier, stake_units, bookmaker)
            VALUES ('nfl_1h_test', '2026-11-26T14:00:00+00:00', 'spreads_1h', -5.0, -3.0, 2.0, 1, 1, 'San Francisco 49ers -3.0', 1, 1.0, 'consensus')
            """
        )
    assert update_clv_records(db_path=db_file) == 1
    client = TestClient(create_app(db_path=db_file))
    res_1h = client.get("/api/validation/clv?market=spreads_1h").json()
    res_full = client.get("/api/validation/clv?market=spreads").json()
    assert res_full["overall"]["count"] == 0
    assert res_1h["overall"]["count"] == 1
    row = res_1h["recent_signals"][0]
    assert row["clv_points"] == 1.5
    # Home lost full game 20-24, BUT won 1H 17-7 (covered -3.0 easily!)
    assert row["home_score"] == 17 and row["away_score"] == 7
    assert row["outcome"] == "win"


def test_nfl_quiniela_probabilities_are_coherent() -> None:
    from engine.quiniela import compute_nfl_quiniela_game, get_quiniela_model_meta

    meta = get_quiniela_model_meta()
    assert meta["version"] == "2.0"
    assert meta["mc_simulations"] == 1_000_000
    assert meta["trained_games"] >= 1500

    res = compute_nfl_quiniela_game(
        game_id="nfl_q_test",
        home_team="San Francisco 49ers",
        away_team="Seattle Seahawks",
        commence_time="2026-11-29T21:25:00+00:00",
        fair_home_spread=-6.0,
        fair_total=45.0,
        fair_home_spread_1h=-3.5,
        fair_total_1h=22.5,
        market_home_spread=-5.5,
        market_total=44.5,
        market_home_spread_1h=-3.0,
        market_total_1h=22.0,
        home_ml_odds=-240,
        away_ml_odds=198,
        home_team_stats={"off_metric": 0.12, "def_metric": -0.05, "pace_or_tempo": 64.0, "success_rate": 0.48},
        away_team_stats={"off_metric": 0.01, "def_metric": 0.02, "pace_or_tempo": 62.0, "success_rate": 0.44},
        home_profile={"q1_share": 0.21, "q2_share": 0.30, "q3_share": 0.21, "q4_share": 0.28, "td_per_game": 2.7, "td_drive_share": 0.65, "first_score_rate": 0.58, "off_sr": 0.48, "def_sr": 0.43, "off_explosive": 0.13, "def_explosive": 0.10, "rz_td_rate": 0.64, "def_rz_td_rate": 0.52},
        away_profile={"q1_share": 0.19, "q2_share": 0.29, "q3_share": 0.23, "q4_share": 0.29, "td_per_game": 2.3, "td_drive_share": 0.58, "first_score_rate": 0.44, "off_sr": 0.44, "def_sr": 0.46, "off_explosive": 0.11, "def_explosive": 0.12, "rz_td_rate": 0.54, "def_rz_td_rate": 0.58},
    )
    assert res["params"]["home_win_prob_pct"] > 60.0
    assert res["params"]["mc_simulations"] == 1_000_000
    assert 4.0 <= res["params"]["expected_total_tds"] <= 6.0
    expected_lengths = {
        "winning_margin": 6,
        "ht_ft": 5,
        "total_tds": 6,
        "total_points": 5,
        "total_points_1h": 5,
        "first_score": 5,
        "highest_quarter": 5,
    }
    for key, length in expected_lengths.items():
        probs = res["defaults"][key]
        assert len(probs) == length
        assert all(0.0 <= p <= 100.0 for p in probs)
        assert abs(sum(probs) - 100.0) <= 0.15
    # Exact discrete PMFs exported cleanly and sum to ~1.0
    assert abs(sum(res["pmfs"]["margin"]) - 1.0) < 0.01
    assert abs(sum(res["pmfs"]["total"]) - 1.0) < 0.01
    assert abs(sum(res["pmfs"]["tds"]) - 1.0) < 0.01
    # Favorite (Home) should have higher HT/FT Home-Home probability than Away-Away
    assert res["defaults"]["ht_ft"][3] > res["defaults"]["ht_ft"][0]
    # Real NFL halftime ties should put OTROS cleanly above 6% (unlike naive continuous Student-t)
    assert res["defaults"]["ht_ft"][4] >= 6.0
    # 2nd quarter should beat 1st quarter for highest-scoring quarter
    assert res["defaults"]["highest_quarter"][1] > res["defaults"]["highest_quarter"][0]


def test_action_network_parsers_ignore_live_alt_and_corrupt_totals() -> None:
    """In-game live odds, alt markets, and corrupt BetMGM prop totals must never overwrite pregame lines."""
    from ingestors.odds_api import _is_plausible_an_total, _parse_an_moneyline, _parse_an_spread, _parse_an_total

    mixed_market = {
        "event": {
            "spread": [
                {"side": "away", "value": 10.0, "odds": -112, "is_live": False, "is_alt_market": False, "event_type": "game"},
                {"side": "away", "value": 17.5, "odds": -110, "is_live": True, "is_alt_market": False, "event_type": "game"},
                {"side": "home", "value": -10.0, "odds": -114, "is_live": False, "is_alt_market": False, "event_type": "game"},
                {"side": "home", "value": -17.5, "odds": -120, "is_live": True, "is_alt_market": False, "event_type": "game"},
                {"side": "home", "value": -6.5, "odds": -240, "is_live": False, "is_alt_market": True, "event_type": "game"},
            ],
            "total": [
                {"side": "over", "value": 219.0, "odds": -110, "is_live": False, "is_alt_market": False, "event_type": "game"},
                {"side": "under", "value": 212.5, "odds": -115, "is_live": True, "is_alt_market": False, "event_type": "game"},
                {"side": "over", "value": 212.5, "odds": -105, "is_live": True, "is_alt_market": False, "event_type": "game"},
                {"side": "under", "value": 219.0, "odds": -110, "is_live": False, "is_alt_market": False, "event_type": "game"},
            ],
            "moneyline": [
                {"side": "home", "odds": -420, "is_live": False, "bet_info": {"tickets": {"percent": 80}, "money": {"percent": 85}}},
                {"side": "home", "odds": -1800, "is_live": True, "bet_info": {"tickets": {"percent": 0}, "money": {"percent": 0}}},
                {"side": "away", "odds": 330, "is_live": False, "bet_info": {"tickets": {"percent": 20}, "money": {"percent": 15}}},
                {"side": "away", "odds": 950, "is_live": True, "bet_info": {"tickets": {"percent": 0}, "money": {"percent": 0}}},
            ],
        }
    }

    assert _parse_an_spread(mixed_market) == (-10.0, -114.0, 10.0, -112.0)
    assert _parse_an_total(mixed_market) == (219.0, -110.0, 219.0, -110.0)
    assert _parse_an_moneyline(mixed_market) == (-420.0, 330.0, 80.0, 20.0, 85.0, 15.0)

    # Corrupt BetMGM prop leaks rejected while normal NFL/NBA totals pass
    assert not _is_plausible_an_total("NBA", "event", 19.5)
    assert not _is_plausible_an_total("NBA", "firsthalf", 8.5)
    assert _is_plausible_an_total("NBA", "event", 221.5)
    assert _is_plausible_an_total("NBA", "firsthalf", 107.5)
    assert _is_plausible_an_total("NFL", "event", 44.5)
    assert _is_plausible_an_total("NFL", "firsthalf", 21.5)

    # Splits scraper must ignore live 0%/0% entries when game is inprogress
    payload = {
        "games": [
            {
                "id": 295228,
                "home_team_id": 170,
                "away_team_id": 172,
                "teams": [
                    {"id": 170, "full_name": "Detroit Pistons", "abbr": "DET"},
                    {"id": 172, "full_name": "Milwaukee Bucks", "abbr": "MIL"},
                ],
                "markets": {
                    "15": {
                        "event": {
                            "spread": [
                                {"side": "home", "is_live": False, "bet_info": {"tickets": {"percent": 53}, "money": {"percent": 48}}},
                                {"side": "home", "is_live": True, "bet_info": {"tickets": {"percent": 0}, "money": {"percent": 0}}},
                                {"side": "away", "is_live": False, "bet_info": {"tickets": {"percent": 47}, "money": {"percent": 52}}},
                                {"side": "away", "is_live": True, "bet_info": {"tickets": {"percent": 0}, "money": {"percent": 0}}},
                            ],
                            "total": [
                                {"side": "over", "is_live": False, "bet_info": {"tickets": {"percent": 61}, "money": {"percent": 58}}},
                                {"side": "over", "is_live": True, "bet_info": {"tickets": {"percent": 0}, "money": {"percent": 0}}},
                                {"side": "under", "is_live": False, "bet_info": {"tickets": {"percent": 39}, "money": {"percent": 42}}},
                                {"side": "under", "is_live": True, "bet_info": {"tickets": {"percent": 0}, "money": {"percent": 0}}},
                            ],
                        }
                    }
                },
            }
        ]
    }
    rows = parse_action_network_next_data("NBA", payload)
    by_market = {r["market"]: r for r in rows}
    assert set(by_market.keys()) == {"spreads", "totals"}
    assert by_market["spreads"]["home_bets_pct"] == 53.0
    assert by_market["spreads"]["home_money_pct"] == 48.0
    assert by_market["totals"]["home_bets_pct"] == 61.0
    assert by_market["totals"]["home_money_pct"] == 58.0


def test_nfl_calibrated_totals_open_meteo_weather_and_peak_rlm() -> None:
    """Verify calibrated NFL totals (off/def EPA asymmetry, indoor, RZ, injury roles, Open-Meteo) and peak RLM."""
    from datetime import datetime, timezone
    from engine.fair_line import calculate_nfl_fair_line
    from engine.market_signals import evaluate_total_market_signals
    from ingestors.game_context import _format_open_meteo_kickoff_weather, compute_nfl_extreme_weather_total_adj

    # 1. Open-Meteo kickoff formatter + weather drag
    hourly = {
        "time": ["2026-11-30T01:00", "2026-11-30T02:00", "2026-11-30T03:00"],
        "temperature_2m": [49.3, 49.7, 49.8],
        "precipitation_probability": [100, 100, 100],
        "precipitation": [1.2, 0.3, 1.0],
        "windspeed_10m": [13.6, 14.6, 11.9],
        "windgusts_10m": [31.3, 31.8, 29.5],
        "weathercode": [55, 51, 55],
    }
    wx = _format_open_meteo_kickoff_weather(hourly, datetime(2026, 11, 30, 1, 20, tzinfo=timezone.utc))
    assert wx is not None and wx.startswith("Rain")
    adj_outdoor = compute_nfl_extreme_weather_total_adj(is_indoor=False, weather_condition=wx)
    adj_indoor = compute_nfl_extreme_weather_total_adj(is_indoor=True, weather_condition=wx)
    assert -4.5 <= adj_outdoor <= -2.5
    assert adj_indoor == 0.0

    # Trace drizzle with only 6% precip prob must NOT be flagged as rain
    dry_hourly = {
        "time": ["2026-11-29T18:00", "2026-11-29T19:00", "2026-11-29T20:00"],
        "temperature_2m": [65.0, 66.0, 65.0],
        "precipitation_probability": [6, 6, 4],
        "precipitation": [0.0, 0.0, 0.0],
        "windspeed_10m": [7.0, 7.0, 6.0],
        "windgusts_10m": [15.0, 16.0, 14.0],
        "weathercode": [51, 3, 2],
    }
    dry_wx = _format_open_meteo_kickoff_weather(dry_hourly, datetime(2026, 11, 29, 18, 0, tzinfo=timezone.utc))
    assert dry_wx is not None and not dry_wx.startswith("Rain")
    assert compute_nfl_extreme_weather_total_adj(is_indoor=False, weather_condition=dry_wx) == 0.0

    # 2. Calibrated NFL total: Raiders @ Browns rain/wind + poor offenses + poor CLE RZ -> well below 39.5
    cle = {"team": "Cleveland Browns", "off_metric": -0.039, "def_metric": 0.001, "pace_or_tempo": 61.3, "rest_days": 14}
    lv = {"team": "Las Vegas Raiders", "off_metric": -0.072, "def_metric": 0.130, "pace_or_tempo": 60.8, "rest_days": 7}
    cle_prof = {"rz_td_rate": 0.33, "def_rz_td_rate": 0.54}
    lv_prof = {"rz_td_rate": 0.50, "def_rz_td_rate": 0.61}
    res_outdoor = calculate_nfl_fair_line(
        cle,
        lv,
        is_indoor=False,
        weather_condition=wx,
        home_half_profile=cle_prof,
        away_half_profile=lv_prof,
        home_injuries=[{"position": "RB", "impact_points": 0.35}],
        away_injuries=[{"position": "DT", "impact_points": 1.0}],
    )
    res_indoor = calculate_nfl_fair_line(
        cle,
        lv,
        is_indoor=True,
        weather_condition=wx,
        home_half_profile=cle_prof,
        away_half_profile=lv_prof,
    )
    assert res_outdoor.fair_total is not None and res_outdoor.fair_total < 39.5
    assert res_indoor.fair_total is not None and res_indoor.fair_total > res_outdoor.fair_total + 4.0

    # 3. Peak-to-current RLM reversal on totals (39.5 open -> 41.5 peak -> 39.5 current vs 78% OVER bets)
    snaps = [
        {"timestamp": "2026-11-23T18:00:00+00:00", "home_line": 39.5, "is_opening": 1},
        {"timestamp": "2026-11-24T18:00:00+00:00", "home_line": 41.5, "is_opening": 0},
        {"timestamp": "2026-11-25T18:00:00+00:00", "home_line": 40.5, "is_opening": 0},
        {"timestamp": "2026-11-27T18:00:00+00:00", "home_line": 39.5, "is_opening": 0},
    ]
    split = {"home_bets_pct": 78.0, "away_bets_pct": 22.0, "home_money_pct": 76.0, "away_money_pct": 24.0}
    mkt = evaluate_total_market_signals("NFL", snaps, split, bookmaker="consensus")
    assert mkt is not None
    assert mkt.rlm_detected is True
    assert mkt.rlm_side == "under"


def test_nba_calibrated_totals_shrinkage_b2b_and_star_injury_drag() -> None:
    """NBA totals must regress hot Off/Def streaks toward league mean, discount B2B fatigue, and apply star-injury drag."""
    import pytest
    from engine.fair_line import calculate_nba_fair_line

    hot_home = {"team": "Houston Rockets", "off_metric": 121.0, "def_metric": 115.0, "net_metric": 6.0, "pace_or_tempo": 97.5, "rest_days": 1}
    hot_away = {"team": "Philadelphia 76ers", "off_metric": 118.0, "def_metric": 118.0, "net_metric": 0.0, "pace_or_tempo": 99.5, "rest_days": 1}
    hot_away_b2b = {**hot_away, "rest_days": 0}

    healthy_rested = calculate_nba_fair_line(
        hot_home, hot_away, league_avg_rtg=113.0, league_avg_pace=99.0
    )
    b2b_injured = calculate_nba_fair_line(
        hot_home,
        hot_away_b2b,
        home_injury_impact=0.1,
        away_injury_impact=2.3,
        league_avg_rtg=113.0,
        league_avg_pace=99.0,
    )
    # T1 (2026-12-14): Off/Def totals shrinkage 1.00/1.00 after the SOS ridge -> unshrunk rested total 232.5
    # (was 231.1 with the pre-T1 0.85/0.88 double shrink).
    assert healthy_rested.fair_total is not None and healthy_rested.fair_total == pytest.approx(232.5, abs=0.1)
    # Road B2B adds 0.0 total drag (OOS 6/6 seasons); star injury alone (2.4 * 0.40 = -0.96) drops total by ~1.0 pt
    assert b2b_injured.components["b2b_total_drag"] == 0.0
    assert b2b_injured.fair_total is not None and b2b_injured.fair_total <= healthy_rested.fair_total - 0.9


def test_nhl_sqlite_migration_team_names_and_action_network_parsers(tmp_path: Path) -> None:
    """Legacy NFL/NBA-only SQLite DBs must migrate losslessly to NHL + moneyline splits; NHL parsers must work."""
    import sqlite3
    from ingestors.odds_api import _is_plausible_an_total
    from ingestors.team_names import normalize_team_name

    # 1. Legacy DB with CHECK (sport IN ('NFL', 'NBA')) migrates cleanly without losing existing rows
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(legacy_db))
    conn.executescript(
        """
        CREATE TABLE games (
            game_id TEXT PRIMARY KEY,
            sport TEXT NOT NULL CHECK (sport IN ('NFL', 'NBA')),
            home_team TEXT NOT NULL,
            away_team TEXT NOT NULL,
            commence_time TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'scheduled'
        );
        INSERT INTO games VALUES ('g1', 'NBA', 'Boston Celtics', 'Miami Heat', '2026-11-29T00:00:00+00:00', 'scheduled');
        CREATE TABLE public_splits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            source TEXT NOT NULL,
            market TEXT NOT NULL DEFAULT 'spreads' CHECK (market IN ('spreads', 'totals', 'spreads_1h', 'totals_1h')),
            home_bets_pct REAL, away_bets_pct REAL, home_money_pct REAL, away_money_pct REAL
        );
        INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct)
        VALUES ('g1', '2026-11-28T12:00:00+00:00', 'action_network', 'spreads', 60.0, 40.0);
        """
    )
    conn.commit()
    conn.close()

    init_db(db_path=legacy_db)
    with db_session(db_path=legacy_db) as mconn:
        assert mconn.execute("SELECT COUNT(*) FROM games WHERE game_id = 'g1'").fetchone()[0] == 1
        mconn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES ('nhl_1', 'NHL', 'Vegas Golden Knights', 'Montreal Canadiens', '2026-11-29T01:00:00+00:00', 'scheduled')"
        )
        mconn.execute(
            "INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct) VALUES ('nhl_1', '2026-11-28T12:00:00+00:00', 'action_network', 'moneyline', 59.0, 41.0, 24.0, 76.0)"
        )
        assert mconn.execute("SELECT COUNT(*) FROM games WHERE sport = 'NHL'").fetchone()[0] == 1
        assert mconn.execute("SELECT COUNT(*) FROM public_splits WHERE market = 'moneyline'").fetchone()[0] == 1

    # 2. NHL team normalization (accents, Utah Mammoth, dotted MoneyPuck codes)
    assert normalize_team_name("NHL", "Montréal Canadiens") == "Montreal Canadiens"
    assert normalize_team_name("NHL", "UTA") == "Utah Mammoth"
    assert normalize_team_name("NHL", "Utah Hockey Club") == "Utah Mammoth"
    assert normalize_team_name("NHL", "T.B") == "Tampa Bay Lightning"
    assert normalize_team_name("NHL", "St Louis Blues") == "St. Louis Blues"
    assert normalize_team_name("NHL", "VGK") == "Vegas Golden Knights"

    # 3. NHL plausible total guards + moneyline splits extraction
    assert _is_plausible_an_total("NHL", "event", 6.5)
    assert _is_plausible_an_total("NHL", "event", 5.5)
    assert not _is_plausible_an_total("NHL", "event", 1.5)
    assert not _is_plausible_an_total("NHL", "event", 15.5)
    assert not _is_plausible_an_total("NHL", "firsthalf", 3.0)

    nhl_payload = {
        "games": [
            {
                "id": 999001,
                "home_team_id": 1345,
                "away_team_id": 236,
                "teams": [
                    {"id": 236, "full_name": "Montréal Canadiens", "abbr": "MTL"},
                    {"id": 1345, "full_name": "Vegas Golden Knights", "abbr": "VGK"},
                ],
                "markets": {
                    "15": {
                        "event": {
                            "moneyline": [
                                {"side": "home", "odds": -110, "bet_info": {"tickets": {"percent": 59}, "money": {"percent": 24}}},
                                {"side": "away", "odds": -110, "bet_info": {"tickets": {"percent": 41}, "money": {"percent": 76}}},
                            ],
                            "spread": [
                                {"side": "home", "value": 1.5, "odds": -250, "bet_info": {"tickets": {"percent": 51}, "money": {"percent": 44}}},
                                {"side": "away", "value": -1.5, "odds": 217, "bet_info": {"tickets": {"percent": 49}, "money": {"percent": 56}}},
                            ],
                            "total": [
                                {"side": "over", "value": 6.5, "odds": -110, "bet_info": {"tickets": {"percent": 75}, "money": {"percent": 77}}},
                                {"side": "under", "value": 6.5, "odds": -110, "bet_info": {"tickets": {"percent": 25}, "money": {"percent": 23}}},
                            ],
                        }
                    }
                },
            }
        ]
    }
    parsed = parse_action_network_next_data("NHL", nhl_payload)
    by_mkt = {r["market"]: r for r in parsed}
    assert set(by_mkt.keys()) == {"moneyline", "spreads", "totals"}
    assert by_mkt["moneyline"]["away_team"] == "Montreal Canadiens"
    assert by_mkt["moneyline"]["away_money_pct"] == 76.0


def test_nhl_poisson_model_goalies_b2b_and_ml_puckline_rlm() -> None:
    """Verify calibrated NHL fair line, Poisson+OT/EN simulator, and ML / NHL Puck Line probability-based RLM."""
    from engine.fair_line import calculate_nhl_fair_line
    from engine.market_signals import evaluate_moneyline_market_signals
    from engine.probability import simulate_nhl_joint_goals, simulate_spread_probability, simulate_total_probability

    strong_home = {"team": "Colorado Avalanche", "off_metric": 3.55, "def_metric": 2.65, "net_metric": 0.90, "rest_days": 2}
    weak_away = {"team": "San Jose Sharks", "off_metric": 2.55, "def_metric": 3.50, "net_metric": -0.95, "rest_days": 1}
    weak_away_b2b = {**weak_away, "rest_days": 0}

    fair_rested = calculate_nhl_fair_line(strong_home, weak_away, league_avg_goals=3.05)
    fair_b2b = calculate_nhl_fair_line(strong_home, weak_away_b2b, league_avg_goals=3.05)
    fair_backup = calculate_nhl_fair_line(
        strong_home,
        weak_away,
        league_avg_goals=3.05,
        away_goalie={"goalie_name": "Backup G", "is_confirmed": 1, "gsax_per_60": -0.55},
        away_team_starter_gsax=0.15,
    )
    assert fair_rested.expected_home_margin > 0.7
    assert fair_b2b.expected_home_margin > fair_rested.expected_home_margin + 0.15
    assert fair_backup.expected_home_margin > fair_rested.expected_home_margin + 0.15
    assert fair_rested.fair_total is not None and 5.5 <= fair_rested.fair_total <= 7.2

    # Poisson + OT/SO + Empty-Net simulation coherence
    lh = fair_rested.components["lambda_home"]
    la = fair_rested.components["lambda_away"]
    hg, ag, probs, sim = simulate_nhl_joint_goals(lh, la)
    assert sim.home_win_prob_pct > 62.0
    assert abs((sim.home_win_prob_pct + sim.away_win_prob_pct) - 100.0) < 0.2
    # Never ties in final NHL score (OT/SO resolves every regulation tie)
    assert int((hg == ag).sum()) == 0
    assert abs(float(probs.sum()) - 1.0) < 1e-12
    # Puck Line -1.5 probability must be meaningfully below ML win prob (1-goal & OT wins don't cover -1.5)
    pl_cov, pl_push, _, _, _ = simulate_spread_probability(
        "NHL", fair_rested.fair_home_spread, -1.5, +125, fair_total=fair_rested.fair_total, lambda_side=lh, lambda_opp=la
    )
    assert pl_push == 0.0
    assert 30.0 <= pl_cov < sim.home_win_prob_pct - 10.0

    # Whole-number NHL total (6.0) must produce non-zero push probability
    ov_cov, ov_push, _, _, _ = simulate_total_probability(
        "NHL", fair_rested.fair_total, 6.0, "over", -110, lambda_home=lh, lambda_away=la
    )
    assert ov_push > 5.0
    assert 20.0 <= ov_cov <= 80.0

    # Moneyline RLM + Sharp Money: Vegas opened -156/+130 -> moved to -110/-110 against 41% tickets / 76% money on Away
    ml_snaps = [
        {"timestamp": "2026-11-28T10:00:00+00:00", "home_odds": -156, "away_odds": 130, "is_opening": 1},
        {"timestamp": "2026-11-28T16:00:00+00:00", "home_odds": -110, "away_odds": -110, "is_opening": 0},
    ]
    ml_split = {"home_bets_pct": 59.0, "away_bets_pct": 41.0, "home_money_pct": 24.0, "away_money_pct": 76.0}
    ml_sig = evaluate_moneyline_market_signals("NHL", ml_snaps, ml_split, bookmaker="consensus")
    assert ml_sig is not None
    assert ml_sig.rlm_detected is True and ml_sig.rlm_side == "away"
    assert ml_sig.sharp_money_detected is True and ml_sig.sharp_side == "away"

    # NHL Puck Line juice-driven RLM (handicap stays -1.5/+1.5, but odds swing sharply toward home)
    pl_snaps = [
        {"timestamp": "2026-11-28T10:00:00+00:00", "home_line": -1.5, "home_odds": 180, "away_line": 1.5, "away_odds": -220, "is_opening": 1},
        {"timestamp": "2026-11-28T16:00:00+00:00", "home_line": -1.5, "home_odds": 130, "away_line": 1.5, "away_odds": -155, "is_opening": 0},
    ]
    pl_split = {"home_bets_pct": 38.0, "away_bets_pct": 62.0, "home_money_pct": 64.0, "away_money_pct": 36.0}
    pl_sig = evaluate_market_signals("NHL", pl_snaps, pl_split, bookmaker="consensus")
    assert pl_sig is not None
    assert pl_sig.rlm_detected is True and pl_sig.rlm_side == "home"
    assert pl_sig.sharp_money_detected is True and pl_sig.sharp_side == "home"


def test_api_moneyline_and_nhl_endpoints_and_static_export(tmp_path: Path) -> None:
    """FastAPI must serve market=moneyline (3 sports), NHL spreads/totals, CLV by_sport.NHL, and export moneyline.json."""
    db_file = tmp_path / "nhl_ml_api.db"
    init_db(db_path=db_file)
    future_iso = (datetime.now(timezone.utc) + timedelta(hours=5)).isoformat()
    open_iso = (datetime.now(timezone.utc) - timedelta(hours=8)).isoformat()
    now_iso = datetime.now(timezone.utc).isoformat()

    with db_session(db_path=db_file) as conn:
        conn.execute(
            """
            INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, is_indoor)
            VALUES ('nhl_test_1', 'NHL', 'Vegas Golden Knights', 'Montreal Canadiens', ?, 'scheduled', 1)
            """,
            (future_iso,),
        )
        conn.executemany(
            """
            INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, pace_or_tempo, rest_days, injury_flag, net_metric, success_rate)
            VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
            """,
            [
                ("NHL", "Vegas Golden Knights", now_iso, 3.45, 2.75, 58.0, 2, 0.70, 0.54),
                ("NHL", "Montreal Canadiens", now_iso, 2.85, 3.30, 60.0, 0, -0.45, 0.46),
            ],
        )
        conn.execute(
            """
            INSERT INTO nhl_game_goalies (game_id, team, goalie_name, is_confirmed, gsax_per_60, save_pct, games_played, updated_at)
            VALUES ('nhl_test_1', 'Vegas Golden Knights', 'Adin Hill', 1, 0.35, 0.915, 18, ?)
            """,
            (now_iso,),
        )
        # Moneyline opening & current snapshots + splits
        conn.executemany(
            """
            INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing)
            VALUES ('nhl_test_1', ?, 'consensus', ?, ?, ?, 0)
            """,
            [
                (open_iso, -135, 115, 1),
                (now_iso, -165, 140, 0),
            ],
        )
        conn.executemany(
            """
            INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing)
            VALUES ('nhl_test_1', ?, 'consensus', ?, ?, ?, ?, ?, ?, 0)
            """,
            [
                (open_iso, "spreads", -1.5, 160, 1.5, -190, 1),
                (now_iso, "spreads", -1.5, 145, 1.5, -170, 0),
                (open_iso, "totals", 6.0, -110, 6.0, -110, 1),
                (now_iso, "totals", 6.5, -105, 6.5, -115, 0),
            ],
        )
        conn.executemany(
            """
            INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct)
            VALUES ('nhl_test_1', ?, 'action_network', ?, ?, ?, ?, ?)
            """,
            [
                (now_iso, "moneyline", 40.0, 60.0, 72.0, 28.0),
                (now_iso, "spreads", 42.0, 58.0, 65.0, 35.0),
                (now_iso, "totals", 40.0, 60.0, 68.0, 32.0),
            ],
        )

    client = TestClient(create_app(db_path=db_file))

    r_ml = client.get("/api/signals/active?sport=NHL&market=moneyline")
    assert r_ml.status_code == 200
    ml_data = r_ml.json()
    assert ml_data["count"] == 1
    sig_ml = ml_data["signals"][0]
    assert sig_ml["edge_unit"] == "prob_pct"
    assert sig_ml["nhl_context"]["home_goalie"] == "Adin Hill"
    assert sig_ml["nhl_context"]["home_goalie_confirmed"] is True
    assert sig_ml["rlm_detected"] is True and sig_ml["rlm_side"] == "home"
    assert sig_ml["sharp_money_detected"] is True and sig_ml["sharp_side"] == "home"

    r_sp = client.get("/api/signals/active?sport=NHL&market=spreads")
    assert r_sp.status_code == 200 and r_sp.json()["count"] == 1
    assert r_sp.json()["signals"][0]["edge_unit"] == "prob_pct"

    r_tot = client.get("/api/signals/active?sport=NHL&market=totals")
    assert r_tot.status_code == 200 and r_tot.json()["count"] == 1
    assert r_tot.json()["signals"][0]["edge_unit"] == "goals"

    # NHL has no 1H market
    r_1h = client.get("/api/signals/active?sport=NHL&market=spreads_1h")
    assert r_1h.status_code == 200 and r_1h.json()["count"] == 0

    r_hist = client.get("/api/odds/history/nhl_test_1?market=moneyline")
    assert r_hist.status_code == 200
    assert "consensus" in r_hist.json()["by_bookmaker"]

    r_clv = client.get("/api/validation/clv?market=spreads")
    assert r_clv.status_code == 200
    assert "NHL" in r_clv.json()["by_sport"]

    out_dir = tmp_path / "static_out"
    meta = export_static_json(db_path=db_file, out_dir=out_dir)
    assert meta["moneyline_count"] == 1
    assert (out_dir / "moneyline.json").exists()


def test_nba_model_audit_fixes_clv_injuries_ridge_and_thresholds(tmp_path: Path) -> None:
    from engine.evaluator import run_signal_evaluation
    from engine.ridge_ratings import solve_nba_bayesian_net_rating
    from validation.clv_tracker import compute_clv_summary

    # 1. CLV integrity: post-tipoff backfill rows (timestamp >= commence_time) are excluded from CLV audit
    db_file = tmp_path / "clv_integrity.db"
    init_db(db_path=db_file)
    commence_past = datetime(2026, 11, 25, 23, 0, tzinfo=timezone.utc)
    with db_session(db_path=db_file) as conn:
        conn.executemany(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, home_score, away_score) VALUES (?, 'NBA', ?, ?, ?, 'final', 110, 105)",
            [
                ("nba_pre", "Orlando Magic", "Washington Wizards", commence_past.isoformat()),
                ("nba_post", "Boston Celtics", "Miami Heat", commence_past.isoformat()),
            ],
        )
        conn.executemany(
            """
            INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing)
            VALUES (?, ?, 'consensus', 'spreads', -4.0, -110, 4.0, -110, 0, 1)
            """,
            [
                ("nba_pre", (commence_past - timedelta(minutes=5)).isoformat()),
                ("nba_post", (commence_past - timedelta(minutes=5)).isoformat()),
            ],
        )
        conn.executemany(
            """
            INSERT INTO signals_log (
                game_id, timestamp, fair_line, market_line_at_signal,
                stat_edge, rlm_detected, sharp_money_detected,
                recommended_side, stake_units, tier, bookmaker, injury_shock_blocked, market
            ) VALUES (?, ?, -7.0, -3.0, 4.0, 0, 0, ?, 0.5, 2, 'consensus', 0, 'spreads')
            """,
            [
                ("nba_pre", (commence_past - timedelta(hours=3)).isoformat(), "Orlando Magic -3.0"),
                ("nba_post", (commence_past + timedelta(hours=5)).isoformat(), "Boston Celtics -3.0"),
            ],
        )
    updated = update_clv_records(db_path=db_file, now=commence_past + timedelta(hours=8))
    assert updated == 1  # Only the genuinely pre-game signal is audited
    summary = compute_clv_summary(db_path=db_file, market="spreads")
    assert summary["by_sport"]["NBA"]["count"] == 1
    assert summary["records"][0]["game_id"] == "nba_pre"
    clv_api = TestClient(create_app(db_path=db_file)).get("/api/validation/clv?market=spreads").json()
    assert clv_api["by_sport"]["NBA"]["count"] == 1
    assert [r["game_id"] for r in clv_api["recent_signals"]] == ["nba_pre"]

    # run_signal_evaluation never evaluates already-started games even if status is still 'scheduled'
    with db_session(db_path=db_file) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES ('nba_started', 'NBA', 'Orlando Magic', 'Washington Wizards', ?, 'scheduled')",
            ((datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(),),
        )
        conn.executemany(
            "INSERT INTO team_stats (sport, team, off_metric, def_metric, net_metric, pace_or_tempo, rest_days, injury_flag, updated_at) VALUES ('NBA', ?, 112.0, 114.0, -2.0, 99.0, 1, 0, ?)",
            [
                ("Orlando Magic", datetime.now(timezone.utc).isoformat()),
                ("Washington Wizards", datetime.now(timezone.utc).isoformat()),
            ],
        )
        conn.execute(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening) VALUES ('nba_started', ?, 'consensus', 'spreads', 5.0, -110, -5.0, -110, 1)",
            ((datetime.now(timezone.utc) - timedelta(hours=3)).isoformat(),),
        )
    assert run_signal_evaluation(sport="NBA", send_alerts=False, db_path=db_file) == []

    # 2. NBA injuries: GP=0, GP/league_GP < 0.25, stale weekday notes (>=3d old), and >=12d reports => 0.0 impact
    ref_now = datetime(2026, 11, 28, 19, 0, tzinfo=timezone.utc)
    # Build populated league usage table (>=50 entries with ~19 GP)
    usage = {f"player{i}": {"min": 25.0, "pts": 12.0, "plus_minus": 0.0, "gp": 19.0} for i in range(60)}
    usage["paolobanchero"] = {"min": 36.0, "pts": 29.0, "plus_minus": 5.0, "gp": 2.0}  # 2/19 = 10.5% GP -> priced in
    usage["anthonyblack"] = {"min": 32.7, "pts": 15.3, "plus_minus": 1.2, "gp": 14.0}  # active rotation -> real impact
    usage["jonathanisaac"] = {"min": 18.0, "pts": 6.0, "plus_minus": 2.0, "gp": 0.0}  # GP=0 -> priced in
    inj_payload = {
        "injuries": [
            {
                "displayName": "Orlando Magic",
                "injuries": [
                    {
                        "status": "Out",
                        "date": "2026-10-24T18:00Z",
                        "shortComment": "Banchero (oblique) remains out indefinitely.",
                        "details": {"type": "Oblique"},
                        "athlete": {"displayName": "Paolo Banchero", "position": {"abbreviation": "PF"}},
                    },
                    {
                        "status": "Out",
                        "date": "2026-11-27T18:00Z",
                        "shortComment": "Porter Jr. (knee) is out.",
                        "details": {"type": "Knee"},
                        "athlete": {"displayName": "Kevin Porter Jr.", "position": {"abbreviation": "PG"}},
                    },
                    {
                        "status": "Out",
                        "date": "2026-11-21T21:00Z",
                        "shortComment": "Isaac is out for Sunday's game.",
                        "details": {"type": "Hip"},
                        "athlete": {"displayName": "Jonathan Isaac", "position": {"abbreviation": "PF"}},
                    },
                    {
                        "status": "Day-To-Day",
                        "date": "2026-11-28T15:00Z",
                        "shortComment": "Black (back) is questionable for Saturday's game.",
                        "details": {"type": "Back"},
                        "athlete": {"displayName": "Anthony Black", "position": {"abbreviation": "PG"}},
                    },
                ],
            }
        ]
    }
    recs, team_sum = parse_espn_injuries("NBA", inj_payload, usage_lookup=usage, now=ref_now)
    assert [r["player_name"] for r in recs] == ["Anthony Black"]
    assert 0.5 <= team_sum["Orlando Magic"]["impact_points"] <= 0.8

    # 3. NBA Ridge 3PT-luck regression (0.6x): unlucky 3PT defense is lifted relative to raw PLUS_MINUS
    teams = ["TeamA", "TeamB", "TeamC", "TeamD"]
    rows = []
    gid_num = 1
    for rep in range(3):
        for i in range(len(teams)):
            for j in range(len(teams)):
                if i == j:
                    continue
                h_t, a_t = teams[i], teams[j]
                # TeamA suffers extreme opponent 3PT shooting luck (opponents hit 18/35 = 51% vs 12/35 normal)
                h_fg3m, h_fg3a = 12, 35
                a_fg3m, a_fg3a = (18, 35) if h_t == "TeamA" else (12, 35)
                margin = -10.0 if h_t == "TeamA" else (10.0 if a_t == "TeamA" else 0.0)
                gid = f"002260{gid_num:04d}"
                gid_num += 1
                rows.append({"GAME_ID": gid, "GAME_DATE": f"2026-11-{1 + rep:02d}", "TEAM_NAME": h_t, "MATCHUP": f"{h_t} vs. {a_t}", "PLUS_MINUS": margin, "FG3M": h_fg3m, "FG3A": h_fg3a})
                rows.append({"GAME_ID": gid, "GAME_DATE": f"2026-11-{1 + rep:02d}", "TEAM_NAME": a_t, "MATCHUP": f"{a_t} @ {h_t}", "PLUS_MINUS": -margin, "FG3M": a_fg3m, "FG3A": a_fg3a})
    gl_df = pd.DataFrame(rows)
    raw_ridge = solve_nba_bayesian_net_rating(gl_df, three_pt_luck_weight=0.0)
    adj_ridge = solve_nba_bayesian_net_rating(gl_df, three_pt_luck_weight=0.60)
    assert adj_ridge["TeamA"] > raw_ridge["TeamA"] + 2.0

    # 4. NBA Tier 2 threshold (4.0 pts) + calibrated NBA prior (0.65) & sigma (13.8)
    t_game = datetime(2026, 11, 29, 0, 0, tzinfo=timezone.utc)
    fair_35 = calculate_nba_fair_line(
        {"team": "Washington Wizards", "off_metric": 110.0, "def_metric": 115.0, "net_metric": -5.0, "pace_or_tempo": 100.0, "rest_days": 1},
        {"team": "Orlando Magic", "off_metric": 111.0, "def_metric": 114.0, "net_metric": -3.0, "pace_or_tempo": 100.0, "rest_days": 1},
    )
    # fair_home_spread = -( (-5 - -3)*0.78*0.998 + 1.7 ) = -0.14 => vs market +3.5, edge = 3.64 < 4.0 => SKIP
    mkt_35 = evaluate_market_signals(
        sport="NBA",
        snapshots=[
            {"timestamp": (t_game - timedelta(hours=6)).isoformat(), "home_line": 3.5, "is_opening": 1},
            {"timestamp": (t_game - timedelta(hours=1)).isoformat(), "home_line": 3.5, "is_opening": 0},
        ],
    )
    assert mkt_35 is not None
    game_35 = {"game_id": "g_nba_t2", "sport": "NBA", "home_team": "Washington Wizards", "away_team": "Orlando Magic", "commence_time": t_game.isoformat()}
    assert evaluate_matchup(game_35, fair_35, mkt_35) is None

    # With +4.5 market line, edge = 4.64 >= 4.0 => Tier 2
    mkt_45 = evaluate_market_signals(
        sport="NBA",
        snapshots=[
            {"timestamp": (t_game - timedelta(hours=6)).isoformat(), "home_line": 4.5, "home_odds": -110.0, "away_odds": -110.0, "is_opening": 1},
            {"timestamp": (t_game - timedelta(hours=1)).isoformat(), "home_line": 4.5, "home_odds": -110.0, "away_odds": -110.0, "is_opening": 0},
        ],
    )
    assert mkt_45 is not None
    sig_45 = evaluate_matchup(game_35, fair_35, mkt_45)
    assert sig_45 is not None and sig_45.tier == 2 and sig_45.stake_units == 0.5

    # Calibrated NBA prior (0.65) + sigma (13.8) keeps EV realistic (not +30% phantom EV)
    cover_p, _, _, ev_pct, _ = simulate_spread_probability(
        "NBA",
        side_fair_line=-0.14,
        side_market_line=3.5,
        side_odds=-105,
        opening_side_line=3.5,
    )
    assert 52.0 <= cover_p <= 58.0
    assert 0.0 < ev_pct < 12.0

    # 5. Cross-market adverse crash guard: stale Sharp Money (2/3) on ML MUST downgrade to SKIP
    # when the spread crashes +2.0 pts (+3.5 -> +5.5) and ML drops intraday (+140 -> +164)
    crash_db = tmp_path / "ml_crash.db"
    init_db(db_path=crash_db)
    now_u = datetime.now(timezone.utc)
    commence_fut = (now_u + timedelta(hours=2)).isoformat()
    with db_session(db_path=crash_db) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES ('nba_crash', 'NBA', 'Washington Wizards', 'Orlando Magic', ?, 'scheduled')",
            (commence_fut,),
        )
        conn.executemany(
            "INSERT INTO team_stats (sport, team, off_metric, def_metric, net_metric, pace_or_tempo, rest_days, injury_flag, updated_at) VALUES ('NBA', ?, 110.0, 114.0, -4.0, 100.0, 1, 0, ?)",
            [("Washington Wizards", now_u.isoformat()), ("Orlando Magic", now_u.isoformat())],
        )
        conn.executemany(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening) VALUES ('nba_crash', ?, 'consensus', 'spreads', ?, -110, ?, -110, ?)",
            [
                ((now_u - timedelta(hours=6)).isoformat(), 3.5, -3.5, 1),
                ((now_u - timedelta(minutes=2)).isoformat(), 5.5, -5.5, 0),
            ],
        )
        conn.executemany(
            "INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening) VALUES ('nba_crash', ?, 'consensus', ?, ?, ?)",
            [
                ((now_u - timedelta(hours=6)).isoformat(), 152.0, -182.0, 1),
                ((now_u - timedelta(minutes=12)).isoformat(), 140.0, -170.0, 0),
                ((now_u - timedelta(minutes=2)).isoformat(), 164.0, -196.0, 0),
            ],
        )
        conn.execute(
            "INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct) VALUES ('nba_crash', ?, 'action_network', 'moneyline', 48.0, 52.0, 59.0, 41.0)",
            ((now_u - timedelta(minutes=2)).isoformat(),),
        )
    ml_res = TestClient(create_app(db_path=crash_db)).get("/api/signals/active?sport=NBA&market=moneyline").json()
    assert ml_res["count"] == 1
    assert ml_res["signals"][0]["verdict"] == "SKIP"
    assert ml_res["signals"][0]["stake_units"] == 0.0

    # 6. Current-market prior coherence: after a large 6-pt drop in NBA totals (236.5 -> 230.5),
    # anchoring Monte Carlo prior to current_line (not stale opening_line) ensures UNDER with fair < 230.5
    # always has cover_prob > 50% (never inverted to ~42% / -20% EV).
    with db_session(db_path=crash_db) as conn:
        conn.executemany(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening) VALUES ('nba_crash', ?, 'consensus', 'totals', ?, -110, ?, -110, ?)",
            [
                ((now_u - timedelta(hours=6)).isoformat(), 236.5, 236.5, 1),
                ((now_u - timedelta(minutes=2)).isoformat(), 230.5, 230.5, 0),
            ],
        )
    tot_res = TestClient(create_app(db_path=crash_db)).get("/api/signals/active?sport=NBA&market=totals").json()
    assert tot_res["count"] == 1
    sig_tot = tot_res["signals"][0]
    assert sig_tot["side_key"] == "under"
    assert sig_tot["stat_edge"] > 0
    assert sig_tot["cover_prob_pct"] > 50.0


def test_multimarket_clv_audit_totals_1h_and_moneyline(tmp_path: Path) -> None:
    """Totals, 1H Totals, and Moneyline signals must log pre-game, finalize closes, compute no-vig CLV, and grade accurately."""
    import pytest
    from engine.evaluator import run_signal_evaluation
    from ingestors.odds_api import finalize_closing_lines
    from validation.clv_tracker import compute_no_vig_closing_line, update_clv_records

    # 1. Unit check on totals no-vig closing line direction
    # If Under is juiced (-125) vs Over (+105) at 48.5, vig-free total shifts DOWN (< 48.5)
    nv_under_juiced = compute_no_vig_closing_line(
        48.5, side_odds=-125.0, opp_odds=105.0, sport="NFL", is_total=True, is_over=False
    )
    assert nv_under_juiced < 48.5
    # If Over is juiced (-125) vs Under (+105) at 48.5, vig-free total shifts UP (> 48.5)
    nv_over_juiced = compute_no_vig_closing_line(
        48.5, side_odds=-125.0, opp_odds=105.0, sport="NFL", is_total=True, is_over=True
    )
    assert nv_over_juiced > 48.5

    # 2. End-to-end DB test: pre-game evaluation -> game starts -> closing lines -> CLV -> API by_market grading
    db_file = tmp_path / "multimarket_clv.db"
    init_db(db_path=db_file)
    now_u = datetime.now(timezone.utc)
    commence_fut = (now_u + timedelta(hours=3)).isoformat()
    open_iso = (now_u - timedelta(hours=6)).isoformat()
    curr_iso = (now_u - timedelta(minutes=15)).isoformat()

    with db_session(db_path=db_file) as conn:
        # NFL game where model projects low total (~42) vs market 48.5 -> strong UNDER pick,
        # plus away underdog ML (+140) with sharp money & RLM -> strong ML pick.
        conn.execute(
            """
            INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, is_indoor)
            VALUES ('nfl_mm_1', 'NFL', 'Cincinnati Bengals', 'Pittsburgh Steelers', ?, 'scheduled', 0)
            """,
            (commence_fut,),
        )
        conn.executemany(
            """
            INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, pace_or_tempo, rest_days, injury_flag, net_metric, success_rate)
            VALUES ('NFL', ?, ?, ?, ?, ?, ?, 0, ?, ?)
            """,
            [
                ("Cincinnati Bengals", curr_iso, -0.05, -0.04, 60.0, 7, -0.01, 0.43),
                ("Pittsburgh Steelers", curr_iso, 0.04, -0.08, 60.5, 7, 0.12, 0.47),
            ],
        )
        # Totals (49.5 -> 48.5) + Totals 1H (24.5 -> 24.0) + Spreads
        conn.executemany(
            """
            INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing)
            VALUES ('nfl_mm_1', ?, 'consensus', ?, ?, ?, ?, ?, ?, 0)
            """,
            [
                (open_iso, "spreads", -3.0, -110, 3.0, -110, 1),
                (curr_iso, "spreads", -2.5, -110, 2.5, -110, 0),
                (open_iso, "totals", 49.5, -110, 49.5, -110, 1),
                (curr_iso, "totals", 48.5, -110, 48.5, -110, 0),
                (open_iso, "totals_1h", 24.5, -110, 24.5, -110, 1),
                (curr_iso, "totals_1h", 24.0, -110, 24.0, -110, 0),
            ],
        )
        # Moneyline (Home -165 / Away +140 open -> Home -145 / Away +125 current, RLM + Sharp on Away)
        conn.executemany(
            """
            INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing)
            VALUES ('nfl_mm_1', ?, 'consensus', ?, ?, ?, 0)
            """,
            [
                (open_iso, -165.0, 140.0, 1),
                (curr_iso, -145.0, 125.0, 0),
            ],
        )
        conn.executemany(
            """
            INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct)
            VALUES ('nfl_mm_1', ?, 'action_network', ?, ?, ?, ?, ?)
            """,
            [
                (curr_iso, "totals", 72.0, 28.0, 38.0, 62.0),
                (curr_iso, "moneyline", 65.0, 35.0, 35.0, 65.0),
            ],
        )

    # Pre-game evaluation logs totals, totals_1h, and moneyline signals
    logged = run_signal_evaluation(db_path=db_file, send_alerts=False)
    logged_markets = {s.market for s in logged}
    assert "totals" in logged_markets
    assert "totals_1h" in logged_markets
    assert "moneyline" in logged_markets
    ml_sig = next(s for s in logged if s.market == "moneyline")
    assert "ML (+125)" in ml_sig.recommended_side

    # Simulate line move right before kickoff (totals drops to 46.5, totals_1h drops to 23.0, ML moves to -115 / -105)
    pre_kickoff = (now_u + timedelta(hours=2, minutes=55)).isoformat()
    with db_session(db_path=db_file) as conn:
        conn.executemany(
            """
            INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing)
            VALUES ('nfl_mm_1', ?, 'consensus', ?, ?, -110, ?, -110, 0, 0)
            """,
            [
                (pre_kickoff, "totals", 46.5, 46.5),
                (pre_kickoff, "totals_1h", 23.0, 23.0),
            ],
        )
        conn.execute(
            """
            INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing)
            VALUES ('nfl_mm_1', ?, 'consensus', -115.0, -105.0, 0, 0)
            """,
            (pre_kickoff,),
        )
        # Mark game final (keep commence_time = commence_fut so pre_kickoff is strictly before kickoff!)
        conn.execute(
            """
            UPDATE games
            SET status = 'final',
                home_score = 17, away_score = 24,
                home_score_1h = 7, away_score_1h = 10
            WHERE game_id = 'nfl_mm_1'
            """,
        )

    # Finalize closing lines & compute CLV after kickoff (commence_fut + 4h)
    after_game = now_u + timedelta(hours=7)
    finalize_closing_lines(db_path=db_file, now=after_game)
    with db_session(db_path=db_file) as conn:
        ml_close = conn.execute(
            "SELECT home_odds, away_odds FROM moneyline_odds WHERE game_id = 'nfl_mm_1' AND is_closing = 1"
        ).fetchone()
        assert ml_close is not None and ml_close["away_odds"] == -105.0

    clv_updated = update_clv_records(db_path=db_file, now=after_game)
    assert clv_updated >= 3

    client = TestClient(create_app(db_path=db_file))
    # Default spreads endpoint embeds by_market for spreads, totals, and moneyline
    res = client.get("/api/validation/clv?market=spreads").json()
    assert "by_market" in res
    assert set(res["by_market"].keys()) == {"spreads", "totals", "moneyline"}

    totals_bucket = res["by_market"]["totals"]
    assert totals_bucket["overall"]["count"] == 1
    assert totals_bucket["overall"]["avg_clv_points"] == pytest.approx(2.0, abs=0.05)  # 48.5 taken -> 46.5 close
    assert totals_bucket["overall"]["win_rate_pct"] == 100.0
    assert totals_bucket["recent_signals"][0]["outcome"] == "win"

    ml_bucket = res["by_market"]["moneyline"]
    assert ml_bucket["overall"]["count"] == 1
    # Taken +125/-145 (~42.9% novig) -> closed -105/-115 (~48.9% novig) => ~+6.0% CLV
    assert ml_bucket["overall"]["avg_clv_points"] > 4.0
    assert ml_bucket["overall"]["win_rate_pct"] == 100.0
    ml_row = ml_bucket["recent_signals"][0]
    assert ml_row["outcome"] == "win"
    # +125 payout = 1.25 * stake_units (NOT 0.9091 * stake_units!)
    assert ml_row["profit_units"] == pytest.approx(ml_row["stake_units"] * 1.25, abs=0.02)

    # 1H endpoint embeds spreads_1h and totals_1h
    res_1h = client.get("/api/validation/clv?market=spreads_1h").json()
    assert set(res_1h["by_market"].keys()) == {"spreads_1h", "totals_1h"}
    t1h_bucket = res_1h["by_market"]["totals_1h"]
    assert t1h_bucket["overall"]["count"] == 1
    assert t1h_bucket["overall"]["avg_clv_points"] == pytest.approx(1.0, abs=0.05)  # 24.0 -> 23.0
    assert t1h_bucket["recent_signals"][0]["outcome"] == "win"


def test_nba_fresh_regular_multiweek_injury_skips_ongoing_slash() -> None:
    """Multi-week injuries to rotation regulars scale continuously by remaining Season+L10 GP exposure (no abrupt 7d cliff)."""
    import pytest
    from config.settings import settings
    from engine.probability import simulate_spread_probability
    from ingestors.injuries import estimate_nba_injury_impact

    # Confirm nba_edge_threshold stays unchanged at 2.0
    assert settings.nba_edge_threshold == 2.0

    # Cloud ESPN fallback usage (plus_minus=0.0) for Memphis frontcourt (league_games_played=19)
    usage_cloud = {
        "cameronboozer": {"min": 30.9, "pts": 16.6, "plus_minus": 0.0, "gp": 16.0},
        "jeramigrant": {"min": 22.3, "pts": 10.6, "plus_minus": 0.0, "gp": 15.0},
        "zachedey": {"min": 19.7, "pts": 8.6, "plus_minus": 0.0, "gp": 16.0},
        "isaiahstewart": {"min": 18.2, "pts": 10.6, "plus_minus": 0.0, "gp": 14.0},
        "chronicwing": {"min": 30.9, "pts": 16.6, "plus_minus": 0.0, "gp": 11.0},  # 11/19 = 58%
    }

    # 1. Boozer (16/19 = 84%, age 5.3d) preserves remaining Season+L10 exposure (~1.44 pts)
    boozer_imp = estimate_nba_injury_impact(
        "Cameron Boozer",
        "Out",
        usage_cloud,
        is_recent=True,
        short_comment="Boozer (ankle) will be re-evaluated in four weeks.",
        report_age_days=5.3,
        league_games_played=19.0,
    )
    assert boozer_imp == pytest.approx(1.44, abs=0.05)

    # 2. Grant (15/19 = 79%, age 6.1d) preserves remaining exposure (~0.60 pts)
    grant_imp = estimate_nba_injury_impact(
        "Jerami Grant",
        "Out",
        usage_cloud,
        is_recent=True,
        short_comment="Grant was diagnosed with a grade 1 left calf strain and will be re-evaluated in two weeks.",
        report_age_days=6.1,
        league_games_played=19.0,
    )
    assert grant_imp == pytest.approx(0.60, abs=0.05)

    # 3. Guardrail: lower-GP ongoing absence (11/19 = 58%) scales strictly below higher-GP regular (16/19 = 84%)
    chronic_imp = estimate_nba_injury_impact(
        "Chronic Wing",
        "Out",
        usage_cloud,
        is_recent=True,
        short_comment="Wing (ankle) will be re-evaluated in four weeks.",
        report_age_days=5.3,
        league_games_played=19.0,
    )
    assert 0.50 < chronic_imp < boozer_imp - 0.50

    # 4. No abrupt 7-day cliff and invariant to ESPN note renewal: age 7.2d == age 5.3d == age 0.2d for same GP (16/19)
    boozer_day7 = estimate_nba_injury_impact(
        "Cameron Boozer",
        "Out",
        usage_cloud,
        is_recent=False,
        short_comment="Boozer (ankle) will be re-evaluated in four weeks.",
        report_age_days=7.2,
        league_games_played=19.0,
    )
    assert boozer_day7 == boozer_imp

    # 5. End-to-end Memphis +3.5 check (with Edey Doubtful + Stewart Questionable) -> PICK with edge >= 2.0
    sunday_et = date(2026, 12, 6)
    edey_imp = estimate_nba_injury_impact(
        "Zach Edey",
        "Day-To-Day",
        usage_cloud,
        is_recent=True,
        short_comment="Edey is doubtful for Sunday's game against the Lakers due to left ankle soreness.",
        today_et=sunday_et,
        report_age_days=0.3,
        league_games_played=19.0,
    )
    stewart_imp = estimate_nba_injury_impact(
        "Isaiah Stewart",
        "Day-To-Day",
        usage_cloud,
        is_recent=True,
        short_comment="Stewart (hip) is listed as questionable for Sunday's game against the Lakers.",
        today_et=sunday_et,
        report_age_days=0.3,
        league_games_played=19.0,
    )
    total_mem_inj = round(boozer_imp + grant_imp + edey_imp + stewart_imp, 2)
    assert total_mem_inj == pytest.approx(2.73, abs=0.12)

    # Healthy fair_home_spread (-1.67) + 2.55 injury impact => +0.88 vs market +3.5 => edge ~2.62 (>= 2.0) + RLM => PICK
    fair_home = round(-1.67 + total_mem_inj, 2)
    edge = round(3.5 - fair_home, 2)
    assert edge >= settings.nba_edge_threshold
    _, _, _, ev_pct, _ = simulate_spread_probability("NBA", fair_home, 3.5, -105.0, opening_side_line=3.5)
    assert ev_pct > 0.0


def test_nfl_p0_coach_decision_filter_and_order_independent_qb_dedup() -> None:
    """NFL P0: Coach's Decision healthy scratches return 0.0 and 2 injured QBs never sum to 4.0 regardless of order."""
    import pytest
    from ingestors.injuries import estimate_nfl_injury_impact, parse_espn_injuries

    ref_now = datetime(2026, 11, 29, 7, 0, tzinfo=timezone.utc)

    # 1. Direct unit checks: Coach's Decision (both QB & non-QB) => 0.0; real injury preserved
    assert (
        estimate_nfl_injury_impact(
            "QB", "Out", "Keenum (coach's decision) is inactive and tabbed as the Bears' emergency third quarterback.", True, injury_type="Coach's Decision"
        )
        == 0.0
    )
    assert estimate_nfl_injury_impact("WR", "Out", "inactive", True, injury_type="Coach's Decision") == 0.0
    assert estimate_nfl_injury_impact("CB", "Out", "inactive", True, injury_type="Not Injury Related") == 0.0
    assert estimate_nfl_injury_impact("QB", "Out", "inactive", True, injury_type="Ankle") == 3.0
    assert estimate_nfl_injury_impact("WR", "Out", "out with ankle", True, injury_type="Ankle") == 0.55

    # 2. parse_espn_injuries filters Coach's Decision AND deduplicates 2 injured QBs identically in BOTH orders
    qb_q = {
        "status": "Questionable",
        "date": "2026-11-28T18:00Z",
        "shortComment": "Williams (ankle) is questionable.",
        "details": {"type": "Ankle"},
        "athlete": {"displayName": "Caleb Williams", "position": {"abbreviation": "QB"}},
    }
    qb_out = {
        "status": "Out",
        "date": "2026-11-28T18:00Z",
        "shortComment": "Bagent (shoulder) is out.",
        "details": {"type": "Shoulder"},
        "athlete": {"displayName": "Tyson Bagent", "position": {"abbreviation": "QB"}},
    }
    qb_emerg = {
        "status": "Out",
        "date": "2026-11-28T18:00Z",
        "shortComment": "Keenum (coach's decision) is inactive and tabbed as emergency third quarterback.",
        "details": {"type": "Coach's Decision"},
        "athlete": {"displayName": "Case Keenum", "position": {"abbreviation": "QB"}},
    }
    wr_scratch = {
        "status": "Out",
        "date": "2026-11-28T18:00Z",
        "shortComment": "inactive",
        "details": {"type": "Coach's Decision"},
        "athlete": {"displayName": "Healthy Scratch WR", "position": {"abbreviation": "WR"}},
    }

    recs_q_first, sum_q_first = parse_espn_injuries(
        "NFL", {"injuries": [{"displayName": "Chicago Bears", "injuries": [qb_q, qb_out, qb_emerg, wr_scratch]}]}, now=ref_now
    )
    recs_o_first, sum_o_first = parse_espn_injuries(
        "NFL", {"injuries": [{"displayName": "Chicago Bears", "injuries": [qb_out, qb_q, qb_emerg, wr_scratch]}]}, now=ref_now
    )

    # Healthy scratches excluded completely; never 4.0 pts in either order (strictly 3.0 + 0.25 = 3.25)
    assert {r["player_name"] for r in recs_q_first} == {"Caleb Williams", "Tyson Bagent"}
    assert sum_q_first["Chicago Bears"]["impact_points"] == pytest.approx(3.25, abs=0.01)
    assert sum_o_first["Chicago Bears"]["impact_points"] == pytest.approx(3.25, abs=0.01)
    assert sum_q_first["Chicago Bears"]["key_count"] == 1
    assert sum_o_first["Chicago Bears"]["key_count"] == 1
    assert {r["player_name"]: r["impact_points"] for r in recs_q_first} == {
        "Tyson Bagent": 3.0,
        "Caleb Williams": 0.25,
    }


def test_nhl_p0_deterministic_pagination_and_nba_parity_decay(monkeypatch) -> None:
    """NHL P0: paginated skater usage with playerId tie-breaker + position-scoped keys + NBA-parity GP/age/x0.45 decay."""
    import pytest
    import ingestors.injuries as inj_mod
    from ingestors.injuries import _fetch_nhl_player_usage, estimate_nhl_injury_impact, parse_espn_injuries

    # 1. Verify _fetch_nhl_player_usage paginates deterministically with playerId tie-breaker & handles name collisions
    seen_urls: list[str] = []

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    def _fake_get(url: str, **kwargs):
        seen_urls.append(url)
        if "start=0&" in url:
            rows = [
                {"skaterFullName": "Elias Pettersson", "positionCode": "C", "gamesPlayed": 24, "points": 23, "timeOnIcePerGame": 1242},
                {"skaterFullName": "Elias Pettersson", "positionCode": "D", "gamesPlayed": 22, "points": 4, "timeOnIcePerGame": 960},
            ] + [
                {"skaterFullName": f"Skater {i}", "positionCode": "C", "gamesPlayed": 28, "points": 20, "timeOnIcePerGame": 1080}
                for i in range(98)
            ]
            return _FakeResp({"data": rows, "total": 120})
        if "start=100&" in url:
            rows = [
                {"skaterFullName": "Patrick Kane", "positionCode": "R", "gamesPlayed": 22, "points": 18, "timeOnIcePerGame": 1080},
            ] + [
                {"skaterFullName": f"Skater {100 + i}", "positionCode": "L", "gamesPlayed": 26, "points": 10, "timeOnIcePerGame": 900}
                for i in range(19)
            ]
            return _FakeResp({"data": rows, "total": 120})
        return _FakeResp({"data": [], "total": 120})

    monkeypatch.setattr(inj_mod.cffi_requests, "get", _fake_get)
    usage = _fetch_nhl_player_usage()
    assert len(seen_urls) == 2
    assert all("playerId" in u and "limit=100" in u for u in seen_urls)
    assert "patrickkane|F" in usage  # Found on page 2 (>100 rank)
    assert usage["eliaspettersson|F"]["ppg"] > 0.90
    assert usage["eliaspettersson|D"]["ppg"] < 0.25

    # 2. Verify NBA-parity bc0d522 rules on NHL skaters (lg_gp=28)
    nhl_usage = {f"skater{i}|F": {"ppg": 0.5, "toi_min": 16.0, "gp": 28.0} for i in range(60)}
    nhl_usage["noahostlund|F"] = {"ppg": 0.60, "toi_min": 17.8, "gp": 25.0}      # 89.3% GP, fresh ongoing -> skip x0.45
    nhl_usage["connorbedard|F"] = {"ppg": 1.20, "toi_min": 20.1, "gp": 15.0}     # 53.6% GP < 75%, ongoing -> keep x0.45 + decay
    nhl_usage["bowenbyram|D"] = {"ppg": 0.17, "toi_min": 24.7, "gp": 6.0}        # 21.4% GP < 25% -> 0.0
    nhl_usage["jakeobrien|F"] = {"ppg": 0.50, "toi_min": 15.0, "gp": 22.0}       # week-to-week, age 9.5d >= 7d -> 0.0
    nhl_usage["eliaspettersson|F"] = {"ppg": 0.958, "toi_min": 20.7, "gp": 24.0}
    nhl_usage["filipchytil|F"] = {"ppg": 0.467, "toi_min": 18.4, "gp": 15.0}
    nhl_usage["brendangallagher|F"] = {"ppg": 0.143, "toi_min": 10.2, "gp": 21.0}

    # Noah Ostlund: fresh regular (>=75% GP, <7d) skips x0.45 (~0.143g, NOT ~0.064g)
    ostlund = estimate_nhl_injury_impact(
        "Noah Ostlund", "C", "Injured Reserve", nhl_usage, True,
        short_comment="Ostlund will miss at least one more week.", report_age_days=1.13, league_games_played=28.0
    )
    assert ostlund == pytest.approx(0.143, abs=0.005)

    # Connor Bedard: <75% GP keeps x0.45 + age decay (~0.090g)
    bedard = estimate_nhl_injury_impact(
        "Connor Bedard", "C", "Injured Reserve", nhl_usage, True,
        short_comment="Bedard underwent surgery and will miss months.", report_age_days=5.19, league_games_played=28.0
    )
    assert bedard == pytest.approx(0.090, abs=0.008)

    # Bowen Byram: <25% GP => 0.0; Jake O'Brien: week-to-week >= 7d => 0.0
    assert estimate_nhl_injury_impact(
        "Bowen Byram", "D", "Injured Reserve", nhl_usage, True,
        short_comment="Byram placed on IR.", report_age_days=7.51, league_games_played=28.0
    ) == 0.0
    assert estimate_nhl_injury_impact(
        "Jake O'Brien", "C", "Injured Reserve", nhl_usage, True,
        short_comment="O'Brien remains week-to-week.", report_age_days=9.46, league_games_played=28.0
    ) == 0.0

    # 3. parse_espn_injuries preserves 3dp precision for NHL (VAN: 0.225 + 0.055 + 0.010 = 0.290, not 0.30)
    ref_now = datetime(2026, 11, 29, 7, 0, tzinfo=timezone.utc)
    van_payload = {
        "injuries": [
            {
                "displayName": "Vancouver Canucks",
                "injuries": [
                    {"status": "Injured Reserve", "date": "2026-11-28T16:00Z", "shortComment": "Pettersson placed on IR.", "athlete": {"displayName": "Elias Pettersson", "position": {"abbreviation": "C"}}},
                    {"status": "Day-To-Day", "date": "2026-11-27T22:00Z", "shortComment": "Chytil is questionable.", "athlete": {"displayName": "Filip Chytil", "position": {"abbreviation": "C"}}},
                    {"status": "Injured Reserve", "date": "2026-11-21T16:00Z", "shortComment": "Gallagher on IR.", "athlete": {"displayName": "Brendan Gallagher", "position": {"abbreviation": "RW"}}},
                ],
            }
        ]
    }
    van_recs, van_sum = parse_espn_injuries("NHL", van_payload, usage_lookup=nhl_usage, now=ref_now)
    assert len(van_recs) == 3
    assert van_sum["Vancouver Canucks"]["impact_points"] == pytest.approx(0.290, abs=0.005)


def test_nhl_p1_goalie_gp_validation_and_confirmed_no_double_count(tmp_path: Path) -> None:
    """NHL P1: 0-GP goalies in nhl_team_goalies score 0.0, and confirmed nhl_game_goalies exclude G injury double-counting."""
    import pytest
    from engine.fair_line import calculate_nhl_fair_line, compute_fair_line_for_game
    from ingestors.injuries import _load_nhl_team_goalies_lookup, parse_espn_injuries

    db_file = tmp_path / "nhl_goalies_p1.db"
    init_db(db_path=db_file)
    now_u = datetime.now(timezone.utc)
    now_iso = now_u.isoformat()
    future_iso = (now_u + timedelta(hours=5)).isoformat()
    open_iso = (now_u - timedelta(hours=6)).isoformat()

    with db_session(db_path=db_file) as conn:
        # Detroit Red Wings: Gibson (15 GP starter), Tarasov (11 GP backup) — Sam Montembeault has 0 GP for DET!
        # Seattle Kraken: Grubauer (15 GP starter, +0.011 GSAx), Daccord (13 GP backup, -0.091 GSAx)
        conn.executemany(
            """
            INSERT INTO nhl_team_goalies (team, goalie_name, is_starter, games_played, icetime_sec, gsax_per_60, save_pct, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("Detroit Red Wings", "John Gibson", 1, 15, 48318.0, -0.206, 0.869, now_iso),
                ("Detroit Red Wings", "Daniil Tarasov", 0, 11, 36307.0, 0.638, 0.930, now_iso),
                ("Seattle Kraken", "Philipp Grubauer", 1, 15, 46556.0, 0.011, 0.894, now_iso),
                ("Seattle Kraken", "Joey Daccord", 0, 13, 36294.0, -0.091, 0.881, now_iso),
                ("Edmonton Oilers", "Stuart Skinner", 1, 18, 54000.0, 0.080, 0.902, now_iso),
            ],
        )

    # 1. Verify _load_nhl_team_goalies_lookup + parse_espn_injuries:
    #    Montembeault (0 GP in DET) -> 0.0g; Grubauer (15 GP starter SEA) -> 0.28g; Daccord (backup SEA) -> 0.08g
    goalie_lookup = _load_nhl_team_goalies_lookup(db_path=db_file)
    espn_payload = {
        "injuries": [
            {
                "displayName": "Detroit Red Wings",
                "injuries": [
                    {
                        "status": "Injured Reserve",
                        "date": (now_u - timedelta(days=5)).isoformat(),
                        "shortComment": "Montembeault placed on IR.",
                        "athlete": {"displayName": "Sam Montembeault", "position": {"abbreviation": "G"}},
                    }
                ],
            },
            {
                "displayName": "Seattle Kraken",
                "injuries": [
                    {
                        "status": "Injured Reserve",
                        "date": (now_u - timedelta(hours=12)).isoformat(),
                        "shortComment": "Grubauer placed on IR.",
                        "athlete": {"displayName": "Philipp Grubauer", "position": {"abbreviation": "G"}},
                    },
                    {
                        "status": "Out",
                        "date": (now_u - timedelta(hours=8)).isoformat(),
                        "shortComment": "Daccord is out.",
                        "athlete": {"displayName": "Joey Daccord", "position": {"abbreviation": "G"}},
                    },
                ],
            },
        ]
    }
    recs, summary = parse_espn_injuries("NHL", espn_payload, goalie_lookup=goalie_lookup, now=now_u)
    assert summary["Detroit Red Wings"]["impact_points"] == 0.0
    assert summary["Detroit Red Wings"]["injury_flag"] == 0
    rec_map = {r["player_name"]: r["impact_points"] for r in recs}
    assert "Sam Montembeault" not in rec_map
    assert rec_map["Philipp Grubauer"] == pytest.approx(0.28, abs=0.005)
    assert rec_map["Joey Daccord"] == pytest.approx(0.08, abs=0.005)

    # 2. Verify zero double-counting when nhl_game_goalies confirms backup Joey Daccord (is_confirmed=1)
    sea_stats = {"team": "Seattle Kraken", "off_metric": 3.05, "def_metric": 3.00, "net_metric": 0.05, "rest_days": 1, "injury_flag": 1}
    edm_stats = {"team": "Edmonton Oilers", "off_metric": 3.25, "def_metric": 3.05, "net_metric": 0.20, "rest_days": 1, "injury_flag": 0}
    sea_injs = [
        {"player_name": "Philipp Grubauer", "position": "G", "impact_points": 0.28},
        {"player_name": "Matty Beniers", "position": "C", "impact_points": 0.15},
    ]

    # Unconfirmed: keeps full 0.43g (goalie 0.28 + skater 0.15)
    fair_unconf = calculate_nhl_fair_line(
        sea_stats,
        edm_stats,
        home_injury_impact=0.43,
        home_goalie={"goalie_name": "Philipp Grubauer", "is_confirmed": 0, "gsax_per_60": 0.011},
        home_team_starter_gsax=0.011,
        home_injuries=sea_injs,
    )
    assert fair_unconf.home_injury_impact == pytest.approx(0.43, abs=0.005)

    # Confirmed backup Joey Daccord (is_confirmed=1): applies GSAx diff (-0.091 vs +0.011) AND excludes Grubauer 0.28g -> 0.15g skater-only!
    fair_conf = calculate_nhl_fair_line(
        sea_stats,
        edm_stats,
        home_injury_impact=0.43,
        home_goalie={"goalie_name": "Joey Daccord", "is_confirmed": 1, "gsax_per_60": -0.091},
        home_team_starter_gsax=0.011,
        home_injuries=sea_injs,
    )
    assert fair_conf.home_injury_impact == pytest.approx(0.15, abs=0.005)
    assert fair_conf.components["goalie_adj"] < 0.0  # Daccord (-0.091) < Grubauer (+0.011)
    # Without double-counting 0.28g on top of -0.046g GSAx, Seattle's expected margin is much higher than unconfirmed double-count
    assert fair_conf.expected_home_margin > fair_unconf.expected_home_margin

    # 3. End-to-end DB + compute_fair_line_for_game + FastAPI verification
    with db_session(db_path=db_file) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, is_indoor) VALUES ('nhl_sea_1', 'NHL', 'Seattle Kraken', 'Edmonton Oilers', ?, 'scheduled', 1)",
            (future_iso,),
        )
        conn.executemany(
            "INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, pace_or_tempo, rest_days, injury_flag, net_metric) VALUES ('NHL', ?, ?, ?, ?, 60.0, 1, ?, ?)",
            [
                ("Seattle Kraken", now_iso, 3.05, 3.00, 1, 0.05),
                ("Edmonton Oilers", now_iso, 3.25, 3.05, 0, 0.20),
            ],
        )
        conn.executemany(
            "INSERT INTO team_injuries (sport, team, player_name, position, status, injury_type, short_comment, reported_at, impact_points, is_recent, updated_at) VALUES ('NHL', 'Seattle Kraken', ?, ?, 'Injured Reserve', 'Lower Body', 'on IR', ?, ?, 1, ?)",
            [
                ("Philipp Grubauer", "G", now_iso, 0.28, now_iso),
                ("Matty Beniers", "C", now_iso, 0.15, now_iso),
            ],
        )
        conn.execute(
            "INSERT INTO nhl_game_goalies (game_id, team, goalie_name, is_confirmed, gsax_per_60, save_pct, games_played, updated_at) VALUES ('nhl_sea_1', 'Seattle Kraken', 'Joey Daccord', 1, -0.091, 0.881, 13, ?)",
            (now_iso,),
        )
        conn.executemany(
            "INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing) VALUES ('nhl_sea_1', ?, 'consensus', ?, ?, ?, 0)",
            [(open_iso, 115.0, -135.0, 1), (now_iso, 120.0, -140.0, 0)],
        )

    fair_eval = compute_fair_line_for_game("NHL", "Seattle Kraken", "Edmonton Oilers", db_path=db_file, game_id="nhl_sea_1")
    assert fair_eval is not None
    assert fair_eval.home_injury_impact == pytest.approx(0.15, abs=0.005)
    assert fair_eval.home_injury_flag is False

    api_res = TestClient(create_app(db_path=db_file)).get("/api/signals/active?sport=NHL&market=moneyline").json()
    assert api_res["count"] == 1
    sig = api_res["signals"][0]
    assert sig["home_injury_impact"] == pytest.approx(0.15, abs=0.005)
    assert sig["nhl_context"]["home_goalie"] == "Joey Daccord"
    assert sig["nhl_context"]["home_goalie_confirmed"] is True


def test_nfl_p1_qb_games_missed_gp_ratio_stale_ir_and_ol_fb() -> None:
    """NFL P1: game-based QB gp_ratio & games_missed (preserving Bye-week starters), stale IR cleanup, and OL/FB high impact."""
    import pytest
    from ingestors.injuries import NFL_HIGH_IMPACT_POS, _nfl_pbp_short_name, estimate_nfl_injury_impact, parse_espn_injuries

    # 1. OL & FB added to NFL_HIGH_IMPACT_POS + short-name normalization for multi-initial QBs
    assert "OL" in NFL_HIGH_IMPACT_POS
    assert "FB" in NFL_HIGH_IMPACT_POS
    assert _nfl_pbp_short_name("C.J. Stroud") == "cstroud"
    assert _nfl_pbp_short_name("Carson Beck") == "cbeck"
    assert _nfl_pbp_short_name("Malik Willis") == "mwillis"
    assert _nfl_pbp_short_name("Drake Maye") == "dmaye"

    # 2. Game-based QB gp_ratio & games_missed (NOT calendar days!)
    nfl_qb_usage = {
        "Arizona Cardinals": {
            "team_gp": 11,
            "qbs": {
                "cbeck": {"gp": 1, "dropbacks": 23, "games_missed": 1},      # 1/11 = 9.1% < 25% -> 0.0
                "jbrissett": {"gp": 8, "dropbacks": 322, "games_missed": 3},
            },
        },
        "Miami Dolphins": {
            "team_gp": 10,
            "qbs": {
                "mwillis": {"gp": 8, "dropbacks": 232, "games_missed": 2},   # 80% GP, missed 2/4 L4 -> x0.45 = 1.35
                "toldqb": {"gp": 5, "dropbacks": 140, "games_missed": 4},    # missed >=4 -> 0.0
            },
        },
        "New England Patriots": {
            "team_gp": 10,
            "qbs": {
                "dmaye": {"gp": 10, "dropbacks": 297, "games_missed": 0},    # 10/10 GP, Bye W11 => 0 missed -> full 3.00!
            },
        },
    }

    # Carson Beck (1/11 GP = 9.1%) -> 0.0
    assert (
        estimate_nfl_injury_impact(
            "QB", "Out", "Beck (shoulder) is out.", True,
            injury_type="Shoulder", player_name="Carson Beck", report_age_days=1.0,
            team_qb_usage=nfl_qb_usage["Arizona Cardinals"],
        )
        == 0.0
    )
    # Malik Willis (8/10 GP, missed 2 games) -> 3.0 * 0.45 = 1.35
    assert (
        estimate_nfl_injury_impact(
            "QB", "Injured Reserve", "Willis (groin) surgery not foreseen.", True,
            injury_type="Groin", player_name="Malik Willis", report_age_days=5.61,
            team_qb_usage=nfl_qb_usage["Miami Dolphins"],
        )
        == pytest.approx(1.35, abs=0.01)
    )
    # Drake Maye (10/10 GP, 0 games missed after Bye, even at 5.46 calendar days!) -> full 3.00 intact!
    assert (
        estimate_nfl_injury_impact(
            "QB", "Out", "Maye (ankle) is out.", True,
            injury_type="Ankle", player_name="Drake Maye", report_age_days=5.46,
            team_qb_usage=nfl_qb_usage["New England Patriots"],
        )
        == 3.0
    )
    # QB who missed >= 4 games -> 0.0
    assert (
        estimate_nfl_injury_impact(
            "QB", "Injured Reserve", "Old QB on IR.", True,
            injury_type="Knee", player_name="Tom Oldqb", report_age_days=2.0,
            team_qb_usage=nfl_qb_usage["Miami Dolphins"],
        )
        == 0.0
    )

    # 3. Stale IR cleanup + Questionable-on-IR + OL/FB impact via parse_espn_injuries
    ref_now = datetime(2026, 11, 29, 7, 0, tzinfo=timezone.utc)
    payload = {
        "injuries": [
            {
                "displayName": "Carolina Panthers",
                "injuries": [
                    {"status": "Injured Reserve", "date": "2026-11-28T17:00Z", "shortComment": "Brooks (groin) is listed as questionable for Monday's game.", "details": {"type": "Groin"}, "athlete": {"displayName": "Jonathon Brooks", "position": {"abbreviation": "RB"}}},
                    {"status": "Injured Reserve", "date": "2026-11-26T02:00Z", "shortComment": "The Panthers designated Incoom (calf) to return from injured reserve Wednesday.", "details": {"type": "Calf"}, "athlete": {"displayName": "Thomas Incoom", "position": {"abbreviation": "LB"}}},
                    {"status": "Injured Reserve", "date": "2026-11-25T01:00Z", "shortComment": "Christensen reverted to season-ending injured reserve after his 21-day practice window closed.", "details": {"type": "Hamstring"}, "athlete": {"displayName": "Brady Christensen", "position": {"abbreviation": "G"}}},
                    {"status": "Injured Reserve", "date": "2026-11-23T21:00Z", "shortComment": "Horn is progressing well in his recovery.", "details": {"type": "Quad"}, "athlete": {"displayName": "Jaycee Horn", "position": {"abbreviation": "CB"}}},
                ],
            },
            {
                "displayName": "Cincinnati Bengals",
                "injuries": [
                    {"status": "Injured Reserve", "date": "2026-11-21T19:00Z", "shortComment": "The Bengals placed Burks (groin) on injured reserve Saturday.", "details": {"type": "Groin"}, "athlete": {"displayName": "Oren Burks", "position": {"abbreviation": "LB"}}},
                    {"status": "Injured Reserve", "date": "2026-11-28T20:00Z", "shortComment": "Placed FB on reserve/injured list.", "details": {"type": "Knee"}, "athlete": {"displayName": "Fresh Fullback", "position": {"abbreviation": "FB"}}},
                    {"status": "Out", "date": "2026-11-28T20:00Z", "shortComment": "OL is out with ankle.", "details": {"type": "Ankle"}, "athlete": {"displayName": "Starting Lineman", "position": {"abbreviation": "OL"}}},
                ],
            },
            {
                "displayName": "Indianapolis Colts",
                "injuries": [
                    {"status": "Injured Reserve", "date": "2026-11-25T18:00Z", "shortComment": "Pierce noted that the offseason procedure he underwent this past March was successful.", "details": {"type": "Heel"}, "athlete": {"displayName": "Alec Pierce", "position": {"abbreviation": "WR"}}},
                ],
            },
        ]
    }
    recs, summary = parse_espn_injuries("NFL", payload, now=ref_now, nfl_qb_usage=nfl_qb_usage)
    rec_map = {r["player_name"]: r["impact_points"] for r in recs}

    # Jonathon Brooks -> 0.20 (Questionable), stale IRs (Incoom, Christensen, Horn, Burks >=7d, Pierce offseason) -> excluded!
    assert rec_map == {
        "Jonathon Brooks": 0.2,
        "Fresh Fullback": 0.35,
        "Starting Lineman": 0.55,
    }
    assert summary["Carolina Panthers"]["impact_points"] == pytest.approx(0.20, abs=0.01)
    assert summary["Cincinnati Bengals"]["impact_points"] == pytest.approx(0.90, abs=0.01)
    assert summary["Indianapolis Colts"]["impact_points"] == 0.0


def test_nba_parity_ignores_raw_plus_minus() -> None:
    """NBA local-prod parity: estimate_nba_injury_impact ignores raw PLUS_MINUS so local matches ESPN fallback."""
    from ingestors.injuries import estimate_nba_injury_impact

    usage_espn = {
        "damianlillard": {"min": 29.9, "pts": 20.9, "plus_minus": 0.0, "gp": 18.0},
        "zachedey": {"min": 19.7, "pts": 8.6, "plus_minus": 0.0, "gp": 16.0},
        "austinreaves": {"min": 35.3, "pts": 24.4, "plus_minus": 0.0, "gp": 13.0},
    }
    usage_nba_api = {
        "damianlillard": {"min": 29.9, "pts": 20.9, "plus_minus": 8.2, "gp": 18.0},
        "zachedey": {"min": 19.7, "pts": 8.6, "plus_minus": 8.7, "gp": 16.0},
        "austinreaves": {"min": 35.3, "pts": 24.4, "plus_minus": 9.9, "gp": 13.0},
    }

    for name in ("Damian Lillard", "Zach Edey", "Austin Reaves"):
        imp_espn = estimate_nba_injury_impact(
            name, "Out", usage_espn, is_recent=True, report_age_days=0.5, league_games_played=19.0
        )
        imp_local = estimate_nba_injury_impact(
            name, "Out", usage_nba_api, is_recent=True, report_age_days=0.5, league_games_played=19.0
        )
        assert imp_local == imp_espn and imp_espn > 0.0


def test_normalize_player_key_diacritics_and_suffixes() -> None:
    """NFKD diacritics & generational suffixes normalize cleanly so Doncic, Jokic, Diabate, and Portis Jr. never score 0.0."""
    from ingestors.injuries import _normalize_player_key, estimate_nba_injury_impact

    assert _normalize_player_key("Luka Dončić") == _normalize_player_key("Luka Doncic") == "lukadoncic"
    assert _normalize_player_key("Nikola Jokić") == _normalize_player_key("Nikola Jokic") == "nikolajokic"
    assert _normalize_player_key("Moussa Diabaté") == _normalize_player_key("Moussa Diabate") == "moussadiabate"
    assert _normalize_player_key("Kasparas Jakučionis") == _normalize_player_key("Kasparas Jakucionis") == "kasparasjakucionis"
    assert _normalize_player_key("Dennis Schröder") == _normalize_player_key("Dennis Schroder") == "dennisschroder"
    assert _normalize_player_key("Egor Dëmin") == _normalize_player_key("Egor Demin") == "egordemin"
    assert _normalize_player_key("Bobby Portis Jr.") == _normalize_player_key("Bobby Portis") == "bobbyportis"

    # Build lookup using nba_api accented/suffixed names, query with ESPN plain names
    usage = {
        _normalize_player_key("Luka Dončić"): {"min": 36.0, "pts": 32.0, "plus_minus": 0.0, "gp": 18.0},
        _normalize_player_key("Nikola Jokić"): {"min": 35.5, "pts": 28.0, "plus_minus": 0.0, "gp": 18.0},
        _normalize_player_key("Bobby Portis Jr."): {"min": 24.0, "pts": 13.0, "plus_minus": 0.0, "gp": 17.0},
    }
    assert estimate_nba_injury_impact("Luka Doncic", "Out", usage, is_recent=True, report_age_days=0.5, league_games_played=19.0) > 3.0
    assert estimate_nba_injury_impact("Nikola Jokic", "Out", usage, is_recent=True, report_age_days=0.5, league_games_played=19.0) > 2.5
    assert estimate_nba_injury_impact("Bobby Portis", "Out", usage, is_recent=True, report_age_days=0.5, league_games_played=19.0) > 0.8


def test_espn_nba_player_usage_pagination(monkeypatch) -> None:
    """ESPN NBA byathlete fallback paginates beyond 500 players using pagination.pages."""
    import ingestors.injuries as inj_mod
    from ingestors.injuries import _fetch_espn_nba_player_usage

    seen_urls: list[str] = []

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    def _make_athlete(name: str, mins: str, pts: str, gp: str) -> dict:
        return {
            "athlete": {"displayName": name},
            "categories": [
                {"name": "general", "totals": [gp, mins]},
                {"name": "offensive", "totals": [pts]},
            ],
        }

    cats = [
        {"name": "general", "names": ["gamesPlayed", "avgMinutes"]},
        {"name": "offensive", "names": ["avgPoints"]},
    ]

    def _fake_get(url: str, **kwargs):
        seen_urls.append(url)
        if "page=1" in url:
            athletes = [_make_athlete(f"Player {i}", "20.0", "10.0", "15") for i in range(500)]
            return _FakeResp({"categories": cats, "athletes": athletes, "pagination": {"page": 1, "pages": 2, "count": 520, "limit": 500}})
        if "page=2" in url:
            athletes = [_make_athlete("Page Two Rookie", "15.5", "8.2", "12")] + [
                _make_athlete(f"Player {500 + i}", "12.0", "4.0", "10") for i in range(19)
            ]
            return _FakeResp({"categories": cats, "athletes": athletes, "pagination": {"page": 2, "pages": 2, "count": 520, "limit": 500}})
        return _FakeResp({"categories": cats, "athletes": [], "pagination": {"page": 3, "pages": 2}})

    monkeypatch.setattr(inj_mod.cffi_requests, "get", _fake_get)
    usage = _fetch_espn_nba_player_usage()
    assert len(seen_urls) == 2
    assert "page=1" in seen_urls[0] and "page=2" in seen_urls[1]
    assert len(usage) == 520
    assert "pagetworookie" in usage and usage["pagetworookie"]["pts"] == 8.2


def test_nba_espn_gamescore_injury_impact_and_pts_fallback(monkeypatch) -> None:
    """100% ESPN GameScore (k=0.14, 0 extra calls) matches nba_api parity and falls back to 0.11*pts when gmsc is absent."""
    import pytest
    import ingestors.injuries as inj_mod
    from ingestors.injuries import (
        NBA_GAMESCORE_COEFF,
        _compute_nba_espn_gmsc,
        _fetch_espn_nba_player_usage,
        estimate_nba_injury_impact,
    )

    assert NBA_GAMESCORE_COEFF == pytest.approx(0.14)

    # 1. Exact 100% ESPN GameScore formula (0.40 * REB) with 0 extra HTTP calls
    seen_urls: list[str] = []

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    cats = [
        {"name": "general", "names": ["gamesPlayed", "avgMinutes", "avgRebounds", "avgFouls"]},
        {
            "name": "offensive",
            "names": [
                "avgPoints",
                "avgFieldGoalsMade",
                "avgFieldGoalsAttempted",
                "avgFreeThrowsMade",
                "avgFreeThrowsAttempted",
                "avgAssists",
                "avgTurnovers",
            ],
        },
        {"name": "defensive", "names": ["avgSteals", "avgBlocks"]},
    ]
    payload = {
        "categories": cats,
        "pagination": {"page": 1, "pages": 1, "count": 2, "limit": 500},
        "athletes": [
            {
                "athlete": {"displayName": "Nikola Jokić"},
                "categories": [
                    {"name": "general", "totals": ["18", "35.5", "12.8", "2.3"]},
                    {"name": "offensive", "totals": ["29.0", "11.0", "19.0", "5.5", "6.5", "10.2", "3.2"]},
                    {"name": "defensive", "totals": ["1.6", "0.8"]},
                ],
            },
            {
                "athlete": {"displayName": "Volume Scorer"},
                "categories": [
                    {"name": "general", "totals": ["18", "35.5", "3.0", "3.5"]},
                    {"name": "offensive", "totals": ["29.0", "9.0", "25.0", "7.0", "10.0", "2.0", "4.5"]},
                    {"name": "defensive", "totals": ["0.5", "0.1"]},
                ],
            },
        ],
    }

    def _fake_get(url: str, **kwargs):
        seen_urls.append(url)
        return _FakeResp(payload)

    monkeypatch.setattr(inj_mod.cffi_requests, "get", _fake_get)
    espn_usage = _fetch_espn_nba_player_usage()
    assert len(seen_urls) == 1  # 0 extra HTTP calls

    expected_jokic_gmsc = round(
        _compute_nba_espn_gmsc(
            pts=29.0, fgm=11.0, fga=19.0, ftm=5.5, fta=6.5, reb=12.8, stl=1.6, ast=10.2, blk=0.8, pf=2.3, tov=3.2
        ),
        3,
    )
    assert espn_usage["nikolajokic"]["gmsc"] == pytest.approx(expected_jokic_gmsc, abs=1e-3)

    # Identical local dict (with noisy raw PLUS_MINUS) must yield bit-for-bit identical impact
    local_usage = {
        "nikolajokic": {**espn_usage["nikolajokic"], "plus_minus": 11.4},
        "volumescorer": {**espn_usage["volumescorer"], "plus_minus": -8.2},
    }
    imp_jokic_espn = estimate_nba_injury_impact(
        "Nikola Jokic", "Out", espn_usage, is_recent=True, report_age_days=0.5, league_games_played=19.0, team_games_played=18.0
    )
    imp_jokic_local = estimate_nba_injury_impact(
        "Nikola Jokic", "Out", local_usage, is_recent=True, report_age_days=0.5, league_games_played=19.0, team_games_played=18.0
    )
    imp_vol = estimate_nba_injury_impact(
        "Volume Scorer", "Out", espn_usage, is_recent=True, report_age_days=0.5, league_games_played=19.0, team_games_played=18.0
    )
    assert imp_jokic_espn == imp_jokic_local
    # Same 29.0 PPG & 35.5 MIN, but GameScore rewards efficient all-around star over inefficient volume scorer
    assert imp_jokic_espn == pytest.approx(round(min(4.0, (35.5 / 36.0) * (0.14 * expected_jokic_gmsc)), 2), abs=0.01)
    assert imp_jokic_espn > imp_vol + 1.0

    # 2. Fallback to 0.11 * PTS when gmsc is absent, and non-negative clamp when gmsc < 0
    fallback_usage = {
        "fallbackstar": {"min": 36.0, "pts": 20.0, "plus_minus": 9.0, "gp": 18.0},
        "negativegmsc": {"min": 20.0, "pts": 4.0, "plus_minus": 0.0, "gp": 18.0, "gmsc": -2.5},
    }
    imp_fb = estimate_nba_injury_impact(
        "Fallback Star", "Out", fallback_usage, is_recent=True, report_age_days=0.5, league_games_played=19.0, team_games_played=18.0
    )
    assert imp_fb == pytest.approx(2.20, abs=0.01)  # (36/36) * (0.11 * 20.0)
    imp_neg = estimate_nba_injury_impact(
        "Negative Gmsc", "Out", fallback_usage, is_recent=True, report_age_days=0.5, league_games_played=19.0, team_games_played=18.0
    )
    assert imp_neg == pytest.approx(0.20, abs=0.01)  # floor 0.20 when max(0, gmsc) == 0


def test_nba_centered_inj_total_drag_preserves_spreads_and_clamps(tmp_path: Path) -> None:
    """Centered NBA inj_total_drag uses dynamic [1.0, 2.4] center (never hardcoded 1.75), w=0.40, and 0.0000 spread delta."""
    import pytest
    from engine.fair_line import (
        NBA_INJURY_TOTAL_WEIGHT,
        calculate_first_half_fair_line,
        calculate_nba_fair_line,
        compute_fair_line_for_game,
        get_nba_league_avg_game_injury,
    )

    assert NBA_INJURY_TOTAL_WEIGHT == pytest.approx(0.40)

    home = {"team": "Boston Celtics", "off_metric": 118.0, "def_metric": 110.0, "net_metric": 8.0, "pace_or_tempo": 99.0, "rest_days": 1}
    away = {"team": "Miami Heat", "off_metric": 113.0, "def_metric": 112.0, "net_metric": 1.0, "pace_or_tempo": 98.0, "rest_days": 1}
    h_prof = {"net_1h": 6.0, "off_1h": 116.0, "def_1h": 110.0, "pace_1h": 99.5}
    a_prof = {"net_1h": 1.5, "off_1h": 113.5, "def_1h": 112.0, "pace_1h": 98.5}

    # 1. Default league_avg_game_injury=None MUST use center=0.0 (never hardcoded 1.75)
    uncentered = calculate_nba_fair_line(
        home, away, home_injury_impact=0.8, away_injury_impact=1.2, league_avg_rtg=113.0, league_avg_pace=99.0
    )
    assert uncentered.components["injury_total_center"] == 0.0
    assert uncentered.components["inj_total_drag"] == pytest.approx(0.80, abs=0.01)  # (0.8+1.2)*0.40

    # 2. Centered at league_avg_game_injury=2.0 -> drag=0.0, and spreads (Full + 1H) move by exact 0.0
    centered_eq = calculate_nba_fair_line(
        home,
        away,
        home_injury_impact=0.8,
        away_injury_impact=1.2,
        league_avg_rtg=113.0,
        league_avg_pace=99.0,
        league_avg_game_injury=2.0,
    )
    assert centered_eq.components["injury_total_center"] == pytest.approx(2.0)
    assert centered_eq.components["inj_total_drag"] == pytest.approx(0.0)
    assert centered_eq.fair_home_spread == uncentered.fair_home_spread
    assert centered_eq.expected_home_margin == uncentered.expected_home_margin
    assert centered_eq.fair_total == pytest.approx((uncentered.fair_total or 0.0) + 0.8, abs=0.11)

    fh_uncentered = calculate_first_half_fair_line(uncentered, h_prof, a_prof)
    fh_centered = calculate_first_half_fair_line(centered_eq, h_prof, a_prof)
    assert fh_centered.fair_home_spread == fh_uncentered.fair_home_spread
    assert fh_centered.expected_home_margin == fh_uncentered.expected_home_margin
    assert (fh_centered.fair_total or 0.0) > (fh_uncentered.fair_total or 0.0)

    # 3. Healthy matchup with center=2.4 lifts total conservatively (negative drag clamped at -1.5), spread untouched
    healthy_uncentered = calculate_nba_fair_line(home, away, 0.0, 0.0, league_avg_rtg=113.0, league_avg_pace=99.0)
    healthy_centered = calculate_nba_fair_line(
        home, away, 0.0, 0.0, league_avg_rtg=113.0, league_avg_pace=99.0, league_avg_game_injury=2.4
    )
    assert healthy_centered.fair_home_spread == healthy_uncentered.fair_home_spread
    assert healthy_centered.components["inj_total_drag"] == pytest.approx(-0.96, abs=0.01)

    # 4. Dynamic DB helper: empty -> None, low -> clamp 1.0, mid -> exact 2*(sum_capped/30), high -> clamp 2.4
    db_path = tmp_path / "nba_center.db"
    init_db(db_path)
    assert get_nba_league_avg_game_injury(db_path) is None

    now_iso = "2026-11-29T12:00:00+00:00"
    with db_session(db_path=db_path, read_only=False) as conn:
        conn.execute(
            """
            INSERT INTO team_stats (sport, team, off_metric, def_metric, net_metric, pace_or_tempo, rest_days, injury_flag, updated_at)
            VALUES
              ('NBA', 'Boston Celtics', 118.0, 110.0, 8.0, 99.0, 1, 0, ?),
              ('NBA', 'Miami Heat', 113.0, 112.0, 1.0, 98.0, 1, 0, ?)
            """,
            (now_iso, now_iso),
        )
        # Low league injuries: 1 team with 1.5 -> raw = 2 * 1.5 / 30 = 0.10 -> clamped to 1.0
        conn.execute(
            """
            INSERT INTO team_injuries (sport, team, player_name, position, status, impact_points, updated_at)
            VALUES ('NBA', 'Boston Celtics', 'P1', 'G', 'Out', 1.5, ?)
            """,
            (now_iso,),
        )
    assert get_nba_league_avg_game_injury(db_path) == pytest.approx(1.0)

    # Mid league injuries: 20 teams * 1.35 = 27.0 -> raw = 2 * 27 / 30 = 1.80 (inside [1.0, 2.4])
    with db_session(db_path=db_path, read_only=False) as conn:
        conn.execute("DELETE FROM team_injuries")
        for i in range(20):
            t_name = "Boston Celtics" if i == 0 else ("Miami Heat" if i == 1 else f"Team {i}")
            conn.execute(
                """
                INSERT INTO team_injuries (sport, team, player_name, position, status, impact_points, updated_at)
                VALUES ('NBA', ?, ?, 'F', 'Out', 1.35, ?)
                """,
                (t_name, f"Player {i}", now_iso),
            )
    assert get_nba_league_avg_game_injury(db_path) == pytest.approx(1.8)

    # apply_injuries=True uses dynamic center 1.8; apply_injuries=False keeps center 0.0
    fl_with_inj = compute_fair_line_for_game("NBA", "Boston Celtics", "Miami Heat", db_path=db_path, apply_injuries=True)
    fl_no_inj = compute_fair_line_for_game("NBA", "Boston Celtics", "Miami Heat", db_path=db_path, apply_injuries=False)
    assert fl_with_inj is not None and fl_no_inj is not None
    assert fl_with_inj.components["injury_total_center"] == pytest.approx(1.8)
    assert fl_with_inj.components["inj_total_drag"] == pytest.approx((1.35 + 1.35 - 1.8) * 0.40, abs=0.01)
    assert fl_no_inj.components["injury_total_center"] == 0.0
    assert fl_no_inj.components["inj_total_drag"] == 0.0

    # End-to-end FastAPI parity check: /api/signals/active returns identical fair_total & fair_home_spread
    with db_session(db_path=db_path, read_only=False) as conn:
        conn.execute(
            """
            INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status)
            VALUES ('nba_center_g1', 'NBA', 'Boston Celtics', 'Miami Heat', '2099-01-15T00:00:00+00:00', 'scheduled')
            """
        )
        conn.execute(
            """
            INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, away_line, home_odds, away_odds, is_opening)
            VALUES
              ('nba_center_g1', ?, 'consensus', 'spreads', -5.5, 5.5, -110, -110, 1),
              ('nba_center_g1', ?, 'consensus', 'totals', 224.5, 224.5, -110, -110, 1)
            """,
            (now_iso, now_iso),
        )
    client = TestClient(create_app(db_path=db_path))
    resp_tot = client.get("/api/signals/active?sport=NBA&market=totals")
    assert resp_tot.status_code == 200
    tot_items = resp_tot.json()["signals"]
    assert len(tot_items) == 1
    assert tot_items[0]["fair_total"] == pytest.approx(fl_with_inj.fair_total, abs=0.05)

    resp_sp = client.get("/api/signals/active?sport=NBA&market=spreads")
    assert resp_sp.status_code == 200
    sp_items = resp_sp.json()["signals"]
    assert len(sp_items) == 1
    assert sp_items[0]["fair_line"] == pytest.approx(fl_with_inj.fair_home_spread, abs=0.01)

    # High league injuries: 30 teams * 4.0 (each <= cap 5.0) -> raw = 8.0 -> clamped to 2.4
    with db_session(db_path=db_path, read_only=False) as conn:
        conn.execute("DELETE FROM team_injuries")
        for i in range(30):
            conn.execute(
                """
                INSERT INTO team_injuries (sport, team, player_name, position, status, impact_points, updated_at)
                VALUES ('NBA', ?, ?, 'F', 'Out', 4.0, ?)
                """,
                (f"Team {i}", f"Player {i}", now_iso),
            )
    assert get_nba_league_avg_game_injury(db_path) == pytest.approx(2.4)


def test_rlm_guardrail_money_supports_bets() -> None:
    """Guardrail 1 (M >= B): when money splits exist, RLM requires side_money_pct >= side_bets_pct (blocks ATL@NYK false positive)."""
    from engine.market_signals import evaluate_market_signals, evaluate_total_market_signals

    # 1. Real production case: NBA Atlanta Hawks @ New York Knicks (open=-6.5 -> curr=-5.5, ATL 44% bets / 38% money -> M < B)
    atl_nyk_snaps = [
        {"timestamp": "2026-11-28T13:30:00+00:00", "home_line": -6.5, "is_opening": 1},
        {"timestamp": "2026-11-28T23:50:00+00:00", "home_line": -6.5, "is_opening": 0},
        {"timestamp": "2026-11-29T14:10:00+00:00", "home_line": -5.5, "is_opening": 0},
    ]
    res_atl_blocked = evaluate_market_signals(
        "NBA",
        atl_nyk_snaps,
        latest_split={"home_bets_pct": 56.0, "away_bets_pct": 44.0, "home_money_pct": 62.0, "away_money_pct": 38.0},
        bookmaker="consensus",
    )
    assert res_atl_blocked is not None
    assert res_atl_blocked.rlm_detected is False
    assert res_atl_blocked.rlm_side is None

    # Same 44% tickets in Spreads WITH money >= bets (45% money) MUST still trigger RLM (Spreads stays at 45%)
    res_atl_ok = evaluate_market_signals(
        "NBA",
        atl_nyk_snaps,
        latest_split={"home_bets_pct": 56.0, "away_bets_pct": 44.0, "home_money_pct": 55.0, "away_money_pct": 45.0},
        bookmaker="consensus",
    )
    assert res_atl_ok is not None
    assert res_atl_ok.rlm_detected is True and res_atl_ok.rlm_side == "away"

    # When money splits are absent (None), M >= B does not block ticket-based RLM
    res_no_money = evaluate_market_signals(
        "NBA",
        atl_nyk_snaps,
        latest_split={"home_bets_pct": 56.0, "away_bets_pct": 44.0, "home_money_pct": None, "away_money_pct": None},
        bookmaker="consensus",
    )
    assert res_no_money is not None
    assert res_no_money.rlm_detected is True and res_no_money.rlm_side == "away"

    # 2. Totals M < B blocks false RLM (real production NFL WAS@ARI: 21% under bets / 9% under money)
    was_ari_snaps = [
        {"timestamp": "2026-11-23T18:22:00+00:00", "home_line": 47.5, "is_opening": 1},
        {"timestamp": "2026-11-24T18:22:00+00:00", "home_line": 42.0, "is_opening": 0},
        {"timestamp": "2026-11-29T17:30:00+00:00", "home_line": 42.0, "is_opening": 0},
    ]
    res_tot_blocked = evaluate_total_market_signals(
        "NFL",
        was_ari_snaps,
        latest_split={"home_bets_pct": 79.0, "away_bets_pct": 21.0, "home_money_pct": 91.0, "away_money_pct": 9.0},
        bookmaker="consensus",
    )
    assert res_tot_blocked is not None
    assert res_tot_blocked.rlm_detected is False


def test_rlm_guardrail_no_live_contradiction() -> None:
    """Guardrail 2 (no_live_contra): reject open -> curr RLM when live snapshots (s1 -> sN) move >= 0.5 pts against RLM."""
    from engine.market_signals import evaluate_market_signals, evaluate_total_market_signals

    # 1. Real production case: NFL Patriots @ Chargers totals (open=45.5 -> s1=35.5 -> sN=36.5, live=+1.0 against UNDER)
    ne_lac_snaps = [
        {"timestamp": "2026-11-23T18:22:00+00:00", "home_line": 45.5, "is_opening": 1},
        {"timestamp": "2026-11-24T18:22:00+00:00", "home_line": 35.5, "is_opening": 0},
        {"timestamp": "2026-11-29T14:10:00+00:00", "home_line": 36.5, "is_opening": 0},
    ]
    res_ne_lac = evaluate_total_market_signals(
        "NFL",
        ne_lac_snaps,
        latest_split={"home_bets_pct": 72.0, "away_bets_pct": 28.0, "home_money_pct": 70.0, "away_money_pct": 30.0},
        bookmaker="consensus",
    )
    assert res_ne_lac is not None
    assert res_ne_lac.rlm_detected is False
    assert res_ne_lac.rlm_side is None

    # 2. Real historical case: NBA Cavaliers @ Knicks spreads (open=-5.5 -> s1=-2.5 -> sN=-4.5, live=-2.0 against AWAY)
    cle_nyk_snaps = [
        {"timestamp": "2026-11-25T10:00:00+00:00", "home_line": -5.5, "is_opening": 1},
        {"timestamp": "2026-11-25T20:00:00+00:00", "home_line": -2.5, "is_opening": 0},
        {"timestamp": "2026-11-26T00:00:00+00:00", "home_line": -4.5, "is_opening": 0},
    ]
    res_cle_nyk = evaluate_market_signals(
        "NBA",
        cle_nyk_snaps,
        latest_split={"home_bets_pct": 72.0, "away_bets_pct": 28.0, "home_money_pct": 71.0, "away_money_pct": 29.0},
        bookmaker="consensus",
    )
    assert res_cle_nyk is not None
    assert res_cle_nyk.rlm_detected is False

    # 3. Live agreement (s1=35.5 -> sN=35.0, live=-0.5 toward UNDER) MUST still fire RLM
    agree_snaps = [
        {"timestamp": "2026-11-23T18:22:00+00:00", "home_line": 45.5, "is_opening": 1},
        {"timestamp": "2026-11-24T18:22:00+00:00", "home_line": 35.5, "is_opening": 0},
        {"timestamp": "2026-11-29T14:10:00+00:00", "home_line": 35.0, "is_opening": 0},
    ]
    res_agree = evaluate_total_market_signals(
        "NFL",
        agree_snaps,
        latest_split={"home_bets_pct": 72.0, "away_bets_pct": 28.0, "home_money_pct": 70.0, "away_money_pct": 30.0},
        bookmaker="consensus",
    )
    assert res_agree is not None
    assert res_agree.rlm_detected is True and res_agree.rlm_side == "under"


def test_rlm_totals_40pct_spreads_45pct_and_moneyline_untouched() -> None:
    """Totals RLM public cap is 40%, Spreads remains 45%, min_move & Moneyline stay unchanged."""
    from config.settings import settings
    from engine.market_signals import (
        evaluate_market_signals,
        evaluate_moneyline_market_signals,
        evaluate_total_market_signals,
    )

    assert settings.rlm_total_public_max_pct == 40.0
    assert settings.rlm_public_max_pct == 45.0
    assert settings.rlm_nfl_min_move == 1.0
    assert settings.rlm_nba_min_move == 1.0
    assert settings.rlm_nfl_total_min_move == 1.5
    assert settings.rlm_nba_total_min_move == 1.5
    assert settings.rlm_ml_prob_min_move == 3.5

    tot_snaps = [
        {"timestamp": "2026-11-28T12:00:00+00:00", "home_line": 225.0, "is_opening": 1},
        {"timestamp": "2026-11-28T22:00:00+00:00", "home_line": 223.5, "is_opening": 0},
    ]
    # 42% under bets (> 40%) MUST NOT trigger Totals RLM even when M >= B
    tot_42 = evaluate_total_market_signals(
        "NBA",
        tot_snaps,
        latest_split={"home_bets_pct": 58.0, "away_bets_pct": 42.0, "home_money_pct": 54.0, "away_money_pct": 46.0},
    )
    assert tot_42 is not None and tot_42.rlm_detected is False

    # 40% under bets (<= 40%) with M >= B triggers Totals RLM
    tot_40 = evaluate_total_market_signals(
        "NBA",
        tot_snaps,
        latest_split={"home_bets_pct": 60.0, "away_bets_pct": 40.0, "home_money_pct": 58.0, "away_money_pct": 42.0},
    )
    assert tot_40 is not None and tot_40.rlm_detected is True and tot_40.rlm_side == "under"

    # Spreads at 44% bets with M >= B still triggers (45% cap intact)
    sp_snaps = [
        {"timestamp": "2026-11-28T12:00:00+00:00", "home_line": -4.5, "is_opening": 1},
        {"timestamp": "2026-11-28T22:00:00+00:00", "home_line": -3.5, "is_opening": 0},
    ]
    sp_44 = evaluate_market_signals(
        "NBA",
        sp_snaps,
        latest_split={"home_bets_pct": 56.0, "away_bets_pct": 44.0, "home_money_pct": 54.0, "away_money_pct": 46.0},
    )
    assert sp_44 is not None and sp_44.rlm_detected is True and sp_44.rlm_side == "away"

    # Moneyline logic stays completely untouched (42% bets / 38% money still triggers ML RLM at >= 3.5% prob move)
    ml_snaps = [
        {"timestamp": "2026-11-28T10:00:00+00:00", "home_odds": -156, "away_odds": 130, "is_opening": 1},
        {"timestamp": "2026-11-28T16:00:00+00:00", "home_odds": -110, "away_odds": -110, "is_opening": 0},
    ]
    ml_res = evaluate_moneyline_market_signals(
        "NFL",
        ml_snaps,
        latest_split={"home_bets_pct": 58.0, "away_bets_pct": 42.0, "home_money_pct": 62.0, "away_money_pct": 38.0},
    )
    assert ml_res is not None and ml_res.rlm_detected is True and ml_res.rlm_side == "away"


def test_moneyline_book30_opener_backfill_aligns_with_spread(tmp_path: Path, monkeypatch) -> None:
    """When ML opening was seeded later than Spread Book 30 (e.g. WAS@ARI +310 vs +180), sync backfills Book 30 ML opener."""
    import ingestors.odds_api as odds_mod
    from engine.market_signals import analyze_moneyline_market
    from ingestors.odds_api import fetch_action_network_live_schedule_and_odds

    db_path = tmp_path / "ml_opener_align.db"
    init_db(db_path)

    sp_open_ts = "2026-11-23T18:22:50+00:00"
    ml_late_ts = "2026-11-24T18:22:50+00:00"
    commence_ts = "2099-11-29T21:25:00+00:00"

    # Seed pre-fix state: Spread has Book 30 opener (23 Nov, +4.5); ML has late live poll as is_opening=1 (24 Nov, +310/-382)
    with db_session(db_path=db_path, read_only=False) as conn:
        conn.execute(
            """
            INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status)
            VALUES ('nfl_an_291004', 'NFL', 'Arizona Cardinals', 'Washington Commanders', ?, 'scheduled')
            """,
            (commence_ts,),
        )
        conn.execute(
            """
            INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing)
            VALUES
              ('nfl_an_291004', ?, 'consensus', 'spreads', 4.5, -110, -4.5, -110, 1, 0),
              ('nfl_an_291004', ?, 'consensus', 'spreads', 7.5, -112, -7.5, -106, 0, 0)
            """,
            (sp_open_ts, ml_late_ts),
        )
        conn.execute(
            """
            INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing)
            VALUES ('nfl_an_291004', ?, 'consensus', 310.0, -382.0, 1, 0)
            """,
            (ml_late_ts,),
        )

    fake_an_payload = {
        "games": [
            {
                "id": 291004,
                "status": "scheduled",
                "start_time": commence_ts,
                "home_team_id": 1,
                "away_team_id": 2,
                "teams": [
                    {"id": 1, "full_name": "Arizona Cardinals", "abbr": "ARI"},
                    {"id": 2, "full_name": "Washington Commanders", "abbr": "WAS"},
                ],
                "markets": {
                    "30": {
                        "event": {
                            "spread": [
                                {"side": "home", "value": 4.5, "odds": -110},
                                {"side": "away", "value": -4.5, "odds": -110},
                            ],
                            "moneyline": [
                                {"side": "home", "odds": 180},
                                {"side": "away", "odds": -218},
                            ],
                        }
                    },
                    "15": {
                        "event": {
                            "spread": [
                                {"side": "home", "value": 6.5, "odds": -108},
                                {"side": "away", "value": -6.5, "odds": -110},
                            ],
                            "moneyline": [
                                {"side": "home", "odds": 250, "bet_info": {"tickets": {"percent": 4}, "money": {"percent": 4}}},
                                {"side": "away", "odds": -309, "bet_info": {"tickets": {"percent": 96}, "money": {"percent": 96}}},
                            ],
                        }
                    },
                },
            }
        ]
    }

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return fake_an_payload

    monkeypatch.setattr(odds_mod.cffi_requests, "get", lambda *a, **kw: _FakeResp())
    fetch_action_network_live_schedule_and_odds("NFL", db_path=db_path)

    with db_session(db_path=db_path, read_only=True) as conn:
        ml_rows = conn.execute(
            "SELECT timestamp, home_odds, away_odds, is_opening FROM moneyline_odds WHERE game_id='nfl_an_291004' AND bookmaker='consensus' ORDER BY timestamp ASC"
        ).fetchall()
    # Book 30 opener (+180/-218) was backfilled at exact Spread opener timestamp, and old +310 row demoted to is_opening=0
    assert len(ml_rows) == 3
    assert ml_rows[0]["timestamp"] == sp_open_ts and ml_rows[0]["home_odds"] == 180.0 and ml_rows[0]["is_opening"] == 1
    assert ml_rows[1]["timestamp"] == ml_late_ts and ml_rows[1]["home_odds"] == 310.0 and ml_rows[1]["is_opening"] == 0
    assert ml_rows[2]["home_odds"] == 250.0 and ml_rows[2]["is_opening"] == 0

    # Now ML movement (-6.81%) aligns with Spread movement (+2.0 pts against ARI) and no longer fires phantom RLM
    ml_out = analyze_moneyline_market("nfl_an_291004", "NFL", db_path=db_path)
    assert ml_out is not None
    ml_sig, _ = ml_out
    assert ml_sig.prob_move_pct is not None and ml_sig.prob_move_pct < -5.0
    assert ml_sig.rlm_detected is False


def test_split_integrity_guard_g1_strict_pair_and_parsers() -> None:
    """P0 G1+: _sanitize_split_pair enforces a,b not None, a>0, b>0, 98<=a+b<=102 across parsers (no 1H 100-X synthesis)."""
    from ingestors.odds_api import _parse_an_moneyline, _sanitize_split_pair
    from ingestors.splits_scraper import _sanitize_split_pair as scraper_sanitize
    from ingestors.splits_scraper import parse_action_network_next_data

    assert scraper_sanitize is _sanitize_split_pair

    # Valid split pairs (including +-2% rounding tolerance)
    assert _sanitize_split_pair(46.0, 54.0) == (46.0, 54.0)
    assert _sanitize_split_pair(13.0, 85.0) == (13.0, 85.0)   # sum = 98.0
    assert _sanitize_split_pair(4.0, 97.0) == (4.0, 97.0)     # sum = 101.0
    assert _sanitize_split_pair(51.0, 51.0) == (51.0, 51.0)   # sum = 102.0

    # Corrupt / degenerate pairs MUST map to (None, None)
    for bad_a, bad_b in [
        (0.0, 0.0),
        (98.0, 0.0),
        (99.0, 0.0),
        (0.0, 100.0),
        (100.0, 0.0),
        (100.0, 1.0),
        (46.0, 41.0),          # Blazers @ Knicks mid-update tear (sum = 87)
        (67.0, 25.0),          # sum = 92
        (50.0, 53.0),          # sum = 103
        (74.0, None),          # one_none (nhl_an_293708)
        (None, 26.0),
        (None, None),
        (float("nan"), 50.0),
    ]:
        assert _sanitize_split_pair(bad_a, bad_b) == (None, None), f"Expected reject for {(bad_a, bad_b)}"

    # _parse_an_moneyline must sanitize 0/0, 98/0, one_none, and 0/100 money while keeping valid odds
    ml_00 = {
        "event": {
            "moneyline": [
                {"side": "home", "odds": -120, "bet_info": {"tickets": {"percent": 0}, "money": {"percent": 0}}},
                {"side": "away", "odds": 100, "bet_info": {"tickets": {"percent": 0}, "money": {"percent": 0}}},
            ]
        }
    }
    assert _parse_an_moneyline(ml_00) == (-120.0, 100.0, None, None, None, None)

    ml_98_0 = {
        "event": {
            "moneyline": [
                {"side": "home", "odds": -145, "bet_info": {"tickets": {"percent": 98}, "money": {"percent": 69}}},
                {"side": "away", "odds": 122, "bet_info": {"tickets": {"percent": 0}, "money": {"percent": 0}}},
            ]
        }
    }
    assert _parse_an_moneyline(ml_98_0) == (-145.0, 122.0, None, None, None, None)

    ml_nhl_293715 = {
        "event": {
            "moneyline": [
                {"side": "home", "odds": -115, "bet_info": {"tickets": {"percent": 44}, "money": {"percent": 0}}},
                {"side": "away", "odds": -105, "bet_info": {"tickets": {"percent": 56}, "money": {"percent": 100}}},
            ]
        }
    }
    assert _parse_an_moneyline(ml_nhl_293715) == (-115.0, -105.0, 44.0, 56.0, None, None)

    # splits_scraper must NOT synthesize 100 - X in 1H (or legacy odds) and must reject mid-update tears
    payload = {
        "games": [
            {
                "id": 295476,
                "home_team_id": 1,
                "away_team_id": 2,
                "teams": [
                    {"id": 1, "full_name": "New York Knicks", "abbr": "NYK"},
                    {"id": 2, "full_name": "Portland Trail Blazers", "abbr": "POR"},
                ],
                "markets": {
                    "15": {
                        "event": {
                            "spread": [
                                {"side": "home", "bet_info": {"tickets": {"percent": 46}, "money": {"percent": 37}}},
                                {"side": "away", "bet_info": {"tickets": {"percent": 41}, "money": {"percent": 64}}},
                            ],
                        },
                        "firsthalf": {
                            "spread": [
                                {"side": "home", "bet_info": {"tickets": {"percent": 19}, "money": {"percent": 25}}},
                                {"side": "away", "bet_info": {"tickets": {"percent": 0}, "money": {"percent": 0}}},
                            ],
                            "total": [
                                {"side": "over", "bet_info": {"tickets": {"percent": 58}, "money": {"percent": 61}}},
                                {"side": "under", "bet_info": {"tickets": {"percent": 42}, "money": {"percent": 39}}},
                            ],
                        },
                    }
                },
            }
        ]
    }
    parsed = parse_action_network_next_data("NBA", payload)
    by_mkt = {r["market"]: r for r in parsed}
    # Full-game 46/41 tear rejected; 1H 19/0 rejected (NOT fabricated into 19/81); valid 1H total 58/42 kept
    assert set(by_mkt.keys()) == {"totals_1h"}
    assert by_mkt["totals_1h"]["home_bets_pct"] == 58.0
    assert by_mkt["totals_1h"]["away_bets_pct"] == 42.0
    assert by_mkt["totals_1h"]["home_money_pct"] == 61.0
    assert by_mkt["totals_1h"]["away_money_pct"] == 39.0


def test_split_integrity_g1_persist_scheduled_only(tmp_path: Path) -> None:
    """P0 G1+: persist_public_splits only ingests valid split pairs for status='scheduled' games."""
    from ingestors.splits_scraper import persist_public_splits

    db_file = tmp_path / "test_g1_scheduled.db"
    init_db(db_path=db_file)
    with db_session(db_path=db_file) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, ?, ?, ?, ?, ?)",
            ("nba_sched", "NBA", "New York Knicks", "Portland Trail Blazers", "2026-11-30T00:30:00+00:00", "scheduled"),
        )
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, ?, ?, ?, ?, ?)",
            ("nba_live", "NBA", "Boston Celtics", "Miami Heat", "2026-11-29T18:00:00+00:00", "live"),
        )
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, ?, ?, ?, ?, ?)",
            ("nba_final", "NBA", "Los Angeles Lakers", "Denver Nuggets", "2026-11-28T03:00:00+00:00", "final"),
        )

    splits = [
        {
            "game_id": "nba_sched",
            "home_team": "New York Knicks",
            "away_team": "Portland Trail Blazers",
            "market": "spreads",
            "home_bets_pct": 46.0,
            "away_bets_pct": 54.0,
            "home_money_pct": 37.0,
            "away_money_pct": 63.0,
        },
        {
            "game_id": "nba_sched",
            "home_team": "New York Knicks",
            "away_team": "Portland Trail Blazers",
            "market": "spreads",
            "home_bets_pct": 46.0,
            "away_bets_pct": 41.0,  # Corrupt tear -> must be skipped
            "home_money_pct": 37.0,
            "away_money_pct": 64.0,
        },
        {
            "game_id": "nba_live",
            "home_team": "Boston Celtics",
            "away_team": "Miami Heat",
            "market": "spreads",
            "home_bets_pct": 60.0,
            "away_bets_pct": 40.0,
            "home_money_pct": 55.0,
            "away_money_pct": 45.0,
        },
        {
            "game_id": "nba_final",
            "home_team": "Los Angeles Lakers",
            "away_team": "Denver Nuggets",
            "market": "spreads",
            "home_bets_pct": 52.0,
            "away_bets_pct": 48.0,
            "home_money_pct": 50.0,
            "away_money_pct": 50.0,
        },
    ]

    inserted = persist_public_splits("NBA", splits, db_path=db_file)
    assert inserted == 1
    with db_session(db_path=db_file) as conn:
        rows = conn.execute("SELECT game_id, home_bets_pct, away_bets_pct FROM public_splits").fetchall()
    assert len(rows) == 1
    assert rows[0]["game_id"] == "nba_sched"
    assert rows[0]["home_bets_pct"] == 46.0 and rows[0]["away_bets_pct"] == 54.0


def test_split_integrity_g1_blazers_knicks_false_pick_and_ml_fallback() -> None:
    """P0 G1+: blocks Blazers @ Knicks (nba_an_295476) 46/41 false PICK and fixes ML latest_split -> current_row fallback."""
    from engine.market_signals import (
        evaluate_market_signals,
        evaluate_moneyline_market_signals,
        evaluate_total_market_signals,
    )

    # Real production case: nba_an_295476 (Portland Trail Blazers @ New York Knicks, consensus -5.5 -> -3.5)
    knicks_snaps = [
        {"timestamp": "2026-11-21T08:34:45+00:00", "home_line": -5.5, "home_odds": -116, "away_odds": -105, "is_opening": 1},
        {"timestamp": "2026-11-21T18:34:45+00:00", "home_line": -3.5, "home_odds": -105, "away_odds": -114, "is_opening": 0},
        {"timestamp": "2026-11-21T19:50:55+00:00", "home_line": -3.5, "home_odds": -107, "away_odds": -114, "is_opening": 0},
    ]
    # Corrupt mid-update split id=99 (B=46/41 sum=87, M=37/64): previously fired BOTH RLM=away and Sharp=away (false 2/3 PICK)
    res_corrupt = evaluate_market_signals(
        "NBA",
        knicks_snaps,
        latest_split={"home_bets_pct": 46.0, "away_bets_pct": 41.0, "home_money_pct": 37.0, "away_money_pct": 64.0},
        bookmaker="consensus",
    )
    assert res_corrupt is not None
    assert res_corrupt.home_bets_pct is None and res_corrupt.away_bets_pct is None
    assert res_corrupt.rlm_detected is False
    assert res_corrupt.sharp_money_detected is False

    # 39s later real split id=135 (B=46/54, M=37/63): cleanly produces SKIP with intact splits
    res_clean = evaluate_market_signals(
        "NBA",
        knicks_snaps,
        latest_split={"home_bets_pct": 46.0, "away_bets_pct": 54.0, "home_money_pct": 37.0, "away_money_pct": 63.0},
        bookmaker="consensus",
    )
    assert res_clean is not None
    assert res_clean.home_bets_pct == 46.0 and res_clean.away_bets_pct == 54.0
    assert res_clean.rlm_detected is False
    assert res_clean.sharp_money_detected is False

    # Totals: partial 98%/0% split MUST NOT trigger Totals RLM
    tot_snaps = [
        {"timestamp": "2026-11-28T12:00:00+00:00", "home_line": 225.0, "is_opening": 1},
        {"timestamp": "2026-11-28T22:00:00+00:00", "home_line": 223.5, "is_opening": 0},
    ]
    res_tot_98_0 = evaluate_total_market_signals(
        "NBA",
        tot_snaps,
        latest_split={"home_bets_pct": 98.0, "away_bets_pct": 0.0, "home_money_pct": 69.0, "away_money_pct": 0.0},
    )
    assert res_tot_98_0 is not None
    assert res_tot_98_0.home_bets_pct is None and res_tot_98_0.away_bets_pct is None
    assert res_tot_98_0.rlm_detected is False

    # Moneyline: when latest_split is 0%/0% (corrupt), fall back to valid embedded splits on current_row
    # AND verify M >= B is NOT applied on Moneyline (42% bets / 38% money still triggers ML RLM)
    ml_snaps = [
        {"timestamp": "2026-11-28T10:00:00+00:00", "home_odds": -156, "away_odds": 130, "is_opening": 1},
        {
            "timestamp": "2026-11-28T16:00:00+00:00",
            "home_odds": -110,
            "away_odds": -110,
            "is_opening": 0,
            "home_bets_pct": 58.0,
            "away_bets_pct": 42.0,
            "home_money_pct": 62.0,
            "away_money_pct": 38.0,
        },
    ]
    res_ml_fb = evaluate_moneyline_market_signals(
        "NFL",
        ml_snaps,
        latest_split={"home_bets_pct": 0.0, "away_bets_pct": 0.0, "home_money_pct": 0.0, "away_money_pct": 0.0},
    )
    assert res_ml_fb is not None
    assert res_ml_fb.home_bets_pct == 58.0 and res_ml_fb.away_bets_pct == 42.0
    assert res_ml_fb.home_money_pct == 62.0 and res_ml_fb.away_money_pct == 38.0
    assert res_ml_fb.rlm_detected is True and res_ml_fb.rlm_side == "away"

    # Moneyline: degenerate 0%/100% money (nhl_an_293715) sanitized to None while valid 44%/56% bets stay intact
    res_ml_deg = evaluate_moneyline_market_signals(
        "NHL",
        [
            {"timestamp": "2026-11-28T10:00:00+00:00", "home_odds": 108, "away_odds": -128, "is_opening": 1},
            {"timestamp": "2026-11-28T19:47:00+00:00", "home_odds": -115, "away_odds": -105, "is_opening": 0},
        ],
        latest_split={"home_bets_pct": 44.0, "away_bets_pct": 56.0, "home_money_pct": 0.0, "away_money_pct": 100.0},
    )
    assert res_ml_deg is not None
    assert res_ml_deg.home_bets_pct == 44.0 and res_ml_deg.away_bets_pct == 56.0
    assert res_ml_deg.home_money_pct is None and res_ml_deg.away_money_pct is None
    assert res_ml_deg.sharp_money_detected is False


def test_g2_splits_scraper_reuses_pregame_main_outcome_and_plausible_totals() -> None:
    """G2: splits_scraper must reject player/competitor props and implausible totals across full-game and 1H."""
    from ingestors.splits_scraper import parse_action_network_next_data

    payload = {
        "games": [
            {
                "id": 295501,
                "home_team_id": 1,
                "away_team_id": 2,
                "teams": [
                    {"id": 1, "full_name": "Boston Celtics", "abbr": "BOS"},
                    {"id": 2, "full_name": "Miami Heat", "abbr": "MIA"},
                ],
                "markets": {
                    "15": {
                        "event": {
                            "spread": [
                                {"side": "home", "value": -5.5, "event_type": "game", "player_id": 0, "competitor_id": 0, "bet_info": {"tickets": {"percent": 62}, "money": {"percent": 58}}},
                                {"side": "away", "value": 5.5, "event_type": "game", "player_id": 0, "competitor_id": 0, "bet_info": {"tickets": {"percent": 38}, "money": {"percent": 42}}},
                                # Non-game / player / competitor props trailing valid outcomes must be ignored
                                {"side": "home", "value": -1.5, "event_type": "prop", "player_id": 999, "bet_info": {"tickets": {"percent": 15}, "money": {"percent": 80}}},
                                {"side": "away", "value": 1.5, "competitor_id": 42, "bet_info": {"tickets": {"percent": 85}, "money": {"percent": 20}}},
                            ],
                            "total": [
                                {"side": "over", "value": 218.5, "event_type": "game", "bet_info": {"tickets": {"percent": 55}, "money": {"percent": 51}}},
                                {"side": "under", "value": 218.5, "event_type": "game", "bet_info": {"tickets": {"percent": 45}, "money": {"percent": 49}}},
                                # BetMGM-style NBA prop total (19.5) without player_id must be rejected by _is_plausible_an_total
                                {"side": "over", "value": 19.5, "event_type": "game", "bet_info": {"tickets": {"percent": 10}, "money": {"percent": 90}}},
                                {"side": "under", "value": 19.5, "event_type": "game", "bet_info": {"tickets": {"percent": 90}, "money": {"percent": 10}}},
                            ],
                            "moneyline": [
                                {"side": "home", "event_type": "game", "bet_info": {"tickets": {"percent": 64}, "money": {"percent": 60}}},
                                {"side": "away", "event_type": "game", "bet_info": {"tickets": {"percent": 36}, "money": {"percent": 40}}},
                                {"side": "home", "event_type": "team_prop", "bet_info": {"tickets": {"percent": 5}, "money": {"percent": 95}}},
                            ],
                        },
                        "firsthalf": {
                            "total": [
                                {"side": "over", "value": 109.5, "event_type": "game", "bet_info": {"tickets": {"percent": 57}, "money": {"percent": 53}}},
                                {"side": "under", "value": 109.5, "event_type": "game", "bet_info": {"tickets": {"percent": 43}, "money": {"percent": 47}}},
                                {"side": "over", "value": 8.5, "event_type": "game", "bet_info": {"tickets": {"percent": 12}, "money": {"percent": 88}}},
                            ],
                        },
                    }
                },
            }
        ]
    }
    parsed = parse_action_network_next_data("NBA", payload)
    by_mkt = {r["market"]: r for r in parsed}
    assert set(by_mkt.keys()) == {"spreads", "totals", "moneyline", "totals_1h"}
    assert by_mkt["spreads"]["home_bets_pct"] == 62.0 and by_mkt["spreads"]["away_bets_pct"] == 38.0
    assert by_mkt["totals"]["home_bets_pct"] == 55.0 and by_mkt["totals"]["away_bets_pct"] == 45.0
    assert by_mkt["moneyline"]["home_bets_pct"] == 64.0 and by_mkt["moneyline"]["away_bets_pct"] == 36.0
    assert by_mkt["totals_1h"]["home_bets_pct"] == 57.0 and by_mkt["totals_1h"]["away_bets_pct"] == 43.0


def test_g2_parse_an_spread_and_total_symmetry_and_in_loop_plausibility() -> None:
    """G2: enforce hl + al == 0, ov == un, and in-loop _is_plausible_an_total on both over and under (incl. Caesars NHL)."""
    from ingestors.odds_api import _is_plausible_an_total, _parse_an_spread, _parse_an_total

    # 1. Spreads symmetry (real production asymmetric cases rejected)
    # betrivers id=7846 (+0.5 / -1.0)
    assert _parse_an_spread({
        "event": {
            "spread": [
                {"side": "home", "value": 0.5, "odds": -108},
                {"side": "away", "value": -1.0, "odds": -110},
            ]
        }
    }) == (None, None, None, None)

    # consensus spreads_1h id=9108 / id=9687 (-0.5 / -0.5)
    assert _parse_an_spread({
        "firsthalf": {
            "spread": [
                {"side": "home", "value": -0.5, "odds": -105},
                {"side": "away", "value": -0.5, "odds": -106},
            ]
        }
    }, period="firsthalf") == (None, None, None, None)

    # Valid symmetric spread followed by a stray asymmetric outcome still recovers the valid pair
    assert _parse_an_spread({
        "event": {
            "spread": [
                {"side": "home", "value": -1.0, "odds": -110},
                {"side": "away", "value": 1.0, "odds": -110},
                {"side": "home", "value": 0.5, "odds": -108},
            ]
        }
    }) == (-1.0, -110.0, 1.0, -110.0)

    # Pick'em (0.0 / 0.0) passes symmetry
    assert _parse_an_spread({
        "event": {
            "spread": [
                {"side": "home", "value": 0.0, "odds": -110},
                {"side": "away", "value": 0.0, "odds": -110},
            ]
        }
    }) == (0.0, -110.0, 0.0, -110.0)

    # 2. Totals symmetry (ov == un) and in-loop plausibility for BOTH over and under
    # consensus id=8765 (227.0 / 227.5) rejected
    assert _parse_an_total({
        "event": {
            "total": [
                {"side": "over", "value": 227.0, "odds": -111},
                {"side": "under", "value": 227.5, "odds": -108},
            ]
        }
    }, sport="NBA") == (None, None, None, None)

    # Prop total 19.5 on UNDER must be rejected inside the loop (and trailing prop must not corrupt valid 221.5)
    assert _parse_an_total({
        "event": {
            "total": [
                {"side": "over", "value": 221.5, "odds": -110},
                {"side": "under", "value": 19.5, "odds": -110},
            ]
        }
    }, sport="NBA") == (None, None, None, None)

    assert _parse_an_total({
        "event": {
            "total": [
                {"side": "over", "value": 221.5, "odds": -110},
                {"side": "under", "value": 221.5, "odds": -112},
                {"side": "over", "value": 19.5, "odds": -115},
                {"side": "under", "value": 19.5, "odds": -105},
            ]
        }
    }, sport="NBA") == (221.5, -110.0, 221.5, -112.0)

    # 3. Caesars NHL live total leaks (id=9341: 8.5, id=9407: 3.5, id=9051: 4.5) rejected; normal 5.0-7.5 pass
    for bad_nhl in (3.5, 4.5, 8.5):
        assert not _is_plausible_an_total("NHL", "event", bad_nhl)
        assert _parse_an_total({
            "event": {
                "total": [
                    {"side": "over", "value": bad_nhl, "odds": -110},
                    {"side": "under", "value": bad_nhl, "odds": -115},
                ]
            }
        }, sport="NHL") == (None, None, None, None)

    for good_nhl in (5.0, 5.5, 6.0, 6.5, 7.0, 7.5):
        assert _is_plausible_an_total("NHL", "event", good_nhl)


def test_g2_dedup_includes_away_line_odds_and_protects_pretip_closing(
    tmp_path: Path, monkeypatch
) -> None:
    """G2: dedup checks away_line/away_odds, and status='final' backfills never overwrite valid pre-tipoff is_closing=1."""
    from ingestors import odds_api

    db_file = tmp_path / "test_g2_dedup_close.db"
    init_db(db_path=db_file)

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload
            self.status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    def _make_game_payload(
        *,
        game_id: int,
        status: str,
        start_time: str,
        away_spread_odds: float,
        under_odds: float,
        home_spread: float = -1.5,
        total_val: float = 6.5,
        caesars_total: float = 6.5,
        ml_home: float = -130,
        ml_away: float = 110,
    ) -> dict:
        return {
            "games": [
                {
                    "id": game_id,
                    "status": status,
                    "start_time": start_time,
                    "home_team_id": 10,
                    "away_team_id": 20,
                    "teams": [
                        {"id": 10, "full_name": "Pittsburgh Penguins", "abbr": "PIT"},
                        {"id": 20, "full_name": "Calgary Flames", "abbr": "CGY"},
                    ],
                    "markets": {
                        "30": {
                            "event": {
                                "spread": [
                                    {"side": "home", "value": -1.5, "odds": 180},
                                    {"side": "away", "value": 1.5, "odds": -220},
                                ],
                                "total": [
                                    {"side": "over", "value": 6.0, "odds": -110},
                                    {"side": "under", "value": 6.0, "odds": -110},
                                ],
                                "moneyline": [
                                    {"side": "home", "odds": -125},
                                    {"side": "away", "odds": 105},
                                ],
                            }
                        },
                        "15": {
                            "event": {
                                "spread": [
                                    {"side": "home", "value": home_spread, "odds": 185},
                                    {"side": "away", "value": -home_spread, "odds": away_spread_odds},
                                ],
                                "total": [
                                    {"side": "over", "value": total_val, "odds": -110},
                                    {"side": "under", "value": total_val, "odds": under_odds},
                                ],
                                "moneyline": [
                                    {"side": "home", "odds": ml_home},
                                    {"side": "away", "odds": ml_away},
                                ],
                            }
                        },
                        "49": {
                            "event": {
                                "total": [
                                    {"side": "over", "value": caesars_total, "odds": -310 if caesars_total > 7.5 else -110},
                                    {"side": "under", "value": caesars_total, "odds": 230 if caesars_total > 7.5 else -110},
                                ]
                            }
                        },
                    },
                }
            ]
        }

    # 1. Dedup must fire on away_odds changes even when home_line & home_odds stay unchanged
    future_start = (datetime.now(timezone.utc) + timedelta(hours=4)).isoformat()
    p1 = _make_game_payload(
        game_id=990001, status="scheduled", start_time=future_start, away_spread_odds=-225, under_odds=-110
    )
    monkeypatch.setattr(odds_api.cffi_requests, "get", lambda *a, **kw: _FakeResp(p1))
    odds_api.fetch_action_network_live_schedule_and_odds("NHL", date_str="20261129", db_path=db_file)

    # Identical payload -> dedup skips
    odds_api.fetch_action_network_live_schedule_and_odds("NHL", date_str="20261129", db_path=db_file)
    with db_session(db_path=db_file) as conn:
        sp_cnt_1 = conn.execute(
            "SELECT COUNT(*) FROM odds_snapshots WHERE game_id='nhl_an_990001' AND bookmaker='consensus' AND market='spreads'"
        ).fetchone()[0]
        tot_cnt_1 = conn.execute(
            "SELECT COUNT(*) FROM odds_snapshots WHERE game_id='nhl_an_990001' AND bookmaker='consensus' AND market='totals'"
        ).fetchone()[0]
    assert sp_cnt_1 == 2  # opening + 1 live
    assert tot_cnt_1 == 2

    # Change ONLY away_odds (-225 -> -235 on spread, -110 -> -118 on total) -> MUST insert new snapshot!
    p2 = _make_game_payload(
        game_id=990001, status="scheduled", start_time=future_start, away_spread_odds=-235, under_odds=-118
    )
    monkeypatch.setattr(odds_api.cffi_requests, "get", lambda *a, **kw: _FakeResp(p2))
    odds_api.fetch_action_network_live_schedule_and_odds("NHL", date_str="20261129", db_path=db_file)
    with db_session(db_path=db_file) as conn:
        sp_rows = conn.execute(
            "SELECT away_odds FROM odds_snapshots WHERE game_id='nhl_an_990001' AND bookmaker='consensus' AND market='spreads' ORDER BY id ASC"
        ).fetchall()
        tot_rows = conn.execute(
            "SELECT away_odds FROM odds_snapshots WHERE game_id='nhl_an_990001' AND bookmaker='consensus' AND market='totals' ORDER BY id ASC"
        ).fetchall()
    assert len(sp_rows) == 3 and sp_rows[-1]["away_odds"] == -235.0
    assert len(tot_rows) == 3 and tot_rows[-1]["away_odds"] == -118.0

    # 2. Pre-tipoff is_closing=1 protection on status='final' backfills + Caesars NHL 8.5 rejection
    past_start = (datetime.now(timezone.utc) - timedelta(hours=5)).isoformat()
    pretip_ts = (datetime.now(timezone.utc) - timedelta(hours=5, minutes=5)).isoformat()
    with db_session(db_path=db_file) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, 'NHL', 'Pittsburgh Penguins', 'Calgary Flames', ?, 'scheduled')",
            ("nhl_an_293684", past_start),
        )
        conn.execute(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES ('nhl_an_293684', ?, 'consensus', 'spreads', -1.5, 180, 1.5, -220, 0, 1)",
            (pretip_ts,),
        )
        conn.execute(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES ('nhl_an_293684', ?, 'consensus', 'totals', 6.5, -110, 6.5, -110, 0, 1)",
            (pretip_ts,),
        )
        conn.execute(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES ('nhl_an_293684', ?, 'caesars', 'totals', 6.5, -108, 6.5, -112, 0, 1)",
            (pretip_ts,),
        )
        conn.execute(
            "INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing) VALUES ('nhl_an_293684', ?, 'consensus', -130, 110, 0, 1)",
            (pretip_ts,),
        )

    p_final = _make_game_payload(
        game_id=293684,
        status="complete",
        start_time=past_start,
        away_spread_odds=-250,
        under_odds=-135,
        home_spread=1.5,       # Post-game changed line must NOT overwrite pre-tipoff -1.5
        total_val=7.0,         # Post-game changed total must NOT overwrite pre-tipoff 6.5
        caesars_total=8.5,     # Caesars live 8.5 rejected BOTH by plausibility AND pre-tip protection
        ml_home=-280,
        ml_away=220,
    )
    monkeypatch.setattr(odds_api.cffi_requests, "get", lambda *a, **kw: _FakeResp(p_final))
    odds_api.fetch_action_network_live_schedule_and_odds("NHL", date_str="20261129", db_path=db_file)

    with db_session(db_path=db_file) as conn:
        c_sp = conn.execute(
            "SELECT home_line, is_closing, timestamp FROM odds_snapshots WHERE game_id='nhl_an_293684' AND bookmaker='consensus' AND market='spreads' AND is_closing=1"
        ).fetchall()
        c_tot = conn.execute(
            "SELECT home_line, is_closing, timestamp FROM odds_snapshots WHERE game_id='nhl_an_293684' AND bookmaker='consensus' AND market='totals' AND is_closing=1"
        ).fetchall()
        cae_tot = conn.execute(
            "SELECT home_line, is_closing FROM odds_snapshots WHERE game_id='nhl_an_293684' AND bookmaker='caesars' AND market='totals' AND is_closing=1"
        ).fetchall()
        c_ml = conn.execute(
            "SELECT home_odds, away_odds, is_closing FROM moneyline_odds WHERE game_id='nhl_an_293684' AND bookmaker='consensus' AND is_closing=1"
        ).fetchall()
    assert len(c_sp) == 1 and c_sp[0]["home_line"] == -1.5 and c_sp[0]["timestamp"] == pretip_ts
    assert len(c_tot) == 1 and c_tot[0]["home_line"] == 6.5 and c_tot[0]["timestamp"] == pretip_ts
    assert len(cae_tot) == 1 and cae_tot[0]["home_line"] == 6.5
    assert len(c_ml) == 1 and c_ml[0]["home_odds"] == -130.0 and c_ml[0]["away_odds"] == 110.0

    # Brand-new final backfill with NO prior snapshots: Caesars 8.5 MUST still be rejected while consensus 6.5 passes
    p_final_new = _make_game_payload(
        game_id=293687,
        status="complete",
        start_time=past_start,
        away_spread_odds=-210,
        under_odds=-118,
        total_val=6.5,
        caesars_total=3.5,
    )
    monkeypatch.setattr(odds_api.cffi_requests, "get", lambda *a, **kw: _FakeResp(p_final_new))
    odds_api.fetch_action_network_live_schedule_and_odds("NHL", date_str="20261129", db_path=db_file)
    with db_session(db_path=db_file) as conn:
        cae_new = conn.execute(
            "SELECT * FROM odds_snapshots WHERE game_id='nhl_an_293687' AND bookmaker='caesars' AND market='totals'"
        ).fetchall()
        cons_new = conn.execute(
            "SELECT home_line, away_line, is_closing FROM odds_snapshots WHERE game_id='nhl_an_293687' AND bookmaker='consensus' AND market='totals' AND is_closing=1"
        ).fetchall()
    assert len(cae_new) == 0
    assert len(cons_new) == 1 and cons_new[0]["home_line"] == 6.5 and cons_new[0]["away_line"] == 6.5


def test_g3_nhl_extract_book_quotes_blocks_opposite_puckline_and_live_totals() -> None:
    """G3: extractBookQuotes caps NHL maxLineDeviation at 0.5 (spreads) and 1.0 (totals), blocking +1.5 vs -1.5."""
    import json
    import os
    import shutil
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    summary_ts = repo_root / "frontend" / "src" / "utils" / "signalSummary.ts"
    jiti_dir = repo_root / "frontend" / "node_modules" / "jiti"

    # Always assert the tightened NHL thresholds exist in source (even on Python-only runners)
    src = summary_ts.read_text(encoding="utf-8")
    assert "signal.sport === 'NHL'\n        ? 1.0" in src
    assert "signal.sport === 'NHL'\n          ? 0.5" in src or "signal.sport === 'NHL'\n        ? 0.5" in src

    env = os.environ.copy()
    env["PATH"] = f"/opt/homebrew/bin:/usr/local/bin:{env.get('PATH', '')}"
    node_bin = shutil.which("node", path=env["PATH"])
    if not node_bin or not jiti_dir.exists():
        return

    js_script = f"""
    const target = {json.dumps(str(summary_ts))};
    const {{ createJiti }} = require({json.dumps(str(jiti_dir))});
    const jiti = createJiti(target);
    (async () => {{
      const {{ extractBookQuotes }} = await jiti.import(target);

      // 1. Real NHL spread case (nhl_an_293714 away -1.5): betrivers/fanduel +1.5 MUST be excluded
      const spRes = extractBookQuotes(
        {{
          by_bookmaker: {{
            consensus: [{{ home_line: 1.5, home_odds: -260, away_line: -1.5, away_odds: 210 }}],
            betrivers: [{{ home_line: -1.5, home_odds: 230, away_line: 1.5, away_odds: -286 }}],
            fanduel: [{{ home_line: -1.5, home_odds: 235, away_line: 1.5, away_odds: -290 }}],
            draftkings: [{{ home_line: 1.5, home_odds: -265, away_line: -1.5, away_odds: 215 }}],
          }},
        }},
        {{ sport: 'NHL', market: 'spreads', side_key: 'away', side_market_line: -1.5 }}
      );

      // 2. Real NHL spread case (nhl_an_293717 home -1.5): fanduel +1.5 (-290) MUST be excluded vs draftkings -1.5 (+230)
      const spHomeRes = extractBookQuotes(
        {{
          by_bookmaker: {{
            consensus: [{{ home_line: -1.5, home_odds: 220, away_line: 1.5, away_odds: -270 }}],
            fanduel: [{{ home_line: 1.5, home_odds: -290, away_line: -1.5, away_odds: 230 }}],
            draftkings: [{{ home_line: -1.5, home_odds: 230, away_line: 1.5, away_odds: -280 }}],
          }},
        }},
        {{ sport: 'NHL', market: 'spreads', side_key: 'home', side_market_line: -1.5 }}
      );

      // 3. Real NHL totals case (nhl_an_293709 over 6.5): caesars live 4.5 (diff 2.0 > 1.0) excluded; fanduel 5.5 (diff 1.0) allowed
      const totOverRes = extractBookQuotes(
        {{
          by_bookmaker: {{
            consensus: [{{ home_line: 6.5, home_odds: 113, away_line: 6.5, away_odds: -112 }}],
            caesars: [{{ home_line: 4.5, home_odds: -110, away_line: 4.5, away_odds: -115 }}],
            fanduel: [{{ home_line: 5.5, home_odds: -138, away_line: 5.5, away_odds: 112 }}],
            draftkings: [{{ home_line: 6.5, home_odds: 114, away_line: 6.5, away_odds: -135 }}],
          }},
        }},
        {{ sport: 'NHL', market: 'totals', side_key: 'over', side_market_line: 6.5 }}
      );

      // 4. Real NHL totals case (nhl_an_293684 under 6.5): caesars live 8.5 (diff 2.0 > 1.0) excluded; draftkings 6.5 kept
      const totUnderRes = extractBookQuotes(
        {{
          by_bookmaker: {{
            consensus: [{{ home_line: 6.5, home_odds: 113, away_line: 6.5, away_odds: -134 }}],
            caesars: [{{ home_line: 8.5, home_odds: -310, away_line: 8.5, away_odds: 230 }}],
            draftkings: [{{ home_line: 6.5, home_odds: 114, away_line: 6.5, away_odds: -135 }}],
          }},
        }},
        {{ sport: 'NHL', market: 'totals', side_key: 'under', side_market_line: 6.5 }}
      );

      console.log(JSON.stringify({{ spRes, spHomeRes, totOverRes, totUnderRes }}));
    }})();
    """
    proc = subprocess.run([node_bin, "-e", js_script], capture_output=True, text=True, env=env, check=True)
    out = json.loads(proc.stdout.strip())

    # 1. nhl_an_293714 away -1.5 -> draftkings -1.5 (+215), zero +1.5 quotes leaked
    assert out["spRes"]["bestBook"] == {"book": "draftkings", "line": -1.5, "odds": 215}
    assert all(q["line"] == -1.5 for q in out["spRes"]["quotes"])
    assert {q["book"] for q in out["spRes"]["quotes"]} == {"consensus", "draftkings"}

    # 2. nhl_an_293717 home -1.5 -> draftkings -1.5 (+230), fanduel +1.5 excluded
    assert out["spHomeRes"]["bestBook"] == {"book": "draftkings", "line": -1.5, "odds": 230}
    assert all(q["line"] == -1.5 for q in out["spHomeRes"]["quotes"])

    # 3. nhl_an_293709 over 6.5 -> caesars 4.5 excluded, fanduel 5.5 (-138) bestBook
    assert out["totOverRes"]["bestBook"] == {"book": "fanduel", "line": 5.5, "odds": -138}
    assert "caesars" not in {q["book"] for q in out["totOverRes"]["quotes"]}

    # 4. nhl_an_293684 under 6.5 -> caesars 8.5 excluded, draftkings 6.5 (-135) bestBook
    assert out["totUnderRes"]["bestBook"] == {"book": "draftkings", "line": 6.5, "odds": -135}
    assert "caesars" not in {q["book"] for q in out["totUnderRes"]["quotes"]}


def test_p0_b2b_split_brain_parity_nba_nhl_and_zero_rest_fallback(tmp_path: Path) -> None:
    """P0 B2B: evaluator/compute_fair_line_for_game and api/server.py share per-game rest_days (NBA & NHL) and never coerce 0 -> 1."""
    from zoneinfo import ZoneInfo

    from fastapi.testclient import TestClient

    from api.server import create_app
    from engine.fair_line import _safe_rest_days, compute_fair_line_for_game

    assert _safe_rest_days(0) == 0
    assert _safe_rest_days(None) == 1
    assert _safe_rest_days(3) == 3

    db_file = tmp_path / "test_p0_b2b_parity.db"
    init_db(db_path=db_file)

    now_utc = datetime.now(timezone.utc)
    et_tz = ZoneInfo("America/New_York")
    # Build dates strictly in the future so /api/signals includes tomorrow's game (commence_time > now)
    today_et = now_utc.astimezone(et_tz).date()
    d_minus_1 = datetime(today_et.year, today_et.month, today_et.day, 19, 0, tzinfo=et_tz) - timedelta(days=1)
    d_today = datetime(today_et.year, today_et.month, today_et.day, 19, 0, tzinfo=et_tz)
    d_tomorrow = datetime(today_et.year, today_et.month, today_et.day, 19, 0, tzinfo=et_tz) + timedelta(days=1)
    d_day2 = datetime(today_et.year, today_et.month, today_et.day, 19, 0, tzinfo=et_tz) + timedelta(days=2)

    iso_m1 = d_minus_1.astimezone(timezone.utc).isoformat()
    iso_today = d_today.astimezone(timezone.utc).isoformat()
    iso_tomorrow = d_tomorrow.astimezone(timezone.utc).isoformat()
    iso_day2 = d_day2.astimezone(timezone.utc).isoformat()
    ts_now = now_utc.isoformat()

    with db_session(db_path=db_file) as conn:
        # 1. NBA ORL @ DET split-brain case:
        # Detroit played on d_minus_1 (so on d_tomorrow Detroit has rest_days=1, NOT B2B),
        # Orlando plays on d_today @ Washington (so on d_tomorrow Orlando is on B2B rest_days=0!).
        # Stale team_stats from today have the exact inverted values: DET rest=0, ORL rest=3.
        conn.execute(
            "INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, pace_or_tempo, rest_days, injury_flag, net_metric) VALUES ('NBA', 'Detroit Pistons', ?, 114.0, 112.0, 99.0, 0, 0, 2.0)",
            (ts_now,),
        )
        conn.execute(
            "INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, pace_or_tempo, rest_days, injury_flag, net_metric) VALUES ('NBA', 'Orlando Magic', ?, 114.0, 112.0, 99.0, 3, 0, 2.0)",
            (ts_now,),
        )
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES ('nba_det_prev', 'NBA', 'Detroit Pistons', 'Chicago Bulls', ?, 'final')",
            (iso_m1,),
        )
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES ('nba_orl_prev', 'NBA', 'Washington Wizards', 'Orlando Magic', ?, 'scheduled')",
            (iso_today,),
        )
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES ('nba_orl_det', 'NBA', 'Detroit Pistons', 'Orlando Magic', ?, 'scheduled')",
            (iso_tomorrow,),
        )
        conn.execute(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES ('nba_orl_det', ?, 'consensus', 'spreads', -3.0, -110, 3.0, -110, 1, 0)",
            (ts_now,),
        )

        # 2. Fallback rest_days=0 preservation case (NO prior games in `games` table, team_stats.rest_days=0):
        conn.execute(
            "INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, pace_or_tempo, rest_days, injury_flag, net_metric) VALUES ('NBA', 'Boston Celtics', ?, 116.0, 110.0, 99.0, 0, 0, 6.0)",
            (ts_now,),
        )
        conn.execute(
            "INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, pace_or_tempo, rest_days, injury_flag, net_metric) VALUES ('NBA', 'Miami Heat', ?, 112.0, 112.0, 98.0, 2, 0, 0.0)",
            (ts_now,),
        )
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES ('nba_zero_fb', 'NBA', 'Boston Celtics', 'Miami Heat', ?, 'scheduled')",
            (iso_day2,),
        )
        conn.execute(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES ('nba_zero_fb', ?, 'consensus', 'spreads', -5.5, -110, 5.5, -110, 1, 0)",
            (ts_now,),
        )

        # 3. NHL tomorrow B2B parity case (stale team_stats inverted: home=0, away=2; real schedule: home=1, away=0):
        conn.execute(
            "INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, pace_or_tempo, rest_days, injury_flag, net_metric) VALUES ('NHL', 'Detroit Red Wings', ?, 3.10, 3.00, 60.0, 0, 0, 0.10)",
            (ts_now,),
        )
        conn.execute(
            "INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, pace_or_tempo, rest_days, injury_flag, net_metric) VALUES ('NHL', 'Toronto Maple Leafs', ?, 3.10, 3.00, 60.0, 2, 0, 0.10)",
            (ts_now,),
        )
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES ('nhl_det_prev', 'NHL', 'Detroit Red Wings', 'Chicago Blackhawks', ?, 'final')",
            (iso_m1,),
        )
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES ('nhl_tor_prev', 'NHL', 'Montreal Canadiens', 'Toronto Maple Leafs', ?, 'scheduled')",
            (iso_today,),
        )
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES ('nhl_tor_det', 'NHL', 'Detroit Red Wings', 'Toronto Maple Leafs', ?, 'scheduled')",
            (iso_tomorrow,),
        )
        conn.execute(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES ('nhl_tor_det', ?, 'consensus', 'spreads', -1.5, 190, 1.5, -230, 1, 0)",
            (ts_now,),
        )

    client = TestClient(create_app(db_path=db_file))
    nba_api = {s["game_id"]: s for s in client.get("/api/signals/active?sport=NBA&market=spreads").json()["signals"]}
    nhl_api = {s["game_id"]: s for s in client.get("/api/signals/active?sport=NHL&market=spreads").json()["signals"]}

    # Verify NBA ORL @ DET: compute_fair_line_for_game (with commence_time OR game_id) matches /api/signals 1:1
    fair_eval = compute_fair_line_for_game(
        "NBA", "Detroit Pistons", "Orlando Magic", db_path=db_file, game_id="nba_orl_det", commence_time=iso_tomorrow
    )
    fair_gid_only = compute_fair_line_for_game(
        "NBA", "Detroit Pistons", "Orlando Magic", db_path=db_file, game_id="nba_orl_det"
    )
    assert fair_eval is not None and fair_gid_only is not None
    assert fair_eval.home_rest_days == 1 and fair_eval.away_rest_days == 0
    assert fair_gid_only.home_rest_days == 1 and fair_gid_only.away_rest_days == 0
    assert nba_api["nba_orl_det"]["home_rest_days"] == 1
    assert nba_api["nba_orl_det"]["away_rest_days"] == 0
    assert fair_eval.fair_home_spread == nba_api["nba_orl_det"]["fair_line"]
    assert fair_eval.rest_adjustment == nba_api["nba_orl_det"]["rest_adjustment"]
    # Equal teams: HCA (-1.7) + away B2B (-1.5) = -3.2 (previously inverted to -0.2 in evaluator: 3.0 pt error!)
    assert fair_eval.fair_home_spread == -3.2

    # Verify fallback rest_days=0 is NOT coerced to 1 in either compute_fair_line_for_game or /api/signals
    fair_zero = compute_fair_line_for_game(
        "NBA", "Boston Celtics", "Miami Heat", db_path=db_file, game_id="nba_zero_fb", commence_time=iso_day2
    )
    assert fair_zero is not None
    assert fair_zero.home_rest_days == 0 and fair_zero.away_rest_days == 2
    assert nba_api["nba_zero_fb"]["home_rest_days"] == 0
    assert nba_api["nba_zero_fb"]["away_rest_days"] == 2
    assert fair_zero.fair_home_spread == nba_api["nba_zero_fb"]["fair_line"]
    assert fair_zero.rest_adjustment == nba_api["nba_zero_fb"]["rest_adjustment"]

    # Verify NHL tomorrow B2B parity between compute_fair_line_for_game and /api/signals
    fair_nhl = compute_fair_line_for_game(
        "NHL", "Detroit Red Wings", "Toronto Maple Leafs", db_path=db_file, game_id="nhl_tor_det", commence_time=iso_tomorrow
    )
    assert fair_nhl is not None
    assert fair_nhl.home_rest_days == 1 and fair_nhl.away_rest_days == 0
    assert nhl_api["nhl_tor_det"]["home_rest_days"] == 1
    assert nhl_api["nhl_tor_det"]["away_rest_days"] == 0
    assert fair_nhl.rest_adjustment == nhl_api["nhl_tor_det"]["rest_adjustment"]


def test_p1_nfl_weather_window_precip_threshold_no_gusts_light_snow_and_quiniela_wind() -> None:
    """P1 NFL Weather: game-hour (1,2,3) window, avg_precip>=0.5mm/h, no gust/light-snow drag, and fixed _has_high_wind."""
    from engine.quiniela import _has_high_wind
    from ingestors.game_context import _format_open_meteo_kickoff_weather, compute_nfl_extreme_weather_total_adj

    # 1. Real production case NO @ CIN (2026-11-29 18:00Z): 2.5mm fell BEFORE kickoff (17:00-18:00Z), dry in game (1,2,3)
    no_cin_hourly = {
        "time": ["2026-11-29T18:00", "2026-11-29T19:00", "2026-11-29T20:00", "2026-11-29T21:00"],
        "temperature_2m": [49.0, 49.0, 49.0, 48.0],
        "precipitation_probability": [98, 15, 10, 5],
        "precipitation": [2.5, 0.0, 0.0, 0.0],
        "windspeed_10m": [13.0, 13.0, 13.0, 12.0],
        "windgusts_10m": [32.0, 24.0, 20.0, 18.0],
        "weathercode": [61, 3, 3, 2],
    }
    wx_no_cin = _format_open_meteo_kickoff_weather(no_cin_hourly, datetime(2026, 11, 29, 18, 0, tzinfo=timezone.utc))
    assert wx_no_cin is not None
    assert not wx_no_cin.startswith("Rain")
    # Only sustained 13 mph wind applies: -(13 - 10) * 0.25 = -0.75 -> -0.8 (no false rain or gust drag)
    assert compute_nfl_extreme_weather_total_adj(is_indoor=False, weather_condition=wx_no_cin) == -0.8

    # 2. Trace drizzle (<0.5 mm/h) with WMO rain codes (53/55/61) & 90% precip prob MUST NOT be labeled Rain
    drizzle_hourly = {
        "time": ["2026-11-29T18:00", "2026-11-29T19:00", "2026-11-29T20:00", "2026-11-29T21:00"],
        "temperature_2m": [52.0, 52.0, 51.0, 50.0],
        "precipitation_probability": [90, 90, 85, 80],
        "precipitation": [0.2, 0.1, 0.2, 0.1],  # avg on (1,2,3) = 0.133 < 0.5 mm/h
        "windspeed_10m": [8.0, 8.0, 7.0, 7.0],
        "windgusts_10m": [18.0, 18.0, 16.0, 15.0],
        "weathercode": [55, 53, 55, 61],
    }
    wx_drizzle = _format_open_meteo_kickoff_weather(drizzle_hourly, datetime(2026, 11, 29, 18, 0, tzinfo=timezone.utc))
    assert wx_drizzle is not None and not wx_drizzle.startswith("Rain")
    assert compute_nfl_extreme_weather_total_adj(is_indoor=False, weather_condition=wx_drizzle) == 0.0

    # Real moderate rain (>= 0.5 mm/h during game hours 1,2,3) IS labeled Rain and penalized
    real_rain_hourly = {
        "time": ["2026-11-29T18:00", "2026-11-29T19:00", "2026-11-29T20:00", "2026-11-29T21:00"],
        "temperature_2m": [50.0, 50.0, 49.0, 49.0],
        "precipitation_probability": [40, 80, 85, 75],
        "precipitation": [0.0, 0.8, 0.6, 0.5],  # avg on (1,2,3) = 0.633 >= 0.5 mm/h
        "windspeed_10m": [9.0, 9.0, 9.0, 9.0],
        "windgusts_10m": [20.0, 22.0, 21.0, 19.0],
        "weathercode": [3, 61, 63, 61],
    }
    wx_real_rain = _format_open_meteo_kickoff_weather(real_rain_hourly, datetime(2026, 11, 29, 18, 0, tzinfo=timezone.utc))
    assert wx_real_rain is not None and wx_real_rain.startswith("Rain")
    assert compute_nfl_extreme_weather_total_adj(is_indoor=False, weather_condition=wx_real_rain) == -1.8

    # 3. No gust penalty (>=25 mph), no non-severe snow penalty, ESPN light/chance rain blocked; sustained wind & <=22F cold kept
    assert compute_nfl_extreme_weather_total_adj(False, "Cloudy (50°F · 9 mph · gusts 34 mph)") == 0.0
    assert compute_nfl_extreme_weather_total_adj(False, "Windy (50°F · 16 mph · gusts 35 mph)") == -1.5
    assert compute_nfl_extreme_weather_total_adj(False, "Snow (28°F · 8 mph · 70% precip)") == 0.0
    assert compute_nfl_extreme_weather_total_adj(False, "Heavy Snow (28°F · 8 mph · 85% precip)") == -2.5
    assert compute_nfl_extreme_weather_total_adj(False, "Clear (18°F · 8 mph)") == -1.0
    assert compute_nfl_extreme_weather_total_adj(False, "Clear (18°F · 18 mph)") == -3.0
    assert compute_nfl_extreme_weather_total_adj(False, "Light Rain (55°F · 7 mph)") == 0.0
    assert compute_nfl_extreme_weather_total_adj(False, "Chance of Rain (60°F)") == 0.0

    # 4. Quiniela _has_high_wind parses sustained mph regardless of label and ignores gust-only speeds
    assert _has_high_wind("Rain (49°F · 17 mph · gusts 34 mph)") == 1.0
    assert _has_high_wind("Clear (38°F · 16 mph)") == 1.0
    assert _has_high_wind("Rain (49°F · 13 mph · gusts 34 mph)") == 0.0
    assert _has_high_wind("Cloudy (55°F · gusts 32 mph)") == 0.0
    assert _has_high_wind("High Wind") == 1.0
    assert _has_high_wind("Blizzard") == 1.0


def test_p1_nba_zero_travel_tz_and_b2b_totals_preserve_spread_b2b() -> None:
    """P1 NBA: travel_adj=0.0 and b2b_total_drag=0.0 while keeping nba_b2b_penalty=1.5 intact on spreads."""
    from config.settings import settings
    from engine.fair_line import (
        NBA_B2B_AWAY_TOTAL_PENALTY,
        NBA_B2B_HOME_TOTAL_PENALTY,
        NBA_B2B_TRAVEL_PENALTY,
        calculate_nba_fair_line,
    )

    assert NBA_B2B_TRAVEL_PENALTY == 0.0
    assert NBA_B2B_HOME_TOTAL_PENALTY == 0.0
    assert NBA_B2B_AWAY_TOTAL_PENALTY == 0.0
    assert settings.nba_b2b_penalty == 1.5

    # Real cases with tz_delta >= 2: BOS @ GSW (tz=3) and MIN @ SAC (tz=2)
    for away_team, home_team in (
        ("Boston Celtics", "Golden State Warriors"),
        ("Minnesota Timberwolves", "Sacramento Kings"),
    ):
        home_rested = {"team": home_team, "off_metric": 115.0, "def_metric": 113.0, "net_metric": 2.0, "pace_or_tempo": 99.0, "rest_days": 2}
        away_rested = {"team": away_team, "off_metric": 115.0, "def_metric": 113.0, "net_metric": 2.0, "pace_or_tempo": 99.0, "rest_days": 2}
        away_b2b = {**away_rested, "rest_days": 0}
        home_b2b = {**home_rested, "rest_days": 0}

        res_rested = calculate_nba_fair_line(home_rested, away_rested, league_avg_rtg=113.0, league_avg_pace=99.0)
        res_away_b2b = calculate_nba_fair_line(home_rested, away_b2b, league_avg_rtg=113.0, league_avg_pace=99.0)
        res_home_b2b = calculate_nba_fair_line(home_b2b, away_rested, league_avg_rtg=113.0, league_avg_pace=99.0)
        res_both_b2b = calculate_nba_fair_line(home_b2b, away_b2b, league_avg_rtg=113.0, league_avg_pace=99.0)

        # Away B2B across >=2 TZ: spread shifts by exactly -1.5 (HCA + 1.5 B2B, NO +0.5 TZ), total unchanged
        assert res_away_b2b.travel_adjustment == 0.0
        assert res_away_b2b.rest_adjustment == 1.5
        assert round(res_away_b2b.fair_home_spread - res_rested.fair_home_spread, 2) == -1.5
        assert res_away_b2b.components["b2b_total_drag"] == 0.0
        assert res_away_b2b.fair_total == res_rested.fair_total

        # Home B2B: spread shifts by exactly +1.5, total unchanged
        assert res_home_b2b.travel_adjustment == 0.0
        assert res_home_b2b.rest_adjustment == -1.5
        assert round(res_home_b2b.fair_home_spread - res_rested.fair_home_spread, 2) == 1.5
        assert res_home_b2b.components["b2b_total_drag"] == 0.0
        assert res_home_b2b.fair_total == res_rested.fair_total

        # Both B2B: cancel on spread (0.0) and 0.0 drag on total
        assert res_both_b2b.rest_adjustment == 0.0
        assert res_both_b2b.travel_adjustment == 0.0
        assert res_both_b2b.components["b2b_total_drag"] == 0.0
        assert res_both_b2b.fair_total == res_rested.fair_total


def test_nhl_zero_b2b_travel_tz_penalty_preserves_b2b_rest() -> None:
    """NHL B2B travel TZ penalty is disabled (0.0) while preserving calibrated B2B rest penalties (0.24 / 0.12)."""
    from config.settings import settings
    from engine.fair_line import calculate_nhl_fair_line
    from ingestors.game_context import nhl_timezone_delta

    assert settings.nhl_b2b_travel_penalty == 0.0
    assert settings.nhl_b2b_penalty == 0.24
    assert settings.nhl_b2b_skater_only_penalty == 0.12

    # Real DB false-positive case: Calgary Flames @ New York Rangers (home-city TZ delta = 2, played at NJD night before)
    assert nhl_timezone_delta("Calgary Flames", "New York Rangers") == 2
    assert nhl_timezone_delta("New Jersey Devils", "New York Rangers") == 0
    home_rested = {"team": "New York Rangers", "off_metric": 3.05, "def_metric": 3.05, "net_metric": 0.0, "rest_days": 2}
    away_b2b_tz2 = {"team": "Calgary Flames", "off_metric": 3.05, "def_metric": 3.05, "net_metric": 0.0, "rest_days": 0}
    away_b2b_tz0 = {"team": "New Jersey Devils", "off_metric": 3.05, "def_metric": 3.05, "net_metric": 0.0, "rest_days": 0}

    res_tz2 = calculate_nhl_fair_line(home_rested, away_b2b_tz2, league_avg_goals=3.05)
    res_tz0 = calculate_nhl_fair_line(home_rested, away_b2b_tz0, league_avg_goals=3.05)
    res_b2b_confirmed_g = calculate_nhl_fair_line(
        home_rested,
        away_b2b_tz2,
        league_avg_goals=3.05,
        away_goalie={"goalie_name": "Starter", "is_confirmed": 1, "gsax_per_60": 0.0},
        away_team_starter_gsax=0.0,
    )

    assert res_tz2.travel_adjustment == 0.0
    assert res_tz2.rest_adjustment == 0.32  # 0.24 * 1.35 preserved
    assert res_tz2.expected_home_margin == res_tz0.expected_home_margin
    assert res_tz2.fair_home_spread == res_tz0.fair_home_spread
    assert res_b2b_confirmed_g.travel_adjustment == 0.0
    assert res_b2b_confirmed_g.rest_adjustment == 0.16  # 0.12 * 1.35 preserved


def test_nhl_puckline_flip_does_not_trigger_rlm_or_block_tier2(monkeypatch) -> None:
    """NHL puck line flips (-1.5 <-> +1.5) must NOT trigger RLM or block Tier 2; genuine same-line prob moves still work."""
    import engine.evaluator as evaluator_mod
    from engine.evaluator import evaluate_matchup
    from engine.fair_line import calculate_nhl_fair_line
    from engine.market_signals import evaluate_market_signals

    # 1. Real DB flip cases: +1.5 -> -1.5 (NSH@DET) and -1.5 -> +1.5 (TBL@FLA) must NOT trigger RLM
    flip_to_home_fav = [
        {"timestamp": "2026-11-28T10:00:00+00:00", "home_line": 1.5, "home_odds": -240, "away_line": -1.5, "away_odds": 195, "is_opening": 1},
        {"timestamp": "2026-11-28T19:47:00+00:00", "home_line": -1.5, "home_odds": 220, "away_line": 1.5, "away_odds": -270, "is_opening": 0},
    ]
    res_flip_home = evaluate_market_signals(
        "NHL",
        flip_to_home_fav,
        latest_split={"home_bets_pct": 25.0, "away_bets_pct": 75.0, "home_money_pct": 58.0, "away_money_pct": 42.0},
        bookmaker="consensus",
    )
    assert res_flip_home is not None
    assert res_flip_home.line_move == -3.0
    assert res_flip_home.prob_move_pct is None
    assert res_flip_home.rlm_detected is False
    assert res_flip_home.rlm_side is None

    flip_to_away_fav = [
        {"timestamp": "2026-11-28T10:00:00+00:00", "home_line": -1.5, "home_odds": 210, "away_line": 1.5, "away_odds": -260, "is_opening": 1},
        {"timestamp": "2026-11-28T19:47:00+00:00", "home_line": 1.5, "home_odds": -260, "away_line": -1.5, "away_odds": 210, "is_opening": 0},
    ]
    res_flip_away = evaluate_market_signals(
        "NHL",
        flip_to_away_fav,
        latest_split={"home_bets_pct": 72.0, "away_bets_pct": 28.0, "home_money_pct": 40.0, "away_money_pct": 60.0},
        bookmaker="consensus",
    )
    assert res_flip_away is not None
    assert res_flip_away.line_move == 3.0
    assert res_flip_away.prob_move_pct is None
    assert res_flip_away.rlm_detected is False
    assert res_flip_away.rlm_side is None

    # 2. Genuine same-line probability movement (>= 3.5% no-vig shift, M >= B) STILL triggers NHL RLM
    juice_snaps = [
        {"timestamp": "2026-11-28T10:00:00+00:00", "home_line": -1.5, "home_odds": 180, "away_line": 1.5, "away_odds": -220, "is_opening": 1},
        {"timestamp": "2026-11-28T16:00:00+00:00", "home_line": -1.5, "home_odds": 130, "away_line": 1.5, "away_odds": -155, "is_opening": 0},
    ]
    res_juice = evaluate_market_signals(
        "NHL",
        juice_snaps,
        latest_split={"home_bets_pct": 38.0, "away_bets_pct": 62.0, "home_money_pct": 45.0, "away_money_pct": 55.0},
        bookmaker="consensus",
    )
    assert res_juice is not None
    assert res_juice.rlm_detected is True and res_juice.rlm_side == "home"

    # 3. Evaluator Tier 2 (+1.5 edge >= 4.5%) MUST NOT be blocked by a puck line flip (line_move = +3.0, prob_move_pct = None)
    game = {
        "game_id": "nhl_flip_t2",
        "sport": "NHL",
        "home_team": "Florida Panthers",
        "away_team": "Tampa Bay Lightning",
        "commence_time": "2099-11-29T00:00:00+00:00",
    }
    fair_home_edge = calculate_nhl_fair_line(
        {"team": "Florida Panthers", "off_metric": 3.50, "def_metric": 2.75, "net_metric": 0.75, "rest_days": 2},
        {"team": "Tampa Bay Lightning", "off_metric": 2.85, "def_metric": 3.25, "net_metric": -0.40, "rest_days": 1},
        league_avg_goals=3.05,
    )
    mkt_flip_no_sharp = evaluate_market_signals(
        "NHL",
        flip_to_away_fav,
        latest_split={"home_bets_pct": 50.0, "away_bets_pct": 50.0, "home_money_pct": 50.0, "away_money_pct": 50.0},
        bookmaker="consensus",
    )
    assert mkt_flip_no_sharp is not None and mkt_flip_no_sharp.line_move == 3.0 and mkt_flip_no_sharp.prob_move_pct is None
    # Production NHL market-confirmation guard: a fair-only 1/3 puck line is SKIP regardless of the flip
    assert evaluate_matchup(game, fair_home_edge, mkt_flip_no_sharp) is None
    # Flip invariant (kept for when the NHL walk-forward lifts the guard): the flip itself never blocks Tier 2
    monkeypatch.setattr(evaluator_mod, "side_markets_allow_tier2_fair_only", lambda sport: True)
    sig_t2 = evaluate_matchup(game, fair_home_edge, mkt_flip_no_sharp)
    assert sig_t2 is not None
    assert sig_t2.side_key == "home"
    assert sig_t2.tier == 2
    assert sig_t2.stat_edge >= 4.5

    # Genuine adverse same-line probability shift (prob_move_pct <= -3.5% against home) STILL blocks Tier 2
    adverse_prob_snaps = [
        {"timestamp": "2026-11-28T10:00:00+00:00", "home_line": 1.5, "home_odds": -340, "away_line": -1.5, "away_odds": 265, "is_opening": 1},
        {"timestamp": "2026-11-28T19:00:00+00:00", "home_line": 1.5, "home_odds": -260, "away_line": -1.5, "away_odds": 210, "is_opening": 0},
    ]
    mkt_adverse_prob = evaluate_market_signals(
        "NHL",
        adverse_prob_snaps,
        latest_split={"home_bets_pct": 50.0, "away_bets_pct": 50.0, "home_money_pct": 50.0, "away_money_pct": 50.0},
        bookmaker="consensus",
    )
    assert mkt_adverse_prob is not None and mkt_adverse_prob.prob_move_pct is not None and mkt_adverse_prob.prob_move_pct <= -3.5
    assert evaluate_matchup(game, fair_home_edge, mkt_adverse_prob) is None


def test_nfl_odds_and_splits_preload_next_week_when_current_week_ending(tmp_path: Path, monkeypatch) -> None:
    """When NFL current_week has <=2 scheduled games left (e.g. MNF), odds & splits preload week+1 games with posted lines."""
    import ingestors.odds_api as odds_mod
    from ingestors.odds_api import fetch_action_network_live_schedule_and_odds
    from ingestors.splits_scraper import scrape_public_splits

    db_path = tmp_path / "nfl_next_week.db"
    init_db(db_path)

    wk12_payload = {
        "league": {"current_week": 12, "current_season_type": "reg"},
        "games": [
            {
                "id": 291007,
                "status": "scheduled",
                "start_time": "2099-12-01T01:15:00Z",
                "home_team_id": 1,
                "away_team_id": 2,
                "teams": [
                    {"id": 1, "full_name": "Tampa Bay Buccaneers", "abbr": "TB"},
                    {"id": 2, "full_name": "Carolina Panthers", "abbr": "CAR"},
                ],
                "markets": {
                    "15": {
                        "event": {
                            "spread": [
                                {"side": "home", "value": -3.0, "odds": -110, "bet_info": {"tickets": {"percent": 60}, "money": {"percent": 55}}},
                                {"side": "away", "value": 3.0, "odds": -110, "bet_info": {"tickets": {"percent": 40}, "money": {"percent": 45}}},
                            ],
                            "total": [
                                {"side": "over", "value": 44.5, "odds": -110},
                                {"side": "under", "value": 44.5, "odds": -110},
                            ],
                        }
                    }
                },
            }
        ],
    }

    wk13_payload = {
        "league": {"current_week": 13, "current_season_type": "reg"},
        "games": [
            {
                "id": 291021,
                "status": "scheduled",
                "start_time": "2099-12-08T01:15:00Z",
                "home_team_id": 10,
                "away_team_id": 11,
                "teams": [
                    {"id": 10, "full_name": "Seattle Seahawks", "abbr": "SEA"},
                    {"id": 11, "full_name": "Dallas Cowboys", "abbr": "DAL"},
                ],
                "markets": {
                    "15": {
                        "event": {
                            "spread": [
                                {"side": "home", "value": -6.5, "odds": -110, "bet_info": {"tickets": {"percent": 65}, "money": {"percent": 70}}},
                                {"side": "away", "value": 6.5, "odds": -110, "bet_info": {"tickets": {"percent": 35}, "money": {"percent": 30}}},
                            ],
                            "total": [
                                {"side": "over", "value": 51.5, "odds": -110},
                                {"side": "under", "value": 51.5, "odds": -110},
                            ],
                        }
                    }
                },
            },
            {
                "id": 291099,
                "status": "scheduled",
                "start_time": "2099-12-08T01:15:00Z",
                "home_team_id": 12,
                "away_team_id": 13,
                "teams": [
                    {"id": 12, "full_name": "New England Patriots", "abbr": "NE"},
                    {"id": 13, "full_name": "Buffalo Bills", "abbr": "BUF"},
                ],
                "markets": {},  # No posted lines yet -> must be skipped
            },
        ],
    }

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload
            self.status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    seen_urls: list[str] = []

    def _fake_get(url: str, **kwargs):
        seen_urls.append(url)
        return _FakeResp(wk13_payload if "week=13" in url else wk12_payload)

    monkeypatch.setattr(odds_mod.cffi_requests, "get", _fake_get)

    inserted = fetch_action_network_live_schedule_and_odds("NFL", db_path=db_path)
    assert inserted > 0
    assert len(seen_urls) == 2 and "week=13" in seen_urls[1]

    with db_session(db_path=db_path, read_only=True) as conn:
        gids = [r["game_id"] for r in conn.execute("SELECT game_id FROM games WHERE sport='NFL' ORDER BY game_id").fetchall()]
    assert gids == ["nfl_an_291007", "nfl_an_291021"]  # Week 12 MNF + Week 13 DAL@SEA; empty-market game skipped

    seen_urls.clear()
    stored_splits = scrape_public_splits("NFL", db_path=db_path)
    assert stored_splits == 2
    assert len(seen_urls) == 2 and "week=13" in seen_urls[1]


def test_quiniela_total_fgs_model_pmf_and_calibration() -> None:
    """Noviquiniela v2 must export calibrated total_fgs (0, 1, 2, 3, 4, 5+) defaults, discrete PMF, and expected_total_fgs."""
    import pytest
    from engine.quiniela import compute_nfl_quiniela_game, get_quiniela_model_meta, load_calibration_artifact

    load_calibration_artifact.cache_clear()
    game = compute_nfl_quiniela_game(
        game_id="nfl_fg_test_cin_cle",
        home_team="Cleveland Browns",
        away_team="Cincinnati Bengals",
        commence_time="2026-12-06T18:00:00+00:00",
        fair_home_spread=5.4,
        fair_total=46.1,
        fair_home_spread_1h=2.8,
        fair_total_1h=22.8,
        market_home_spread=5.5,
        market_total=45.5,
        is_indoor=False,
        weather_condition="Clear 10 mph",
    )
    fg_defaults = game["defaults"]["total_fgs"]
    fg_pmf = game["pmfs"]["fgs"]
    exp_fgs = game["params"]["expected_total_fgs"]

    assert len(fg_defaults) == 6
    assert sum(fg_defaults) == pytest.approx(100.0, abs=0.2)
    assert all(0.0 <= p <= 100.0 for p in fg_defaults)
    assert len(fg_pmf) == 13
    assert sum(fg_pmf) == pytest.approx(1.0, abs=1e-3)
    assert 1.5 <= exp_fgs <= 5.0

    # Calibration artifact must include walk-forward OOS validation for total_fgs
    meta = get_quiniela_model_meta()
    val_rep = meta.get("validation_report") or {}
    assert "total_fgs" in val_rep
    assert val_rep["total_fgs"]["n_oos"] >= 1000


def test_quiniela_recalibration_cmp_1h_zerobias_margin_anchor_and_fallback_hygiene() -> None:
    """Regression suite for the 5-part Noviquiniela recalibration:
    1) total_tds CMP MLE + sum_rz_td pruned;
    2) total_fgs CMP MLE + sum_rz_td pruned + Recent3Y window;
    3) total_points_1h zero-bias 0.495*mkt_total + key multipliers (no extra features);
    4) winning_margin sign mass anchored to mkt_home_win_prob (fixes HeavyFav drift);
    5) Fallback hygiene: 0.53*cur_spread for missing 1H spread & no wind double-count under fair_fallback.
    """
    import numpy as np
    import pytest
    from engine.quiniela import (
        _build_cmp_pmf,
        _has_high_wind,
        compute_nfl_quiniela_game,
        devig_moneyline_home_prob,
        load_calibration_artifact,
    )

    load_calibration_artifact.cache_clear()
    art = load_calibration_artifact()
    models = art["models"]

    # 1) total_tds: CMP nu > 1.0 and sum_rz_td pruned
    td_m = models["total_tds"]
    assert td_m["cmp_nu"] > 1.0
    assert "sum_rz_td" not in td_m["residual_ridge"]["feature_names"]

    # 2) total_fgs: CMP nu > 1.0, sum_rz_td pruned, Recent3Y window (2023-2025)
    fg_m = models["total_fgs"]
    assert fg_m["cmp_nu"] > 1.0
    assert "sum_rz_td" not in fg_m["residual_ridge"]["feature_names"]
    assert fg_m["train_window"] == "recent_3y"
    assert fg_m["train_seasons"] == [2023, 2024, 2025]
    assert fg_m["residual_ridge"]["bias"] >= 3.35

    # 3) total_points_1h: zero-bias 0.495 * mkt_total + total_multipliers, no extra features
    tp1h_m = models["total_points_1h"]
    assert tp1h_m["bias"] == 0.0
    assert tp1h_m["residual_ridge"]["bias"] == 0.0
    assert tp1h_m["residual_ridge"]["anchor_scale"] == 0.495
    assert tp1h_m["residual_ridge"]["feature_names"] == []
    assert len(tp1h_m["total_multipliers"]) == 66

    # 4) CMP PMF exact mean preservation & genuine underdispersion (Var < Mean when nu > 1)
    g_cmp, p_cmp = _build_cmp_pmf(mean_val=4.8, nu=1.25, max_k=15)
    mean_cmp = float(np.sum(g_cmp * p_cmp))
    var_cmp = float(np.sum(((g_cmp - mean_cmp) ** 2) * p_cmp))
    assert mean_cmp == pytest.approx(4.8, abs=1e-4)
    assert var_cmp < 4.8 - 0.5  # strictly underdispersed vs Poisson (var=4.8)

    # 5) winning_margin anchored to mkt_home_win_prob on HeavyFav (-450 / +340) + key numbers intact
    assert models["winning_margin"]["win_prob_anchored"] is True
    expected_hw = devig_moneyline_home_prob(-450, 340, 9.5)
    heavy_fav = compute_nfl_quiniela_game(
        game_id="nfl_recal_heavy_fav",
        home_team="Buffalo Bills",
        away_team="New York Jets",
        commence_time="2026-12-06T18:00:00+00:00",
        fair_home_spread=-9.0,
        fair_total=46.0,
        fair_home_spread_1h=-1.0,  # deliberately wrong to test 0.53*cur_spread fallback
        fair_total_1h=22.5,
        market_home_spread=-9.5,
        market_total=46.0,
        home_ml_odds=-450,
        away_ml_odds=340,
        is_indoor=False,
        weather_condition="Clear 6 mph",
    )
    m_min = heavy_fav["pmfs"]["margin_min"]
    m_pmf = np.asarray(heavy_fav["pmfs"]["margin"], dtype=np.float64)
    m_grid = np.arange(m_min, m_min + len(m_pmf))
    assert float(np.sum(m_pmf[m_grid > 0])) == pytest.approx(expected_hw, abs=2e-3)
    assert heavy_fav["params"]["home_win_prob_pct"] == pytest.approx(expected_hw * 100.0, abs=0.15)
    # Key-number spikes preserved within home-win side
    idx_p3 = int(np.where(m_grid == 3)[0][0])
    idx_p2 = int(np.where(m_grid == 2)[0][0])
    idx_p7 = int(np.where(m_grid == 7)[0][0])
    idx_p5 = int(np.where(m_grid == 5)[0][0])
    assert m_pmf[idx_p3] > m_pmf[idx_p2]
    assert m_pmf[idx_p7] > m_pmf[idx_p5]

    # 6) total_points_1h invariance to EPA/Pace/Dome/Wind (pure 0.495 * mkt_total, bias=0.0)
    heavy_fav_noisy = compute_nfl_quiniela_game(
        game_id="nfl_recal_heavy_fav",
        home_team="Buffalo Bills",
        away_team="New York Jets",
        commence_time="2026-12-06T18:00:00+00:00",
        fair_home_spread=-9.0,
        fair_total=46.0,
        fair_home_spread_1h=-1.0,
        fair_total_1h=22.5,
        market_home_spread=-9.5,
        market_total=46.0,
        home_ml_odds=-450,
        away_ml_odds=340,
        is_indoor=True,
        weather_condition="Rain · 25 mph",
        home_team_stats={"off_metric": 0.25, "def_metric": -0.20, "pace_or_tempo": 70.0},
        away_team_stats={"off_metric": 0.20, "def_metric": -0.15, "pace_or_tempo": 69.0},
    )
    assert heavy_fav["params"]["eff_total_1h"] == pytest.approx(round(46.0 * 0.495, 1), abs=0.05)
    assert heavy_fav_noisy["params"]["eff_total_1h"] == heavy_fav["params"]["eff_total_1h"]
    assert heavy_fav_noisy["pmfs"]["total_1h"] == heavy_fav["pmfs"]["total_1h"]

    # 7) Fallback hygiene: missing 1H spread derives 0.53 * cur_spread (NOT fair_home_spread_1h)
    assert heavy_fav["params"]["anchor_source"] == "market"
    assert heavy_fav["params"]["eff_home_spread_1h"] == round(-9.5 * 0.53, 2)

    # 8) Fallback hygiene: under fair_fallback (no market/opening total), wind_high is suppressed (no double-count)
    # while _has_high_wind itself remains untouched and active when market_total exists.
    assert _has_high_wind("Rain · 22 mph") == 1.0
    assert _has_high_wind("Clear 4 mph") == 0.0

    fb_windy = compute_nfl_quiniela_game(
        game_id="nfl_recal_fb_wind",
        home_team="Cleveland Browns",
        away_team="Cincinnati Bengals",
        commence_time="2026-12-06T18:00:00+00:00",
        fair_home_spread=4.0,
        fair_total=41.5,
        fair_home_spread_1h=2.1,
        fair_total_1h=20.5,
        is_indoor=False,
        weather_condition="Rain · 22 mph",
    )
    fb_calm = compute_nfl_quiniela_game(
        game_id="nfl_recal_fb_wind",
        home_team="Cleveland Browns",
        away_team="Cincinnati Bengals",
        commence_time="2026-12-06T18:00:00+00:00",
        fair_home_spread=4.0,
        fair_total=41.5,
        fair_home_spread_1h=2.1,
        fair_total_1h=20.5,
        is_indoor=False,
        weather_condition="Clear 4 mph",
    )
    assert fb_windy["params"]["anchor_source"] == "fair_fallback"
    assert fb_windy["params"]["expected_total_fgs"] == fb_calm["params"]["expected_total_fgs"]
    assert fb_windy["pmfs"]["fgs"] == fb_calm["pmfs"]["fgs"]

    # When market_total IS present, wind_high still applies to total_fgs normally
    mkt_windy = compute_nfl_quiniela_game(
        game_id="nfl_recal_mkt_wind",
        home_team="Cleveland Browns",
        away_team="Cincinnati Bengals",
        commence_time="2026-12-06T18:00:00+00:00",
        fair_home_spread=4.0,
        fair_total=41.5,
        fair_home_spread_1h=2.1,
        fair_total_1h=20.5,
        market_home_spread=4.0,
        market_total=44.5,
        is_indoor=False,
        weather_condition="Rain · 22 mph",
    )
    mkt_calm = compute_nfl_quiniela_game(
        game_id="nfl_recal_mkt_wind",
        home_team="Cleveland Browns",
        away_team="Cincinnati Bengals",
        commence_time="2026-12-06T18:00:00+00:00",
        fair_home_spread=4.0,
        fair_total=41.5,
        fair_home_spread_1h=2.1,
        fair_total_1h=20.5,
        market_home_spread=4.0,
        market_total=44.5,
        is_indoor=False,
        weather_condition="Clear 4 mph",
    )
    assert mkt_windy["params"]["anchor_source"] == "market"
    # Gate 2 promoted total_fgs = market_novig (no wind_high/td_drive_share), so expected FGs stay invariant to wind
    assert mkt_windy["params"]["expected_total_fgs"] == mkt_calm["params"]["expected_total_fgs"]
    assert mkt_windy["pmfs"]["fgs"] == mkt_calm["pmfs"]["fgs"]


def test_calibration_metrics_brier_logloss_ece_and_push_conditioning() -> None:
    import math
    from validation.calibration import compute_calibration_metrics

    # 1. Exact calibration check: 60% bin (5 predictions at 60%, 3 wins = 60%) & 52.5% bin (4 predictions at 52.5%, 2 wins = 50%)
    rows = (
        [{"cover_prob_pct": 60.0, "push_prob_pct": 0.0, "outcome": "win"}] * 3
        + [{"cover_prob_pct": 60.0, "push_prob_pct": 0.0, "outcome": "loss"}] * 2
        + [{"cover_prob_pct": 52.5, "push_prob_pct": 0.0, "outcome": "win"}] * 2
        + [{"cover_prob_pct": 52.5, "push_prob_pct": 0.0, "outcome": "loss"}] * 2
        + [{"cover_prob_pct": 58.0, "push_prob_pct": 0.0, "outcome": "push"}]  # excluded from binary scoring
    )
    res = compute_calibration_metrics(rows)
    assert res["n_decided"] == 9
    assert res["n_wins"] == 5
    assert res["n_losses"] == 4
    assert res["n_pushes"] == 1
    expected_brier = (3 * (0.4**2) + 2 * (0.6**2) + 2 * (0.475**2) + 2 * (0.525**2)) / 9.0
    assert abs(res["brier_score"] - round(expected_brier, 5)) < 1e-4
    expected_ll = -(3 * math.log(0.6) + 2 * math.log(0.4) + 2 * math.log(0.525) + 2 * math.log(0.475)) / 9.0
    assert abs(res["log_loss"] - round(expected_ll, 5)) < 1e-4

    b_50_55 = next(b for b in res["bins"] if b["label"] == "50-55%")
    b_60_65 = next(b for b in res["bins"] if b["label"] == "60-65%")
    assert b_50_55["n"] == 4 and abs(b_50_55["actual_rate_pct"] - 50.0) < 0.01
    assert b_60_65["n"] == 5 and abs(b_60_65["actual_rate_pct"] - 60.0) < 0.01 and abs(b_60_65["gap_pp"]) < 0.01
    # Only 50-55% has 2.5pp gap across 4/9 rows -> ECE = (4/9)*2.5% = 1.11 pp
    assert abs(res["ece_pp"] - round((4.0 / 9.0) * 2.5, 2)) < 0.05

    # 2. Push conditioning: p_cover = 51.0%, p_push = 15.0% -> p_eff = 51 / 85 = 60.0%
    push_rows = (
        [{"cover_prob_pct": 51.0, "push_prob_pct": 15.0, "outcome": "win"}] * 3
        + [{"cover_prob_pct": 51.0, "push_prob_pct": 15.0, "outcome": "loss"}] * 2
    )
    push_res = compute_calibration_metrics(push_rows)
    assert abs(push_res["pred_mean_pct"] - 60.0) < 0.05
    assert abs(push_res["actual_rate_pct"] - 60.0) < 0.05
    assert push_res["ece_pp"] == 0.0


def test_model_predictions_log_all_verdicts_and_grading(tmp_path: Path) -> None:
    from engine.evaluator import run_signal_evaluation
    from validation.calibration import log_active_model_predictions, summarize_live_predictions_calibration

    db_file = tmp_path / "cal_preds.db"
    init_db(db_path=db_file)
    t0 = datetime.now(timezone.utc)
    commence_future = t0 + timedelta(hours=6)
    commence_past = t0 - timedelta(hours=1)
    snap_open = (t0 - timedelta(hours=2)).isoformat()
    snap_curr = t0.isoformat()

    with db_session(db_path=db_file) as conn:
        # Team stats: KC strong vs NYJ weak (NFL), BOS vs DET (NBA), EDM vs SJS (NHL)
        for sp, team, off_m, def_m, pace in (
            ("NFL", "Kansas City Chiefs", 0.18, -0.10, 64.0),
            ("NFL", "New York Jets", -0.12, 0.08, 60.0),
            ("NBA", "Boston Celtics", 118.0, 110.0, 99.0),
            ("NBA", "Detroit Pistons", 112.0, 114.0, 99.0),
            ("NHL", "Edmonton Oilers", 3.45, 2.75, 62.0),
            ("NHL", "San Jose Sharks", 2.65, 3.35, 58.0),
        ):
            conn.execute(
                """
                INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, pace_or_tempo, rest_days, injury_flag, net_metric)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (sp, team, snap_curr, off_m, def_m, pace, 7 if sp == "NFL" else 2, round(off_m - def_m, 4)),
            )

        # Games: 1 NFL future (PICK spread, SKIP total, MAYBE/SKIP ML), 1 NBA future (MAYBE/SKIP), 1 NHL future, 1 already started
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, 'NFL', 'Kansas City Chiefs', 'New York Jets', ?, 'scheduled')",
            ("nfl_g1", commence_future.isoformat()),
        )
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, 'NBA', 'Boston Celtics', 'Detroit Pistons', ?, 'scheduled')",
            ("nba_g1", commence_future.isoformat()),
        )
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, 'NHL', 'Edmonton Oilers', 'San Jose Sharks', ?, 'scheduled')",
            ("nhl_g1", commence_future.isoformat()),
        )
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, 'NFL', 'Kansas City Chiefs', 'New York Jets', ?, 'scheduled')",
            ("nfl_started", commence_past.isoformat()),
        )

        # NFL spreads (opening -2.5, current -3.5 -> strong edge on KC -3.5 + RLM/Sharp -> PICK)
        conn.execute(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES (?, ?, 'pinnacle', 'spreads', -4.5, -108, 4.5, -112, 1, 0)",
            ("nfl_g1", snap_open),
        )
        conn.execute(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES (?, ?, 'pinnacle', 'spreads', -3.5, -110, 3.5, -110, 0, 0)",
            ("nfl_g1", snap_curr),
        )
        conn.execute(
            "INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct) VALUES (?, ?, 'action_network', 'spreads', 32.0, 68.0, 64.0, 36.0)",
            ("nfl_g1", snap_curr),
        )
        # NFL totals close to fair (~45.0) -> SKIP
        conn.execute(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES (?, ?, 'pinnacle', 'totals', 45.5, -110, 45.5, -110, 1, 0)",
            ("nfl_g1", snap_curr),
        )
        # NBA spreads: BOS fair ~ -9.43, market -5.0 => edge 4.43 >= 4.0 => MAYBE (no sharp/RLM splits)
        conn.execute(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES (?, ?, 'pinnacle', 'spreads', -5.0, -110, 5.0, -110, 1, 0)",
            ("nba_g1", snap_curr),
        )
        # NBA totals near fair (~223) => SKIP
        conn.execute(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES (?, ?, 'pinnacle', 'totals', 223.5, -110, 223.5, -110, 1, 0)",
            ("nba_g1", snap_curr),
        )
        # NHL moneyline & puck line
        conn.execute(
            "INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing) VALUES (?, ?, 'pinnacle', -145, 125, 1, 0)",
            ("nhl_g1", snap_curr),
        )
        conn.execute(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES (?, ?, 'pinnacle', 'spreads', -1.5, 165, 1.5, -195, 1, 0)",
            ("nhl_g1", snap_curr),
        )
        # Started game snapshot must NOT be logged pre-game
        conn.execute(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES (?, ?, 'pinnacle', 'spreads', -3.0, -110, 3.0, -110, 1, 0)",
            ("nfl_started", snap_open),
        )

    # Run evaluator + complete predictions logger
    run_signal_evaluation(send_alerts=False, db_path=db_file)
    logged_n = log_active_model_predictions(db_path=db_file, now=t0)
    assert logged_n >= 6

    with db_session(db_path=db_file, read_only=True) as conn:
        preds = [dict(r) for r in conn.execute("SELECT * FROM model_predictions_log ORDER BY id").fetchall()]
        sigs = [dict(r) for r in conn.execute("SELECT * FROM signals_log").fetchall()]

    verdicts_seen = {p["verdict"] for p in preds}
    assert "PICK" in verdicts_seen
    assert "MAYBE" in verdicts_seen
    assert "SKIP" in verdicts_seen
    assert all(p["game_id"] != "nfl_started" for p in preds)
    assert all(p["cover_prob_pct"] is not None and p["implied_prob_pct"] is not None and p["side_odds"] is not None and p["ev_pct"] is not None for p in preds)
    assert len(sigs) == 2  # Only Tier 1 PICK (nfl_g1) and Tier 2 MAYBE (nba_g1), NO SKIP pollution in signals_log

    # Re-running pre-game must deduplicate on (game_id, market)
    log_active_model_predictions(db_path=db_file, now=t0 + timedelta(minutes=15))
    with db_session(db_path=db_file, read_only=True) as conn:
        count_after = int(conn.execute("SELECT COUNT(*) FROM model_predictions_log").fetchone()[0])
    assert count_after == len(preds)

    # Mark games final + closing lines and grade via update_clv_records
    close_ts = (commence_future - timedelta(minutes=2)).isoformat()
    with db_session(db_path=db_file) as conn:
        conn.execute("UPDATE games SET status = 'final', home_score = 28, away_score = 17 WHERE game_id = 'nfl_g1'")
        conn.execute("UPDATE games SET status = 'final', home_score = 120, away_score = 105 WHERE game_id = 'nba_g1'")
        conn.execute("UPDATE games SET status = 'final', home_score = 4, away_score = 1 WHERE game_id = 'nhl_g1'")
        conn.execute(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES ('nfl_g1', ?, 'pinnacle', 'spreads', -4.0, -110, 4.0, -110, 0, 1)",
            (close_ts,),
        )
        conn.execute(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES ('nfl_g1', ?, 'pinnacle', 'totals', 45.0, -110, 45.0, -110, 0, 1)",
            (close_ts,),
        )
        conn.execute(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES ('nba_g1', ?, 'pinnacle', 'spreads', -8.5, -110, 8.5, -110, 0, 1)",
            (close_ts,),
        )
        conn.execute(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES ('nba_g1', ?, 'pinnacle', 'totals', 224.0, -110, 224.0, -110, 0, 1)",
            (close_ts,),
        )
        conn.execute(
            "INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing) VALUES ('nhl_g1', ?, 'pinnacle', -160, 140, 0, 1)",
            (close_ts,),
        )

    post_dt = commence_future + timedelta(hours=4)
    update_clv_records(db_path=db_file, now=post_dt)

    summary = summarize_live_predictions_calibration(db_path=db_file)
    assert summary["total_logged"] == len(preds)
    assert summary["graded_count"] == len(preds)
    assert summary["by_verdict"]["PICK"]["n_decided"] >= 1
    assert summary["by_verdict"]["SKIP"]["n_decided"] >= 1

    with db_session(db_path=db_file, read_only=True) as conn:
        nfl_sp = dict(conn.execute("SELECT * FROM model_predictions_log WHERE game_id='nfl_g1' AND market='spreads'").fetchone())
    assert nfl_sp["outcome"] == "win"  # 28 - 17 = 11, 11 + (-3.5) = +7.5 > 0
    assert nfl_sp["closing_line"] == -4.0
    assert nfl_sp["clv_points"] == 0.5  # -3.5 - (-4.0)

    # API endpoint check
    client = TestClient(create_app(db_path=db_file))
    resp = client.get("/api/validation/calibration")
    assert resp.status_code == 200
    body = resp.json()
    assert body["graded_count"] == len(preds)
    assert "by_verdict" in body and "by_sport" in body and "by_market" in body


def test_entrega_a_cdf_monotonicity_nhl_pmf_plumbing_and_raw_inputs(tmp_path: Path, monkeypatch) -> None:
    """
    Entrega A + B invariants (with NFL=0.65, NBA=0.65, NHL=0.60 active across backend & Calc. MX):
      1. Active OPENING_PRIOR_WEIGHT_BY_SPORT == {'NFL': 0.65, 'NBA': 0.65, 'NHL': 0.60} synced 1:1 with frontend lineModel.ts (Calc. MX / Nuestra lectura).
      2. 3/3 confluence with ev_pct <= 0 degrades to MAYBE (conf=62 > 58), never SKIP.
      3. Exact Student-t CDF is monotonic in edge, matches 2.06 pt NFL breakeven at active default w=0.65, and handles integer pushes.
      4. _nhl_lambdas_from_spread_total reads OPENING_PRIOR_WEIGHT_BY_SPORT['NHL'] (0.60) and Option A PMF inversion.
      5. NHL Puck Line parity between /api/signals/active and evaluator uses LIVE ML (not opening) + cross-tab ML consistency.
      6. model_predictions_log persists raw_inputs_json, and fine_ece_pp / compute_block_bootstrap_delta behave accurately.
    """
    import json
    import re
    from pathlib import Path as _Path
    from engine.evaluator import evaluate_matchup
    from engine.fair_line import calculate_nhl_fair_line
    from engine.market_signals import evaluate_market_signals
    from engine.probability import (
        OPENING_PRIOR_WEIGHT,
        OPENING_PRIOR_WEIGHT_BY_SPORT,
        _nhl_lambdas_from_spread_total,
        compute_signal_verdict,
        invert_nhl_reg_sum_for_total,
        nhl_total_over_prob_exact,
        no_vig_implied_probs,
        simulate_spread_probability,
        simulate_total_probability,
    )
    from validation.calibration import (
        compute_block_bootstrap_delta,
        compute_calibration_metrics,
        log_active_model_predictions,
    )

    # 1. Production weights active (Entrega B) and synced 1:1 with frontend Calc. MX
    assert OPENING_PRIOR_WEIGHT == 0.15
    assert OPENING_PRIOR_WEIGHT_BY_SPORT == {"NFL": 0.65, "NBA": 0.65, "NHL": 0.60}
    panel_src = (_Path(__file__).resolve().parents[1] / "frontend" / "src" / "utils" / "lineModel.ts").read_text(encoding="utf-8")
    m_fe = re.search(
        r"OPENING_PRIOR_WEIGHT_BY_SPORT:\s*Record<Sport,\s*number>\s*=\s*\{([^}]+)\}",
        panel_src,
    )
    assert m_fe is not None
    fe_priors = {k: float(v) for k, v in re.findall(r"(NFL|NBA|NHL)\s*:\s*([0-9.]+)", m_fe.group(1))}
    assert fe_priors == OPENING_PRIOR_WEIGHT_BY_SPORT

    # 2. Monotonicity 3/3 -> MAYBE (never SKIP) when ev_pct <= 0.0
    v_3_neg = compute_signal_verdict(
        "NFL",
        side_fair_line=-5.0,
        side_market_line=-3.5,
        side_odds=-125.0,
        tier=1,
        fair_edge_ok=True,
        injury_shock=False,
        recommended_side_injured=False,
        rlm_detected=True,
        sharp_money_detected=True,
        opening_side_line=-3.5,
    )
    v_2_neg = compute_signal_verdict(
        "NFL",
        side_fair_line=-5.0,
        side_market_line=-3.5,
        side_odds=-125.0,
        tier=1,
        fair_edge_ok=True,
        injury_shock=False,
        recommended_side_injured=False,
        rlm_detected=False,
        sharp_money_detected=True,
        opening_side_line=-3.5,
    )
    assert v_3_neg.ev_pct <= 0.0
    assert v_3_neg.verdict == "MAYBE"
    assert v_2_neg.verdict == "MAYBE"
    assert v_3_neg.confidence_score == 62 > v_2_neg.confidence_score == 58
    assert v_3_neg.kelly_units == 0.0

    # 3. Exact Student-t CDF: monotonic in edge, exact 2.06 pt NFL breakeven using active default w=0.65 @ -110, integer pushes
    evs = [
        simulate_spread_probability("NFL", -3.5 - d, -3.5, -110.0, opening_side_line=-3.5)[3]
        for d in (1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.05, 2.06, 2.07, 2.1, 2.2)
    ]
    assert all(evs[i] < evs[i + 1] for i in range(len(evs) - 1))
    assert evs[6] < 0.0 <= evs[7] < evs[8]  # 2.05 (-0.02%) < 0 <= 2.06 (0.00%) < 2.07 (+0.03%)

    sp_cov, sp_push, _, sp_ev_pos, _ = simulate_spread_probability("NFL", -6.0, -3.0, -110.0, opening_side_line=-3.0)
    _, _, _, tot_ev1, _ = simulate_total_probability("NBA", 224.0, 222.0, "over", -110.0, opening_total=222.0)
    _, tot_push, _, tot_ev2, _ = simulate_total_probability("NBA", 224.5, 222.0, "over", -110.0, opening_total=222.0)
    assert 2.5 <= sp_push <= 5.0 and 0.0 < sp_cov < 90.0 and sp_ev_pos > 0.0
    assert 1.5 <= tot_push <= 4.0 and tot_ev2 > tot_ev1

    # 4. _nhl_lambdas_from_spread_total reads OPENING_PRIOR_WEIGHT_BY_SPORT['NHL'] (0.60) + Option A PMF inversion
    rs_55_50 = invert_nhl_reg_sum_for_total(5.5, 50.0, share_h=0.5)
    rs_55_53 = invert_nhl_reg_sum_for_total(5.5, 53.3, share_h=0.5)
    assert abs(rs_55_50 - 5.467) < 0.02
    assert rs_55_53 > rs_55_50
    assert abs(nhl_total_over_prob_exact(rs_55_53, 0.5, 5.5) * 100.0 - 53.3) < 0.05

    lh_60, la_60 = _nhl_lambdas_from_spread_total(0.0, 6.4, opening_total=5.5, lambda_home=3.2, lambda_away=2.85, opening_total_over_prob=50.0)
    with monkeypatch.context() as mp:
        mp.setitem(OPENING_PRIOR_WEIGHT_BY_SPORT, "NHL", 0.15)
        lh_15, la_15 = _nhl_lambdas_from_spread_total(0.0, 6.4, opening_total=5.5, lambda_home=3.2, lambda_away=2.85, opening_total_over_prob=50.0)
    assert (lh_60 + la_60) < (lh_15 + la_15) - 0.15

    # 5. Live ML anchoring parity for NHL Puck Line & evaluator + cross-tab ML consistency + raw_inputs_json
    db_file = tmp_path / "entrega_a_nhl.db"
    init_db(db_path=db_file)
    # Seed pre-existing migration check on model_predictions_log without raw_inputs_json
    t0 = datetime.now(timezone.utc)
    open_iso = (t0 - timedelta(hours=6)).isoformat()
    curr_iso = t0.isoformat()
    future_iso = (t0 + timedelta(hours=5)).isoformat()

    with db_session(db_path=db_file) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, is_indoor) VALUES ('nhl_ent_a', 'NHL', 'Colorado Avalanche', 'Chicago Blackhawks', ?, 'scheduled', 1)",
            (future_iso,),
        )
        conn.executemany(
            "INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, pace_or_tempo, rest_days, injury_flag, net_metric) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)",
            [
                ("NHL", "Colorado Avalanche", curr_iso, 3.60, 2.65, 60.0, 2, 0.95),
                ("NHL", "Chicago Blackhawks", curr_iso, 2.55, 3.45, 58.0, 1, -0.90),
            ],
        )
        # Opening ML was -120/+100, LIVE ML moved heavily to -200/+170
        conn.executemany(
            "INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing) VALUES ('nhl_ent_a', ?, 'pinnacle', ?, ?, ?, 0)",
            [
                (open_iso, -120, 100, 1),
                (curr_iso, -200, 170, 0),
            ],
        )
        conn.executemany(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES ('nhl_ent_a', ?, 'pinnacle', ?, ?, ?, ?, ?, ?, 0)",
            [
                (open_iso, "spreads", -1.5, 195, 1.5, -235, 1),
                (curr_iso, "spreads", -1.5, 125, 1.5, -145, 0),
                (open_iso, "totals", 6.0, -110, 6.0, -110, 1),
                (curr_iso, "totals", 6.5, -115, 6.5, -105, 0),
            ],
        )

    client = TestClient(create_app(db_path=db_file))
    sig_ml = client.get("/api/signals/active?sport=NHL&market=moneyline").json()["signals"][0]
    sig_sp = client.get("/api/signals/active?sport=NHL&market=spreads").json()["signals"][0]
    sig_tot = client.get("/api/signals/active?sport=NHL&market=totals").json()["signals"][0]

    # Public API schema stays compact (no raw_inputs leaked in /api/signals/active)
    assert "raw_inputs" not in sig_sp
    # Informative moneyline block matches 1:1 across ML, Puck Line, and Totals tabs
    assert sig_sp["moneyline"]["home_win_prob_pct"] == sig_ml["moneyline"]["home_win_prob_pct"]
    assert sig_tot["moneyline"]["home_win_prob_pct"] == sig_ml["moneyline"]["home_win_prob_pct"]
    # Puck Line used LIVE ML (-200/+170 -> ~64.3% home prob) instead of opening (-120/+100 -> ~52.3%)
    with db_session(db_path=db_file, read_only=True) as conn:
        h_row = dict(conn.execute("SELECT * FROM team_stats WHERE team='Colorado Avalanche'").fetchone())
        a_row = dict(conn.execute("SELECT * FROM team_stats WHERE team='Chicago Blackhawks'").fetchone())
        pl_snaps = [dict(r) for r in conn.execute("SELECT * FROM odds_snapshots WHERE game_id='nhl_ent_a' AND market='spreads' ORDER BY timestamp").fetchall()]
    fair_nhl = calculate_nhl_fair_line(h_row, a_row)
    mkt_pl = evaluate_market_signals("NHL", pl_snaps, latest_split=None, bookmaker="pinnacle")
    assert mkt_pl is not None
    cov_live_only, _, _, _, _ = simulate_spread_probability(
        "NHL",
        fair_nhl.fair_home_spread,
        -1.5,
        125.0,
        fair_total=fair_nhl.fair_total,
        lambda_side=fair_nhl.components["lambda_home"],
        lambda_opp=fair_nhl.components["lambda_away"],
        opening_side_ml_prob=no_vig_implied_probs(-200, 170)[0],
    )
    home_side_api = next(s for s in sig_sp["sides"] if s["key"] == "home")
    assert home_side_api["cover_prob_pct"] == cov_live_only

    # Evaluator parity: calling evaluate_matchup with live ML prob matches API side_key & stat_edge when active
    ev_sig = evaluate_matchup(
        {
            "game_id": "nhl_ent_a",
            "sport": "NHL",
            "home_team": "Colorado Avalanche",
            "away_team": "Chicago Blackhawks",
            "commence_time": future_iso,
        },
        fair_nhl,
        mkt_pl,
        market_type="spreads",
        current_home_ml_prob=no_vig_implied_probs(-200, 170)[0],
    )
    if ev_sig is not None:
        assert ev_sig.side_key == sig_sp["side_key"]
        assert abs(ev_sig.stat_edge - sig_sp["stat_edge"]) <= 0.1

    # Persist model_predictions_log and verify raw_inputs_json schema & fields
    logged = log_active_model_predictions(db_path=db_file, now=t0)
    assert logged == 3
    with db_session(db_path=db_file, read_only=True) as conn:
        pl_pred = dict(conn.execute("SELECT * FROM model_predictions_log WHERE game_id='nhl_ent_a' AND market='spreads'").fetchone())
    assert pl_pred["raw_inputs_json"] is not None
    raw_in = json.loads(pl_pred["raw_inputs_json"])
    assert raw_in["prior_weight_used"] == 0.60
    assert raw_in["raw_lambda_home"] is not None and raw_in["raw_lambda_away"] is not None
    assert abs(raw_in["market_home_ml_prob"] - no_vig_implied_probs(-200, 170)[0]) < 0.05
    assert abs(raw_in["no_vig_over_prob"] - no_vig_implied_probs(-115, -105)[0]) < 0.05

    # Idempotent init_db migration: adding raw_inputs_json to an older table preserves rows
    legacy_db = tmp_path / "legacy_preds.db"
    init_db(db_path=legacy_db)
    with db_session(db_path=legacy_db) as conn:
        conn.execute("DROP TABLE model_predictions_log")
        conn.execute(
            """
            CREATE TABLE model_predictions_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                game_id TEXT NOT NULL, sport TEXT NOT NULL, market TEXT NOT NULL,
                timestamp TEXT NOT NULL, verdict TEXT NOT NULL, tier INTEGER NOT NULL DEFAULT 0,
                confluence_score INTEGER NOT NULL DEFAULT 0, recommended_side TEXT NOT NULL,
                side_key TEXT NOT NULL, fair_line REAL NOT NULL, market_line REAL NOT NULL,
                opening_line REAL, stat_edge REAL NOT NULL, cover_prob_pct REAL NOT NULL,
                push_prob_pct REAL NOT NULL DEFAULT 0.0, implied_prob_pct REAL NOT NULL,
                no_vig_prob_pct REAL, side_odds REAL NOT NULL, ev_pct REAL NOT NULL,
                rlm_detected INTEGER NOT NULL DEFAULT 0, sharp_money_detected INTEGER NOT NULL DEFAULT 0,
                injury_shock INTEGER NOT NULL DEFAULT 0, bookmaker TEXT NOT NULL,
                closing_line REAL, clv_points REAL, outcome TEXT, graded_at TEXT,
                UNIQUE(game_id, market)
            )
            """
        )
    init_db(db_path=legacy_db)
    with db_session(db_path=legacy_db, read_only=True) as conn:
        cols_after = {r[1] for r in conn.execute("PRAGMA table_info(model_predictions_log)").fetchall()}
    assert "raw_inputs_json" in cols_after

    # 6. fine_ece_pp (8 fine_bins 0-35%..65%+) and compute_block_bootstrap_delta
    base_recs = (
        [{"cover_prob_pct": 33.0, "push_prob_pct": 0.0, "outcome": "loss", "block_key": f"b{i // 2}"} for i in range(40)]
        + [{"cover_prob_pct": 65.0, "push_prob_pct": 0.0, "outcome": "win", "block_key": f"b{20 + i // 2}"} for i in range(40)]
    )
    cand_recs = (
        [{"cover_prob_pct": 20.0, "push_prob_pct": 0.0, "outcome": "loss", "block_key": f"b{i // 2}"} for i in range(40)]
        + [{"cover_prob_pct": 75.0, "push_prob_pct": 0.0, "outcome": "win", "block_key": f"b{20 + i // 2}"} for i in range(40)]
    )
    cm = compute_calibration_metrics(base_recs)
    assert cm["fine_ece_pp"] is not None and len(cm["fine_bins"]) == 8
    assert cm["fine_bins"][0]["label"] == "0-35%" and cm["fine_bins"][0]["n"] == 40
    boot = compute_block_bootstrap_delta(base_recs, cand_recs, n_boot=500, seed=7)
    assert boot["n_blocks"] == 40 and boot["delta_log_loss"] < 0 and boot["p_log_loss_worse"] == 0.0


def test_extract_recent_games_nfl_nba_nhl() -> None:
    """Verify L10 extractors for NFL, NBA, and NHL enforce limit, dedup, and home/away scores."""
    from ingestors.stats_nba import extract_nba_recent_games_from_gamelog
    from ingestors.stats_nfl import extract_nfl_recent_games
    from ingestors.stats_nhl import extract_nhl_recent_games

    # 1. NFL (12 games -> capped to 10 most recent per team)
    nfl_rows = [
        {
            "game_id": f"2026_{i:02d}_KC_BUF",
            "week": i,
            "gameday": f"2026-10-{i:02d}",
            "home_team": "KC" if i % 2 == 0 else "BUF",
            "away_team": "BUF" if i % 2 == 0 else "KC",
            "home_score": 24 + (i % 5),
            "away_score": 20,
        }
        for i in range(1, 13)
    ]
    nfl_recs = extract_nfl_recent_games(pd.DataFrame(nfl_rows), limit=10)
    kc_recs = [r for r in nfl_recs if r["team"] == "Kansas City Chiefs"]
    assert len(kc_recs) == 10
    assert kc_recs[0]["game_date"] == "2026-10-12"
    assert kc_recs[-1]["game_date"] == "2026-10-03"
    assert kc_recs[0]["is_home"] == 1 and kc_recs[0]["team_score"] == 26 and kc_recs[0]["opp_score"] == 20

    # 2. NBA gamelog (11 rows + duplicate date -> 10 unique most recent)
    nba_rows = [
        {
            "TEAM_NAME": "Los Angeles Lakers",
            "GAME_DATE": f"2026-11-{i:02d}",
            "MATCHUP": "LAL vs. BOS" if i % 2 == 1 else "LAL @ DEN",
            "PTS": 110 + i,
            "PLUS_MINUS": 5 if i % 2 == 1 else -4,
        }
        for i in range(1, 12)
    ]
    nba_rows.append(dict(nba_rows[-1]))
    nba_recs = extract_nba_recent_games_from_gamelog(pd.DataFrame(nba_rows), limit=10)
    assert len(nba_recs) == 10
    assert nba_recs[0]["game_date"] == "2026-11-11"
    assert nba_recs[0]["opponent"] == "Boston Celtics"
    assert nba_recs[0]["team_score"] == 121 and nba_recs[0]["opp_score"] == 116 and nba_recs[0]["is_home"] == 1

    # 3. NHL matchups (12 games -> 10 per team)
    nhl_matchups = [
        {
            "game_date": f"2026-11-{i:02d}",
            "home_team": "Toronto Maple Leafs",
            "away_team": "Montreal Canadiens",
            "home_goals": 4,
            "away_goals": 2,
            "weight": 1.0,
        }
        for i in range(1, 13)
    ]
    nhl_recs = extract_nhl_recent_games(nhl_matchups, limit=10)
    tor_recs = [r for r in nhl_recs if r["team"] == "Toronto Maple Leafs"]
    mtl_recs = [r for r in nhl_recs if r["team"] == "Montreal Canadiens"]
    assert len(tor_recs) == 10 and len(mtl_recs) == 10
    assert mtl_recs[0]["is_home"] == 0 and mtl_recs[0]["team_score"] == 2 and mtl_recs[0]["opp_score"] == 4


def test_active_signals_includes_recent_games_l10(tmp_path: Path) -> None:
    """Verify /api/signals/active returns chronological L10 recent games with compact abbrs."""
    db_file = tmp_path / "l10_api.db"
    seed_demo_data(db_path=db_file)
    now_iso = datetime.now(timezone.utc).isoformat()
    with db_session(db_path=db_file) as conn:
        future_game = conn.execute(
            "SELECT sport, home_team, away_team FROM games WHERE status = 'scheduled' AND sport = 'NBA' LIMIT 1"
        ).fetchone()
        assert future_game is not None
        h_team = str(future_game["home_team"])
        a_team = str(future_game["away_team"])
        conn.execute("DELETE FROM team_recent_games WHERE sport = 'NBA'")
        rows = []
        for day_idx in range(1, 13):
            gd = f"2026-11-{day_idx:02d}"
            rows.append(("NBA", h_team, gd, "Boston Celtics", day_idx % 2, 112 + day_idx, 105, now_iso))
            rows.append(("NBA", a_team, gd, "Denver Nuggets", 1 - (day_idx % 2), 108, 110 + (day_idx % 3), now_iso))
        conn.executemany(
            """
            INSERT INTO team_recent_games (
                sport, team, game_date, opponent, is_home, team_score, opp_score, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    client = TestClient(create_app(db_path=db_file))
    resp = client.get("/api/signals/active?sport=NBA&market=spreads")
    assert resp.status_code == 200
    sigs = resp.json().get("signals") or []
    assert len(sigs) >= 1
    first = next((s for s in sigs if s["home_team"] == h_team and s["away_team"] == a_team), None)
    assert first is not None
    assert len(first["home_recent_games"]) == 10
    assert len(first["away_recent_games"]) == 10
    # Oldest -> newest chronological order for charts (11-03 .. 11-12)
    assert first["home_recent_games"][0]["d"] == "11-03"
    assert first["home_recent_games"][-1]["d"] == "11-12"
    assert first["home_recent_games"][0]["opp"] == "BOS"
    assert first["away_recent_games"][0]["opp"] == "DEN"


def test_nba_gp_exposure_symmetry_and_stale_out_questionable() -> None:
    """
    NBA P0 fixes:
      1. Multi-week regulars (age=16d, GP=16/22) retain proportional Season+L10 exposure instead of zeroing at 7d,
         and remain invariant when ESPN renews the injury note timestamp (report_age_days -> 0.2d).
      2. Low-GP players on [0.25, 0.50) follow a single smooth linear ramp with zero double-discounting.
      3. Daily-refreshed notes for players who already missed games (15-18/22 GP) scale symmetrically by gp_ratio.
      4. Stale status="Out" overridden when shortComment upgrades to "questionable" (even if past recap mentions
         "out for" or "was ruled out"), while "questionable but is not expected to play" still evaluates as OUT (1.0x).
    """
    import pytest
    from datetime import date
    from ingestors.injuries import estimate_nba_injury_impact

    usage = {
        "cameronboozer": {"min": 30.9, "pts": 16.6, "plus_minus": 0.0, "gp": 16.0, "gmsc": 14.21},
        "jeramigrant": {"min": 22.3, "pts": 10.6, "plus_minus": 0.0, "gp": 15.0, "gmsc": 7.61},
        "ggjackson": {"min": 15.0, "pts": 6.7, "plus_minus": 0.0, "gp": 12.0, "gmsc": 4.07},
        "scottypippen": {"min": 16.0, "pts": 6.4, "plus_minus": 0.0, "gp": 5.0, "gmsc": 4.48},
        "subcutoffguard": {"min": 16.0, "pts": 6.4, "plus_minus": 0.0, "gp": 3.0, "gmsc": 4.48},  # 3/22 = 13.6% < 15%
        "damianlillard": {"min": 29.9, "pts": 20.9, "plus_minus": 0.0, "gp": 18.0, "gmsc": 14.93},
        "robertwilliams": {"min": 16.6, "pts": 6.5, "plus_minus": 0.0, "gp": 16.0, "gmsc": 8.15},
        "cadecunningham": {"min": 34.8, "pts": 24.2, "plus_minus": 0.0, "gp": 15.0, "gmsc": 19.83},
        "lowgpwing": {"min": 30.0, "pts": 18.0, "plus_minus": 0.0, "gp": 8.0, "gmsc": 12.857},  # raw = 1.50, 8/22 = 0.364
        "midgpwinga": {"min": 30.0, "pts": 18.0, "plus_minus": 0.0, "gp": 10.8, "gmsc": 12.857},  # 0.491
        "midgpwingb": {"min": 30.0, "pts": 18.0, "plus_minus": 0.0, "gp": 11.2, "gmsc": 12.857},  # 0.509
    }

    # 1. Multi-week absences at day 16 still baked into 65-73% of Season rating must NOT zero out
    boozer = estimate_nba_injury_impact(
        "Cameron Boozer", "Out", usage, is_recent=False,
        short_comment="Boozer (ankle) will be re-evaluated in four weeks.",
        report_age_days=16.0, league_games_played=22.0,
    )
    boozer_renewed = estimate_nba_injury_impact(
        "Cameron Boozer", "Out", usage, is_recent=True,
        short_comment="Boozer (ankle) will be re-evaluated in two more weeks.",
        report_age_days=0.2, league_games_played=22.0,
    )
    grant = estimate_nba_injury_impact(
        "Jerami Grant", "Out", usage, is_recent=False,
        short_comment="Grant (calf) will be out at least two weeks.",
        report_age_days=16.0, league_games_played=22.0,
    )
    gg = estimate_nba_injury_impact(
        "GG Jackson II", "Out", usage, is_recent=False,
        short_comment="Jackson (foot) remains out for several weeks.",
        report_age_days=22.0, league_games_played=22.0,
    )
    gg_renewed = estimate_nba_injury_impact(
        "GG Jackson II", "Out", usage, is_recent=True,
        short_comment="Jackson (foot) remains out and will be re-evaluated in two weeks.",
        report_age_days=0.2, league_games_played=22.0,
    )
    pippen = estimate_nba_injury_impact(
        "Scotty Pippen Jr.", "Out", usage, is_recent=False,
        short_comment="Pippen (back) is out indefinitely.",
        report_age_days=18.0, league_games_played=22.0,
    )
    sub_cutoff = estimate_nba_injury_impact(
        "Subcutoff Guard", "Out", usage, is_recent=False,
        short_comment="Guard (back) is out indefinitely.",
        report_age_days=18.0, league_games_played=22.0,
    )
    assert boozer == pytest.approx(1.23, abs=0.04)
    assert boozer_renewed == boozer  # Renewing ESPN note timestamp never inflates impact
    assert grant == pytest.approx(0.43, abs=0.04)
    assert gg == pytest.approx(0.10, abs=0.02)
    assert gg_renewed == gg  # Renewing ESPN note timestamp never inflates impact
    assert pippen == pytest.approx(0.02, abs=0.02)  # 5/22 = 22.7% >= 15% -> tiny residual exposure
    assert sub_cutoff == 0.0  # 3/22 = 13.6% < 15% -> already priced in

    # Forgotten stale report >= 45d still zeroes out
    assert estimate_nba_injury_impact(
        "Cameron Boozer", "Out", usage, is_recent=False,
        short_comment="Boozer (ankle) will be re-evaluated in four weeks.",
        report_age_days=45.0, league_games_played=22.0,
    ) == 0.0

    # 2. Single smooth ramp on [0.15, 0.50) with ZERO double-discounting or discontinuity at 0.50
    low_gp = estimate_nba_injury_impact(
        "Lowgp Wing", "Out", usage, is_recent=True,
        short_comment="Wing (ankle) won't play Saturday.",
        report_age_days=0.2, league_games_played=22.0,
    )
    expected_low_gp = round(1.50 * ((8.0 / 22.0 - 0.15) / 0.70), 2)  # 0.46 (single [0.15, 0.85] ramp)
    assert low_gp == pytest.approx(expected_low_gp, abs=0.02)
    mid_below = estimate_nba_injury_impact(
        "Midgp Winga", "Out", usage, is_recent=True,
        short_comment="Winga (ankle) won't play Saturday.",
        report_age_days=0.2, league_games_played=22.0,
    )
    mid_above = estimate_nba_injury_impact(
        "Midgp Wingb", "Out", usage, is_recent=True,
        short_comment="Wingb (ankle) won't play Saturday.",
        report_age_days=0.2, league_games_played=22.0,
    )
    assert 0.0 < (mid_above - mid_below) < 0.08  # Smooth across 0.50 boundary

    # 3. Symmetric gp_ratio discount on fresh daily-refreshed notes (18/22 & 15/22 GP)
    lillard = estimate_nba_injury_impact(
        "Damian Lillard", "Out", usage, is_recent=True,
        short_comment="Lillard (calf) has been ruled out for Saturday's game against Memphis.",
        report_age_days=0.2, league_games_played=22.0,
    )
    cade = estimate_nba_injury_impact(
        "Cade Cunningham", "Out", usage, is_recent=True,
        short_comment="Cunningham (knee) won't play Wednesday against Memphis.",
        report_age_days=0.2, league_games_played=22.0,
    )
    raw_lillard = (29.9 / 36.0) * (0.14 * 14.93)
    raw_cade = (34.8 / 36.0) * (0.14 * 19.83)
    assert lillard < raw_lillard - 0.12  # ~1.60 vs raw 1.74
    assert cade < raw_cade - 0.65  # ~1.99 vs raw 2.68

    # 4. Stale ESPN status="Out" overridden when shortComment says "questionable" (0.42x),
    #    including when a past-tense recap mentions "out for" or "was ruled out" BEFORE "questionable",
    #    while "questionable but is not expected to play" / "unlikely to play" still counts as OUT (1.0x).
    sat_et = date(2026, 12, 5)
    rob_q = estimate_nba_injury_impact(
        "Robert Williams III", "Out", usage, is_recent=True,
        short_comment="Williams (illness) is listed as questionable for Saturday's game against the Grizzlies.",
        today_et=sat_et, report_age_days=0.2, league_games_played=22.0,
    )
    rob_q_after_past_out_for = estimate_nba_injury_impact(
        "Robert Williams III", "Out", usage, is_recent=True,
        short_comment="Williams (illness), who was out for Tuesday's game, is listed as questionable for Saturday's game.",
        today_et=sat_et, report_age_days=0.2, league_games_played=22.0,
    )
    rob_q_leading_out_for = estimate_nba_injury_impact(
        "Robert Williams III", "Out", usage, is_recent=True,
        short_comment="Out for the last two games with an illness, Williams is questionable for Saturday's game.",
        today_et=sat_et, report_age_days=0.2, league_games_played=22.0,
    )
    rob_q_not_expected = estimate_nba_injury_impact(
        "Robert Williams III", "Day-To-Day", usage, is_recent=True,
        short_comment="Williams (illness) is listed as questionable for Saturday's game, but is not expected to play.",
        today_et=sat_et, report_age_days=0.2, league_games_played=22.0,
    )
    rob_q_unlikely = estimate_nba_injury_impact(
        "Robert Williams III", "Out", usage, is_recent=True,
        short_comment="Williams (illness) is questionable and unlikely to play Saturday.",
        today_et=sat_et, report_age_days=0.2, league_games_played=22.0,
    )
    rob_now_out_for = estimate_nba_injury_impact(
        "Robert Williams III", "Out", usage, is_recent=True,
        short_comment="Williams (illness) was questionable earlier, but is now out for Saturday's game.",
        today_et=sat_et, report_age_days=0.2, league_games_played=22.0,
    )
    rob_out = estimate_nba_injury_impact(
        "Robert Williams III", "Out", usage, is_recent=True,
        short_comment="Williams (illness) was questionable but has now been ruled out for Saturday's game.",
        today_et=sat_et, report_age_days=0.2, league_games_played=22.0,
    )
    assert rob_q == pytest.approx(0.17, abs=0.03)
    assert rob_q_after_past_out_for == rob_q
    assert rob_q_leading_out_for == rob_q
    assert rob_out == pytest.approx(0.40, abs=0.03)
    assert rob_q_not_expected == rob_out
    assert rob_q_unlikely == rob_out
    assert rob_now_out_for == rob_out
    assert rob_out > rob_q * 2.0

    # 5. Early-season fallback (league_games_played=None) keeps calendar-age 7d ongoing guardrail
    assert estimate_nba_injury_impact(
        "Cameron Boozer", "Out", usage, is_recent=False,
        short_comment="Boozer (ankle) will be re-evaluated in four weeks.",
        report_age_days=7.5, league_games_played=None,
    ) == 0.0


def test_espn_nba_cloud_fallback_l10_recency_blend(monkeypatch) -> None:
    """Cloud ESPN NBA fallback blends OOS-calibrated 25% L10 recency when >=5 recent games exist (0 extra HTTP calls)."""
    import pytest
    import ingestors.stats_nba as stats_mod
    from ingestors.stats_nba import ESPN_FALLBACK_L10_WEIGHT, _fetch_espn_nba_team_stats

    assert ESPN_FALLBACK_L10_WEIGHT == pytest.approx(0.25)

    off_keys = [
        "avgPoints", "avgFieldGoalsAttempted", "avgFreeThrowsAttempted",
        "avgOffensiveRebounds", "avgTurnovers",
        "avgThreePointFieldGoalsMade", "avgThreePointFieldGoalsAttempted",
    ]
    # Both teams have identical full-season 100-pace stats: Off=116.0, Def=108.0, Net=+8.0 (neutral 36% 3PT)
    tm_totals = ["116.0", "90.0", "20.0", "10.0", "11.2", "12.6", "35.0"]
    opp_totals = ["108.0", "90.0", "20.0", "10.0", "11.2", "12.6", "35.0"]
    payload = {
        "categories": [{"name": "offensive", "names": off_keys}],
        "teams": [
            {
                "team": {"displayName": "Memphis Grizzlies"},
                "categories": [
                    {"name": "offensive", "totals": tm_totals},
                    {"name": "offensive", "totals": opp_totals},
                ],
            },
            {
                "team": {"displayName": "Boston Celtics"},
                "categories": [
                    {"name": "offensive", "totals": tm_totals},
                    {"name": "offensive", "totals": opp_totals},
                ],
            },
        ],
    }

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return payload

    monkeypatch.setattr(stats_mod.cffi_requests, "get", lambda *a, **kw: _FakeResp())

    # Memphis has 10 recent games averaging 96 PF / 104 PA (L10 Net = -8.0 at 100 pace)
    # Boston has only 3 recent games (< 5 min threshold -> stays pure season +8.0)
    recent_games = [
        {"team": "Memphis Grizzlies", "game_date": f"2026-11-{10 + i:02d}", "team_score": 96, "opp_score": 104}
        for i in range(10)
    ] + [
        {"team": "Boston Celtics", "game_date": f"2026-11-{20 + i:02d}", "team_score": 96, "opp_score": 104}
        for i in range(3)
    ]

    recs_base = {r["team"]: r for r in _fetch_espn_nba_team_stats()}
    recs_l10 = {r["team"]: r for r in _fetch_espn_nba_team_stats(recent_games=recent_games)}

    assert recs_base["Memphis Grizzlies"]["net_metric"] == pytest.approx(8.0, abs=0.05)
    # 0.75 * (+8.0) + 0.25 * (-8.0) = +4.0; Off = 0.75*116 + 0.25*96 = 111.0; Def = 0.75*108 + 0.25*104 = 107.0
    mem = recs_l10["Memphis Grizzlies"]
    assert mem["off_metric"] == pytest.approx(111.0, abs=0.05)
    assert mem["def_metric"] == pytest.approx(107.0, abs=0.05)
    assert mem["net_metric"] == pytest.approx(4.0, abs=0.05)
    assert mem["net_metric"] == pytest.approx(mem["off_metric"] - mem["def_metric"], abs=0.02)

    # Boston (<5 recent games) remains pure full-season (+8.0)
    assert recs_l10["Boston Celtics"]["net_metric"] == pytest.approx(8.0, abs=0.05)


def test_nba_mem_at_por_regression_skips_spread_and_ml(monkeypatch) -> None:
    """
    End-to-end regression for Dec 5, 2026 MEM @ POR (nba_an_309989):
    With gp-based injury exposure, stale-Out questionable override, and 25% L10 cloud fallback,
    the false-positive MEM +3.5 Spread and MEM +146 Moneyline signals both drop to SKIP.
    """
    import pytest

    import ingestors.stats_nba as stats_mod
    from config.settings import settings
    from engine.evaluator import evaluate_matchup, evaluate_moneyline_matchup
    from engine.fair_line import calculate_nba_fair_line
    from engine.market_signals import evaluate_market_signals, evaluate_moneyline_market_signals
    from engine.probability import (
        compute_moneyline_ev,
        compute_moneyline_verdict,
        compute_signal_verdict,
        simulate_joint_scores,
    )
    from ingestors.injuries import parse_espn_injuries
    from ingestors.stats_nba import _fetch_espn_nba_team_stats

    ref_now = datetime(2026, 12, 5, 16, 0, tzinfo=timezone.utc)

    # 1. Real Dec 5 ESPN byathlete usage (team-scoped GP: MEM 23, POR 22; league p90 = 22) + real injury notes.
    usage: dict[str, dict] = {
        f"leagueplayer{i}": {"min": 24.0, "pts": 11.0, "plus_minus": 0.0, "gp": 22.0, "gmsc": 9.0} for i in range(60)
    }
    usage.update(
        {
            "memroster": {"min": 30.0, "pts": 15.0, "plus_minus": 0.0, "gp": 23.0, "gmsc": 12.0, "team": "Memphis Grizzlies"},
            "porroster": {"min": 30.0, "pts": 15.0, "plus_minus": 0.0, "gp": 22.0, "gmsc": 12.0, "team": "Portland Trail Blazers"},
            "cameronboozer": {"min": 30.9, "pts": 16.6, "plus_minus": 0.0, "gp": 16.0, "gmsc": 14.21, "team": "Memphis Grizzlies"},
            "jeramigrant": {"min": 22.3, "pts": 10.6, "plus_minus": 0.0, "gp": 15.0, "gmsc": 7.61, "team": "Memphis Grizzlies"},
            "ggjackson": {"min": 15.0, "pts": 6.7, "plus_minus": 0.0, "gp": 12.0, "gmsc": 4.07, "team": "Memphis Grizzlies"},
            "scottypippen": {"min": 16.0, "pts": 6.4, "plus_minus": 0.0, "gp": 5.0, "gmsc": 4.48, "team": "Memphis Grizzlies"},
            "damianlillard": {"min": 29.9, "pts": 20.9, "plus_minus": 0.0, "gp": 18.0, "gmsc": 14.93, "team": "Portland Trail Blazers"},
            "robertwilliams": {"min": 16.6, "pts": 6.5, "plus_minus": 0.0, "gp": 16.0, "gmsc": 8.15, "team": "Portland Trail Blazers"},
            "jrueholiday": {"min": 28.0, "pts": 13.8, "plus_minus": 0.0, "gp": 22.0, "gmsc": 11.38, "team": "Portland Trail Blazers"},
            "yanghansen": {"min": 8.4, "pts": 2.9, "plus_minus": 0.0, "gp": 11.0, "gmsc": 2.21, "team": "Portland Trail Blazers"},
            "vitkrejci": {"min": 10.3, "pts": 2.7, "plus_minus": 0.0, "gp": 7.0, "gmsc": 1.86, "team": "Portland Trail Blazers"},
        }
    )

    def _inj(status: str, date: str, comment: str, name: str, pos: str) -> dict:
        return {
            "status": status,
            "date": date,
            "shortComment": comment,
            "details": {"type": "Injury"},
            "athlete": {"displayName": name, "position": {"abbreviation": pos}},
        }

    inj_payload = {
        "injuries": [
            {
                "displayName": "Portland Trail Blazers",
                "injuries": [
                    _inj("Out", "2026-12-05T01:11Z", "Hansen (ankle) is out for Saturday's game against the Grizzlies.", "Yang Hansen", "C"),
                    _inj("Out", "2026-12-05T01:10Z", "Williams (illness) is listed as questionable for Saturday's game against the Grizzlies.", "Robert Williams III", "C"),
                    _inj("Day-To-Day", "2026-12-05T01:09Z", "Holiday is questionable for Saturday's game against the Grizzlies due to left shoulder soreness.", "Jrue Holiday", "G"),
                    _inj("Out", "2026-12-05T01:06Z", "Lillard (calf) has been ruled out for Saturday's game against Memphis.", "Damian Lillard", "G"),
                    _inj("Out", "2026-11-11T19:56Z", "Krejci underwent surgery on his fractured left ankle Wednesday and will be re-evaluated in eight weeks, Brett Siegel of ClutchPoints.com reports.", "Vit Krejci", "G"),
                    _inj("Out", "2026-08-24T20:23Z", "Sharpe suffered a torn meniscus in his knee and is expected to miss six months, per Shams Charania of ESPN.", "Shaedon Sharpe", "G"),
                ],
            },
            {
                "displayName": "Memphis Grizzlies",
                "injuries": [
                    _inj("Out", "2026-11-24T23:04Z", "Pippen (back) is out for Wednesday's game against the Clippers.", "Scotty Pippen Jr.", "G"),
                    _inj("Out", "2026-11-23T23:07Z", "Boozer (ankle) will be re-evaluated in four weeks, Brett Siegel of ClutchPoints.com reports.", "Cameron Boozer", "F"),
                    _inj("Out", "2026-11-23T04:04Z", "Grant was diagnosed with a grade 1 left calf strain and will be re-evaluated in two weeks.", "Jerami Grant", "F"),
                    _inj("Out", "2026-11-17T23:18Z", "Jackson underwent a procedure Wednesday to repair a broken fifth metatarsal in his left foot. He is expected to recover fully and will be re-evaluated in approximately three months.", "GG Jackson", "F"),
                    _inj("Out", "2026-11-07T17:24Z", "Saunders signed a two-way contract with the Grizzlies on Saturday, Shams Charania of ESPN reports.", "Richie Saunders", "G"),
                ],
            },
        ]
    }
    # Real ESPN gamelog presence in each team's last-10 games (team_recent_games window on Dec 5)
    l10_presence = {
        "Memphis Grizzlies|cameronboozer": (3, 10),
        "Memphis Grizzlies|jeramigrant": (3, 10),
        "Memphis Grizzlies|ggjackson": (0, 10),
        "Portland Trail Blazers|damianlillard": (6, 10),
        "Portland Trail Blazers|robertwilliams": (6, 10),
        "Portland Trail Blazers|yanghansen": (4, 10),
        "Portland Trail Blazers|vitkrejci": (0, 10),
    }
    recs, team_sum = parse_espn_injuries("NBA", inj_payload, usage_lookup=usage, now=ref_now, nba_l10_presence=l10_presence)
    impacts = {r["player_name"]: r["impact_points"] for r in recs}
    por_inj = team_sum["Portland Trail Blazers"]["impact_points"]
    mem_inj = team_sum["Memphis Grizzlies"]["impact_points"]
    assert "Scotty Pippen Jr." not in impacts  # Stale Wednesday past-game note (>=3d old) -> 0.0
    assert impacts["Jrue Holiday"] == pytest.approx(0.52, abs=0.01)  # 22/22 GP questionable: full 0.42x, no phantom miss
    assert impacts["Damian Lillard"] == pytest.approx(1.50, abs=0.02)  # 18/22 GP, played 6 of last 10 (0.75/0.25, ramp 0.15)
    assert impacts["Cameron Boozer"] == pytest.approx(1.13, abs=0.02)  # 16/23 GP, played 3 of last 10 (0.75/0.25, ramp 0.15)
    assert mem_inj == pytest.approx(1.62, abs=0.03)
    assert por_inj == pytest.approx(2.27, abs=0.03)

    # 2. Cloud ESPN byteam fallback (POR +5.79, MEM +4.16 season) + actual Dec 5 L10 scores
    off_keys = [
        "avgPoints", "avgFieldGoalsAttempted", "avgFreeThrowsAttempted",
        "avgOffensiveRebounds", "avgTurnovers",
        "avgThreePointFieldGoalsMade", "avgThreePointFieldGoalsAttempted",
    ]
    byteam_payload = {
        "categories": [{"name": "offensive", "names": off_keys}],
        "teams": [
            {
                "team": {"displayName": "Portland Trail Blazers"},
                "categories": [
                    {"name": "offensive", "totals": ["116.36", "91.5", "20.0", "10.0", "11.41", "12.6", "35.0"]},
                    {"name": "offensive", "totals": ["110.47", "91.5", "20.0", "10.0", "11.41", "12.6", "35.0"]},
                ],
            },
            {
                "team": {"displayName": "Memphis Grizzlies"},
                "categories": [
                    {"name": "offensive", "totals": ["115.12", "90.0", "20.0", "10.0", "11.37", "12.6", "35.0"]},
                    {"name": "offensive", "totals": ["110.95", "90.0", "20.0", "10.0", "11.37", "12.6", "35.0"]},
                ],
            },
        ],
    }

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return byteam_payload

    monkeypatch.setattr(stats_mod.cffi_requests, "get", lambda *a, **kw: _FakeResp())

    por_l10 = [(117, 108), (112, 102), (105, 112), (96, 97), (128, 111), (116, 111), (116, 94), (112, 109), (104, 113), (118, 109)]
    mem_l10 = [(136, 120), (124, 121), (126, 98), (95, 104), (117, 111), (115, 97), (114, 109), (95, 103), (97, 103), (89, 97)]
    recent_games = [
        {"team": "Portland Trail Blazers", "game_date": f"2026-11-{15 + i:02d}", "team_score": pf, "opp_score": pa}
        for i, (pf, pa) in enumerate(por_l10)
    ] + [
        {"team": "Memphis Grizzlies", "game_date": f"2026-11-{15 + i:02d}", "team_score": pf, "opp_score": pa}
        for i, (pf, pa) in enumerate(mem_l10)
    ]

    stats_by_team = {r["team"]: r for r in _fetch_espn_nba_team_stats(recent_games=recent_games)}
    por_stats = {**stats_by_team["Portland Trail Blazers"], "rest_days": 1}
    mem_stats = {**stats_by_team["Memphis Grizzlies"], "rest_days": 2}

    fair = calculate_nba_fair_line(por_stats, mem_stats, home_injury_impact=por_inj, away_injury_impact=mem_inj)
    # Market: POR -4.5 -> -3.5 (-110) and ML POR -225/+187 -> -175/+146 (real Dec 5 RLM toward Memphis)
    game = {
        "game_id": "nba_an_309989",
        "sport": "NBA",
        "home_team": "Portland Trail Blazers",
        "away_team": "Memphis Grizzlies",
        "commence_time": "2026-12-06T03:00:00+00:00",
    }
    spread_snaps = [
        {"timestamp": "2026-12-04T05:10:00+00:00", "home_line": -4.5, "home_odds": -115.0, "away_line": 4.5, "away_odds": -105.0, "is_opening": 1, "bookmaker": "consensus"},
        {"timestamp": "2026-12-05T15:50:00+00:00", "home_line": -3.5, "home_odds": -110.0, "away_line": 3.5, "away_odds": -110.0, "is_opening": 0, "bookmaker": "consensus"},
    ]
    spread_split = {
        "timestamp": "2026-12-05T15:50:00+00:00",
        "home_bets_pct": 62.0,
        "away_bets_pct": 38.0,
        "home_money_pct": 54.0,
        "away_money_pct": 46.0,
    }
    spread_mkt = evaluate_market_signals(sport="NBA", snapshots=spread_snaps, latest_split=spread_split, bookmaker="consensus")
    assert spread_mkt is not None
    assert spread_mkt.rlm_detected and spread_mkt.rlm_side == "away"

    mem_stat_edge = 3.5 + fair.fair_home_spread  # away fair = -fair_home_spread; edge = +3.5 - away_fair
    assert mem_stat_edge < settings.nba_edge_threshold
    assert evaluate_matchup(game, fair, spread_mkt) is None  # No Spread signal logged

    def _spread_verdict(fair_line_obj):
        """Same pillars as /api/signals/active: fair_line (edge >= threshold) + RLM (+ sharp); 2/3 w/o opposition -> tier 1/2."""
        edge = 3.5 + fair_line_obj.fair_home_spread
        fair_ok = edge >= settings.nba_edge_threshold
        score = int(fair_ok) + 1  # RLM toward Memphis confirmed above; no sharp-money split edge
        tier = 1 if score == 3 else ((1 if fair_ok else 2) if score == 2 else 0)
        return compute_signal_verdict(
            sport="NBA",
            side_fair_line=-fair_line_obj.fair_home_spread,
            side_market_line=3.5,
            side_odds=-110.0,
            tier=tier,
            injury_shock=False,
            recommended_side_injured=bool(team_sum["Memphis Grizzlies"]["injury_flag"]),
            rlm_detected=True,
            sharp_money_detected=False,
            fair_edge_ok=fair_ok,
            opening_side_line=3.5,
        )

    sp_metrics = _spread_verdict(fair)
    assert sp_metrics.verdict == "SKIP"

    # Counterfactual (non-tautological): pre-fix injury drag (POR 2.91 / MEM 0.00) on the same ratings -> PICK
    fair_prefix = calculate_nba_fair_line(por_stats, mem_stats, home_injury_impact=2.91, away_injury_impact=0.0)
    assert 3.5 + fair_prefix.fair_home_spread >= settings.nba_edge_threshold
    assert _spread_verdict(fair_prefix).verdict == "PICK"

    ml_snaps = [
        {"timestamp": "2026-12-04T05:10:00+00:00", "home_line": 66.52, "home_odds": -225.0, "away_line": 33.48, "away_odds": 187.0, "is_opening": 1, "bookmaker": "consensus"},
        {"timestamp": "2026-12-05T15:50:00+00:00", "home_line": 60.87, "home_odds": -175.0, "away_line": 39.13, "away_odds": 146.0, "is_opening": 0, "bookmaker": "consensus"},
    ]
    ml_mkt = evaluate_moneyline_market_signals(sport="NBA", ml_snapshots=ml_snaps, latest_split=spread_split, bookmaker="consensus")
    assert ml_mkt is not None
    assert evaluate_moneyline_matchup(game, fair, ml_mkt, ml_snaps, spread_market=spread_mkt) is None  # No ML signal logged

    _, _, joint = simulate_joint_scores(
        sport="NBA",
        fair_home_spread=fair.fair_home_spread,
        fair_total=fair.fair_total,
        opening_home_spread=-3.5,
        opening_total=224.5,
    )
    ml_ev = compute_moneyline_ev(joint.away_win_prob_pct, 146.0)
    ml_edge_pp = round(joint.away_win_prob_pct - 39.13, 1)
    assert ml_ev is not None and ml_ev < 2.0
    assert ml_edge_pp < settings.ml_edge_prob_threshold
    ml_rlm_away = bool(ml_mkt.rlm_detected and ml_mkt.rlm_side == "away")
    assert ml_rlm_away
    ml_fair_ok = ml_edge_pp >= settings.ml_edge_prob_threshold and ml_ev > 0.0
    ml_metrics = compute_moneyline_verdict(
        win_prob_pct=joint.away_win_prob_pct,
        side_odds=146.0,
        tier=1 if (ml_fair_ok and ml_rlm_away) else 0,  # /api/signals/active: score 2 -> tier 1, score 1 -> 0
        fair_edge_ok=ml_fair_ok,
        injury_shock=False,
        recommended_side_injured=bool(team_sum["Memphis Grizzlies"]["injury_flag"]),
        rlm_detected=ml_rlm_away,
        sharp_money_detected=False,
    )
    assert ml_metrics.verdict == "SKIP"

    # Counterfactual ML (pre-fix injury drag): fair pillar + RLM -> 2/3 tier 1 -> PICK
    _, _, joint_pre = simulate_joint_scores(
        sport="NBA",
        fair_home_spread=fair_prefix.fair_home_spread,
        fair_total=fair_prefix.fair_total,
        opening_home_spread=-3.5,
        opening_total=224.5,
    )
    pre_ev = compute_moneyline_ev(joint_pre.away_win_prob_pct, 146.0)
    pre_fair_ok = round(joint_pre.away_win_prob_pct - 39.13, 1) >= settings.ml_edge_prob_threshold and (pre_ev or 0.0) > 0.0
    assert pre_fair_ok
    ml_pre = compute_moneyline_verdict(
        win_prob_pct=joint_pre.away_win_prob_pct,
        side_odds=146.0,
        tier=1,
        fair_edge_ok=True,
        injury_shock=False,
        recommended_side_injured=bool(team_sum["Memphis Grizzlies"]["injury_flag"]),
        rlm_detected=True,
        sharp_money_detected=False,
    )
    assert ml_pre.verdict == "PICK"



























def test_active_signals_recent_games_include_first_half_scores(tmp_path: Path) -> None:
    """L10 recent games carry team-oriented exact 1H scores (pf1/pa1) from final `games` rows."""
    db_file = tmp_path / "l10_1h_api.db"
    seed_demo_data(db_path=db_file)
    now_iso = datetime.now(timezone.utc).isoformat()
    with db_session(db_path=db_file) as conn:
        future_game = conn.execute(
            "SELECT home_team, away_team FROM games WHERE status = 'scheduled' AND sport = 'NBA' LIMIT 1"
        ).fetchone()
        assert future_game is not None
        h_team = str(future_game["home_team"])
        a_team = str(future_game["away_team"])
        opp = "Boston Celtics" if "Celtics" not in (h_team + a_team) else "Denver Nuggets"
        conn.execute("DELETE FROM team_recent_games WHERE sport = 'NBA'")
        conn.executemany(
            """
            INSERT INTO team_recent_games (
                sport, team, game_date, opponent, is_home, team_score, opp_score, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                # Home game: 1H stored 60-52 in `games` (home perspective)
                ("NBA", h_team, "2026-11-01", opp, 1, 118, 110, now_iso),
                # Road game whose UTC commence_time rolls to the next calendar day
                ("NBA", h_team, "2026-11-03", opp, 0, 101, 109, now_iso),
                # No 1H data available -> pf1/pa1 omitted
                ("NBA", h_team, "2026-11-05", opp, 1, 99, 97, now_iso),
            ],
        )
        conn.executemany(
            """
            INSERT INTO games (
                game_id, sport, home_team, away_team, commence_time, status,
                home_score, away_score, home_score_1h, away_score_1h
            ) VALUES (?, 'NBA', ?, ?, ?, 'final', ?, ?, ?, ?)
            """,
            [
                ("l10_1h_a", h_team, opp, "2026-11-01T23:30:00Z", 118, 110, 60, 52),
                ("l10_1h_b", opp, h_team, "2026-11-04T02:00:00Z", 109, 101, 57, 49),
                ("l10_1h_c", h_team, opp, "2026-11-06T00:00:00Z", 99, 97, None, None),
            ],
        )

    client = TestClient(create_app(db_path=db_file))
    resp = client.get("/api/signals/active?sport=NBA&market=spreads")
    assert resp.status_code == 200
    sigs = resp.json().get("signals") or []
    first = next((s for s in sigs if s["home_team"] == h_team and s["away_team"] == a_team), None)
    assert first is not None
    games = first["home_recent_games"]
    assert [g["d"] for g in games] == ["11-01", "11-03", "11-05"]
    assert (games[0]["pf1"], games[0]["pa1"]) == (60, 52)
    # Road game: team-oriented (away 1H score first), matched across UTC day rollover
    assert (games[1]["pf1"], games[1]["pa1"]) == (49, 57)
    assert "pf1" not in games[2] and "pa1" not in games[2]


def test_quiniela_nested_walk_forward_selection_is_causal_and_reports_market_ci() -> None:
    """Quiniela evaluation hygiene: the feature set scored on season S must be chosen only from
    seasons < S, baselines/CIs must be paired, and the live artifact report must keep nested fields."""
    import json

    import numpy as np

    from scripts.train_quiniela_models import (
        DEFAULT_EVAL_REPORT_OUT,
        apply_selection,
        class_prior,
        nested_feature_selection,
        paired_logloss_comparison,
        pooled_feature_selection,
    )

    good = np.array([0.9, 0.1])
    bad = np.array([0.1, 0.9])
    seasons = np.array([2020] * 4 + [2021] * 4 + [2022] * 4)
    y = np.zeros(len(seasons), dtype=np.int64)
    # Set A is right in 2020 only; set B is right in 2021 and 2022.
    preds = {
        "A": np.vstack([good if s == 2020 else bad for s in seasons]),
        "B": np.vstack([bad if s == 2020 else good for s in seasons]),
    }
    chosen = nested_feature_selection(y, seasons, preds, [2021, 2022])
    # 2021 can only see 2020 -> A (even though B wins 2021 itself); 2022 sees 2020+2021 (tie -> first key A)
    assert chosen[2021] == "A"
    # Pooled (legacy) selection peeks at the test seasons and picks B
    assert pooled_feature_selection(y, seasons, preds, [2021, 2022]) == "B"

    # Changing season-S predictions must never change the choice for S
    preds_mod = {k: v.copy() for k, v in preds.items()}
    preds_mod["A"][seasons == 2021] = good
    assert nested_feature_selection(y, seasons, preds_mod, [2021])[2021] == chosen[2021]

    # A season with no earlier fold cannot be selected causally
    try:
        nested_feature_selection(y, seasons, preds, [2020])
        raise AssertionError("expected ValueError")
    except ValueError:
        pass

    stacked = apply_selection(seasons, preds, {2021: "A", 2022: "B"})
    assert stacked.shape == (8, 2)
    assert np.allclose(stacked[:4], bad) and np.allclose(stacked[4:], good)

    prior = class_prior([0, 0, 1], 3)
    assert abs(prior.sum() - 1.0) < 1e-12 and prior[2] > 0.0  # Laplace keeps unseen classes > 0

    same = paired_logloss_comparison(y, preds["B"], preds["B"], "a", "b")
    assert same["delta"] == 0.0 and not same["significant"]
    better = paired_logloss_comparison(y[seasons > 2020], preds["B"][seasons > 2020], preds["A"][seasons > 2020], "b", "a")
    assert better["delta"] < 0.0 and better["significant"] and better["ci95"][1] < 0.0

    # Committed nested evaluation report: 1,424 OOS games, market CIs and anchoring ablation present
    report = json.loads(DEFAULT_EVAL_REPORT_OUT.read_text(encoding="utf-8"))
    assert report["evaluation"] == "nested_walk_forward"
    assert report["oos_test_games"] == 1424
    vr = report["validation_report"]
    for q in ("winning_margin", "ht_ft", "total_tds", "total_points", "total_points_1h", "first_score", "highest_quarter", "total_fgs"):
        row = vr[q]
        assert row["n_oos"] == 1424
        assert len(row["logloss_ci95_vs_market"]) == 2
        assert row["logloss_ci95_vs_market"][0] <= row["logloss_delta_vs_market"] <= row["logloss_ci95_vs_market"][1]
        assert set(row["by_season"]) == {"2021", "2022", "2023", "2024", "2025"}
        # Nested selection can never beat the optimistic pooled-selection score
        assert row["logloss_v2"] >= row["logloss_v2_pooled_selection"] - 1e-4
    abl = vr["winning_margin"]["anchor_ablation"]
    assert {"logloss_anchored", "logloss_unanchored", "delta", "ci95", "significant"} <= set(abl)


def test_quiniela_production_models_market_simplified() -> None:
    """Production Quiniela models are pinned (not pooled-selected) and market-simplified:
    winning_margin = market_novig_key_nums (no EPA/SR) and total_points = market_gaussian
    (mu = mkt_total, no bias, no key-total multipliers), both backed by nested paired CIs."""
    import json

    import numpy as np
    import pytest

    from engine.quiniela import compute_nfl_quiniela_game, load_calibration_artifact
    from scripts.train_quiniela_models import (
        DEFAULT_EVAL_REPORT_OUT,
        PRODUCTION_FEATURE_SETS,
        TP_MARKET_VARIANTS,
        QuestionEval,
    )

    assert PRODUCTION_FEATURE_SETS["winning_margin"] == "market_novig_key_nums"
    assert PRODUCTION_FEATURE_SETS["total_points"] == "market_gaussian"
    assert TP_MARKET_VARIANTS["market_gaussian"] == (False, False)

    load_calibration_artifact.cache_clear()
    art = load_calibration_artifact()
    wm = art["models"]["winning_margin"]
    assert wm["residual_ridge"]["feature_names"] == [] and wm["residual_ridge"]["w"] == []
    assert wm["residual_ridge"]["anchor_name"] == "mkt_home_margin"
    assert wm["residual_ridge"]["anchor_scale"] == 1.0
    assert abs(wm["residual_ridge"]["bias"]) < 0.25
    assert wm["win_prob_anchored"] is True and len(wm["abs_margin_multipliers"]) == 46
    assert 12.0 < wm["sigma_margin"] < 13.5

    tp = art["models"]["total_points"]
    assert tp["bias"] == 0.0 and tp["residual_ridge"]["bias"] == 0.0
    assert tp["residual_ridge"]["feature_names"] == []
    assert "total_multipliers" not in tp and tp["key_multipliers"] is False
    assert 12.5 < tp["sigma"] < 13.8

    # Report: production names match the artifact and are not worse than the previous models (paired CI)
    for vr in (art["validation_report"], json.loads(DEFAULT_EVAL_REPORT_OUT.read_text(encoding="utf-8"))["validation_report"]):
        wm_r, tp_r = vr["winning_margin"], vr["total_points"]
        assert wm_r["production_feature_set"] == wm_r["winner_features"] == "market_novig_key_nums"
        assert tp_r["production_feature_set"] == tp_r["winner_features"] == "market_gaussian"
        prev_wm = wm_r["production_vs_candidates"]["market_epa_sr"]
        prev_tp = tp_r["production_vs_candidates"]["market_novig_key_totals"]
        for cmp_row in (prev_wm, prev_tp):
            assert cmp_row["delta"] <= 0.001 and cmp_row["ci95"][1] <= 0.003
            assert cmp_row["ci95"][0] <= cmp_row["delta"] <= cmp_row["ci95"][1]
        assert prev_tp["delta"] <= 0.0
        assert wm_r["production_ci95_vs_market"][1] < 0.0  # still beats the plain market margin model
        for row in (wm_r, tp_r):
            for season in row["by_season"].values():
                assert {"logloss_production", "logloss_legacy_pooled"} <= set(season)

    # Live engine: winning_margin no longer moves with EPA/SR inputs
    common = dict(
        game_id="nfl_prod_simplified", home_team="Kansas City Chiefs", away_team="Denver Broncos",
        commence_time="2026-12-13T18:00:00Z", fair_home_spread=-6.5, fair_total=44.5,
        fair_home_spread_1h=-3.5, fair_total_1h=22.0, market_home_spread=-6.5, market_total=44.5,
        home_ml_odds=-280, away_ml_odds=230, is_indoor=True, n_sims=20_000,
    )
    neutral = compute_nfl_quiniela_game(**common)
    strong = compute_nfl_quiniela_game(
        **common,
        home_team_stats={"off_metric": 0.15, "def_metric": -0.08},
        away_team_stats={"off_metric": -0.08, "def_metric": 0.10},
        home_profile={"off_sr": 0.50, "def_sr": 0.41},
        away_profile={"off_sr": 0.41, "def_sr": 0.49},
    )
    assert neutral["pmfs"]["margin"] == strong["pmfs"]["margin"]
    assert neutral["params"]["eff_home_spread"] == strong["params"]["eff_home_spread"]
    assert neutral["params"]["eff_home_spread"] == pytest.approx(-6.5 - wm["residual_ridge"]["bias"], abs=0.01)

    # total_points PMF = plain market Gaussian (default weights damp only totals 1, 2, 4, 5)
    assert neutral["params"]["eff_total"] == 44.5
    grid = np.arange(0, 91)
    w = np.ones(91)
    w[1], w[2], w[4], w[5] = 0.01, 0.05, 0.01, 0.05
    ref = np.exp(-0.5 * ((grid - 44.5) / tp["sigma"]) ** 2) * w
    ref /= ref.sum()
    assert np.allclose(np.array(neutral["pmfs"]["total"]), ref, atol=1e-5)

    # Pinned production name must exist among the evaluated candidates
    y = [0, 1, 0, 1]
    seasons = [2020, 2020, 2021, 2021]
    preds = {"A": [np.array([0.6, 0.4])] * 4, "B": [np.array([0.4, 0.6])] * 4}
    base = [np.array([0.5, 0.5])] * 4
    ev = QuestionEval(y, seasons, base, base, base, preds, test_seasons=[2021], production_name="B")
    assert ev.production_name == "B" and np.allclose(ev.production, preds["B"][0])
    assert QuestionEval(y, seasons, base, base, base, preds, test_seasons=[2021]).production_name == ev.pooled_best
    with pytest.raises(ValueError):
        QuestionEval(y, seasons, base, base, base, preds, test_seasons=[2021], production_name="missing")


def test_nba_injury_parser_tense_and_position_for_explicit_out_tokens() -> None:
    """Explicit OUT tokens (doubtful / not expected to play / ...) only count in present tense and after the
    last "questionable": past-game recaps never cancel the questionable override (0.42x)."""
    import pytest

    from ingestors.injuries import _nba_comment_status_flags, estimate_nba_injury_impact

    cases = {
        "star, who was doubtful for thursday's game, is questionable for saturday's game.": (False, True),
        "star is not expected to play thursday but is questionable for saturday's game.": (False, True),
        "star was not expected to play friday and is listed as questionable for saturday.": (False, True),
        "star has been doubtful all week and is questionable for saturday's game.": (False, True),
        "star, who has been out for three games, is questionable for saturday's game.": (False, True),
        "star is listed as questionable but is not expected to play saturday.": (True, False),
        "star was questionable, but has been ruled out for saturday's game.": (True, False),
        "star is doubtful for saturday's game against memphis.": (True, False),
        "star (ankle) won't play saturday.": (True, False),
        "star is questionable for saturday's game.": (False, True),
        "star was not expected to play friday.": (False, False),
    }
    for comment, expected in cases.items():
        assert _nba_comment_status_flags(comment) == expected, comment

    usage = {
        "starplayer": {"min": 34.0, "pts": 26.0, "plus_minus": 0.0, "gp": 20.0, "gmsc": 19.0, "team": "Memphis Grizzlies"},
    }
    kw = dict(is_recent=True, report_age_days=0.3, league_games_played=22.0, team_games_played=20.0,
              today_et=date(2026, 12, 5))  # Saturday: the notes below refer to today's game
    full_out = estimate_nba_injury_impact(
        "Star Player", "Out", usage, short_comment="Star Player (ankle) won't play Saturday.", **kw
    )
    recap_q = estimate_nba_injury_impact(
        "Star Player", "Out", usage,
        short_comment="Star Player, who was doubtful for Thursday's game, is questionable for Saturday's game.", **kw
    )
    prior_game_q = estimate_nba_injury_impact(
        "Star Player", "Day-To-Day", usage,
        short_comment="Star Player is not expected to play Thursday but is questionable for Saturday's game.", **kw
    )
    assert full_out == pytest.approx(min(4.0, (34.0 / 36.0) * 0.14 * 19.0), abs=0.01)
    assert recap_q == pytest.approx(full_out * 0.42, abs=0.01)
    assert prior_game_q == pytest.approx(full_out * 0.42, abs=0.01)


def test_nba_injury_exposure_team_games_continuity_and_exact_l10() -> None:
    """Games missed are counted against the player's own team games (no phantom misses from the league p90),
    the acute fallback ramp has no jump at gp_ratio 0.85, and exact ESPN gamelog L10 presence separates
    early-season misses from recent ones (independent of ESPN note renewals)."""
    import pytest

    from ingestors.injuries import _nba_games_denominator, estimate_nba_injury_impact

    star = {"min": 34.0, "pts": 26.0, "plus_minus": 0.0, "gmsc": 19.0}
    raw = round((34.0 / 36.0) * 0.14 * 19.0, 2)  # 2.51

    # 1. Ironman on a team with fewer games (20/20) vs league p90 22: no phantom misses
    ironman = {"ironman": {**star, "gp": 20.0, "team": "Charlotte Hornets"}}
    acute = "Ironman (ankle) won't play Saturday."
    with_team = estimate_nba_injury_impact(
        "Ironman", "Out", ironman, is_recent=True, short_comment=acute, report_age_days=0.3,
        league_games_played=22.0, team_games_played=20.0,
    )
    league_only = estimate_nba_injury_impact(
        "Ironman", "Out", ironman, is_recent=True, short_comment=acute, report_age_days=0.3, league_games_played=22.0,
    )
    assert with_team == pytest.approx(raw, abs=0.01)
    assert league_only < with_team - 0.03  # league-p90 denominator alone invents 2 missed games (2.46 vs 2.51)
    assert _nba_games_denominator(20.0, 22.0, 20.0) == 20.0
    assert _nba_games_denominator(21.0, 22.0, 20.0) == 21.0  # traded player: never below own GP
    assert _nba_games_denominator(8.0, None, 9.0) is None  # < 10 games -> calendar-age guardrail
    assert _nba_games_denominator(8.0, 22.0, None) == 22.0

    # 2. Acute fallback (no gamelog): continuous in GP, no jump at gp_ratio 0.85 (18.6 vs 18.7 of 22)
    prev = None
    max_step = 0.0
    for tenth in range(40, 221):
        gp = tenth / 10.0
        val = estimate_nba_injury_impact(
            "Star", "Out", {"star": {**star, "gp": gp}}, is_recent=True, short_comment="Star (calf) won't play Saturday.",
            report_age_days=0.3, league_games_played=22.0,
        )
        if prev is not None:
            max_step = max(max_step, abs(val - prev))
        prev = val
    assert max_step <= 0.03
    assert prev == pytest.approx(raw, abs=0.01)

    # 3. Exact L10 presence for an ongoing absence at 16/22: early-season misses vs recent misses
    ongoing = "Star (calf) will be re-evaluated in two weeks."
    lookup = {"star": {**star, "gp": 16.0, "team": "Memphis Grizzlies"}}
    season_exp = ((16.0 / 22.0) - 0.15) / 0.70

    def _imp(l10_played=None, l10_games=None, age=0.3):
        return estimate_nba_injury_impact(
            "Star", "Out", lookup, is_recent=True, short_comment=ongoing, report_age_days=age,
            league_games_played=22.0, team_games_played=22.0, l10_played=l10_played, l10_games=l10_games,
        )

    early_misses = _imp(10, 10)  # missed 6 games in October, played the full L10, hurt today
    recent_misses = _imp(4, 10)  # missed the last 6 games
    fallback = _imp()  # no gamelog: all 6 misses assumed recent
    raw_exact = (34.0 / 36.0) * 0.14 * 19.0
    assert early_misses == pytest.approx(round(raw_exact * (0.75 * season_exp + 0.25 * 1.0), 2), abs=0.01)
    assert recent_misses == pytest.approx(round(raw_exact * (0.75 * season_exp + 0.25 * 0.4), 2), abs=0.01)
    assert fallback == pytest.approx(recent_misses, abs=0.01)
    assert early_misses > fallback + 0.30
    assert _imp(4, 10, age=0.1) == _imp(4, 10, age=20.0)  # ESPN note renewals never change impact
    assert _imp(4, 4) == fallback  # < 5 L10 games -> fallback
    assert _imp(4, 10, age=45.0) == 0.0


def test_nba_gamelog_l10_presence_prefetch_and_ingest_wiring(tmp_path: Path, monkeypatch) -> None:
    """ESPN athlete gamelog -> ET game dates (cached per team game), counted against team_recent_games L10,
    and wired through ingest_injuries into team_injuries; failures fall back to the legacy exposure."""
    import pytest

    import ingestors.injuries as inj_mod

    db_file = tmp_path / "inj_l10.db"
    init_db(db_path=db_file)
    team = "Memphis Grizzlies"
    team_dates = [f"2026-12-{d:02d}" for d in (2, 1)] + [f"2026-11-{d:02d}" for d in (29, 27, 25, 23, 21, 19, 18, 16)]
    now_iso = datetime.now(timezone.utc).isoformat()
    with db_session(db_path=db_file) as conn:
        conn.executemany(
            """
            INSERT INTO team_recent_games (sport, team, game_date, opponent, is_home, team_score, opp_score, updated_at)
            VALUES ('NBA', ?, ?, 'Opponent', 1, 110, 100, ?)
            """,
            [(team, d, now_iso) for d in team_dates],
        )
    assert inj_mod._load_nba_team_last10_dates(db_path=db_file)[team] == team_dates

    # Boozer played 11-16, 11-18, 11-19 (UTC late tip-offs roll to the next UTC day) + earlier games
    boozer_utc = ["2026-11-17T01:00:00.000+00:00", "2026-11-19T00:30:00.000+00:00", "2026-11-20T03:00:00.000+00:00",
                  "2026-11-10T00:00:00.000+00:00"]
    gamelog_calls: list[str] = []
    payload = {
        "injuries": [
            {
                "displayName": team,
                "injuries": [
                    {
                        "status": "Out",
                        "date": "2026-11-23T23:07Z",
                        "shortComment": "Boozer (ankle) will be re-evaluated in four weeks.",
                        "athlete": {
                            "displayName": "Cameron Boozer",
                            "links": [{"href": "https://www.espn.com/nba/player/_/id/5041935/cameron-boozer"}],
                            "position": {"abbreviation": "F"},
                        },
                    },
                    {
                        "status": "Day-To-Day",
                        "date": "2026-12-05T01:00Z",
                        "shortComment": "Ironman is questionable for Saturday's game.",
                        "athlete": {"displayName": "Iron Man", "links": [{"href": "/nba/player/_/id/999/iron-man"}]},
                    },
                    {
                        "status": "Out",
                        "date": "2026-11-23T04:04Z",
                        "shortComment": "Grant will be re-evaluated in two weeks.",
                        "athlete": {"displayName": "Jerami Grant", "links": [{"href": "/nba/player/_/id/2991070/x"}]},
                    },
                ],
            }
        ]
    }
    usage = {f"filler{i}": {"min": 20.0, "pts": 8.0, "plus_minus": 0.0, "gp": 22.0, "gmsc": 6.0} for i in range(60)}
    usage.update(
        {
            "cameronboozer": {"min": 30.9, "pts": 16.6, "plus_minus": 0.0, "gp": 16.0, "gmsc": 14.21, "team": team},
            "ironman": {"min": 30.0, "pts": 15.0, "plus_minus": 0.0, "gp": 23.0, "gmsc": 12.0, "team": team},
            "jeramigrant": {"min": 22.3, "pts": 10.6, "plus_minus": 0.0, "gp": 15.0, "gmsc": 7.61, "team": team},
        }
    )

    class _Resp:
        def __init__(self, data: dict, status: int = 200) -> None:
            self._data, self.status_code = data, status

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> dict:
            return self._data

    def _fake_get(url: str, **kwargs):
        if url == inj_mod.ESPN_INJURY_URLS["NBA"]:
            return _Resp(payload)
        if "/athletes/" in url and url.endswith("/gamelog"):
            gamelog_calls.append(url)
            if "/2991070/" in url:
                return _Resp({}, status=503)  # Grant: ESPN failure -> legacy fallback exposure
            return _Resp({"events": {str(i): {"gameDate": d} for i, d in enumerate(boozer_utc)}})
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(inj_mod.cffi_requests, "get", _fake_get)
    monkeypatch.setattr(inj_mod, "_fetch_nba_player_usage", lambda: usage)
    inj_mod._NBA_GAMELOG_CACHE.clear()

    dates = inj_mod._fetch_espn_nba_player_game_dates("5041935", cache_tag="2026-12-02")
    assert dates == frozenset({"2026-11-16", "2026-11-18", "2026-11-19", "2026-11-09"})  # UTC -> ET
    assert inj_mod._fetch_espn_nba_player_game_dates("5041935", cache_tag="2026-12-02") is dates  # cached
    assert len(gamelog_calls) == 1

    presence = inj_mod._prefetch_nba_l10_presence(payload, usage, {team: team_dates})
    assert presence == {f"{team}|cameronboozer": (3, 10)}  # Iron Man (23/23) needs no call; Grant failed
    assert len(gamelog_calls) == 2  # Boozer cached, Grant attempted once, Iron Man skipped

    inj_mod._NBA_GAMELOG_CACHE.clear()
    gamelog_calls.clear()
    fixed_now = datetime(2026, 12, 5, 18, 0, tzinfo=timezone.utc)  # Saturday ET: "questionable for Saturday" is today
    assert inj_mod.ingest_injuries(sport="NBA", db_path=db_file, now=fixed_now) == {"NBA": 3}
    with db_session(db_path=db_file) as conn:
        stored = {
            r["player_name"]: float(r["impact_points"])
            for r in conn.execute("SELECT player_name, impact_points FROM team_injuries WHERE sport = 'NBA'").fetchall()
        }
    expected_recs, _ = parse_espn_injuries(
        "NBA", payload, usage_lookup=usage, nba_l10_presence={f"{team}|cameronboozer": (3, 10)}, now=fixed_now
    )
    assert stored == {r["player_name"]: r["impact_points"] for r in expected_recs}
    fallback_recs, _ = parse_espn_injuries("NBA", payload, usage_lookup=usage, now=fixed_now)
    fallback = {r["player_name"]: r["impact_points"] for r in fallback_recs}
    assert stored["Jerami Grant"] == fallback["Jerami Grant"]  # gamelog failure -> legacy exposure
    assert stored["Cameron Boozer"] == pytest.approx(1.13, abs=0.02)
    assert stored["Iron Man"] == pytest.approx(round((30.0 / 36.0) * 0.14 * 12.0 * 0.42, 2), abs=0.01)


def test_nba_injury_snapshots_capture_all_zero_impact_and_l10_sources(tmp_path: Path, monkeypatch) -> None:
    """
    nba_injury_snapshots stores ALL active ESPN NBA injuries (including impact_points == 0.0: gp_ratio < 0.15,
    probable, min < 14, report_age_days >= 45, absent from usage), untruncated short_comment, exact l10_source
    ('gamelog' | 'played_all' | 'fallback' | None), and never changes team_injuries output.
    """
    import pytest
    import ingestors.injuries as inj_mod

    ref_now = datetime(2026, 12, 5, 18, 0, tzinfo=timezone.utc)  # 13:00 ET
    long_comment = (
        "Long note exceeding 240 characters: " + ("rehab update for knee soreness and workload management; " * 6)
    ).strip()
    assert len(long_comment) > 240

    # Populate >= 50 league rows so league_gp (p90) == 22.0, MEM team_gp == 23.0
    usage: dict[str, dict[str, object]] = {
        f"filler{i}": {"min": 22.0, "pts": 10.0, "gp": 22.0, "gmsc": 8.0, "team": "Boston Celtics"}
        for i in range(55)
    }
    usage.update(
        {
            "gamelogstar": {"min": 31.0, "pts": 17.0, "gp": 16.0, "gmsc": 14.2, "team": "Memphis Grizzlies", "espn_id": "101"},
            "fallbackwing": {"min": 24.0, "pts": 11.0, "gp": 15.0, "gmsc": 7.6, "team": "Memphis Grizzlies", "espn_id": "102"},
            "ironmanguard": {"min": 30.0, "pts": 15.0, "gp": 23.0, "gmsc": 11.5, "team": "Memphis Grizzlies", "espn_id": "103"},
            "lowgpguard": {"min": 18.0, "pts": 7.0, "gp": 3.0, "gmsc": 4.5, "team": "Memphis Grizzlies", "espn_id": "104"},
            "probablefwd": {"min": 28.0, "pts": 14.0, "gp": 20.0, "gmsc": 10.0, "team": "Memphis Grizzlies", "espn_id": "105"},
            "deepbench": {"min": 9.5, "pts": 3.2, "gp": 18.0, "gmsc": 2.4, "team": "Memphis Grizzlies", "espn_id": "106"},
            "stale45d": {"min": 26.0, "pts": 13.0, "gp": 14.0, "gmsc": 9.2, "team": "Memphis Grizzlies", "espn_id": "107"},
        }
    )

    payload = {
        "injuries": [
            {
                "displayName": "Memphis Grizzlies",
                "injuries": [
                    {
                        "status": "Out",
                        "date": "2026-11-23T19:00Z",
                        "shortComment": "Gamelog Star (ankle) will be re-evaluated in four weeks.",
                        "details": {"type": "Ankle"},
                        "athlete": {"id": "101", "displayName": "Gamelog Star", "position": {"abbreviation": "F"}},
                    },
                    {
                        "status": "Out",
                        "date": "2026-11-23T19:00Z",
                        "shortComment": long_comment,
                        "details": {"type": "Calf"},
                        "athlete": {"id": "102", "displayName": "Fallback Wing", "position": {"abbreviation": "F"}},
                    },
                    {
                        "status": "Day-To-Day",
                        "date": "2026-12-05T15:00Z",
                        "shortComment": "Ironman Guard is questionable for Saturday's game.",
                        "details": {"type": "Shoulder"},
                        "athlete": {"id": "103", "displayName": "Ironman Guard", "position": {"abbreviation": "G"}},
                    },
                    {
                        "status": "Out",
                        "date": "2026-11-17T19:00Z",
                        "shortComment": "Lowgp Guard (back) is out indefinitely.",
                        "details": {"type": "Back"},
                        "athlete": {"id": "104", "displayName": "Lowgp Guard", "position": {"abbreviation": "G"}},
                    },
                    {
                        "status": "Day-To-Day",
                        "date": "2026-12-05T15:00Z",
                        "shortComment": "Probable Fwd (ankle) is listed as probable for Saturday.",
                        "details": {"type": "Ankle"},
                        "athlete": {"id": "105", "displayName": "Probable Fwd", "position": {"abbreviation": "F"}},
                    },
                    {
                        "status": "Out",
                        "date": "2026-12-05T15:00Z",
                        "shortComment": "Deep Bench (ankle) is out for Saturday's game.",
                        "details": {"type": "Ankle"},
                        "athlete": {"id": "106", "displayName": "Deep Bench", "position": {"abbreviation": "C"}},
                    },
                    {
                        "status": "Out",
                        "date": "2026-10-15T15:00Z",
                        "shortComment": "Stale 45d (knee) remains out.",
                        "details": {"type": "Knee"},
                        "athlete": {"id": "107", "displayName": "Stale 45d", "position": {"abbreviation": "F"}},
                    },
                    {
                        "status": "Out",
                        "date": "2026-11-01T15:00Z",
                        "shortComment": "Missing Usage (knee) is out for the season.",
                        "details": {"type": "Knee"},
                        "athlete": {"id": "999", "displayName": "Missing Usage", "position": {"abbreviation": "G"}},
                    },
                ],
            }
        ]
    }

    presence = {"Memphis Grizzlies|gamelogstar": (3, 10)}
    sink: list[dict[str, object]] = []
    recs_with_sink, sum_with_sink = parse_espn_injuries(
        "NBA", payload, usage_lookup=usage, now=ref_now, nba_l10_presence=presence, snapshot_sink=sink
    )
    recs_no_sink, sum_no_sink = parse_espn_injuries(
        "NBA", payload, usage_lookup=usage, now=ref_now, nba_l10_presence=presence
    )
    # Adding snapshot_sink never alters team_injuries records or team_summary
    assert recs_with_sink == recs_no_sink
    assert sum_with_sink == sum_no_sink

    # team_injuries excludes 0.0-impact players, whereas snapshot_sink keeps ALL 8 active entries
    assert len(recs_with_sink) == 5
    assert len(sink) == 8
    by_name = {str(r["player_name"]): r for r in sink}

    # Exact l10_source coverage across all 4 states
    assert by_name["Gamelog Star"]["l10_source"] == "gamelog"
    assert (by_name["Gamelog Star"]["l10_played"], by_name["Gamelog Star"]["l10_games"]) == (3, 10)
    assert by_name["Gamelog Star"]["is_ongoing_absence"] == 1
    assert by_name["Gamelog Star"]["team_gp"] == 23.0
    assert by_name["Gamelog Star"]["league_gp"] == 22.0
    assert by_name["Gamelog Star"]["model_version"] == inj_mod.NBA_INJURY_MODEL_VERSION

    assert by_name["Ironman Guard"]["l10_source"] == "played_all"
    assert by_name["Ironman Guard"]["explicit_questionable"] == 1
    assert by_name["Ironman Guard"]["explicit_out"] == 0

    assert by_name["Fallback Wing"]["l10_source"] == "fallback"
    # Full untruncated comment preserved in snapshot (while team_injuries keeps [:240])
    assert by_name["Fallback Wing"]["short_comment"] == long_comment
    assert len(next(r for r in recs_with_sink if r["player_name"] == "Fallback Wing")["short_comment"]) == 240

    # Zero-impact and short-circuited entries captured with full raw inputs
    assert by_name["Lowgp Guard"]["impact_points"] == 0.0
    assert by_name["Lowgp Guard"]["l10_source"] is None
    assert by_name["Lowgp Guard"]["in_usage"] == 1

    assert by_name["Probable Fwd"]["impact_points"] == pytest.approx(0.1, abs=1e-6)
    assert by_name["Probable Fwd"]["l10_source"] is None

    assert by_name["Deep Bench"]["impact_points"] > 0.0
    assert by_name["Deep Bench"]["min"] == 9.5
    assert by_name["Deep Bench"]["explicit_out"] == 1

    assert by_name["Stale 45d"]["impact_points"] == 0.0
    assert by_name["Stale 45d"]["l10_source"] is None
    assert float(by_name["Stale 45d"]["report_age_days"]) >= 45.0

    assert by_name["Missing Usage"]["impact_points"] == 0.0
    assert by_name["Missing Usage"]["in_usage"] == 0
    assert by_name["Missing Usage"]["espn_athlete_id"] == "999"
    assert by_name["Missing Usage"]["min"] is None
    assert by_name["Missing Usage"]["l10_source"] is None


def test_nba_injury_snapshots_upsert_pretipoff_freeze_posttipoff_fault_isolation_and_migration(
    tmp_path: Path, monkeypatch
) -> None:
    """
    Verify end-to-end persistence in ingest_injuries:
      1. Pre-tipoff UPSERT updates rows in place (with game_id & commence_time) without duplicates.
      2. Post-tipoff sync freezes rows for teams whose game already started (no overwrite, no post-game leak),
         while off-day teams (game_id IS NULL) continue updating normally.
      3. Snapshot persistence failure never breaks team_injuries or team_stats.injury_flag (SAVEPOINT rollback).
      4. init_db migrates an old DB lacking nba_injury_snapshots (and missing columns) cleanly.
    """
    import sqlite3
    import ingestors.injuries as inj_mod

    # 1. Migration on an old DB (missing nba_injury_snapshots table completely, and partial table missing columns)
    old_db = tmp_path / "old_schema.db"
    conn_old = sqlite3.connect(str(old_db))
    conn_old.execute(
        """
        CREATE TABLE games (
            game_id TEXT PRIMARY KEY,
            sport TEXT NOT NULL,
            home_team TEXT NOT NULL,
            away_team TEXT NOT NULL,
            commence_time TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'scheduled'
        )
        """
    )
    conn_old.execute(
        "INSERT INTO games VALUES ('g_old', 'NBA', 'Portland Trail Blazers', 'Memphis Grizzlies', '2026-12-06T03:00:00+00:00', 'scheduled')"
    )
    conn_old.commit()
    conn_old.close()

    info = init_db(db_path=old_db)
    assert "nba_injury_snapshots" in info["tables"]
    with db_session(db_path=old_db, read_only=True) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(nba_injury_snapshots)").fetchall()}
        assert {"snapshot_date_et", "team", "player_name", "espn_athlete_id", "l10_source", "model_version", "in_usage"} <= cols
        assert conn.execute("SELECT COUNT(*) FROM games WHERE game_id = 'g_old'").fetchone()[0] == 1

    # Partial table missing newer columns also migrates cleanly
    partial_db = tmp_path / "partial_snap.db"
    init_db(db_path=partial_db)
    with db_session(db_path=partial_db) as conn:
        conn.execute("DROP TABLE nba_injury_snapshots")
        conn.execute(
            """
            CREATE TABLE nba_injury_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                snapshot_date_et TEXT NOT NULL,
                captured_at TEXT NOT NULL,
                team TEXT NOT NULL,
                player_name TEXT NOT NULL,
                status TEXT NOT NULL,
                UNIQUE(snapshot_date_et, team, player_name)
            )
            """
        )
    init_db(db_path=partial_db)
    with db_session(db_path=partial_db, read_only=True) as conn:
        pcols = {r[1] for r in conn.execute("PRAGMA table_info(nba_injury_snapshots)").fetchall()}
        assert {"l10_source", "explicit_out", "explicit_questionable", "is_ongoing_absence", "in_usage", "impact_points", "model_version"} <= pcols

    # 2. Pre-tipoff UPSERT + post-tipoff FREEZE + off-day update
    db_file = tmp_path / "snap_flow.db"
    init_db(db_path=db_file)
    # 2026-12-05 ET game: MEM @ POR tips off at 2026-12-06T03:00:00+00:00 (22:00 ET on Dec 5)
    # Boston Celtics have NO game on 2026-12-05 ET
    with db_session(db_path=db_file) as conn:
        conn.execute(
            """
            INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status)
            VALUES ('nba_an_309989', 'NBA', 'Portland Trail Blazers', 'Memphis Grizzlies', '2026-12-06T03:00:00+00:00', 'scheduled')
            """
        )
        conn.executemany(
            """
            INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, net_metric, pace_or_tempo, rest_days, injury_flag)
            VALUES ('NBA', ?, '2026-12-05T12:00:00+00:00', 114.0, 110.0, 4.0, 100.0, 1, 0)
            """,
            [("Memphis Grizzlies",), ("Boston Celtics",)],
        )

    usage = {
        "cameronboozer": {"min": 30.9, "pts": 16.6, "gp": 16.0, "gmsc": 14.21, "team": "Memphis Grizzlies", "espn_id": "5041935"},
        "jaylenbrown": {"min": 34.0, "pts": 23.0, "gp": 20.0, "gmsc": 16.5, "team": "Boston Celtics", "espn_id": "3917376"},
        "memiron": {"min": 25.0, "pts": 10.0, "gp": 23.0, "gmsc": 8.0, "team": "Memphis Grizzlies"},
        "bosiron": {"min": 25.0, "pts": 10.0, "gp": 22.0, "gmsc": 8.0, "team": "Boston Celtics"},
    }

    current_payload: dict[str, object] = {}

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return current_payload

    monkeypatch.setattr(inj_mod.cffi_requests, "get", lambda *a, **kw: _FakeResp())
    monkeypatch.setattr(inj_mod, "_fetch_nba_player_usage", lambda: usage)
    monkeypatch.setattr(inj_mod, "_prefetch_nba_l10_presence", lambda *a, **kw: {"Memphis Grizzlies|cameronboozer": (3, 10)})

    # Sync 1 (18:00 UTC = 13:00 ET, 9h BEFORE tipoff): initial insert
    t1 = datetime(2026, 12, 5, 18, 0, tzinfo=timezone.utc)
    current_payload = {
        "injuries": [
            {
                "displayName": "Memphis Grizzlies",
                "injuries": [
                    {
                        "status": "Day-To-Day",
                        "date": "2026-12-05T14:00Z",
                        "shortComment": "Boozer (ankle) is questionable for Saturday's game.",
                        "details": {"type": "Ankle"},
                        "athlete": {"id": "5041935", "displayName": "Cameron Boozer", "position": {"abbreviation": "F"}},
                    }
                ],
            },
            {
                "displayName": "Boston Celtics",
                "injuries": [
                    {
                        "status": "Day-To-Day",
                        "date": "2026-12-05T14:00Z",
                        "shortComment": "Brown (hamstring) is questionable.",
                        "details": {"type": "Hamstring"},
                        "athlete": {"id": "3917376", "displayName": "Jaylen Brown", "position": {"abbreviation": "G"}},
                    }
                ],
            },
        ]
    }
    assert inj_mod.ingest_injuries(sport="NBA", db_path=db_file, now=t1) == {"NBA": 2}
    with db_session(db_path=db_file, read_only=True) as conn:
        rows1 = {
            r["player_name"]: dict(r)
            for r in conn.execute("SELECT * FROM nba_injury_snapshots WHERE snapshot_date_et = '2026-12-05'").fetchall()
        }
    assert rows1["Cameron Boozer"]["game_id"] == "nba_an_309989"
    assert rows1["Cameron Boozer"]["commence_time"] == "2026-12-06T03:00:00+00:00"
    assert rows1["Cameron Boozer"]["status"] == "Day-To-Day"
    assert rows1["Jaylen Brown"]["game_id"] is None
    assert rows1["Jaylen Brown"]["commence_time"] is None

    # Sync 2 (02:00 UTC Dec 6 = 21:00 ET Dec 5, STILL 1h BEFORE tipoff): UPSERT updates both in place
    t2 = datetime(2026, 12, 6, 2, 0, tzinfo=timezone.utc)
    current_payload = {
        "injuries": [
            {
                "displayName": "Memphis Grizzlies",
                "injuries": [
                    {
                        "status": "Out",
                        "date": "2026-12-06T01:30Z",
                        "shortComment": "Boozer (ankle) has been ruled out for Saturday's game.",
                        "details": {"type": "Ankle"},
                        "athlete": {"id": "5041935", "displayName": "Cameron Boozer", "position": {"abbreviation": "F"}},
                    }
                ],
            },
            {
                "displayName": "Boston Celtics",
                "injuries": [
                    {
                        "status": "Out",
                        "date": "2026-12-06T01:30Z",
                        "shortComment": "Brown (hamstring) won't play.",
                        "details": {"type": "Hamstring"},
                        "athlete": {"id": "3917376", "displayName": "Jaylen Brown", "position": {"abbreviation": "G"}},
                    }
                ],
            },
        ]
    }
    assert inj_mod.ingest_injuries(sport="NBA", db_path=db_file, now=t2) == {"NBA": 2}
    with db_session(db_path=db_file, read_only=True) as conn:
        cnt2 = conn.execute("SELECT COUNT(*) FROM nba_injury_snapshots WHERE snapshot_date_et = '2026-12-05'").fetchone()[0]
        rows2 = {
            r["player_name"]: dict(r)
            for r in conn.execute("SELECT * FROM nba_injury_snapshots WHERE snapshot_date_et = '2026-12-05'").fetchall()
        }
    assert cnt2 == 2  # Updated in place, no duplicate rows
    assert rows2["Cameron Boozer"]["status"] == "Out"
    assert rows2["Cameron Boozer"]["captured_at"] == t2.isoformat()
    assert rows2["Cameron Boozer"]["impact_points"] > rows1["Cameron Boozer"]["impact_points"]
    assert rows2["Jaylen Brown"]["status"] == "Out"

    # Sync 3 (03:30 UTC Dec 6 = 22:30 ET Dec 5, 30 min AFTER tipoff):
    # MEM row MUST remain frozen at t2 (no overwrite AND new post-tipoff player not leaked),
    # while off-day BOS row STILL updates normally!
    t3 = datetime(2026, 12, 6, 3, 30, tzinfo=timezone.utc)
    current_payload = {
        "injuries": [
            {
                "displayName": "Memphis Grizzlies",
                "injuries": [
                    {
                        "status": "Day-To-Day",
                        "date": "2026-12-06T03:20Z",
                        "shortComment": "Boozer post-tipoff overwrite attempt.",
                        "details": {"type": "Ankle"},
                        "athlete": {"id": "5041935", "displayName": "Cameron Boozer", "position": {"abbreviation": "F"}},
                    },
                    {
                        "status": "Out",
                        "date": "2026-12-06T03:25Z",
                        "shortComment": "Postgame Twist (ankle) injured in Q1.",
                        "details": {"type": "Ankle"},
                        "athlete": {"id": "777", "displayName": "Postgame Twist", "position": {"abbreviation": "G"}},
                    },
                ],
            },
            {
                "displayName": "Boston Celtics",
                "injuries": [
                    {
                        "status": "Day-To-Day",
                        "date": "2026-12-06T03:20Z",
                        "shortComment": "Brown upgraded to questionable for tomorrow.",
                        "details": {"type": "Hamstring"},
                        "athlete": {"id": "3917376", "displayName": "Jaylen Brown", "position": {"abbreviation": "G"}},
                    }
                ],
            },
        ]
    }
    inj_mod.ingest_injuries(sport="NBA", db_path=db_file, now=t3)
    with db_session(db_path=db_file, read_only=True) as conn:
        rows3 = {
            r["player_name"]: dict(r)
            for r in conn.execute("SELECT * FROM nba_injury_snapshots WHERE snapshot_date_et = '2026-12-05'").fetchall()
        }
    assert set(rows3.keys()) == {"Cameron Boozer", "Jaylen Brown"}  # Postgame Twist was NOT leaked
    assert rows3["Cameron Boozer"] == rows2["Cameron Boozer"]  # Frozen identically at pre-tipoff t2
    assert rows3["Jaylen Brown"]["status"] == "Day-To-Day"  # Off-day team updated normally
    assert rows3["Jaylen Brown"]["captured_at"] == t3.isoformat()

    # 3. Fault isolation: snapshot write failure must NOT break team_injuries or team_stats.injury_flag
    def _boom(*args, **kwargs):
        raise RuntimeError("simulated snapshot write failure")

    monkeypatch.setattr(inj_mod, "_upsert_nba_injury_snapshots", _boom)
    assert inj_mod.ingest_injuries(sport="NBA", db_path=db_file, now=t2) == {"NBA": 2}
    with db_session(db_path=db_file, read_only=True) as conn:
        ti_cnt = conn.execute("SELECT COUNT(*) FROM team_injuries WHERE sport = 'NBA'").fetchone()[0]
        assert ti_cnt == 2
        snap_after_err = {
            r["player_name"]: dict(r)
            for r in conn.execute("SELECT * FROM nba_injury_snapshots WHERE snapshot_date_et = '2026-12-05'").fetchall()
        }
    assert snap_after_err["Cameron Boozer"] == rows2["Cameron Boozer"]


def test_kv_db_restore_guard_retries_corrupt_and_api_sync_abort(tmp_path: Path, monkeypatch) -> None:
    """
    KV DB Restore Guard (scripts/export_static.py + api/server.py):
      1. HTTP 404 -> "absent" (no retries) and /api/sync runs & pushes (restored_from_kv=False, pushed_to_kv=True).
      2. HTTP 503 x3 -> retries with (2.0, 5.0) backoff -> "error"; /api/sync returns 503 {"status":"error","reason":"kv_restore_failed"}
         with 0 calls to run_cloud_sync or push_bundle_to_worker.
      3. HTTP 503 then HTTP 200 (valid gzipped SQLite) -> 1 retry (2.0s) -> "restored" and DB replaced; /api/sync succeeds
         with restored_from_kv=True, pushed_to_kv=True.
      4. Corrupt payloads (bad gzip, non-SQLite header, empty 200, failed PRAGMA quick_check) -> "error", 0 calls to push, 503.
    """
    import gzip
    import sqlite3
    import httpx
    import scripts.export_static as exp_mod

    # Build a valid gzipped SQLite DB with a sentinel game row so we can verify actual DB replacement
    remote_db_path = tmp_path / "remote_source.db"
    init_db(db_path=remote_db_path)
    with db_session(db_path=remote_db_path) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) "
            "VALUES ('sentinel_kv_row', 'NBA', 'Boston Celtics', 'Miami Heat', '2026-12-10T00:00:00+00:00', 'scheduled')"
        )
    c_ckpt = sqlite3.connect(str(remote_db_path))
    try:
        c_ckpt.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    finally:
        c_ckpt.close()
    valid_db_bytes = remote_db_path.read_bytes()
    valid_gz_bytes = gzip.compress(valid_db_bytes, compresslevel=6)

    # Corrupted SQLite bytes: valid SQLite header, truncated/corrupt page causing PRAGMA quick_check failure
    corrupt_sqlite_bytes = bytearray(valid_db_bytes)
    for idx in range(4096, min(len(corrupt_sqlite_bytes), 8192)):
        corrupt_sqlite_bytes[idx] ^= 0xFF
    corrupt_sqlite_gz = gzip.compress(bytes(corrupt_sqlite_bytes), compresslevel=6)

    class _FakeResp:
        def __init__(self, status_code: int, content: bytes = b"") -> None:
            self.status_code = status_code
            self.content = content

    scripted_responses: list[object] = []
    sleep_calls: list[float] = []

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def get(self, url: str, headers: dict | None = None) -> _FakeResp:
            assert url.endswith("/internal/db")
            nxt = scripted_responses.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt  # type: ignore[return-value]

    monkeypatch.setattr(exp_mod.httpx, "Client", _FakeClient)
    monkeypatch.setattr(exp_mod.time, "sleep", lambda s: sleep_calls.append(float(s)))

    # Unit checks on restore_db_from_worker
    local_db = tmp_path / "local.db"
    init_db(db_path=local_db)

    # Case A: 404 -> "absent", no retries
    scripted_responses[:] = [_FakeResp(404, b'{"error":"not_found"}')]
    sleep_calls.clear()
    assert exp_mod.restore_db_from_worker(local_db, "https://worker.test", "sec") == "absent"
    assert sleep_calls == []

    # Case B: 503 x3 -> retries with (2.0, 5.0) -> "error"
    scripted_responses[:] = [_FakeResp(503), _FakeResp(503), _FakeResp(503)]
    sleep_calls.clear()
    assert exp_mod.restore_db_from_worker(local_db, "https://worker.test", "sec") == "error"
    assert sleep_calls == [2.0, 5.0]

    # Case B2: timeout x3 -> retries with (2.0, 5.0) -> "error"
    scripted_responses[:] = [httpx.ReadTimeout("t1"), httpx.ReadTimeout("t2"), httpx.ReadTimeout("t3")]
    sleep_calls.clear()
    assert exp_mod.restore_db_from_worker(local_db, "https://worker.test", "sec") == "error"
    assert sleep_calls == [2.0, 5.0]

    # Case C: 503 then 200 (valid gzipped SQLite) -> 1 retry (2.0s) -> "restored" and DB replaced
    scripted_responses[:] = [_FakeResp(503), _FakeResp(200, valid_gz_bytes)]
    sleep_calls.clear()
    assert exp_mod.restore_db_from_worker(local_db, "https://worker.test", "sec") == "restored"
    assert sleep_calls == [2.0]
    with db_session(db_path=local_db, read_only=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM games WHERE game_id = 'sentinel_kv_row'").fetchone()[0] == 1

    # Case D: Corrupt payloads (bad gzip, non-SQLite header, empty 200, failed PRAGMA quick_check) -> "error"
    for bad_seq in (
        [_FakeResp(200, b"not-a-gzip-stream")],
        [_FakeResp(200, gzip.compress(b"plain text not sqlite"))],
        [_FakeResp(200, b""), _FakeResp(200, b""), _FakeResp(200, b"")],
        [_FakeResp(200, corrupt_sqlite_gz)],
    ):
        scripted_responses[:] = list(bad_seq)
        sleep_calls.clear()
        assert exp_mod.restore_db_from_worker(local_db, "https://worker.test", "sec") == "error"

    # End-to-end /api/sync integration tests
    sync_db = tmp_path / "api_sync.db"
    init_db(db_path=sync_db)
    monkeypatch.setenv("SYNC_SECRET", "top-secret")
    monkeypatch.setenv("CF_WORKER_URL", "https://worker.test")

    sync_calls: list[str] = []
    push_calls: list[str] = []
    monkeypatch.setattr(exp_mod, "run_cloud_sync", lambda db_path=None: (sync_calls.append("sync"), {"ok": 1})[1])
    monkeypatch.setattr(
        exp_mod,
        "build_static_bundle",
        lambda db_path=None: ({"meta.json": {"exported_at": "2026-12-05T08:30:00+00:00"}}, {"exported_at": "2026-12-05T08:30:00+00:00"}),
    )
    monkeypatch.setattr(
        exp_mod,
        "push_bundle_to_worker",
        lambda db_path, files, url, secret: (push_calls.append("push"), True)[1],
    )

    client = TestClient(create_app(db_path=sync_db))
    auth = {"Authorization": "Bearer top-secret"}

    # 1. 404 -> "absent" -> sync runs & pushes (restored_from_kv=False, pushed_to_kv=True)
    scripted_responses[:] = [_FakeResp(404)]
    sync_calls.clear()
    push_calls.clear()
    r404 = client.post("/api/cloud-sync", headers=auth)
    assert r404.status_code == 200
    body404 = r404.json()
    assert body404["status"] == "ok"
    assert body404["restored_from_kv"] is False
    assert body404["pushed_to_kv"] is True
    assert len(sync_calls) == 1 and len(push_calls) == 1

    # 2. 503 x3 -> "error" -> 503 response, 0 calls to run_cloud_sync & 0 calls to push_bundle_to_worker
    scripted_responses[:] = [_FakeResp(503), _FakeResp(503), _FakeResp(503)]
    sync_calls.clear()
    push_calls.clear()
    r503 = client.post("/api/cloud-sync", headers=auth)
    assert r503.status_code == 503
    assert r503.json() == {"status": "error", "reason": "kv_restore_failed"}
    assert sync_calls == []
    assert push_calls == []

    # 3. 503 then 200 -> "restored" -> 200 OK, restored_from_kv=True, pushed_to_kv=True
    scripted_responses[:] = [_FakeResp(503), _FakeResp(200, valid_gz_bytes)]
    sync_calls.clear()
    push_calls.clear()
    r_ok = client.post("/api/cloud-sync", headers=auth)
    assert r_ok.status_code == 200
    body_ok = r_ok.json()
    assert body_ok["status"] == "ok"
    assert body_ok["restored_from_kv"] is True
    assert body_ok["pushed_to_kv"] is True
    assert len(sync_calls) == 1 and len(push_calls) == 1

    # 4. Corrupt payload -> "error" -> 503 response, 0 calls to push_bundle_to_worker
    scripted_responses[:] = [_FakeResp(200, b"corrupt-bytes")]
    sync_calls.clear()
    push_calls.clear()
    r_bad = client.post("/api/cloud-sync", headers=auth)
    assert r_bad.status_code == 503
    assert r_bad.json() == {"status": "error", "reason": "kv_restore_failed"}
    assert sync_calls == []
    assert push_calls == []

    # 5. Background mode (used by CF Worker cron): 503 x3 still aborts with 0 sync/push calls
    import threading
    scripted_responses[:] = [_FakeResp(503), _FakeResp(503), _FakeResp(503)]
    sync_calls.clear()
    push_calls.clear()
    r_bg = client.post("/api/cloud-sync?background=true", headers=auth)
    assert r_bg.status_code == 202
    for th in threading.enumerate():
        if th.name == "cloud-sync-worker":
            th.join(timeout=5.0)
    assert sync_calls == []
    assert push_calls == []


def test_nba_injury_oos_v3_weights_075_015_and_prefetch_cutoff(monkeypatch) -> None:
    """
    OOS v3 NBA injury weights (0.75/0.25, ramp_lo=0.15, q=0.42):
      - Constants pinned (NBA_INJURY_SEASON_WEIGHT=0.75, NBA_INJURY_RAMP_LO=0.15, NBA_INJURY_RAMP_HI=0.85,
        NBA_INJURY_MODEL_VERSION bumped).
      - Cutoff at 0.15 applies uniformly across estimate_nba_injury_impact, _prefetch_nba_l10_presence,
        and nba_injury_snapshots.l10_source: gp_ratio < 0.15 -> 0.0 & skipped; gp_ratio in [0.15, 0.25) ->
        non-zero, prefetched, and l10_source='gamelog'.
      - NFL and NHL GP cutoffs remain strictly untouched at 0.25.
    """
    import pytest
    import ingestors.injuries as inj_mod

    assert inj_mod.NBA_INJURY_SEASON_WEIGHT == pytest.approx(0.75)
    assert inj_mod.NBA_INJURY_RAMP_LO == pytest.approx(0.15)
    assert inj_mod.NBA_INJURY_RAMP_HI == pytest.approx(0.85)
    assert inj_mod.NBA_INJURY_MODEL_VERSION != "1fd78a4"

    team = "Memphis Grizzlies"
    team_dates = [f"2026-12-{d:02d}" for d in (2, 1)] + [f"2026-11-{d:02d}" for d in (29, 27, 25, 23, 21, 19, 18, 16)]
    usage: dict[str, dict[str, object]] = {
        f"filler{i}": {"min": 22.0, "pts": 10.0, "gp": 22.0, "gmsc": 8.0, "team": "Boston Celtics"}
        for i in range(55)
    }
    usage.update(
        {
            "teamanchor": {"min": 30.0, "pts": 15.0, "gp": 22.0, "gmsc": 12.0, "team": team},
            "belowcutoff": {"min": 28.0, "pts": 16.0, "gp": 3.0, "gmsc": 14.0, "team": team, "espn_id": "201"},  # 3/22=13.6% < 0.15
            "inbandplayer": {"min": 28.0, "pts": 16.0, "gp": 4.0, "gmsc": 14.0, "team": team, "espn_id": "202"},  # 4/22=18.2% in [0.15, 0.25)
            "corestar": {"min": 36.0, "pts": 25.0, "gp": 14.0, "gmsc": 20.0, "team": team, "espn_id": "203"},  # 14/22=63.6%
        }
    )

    payload = {
        "injuries": [
            {
                "displayName": team,
                "injuries": [
                    {
                        "status": "Out",
                        "date": "2026-12-05T14:00Z",
                        "shortComment": "Below Cutoff (knee) is out for Saturday.",
                        "athlete": {"id": "201", "displayName": "Below Cutoff", "position": {"abbreviation": "G"}},
                    },
                    {
                        "status": "Out",
                        "date": "2026-12-05T14:00Z",
                        "shortComment": "Inband Player (ankle) is out for Saturday.",
                        "athlete": {"id": "202", "displayName": "Inband Player", "position": {"abbreviation": "F"}},
                    },
                    {
                        "status": "Out",
                        "date": "2026-12-05T14:00Z",
                        "shortComment": "Core Star (calf) will be re-evaluated in two weeks.",
                        "athlete": {"id": "203", "displayName": "Core Star", "position": {"abbreviation": "F"}},
                    },
                ],
            }
        ]
    }

    fetched_ids: list[str] = []

    def _fake_gamelog(athlete_id: str, cache_tag: str = "") -> frozenset[str]:
        fetched_ids.append(athlete_id)
        if athlete_id == "202":
            return frozenset({"2026-12-02", "2026-12-01", "2026-11-29", "2026-11-27"})  # 4/10 L10
        if athlete_id == "203":
            return frozenset({"2026-11-21", "2026-11-19", "2026-11-18", "2026-11-16"})  # 4/10 L10
        return frozenset()

    monkeypatch.setattr(inj_mod, "_fetch_espn_nba_player_game_dates", _fake_gamelog)
    presence = inj_mod._prefetch_nba_l10_presence(payload, usage, {team: team_dates})

    # 3/22 (< 0.15) is NOT prefetched; 4/22 (>= 0.15) and 14/22 ARE prefetched
    assert "201" not in fetched_ids
    assert set(fetched_ids) == {"202", "203"}
    assert presence == {f"{team}|inbandplayer": (4, 10), f"{team}|corestar": (4, 10)}

    sink: list[dict[str, object]] = []
    ref_now = datetime(2026, 12, 5, 18, 0, tzinfo=timezone.utc)
    recs, _ = inj_mod.parse_espn_injuries(
        "NBA", payload, usage_lookup=usage, now=ref_now, nba_l10_presence=presence, snapshot_sink=sink
    )
    by_name = {str(r["player_name"]): r for r in sink}

    assert by_name["Below Cutoff"]["impact_points"] == 0.0
    assert by_name["Below Cutoff"]["l10_source"] is None

    # 4/22 = 0.1818 -> season_exp = (4/22 - 0.15) / 0.70 = 0.04545; l10_exp = 0.40; exp = 0.75*0.04545 + 0.25*0.40 = 0.13409
    raw_inband = (28.0 / 36.0) * (0.14 * 14.0)
    exp_inband = 0.75 * ((4.0 / 22.0 - 0.15) / 0.70) + 0.25 * 0.40
    assert by_name["Inband Player"]["impact_points"] == pytest.approx(round(raw_inband * exp_inband, 2), abs=0.01)
    assert by_name["Inband Player"]["l10_source"] == "gamelog"

    # 14/22 = 0.6364 -> season_exp = (14/22 - 0.15) / 0.70 = 0.69481; l10_exp = 0.40; exp = 0.75*0.69481 + 0.25*0.40 = 0.62110
    raw_core = (36.0 / 36.0) * (0.14 * 20.0)
    exp_core = 0.75 * ((14.0 / 22.0 - 0.15) / 0.70) + 0.25 * 0.40
    assert by_name["Core Star"]["impact_points"] == pytest.approx(round(raw_core * exp_core, 2), abs=0.01)
    assert by_name["Core Star"]["model_version"] == inj_mod.NBA_INJURY_MODEL_VERSION
    assert len(recs) == 2

    # NFL and NHL 0.25 GP cutoffs remain strictly untouched (gp_ratio = 0.20 < 0.25 -> 0.0)
    nfl_qb_usage = {"team_gp": 10, "qbs": {"lowgpqb": {"gp": 2, "dropbacks": 60, "games_missed": 1}}}
    assert (
        inj_mod.estimate_nfl_injury_impact(
            "QB", "Out", "out with ankle", is_recent=True, player_name="Lowgp Qb", team_qb_usage=nfl_qb_usage
        )
        == 0.0
    )
    nhl_usage = {"lowgpskater|F": {"ppg": 1.1, "toi_min": 20.0, "gp": 4.0}}
    assert (
        inj_mod.estimate_nhl_injury_impact(
            "Lowgp Skater", "C", "Out", nhl_usage, is_recent=True, report_age_days=1.0, league_games_played=20.0
        )
        == 0.0
    )


def test_nba_totals_shrinkage_085_088_100_and_option_a_1of3_skip_guardrail(tmp_path: Path, monkeypatch) -> None:
    """
    OOS NBA totals calibration & Option A guardrail:
      1. Full-game NBA totals shrinkage updated to (0.85, 0.88, 1.00); NBA spread shrinkage (0.78 / 0.75) untouched.
      2. Full-game NBA totals 1/3 (fair-only, no RLM/Sharp) -> SKIP in /api/signals/active AND None in evaluate_total_matchup.
      3. Full-game NBA totals 2/3 (fair + RLM) -> PICK (not SKIP) in BOTH /api/signals/active AND evaluate_total_matchup.
      4. NFL 1/3 total, NHL 1/3 total, NBA 1H 1/3 total, and NBA 1/3 spread remain untouched (MAYBE / logged Tier 2).
    """
    import pytest
    from fastapi.testclient import TestClient

    import api.server as srv
    from engine.evaluator import evaluate_total_matchup, totals_allow_tier2_fair_only
    from engine.fair_line import (
        NBA_NET_RATING_SHRINKAGE,
        NBA_PACE_SHRINKAGE,
        NBA_TOTAL_DEF_SHRINKAGE,
        NBA_TOTAL_OFF_SHRINKAGE,
        NBA_TOTAL_PACE_SHRINKAGE,
        FairLineResult,
        calculate_nba_fair_line,
    )
    from engine.market_signals import MarketSignalResult

    # 1. Exact named constants & spread invariance
    # T1 (2026-12-14): 0.85/0.88 -> 1.00/1.00 (nested OOS validation/nba_totals_shrink_postsos_oos_results.json)
    assert NBA_TOTAL_OFF_SHRINKAGE == pytest.approx(1.00)
    assert NBA_TOTAL_DEF_SHRINKAGE == pytest.approx(1.00)
    assert NBA_TOTAL_PACE_SHRINKAGE == pytest.approx(1.00)
    assert NBA_NET_RATING_SHRINKAGE == pytest.approx(0.78)
    assert NBA_PACE_SHRINKAGE == pytest.approx(0.75)

    det = {"team": "Detroit Pistons", "off_metric": 111.72, "def_metric": 108.07, "net_metric": 3.65, "pace_or_tempo": 99.24, "rest_days": 2}
    bos = {"team": "Boston Celtics", "off_metric": 112.13, "def_metric": 106.87, "net_metric": 5.25, "pace_or_tempo": 98.19, "rest_days": 2}
    fl_bos_det = calculate_nba_fair_line(
        det, bos, home_injury_impact=1.89, away_injury_impact=0.0,
        league_avg_rtg=111.83, league_avg_pace=100.70, league_avg_game_injury=1.35,
    )
    # Spread math unchanged: (3.65 - 5.25) * 0.78 * ((0.75*98.715 + 0.25*99.2)/100) + 1.7 - 1.89 = -1.42 -> +1.42
    assert fl_bos_det.fair_home_spread == pytest.approx(1.42, abs=0.02)
    # Total: 218.1 (0.72/0.75/0.85) -> 216.9 (0.85/0.88/1.00) -> 216.4 (T1 1.00/1.00/1.00)
    assert fl_bos_det.fair_total == pytest.approx(216.4, abs=0.1)

    # 2. Shared helper parity (NBA full + 1H both require market confirmation; NFL/NHL unchanged)
    assert totals_allow_tier2_fair_only("NBA", is_1h=False) is False
    assert totals_allow_tier2_fair_only("NBA", is_1h=True) is False
    assert totals_allow_tier2_fair_only("NFL", is_1h=False) is True
    assert totals_allow_tier2_fair_only("NFL", is_1h=True) is True
    assert totals_allow_tier2_fair_only("NHL", is_1h=False) is True

    def _mk_mkt(line: float, rlm: bool = False, rlm_side: str | None = None) -> MarketSignalResult:
        return MarketSignalResult(
            bookmaker="consensus",
            opening_home_line=line,
            current_home_line=line,
            line_move=0.0,
            rlm_detected=rlm,
            rlm_side=rlm_side,
            sharp_money_detected=False,
            sharp_side=None,
            home_bets_pct=50.0,
            away_bets_pct=50.0,
            home_money_pct=50.0,
            away_money_pct=50.0,
            money_diff_pct=0.0,
            injury_shock=False,
            key_number_crossed=None,
            current_home_odds=-110.0,
            current_away_odds=-110.0,
        )

    def _mk_fair(sport: str, fair_tot: float, lam_h: float | None = None, lam_a: float | None = None) -> FairLineResult:
        comps = {"lambda_home": lam_h, "lambda_away": lam_a} if sport == "NHL" else {}
        return FairLineResult(
            sport=sport,
            home_team="Home",
            away_team="Away",
            fair_home_spread=-2.0,
            expected_home_margin=2.0,
            fair_total=fair_tot,
            home_rest_days=2,
            away_rest_days=2,
            rest_adjustment=0.0,
            home_injury_flag=False,
            away_injury_flag=False,
            components=comps,
        )

    # 3. engine/evaluator.py: NBA full-game & 1H 1/3 total -> None; 2/3 (fair+RLM) -> logged; NFL/NHL 1/3 -> logged
    nba_game = {"game_id": "nba_1", "sport": "NBA", "home_team": "Detroit Pistons", "away_team": "Boston Celtics", "commence_time": "2026-12-06T00:30:00+00:00"}
    assert evaluate_total_matchup(nba_game, _mk_fair("NBA", 216.9), _mk_mkt(206.5), market_type="totals") is None
    sig_2of3 = evaluate_total_matchup(
        nba_game, _mk_fair("NBA", 216.9), _mk_mkt(206.5, rlm=True, rlm_side="over"), market_type="totals"
    )
    assert sig_2of3 is not None and sig_2of3.tier == 1

    assert evaluate_total_matchup(nba_game, _mk_fair("NBA", 112.0), _mk_mkt(104.0), market_type="totals_1h") is None
    sig_nba_1h_2of3 = evaluate_total_matchup(
        nba_game, _mk_fair("NBA", 112.0), _mk_mkt(104.0, rlm=True, rlm_side="over"), market_type="totals_1h"
    )
    assert sig_nba_1h_2of3 is not None and sig_nba_1h_2of3.tier == 1

    nfl_game = {"game_id": "nfl_1", "sport": "NFL", "home_team": "Buffalo Bills", "away_team": "Miami Dolphins", "commence_time": "2026-12-06T18:00:00+00:00"}
    sig_nfl = evaluate_total_matchup(nfl_game, _mk_fair("NFL", 49.0), _mk_mkt(43.0), market_type="totals")
    assert sig_nfl is not None and sig_nfl.tier == 2

    nhl_game = {"game_id": "nhl_1", "sport": "NHL", "home_team": "Boston Bruins", "away_team": "Toronto Maple Leafs", "commence_time": "2026-12-06T00:00:00+00:00"}
    sig_nhl = evaluate_total_matchup(nhl_game, _mk_fair("NHL", 6.9, lam_h=3.6, lam_a=3.3), _mk_mkt(5.5), market_type="totals")
    assert sig_nhl is not None and sig_nhl.tier == 2

    # 4. api/server.py (/api/signals/active): exact parity with evaluator.py on NBA 1/3 total -> SKIP, 2/3 -> PICK, NBA 1/3 spread -> MAYBE
    db_file = tmp_path / "nba_tot_guard.db"
    init_db(db_path=db_file)
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    tip_iso = (now_dt + timedelta(hours=6)).isoformat()
    with db_session(db_path=db_file) as conn:
        conn.executemany(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, ?, ?, ?, ?, 'scheduled')",
            [
                ("nba_tot_1of3", "NBA", "Detroit Pistons", "Boston Celtics", tip_iso),
                ("nba_tot_2of3", "NBA", "New York Knicks", "Washington Wizards", tip_iso),
            ],
        )
        conn.executemany(
            "INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, net_metric, pace_or_tempo, rest_days, injury_flag) VALUES ('NBA', ?, ?, ?, ?, ?, ?, 2, 0)",
            [
                ("Detroit Pistons", now_iso, 111.72, 108.07, 3.65, 99.24),
                ("Boston Celtics", now_iso, 112.13, 106.87, 5.25, 98.19),
                ("New York Knicks", now_iso, 116.0, 114.0, 2.0, 101.0),
                ("Washington Wizards", now_iso, 115.0, 117.0, -2.0, 102.0),
            ],
        )
        # Totals snapshots: 1of3 has huge +10 pt edge with NO RLM/Sharp; 2of3 has +10 pt edge WITH RLM toward over
        conn.executemany(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES (?, ?, 'consensus', ?, ?, -110, ?, -110, ?, 0)",
            [
                ("nba_tot_1of3", (now_dt - timedelta(hours=2)).isoformat(), "totals", 206.5, 206.5, 1),
                ("nba_tot_1of3", now_iso, "totals", 206.5, 206.5, 0),
                ("nba_tot_1of3", (now_dt - timedelta(hours=2)).isoformat(), "spreads", 6.5, -6.5, 1),
                ("nba_tot_1of3", now_iso, "spreads", 6.5, -6.5, 0),
                ("nba_tot_2of3", (now_dt - timedelta(hours=2)).isoformat(), "totals", 220.0, 220.0, 1),
                ("nba_tot_2of3", now_iso, "totals", 222.0, 222.0, 0),  # +2.0 move toward OVER while public on UNDER -> RLM OVER
            ],
        )
        conn.executemany(
            "INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct) VALUES (?, ?, 'action_network', ?, ?, ?, ?, ?)",
            [
                ("nba_tot_1of3", now_iso, "totals", 60.0, 40.0, 58.0, 42.0),
                ("nba_tot_1of3", now_iso, "spreads", 50.0, 50.0, 50.0, 50.0),
                ("nba_tot_2of3", now_iso, "totals", 30.0, 70.0, 55.0, 45.0),  # 30% bets / 55% money on OVER -> RLM + Sharp
            ],
        )

    client = TestClient(srv.create_app(db_path=db_file))
    r_tot = client.get("/api/signals/active?sport=NBA&market=totals")
    assert r_tot.status_code == 200
    by_gid = {s["game_id"]: s for s in r_tot.json()["signals"]}
    assert by_gid["nba_tot_1of3"]["verdict"] == "SKIP"
    assert by_gid["nba_tot_1of3"]["tier"] == 0
    assert by_gid["nba_tot_1of3"]["stake_units"] == 0.0
    assert by_gid["nba_tot_1of3"]["verdict_reason"].startswith("Totales NBA requieren confirmación de mercado")
    assert by_gid["nba_tot_2of3"]["verdict"] in ("PICK", "MAYBE")
    assert by_gid["nba_tot_2of3"]["tier"] == 1

    # NBA 1/3 spread remains unaffected (MAYBE, tier 2)
    r_sp = client.get("/api/signals/active?sport=NBA&market=spreads")
    assert r_sp.status_code == 200
    sp_by_gid = {s["game_id"]: s for s in r_sp.json()["signals"]}
    assert sp_by_gid["nba_tot_1of3"]["verdict"] == "MAYBE"
    assert sp_by_gid["nba_tot_1of3"]["tier"] == 2

    # A SKIP verdict (e.g. EV <= 0) never exports a non-zero tier / stake (was tier 2 / 0.5u on a SKIP)
    import dataclasses as _dc

    real_verdict = srv.compute_signal_verdict
    monkeypatch.setattr(
        srv,
        "compute_signal_verdict",
        lambda **kw: _dc.replace(real_verdict(**kw), verdict="SKIP"),
    )
    sp_skip = {s["game_id"]: s for s in client.get("/api/signals/active?sport=NBA&market=spreads").json()["signals"]}
    assert sp_skip["nba_tot_1of3"]["verdict"] == "SKIP"
    assert sp_skip["nba_tot_1of3"]["tier"] == 0 and sp_skip["nba_tot_1of3"]["stake_units"] == 0.0


def test_nba_1h_totals_scale_050_and_1of3_skip_guardrail(tmp_path: Path) -> None:
    """
    OOS NBA 1H totals calibration & extended Option A guardrail (validation/nba_1h_totals_oos_results.json):
      1. NBA_1H_TOTAL_SCALE calibrated to 0.50 (down from 0.51); NBA_1H_SPREAD_SCALE=0.54 & NFL_1H_TOTAL_SCALE=0.49 unchanged.
      2. Without team_half_profiles (Render cloud mode), NBA 1H fair total == round(full_fair * 0.50, 1).
      3. NBA 1H total 1/3 (fair-only) -> SKIP (tier 0, stake 0.0, market-confirmation note) in /api/signals/active
         AND None in evaluate_total_matchup.
      4. NBA 1H total 2/3 (fair + RLM/Sharp) -> PICK/MAYBE (not SKIP, tier 1) in BOTH /api/signals/active and evaluator.py.
      5. NBA 1H spread 1/3, NFL 1H total 1/3, and NHL full total 1/3 remain untouched (MAYBE / logged Tier 2).
    """
    import pytest
    from fastapi.testclient import TestClient

    import api.server as srv
    from engine.evaluator import evaluate_total_matchup, totals_allow_tier2_fair_only
    from engine.fair_line import (
        NBA_1H_SPREAD_SCALE,
        NBA_1H_TOTAL_SCALE,
        NFL_1H_TOTAL_SCALE,
        FairLineResult,
        calculate_first_half_fair_line,
        calculate_nba_fair_line,
    )
    from engine.market_signals import MarketSignalResult

    # 1. Exact constants & Render no-profile scaling math
    assert NBA_1H_TOTAL_SCALE == pytest.approx(0.50)
    assert NBA_1H_SPREAD_SCALE == pytest.approx(0.54)
    assert NFL_1H_TOTAL_SCALE == pytest.approx(0.49)
    assert totals_allow_tier2_fair_only("NBA", is_1h=True) is False
    assert totals_allow_tier2_fair_only("NFL", is_1h=True) is True
    assert totals_allow_tier2_fair_only("NHL", is_1h=False) is True

    det = {"team": "Detroit Pistons", "off_metric": 111.72, "def_metric": 108.07, "net_metric": 3.65, "pace_or_tempo": 99.24, "rest_days": 2}
    bos = {"team": "Boston Celtics", "off_metric": 112.13, "def_metric": 106.87, "net_metric": 5.25, "pace_or_tempo": 98.19, "rest_days": 2}
    fl_full = calculate_nba_fair_line(
        det, bos, home_injury_impact=1.89, away_injury_impact=0.0,
        league_avg_rtg=111.83, league_avg_pace=100.70, league_avg_game_injury=1.35,
    )
    fl_1h = calculate_first_half_fair_line(fl_full, None, None)
    assert fl_1h.fair_total == pytest.approx(round(float(fl_full.fair_total) * 0.50, 1))
    assert fl_1h.components["has_1h_profile"] == 0.0
    assert fl_1h.components["total_scale"] == pytest.approx(0.50)

    def _mk_mkt(line: float, rlm: bool = False, rlm_side: str | None = None, sharp: bool = False, sharp_side: str | None = None) -> MarketSignalResult:
        return MarketSignalResult(
            bookmaker="consensus",
            opening_home_line=line,
            current_home_line=line,
            line_move=0.0,
            rlm_detected=rlm,
            rlm_side=rlm_side,
            sharp_money_detected=sharp,
            sharp_side=sharp_side,
            home_bets_pct=50.0,
            away_bets_pct=50.0,
            home_money_pct=50.0,
            away_money_pct=50.0,
            money_diff_pct=0.0,
            injury_shock=False,
            key_number_crossed=None,
            current_home_odds=-110.0,
            current_away_odds=-110.0,
        )

    def _mk_fair(sport: str, fair_tot: float, lam_h: float | None = None, lam_a: float | None = None) -> FairLineResult:
        comps = {"lambda_home": lam_h, "lambda_away": lam_a} if sport == "NHL" else {}
        return FairLineResult(
            sport=sport,
            home_team="Home",
            away_team="Away",
            fair_home_spread=-2.0,
            expected_home_margin=2.0,
            fair_total=fair_tot,
            home_rest_days=2,
            away_rest_days=2,
            rest_adjustment=0.0,
            home_injury_flag=False,
            away_injury_flag=False,
            components=comps,
        )

    # 2. Evaluator unit checks: NBA 1H 1/3 -> None; NBA 1H 2/3 (RLM or Sharp) -> Tier 1; NFL 1H 1/3 & NHL 1/3 -> Tier 2
    nba_g = {"game_id": "nba_1h_u1", "sport": "NBA", "home_team": "Detroit Pistons", "away_team": "Boston Celtics", "commence_time": "2026-12-06T00:30:00+00:00"}
    assert evaluate_total_matchup(nba_g, _mk_fair("NBA", 108.5), _mk_mkt(104.0), market_type="totals_1h") is None
    sig_nba_1h_rlm = evaluate_total_matchup(
        nba_g, _mk_fair("NBA", 108.5), _mk_mkt(104.0, rlm=True, rlm_side="over"), market_type="totals_1h"
    )
    assert sig_nba_1h_rlm is not None and sig_nba_1h_rlm.tier == 1
    sig_nba_1h_sharp = evaluate_total_matchup(
        nba_g, _mk_fair("NBA", 108.5), _mk_mkt(104.0, sharp=True, sharp_side="over"), market_type="totals_1h"
    )
    assert sig_nba_1h_sharp is not None and sig_nba_1h_sharp.tier == 1

    nfl_g = {"game_id": "nfl_1h_u1", "sport": "NFL", "home_team": "Buffalo Bills", "away_team": "Miami Dolphins", "commence_time": "2026-12-06T18:00:00+00:00"}
    sig_nfl_1h = evaluate_total_matchup(nfl_g, _mk_fair("NFL", 25.0), _mk_mkt(21.0), market_type="totals_1h")
    assert sig_nfl_1h is not None and sig_nfl_1h.tier == 2

    nhl_g = {"game_id": "nhl_u1", "sport": "NHL", "home_team": "Boston Bruins", "away_team": "Toronto Maple Leafs", "commence_time": "2026-12-06T00:00:00+00:00"}
    sig_nhl = evaluate_total_matchup(nhl_g, _mk_fair("NHL", 6.9, lam_h=3.6, lam_a=3.3), _mk_mkt(5.5), market_type="totals")
    assert sig_nhl is not None and sig_nhl.tier == 2

    # 3. API server parity (/api/signals/active): NBA 1H 1/3 -> SKIP, 2/3 -> PICK; NBA 1H spread & NFL 1H total -> MAYBE
    db_file = tmp_path / "nba_1h_guard.db"
    init_db(db_path=db_file)
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    tip_iso = (now_dt + timedelta(hours=6)).isoformat()
    with db_session(db_path=db_file) as conn:
        conn.executemany(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, ?, ?, ?, ?, 'scheduled')",
            [
                ("nba_1h_1of3", "NBA", "Detroit Pistons", "Boston Celtics", tip_iso),
                ("nba_1h_2of3", "NBA", "New York Knicks", "Washington Wizards", tip_iso),
                ("nfl_1h_1of3", "NFL", "Buffalo Bills", "Miami Dolphins", tip_iso),
            ],
        )
        conn.executemany(
            "INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, net_metric, pace_or_tempo, rest_days, injury_flag) VALUES (?, ?, ?, ?, ?, ?, ?, 2, 0)",
            [
                ("NBA", "Detroit Pistons", now_iso, 111.72, 108.07, 3.65, 99.24),
                ("NBA", "Boston Celtics", now_iso, 112.13, 106.87, 5.25, 98.19),
                ("NBA", "New York Knicks", now_iso, 116.0, 114.0, 2.0, 101.0),
                ("NBA", "Washington Wizards", now_iso, 115.0, 117.0, -2.0, 102.0),
                ("NFL", "Buffalo Bills", now_iso, 0.18, 0.05, 0.13, 66.0),
                ("NFL", "Miami Dolphins", now_iso, 0.12, 0.08, 0.04, 65.0),
            ],
        )
        conn.executemany(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES (?, ?, 'consensus', ?, ?, -110, ?, -110, ?, 0)",
            [
                # NBA 1H 1/3 total (fair ~108.5 vs 102.0 -> huge fair edge, no RLM/Sharp)
                ("nba_1h_1of3", (now_dt - timedelta(hours=2)).isoformat(), "totals_1h", 102.0, 102.0, 1),
                ("nba_1h_1of3", now_iso, "totals_1h", 102.0, 102.0, 0),
                # NBA 1H 1/3 spread (fair ~+0.8 vs +5.5 -> large fair edge, no RLM/Sharp -> must stay MAYBE)
                ("nba_1h_1of3", (now_dt - timedelta(hours=2)).isoformat(), "spreads_1h", 5.5, -5.5, 1),
                ("nba_1h_1of3", now_iso, "spreads_1h", 5.5, -5.5, 0),
                # NBA 1H 2/3 total (fair ~115.8 vs 108.0 -> +1.5 move toward OVER while public on UNDER -> RLM + Sharp)
                ("nba_1h_2of3", (now_dt - timedelta(hours=2)).isoformat(), "totals_1h", 106.5, 106.5, 1),
                ("nba_1h_2of3", now_iso, "totals_1h", 108.0, 108.0, 0),
                # NFL 1H 1/3 total (fair ~24.8 vs 20.5 -> large fair edge, no RLM/Sharp -> must stay MAYBE)
                ("nfl_1h_1of3", (now_dt - timedelta(hours=2)).isoformat(), "totals_1h", 20.5, 20.5, 1),
                ("nfl_1h_1of3", now_iso, "totals_1h", 20.5, 20.5, 0),
            ],
        )
        conn.executemany(
            "INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct) VALUES (?, ?, 'action_network', ?, ?, ?, ?, ?)",
            [
                ("nba_1h_1of3", now_iso, "totals_1h", 55.0, 45.0, 54.0, 46.0),
                ("nba_1h_1of3", now_iso, "spreads_1h", 50.0, 50.0, 50.0, 50.0),
                ("nba_1h_2of3", now_iso, "totals_1h", 30.0, 70.0, 56.0, 44.0),
                ("nfl_1h_1of3", now_iso, "totals_1h", 52.0, 48.0, 51.0, 49.0),
            ],
        )

    client = TestClient(srv.create_app(db_path=db_file))

    # NBA totals_1h: 1/3 -> SKIP with exact guardrail note; 2/3 -> PICK/MAYBE tier 1
    r_nba_t1h = client.get("/api/signals/active?sport=NBA&market=totals_1h")
    assert r_nba_t1h.status_code == 200
    by_gid = {s["game_id"]: s for s in r_nba_t1h.json()["signals"]}
    assert by_gid["nba_1h_1of3"]["verdict"] == "SKIP"
    assert by_gid["nba_1h_1of3"]["tier"] == 0
    assert by_gid["nba_1h_1of3"]["stake_units"] == 0.0
    assert by_gid["nba_1h_1of3"]["notes"] == "Totales NBA requieren confirmación de mercado (RLM o Sharp Money)"
    assert by_gid["nba_1h_2of3"]["verdict"] in ("PICK", "MAYBE")
    assert by_gid["nba_1h_2of3"]["tier"] == 1

    # NBA spreads_1h: 1/3 untouched (MAYBE, tier 2)
    r_nba_s1h = client.get("/api/signals/active?sport=NBA&market=spreads_1h")
    assert r_nba_s1h.status_code == 200
    s1h_map = {s["game_id"]: s for s in r_nba_s1h.json()["signals"]}
    assert s1h_map["nba_1h_1of3"]["verdict"] == "MAYBE"
    assert s1h_map["nba_1h_1of3"]["tier"] == 2

    # NFL totals_1h: 1/3 untouched (MAYBE, tier 2)
    r_nfl_t1h = client.get("/api/signals/active?sport=NFL&market=totals_1h")
    assert r_nfl_t1h.status_code == 200
    nfl_t1h_map = {s["game_id"]: s for s in r_nfl_t1h.json()["signals"]}
    assert nfl_t1h_map["nfl_1h_1of3"]["verdict"] == "MAYBE"
    assert nfl_t1h_map["nfl_1h_1of3"]["tier"] == 2







def test_nba_cloud_espn_results_ridge_sos_ramp_sync_and_blend(tmp_path: Path) -> None:
    """Cloud NBA opponent-adjusted ridge on ESPN scoreboard results (no stats.nba.com), validated OOS."""
    import json as _json
    import random
    from datetime import date as _date

    from engine.ridge_ratings import solve_nba_espn_results_net_rating, solve_nba_espn_results_off_def
    from ingestors import stats_nba as sn

    # 1) Pinned production constants == OOS-selected config in validation JSON
    res_json = _json.loads(Path("validation/nba_cloud_ridge_oos_results.json").read_text(encoding="utf-8"))
    pc = res_json["production_config"]
    assert (pc["alpha"], pc["half_life_days"], pc["base_weight"], pc["ridge_weight"], pc["ramp_games"]) == (
        sn.NBA_CLOUD_RIDGE_ALPHA,
        sn.NBA_CLOUD_RIDGE_HALF_LIFE_DAYS,
        sn.NBA_CLOUD_RIDGE_BASE_WEIGHT,
        sn.NBA_CLOUD_RIDGE_WEIGHT,
        sn.NBA_CLOUD_RIDGE_RAMP_GAMES,
    ) == (20.0, 60.0, 0.5, 1.2, 20.0)
    assert res_json["parity_vs_production"]["spread_max_abs_diff"] == 0.0
    for rule in ("nested_walk_forward_pooled_rule", "nested_walk_forward_minimax_rule"):
        pooled = res_json[rule]["pooled"]
        assert pooled["paired_vs_close"]["ci_95"][1] < 0.0
        assert pooled["paired_vs_final"]["ci_95"][1] < 0.0
        assert pooled["paired_vs_close_big_spreads"]["ci_95"][1] < 0.0
    assert pc["in_sample_metrics"]["mae_vs_close"] < res_json["all_seasons_base"]["mae_vs_close"]
    assert pc["in_sample_metrics"]["slope_close_minus_fair_on_close"] < res_json["all_seasons_base"]["slope_close_minus_fair_on_close"]
    assert max(pc["in_sample_segment_deltas_vs_close"].values()) < 0.0

    # 2) Solver recovers true ratings + HCA on a noise-free round robin; neutral rows carry no HCA
    rng = random.Random(7)
    teams = [f"T{i}" for i in range(8)]
    true = {t: v for t, v in zip(teams, [8.0, 5.0, 2.0, 0.5, -0.5, -2.0, -5.0, -8.0])}
    results = []
    day = _date(2026, 10, 22)
    for rnd in range(4):
        for h in teams:
            for a in teams:
                if h == a:
                    continue
                neutral = rng.random() < 0.1
                margin = true[h] - true[a] + (0.0 if neutral else 3.0)
                results.append(
                    {"game_date": (day + timedelta(days=rnd)).isoformat(), "home_team": h, "away_team": a,
                     "home_score": 110.0 + margin / 2.0, "away_score": 110.0 - margin / 2.0, "is_neutral": neutral}
                )
    ridge = solve_nba_espn_results_net_rating(results, team_pace={t: 100.0 for t in teams}, alpha=1e-6)
    for t in teams:
        assert abs(ridge[t] - true[t]) < 0.05
    shrunk = solve_nba_espn_results_net_rating(results, team_pace={t: 100.0 for t in teams}, alpha=20.0, half_life_days=60.0)
    assert 0.0 < shrunk["T0"] < ridge["T0"] and abs(sum(shrunk.values())) < 0.05
    assert solve_nba_espn_results_net_rating(results[:10], alpha=20.0) == {}  # < min_games

    # 3) Strength of schedule: same +2 avg margin, but X faced only strong teams and Y only weak teams
    sos = []
    strong, weak = ["S1", "S2"], ["W1", "W2"]
    for i in range(12):
        d_s = (day + timedelta(days=i)).isoformat()
        sos.append({"game_date": d_s, "home_team": strong[i % 2], "away_team": weak[i % 2], "home_score": 120, "away_score": 105, "is_neutral": True})
        sos.append({"game_date": d_s, "home_team": "X", "away_team": strong[(i + 1) % 2], "home_score": 112, "away_score": 110, "is_neutral": True})
        sos.append({"game_date": d_s, "home_team": "Y", "away_team": weak[(i + 1) % 2], "home_score": 112, "away_score": 110, "is_neutral": True})
    sos_r = solve_nba_espn_results_net_rating(sos, alpha=1.0)
    assert sos_r["X"] > sos_r["Y"] + 5.0

    # 3PT shooting luck: identical margins, but a hot-shooting home side is credited less
    luck_rows = [dict(r, home_3pm=20, home_3pa=40, away_3pm=12, away_3pa=34) if r["home_team"] == "T7" else dict(r, home_3pm=13, home_3pa=36, away_3pm=13, away_3pa=36) for r in results]
    assert solve_nba_espn_results_net_rating(luck_rows, alpha=1e-6)["T7"] < ridge["T7"]

    # 4) Games-played ramp: 0 GP = ESPN byteam net, 10 GP = half, >= 20 GP = 0.5 * base + 1.2 * ridge
    assert sn.blend_nba_cloud_ridge_net(4.0, 2.0, 0) == 4.0
    assert sn.blend_nba_cloud_ridge_net(4.0, 2.0, 10) == round(0.5 * 4.0 + 0.5 * (0.5 * 4.0 + 1.2 * 2.0), 2)
    assert sn.blend_nba_cloud_ridge_net(4.0, 2.0, 20) == sn.blend_nba_cloud_ridge_net(4.0, 2.0, 60) == 4.4

    # 5) Scoreboard parser: regular-season finals only, neutral site + 3PT stats
    def _ev(eid, stype, done, neutral=False, hs="118", as_="104"):
        return {
            "id": eid, "season": {"year": 2027, "type": stype},
            "competitions": [{
                "status": {"type": {"completed": done}}, "neutralSite": neutral,
                "competitors": [
                    {"homeAway": "home", "team": {"displayName": "Boston Celtics"}, "score": hs,
                     "statistics": [{"name": "threePointFieldGoalsMade", "displayValue": "17"}, {"name": "threePointFieldGoalsAttempted", "displayValue": "41"}]},
                    {"homeAway": "away", "team": {"displayName": "Miami Heat"}, "score": as_,
                     "statistics": [{"name": "threePointFieldGoalsMade", "displayValue": "11"}, {"name": "threePointFieldGoalsAttempted", "displayValue": "35"}]},
                ],
            }],
        }

    parsed = sn.parse_espn_nba_scoreboard_results(
        [_ev("1", 2, True, neutral=True), _ev("2", 1, True), _ev("3", 2, False), _ev("4", 2, True, hs="0", as_="0")], "2026-12-03"
    )
    assert len(parsed) == 1
    p0 = parsed[0]
    assert (p0["espn_event_id"], p0["season"], p0["is_neutral"], p0["home_3pm"], p0["home_3pa"], p0["away_3pm"], p0["away_3pa"]) == ("1", 2027, 1, 17, 41, 11, 35)
    assert p0["home_team"] != p0["away_team"] and (p0["home_score"], p0["away_score"]) == (118, 104)

    # 6) Incremental season sync: full backfill once, then only the last 2 days + failed dates
    db_file = tmp_path / "ridge.db"
    init_db(db_path=db_file)
    calls: list[str] = []

    def _fake(d):
        calls.append(d.isoformat())
        if d.isoformat() == "2026-11-15":
            return None  # transient failure -> retried next sync
        return [_ev(f"e{d.isoformat()}", 2, True)] if d.day % 2 == 0 else []

    today = _date(2026, 12, 5)
    stored = sn.sync_espn_nba_season_results(db_path=db_file, today_et=today, fetch_day=_fake)
    assert len(calls) == (today - _date(2026, 10, 1)).days
    assert len(stored) == sum(1 for c in calls if int(c[-2:]) % 2 == 0 and c != "2026-11-15")
    calls.clear()
    stored2 = sn.sync_espn_nba_season_results(db_path=db_file, today_et=today, fetch_day=_fake)
    assert sorted(calls) == ["2026-11-15", "2026-12-03", "2026-12-04"]
    assert len(stored2) == len(stored)  # idempotent UPSERT

    # 7) apply_nba_cloud_ridge: net_metric re-rated by the Net ridge only (never derived from the new off/def);
    #    off_metric/def_metric move toward the totals SOS ridge (fair_total changes); pace untouched
    names = ["Boston Celtics", "Miami Heat", "Denver Nuggets", "Utah Jazz"]
    recs = [
        {"sport": "NBA", "team": n, "off_metric": o, "def_metric": d_, "net_metric": round(o - d_, 2), "pace_or_tempo": 99.0, "rest_days": 1}
        for n, o, d_ in zip(names, [118.0, 113.0, 116.0, 108.0], [110.0, 113.0, 112.0, 118.0])
    ]
    season_rows = []
    for i in range(40):
        h, a = names[i % 4], names[(i + 1 + i // 4) % 4]
        if h == a:
            continue
        season_rows.append({"game_date": (day + timedelta(days=i)).isoformat(), "home_team": h, "away_team": a,
                            "home_score": 115 + (5 if h in ("Boston Celtics", "Denver Nuggets") else -5), "away_score": 112, "is_neutral": 0})
    before = {r["team"]: dict(r) for r in recs}
    assert sn.apply_nba_cloud_ridge(recs, season_rows) == 4
    after = {r["team"]: r for r in recs}
    pace_map = {n: 99.0 for n in names}
    net_r = solve_nba_espn_results_net_rating(
        season_rows, team_pace=pace_map, alpha=sn.NBA_CLOUD_RIDGE_ALPHA, half_life_days=sn.NBA_CLOUD_RIDGE_HALF_LIFE_DAYS
    )
    od_r = solve_nba_espn_results_off_def(
        season_rows, team_pace=pace_map, alpha=sn.NBA_CLOUD_TOTAL_RIDGE_ALPHA, half_life_days=sn.NBA_CLOUD_TOTAL_RIDGE_HALF_LIFE_DAYS
    )
    gp = {n: sum(1 for g in season_rows if n in (g["home_team"], g["away_team"])) for n in names}
    for n in names:
        assert after[n]["pace_or_tempo"] == before[n]["pace_or_tempo"]
        assert after[n]["net_metric"] == sn.blend_nba_cloud_ridge_net(before[n]["net_metric"], net_r[n], gp[n])
        assert after[n]["off_metric"] == sn.blend_nba_cloud_total_rating(before[n]["off_metric"], od_r[n][0], gp[n])
        assert after[n]["def_metric"] == sn.blend_nba_cloud_total_rating(before[n]["def_metric"], od_r[n][1], gp[n])
    assert any(after[n]["net_metric"] != before[n]["net_metric"] for n in names)
    assert any(after[n]["off_metric"] != before[n]["off_metric"] for n in names)
    fl_b = calculate_nba_fair_line(before["Boston Celtics"], before["Utah Jazz"])
    fl_a = calculate_nba_fair_line(after["Boston Celtics"], after["Utah Jazz"])
    assert fl_a.fair_total != fl_b.fair_total
    assert fl_a.fair_home_spread != fl_b.fair_home_spread
    # The spread only reads net_metric: restoring byteam off/def leaves it bit-identical
    restored = {n: dict(after[n], off_metric=before[n]["off_metric"], def_metric=before[n]["def_metric"]) for n in names}
    assert calculate_nba_fair_line(restored["Boston Celtics"], restored["Utah Jazz"]).fair_home_spread == fl_a.fair_home_spread
    # Totals SOS failure keeps ESPN byteam off/def while the Net ridge still applies
    recs2 = [dict(r) for r in before.values()]
    orig_solver = sn.solve_nba_espn_results_off_def
    sn.solve_nba_espn_results_off_def = lambda *a, **k: {}  # type: ignore[assignment]
    try:
        assert sn.apply_nba_cloud_ridge(recs2, season_rows) == 4
    finally:
        sn.solve_nba_espn_results_off_def = orig_solver  # type: ignore[assignment]
    for r in recs2:
        assert (r["off_metric"], r["def_metric"]) == (before[r["team"]]["off_metric"], before[r["team"]]["def_metric"])
        assert r["net_metric"] == after[r["team"]]["net_metric"]
    assert sn.apply_nba_cloud_ridge(recs, []) == 0


def test_nba_cloud_totals_sos_ridge_solver_blend_and_oos_artifact() -> None:
    """Cloud NBA totals SOS: opponent-adjusted OffRtg/DefRtg ridge on ESPN finals, ramp blend, nested OOS artifact."""
    import json as _json
    import random
    from datetime import date as _date

    from engine.ridge_ratings import build_nba_off_def_design, fit_nba_off_def_design, solve_nba_espn_results_off_def
    from ingestors import stats_nba as sn

    # 1) Noise-free unbalanced league: recovers mu + off / mu + def (points per 100); home edge and neutral rows absorbed
    rng = random.Random(11)
    teams = [f"T{i}" for i in range(8)]
    off = dict(zip(teams, [6.0, 4.0, 2.0, 1.0, -1.0, -2.0, -4.0, -6.0]))
    dfn = dict(zip(teams, [-5.0, 3.0, -1.0, 2.0, 0.0, 4.0, -3.0, 0.0]))
    mu, h = 112.0, 3.0
    day = _date(2026, 10, 22)
    rows = []
    for k in range(260):
        a, b = rng.sample(teams, 2)
        if rng.random() < 0.5 and teams.index(a) < 4:  # unbalanced schedule: strong teams host more often
            a, b = b, a
        neutral = rng.random() < 0.1
        hh = 0.0 if neutral else h / 2.0
        rows.append({
            "game_date": (day + timedelta(days=k // 4)).isoformat(), "home_team": a, "away_team": b, "is_neutral": neutral,
            "home_score": mu + off[a] + dfn[b] + hh, "away_score": mu + off[b] + dfn[a] - hh,
        })
    pace = {t: 100.0 for t in teams}
    exact = solve_nba_espn_results_off_def(rows, team_pace=pace, alpha=1e-6)
    for t in teams:  # off/def gaps between teams are recovered exactly
        assert abs((exact[t][0] - exact["T0"][0]) - (off[t] - off["T0"])) < 0.02
        assert abs((exact[t][1] - exact["T0"][1]) - (dfn[t] - dfn["T0"])) < 0.02
    # every neutral-site matchup expectation (off_a + def_b) is the truth up to one common level constant
    lvl = {round(exact[a][0] + exact[b][1] - (mu + off[a] + dfn[b]), 3) for a in teams for b in teams if a != b}
    assert max(lvl) - min(lvl) < 0.05

    # 2) SOS: X and Y both score 112, but X faced only elite defenses (G allow ~95) and Y only bad ones (B allow ~125)
    sos_rows = []
    for i in range(36):
        d_s = (day + timedelta(days=i)).isoformat()
        sos_rows.append({"game_date": d_s, "home_team": "G1", "away_team": "B1", "home_score": 125, "away_score": 95, "is_neutral": True})
        sos_rows.append({"game_date": d_s, "home_team": "X", "away_team": "G1" if i % 2 else "G2", "home_score": 112, "away_score": 112, "is_neutral": True})
        sos_rows.append({"game_date": d_s, "home_team": "Y", "away_team": "B1" if i % 2 else "B2", "home_score": 112, "away_score": 112, "is_neutral": True})
        sos_rows.append({"game_date": d_s, "home_team": "G2", "away_team": "B2", "home_score": 124, "away_score": 94, "is_neutral": True})
    des = build_nba_off_def_design(sos_rows, {})
    adj = fit_nba_off_def_design(des, alpha=5.0)
    ctl = fit_nba_off_def_design(des, alpha=5.0, opponent_adjusted=False)
    assert adj["X"][0] > adj["Y"][0] + 4.0  # opponent-adjusted offense credits X
    assert abs(ctl["X"][0] - ctl["Y"][0]) < 0.5  # control (no opponent term) cannot tell them apart

    # 3) Recency: a team that improved late is rated closer to its recent level with a short half-life
    trend = [dict(r) for r in rows]
    last = max(r["game_date"] for r in trend)
    for r in trend:
        if r["home_team"] == "T7" and r["game_date"] >= "2026-11-30":
            r["home_score"] += 12.0
    assert solve_nba_espn_results_off_def(trend, pace, alpha=1e-6, half_life_days=10.0)["T7"][0] > solve_nba_espn_results_off_def(trend, pace, alpha=1e-6)["T7"][0]
    assert last > "2026-11-30"
    # < min_games finals -> no ratings (byteam fallback); missing 3PT fields never crash
    assert solve_nba_espn_results_off_def(rows[:20], pace) == {}
    assert solve_nba_espn_results_off_def([dict(r, home_3pm=None) for r in rows], pace)

    # 4) Ramp blend: 0 GP = ESPN byteam, 5 GP = halfway, >= 10 GP = ridge (weight 1.0)
    assert sn.blend_nba_cloud_total_rating(115.0, 111.0, 0) == 115.0
    assert sn.blend_nba_cloud_total_rating(115.0, 111.0, 5) == 113.0
    assert sn.blend_nba_cloud_total_rating(115.0, 111.0, 10) == sn.blend_nba_cloud_total_rating(115.0, 111.0, 70) == 111.0

    # 5) Pinned production constants == nested-OOS selection; gate evidence
    res = _json.loads(Path("validation/nba_totals_sos_oos_results.json").read_text(encoding="utf-8"))
    assert res["decision"] == "ship"
    pc = res["production_constants"]
    assert (sn.NBA_CLOUD_TOTAL_RIDGE_ALPHA, sn.NBA_CLOUD_TOTAL_RIDGE_HALF_LIFE_DAYS, sn.NBA_CLOUD_TOTAL_RIDGE_WEIGHT, sn.NBA_CLOUD_TOTAL_RIDGE_RAMP_GAMES) == (
        pc["NBA_CLOUD_TOTAL_RIDGE_ALPHA"], pc["NBA_CLOUD_TOTAL_RIDGE_HALF_LIFE_DAYS"], pc["NBA_CLOUD_TOTAL_RIDGE_WEIGHT"], pc["NBA_CLOUD_TOTAL_RIDGE_RAMP_GAMES"]
    ) == (5.0, None, 1.0, 10.0)
    assert pc["matches_selected_config"] is True
    assert all(f["selected_sos"] == pc["config_key"] for f in res["folds"])
    par = res["parity"]
    assert par["production_replay"]["total_max_abs_diff"] == 0.0
    assert par["replayed_byteam_rating_max_diff"] == par["league_avg_rtg_max_diff"] == par["mirror_fair_total_max_diff"] == 0.0
    pooled = res["nested_pooled_sos_vs_production"]
    for m in ("mae_vs_close", "mae_vs_final", "over_brier", "over_log_loss"):
        assert pooled[m]["ci_95"][1] < 0.0
    assert pooled["clv_at_open"]["ci_95"][0] > 0.0
    assert res["gate"]["significantly_worse"] == []
    vs_ctl = res["nested_pooled_sos_vs_control"]
    assert vs_ctl["mae_vs_close"]["ci_95"][1] < 0.0 and vs_ctl["over_brier"]["ci_95"][1] < 0.0
    for s_ in res["per_test_season"].values():
        assert s_["sos_vs_base"]["mae_vs_close"]["delta"] < 0.0 and s_["sos_vs_base"]["over_brier"]["delta"] < 0.0
    # Untouched totals constants, threshold and prior/sigma
    unt = res["production_constants_untouched"]
    assert (unt["NBA_TOTAL_OFF_SHRINKAGE"], unt["NBA_TOTAL_DEF_SHRINKAGE"], unt["NBA_TOTAL_PACE_SHRINKAGE"], unt["NBA_1H_TOTAL_SCALE"]) == (0.85, 0.88, 1.0, 0.5)
    assert (unt["nba_total_edge_threshold"], unt["total_sigma"], unt["prior_weight"]) == (3.0, 19.5, 0.65)


def test_nhl_puckline_novig_clv_real_odds_grading_missing_odds_skip_and_ml_clv_export(tmp_path: Path) -> None:
    """
    NHL measurement fix:
      1. Puck-line CLV = closing no-vig cover prob - taken no-vig cover prob (pp), same side & same line, so a
         +1.5 at -200 that closes unchanged has 0.0 CLV (legacy 50%-centred goal conversion showed ~+0.9 goals).
      2. Legacy NHL rows (clv_method NULL) are recomputed once, backfilling real signal-time odds from snapshots.
      3. A flipped closing line (+1.5 -> -1.5 for the side) maps the closing ML/total through the Poisson engine.
      4. ROI grades at the real side odds stored at signal time (never -110); aggregates never mix pp with pts.
      5. Moneyline CLV (pp) is exported in clv.json (by_market.moneyline) with its real graded price.
      6. Missing real odds => SKIP (no -110 assumption) in probability verdicts, evaluator and /api/signals/active.
    """
    import dataclasses

    from engine.evaluator import evaluate_moneyline_matchup, persist_signal
    from engine.probability import compute_moneyline_verdict, compute_signal_verdict, compute_total_verdict
    from validation.clv_tracker import (
        CLV_METHOD_LINE,
        CLV_METHOD_ML,
        CLV_METHOD_PL_ML_MAPPED,
        CLV_METHOD_PL_SAME_LINE,
        compute_clv_summary,
    )

    db_file = tmp_path / "nhl_clv.db"
    init_db(db_path=db_file)
    c = datetime(2026, 12, 4, 0, 0, tzinfo=timezone.utc)
    t_open, t_sig, t_close = c - timedelta(hours=6), c - timedelta(hours=3), c - timedelta(minutes=5)

    with db_session(db_path=db_file) as conn:
        conn.executemany(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, home_score, away_score) VALUES (?, ?, ?, ?, ?, 'final', ?, ?)",
            [
                ("nhl_dog", "NHL", "Carolina Hurricanes", "Toronto Maple Leafs", c.isoformat(), 3, 2),
                ("nhl_fav", "NHL", "Boston Bruins", "Buffalo Sabres", c.isoformat(), 4, 1),
                ("nhl_flip", "NHL", "Vegas Golden Knights", "Winnipeg Jets", c.isoformat(), 2, 3),
                ("nba_mix", "NBA", "Orlando Magic", "Washington Wizards", c.isoformat(), 110, 105),
            ],
        )
        snap_sql = """
            INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        conn.executemany(
            snap_sql,
            [
                # nhl_dog: TOR +1.5 at -200 / CAR -1.5 at +170, unchanged into the close
                ("nhl_dog", t_open.isoformat(), "consensus", "spreads", -1.5, 170.0, 1.5, -200.0, 1, 0),
                ("nhl_dog", t_close.isoformat(), "consensus", "spreads", -1.5, 170.0, 1.5, -200.0, 0, 1),
                # nhl_fav: BOS -1.5 taken at +160 (stored on the signal), closes at +140 (our side got stronger)
                ("nhl_fav", t_open.isoformat(), "consensus", "spreads", -1.5, 160.0, 1.5, -190.0, 1, 0),
                ("nhl_fav", t_close.isoformat(), "consensus", "spreads", -1.5, 140.0, 1.5, -165.0, 0, 1),
                # nhl_flip: WPG +1.5 taken at -150; at the close every book has WPG -1.5 (Vegas +1.5)
                ("nhl_flip", t_open.isoformat(), "consensus", "spreads", -1.5, 125.0, 1.5, -150.0, 1, 0),
                ("nhl_flip", t_close.isoformat(), "consensus", "spreads", 1.5, -190.0, -1.5, 160.0, 0, 1),
                ("nhl_flip", t_close.isoformat(), "consensus", "totals", 6.0, -110.0, 6.0, -110.0, 0, 1),
                # nba_mix: ORL -3.0 at -105, closes -4.0 at -110/-110
                ("nba_mix", t_open.isoformat(), "consensus", "spreads", -3.0, -105.0, 3.0, -115.0, 1, 0),
                ("nba_mix", t_close.isoformat(), "consensus", "spreads", -4.0, -110.0, 4.0, -110.0, 0, 1),
            ],
        )
        conn.executemany(
            "INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing) VALUES (?, ?, 'consensus', ?, ?, ?, ?)",
            [
                ("nhl_flip", t_close.isoformat(), 130.0, -155.0, 0, 1),
                ("nhl_fav", t_open.isoformat(), -150.0, 130.0, 1, 0),
                ("nhl_fav", t_close.isoformat(), -170.0, 145.0, 0, 1),
            ],
        )
        sig_sql = """
            INSERT INTO signals_log (
                game_id, timestamp, fair_line, market_line_at_signal, stat_edge, rlm_detected, sharp_money_detected,
                recommended_side, stake_units, tier, bookmaker, injury_shock_blocked, market,
                side_odds, opp_odds, closing_line, clv_points, clv_method
            ) VALUES (?, ?, ?, ?, ?, 0, 0, ?, ?, 2, 'consensus', 0, ?, ?, ?, ?, ?, NULL)
        """
        conn.executemany(
            sig_sql,
            [
                # Legacy artifact row: goal-based CLV +0.88 with no stored odds (must be recomputed to 0.0 pp)
                ("nhl_dog", t_sig.isoformat(), 0.8, 1.5, 4.0, "Toronto Maple Leafs +1.5", 0.5, "spreads", None, None, 0.62, 0.88),
                ("nhl_fav", t_sig.isoformat(), -1.9, -1.5, 4.0, "Boston Bruins -1.5", 1.0, "spreads", 160.0, -190.0, None, None),
                ("nhl_flip", t_sig.isoformat(), 0.9, 1.5, 4.0, "Winnipeg Jets +1.5", 0.5, "spreads", -150.0, 125.0, None, None),
                ("nba_mix", t_sig.isoformat(), -7.0, -3.0, 4.0, "Orlando Magic -3.0", 1.0, "spreads", -105.0, -115.0, None, None),
                ("nhl_fav", t_sig.isoformat(), 64.0, 58.97, 5.0, "Boston Bruins ML (-150)", 0.5, "moneyline", None, None, None, None),
            ],
        )

    # Legacy conversion is the artifact: an unchanged +1.5 at -200 looked like ~+0.9 goals of CLV
    assert compute_no_vig_closing_line(1.5, -200.0, 170.0, sport="NHL") < 0.7

    updated = update_clv_records(db_path=db_file, now=c + timedelta(hours=4))
    assert updated == 5
    with db_session(db_path=db_file) as conn:
        rows = {
            (r["game_id"], r["market"]): dict(r)
            for r in conn.execute("SELECT * FROM signals_log").fetchall()
        }

    dog = rows[("nhl_dog", "spreads")]
    assert dog["side_odds"] == -200.0 and dog["opp_odds"] == 170.0  # backfilled from the signal-time snapshot
    assert dog["clv_method"] == CLV_METHOD_PL_SAME_LINE
    assert dog["clv_points"] == 0.0 and dog["taken_novig_prob"] == dog["closing_novig_prob"] == 64.29
    assert dog["closing_line"] == 1.5

    fav = rows[("nhl_fav", "spreads")]
    assert fav["clv_method"] == CLV_METHOD_PL_SAME_LINE
    assert fav["taken_novig_prob"] == 36.99 and fav["closing_novig_prob"] == 40.09
    assert fav["clv_points"] == 3.1

    flip = rows[("nhl_flip", "spreads")]
    assert flip["clv_method"] == CLV_METHOD_PL_ML_MAPPED
    assert flip["closing_line"] == -1.5
    assert flip["clv_points"] > 10.0  # WPG became the ML favourite: +1.5 is far more likely than the ~58% taken

    nba = rows[("nba_mix", "spreads")]
    # points unit unchanged for NBA; symmetric no-vig: -3.0 taken at -105/-115 is worth -2.66 no-vig, close -4.0 at
    # -110/-110 -> CLV 1.34 (the legacy raw-vs-no-vig v1 gave 1.0 and ignored the cheaper price taken)
    assert nba["clv_method"] == CLV_METHOD_LINE and nba["clv_points"] == 1.34

    ml = rows[("nhl_fav", "moneyline")]
    assert ml["clv_method"] == CLV_METHOD_ML and ml["side_odds"] == -150.0
    assert ml["closing_novig_prob"] == 60.67 and ml["clv_points"] == round(60.67 - 58.97, 2)

    # Idempotent: a second pass has nothing left to recompute
    assert update_clv_records(db_path=db_file, now=c + timedelta(hours=5)) == 0

    clv_api = TestClient(create_app(db_path=db_file)).get("/api/validation/clv?market=spreads").json()
    nhl_b = clv_api["by_sport"]["NHL"]
    assert nhl_b["count"] == 3 and nhl_b["clv_unit"] == "pp"
    assert nhl_b["win_rate_pct"] == 100.0
    # Real prices: 0.5u@-200 -> +0.25, 1.0u@+160 -> +1.60, 0.5u@-150 -> +0.333 (never 0.909u per unit at -110)
    assert nhl_b["net_units"] == round(0.25 + 1.6 + 0.333, 2)
    assert nhl_b["roi_pct"] == round((0.25 + 1.6 + 0.333) / 2.0 * 100.0, 1)
    assert nhl_b["mae_vs_opening"] == 0.0 and nhl_b["mae_vs_closing"] == 0.0  # puck lines excluded from MAE
    nba_b = clv_api["by_sport"]["NBA"]
    assert nba_b["clv_unit"] == "pts" and nba_b["net_units"] == round(100.0 / 105.0, 2)
    overall = clv_api["overall"]
    assert overall["clv_unit"] == "mixed" and overall["count"] == 4
    assert overall["avg_clv_points"] == 1.34  # pts rows only (NBA, symmetric no-vig)
    assert overall["avg_clv_prob_pct"] == round((0.0 + 3.1 + flip["clv_points"]) / 3.0, 2)
    assert clv_api["targets"]["nhl_avg_clv_target"] == 1.0
    rec_nhl = next(r for r in clv_api["recent_signals"] if r["game_id"] == "nhl_dog")
    assert rec_nhl["clv_unit"] == "pp" and rec_nhl["side_odds"] == -200.0 and rec_nhl["profit_units"] == 0.25

    summary = compute_clv_summary(db_path=db_file, market="spreads")
    assert summary["by_sport"]["NHL"]["clv_unit"] == "pp" and summary["overall"]["clv_unit"] == "mixed"

    # Moneyline CLV (pp) is part of clv.json via by_market.moneyline, graded at its real price
    ml_mkt = clv_api["by_market"]["moneyline"]
    assert ml_mkt["overall"]["count"] == 1 and ml_mkt["overall"]["clv_unit"] == "pp"
    assert ml_mkt["recent_signals"][0]["side_odds"] == -150.0
    assert ml_mkt["overall"]["net_units"] == round(0.5 * 100.0 / 150.0, 2)
    out_dir = tmp_path / "static_clv"
    export_static_json(db_path=db_file, out_dir=out_dir)
    clv_json = json.loads((out_dir / "clv.json").read_text(encoding="utf-8"))
    assert clv_json["by_market"]["moneyline"]["overall"]["count"] == 1
    assert clv_json["by_market"]["moneyline"]["recent_signals"][0]["clv_unit"] == "pp"
    assert clv_json["by_sport"]["NHL"]["clv_unit"] == "pp"

    # 6. Missing odds => SKIP, never priced at -110
    v_sp = compute_signal_verdict(
        sport="NBA", side_fair_line=-8.0, side_market_line=-3.0, side_odds=None, tier=1,
        injury_shock=False, recommended_side_injured=False, rlm_detected=True, sharp_money_detected=True,
        fair_edge_ok=True,
    )
    assert v_sp.verdict == "SKIP" and v_sp.odds_missing is True and v_sp.kelly_units == 0.0
    v_tot = compute_total_verdict(
        sport="NBA", fair_total=230.0, market_total=220.0, side="over", side_odds=None, tier=1,
        fair_edge_ok=True, injury_shock=False, any_team_injured=False, rlm_detected=True, sharp_money_detected=True,
    )
    assert v_tot.verdict == "SKIP" and v_tot.odds_missing is True
    v_ml = compute_moneyline_verdict(
        win_prob_pct=60.0, side_odds=None, tier=1, fair_edge_ok=True, injury_shock=False,
        recommended_side_injured=False, rlm_detected=True, sharp_money_detected=True,
    )
    assert v_ml.verdict == "SKIP" and v_ml.odds_missing is True
    assert compute_signal_verdict(
        sport="NBA", side_fair_line=-8.0, side_market_line=-3.0, side_odds=-110.0, tier=1,
        injury_shock=False, recommended_side_injured=False, rlm_detected=True, sharp_money_detected=True,
        fair_edge_ok=True,
    ).verdict == "PICK"

    fair_nba = calculate_nba_fair_line(
        {"team": "Oklahoma City Thunder", "off_metric": 119.0, "def_metric": 106.0, "net_metric": 13.0, "pace_or_tempo": 100.0, "rest_days": 2},
        {"team": "Denver Nuggets", "off_metric": 117.0, "def_metric": 114.0, "net_metric": 3.0, "pace_or_tempo": 100.0, "rest_days": 0},
    )
    t0 = datetime(2026, 11, 21, 18, 0, tzinfo=timezone.utc)
    split = {"home_bets_pct": 35.0, "away_bets_pct": 65.0, "home_money_pct": 59.0, "away_money_pct": 41.0}
    no_odds_snaps = [
        {"timestamp": (t0 - timedelta(hours=5)).isoformat(), "home_line": -7.0, "is_opening": 1},
        {"timestamp": t0.isoformat(), "home_line": -8.5, "is_opening": 0},
    ]
    mkt_no_odds = evaluate_market_signals(sport="NBA", snapshots=no_odds_snaps, latest_split=split)
    assert mkt_no_odds is not None and mkt_no_odds.current_home_odds is None
    game_nba = {"game_id": "g_odds", "sport": "NBA", "home_team": "Oklahoma City Thunder", "away_team": "Denver Nuggets", "commence_time": t0.isoformat()}
    assert evaluate_matchup(game_nba, fair_nba, mkt_no_odds) is None  # Tier 1 RLM+Sharp, but no real price
    game_nhl = dict(game_nba, sport="NHL")
    assert evaluate_matchup(game_nhl, fair_nba, dataclasses.replace(mkt_no_odds, current_home_odds=-200.0)) is None
    ml_no_odds = dataclasses.replace(mkt_no_odds, current_home_prob=60.0, current_home_odds=-150.0, current_away_odds=None)
    assert evaluate_moneyline_matchup(game_nba, fair_nba, ml_no_odds, ml_snaps=[]) is None

    # Real odds are persisted with the signal (side + opposite) for graded ROI / no-vig CLV
    priced_snaps = [dict(s, home_odds=-105.0, away_odds=-115.0) for s in no_odds_snaps]
    mkt_priced = evaluate_market_signals(sport="NBA", snapshots=priced_snaps, latest_split=split)
    sig = evaluate_matchup(game_nba, fair_nba, mkt_priced)
    assert sig is not None and sig.side_key == "home" and sig.side_odds == -105.0 and sig.opp_odds == -115.0
    with db_session(db_path=db_file) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time) VALUES ('g_odds', 'NBA', 'Oklahoma City Thunder', 'Denver Nuggets', ?)",
            (t0.isoformat(),),
        )
    row_id = persist_signal(sig, db_path=db_file)
    with db_session(db_path=db_file) as conn:
        stored = conn.execute("SELECT side_odds, opp_odds FROM signals_log WHERE id = ?", (row_id,)).fetchone()
    assert stored["side_odds"] == -105.0 and stored["opp_odds"] == -115.0

    # /api/signals/active: an NHL puck line missing one side's price is SKIP with stake 0 (no -110 fallback)
    live_db = tmp_path / "nhl_live.db"
    init_db(db_path=live_db)
    future = datetime.now(timezone.utc) + timedelta(days=1)
    with db_session(db_path=live_db) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES ('nhl_live', 'NHL', 'Carolina Hurricanes', 'Toronto Maple Leafs', ?, 'scheduled')",
            (future.isoformat(),),
        )
        conn.executemany(
            snap_sql,
            [
                ("nhl_live", (future - timedelta(hours=8)).isoformat(), "consensus", "spreads", -1.5, 170.0, 1.5, None, 1, 0),
                ("nhl_live", (future - timedelta(hours=7)).isoformat(), "consensus", "spreads", -1.5, 165.0, 1.5, None, 0, 0),
            ],
        )
    live = TestClient(create_app(db_path=live_db)).get("/api/signals/active?sport=NHL&market=spreads").json()
    assert live["count"] == 1
    live_sig = live["signals"][0]
    assert live_sig["verdict"] == "SKIP" and live_sig["stake_units"] == 0.0 and live_sig["odds_missing"] is True
    assert all(s["pillars"]["fair_line"] is False for s in live_sig["sides"])


def test_nfl_spreads_and_moneyline_fair_only_1of3_skip_requires_market_confirmation(tmp_path: Path) -> None:
    """
    NFL spreads (full & 1H) and NFL Moneyline: a fair-only 1/3 side is SKIP (never staked/logged); MAYBE/PICK
    requires >=1 market pillar (RLM or Sharp Money, 2/3+), mirroring the NBA totals guardrail. NBA/NHL unchanged.
    """
    import dataclasses

    import api.server as srv
    from config.settings import settings
    from engine.evaluator import (
        NFL_FAIR_ONLY_BLOCK_NOTE,
        evaluate_moneyline_matchup,
        side_markets_allow_tier2_fair_only,
    )

    assert side_markets_allow_tier2_fair_only("NFL") is False
    assert side_markets_allow_tier2_fair_only("nba") is True and side_markets_allow_tier2_fair_only("NHL") is False

    # --- Evaluator (signals_log path) ---
    t0 = datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc)
    fair_nfl = calculate_nfl_fair_line(
        {"team": "Buffalo Bills", "off_metric": 0.18, "def_metric": 0.05, "net_metric": 0.13, "pace_or_tempo": 66.0},
        {"team": "Miami Dolphins", "off_metric": 0.12, "def_metric": 0.08, "net_metric": 0.04, "pace_or_tempo": 65.0},
    )
    assert fair_nfl.fair_home_spread < -3.5  # Model likes BUF well beyond a +1.0 market line
    flat_snaps = [
        {"timestamp": (t0 - timedelta(hours=6)).isoformat(), "home_line": 1.0, "home_odds": -110.0, "away_odds": -110.0, "is_opening": 1},
        {"timestamp": (t0 - timedelta(hours=1)).isoformat(), "home_line": 1.0, "home_odds": -110.0, "away_odds": -110.0, "is_opening": 0},
    ]
    neutral_split = {"home_bets_pct": 50.0, "away_bets_pct": 50.0, "home_money_pct": 50.0, "away_money_pct": 50.0}
    mkt_flat = evaluate_market_signals(sport="NFL", snapshots=flat_snaps, latest_split=neutral_split)
    assert mkt_flat is not None and not mkt_flat.rlm_detected and not mkt_flat.sharp_money_detected
    game_nfl = {"game_id": "nfl_g", "sport": "NFL", "home_team": "Buffalo Bills", "away_team": "Miami Dolphins", "commence_time": t0.isoformat()}

    # 1/3 fair-only NFL spread (edge > 1.5x threshold, no adverse move) => no signal (was Tier 2 0.5u)
    assert evaluate_matchup(game_nfl, fair_nfl, mkt_flat) is None
    # Same fair-only edge in NBA keeps its Tier 2 path (NBA spreads untouched)
    game_nba_like = dict(game_nfl, sport="NBA")
    nba_sig = evaluate_matchup(game_nba_like, dataclasses.replace(fair_nfl, fair_home_spread=-6.0), mkt_flat)
    assert nba_sig is not None and nba_sig.tier == 2 and nba_sig.stake_units == settings.tier2_stake_units

    # 2/3+ NFL spread (fair edge + Sharp money on BUF) => Tier 1 signal still allowed
    sharp_split = {"home_bets_pct": 40.0, "away_bets_pct": 60.0, "home_money_pct": 62.0, "away_money_pct": 38.0}
    mkt_sharp = evaluate_market_signals(sport="NFL", snapshots=flat_snaps, latest_split=sharp_split)
    assert mkt_sharp is not None and mkt_sharp.sharp_money_detected and mkt_sharp.sharp_side == "home"
    nfl_t1 = evaluate_matchup(game_nfl, fair_nfl, mkt_sharp)
    assert nfl_t1 is not None and nfl_t1.tier == 1 and nfl_t1.side_key == "home" and nfl_t1.sharp_money_detected

    # 1/3 NFL 1H spread => no signal
    flat_1h = [dict(s, home_line=1.0) for s in flat_snaps]
    mkt_1h = evaluate_market_signals(sport="NFL", snapshots=flat_1h, latest_split=neutral_split, period="1h")
    assert mkt_1h is not None
    fair_1h = dataclasses.replace(fair_nfl, fair_home_spread=round(fair_nfl.fair_home_spread * 0.53, 2))
    assert evaluate_matchup(game_nfl, fair_1h, mkt_1h, market_type="spreads_1h") is None

    # 1/3 NFL Moneyline (BUF +110 underdog, model ~52% vs ~46% no-vig market) => no signal; NBA keeps Tier 2
    ml_mkt = dataclasses.replace(
        mkt_flat,
        current_home_prob=no_vig_ml_home_prob(110.0, -130.0),
        opening_home_prob=no_vig_ml_home_prob(110.0, -130.0),
        current_home_odds=110.0,
        current_away_odds=-130.0,
        prob_move_pct=0.0,
    )
    ml_snaps = [
        {"timestamp": (t0 - timedelta(hours=6)).isoformat(), "home_odds": 110.0, "away_odds": -130.0},
        {"timestamp": (t0 - timedelta(hours=1)).isoformat(), "home_odds": 110.0, "away_odds": -130.0},
    ]
    assert evaluate_moneyline_matchup(game_nfl, fair_nfl, ml_mkt, ml_snaps, spread_market=mkt_flat) is None
    nba_ml_fair = dataclasses.replace(fair_nfl, fair_home_spread=-3.0, fair_total=222.0)
    nba_spread_mkt = dataclasses.replace(mkt_flat, current_home_line=1.0)
    nba_ml = evaluate_moneyline_matchup(game_nba_like, nba_ml_fair, ml_mkt, ml_snaps, spread_market=nba_spread_mkt)
    assert nba_ml is not None and nba_ml.tier == 2

    # --- Server (/api/signals/active) parity: 1/3 NFL => SKIP, tier 0, stake 0, explicit guardrail note ---
    db_file = tmp_path / "nfl_guard.db"
    init_db(db_path=db_file)
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    tip_iso = (now_dt + timedelta(hours=6)).isoformat()
    with db_session(db_path=db_file) as conn:
        conn.executemany(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, 'NFL', ?, ?, ?, 'scheduled')",
            [
                ("nfl_1of3", "Buffalo Bills", "Miami Dolphins", tip_iso),
                ("nfl_2of3", "Kansas City Chiefs", "Denver Broncos", tip_iso),
            ],
        )
        conn.executemany(
            "INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, net_metric, pace_or_tempo, rest_days, injury_flag) VALUES ('NFL', ?, ?, ?, ?, ?, ?, 2, 0)",
            [
                ("Buffalo Bills", now_iso, 0.18, 0.05, 0.13, 66.0),
                ("Miami Dolphins", now_iso, 0.12, 0.08, 0.04, 65.0),
                ("Kansas City Chiefs", now_iso, 0.18, 0.05, 0.13, 66.0),
                ("Denver Broncos", now_iso, 0.12, 0.08, 0.04, 65.0),
            ],
        )
        conn.executemany(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES (?, ?, 'consensus', ?, ?, -110, ?, -110, ?, 0)",
            [
                ("nfl_1of3", (now_dt - timedelta(hours=2)).isoformat(), "spreads", 1.0, -1.0, 1),
                ("nfl_1of3", now_iso, "spreads", 1.0, -1.0, 0),
                ("nfl_1of3", (now_dt - timedelta(hours=2)).isoformat(), "spreads_1h", 1.0, -1.0, 1),
                ("nfl_1of3", now_iso, "spreads_1h", 1.0, -1.0, 0),
                ("nfl_2of3", (now_dt - timedelta(hours=2)).isoformat(), "spreads", 1.0, -1.0, 1),
                ("nfl_2of3", now_iso, "spreads", 1.0, -1.0, 0),
            ],
        )
        conn.executemany(
            "INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing) VALUES ('nfl_1of3', ?, 'consensus', 110, -130, ?, 0)",
            [((now_dt - timedelta(hours=2)).isoformat(), 1), (now_iso, 0)],
        )
        conn.executemany(
            "INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct) VALUES (?, ?, 'action_network', ?, ?, ?, ?, ?)",
            [
                ("nfl_1of3", now_iso, "spreads", 50.0, 50.0, 50.0, 50.0),
                ("nfl_1of3", now_iso, "spreads_1h", 50.0, 50.0, 50.0, 50.0),
                ("nfl_1of3", now_iso, "moneyline", 50.0, 50.0, 50.0, 50.0),
                ("nfl_2of3", now_iso, "spreads", 40.0, 60.0, 62.0, 38.0),
            ],
        )

    client = TestClient(srv.create_app(db_path=db_file))
    for market in ("spreads", "spreads_1h", "moneyline"):
        res = client.get(f"/api/signals/active?sport=NFL&market={market}")
        assert res.status_code == 200
        by_gid = {s["game_id"]: s for s in res.json()["signals"]}
        blocked = by_gid["nfl_1of3"]
        assert blocked["confluence_score"] == 1 and blocked["confluence_pillars"]["fair_line"] is True, market
        assert blocked["verdict"] == "SKIP" and blocked["tier"] == 0 and blocked["stake_units"] == 0.0, market
        assert blocked["verdict_reason"] == NFL_FAIR_ONLY_BLOCK_NOTE, market

    spreads_map = {s["game_id"]: s for s in client.get("/api/signals/active?sport=NFL&market=spreads").json()["signals"]}
    confirmed = spreads_map["nfl_2of3"]
    assert confirmed["confluence_score"] >= 2 and confirmed["confluence_pillars"]["sharp_money"] is True
    assert confirmed["verdict"] in ("PICK", "MAYBE") and confirmed["tier"] == 1 and confirmed["stake_units"] > 0.0



def test_nhl_puckline_and_moneyline_fair_only_1of3_skip_requires_market_confirmation(tmp_path: Path) -> None:
    """
    NHL puck lines and NHL Moneyline: a fair-only 1/3 side is SKIP (tier 0, stake 0, NHL guardrail note) in both
    the evaluator and /api/signals/active; MAYBE/PICK requires >=1 market pillar (2/3+). Edge thresholds unchanged.
    """
    import api.server as srv
    from config.settings import settings
    from engine.evaluator import NHL_FAIR_ONLY_BLOCK_NOTE, fair_only_block_note, side_markets_allow_tier2_fair_only

    assert side_markets_allow_tier2_fair_only("NHL") is False and side_markets_allow_tier2_fair_only("NBA") is True
    assert fair_only_block_note("nhl") == NHL_FAIR_ONLY_BLOCK_NOTE
    # Thresholds are NOT raised here (to be set by the local NHL walk-forward)
    assert settings.nhl_puckline_edge_prob_threshold == 3.0 and settings.ml_edge_prob_threshold == 3.0

    def _build(name: str, ml: tuple[int, int], pl: tuple[int, int], split_pl: tuple[float, ...], split_ml: tuple[float, ...]):
        db = tmp_path / f"{name}.db"
        init_db(db_path=db)
        now = datetime.now(timezone.utc)
        now_iso, open_iso = now.isoformat(), (now - timedelta(hours=8)).isoformat()
        with db_session(db_path=db) as conn:
            conn.execute(
                "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, is_indoor) VALUES ('g', 'NHL', 'Vegas Golden Knights', 'Montreal Canadiens', ?, 'scheduled', 1)",
                ((now + timedelta(hours=5)).isoformat(),),
            )
            conn.executemany(
                "INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, pace_or_tempo, rest_days, injury_flag, net_metric, success_rate) VALUES ('NHL', ?, ?, ?, ?, ?, 2, 0, ?, 0.5)",
                [
                    ("Vegas Golden Knights", now_iso, 3.45, 2.75, 58.0, 0.70),
                    ("Montreal Canadiens", now_iso, 2.85, 3.30, 60.0, -0.45),
                ],
            )
            conn.executemany(
                "INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing) VALUES ('g', ?, 'consensus', ?, ?, ?, 0)",
                [(open_iso, ml[0], ml[1], 1), (now_iso, ml[0], ml[1], 0)],
            )
            conn.executemany(
                "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES ('g', ?, 'consensus', 'spreads', -1.5, ?, 1.5, ?, ?, 0)",
                [(open_iso, pl[0], pl[1], 1), (now_iso, pl[0], pl[1], 0)],
            )
            conn.executemany(
                "INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct) VALUES ('g', ?, 'action_network', ?, ?, ?, ?, ?)",
                [(now_iso, "spreads", *split_pl), (now_iso, "moneyline", *split_ml)],
            )
        client = TestClient(srv.create_app(db_path=db))
        return {
            m: client.get(f"/api/signals/active?sport=NHL&market={m}").json()["signals"][0]
            for m in ("spreads", "moneyline")
        }

    neutral = (50.0, 50.0, 50.0, 50.0)
    sharp_home = (40.0, 60.0, 62.0, 38.0)

    def _assert_blocked(sig: dict) -> None:
        assert sig["confluence_score"] == 1 and sig["confluence_pillars"]["fair_line"] is True
        assert sig["verdict"] == "SKIP" and sig["tier"] == 0 and sig["stake_units"] == 0.0
        assert sig["verdict_reason"] == NHL_FAIR_ONLY_BLOCK_NOTE

    # 1/3 puck line: model VGK -1.5 well above a +230 market (edge >= 1.5x threshold, formerly Tier 2 MAYBE 0.5u)
    pl_only = _build("pl_1of3", ml=(-150, 130), pl=(230, -290), split_pl=neutral, split_ml=neutral)["spreads"]
    assert pl_only["recommended_side"] == "Vegas Golden Knights -1.5"
    assert pl_only["stat_edge"] >= settings.nhl_puckline_edge_prob_threshold * settings.tier2_edge_multiplier
    _assert_blocked(pl_only)

    # 1/3 Moneyline: model VGK vs a +105 market (edge >= 4.5 pp, formerly Tier 2 MAYBE 0.5u)
    ml_only = _build("ml_1of3", ml=(105, -125), pl=(200, -250), split_pl=neutral, split_ml=neutral)["moneyline"]
    assert ml_only["recommended_side"] == "Vegas Golden Knights ML (+105)"
    assert ml_only["stat_edge"] >= settings.ml_edge_prob_threshold * settings.tier2_edge_multiplier
    _assert_blocked(ml_only)

    # 2/3 (fair + Sharp Money on VGK) keeps PICK/MAYBE for both the puck line and the Moneyline
    confirmed = _build("confirmed_2of3", ml=(-110, -110), pl=(230, -290), split_pl=sharp_home, split_ml=sharp_home)
    for market in ("spreads", "moneyline"):
        sig = confirmed[market]
        assert sig["confluence_score"] >= 2 and sig["confluence_pillars"]["sharp_money"] is True, market
        assert sig["verdict"] in ("PICK", "MAYBE") and sig["tier"] == 1 and sig["stake_units"] > 0.0, market

    # Evaluator (signals_log path) parity: 1/3 puck line => None; with Sharp Money on the side => Tier 1
    from engine.evaluator import evaluate_matchup
    from engine.fair_line import calculate_nhl_fair_line

    fair = calculate_nhl_fair_line(
        {"team": "Vegas Golden Knights", "off_metric": 3.45, "def_metric": 2.75, "net_metric": 0.70, "rest_days": 2},
        {"team": "Montreal Canadiens", "off_metric": 2.85, "def_metric": 3.30, "net_metric": -0.45, "rest_days": 2},
        league_avg_goals=3.05,
    )
    t0 = datetime(2026, 12, 6, 0, 0, tzinfo=timezone.utc)
    snaps = [
        {"timestamp": (t0 - timedelta(hours=8)).isoformat(), "home_line": -1.5, "home_odds": 230, "away_line": 1.5, "away_odds": -290, "is_opening": 1},
        {"timestamp": (t0 - timedelta(hours=1)).isoformat(), "home_line": -1.5, "home_odds": 230, "away_line": 1.5, "away_odds": -290, "is_opening": 0},
    ]
    game = {"game_id": "nhl_eval", "sport": "NHL", "home_team": "Vegas Golden Knights", "away_team": "Montreal Canadiens", "commence_time": t0.isoformat()}
    split_n = dict(zip(("home_bets_pct", "away_bets_pct", "home_money_pct", "away_money_pct"), neutral))
    split_s = dict(zip(("home_bets_pct", "away_bets_pct", "home_money_pct", "away_money_pct"), sharp_home))
    mkt_n = evaluate_market_signals("NHL", snaps, latest_split=split_n, bookmaker="consensus")
    mkt_s = evaluate_market_signals("NHL", snaps, latest_split=split_s, bookmaker="consensus")
    assert mkt_n is not None and mkt_s is not None and mkt_s.sharp_money_detected and mkt_s.sharp_side == "home"
    assert evaluate_matchup(game, fair, mkt_n, current_home_ml_prob=57.0) is None
    t1 = evaluate_matchup(game, fair, mkt_s, current_home_ml_prob=57.0)
    assert t1 is not None and t1.tier == 1 and t1.side_key == "home" and t1.sharp_money_detected


def no_vig_ml_home_prob(home_odds: float, away_odds: float) -> float:
    """Test helper: two-way no-vig home win probability (%) from American odds."""
    from engine.probability import no_vig_implied_probs

    hp, _ = no_vig_implied_probs(home_odds, away_odds)
    assert hp is not None
    return float(hp)


def test_nfl_points_ridge_preseason_prior_recency_once_and_fair_line(tmp_path: Path) -> None:
    """NFL spread ratings rebuilt as a points ridge with preseason prior (validation/nfl_ratings_oos_results.json)."""
    import sqlite3

    import numpy as np
    import polars as pl

    import engine.fair_line as fl
    import engine.ridge_ratings as rr
    from ingestors.stats_nfl import compute_nfl_points_ratings
    from ingestors.team_names import normalize_team_name

    # 1. Pinned production constants = nested walk-forward all-season pick (and committed OOS evidence).
    assert (rr.NFL_POINTS_RIDGE_ALPHA, rr.NFL_POINTS_RIDGE_HALF_LIFE_WEEKS) == (8.0, 16.0)
    assert (rr.NFL_POINTS_MARGIN_WEIGHT, rr.NFL_POINTS_EPA_SCALE, rr.NFL_POINTS_HFA) == (0.5, 1.2, 1.5)
    assert (rr.NFL_PRESEASON_CARRYOVER, rr.NFL_PRESEASON_MARKET_WEIGHT) == (0.9, 0.5)
    assert fl.NFL_INJURY_SPREAD_WEIGHT == 0.5 and fl.MAX_NFL_INJURY_CAP == 4.5
    report = json.loads((Path(__file__).resolve().parents[1] / "validation" / "nfl_ratings_oos_results.json").read_text())
    assert report["production_constants_match_all_season_pick"] is True
    assert report["production_constants"]["alpha"] == rr.NFL_POINTS_RIDGE_ALPHA
    assert report["production_constants"]["injury_gamma"] == fl.NFL_INJURY_SPREAD_WEIGHT
    assert report["production_end_to_end_parity_max_abs_pts"] <= 0.02
    wk3 = report["outer_pooled_weeks_ge3"]
    assert wk3["n"] >= 1400 and wk3["delta_cand_vs_prod_with_injuries"]["mae_vs_close"][2] < 0.0
    assert wk3["cand"]["mae_vs_close"] < wk3["prod_with_injuries"]["mae_vs_close"]
    assert report["seasons_improved_mae_vs_close"] == 6

    # 2. Recency is applied ONCE (exponential half-life in weeks): same neutral matchup, +10 in week 1, -10 in week 9.
    games = [
        {"home_team": "AAA", "away_team": "BBB", "week": 1, "home_score": 20, "away_score": 10, "is_neutral": True},
        {"home_team": "AAA", "away_team": "BBB", "week": 9, "home_score": 10, "away_score": 20, "is_neutral": True},
    ]
    # weights at target week 10: week 9 -> 1.0, week 1 -> 0.5 ** (8 / 8) = 0.5; d = sum(w*y) / (W + alpha / 2)
    r = rr.solve_nfl_points_ratings(games, alpha=1.0, half_life_weeks=8.0, margin_weight=1.0, target_week=10)
    assert abs((r["AAA"] - r["BBB"]) - (-5.0 / (1.5 + 0.5))) < 1e-3
    flat = rr.solve_nfl_points_ratings(games, alpha=1.0, half_life_weeks=None, margin_weight=1.0, target_week=10)
    assert abs(flat["AAA"] - flat["BBB"]) < 1e-3
    # games of the target week or later never leak into the fit
    assert rr.solve_nfl_points_ratings(games, alpha=1.0, half_life_weeks=8.0, margin_weight=1.0, target_week=9)["AAA"] > 0

    # 3. Pure prior (no games yet): centered prior returned as-is; relocated franchises share one key.
    pri = rr.solve_nfl_points_ratings([], {"KC": 13.0, "OAK": 7.0, "NYJ": 4.0, "CAR": 0.0}, alpha=8.0)
    assert abs(pri["KC"] - 7.0) < 1e-6 and abs(pri["LV"] - 1.0) < 1e-6 and "OAK" not in pri

    # 4. Opponent adjustment: a ring of exact results recovers the true points gaps (+ HFA) with a weak prior.
    true = {"KC": 6.0, "BUF": 3.0, "NYJ": -2.0, "CAR": -7.0}
    teams = list(true)
    ring: list[dict[str, object]] = []
    wk = 1
    for _ in range(3):
        for i, h in enumerate(teams):
            for a in teams[i + 1 :]:
                ring.append({"home_team": h, "away_team": a, "week": wk, "home_score": 30 + true[h] - true[a] + 1.5, "away_score": 30, "is_neutral": False})
                wk += 1
    fit = rr.solve_nfl_points_ratings(ring, alpha=0.01, half_life_weeks=None, margin_weight=1.0, hfa=1.5)
    for t in teams:
        assert abs(fit[t] - (true[t] - np.mean(list(true.values())))) < 0.05
    # EPA blend: margin_weight 0.5 with EPA sums mixes 0.5 * margin + 0.5 * 1.2 * EPA differential
    epa_game = [{"home_team": "KC", "away_team": "CAR", "week": 1, "home_score": 31, "away_score": 10, "home_epa_sum": 12.0, "away_epa_sum": -3.0, "is_neutral": True}]
    e = rr.solve_nfl_points_ratings(epa_game, alpha=2.0, half_life_weeks=None, target_week=2)
    y = 0.5 * 21.0 + 0.5 * 1.2 * 15.0
    assert abs((e["KC"] - e["CAR"]) - y / (1.0 + 1.0)) < 1e-3  # d = y * W / (W + alpha / 2), W = 1

    # 5. Preseason prior = carryover x ((1 - mu) margin ridge + mu closing-spread ridge) of the previous season.
    prev = [
        {"home_team": "KC", "away_team": "CAR", "week": 1, "home_score": 30, "away_score": 10, "spread_line": 9.5},
        {"home_team": "NYJ", "away_team": "BUF", "week": 2, "home_score": 13, "away_score": 27, "spread_line": -6.0},
        {"home_team": "BUF", "away_team": "KC", "week": 3, "home_score": 20, "away_score": 24, "spread_line": 1.5},
        {"home_team": "CAR", "away_team": "NYJ", "week": 4, "home_score": 17, "away_score": 16, "spread_line": 2.5},
    ]
    m_r = rr.solve_nfl_points_ratings(prev, None, margin_weight=1.0)
    k_r = rr.solve_nfl_points_ratings(prev, None, target="spread")
    prior = rr.nfl_preseason_prior(prev)
    for t in ("KC", "CAR", "NYJ", "BUF"):
        assert abs(prior[t] - 0.9 * (0.5 * m_r[t] + 0.5 * k_r[t])) < 1e-3
    assert prior["KC"] > prior["BUF"] > prior["NYJ"]

    # 6. Ingestion: week 1 of the target season -> pure preseason prior; later weeks fold in results + PBP EPA sums.
    def sched(rows: list[dict[str, object]]) -> pd.DataFrame:
        return pd.DataFrame(rows)

    prev_rows = [{**g, "season": 2025, "game_id": f"2025_{i}", "location": "Home"} for i, g in enumerate(prev)]
    upcoming = {"season": 2026, "game_id": "2026_01_CAR_KC", "week": 1, "home_team": "KC", "away_team": "CAR", "home_score": None, "away_score": None, "spread_line": 7.0, "location": "Home"}
    wk1 = compute_nfl_points_ratings(sched(prev_rows + [upcoming]), None, 2026)
    exp_prior = rr.solve_nfl_points_ratings([], prior, target_week=1)
    assert set(wk1) == {normalize_team_name("NFL", t) for t in ("KC", "CAR", "NYJ", "BUF")}
    assert abs(wk1["Kansas City Chiefs"] - exp_prior["KC"]) < 1e-3
    played = {**upcoming, "home_score": 27, "away_score": 20}
    pbp = pl.DataFrame(
        {
            "game_id": ["2026_01_CAR_KC"] * 3,
            "posteam": ["KC", "KC", "CAR"],
            "play_type": ["pass", "run", "pass"],
            "epa": [2.0, 1.0, -1.5],
        }
    )
    wk2 = compute_nfl_points_ratings(sched(prev_rows + [played]), pbp, 2026)
    ref = rr.solve_nfl_points_ratings(
        [{"home_team": "KC", "away_team": "CAR", "week": 1, "home_score": 27, "away_score": 20, "home_epa_sum": 3.0, "away_epa_sum": -1.5}],
        prior,
        target_week=2,
    )
    assert abs(wk2["Kansas City Chiefs"] - ref["KC"]) < 1e-3 and wk2["Kansas City Chiefs"] > wk1["Kansas City Chiefs"]
    assert compute_nfl_points_ratings(None, None, 2026) == {}

    # 7. Fair line: points ridge drives the SPREAD only (+1.5 HFA, 0.5 x capped injuries); totals are untouched.
    base_h = {"team": "Kansas City Chiefs", "off_metric": 0.08, "def_metric": -0.04, "net_metric": 0.12, "pace_or_tempo": 63.0}
    base_a = {"team": "Carolina Panthers", "off_metric": -0.05, "def_metric": 0.03, "net_metric": -0.08, "pace_or_tempo": 61.0}
    legacy = calculate_nfl_fair_line(base_h, base_a, home_injury_impact=1.0, away_injury_impact=6.0)
    ridge = calculate_nfl_fair_line({**base_h, "power_rating": 4.2}, {**base_a, "power_rating": -3.1}, home_injury_impact=1.0, away_injury_impact=6.0)
    assert abs(ridge.expected_home_margin - (4.2 + 3.1 + 1.5 + 0.5 * (4.5 - 1.0))) < 0.011
    assert ridge.fair_home_spread == round(-ridge.expected_home_margin, 2)
    assert ridge.fair_total == legacy.fair_total and ridge.components["points_ridge"] == 1.0
    assert legacy.components["points_ridge"] == 0.0
    leg_margin = (0.12 + 0.08) * fl.NFL_EPA_SHRINKAGE * ((0.5 * 65.0 + 0.5 * 62.0) / 2.0) + 1.8 + (4.5 - 1.0)
    assert abs(legacy.expected_home_margin - leg_margin) < 0.011
    neutral = calculate_nfl_fair_line({**base_h, "power_rating": 4.2}, {**base_a, "power_rating": -3.1}, is_neutral=True)
    assert abs(neutral.expected_home_margin - 7.3) < 1e-6
    # one side missing its rating -> legacy EPA formula (never mixes scales)
    half = calculate_nfl_fair_line({**base_h, "power_rating": 4.2}, base_a)
    assert half.components["points_ridge"] == 0.0

    # 8. DB: team_stats gains power_rating on existing databases and the latest row feeds the fair line.
    db_file = tmp_path / "nfl_pr.db"
    with sqlite3.connect(db_file) as raw:
        raw.execute(
            """CREATE TABLE team_stats (id INTEGER PRIMARY KEY AUTOINCREMENT,
               sport TEXT NOT NULL CHECK (sport IN ('NFL', 'NBA', 'NHL')), team TEXT NOT NULL, updated_at TEXT NOT NULL,
               off_metric REAL NOT NULL, def_metric REAL NOT NULL, pace_or_tempo REAL, rest_days INTEGER DEFAULT 2,
               injury_flag INTEGER NOT NULL DEFAULT 0 CHECK (injury_flag IN (0, 1)), net_metric REAL, success_rate REAL)"""
        )
    init_db(db_path=db_file)
    with db_session(db_path=db_file) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(team_stats);").fetchall()}
        assert "power_rating" in cols
        conn.execute(
            "INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, net_metric, power_rating) VALUES ('NFL', 'Kansas City Chiefs', '2026-12-01', 0.08, -0.04, 0.12, 4.2)"
        )
    from engine.fair_line import get_latest_team_stats

    row = get_latest_team_stats("NFL", "Kansas City Chiefs", db_path=db_file)
    assert row is not None and row["power_rating"] == 4.2


def test_nba_spreads_live_line_anchor_no_stale_open_bias(tmp_path: Path, monkeypatch) -> None:
    """
    Regression for the reverted opening-anchored NBA spread blend (4ebfc00, w=0.30).

    Anchoring the fair line to the frozen opener while measuring the edge against the live line gives
    edge = 0.70 * (curr - open) + 0.30 * (curr - raw): every point of injury/steam movement became 0.70 pts of
    fake edge on the stale side, and dropping the live-line prior inflated cover prob / EV. NBA spreads
    (full & 1H) must use the raw fair line, the edge vs current_home_line, and the 0.65 prior anchored to the
    LIVE line, identically in evaluate_matchup, /api/signals/active and Calc. MX. sp_adverse_crash stays 1:1.
    """
    import dataclasses
    import re as _re

    import pytest

    import api.server as server_mod
    import engine.evaluator as evaluator_mod
    import engine.fair_line as fair_line_mod
    from api.server import compute_active_signals_for_market
    from engine.fair_line import calculate_first_half_fair_line
    from engine.probability import OPENING_PRIOR_WEIGHT_BY_SPORT

    # 6. No collateral: the blend helper/constant are gone from production, prior weights unchanged.
    assert not hasattr(fair_line_mod, "blend_nba_spread_with_opening")
    assert not hasattr(fair_line_mod, "NBA_SPREAD_MODEL_WEIGHT")
    assert OPENING_PRIOR_WEIGHT_BY_SPORT == {"NFL": 0.65, "NBA": 0.65, "NHL": 0.60}

    t0 = datetime.now(timezone.utc)
    tip_iso = (t0 + timedelta(hours=5)).isoformat()
    open_iso = (t0 - timedelta(hours=4)).isoformat()
    curr_iso = t0.isoformat()
    eq = {"off_metric": 113.0, "def_metric": 111.0, "net_metric": 2.0, "pace_or_tempo": 100.0, "rest_days": 1}
    fl = calculate_nba_fair_line({"team": "Orlando Magic", **eq}, {"team": "Miami Heat", **eq})
    fl_1h = calculate_first_half_fair_line(fl, None, None)
    assert fl.fair_home_spread == -1.7
    assert fl_1h.fair_home_spread == -0.92
    sharp_home = {"home_bets_pct": 35.0, "away_bets_pct": 65.0, "home_money_pct": 70.0, "away_money_pct": 30.0}

    def _mkt(open_line: float, curr_line: float, period: str = "full", sport: str = "NBA"):
        m = evaluate_market_signals(
            sport=sport,
            snapshots=[
                {"timestamp": open_iso, "home_line": open_line, "is_opening": 1, "home_odds": -110, "away_odds": -110},
                {"timestamp": curr_iso, "home_line": curr_line, "is_opening": 0, "home_odds": -110, "away_odds": -110},
            ],
            latest_split=sharp_home,
            period=period,
        )
        assert m is not None and m.sharp_money_detected and m.sharp_side == "home" and not m.rlm_detected
        return m

    game = {"game_id": "inj_moved", "sport": "NBA", "home_team": "Orlando Magic", "away_team": "Miami Heat", "commence_time": tip_iso}

    # 1. Injury-moved line: open -5.0 -> curr -1.5, raw -1.70 already prices the injury, sharp on the injured home side.
    #    Old blend: fair -4.01 -> fake 2.51-pt home edge (2/3 with Sharp). Live anchor: edge 0.20 -> no signal.
    assert evaluate_matchup(game, fl, _mkt(-5.0, -1.5)) is None
    #    1H: open -3.5 -> curr -1.0, raw -0.92. Old blend: fair -2.73 -> fake 1.73 >= 1.5 (no crash guard in 1H).
    assert evaluate_matchup(game, fl_1h, _mkt(-3.5, -1.0, "1h"), market_type="spreads_1h") is None

    # 2. EV not inflated (IND@CHI-like): open -2.5 -> curr +1.5 with raw +1.42 ~ live line.
    live_cov, _, _, live_ev, _ = simulate_spread_probability("NBA", 1.42, 1.5, -110.0, opening_side_line=1.5)
    stale_fair = -2.5 + 0.30 * (1.42 - -2.5)
    stale_cov, _, _, stale_ev, _ = simulate_spread_probability("NBA", stale_fair, 1.5, -110.0, opening_side_line=None, prior_weight=0.0)
    assert abs(live_cov - 50.0) < 2.5
    assert live_ev < 0.0
    assert stale_cov > live_cov + 5.0 and stale_ev > live_ev + 10.0

    # 5. sp_adverse_crash still blocks full-game NBA/NFL sides the market moved >= 1.5 against (no RLM, score 2/3).
    assert evaluate_matchup(game, fl, _mkt(10.0, 11.5)) is None
    assert evaluate_matchup(game, fl, _mkt(11.5, 11.5)) is not None  # same pillars, no adverse move -> signal
    nfl_game = {**game, "game_id": "nfl_crash", "sport": "NFL"}
    nfl_fl = dataclasses.replace(fl, fair_home_spread=-1.7)
    assert evaluate_matchup(nfl_game, nfl_fl, _mkt(1.5, 3.5, sport="NFL")) is None
    assert evaluate_matchup(nfl_game, nfl_fl, _mkt(3.5, 3.5, sport="NFL")) is not None

    # 3. Parity: every NBA spread verdict (evaluator & server) uses the live line as prior anchor and the default 0.65.
    calls: list[dict] = []

    def _spy(orig):
        def _wrapped(*args, **kwargs):
            if kwargs.get("sport") == "NBA":
                calls.append(dict(kwargs))
            return orig(*args, **kwargs)
        return _wrapped

    monkeypatch.setattr(evaluator_mod, "compute_signal_verdict", _spy(evaluator_mod.compute_signal_verdict))
    monkeypatch.setattr(server_mod, "compute_signal_verdict", _spy(server_mod.compute_signal_verdict))

    db_file = tmp_path / "nba_live_anchor.db"
    init_db(db_path=db_file)
    with db_session(db_path=db_file) as conn:
        conn.executemany(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, 'NBA', ?, ?, ?, 'scheduled')",
            [
                ("inj_moved", "Orlando Magic", "Miami Heat", tip_iso),
                ("nba_val", "Oklahoma City Thunder", "Charlotte Hornets", tip_iso),
                ("nba_crash", "Atlanta Hawks", "Chicago Bulls", tip_iso),
            ],
        )
        conn.executemany(
            "INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, net_metric, pace_or_tempo, rest_days, injury_flag) VALUES ('NBA', ?, ?, ?, ?, ?, 100.0, 1, 0)",
            [
                ("Orlando Magic", curr_iso, 113.0, 111.0, 2.0),
                ("Miami Heat", curr_iso, 113.0, 111.0, 2.0),
                ("Atlanta Hawks", curr_iso, 113.0, 111.0, 2.0),
                ("Chicago Bulls", curr_iso, 113.0, 111.0, 2.0),
                ("Oklahoma City Thunder", curr_iso, 119.0, 107.0, 12.0),
                ("Charlotte Hornets", curr_iso, 108.0, 113.0, -5.0),
            ],
        )
        conn.executemany(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) VALUES (?, ?, 'consensus', ?, ?, -110, ?, -110, ?, 0)",
            [
                ("inj_moved", open_iso, "spreads", -5.0, 5.0, 1),
                ("inj_moved", curr_iso, "spreads", -1.5, 1.5, 0),
                ("inj_moved", open_iso, "spreads_1h", -3.5, 3.5, 1),
                ("inj_moved", curr_iso, "spreads_1h", -1.0, 1.0, 0),
                ("nba_val", open_iso, "spreads", -10.5, 10.5, 1),
                ("nba_val", curr_iso, "spreads", -10.5, 10.5, 0),
                ("nba_crash", open_iso, "spreads", 10.0, -10.0, 1),
                ("nba_crash", curr_iso, "spreads", 11.5, -11.5, 0),
            ],
        )
        conn.executemany(
            "INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct) VALUES (?, ?, 'action_network', ?, 35.0, 65.0, 70.0, 30.0)",
            [
                ("inj_moved", curr_iso, "spreads"),
                ("inj_moved", curr_iso, "spreads_1h"),
                ("nba_crash", curr_iso, "spreads"),
            ],
        )

    client = TestClient(create_app(db_path=db_file))
    sp = {s["game_id"]: s for s in client.get("/api/signals/active?sport=NBA&market=spreads").json()["signals"]}
    s1h = {s["game_id"]: s for s in client.get("/api/signals/active?sport=NBA&market=spreads_1h").json()["signals"]}
    raw = {
        s["game_id"]: s
        for s in compute_active_signals_for_market(db_file, sport="NBA", market="spreads", include_raw_inputs=True)["signals"]
    }

    assert sp["inj_moved"]["verdict"] == "SKIP"
    assert sp["inj_moved"]["fair_line"] == pytest.approx(-1.7, abs=0.01)
    assert sp["inj_moved"]["stat_edge"] == pytest.approx(0.2, abs=0.02)
    assert s1h["inj_moved"]["verdict"] == "SKIP"
    assert s1h["inj_moved"]["fair_line"] == pytest.approx(-0.92, abs=0.01)
    assert sp["nba_crash"]["verdict"] == "SKIP"

    val = sp["nba_val"]
    assert val["verdict"] == "MAYBE" and val["tier"] == 2
    assert val["fair_line"] == pytest.approx(raw["nba_val"]["raw_inputs"]["raw_fair_spread"], abs=0.01)
    assert raw["nba_val"]["raw_inputs"]["prior_weight_used"] == pytest.approx(0.65)
    assert "nba_spread_model_weight" not in raw["nba_val"]["raw_inputs"]
    live_val_cov, _, _, _, _ = simulate_spread_probability(
        "NBA", val["side_fair_line"], val["side_market_line"], val["side_odds"], opening_side_line=val["side_market_line"]
    )
    assert val["cover_prob_pct"] == pytest.approx(live_val_cov, abs=0.05)

    hist = client.get("/api/odds/history/inj_moved?market=spreads").json()
    assert hist["fair_home_spread"] == pytest.approx(-1.7, abs=0.01)
    assert "raw_fair_home_spread" not in hist

    assert calls, "expected NBA spread verdicts to be computed"
    for kw in calls:
        assert kw.get("prior_weight") is None
        assert kw["opening_side_line"] == kw["side_market_line"]

    # 4. Calc. MX keeps the per-sport live-line prior (no NBA spread zeroing).
    panel = Path("frontend/src/utils/lineModel.ts").read_text(encoding="utf-8")
    assert "const priorWeight = OPENING_PRIOR_WEIGHT_BY_SPORT[sport] ?? 0.15;" in panel
    assert not _re.search(r"sport === 'NBA' && !isTotals && !isMoneyline", panel)


def test_nba_spread_anchor_oos_artifact_keeps_production_thresholds() -> None:
    """validation/nba_spread_anchor_oos_results.json (zero-leakage, live-line anchor) backs the production thresholds."""
    import pytest

    from config.settings import settings

    res = json.loads(Path("validation/nba_spread_anchor_oos_results.json").read_text(encoding="utf-8"))
    assert res["production"]["nba_edge_threshold"] == settings.nba_edge_threshold == 2.0
    assert res["production"]["nba_1h_edge_threshold"] == settings.nba_1h_edge_threshold == 1.5
    for key, dec in res["decision"].items():
        if not dec["changed"]:
            assert dec["threshold"] == (1.5 if key.endswith("_1h") else 2.0)
    espn = res["espn_bet_dk_full_game"]
    prod = next(x for x in espn["entry_open_zero_leakage"]["by_threshold"] if x["threshold"] == 2.0)
    assert prod["avg_clv_ci_95"][0] > 0.0  # live-anchored 2.0 signals beat the close OOS
    cal = espn["calibration_entry_open"]["production_live_prior065"]
    assert cal["ece_pp_triggered"] < 3.0
    assert cal["mean_cover_prob_triggered_pct"] == pytest.approx(cal["realized_wr_triggered_pct"], abs=3.0)
    blend = espn["opener_blend_check"]["w_0.30"]["paired_vs_opener_close"]
    assert blend["delta_mae"] > 0.0 and blend["significant"]  # opener-anchored w=0.30 is worse than the opener

    # Action Network track (local --with-an run): full-game & 1H nested walk-forward keep production thresholds.
    an_full = res["action_network_full_game"]
    an_1h = res["action_network_1h"]
    assert an_full["entry_open_zero_leakage"]["nested_walk_forward"]["pooled_oos"]
    assert an_1h["entry_open_zero_leakage"]["nested_walk_forward"]["pooled_oos"]
    assert res["decision"]["action_network_full_game"] == {**res["decision"]["action_network_full_game"], "threshold": 2.0, "changed": False}
    assert res["decision"]["action_network_1h"] == {**res["decision"]["action_network_1h"], "threshold": 1.5, "changed": False}
    an_prod = next(x for x in an_full["entry_open_zero_leakage"]["by_threshold"] if x["threshold"] == 2.0)
    assert an_prod["avg_clv_ci_95"][0] > 0.0
    assert an_full["calibration_entry_open"]["production_live_prior065"]["ece_pp_triggered"] < 3.0
    blend_1h = an_1h["opener_blend_check"]["w_0.30"]["paired_vs_opener_close"]
    assert blend_1h["delta_mae"] > 0.0 and blend_1h["significant"]


def test_nfl_moneyline_and_spread_share_points_ridge_fair_margin_1to1(tmp_path: Path) -> None:
    """
    Paso 5 NFL (Fix 1): NFL Spread and NFL Moneyline derive strictly from the SAME points-ridge fair margin
    (pr_h - pr_a + 1.5 + 0.5*(a_inj - h_inj), 0.0 HFA neutral) with no second margin source for ML, and keep
    1:1 parity between evaluate_matchup / evaluate_moneyline_matchup and /api/signals/active (NFL 1/3 guard intact).
    """
    import pytest

    from api.server import compute_active_signals_for_market
    from engine.evaluator import evaluate_moneyline_matchup
    from engine.fair_line import compute_fair_line_for_game
    from engine.market_signals import analyze_game_market, analyze_moneyline_market

    db_file = tmp_path / "nfl_unified_margin.db"
    init_db(db_path=db_file)
    now_dt = datetime.now(timezone.utc)
    open_iso = (now_dt - timedelta(hours=6)).isoformat()
    curr_iso = (now_dt - timedelta(hours=1)).isoformat()
    tip_iso = (now_dt + timedelta(hours=8)).isoformat()

    # Deliberately set opposite-sign EPA metrics vs power_rating so any hidden EPA margin source in ML fails immediately.
    # Home KC pr=+5.0, Away LV pr=-2.0, injuries: KC=1.0, LV=3.0 => margin = 5.0 - (-2.0) + 1.5 + 0.5*(3.0 - 1.0) = +9.5
    # Neutral game (same teams, is_neutral=1): margin = 5.0 - (-2.0) + 0.0 + 0.5*(3.0 - 1.0) = +8.0
    with db_session(db_path=db_file) as conn:
        conn.executemany(
            """
            INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, is_neutral)
            VALUES (?, 'NFL', ?, ?, ?, 'scheduled', ?)
            """,
            [
                ("nfl_home_2of3", "Kansas City Chiefs", "Las Vegas Raiders", tip_iso, 0),
                ("nfl_neutral_1of3", "Kansas City Chiefs", "Las Vegas Raiders", tip_iso, 1),
            ],
        )
        conn.executemany(
            """
            INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, net_metric, pace_or_tempo, rest_days, injury_flag, power_rating)
            VALUES ('NFL', ?, ?, ?, ?, ?, 63.0, 7, 0, ?)
            """,
            [
                # Legacy EPA strongly favors LV (-0.15 vs +0.15), while points-ridge power_rating strongly favors KC (+5.0 vs -2.0)
                ("Kansas City Chiefs", curr_iso, -0.10, 0.05, -0.15, 5.0),
                ("Las Vegas Raiders", curr_iso, 0.10, -0.05, 0.15, -2.0),
            ],
        )
        conn.executemany(
            """
            INSERT INTO team_injuries (sport, team, player_name, position, status, injury_type, short_comment, impact_points, updated_at)
            VALUES ('NFL', ?, ?, 'WR', 'Out', 'Hamstring', 'Out for Sunday', ?, ?)
            """,
            [
                ("Kansas City Chiefs", "KC WR1", 1.0, curr_iso),
                ("Las Vegas Raiders", "LV QB1", 3.0, curr_iso),
            ],
        )
        for gid in ("nfl_home_2of3", "nfl_neutral_1of3"):
            conn.executemany(
                """
                INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing)
                VALUES (?, ?, 'consensus', ?, ?, -110, ?, -110, ?, 0)
                """,
                [
                    (gid, open_iso, "spreads", -3.0, 3.0, 1),
                    (gid, curr_iso, "spreads", -3.0, 3.0, 0),
                    (gid, open_iso, "totals", 44.5, 44.5, 1),
                    (gid, curr_iso, "totals", 44.5, 44.5, 0),
                ],
            )
            conn.executemany(
                """
                INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing)
                VALUES (?, ?, 'consensus', ?, ?, ?, 0)
                """,
                [(gid, open_iso, -145, 125, 1), (gid, curr_iso, -145, 125, 0)],
            )
        # Sharp confirmation on home for nfl_home_2of3; flat splits on nfl_neutral_1of3 (keeps 1/3 -> SKIP)
        conn.executemany(
            """
            INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct)
            VALUES (?, ?, 'action_network', ?, ?, ?, ?, ?)
            """,
            [
                ("nfl_home_2of3", curr_iso, "spreads", 38.0, 62.0, 66.0, 34.0),
                ("nfl_home_2of3", curr_iso, "moneyline", 38.0, 62.0, 66.0, 34.0),
                ("nfl_neutral_1of3", curr_iso, "spreads", 50.0, 50.0, 50.0, 50.0),
                ("nfl_neutral_1of3", curr_iso, "moneyline", 50.0, 50.0, 50.0, 50.0),
            ],
        )

    sp_payload = {
        s["game_id"]: s
        for s in compute_active_signals_for_market(db_file, sport="NFL", market="spreads", include_raw_inputs=True)["signals"]
    }
    ml_payload = {
        s["game_id"]: s
        for s in compute_active_signals_for_market(db_file, sport="NFL", market="moneyline", include_raw_inputs=True)["signals"]
    }
    tot_payload = {
        s["game_id"]: s
        for s in compute_active_signals_for_market(db_file, sport="NFL", market="totals", include_raw_inputs=True)["signals"]
    }

    expected_fair_spreads = {"nfl_home_2of3": -9.5, "nfl_neutral_1of3": -8.0}
    for gid, exp_sp in expected_fair_spreads.items():
        sp_s, ml_s, tot_s = sp_payload[gid], ml_payload[gid], tot_payload[gid]
        # Exact same points-ridge fair spread across Spreads, Moneyline, and Totals (never legacy EPA!)
        assert sp_s["fair_line"] == pytest.approx(exp_sp, abs=1e-6)
        assert sp_s["raw_inputs"]["raw_fair_spread"] == pytest.approx(exp_sp, abs=1e-6)
        assert ml_s["raw_inputs"]["raw_fair_spread"] == pytest.approx(exp_sp, abs=1e-6)
        assert tot_s["raw_inputs"]["raw_fair_spread"] == pytest.approx(exp_sp, abs=1e-6)
        # Exact same simulated ML win probabilities from that single fair margin + live spread prior
        _, _, ref_joint = simulate_joint_scores(
            "NFL", fair_home_spread=exp_sp, fair_total=sp_s["fair_total"], opening_home_spread=-3.0, opening_total=44.5
        )
        assert ml_s["fair_line"] == ref_joint.home_win_prob_pct
        assert ml_s["moneyline"]["home_win_prob_pct"] == ref_joint.home_win_prob_pct
        assert sp_s["moneyline"]["home_win_prob_pct"] == ref_joint.home_win_prob_pct
        assert tot_s["moneyline"]["home_win_prob_pct"] == ref_joint.home_win_prob_pct
        assert ml_s["moneyline"]["home_win_prob_pct"] > 60.0  # Proves KC (+5.0 PR) drives ML, not inverted EPA

        # 1:1 parity with engine/evaluator.py (evaluate_matchup + evaluate_moneyline_matchup)
        is_neut = gid == "nfl_neutral_1of3"
        game_dict = {
            "game_id": gid,
            "sport": "NFL",
            "home_team": "Kansas City Chiefs",
            "away_team": "Las Vegas Raiders",
            "commence_time": tip_iso,
            "is_neutral": int(is_neut),
        }
        fair_ev = compute_fair_line_for_game(
            "NFL", "Kansas City Chiefs", "Las Vegas Raiders", db_path=db_file, is_neutral=is_neut
        )
        assert fair_ev is not None and fair_ev.fair_home_spread == pytest.approx(exp_sp, abs=1e-6)
        sp_mkt = analyze_game_market(gid, "NFL", db_path=db_file, market="spreads")
        tot_mkt = analyze_game_market(gid, "NFL", db_path=db_file, market="totals")
        ml_res = analyze_moneyline_market(gid, "NFL", db_path=db_file)
        assert sp_mkt is not None and tot_mkt is not None and ml_res is not None
        ml_mkt, ml_snaps = ml_res

        ev_sp = evaluate_matchup(game_dict, fair_ev, sp_mkt, market_type="spreads")
        ev_ml = evaluate_moneyline_matchup(game_dict, fair_ev, ml_mkt, ml_snaps, spread_market=sp_mkt, total_market=tot_mkt)

        if gid == "nfl_home_2of3":
            assert ev_sp is not None and ev_sp.side_key == "home" and sp_s["verdict"] == "PICK"
            assert ev_ml is not None and ev_ml.side_key == "home" and ml_s["verdict"] == "PICK"
            assert ev_ml.fair_line == ml_s["side_fair_line"] == ref_joint.home_win_prob_pct
            assert ev_ml.stat_edge == ml_s["stat_edge"]
            assert ev_ml.tier == ml_s["tier"] == 1 and ev_ml.stake_units == ml_s["stake_units"] == 0.75
            assert ev_ml.fair_home_spread == ev_sp.fair_home_spread == pytest.approx(exp_sp, abs=1e-6)
        else:
            # NFL 1/3 -> SKIP guard stays untouched in both evaluator and /api/signals/active
            assert ev_sp is None and sp_s["verdict"] == "SKIP" and sp_s["tier"] == 0
            assert ev_ml is None and ml_s["verdict"] == "SKIP" and ml_s["tier"] == 0


def test_missing_fair_never_falls_back_to_pickem_skip_and_none_parity(tmp_path: Path) -> None:
    """
    Paso 5 NFL (Fix 2): Removing the pick'em (0.0) fallback in api/server.py.
    When team_stats / fair is missing:
      - evaluate_matchup / evaluate_moneyline_matchup / evaluate_total_matchup return None.
      - /api/signals/active returns SKIP (tier 0, stake 0, ev 0, kelly 0, fair_line pillar False, moneyline None)
        across moneyline, spreads, and totals — NEVER 50/50 pick'em, even with Sharp+RLM or without spread snapshots.
      - log_active_model_predictions never logs missing-fair rows into model_predictions_log.
    """
    from api.server import compute_active_signals_for_market
    from engine.evaluator import evaluate_moneyline_matchup, evaluate_total_matchup
    from engine.market_signals import analyze_game_market, analyze_moneyline_market
    from validation.calibration import log_active_model_predictions

    db_file = tmp_path / "nfl_missing_fair.db"
    init_db(db_path=db_file)
    now_dt = datetime.now(timezone.utc)
    open_iso = (now_dt - timedelta(hours=6)).isoformat()
    curr_iso = (now_dt - timedelta(hours=1)).isoformat()
    tip_iso = (now_dt + timedelta(hours=8)).isoformat()

    # Deliberately insert NO team_stats rows so fair is None for both games.
    # g_no_spread: ML only (-320 / +260 => 73.7% / 26.3%) with Sharp + RLM on away underdog.
    #   Before fix: fair_sp_val=0.0 + curr_sp_val=None => literal 50.0% / 50.0% pick'em & +23.7pp fake edge -> PICK!
    # g_with_spread: ML (-320 / +260) + spread (-7.0) + total (45.0) + Sharp + RLM on away/under.
    #   Before fix: fair_sp_val=0.0 pulled -7.0 -> -4.55 (fake underdog ML edge) and totals emitted fake ML block!
    with db_session(db_path=db_file) as conn:
        conn.executemany(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, 'NFL', ?, ?, ?, 'scheduled')",
            [
                ("g_no_spread", "Baltimore Ravens", "New York Jets", tip_iso),
                ("g_with_spread", "Buffalo Bills", "Carolina Panthers", tip_iso),
            ],
        )
        conn.executemany(
            """
            INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing)
            VALUES (?, ?, 'consensus', ?, ?, ?, 0)
            """,
            [
                ("g_no_spread", open_iso, -420, 340, 1),
                ("g_no_spread", curr_iso, -320, 260, 0),
                ("g_with_spread", open_iso, -420, 340, 1),
                ("g_with_spread", curr_iso, -320, 260, 0),
            ],
        )
        conn.executemany(
            """
            INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing)
            VALUES ('g_with_spread', ?, 'consensus', ?, ?, -110, ?, -110, ?, 0)
            """,
            [
                (open_iso, "spreads", -8.5, 8.5, 1),
                (curr_iso, "spreads", -7.0, 7.0, 0),
                (open_iso, "totals", 47.0, 47.0, 1),
                (curr_iso, "totals", 45.0, 45.0, 0),
            ],
        )
        conn.executemany(
            """
            INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct)
            VALUES (?, ?, 'action_network', ?, 70.0, 30.0, 32.0, 68.0)
            """,
            [
                ("g_no_spread", curr_iso, "moneyline"),
                ("g_with_spread", curr_iso, "moneyline"),
                ("g_with_spread", curr_iso, "spreads"),
                ("g_with_spread", curr_iso, "totals"),
            ],
        )

    # 1. Evaluator direct calls with fair=None return None (never crash or emit pick'em)
    g_dict = {
        "game_id": "g_with_spread",
        "sport": "NFL",
        "home_team": "Buffalo Bills",
        "away_team": "Carolina Panthers",
        "commence_time": tip_iso,
    }
    sp_mkt = analyze_game_market("g_with_spread", "NFL", db_path=db_file, market="spreads")
    tot_mkt = analyze_game_market("g_with_spread", "NFL", db_path=db_file, market="totals")
    ml_res = analyze_moneyline_market("g_with_spread", "NFL", db_path=db_file)
    assert sp_mkt is not None and tot_mkt is not None and ml_res is not None
    assert evaluate_matchup(g_dict, None, sp_mkt) is None
    assert evaluate_total_matchup(g_dict, None, tot_mkt) is None
    assert evaluate_moneyline_matchup(g_dict, None, ml_res[0], ml_res[1], spread_market=sp_mkt, total_market=tot_mkt) is None

    # 2. /api/signals/active: SKIP across moneyline, spreads, totals — never 50/50 pick'em or Solo Mercado PICK
    for market in ("moneyline", "spreads", "totals"):
        payload = compute_active_signals_for_market(db_file, sport="NFL", market=market, include_raw_inputs=True)
        assert payload["count"] >= 1
        for sig in payload["signals"]:
            assert sig["verdict"] == "SKIP", (market, sig["game_id"], sig["verdict"])
            assert sig["tier"] == 0 and sig["stake_units"] == 0.0
            assert sig["ev_pct"] == 0.0 and sig["kelly_units"] == 0.0 and sig["stat_edge"] == 0.0
            assert sig["moneyline"] is None
            assert sig["confluence_pillars"]["fair_line"] is False
            assert all(s["pillars"]["fair_line"] is False and s["edge_pts"] == 0.0 and s["ev_pct"] == 0.0 for s in sig["sides"])
            assert sig["raw_inputs"]["raw_fair_spread"] is None
            if market == "moneyline":
                # Never fabricated 50/50 win probabilities on a -320/+260 game
                assert sig["fair_line"] != 50.0
                assert all(s["fair_prob"] != 50.0 for s in sig["sides"])

    # 3. Calibration logger skips missing-fair rows completely
    logged = log_active_model_predictions(db_path=db_file, now=now_dt)
    assert logged == 0


def test_nfl_ml_and_spread_share_sharp_bookmaker_priority_circa_over_consensus(tmp_path: Path) -> None:
    """
    Paso 5 NFL (Fix 3): api/server.py must select spread/total/ML anchors using the same sharp-book priority
    (pinnacle > circa > consensus > draftkings > fanduel) and UTC ordering as engine/market_signals.py and
    engine/evaluator.py, so ML never anchors to consensus while Spreads and evaluate_moneyline_matchup anchor to circa.
    """
    import pytest

    from api.server import compute_active_signals_for_market
    from engine.evaluator import evaluate_moneyline_matchup
    from engine.fair_line import compute_fair_line_for_game
    from engine.market_signals import analyze_game_market, analyze_moneyline_market

    db_file = tmp_path / "nfl_circa_parity.db"
    init_db(db_path=db_file)
    now_dt = datetime.now(timezone.utc)
    open_iso = (now_dt - timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
    # Later UTC timestamp formatted with '+00:00' (sorts BEFORE 'Z' lexicographically, after it by parse_utc!)
    curr_iso = (now_dt - timedelta(hours=1)).isoformat()
    tip_iso = (now_dt + timedelta(hours=8)).isoformat()

    with db_session(db_path=db_file) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES ('nfl_circa', 'NFL', 'Philadelphia Eagles', 'Dallas Cowboys', ?, 'scheduled')",
            (tip_iso,),
        )
        conn.executemany(
            """
            INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, net_metric, pace_or_tempo, rest_days, injury_flag, power_rating)
            VALUES ('NFL', ?, ?, 0.05, -0.02, 0.07, 63.0, 7, 0, ?)
            """,
            [
                ("Philadelphia Eagles", curr_iso, 4.0),
                ("Dallas Cowboys", curr_iso, -1.5),
            ],
        )
        # Circa (sharp #2) has spread -2.5 / total 43.0 / ML -135/+115; consensus has very different -7.5 / 49.0 / -340/+270
        conn.executemany(
            """
            INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing)
            VALUES ('nfl_circa', ?, ?, ?, ?, -110, ?, -110, ?, 0)
            """,
            [
                (open_iso, "circa", "spreads", -3.0, 3.0, 1),
                (curr_iso, "circa", "spreads", -2.5, 2.5, 0),
                (open_iso, "consensus", "spreads", -7.5, 7.5, 1),
                (curr_iso, "consensus", "spreads", -7.5, 7.5, 0),
                (open_iso, "circa", "totals", 43.0, 43.0, 1),
                (curr_iso, "circa", "totals", 43.0, 43.0, 0),
                (open_iso, "consensus", "totals", 49.0, 49.0, 1),
                (curr_iso, "consensus", "totals", 49.0, 49.0, 0),
            ],
        )
        conn.executemany(
            """
            INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing)
            VALUES ('nfl_circa', ?, ?, ?, ?, ?, 0)
            """,
            [
                (open_iso, "circa", -135, 115, 1),
                (curr_iso, "circa", -135, 115, 0),
                (open_iso, "consensus", -340, 270, 1),
                (curr_iso, "consensus", -340, 270, 0),
            ],
        )
        conn.execute(
            """
            INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct)
            VALUES ('nfl_circa', ?, 'action_network', 'moneyline', 40.0, 60.0, 66.0, 34.0)
            """,
            (curr_iso,),
        )

    sp_s = compute_active_signals_for_market(db_file, sport="NFL", market="spreads", include_raw_inputs=True)["signals"][0]
    ml_s = compute_active_signals_for_market(db_file, sport="NFL", market="moneyline", include_raw_inputs=True)["signals"][0]
    tot_s = compute_active_signals_for_market(db_file, sport="NFL", market="totals", include_raw_inputs=True)["signals"][0]

    # All 3 tabs must pick circa (-2.5 spread, 43.0 total, -135/+115 ML) — never consensus (-7.5 / 49.0 / -340)
    assert sp_s["bookmaker"] == "circa" and ml_s["bookmaker"] == "circa" and tot_s["bookmaker"] == "circa"
    assert sp_s["current_line"] == pytest.approx(-2.5, abs=1e-6)
    assert ml_s["raw_inputs"]["market_home_spread"] == pytest.approx(-2.5, abs=1e-6)
    assert tot_s["raw_inputs"]["market_home_spread"] == pytest.approx(-2.5, abs=1e-6)
    assert ml_s["raw_inputs"]["market_total"] == pytest.approx(43.0, abs=1e-6)
    assert sp_s["moneyline"] == ml_s["moneyline"] == tot_s["moneyline"]

    # 1:1 parity with evaluate_moneyline_matchup
    fair_ev = compute_fair_line_for_game("NFL", "Philadelphia Eagles", "Dallas Cowboys", db_path=db_file)
    assert fair_ev is not None and fair_ev.fair_home_spread == pytest.approx(-7.0, abs=1e-6)
    sp_mkt = analyze_game_market("nfl_circa", "NFL", db_path=db_file, market="spreads")
    tot_mkt = analyze_game_market("nfl_circa", "NFL", db_path=db_file, market="totals")
    ml_res = analyze_moneyline_market("nfl_circa", "NFL", db_path=db_file)
    assert sp_mkt is not None and tot_mkt is not None and ml_res is not None
    game_dict = {
        "game_id": "nfl_circa",
        "sport": "NFL",
        "home_team": "Philadelphia Eagles",
        "away_team": "Dallas Cowboys",
        "commence_time": tip_iso,
    }
    ev_ml = evaluate_moneyline_matchup(game_dict, fair_ev, ml_res[0], ml_res[1], spread_market=sp_mkt, total_market=tot_mkt)
    assert ev_ml is not None and ml_s["verdict"] == "PICK"
    assert ev_ml.fair_line == ml_s["side_fair_line"]
    assert ev_ml.stat_edge == ml_s["stat_edge"]
    assert ev_ml.tier == ml_s["tier"] == 1 and ev_ml.stake_units == ml_s["stake_units"] == 0.75
    assert ev_ml.recommended_side == ml_s["recommended_side"]


def test_nhl_paso6_fix1_goalie_counted_once_lambdas_spread_injuries_and_ingest(
    tmp_path: Path, monkeypatch
) -> None:
    """
    Paso 6 NHL Fix (1): Goalie quality is counted strictly ONCE:
      - Unconfirmed goalie (is_confirmed=0): h/a_goalie_adj == 0.0 (never double-counts on top of G injuries or 0.24g B2B).
      - Confirmed goalie (is_confirmed=1): h/a_goalie_adj enters ONCE into lambdas -> spread == -(lam_h - lam_a),
        excludes position=='G' injury rows (AGENTS.md invariant), and uses skater-only 0.12g B2B.
      - ingest_nhl_stats does NOT subtract -0.35 * team_gsax_map a second time on top of ga60/sos_def.
    """
    import pytest
    import ingestors.stats_nhl as stats_nhl
    from api.server import compute_active_signals_for_market
    from engine.fair_line import NHL_GOALIE_GSAX_WEIGHT, NHL_REG_SCALE, calculate_nhl_fair_line, compute_fair_line_for_game

    sea = {"team": "Seattle Kraken", "off_metric": 3.05, "def_metric": 3.05, "net_metric": 0.0, "rest_days": 0}
    dal = {"team": "Dallas Stars", "off_metric": 3.05, "def_metric": 3.05, "net_metric": 0.0, "rest_days": 2}
    sea_injs = [
        {"player_name": "Philipp Grubauer", "position": "G", "impact_points": 0.28},
        {"player_name": "Matty Beniers", "position": "C", "impact_points": 0.15},
    ]

    # 1. Unconfirmed backup (is_confirmed=0) with worse GSAx (-0.50 vs +0.10 starter):
    #    MUST keep goalie_adj == 0.0 so Grubauer (G 0.28) + full B2B (0.24) are NOT double-counted with h_goalie_adj!
    fair_unconf_backup = calculate_nhl_fair_line(
        sea,
        dal,
        home_injury_impact=0.43,
        league_avg_goals=3.05,
        home_goalie={"goalie_name": "Joey Daccord", "is_confirmed": 0, "gsax_per_60": -0.50},
        home_team_starter_gsax=0.10,
        home_injuries=sea_injs,
    )
    fair_unconf_starter = calculate_nhl_fair_line(
        sea,
        dal,
        home_injury_impact=0.43,
        league_avg_goals=3.05,
        home_goalie={"goalie_name": "Philipp Grubauer", "is_confirmed": 0, "gsax_per_60": 0.10},
        home_team_starter_gsax=0.10,
        home_injuries=sea_injs,
    )
    assert fair_unconf_backup.components["goalie_adj"] == 0.0
    assert fair_unconf_backup.home_injury_impact == pytest.approx(0.43, abs=1e-3)
    assert fair_unconf_backup.rest_adjustment == pytest.approx(-0.32, abs=1e-2)  # full 0.24 * 1.35 B2B
    assert fair_unconf_backup.components["lambda_away"] == fair_unconf_starter.components["lambda_away"]
    assert fair_unconf_backup.fair_home_spread == fair_unconf_starter.fair_home_spread

    # 2. Confirmed backup (is_confirmed=1):
    #    Applies h_goalie_adj ONCE into exp_away_reg -> lam_away; spread == -(lam_home - lam_away) strictly;
    #    excludes G injury row (0.15 skater-only) and uses skater-only 0.12g B2B.
    fair_conf_base = calculate_nhl_fair_line(
        sea,
        dal,
        home_injury_impact=0.43,
        league_avg_goals=3.05,
        home_goalie={"goalie_name": "Philipp Grubauer", "is_confirmed": 1, "gsax_per_60": 0.10},
        home_team_starter_gsax=0.10,
        home_injuries=sea_injs,
    )
    fair_conf_backup = calculate_nhl_fair_line(
        sea,
        dal,
        home_injury_impact=0.43,
        league_avg_goals=3.05,
        home_goalie={"goalie_name": "Joey Daccord", "is_confirmed": 1, "gsax_per_60": -0.50},
        home_team_starter_gsax=0.10,
        home_injuries=sea_injs,
    )
    expected_g_adj = (-0.50 - 0.10) * NHL_GOALIE_GSAX_WEIGHT  # -0.27
    assert fair_conf_backup.components["goalie_adj"] == pytest.approx(expected_g_adj, abs=1e-3)
    assert fair_conf_backup.home_injury_impact == pytest.approx(0.15, abs=1e-3)  # G injury excluded
    assert fair_conf_backup.rest_adjustment == pytest.approx(-0.16, abs=1e-2)  # skater-only 0.12 * 1.35 B2B
    # Goalie delta enters ONLY lam_away (never lam_home) and enters spread strictly via -(lam_home - lam_away)
    assert fair_conf_backup.components["lambda_home"] == fair_conf_base.components["lambda_home"]
    lam_a_delta = fair_conf_backup.components["lambda_away"] - fair_conf_base.components["lambda_away"]
    assert lam_a_delta == pytest.approx(-expected_g_adj * NHL_REG_SCALE, abs=0.003)
    assert fair_conf_backup.expected_home_margin == pytest.approx(
        round(fair_conf_backup.components["lambda_home"] - fair_conf_backup.components["lambda_away"], 2),
        abs=1e-6,
    )
    assert fair_conf_backup.fair_home_spread == pytest.approx(
        round(-(fair_conf_backup.components["lambda_home"] - fair_conf_backup.components["lambda_away"]), 2),
        abs=1e-6,
    )
    # Margin shift equals lam_a_delta ONCE (not 2x from adding goalie_adj separately to spread)
    margin_shift = fair_conf_base.expected_home_margin - fair_conf_backup.expected_home_margin
    assert margin_shift == pytest.approx(lam_a_delta, abs=0.015)

    # 3. ingest_nhl_stats must NOT subtract -0.35 * team_gsax_map a second time from def_metric
    db_file = tmp_path / "nhl_paso6_fix1.db"
    init_db(db_path=db_file)
    monkeypatch.setattr(
        stats_nhl,
        "_fetch_moneypuck_teams_for_season",
        lambda yr: {
            "Seattle Kraken": {
                "gp": 25.0,
                "ice_hrs": 25.0,
                "gf60": 3.00,
                "ga60": 3.00,
                "xgf60": 3.00,
                "xga60": 3.00,
                "xgf_5v5": 2.40,
                "xga_5v5": 2.40,
                "sf60": 29.0,
                "sa60": 29.0,
                "xg_pct": 0.50,
                "hd_sa_pg": 8.0,
                "pk_ga60": 6.0,
            }
        }
        if yr == 2026
        else {},
    )
    monkeypatch.setattr(
        stats_nhl,
        "_fetch_moneypuck_goalies",
        lambda _yr: [
            {
                "team": "Seattle Kraken",
                "goalie_name": "Philipp Grubauer",
                "is_starter": 1,
                "games_played": 20,
                "icetime_sec": 60000.0,
                "gsax_per_60": 0.80,  # Large positive GSAx would have dropped def_metric to 2.72 under old double-count
                "save_pct": 0.925,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        ],
    )
    monkeypatch.setattr(stats_nhl, "_fetch_nhl_api_team_summary", lambda _sid: {})
    monkeypatch.setattr(stats_nhl, "_fetch_nhl_recent_games_and_rest", lambda days_back=32: ([], {"Seattle Kraken": 2}))
    assert stats_nhl.ingest_nhl_stats(season_year=2026, db_path=db_file) == 1
    with db_session(db_path=db_file, read_only=True) as conn:
        row = conn.execute("SELECT off_metric, def_metric FROM team_stats WHERE sport='NHL' AND team='Seattle Kraken'").fetchone()
    assert row["off_metric"] == pytest.approx(3.00, abs=1e-3)
    assert row["def_metric"] == pytest.approx(3.00, abs=1e-3)  # No -0.35 * 0.80 = -0.28 double-count

    # 4. 1:1 parity between compute_fair_line_for_game and /api/signals/active for unconfirmed backup + G injury
    now_u = datetime.now(timezone.utc)
    now_iso, open_iso, tip_iso = now_u.isoformat(), (now_u - timedelta(hours=6)).isoformat(), (now_u + timedelta(hours=5)).isoformat()
    with db_session(db_path=db_file) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, is_indoor) VALUES ('nhl_f1', 'NHL', 'Seattle Kraken', 'Dallas Stars', ?, 'scheduled', 1)",
            (tip_iso,),
        )
        conn.execute(
            "INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, pace_or_tempo, rest_days, injury_flag, net_metric) VALUES ('NHL', 'Dallas Stars', ?, 3.00, 3.00, 58.0, 2, 0, 0.0)",
            (now_iso,),
        )
        conn.execute(
            "INSERT INTO team_injuries (sport, team, player_name, position, status, injury_type, short_comment, reported_at, impact_points, is_recent, updated_at) VALUES ('NHL', 'Seattle Kraken', 'Philipp Grubauer', 'G', 'Injured Reserve', 'Lower Body', 'IR', ?, 0.28, 1, ?)",
            (now_iso, now_iso),
        )
        conn.execute(
            "INSERT INTO nhl_game_goalies (game_id, team, goalie_name, is_confirmed, gsax_per_60, save_pct, games_played, updated_at) VALUES ('nhl_f1', 'Seattle Kraken', 'Joey Daccord', 0, -0.50, 0.875, 10, ?)",
            (now_iso,),
        )
        conn.executemany(
            "INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing) VALUES ('nhl_f1', ?, 'pinnacle', -105, -115, ?, 0)",
            [(open_iso, 1), (now_iso, 0)],
        )
    fair_db = compute_fair_line_for_game("NHL", "Seattle Kraken", "Dallas Stars", db_path=db_file, game_id="nhl_f1", commence_time=tip_iso)
    sig_ml = compute_active_signals_for_market(db_file, sport="NHL", market="moneyline", include_raw_inputs=True)["signals"][0]
    assert fair_db is not None
    assert fair_db.components["goalie_adj"] == 0.0
    assert fair_db.home_injury_impact == pytest.approx(0.28, abs=1e-3)
    assert sig_ml["home_injury_impact"] == pytest.approx(fair_db.home_injury_impact, abs=1e-3)
    assert sig_ml["nhl_context"]["lambda_home"] == fair_db.components["lambda_home"]
    assert sig_ml["nhl_context"]["lambda_away"] == fair_db.components["lambda_away"]
    assert sig_ml["nhl_context"]["home_goalie_confirmed"] is False


def test_nhl_paso6_fix2_real_official_starter_confirmation_leaders0_stays_probable(
    tmp_path: Path, monkeypatch
) -> None:
    """
    Paso 6 NHL Fix (2): Official free NHL starter confirmation:
      - leaders[0] during gameState PRE/LIVE without explicit starter=True MUST remain probable (is_confirmed=0).
      - Official NHL boxscore playerByGameStats.*.goalies with starter=True sets is_confirmed=1 and resolves full name/GSAx.
      - Explicit starter=True in landing leaders sets is_confirmed=1; unconfirmed FUT picks max(gamesPlayed) with is_confirmed=0.
    """
    import pytest
    from zoneinfo import ZoneInfo
    import ingestors.stats_nhl as stats_nhl

    db_file = tmp_path / "nhl_paso6_fix2.db"
    init_db(db_path=db_file)
    et_today = datetime.now(ZoneInfo("America/New_York")).date()
    today_iso = datetime(et_today.year, et_today.month, et_today.day, 23, 0, tzinfo=timezone.utc).isoformat()
    now_iso = datetime.now(timezone.utc).isoformat()

    with db_session(db_path=db_file) as conn:
        conn.executemany(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, is_indoor) VALUES (?, 'NHL', ?, ?, ?, 'scheduled', 1)",
            [
                ("g_pre_unconf", "Boston Bruins", "Detroit Red Wings", today_iso),
                ("g_pre_boxconf", "Toronto Maple Leafs", "Montreal Canadiens", today_iso),
                ("g_fut_mixed", "Dallas Stars", "Vancouver Canucks", today_iso),
            ],
        )
        conn.executemany(
            "INSERT INTO nhl_team_goalies (team, goalie_name, is_starter, games_played, icetime_sec, gsax_per_60, save_pct, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("Boston Bruins", "Jeremy Swayman", 1, 22, 65000.0, 0.320, 0.918, now_iso),
                ("Boston Bruins", "Michael DiPietro", 0, 7, 20000.0, -0.180, 0.885, now_iso),
                ("Detroit Red Wings", "John Gibson", 1, 18, 52000.0, -0.110, 0.895, now_iso),
                ("Toronto Maple Leafs", "Joseph Woll", 1, 19, 56000.0, 0.250, 0.915, now_iso),
                ("Montreal Canadiens", "Sam Montembeault", 1, 20, 58000.0, 0.090, 0.904, now_iso),
                ("Dallas Stars", "Jake Oettinger", 1, 22, 64000.0, 0.450, 0.922, now_iso),
                ("Dallas Stars", "Casey DeSmith", 0, 8, 23000.0, 0.050, 0.902, now_iso),
                ("Vancouver Canucks", "Leevi Merilainen", 1, 21, 61000.0, 0.140, 0.909, now_iso),
            ],
        )

    class _FakeResp:
        def __init__(self, payload: dict, status_code: int = 200):
            self._payload = payload
            self.status_code = status_code

        def json(self) -> dict:
            return self._payload

    today_str = et_today.strftime("%Y-%m-%d")

    def _fake_get(url: str, **_kwargs):
        if url.endswith(f"/v1/score/{today_str}"):
            return _FakeResp(
                {
                    "games": [
                        {"id": 1001, "gameState": "PRE", "homeTeam": {"abbrev": "BOS"}, "awayTeam": {"abbrev": "DET"}},
                        {"id": 1002, "gameState": "PRE", "homeTeam": {"abbrev": "TOR"}, "awayTeam": {"abbrev": "MTL"}},
                        {"id": 1003, "gameState": "FUT", "homeTeam": {"abbrev": "DAL"}, "awayTeam": {"abbrev": "VAN"}},
                    ]
                }
            )
        if "/v1/score/" in url:
            return _FakeResp({"games": []})
        # Game 1001: PRE state, leaders[0] is backup DiPietro with NO starter=True; boxscore has no starter=True yet
        if "/gamecenter/1001/landing" in url:
            return _FakeResp(
                {
                    "gameState": "PRE",
                    "matchup": {
                        "goalieComparison": {
                            "homeTeam": {
                                "leaders": [
                                    {"playerId": 1, "firstName": {"default": "Michael"}, "lastName": {"default": "DiPietro"}, "gamesPlayed": 7, "savePctg": 0.885},
                                    {"playerId": 2, "firstName": {"default": "Jeremy"}, "lastName": {"default": "Swayman"}, "gamesPlayed": 22, "savePctg": 0.918},
                                ]
                            },
                            "awayTeam": {
                                "leaders": [
                                    {"playerId": 3, "firstName": {"default": "John"}, "lastName": {"default": "Gibson"}, "gamesPlayed": 18, "savePctg": 0.895},
                                ]
                            },
                        }
                    },
                }
            )
        if "/gamecenter/1001/boxscore" in url:
            return _FakeResp(
                {
                    "gameState": "PRE",
                    "playerByGameStats": {
                        "homeTeam": {"goalies": [{"playerId": 1, "name": {"default": "M. DiPietro"}, "starter": None, "toi": "00:00"}]},
                        "awayTeam": {"goalies": [{"playerId": 3, "name": {"default": "J. Gibson"}, "starter": False, "toi": "00:00"}]},
                    },
                }
            )
        # Game 1002: PRE state, official NHL boxscore confirms abbreviated starters (starter=True)
        if "/gamecenter/1002/landing" in url:
            return _FakeResp({"gameState": "PRE", "matchup": {}})
        if "/gamecenter/1002/boxscore" in url:
            return _FakeResp(
                {
                    "gameState": "PRE",
                    "playerByGameStats": {
                        "homeTeam": {
                            "goalies": [
                                {"playerId": 10, "name": {"default": "J. Woll"}, "starter": True, "savePctg": 0.915},
                                {"playerId": 11, "name": {"default": "A. Stolarz"}, "starter": False, "savePctg": 0.901},
                            ]
                        },
                        "awayTeam": {
                            "goalies": [
                                {"playerId": 12, "name": {"default": "S. Montembeault"}, "starter": True, "savePctg": 0.904},
                            ]
                        },
                    },
                }
            )
        # Game 1003: FUT state, DAL has leaders[0]=backup (8 GP) & leaders[1]=starter (22 GP) with no flag;
        # VAN has explicit starter=True with diacritic name "Leevi Meriläinen"
        if "/gamecenter/1003/landing" in url:
            return _FakeResp(
                {
                    "gameState": "FUT",
                    "matchup": {
                        "goalieComparison": {
                            "homeTeam": {
                                "leaders": [
                                    {"playerId": 20, "firstName": {"default": "Casey"}, "lastName": {"default": "DeSmith"}, "gamesPlayed": 8},
                                    {"playerId": 21, "firstName": {"default": "Jake"}, "lastName": {"default": "Oettinger"}, "gamesPlayed": 22},
                                ]
                            },
                            "awayTeam": {
                                "leaders": [
                                    {"playerId": 22, "firstName": {"default": "Leevi"}, "lastName": {"default": "Meriläinen"}, "gamesPlayed": 21, "starter": True},
                                ]
                            },
                        }
                    },
                }
            )
        return _FakeResp({}, status_code=404)

    monkeypatch.setattr(stats_nhl.cffi_requests, "get", _fake_get)
    upserted = stats_nhl.fetch_nhl_confirmed_goalies(db_path=db_file)
    assert upserted == 6

    with db_session(db_path=db_file, read_only=True) as conn:
        rows = {
            (r["game_id"], r["team"]): dict(r)
            for r in conn.execute("SELECT * FROM nhl_game_goalies").fetchall()
        }

    # Scenario A (PRE without official starter=True): leaders[0] stays probable with is_confirmed == 0!
    assert rows[("g_pre_unconf", "Boston Bruins")]["goalie_name"] == "Michael DiPietro"
    assert rows[("g_pre_unconf", "Boston Bruins")]["is_confirmed"] == 0
    assert rows[("g_pre_unconf", "Detroit Red Wings")]["goalie_name"] == "John Gibson"
    assert rows[("g_pre_unconf", "Detroit Red Wings")]["is_confirmed"] == 0

    # Scenario B (official boxscore starter=True): is_confirmed == 1 + full name & MoneyPuck GSAx resolved!
    assert rows[("g_pre_boxconf", "Toronto Maple Leafs")]["goalie_name"] == "Joseph Woll"
    assert rows[("g_pre_boxconf", "Toronto Maple Leafs")]["is_confirmed"] == 1
    assert rows[("g_pre_boxconf", "Toronto Maple Leafs")]["gsax_per_60"] == pytest.approx(0.250, abs=1e-3)
    assert rows[("g_pre_boxconf", "Montreal Canadiens")]["goalie_name"] == "Sam Montembeault"
    assert rows[("g_pre_boxconf", "Montreal Canadiens")]["is_confirmed"] == 1
    assert rows[("g_pre_boxconf", "Montreal Canadiens")]["gsax_per_60"] == pytest.approx(0.090, abs=1e-3)

    # Scenario C (FUT): unconfirmed DAL picks max GP starter (Oettinger) with is_confirmed=0;
    # explicit VAN starter=True gets is_confirmed=1 and matches diacritic-folded MoneyPuck GSAx.
    assert rows[("g_fut_mixed", "Dallas Stars")]["goalie_name"] == "Jake Oettinger"
    assert rows[("g_fut_mixed", "Dallas Stars")]["is_confirmed"] == 0
    assert rows[("g_fut_mixed", "Vancouver Canucks")]["is_confirmed"] == 1
    assert rows[("g_fut_mixed", "Vancouver Canucks")]["gsax_per_60"] == pytest.approx(0.140, abs=1e-3)

    # Scenario D: once a starter is confirmed it is never downgraded. A finished game (NHL OFF/FINAL while Action
    # Network still says live) is skipped, and a later probable-only pass (no starter flag) never sets 1 -> 0.
    def _fake_get_after(url: str, **kw):
        if "/v1/score/" in url:
            return _fake_get(url, **kw)
        if "/gamecenter/1002/landing" in url:
            return _FakeResp(
                {
                    "gameState": "OFF",
                    "matchup": {
                        "goalieComparison": {
                            "homeTeam": {"leaders": [{"playerId": 11, "firstName": {"default": "Anthony"}, "lastName": {"default": "Stolarz"}, "gamesPlayed": 30}]},
                            "awayTeam": {"leaders": [{"playerId": 13, "firstName": {"default": "Jakub"}, "lastName": {"default": "Dobes"}, "gamesPlayed": 25}]},
                        }
                    },
                }
            )
        if "/gamecenter/1002/boxscore" in url:
            raise AssertionError("finished games must not query the boxscore")
        if "/gamecenter/1003/landing" in url:
            return _FakeResp(
                {
                    "gameState": "PRE",
                    "matchup": {
                        "goalieComparison": {
                            "homeTeam": {"leaders": [{"playerId": 21, "firstName": {"default": "Jake"}, "lastName": {"default": "Oettinger"}, "gamesPlayed": 22}]},
                            "awayTeam": {"leaders": [{"playerId": 22, "firstName": {"default": "Leevi"}, "lastName": {"default": "Meriläinen"}, "gamesPlayed": 21}]},
                        }
                    },
                }
            )
        return _fake_get(url, **kw)

    monkeypatch.setattr(stats_nhl.cffi_requests, "get", _fake_get_after)
    stats_nhl.fetch_nhl_confirmed_goalies(db_path=db_file)
    with db_session(db_path=db_file, read_only=True) as conn:
        rows2 = {
            (r["game_id"], r["team"]): dict(r)
            for r in conn.execute("SELECT * FROM nhl_game_goalies").fetchall()
        }
    assert rows2[("g_pre_boxconf", "Toronto Maple Leafs")]["goalie_name"] == "Joseph Woll"
    assert rows2[("g_pre_boxconf", "Toronto Maple Leafs")]["is_confirmed"] == 1
    assert rows2[("g_pre_boxconf", "Montreal Canadiens")]["is_confirmed"] == 1
    assert rows2[("g_fut_mixed", "Vancouver Canucks")]["is_confirmed"] == 1
    assert rows2[("g_fut_mixed", "Vancouver Canucks")]["goalie_name"] == rows[("g_fut_mixed", "Vancouver Canucks")]["goalie_name"]


def test_nhl_paso6_fix3_regulation_only_lambdas_no_ot_en_double_counting(monkeypatch) -> None:
    """
    Paso 6 NHL Fix (3): Regulation-only NHL lambdas without OT/EN double-counting:
      - _fetch_nhl_recent_games_and_rest strips the +1 OT/SO deciding goal for regulation SOS Ridge inputs
        while preserving actual final scores in extract_nhl_recent_games (L10 display).
      - calculate_nhl_fair_line produces regulation-only (lam_home, lam_away) via NHL_REG_SCALE=0.953 so
        expected_nhl_final_goals(lam_home, lam_away) == fair_total conserves expected league goals with ZERO OT/EN double-count.
      - Preserves DO NOT TOUCH NHL invariants (pp CLV methods, 1/3 -> SKIP guard, unchanged 3.0 thresholds).
    """
    import re
    from pathlib import Path as _Path
    import pytest
    import ingestors.stats_nhl as stats_nhl
    from config.settings import settings
    from engine.evaluator import side_markets_allow_tier2_fair_only
    from engine.fair_line import NHL_REG_SCALE, calculate_nhl_fair_line
    from engine.probability import (
        NHL_EXPECTED_OT_EN_DELTA,
        _nhl_lambdas_from_spread_total,
        expected_nhl_final_goals,
        simulate_nhl_joint_goals,
    )
    from validation.clv_tracker import CLV_METHOD_PL_ML_MAPPED, CLV_METHOD_PL_SAME_LINE

    # 1. _fetch_nhl_recent_games_and_rest strips +1 OT/SO deciding goal in reg_* while keeping final scores for L10
    class _FakeResp:
        def __init__(self, payload: dict):
            self._payload = payload
            self.status_code = 200

        def json(self) -> dict:
            return self._payload

    def _fake_score_get(url: str, **_kwargs):
        if url.endswith(stats_nhl.datetime.now(stats_nhl.ZoneInfo("America/New_York")).date().strftime("%Y-%m-%d")):
            return _FakeResp({"games": []})
        return _FakeResp(
            {
                "games": [
                    {
                        "id": 9001,
                        "gameType": 2,
                        "gameState": "OFF",
                        "gameOutcome": {"lastPeriodType": "OT"},
                        "homeTeam": {"abbrev": "BOS", "score": 4},
                        "awayTeam": {"abbrev": "TOR", "score": 3},
                    },
                    {
                        "id": 9002,
                        "gameType": 2,
                        "gameState": "FINAL",
                        "gameOutcome": {"lastPeriodType": "SO"},
                        "homeTeam": {"abbrev": "DAL", "score": 2},
                        "awayTeam": {"abbrev": "COL", "score": 3},
                    },
                    {
                        "id": 9003,
                        "gameType": 2,
                        "gameState": "OFF",
                        "gameOutcome": {"lastPeriodType": "REG"},
                        "homeTeam": {"abbrev": "EDM", "score": 5},
                        "awayTeam": {"abbrev": "CGY", "score": 2},
                    },
                ]
            }
        )

    monkeypatch.setattr(stats_nhl.cffi_requests, "get", _fake_score_get)
    matchups, _ = stats_nhl._fetch_nhl_recent_games_and_rest(days_back=1)
    by_pair = {(m["home_team"], m["away_team"]): m for m in matchups}
    # OT 4-3 -> reg 3-3; SO 2-3 -> reg 2-2; REG 5-2 -> reg 5-2
    assert by_pair[("Boston Bruins", "Toronto Maple Leafs")]["reg_home_goals"] == 3.0
    assert by_pair[("Boston Bruins", "Toronto Maple Leafs")]["reg_away_goals"] == 3.0
    assert by_pair[("Dallas Stars", "Colorado Avalanche")]["reg_home_goals"] == 2.0
    assert by_pair[("Dallas Stars", "Colorado Avalanche")]["reg_away_goals"] == 2.0
    assert by_pair[("Edmonton Oilers", "Calgary Flames")]["reg_home_goals"] == 5.0
    assert by_pair[("Edmonton Oilers", "Calgary Flames")]["reg_away_goals"] == 2.0
    # L10 recent games still keep actual final scoreboard scores (4-3, 2-3, 5-2)
    l10 = {(r["team"], r["opponent"]): (r["team_score"], r["opp_score"]) for r in stats_nhl.extract_nhl_recent_games(matchups)}
    assert l10[("Boston Bruins", "Toronto Maple Leafs")] == (4, 3)
    assert l10[("Dallas Stars", "Colorado Avalanche")] == (2, 3)

    # 2. Conservation of expected goals: regulation-only lambdas + Poisson+OT/EN == 2 * lg (zero OT/EN double-count!)
    assert NHL_REG_SCALE == pytest.approx(0.953, abs=1e-6)
    assert NHL_EXPECTED_OT_EN_DELTA == pytest.approx(0.29, abs=1e-6)
    for lg in (3.05, 3.116):
        home_avg = {"team": "Boston Bruins", "off_metric": lg, "def_metric": lg, "net_metric": 0.0, "rest_days": 2}
        away_avg = {"team": "Toronto Maple Leafs", "off_metric": lg, "def_metric": lg, "net_metric": 0.0, "rest_days": 2}
        fair = calculate_nhl_fair_line(home_avg, away_avg, is_neutral=True, league_avg_goals=lg)
        lh = fair.components["lambda_home"]
        la = fair.components["lambda_away"]
        # Regulation-only lambdas sit strictly below full-game total (2*lg) by ~0.28-0.30g
        assert (lh + la) < (2.0 * lg - 0.25)
        exact_final = expected_nhl_final_goals(lh, la)
        assert fair.fair_total == pytest.approx(round(exact_final, 2), abs=1e-6)
        # Exact conservation of goals: Poisson+OT/EN expectation reproduces 2*lg within 0.02g (no +0.30g double-count!)
        assert abs(exact_final - 2.0 * lg) < 0.02
        # 1:1 coherence with Monte Carlo simulation
        hg, ag, probs, _ = simulate_nhl_joint_goals(lh, la, prior_weight=0.0)
        assert float(probs @ (hg + ag)) == pytest.approx(exact_final, abs=1e-9)

    # 3. Fallback _nhl_lambdas_from_spread_total and Calc. MX lineModel.ts stay synced on 0.29
    fb_lh, fb_la = _nhl_lambdas_from_spread_total(0.0, 6.10)
    assert (fb_lh + fb_la) == pytest.approx(6.10 - NHL_EXPECTED_OT_EN_DELTA, abs=1e-6)
    panel_src = (_Path(__file__).resolve().parents[1] / "frontend" / "src" / "utils" / "lineModel.ts").read_text(encoding="utf-8")
    m_delta = re.search(r"const\s+NHL_EXPECTED_OT_EN_DELTA\s*=\s*([0-9.]+);", panel_src)
    assert m_delta is not None and float(m_delta.group(1)) == pytest.approx(NHL_EXPECTED_OT_EN_DELTA, abs=1e-6)

    # 4. DO NOT TOUCH NHL invariants verified intact
    assert CLV_METHOD_PL_SAME_LINE == "pl_novig_prob_same_line_v1"
    assert CLV_METHOD_PL_ML_MAPPED == "pl_novig_prob_ml_mapped_v1"
    assert side_markets_allow_tier2_fair_only("NHL") is False
    assert settings.nhl_puckline_edge_prob_threshold == 3.0
    assert settings.ml_edge_prob_threshold == 3.0


def test_nhl_lambda_dispersion_pinned_constants_and_dead_inj_drag_removed() -> None:
    """
    Pin NHL lambda dispersion constants against validation/nhl_lambda_dispersion_oos_results.json,
    verify dead NHL_INJURY_TOTAL_* constants are removed (injury total effect lives strictly in
    the lambdas at -0.10 * sum(inj) before NHL_REG_SCALE), and assert orthogonal margin dispersion.
    """
    import pytest
    import engine.fair_line as fl
    from engine.probability import OPENING_PRIOR_WEIGHT_BY_SPORT, expected_nhl_final_goals

    report_path = Path(__file__).resolve().parents[1] / "validation" / "nhl_lambda_dispersion_oos_results.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    pinned = report["selected_production_constants"]

    # 1. Production constants match nested walk-forward OOS report 1:1
    assert fl.NHL_MARGIN_SKILL_SCALE == pinned["NHL_MARGIN_SKILL_SCALE"] == 2.0
    assert fl.NHL_OFF_SHRINKAGE == pinned["NHL_OFF_SHRINKAGE"] == 0.85
    assert fl.NHL_DEF_SHRINKAGE == pinned["NHL_DEF_SHRINKAGE"] == 0.80
    assert fl.NHL_REG_SCALE == pinned["NHL_REG_SCALE"] == 0.953
    assert OPENING_PRIOR_WEIGHT_BY_SPORT["NHL"] == pinned["OPENING_PRIOR_WEIGHT_NHL"] == 0.60
    assert pinned["inj_tot_drag_restored"] is False

    # 2. Dead NHL_INJURY_TOTAL_* constants deleted (candidate b worsened MAE vs close total)
    assert not hasattr(fl, "NHL_INJURY_TOTAL_WEIGHT")
    assert not hasattr(fl, "NHL_INJURY_TOTAL_CAP")

    # 3. Live parity & statistical significance recorded in validation JSON
    parity = report["production_parity_check"]
    assert parity["selected_k_m_matches_live"] is True
    assert parity["max_lambda_abs_diff"] == 0.0
    assert parity["max_fair_total_abs_diff"] == 0.0

    nested = report["nested_walkforward_min_combined_brier"]["pooled_oos_2025_2026"]
    assert nested["puckline"]["delta_vs_baseline"]["clv_novig_same_line_pp"]["significant"] is True
    assert nested["puckline"]["delta_vs_baseline"]["clv_novig_same_line_pp"]["delta"] > 0.0
    assert nested["puckline"]["delta_vs_baseline"]["brier_full_slate"]["significant"] is True
    assert nested["puckline"]["delta_vs_baseline"]["brier_full_slate"]["delta"] < 0.0
    assert nested["moneyline"]["delta_vs_baseline"]["clv_novig_same_line_pp"]["significant"] is True
    assert nested["moneyline"]["delta_vs_baseline"]["clv_novig_same_line_pp"]["delta"] > 0.0

    cands = report["candidates_vs_baseline_full_3seasons"]
    # Candidate (a) NHL_REG_SCALE=0.99 significantly worsened ML CLV and gave no significant total gain
    assert cands["cand_a_reg_scale_099_exact_pmf"]["moneyline"]["delta_vs_baseline"]["clv_novig_same_line_pp"]["significant"] is True
    assert cands["cand_a_reg_scale_099_exact_pmf"]["moneyline"]["delta_vs_baseline"]["clv_novig_same_line_pp"]["delta"] < 0.0
    assert cands["cand_a_reg_scale_099_exact_pmf"]["totals"]["delta_vs_baseline"]["clv_novig_same_line_pp"]["significant"] is False
    # Candidate (b) restored inj_tot_drag significantly worsened MAE vs closing total
    assert cands["cand_b_prod_with_inj_tot_drag"]["totals"]["delta_vs_baseline"]["mae_vs_close_total"]["significant"] is True
    assert cands["cand_b_prod_with_inj_tot_drag"]["totals"]["delta_vs_baseline"]["mae_vs_close_total"]["delta"] > 0.0

    # 4. Algebraic verification: additive team net-rating margin (not halved) with total sum preserved
    lg = 3.05
    h = {"team": "Colorado Avalanche", "off_metric": 3.55, "def_metric": 2.65, "net_metric": 0.90, "rest_days": 2}
    a = {"team": "San Jose Sharks", "off_metric": 2.65, "def_metric": 3.45, "net_metric": -0.80, "rest_days": 2}
    fair_clean = fl.calculate_nhl_fair_line(h, a, is_neutral=True, league_avg_goals=lg)
    h_off = lg + fl.NHL_OFF_SHRINKAGE * (3.55 - lg)
    h_def = lg + fl.NHL_DEF_SHRINKAGE * (2.65 - lg)
    a_off = lg + fl.NHL_OFF_SHRINKAGE * (2.65 - lg)
    a_def = lg + fl.NHL_DEF_SHRINKAGE * (3.45 - lg)
    expected_sum = ((h_off + a_def + a_off + h_def) / 2.0) * fl.NHL_REG_SCALE
    expected_margin = ((h_off - h_def) - (a_off - a_def)) * fl.NHL_REG_SCALE
    lh = fair_clean.components["lambda_home"]
    la = fair_clean.components["lambda_away"]
    assert (lh + la) == pytest.approx(expected_sum, abs=0.003)
    assert (lh - la) == pytest.approx(expected_margin, abs=0.003)

    # 5. Injury effect on NHL totals lives strictly inside the lambdas (-0.10 * (h_inj + a_inj) before NHL_REG_SCALE)
    fair_inj = fl.calculate_nhl_fair_line(
        h, a, home_injury_impact=0.50, away_injury_impact=0.40, is_neutral=True, league_avg_goals=lg
    )
    lh_i, la_i = fair_inj.components["lambda_home"], fair_inj.components["lambda_away"]
    assert (lh_i + la_i) == pytest.approx((lh + la) - 0.10 * (0.50 + 0.40) * fl.NHL_REG_SCALE, abs=0.004)
    assert fair_inj.fair_total == pytest.approx(round(expected_nhl_final_goals(lh_i, la_i), 2), abs=1e-6)


def test_nhl_ml_edge_threshold_3pp_boundary_with_1of3_skip_guard(tmp_path: Path) -> None:
    """
    Verify exact boundary of ml_edge_prob_threshold=3.0 pp combined with the NHL 1/3 -> SKIP guard
    across both /api/signals/active and evaluate_moneyline_matchup:
      - edge < 3.0 pp (even with EV > 0): fair_line=False (0/3 neutral -> SKIP without 1/3 block note;
        1/3 sharp-only -> SKIP, evaluator None).
      - 3.0 pp <= edge < 4.5 pp: fair_line=True; 1/3 neutral -> SKIP with NHL_FAIR_ONLY_BLOCK_NOTE
        (evaluator None); 2/3 with Sharp Money -> Tier 1 PICK/MAYBE in both API and evaluator.
      - edge >= 4.5 pp (Tier-2-sized): 1/3 neutral STILL blocked to SKIP with NHL_FAIR_ONLY_BLOCK_NOTE.
    """
    from fastapi.testclient import TestClient
    import api.server as srv
    from config.settings import settings
    from db.database import db_session, init_db
    from engine.evaluator import (
        NHL_FAIR_ONLY_BLOCK_NOTE,
        evaluate_moneyline_matchup,
        side_markets_allow_tier2_fair_only,
    )
    from engine.fair_line import calculate_nhl_fair_line
    from engine.market_signals import evaluate_moneyline_market_signals

    assert settings.ml_edge_prob_threshold == 3.0
    assert side_markets_allow_tier2_fair_only("NHL") is False

    neutral = (50.0, 50.0, 50.0, 50.0)
    sharp_home = (40.0, 60.0, 62.0, 38.0)

    def _run_case(name: str, ml: tuple[int, int], split_ml: tuple[float, float, float, float]):
        db = tmp_path / f"{name}.db"
        init_db(db_path=db)
        now = datetime.now(timezone.utc)
        now_iso, open_iso = now.isoformat(), (now - timedelta(hours=8)).isoformat()
        commence_iso = (now + timedelta(hours=5)).isoformat()
        with db_session(db_path=db) as conn:
            conn.execute(
                "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, is_indoor) VALUES ('g', 'NHL', 'Vegas Golden Knights', 'Montreal Canadiens', ?, 'scheduled', 1)",
                (commence_iso,),
            )
            conn.executemany(
                "INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, pace_or_tempo, rest_days, injury_flag, net_metric, success_rate) VALUES ('NHL', ?, ?, ?, ?, ?, 2, 0, ?, 0.5)",
                [
                    ("Vegas Golden Knights", now_iso, 3.45, 2.75, 58.0, 0.70),
                    ("Montreal Canadiens", now_iso, 2.85, 3.30, 60.0, -0.45),
                ],
            )
            conn.executemany(
                "INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing) VALUES ('g', ?, 'consensus', ?, ?, ?, 0)",
                [(open_iso, ml[0], ml[1], 1), (now_iso, ml[0], ml[1], 0)],
            )
            conn.execute(
                "INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct) VALUES ('g', ?, 'action_network', 'moneyline', ?, ?, ?, ?)",
                (now_iso, *split_ml),
            )
        client = TestClient(srv.create_app(db_path=db))
        api_sig = client.get("/api/signals/active?sport=NHL&market=moneyline").json()["signals"][0]

        fair = calculate_nhl_fair_line(
            {"team": "Vegas Golden Knights", "off_metric": 3.45, "def_metric": 2.75, "net_metric": 0.70, "rest_days": 2},
            {"team": "Montreal Canadiens", "off_metric": 2.85, "def_metric": 3.30, "net_metric": -0.45, "rest_days": 2},
            league_avg_goals=3.05,
        )
        ml_snaps = [
            {"timestamp": open_iso, "home_odds": ml[0], "away_odds": ml[1], "is_opening": 1},
            {"timestamp": now_iso, "home_odds": ml[0], "away_odds": ml[1], "is_opening": 0},
        ]
        split_d = dict(zip(("home_bets_pct", "away_bets_pct", "home_money_pct", "away_money_pct"), split_ml))
        mkt = evaluate_moneyline_market_signals("NHL", ml_snaps, latest_split=split_d, bookmaker="consensus")
        assert mkt is not None
        game = {
            "game_id": "g",
            "sport": "NHL",
            "home_team": "Vegas Golden Knights",
            "away_team": "Montreal Canadiens",
            "commence_time": commence_iso,
        }
        ev_sig = evaluate_moneyline_matchup(game, fair, mkt, ml_snaps)
        return api_sig, ev_sig

    # 1. Just BELOW 3.0 pp (-175/+155 -> edge ~2.33 pp < 3.0, EV > 0)
    below_n, below_n_ev = _run_case("ml_below_3_neutral", (-175, 155), neutral)
    assert 0.0 < below_n["stat_edge"] < settings.ml_edge_prob_threshold
    assert below_n["confluence_score"] == 0 and below_n["confluence_pillars"]["fair_line"] is False
    assert below_n["verdict"] == "SKIP" and below_n["tier"] == 0 and below_n["stake_units"] == 0.0
    assert below_n["verdict_reason"] != NHL_FAIR_ONLY_BLOCK_NOTE
    assert below_n_ev is None

    below_s, below_s_ev = _run_case("ml_below_3_sharp", (-175, 155), sharp_home)
    assert below_s["confluence_score"] == 1
    assert below_s["confluence_pillars"]["fair_line"] is False and below_s["confluence_pillars"]["sharp_money"] is True
    assert below_s["verdict"] == "SKIP" and below_s["tier"] == 0 and below_s["stake_units"] == 0.0
    assert below_s_ev is None

    # 2. Just ABOVE 3.0 pp and strictly below 4.5 pp (-170/+150 -> edge ~3.15 pp >= 3.0)
    above_n, above_n_ev = _run_case("ml_above_3_neutral", (-170, 150), neutral)
    assert settings.ml_edge_prob_threshold <= above_n["stat_edge"] < settings.ml_edge_prob_threshold * settings.tier2_edge_multiplier
    assert above_n["confluence_score"] == 1 and above_n["confluence_pillars"]["fair_line"] is True
    assert above_n["verdict"] == "SKIP" and above_n["tier"] == 0 and above_n["stake_units"] == 0.0
    assert above_n["verdict_reason"] == NHL_FAIR_ONLY_BLOCK_NOTE
    assert above_n_ev is None

    above_s, above_s_ev = _run_case("ml_above_3_sharp", (-170, 150), sharp_home)
    assert above_s["confluence_score"] == 2
    assert above_s["confluence_pillars"]["fair_line"] is True and above_s["confluence_pillars"]["sharp_money"] is True
    assert above_s["verdict"] in ("PICK", "MAYBE") and above_s["tier"] == 1 and above_s["stake_units"] > 0.0
    assert above_s_ev is not None and above_s_ev.tier == 1 and above_s_ev.side_key == "home"

    # 3. Tier-2-sized edge (>= 4.5 pp, -140/+120 -> edge ~5.80 pp): 1/3 STILL blocked to SKIP
    tier2_n, tier2_n_ev = _run_case("ml_tier2_neutral", (-140, 120), neutral)
    assert tier2_n["stat_edge"] >= settings.ml_edge_prob_threshold * settings.tier2_edge_multiplier
    assert tier2_n["confluence_score"] == 1 and tier2_n["confluence_pillars"]["fair_line"] is True
    assert tier2_n["verdict"] == "SKIP" and tier2_n["tier"] == 0 and tier2_n["stake_units"] == 0.0
    assert tier2_n["verdict_reason"] == NHL_FAIR_ONLY_BLOCK_NOTE
    assert tier2_n_ev is None


def _nhl_sits(ice_5v5: float, ice_pp: float, ice_pk: float, ice_oth: float, *, xgf5: float, xga5: float, gf5: float, ga5: float,
              pp_xgf: float, pp_gf: float, pk_xga: float, pk_ga: float) -> dict[str, dict[str, float]]:
    return {
        "5on5": {"ice": ice_5v5, "xgf": xgf5, "xga": xga5, "gf": gf5, "ga": ga5},
        "5on4": {"ice": ice_pp, "xgf": pp_xgf, "xga": 0.4, "gf": pp_gf, "ga": 0.0},
        "4on5": {"ice": ice_pk, "xgf": 0.3, "xga": pk_xga, "gf": 0.0, "ga": pk_ga},
        "other": {"ice": ice_oth, "xgf": 1.0, "xga": 1.2, "gf": 2.0, "ga": 1.0},
    }


def test_nhl_situational_rates_anchor_equals_pooled_and_shrinks_special_teams() -> None:
    """compute_nhl_situational_rates with every weight 0.50 and every k 1.0 is exactly the pooled all-situations formula."""
    import pytest
    from ingestors import stats_nhl

    team = _nhl_sits(30 * 3000.0, 30 * 290.0, 30 * 270.0, 30 * 140.0, xgf5=62.0, xga5=55.0, gf5=66.0, ga5=51.0,
                     pp_xgf=17.0, pp_gf=22.0, pk_xga=15.0, pk_ga=11.0)
    league = {
        "5on5": {"xgf60": 2.45, "xga60": 2.45, "gf60": 2.45, "ga60": 2.45, "share": 0.81},
        "5on4": {"xgf60": 7.4, "xga60": 0.8, "gf60": 7.4, "ga60": 0.8, "share": 0.077},
        "4on5": {"xgf60": 0.8, "xga60": 7.4, "gf60": 0.8, "ga60": 7.4, "share": 0.077},
        "other": {"xgf60": 9.0, "xga60": 9.0, "gf60": 9.0, "ga60": 9.0, "share": 0.036},
    }
    ratio = 1.03
    anchor = stats_nhl.compute_nhl_situational_rates(team, league, ratio, w_5v5=0.5, w_st=0.5, w_other=0.5, k_pp=1.0, k_pk=1.0, k_pen=1.0)
    hrs = sum(v["ice"] for v in team.values()) / 3600.0
    pooled_off = 0.5 * sum(v["xgf"] for v in team.values()) / hrs * ratio + 0.5 * sum(v["gf"] for v in team.values()) / hrs
    pooled_def = 0.5 * sum(v["xga"] for v in team.values()) / hrs * ratio + 0.5 * sum(v["ga"] for v in team.values()) / hrs
    assert anchor == pytest.approx((pooled_off, pooled_def), abs=1e-12)

    # Production constants (nested OOS): 5v5 xG weight 0.80, PP/PK rates shrunk 0.5 toward the league, shares untouched.
    assert (stats_nhl.NHL_SIT_W_5V5, stats_nhl.NHL_SIT_W_ST, stats_nhl.NHL_SIT_W_OTHER) == (0.80, 0.50, 0.50)
    assert (stats_nhl.NHL_SIT_K_PP, stats_nhl.NHL_SIT_K_PK, stats_nhl.NHL_SIT_K_PEN) == (0.5, 0.5, 1.0)
    prod = stats_nhl.compute_nhl_situational_rates(team, league, ratio)
    # Hot PP finishing (22 goals on 17 xG) and a lucky PK (11 GA on 15 xGA) are regressed: lower off, higher def.
    assert prod[0] < anchor[0] and prod[1] > anchor[1]
    # Missing PK ice time -> None (callers fall back to the pooled formula)
    no_pk = dict(team, **{"4on5": {"ice": 0.0, "xgf": 0.0, "xga": 0.0, "gf": 0.0, "ga": 0.0}})
    assert stats_nhl.compute_nhl_situational_rates(no_pk, league, ratio) is None


def test_ingest_nhl_stats_uses_situational_rates_with_pooled_fallback(monkeypatch, tmp_path) -> None:
    """ingest_nhl_stats feeds off/def from 5v5 + PP/PK when MoneyPuck situational totals exist, else the pooled formula."""
    import pytest
    from ingestors import stats_nhl
    from ingestors.team_names import normalize_team_name

    names = [normalize_team_name("NHL", t) for t in (
        "ANA", "BOS", "BUF", "CGY", "CAR", "CHI", "COL", "CBJ", "DAL", "DET", "EDM", "FLA", "LAK", "MIN", "MTL", "NSH",
        "NJD", "NYI", "NYR", "OTT", "PHI", "PIT", "SJS", "SEA", "STL", "TBL", "TOR", "UTA", "VAN", "VGK", "WSH", "WPG")]
    names = [n for n in names if n]
    assert len(names) >= 20
    mp: dict[str, dict] = {}
    for i, team in enumerate(names):
        sits = _nhl_sits(25 * 3000.0, 25 * (260.0 + 4 * i), 25 * 280.0, 25 * 140.0, xgf5=50.0 + i, xga5=56.0 - 0.3 * i,
                         gf5=52.0 + 0.5 * i, ga5=55.0, pp_xgf=14.0 + 0.2 * i, pp_gf=15.0 + (i % 5), pk_xga=14.0, pk_ga=12.0 + (i % 3))
        hrs = sum(v["ice"] for v in sits.values()) / 3600.0
        mp[team] = {
            "gp": 45.0, "ice_hrs": hrs, "gf60": sum(v["gf"] for v in sits.values()) / hrs, "ga60": sum(v["ga"] for v in sits.values()) / hrs,
            "xgf60": sum(v["xgf"] for v in sits.values()) / hrs, "xga60": sum(v["xga"] for v in sits.values()) / hrs,
            "xgf_5v5": 2.4, "xga_5v5": 2.4, "sf60": 29.0, "sa60": 29.0, "xg_pct": 0.5, "hd_sa_pg": 8.0, "pk_ga60": 6.0,
            "sits": sits,
        }
    monkeypatch.setattr(stats_nhl, "_fetch_moneypuck_goalies", lambda _yr: [])
    monkeypatch.setattr(stats_nhl, "_fetch_nhl_api_team_summary", lambda _sid: {})
    monkeypatch.setattr(stats_nhl, "_fetch_nhl_recent_games_and_rest", lambda days_back=32: ([], {}))

    def _ingest(teams: dict[str, dict], name: str) -> dict[str, tuple[float, float]]:
        monkeypatch.setattr(stats_nhl, "_fetch_moneypuck_teams_for_season", lambda yr: teams if yr == 2026 else {})
        db_file = tmp_path / name
        assert stats_nhl.ingest_nhl_stats(season_year=2026, db_path=db_file) == len(teams)
        with db_session(db_path=db_file, read_only=True) as conn:
            return {r["team"]: (r["off_metric"], r["def_metric"])
                    for r in conn.execute("SELECT team, off_metric, def_metric FROM team_stats WHERE sport='NHL'")}

    got = _ingest(mp, "nhl_sit.db")
    lg, ratio = stats_nhl.nhl_league_situational_means({t: v["sits"] for t, v in mp.items()})
    for team in (names[0], names[-1]):
        exp = stats_nhl.compute_nhl_situational_rates(mp[team]["sits"], lg, ratio)
        assert got[team] == pytest.approx((round(exp[0], 3), round(exp[1], 3)), abs=1e-9)
        pooled = (0.5 * mp[team]["xgf60"] * ratio + 0.5 * mp[team]["gf60"], 0.5 * mp[team]["xga60"] * ratio + 0.5 * mp[team]["ga60"])
        assert abs(got[team][0] - pooled[0]) > 1e-3 or abs(got[team][1] - pooled[1]) > 1e-3

    # Fallback: without situational totals the pooled all-situations formula is unchanged (iceTime-weighted symmetric league avg).
    no_sits = {t: {k: v for k, v in d.items() if k != "sits"} for t, d in mp.items()}
    got_fb = _ingest(no_sits, "nhl_pooled.db")
    tot_w = sum(v["ice_hrs"] for v in no_sits.values())
    lg_gf = sum(0.5 * (v["gf60"] + v["ga60"]) * v["ice_hrs"] for v in no_sits.values()) / tot_w
    lg_xgf = sum(0.5 * (v["xgf60"] + v["xga60"]) * v["ice_hrs"] for v in no_sits.values()) / tot_w
    xr = lg_gf / max(1.5, lg_xgf)
    t0 = names[0]
    assert got_fb[t0] == pytest.approx((round(0.5 * no_sits[t0]["xgf60"] * xr + 0.5 * no_sits[t0]["gf60"], 3),
                                        round(0.5 * no_sits[t0]["xga60"] * xr + 0.5 * no_sits[t0]["ga60"], 3)), abs=1e-9)


def test_nhl_special_teams_oos_artifact_pins_production_constants() -> None:
    """Pin NHL_SIT_* to validation/nhl_special_teams_oos_results.json (nested walk-forward gate = ship)."""
    from ingestors import stats_nhl

    report = json.loads((Path(__file__).resolve().parents[1] / "validation" / "nhl_special_teams_oos_results.json").read_text())
    assert report["decision"] == "ship"
    sel = report["selected_constants"]
    assert sel == {"w_5v5": stats_nhl.NHL_SIT_W_5V5, "w_st": stats_nhl.NHL_SIT_W_ST, "w_other": stats_nhl.NHL_SIT_W_OTHER,
                   "k_pp": stats_nhl.NHL_SIT_K_PP, "k_pk": stats_nhl.NHL_SIT_K_PK, "k_pen": stats_nhl.NHL_SIT_K_PEN}
    lag1 = report["runs"]["lag1"]
    assert lag1["parity_vs_lambda_artifact"]["match"] is True
    assert lag1["baseline_rebuild"]["baseline_rebuild_max_abs_diff"] == 0.0
    # The production arm is untouched: k_m 2.0, NHL_REG_SCALE 0.953, prior 0.60.
    assert report["production_arm"]["k_m"] == 2.0 and report["production_arm"]["reg_scale"] == 0.953 and report["production_arm"]["pw"] == 0.60
    gate = report["gate"]
    assert gate["worse_vs_production"] == []
    assert "moneyline.clv_novig_same_line_pp" in gate["ship_metrics"]
    ml = lag1["nested_min_combined_brier"]["pooled_S_vs_baseline"]["moneyline"]["delta_vs_baseline"]["clv_novig_same_line_pp"]
    assert ml["significant"] is True and ml["ci_95"][0] > 0.0


def test_nba_preseason_prior_oos_artifact_rejected_and_cloud_ridge_untouched() -> None:
    """S-1 preseason prior for the cloud NBA ridge was rejected by the nested walk-forward gate
    (validation/nba_preseason_prior_oos_results.json): closer to the close, but worse vs final and cover Brier/LL.
    Production keeps the zero-prior ridge (alpha 20, half-life 60d, wb 0.50, wr 1.20, 20-game ramp)."""
    import inspect

    from engine.ridge_ratings import solve_nba_espn_results_net_rating
    from ingestors import stats_nba

    report = json.loads((Path(__file__).resolve().parents[1] / "validation" / "nba_preseason_prior_oos_results.json").read_text())
    assert report["decision"] == "rejected"
    assert report["selected_constants"] is None
    assert report["anchor_vs_cloud_ridge_artifact"]["match"] is True
    assert report["anchor_vs_cloud_ridge_artifact"]["n_rows"] == 2313
    gate = report["gate"]
    assert gate["worse_vs_production"]  # rejection is driven by significant harm, not by a missing gain
    pooled = report["nested_minimax_segment"]["pooled_vs_prod"]
    assert pooled["mae_vs_close"]["significant"] and pooled["mae_vs_close"]["delta"] < 0.0
    assert pooled["mae_vs_final"]["significant"] and pooled["mae_vs_final"]["ci_95"][0] > 0.0
    assert pooled["brier_cover_close"]["significant"] and pooled["brier_cover_close"]["ci_95"][0] > 0.0
    # Production cloud ridge unchanged: no prior parameter, same constants.
    assert "prior" not in inspect.signature(solve_nba_espn_results_net_rating).parameters
    assert (stats_nba.NBA_CLOUD_RIDGE_ALPHA, stats_nba.NBA_CLOUD_RIDGE_HALF_LIFE_DAYS, stats_nba.NBA_CLOUD_RIDGE_BASE_WEIGHT,
            stats_nba.NBA_CLOUD_RIDGE_WEIGHT, stats_nba.NBA_CLOUD_RIDGE_RAMP_GAMES) == (20.0, 60.0, 0.50, 1.20, 20.0)
    assert report["production_arm"] == "c=0.0|ramp=20gp|a=20"


def test_nfl_rest_categories_adjustments_and_fair_line_wiring() -> None:
    """NFL rest differential (bye >= 13d, mini 10-12d, short <= 5d) on top of the fair spread/total; 7/7 is a no-op."""
    import pytest

    from engine.fair_line import (
        NFL_POINTS_HFA,
        NFL_REST_COEFS,
        calculate_first_half_fair_line,
        calculate_nfl_fair_line,
        nfl_rest_adjustments,
        nfl_rest_category,
    )

    cats = {4: "short", 5: "short", 6: "normal", 7: "normal", 9: "normal", 10: "mini", 12: "mini", 13: "bye", 17: "bye"}
    for days, cat in cats.items():
        assert nfl_rest_category(days) == cat, days
    assert nfl_rest_category(None) == "normal" and nfl_rest_category("x") == "normal" and nfl_rest_category(float("nan")) == "normal"

    c = NFL_REST_COEFS
    assert nfl_rest_adjustments(7, 7) == (0.0, 0.0)
    assert nfl_rest_adjustments(None, None) == (0.0, 0.0)
    assert nfl_rest_adjustments(14, 7) == (round(c["margin_bye"], 3), round(c["total_bye"], 3))
    assert nfl_rest_adjustments(7, 14) == (round(-c["margin_bye"], 3), round(c["total_bye"], 3))  # symmetric
    assert nfl_rest_adjustments(4, 4) == (0.0, round(2 * c["total_short"], 3))  # TNF: no side edge
    m, t = nfl_rest_adjustments(13, 4)
    assert m == pytest.approx(c["margin_bye"] - c["margin_short"], abs=1e-3)
    assert t == pytest.approx(c["total_bye"] + c["total_short"], abs=1e-3)

    def _team(name: str, pr: float, rest: int | None) -> dict:
        return {"team": name, "off_metric": 0.05, "def_metric": -0.02, "net_metric": 0.07, "pace_or_tempo": 62.0,
                "power_rating": pr, "rest_days": rest}

    base = calculate_nfl_fair_line(_team("Home", 2.0, 7), _team("Away", -1.0, 7))
    assert base.rest_adjustment == 0.0
    assert base.expected_home_margin == pytest.approx(2.0 - (-1.0) + NFL_POINTS_HFA, abs=1e-9)
    assert calculate_nfl_fair_line(_team("Home", 2.0, None), _team("Away", -1.0, None)).expected_home_margin == base.expected_home_margin

    rested = calculate_nfl_fair_line(_team("Home", 2.0, 14), _team("Away", -1.0, 4))
    assert rested.home_rest_days == 14 and rested.away_rest_days == 4
    assert rested.rest_adjustment == pytest.approx(c["margin_bye"] - c["margin_short"], abs=1e-3)
    assert rested.expected_home_margin == pytest.approx(base.expected_home_margin + rested.rest_adjustment, abs=0.011)
    assert rested.fair_total == pytest.approx(base.fair_total + c["total_bye"] + c["total_short"], abs=0.06)
    assert rested.components["rest_total_adj"] == pytest.approx(c["total_bye"] + c["total_short"], abs=1e-3)
    # 1H spread keeps deriving from the full margin (x 0.53), so it inherits the rest term.
    h1_base = calculate_first_half_fair_line(base)
    h1_rest = calculate_first_half_fair_line(rested)
    assert h1_rest.expected_home_margin - h1_base.expected_home_margin == pytest.approx(0.53 * rested.rest_adjustment, abs=0.011)
    assert h1_rest.rest_adjustment == pytest.approx(0.53 * rested.rest_adjustment, abs=0.006)
    # Same with the 30% 1H profile blend (production always has NFL profiles): the profile margin carries the rest term
    # too, otherwise only 0.70 x 0.53 = 0.371 of it reached the 1H line
    prof = {"net_1h": 0.05, "pace_1h": 32.0, "q1_share": 0.205, "q2_share": 0.295}
    p_base = calculate_first_half_fair_line(base, prof, {**prof, "net_1h": -0.02})
    p_rest = calculate_first_half_fair_line(rested, prof, {**prof, "net_1h": -0.02})
    assert p_rest.components["has_1h_profile"] == 1.0
    assert p_rest.expected_home_margin - p_base.expected_home_margin == pytest.approx(0.53 * rested.rest_adjustment, abs=0.011)


def test_nfl_rest_oos_artifact_pins_production_constants() -> None:
    """Pin NFL_REST_COEFS to validation/nfl_rest_oos_results.json (nested walk-forward 2021-2026, gate = ship)."""
    from engine.fair_line import NFL_REST_COEFS

    report = json.loads((Path(__file__).resolve().parents[1] / "validation" / "nfl_rest_oos_results.json").read_text())
    assert report["decision"] == "ship" and report["selected_arm"] == "B_market"
    assert report["selected_constants"] == NFL_REST_COEFS
    assert report["engine_constants_match_selected"] is True
    assert report["parity"]["production_end_to_end_parity_max_abs_pts"] <= 0.01
    arm = report["arms"]["B_market"]
    assert arm["gate"]["passes"] is True and arm["gate"]["worse"] == []
    sp = arm["pooled_vs_prod"]["spread_mae_vs_close"]
    assert sp["significant"] is True and sp["ci_95"][1] < 0.0
    # The outcome-fit arm was rejected (worse vs the close); it must never be the shipped one.
    assert report["arms"]["A_outcome"]["gate"]["passes"] is False


def _synthetic_nfl_total_games(seed: int, weeks: int, off: dict[str, float], de: dict[str, float]) -> list[dict[str, object]]:
    import numpy as np

    rng = np.random.default_rng(seed)
    teams = sorted(off)
    games: list[dict[str, object]] = []
    for wk in range(1, weeks + 1):
        perm = list(rng.permutation(teams))
        for i in range(0, len(perm), 2):
            h, a = perm[i], perm[i + 1]
            row: dict[str, object] = {"home_team": h, "away_team": a, "week": wk, "is_neutral": False}
            for side, o, d_ in (("home", h, a), ("away", a, h)):
                base = 22.0 + off[o] + de[d_] + (1.0 if side == "home" else 0.0)
                row[f"{side}_score"] = base
                row[f"{side}_pass_epa"] = 0.5 * (base - 22.0)
                row[f"{side}_rush_epa"] = 0.2 * (base - 22.0)
            games.append(row)
    return games


def test_nfl_total_ridge_solver_recovers_ratings_prior_recency_and_neutral() -> None:
    """Totals ridge: recovers off/def, week 1 = rho x prior, single exponential recency, no home term on neutral."""
    from engine.ridge_ratings import (
        NFL_TOTAL_RIDGE_CARRYOVER,
        nfl_total_preseason_prior,
        nfl_total_team_ratings,
        solve_nfl_total_ratings,
    )

    teams = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    off = dict(zip(teams, [4.0, 2.0, 0.0, -1.0, -2.0, -3.0]))
    de = dict(zip(teams, [-2.0, 3.0, 1.0, 0.0, -1.0, -1.0]))
    games = _synthetic_nfl_total_games(1, 60, off, de)
    sol = solve_nfl_total_ratings(games, "pts", None, alpha=0.01, half_life_weeks=None, mu_h_penalty=0.0)
    mo, md = sum(off.values()) / 6, sum(de.values()) / 6
    so, sd = sum(sol["off"].values()) / 6, sum(sol["def"].values()) / 6
    for t in teams:
        assert abs((sol["off"][t] - so) - (off[t] - mo)) < 0.02
        assert abs((sol["def"][t] - sd) - (de[t] - md)) < 0.02
    assert abs(sol["hfa"] - 1.0) < 0.02

    # Week 1 (no current games): pure prior = 0.9 x centered previous-season ratings, mu from last season
    prior = nfl_total_preseason_prior(games, "pts")
    assert abs(sum(prior["off"].values())) < 1e-6
    wk1 = solve_nfl_total_ratings([], "pts", prior, target_week=1)
    for t in teams:
        assert abs(wk1["off"][t] - prior["off"][t]) < 1e-9
    spread_prev = max(prior["off"].values()) - min(prior["off"].values())
    end = solve_nfl_total_ratings(games, "pts", None, target_week=61, mu_h_penalty=1e-3)
    spread_end = max(end["off"].values()) - min(end["off"].values())
    assert abs(spread_prev - NFL_TOTAL_RIDGE_CARRYOVER * spread_end) < 1e-6

    # Recency applied once: a game in week tw-1 has weight 1, a game hl weeks earlier weight 0.5
    one = [{"home_team": "AAA", "away_team": "BBB", "week": 4, "is_neutral": True, "home_score": 30.0, "away_score": 10.0,
            "home_pass_epa": 1.0, "away_pass_epa": 0.0, "home_rush_epa": 0.0, "away_rush_epa": 0.0}]
    near = solve_nfl_total_ratings(one, "pts", None, alpha=1.0, half_life_weeks=4.0, target_week=5, teams=["AAA", "BBB"])
    far = solve_nfl_total_ratings(one, "pts", None, alpha=1.0, half_life_weeks=4.0, target_week=9, teams=["AAA", "BBB"])
    assert near["off"]["AAA"] > far["off"]["AAA"] > 0.0
    # Neutral site rows never inform the home term
    assert near["hfa"] == 0.0

    res = nfl_total_team_ratings(games[: 3 * 10], games, target_week=11)
    assert res is not None
    rt, hterm = res
    assert set(rt) == set(teams) and hterm > 0.0


def test_nfl_fair_total_uses_totals_ridge_with_legacy_fallback() -> None:
    """fair_total = 30.28 (+0.94 indoor) + off/def ratings + home term + unchanged offsets; legacy when missing."""
    from engine.ridge_ratings import NFL_TOTAL_RIDGE_MAPPING

    home = {"team": "Kansas City Chiefs", "off_metric": 0.10, "def_metric": -0.02, "net_metric": 0.12,
            "pace_or_tempo": 62.0, "rest_days": 7, "power_rating": 3.0}
    away = {"team": "Buffalo Bills", "off_metric": 0.05, "def_metric": 0.01, "net_metric": 0.04,
            "pace_or_tempo": 62.0, "rest_days": 7, "power_rating": 2.0}
    legacy = calculate_nfl_fair_line(dict(home), dict(away))
    expected_legacy = round(43.6 + 17.5 * 0.15 + 6.5 * -0.01 + legacy.components["pace_adj"], 1)
    assert legacy.fair_total == expected_legacy
    assert legacy.components["totals_ridge"] == 0.0

    # Only one team rated -> legacy formula, unchanged
    half = calculate_nfl_fair_line(dict(home, total_off_rating=8.0, total_def_rating=1.0, total_hfa_term=0.3), dict(away))
    assert half.fair_total == legacy.fair_total

    h = dict(home, total_off_rating=8.2, total_def_rating=1.1, total_hfa_term=0.3)
    a = dict(away, total_off_rating=7.4, total_def_rating=0.6, total_hfa_term=0.3)
    f = calculate_nfl_fair_line(dict(h), dict(a))
    assert f.components["totals_ridge"] == 1.0
    pace = f.components["pace_adj"]
    assert f.fair_total == round(NFL_TOTAL_RIDGE_MAPPING["intercept"] + 8.2 + 1.1 + 7.4 + 0.6 + 0.3 + pace, 1)
    neutral = calculate_nfl_fair_line(dict(h), dict(a), is_neutral=True)
    assert neutral.fair_total == round(NFL_TOTAL_RIDGE_MAPPING["intercept"] + 8.2 + 1.1 + 7.4 + 0.6 + pace, 1)
    indoor = calculate_nfl_fair_line(dict(h), dict(a), is_indoor=True)
    assert abs(indoor.fair_total - (f.components["strength_total"] + NFL_TOTAL_RIDGE_MAPPING["indoor"] + pace)) <= 0.06
    assert indoor.components["strength_total"] == round(f.components["strength_total"] + NFL_TOTAL_RIDGE_MAPPING["indoor"], 2)
    # Spread / moneyline margin is untouched by the totals ridge
    assert f.expected_home_margin == legacy.expected_home_margin
    # Rest offset still applies on top (bye home vs short-week away)
    rested = calculate_nfl_fair_line(dict(h, rest_days=14), dict(a, rest_days=4))
    assert rested.components["rest_total_adj"] != 0.0
    assert abs(rested.fair_total - (f.components["strength_total"] + pace + rested.components["rest_total_adj"])) <= 0.06
    # 1H total (no half profiles) inherits through the 0.49 scale
    from engine.fair_line import calculate_first_half_fair_line

    assert abs(calculate_first_half_fair_line(f).fair_total - f.fair_total * 0.49) < 0.06


def test_nfl_total_ratings_ingest_columns_and_migration(tmp_path: Path) -> None:
    """team_stats gains nullable total_* columns (fresh and migrated DBs); the ingestor helper maps team names."""
    import sqlite3

    from ingestors.stats_nfl import compute_nfl_total_ratings

    db_file = tmp_path / "fresh.db"
    init_db(db_path=db_file)
    with db_session(db_path=db_file) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(team_stats);").fetchall()}
    assert {"total_off_rating", "total_def_rating", "total_hfa_term"} <= cols

    legacy = tmp_path / "legacy.db"
    with sqlite3.connect(legacy) as c:
        c.execute(
            "CREATE TABLE team_stats (id INTEGER PRIMARY KEY AUTOINCREMENT, sport TEXT NOT NULL CHECK (sport IN ('NFL', 'NBA', 'NHL')), "
            "team TEXT NOT NULL, updated_at TEXT NOT NULL, off_metric REAL NOT NULL, def_metric REAL NOT NULL, pace_or_tempo REAL, "
            "rest_days INTEGER DEFAULT 2, injury_flag INTEGER NOT NULL DEFAULT 0, net_metric REAL, success_rate REAL, power_rating REAL)"
        )
        c.execute("INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric) VALUES ('NFL', 'Kansas City Chiefs', '2026-01-01', 0.1, 0.0)")
    init_db(db_path=legacy)
    with db_session(db_path=legacy) as conn:
        row = conn.execute("SELECT total_off_rating, total_hfa_term FROM team_stats").fetchone()
    assert row[0] is None and row[1] is None

    teams = ["KC", "BUF", "DET", "GB"]
    rows = []
    for s in (2025, 2026):
        for wk in range(1, 5):
            for gi, (h, a) in enumerate((("KC", "BUF"), ("DET", "GB")) if wk % 2 else (("BUF", "DET"), ("GB", "KC"))):
                rows.append({"season": s, "week": wk, "game_id": f"{s}_{wk:02d}_{h}_{a}", "home_team": h, "away_team": a,
                             "home_score": 24 + gi, "away_score": 20, "location": "Home", "spread_line": 1.0})
    sched = pd.DataFrame(rows)
    pbp = pd.DataFrame([
        {"game_id": r["game_id"], "posteam": t, "play_type": pt, "epa": 0.1}
        for r in rows if r["season"] == 2026 for t in (r["home_team"], r["away_team"]) for pt in ("pass", "run")
    ])
    prev = {(r["game_id"], t): {"pass": 1.0, "run": 0.3} for r in rows if r["season"] == 2025 for t in (r["home_team"], r["away_team"])}
    res = compute_nfl_total_ratings(sched, pbp, 2026, prev_epa_split=prev)
    assert res is not None
    rt, hterm = res
    assert set(rt) == {"Kansas City Chiefs", "Buffalo Bills", "Detroit Lions", "Green Bay Packers"}
    assert all(len(v) == 2 for v in rt.values()) and isinstance(hterm, float)
    assert len(teams) == 4


def test_nfl_totals_ridge_oos_artifact_pins_production_constants() -> None:
    """Pin NFL_TOTAL_RIDGE_* to validation/nfl_totals_ridge_oos_results.json (nested walk-forward 2021-2026, ship)."""
    from engine.ridge_ratings import (
        NFL_TOTAL_RIDGE_ALPHA,
        NFL_TOTAL_RIDGE_CARRYOVER,
        NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS,
        NFL_TOTAL_RIDGE_MAPPING,
        NFL_TOTAL_RIDGE_MU_H_PENALTY,
        NFL_TOTAL_RIDGE_TARGETS,
    )

    report = json.loads((Path(__file__).resolve().parents[1] / "validation" / "nfl_totals_ridge_oos_results.json").read_text())
    assert report["decision"] == "ship" and report["selected_arm"] == "B_market"
    sc = report["selected_constants"]
    assert sc["config"] == {"feature_set": "pts_pass_rush", "half_life_weeks": NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS,
                            "alpha": NFL_TOTAL_RIDGE_ALPHA, "rho": NFL_TOTAL_RIDGE_CARRYOVER}
    assert sc["mapping"] == NFL_TOTAL_RIDGE_MAPPING
    assert tuple(report["grid"]["feature_sets"]["pts_pass_rush"]) == NFL_TOTAL_RIDGE_TARGETS
    assert report["grid"]["mu_h_penalty"] == NFL_TOTAL_RIDGE_MU_H_PENALTY
    assert report["parity"]["components_vs_prep_base_inj_total_max_abs_pts"] <= 0.05
    assert report["parity"]["engine_vs_script_strength_max_abs_pts"] <= 0.01
    arm = report["arms"]["B_market"]
    assert arm["gate"]["passes"] is True and arm["gate"]["worse"] == []
    mae = arm["pooled_vs_prod"]["total_mae_vs_close"]
    assert mae["significant"] is True and mae["ci_95"][1] < 0.0
    assert arm["totals_clv_an_open"]["significant"] is True and arm["totals_clv_an_open"]["ci_95"][0] > 0.0
    # Pass/rush split beats the pooled-EPA control vs the close
    assert arm["ablation_pass_rush_vs_epa"]["total_mae_vs_close"]["ci_95"][1] < 0.0
    assert report["arms"]["A_outcome"]["gate"]["passes"] is False


def test_nfl_injury_quality_oos_artifact_rejected_and_estimator_untouched() -> None:
    """Usage/quality-scaled NFL injuries were rejected (validation/nfl_injury_quality_oos_results.json): keep flat values."""
    from ingestors.injuries import estimate_nfl_injury_impact

    report = json.loads((Path(__file__).resolve().parents[1] / "validation" / "nfl_injury_quality_oos_results.json").read_text())
    assert report["decision"] == "rejected" and report["selected_constants"] is None
    assert report["parity"]["prod_injury_replica_vs_prep_max_abs"] <= 0.01
    b = report["arms"]["B_market"]
    # QB quality vs replacement alone is significantly worse vs the final margin
    qb_final = b["component_qb_only"]["pooled_vs_prod"]["spread_mae_vs_final"]
    assert qb_final["significant"] is True and qb_final["delta"] > 0.0
    # The non-QB gain vs the close does not survive Bonferroni and is matched by a flat level control
    post = report["gate"]["post_hoc_checks"]["candidates"]["B_market/nonqb"]
    assert post["survives_bonferroni"] is False and post["beats_flat_level_control"] is False
    assert report["control_flat_nonqb_scale"]["nonqb_quality_vs_flat"]["spread_mae_vs_close"]["significant"] is False

    # Production estimator keeps the flat values: 0.55 Out / 0.20 Questionable non-QB, 3.0 / 1.0 QB
    usage = {"team_gp": 10, "qbs": {"pmahomes": {"gp": 10, "dropbacks": 400, "games_missed": 0}}}
    assert estimate_nfl_injury_impact("WR", "Out", "", True, player_name="Star Receiver") == 0.55
    assert estimate_nfl_injury_impact("WR", "Out", "", True, player_name="Depth Receiver") == 0.55
    assert estimate_nfl_injury_impact("CB", "Questionable", "", True) == 0.2
    assert estimate_nfl_injury_impact("QB", "Out", "", True, player_name="Patrick Mahomes", team_qb_usage=usage) == 3.0
    assert estimate_nfl_injury_impact("QB", "Questionable", "", True, player_name="Patrick Mahomes", team_qb_usage=usage) == 1.0


def test_nfl_totals_injury_parity_gate_rejected_and_production_untouched() -> None:
    """§9 gate (validation/nfl_totals_injury_parity_oos_results.json): no arm passes; production NFL totals untouched."""
    from engine import fair_line as fl
    from engine.fair_line import compute_nfl_injury_total_adjustment
    from engine.ridge_ratings import NFL_TOTAL_RIDGE_MAPPING
    from scripts.eval_nfl_totals_injury_parity_oos import nfl_injury_rows

    report = json.loads((Path(__file__).resolve().parents[1] / "validation" / "nfl_totals_injury_parity_oos_results.json").read_text())
    assert report["baseline"] == "PROD_NFL_TOTAL_v2"
    assert report["decision"] == "rejected" and report["passing_arms"] == []
    par = report["parity"]
    assert par["ok"] is True and par["p1_games_checked"] >= 1 and par["p1_component_sum_vs_engine_max_abs"] == 0.0
    assert par["p2_legacy_vs_old_harness_max_abs"] == 0.0 and par["p3_rows_vs_team_impact_max_abs"] == 0.0
    assert report["minimums"]["ok"] is True and report["minimums"]["n_test"] >= 1000
    assert all(not g["passes"] for g in report["gates"].values())
    # Dropping pace is significantly worse vs the close than the real-injury refit (component guard)
    assert report["vs_r0"]["b"]["total_mae_vs_close"]["sig_worse_95"] is True
    # Dynamic center never selected
    assert report["a_selection"]["n_a_ii"] == 0 and report["a_selection"]["candidate"] == "a_i"

    # Production stays as it was: uncentered positional term, cap [-3.5, +2.0], pace / rz / mapping constants
    assert compute_nfl_injury_total_adjustment([{"position": "WR", "impact_points": 1.0}], []) == -0.55
    assert compute_nfl_injury_total_adjustment([{"position": "CB", "impact_points": 1.0}], []) == 0.3
    assert compute_nfl_injury_total_adjustment([{"position": "QB", "impact_points": 99.0}], []) == -3.5
    assert (fl.NFL_TOTAL_PACE_BASE, fl.NFL_TOTAL_PACE_WEIGHT) == (62.0, 0.22)
    assert (fl.NFL_TOTAL_RZ_LEAGUE_AVG, fl.NFL_TOTAL_RZ_OFF_WEIGHT, fl.NFL_TOTAL_RZ_DEF_WEIGHT) == (0.56, 12.0, 2.5)
    assert NFL_TOTAL_RIDGE_MAPPING == {"intercept": 30.2762, "indoor": 0.9425, "pts": 0.3099, "pass": 0.2846, "rush": 0.1165}

    # Harness injury rows reproduce the production QB dedup (max QB + 0.25), order-independent
    rows = [
        {"position": "QB", "report_status": "Out", "full_name": "Backup Qb"},
        {"position": "QB", "report_status": "Out", "full_name": "Starter Qb"},
        {"position": "T", "report_status": "Out", "full_name": "Left Tackle"},
    ]
    recs = nfl_injury_rows(rows, None)
    recs_rev = nfl_injury_rows(list(reversed(rows)), None)
    total = sum(r["impact_points"] for r in recs)
    assert abs(total - sum(r["impact_points"] for r in recs_rev)) < 1e-9
    assert sorted(r["impact_points"] for r in recs if r["position"] == "QB")[0] == 0.25
    assert any(r["position"] == "OT" for r in recs)


def test_nba_injury_offense_defense_totals_split(tmp_path: Path) -> None:
    """NBA totals injury drag split offense/defense: share formula, legacy parity, ingest, evaluator/server parity, OOS."""
    import json as _json

    import pytest

    from api.server import _compute_fair_ro
    from engine.fair_line import (
        NBA_INJURY_TOTAL_DEF_WEIGHT,
        NBA_INJURY_TOTAL_OFF_WEIGHT,
        NBA_INJURY_TOTAL_WEIGHT,
        compute_fair_line_for_game,
        compute_nba_league_injury_off_share_from_rows,
        compute_nba_team_injury_def_from_rows,
        nba_injury_total_drag,
    )
    from ingestors import injuries as inj_mod
    from scripts.eval_nba_injury_split_oos import split_drag

    # 1. Offensive share: GameScore off/def parts sum to the ESPN GameScore; scorer vs rim protector; fallbacks
    box = {"pts": 26.0, "fgm": 9.5, "fga": 19.0, "ftm": 5.0, "fta": 6.0, "reb": 5.0, "stl": 1.0, "ast": 6.0, "blk": 0.4, "pf": 2.0, "tov": 3.0}
    g_off, g_def = inj_mod._compute_nba_gmsc_off_def(**box)
    assert g_off + g_def == pytest.approx(inj_mod._compute_nba_espn_gmsc(**box))
    scorer = inj_mod.nba_offensive_share({"gmsc_off": g_off, "gmsc_def": g_def})
    rim = {"pts": 8.0, "fgm": 3.5, "fga": 5.5, "ftm": 1.0, "fta": 2.0, "reb": 11.0, "stl": 0.8, "ast": 1.0, "blk": 2.8, "pf": 3.0, "tov": 1.0}
    r_off, r_def = inj_mod._compute_nba_gmsc_off_def(**rim)
    protector = inj_mod.nba_offensive_share({"gmsc_off": r_off, "gmsc_def": r_def})
    assert scorer is not None and protector is not None and scorer > 0.85 and protector < 0.65
    assert inj_mod.nba_offensive_share({"gmsc_off": -1.0, "gmsc_def": 2.0}) == 0.0
    assert inj_mod.nba_offensive_share({"gmsc_off": -1.0, "gmsc_def": -0.5}) is None
    assert inj_mod.nba_offensive_share({"min": 30.0, "pts": 20.0, "gp": 10.0}) is None
    assert inj_mod.nba_offensive_share(None) is None

    # 2. Drag: legacy branch identical to today, split equals the OOS script, w_off = w_def reproduces legacy
    for tot, dfn, c, phi in ((3.2, 0.7, 1.8, 0.83), (0.0, 0.0, 2.4, 0.80), (9.0, 1.0, 1.0, 0.85), (2.0, 0.6, None, 0.9)):
        cv = c if c is not None else 0.0
        legacy = max(-1.5, min(4.5, (tot - cv) * 0.40))
        assert nba_injury_total_drag(tot, c) == pytest.approx(legacy, abs=1e-12)
        # phi unknown (any impact_def NULL row in the league pool) -> legacy exactly, phi never imputed as 1.0
        assert nba_injury_total_drag(tot, c, dfn, None) == legacy
        assert nba_injury_total_drag(tot, c, dfn, phi) == pytest.approx(
            split_drag(tot, dfn, c, phi, NBA_INJURY_TOTAL_OFF_WEIGHT, NBA_INJURY_TOTAL_DEF_WEIGHT), abs=1e-12
        )
        assert split_drag(tot, dfn, c, phi, NBA_INJURY_TOTAL_WEIGHT, NBA_INJURY_TOTAL_WEIGHT) == pytest.approx(legacy, abs=1e-12)

    home = {"team": "Boston Celtics", "off_metric": 118.0, "def_metric": 110.0, "net_metric": 8.0, "pace_or_tempo": 99.0, "rest_days": 1}
    away = {"team": "Miami Heat", "off_metric": 113.0, "def_metric": 112.0, "net_metric": 1.0, "pace_or_tempo": 98.0, "rest_days": 1}
    kw = {"league_avg_rtg": 113.0, "league_avg_pace": 99.0, "league_avg_game_injury": 1.8}
    legacy_fl = calculate_nba_fair_line(home, away, 2.5, 0.5, **kw)
    assert legacy_fl.components["inj_total_drag_mode"] == "legacy"
    assert legacy_fl.components["inj_total_drag"] == pytest.approx(round((3.0 - 1.8) * 0.40, 2))
    # A missing defensive part on either team keeps the legacy drag exactly
    assert calculate_nba_fair_line(home, away, 2.5, 0.5, home_injury_def=0.5, league_injury_off_share=0.8, **kw).fair_total == legacy_fl.fair_total
    no_phi = calculate_nba_fair_line(home, away, 2.5, 0.5, home_injury_def=0.2, away_injury_def=0.1, league_injury_off_share=None, **kw)
    assert no_phi.components["inj_total_drag_mode"] == "legacy" and no_phi.components["injury_def_total"] is None
    assert no_phi.fair_total == legacy_fl.fair_total
    assert no_phi.components["inj_total_drag"] == legacy_fl.components["inj_total_drag"]
    # E-02R revert (0.40/0.40): with both DEF parts and phi known the drag is the legacy single 0.40 drag exactly,
    # whatever the off/def mix; spreads/ML untouched
    off_heavy = calculate_nba_fair_line(home, away, 2.5, 0.5, home_injury_def=0.2, away_injury_def=0.1, league_injury_off_share=0.82, **kw)
    def_heavy = calculate_nba_fair_line(home, away, 2.5, 0.5, home_injury_def=1.4, away_injury_def=0.1, league_injury_off_share=0.82, **kw)
    assert off_heavy.components["inj_total_drag_mode"] == def_heavy.components["inj_total_drag_mode"] == "legacy"
    assert def_heavy.fair_total == off_heavy.fair_total == legacy_fl.fair_total
    assert off_heavy.components["inj_total_drag"] == def_heavy.components["inj_total_drag"] == legacy_fl.components["inj_total_drag"]
    assert off_heavy.fair_home_spread == def_heavy.fair_home_spread == legacy_fl.fair_home_spread
    assert off_heavy.expected_home_margin == legacy_fl.expected_home_margin
    for tot, dfn, c, phi in ((3.2, 0.7, 1.8, 0.83), (9.0, 4.0, 1.0, 0.55), (0.4, 0.3, 2.4, 0.9)):
        assert nba_injury_total_drag(tot, c, dfn, phi) == nba_injury_total_drag(tot, c)

    # 3. Team DEF / league phi from rows: cap rescaling, NULL -> legacy, empty -> 0 / None
    rows = [
        {"team": "A", "impact_points": 4.0, "impact_def": 1.0},
        {"team": "A", "impact_points": 2.0, "impact_def": 1.0},
        {"team": "B", "impact_points": 1.0, "impact_def": 0.25},
    ]
    assert compute_nba_team_injury_def_from_rows(rows[:2]) == pytest.approx(2.0 * 5.0 / 6.0)
    assert compute_nba_team_injury_def_from_rows([]) == 0.0
    assert compute_nba_team_injury_def_from_rows([{"team": "A", "impact_points": 1.0, "impact_def": None}]) is None
    assert compute_nba_league_injury_off_share_from_rows(rows) == pytest.approx(1.0 - (2.0 * 5.0 / 6.0 + 0.25) / 6.0)
    assert compute_nba_league_injury_off_share_from_rows([]) is None
    assert compute_nba_league_injury_off_share_from_rows(rows + [{"team": "C", "impact_points": 0.5, "impact_def": None}]) is None

    # 4. Ingest: records carry impact_def (player share, league-mean fallback), snapshots carry off_share
    now = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)
    payload = {
        "injuries": [
            {
                "displayName": "Boston Celtics",
                "injuries": [
                    {"status": "Out", "date": "2026-11-30T18:00Z", "shortComment": "Scorer (ankle) is out.", "details": {"type": "Ankle"}, "athlete": {"displayName": "Star Scorer", "position": {"abbreviation": "G"}}},
                    {"status": "Out", "date": "2026-11-30T18:00Z", "shortComment": "Rim (knee) is out.", "details": {"type": "Knee"}, "athlete": {"displayName": "Rim Protector", "position": {"abbreviation": "C"}}},
                    {"status": "Out", "date": "2026-11-30T18:00Z", "shortComment": "Plain (hip) is out.", "details": {"type": "Hip"}, "athlete": {"displayName": "Plain Wing", "position": {"abbreviation": "F"}}},
                ],
            }
        ]
    }
    usage = {
        "starscorer": {"min": 35.0, "pts": 26.0, "gp": 18.0, "team": "Boston Celtics", "gmsc": round(g_off + g_def, 3), "gmsc_off": g_off, "gmsc_def": g_def},
        "rimprotector": {"min": 30.0, "pts": 8.0, "gp": 18.0, "team": "Boston Celtics", "gmsc": round(r_off + r_def, 3), "gmsc_off": r_off, "gmsc_def": r_def},
        "plainwing": {"min": 28.0, "pts": 12.0, "gp": 18.0, "team": "Boston Celtics"},
    }
    snaps: list[dict] = []
    recs, _summary = parse_espn_injuries("NBA", payload, usage_lookup=usage, now=now, snapshot_sink=snaps)
    by_name = {r["player_name"]: r for r in recs}
    assert set(by_name) == {"Star Scorer", "Rim Protector", "Plain Wing"}
    assert by_name["Star Scorer"]["impact_def"] == pytest.approx(by_name["Star Scorer"]["impact_points"] * (1 - scorer), abs=1e-4)
    assert by_name["Rim Protector"]["impact_def"] == pytest.approx(by_name["Rim Protector"]["impact_points"] * (1 - protector), abs=1e-4)
    known = [(by_name[n]["impact_points"], s) for n, s in (("Star Scorer", scorer), ("Rim Protector", protector))]
    fb = sum(v * s for v, s in known) / sum(v for v, _ in known)
    assert by_name["Plain Wing"]["impact_def"] == pytest.approx(by_name["Plain Wing"]["impact_points"] * (1 - fb), abs=1e-4)
    snap_by = {s["player_name"]: s for s in snaps}
    assert snap_by["Rim Protector"]["off_share"] == pytest.approx(round(protector, 4))
    assert snap_by["Plain Wing"]["off_share"] is None
    assert snap_by["Star Scorer"]["model_version"] == inj_mod.NBA_INJURY_MODEL_VERSION == "v6_official_pdf_single_040"
    nfl_recs, _ = parse_espn_injuries(
        "NFL",
        {"injuries": [{"displayName": "Kansas City Chiefs", "injuries": [{"status": "Out", "date": "2026-11-30T18:00Z", "shortComment": "out", "details": {"type": "Knee"}, "athlete": {"displayName": "Some Receiver", "position": {"abbreviation": "WR"}}}]}]},
        now=now,
    )
    assert nfl_recs and all(r["impact_def"] is None for r in nfl_recs)

    # 5. Migration adds nullable columns to an existing team_injuries / nba_injury_snapshots
    db_path = tmp_path / "nba_inj_split.db"
    init_db(db_path)
    with db_session(db_path=db_path, read_only=False) as conn:
        assert "impact_def" in {r[1] for r in conn.execute("PRAGMA table_info(team_injuries);")}
        assert "off_share" in {r[1] for r in conn.execute("PRAGMA table_info(nba_injury_snapshots);")}
        conn.execute("ALTER TABLE team_injuries DROP COLUMN impact_def;")
        conn.execute("ALTER TABLE nba_injury_snapshots DROP COLUMN off_share;")
    init_db(db_path)
    with db_session(db_path=db_path, read_only=False) as conn:
        assert "impact_def" in {r[1] for r in conn.execute("PRAGMA table_info(team_injuries);")}
        assert "off_share" in {r[1] for r in conn.execute("PRAGMA table_info(nba_injury_snapshots);")}

    # 6. Evaluator (compute_fair_line_for_game) and /api/signals/active (_compute_fair_ro) use identical split inputs
    now_iso = now.isoformat()
    with db_session(db_path=db_path, read_only=False) as conn:
        conn.execute(
            "INSERT INTO team_stats (sport, team, off_metric, def_metric, net_metric, pace_or_tempo, rest_days, injury_flag, updated_at) VALUES "
            "('NBA', 'Boston Celtics', 118.0, 110.0, 8.0, 99.0, 1, 0, ?), ('NBA', 'Miami Heat', 113.0, 112.0, 1.0, 98.0, 1, 0, ?)",
            (now_iso, now_iso),
        )
        for r in recs:
            r2 = {**r, "short_comment": r["short_comment"]}
            conn.execute(
                "INSERT INTO team_injuries (sport, team, player_name, position, status, injury_type, short_comment, reported_at, impact_points, impact_def, is_recent, updated_at) "
                "VALUES (:sport, :team, :player_name, :position, :status, :injury_type, :short_comment, :reported_at, :impact_points, :impact_def, :is_recent, :updated_at)",
                r2,
            )
        conn.execute(
            "INSERT INTO team_injuries (sport, team, player_name, position, status, impact_points, impact_def, is_recent, updated_at) "
            "VALUES ('NBA', 'Miami Heat', 'Heat Guard', 'G', 'Out', 1.1, 0.15, 1, ?)",
            (now_iso,),
        )
    ev = compute_fair_line_for_game("NBA", "Boston Celtics", "Miami Heat", db_path=db_path)
    with db_session(db_path=db_path, read_only=True) as conn:
        srv, _h, _a, _ctx = _compute_fair_ro(conn, "NBA", "Boston Celtics", "Miami Heat")
    assert ev is not None and srv is not None
    assert ev.components["inj_total_drag_mode"] == srv.components["inj_total_drag_mode"] == "legacy"
    assert ev.fair_total == srv.fair_total and ev.fair_home_spread == srv.fair_home_spread
    assert ev.components["injury_league_off_share"] == srv.components["injury_league_off_share"]
    no_inj = compute_fair_line_for_game("NBA", "Boston Celtics", "Miami Heat", db_path=db_path, apply_injuries=False)
    assert no_inj is not None and no_inj.components["inj_total_drag_mode"] == "legacy"
    # Legacy rows (impact_def NULL, pre-migration ingest) fall back to the exact single drag in both paths
    with db_session(db_path=db_path, read_only=False) as conn:
        conn.execute("UPDATE team_injuries SET impact_def = NULL WHERE player_name = 'Heat Guard'")
    ev_l = compute_fair_line_for_game("NBA", "Boston Celtics", "Miami Heat", db_path=db_path)
    with db_session(db_path=db_path, read_only=True) as conn:
        srv_l, *_ = _compute_fair_ro(conn, "NBA", "Boston Celtics", "Miami Heat")
    assert ev_l is not None and srv_l is not None
    assert ev_l.components["inj_total_drag_mode"] == srv_l.components["inj_total_drag_mode"] == "legacy"
    assert ev_l.fair_total == srv_l.fair_total and ev_l.fair_home_spread == ev.fair_home_spread

    # 6b. Regression: both teams carry impact_def but a THIRD team has an impact_def NULL row -> phi unknown ->
    #     legacy drag exactly (never split with phi = 1.0), identically in evaluator and server
    with db_session(db_path=db_path, read_only=False) as conn:
        conn.execute("UPDATE team_injuries SET impact_def = 0.15 WHERE player_name = 'Heat Guard'")
        conn.execute(
            "INSERT INTO team_injuries (sport, team, player_name, position, status, impact_points, impact_def, is_recent, updated_at) "
            "VALUES ('NBA', 'Chicago Bulls', 'Bulls Legacy', 'F', 'Out', 1.3, NULL, 1, ?)",
            (now_iso,),
        )
    ev_3 = compute_fair_line_for_game("NBA", "Boston Celtics", "Miami Heat", db_path=db_path)
    with db_session(db_path=db_path, read_only=True) as conn:
        srv_3, *_ = _compute_fair_ro(conn, "NBA", "Boston Celtics", "Miami Heat")
        bos_rows = conn.execute("SELECT team, impact_points, impact_def FROM team_injuries WHERE team = 'Boston Celtics'").fetchall()
    assert ev_3 is not None and srv_3 is not None
    assert compute_nba_team_injury_def_from_rows(bos_rows) is not None  # home DEF known, only phi is missing
    assert ev_3.components["inj_total_drag_mode"] == srv_3.components["inj_total_drag_mode"] == "legacy"
    assert ev_3.components["injury_league_off_share"] is None and srv_3.components["injury_league_off_share"] is None
    hand = calculate_nba_fair_line(
        {"team": "Boston Celtics", "off_metric": 118.0, "def_metric": 110.0, "net_metric": 8.0, "pace_or_tempo": 99.0, "rest_days": 1},
        {"team": "Miami Heat", "off_metric": 113.0, "def_metric": 112.0, "net_metric": 1.0, "pace_or_tempo": 98.0, "rest_days": 1},
        home_injury_impact=ev_3.home_injury_impact,
        away_injury_impact=ev_3.away_injury_impact,
        league_avg_game_injury=ev_3.components["injury_total_center"],
    )
    assert ev_3.fair_total == srv_3.fair_total == hand.fair_total
    assert ev_3.components["inj_total_drag"] == pytest.approx(
        round(max(-1.5, min(4.5, (ev_3.home_injury_impact + ev_3.away_injury_impact - ev_3.components["injury_total_center"]) * 0.40)), 2)
    )

    # 7. E-02R: the split's only own gain (opener CLV) was preclose-injury leakage; with preopen injuries the gate
    #    rejects it, so production reverts to the single 0.40 drag (pre-registered rule)
    root = Path(__file__).resolve().parents[1]
    old = _json.loads((root / "validation" / "nba_injury_split_oos_results.json").read_text())
    assert old["production_constants"]["NBA_INJURY_TOTAL_OFF_WEIGHT"] == 0.60  # historical (leaky) artifact kept as evidence
    art = _json.loads((root / "validation" / "nba_injury_split_preopen_oos_results.json").read_text())
    assert art["decision"] != "KEEP_SPLIT" and not art["gate"]["passing_metrics"]
    main = art["comparisons"]["nested_split_vs_legacy"]
    assert not main["clv_at_open_preopen"]["significant"] and main["clv_at_open_preopen"]["n_bets_cand"] >= 100
    assert main["clv_at_open_preclose_leaky"]["significant"]  # the leak reproduces the original +0.13*
    assert art["comparisons"]["nested_split_vs_nested_ctl"]["clv_at_open_preopen"]["ci_95"][0] <= 0.0
    assert art["parity"]["production_replay"]["preopen_18h"]["games_checked"] >= 1
    assert art["parity"]["production_replay"]["preopen_18h"]["total_max_abs_diff"] == 0.0
    sos_clv = art["report_only"]["sos_clv_reexpressed"]["preopen_18h"]
    assert not sos_clv["significant"]
    assert NBA_INJURY_TOTAL_OFF_WEIGHT == NBA_INJURY_TOTAL_DEF_WEIGHT == NBA_INJURY_TOTAL_WEIGHT == 0.40
    assert inj_mod.NBA_INJURY_MODEL_VERSION != "v5_official_pdf_offdef_060_000"


def test_nhl_preseason_prior_lin40_r90_and_sos32_removed_regression(tmp_path: Path, monkeypatch) -> None:
    """
    Regression suite for NHL S-1 preseason prior (linear ramp LIN40_r90) + removal of 32-day SOS Ridge blend:
      1. Pinned constants & 13/13 pre-registered promotion gate (incl. situational d60ef70 composition)
         and 0.000000 live parity (both pooled and situational) vs validation/nhl_preseason_prior_oos_results.json.
      2. Day 0 (gp==0): regressed S-1 prior (rho=0.90), NOT raw S-1.
      3. Day 1-3 (<20 teams played): strict single-season fetch never falls back to S-1; gp>0 blends linearly
         with stabilized eff_lg while gp==0 teams still emit regressed S-1; legacy _fetch_moneypuck_teams keeps
         fallback for defensive_context.py.
      4. Late season (gp>=40): 100% current MoneyPuck (w_cur=1.0), ZERO 32-day SOS Ridge blend even under
         extreme recent_matchups, while L10 team_recent_games, B2B rest_days, and nhl_team_goalies stay intact.
      5. Expansion team (absent from S-1) shrinks smoothly to eff_lg; relocated franchise (ARI -> Utah Mammoth)
         inherits S-1 prior seamlessly through MoneyPuck CSV parsing.
      6. Degraded NHL API fallback (MoneyPuck mid-season outage cur_mp={} while cur_ns gp>=3) blends cur_ns +
         prev_ns with LIN40_r90 instead of serving stale prev_mp.
      7. DO NOT TOUCH invariants (goalies, thresholds, guards, k_m, NHL_REG_SCALE, pw, NHL_SIT_*) verified unchanged.
    """
    import pytest
    import engine.fair_line as fl
    import ingestors.stats_nhl as stats_nhl
    from config.settings import settings
    from db.database import db_session, init_db
    from engine.evaluator import side_markets_allow_tier2_fair_only
    from engine.probability import OPENING_PRIOR_WEIGHT_BY_SPORT

    # 1. Pinned constants, 13/13 gate & 0.0 live parity (pooled + situational) against validation JSON
    report = json.loads(
        (Path(__file__).resolve().parents[1] / "validation" / "nhl_preseason_prior_oos_results.json").read_text(
            encoding="utf-8"
        )
    )
    pinned = report["selected_production_constants"]
    assert stats_nhl.NHL_PRESEASON_PRIOR_RAMP_GAMES == pinned["NHL_PRESEASON_PRIOR_RAMP_GAMES"] == 40.0
    assert stats_nhl.NHL_PRESEASON_PRIOR_CARRYOVER == pinned["NHL_PRESEASON_PRIOR_CARRYOVER"] == 0.90
    assert stats_nhl.NHL_LEAGUE_AVG_STABILIZE_TEAM_GAMES == pinned["NHL_LEAGUE_AVG_STABILIZE_TEAM_GAMES"] == 64.0
    assert stats_nhl.NHL_SOS_RIDGE_WEIGHT == pinned["NHL_SOS_RIDGE_WEIGHT"] == 0.0
    assert report["promotion_gate"]["passed"] is True
    assert len(report["promotion_gate"]["checks"]) == 13
    assert all(report["promotion_gate"]["checks"].values())
    parity = report["production_parity_check"]
    assert parity["implemented_in_production"] is True
    assert parity["max_off_abs_diff"] == 0.0
    assert parity["max_def_abs_diff"] == 0.0
    assert parity["max_lambda_abs_diff"] == 0.0
    assert parity["max_sit_off_abs_diff"] == 0.0
    assert parity["max_sit_def_abs_diff"] == 0.0

    # DO NOT TOUCH invariants
    assert fl.NHL_OFF_SHRINKAGE == 0.85
    assert fl.NHL_DEF_SHRINKAGE == 0.80
    assert fl.NHL_MARGIN_SKILL_SCALE == 2.0
    assert fl.NHL_REG_SCALE == 0.953
    assert OPENING_PRIOR_WEIGHT_BY_SPORT["NHL"] == 0.60
    assert (stats_nhl.NHL_SIT_W_5V5, stats_nhl.NHL_SIT_K_PP, stats_nhl.NHL_SIT_K_PK) == (0.80, 0.5, 0.5)
    assert settings.nhl_puckline_edge_prob_threshold == 3.0
    assert settings.ml_edge_prob_threshold == 3.0
    assert settings.nhl_total_edge_threshold == 0.35
    assert side_markets_allow_tier2_fair_only("NHL") is False
    assert report["unchanged_invariants"]["goalie_prior_changed"] is False

    def _mp_entry(gp: float, gf60: float, ga60: float, xgf60: float | None = None, xga60: float | None = None) -> dict[str, float]:
        return {
            "gp": gp,
            "ice_hrs": gp,
            "gf60": gf60,
            "ga60": ga60,
            "xgf60": gf60 if xgf60 is None else xgf60,
            "xga60": ga60 if xga60 is None else xga60,
            "xgf_5v5": 2.40,
            "xga_5v5": 2.40,
            "sf60": 30.0,
            "sa60": 29.0,
            "xg_pct": 0.54 if gf60 > ga60 else 0.46,
            "hd_sa_pg": 8.0,
            "pk_ga60": 6.0,
        }

    prev_mp = {
        "Colorado Avalanche": _mp_entry(82.0, 3.60, 2.60),
        "San Jose Sharks": _mp_entry(82.0, 2.40, 3.40),
        "Boston Bruins": _mp_entry(82.0, 3.00, 3.00),
    }  # prev_lg == 3.00 exactly

    # 2. Day 0 (gp==0, cur_mp={}): exact regressed S-1 prior (rho=0.90, NOT raw 3.60/2.60)
    day0 = {r["team"]: r for r in stats_nhl.compute_nhl_team_ratings(cur_mp={}, prev_mp=prev_mp, xg_w=0.50)}
    assert set(day0.keys()) == set(prev_mp.keys())
    assert day0["Colorado Avalanche"]["off_metric"] == pytest.approx(3.00 + 0.90 * (3.60 - 3.00), abs=1e-3)
    assert day0["Colorado Avalanche"]["def_metric"] == pytest.approx(3.00 + 0.90 * (2.60 - 3.00), abs=1e-3)
    assert day0["San Jose Sharks"]["off_metric"] == pytest.approx(3.00 + 0.90 * (2.40 - 3.00), abs=1e-3)

    # 3. Day 1-3 (<20 teams played) + Expansion team (no S-1) + gp==0 team included via union
    cur_early = {
        "Colorado Avalanche": _mp_entry(2.0, 5.00, 1.00),
        "Seattle Kraken": _mp_entry(2.0, 4.00, 2.00),
    }
    early = {r["team"]: r for r in stats_nhl.compute_nhl_team_ratings(cur_mp=cur_early, prev_mp=prev_mp, xg_w=0.50)}
    assert set(early.keys()) == {"Colorado Avalanche", "San Jose Sharks", "Boston Bruins", "Seattle Kraken"}
    assert early["Colorado Avalanche"]["off_metric"] == pytest.approx(0.05 * 5.00 + 0.95 * 3.54, abs=1e-3)
    assert early["Colorado Avalanche"]["def_metric"] == pytest.approx(0.05 * 1.00 + 0.95 * 2.64, abs=1e-3)
    assert early["Seattle Kraken"]["off_metric"] == pytest.approx(0.05 * 4.00 + 0.95 * 3.00, abs=1e-3)
    assert early["Seattle Kraken"]["def_metric"] == pytest.approx(0.05 * 2.00 + 0.95 * 3.00, abs=1e-3)
    assert early["San Jose Sharks"]["off_metric"] == pytest.approx(2.460, abs=1e-3)

    # 4. Franchise relocation (ARI in S-1 CSV -> Utah Mammoth in S CSV) + strict single-season fetch vs legacy fallback
    csv_hdr = (
        "team,situation,games_played,iceTime,goalsFor,goalsAgainst,"
        "flurryScoreVenueAdjustedxGoalsFor,flurryScoreVenueAdjustedxGoalsAgainst,"
        "shotsOnGoalFor,shotsOnGoalAgainst,xGoalsPercentage,highDangerShotsAgainst\n"
    )
    real_prev_abbrevs = [
        "ARI", "BOS", "BUF", "CAR", "CBJ", "CGY", "CHI", "COL", "DAL", "DET",
        "EDM", "FLA", "LAK", "MIN", "MTL", "NJD", "NSH", "NYI", "NYR", "OTT",
    ]
    csv_prev = csv_hdr + "\n".join(
        f"{ab},all,82,{82*3600},{82*(3.50 if ab == 'ARI' else 3.00)},{82*(2.50 if ab == 'ARI' else 3.00)},"
        f"{82*(3.50 if ab == 'ARI' else 3.00)},{82*(2.50 if ab == 'ARI' else 3.00)},{82*30},{82*29},0.50,650"
        for ab in real_prev_abbrevs
    )
    csv_cur_day1 = (
        csv_hdr
        + f"UTA,all,2,{2*3600},{2*4.00},{2*2.00},{2*4.00},{2*2.00},{2*30},{2*29},0.55,16\n"
        + "BOS,all,0,0,0,0,0,0,0,0,0.50,0\n"
    )

    class _FakeResp:
        def __init__(self, text: str, status_code: int = 200) -> None:
            self.text = text
            self.status_code = status_code

    def _fake_mp_get(url: str, **_kwargs):
        if "/2024/" in url:
            return _FakeResp(csv_cur_day1)
        if "/2023/" in url:
            return _FakeResp(csv_prev)
        return _FakeResp("", status_code=404)

    monkeypatch.setattr(stats_nhl.cffi_requests, "get", _fake_mp_get)
    strict_cur = stats_nhl._fetch_moneypuck_teams_for_season(2024)
    strict_prev = stats_nhl._fetch_moneypuck_teams_for_season(2023)
    assert list(strict_cur.keys()) == ["Utah Mammoth"]
    assert "Utah Mammoth" in strict_prev and strict_prev["Utah Mammoth"]["gf60"] == pytest.approx(3.50, abs=1e-4)
    legacy_mp = stats_nhl._fetch_moneypuck_teams(2024)
    assert len(legacy_mp) == 20 and legacy_mp["Utah Mammoth"]["gp"] == 82.0
    reloc = {r["team"]: r for r in stats_nhl.compute_nhl_team_ratings(cur_mp=strict_cur, prev_mp=strict_prev, xg_w=0.50)}
    assert reloc["Utah Mammoth"]["off_metric"] == pytest.approx(0.05 * 4.00 + 0.95 * (3.00 + 0.90 * 0.50), abs=0.005)

    # 5. Late season (gp>=40) via ingest_nhl_stats: 0% SOS 32d blend even with extreme recent_matchups,
    #    while L10 team_recent_games, rest_days, and nhl_team_goalies stay populated & untouched.
    db_late = tmp_path / "nhl_prior_late.db"
    init_db(db_path=db_late)
    cur_late = {
        "Colorado Avalanche": _mp_entry(50.0, 3.40, 2.70),
        "San Jose Sharks": _mp_entry(50.0, 2.60, 3.30),
    }
    monkeypatch.setattr(stats_nhl, "_fetch_moneypuck_teams_for_season", lambda yr: cur_late if yr == 2026 else prev_mp)
    monkeypatch.setattr(
        stats_nhl,
        "_fetch_moneypuck_goalies",
        lambda _yr: [
            {
                "team": "Colorado Avalanche",
                "goalie_name": "Mackenzie Blackwood",
                "is_starter": 1,
                "games_played": 35,
                "icetime_sec": 120000.0,
                "gsax_per_60": 0.45,
                "save_pct": 0.918,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        ],
    )
    monkeypatch.setattr(stats_nhl, "_fetch_nhl_api_team_summary", lambda _sid: {})
    extreme_matchups = [
        {
            "game_date": f"2026-11-{d:02d}",
            "home_team": "Colorado Avalanche",
            "away_team": "San Jose Sharks",
            "home_goals": 1.0,
            "away_goals": 9.0,
            "reg_home_goals": 1.0,
            "reg_away_goals": 9.0,
            "is_ot_so": False,
            "weight": 1.5,
        }
        for d in range(10, 26)
    ]
    monkeypatch.setattr(
        stats_nhl,
        "_fetch_nhl_recent_games_and_rest",
        lambda days_back=32: (extreme_matchups, {"Colorado Avalanche": 0, "San Jose Sharks": 2}),
    )
    assert stats_nhl.ingest_nhl_stats(season_year=2026, db_path=db_late) == 3
    with db_session(db_path=db_late, read_only=True) as conn:
        rows_db = {r["team"]: dict(r) for r in conn.execute("SELECT * FROM team_stats WHERE sport='NHL'").fetchall()}
        l10_cnt = conn.execute("SELECT COUNT(*) FROM team_recent_games WHERE sport='NHL'").fetchone()[0]
        g_rows = conn.execute("SELECT goalie_name, gsax_per_60 FROM nhl_team_goalies").fetchall()
    assert rows_db["Colorado Avalanche"]["off_metric"] == pytest.approx(3.40, abs=1e-3)
    assert rows_db["Colorado Avalanche"]["def_metric"] == pytest.approx(2.70, abs=1e-3)
    assert rows_db["Colorado Avalanche"]["rest_days"] == 0
    assert l10_cnt == 20
    assert len(g_rows) == 1 and g_rows[0]["gsax_per_60"] == pytest.approx(0.45, abs=1e-4)

    # 6. Degraded NHL API fallback during mid-season MoneyPuck outage (cur_mp={}, cur_ns gp=20 >= 3)
    db_deg = tmp_path / "nhl_prior_degraded.db"
    init_db(db_path=db_deg)
    cur_ns = {
        "Colorado Avalanche": {"gp": 20.0, "gf_pg": 4.00, "ga_pg": 2.00, "sf_pg": 32.0, "sa_pg": 27.0, "pp_pct": 24.0, "pk_pct": 82.0},
        "San Jose Sharks": {"gp": 20.0, "gf_pg": 2.00, "ga_pg": 4.00, "sf_pg": 26.0, "sa_pg": 33.0, "pp_pct": 18.0, "pk_pct": 76.0},
    }
    prev_ns = {
        "Colorado Avalanche": {"gp": 82.0, "gf_pg": 3.40, "ga_pg": 2.60, "sf_pg": 31.0, "sa_pg": 28.0, "pp_pct": 23.0, "pk_pct": 81.0},
        "San Jose Sharks": {"gp": 82.0, "gf_pg": 2.60, "ga_pg": 3.40, "sf_pg": 27.0, "sa_pg": 32.0, "pp_pct": 19.0, "pk_pct": 77.0},
    }
    monkeypatch.setattr(stats_nhl, "_fetch_moneypuck_teams_for_season", lambda yr: {} if yr == 2026 else prev_mp)
    monkeypatch.setattr(stats_nhl, "_fetch_nhl_api_team_summary", lambda sid: cur_ns if sid == "20262027" else prev_ns)
    assert stats_nhl.ingest_nhl_stats(season_year=2026, db_path=db_deg) == 2
    with db_session(db_path=db_deg, read_only=True) as conn:
        deg_rows = {r["team"]: dict(r) for r in conn.execute("SELECT * FROM team_stats WHERE sport='NHL'").fetchall()}
    assert deg_rows["Colorado Avalanche"]["off_metric"] == pytest.approx(3.680, abs=1e-3)
    assert deg_rows["Colorado Avalanche"]["def_metric"] == pytest.approx(2.320, abs=1e-3)


def _make_synthetic_nba_gembox_pdf(
    header_ts_et: str,
    pages_rows: list[list[tuple[str, str, str, str, str, str, str]]],
) -> bytes:
    """Build a valid minimal GemBox.Document-compatible NBA Injury Report PDF with FlateDecode page streams."""
    import zlib

    col_specs = [
        (19.1488, 96.4383),
        (115.5871, 80.3653),
        (195.9523, 64.2922),
        (260.2445, 160.7305),
        (420.9750, 160.7305),
        (581.7055, 80.3653),
        (662.0708, 160.7305),
    ]

    def _pdf_esc(word: str) -> str:
        return word.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    parts: list[bytes] = [b"%PDF-1.4\n1 0 obj\n<< /Producer(GemBox.Document 3.1) >>\nendobj\n"]
    for p_idx, rows in enumerate(pages_rows, start=1):
        lines = [
            "BT",
            f"288.0 62.0 Td (Injury) Tj 66.0 0 Td (Report:) Tj 82.0 0 Td ({_pdf_esc(header_ts_et)}) Tj",
            "ET",
        ]
        y = 100.0
        for row in rows:
            h = 22.0
            for ci, text in enumerate(row):
                x, w = col_specs[ci]
                # Shift col >=3 by +1pt on new team rows (mirrors real GemBox 1pt top-border offset)
                y_cell = y + 1.0 if (ci >= 3 and row[3]) else y
                h_cell = h - 1.0 if (ci >= 3 and row[3]) else h
                lines.append("q")
                lines.append(f"{x} {y_cell} {w} {h_cell} re")
                lines.append("W* n")
                if text:
                    toks = " ".join(f"({_pdf_esc(tok)}) Tj" for tok in text.split(" ") if tok)
                    lines.append(f"BT 0 g {x + 5.0} {y_cell + 14.0} Td {toks} ET")
                lines.append("Q")
            y += h
        comp = zlib.compress("\n".join(lines).encode("cp1252"))
        parts.append(
            f"{p_idx + 1} 0 obj\n<< /Filter/FlateDecode /Length {len(comp)} >>\nstream\n".encode("ascii")
            + comp
            + b"\nendstream\nendobj\n"
        )
    parts.append(b"%%EOF\n")
    return b"".join(parts)


def test_nba_official_pdf_parser_version_cutoff_snapshots_and_offdef_split(
    tmp_path: Path, monkeypatch
) -> None:
    """
    NBA-1 regression suite:
      1. Pure-Python GemBox PDF parser handles Out/Questionable/Doubtful/Probable/Available + reasons,
         hyphen/suffix/diacritic player names via _normalize_player_key, page-break forward-fill & wrapped
         reason spillover, `(Questionable) Tj` without truncating cells, and NOT YET SUBMITTED rows.
      2. Strict anti-leakage version selection (`select_latest_entries_before` & `fetch_latest_nba_injury_pdf_before`)
         takes latest version <= opener or < close, NEVER after, and clears players upgraded to Available.
      3. B2B team appearing for both today & tomorrow picks earliest upcoming game only.
      4. End-to-end `ingest_injuries('NBA')` merges official PDF (primary, incl. Available clearance & ESPN outage
         resilience) + ESPN fallback (for NOT YET SUBMITTED teams), populates v4 `impact_def` / `off_share`, and
         persists `source='nba_pdf'`, `report_time`, `reason` into `nba_injury_snapshots` with pre-tipoff freeze
         and backward-compatible DB migration.
    """
    import pytest
    import ingestors.injuries as inj_mod
    from ingestors.injuries import _compute_nba_gmsc_off_def, _normalize_player_key, ingest_injuries, parse_nba_official_injuries
    from ingestors.nba_injury_pdf import (
        fetch_latest_nba_injury_pdf_before,
        parse_nba_injury_pdf,
        select_latest_entries_before,
        select_upcoming_team_entries,
    )

    # 1. Multi-page PDF parsing: all 5 statuses, hyphenated/suffix names, page-break continuation, wrapped reason, NYS
    pdf_v1 = _make_synthetic_nba_gembox_pdf(
        "12/06/26 01:00 PM",
        [
            [
                ("Game Date", "Game Time", "Matchup", "Team", "Player Name", "Current Status", "Reason"),
                ("12/06/2026", "07:00 (ET)", "BOS@MIA", "Boston Celtics", "Brown, Jaylen", "Out", "Injury/Illness - Left Ankle;"),
            ],
            [
                ("", "", "", "", "", "", "Sprain"),  # page-break wrapped reason spillover
                ("", "", "", "", "Porzingis, Kristaps", "Questionable", "Injury/Illness - Right Knee;"),
                ("", "", "", "", "Jackson- Davis, Trayce", "Doubtful", "Rest"),
                ("", "", "", "", "Lively II, Dereck", "Probable", "Injury/Illness - Illness"),
                ("", "", "", "", "O'Neale, Royce", "Available", "Injury/Illness - Left Finger"),
                ("", "", "", "Miami Heat", "", "", "NOT YET SUBMITTED"),
                ("12/07/2026", "07:30 (ET)", "BOS@ORL", "Boston Celtics", "Brown, Jaylen", "Available", "Injury/Illness - Left Ankle"),
            ],
        ],
    )
    rep_v1 = parse_nba_injury_pdf(pdf_v1, source_url="https://ak-static.cms.nba.com/referee/injury/Injury-Report_2026-12-06_01_00PM.pdf")
    assert rep_v1.report_time_utc == datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc)
    assert ("2026-12-06", "Boston Celtics") in rep_v1.submitted_team_games
    assert ("2026-12-06", "Miami Heat") in rep_v1.not_yet_submitted_team_games
    assert ("2026-12-06", "Miami Heat") not in rep_v1.submitted_team_games

    dec6_bos = {e.player_key: e for e in rep_v1.entries if e.game_date == "2026-12-06" and e.team == "Boston Celtics"}
    assert set(dec6_bos) == {
        _normalize_player_key("Jaylen Brown"),
        _normalize_player_key("Kristaps Porzingis"),
        _normalize_player_key("Trayce Jackson-Davis"),
        _normalize_player_key("Dereck Lively II"),
        _normalize_player_key("Royce O'Neale"),
    }
    assert dec6_bos["jaylenbrown"].status == "Out"
    assert dec6_bos["jaylenbrown"].reason == "Injury/Illness - Left Ankle; Sprain"
    assert dec6_bos["jaylenbrown"].reason_category == "Injury/Illness"
    assert dec6_bos["jaylenbrown"].reason_detail == "Left Ankle; Sprain"
    assert dec6_bos["kristapsporzingis"].status == "Questionable"
    assert dec6_bos["traycejacksondavis"].player_name == "Trayce Jackson-Davis"
    assert dec6_bos["traycejacksondavis"].status == "Doubtful"
    assert dec6_bos["traycejacksondavis"].reason_category == "Rest"
    assert dec6_bos["derecklively"].status == "Probable"
    assert dec6_bos["royceoneale"].status == "Available"

    # 2. Strict anti-leakage version selection (pre-opener vs pre-close, never after!) + Available clearance
    pdf_v2 = _make_synthetic_nba_gembox_pdf(
        "12/06/26 06:30 PM",
        [
            [
                ("Game Date", "Game Time", "Matchup", "Team", "Player Name", "Current Status", "Reason"),
                ("12/06/2026", "07:00 (ET)", "BOS@MIA", "Boston Celtics", "Brown, Jaylen", "Available", "Injury/Illness - Left Ankle"),
                ("", "", "", "", "Porzingis, Kristaps", "Out", "Injury/Illness - Right Knee"),
            ]
        ],
    )
    pdf_v3_post_tip = _make_synthetic_nba_gembox_pdf(
        "12/06/26 07:15 PM",
        [
            [
                ("Game Date", "Game Time", "Matchup", "Team", "Player Name", "Current Status", "Reason"),
                ("12/06/2026", "07:00 (ET)", "BOS@MIA", "Boston Celtics", "Brown, Jaylen", "Out", "Late Scratch"),
            ]
        ],
    )
    rep_v2 = parse_nba_injury_pdf(pdf_v2)
    rep_v3 = parse_nba_injury_pdf(pdf_v3_post_tip)
    tipoff_utc = datetime(2026, 12, 7, 0, 0, tzinfo=timezone.utc)  # 07:00 PM ET
    opener_cut = datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc)  # 01:00 PM ET

    # At opener_cut: only rep_v1 is eligible (Brown is Out, Porzingis is Questionable)
    e_open, _, _ = select_latest_entries_before([rep_v1, rep_v2, rep_v3], opener_cut, strict_before=False)
    assert e_open[("2026-12-06", "Boston Celtics")]["jaylenbrown"].status == "Out"
    assert e_open[("2026-12-06", "Boston Celtics")]["kristapsporzingis"].status == "Questionable"

    # Strictly before tipoff (< 00:00 UTC): rep_v2 wins (Brown cleared to Available, Porzingis Out), rep_v3 EXCLUDED!
    e_close, _, _ = select_latest_entries_before([rep_v1, rep_v2, rep_v3], tipoff_utc, strict_before=True)
    assert e_close[("2026-12-06", "Boston Celtics")]["jaylenbrown"].status == "Available"
    assert e_close[("2026-12-06", "Boston Celtics")]["kristapsporzingis"].status == "Out"
    assert "traycejacksondavis" not in e_close[("2026-12-06", "Boston Celtics")]  # removed in newer version

    # fetch_latest_nba_injury_pdf_before rejects a PDF whose header timestamp exceeds cutoff_utc
    class _BytesResp:
        def __init__(self, status_code: int, content: bytes = b"", text: str = ""):
            self.status_code = status_code
            self.content = content
            self.text = text

    def _fake_cdn_leak(url: str, **kw):
        if "01_00PM" in url:
            return _BytesResp(200, pdf_v3_post_tip)  # spoofed future header (7:15 PM) on 1:00 PM URL!
        return _BytesResp(403)

    assert (
        fetch_latest_nba_injury_pdf_before(
            datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc),
            http_get=_fake_cdn_leak,
            max_probe_steps=2,
        )
        is None
    )

    # 3. B2B team appearing for both 12/06 and 12/07 in rep_v1 selects ONLY 12/06 (earliest upcoming) at 18:30 UTC
    sel_map, sub_teams, nys_teams = select_upcoming_team_entries(rep_v1, datetime(2026, 12, 6, 18, 30, tzinfo=timezone.utc))
    assert "Boston Celtics" in sub_teams
    assert "Miami Heat" in nys_teams
    assert all(e.game_date == "2026-12-06" for e in sel_map["Boston Celtics"])
    assert any(e.player_key == "jaylenbrown" and e.status == "Out" for e in sel_map["Boston Celtics"])

    # 4. End-to-end ingest_injuries('NBA'): official PDF primary + ESPN fallback for NYS + v4 off/def split + snapshots + migration
    db_file = tmp_path / "nba_official_pdf.db"
    init_db(db_path=db_file)
    # Verify migration adds source/report_time/reason on an older (pre-NBA-1, legacy UNIQUE key) nba_injury_snapshots table
    with db_session(db_path=db_file) as conn:
        conn.execute("DROP TABLE nba_injury_snapshots;")
        conn.execute(
            """
            CREATE TABLE nba_injury_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT, snapshot_date_et TEXT NOT NULL, captured_at TEXT NOT NULL,
                team TEXT NOT NULL, player_name TEXT NOT NULL, status TEXT NOT NULL,
                impact_points REAL NOT NULL DEFAULT 0.0, model_version TEXT NOT NULL,
                UNIQUE(snapshot_date_et, team, player_name)
            )
            """
        )
    init_db(db_path=db_file)
    with db_session(db_path=db_file, read_only=True) as conn:
        scols = {r[1] for r in conn.execute("PRAGMA table_info(nba_injury_snapshots);").fetchall()}
        assert {"source", "report_time", "reason", "off_share"} <= scols

    with db_session(db_path=db_file) as conn:
        conn.execute(
            """
            INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status)
            VALUES ('nba_bos_mia', 'NBA', 'Miami Heat', 'Boston Celtics', '2026-12-07T00:00:00+00:00', 'scheduled')
            """
        )
        conn.executemany(
            """
            INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, net_metric, pace_or_tempo, rest_days, injury_flag)
            VALUES ('NBA', ?, '2026-12-06T12:00:00+00:00', 115.0, 110.0, 5.0, 99.0, 1, 0)
            """,
            [("Boston Celtics",), ("Miami Heat",)],
        )

    kp_off, kp_def = _compute_nba_gmsc_off_def(20.0, 7.0, 14.0, 4.0, 5.0, 7.5, 0.8, 2.0, 2.2, 2.5, 1.5)
    jb_off, jb_def = _compute_nba_gmsc_off_def(25.0, 9.5, 19.0, 4.0, 5.0, 6.0, 1.2, 4.0, 0.4, 2.2, 2.4)
    mh_off, mh_def = _compute_nba_gmsc_off_def(22.0, 8.0, 16.0, 4.5, 5.5, 5.0, 1.0, 5.5, 0.3, 2.0, 2.0)
    usage = {
        "kristapsporzingis": {"min": 31.0, "pts": 20.0, "gp": 18.0, "team": "Boston Celtics", "gmsc": round(kp_off + kp_def, 3), "gmsc_off": kp_off, "gmsc_def": kp_def},
        "jaylenbrown": {"min": 35.0, "pts": 25.0, "gp": 20.0, "team": "Boston Celtics", "gmsc": round(jb_off + jb_def, 3), "gmsc_off": jb_off, "gmsc_def": jb_def},
        "tylerherro": {"min": 34.0, "pts": 22.0, "gp": 19.0, "team": "Miami Heat", "gmsc": round(mh_off + mh_def, 3), "gmsc_off": mh_off, "gmsc_def": mh_def},
        "bosiron": {"min": 28.0, "pts": 10.0, "gp": 20.0, "team": "Boston Celtics", "gmsc": 8.0},
        "miairon": {"min": 28.0, "pts": 10.0, "gp": 20.0, "team": "Miami Heat", "gmsc": 8.0},
    }

    # ESPN still has STALE Jaylen Brown = Out (must be cleared by rep_v2 Available!) + Miami Heat Tyler Herro = Out (must fill NYS!)
    pdf_v2_with_mia_nys = _make_synthetic_nba_gembox_pdf(
        "12/06/26 06:30 PM",
        [
            [
                ("Game Date", "Game Time", "Matchup", "Team", "Player Name", "Current Status", "Reason"),
                ("12/06/2026", "07:00 (ET)", "BOS@MIA", "Boston Celtics", "Brown, Jaylen", "Available", "Injury/Illness - Left Ankle"),
                ("", "", "", "", "Porzingis, Kristaps", "Out", "Injury/Illness - Right Knee"),
                ("", "", "", "Miami Heat", "", "", "NOT YET SUBMITTED"),
            ]
        ],
    )
    espn_payload = {
        "injuries": [
            {
                "displayName": "Boston Celtics",
                "injuries": [
                    {
                        "status": "Out",
                        "date": "2026-12-06T15:00Z",
                        "shortComment": "Brown (ankle) is out.",
                        "details": {"type": "Ankle"},
                        "athlete": {"displayName": "Jaylen Brown", "position": {"abbreviation": "G"}},
                    }
                ],
            },
            {
                "displayName": "Miami Heat",
                "injuries": [
                    {
                        "status": "Out",
                        "date": "2026-12-06T16:00Z",
                        "shortComment": "Herro (foot) is out.",
                        "details": {"type": "Foot"},
                        "athlete": {"displayName": "Tyler Herro", "position": {"abbreviation": "G"}},
                    }
                ],
            },
        ]
    }

    class _MixedResp:
        def __init__(self, status_code: int, content: bytes = b"", payload: dict | None = None):
            self.status_code = status_code
            self.content = content
            self._payload = payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> dict:
            assert self._payload is not None
            return self._payload

    def _fake_get_mixed(url: str, **kw):
        if "ak-static.cms.nba.com" in url and "06_30PM" in url:
            return _MixedResp(200, content=pdf_v2_with_mia_nys)
        if "site.api.espn.com" in url:
            return _MixedResp(200, payload=espn_payload)
        return _MixedResp(403)

    monkeypatch.setattr(inj_mod.cffi_requests, "get", _fake_get_mixed)
    monkeypatch.setattr(inj_mod, "_fetch_nba_player_usage", lambda: usage)
    monkeypatch.setattr(inj_mod, "_prefetch_nba_l10_presence", lambda *a, **kw: {})

    ref_pretip = datetime(2026, 12, 6, 23, 35, tzinfo=timezone.utc)  # 6:35 PM ET (25m before tipoff)
    res = ingest_injuries(sport="NBA", db_path=db_file, now=ref_pretip)
    assert res["NBA"] == 2  # Kristaps Porzingis (PDF) + Tyler Herro (ESPN fallback for NYS); Jaylen Brown cleared!

    with db_session(db_path=db_file, read_only=True) as conn:
        ti = {r["player_name"]: dict(r) for r in conn.execute("SELECT * FROM team_injuries WHERE sport='NBA'").fetchall()}
        snaps = {
            r["player_name"]: dict(r)
            for r in conn.execute("SELECT * FROM nba_injury_snapshots ORDER BY (source = 'nba_pdf')").fetchall()
        }  # official-PDF row wins the dict when both sources list the same player
        snap_sources = {
            (r["player_name"], r["source"]) for r in conn.execute("SELECT player_name, source FROM nba_injury_snapshots").fetchall()
        }

    assert set(ti) == {"Kristaps Porzingis", "Tyler Herro"}
    # ESPN still lists Jaylen Brown as Out -> its row is kept in parallel next to the official PDF "Available" row
    assert ("Jaylen Brown", "espn") in snap_sources and ("Jaylen Brown", "nba_pdf") in snap_sources
    assert "Jaylen Brown" not in ti  # cleared by official NBA PDF Available!
    kp_share = max(kp_off, 0.0) / (max(kp_off, 0.0) + max(kp_def, 0.0))
    assert ti["Kristaps Porzingis"]["impact_def"] == pytest.approx(
        ti["Kristaps Porzingis"]["impact_points"] * (1.0 - kp_share), abs=1e-3
    )
    assert snaps["Jaylen Brown"]["source"] == "nba_pdf"
    assert snaps["Jaylen Brown"]["status"] == "Available"
    assert snaps["Jaylen Brown"]["impact_points"] == 0.0
    assert snaps["Jaylen Brown"]["report_time"] == "2026-12-06T23:30:00+00:00"
    assert snaps["Jaylen Brown"]["reason"] == "Injury/Illness - Left Ankle"
    assert snaps["Jaylen Brown"]["game_id"] == "nba_bos_mia"
    assert snaps["Kristaps Porzingis"]["source"] == "nba_pdf"
    assert snaps["Kristaps Porzingis"]["off_share"] == pytest.approx(round(kp_share, 4))
    assert snaps["Tyler Herro"]["source"] == "espn"
    assert snaps["Tyler Herro"]["report_time"] is None

    # ESPN outage resilience: when ESPN returns 403, official NBA PDF still ingests cleanly!
    def _fake_get_espn_403(url: str, **kw):
        if "ak-static.cms.nba.com" in url and "06_30PM" in url:
            return _MixedResp(200, content=pdf_v2_with_mia_nys)
        return _MixedResp(403)

    monkeypatch.setattr(inj_mod.cffi_requests, "get", _fake_get_espn_403)
    res_espn_down = ingest_injuries(sport="NBA", db_path=db_file, now=ref_pretip)
    assert res_espn_down["NBA"] == 1  # Kristaps Porzingis ingested despite ESPN 403!
    # ...and the outage never wipes teams the PDF does not cover (Miami: NOT YET SUBMITTED keeps its last ESPN row)
    with db_session(db_path=db_file, read_only=True) as conn:
        ti_down = {r["player_name"]: r["team"] for r in conn.execute("SELECT * FROM team_injuries WHERE sport='NBA'").fetchall()}
    assert ti_down == {"Kristaps Porzingis": "Boston Celtics", "Tyler Herro": "Miami Heat"}


def test_nba_official_pdf_edge_cases_yesterday_skip_tomorrow_link_snapshot_replace_b2b_dst_and_surgery_parity(
    tmp_path: Path, monkeypatch
) -> None:
    """
    Regression suite for NBA-1 review fixes:
      1. Past-day completed PDF games (`game_date < today_et`) are never selected as authoritative today
         and never block ESPN fallback (while already-started today games remain displayed post-tipoff).
      2. Tomorrow evening games (`>= 7:00 PM ET`, UTC date = `today_et + 2`) match `games` in
         `_upsert_nba_injury_snapshots` so `game_id` & `commence_time` are populated (not NULL).
      3. Pre-tipoff authoritative PDF replaces earlier stale `espn`/v1 rows in `nba_injury_snapshots`
         (dropped players, ESPN-vs-PDF spelling variants, and 0-injury healthy submissions), while
         remaining 100% frozen once `commence_time <= ref_now`.
      4. B2B team with `NOT YET SUBMITTED` on tonight's already-started game retains `team_game_commence_utc`
         so tomorrow's upcoming submitted game is selected instead of tonight's started game.
      5. DST fall-back (`2026-11-01 01:30 AM EST`, fold=1) reverse-probes in true 15-min UTC steps.
      6. `_join_pdf_tokens` preserves `" - "` across page-wrapped reasons, `_parse_game_commence_utc` honors
         explicit `AM`/`PM`, and duplicate player entries in one PDF are deduplicated.
      7. `estimate_nba_injury_impact(..., is_official_pdf=True)` ignores ESPN `_NBA_ONGOING_ABSENCE_TOKENS`
         (e.g. `"Surgery"` in official PDF reasons) in both early-season `<10` GP and gamelog-fallback paths.
    """
    import ingestors.injuries as inj_mod
    from ingestors.injuries import (
        _compute_nba_gmsc_off_def,
        estimate_nba_injury_impact,
        ingest_injuries,
    )
    from ingestors.nba_injury_pdf import (
        _join_pdf_tokens,
        _parse_game_commence_utc,
        fetch_latest_nba_injury_pdf_before,
        parse_nba_injury_pdf,
        select_upcoming_team_entries,
        split_nba_injury_reason,
    )

    # 1. Parser token join & explicit AM/PM game time
    assert _join_pdf_tokens(["Injury/Illness -", "Right Knee; Soreness"]) == "Injury/Illness - Right Knee; Soreness"
    assert split_nba_injury_reason(_join_pdf_tokens(["Injury/Illness -", "Right Knee; Soreness"])) == (
        "Injury/Illness",
        "Right Knee; Soreness",
    )
    assert _join_pdf_tokens(["Two-", "Way"]) == "Two-Way"
    assert _parse_game_commence_utc("2026-01-15", "09:00 AM (ET)") == datetime(2026, 1, 15, 14, 0, tzinfo=timezone.utc)
    assert _parse_game_commence_utc("2026-01-15", "12:00 PM (ET)") == datetime(2026, 1, 15, 17, 0, tzinfo=timezone.utc)
    assert _parse_game_commence_utc("2026-01-15", "07:00 (ET)") == datetime(2026, 1, 16, 0, 0, tzinfo=timezone.utc)

    # 2. Surgery reason parity in estimate_nba_injury_impact(..., is_official_pdf=True)
    early_usage = {"starplayer": {"min": 32.0, "pts": 20.0, "gp": 5.0, "gmsc": 15.0, "team": "Boston Celtics"}}
    assert estimate_nba_injury_impact(
        "Star Player",
        "Out",
        early_usage,
        is_recent=True,
        short_comment="Injury/Illness - Left Knee Surgery",
        report_age_days=0.0,
        league_games_played=8.0,
        team_games_played=8.0,
        is_official_pdf=True,
    ) == estimate_nba_injury_impact(
        "Star Player",
        "Out",
        early_usage,
        is_recent=True,
        short_comment="",
        report_age_days=0.0,
        league_games_played=8.0,
        team_games_played=8.0,
        is_official_pdf=True,
    )
    mid_usage = {"starplayer": {"min": 32.0, "pts": 20.0, "gp": 14.0, "gmsc": 15.0, "team": "Boston Celtics"}}
    assert estimate_nba_injury_impact(
        "Star Player",
        "Out",
        mid_usage,
        is_recent=True,
        short_comment="Injury/Illness - Left Knee Surgery",
        report_age_days=0.0,
        league_games_played=20.0,
        team_games_played=20.0,
        l10_played=None,
        l10_games=None,
        is_official_pdf=True,
    ) == estimate_nba_injury_impact(
        "Star Player",
        "Out",
        mid_usage,
        is_recent=True,
        short_comment="",
        report_age_days=0.0,
        league_games_played=20.0,
        team_games_played=20.0,
        l10_played=None,
        l10_games=None,
        is_official_pdf=True,
    )

    # 3. Past-day completed game is NOT selected as authoritative today; B2B NYS on started game selects tomorrow
    pdf_yday_and_b2b = _make_synthetic_nba_gembox_pdf(
        "12/06/26 08:00 PM",
        [
            [
                ("Game Date", "Game Time", "Matchup", "Team", "Player Name", "Current Status", "Reason"),
                ("12/06/2026", "07:00 (ET)", "BOS@MIA", "Boston Celtics", "", "", "NOT YET SUBMITTED"),
                ("", "", "", "Miami Heat", "Herro, Tyler", "Out", "Rest"),
                ("12/07/2026", "07:30 (ET)", "BOS@NYK", "Boston Celtics", "Porzingis, Kristaps", "Out", "Injury/Illness - Knee"),
                ("", "", "", "", "Porzingis, Kristaps", "Out", "Injury/Illness - Knee"),  # duplicate row dedup check
            ]
        ],
    )
    rep_b2b = parse_nba_injury_pdf(pdf_yday_and_b2b)
    assert ("2026-12-06", "Boston Celtics") in rep_b2b.team_game_commence_utc
    # At 8:05 PM ET Dec 6 (tonight's 7 PM game started): BOS picks tomorrow's submitted game; MIA keeps today's started game
    sel_dec6, sub_dec6, nys_dec6 = select_upcoming_team_entries(
        rep_b2b, datetime(2026, 12, 7, 1, 5, tzinfo=timezone.utc)
    )
    assert "Boston Celtics" in sub_dec6 and "Boston Celtics" not in nys_dec6
    assert len(sel_dec6["Boston Celtics"]) == 1  # deduplicated
    assert sel_dec6["Boston Celtics"][0].game_date == "2026-12-07"
    assert "Miami Heat" in sub_dec6  # today's already-started game kept for post-tipoff display

    # Next morning (10:00 AM ET Dec 7): MIA's Dec 6 game is YESTERDAY -> MUST NOT be selected!
    sel_dec7, sub_dec7, _nys_dec7 = select_upcoming_team_entries(
        rep_b2b, datetime(2026, 12, 7, 15, 0, tzinfo=timezone.utc)
    )
    assert "Miami Heat" not in sub_dec7 and "Miami Heat" not in sel_dec7
    assert "Boston Celtics" in sub_dec7

    # 4. DST fall-back reverse probe steps in true 15-min UTC increments (never jumps 75 min)
    probed_urls: list[str] = []

    class _403Resp:
        status_code = 403
        content = b""
        text = ""

    def _capture_get(url: str, **kw):
        probed_urls.append(url)
        return _403Resp()

    # 2026-11-01 06:30 UTC = 01:30 AM EST (fold=1); 6 steps back = 06:30Z, 06:15Z, 06:00Z, 05:45Z, 05:30Z, 05:15Z
    fetch_latest_nba_injury_pdf_before(
        datetime(2026, 11, 1, 6, 30, tzinfo=timezone.utc),
        http_get=_capture_get,
        max_probe_steps=6,
    )
    # First 3 steps are 01:30, 01:15, 01:00 EST (fold=1); step 4 is 01:45 EDT (fold=0) -> proves 05:45Z was NOT skipped!
    assert any("2026-11-01_01_45AM.pdf" in u for u in probed_urls[:6])

    # 5. End-to-end DB test: tomorrow 7pm ET game_id linkage + pre-tipoff authoritative snapshot replace
    #    (incl. dropped player, ESPN spelling mismatch, and 0-injury healthy team) + post-tipoff freeze!
    db_file = tmp_path / "nba_pdf_fixes.db"
    init_db(db_path=db_file)
    with db_session(db_path=db_file) as conn:
        conn.executemany(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, 'NBA', ?, ?, ?, 'scheduled')",
            [
                ("nba_bos_mia_dec6", "Miami Heat", "Boston Celtics", "2026-12-07T00:00:00+00:00"),  # Dec 6 7:00 PM ET
                ("nba_gsw_nyk_dec7", "New York Knicks", "Golden State Warriors", "2026-12-08T00:00:00+00:00"),  # Dec 7 7:00 PM ET
            ],
        )
        conn.executemany(
            """
            INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, net_metric, pace_or_tempo, rest_days, injury_flag)
            VALUES ('NBA', ?, '2026-12-06T12:00:00+00:00', 114.0, 110.0, 4.0, 100.0, 1, 0)
            """,
            [("Boston Celtics",), ("Miami Heat",), ("Golden State Warriors",), ("New York Knicks",)],
        )

    kp_off, kp_def = _compute_nba_gmsc_off_def(20.0, 7.0, 14.0, 4.0, 5.0, 7.0, 0.8, 2.0, 1.8, 2.5, 1.5)
    usage = {
        "alhorford": {"min": 28.0, "pts": 10.0, "gp": 18.0, "gmsc": 9.0, "gmsc_off": 6.0, "gmsc_def": 3.0, "team": "Boston Celtics"},
        "pjwashington": {"min": 31.0, "pts": 14.0, "gp": 19.0, "gmsc": 11.0, "gmsc_off": 8.0, "gmsc_def": 3.0, "team": "Boston Celtics"},
        "kristapsporzingis": {"min": 30.0, "pts": 20.0, "gp": 18.0, "gmsc": kp_off + kp_def, "gmsc_off": kp_off, "gmsc_def": kp_def, "team": "Boston Celtics"},
        "stephencurry": {"min": 33.0, "pts": 25.0, "gp": 19.0, "gmsc": 19.0, "gmsc_off": 16.0, "gmsc_def": 3.0, "team": "Golden State Warriors"},
        "bosiron": {"min": 30.0, "pts": 12.0, "gp": 20.0, "gmsc": 10.0, "team": "Boston Celtics"},
        "gswiron": {"min": 30.0, "pts": 12.0, "gp": 20.0, "gmsc": 10.0, "team": "Golden State Warriors"},
    }

    class _Resp:
        def __init__(self, status_code: int, content: bytes = b"", payload: dict | None = None):
            self.status_code = status_code
            self.content = content
            self._payload = payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> dict:
            assert self._payload is not None
            return self._payload

    # Step A (1:00 PM ET Dec 6): No PDF yet -> ESPN writes Al Horford + "P.J. Washington" for BOS
    espn_step_a = {
        "injuries": [
            {
                "displayName": "Boston Celtics",
                "injuries": [
                    {
                        "status": "Out",
                        "date": "2026-12-06T17:00Z",
                        "shortComment": "Horford is out.",
                        "details": {"type": "Rest"},
                        "athlete": {"displayName": "Al Horford", "position": {"abbreviation": "C"}},
                    },
                    {
                        "status": "Out",
                        "date": "2026-12-06T17:00Z",
                        "shortComment": "Washington is out.",
                        "details": {"type": "Knee"},
                        "athlete": {"displayName": "P.J. Washington", "position": {"abbreviation": "F"}},
                    },
                ],
            }
        ]
    }
    monkeypatch.setattr(inj_mod, "_fetch_nba_player_usage", lambda: usage)
    monkeypatch.setattr(inj_mod, "_prefetch_nba_l10_presence", lambda *a, **kw: {})
    monkeypatch.setattr(
        inj_mod.cffi_requests,
        "get",
        lambda url, **kw: _Resp(200, payload=espn_step_a) if "site.api.espn.com" in url else _Resp(403),
    )
    ingest_injuries(sport="NBA", db_path=db_file, now=datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc))

    # Step B (5:05 PM ET Dec 6, pre-tipoff): Official PDF arrives with:
    #   - BOS: Porzingis Out + "Washington, PJ" Available (Horford dropped completely; spelling differs from ESPN!)
    #   - GSW: Curry Questionable for TOMORROW Dec 7 7:00 PM ET (UTC Dec 8 00:00Z!)
    pdf_step_b = _make_synthetic_nba_gembox_pdf(
        "12/06/26 05:00 PM",
        [
            [
                ("Game Date", "Game Time", "Matchup", "Team", "Player Name", "Current Status", "Reason"),
                ("12/06/2026", "07:00 (ET)", "BOS@MIA", "Boston Celtics", "Porzingis, Kristaps", "Out", "Injury/Illness - Knee"),
                ("", "", "", "", "Washington, PJ", "Available", "Injury/Illness - Knee"),
                ("12/07/2026", "07:00 (ET)", "GSW@NYK", "Golden State Warriors", "Curry, Stephen", "Questionable", "Injury/Illness - Ankle"),
            ]
        ],
    )
    monkeypatch.setattr(
        inj_mod.cffi_requests,
        "get",
        lambda url, **kw: (
            _Resp(200, content=pdf_step_b)
            if ("ak-static.cms.nba.com" in url and "05_00PM" in url)
            else (_Resp(200, payload=espn_step_a) if "site.api.espn.com" in url else _Resp(403))
        ),
    )
    ingest_injuries(sport="NBA", db_path=db_file, now=datetime(2026, 12, 6, 22, 5, tzinfo=timezone.utc))

    with db_session(db_path=db_file, read_only=True) as conn:
        bos_snaps = {
            r["player_name"]: dict(r)
            for r in conn.execute(
                "SELECT * FROM nba_injury_snapshots WHERE snapshot_date_et='2026-12-06' AND team='Boston Celtics' AND source='nba_pdf'"
            ).fetchall()
        }
        bos_espn_snaps = {
            r["player_name"]: dict(r)
            for r in conn.execute(
                "SELECT * FROM nba_injury_snapshots WHERE snapshot_date_et='2026-12-06' AND team='Boston Celtics' AND source='espn'"
            ).fetchall()
        }
        bos_team_log = {
            r["source"]: dict(r)
            for r in conn.execute(
                "SELECT * FROM nba_injury_team_log WHERE game_id='nba_bos_mia_dec6' AND team='Boston Celtics' ORDER BY captured_at"
            ).fetchall()
        }
        gsw_snaps = {
            r["player_name"]: dict(r)
            for r in conn.execute(
                "SELECT * FROM nba_injury_snapshots WHERE snapshot_date_et='2026-12-07' AND team='Golden State Warriors'"
            ).fetchall()
        }

    # Official PDF snapshot for BOS is authoritative (dropped player / spelling differences never leak into PDF rows)...
    assert set(bos_snaps) == {"Kristaps Porzingis", "PJ Washington"}
    assert bos_snaps["Kristaps Porzingis"]["source"] == "nba_pdf"
    assert bos_snaps["PJ Washington"]["status"] == "Available"
    # ...while ESPN's own view of the same team/day is kept IN PARALLEL (source in the UNIQUE key) for forward PDF vs ESPN
    assert set(bos_espn_snaps) == {"Al Horford", "P.J. Washington"}
    assert all(r["source"] == "espn" for r in bos_espn_snaps.values())
    # Team-impact change log carries both sources for BOS's next game (PDF: Porzingis Out; ESPN: Horford rest + Washington)
    assert set(bos_team_log) == {"espn", "nba_pdf"}
    assert bos_team_log["nba_pdf"]["n_players"] == 1 and bos_team_log["nba_pdf"]["impact_points"] > 0.0
    assert bos_team_log["nba_pdf"]["report_time"] is not None
    assert bos_team_log["espn"]["n_players"] == 2
    # Tomorrow 7:00 PM ET game properly linked (game_id & commence_time populated!)
    assert gsw_snaps["Stephen Curry"]["game_id"] == "nba_gsw_nyk_dec7"
    assert gsw_snaps["Stephen Curry"]["commence_time"] == "2026-12-08T00:00:00+00:00"

    # Step C (7:35 PM ET Dec 6, 35 min AFTER BOS@MIA tipoff!): New PDF arrives with BOS 0 injuries;
    # pre-tipoff BOS snapshot MUST stay 100% frozen (NOT deleted and NOT overwritten)!
    pdf_step_c_posttip = _make_synthetic_nba_gembox_pdf(
        "12/06/26 07:30 PM",
        [
            [
                ("Game Date", "Game Time", "Matchup", "Team", "Player Name", "Current Status", "Reason"),
                ("12/06/2026", "07:00 (ET)", "BOS@MIA", "Miami Heat", "Herro, Tyler", "Out", "Injury/Illness - Foot"),
            ]
        ],
    )
    monkeypatch.setattr(
        inj_mod.cffi_requests,
        "get",
        lambda url, **kw: (
            _Resp(200, content=pdf_step_c_posttip)
            if ("ak-static.cms.nba.com" in url and "07_30PM" in url)
            else _Resp(403)
        ),
    )
    ingest_injuries(sport="NBA", db_path=db_file, now=datetime(2026, 12, 7, 0, 35, tzinfo=timezone.utc))

    with db_session(db_path=db_file, read_only=True) as conn:
        bos_snaps_after = {
            r["player_name"]: dict(r)
            for r in conn.execute(
                "SELECT * FROM nba_injury_snapshots WHERE snapshot_date_et='2026-12-06' AND team='Boston Celtics' AND source='nba_pdf'"
            ).fetchall()
        }
    assert bos_snaps_after == bos_snaps  # 100% frozen post-tipoff!

    # Step D (5:35 PM ET Dec 6, PRE-tipoff for GSW Dec 7 game): GSW submits 0 injuries (only NYK row in GSW@NYK) ->
    # pre-tipoff GSW snapshot for Dec 7 is cleanly cleared!
    pdf_step_d_healthy = _make_synthetic_nba_gembox_pdf(
        "12/06/26 05:30 PM",
        [
            [
                ("Game Date", "Game Time", "Matchup", "Team", "Player Name", "Current Status", "Reason"),
                ("12/07/2026", "07:00 (ET)", "GSW@NYK", "New York Knicks", "Brunson, Jalen", "Questionable", "Injury/Illness - Ankle"),
            ]
        ],
    )
    monkeypatch.setattr(
        inj_mod.cffi_requests,
        "get",
        lambda url, **kw: (
            _Resp(200, content=pdf_step_d_healthy)
            if ("ak-static.cms.nba.com" in url and "05_30PM" in url)
            else _Resp(403)
        ),
    )
    ingest_injuries(sport="NBA", db_path=db_file, now=datetime(2026, 12, 6, 22, 35, tzinfo=timezone.utc))
    with db_session(db_path=db_file, read_only=True) as conn:
        gsw_after_healthy = conn.execute(
            "SELECT * FROM nba_injury_snapshots WHERE snapshot_date_et='2026-12-07' AND team='Golden State Warriors'"
        ).fetchall()
    assert gsw_after_healthy == []






def test_nba_pdf_cdn_probe_budget_circuit_breaker_and_parity_gate() -> None:
    """NBA-1 safeguards: ~20 s total CDN probe budget, circuit breaker + cooldown on transport failures, 403/404 are
    not failures, and the live CDN parity gate FAILS (never passes vacuously) when 0 rows were checked."""
    import ingestors.nba_injury_pdf as pdf_mod
    from scripts.eval_nba_official_pdf_oos import cdn_parity_gate_passes

    cutoff = datetime(2026, 12, 7, 22, 10, tzinfo=timezone.utc)
    clock = {"t": 1000.0}

    def _now() -> float:
        return clock["t"]

    class _R:
        def __init__(self, code: int):
            self.status_code, self.content, self.text = code, b"", ""

    # 1) CDN hangs: every request times out -> breaker trips after 3 requests, total time <= budget, cooldown opens
    calls: list[float] = []

    def _hang(url: str, **kw):
        calls.append(kw["timeout"])
        clock["t"] += kw["timeout"]
        raise TimeoutError("simulated CDN hang")

    pdf_mod.reset_nba_pdf_circuit_breaker()
    t0 = clock["t"]
    assert pdf_mod.fetch_latest_nba_injury_pdf_before(cutoff, http_get=_hang, clock=_now) is None
    assert len(calls) == pdf_mod.NBA_PDF_BREAKER_FAILURES == 3
    assert clock["t"] - t0 <= pdf_mod.NBA_PDF_PROBE_BUDGET_S + 1e-9
    assert pdf_mod.nba_pdf_circuit_breaker_open(clock=_now)
    calls.clear()
    assert pdf_mod.fetch_latest_nba_injury_pdf_before(cutoff, http_get=_hang, clock=_now) is None
    assert calls == []  # skipped instantly while the breaker is open (ESPN fallback)
    clock["t"] += pdf_mod.NBA_PDF_BREAKER_COOLDOWN_S + 1.0
    assert not pdf_mod.nba_pdf_circuit_breaker_open(clock=_now)

    # 2) Slow but alive CDN (404 after 3 s each): never trips the breaker, stops at the ~20 s budget, timeouts clipped
    pdf_mod.reset_nba_pdf_circuit_breaker()
    timeouts: list[float] = []

    def _slow_404(url: str, **kw):
        timeouts.append(kw["timeout"])
        clock["t"] += min(3.0, kw["timeout"])
        return _R(404)

    t0 = clock["t"]
    assert pdf_mod.fetch_latest_nba_injury_pdf_before(cutoff, http_get=_slow_404, clock=_now) is None
    assert clock["t"] - t0 <= pdf_mod.NBA_PDF_PROBE_BUDGET_S + 1e-9
    assert 5 <= len(timeouts) <= 8
    assert all(t <= 8.0 for t in timeouts) and timeouts[-1] < 8.0  # last request clipped to the remaining budget
    assert not pdf_mod.nba_pdf_circuit_breaker_open(clock=_now)

    # 3) Fast 403 (CDN answer for unpublished slots / blocked IP): not a breaker failure, bounded and quick
    n403 = {"n": 0}

    def _fast_403(url: str, **kw):
        n403["n"] += 1
        clock["t"] += 0.1
        return _R(403)

    assert pdf_mod.fetch_latest_nba_injury_pdf_before(cutoff, http_get=_fast_403, clock=_now) is None
    assert n403["n"] > pdf_mod.NBA_PDF_BREAKER_FAILURES
    assert not pdf_mod.nba_pdf_circuit_breaker_open(clock=_now)

    # 4) HTTP 5xx / 429 count as failures; a success in between resets the consecutive count
    seq = iter([503, 404, 503, 503, 429])

    def _mixed(url: str, **kw):
        clock["t"] += 0.1
        return _R(next(seq, 404))

    assert pdf_mod.fetch_latest_nba_injury_pdf_before(cutoff, http_get=_mixed, clock=_now, use_circuit_breaker=False) is None
    assert not pdf_mod.nba_pdf_circuit_breaker_open(clock=_now)  # use_circuit_breaker=False never opens the cooldown
    pdf_mod.reset_nba_pdf_circuit_breaker()

    # 5) Live CDN parity gate: 0 rows checked (blocked / offline) FAILS; real rows with 0 missing pass
    assert cdn_parity_gate_passes({"total_parquet_rows_checked": 0, "total_missing_rows": 0}) is False
    assert cdn_parity_gate_passes({"total_missing_rows": 0}) is False
    assert cdn_parity_gate_passes({"total_parquet_rows_checked": 189, "total_missing_rows": 0}) is True
    assert cdn_parity_gate_passes({"total_parquet_rows_checked": 189, "total_missing_rows": 1}) is False


def test_nba_injury_snapshots_source_key_migration_and_team_log(tmp_path: Path) -> None:
    """ESPN and official-PDF snapshots coexist (source in the UNIQUE key, legacy tables rebuilt with rows kept), and
    nba_injury_team_log appends only on change, pre-tipoff, PDF for submitted teams and ESPN for every team."""
    import ingestors.injuries as inj_mod
    from db.database import NBA_INJURY_SNAPSHOTS_UNIQUE

    db_file = tmp_path / "nba_src.db"
    init_db(db_path=db_file)
    with db_session(db_path=db_file) as conn:
        conn.execute("DROP TABLE nba_injury_snapshots;")
        conn.execute(
            """
            CREATE TABLE nba_injury_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT, snapshot_date_et TEXT NOT NULL, captured_at TEXT NOT NULL,
                team TEXT NOT NULL, player_name TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'espn', status TEXT NOT NULL,
                impact_points REAL NOT NULL DEFAULT 0.0, model_version TEXT NOT NULL,
                UNIQUE(snapshot_date_et, team, player_name)
            )
            """
        )
        conn.execute(
            "INSERT INTO nba_injury_snapshots (snapshot_date_et, captured_at, team, player_name, status, impact_points, model_version) "
            "VALUES ('2026-12-06', '2026-12-06T18:00:00+00:00', 'Boston Celtics', 'Al Horford', 'Out', 0.8, 'v4')"
        )
    init_db(db_path=db_file)
    init_db(db_path=db_file)  # idempotent
    with db_session(db_path=db_file) as conn:
        ddl = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='nba_injury_snapshots'").fetchone()[0]
        assert NBA_INJURY_SNAPSHOTS_UNIQUE.replace(" ", "") in ddl.replace(" ", "").replace("\n", "")
        kept = conn.execute("SELECT id, source, impact_points FROM nba_injury_snapshots").fetchall()
        assert [tuple(r) for r in kept] == [(1, "espn", 0.8)]
        conn.execute(
            "INSERT INTO nba_injury_snapshots (snapshot_date_et, captured_at, team, player_name, source, status, impact_points, model_version) "
            "VALUES ('2026-12-06', '2026-12-06T22:00:00+00:00', 'Boston Celtics', 'Al Horford', 'nba_pdf', 'Available', 0.0, 'v5')"
        )
        assert conn.execute("SELECT COUNT(*) FROM nba_injury_snapshots").fetchone()[0] == 2
        idx = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='nba_injury_snapshots'")}
        assert {"idx_nba_injury_snapshots_date_team", "idx_nba_injury_snapshots_game"} <= idx

        conn.executemany(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, 'NBA', ?, ?, ?, 'scheduled')",
            [
                ("g_today", "Miami Heat", "Boston Celtics", "2026-12-07T00:00:00+00:00"),
                ("g_tmrw", "Boston Celtics", "New York Knicks", "2026-12-08T00:30:00+00:00"),
                ("g_started", "Chicago Bulls", "Toronto Raptors", "2026-12-06T21:00:00+00:00"),
            ],
        )
        now = datetime(2026, 12, 6, 22, 0, tzinfo=timezone.utc)
        sources = {
            "nba_pdf": {"Boston Celtics": (1.2, 1)},  # only the submitted team
            "espn": {"Boston Celtics": (0.9, 2), "Chicago Bulls": (2.0, 1)},  # Miami/NYK absent from ESPN feed -> 0.0
        }
        n1 = inj_mod._log_nba_injury_team_impacts(conn, sources, now, {"nba_pdf": "2026-12-06T21:45:00+00:00"})
        rows = {(r["game_id"], r["team"], r["source"]): dict(r) for r in conn.execute("SELECT * FROM nba_injury_team_log")}
        # BOS next game = g_today (earliest upcoming), Chicago's game already tipped -> never logged
        assert ("g_today", "Boston Celtics", "nba_pdf") in rows and ("g_tmrw", "Boston Celtics", "nba_pdf") not in rows
        assert rows[("g_today", "Boston Celtics", "nba_pdf")]["report_time"] == "2026-12-06T21:45:00+00:00"
        assert rows[("g_today", "Miami Heat", "espn")]["impact_points"] == 0.0
        assert ("g_today", "Miami Heat", "nba_pdf") not in rows
        assert not any(k[1] == "Chicago Bulls" for k in rows)
        assert rows[("g_today", "Boston Celtics", "espn")]["model_version"] == inj_mod.NBA_INJURY_MODEL_VERSION
        assert n1 == len(rows) == 4  # BOS pdf, BOS espn, MIA espn, NYK espn (g_tmrw)
        # Unchanged state -> nothing appended; a changed ESPN impact -> exactly one new row
        assert inj_mod._log_nba_injury_team_impacts(conn, sources, now.replace(minute=20)) == 0
        sources["espn"]["Boston Celtics"] = (1.4, 3)
        assert inj_mod._log_nba_injury_team_impacts(conn, sources, now.replace(minute=40)) == 1
        assert conn.execute(
            "SELECT COUNT(*) FROM nba_injury_team_log WHERE game_id='g_today' AND team='Boston Celtics' AND source='espn'"
        ).fetchone()[0] == 2


def test_nba_injury_source_forward_eval(tmp_path: Path) -> None:
    """scripts/eval_nba_injury_source_forward.py rebuilds each source's fair spread from the production base and the
    team-impact log with no lookahead (entry = first time both sources are logged), MAE vs close and CLV at entry."""
    import json as _json

    import pytest

    import scripts.eval_nba_injury_source_forward as fwd

    db_file = tmp_path / "fwd.db"
    init_db(db_path=db_file)
    tip = datetime(2026, 12, 7, 0, 0, tzinfo=timezone.utc)
    with db_session(db_path=db_file) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) "
            "VALUES ('g1', 'NBA', 'Miami Heat', 'Boston Celtics', ?, 'final')",
            (tip.isoformat(),),
        )
        # Production used ESPN-like impacts home 1.0 / away 0.0 -> base (injury-free) = -3.0 + (0 - 1.0) = -4.0
        raw = {"raw_fair_spread": -3.0, "home_injury_impact": 1.0, "away_injury_impact": 0.0}
        conn.execute(
            """
            INSERT INTO model_predictions_log (game_id, sport, market, timestamp, verdict, recommended_side, side_key,
                fair_line, market_line, stat_edge, cover_prob_pct, implied_prob_pct, side_odds, ev_pct, bookmaker, raw_inputs_json)
            VALUES ('g1', 'NBA', 'spreads', ?, 'SKIP', 'home', 'home', -3.0, -1.0, 2.0, 55.0, 52.4, -110, 1.0, 'consensus', ?)
            """,
            ((tip.replace(hour=0) - timedelta(minutes=30)).isoformat(), _json.dumps(raw)),
        )
        log = [
            # entry state (16:00 UTC): PDF says Miami's star is OUT (2.5); ESPN still 0.0
            ("Miami Heat", "nba_pdf", "2026-12-06T16:00:00+00:00", 2.5),
            ("Boston Celtics", "nba_pdf", "2026-12-06T16:00:00+00:00", 0.0),
            ("Miami Heat", "espn", "2026-12-06T16:00:00+00:00", 0.0),
            ("Boston Celtics", "espn", "2026-12-06T16:00:00+00:00", 0.0),
            # ESPN catches up later; a post-tipoff row must never be used
            ("Miami Heat", "espn", "2026-12-06T22:00:00+00:00", 2.5),
            ("Miami Heat", "espn", "2026-12-07T01:00:00+00:00", 9.0),
        ]
        conn.executemany(
            "INSERT INTO nba_injury_team_log (game_id, team, source, captured_at, impact_points) VALUES ('g1', ?, ?, ?, ?)",
            log,
        )
        conn.executemany(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds) "
            "VALUES ('g1', ?, ?, 'spreads', ?, -110, ?, -110)",
            [
                ("2026-12-06T12:00:00+00:00", "draftkings", -4.0, 4.0),
                ("2026-12-06T15:30:00+00:00", "pinnacle", -4.5, 4.5),  # entry line (pinnacle priority)
                ("2026-12-06T23:50:00+00:00", "pinnacle", -1.5, 1.5),  # close
                ("2026-12-06T23:55:00+00:00", "draftkings", -9.0, 9.0),  # lower priority book never wins
            ],
        )

    games = fwd.load_games(db_file, now=datetime(2026, 12, 8, tzinfo=timezone.utc))
    assert len(games) == 1 and games[0]["base"] == pytest.approx(-4.0)
    g = games[0]
    assert fwd._entry_time(g) == datetime(2026, 12, 6, 16, 0, tzinfo=timezone.utc)
    assert fwd._fair(g, "nba_pdf", fwd._entry_time(g)) == pytest.approx(-1.5)  # -4.0 - (0 - 2.5)
    assert fwd._fair(g, "espn", fwd._entry_time(g)) == pytest.approx(-4.0)
    assert fwd._fair(g, "espn", g["tip"]) == pytest.approx(-1.5)  # post-tipoff 9.0 ignored
    res = fwd.evaluate(games)
    assert res["n_games"] == 1 and res["status"] == "insufficient_sample"
    mae_entry = res["spread_mae_vs_close_entry_state"]
    assert mae_entry["pdf"] == pytest.approx(0.0) and mae_entry["espn"] == pytest.approx(2.5)
    assert mae_entry["delta_pdf_minus_espn"] == pytest.approx(-2.5) and mae_entry["n_disagree"] == 1
    assert res["spread_mae_vs_close_close_state"]["delta_pdf_minus_espn"] == pytest.approx(0.0)
    clv = res["spread_clv_at_entry"]
    # PDF fair -1.5 vs entry line -4.5 (edge 3.0 >= 2.0) -> away lean at +4.5, closes +1.5: CLV = -1.5 - (-4.5) = +3.0
    assert clv["n_pdf"] == 1 and clv["mean_clv_pdf"] == pytest.approx(3.0)
    assert clv["n_espn"] == 0 and "note" in clv
    out = fwd.run(db_file, out_path=tmp_path / "fwd.json", now=datetime(2026, 12, 8, tzinfo=timezone.utc))
    assert _json.loads((tmp_path / "fwd.json").read_text())["n_games"] == out["n_games"] == 1


def test_selection_bias_kpis_use_all_games_not_only_signals(tmp_path: Path) -> None:
    """#6: clv.json exports per-league MAE vs close over ALL logged games, compression and CLV~edge slopes, dog/over %."""
    from fastapi.testclient import TestClient

    from api.server import create_app
    from validation.clv_tracker import selection_bias_kpis

    db_file = tmp_path / "selection_bias.db"
    init_db(db_path=db_file)
    c = datetime(2026, 12, 4, 0, 0, tzinfo=timezone.utc)
    t_pred = (c - timedelta(hours=2)).isoformat()
    closes = [-10.0, -8.0, -6.0, -4.0, -2.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, -12.0]
    with db_session(db_path=db_file) as conn:
        for i, close in enumerate(closes):
            gid = f"nba_{i}"
            conn.execute(
                "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, home_score, away_score) "
                "VALUES (?, 'NBA', ?, ?, ?, 'final', 100, 90)",
                (gid, f"Home {i}", f"Away {i}", c.isoformat()),
            )
            fair = 0.8 * close  # compressed fair: close - fair = 0.2 * close -> slope exactly 0.2
            edge = abs(close) / 2.0
            conn.execute(
                """
                INSERT INTO model_predictions_log (
                    game_id, sport, market, timestamp, verdict, recommended_side, side_key, fair_line, market_line,
                    stat_edge, cover_prob_pct, implied_prob_pct, side_odds, ev_pct, bookmaker, closing_line, clv_points
                ) VALUES (?, 'NBA', 'spreads', ?, 'SKIP', 'x', 'home', ?, ?, ?, 50.0, 52.4, -110.0, 0.0, 'consensus', ?, ?)
                """,
                (gid, t_pred, fair, close, edge, close, 0.5 * edge),
            )
        # Post-tipoff prediction must be ignored
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, home_score, away_score) "
            "VALUES ('nba_late', 'NBA', 'H', 'A', ?, 'final', 1, 0)",
            (c.isoformat(),),
        )
        conn.execute(
            """
            INSERT INTO model_predictions_log (
                game_id, sport, market, timestamp, verdict, recommended_side, side_key, fair_line, market_line,
                stat_edge, cover_prob_pct, implied_prob_pct, side_odds, ev_pct, bookmaker, closing_line, clv_points
            ) VALUES ('nba_late', 'NBA', 'spreads', ?, 'SKIP', 'x', 'home', 50.0, 0.0, 1.0, 50.0, 52.4, -110.0, 0.0,
                      'consensus', 0.0, 9.0)
            """,
            ((c + timedelta(hours=1)).isoformat(),),
        )
        sig_sql = """
            INSERT INTO signals_log (
                game_id, timestamp, fair_line, market_line_at_signal, stat_edge, rlm_detected, sharp_money_detected,
                recommended_side, stake_units, tier, bookmaker, injury_shock_blocked, market,
                side_odds, opp_odds, closing_line, clv_points, clv_method
            ) VALUES (?, ?, ?, ?, ?, 0, 0, ?, 1.0, 2, 'consensus', 0, 'spreads', -110.0, -110.0, ?, ?, 'line')
        """
        conn.executemany(
            sig_sql,
            [
                ("nba_0", t_pred, -6.0, 10.0, 4.0, "Away 0 +10.0", 9.5, 0.5),
                ("nba_1", t_pred, 5.0, 8.0, 3.0, "Away 1 +8.0", 7.0, 1.0),
                ("nba_6", t_pred, 2.0, -4.0, 2.0, "Home 6 -4.0", -4.0, 0.0),
            ],
        )

    with db_session(db_path=db_file, read_only=True) as conn:
        kp = selection_bias_kpis(conn, "spreads", [])
    nba = kp["NBA"]
    assert nba["all_games_count"] == 12  # post-tipoff row excluded
    assert nba["all_games_mae_vs_closing"] == round(sum(0.2 * abs(x) for x in closes) / 12, 2)
    assert nba["compression_slope"]["slope"] == 0.2 and nba["compression_slope"]["n"] == 12
    # Retired: the logged line is overwritten until ~9 min before tipoff, so its CLV is ~0 whatever the edge
    assert all("clv_edge_slope_all" not in kp[sp] for sp in ("NFL", "NBA", "NHL"))
    assert nba["clv_edge_slope_signals"]["slope"] is None  # no signals passed
    assert kp["NFL"]["all_games_count"] == 0 and kp["NFL"]["all_games_mae_vs_closing"] is None

    clv_api = TestClient(create_app(db_path=db_file)).get("/api/validation/clv?market=spreads").json()
    sb = clv_api["selection_bias"]["NBA"]
    assert "clv_edge_slope_all" not in sb and "clv_edge_slope_signals" in sb
    assert sb["signals_count"] == 3 and sb["dog_or_over_label"] == "dog"
    assert sb["dog_or_over_pct"] == round(200.0 / 3.0, 1)
    assert sb["all_games_mae_vs_closing"] == nba["all_games_mae_vs_closing"]
    # Signal-only MAE (existing KPI) stays as it was and differs from the all-games MAE
    assert clv_api["by_sport"]["NBA"]["mae_vs_closing"] == round((15.5 + 2.0 + 6.0) / 3.0, 2)
    assert clv_api["by_market"]["totals"]["selection_bias"]["NBA"]["dog_or_over_label"] == "over"


def test_push_bundle_to_worker_skips_unchanged_json_and_always_writes_meta_and_db(tmp_path, monkeypatch):
    """KV write budget: unchanged JSON snapshots are not re-PUT; meta.json and the DB are always written;
    a failed PUT is never cached as pushed; the cache expires every KV_FULL_PUSH_INTERVAL_SEC."""
    import sqlite3 as _sqlite3

    import pytest

    import scripts.export_static as exp_mod

    db_file = tmp_path / "kv.db"
    conn = _sqlite3.connect(db_file)
    conn.execute("CREATE TABLE t (x INTEGER)")
    conn.commit()
    conn.close()

    puts: list[str] = []
    fail_paths: set[str] = set()

    class _Resp:
        def __init__(self, path: str) -> None:
            self.path = path

        def raise_for_status(self) -> None:
            if self.path in fail_paths:
                raise RuntimeError(f"HTTP 500 for {self.path}")

    class _Client:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc) -> bool:
            return False

        def put(self, url: str, headers=None, content=None):
            path = url.split("workers.dev", 1)[1]
            puts.append(path)
            return _Resp(path)

    clock = {"t": 1_000.0}
    monkeypatch.setattr(exp_mod.httpx, "Client", _Client)
    monkeypatch.setattr(exp_mod.time, "monotonic", lambda: clock["t"])
    exp_mod.reset_kv_push_cache()

    url = "https://x.workers.dev"
    files = {
        "spreads.json": {"signals": [1]},
        "clv.json": {"overall": 1},
        "meta.json": {"exported_at": "a"},
    }

    # 1. First push after process start writes everything (DB first, then the JSON, meta.json always last).
    assert exp_mod.push_bundle_to_worker(db_file, files, url, "s") is True
    assert puts == ["/internal/db", "/internal/kv/spreads.json", "/internal/kv/clv.json", "/internal/kv/meta.json"]

    # 2. Same content 20 min later: only meta.json + DB are written.
    puts.clear()
    clock["t"] += 1_200
    files["meta.json"] = {"exported_at": "b"}
    exp_mod.push_bundle_to_worker(db_file, files, url, "s")
    assert puts == ["/internal/db", "/internal/kv/meta.json"]

    # 3. A changed file is written again; the unchanged one stays skipped.
    puts.clear()
    clock["t"] += 1_200
    files["spreads.json"] = {"signals": [1, 2]}
    exp_mod.push_bundle_to_worker(db_file, files, url, "s")
    assert puts == ["/internal/db", "/internal/kv/spreads.json", "/internal/kv/meta.json"]

    # 4. A failed PUT is not cached: the next sync retries that file.
    puts.clear()
    clock["t"] += 1_200
    files["clv.json"] = {"overall": 2}
    fail_paths.add("/internal/kv/clv.json")
    with pytest.raises(RuntimeError):
        exp_mod.push_bundle_to_worker(db_file, files, url, "s")
    assert "/internal/kv/meta.json" not in puts  # a failed push never advertises a new exported_at
    fail_paths.clear()
    puts.clear()
    clock["t"] += 1_200
    exp_mod.push_bundle_to_worker(db_file, files, url, "s")
    assert puts == ["/internal/db", "/internal/kv/clv.json", "/internal/kv/meta.json"]

    # 5. After KV_FULL_PUSH_INTERVAL_SEC everything is written again (self-heal), then skipping resumes.
    puts.clear()
    clock["t"] += exp_mod.KV_FULL_PUSH_INTERVAL_SEC
    exp_mod.push_bundle_to_worker(db_file, files, url, "s")
    assert len(puts) == 4
    puts.clear()
    clock["t"] += 1_200
    exp_mod.push_bundle_to_worker(db_file, files, url, "s")
    assert puts == ["/internal/db", "/internal/kv/meta.json"]

    exp_mod.reset_kv_push_cache()


def test_run_kv_sync_cycle_aborts_on_restore_error_and_pushes_on_success(monkeypatch, tmp_path):
    """GitHub Actions KV sync: restore error never syncs/pushes; success restores, syncs and pushes."""
    import scripts.export_static as exp_mod

    calls: list[str] = []
    db_file = tmp_path / "sync.db"

    monkeypatch.setattr(exp_mod, "run_cloud_sync", lambda db_path=None: calls.append("sync") or {"odds_nba": 8})
    monkeypatch.setattr(
        exp_mod,
        "build_static_bundle",
        lambda db_path=None: (calls.append("bundle") or {"meta.json": {}}, {"exported_at": "t"}),
    )
    monkeypatch.setattr(
        exp_mod,
        "push_bundle_to_worker",
        lambda db, files, url, secret: calls.append(f"push:{url}:{secret}") or True,
    )

    # Missing configuration: nothing runs.
    res = exp_mod.run_kv_sync_cycle(db_file, cf_worker_url="", sync_secret="s")
    assert res == {"status": "error", "reason": "missing_cf_worker_url_or_sync_secret"}
    assert calls == []

    # Restore error: abort before sync and upload.
    monkeypatch.setattr(exp_mod, "restore_db_from_worker", lambda *a, **k: "error")
    res = exp_mod.run_kv_sync_cycle(db_file, cf_worker_url="https://w.test", sync_secret="s")
    assert res == {"status": "error", "reason": "kv_restore_failed"}
    assert calls == []

    # Restored: sync, bundle and push in order.
    monkeypatch.setattr(exp_mod, "restore_db_from_worker", lambda *a, **k: "restored")
    res = exp_mod.run_kv_sync_cycle(db_file, cf_worker_url="https://w.test", sync_secret="s")
    assert calls == ["sync", "bundle", "push:https://w.test:s"]
    assert res["status"] == "ok" and res["restored_from_kv"] is True and res["pushed_to_kv"] is True
    assert res["sync"] == {"odds_nba": 8}

    # Failed push is reported as an error (non-zero exit in the CLI).
    calls.clear()
    monkeypatch.setattr(exp_mod, "push_bundle_to_worker", lambda *a, **k: False)
    res = exp_mod.run_kv_sync_cycle(db_file, cf_worker_url="https://w.test", sync_secret="s")
    assert res["status"] == "error" and res["reason"] == "kv_push_failed"


# ---------------------------------------------------------------------------------------------------------------
# Informational unit-vs-unit matchup stats (NFL / NBA / NHL) + pure-model projected score
# ---------------------------------------------------------------------------------------------------------------


def test_matchup_league_percentiles_direction_and_ties() -> None:
    from ingestors.matchup_stats import league_percentiles

    hi = league_percentiles({"A": 1.0, "B": 2.0, "C": 3.0}, higher_is_better=True)
    assert hi == {"A": 0, "B": 50, "C": 100}
    lo = league_percentiles({"A": 1.0, "B": 2.0, "C": 3.0}, higher_is_better=False)
    assert lo == {"A": 100, "B": 50, "C": 0}
    ties = league_percentiles({"A": 1.0, "B": 1.0, "C": 3.0, "D": 4.0}, higher_is_better=True)
    assert ties["A"] == ties["B"] == 17 and ties["D"] == 100
    assert league_percentiles({}, True) == {}
    assert league_percentiles({"A": float("nan"), "B": 2.0}, True) == {"B": 50}


def test_matchup_rows_defense_percentile_rewards_low_allowed_and_team_metrics() -> None:
    from ingestors.matchup_stats import build_matchup_rows

    teams = [f"T{i}" for i in range(10)]
    off = {"epa_play": {t: 0.01 * i for i, t in enumerate(teams)}, "st_epa_pg": {t: float(i) for i, t in enumerate(teams)}}
    dfn = {"epa_play": {t: 0.01 * i for i, t in enumerate(teams)}, "st_epa_pg": {t: float(i) for i, t in enumerate(teams)}}
    rows = build_matchup_rows("NFL", off, dfn, games={"T0": 12}, updated_at="2026-12-12T00:00:00+00:00")
    by = {(r["unit"], r["metric_key"], r["team"]): r for r in rows}
    # Offense: higher EPA is better; defense: lower EPA allowed is better (100 = best of the league)
    assert by[("off", "epa_play", "T9")]["pct"] == 100 and by[("def", "epa_play", "T9")]["pct"] == 0
    assert by[("def", "epa_play", "T0")]["pct"] == 100
    # Special-teams EPA is a team metric: higher is better for both units
    assert by[("off", "st_epa_pg", "T9")]["pct"] == 100 and by[("def", "st_epa_pg", "T9")]["pct"] == 100
    assert by[("off", "epa_play", "T0")]["games"] == 12 and by[("off", "epa_play", "T1")]["games"] is None
    # Fewer than MIN_MATCHUP_TEAMS teams -> metric skipped
    assert build_matchup_rows("NFL", {"epa_play": {"A": 1.0, "B": 2.0}}, {}) == []


def _synthetic_nfl_matchup_pbp() -> "pl.DataFrame":
    import polars as pl

    teams = ["KC", "BUF", "DET", "TEN", "PHI", "DAL", "SF", "LA", "MIA", "NYJ"]
    rows: list[dict] = []
    for gi in range(5):
        home, away = teams[gi], teams[gi + 5]
        gid = f"2026_01_{away}_{home}"
        for pos, dfn, yds, epa in ((home, away, 6.0, 0.20), (away, home, 3.0, -0.10)):
            base_score = 0
            for drive in (1, 2):
                for k, (ptype, y) in enumerate((("pass", yds + 15.0), ("run", yds), ("run", -1.0))):
                    rows.append(
                        {
                            "posteam": pos, "defteam": dfn, "game_id": gid, "season_type": "REG",
                            "play_type": ptype, "epa": epa, "success": 1.0 if epa > 0 else 0.0,
                            "yards_gained": y, "qb_dropback": 1.0 if ptype == "pass" else 0.0, "qb_scramble": 0.0,
                            "pass_attempt": 1.0 if ptype == "pass" else 0.0, "sack": 0.0,
                            "interception": 1.0 if (pos == away and drive == 2 and k == 0) else 0.0,
                            "fumble_lost": 0.0, "passing_yards": y if ptype == "pass" else None,
                            "rushing_yards": y if ptype == "run" else None,
                            "third_down_converted": 1.0 if (k == 2 and pos == home) else 0.0,
                            "third_down_failed": 1.0 if (k == 2 and pos == away) else 0.0,
                            "yardline_100": 15.0 if pos == home else 18.0, "fixed_drive": drive + (0 if pos == home else 10),
                            "posteam_score": base_score,
                            "posteam_score_post": base_score + (7 if (pos == home and k == 2) else 0),
                            "penalty": 1.0 if k == 1 else 0.0, "penalty_team": pos if k == 1 else None,
                            "penalty_yards": 5.0 if k == 1 else None, "home_team": home, "away_team": away,
                            "total_home_score": 14, "total_away_score": 0,
                        }
                    )
                if pos == home:
                    base_score += 7
            rows.append(
                {"posteam": pos, "defteam": dfn, "game_id": gid, "season_type": "REG", "play_type": "punt",
                 "epa": 0.5 if pos == home else -0.5, "home_team": home, "away_team": away}
            )
    return pl.DataFrame(rows)


def test_nfl_matchup_stats_from_pbp_units_and_percentiles() -> None:
    from ingestors.matchup_stats import compute_nfl_matchup_stats

    rows = compute_nfl_matchup_stats(_synthetic_nfl_matchup_pbp())
    by = {(r["team"], r["unit"], r["metric_key"]): r for r in rows}
    kc_off = {k: v for (t, u, k), v in by.items() if t == "Kansas City Chiefs" and u == "off"}
    assert {"epa_play", "points_per_drive", "points_pg", "epa_dropback", "sack_rate", "int_rate", "epa_carry",
            "stuff_rate", "third_down_rate", "rz_td_rate", "turnovers_pg", "penalty_yards_pg", "st_epa_pg"} <= set(kc_off)
    assert abs(kc_off["epa_play"]["value"] - 0.20) < 1e-9 and kc_off["epa_play"]["pct"] >= 50
    assert kc_off["points_per_drive"]["value"] == 7.0 and kc_off["points_pg"]["value"] == 14.0
    assert kc_off["rz_td_rate"]["value"] == 1.0 and kc_off["third_down_rate"]["value"] == 1.0
    assert abs(kc_off["stuff_rate"]["value"] - 0.5) < 1e-9  # 1 of 2 designed runs for <= 0 yards
    assert kc_off["penalty_yards_pg"]["value"] == 10.0  # 2 drives x 5 yds committed on offense
    assert kc_off["st_epa_pg"]["value"] == 1.0  # +0.5 own punt, +0.5 opponent punt flipped
    assert kc_off["turnovers_pg"]["value"] == 0.0
    # The away offense (MIA) throws 1 INT per game; KC's defense allowed 0 points
    assert by[("Miami Dolphins", "off", "turnovers_pg")]["value"] == 1.0
    assert by[("Kansas City Chiefs", "def", "points_pg")]["value"] == 0.0
    assert by[("Kansas City Chiefs", "def", "points_pg")]["pct"] > by[("Miami Dolphins", "def", "points_pg")]["pct"]
    assert by[("Miami Dolphins", "off", "rz_td_rate")]["value"] == 0.0
    assert all(0 <= r["pct"] <= 100 for r in rows)


def test_nba_matchup_stats_from_espn_byteam_team_and_opponent() -> None:
    from ingestors.matchup_stats import compute_nba_matchup_stats

    off_names = ["avgPoints", "avgFieldGoalsMade", "avgFieldGoalsAttempted", "avgThreePointFieldGoalsMade",
                 "avgThreePointFieldGoalsAttempted", "avgFreeThrowsMade", "avgFreeThrowsAttempted",
                 "avgOffensiveRebounds", "avgTurnovers", "avgAssists"]
    gen_names = ["avgRebounds", "gamesPlayed"]
    teams = []
    for i, name in enumerate(["Boston Celtics", "Miami Heat", "New York Knicks", "Denver Nuggets", "Utah Jazz",
                              "Chicago Bulls", "Orlando Magic", "Detroit Pistons", "Phoenix Suns", "Dallas Mavericks"]):
        tm = [110 + i, 41, 88, 13 + i * 0.1, 36, 15, 20, 10, 13, 25]
        opp = [112 - i, 42, 89, 13, 36, 16, 21, 11, 14, 26]
        teams.append({
            "team": {"displayName": name},
            "categories": [
                {"name": "general", "totals": [44, 20]}, {"name": "general", "totals": [45, 20]},
                {"name": "offensive", "totals": [str(v) for v in tm]}, {"name": "offensive", "totals": [str(v) for v in opp]},
            ],
        })
    payload = {"categories": [{"name": "general", "names": gen_names}, {"name": "general"},
                              {"name": "offensive", "names": off_names}, {"name": "offensive"}], "teams": teams}
    rows = compute_nba_matchup_stats(payload)
    by = {(r["team"], r["unit"], r["metric_key"]): r for r in rows}
    poss = 88 - 10 + 13 + 0.44 * 20
    assert abs(by[("Boston Celtics", "off", "off_rtg")]["value"] - round(100 * 110 / poss, 4)) < 1e-3
    assert abs(by[("Boston Celtics", "off", "oreb_pct")]["value"] - round(10 / (10 + (45 - 11)), 4)) < 1e-4
    # Defense unit = opponent production vs the team: Dallas allows the fewest points -> best defensive pct
    assert by[("Dallas Mavericks", "def", "pts_pg")]["pct"] == 100
    assert by[("Dallas Mavericks", "off", "pts_pg")]["pct"] == 100
    assert by[("Boston Celtics", "off", "efg_pct")]["games"] == 20
    assert compute_nba_matchup_stats(None) == [] and compute_nba_matchup_stats({"categories": []}) == []


def test_nhl_matchup_stats_moneypuck_rows_and_pp_pk_pairing() -> None:
    from ingestors.matchup_stats import compute_nhl_matchup_stats

    mp: dict = {}
    summary: dict = {}
    names = ["Colorado Avalanche", "Dallas Stars", "Boston Bruins", "Toronto Maple Leafs", "Edmonton Oilers",
             "Florida Panthers", "Vegas Golden Knights", "New York Rangers", "Winnipeg Jets", "Utah Mammoth"]
    for i, t in enumerate(names):
        base = {"iceTime": "36000", "games_played": "10"}
        mp[t] = {
            "all": {**base, "goalsFor": str(30 + i), "goalsAgainst": str(35 - i), "xGoalsFor": "28", "xGoalsAgainst": "29",
                    "shotsOnGoalFor": "300", "shotsOnGoalAgainst": "290", "highDangerShotsFor": "40", "highDangerShotsAgainst": "41"},
            "5on5": {"iceTime": "28800", "goalsFor": "20", "goalsAgainst": "21", "xGoalsFor": "19", "xGoalsAgainst": "18",
                     "shotAttemptsFor": "450", "shotAttemptsAgainst": "440", "highDangerxGoalsFor": "6", "highDangerxGoalsAgainst": "5"},
            "5on4": {"iceTime": "3600", "xGoalsFor": str(6 + i)},
            "4on5": {"iceTime": "3600", "xGoalsAgainst": str(7 - 0.5 * i)},
        }
        summary[t] = {"gp": 10, "pp_pct": 20.0 + i, "pk_pct": 75.0 + i}
    rows = compute_nhl_matchup_stats(mp, summary)
    by = {(r["team"], r["unit"], r["metric_key"]): r for r in rows}
    assert abs(by[("Utah Mammoth", "off", "gf60")]["value"] - 3.9) < 1e-9 and by[("Utah Mammoth", "off", "gf60")]["pct"] == 100
    assert by[("Utah Mammoth", "def", "gf60")]["pct"] == 100  # fewest goals against per 60
    # Offense PP vs opposing PK: def value = opponent PP% conversion allowed (100 - PK%)
    assert abs(by[("Utah Mammoth", "def", "pp_pct")]["value"] - 0.16) < 1e-9 and by[("Utah Mammoth", "def", "pp_pct")]["pct"] == 100
    assert abs(by[("Colorado Avalanche", "off", "pp_xgf60")]["value"] - 6.0) < 1e-9
    assert abs(by[("Colorado Avalanche", "def", "pp_xgf60")]["value"] - 7.0) < 1e-9
    assert abs(by[("Colorado Avalanche", "off", "shooting_pct")]["value"] - 0.1) < 1e-9
    assert compute_nhl_matchup_stats({}, None) == []


def test_model_projected_scores_pure_model_without_market_prior() -> None:
    from engine.probability import model_projected_scores

    assert model_projected_scores(-12.29, 51.2) == (31.7, 19.5)
    assert model_projected_scores(3.0, 220.0) == (108.5, 111.5)
    assert model_projected_scores(-0.4, 6.1, decimals=2) == (3.25, 2.85)
    assert model_projected_scores(None, 45.0) == (None, None)
    assert model_projected_scores(-3.0, None) == (None, None)


def test_active_signals_expose_matchup_stats_and_pure_model_score(tmp_path: Path) -> None:
    from ingestors.matchup_stats import build_matchup_rows, replace_matchup_stats

    db_file = tmp_path / "matchup.db"
    init_db(db_path=db_file)
    now = datetime.now(timezone.utc)
    commence = (now + timedelta(hours=3)).isoformat()
    t_open = (now - timedelta(hours=8)).isoformat()
    with db_session(db_path=db_file) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) "
            "VALUES ('g_mu', 'NBA', 'Washington Wizards', 'Boston Celtics', ?, 'scheduled')",
            (commence,),
        )
        conn.execute(
            """
            INSERT INTO team_stats (sport, team, off_metric, def_metric, net_metric, pace_or_tempo, rest_days, injury_flag, updated_at)
            VALUES ('NBA', 'Washington Wizards', 111.16, 117.08, -5.96, 98.84, 1, 0, ?),
                   ('NBA', 'Boston Celtics', 113.08, 104.90, 8.14, 95.55, 1, 0, ?)
            """,
            (t_open, t_open),
        )
        conn.execute(
            """
            INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing)
            VALUES ('g_mu', ?, 'consensus', 'spreads', 7.5, -110, -7.5, -110, 1, 0),
                   ('g_mu', ?, 'consensus', 'totals', 224.5, -110, 224.5, -110, 1, 0)
            """,
            (t_open, t_open),
        )
    teams = ["Washington Wizards", "Boston Celtics"] + [f"Team {i}" for i in range(8)]
    vals = {"off_rtg": {t: 100.0 + i for i, t in enumerate(teams)}}
    assert replace_matchup_stats("NBA", build_matchup_rows("NBA", vals, vals), db_path=db_file) == 20

    client = TestClient(create_app(db_path=db_file))
    sig = next(s for s in client.get("/api/signals/active?sport=NBA&market=spreads").json()["signals"] if s["game_id"] == "g_mu")
    assert sig["away_matchup"]["off"]["off_rtg"] == [101.0, 11]
    assert sig["home_matchup"]["def"]["off_rtg"] == [100.0, 100]
    assert sig["home_matchup"]["off"] and sig["home_matchup"]["def"]
    ml = sig["moneyline"]
    assert ml["market_weight_pct"] == 65.0
    fair, total = float(sig["fair_line"]), float(sig["fair_total"])
    assert abs(ml["model_home_pts"] - round((total - fair) / 2.0, 1)) <= 0.051
    assert abs(ml["model_away_pts"] - round((total + fair) / 2.0, 1)) <= 0.051
    # NFL game without rows -> null matchup payload (frontend hides the panel)
    with db_session(db_path=db_file, read_only=True) as conn:
        from ingestors.matchup_stats import load_team_matchup_stats

        assert load_team_matchup_stats(conn, "NFL", "Detroit Lions") is None


def test_nhl_exact_pmf_replaces_monte_carlo() -> None:
    """M-02: NHL puck line / totals / ML come from the exact Poisson+OT/EN PMF (no Monte Carlo noise)."""
    import numpy as np

    from engine.probability import (
        expected_nhl_final_goals,
        nhl_final_goal_pmf,
        nhl_total_over_prob_exact,
        simulate_joint_scores,
        simulate_nhl_joint_goals,
        simulate_spread_probability,
        simulate_total_probability,
    )

    for lh, la in ((2.95, 2.70), (3.40, 2.30), (2.10, 3.05), (2.75, 2.75)):
        hg, ag, probs = nhl_final_goal_pmf(lh, la)
        assert abs(float(probs.sum()) - 1.0) < 1e-12
        assert int((hg == ag).sum()) == 0  # OT/SO resolves every regulation tie
        # Same expectation as the closed-form helper used for fair_total
        assert abs(float(probs @ (hg + ag)) - expected_nhl_final_goals(lh, la)) < 1e-9
        # Totals: no-push Over prob equals nhl_total_over_prob_exact for half-point and whole-number lines
        for line in (5.5, 6.0, 6.5):
            tot = hg + ag
            p_over = float(probs[tot > line].sum())
            p_under = float(probs[tot < line].sum())
            assert abs(p_over / (p_over + p_under) - nhl_total_over_prob_exact(lh + la, lh / (lh + la), line)) < 1e-9

        # Puck line: P(home -1.5) + P(away +1.5) == 100% exactly (no MC gap)
        h_cov, h_push, _, _, _ = simulate_spread_probability(
            "NHL", -(lh - la), -1.5, -110, lambda_side=lh, lambda_opp=la, prior_weight=0.0
        )
        a_cov, a_push, _, _, _ = simulate_spread_probability(
            "NHL", lh - la, 1.5, -110, lambda_side=la, lambda_opp=lh, prior_weight=0.0
        )
        assert h_push == 0.0 and a_push == 0.0
        assert abs(h_cov + a_cov - 100.0) <= 0.1  # each side rounded to 0.1 pp
        # Totals over + under at a half-point line sum to 100%
        o_cov, _, _, _, _ = simulate_total_probability("NHL", lh + la + 0.29, 5.5, "over", -110, lambda_home=lh, lambda_away=la)
        u_cov, _, _, _, _ = simulate_total_probability("NHL", lh + la + 0.29, 5.5, "under", -110, lambda_home=lh, lambda_away=la)
        assert abs(o_cov + u_cov - 100.0) <= 0.1

        # ML from the joint summary matches the PMF exactly and is deterministic
        _, _, _, s1 = simulate_nhl_joint_goals(lh, la)
        _, _, _, s2 = simulate_nhl_joint_goals(lh, la, n_sims=123)
        assert s1 == s2
        assert abs(s1.home_win_prob_pct - round(100.0 * float(probs[hg > ag].sum()), 1)) < 1e-9

    # simulate_joint_scores keeps its 3-tuple contract for NHL
    out = simulate_joint_scores("NHL", fair_home_spread=-0.3, fair_total=6.1, lambda_home=3.0, lambda_away=2.8)
    assert len(out) == 3 and out[2].home_win_prob_pct > 50.0
    # Cent-level price changes can no longer flip the probability (old MC seed was price/lambda sensitive)
    c1 = simulate_total_probability("NHL", 6.2, 5.5, "over", -112, lambda_home=3.0, lambda_away=2.95)[0]
    c2 = simulate_total_probability("NHL", 6.2, 5.5, "over", -110, lambda_home=3.0, lambda_away=2.95)[0]
    assert c1 == c2
    assert isinstance(np.float64(c1), np.float64)


# ---------------------------------------------------------------------------------------------------------------
# Lote 1 (Gemini audit, verified against main): operational fixes, no weights / thresholds / priors / sigma touched
# ---------------------------------------------------------------------------------------------------------------


def test_ingest_injuries_resets_stale_injury_flag_for_healthy_teams(tmp_path: Path, monkeypatch) -> None:
    """A team that drops off the injury feed (fully healthy) must lose a stale team_stats.injury_flag = 1."""
    import ingestors.injuries as inj_mod

    db_file = tmp_path / "flags.db"
    init_db(db_path=db_file)
    now = datetime(2026, 12, 14, 18, 0, tzinfo=timezone.utc)
    with db_session(db_path=db_file) as conn:
        for team in ("Boston Bruins", "Toronto Maple Leafs"):
            conn.execute(
                "INSERT INTO team_stats (sport, team, off_metric, def_metric, net_metric, pace_or_tempo, rest_days, injury_flag, updated_at) "
                "VALUES ('NHL', ?, 3.0, 3.0, 0.0, 60.0, 1, 1, ?)",
                (team, now.isoformat()),
            )
    payload = {
        "injuries": [
            {
                "displayName": "Toronto Maple Leafs",
                "injuries": [
                    {
                        "status": "Out",
                        "date": "2026-12-14T15:00Z",
                        "shortComment": "Matthews (upper body) is out.",
                        "details": {"type": "Upper Body"},
                        "athlete": {"displayName": "Auston Matthews", "position": {"abbreviation": "C"}},
                    }
                ],
            }
        ]
    }

    class _Resp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return payload

    monkeypatch.setattr(inj_mod.cffi_requests, "get", lambda url, **kw: _Resp())
    monkeypatch.setattr(
        inj_mod,
        "_fetch_nhl_player_usage",
        lambda: {"auston matthews|F": {"points_per_game": 1.3, "toi_per_game": 21.0, "gp": 30, "team_gp": 30}},
    )
    monkeypatch.setattr(inj_mod, "_load_nhl_team_goalies_lookup", lambda db_path=None: {})
    inj_mod.ingest_injuries(sport="NHL", db_path=db_file, now=now)
    with db_session(db_path=db_file, read_only=True) as conn:
        flags = {r["team"]: int(r["injury_flag"]) for r in conn.execute("SELECT team, injury_flag FROM team_stats").fetchall()}
    assert flags["Boston Bruins"] == 0  # healthy team: stale flag cleared


def test_nhl_stats_rest_queries_match_required_shape_and_usage_reaches_model(monkeypatch, tmp_path: Path, caplog) -> None:
    """Since 2026-12-17 api.nhle.com/stats/rest answers 400 unless the season is a range, params/filters come in one
    fixed order, the sort ends in the entity id and limit <= 100. The old `seasonId=X` query silently dropped every NHL
    skater to the flat positional fallback. A strict fake server enforces those rules for skaters and teams."""
    import logging
    import re
    from urllib.parse import parse_qsl, urlsplit

    import pytest

    import ingestors.injuries as inj_mod
    import ingestors.stats_nhl as nhl_mod

    now = datetime(2026, 12, 21, 21, 0, tzinfo=timezone.utc)
    espn_payload = {
        "injuries": [
            {
                "displayName": "Edmonton Oilers",
                "injuries": [
                    {
                        "status": "Out",
                        "date": "2026-12-20T15:00Z",
                        "shortComment": "McDavid (lower body) is out.",
                        "details": {"type": "Lower Body"},
                        "athlete": {"displayName": "Connor McDavid", "position": {"abbreviation": "C"}},
                    }
                ],
            }
        ]
    }

    class _Resp:
        def __init__(self, status: int, body: dict) -> None:
            self.status_code, self._body, self.text = status, body, json.dumps(body)

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP Error {self.status_code}: ")

        def json(self) -> dict:
            return self._body

    skaters = [
        {"skaterFullName": "Connor McDavid", "positionCode": "C", "gamesPlayed": 39, "points": 82, "timeOnIcePerGame": 1430.7}
    ] + [
        {"skaterFullName": f"Skater {i}", "positionCode": "L", "gamesPlayed": 38, "points": 10, "timeOnIcePerGame": 900.0}
        for i in range(149)
    ]
    teams = [
        {
            "teamFullName": "Edmonton Oilers", "gamesPlayed": 39, "goalsForPerGame": 3.56, "goalsAgainstPerGame": 2.62,
            "shotsForPerGame": 25.4, "shotsAgainstPerGame": 26.6, "powerPlayPct": 0.2857, "penaltyKillPct": 0.8065,
        }
    ]
    served: list[str] = []
    refuse_all = {"on": False}

    def _strict_get(url: str, **kwargs):
        parts = urlsplit(url)
        if parts.netloc != "api.nhle.com":
            return _Resp(200, espn_payload)
        # The accepted query needs no browser disguise: never send one to this API.
        assert "impersonate" not in kwargs

        def _no(rule: str) -> _Resp:
            return _Resp(400, {"message": f"Unsupported request ({rule})"})

        q = parse_qsl(parts.query)
        d = dict(q)
        season = re.fullmatch(r"gameTypeId=2 and seasonId<=(\d{8}) and seasonId>=(\d{8})", d.get("cayenneExp", ""))
        if refuse_all["on"] or not season or season.group(1) != season.group(2):
            return _no("SEASON")
        if [k for k, _ in q] != ["isAggregate", "isGame", "sort", "start", "limit", "cayenneExp"]:
            return _no("CANONICAL_ORDER")
        entity = parts.path.split("/")[-2]
        if json.loads(d["sort"])[-1] != {"property": {"skater": "playerId", "team": "teamId"}[entity], "direction": "ASC"}:
            return _no("SORT")
        if not 0 < int(d["limit"]) <= 100:
            return _no("PAGINATION")
        served.append(entity)
        rows = {"skater": skaters, "team": teams}[entity]
        start = int(d["start"])
        return _Resp(200, {"data": rows[start : start + int(d["limit"])], "total": len(rows)})

    monkeypatch.setattr(inj_mod.cffi_requests, "get", _strict_get)
    monkeypatch.setattr(nhl_mod.cffi_requests, "get", _strict_get)
    monkeypatch.setattr(inj_mod, "_load_nhl_team_goalies_lookup", lambda db_path=None: {})

    usage = inj_mod._fetch_nhl_player_usage()
    assert served == ["skater", "skater"]  # both pages, none refused
    assert usage["connormcdavid|F"]["ppg"] == pytest.approx(82 / 39)
    assert usage["connormcdavid|F"]["toi_min"] == pytest.approx(1430.7 / 60.0)

    summary = nhl_mod._fetch_nhl_api_team_summary("20262027")
    assert summary["Edmonton Oilers"]["pp_pct"] == pytest.approx(28.57)

    # End to end: the usage-based impact (0.30 g cap for a 2.1 PPG centre) is what the fair line reads, not the flat 0.04
    db_file = tmp_path / "usage.db"
    init_db(db_path=db_file)

    def _stored_impact() -> float:
        inj_mod.ingest_injuries(sport="NHL", db_path=db_file, now=now)
        with db_session(db_path=db_file, read_only=True) as conn:
            row = conn.execute(
                "SELECT impact_points FROM team_injuries WHERE sport = 'NHL' AND player_name = 'Connor McDavid'"
            ).fetchone()
        return float(row["impact_points"])

    assert _stored_impact() == pytest.approx(0.30)

    # A refusal keeps the fallback, and the log names the rule the API rejected
    refuse_all["on"] = True
    with caplog.at_level(logging.WARNING):
        assert _stored_impact() == pytest.approx(0.04)
        assert nhl_mod._fetch_nhl_api_team_summary("20262027") == {}
    refused = [r.getMessage() for r in caplog.records if "Unsupported request (SEASON)" in r.getMessage()]
    assert len(refused) == 2


def test_nhl_game_log_query_shape_and_dispersion_cache_rebuild(monkeypatch, tmp_path: Path) -> None:
    """Per-game reports need the date window first, no season, one parameter order and limit <= 100. The OOS script must
    rebuild its cache with that query and page through every row."""
    import re
    from urllib.parse import parse_qsl, urlsplit

    import pytest

    import ingestors.stats_nhl as nhl_mod
    import scripts.eval_nhl_lambda_dispersion_oos as disp

    windows: list[tuple[str, str, str]] = []
    refuse = {"on": False}

    class _Resp:
        def __init__(self, status: int, body: dict) -> None:
            self.status_code, self._body, self.text = status, body, json.dumps(body)

        def json(self) -> dict:
            return self._body

    def _strict_get(url: str, **kwargs):
        assert "impersonate" not in kwargs
        parts = urlsplit(url)
        q = parse_qsl(parts.query)
        d = dict(q)
        window = re.fullmatch(
            r'gameDate<="(\d{4}-\d\d-\d\d) 23:59:59" and gameDate>="(\d{4}-\d\d-\d\d)" and gameTypeId=2', d["cayenneExp"]
        )
        ok = (
            window
            and [k for k, _ in q] == ["isAggregate", "isGame", "sort", "start", "limit", "cayenneExp"]
            and (d["isAggregate"], d["isGame"]) == ("false", "true")
            and json.loads(d["sort"])[-1] == {"property": "playerId", "direction": "ASC"}
            and 0 < int(d["limit"]) <= 100
        )
        if refuse["on"] or not ok:
            return _Resp(400, {"message": "Unsupported request (SEASON_AND_DATE)"})
        entity, start = parts.path.split("/")[-2], int(d["start"])
        if start == 0:
            windows.append((entity, window.group(2), window.group(1)))
        total = 150 if window.group(2) == "2026-11-01" else 0
        rows = [{"gameDate": window.group(2), "gameId": 1, "playerId": i} for i in range(total)]
        return _Resp(200, {"data": rows[start : start + int(d["limit"])], "total": total})

    monkeypatch.setattr(nhl_mod.cffi_requests, "get", _strict_get)
    monkeypatch.setattr(disp, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(disp, "SKATER_LOGS_CACHE", tmp_path / "s.parquet")
    monkeypatch.setattr(disp, "GOALIE_LOGS_CACHE", tmp_path / "g.parquet")

    skaters, goalies = disp._ensure_nhl_player_gamelogs()
    assert skaters.height == goalies.height == 150  # both pages
    assert sorted(w for w in windows if w[1].startswith("2026-11")) == [
        ("goalie", "2026-11-01", "2026-11-30"),
        ("skater", "2026-11-01", "2026-11-15"),
        ("skater", "2026-11-16", "2026-11-30"),
    ]
    refuse["on"] = True
    (tmp_path / "s.parquet").unlink()
    with pytest.raises(RuntimeError, match="SEASON_AND_DATE"):
        disp._ensure_nhl_player_gamelogs()


def test_clv_export_keeps_every_signal_beyond_one_hundred(tmp_path: Path) -> None:
    """recent_signals was cut at 100 rows, so the oldest audited signals vanished from clv.json without notice."""
    db_file = tmp_path / "clv_uncapped.db"
    init_db(db_path=db_file)
    t0 = datetime(2026, 11, 1, 18, 0, tzinfo=timezone.utc)
    with db_session(db_path=db_file) as conn:
        for i in range(105):
            conn.execute(
                "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) "
                "VALUES (?, 'NBA', 'Boston Celtics', 'Miami Heat', ?, 'final')",
                (f"g{i}", (t0 + timedelta(hours=6 * i)).isoformat()),
            )
            conn.execute(
                "INSERT INTO signals_log (game_id, timestamp, fair_line, market_line_at_signal, stat_edge, recommended_side, "
                "stake_units, tier, market, closing_line, clv_points, clv_method, model_version) "
                "VALUES (?, ?, -4.0, -2.0, 2.0, 'Boston Celtics -2.0', 0.5, 2, 'spreads', -2.5, 0.5, 'line_novig_sym_v2', ?)",
                (f"g{i}", (t0 + timedelta(hours=6 * i - 5)).isoformat(), "vX" if i >= 100 else None),
            )
    block = TestClient(create_app(db_path=db_file)).get("/api/validation/clv?market=spreads").json()["by_market"]["spreads"]
    assert len(block["recent_signals"]) == block["overall"]["count"] == 105
    assert {k: a["count"] for k, a in block["by_model_version"]["NBA"].items()} == {"unknown": 100, "vX": 5}


def test_fair_pillar_requires_a_real_price_like_the_api(monkeypatch, tmp_path: Path) -> None:
    """A side without a real price has no fair pillar in /api/signals/active; the evaluators must score it the same way."""
    import dataclasses

    import engine.evaluator as ev
    from engine.fair_line import calculate_nba_fair_line
    from engine.market_signals import MarketSignalResult

    game = {
        "game_id": "g", "sport": "NBA", "home_team": "Boston Celtics", "away_team": "Miami Heat",
        "commence_time": "2026-12-23T00:00:00+00:00",
    }
    stats = {"off_metric": 112.0, "def_metric": 110.0, "net_metric": 2.0, "pace_or_tempo": 99.0, "rest_days": 2}
    fair = dataclasses.replace(calculate_nba_fair_line(stats | {"team": "Boston Celtics"}, stats | {"team": "Miami Heat"}), fair_home_spread=-6.0, fair_total=230.0)
    required = {
        f.name: None
        for f in dataclasses.fields(MarketSignalResult)
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
    }

    def _market(line: float, side: str, home_odds: float | None) -> MarketSignalResult:
        values = required | {
            "bookmaker": "consensus", "opening_home_line": line, "current_home_line": line, "line_move": 0.0,
            "current_home_odds": home_odds, "current_away_odds": -110.0, "rlm_detected": True, "rlm_side": side,
            "sharp_money_detected": False, "injury_shock": False, "stale_consensus": False,
        }
        return MarketSignalResult(**values)

    seen: list[bool] = []
    for name in ("compute_signal_verdict", "compute_total_verdict"):
        real = getattr(ev, name)
        monkeypatch.setattr(ev, name, lambda *a, _real=real, **k: (seen.append(k["fair_edge_ok"]), _real(*a, **k))[1])

    # Priced: fair + RLM, tier 1. Unpriced: never a fair pillar and never a signal
    assert ev.evaluate_matchup(game, fair, _market(-1.0, "home", -110.0)).tier == 1
    assert ev.evaluate_total_matchup(game, fair, _market(222.0, "over", -110.0)).tier == 1
    assert seen == [True, True]
    seen.clear()
    assert ev.evaluate_matchup(game, fair, _market(-1.0, "home", None)) is None
    assert ev.evaluate_total_matchup(game, fair, _market(222.0, "over", None)) is None
    assert True not in seen


def test_stats_gameday_rolls_over_at_6am_et_and_finals_backfill_dates(tmp_path: Path) -> None:
    """Daily NBA/NHL stats refresh waits for West Coast finals (06:00 ET rollover) and re-pulls dates missing a final."""
    from scripts.export_static import finals_refresh_dates, stats_gameday

    # 05:10 UTC Dec 11 = 00:10 ET: still the Dec 10 gameday (10:30 PM ET tips in play) -> no refresh yet
    assert stats_gameday(datetime(2026, 12, 11, 5, 10, tzinfo=timezone.utc)) == date(2026, 12, 10)
    assert stats_gameday(datetime(2026, 12, 11, 10, 50, tzinfo=timezone.utc)) == date(2026, 12, 10)
    # 11:10 UTC = 06:10 ET: new gameday -> refresh with every Dec 10 final in
    assert stats_gameday(datetime(2026, 12, 11, 11, 10, tzinfo=timezone.utc)) == date(2026, 12, 11)
    # a refresh stamped 00:30 ET (05:30 UTC) is stale once the 06:00 ET rollover passes
    assert stats_gameday(datetime(2026, 12, 11, 5, 30, tzinfo=timezone.utc)) < stats_gameday(
        datetime(2026, 12, 11, 11, 10, tzinfo=timezone.utc)
    )

    db_file = tmp_path / "finals.db"
    init_db(db_path=db_file)
    with db_session(db_path=db_file) as conn:
        conn.executemany(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, home_score, away_score) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("n1", "NBA", "Golden State Warriors", "Denver Nuggets", "2026-12-09T03:00:00+00:00", "live", None, None),
                ("n2", "NBA", "Boston Celtics", "Miami Heat", "2026-12-10T00:30:00+00:00", "final", 110, 101),
                ("h1", "NHL", "Boston Bruins", "Detroit Red Wings", "2026-12-01T00:00:00+00:00", "live", None, None),
                ("h2", "NHL", "Dallas Stars", "Vancouver Canucks", "2026-12-14T01:00:00+00:00", "scheduled", None, None),
            ],
        )
    with db_session(db_path=db_file, read_only=True) as conn:
        dates = finals_refresh_dates(conn, datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc))
    # yesterday ET always; n1 (Dec 8 ET, still no final) re-pulled; n2 already final; h1 older than 7 days; h2 = yesterday
    assert dates == {"NBA": {"20261213", "20261208"}, "NHL": {"20261213"}}


def test_evaluate_matchup_spreads_parity_with_api_stake_and_opposing_signals() -> None:
    """
    evaluate_matchup (signals_log) follows /api/signals/active on spreads: 2/3 (fair + one market pillar) stakes
    0.75u (3/3 stays 1.0u), and RLM / Sharp Money on the other side never logs the side (the API shows SKIP).
    """
    from engine.fair_line import FairLineResult
    from engine.market_signals import MarketSignalResult

    t0 = datetime(2026, 12, 14, 0, 0, tzinfo=timezone.utc)
    game = {"game_id": "g_par", "sport": "NBA", "home_team": "Boston Celtics", "away_team": "Miami Heat", "commence_time": t0.isoformat()}
    fair = FairLineResult(
        sport="NBA", home_team="Boston Celtics", away_team="Miami Heat",
        fair_home_spread=-9.0, expected_home_margin=9.0, fair_total=225.0,
        home_rest_days=1, away_rest_days=1, rest_adjustment=0.0, components={},
    )

    def _mkt(rlm_side: str | None, sharp_side: str | None) -> MarketSignalResult:
        return MarketSignalResult(
            bookmaker="consensus", opening_home_line=-6.0, current_home_line=-6.0, line_move=0.0,
            rlm_detected=rlm_side is not None, rlm_side=rlm_side,
            sharp_money_detected=sharp_side is not None, sharp_side=sharp_side,
            home_bets_pct=40.0, away_bets_pct=60.0, home_money_pct=60.0, away_money_pct=40.0,
            money_diff_pct=20.0, injury_shock=False, key_number_crossed=None,
            current_home_odds=-110.0, current_away_odds=-110.0, opening_home_odds=-110.0, opening_away_odds=-110.0,
        )

    full = evaluate_matchup(game, fair, _mkt("home", "home"))
    assert full is not None and full.side_key == "home" and full.tier == 1 and full.stake_units == 1.0
    two = evaluate_matchup(game, fair, _mkt(None, "home"))
    assert two is not None and two.tier == 1 and two.stake_units == 0.75
    # Sharp Money on the opposite side -> the API shows SKIP, so nothing is logged
    assert evaluate_matchup(game, fair, _mkt("home", "away")) is None
    assert evaluate_matchup(game, fair, _mkt(None, "away")) is None


def test_nhl_puckline_edge_rounding_matches_api() -> None:
    """The puck-line edge is cover% − no-vig market% with both rounded to 0.1 pp, as in /api/signals/active."""
    import inspect

    import engine.evaluator as ev

    src = inspect.getsource(ev.evaluate_matchup)
    assert "round(h_cov - round(mkt_hp, 1), 1)" in src
    assert "round(a_cov - round(100.0 - mkt_hp, 1), 1)" in src
    # 55.0 cover vs 52.04 no-vig: the API computes 55.0 - 52.0 = 3.0 (>= 3.0 threshold); so must the evaluator
    assert round(55.0 - round(52.04, 1), 1) == 3.0



def test_persist_public_splits_appends_only_changed_splits_and_drops_redundant_index(tmp_path: Path) -> None:
    """Identical consecutive splits are not re-inserted (latest row unchanged); idx_splits_game_ts is dropped."""
    from ingestors.splits_scraper import persist_public_splits

    db_file = tmp_path / "splits.db"
    init_db(db_path=db_file)
    with db_session(db_path=db_file) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) "
            "VALUES ('g_s', 'NBA', 'Boston Celtics', 'Miami Heat', '2026-12-15T00:00:00+00:00', 'scheduled')"
        )
    split = {
        "game_id": "g_s", "home_team": "Boston Celtics", "away_team": "Miami Heat", "market": "spreads",
        "home_bets_pct": 40.0, "away_bets_pct": 60.0, "home_money_pct": 55.0, "away_money_pct": 45.0,
    }
    t0 = datetime(2026, 12, 14, 18, 0, tzinfo=timezone.utc)
    assert persist_public_splits("NBA", [split], captured_at=t0, db_path=db_file) == 1
    assert persist_public_splits("NBA", [split], captured_at=t0 + timedelta(minutes=20), db_path=db_file) == 0
    moved = {**split, "home_bets_pct": 38.0, "away_bets_pct": 62.0}
    assert persist_public_splits("NBA", [moved], captured_at=t0 + timedelta(minutes=40), db_path=db_file) == 1
    # back to the first values -> a new row again (it differs from the latest row)
    assert persist_public_splits("NBA", [split], captured_at=t0 + timedelta(minutes=60), db_path=db_file) == 1
    with db_session(db_path=db_file, read_only=True) as conn:
        rows = conn.execute("SELECT home_bets_pct FROM public_splits ORDER BY timestamp").fetchall()
        idx = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'public_splits'")}
    assert [r[0] for r in rows] == [40.0, 38.0, 40.0]
    assert "idx_splits_game_ts" not in idx and "idx_splits_game_market_ts" in idx


def test_nfl_next_game_rest_map_uses_et_date_not_utc() -> None:
    """SNF at 8:20 PM ET: a sync at 01:00 UTC Monday (8 PM ET Sunday) must still read the SNF game's rest."""
    from ingestors.stats_nfl import nfl_next_game_rest_map

    sched = pd.DataFrame(
        [
            {"gameday": "2026-12-13", "home_team": "KC", "away_team": "BUF", "home_rest": 7, "away_rest": 4},
            {"gameday": "2026-12-20", "home_team": "BUF", "away_team": "NE", "home_rest": 7, "away_rest": 7},
            {"gameday": "2026-12-21", "home_team": "KC", "away_team": "DEN", "home_rest": 8, "away_rest": 7},
        ]
    )
    sunday_night = datetime(2026, 12, 14, 1, 0, tzinfo=timezone.utc)  # 8:00 PM ET Sunday Dec 13
    rest = nfl_next_game_rest_map(sched, now=sunday_night)
    assert rest["BUF"] == 4 and rest["KC"] == 7  # tonight's SNF rest (UTC 'today' would give 7 / 8)
    tuesday = datetime(2026, 12, 15, 15, 0, tzinfo=timezone.utc)
    assert nfl_next_game_rest_map(sched, now=tuesday)["KC"] == 8


def test_model_predictions_log_opening_line_follows_side_flip(tmp_path: Path, monkeypatch) -> None:
    """When the latest prediction flips side, opening_line is re-oriented to the new side (never a stale sign)."""
    import api.server as srv
    from validation.calibration import log_active_model_predictions

    db_file = tmp_path / "mpl.db"
    init_db(db_path=db_file)
    t0 = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)
    with db_session(db_path=db_file) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) "
            "VALUES ('g_flip', 'NBA', 'Boston Celtics', 'Miami Heat', ?, 'scheduled')",
            ((t0 + timedelta(hours=8)).isoformat(),),
        )

    def _sig(side_key: str) -> dict:
        home = {"key": "home", "opening_line": -10.5, "market_prob": None, "odds": -110.0}
        away = {"key": "away", "opening_line": 10.5, "market_prob": None, "odds": -110.0}
        return {
            "game_id": "g_flip", "sport": "NBA", "commence_time": (t0 + timedelta(hours=8)).isoformat(),
            "verdict": "SKIP", "tier": 0, "confluence_score": 0, "recommended_side": side_key,
            "side_key": side_key, "side_fair_line": -9.0 if side_key == "home" else 9.0,
            "side_market_line": -9.0 if side_key == "home" else 9.0, "stat_edge": 0.5,
            "cover_prob_pct": 50.0, "implied_prob_pct": 52.4, "side_odds": -110.0, "ev_pct": -4.0,
            "sides": [home, away], "raw_inputs": {"raw_fair_spread": -9.0},
        }

    state = {"side": "home"}
    monkeypatch.setattr(
        srv,
        "compute_active_signals_for_market",
        lambda db_path, sport=None, market="spreads", now=None, include_raw_inputs=False: (
            {"signals": [_sig(state["side"])]} if market == "spreads" else {"signals": []}
        ),
    )
    log_active_model_predictions(db_path=db_file, now=t0)
    state["side"] = "away"
    log_active_model_predictions(db_path=db_file, now=t0 + timedelta(hours=1))
    with db_session(db_path=db_file, read_only=True) as conn:
        row = conn.execute("SELECT side_key, opening_line FROM model_predictions_log WHERE game_id = 'g_flip'").fetchone()
    assert row["side_key"] == "away" and row["opening_line"] == 10.5  # not the home -10.5 frozen by COALESCE


def test_finalize_closing_lines_skips_unpriced_rows_and_breaks_ties_by_id(tmp_path: Path) -> None:
    from ingestors.odds_api import finalize_closing_lines

    db_file = tmp_path / "close.db"
    init_db(db_path=db_file)
    tip = datetime(2026, 12, 14, 0, 0, tzinfo=timezone.utc)
    with db_session(db_path=db_file) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) "
            "VALUES ('g_c', 'NBA', 'Boston Celtics', 'Miami Heat', ?, 'final')",
            (tip.isoformat(),),
        )
        rows = [
            ((tip - timedelta(hours=2)).isoformat(), -5.0, -110.0, -110.0),
            ((tip - timedelta(minutes=30)).isoformat(), -5.5, -108.0, -112.0),
            ((tip - timedelta(minutes=30)).isoformat(), -6.0, -110.0, -110.0),  # same timestamp, later id
            ((tip - timedelta(minutes=5)).isoformat(), -6.5, None, None),  # unpriced: never the close
        ]
        for ts, hl, ho, ao in rows:
            conn.execute(
                "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds) "
                "VALUES ('g_c', ?, 'consensus', 'spreads', ?, ?, ?, ?)",
                (ts, hl, ho, -hl, ao),
            )
    finalize_closing_lines(db_path=db_file, now=tip + timedelta(hours=3))
    with db_session(db_path=db_file, read_only=True) as conn:
        closes = [r[0] for r in conn.execute("SELECT home_line FROM odds_snapshots WHERE is_closing = 1")]
    assert closes == [-6.0]


def test_sync_game_context_keeps_pregame_weather_once_live(tmp_path: Path, monkeypatch) -> None:
    """ESPN's in-game weather never replaces the pre-kickoff Open-Meteo string of a live NFL game."""
    import ingestors.game_context as gc

    db_file = tmp_path / "wx.db"
    init_db(db_path=db_file)
    with db_session(db_path=db_file) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, weather_condition) "
            "VALUES ('g_live', 'NFL', 'Chicago Bears', 'Green Bay Packers', '2026-12-13T18:00:00+00:00', 'live', 'Open-Meteo: 18F, wind 14 mph')"
        )
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, weather_condition) "
            "VALUES ('g_sched', 'NFL', 'Buffalo Bills', 'New England Patriots', '2026-12-20T18:00:00+00:00', 'scheduled', NULL)"
        )

    class _R:
        status_code = 200

        def json(self) -> dict:
            return {}

    monkeypatch.setattr(gc.cffi_requests, "get", lambda url, **kw: _R())
    monkeypatch.setattr(
        gc,
        "parse_espn_game_context",
        lambda sp, payload: [
            {"home_team": "Chicago Bears", "away_team": "Green Bay Packers", "is_neutral": 0, "is_indoor": 0, "weather_condition": "1 (49°F)"},
            {"home_team": "Buffalo Bills", "away_team": "New England Patriots", "is_neutral": 0, "is_indoor": 0, "weather_condition": "7 (30°F)"},
        ],
    )
    monkeypatch.setattr(gc, "fetch_open_meteo_nfl_weather", lambda rows: {})
    gc.sync_game_context(sport="NFL", db_path=db_file)
    with db_session(db_path=db_file, read_only=True) as conn:
        wx = {r["game_id"]: r["weather_condition"] for r in conn.execute("SELECT game_id, weather_condition FROM games")}
    assert wx["g_live"] == "Open-Meteo: 18F, wind 14 mph"
    assert wx["g_sched"] == "7 (30°F)"


def test_clv_roi_excludes_unpriced_losses_like_unpriced_wins_and_grades_only_finals(tmp_path: Path) -> None:
    """A decided pick without the real taken price counts in win rate but never in ROI, win or loss alike."""
    db_file = tmp_path / "roi.db"
    init_db(db_path=db_file)
    tip = datetime(2026, 12, 13, 0, 0, tzinfo=timezone.utc)
    with db_session(db_path=db_file) as conn:
        conn.executemany(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, home_score, away_score) VALUES (?, 'NBA', ?, ?, ?, ?, ?, ?)",
            [
                ("r1", "Boston Celtics", "Miami Heat", tip.isoformat(), "final", 110, 100),  # BOS -5.5 wins
                ("r2", "Denver Nuggets", "Utah Jazz", tip.isoformat(), "final", 100, 110),  # DEN -5.5 loses, no price
                ("r3", "Los Angeles Lakers", "Phoenix Suns", tip.isoformat(), "live", 60, 40),  # not final yet
            ],
        )
        sig_ts = (tip - timedelta(hours=2)).isoformat()
        for gid, side, odds in (("r1", "Boston Celtics -5.5", -110.0), ("r2", "Denver Nuggets -5.5", None), ("r3", "Los Angeles Lakers -5.5", -110.0)):
            conn.execute(
                "INSERT INTO signals_log (game_id, timestamp, fair_line, market_line_at_signal, stat_edge, recommended_side, "
                "stake_units, closing_line, clv_points, tier, market, side_odds, opp_odds, clv_method) "
                "VALUES (?, ?, -8.0, -5.5, 2.5, ?, 1.0, -6.0, 0.5, 1, 'spreads', ?, -110.0, 'line_novig_v1')",
                (gid, sig_ts, side, odds),
            )
    res = TestClient(create_app(db_path=db_file)).get("/api/validation/clv?market=spreads").json()
    overall = res["overall"]
    assert overall["win_rate_pct"] == 50.0  # 1 win (r1) + 1 loss (r2); r3 is not final -> not graded
    assert overall["graded_odds_missing"] == 1
    assert overall["net_units"] == round(100 / 110, 2)  # only the priced win counts in ROI
    assert overall["roi_pct"] == round(100 / 110 * 100, 1)


def test_ingest_nba_stats_cloud_path_clears_stale_local_1h_profiles(tmp_path: Path, monkeypatch) -> None:
    """stats.nba.com blocked -> ESPN path: NBA team_half_profiles left by a local nba_api run are removed."""
    import nba_api.stats.endpoints as nba_ep

    import ingestors.stats_nba as stats_nba

    db_file = tmp_path / "nba_cloud.db"
    init_db(db_path=db_file)
    with db_session(db_path=db_file) as conn:
        conn.execute(
            "INSERT INTO team_half_profiles (sport, team, updated_at, off_1h, def_1h, net_1h, pace_1h) "
            "VALUES ('NBA', 'Boston Celtics', '2026-12-01T00:00:00+00:00', 118.0, 110.0, 8.0, 99.0)"
        )
        conn.execute(
            "INSERT INTO team_half_profiles (sport, team, updated_at, rz_td_rate) VALUES ('NFL', 'Chicago Bears', '2026-12-01T00:00:00+00:00', 0.56)"
        )

    def _blocked(*a, **kw):
        raise TimeoutError("stats.nba.com blocked")

    monkeypatch.setattr(nba_ep, "LeagueDashTeamStats", _blocked)
    monkeypatch.setattr(nba_ep, "LeagueGameFinder", _blocked)
    monkeypatch.setattr(stats_nba, "_fetch_espn_nba_recent_games", lambda: ([], {}))
    monkeypatch.setattr(
        stats_nba,
        "_fetch_espn_nba_team_stats",
        lambda rest_map=None, recent_games=None: [
            {"sport": "NBA", "team": "Boston Celtics", "updated_at": "2026-12-14T12:00:00+00:00", "off_metric": 118.0,
             "def_metric": 110.0, "pace_or_tempo": 99.0, "rest_days": 1, "injury_flag": 0, "net_metric": 8.0, "success_rate": None}
        ],
    )
    monkeypatch.setattr(stats_nba, "sync_espn_nba_season_results", lambda db_path=None: [])
    assert stats_nba.ingest_nba_stats(db_path=db_file) >= 1
    with db_session(db_path=db_file, read_only=True) as conn:
        left = [(r["sport"], r["team"]) for r in conn.execute("SELECT sport, team FROM team_half_profiles")]
    assert left == [("NFL", "Chicago Bears")]


def test_moneyline_sides_export_cross_market_guard_for_calc_mx_parity():
    """Calc. MX must apply the API's Moneyline cross-market guard (intraday crash, spread move, ML shock) to the
    side the user prices, so both ML sides export market_against / injury_shock computed by the same rule."""
    import inspect

    import api.server as srv

    src = inspect.getsource(srv)
    assert "def _ml_market_against(k: str) -> bool:" in src
    assert "market_against = _ml_market_against(side_key)" in src
    assert '_s["market_against"] = _ml_market_against(_s["key"])' in src
    assert '_s["injury_shock"] = ml_injury_shock' in src
    # sides_payload only strips internal keys, so the guard reaches spreads/moneyline JSON
    assert '{k: v for k, v in s.items() if k not in ("market_score", "injured")}' in src


def test_line_clv_is_symmetric_no_vig_and_recomputes_legacy_v1_rows(tmp_path):
    """E-01: line CLV must de-vig the taken line exactly like the closing line. The legacy v1 compared the RAW taken
    line with the no-vig close, so a juiced price that never moved (OVER 5.5 at -135/+115) showed +0.31 goals of CLV.
    v1 rows (signals_log and model_predictions_log) are recomputed once; an unknown price is never treated as 50%."""
    from validation.calibration import grade_model_predictions
    from validation.clv_tracker import (
        CLV_METHOD_LINE,
        CLV_METHOD_LINE_RAW,
        LEGACY_CLV_METHOD_LINE_V1,
        compute_no_vig_closing_line,
        line_clv_symmetric,
        update_clv_records,
    )

    # Unknown price on either side: raw line, never a 50% phantom shift
    assert compute_no_vig_closing_line(5.5, -135.0, None, sport="NHL", is_total=True, is_over=True) == 5.5
    assert compute_no_vig_closing_line(-3.0, None, -110.0, sport="NBA") == -3.0
    # The v1 artifact: unchanged juiced OVER looked like +0.31 goals
    assert compute_no_vig_closing_line(5.5, -135.0, 115.0, sport="NHL", is_total=True, is_over=True) - 5.5 > 0.3
    # Symmetric: same price taken and at the close -> 0.0, for both sides
    for over in (True, False):
        s, o = (-135.0, 115.0) if over else (115.0, -135.0)
        _, clv, method = line_clv_symmetric(5.5, s, o, 5.5, s, o, sport="NHL", is_total=True, is_over=over)
        assert clv == 0.0 and method == CLV_METHOD_LINE
    # Taken odds unknown: raw vs raw (never raw vs no-vig)
    close, clv, method = line_clv_symmetric(5.5, None, None, 6.0, -135.0, 115.0, sport="NHL", is_total=True)
    assert (close, clv, method) == (6.0, 0.5, CLV_METHOD_LINE_RAW)

    db_file = tmp_path / "clv_sym.db"
    init_db(db_path=db_file)
    c = datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc)
    t_sig, t_close = c - timedelta(hours=3), c - timedelta(minutes=5)
    with db_session(db_path=db_file) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, home_score, away_score) "
            "VALUES ('nhl_tot', 'NHL', 'Colorado Avalanche', 'Utah Mammoth', ?, 'final', 4, 3)",
            (c.isoformat(),),
        )
        conn.execute(
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing) "
            "VALUES ('nhl_tot', ?, 'consensus', 'totals', 5.5, -135.0, 5.5, 115.0, 0, 1)",
            (t_close.isoformat(),),
        )
        # Legacy v1 row: OVER 5.5 taken at -135/+115, closes unchanged; v1 stored +0.31
        conn.execute(
            """
            INSERT INTO signals_log (
                game_id, timestamp, fair_line, market_line_at_signal, stat_edge, rlm_detected, sharp_money_detected,
                recommended_side, stake_units, tier, bookmaker, injury_shock_blocked, market,
                side_odds, opp_odds, closing_line, clv_points, clv_method
            ) VALUES ('nhl_tot', ?, 6.0, 5.5, 0.5, 0, 0, 'OVER 5.5', 0.5, 2, 'consensus', 0, 'totals',
                      -135.0, 115.0, 5.81, 0.31, ?)
            """,
            (t_sig.isoformat(), LEGACY_CLV_METHOD_LINE_V1),
        )
        conn.execute(
            """
            INSERT INTO model_predictions_log (
                game_id, sport, market, timestamp, verdict, recommended_side, side_key, fair_line, market_line,
                stat_edge, cover_prob_pct, implied_prob_pct, no_vig_prob_pct, side_odds, ev_pct, bookmaker,
                closing_line, clv_points, clv_method, outcome
            ) VALUES ('nhl_tot', 'NHL', 'totals', ?, 'SKIP', 'OVER 5.5', 'over', 6.0, 5.5, 0.5, 55.0, 57.45,
                      ?, -135.0, 1.0, 'consensus', 5.81, 0.31, ?, 'win')
            """,
            (t_sig.isoformat(), round(100 * (135 / 235) / ((135 / 235) + (100 / 215)), 2), LEGACY_CLV_METHOD_LINE_V1),
        )

    assert update_clv_records(db_path=db_file, now=c + timedelta(hours=4)) == 1
    grade_model_predictions(db_path=db_file, now=c + timedelta(hours=4))
    with db_session(db_path=db_file) as conn:
        sig = conn.execute("SELECT clv_points, clv_method FROM signals_log").fetchone()
        pred = conn.execute("SELECT clv_points, clv_method FROM model_predictions_log").fetchone()
    assert sig["clv_method"] == CLV_METHOD_LINE and sig["clv_points"] == 0.0
    assert pred["clv_method"] == CLV_METHOD_LINE and abs(pred["clv_points"]) <= 0.01
    # Recomputed once: a second pass changes nothing
    assert update_clv_records(db_path=db_file, now=c + timedelta(hours=5)) == 0


def test_selection_bias_compression_slope_is_invariant_to_side_orientation(tmp_path):
    """#8: the compression slope (close - fair) ~ close must not depend on which side each prediction was logged
    for: away-side rows are re-oriented to the home side (spreads: negate; Moneyline: 100 - p)."""
    from validation.clv_tracker import selection_bias_kpis

    c = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    games = [(f"g{i}", c + timedelta(days=i)) for i in range(12)]
    # Home-oriented truth: fair = 0.8 * close + 1.5 (compressed), close spread from -9 to +7.5
    closes = [-9.0 + 1.5 * i for i in range(12)]

    def build(db_file, flip_every_other, market):
        init_db(db_path=db_file)
        with db_session(db_path=db_file) as conn:
            for (gid, t), close in zip(games, closes):
                conn.execute(
                    "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, home_score, away_score) "
                    "VALUES (?, 'NBA', 'H', 'A', ?, 'final', 100, 99)",
                    (gid, t.isoformat()),
                )
                close_h = close if market == "spreads" else 50.0 + 2.0 * close
                # +1.5 offset (e.g. a mis-set HCA): flipped rows then fall on a different line unless re-oriented
                fair_h = 0.8 * close_h + 1.5 if market == "spreads" else 50.0 + 0.8 * (close_h - 50.0) + 1.5
                away = flip_every_other and int(gid[1:]) % 2 == 1
                if away:
                    close_s, fair_s = (-close_h, -fair_h) if market == "spreads" else (100.0 - close_h, 100.0 - fair_h)
                else:
                    close_s, fair_s = close_h, fair_h
                conn.execute(
                    """
                    INSERT INTO model_predictions_log (
                        game_id, sport, market, timestamp, verdict, recommended_side, side_key, fair_line, market_line,
                        stat_edge, cover_prob_pct, implied_prob_pct, side_odds, ev_pct, bookmaker, closing_line, clv_points
                    ) VALUES (?, 'NBA', ?, ?, 'SKIP', 'x', ?, ?, ?, 0.0, 50.0, 52.4, -110.0, 0.0, 'consensus', ?, 0.0)
                    """,
                    (gid, market, (t - timedelta(hours=2)).isoformat(), "away" if away else "home", fair_s, close_s, close_s),
                )
        with db_session(db_path=db_file) as conn:
            return selection_bias_kpis(conn, market, [])["NBA"]["compression_slope"]

    for market in ("spreads", "moneyline"):
        home_only = build(tmp_path / f"{market}_home.db", False, market)
        mixed = build(tmp_path / f"{market}_mixed.db", True, market)
        assert home_only["n"] == mixed["n"] == 12
        assert home_only["slope"] == mixed["slope"] == 0.2


def test_nhl_verdicts_report_zero_simulations_after_exact_pmf():
    """M-02 follow-up: NHL puck-line/total verdicts are exact (PMF), so the exported `simulations` must be 0 (the UI
    otherwise labels the projected score "Promedio de 10,000 simulaciones"); NBA/NFL keep their count."""
    import inspect

    import api.server as srv
    from engine.probability import compute_signal_verdict, compute_total_verdict

    common = dict(tier=2, fair_edge_ok=True, injury_shock=False, rlm_detected=False, sharp_money_detected=False)
    pl = compute_signal_verdict(
        sport="NHL", side_fair_line=1.0, side_market_line=1.5, side_odds=-180.0, recommended_side_injured=False,
        fair_total=6.1, lambda_side=2.9, lambda_opp=3.1, **common,
    )
    tot = compute_total_verdict(
        sport="NHL", fair_total=6.3, market_total=5.5, side="over", side_odds=-120.0, any_team_injured=False,
        lambda_home=3.1, lambda_away=3.2, **common,
    )
    nba = compute_total_verdict(
        sport="NBA", fair_total=230.0, market_total=226.5, side="over", side_odds=-110.0, any_team_injured=False,
        **common,
    )
    assert pl.simulations == 0 and tot.simulations == 0
    assert nba.simulations == 10_000
    assert "n_sims=joint_sim.simulations if joint_sim is not None else 0" in inspect.getsource(srv)


def test_nba_totals_t1_noshrink_post_sos_version_and_artifact() -> None:
    """T1 (2026-12-14): NBA full-game totals drop the 0.85/0.88 double shrink after the SOS ridge.

    Only the Off/Def totals shrinkage moves (1.00/1.00); injury weights 0.40/0.40, the 2.4 center
    cap, pace shrink, spread constants and the model version published in meta.json are pinned.
    """
    import json

    import pytest

    import engine.fair_line as fl
    from ingestors.injuries import NBA_INJURY_MODEL_VERSION

    assert fl.NBA_TOTAL_OFF_SHRINKAGE == pytest.approx(1.00)
    assert fl.NBA_TOTAL_DEF_SHRINKAGE == pytest.approx(1.00)
    assert fl.NBA_TOTAL_PACE_SHRINKAGE == pytest.approx(1.00)
    assert fl.NBA_TOTAL_MODEL_VERSION == "v3_sos_ot48_noshrink_inj040"  # T1 shipped as v2; T3 (OT/48 SOS) bumped to v3
    assert fl.NBA_INJURY_TOTAL_OFF_WEIGHT == pytest.approx(0.40)
    assert fl.NBA_INJURY_TOTAL_DEF_WEIGHT == pytest.approx(0.40)
    assert fl.NBA_NET_RATING_SHRINKAGE == pytest.approx(0.78)
    assert fl.NBA_PACE_SHRINKAGE == pytest.approx(0.75)
    assert NBA_INJURY_MODEL_VERSION == "v6_official_pdf_single_040"

    # Unshrunk: neutral-league teams keep their exact off/def gap in the total.
    home = {"team": "A", "off_metric": 118.0, "def_metric": 112.0, "net_metric": 6.0, "pace_or_tempo": 99.0, "rest_days": 2}
    away = {"team": "B", "off_metric": 112.0, "def_metric": 112.0, "net_metric": 0.0, "pace_or_tempo": 99.0, "rest_days": 2}
    base = fl.calculate_nba_fair_line(away, away, league_avg_rtg=112.0, league_avg_pace=99.0)
    hot = fl.calculate_nba_fair_line(home, away, league_avg_rtg=112.0, league_avg_pace=99.0)
    assert base.fair_total is not None and hot.fair_total is not None
    # +6 OffRtg vs a league-average defense (off/def averaged per side) at 99 possessions -> +2.97 pts
    # with 1.00 shrink (pre-T1 0.85/0.88 gave +2.5).
    assert hot.fair_total - base.fair_total == pytest.approx(2.97, abs=0.1)

    art = json.loads((Path(__file__).resolve().parents[1] / "validation" / "nba_totals_shrink_postsos_oos_results.json").read_text())
    assert art["baseline"] == "PROD_NBA_TOTAL_v6"
    assert art["n_test_games"] >= 1
    assert art["gate"]["selected"] == ["shrink|off=1.00|def=1.00", "shrink|off=1.00|def=1.00"]
    assert art["gate"]["significantly_worse"] == []
    assert {"mae_vs_close", "mae_vs_final"} <= set(art["gate"]["significant_gains"])



def test_nba_totals_t3_ot48_sos_ridge_ingest_backfill_and_gate(tmp_path: Path) -> None:
    """T3: OT/48 normalization of the cloud totals SOS ridge (joint gate validation/nba_totals_t1t3_joint_oos_results.json).

    1. nba_ot48_factor: None/0 -> 1.0, n_ot -> 48/(48+5 n_ot).
    2. Production build_nba_off_def_design(ot48=True) == the harness _ot_build (scripts/eval_nba_totals_ot48_oos.py).
    3. n_ot unknown (None) everywhere -> ot48=True is bit-identical to the pre-T3 design (f = 1).
    4. Parser: n_ot = linescore periods - 4 cross-checked with status.period; any mismatch -> None.
    5. init_db migration is idempotent and keeps every legacy row (n_ot NULL, n_ot_checked 0).
    6. Backfill: pre-T3 dates re-fetched once, <= 20 per sync, failures retried.
    7. Gate: OT48 active only at >= 99% coverage; apply_nba_cloud_ridge passes it to the totals ridge only.
    """
    import json
    import sqlite3
    from datetime import date as _date, timedelta

    import numpy as np
    import pytest

    import ingestors.stats_nba as sn
    import scripts.eval_nba_totals_ot48_oos as ot
    from db.database import db_session, init_db
    from engine.ridge_ratings import build_nba_off_def_design, fit_nba_off_def_design, nba_ot48_factor

    # 1) factor
    assert nba_ot48_factor(None) == 1.0 and nba_ot48_factor(0) == 1.0
    assert nba_ot48_factor(1) == pytest.approx(48.0 / 53.0) and nba_ot48_factor(2) == pytest.approx(48.0 / 58.0)

    # Deterministic season fixture with overtime finals
    rng = np.random.default_rng(3)
    names = ["Boston Celtics", "Miami Heat", "Denver Nuggets", "Utah Jazz", "Dallas Mavericks", "Phoenix Suns"]
    games = []
    for i in range(80):
        h, a = names[i % 6], names[(i + 1 + i // 6) % 6]
        if h == a:
            continue
        n_ot = int(rng.choice([0, 0, 0, 0, 0, 0, 0, 0, 1, 2]))
        games.append({
            "game_date": (_date(2026, 10, 22) + timedelta(days=i)).isoformat(), "home_team": h, "away_team": a,
            "home_score": int(rng.integers(100, 130)) + 7 * n_ot, "away_score": int(rng.integers(100, 130)) + 6 * n_ot,
            "home_3pm": int(rng.integers(8, 20)), "home_3pa": int(rng.integers(30, 45)),
            "away_3pm": int(rng.integers(8, 20)), "away_3pa": int(rng.integers(30, 45)),
            "is_neutral": 0, "n_ot": n_ot,
        })
    assert any(g["n_ot"] for g in games)
    pace = {n: 98.0 + k for k, n in enumerate(names)}

    # 2) parity with the joint-gate harness transform
    prod = build_nba_off_def_design(games, pace, 0.60, ot48=True)
    harn = ot._ot_build(force_f1=False)(games, pace, 0.60)
    for k in ("o", "d", "home", "age", "order"):
        assert np.array_equal(np.asarray(prod[k]), np.asarray(harn[k]))
    assert float(np.max(np.abs(np.asarray(prod["y"]) - np.asarray(harn["y"])))) == 0.0
    r_prod = fit_nba_off_def_design(prod, alpha=5.0)
    r_harn = fit_nba_off_def_design(harn, alpha=5.0)
    assert r_prod == r_harn and r_prod
    raw = build_nba_off_def_design(games, pace, 0.60)
    assert float(np.mean(prod["y"])) == pytest.approx(float(np.mean(raw["y"])), abs=1e-9)  # re-leveled
    assert float(np.max(np.abs(np.asarray(prod["y"]) - np.asarray(raw["y"])))) > 0.5  # OT rows moved

    # 3) unknown n_ot -> f = 1 -> exactly the pre-T3 design
    unk = [{**g, "n_ot": None} for g in games]
    d_unk = build_nba_off_def_design(unk, pace, 0.60, ot48=True)
    assert np.array_equal(np.asarray(d_unk["y"]), np.asarray(raw["y"]))
    assert fit_nba_off_def_design(d_unk, alpha=5.0) == fit_nba_off_def_design(raw, alpha=5.0)

    # 4) parser
    def _ls(n):
        return [{"value": 25.0 + j} for j in range(n)]

    def _ev(eid, hp, ap, period, hs="118", as_="114"):
        comp = {
            "status": {"type": {"completed": True}, **({"period": period} if period is not None else {})},
            "competitors": [
                {"homeAway": "home", "team": {"displayName": "Boston Celtics"}, "score": hs, **({"linescores": _ls(hp)} if hp is not None else {})},
                {"homeAway": "away", "team": {"displayName": "Miami Heat"}, "score": as_, **({"linescores": _ls(ap)} if ap is not None else {})},
            ],
        }
        return {"id": eid, "season": {"year": 2027, "type": 2}, "competitions": [comp]}

    cases = {"reg": (4, 4, 4, 0), "ot1": (5, 5, 5, 1), "ot2": (6, 6, 6, 2), "period_mismatch": (5, 5, 4, None),
             "len_mismatch": (5, 4, 5, None), "short": (3, 3, 3, None), "no_ls": (None, None, 4, None), "no_period": (5, 5, None, None)}
    parsed = {r["espn_event_id"]: r["n_ot"] for r in sn.parse_espn_nba_scoreboard_results(
        [_ev(k, hp, ap, per) for k, (hp, ap, per, _) in cases.items()], "2026-12-03")}
    assert parsed == {k: v[3] for k, v in cases.items()}

    # 5) idempotent migration on a legacy DB (pre-T3 tables), no row deleted
    db_file = tmp_path / "legacy.db"
    con = sqlite3.connect(db_file)
    con.executescript("""
        CREATE TABLE nba_game_results (espn_event_id TEXT PRIMARY KEY, season INTEGER NOT NULL, game_date TEXT NOT NULL,
            home_team TEXT NOT NULL, away_team TEXT NOT NULL, home_score INTEGER NOT NULL, away_score INTEGER NOT NULL,
            home_3pm INTEGER, home_3pa INTEGER, away_3pm INTEGER, away_3pa INTEGER,
            is_neutral INTEGER NOT NULL DEFAULT 0 CHECK (is_neutral IN (0, 1)), updated_at TEXT NOT NULL);
        CREATE TABLE nba_results_fetch_log (game_date TEXT PRIMARY KEY, n_final INTEGER NOT NULL, fetched_at TEXT NOT NULL);
    """)
    today = _date(2026, 12, 14)
    legacy_dates = [today - timedelta(days=k) for k in range(1, 53)]  # 52 pre-T3 game dates
    for d in legacy_dates:
        con.execute("INSERT INTO nba_game_results VALUES (?,2027,?, 'Boston Celtics','Miami Heat',110,100,10,30,9,30,0,'x')",
                    (f"e{d.isoformat()}", d.isoformat()))
        con.execute("INSERT INTO nba_results_fetch_log VALUES (?, 1, '2026-12-01T00:00:00+00:00')", (d.isoformat(),))
    con.commit()
    con.close()
    init_db(db_path=db_file)
    init_db(db_path=db_file)
    with db_session(db_path=db_file, read_only=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM nba_game_results WHERE n_ot IS NULL").fetchone()[0] == 52
        assert conn.execute("SELECT COUNT(*) FROM nba_results_fetch_log WHERE n_ot_checked = 0").fetchone()[0] == 52

    # 6) backfill: <= 20 pre-T3 dates per sync (+ the regular last-2-days refresh), each successfully re-fetched once
    calls: list[str] = []
    legacy_iso = {d.isoformat() for d in legacy_dates}
    fail_once = {legacy_dates[5].isoformat()}

    def _fake(d):
        calls.append(d.isoformat())
        if d.isoformat() in fail_once:
            fail_once.discard(d.isoformat())
            return None
        if d.isoformat() not in legacy_iso:
            return []  # no games before the fixture's season start
        return [_ev(f"e{d.isoformat()}", 5 if d.day % 7 == 0 else 4, 5 if d.day % 7 == 0 else 4, 5 if d.day % 7 == 0 else 4)]

    covs = []
    for _ in range(5):
        calls.clear()
        stored = sn.sync_espn_nba_season_results(db_path=db_file, today_et=today, fetch_day=_fake)
        # pre-T3 dates re-fetched for n_ot (dates never logged before Oct 23 are the regular incremental fetch)
        backfill = [c for c in calls if c in legacy_iso and (today - _date.fromisoformat(c)).days > 2]
        assert len(backfill) <= sn.NBA_OT_BACKFILL_MAX_DATES
        covs.append(sn.nba_ot48_coverage(stored))
    assert [c["active"] for c in covs] == [False, False, True, True, True]
    # sync 1: last 2 days (regular) + 20 backfill, one of them failed (retried later) -> 21/52 known
    assert covs[0]["coverage"] == pytest.approx(21 / 52, abs=1e-4)
    assert covs[1]["coverage"] == pytest.approx(41 / 52, abs=1e-4)
    assert covs[-1]["coverage"] == 1.0
    assert calls and not [c for c in calls if c in legacy_iso and (today - _date.fromisoformat(c)).days > 2]  # done
    with db_session(db_path=db_file, read_only=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM nba_game_results").fetchone()[0] == 52
        assert conn.execute("SELECT COUNT(*) FROM nba_game_results WHERE n_ot = 1").fetchone()[0] == sum(1 for d in legacy_dates if d.day % 7 == 0)

    # 7) 99% gate and apply_nba_cloud_ridge wiring (totals ridge only)
    cov = sn.nba_ot48_coverage
    assert cov([{"n_ot": 0}] * 99 + [{"n_ot": None}])["active"] is True
    assert cov([{"n_ot": 0}] * 98 + [{"n_ot": None}] * 2)["active"] is False
    assert cov([])["active"] is False
    assert sn.NBA_OT48_MIN_COVERAGE == 0.99

    recs = [{"sport": "NBA", "team": n, "off_metric": 114.0 + k, "def_metric": 116.0 - k, "net_metric": round(2.0 * k - 2.0, 2),
             "pace_or_tempo": pace[n], "rest_days": 1} for k, n in enumerate(names)]

    def _apply(res):
        rr = json.loads(json.dumps(recs))
        sn.apply_nba_cloud_ridge(rr, res)
        return {r["team"]: (r["net_metric"], r["off_metric"], r["def_metric"]) for r in rr}

    full = _apply(games)  # 100% known -> OT48 active
    unk_ = _apply(unk)  # 0% known -> f = 1
    almost = [dict(g) for g in games]
    for g in almost[: max(1, len(almost) // 50)]:
        g["n_ot"] = None  # ~2% unknown -> below 99% -> f = 1 for every final
    below = _apply(almost)
    assert below == unk_  # never mixes normalized and unnormalized finals
    assert {t: v[0] for t, v in full.items()} == {t: v[0] for t, v in unk_.items()}  # Net ridge / spreads untouched
    assert any(abs(full[t][1] - unk_[t][1]) > 1e-6 or abs(full[t][2] - unk_[t][2]) > 1e-6 for t in names)


def test_nhl_b2b_offdef_gate_rejected_and_production_split_untouched() -> None:
    """§12.5 gate (validation/nhl_b2b_offdef_rebalance_oos_results.json): rejected; production B2B split stays 1.00 / 0.35."""
    from config.settings import settings
    from engine.fair_line import NHL_REG_SCALE, calculate_nhl_fair_line
    from scripts.eval_nhl_b2b_offdef_oos import lambdas

    report = json.loads((Path(__file__).resolve().parents[1] / "validation" / "nhl_b2b_offdef_rebalance_oos_results.json").read_text())
    assert report["baseline"] == "PROD_NHL_B2B_v1"
    assert report["decision"]["decision"] == "REJECTED"
    for lag in ("lag2_primary", "lag1_sensitivity"):
        res = report[lag]
        par = res["parity_vs_production"]
        assert par["n_rows_checked"] >= 3000
        assert all(v == 0.0 for k, v in par.items() if k.startswith("max_abs"))
        assert res["margin_invariant"]["max_abs_dmargin_unrounded_all_arms"] < 1e-12
        assert res["n_test_b2b"] >= 300
        assert [f["selected_b_def"] for f in res["folds"]] == [0.35, 0.675]
        assert res["decision"]["decision"] == "REJECTED"
    assert report["track3_parity_lag1"]["max_abs_diff_mae_final"] == 0.0
    assert report["tier2_edge_threshold_production"] == 0.52

    # Production split unchanged: own lambda -1.00*pen, opponent +0.35*pen (unconfirmed goalie, pen 0.24)
    assert (settings.nhl_b2b_penalty, settings.nhl_b2b_skater_only_penalty) == (0.24, 0.12)
    rest = calculate_nhl_fair_line(
        {"team": "A", "off_metric": 3.05, "def_metric": 3.05, "rest_days": 0},
        {"team": "B", "off_metric": 3.05, "def_metric": 3.05, "rest_days": 1},
        league_avg_goals=3.05,
    )
    fresh = calculate_nhl_fair_line(
        {"team": "A", "off_metric": 3.05, "def_metric": 3.05, "rest_days": 1},
        {"team": "B", "off_metric": 3.05, "def_metric": 3.05, "rest_days": 1},
        league_avg_goals=3.05,
    )
    assert abs((fresh.components["lambda_home"] - rest.components["lambda_home"]) - 1.00 * 0.24 * NHL_REG_SCALE) < 2e-3
    assert abs((rest.components["lambda_away"] - fresh.components["lambda_away"]) - 0.35 * 0.24 * NHL_REG_SCALE) < 2e-3
    # Harness baseline arm reproduces production on that game
    row = {"ho": 3.05, "hd": 3.05, "ao": 3.05, "ad": 3.05, "hb": 1, "ab": 0, "hi": 0.0, "ai": 0.0}
    lh, la, ft = lambdas(row, 0.35)
    assert (lh, la, ft) == (rest.components["lambda_home"], rest.components["lambda_away"], rest.fair_total)


def test_meta_signal_index_counts_pick_value_by_day_without_extra_kv_keys():
    """F3 option A: meta.json carries a compact signal index + Pick/Valor counts per local day."""
    from scripts.export_static import build_signal_index

    payloads = {
        "moneyline": {
            "signals": [
                {"game_id": "g1", "commence_time": "2026-12-20T18:00:00Z", "sport": "NFL", "verdict": "PICK"},
                # 03:00Z on the 21st is still the 20th in Mexico City (UTC-6)
                {"game_id": "g2", "commence_time": "2026-12-21T03:00:00Z", "sport": "NBA", "verdict": "MAYBE"},
                {"game_id": "g3", "commence_time": "2026-12-21T03:00:00Z", "sport": "NBA", "verdict": "PICK",
                 "injury_shock": True},
            ]
        },
        "spreads_1h": {
            "signals": [{"game_id": "g1", "commence_time": "2026-12-20T18:00:00Z", "sport": "NFL", "verdict": "SKIP"}]
        },
    }
    index = build_signal_index(payloads)
    assert index["version"] == 1
    assert index["rows"] == [
        ["g1", "2026-12-20T18:00:00Z", "NFL", "moneyline", "P"],
        ["g2", "2026-12-21T03:00:00Z", "NBA", "moneyline", "M"],
        ["g3", "2026-12-21T03:00:00Z", "NBA", "moneyline", "S"],
        ["g1", "2026-12-20T18:00:00Z", "NFL", "spreads_1h", "S"],
    ]
    assert index["pick_value_by_day"] == {"2026-12-20": {"pick": 1, "value": 1}}


def test_quiniela_gates_oos_results_and_promotions() -> None:
    """Locks Gate 1 (ht_ft REJECTED) and Gate 2 (total_fgs & total_tds -> market_novig, zero None in PRODUCTION_FEATURE_SETS)."""
    import json
    from pathlib import Path

    from engine.quiniela import load_calibration_artifact
    from scripts.train_quiniela_models import PRODUCTION_FEATURE_SETS

    rep = json.loads(Path("validation/quiniela_gates_oos_results.json").read_text(encoding="utf-8"))
    assert rep["n_test"] == 1633
    assert rep["test_seasons"] == [2021, 2022, 2023, 2024, 2025, 2026]
    assert rep["bootstrap"]["B"] == 4000
    assert rep["parity"]["stats_nfl_shrinkage"]["pass"] is True
    assert rep["parity"]["stats_nfl_shrinkage"]["max_abs_diff_td_pg"] == 0.0
    assert rep["parity"]["stats_nfl_shrinkage"]["max_abs_diff_td_share"] == 0.0
    assert rep["parity"]["wf_2021_2025_baseline"]["pass"] is True
    assert rep["parity"]["engine_live"]["pass"] is True

    # Gate 1 rejected (upper CI95 > +0.001 for both candidates)
    assert rep["gate1_ht_ft"]["verdict"] == "REJECTED"
    assert rep["gate1_ht_ft"]["winner"] is None

    # Gate 2 promoted market_novig for both total_fgs and total_tds (simplest qualifying, zero team-feature skew)
    assert rep["gate2_total_fgs"]["verdict"] == "PROMOTE"
    assert rep["gate2_total_fgs"]["winner"] == "market_novig"
    assert rep["gate2_total_tds"]["verdict"] == "PROMOTE"
    assert rep["gate2_total_tds"]["winner"] == "market_novig"

    # Zero None entries left in PRODUCTION_FEATURE_SETS
    assert all(v is not None for v in PRODUCTION_FEATURE_SETS.values())
    assert PRODUCTION_FEATURE_SETS["total_fgs"] == "market_novig"
    assert PRODUCTION_FEATURE_SETS["total_tds"] == "market_novig"
    assert PRODUCTION_FEATURE_SETS["ht_ft"] == "market_novig"

    load_calibration_artifact.cache_clear()
    art = load_calibration_artifact()
    assert art["models"]["total_tds"]["residual_ridge"]["feature_names"] == []
    assert art["models"]["total_fgs"]["residual_ridge"]["feature_names"] == ["mkt_total", "abs_mkt_margin"]
    assert art["models"]["total_fgs"]["train_window"] == "recent_3y"
    assert art["models"]["total_tds"]["cmp_nu"] > 1.0
    assert art["models"]["total_fgs"]["cmp_nu"] > 1.0
    assert art["models"]["ht_ft"]["coherence_mode"] == "simple_proportional"


def test_quiniela_htft_axiomatic_coherence_zero_violations() -> None:
    """Product honesty decision (Gate 1 edge gate remains REJECTED):
    simple_proportional + dev_1h removal guarantees 0 axiomatic violations and
    exact invariance to 1H spread divergence across extreme synthetic and real Semana 15 slates,
    while leaving all other 7 questions untouched.
    """
    from engine.quiniela import compute_nfl_quiniela_game, load_calibration_artifact

    load_calibration_artifact.cache_clear()
    art = load_calibration_artifact()
    assert art["models"]["ht_ft"]["coherence_mode"] == "simple_proportional"

    # 1. Synthetic extreme spreads, totals, and 1H spread divergences (±6.0 pts from 0.53 * full)
    for sp in (-17.5, -13.5, -7.0, -3.0, 0.0, 1.5, 3.5, 11.5, 17.5):
        for tot in (33.5, 44.5, 58.5):
            base = compute_nfl_quiniela_game(
                game_id=f"syn_{sp}_{tot}_base",
                home_team="Philadelphia Eagles",
                away_team="Seattle Seahawks",
                commence_time="2026-12-20T18:00:00+00:00",
                fair_home_spread=sp,
                fair_total=tot,
                fair_home_spread_1h=round(sp * 0.53, 2),
                fair_total_1h=round(tot * 0.495, 2),
                market_home_spread=sp,
                market_total=tot,
                market_home_spread_1h=round(sp * 0.53, 2),
                market_total_1h=round(tot * 0.495, 2),
            )
            ph = base["params"]["home_win_prob_pct"]
            h = base["defaults"]["ht_ft"]
            assert round(sum(h), 1) == 100.0
            assert (h[1] + h[3]) <= ph + 0.15, f"AH+HH>{ph} on sp={sp}, tot={tot}: {h}"
            assert (h[1] + h[3] + h[4]) >= ph - 0.15, f"AH+HH+OT<{ph} on sp={sp}, tot={tot}: {h}"

            # dev_1h invariance: shifting 1H spread by ±6.0 must NOT move ht_ft at all
            for delta_1h in (-6.0, 6.0):
                alt = compute_nfl_quiniela_game(
                    game_id=f"syn_{sp}_{tot}_{delta_1h}",
                    home_team="Philadelphia Eagles",
                    away_team="Seattle Seahawks",
                    commence_time="2026-12-20T18:00:00+00:00",
                    fair_home_spread=sp,
                    fair_total=tot,
                    fair_home_spread_1h=round(sp * 0.53 + delta_1h, 2),
                    fair_total_1h=round(tot * 0.495, 2),
                    market_home_spread=sp,
                    market_total=tot,
                    market_home_spread_1h=round(sp * 0.53 + delta_1h, 2),
                    market_total_1h=round(tot * 0.495, 2),
                )
                assert alt["defaults"]["ht_ft"] == h, f"dev_1h leaked into ht_ft on sp={sp}, delta_1h={delta_1h}"

    # 2. Previously violating real Semana 15 matchups (including Seahawks @ Eagles)
    slate = [
        ("Philadelphia Eagles", "Seattle Seahawks", 11.5, 42.5, 4.0, 500.0, -700.0),
        ("Buffalo Bills", "Chicago Bears", -3.0, 44.5, -3.5, -162.0, 136.0),
        ("Carolina Panthers", "Cincinnati Bengals", 3.5, 47.5, 3.0, 160.0, -192.0),
        ("Tennessee Titans", "Indianapolis Colts", 1.5, 40.5, 2.5, 108.0, -128.0),
        ("Los Angeles Rams", "Dallas Cowboys", -3.5, 49.5, -3.5, -205.0, 170.0),
    ]
    for home, away, sp, tot, sp1h, hml, aml in slate:
        res = compute_nfl_quiniela_game(
            game_id=f"s15_{home}_{away}",
            home_team=home,
            away_team=away,
            commence_time="2026-12-20T18:00:00+00:00",
            fair_home_spread=sp,
            fair_total=tot,
            fair_home_spread_1h=sp1h,
            fair_total_1h=round(tot * 0.495, 2),
            market_home_spread=sp,
            market_total=tot,
            market_home_spread_1h=sp1h,
            market_total_1h=round(tot * 0.495, 2),
            home_ml_odds=hml,
            away_ml_odds=aml,
        )
        ph = res["params"]["home_win_prob_pct"]
        h = res["defaults"]["ht_ft"]
        assert round(sum(h), 1) == 100.0
        assert (h[1] + h[3]) <= ph + 0.15, f"{away} @ {home}: AH+HH={h[1]+h[3]:.1f} > {ph}"
        assert (h[1] + h[3] + h[4]) >= ph - 0.15, f"{away} @ {home}: AH+HH+OT={h[1]+h[3]+h[4]:.1f} < {ph}"
        # Other 7 questions remain intact and sum to 100
        for qk in ("winning_margin", "total_tds", "total_points", "total_points_1h", "first_score", "highest_quarter", "total_fgs"):
            assert round(sum(res["defaults"][qk]), 1) == 100.0


def _m03_market(
    line: float,
    *,
    rlm_side: str | None = None,
    sharp_side: str | None = None,
    injury_shock: bool = False,
    line_move: float = 0.0,
    home_odds: float | None = -110.0,
    away_odds: float | None = -110.0,
):
    from engine.market_signals import MarketSignalResult

    return MarketSignalResult(
        bookmaker="consensus",
        opening_home_line=round(line - line_move, 2),
        current_home_line=line,
        line_move=line_move,
        rlm_detected=rlm_side is not None,
        rlm_side=rlm_side,
        sharp_money_detected=sharp_side is not None,
        sharp_side=sharp_side,
        home_bets_pct=70.0,
        away_bets_pct=30.0,
        home_money_pct=35.0,
        away_money_pct=65.0,
        money_diff_pct=35.0 if sharp_side else 0.0,
        injury_shock=injury_shock,
        key_number_crossed=None,
        current_home_odds=home_odds,
        current_away_odds=away_odds,
    )


def _m03_fair(sport: str, fair_home_spread: float):
    from engine.fair_line import FairLineResult

    return FairLineResult(
        sport=sport,
        home_team="Home",
        away_team="Away",
        fair_home_spread=fair_home_spread,
        expected_home_margin=-fair_home_spread,
        fair_total=220.0 if sport == "NBA" else 45.0,
        home_rest_days=2,
        away_rest_days=2,
        rest_adjustment=0.0,
        home_injury_flag=False,
        away_injury_flag=False,
        components={},
    )


def test_m03_spread_market_only_2of3_is_logged_like_totals_and_moneyline() -> None:
    """
    M-03 parity: a spread side with RLM + Sharp Money and the fair pillar off (2/3 "solo mercado") is tier 2 / 0.5u in
    /api/signals/active, so evaluate_matchup must return it (logged to signals_log) with the same verdict reason, for
    fair_edge >= 0 below threshold AND for the model on the other side (fair_edge < 0). Nothing else changes.
    """
    from engine.evaluator import evaluate_matchup as _eval

    game = {"game_id": "m03_u", "sport": "NBA", "home_team": "Detroit Pistons", "away_team": "Boston Celtics", "commence_time": "2026-12-20T00:30:00+00:00"}
    reason = "Sharp Money + RLM coinciden en este lado (sin ventaja en Línea Real) · Apuesta media unidad (0.5u)"

    # (a) fair_edge >= 0 below threshold: away edge = fair_home - current_home = +1.0 < 2.0
    sig = _eval(game, _m03_fair("NBA", 1.5), _m03_market(0.5, rlm_side="away", sharp_side="away", line_move=1.5))
    assert sig is not None
    assert (sig.side_key, sig.tier, sig.stake_units, sig.market) == ("away", 2, 0.5, "spreads")
    assert sig.recommended_side == "Boston Celtics -0.5"
    assert sig.stat_edge == 1.0 and sig.rlm_detected and sig.sharp_money_detected
    assert sig.notes == reason
    assert (sig.side_odds, sig.opp_odds) == (-110.0, -110.0)

    # (b) model on the other side (home edge 3.0 >= 2.0), RLM + Sharp on away: the API leads with away (score 2)
    sig_b = _eval(game, _m03_fair("NBA", -2.5), _m03_market(0.5, rlm_side="away", sharp_side="away", line_move=1.5))
    assert sig_b is not None
    assert (sig_b.side_key, sig_b.tier, sig_b.stake_units) == ("away", 2, 0.5)
    assert sig_b.stat_edge == -3.0  # fair_edge < 0 bucket of the M-03 gate

    # (c) 3/3 (fair + RLM + Sharp on the same side) keeps the unchanged tier 1 / 1.0u path
    sig_c = _eval(game, _m03_fair("NBA", 3.0), _m03_market(0.5, rlm_side="away", sharp_side="away", line_move=1.5))
    assert sig_c is not None and (sig_c.side_key, sig_c.tier, sig_c.stake_units) == ("away", 1, 1.0)

    # (d) RLM and Sharp on different sides, or only one market pillar: not market-only (unchanged)
    assert _eval(game, _m03_fair("NBA", 1.5), _m03_market(0.5, rlm_side="away", sharp_side="home", line_move=1.5)) is None
    assert _eval(game, _m03_fair("NBA", 1.5), _m03_market(0.5, rlm_side="away", line_move=1.5)) is None

    # (e) no real side price -> the API verdict is SKIP (odds missing) -> never logged
    assert _eval(game, _m03_fair("NBA", 1.5), _m03_market(0.5, rlm_side="away", sharp_side="away", line_move=1.5, away_odds=None)) is None

    # (f) Injury Shock: the API shows tier 0 -> no market-only signal
    assert _eval(game, _m03_fair("NBA", 1.5), _m03_market(0.5, rlm_side="away", sharp_side="away", line_move=1.5, injury_shock=True)) is None

    # (g) NFL (fair-only blocked sport) and 1H spreads: 2/3 market-only is still MAYBE/PICK-eligible -> logged
    nfl_game = {**game, "game_id": "m03_nfl", "sport": "NFL", "home_team": "Buffalo Bills", "away_team": "Miami Dolphins"}
    sig_nfl = _eval(nfl_game, _m03_fair("NFL", -3.0), _m03_market(-3.0, rlm_side="home", sharp_side="home", line_move=-1.0))
    assert sig_nfl is not None and (sig_nfl.side_key, sig_nfl.tier, sig_nfl.stake_units) == ("home", 2, 0.5)
    sig_1h = _eval(game, _m03_fair("NBA", 0.5), _m03_market(0.0, rlm_side="away", sharp_side="away", line_move=0.5), market_type="spreads_1h")
    assert sig_1h is not None and (sig_1h.market, sig_1h.tier, sig_1h.stake_units) == ("spreads_1h", 2, 0.5)

    # (h) NHL puck line: edge in no-vig pp; needs BOTH real prices like the API (else odds_missing -> SKIP)
    import dataclasses

    nhl_game = {**game, "game_id": "m03_nhl", "sport": "NHL", "home_team": "Boston Bruins", "away_team": "Toronto Maple Leafs"}
    nhl_fair = dataclasses.replace(
        _m03_fair("NHL", -1.0), fair_total=6.2, components={"lambda_home": 3.6, "lambda_away": 2.6}
    )
    nhl_mkt = _m03_market(-1.5, rlm_side="away", sharp_side="away", home_odds=165.0, away_odds=-195.0)
    sig_nhl = _eval(nhl_game, nhl_fair, nhl_mkt, current_home_ml_prob=52.0)
    assert sig_nhl is not None
    assert (sig_nhl.side_key, sig_nhl.tier, sig_nhl.stake_units) == ("away", 2, 0.5)
    assert sig_nhl.stat_edge < 3.0 and (sig_nhl.side_odds, sig_nhl.opp_odds) == (-195.0, 165.0)
    assert _eval(nhl_game, nhl_fair, dataclasses.replace(nhl_mkt, current_home_odds=None), current_home_ml_prob=52.0) is None


def test_m03_every_actionable_api_signal_exists_in_signals_log(tmp_path: Path) -> None:
    """
    Regression guard (M-03): every signal /api/signals/active shows as actionable (verdict PICK/MAYBE, stake > 0, no
    Injury Shock) must exist in signals_log after run_signal_evaluation, with the same side, tier and stake. Covers
    2/3 market-only spreads with fair_edge >= 0 and < 0, then checks the logged rows get symmetric E-01 CLV and reach
    /api/validation/clv like any other signal.
    """
    from engine.evaluator import run_signal_evaluation
    from engine.fair_line import compute_fair_line_for_game
    from validation.clv_tracker import CLV_METHOD_LINE, LEGACY_CLV_METHOD_LINE_V1

    db_file = tmp_path / "m03_parity.db"
    init_db(db_path=db_file)
    now_u = datetime.now(timezone.utc)
    now_iso = now_u.isoformat()
    tip = now_u + timedelta(hours=6)
    tip_iso = tip.isoformat()
    open_iso = (now_u - timedelta(hours=6)).isoformat()
    curr_iso = (now_u - timedelta(minutes=15)).isoformat()
    games = [
        ("m03_pos", "Detroit Pistons", "Boston Celtics"),
        ("m03_neg", "New York Knicks", "Washington Wizards"),
    ]
    with db_session(db_path=db_file) as conn:
        conn.executemany(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, 'NBA', ?, ?, ?, 'scheduled')",
            [(g, h, a, tip_iso) for g, h, a in games],
        )
        conn.executemany(
            "INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, net_metric, pace_or_tempo, rest_days, injury_flag) VALUES ('NBA', ?, ?, ?, ?, ?, ?, 2, 0)",
            [
                ("Detroit Pistons", now_iso, 111.72, 108.07, 3.65, 99.24),
                ("Boston Celtics", now_iso, 112.13, 106.87, 5.25, 98.19),
                ("New York Knicks", now_iso, 117.5, 108.0, 9.5, 99.0),
                ("Washington Wizards", now_iso, 108.0, 118.5, -10.5, 101.0),
            ],
        )

    def _half(x: float) -> float:
        return round(x * 2.0) / 2.0

    lines: dict[str, float] = {}
    for gid, home, away in games:
        fair = compute_fair_line_for_game("NBA", home, away, db_path=db_file, game_id=gid, commence_time=tip_iso)
        assert fair is not None
        # m03_pos: away fair edge +1.0 (< 2.0) -> 2/3 solo mercado with fair_edge >= 0
        # m03_neg: home fair edge +3.0 (model on home), RLM + Sharp on away -> 2/3 solo mercado with fair_edge < 0
        lines[gid] = _half(fair.fair_home_spread - 1.0) if gid == "m03_pos" else _half(fair.fair_home_spread + 3.0)

    with db_session(db_path=db_file) as conn:
        for gid, _h, _a in games:
            cur = lines[gid]
            conn.executemany(
                """
                INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing)
                VALUES (?, ?, 'consensus', 'spreads', ?, -110, ?, -110, ?, 0)
                """,
                [(gid, open_iso, cur - 1.5, -(cur - 1.5), 1), (gid, curr_iso, cur, -cur, 0)],
            )
            conn.execute(
                """
                INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct)
                VALUES (?, ?, 'action_network', 'spreads', 70.0, 30.0, 35.0, 65.0)
                """,
                (gid, curr_iso),
            )

    client = TestClient(create_app(db_path=db_file))
    actionable: list[dict] = []
    for market in ("spreads", "spreads_1h", "totals", "totals_1h", "moneyline"):
        res = client.get(f"/api/signals/active?market={market}").json()
        for s in res["signals"]:
            if s["verdict"] in ("PICK", "MAYBE") and float(s["stake_units"]) > 0 and not s.get("injury_shock"):
                actionable.append({**s, "_market": market})

    market_only = [
        s for s in actionable
        if s["_market"] == "spreads" and s["confluence_score"] == 2 and not s["confluence_pillars"]["fair_line"]
    ]
    assert {s["game_id"] for s in market_only} == {"m03_pos", "m03_neg"}
    for s in market_only:
        assert (s["side_key"], s["tier"], s["stake_units"]) == ("away", 2, 0.5)
    assert next(s for s in market_only if s["game_id"] == "m03_pos")["stat_edge"] >= 0.0
    assert next(s for s in market_only if s["game_id"] == "m03_neg")["stat_edge"] < 0.0

    run_signal_evaluation(db_path=db_file, send_alerts=False)
    with db_session(db_path=db_file) as conn:
        rows = conn.execute(
            "SELECT game_id, COALESCE(market, 'spreads') AS market, recommended_side, tier, stake_units, notes "
            "FROM signals_log WHERE injury_shock_blocked = 0 AND stake_units > 0"
        ).fetchall()
    logged = {(r["game_id"], r["market"]): dict(r) for r in rows}
    for s in actionable:
        key = (s["game_id"], s["_market"])
        assert key in logged, f"API shows {key} {s['recommended_side']} ({s['verdict']}) but signals_log has no row"
        row = logged[key]
        assert row["recommended_side"] == s["recommended_side"]
        assert (row["tier"], row["stake_units"]) == (s["tier"], s["stake_units"])
        assert row["notes"] == s["verdict_reason"]

    # Close at the same line, then grade: the market-only rows get symmetric E-01 CLV (no legacy v1 rows)
    pre_kick = (tip - timedelta(minutes=5)).isoformat()
    with db_session(db_path=db_file) as conn:
        for gid, _h, _a in games:
            cur = lines[gid]
            conn.execute(
                """
                INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening, is_closing)
                VALUES (?, ?, 'consensus', 'spreads', ?, -110, ?, -110, 0, 0)
                """,
                (gid, pre_kick, cur, -cur),
            )
        conn.execute("UPDATE games SET status = 'final', home_score = 100, away_score = 110")
    update_clv_records(db_path=db_file, now=tip + timedelta(hours=4))
    with db_session(db_path=db_file) as conn:
        graded = conn.execute(
            "SELECT game_id, clv_method, clv_points FROM signals_log WHERE COALESCE(market, 'spreads') = 'spreads'"
        ).fetchall()
    assert {r["game_id"] for r in graded} == {"m03_pos", "m03_neg"}
    for r in graded:
        assert r["clv_method"] == CLV_METHOD_LINE and r["clv_method"] != LEGACY_CLV_METHOD_LINE_V1
        assert r["clv_points"] == 0.0
    clv = client.get("/api/validation/clv?market=spreads").json()
    assert {r["game_id"] for r in clv["recent_signals"]} >= {"m03_pos", "m03_neg"}

    # The pre-registered M-03 gate picks up exactly these rows (n = 2 < 30 -> no decision yet)
    import sqlite3

    from scripts.eval_m03_market_only_gate import evaluate_rows, load_population

    conn = sqlite3.connect(db_file)
    try:
        pop = load_population(conn)
    finally:
        conn.close()
    assert {r["game_id"] for r in pop} == {"m03_pos", "m03_neg"}
    gate = evaluate_rows(pop, b=200)
    assert gate["status"] == "insufficient_sample" and gate["n_graded"] == 2
    assert gate["blocks"]["points"]["fair_edge_ge_0"]["n"] == 1 and gate["blocks"]["points"]["fair_edge_lt_0"]["n"] == 1


def test_m03_gate_decision_rule_is_mechanical() -> None:
    """The pre-registered M-03 rule: n >= 30, game-day bootstrap CI; block only if the CI upper bound < 0."""
    from scripts.eval_m03_market_only_gate import evaluate_rows

    def _rows(clvs: list[float], edge: float, sport: str = "NBA", method: str = "line_novig_sym_v2") -> list[dict]:
        return [
            {
                "id": i,
                "game_id": f"g{i}",
                "market": "spreads",
                "stat_edge": edge,
                "clv_points": c,
                "clv_method": method,
                "timestamp": f"2026-12-{1 + i % 10:02d}T12:00:00+00:00",
                "sport": sport,
                "commence_time": f"2026-12-{1 + i % 10:02d}T23:00:00+00:00",
            }
            for i, c in enumerate(clvs)
        ]

    neg = _rows([-0.5 - 0.01 * (i % 7) for i in range(30)], edge=-1.0)
    res = evaluate_rows(neg, b=500)
    assert res["status"] == "BLOCK"
    assert res["blocks"]["points"]["fair_edge_lt_0"]["decision"] == "block"
    assert res["blocks"]["points"]["fair_edge_ge_0"]["decision"] == "insufficient_sample"
    assert res["blocks"]["points"]["all"]["ci95"][1] < 0

    pos = _rows([0.4 + 0.02 * (i % 5) for i in range(30)], edge=0.5)
    assert evaluate_rows(pos, b=500)["blocks"]["points"]["fair_edge_ge_0"]["decision"] == "keep_positive"

    mixed = _rows([(-1.0 if i % 2 else 1.0) for i in range(30)], edge=0.5)
    assert evaluate_rows(mixed, b=500)["blocks"]["points"]["all"]["decision"] == "keep_inconclusive"

    assert evaluate_rows(_rows([-0.5] * 29, edge=-1.0), b=500)["status"] == "insufficient_sample"
    # Looks are fixed: 45 rows are evaluated at the n = 30 look (chronological first 30)
    assert evaluate_rows(_rows([0.1] * 45, edge=1.0), b=200)["blocks"]["points"]["all"]["n_used"] == 30
    # Legacy v1 CLV or a points method on an NHL row -> fix the data, no decision
    assert evaluate_rows(_rows([0.1] * 30, edge=1.0, method="line_novig_v1"), b=200)["status"] == "FAIL_PRECONDITIONS"
    assert evaluate_rows(_rows([0.1] * 30, edge=1.0, sport="NHL"), b=200)["status"] == "FAIL_PRECONDITIONS"


def _m03_tml_rows(
    clvs: list[float],
    edge: float,
    market: str = "totals",
    sport: str = "NBA",
    method: str | None = None,
    start_id: int = 0,
    month: str = "2027-01",
) -> list[dict]:
    if method is None:
        method = "ml_novig_prob_v1" if market == "moneyline" else "line_novig_sym_v2"
    return [
        {
            "id": start_id + i,
            "game_id": f"{market}{start_id + i}",
            "market": market,
            "stat_edge": edge,
            "clv_points": c,
            "clv_method": method,
            "timestamp": f"{month}-{1 + i % 10:02d}T12:00:00+00:00",
            "sport": sport,
            "commence_time": f"{month}-{1 + i % 10:02d}T23:00:00+00:00",
        }
        for i, c in enumerate(clvs)
    ]


def test_m03_totals_ml_gate_decision_rule_is_mechanical() -> None:
    """Totals / Moneyline M-03 gate: same rule as spreads, each market (and unit) evaluated on its own."""
    from scripts.eval_m03_market_only_gate_totals_ml import evaluate_rows

    # Moneyline clearly negative -> blocks only Moneyline; totals stay open with n < 30
    ml_neg = _m03_tml_rows([-1.0 - 0.05 * (i % 7) for i in range(30)], edge=-2.0, market="moneyline")
    tot_few = _m03_tml_rows([-3.0] * 29, edge=-1.0, market="totals", start_id=100)
    res = evaluate_rows(ml_neg + tot_few, b=500)
    ml = res["markets"]["moneyline"]
    assert ml["status"] == "BLOCK" and ml["blocks"]["pp"]["fair_edge_lt_0"]["decision"] == "block"
    assert ml["blocks"]["pp"]["fair_edge_ge_0"]["decision"] == "insufficient_sample"
    assert res["markets"]["totals"]["status"] == "insufficient_sample"
    assert res["markets"]["totals"]["blocks"]["points"]["all"]["n"] == 29

    # NHL totals (goals) never pool with NBA/NFL totals (points)
    nhl = _m03_tml_rows([0.2 + 0.01 * (i % 3) for i in range(30)], edge=0.3, sport="NHL", start_id=200)
    nba = _m03_tml_rows([-2.0] * 10, edge=0.3, start_id=300)
    tot = evaluate_rows(nhl + nba, b=500)["markets"]["totals"]
    assert tot["blocks"]["nhl_goals"]["unit"] == "goals" and tot["blocks"]["nhl_goals"]["all"]["n"] == 30
    assert tot["blocks"]["nhl_goals"]["fair_edge_ge_0"]["decision"] == "keep_positive"
    assert tot["blocks"]["points"]["all"]["n"] == 10 and tot["status"] == "KEEP"

    # totals_1h pools with full-game totals; mixed CLV -> keep, claim nothing
    mixed = _m03_tml_rows([(-1.0 if i % 2 else 1.0) for i in range(30)], edge=0.5, market="totals_1h", start_id=400)
    assert evaluate_rows(mixed, b=500)["markets"]["totals"]["blocks"]["points"]["all"]["decision"] == "keep_inconclusive"

    # Fixed looks: 45 rows -> evaluated at the n = 30 look; rows before the seen-data cutoff are reported, not filtered
    seen = _m03_tml_rows([0.1] * 10, edge=1.0, start_id=500, month="2026-12")
    later = _m03_tml_rows([0.1] * 35, edge=1.0, start_id=600)
    e = evaluate_rows(seen + later, b=200)["markets"]["totals"]["blocks"]["points"]["all"]
    assert e["n_used"] == 30 and e["n_used_before_registration"] == 10 and e["n_before_registration"] == 10

    # A single big loser / ROI never blocks: only the CI of the mean at a look does
    one_bad = _m03_tml_rows([0.3] * 29 + [-15.44], edge=-1.0, market="moneyline", start_id=700)
    assert evaluate_rows(one_bad, b=500)["markets"]["moneyline"]["status"] != "BLOCK"

    # Preconditions per market: a points method on a Moneyline row (or legacy v1 on totals) -> fix the data, no decision
    bad_ml = _m03_tml_rows([0.1] * 30, edge=1.0, market="moneyline", method="line_novig_sym_v2", start_id=800)
    out = evaluate_rows(bad_ml + nhl, b=200)
    assert out["markets"]["moneyline"]["status"] == "FAIL_PRECONDITIONS"
    assert out["markets"]["totals"]["status"] == "KEEP"
    legacy = _m03_tml_rows([0.1] * 30, edge=1.0, method="line_novig_v1", start_id=900)
    assert evaluate_rows(legacy, b=200)["markets"]["totals"]["status"] == "FAIL_PRECONDITIONS"


def test_m03_totals_ml_gate_population_sql(tmp_path: Path) -> None:
    """The population is exactly the 2/3 market-only totals / ML rows, pre-game, never spreads or other tiers."""
    import sqlite3

    from db.database import init_db
    from scripts.eval_m03_market_only_gate_totals_ml import evaluate_rows, load_population

    tmp = tmp_path / "m03_tml.db"
    init_db(db_path=tmp)
    conn = sqlite3.connect(tmp)
    try:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) "
            "VALUES ('g1', 'NBA', 'H', 'A', '2027-01-05T23:00:00+00:00', 'final')"
        )
        base = (
            "INSERT INTO signals_log (game_id, timestamp, fair_line, market_line_at_signal, stat_edge, rlm_detected, "
            "sharp_money_detected, recommended_side, stake_units, closing_line, clv_points, tier, bookmaker, "
            "injury_shock_blocked, notes, market, clv_method) VALUES (?, ?, 0, 0, ?, ?, ?, ?, ?, 0, ?, ?, 'x', ?, '', ?, ?)"
        )
        pre, post = "2027-01-05T20:00:00+00:00", "2027-01-05T23:30:00+00:00"
        conn.executemany(
            base,
            [
                ("g1", pre, -0.6, 1, 1, "UNDER 226.5", 0.5, 3.66, 2, 0, "totals", "line_novig_sym_v2"),  # in
                ("g1", pre, 0.8, 1, 1, "X ML (+105)", 0.5, 0.19, 2, 0, "moneyline", "ml_novig_prob_v1"),  # in
                ("g1", pre, -1.0, 1, 1, "UNDER 110.5", 0.5, None, 2, 0, "totals_1h", None),  # in, pending
                ("g1", pre, 4.0, 0, 0, "OVER 230.5", 0.5, 1.0, 2, 0, "totals", "line_novig_sym_v2"),  # fair-only
                ("g1", pre, 4.0, 1, 1, "OVER 230.5", 1.0, 1.0, 1, 0, "totals", "line_novig_sym_v2"),  # 3/3
                ("g1", pre, -1.0, 1, 1, "A +1.5", 0.5, 0.5, 2, 0, "spreads", "line_novig_sym_v2"),  # spreads gate
                ("g1", pre, -1.0, 1, 1, "UNDER 226.5", 0.0, 0.5, 2, 1, "totals", "line_novig_sym_v2"),  # shock
                ("g1", post, -1.0, 1, 1, "UNDER 226.5", 0.5, 0.5, 2, 0, "totals", "line_novig_sym_v2"),  # post-tip
            ],
        )
        conn.commit()
        pop = load_population(conn)
    finally:
        conn.close()
    assert sorted(r["market"] for r in pop) == ["moneyline", "totals", "totals_1h"]
    res = evaluate_rows(pop, b=200)
    assert res["markets"]["totals"]["n_population"] == 2 and res["markets"]["totals"]["n_pending"] == 1
    assert res["markets"]["moneyline"]["n_graded"] == 1
    assert all(m["status"] == "insufficient_sample" for m in res["markets"].values())


def test_2of3_fair_plus_market_ev_nonpositive_copy_states_real_stake() -> None:
    """
    2/3 with the fair pillar and EV <= 0 is MAYBE with the tier-1 0.75u stake in /api/signals/active and signals_log.
    Its copy used to say «Evalúa media unidad (0.5u)»; it must state the real 0.75u. Stake and verdict are unchanged.
    """
    from engine.evaluator import evaluate_total_matchup
    from engine.probability import compute_moneyline_verdict, compute_signal_verdict, compute_total_verdict

    def _check(prob) -> None:
        assert prob.verdict == "MAYBE" and prob.ev_pct <= 0.0
        assert prob.verdict_reason == "2 de 3 pilares a favor pero el momio actual reduce el EV · Evalúa mejor momio (0.75u)"
        assert prob.confidence_label == "Hay valor · 0.75u" and "· 0.75u (" in prob.confluence_label
        assert "0.5u" not in prob.verdict_reason + prob.confidence_label + prob.confluence_label

    common = dict(injury_shock=False, rlm_detected=True, sharp_money_detected=False, tier=1, fair_edge_ok=True)
    _check(
        compute_signal_verdict(
            sport="NBA", side_fair_line=1.0, side_market_line=3.5, side_odds=-400.0,
            recommended_side_injured=False, opening_side_line=3.5, **common,
        )
    )
    _check(
        compute_total_verdict(
            sport="NBA", fair_total=220.0, market_total=226.0, side="under", side_odds=-400.0,
            any_team_injured=False, opening_total=226.0, **common,
        )
    )
    _check(compute_moneyline_verdict(win_prob_pct=60.0, side_odds=-400.0, recommended_side_injured=False, **common))

    # EV+ 2/3 keeps its wording and the same 0.75u
    ev_pos = compute_signal_verdict(
        sport="NBA", side_fair_line=-1.0, side_market_line=3.5, side_odds=110.0,
        recommended_side_injured=False, opening_side_line=3.5, **common,
    )
    assert ev_pos.verdict == "PICK" and ev_pos.verdict_reason.endswith("Pick recomendado (0.75u)")

    # The logged stake is the same 0.75u the copy now states (and the notes are the verdict reason)
    game = {"game_id": "copy_075", "sport": "NBA", "home_team": "H", "away_team": "A", "commence_time": "2026-12-20T00:30:00+00:00"}
    sig = evaluate_total_matchup(game, _m03_fair("NBA", -3.0), _m03_market(226.0, rlm_side="under", away_odds=-400.0))
    assert sig is not None and sig.tier == 1 and sig.stake_units == 0.75
    assert sig.notes == "2 de 3 pilares a favor pero el momio actual reduce el EV · Evalúa mejor momio (0.75u)"
def test_quiniela_exact_pmf_defaults_and_opening_lines() -> None:
    """Defaults must come directly from exact PMFs (zero MC jitter across n_sims) and expose opening lines."""
    import numpy as np

    from engine.quiniela import _round_probs_to_100, compute_nfl_quiniela_game

    common = dict(
        game_id="nfl_exact_pmf",
        home_team="Minnesota Vikings",
        away_team="Detroit Lions",
        commence_time="2026-12-21T01:20:00+00:00",
        fair_home_spread=-2.0,
        fair_total=45.5,
        fair_home_spread_1h=-1.0,
        fair_total_1h=22.5,
        opening_home_spread=1.5,
        opening_total=46.5,
        market_home_spread=-4.5,
        market_total=45.0,
        home_ml_odds=-210,
        away_ml_odds=175,
        is_indoor=True,
    )
    a = compute_nfl_quiniela_game(**common, n_sims=100)
    b = compute_nfl_quiniela_game(**common, n_sims=1_000_000)
    assert a["defaults"] == b["defaults"]
    assert a["params"]["opening_home_spread"] == 1.5
    assert a["params"]["opening_total"] == 46.5
    assert a["params"]["market_home_spread"] == -4.5
    assert a["params"]["market_total"] == 45.0

    # Verify winning_margin defaults match exact margin PMF band sums
    m_min = a["pmfs"]["margin_min"]
    m_pmf = np.asarray(a["pmfs"]["margin"], dtype=np.float64)
    m_grid = np.arange(m_min, m_min + len(m_pmf))
    expected_wm = _round_probs_to_100(
        [
            float(np.sum(m_pmf[(m_grid <= -1) & (m_grid >= -4)])),
            float(np.sum(m_pmf[(m_grid <= -5) & (m_grid >= -9)])),
            float(np.sum(m_pmf[m_grid <= -10])),
            float(np.sum(m_pmf[(m_grid >= 1) & (m_grid <= 4)])),
            float(np.sum(m_pmf[(m_grid >= 5) & (m_grid <= 9)])),
            float(np.sum(m_pmf[m_grid >= 10])),
        ]
    )
    assert a["defaults"]["winning_margin"] == expected_wm


def test_quiniela_api_aligns_moneyline_book_priority_and_ignores_nulls(tmp_path: Path) -> None:
    """GET /api/quiniela/nfl must reuse _load_moneyline_snapshots_ro (book priority + NOT NULL + UTC)."""
    from datetime import datetime, timedelta, timezone

    from fastapi.testclient import TestClient

    from api.server import create_app
    from db.database import db_session, init_db
    from engine.quiniela import devig_moneyline_home_prob

    db_file = tmp_path / "q_ml.db"
    init_db(db_path=db_file)
    future = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()
    t_old = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    t_new = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()

    with db_session(db_path=db_file, read_only=False) as conn:
        conn.execute(
            """
            INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, is_indoor)
            VALUES ('g_qml', 'NFL', 'Minnesota Vikings', 'Detroit Lions', ?, 'scheduled', 1)
            """,
            (future,),
        )
        for team, off_m, def_m in (("Minnesota Vikings", 0.05, -0.02), ("Detroit Lions", 0.04, 0.01)):
            conn.execute(
                """
                INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, pace_or_tempo)
                VALUES ('NFL', ?, ?, ?, ?, 62.0)
                """,
                (team, t_new, off_m, def_m),
            )
        conn.execute(
            """
            INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening)
            VALUES ('g_qml', ?, 'pinnacle', 'spreads', 1.5, -110, -1.5, -110, 1),
                   ('g_qml', ?, 'pinnacle', 'spreads', -4.5, -110, 4.5, -110, 0),
                   ('g_qml', ?, 'pinnacle', 'totals', 46.5, -110, 46.5, -110, 1),
                   ('g_qml', ?, 'pinnacle', 'totals', 45.0, -110, 45.0, -110, 0)
            """,
            (t_old, t_new, t_old, t_new),
        )
        # Pinnacle valid odds (-220 / +180), newer NULL consensus row, and valid older consensus row
        conn.execute(
            """
            INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds)
            VALUES ('g_qml', ?, 'pinnacle', -220, 180),
                   ('g_qml', ?, 'consensus', -110, -110),
                   ('g_qml', ?, 'consensus', NULL, NULL)
            """,
            (t_old, t_old, t_new),
        )

    client = TestClient(create_app(db_path=db_file))
    resp = client.get("/api/quiniela/nfl")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["count"] == 1
    params = payload["games"][0]["params"]
    assert params["opening_home_spread"] == 1.5
    assert params["market_home_spread"] == -4.5
    assert params["opening_total"] == 46.5
    assert params["market_total"] == 45.0
    expected_hp = round(devig_moneyline_home_prob(-220, 180, 4.5) * 100.0, 1)
    assert params["home_win_prob_pct"] == expected_hp


def test_quiniela_grading_downloads_pbp_through_the_real_helper(monkeypatch, tmp_path: Path, caplog) -> None:
    """The PBP download was called with an extra argument, so every sync logged a warning and graded 0 snapshots.
    Only the HTTP response is faked here: the call into scripts.train_quiniela_models._download_cached is the real one."""
    import io
    import logging

    import polars as pl

    import scripts.train_quiniela_models as tq
    from validation.quiniela_snapshots import grade_quiniela_snapshots

    def _play(qtr: int, home: int, away: int, **scoring) -> dict:
        return {
            "game_id": "2026_15_DET_MIN", "game_date": "2026-12-20", "home_team": "MIN", "away_team": "DET",
            "qtr": qtr, "sp": 1 if scoring else 0, "touchdown": 0, "field_goal_result": None, "safety": 0,
            "td_team": None, "posteam": "MIN", "total_home_score": home, "total_away_score": away, **scoring,
        }

    buf = io.BytesIO()
    pl.DataFrame(
        [
            _play(1, 0, 3, field_goal_result="made", posteam="DET"),
            _play(2, 7, 3, touchdown=1, td_team="MIN"),
            _play(3, 7, 3),
            _play(4, 7, 17, touchdown=1, td_team="DET", posteam="DET"),
        ]
        + [_play(4, 7, 17) for _ in range(40)],
        infer_schema_length=None,
    ).write_parquet(buf)
    urls: list[str] = []

    class _Resp:
        content = buf.getvalue()

        def raise_for_status(self) -> None:
            return None

    monkeypatch.setattr(tq.httpx, "get", lambda url, **kw: (urls.append(url), _Resp())[1])
    monkeypatch.setattr(tq, "DEFAULT_CACHE_DIR", tmp_path / "pbp_cache")

    db_file = tmp_path / "q_pbp.db"
    init_db(db_path=db_file)
    with db_session(db_path=db_file, read_only=False) as conn:
        conn.execute(
            """
            INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status,
                               home_score, away_score, home_score_1h, away_score_1h)
            VALUES ('g_pbp', 'NFL', 'Minnesota Vikings', 'Detroit Lions', '2026-12-21T01:20:00+00:00', 'final', 7, 17, 7, 3)
            """
        )
        cols = {r["name"]: r for r in conn.execute("PRAGMA table_info(quiniela_snapshots)").fetchall()}
        values = {"game_id": "g_pbp", "snapshot_stage": "pre_kickoff", "commence_time": "2026-12-21T01:20:00+00:00"}
        for name, col in cols.items():
            if name not in values and col["notnull"] and col["dflt_value"] is None and not col["pk"]:
                values[name] = "x" if "TEXT" in col["type"].upper() else 0
        conn.execute(
            f"INSERT INTO quiniela_snapshots ({', '.join(values)}) VALUES ({', '.join('?' for _ in values)})",
            tuple(values.values()),
        )

    with caplog.at_level(logging.WARNING):
        assert grade_quiniela_snapshots(db_path=db_file) == 1
    assert urls == [tq.PBP_URL_TEMPLATE.format(season=2026)]
    assert "PBP grading fetch skipped" not in caplog.text
    with db_session(db_path=db_file, read_only=True) as conn:
        row = conn.execute("SELECT actual_outcomes_json, graded_at FROM quiniela_snapshots").fetchone()
    assert row["graded_at"] is not None
    assert json.loads(row["actual_outcomes_json"]) == {
        "margin_ft": -10, "total_ft": 24, "margin_1h": 4, "total_1h": 10,
        "total_tds": 2, "total_fgs": 1, "first_score_cls": 1, "hq_cls": 3,
    }


def test_quiniela_snapshots_anti_leakage_grading_and_meta_status(tmp_path: Path) -> None:
    """quiniela_snapshots keeps thu_open immutable, freezes pre_kickoff at kickoff, grades finals, and reports status in meta.json."""
    import json
    from datetime import datetime, timedelta, timezone

    from db.database import db_session, init_db
    from scripts.export_static import build_static_bundle
    from validation.quiniela_snapshots import (
        grade_quiniela_snapshots,
        log_quiniela_snapshots,
        quiniela_snapshots_status,
    )

    db_file = tmp_path / "q_snap.db"
    init_db(db_path=db_file)
    kickoff = datetime(2026, 12, 20, 18, 0, tzinfo=timezone.utc)
    t_thu = kickoff - timedelta(hours=72)
    t_sun_pre = kickoff - timedelta(minutes=30)
    t_post_kick = kickoff + timedelta(minutes=1)

    with db_session(db_path=db_file, read_only=False) as conn:
        conn.execute(
            """
            INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, is_indoor)
            VALUES ('g_qs1', 'NFL', 'Minnesota Vikings', 'Detroit Lions', ?, 'scheduled', 1)
            """,
            (kickoff.isoformat(),),
        )
        for team in ("Minnesota Vikings", "Detroit Lions"):
            conn.execute(
                """
                INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, pace_or_tempo)
                VALUES ('NFL', ?, ?, 0.02, -0.01, 62.0)
                """,
                (team, t_thu.isoformat()),
            )
        conn.execute(
            """
            INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening)
            VALUES ('g_qs1', ?, 'consensus', 'spreads', 1.5, -110, -1.5, -110, 1),
                   ('g_qs1', ?, 'consensus', 'totals', 45.5, -110, 45.5, -110, 1)
            """,
            (t_thu.isoformat(), t_thu.isoformat()),
        )

    # 1. Thursday capture inserts both thu_open and pre_kickoff
    s1 = log_quiniela_snapshots(db_path=db_file, now=t_thu)
    assert s1 == {"thu_open_inserted": 1, "pre_kickoff_upserted": 1, "active_games": 1}

    # 2. Line moves before kickoff -> pre_kickoff updates, thu_open stays immutable
    with db_session(db_path=db_file, read_only=False) as conn:
        conn.execute(
            """
            INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening)
            VALUES ('g_qs1', ?, 'consensus', 'spreads', -4.5, -110, 4.5, -110, 0)
            """,
            (t_sun_pre.isoformat(),),
        )
    s2 = log_quiniela_snapshots(db_path=db_file, now=t_sun_pre)
    assert s2 == {"thu_open_inserted": 0, "pre_kickoff_upserted": 1, "active_games": 1}

    with db_session(db_path=db_file, read_only=True) as conn:
        rows = {
            r["snapshot_stage"]: dict(r)
            for r in conn.execute("SELECT * FROM quiniela_snapshots WHERE game_id = 'g_qs1'").fetchall()
        }
    assert rows["thu_open"]["market_home_spread"] == 1.5
    assert rows["pre_kickoff"]["market_home_spread"] == -4.5
    assert rows["pre_kickoff"]["opening_home_spread"] == 1.5
    defaults = json.loads(rows["pre_kickoff"]["defaults_json"])
    assert "first_to_score" in defaults and len(defaults["first_to_score"]) == 2

    # 3. Anti-leakage: after kickoff, even a new line must NEVER overwrite pre_kickoff
    with db_session(db_path=db_file, read_only=False) as conn:
        conn.execute(
            """
            INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening)
            VALUES ('g_qs1', ?, 'consensus', 'spreads', -9.5, -110, 9.5, -110, 0)
            """,
            (t_post_kick.isoformat(),),
        )
    s3 = log_quiniela_snapshots(db_path=db_file, now=t_post_kick)
    assert s3["pre_kickoff_upserted"] == 0
    with db_session(db_path=db_file, read_only=True) as conn:
        frozen = conn.execute(
            "SELECT market_home_spread, captured_at FROM quiniela_snapshots WHERE game_id = 'g_qs1' AND snapshot_stage = 'pre_kickoff'"
        ).fetchone()
    assert frozen["market_home_spread"] == -4.5
    assert frozen["captured_at"] == t_sun_pre.isoformat()

    # 4. Meta status helper reports counts accurately (0 extra KV files in build_static_bundle)
    st = quiniela_snapshots_status(db_path=db_file, now=t_sun_pre)
    assert st["active_games"] == 1
    assert st["active_thu_open"] == 1
    assert st["active_pre_kickoff"] == 1
    assert st["total_rows"] == 2
    assert st["graded"] == 0

    files, meta = build_static_bundle(db_path=db_file)
    assert len(files) == 11
    assert "quiniela_snapshots" in meta

    # 5. Grading populates actual_outcomes_json and sets graded_at when all 8 outcomes exist
    with db_session(db_path=db_file, read_only=False) as conn:
        conn.execute(
            """
            UPDATE games SET status = 'final', home_score = 27, away_score = 20, home_score_1h = 14, away_score_1h = 10
            WHERE game_id = 'g_qs1'
            """
        )
    graded_n = grade_quiniela_snapshots(
        db_path=db_file,
        now=kickoff + timedelta(hours=4),
        pbp_outcomes={
            ("Minnesota Vikings", "Detroit Lions", "2026-12-20"): {
                "margin_1h": 4,
                "total_1h": 24,
                "total_tds": 5,
                "total_fgs": 4,
                "first_score_cls": 2,
                "hq_cls": 1,
            }
        },
        fetch_pbp=False,
    )
    assert graded_n == 1
    with db_session(db_path=db_file, read_only=True) as conn:
        graded_row = conn.execute(
            "SELECT actual_outcomes_json, graded_at FROM quiniela_snapshots WHERE game_id = 'g_qs1' AND snapshot_stage = 'pre_kickoff'"
        ).fetchone()
    assert graded_row["graded_at"] is not None
    outcomes = json.loads(graded_row["actual_outcomes_json"])
    assert outcomes["margin_ft"] == 7 and outcomes["total_ft"] == 47
    assert outcomes["total_tds"] == 5 and outcomes["total_fgs"] == 4


def test_quiniela_validation_report_has_production_metrics_and_first_to_score() -> None:
    """Both calibration artifact and eval report carry production Brier/hit-rate and first_to_score."""
    import json
    from pathlib import Path

    cal = json.loads(Path("config/quiniela_calibration.json").read_text(encoding="utf-8"))
    wf = json.loads(Path("validation/quiniela_walkforward_eval.json").read_text(encoding="utf-8"))
    for rep in (cal["validation_report"], wf["validation_report"]):
        assert "first_to_score" in rep
        f2s = rep["first_to_score"]
        assert f2s["n_oos"] == 1417
        assert f2s["production_feature_set"] == "market_only"
        for q, row in rep.items():
            assert "brier_production" in row, f"{q} missing brier_production"
            assert "hit_rate_production_pct" in row, f"{q} missing hit_rate_production_pct"
            assert "logloss_production" in row, f"{q} missing logloss_production"
        assert rep["total_points"]["hit_rate_production_pct"] == 29.6
        assert rep["total_points"]["brier_production"] == 0.779


# ---------------------------------------------------------------------------
# Moneyline flip guard (BetMGM NHL pre-tip mirror of consensus, Caesars NHL post-tip, Dec 2026)
# ---------------------------------------------------------------------------


def test_ml_flip_guard_thresholds_on_real_production_cases() -> None:
    from ingestors.moneyline_guard import (
        ML_FLIP_GROSS_DELTA_PP,
        ML_FLIP_MIN_DELTA_PP,
        ML_FLIP_MIRROR_TOL_PP,
        classify_moneyline_flip,
        home_novig_prob_pct as p,
    )

    assert (ML_FLIP_MIN_DELTA_PP, ML_FLIP_MIRROR_TOL_PP, ML_FLIP_GROSS_DELTA_PP) == (4.0, 2.0, 10.0)

    # Real flipped BetMGM rows vs the consensus of the same sync (history.json, 2026-12-18/19).
    flipped = [
        # MTL @ MIN (nhl_an_293871): delta 14.2–15.9 pp, mirror 0.12–0.73 pp
        ((125, -150), (-144, 124)),
        ((125, -150), (-141, 124)),
        ((125, -155), (-153, 125)),
        ((125, -155), (-152, 130)),
        # UTA @ EDM (nhl_an_293867): delta 4.6–5.0 pp -> a 10 pp rule alone would miss it
        ((100, -120), (-120, 102)),
        ((100, -120), (-120, 105)),
    ]
    for book, cons in flipped:
        reason, delta, mirror = classify_moneyline_flip(p(*book), p(*cons))
        assert reason in ("mirror_of_reference", "opposite_favorite_gross"), (book, cons, delta, mirror)
        assert mirror is not None and mirror < 1.0
    assert classify_moneyline_flip(p(125, -155), p(-152, 130))[0] == "opposite_favorite_gross"
    assert classify_moneyline_flip(p(100, -120), p(-120, 105))[0] == "mirror_of_reference"

    # Legitimate quotes must pass: near pick'em with opposite favourite (LA @ CBJ 2026-12-19, BetMGM
    # -110/-110 vs consensus -114/-106), largest NHL same-sync gap (3.28 pp) and an 8.6 pp same-side gap.
    assert classify_moneyline_flip(p(-110, -110), p(-114, -106))[0] is None
    assert classify_moneyline_flip(p(100, -118), p(-114, -106))[0] is None  # opposite, delta 3.9 < 4.0
    assert classify_moneyline_flip(p(-139, 117), p(-155, 125))[0] is None
    p_cons = p(-200, 170)
    assert classify_moneyline_flip(p_cons - 8.6, p_cons)[0] is None
    assert classify_moneyline_flip(None, p_cons)[0] is None


def test_an_moneyline_side_vs_team_id_validation() -> None:
    from ingestors.odds_api import _an_moneyline_side_conflict, _parse_an_moneyline

    good = {"event": {"moneyline": [
        {"side": "away", "team_id": 236, "odds": 125},
        {"side": "home", "team_id": 226, "odds": -155},
    ]}}
    swapped = {"event": {"moneyline": [
        {"side": "away", "team_id": 226, "odds": -155},
        {"side": "home", "team_id": 236, "odds": 125},
    ]}}
    no_ids = {"event": {"moneyline": [{"side": "home", "odds": -155}, {"side": "away", "odds": 125}]}}

    assert _parse_an_moneyline(good, 226, 236)[:2] == (-155.0, 125.0)
    assert _an_moneyline_side_conflict(swapped, 226, 236) is True
    assert _parse_an_moneyline(swapped, 226, 236) == (None,) * 6
    # Without ids (or unknown ids) the parser cannot validate: falls through to the cross-book guard.
    assert _parse_an_moneyline(no_ids, 226, 236)[:2] == (-155.0, 125.0)
    assert _parse_an_moneyline(swapped)[:2] == (125.0, -155.0)


def _ml_guard_payload(game_id: int, status: str, start_time: str, books: dict) -> dict:
    markets = {}
    for bid, (h, a, conflict) in books.items():
        h_tid, a_tid = (20, 10) if conflict else (10, 20)
        markets[bid] = {"event": {"moneyline": [
            {"side": "home", "team_id": h_tid, "odds": h},
            {"side": "away", "team_id": a_tid, "odds": a},
        ]}}
    return {"games": [{
        "id": game_id,
        "status": status,
        "start_time": start_time,
        "home_team_id": 10,
        "away_team_id": 20,
        "teams": [
            {"id": 10, "full_name": "Minnesota Wild", "abbr": "MIN"},
            {"id": 20, "full_name": "Montreal Canadiens", "abbr": "MTL"},
        ],
        "markets": markets,
    }]}


class _MlFakeResp:
    def __init__(self, payload: dict) -> None:
        self._payload = payload
        self.status_code = 200

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


def test_ml_ingest_discards_flipped_quotes_and_logs_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ingestors import odds_api

    db_file = tmp_path / "ml_flip.db"
    init_db(db_path=db_file)
    start = (datetime.now(timezone.utc) + timedelta(hours=6)).isoformat()

    def _sync(books: dict) -> None:
        payload = _ml_guard_payload(293871, "scheduled", start, books)
        monkeypatch.setattr(odds_api.cffi_requests, "get", lambda *a, **kw: _MlFakeResp(payload))
        odds_api.fetch_action_network_live_schedule_and_odds("NHL", date_str="20261219", db_path=db_file)

    flipped_books = {
        "30": (-152, 125, False),
        "15": (-152, 130, False),   # consensus
        "68": (-155, 130, False),   # draftkings, clean
        "75": (125, -155, False),   # betmgm: exact mirror, team ids swapped together with side (price guard)
        "49": (127, -150, True),    # caesars: side contradicts team_id (team_id guard)
    }
    _sync(flipped_books)
    _sync(flipped_books)  # the same flip on the next sync is logged once (n_seen bumps)

    with db_session(db_path=db_file) as conn:
        books = {r["bookmaker"] for r in conn.execute("SELECT bookmaker FROM moneyline_odds WHERE game_id='nhl_an_293871'")}
        rej = [dict(r) for r in conn.execute("SELECT * FROM moneyline_quote_rejections ORDER BY bookmaker")]
        sources = {r["source"] for r in conn.execute("SELECT source FROM moneyline_odds")}
    assert books == {"consensus", "draftkings"}
    assert [(r["bookmaker"], r["reason"], r["n_seen"]) for r in rej] == [
        ("betmgm", "opposite_favorite_gross", 2),
        ("caesars", "side_team_id_conflict", 2),
    ]
    assert rej[0]["ref_source"] == "consensus" and rej[0]["mirror_pp"] < 1.0
    assert sources <= {"an_pregame", "an_opening_book30"}

    # Next sync BetMGM is correct again -> stored normally.
    _sync({**flipped_books, "75": (-155, 125, False), "49": (-150, 127, False)})
    with db_session(db_path=db_file) as conn:
        mgm = conn.execute(
            "SELECT home_odds, away_odds, source FROM moneyline_odds WHERE game_id='nhl_an_293871' AND bookmaker='betmgm' AND is_opening = 0"
        ).fetchall()
    assert [(r["home_odds"], r["away_odds"], r["source"]) for r in mgm] == [(-155.0, 125.0, "an_pregame")]


def test_ml_ingest_never_stores_post_start_quotes_and_marks_final_backfill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ingestors import odds_api

    db_file = tmp_path / "ml_posttip.db"
    init_db(db_path=db_file)
    books = {"15": (-152, 130, False), "49": (125, -155, False), "68": (-150, 128, False)}

    def _sync(gid: int, status: str, start: str) -> None:
        payload = _ml_guard_payload(gid, status, start, books)
        monkeypatch.setattr(odds_api.cffi_requests, "get", lambda *a, **kw: _MlFakeResp(payload))
        odds_api.fetch_action_network_live_schedule_and_odds("NHL", date_str="20261219", db_path=db_file)

    past = (datetime.now(timezone.utc) - timedelta(minutes=40)).isoformat()
    _sync(1, "inprogress", past)          # live game
    _sync(2, "scheduled", past)           # AN still says scheduled after the start
    with db_session(db_path=db_file) as conn:
        assert conn.execute("SELECT COUNT(*) FROM moneyline_odds").fetchone()[0] == 0

    # Final with no pre-tip rows: origin-marked backfill only, the flipped Caesars quote still discarded.
    _sync(3, "complete", past)
    with db_session(db_path=db_file) as conn:
        rows = [dict(r) for r in conn.execute(
            "SELECT bookmaker, source, is_closing, timestamp FROM moneyline_odds WHERE game_id='nhl_an_3' ORDER BY bookmaker"
        )]
    assert [(r["bookmaker"], r["source"], r["is_closing"]) for r in rows] == [
        ("consensus", "an_final_backfill", 1),
        ("draftkings", "an_final_backfill", 1),
    ]

    # Final with a clean pre-tip row for consensus: nothing new for consensus.
    pre = (datetime.now(timezone.utc) - timedelta(minutes=50)).isoformat()
    with db_session(db_path=db_file) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES ('nhl_an_4', 'NHL', 'Minnesota Wild', 'Montreal Canadiens', ?, 'scheduled')",
            (past,),
        )
        conn.execute(
            "INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing, source) VALUES ('nhl_an_4', ?, 'consensus', -140, 120, 0, 1, 'an_pregame')",
            (pre,),
        )
    _sync(4, "complete", past)
    with db_session(db_path=db_file) as conn:
        cons = conn.execute("SELECT home_odds, source FROM moneyline_odds WHERE game_id='nhl_an_4' AND bookmaker='consensus'").fetchall()
    assert [(r["home_odds"], r["source"]) for r in cons] == [(-140.0, "an_pregame")]


def test_legacy_moneyline_rows_are_flagged_not_deleted(tmp_path: Path) -> None:
    from api.server import _load_moneyline_snapshots_ro
    from db.database import flag_legacy_moneyline_rows
    from ingestors.odds_api import finalize_closing_lines

    db_file = tmp_path / "ml_legacy.db"
    init_db(db_path=db_file)
    commence = datetime(2026, 12, 19, 0, 0, tzinfo=timezone.utc)
    t1 = "2026-12-18T22:31:09.342852+00:00"
    t2 = "2026-12-18T23:31:23.793943+00:00"
    with db_session(db_path=db_file) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES ('g1', 'NHL', 'Minnesota Wild', 'Montreal Canadiens', ?, 'final')",
            (commence.isoformat(),),
        )
        ins = "INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing) VALUES ('g1', ?, ?, ?, ?, 0, ?)"
        conn.execute(ins, (t1, "consensus", -144, 124, 0))
        conn.execute(ins, (t1, "betmgm", -150, 125, 0))
        conn.execute(ins, (t2, "betmgm", 125, -150, 1))  # flipped; consensus unchanged since t1 (as-of)
        conn.execute(ins, ("2026-12-19T00:40:00+00:00", "caesars", 125, -150, 0))  # post-tip
        conn.execute(ins, ((commence - timedelta(minutes=3)).isoformat(), "fanduel", -145, 123, 1))  # old backfill
        conn.execute(ins, (t1, "draftkings", -148, 124, 0))

    init_db(db_path=db_file)  # runs the one-time marker
    with db_session(db_path=db_file) as conn:
        rows = {(r["timestamp"], r["bookmaker"]): dict(r) for r in conn.execute("SELECT * FROM moneyline_odds")}
        assert len(rows) == 6  # nothing deleted
        assert rows[(t2, "betmgm")]["quality_flag"] == "flip_vs_reference"
        assert rows[("2026-12-19T00:40:00+00:00", "caesars")]["quality_flag"] == "post_tip"
        fd = rows[((commence - timedelta(minutes=3)).isoformat(), "fanduel")]
        assert fd["source"] == "legacy_an_final_backfill" and fd["quality_flag"] is None
        assert rows[(t1, "betmgm")]["quality_flag"] is None and rows[(t1, "betmgm")]["source"] == "legacy"
        assert flag_legacy_moneyline_rows(conn)["checked"] == 0  # idempotent
        rep = json.loads(conn.execute("SELECT report_json FROM data_quality_reports WHERE kind = 'moneyline_legacy_flags'").fetchone()[0])
        assert rep["closings_hidden_by_flag_sport_book"] == {"flip_vs_reference|NHL|betmgm": 1}
        assert rep["by_flag_sport_book_timing"]["post_tip|NHL|caesars|post_tip"] == 1
        assert conn.execute("SELECT COUNT(*) FROM data_quality_reports WHERE kind = 'moneyline_legacy_flags'").fetchone()[0] == 1

        # Readers never see flagged rows.
        conn.execute("DELETE FROM moneyline_odds WHERE bookmaker IN ('consensus', 'fanduel', 'draftkings')")
        conn.execute("INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing, source) VALUES ('g1', ?, 'consensus', -144, 124, 0, 0, 'legacy')", (t1,))
    with db_session(db_path=db_file) as conn:
        all_rows = conn.execute("SELECT COUNT(*) FROM moneyline_odds WHERE bookmaker = 'betmgm'").fetchone()[0]
        _book, snaps = _load_moneyline_snapshots_ro(conn, "g1")
    assert all_rows == 2
    assert all(s["bookmaker"] == "consensus" for s in snaps)

    # The flipped row was the BetMGM closing: finalize re-assigns closing to the last clean pre-tip row.
    finalize_closing_lines(db_path=db_file, now=commence + timedelta(hours=3))
    with db_session(db_path=db_file) as conn:
        closing = conn.execute(
            "SELECT home_odds FROM moneyline_odds WHERE game_id='g1' AND bookmaker='betmgm' AND is_closing=1 AND quality_flag IS NULL"
        ).fetchall()
    assert [r["home_odds"] for r in closing] == [-150.0]


def test_audit_moneyline_flips_finds_real_betmgm_rows_and_ignores_clean_books() -> None:
    from scripts.audit_moneyline_flips import audit_rows

    base = {"game_id": "nhl_an_293867", "sport": "NHL", "commence_time": "2026-12-19T20:30:00+00:00"}
    rows = [
        {**base, "timestamp": "2026-12-19T04:51:00+00:00", "bookmaker": "consensus", "home_odds": -120, "away_odds": -100},
        {**base, "timestamp": "2026-12-19T05:31:11+00:00", "bookmaker": "consensus", "home_odds": -120, "away_odds": 105},
        {**base, "timestamp": "2026-12-19T04:51:00+00:00", "bookmaker": "betmgm", "home_odds": -120, "away_odds": 100},
        {**base, "timestamp": "2026-12-19T05:31:11+00:00", "bookmaker": "betmgm", "home_odds": 100, "away_odds": -120},
        {**base, "timestamp": "2026-12-19T05:51:00+00:00", "bookmaker": "betmgm", "home_odds": -120, "away_odds": 100},
        {**base, "timestamp": "2026-12-18T17:51:00+00:00", "bookmaker": "draftkings", "home_odds": -125, "away_odds": 105},
    ]
    flips = audit_rows(rows)
    assert [(f["bookmaker"], f["timestamp"], f["reason"]) for f in flips] == [
        ("betmgm", "2026-12-19T05:31:11+00:00", "mirror_of_reference")
    ]


def test_ml_flip_guard_v2_never_flags_consensus_on_a_single_real_book() -> None:
    from ingestors.moneyline_guard import detect_flipped_books, home_novig_prob_pct as p

    # nhl_an_293823 2026-12-12T15:51Z (Muse): consensus -265/+217, BetMGM flipped +240/-300 and BetRivers
    # -265/+215 from 20 min earlier. v1 used median(BetMGM, BetRivers) as the consensus reference and flagged it.
    snap = {"consensus": p(-265, 217), "betmgm": p(240, -300), "betrivers": p(-265, 215)}
    assert set(detect_flipped_books(snap)) == {"betmgm"}
    # nhl_an_293857 2026-12-18T09:11Z: only consensus + flipped BetMGM -> BetMGM flagged, consensus never.
    assert set(detect_flipped_books({"consensus": p(-265, 217), "betmgm": p(240, -300)})) == {"betmgm"}
    # Consensus only flagged when >= 2 independent real books disagree and outnumber those agreeing.
    two_vs_one = {"consensus": p(240, -300), "betrivers": p(-265, 215), "draftkings": p(-260, 210), "betmgm": p(250, -310)}
    assert set(detect_flipped_books(two_vs_one)) == {"consensus"}
    tie = {"consensus": p(240, -300), "betrivers": p(-265, 215), "draftkings": p(-260, 210), "betmgm": p(250, -310), "fanduel": p(245, -305)}
    assert set(detect_flipped_books(tie)) == {"betrivers", "draftkings"}
    # Without consensus: 2 books can never out-vote each other.
    assert detect_flipped_books({"betmgm": p(240, -300), "betrivers": p(-265, 215)}) == {}
    three = {"betmgm": p(240, -300), "betrivers": p(-265, 215), "draftkings": p(-260, 210)}
    assert set(detect_flipped_books(three)) == {"betmgm"}


def test_repair_v2_unflags_false_consensus_marks_and_restores_closing(tmp_path: Path) -> None:
    from db.database import repair_moneyline_flip_flags_v2

    db_file = tmp_path / "ml_repair.db"
    init_db(db_path=db_file)
    with db_session(db_path=db_file) as conn:
        conn.execute("DELETE FROM data_quality_reports")  # simulate a DB marked by rule v1 before the repair
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES ('nhl_an_293823', 'NHL', 'H', 'A', '2026-12-12T18:00:00+00:00', 'final')"
        )
        ins = (
            "INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing, source, quality_flag) "
            "VALUES ('nhl_an_293823', ?, ?, ?, ?, 0, ?, 'legacy', ?)"
        )
        conn.execute(ins, ("2026-12-12T15:31:00+00:00", "consensus", -256, 210, 1, None))  # re-assigned closing
        conn.execute(ins, ("2026-12-12T15:31:00+00:00", "betrivers", -265, 215, 0, None))
        conn.execute(ins, ("2026-12-12T15:51:00+00:00", "consensus", -265, 217, 1, "flip_vs_reference"))  # false mark
        conn.execute(ins, ("2026-12-12T15:51:00+00:00", "betmgm", 240, -300, 1, "flip_vs_reference"))  # real flip
        rep = repair_moneyline_flip_flags_v2(conn)
        assert rep is not None and (rep["reviewed"], rep["kept"], rep["unflagged"]) == (2, 1, 1)
        assert rep["unflagged_by_sport_book"] == {"NHL|consensus": 1}
        assert rep["closings_restored_by_sport_book"] == {"NHL|consensus": 1}
        rows = {(r["timestamp"][11:16], r["bookmaker"]): (r["quality_flag"], r["is_closing"]) for r in conn.execute("SELECT * FROM moneyline_odds")}
        assert rows[("15:51", "consensus")] == (None, 1)
        assert rows[("15:31", "consensus")] == (None, 0)
        assert rows[("15:51", "betmgm")] == ("flip_vs_reference", 1)
        assert conn.execute("SELECT COUNT(*) FROM moneyline_odds").fetchone()[0] == 4
        assert repair_moneyline_flip_flags_v2(conn) is None  # runs once


def test_ml_flip_guard_v3_stale_refs_never_flag_consensus_in_close_game() -> None:
    from ingestors.moneyline_guard import detect_flipped_books, home_novig_prob_pct as p

    # nhl_an_293728 2026-11-29T13:10Z (Muse): consensus moved to +105/-125 while the 5 real books' last quotes
    # (-120/-100) were 3.5-5.6 h old; 4 h later every book was at +110/+116 -> line movement, not a flip.
    snap = {"consensus": p(105, -125), "betmgm": p(-120, -100), "draftkings": p(-120, -100),
            "fanduel": p(-120, -100), "betrivers": p(-120, -100), "caesars": p(-120, -100)}
    ages = {"betmgm": 3.5, "draftkings": 4.0, "fanduel": 4.5, "betrivers": 5.0, "caesars": 5.6}
    assert "consensus" in detect_flipped_books(snap)  # rule v2 alone (no ages) flags it
    assert "consensus" not in detect_flipped_books(snap, ref_age_hours=ages)
    # Fresh refs (<= 2 h) still flag a close-game consensus mirror.
    assert "consensus" in detect_flipped_books(snap, ref_age_hours={b: 0.5 for b in ages})
    # Lopsided game: a mirror is never line movement, so stale refs keep voting.
    lop = {"consensus": p(240, -300), "betrivers": p(-265, 215), "draftkings": p(-260, 210)}
    assert set(detect_flipped_books(lop, ref_age_hours={"betrivers": 5.0, "draftkings": 5.0})) == {"consensus"}


def test_manual_review_unflags_only_the_listed_consensus_row(tmp_path: Path) -> None:
    from db.database import apply_moneyline_flag_review_2026_12_19

    db_file = tmp_path / "ml_review.db"
    init_db(db_path=db_file)
    with db_session(db_path=db_file) as conn:
        conn.execute("DELETE FROM data_quality_reports WHERE kind = 'moneyline_flag_review_2026_12_19'")
        for gid in ("nhl_an_293728", "nhl_an_293706"):
            conn.execute(
                "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, 'NHL', 'H', 'A', '2026-11-30T00:00:00+00:00', 'final')",
                (gid,),
            )
        ins = (
            "INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, is_closing, source, quality_flag) "
            "VALUES (?, ?, ?, ?, ?, 0, ?, 'legacy', ?)"
        )
        conn.execute(ins, ("nhl_an_293728", "2026-11-29T09:30:00.100000+00:00", "consensus", -122, 102, 1, None))  # re-assigned
        conn.execute(ins, ("nhl_an_293728", "2026-11-29T13:10:42.500000+00:00", "consensus", 105, -125, 1, "flip_vs_reference"))
        conn.execute(ins, ("nhl_an_293706", "2026-11-27T20:57:00+00:00", "betrivers", -120, -103, 0, "flip_vs_reference"))
        rep = apply_moneyline_flag_review_2026_12_19(conn)
        assert rep is not None and len(rep["unflagged"]) == 1
        assert rep["unflagged"][0]["closings_restored"] == 1
        rows = {(r["game_id"], r["timestamp"][11:16]): (r["quality_flag"], r["is_closing"]) for r in conn.execute("SELECT * FROM moneyline_odds")}
        assert rows[("nhl_an_293728", "13:10")] == (None, 1)
        assert rows[("nhl_an_293728", "09:30")] == (None, 0)
        assert rows[("nhl_an_293706", "20:57")] == ("flip_vs_reference", 0)  # untouched
        assert conn.execute("SELECT COUNT(*) FROM moneyline_odds").fetchone()[0] == 3
        assert apply_moneyline_flag_review_2026_12_19(conn) is None  # runs once


def test_signals_log_model_version_is_stored_at_emission_and_old_rows_stay_null(tmp_path: Path) -> None:
    """
    signals_log.model_version: a DB created before the column gets it by migration with every old row NULL (the version
    is never inferred from dates), init_db is idempotent, and run_signal_evaluation stores the version of the signal's
    own market at emission (spreads and totals differ), exported as-is in /api/validation/clv.
    """
    from zoneinfo import ZoneInfo

    from engine.evaluator import run_signal_evaluation
    from engine.fair_line import NBA_TOTAL_MODEL_VERSION, NBA_TOTAL_MODEL_VERSION_NO_OT48, compute_fair_line_for_game
    from engine.model_versions import NBA_SIDE_MODEL_VERSION, signal_model_version
    from ingestors.stats_nba import _espn_nba_season_year
    from validation.calibration import log_active_model_predictions

    db_file = tmp_path / "model_version.db"
    init_db(db_path=db_file)
    now_u = datetime.now(timezone.utc)
    tip = now_u + timedelta(hours=6)
    open_iso = (now_u - timedelta(hours=6)).isoformat()
    curr_iso = (now_u - timedelta(minutes=15)).isoformat()
    with db_session(db_path=db_file) as conn:
        conn.executemany(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, 'NBA', ?, ?, ?, 'scheduled')",
            [
                ("mv_new", "Detroit Pistons", "Boston Celtics", tip.isoformat()),
                ("mv_old", "New York Knicks", "Washington Wizards", (now_u + timedelta(hours=7)).isoformat()),
            ],
        )
        conn.executemany(
            "INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, net_metric, pace_or_tempo, rest_days, injury_flag) VALUES ('NBA', ?, ?, ?, ?, ?, ?, 2, 0)",
            [
                ("Detroit Pistons", now_u.isoformat(), 111.72, 108.07, 3.65, 99.24),
                ("Boston Celtics", now_u.isoformat(), 112.13, 106.87, 5.25, 98.19),
            ],
        )
        # Rebuild the pre-column schema with one legacy signal in it
        conn.execute("ALTER TABLE signals_log DROP COLUMN model_version")
        conn.execute(
            "INSERT INTO signals_log (game_id, timestamp, fair_line, market_line_at_signal, stat_edge, recommended_side, stake_units, tier, market) "
            "VALUES ('mv_old', ?, 220.0, 224.5, 4.5, 'UNDER 224.5', 0.5, 2, 'totals')",
            (open_iso,),
        )

    init_db(db_path=db_file)
    init_db(db_path=db_file)
    with db_session(db_path=db_file) as conn:
        old = conn.execute("SELECT model_version FROM signals_log WHERE game_id = 'mv_old'").fetchall()
    assert [r["model_version"] for r in old] == [None]

    fair = compute_fair_line_for_game(
        "NBA", "Detroit Pistons", "Boston Celtics", db_path=db_file, game_id="mv_new", commence_time=tip.isoformat()
    )
    assert fair is not None and fair.fair_total is not None
    spread = round((fair.fair_home_spread + 6.0) * 2.0) / 2.0  # value on home, confirmed by RLM
    total = round((fair.fair_total + 6.0) * 2.0) / 2.0  # value on UNDER, confirmed by RLM
    with db_session(db_path=db_file) as conn:
        for ts, d, is_open in ((open_iso, -2.0, 1), (curr_iso, 0.0, 0)):
            conn.execute(
                "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening) "
                "VALUES ('mv_new', ?, 'consensus', 'spreads', ?, -110, ?, -110, ?)",
                (ts, spread - d, -(spread - d), is_open),
            )
            conn.execute(
                "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening) "
                "VALUES ('mv_new', ?, 'consensus', 'totals', ?, -110, ?, -110, ?)",
                (ts, total - d, total - d, is_open),
            )
        conn.executemany(
            "INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct) "
            "VALUES ('mv_new', ?, 'action_network', ?, ?, ?, ?, ?)",
            [(curr_iso, "spreads", 30.0, 70.0, 65.0, 35.0), (curr_iso, "totals", 70.0, 30.0, 35.0, 65.0)],
        )

    generated = run_signal_evaluation(db_path=db_file, send_alerts=False)
    with db_session(db_path=db_file) as conn:
        rows = {
            r["market"]: r["model_version"]
            for r in conn.execute("SELECT market, model_version FROM signals_log WHERE game_id = 'mv_new'").fetchall()
        }
    assert {"spreads", "totals"} <= set(rows)
    for market, version in rows.items():
        assert version == signal_model_version("NBA", market, fair.components, nba_ot48_active=False)
    assert rows["spreads"].startswith(NBA_SIDE_MODEL_VERSION)
    assert rows["totals"].startswith(NBA_TOTAL_MODEL_VERSION_NO_OT48)  # no finals with n_ot stored: OT/48 did not run
    assert {s.model_version for s in generated} == set(rows.values())

    # Every logged prediction carries the same version as the signal of its market, old rows stay NULL, and the public
    # payload does not grow with it
    def _prediction_versions() -> dict[str, str | None]:
        log_active_model_predictions(db_path=db_file)
        with db_session(db_path=db_file, read_only=True) as conn:
            return {
                r["market"]: r["model_version"]
                for r in conn.execute("SELECT market, model_version FROM model_predictions_log WHERE game_id = 'mv_new'")
            }

    predictions = _prediction_versions()
    assert {m: predictions[m] for m in rows} == rows
    api = TestClient(create_app(db_path=db_file))
    assert all("model_version" not in s for s in api.get("/api/signals/active?market=totals").json()["signals"])
    with db_session(db_path=db_file) as conn:
        conn.execute("ALTER TABLE model_predictions_log DROP COLUMN model_version")
    init_db(db_path=db_file)
    init_db(db_path=db_file)
    with db_session(db_path=db_file, read_only=True) as conn:
        assert {r[0] for r in conn.execute("SELECT model_version FROM model_predictions_log")} == {None}

    # At >= 99% n_ot coverage the OT/48 ridge runs, so the next sync tags NBA totals v3 (spreads keep their version)
    season = _espn_nba_season_year(datetime.now(ZoneInfo("America/New_York")).date())
    with db_session(db_path=db_file) as conn:
        conn.executemany(
            "INSERT INTO nba_game_results (espn_event_id, season, game_date, home_team, away_team, home_score, away_score, n_ot, updated_at) "
            "VALUES (?, ?, '2026-12-01', 'Boston Celtics', 'Miami Heat', 110, 100, ?, '2026-12-02')",
            [(str(i), season, 0 if i else None) for i in range(100)],
        )
    predictions = _prediction_versions()
    assert predictions["totals"].startswith(NBA_TOTAL_MODEL_VERSION + "|") and predictions["spreads"] == rows["spreads"]
    with db_session(db_path=db_file) as conn:
        conn.execute("UPDATE nba_game_results SET n_ot = NULL WHERE rowid IN (SELECT rowid FROM nba_game_results LIMIT 2)")
    assert _prediction_versions()["totals"].startswith(NBA_TOTAL_MODEL_VERSION_NO_OT48 + "|")  # 98%: back to v2

    with db_session(db_path=db_file) as conn:
        conn.execute("UPDATE signals_log SET closing_line = 224.5, clv_points = 0.0, clv_method = 'line_novig_sym_v2'")
    init_db(db_path=db_file)  # a later migration never fills the legacy row
    clv = TestClient(create_app(db_path=db_file)).get("/api/validation/clv?market=spreads").json()
    exported = {r["game_id"]: r["model_version"] for r in clv["by_market"]["totals"]["recent_signals"]}
    assert exported == {"mv_old": None, "mv_new": rows["totals"]}
    by_version = clv["by_market"]["totals"]["by_model_version"]
    assert set(by_version) == {"NBA"} and set(by_version["NBA"]) == {"unknown", rows["totals"]}
    assert all(agg["count"] == 1 for agg in by_version["NBA"].values())


def test_signal_model_version_by_market_and_bump_guard() -> None:
    """
    Every (sport, market) has its own version, 1H versions follow the full-game one, the NBA ones carry the injury
    version and the NFL EPA fallback is tagged. The pinned fingerprint fails when a model constant or an edge threshold
    changes without touching the versions: bump the matching *_MODEL_VERSION and update the pinned values together.
    """
    import engine.fair_line as fl
    import engine.model_versions as mv
    import engine.probability as pr
    import engine.ridge_ratings as rr
    import ingestors.stats_nba as nba
    import ingestors.stats_nhl as nhl
    from config.settings import Settings
    from ingestors.injuries import NBA_INJURY_MODEL_VERSION

    def v(sport: str, market: str, components: dict | None = None, ot48: bool = True) -> str | None:
        return mv.signal_model_version(sport, market, components, nba_ot48_active=ot48)

    # NBA totals carry the version that ran: without OT/48 coverage it is the pre-T3 one; nothing else depends on it
    assert v("NBA", "totals", ot48=False) == f"{fl.NBA_TOTAL_MODEL_VERSION_NO_OT48}|inj:{NBA_INJURY_MODEL_VERSION}"
    assert v("NBA", "totals_1h", ot48=False).startswith(v("NBA", "totals", ot48=False) + "|1h:")
    for sport, market in (("NBA", "spreads"), ("NBA", "moneyline"), ("NFL", "totals"), ("NHL", "totals")):
        assert v(sport, market, ot48=False) == v(sport, market)
    assert v("NFL", "totals") == mv.NFL_TOTAL_MODEL_VERSION
    assert v("NFL", "spreads") == v("NFL", "moneyline") == mv.NFL_SIDE_MODEL_VERSION
    assert v("NHL", "spreads") == v("NHL", "totals") == v("NHL", "moneyline") == mv.NHL_MODEL_VERSION
    assert v("NBA", "totals") == f"{fl.NBA_TOTAL_MODEL_VERSION}|inj:{NBA_INJURY_MODEL_VERSION}"
    for sport in ("NFL", "NBA"):
        assert v(sport, "spreads_1h").startswith(v(sport, "spreads") + "|1h:")
        assert v(sport, "totals_1h").startswith(v(sport, "totals") + "|1h:")
    assert v("NFL", "totals", {"totals_ridge": 0.0, "points_ridge": 1.0}).endswith("|fallback_epa")
    assert v("NFL", "spreads", {"totals_ridge": 0.0, "points_ridge": 1.0}) == mv.NFL_SIDE_MODEL_VERSION
    assert v("NFL", "totals_1h", {"totals_ridge": 0.0}).endswith("|fallback_epa")
    assert v("MLB", "spreads") is None and v("NHL", "totals_1h") is None

    s = Settings()
    fingerprint = {
        mv.NFL_SIDE_MODEL_VERSION: (
            rr.NFL_POINTS_RIDGE_ALPHA, rr.NFL_POINTS_RIDGE_HALF_LIFE_WEEKS, rr.NFL_POINTS_MARGIN_WEIGHT, rr.NFL_POINTS_EPA_SCALE,
            rr.NFL_POINTS_HFA, rr.NFL_PRESEASON_CARRYOVER, rr.NFL_PRESEASON_MARKET_WEIGHT, fl.NFL_INJURY_SPREAD_WEIGHT,
            fl.MAX_NFL_INJURY_CAP, tuple(v for k, v in sorted(fl.NFL_REST_COEFS.items()) if k.startswith("margin")),
            s.nfl_edge_threshold, s.ml_edge_prob_threshold,
        ),
        mv.NFL_TOTAL_MODEL_VERSION: (
            rr.NFL_TOTAL_RIDGE_ALPHA, rr.NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS, rr.NFL_TOTAL_RIDGE_CARRYOVER,
            rr.NFL_TOTAL_RIDGE_MU_H_PENALTY, tuple(sorted(rr.NFL_TOTAL_RIDGE_MAPPING.items())), fl.NFL_TOTAL_PACE_BASE,
            fl.NFL_TOTAL_PACE_WEIGHT, fl.NFL_TOTAL_RZ_LEAGUE_AVG, fl.NFL_TOTAL_RZ_OFF_WEIGHT, fl.NFL_TOTAL_RZ_DEF_WEIGHT,
            tuple(v for k, v in sorted(fl.NFL_REST_COEFS.items()) if k.startswith("total")), s.nfl_total_edge_threshold,
        ),
        mv.NBA_SIDE_MODEL_VERSION: (
            nba.NBA_CLOUD_RIDGE_ALPHA, nba.NBA_CLOUD_RIDGE_HALF_LIFE_DAYS, nba.NBA_CLOUD_RIDGE_BASE_WEIGHT,
            nba.NBA_CLOUD_RIDGE_WEIGHT, nba.NBA_CLOUD_RIDGE_RAMP_GAMES, fl.NBA_NET_RATING_SHRINKAGE, fl.NBA_PACE_SHRINKAGE,
            s.nba_b2b_penalty, s.nba_edge_threshold, s.nba_tier2_edge_threshold, s.ml_edge_prob_threshold,
        ),
        fl.NBA_TOTAL_MODEL_VERSION: (
            nba.NBA_CLOUD_TOTAL_RIDGE_ALPHA, nba.NBA_CLOUD_TOTAL_RIDGE_HALF_LIFE_DAYS, nba.NBA_CLOUD_TOTAL_RIDGE_WEIGHT,
            nba.NBA_CLOUD_TOTAL_RIDGE_RAMP_GAMES, nba.NBA_OT48_MIN_COVERAGE, fl.NBA_TOTAL_OFF_SHRINKAGE,
            fl.NBA_TOTAL_DEF_SHRINKAGE, fl.NBA_TOTAL_PACE_SHRINKAGE, fl.NBA_INJURY_TOTAL_WEIGHT,
            fl.NBA_INJURY_TOTAL_OFF_WEIGHT, fl.NBA_INJURY_TOTAL_DEF_WEIGHT, fl.NBA_INJURY_CENTER_MAX, s.nba_total_edge_threshold,
        ),
        mv.NHL_MODEL_VERSION: (
            nhl.NHL_PRESEASON_PRIOR_RAMP_GAMES, nhl.NHL_PRESEASON_PRIOR_CARRYOVER, nhl.NHL_SOS_RIDGE_WEIGHT, nhl.NHL_SIT_W_5V5,
            nhl.NHL_SIT_W_ST, nhl.NHL_SIT_K_PP, nhl.NHL_SIT_K_PK, fl.NHL_OFF_SHRINKAGE, fl.NHL_DEF_SHRINKAGE, fl.NHL_REG_SCALE,
            fl.NHL_MARGIN_SKILL_SCALE, fl.NHL_GOALIE_GSAX_WEIGHT, pr.NHL_TIE_BOOST, pr.NHL_EMPTY_NET_RATE,
            s.nhl_b2b_penalty, s.nhl_b2b_skater_only_penalty, s.nhl_puckline_edge_prob_threshold,
            s.nhl_total_edge_threshold, s.ml_edge_prob_threshold,
        ),
        mv.FIRST_HALF_MODEL_VERSION: (
            fl.NFL_1H_SPREAD_SCALE, fl.NFL_1H_TOTAL_SCALE, fl.NBA_1H_SPREAD_SCALE, fl.NBA_1H_TOTAL_SCALE,
            fl.FIRST_HALF_PROFILE_WEIGHT, s.nfl_1h_edge_threshold, s.nba_1h_edge_threshold,
            s.nfl_1h_total_edge_threshold, s.nba_1h_total_edge_threshold,
        ),
    }
    mapping = (("indoor", 0.9425), ("intercept", 30.2762), ("pass", 0.2846), ("pts", 0.3099), ("rush", 0.1165))
    assert fingerprint == {
        "v1_points_ridge_rest_inj050": (8.0, 16.0, 0.5, 1.2, 1.5, 0.9, 0.5, 0.5, 4.5, (0.977, 0.364, -1.084), 1.5, 3.0),
        "v2_ridge_passrush_rest_posinj": (4.0, 16.0, 0.9, 1.0, mapping, 62.0, 0.22, 0.56, 12.0, 2.5, (0.12, 0.162, -0.025), 2.0),
        "v1_cloud_ridge_live_anchor": (20.0, 60.0, 0.5, 1.2, 20.0, 0.78, 0.75, 1.5, 2.0, 4.0, 3.0),
        "v3_sos_ot48_noshrink_inj040": (5.0, None, 1.0, 10.0, 0.99, 1.0, 1.0, 1.0, 0.4, 0.4, 0.4, 2.4, 3.0),
        "v1_sit5v5_s1prior_skill20_exactpmf": (40.0, 0.9, 0.0, 0.8, 0.5, 0.5, 0.5, 0.85, 0.8, 0.953, 2.0, 0.45, 0.42, 0.35, 0.24, 0.12, 3.0, 0.35, 3.0),
        "v2_nfl_rest_full": (0.53, 0.49, 0.54, 0.5, 0.3, 1.0, 1.5, 1.5, 2.0),
    }


def test_nfl_totals_entry_timing_gate_population_and_pairing(tmp_path: Path) -> None:
    """
    Pre-registered NFL totals entry-timing test: only signals emitted after registration with the registered model
    version count, each > 72 h signal is paired with the same side at the line standing 72 h before kickoff (same book),
    and the paired gain equals CLV(72 h) - CLV(emission) with the E-01 formula.
    """
    import sqlite3

    from engine.model_versions import NFL_TOTAL_MODEL_VERSION
    from scripts.eval_nfl_totals_entry_timing import MODEL_VERSION, REGISTERED_AT, evaluate_rows, load_population
    from validation.clv_tracker import line_clv_symmetric

    assert MODEL_VERSION == NFL_TOTAL_MODEL_VERSION, (
        "The NFL totals model changed: the registered test collects no more rows. Register a new one for the new version "
        "(validation/nfl_totals_entry_timing_gate.md, section 3) instead of editing MODEL_VERSION in place"
    )
    db_file = tmp_path / "timing.db"
    init_db(db_path=db_file)
    reg = datetime.fromisoformat(REGISTERED_AT)
    kick = reg + timedelta(days=20)

    def _add(gid: str, lead_h: float, side: str, version: str | None, *, emitted: datetime | None = None, snap72: bool = True) -> None:
        ts = emitted or (kick - timedelta(hours=lead_h))
        over = side.startswith("OVER")
        close_nv, clv, method = line_clv_symmetric(44.5, -110, -110, 47.0, -110, -110, "NFL", is_total=True, is_over=over)
        with db_session(db_path=db_file) as conn:
            conn.execute(
                "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, 'NFL', 'H', 'A', ?, 'final')",
                (gid, kick.isoformat()),
            )
            conn.execute(
                "INSERT INTO signals_log (game_id, timestamp, fair_line, market_line_at_signal, stat_edge, recommended_side, stake_units, tier, "
                "market, bookmaker, side_odds, opp_odds, closing_line, clv_points, clv_method, model_version) "
                "VALUES (?, ?, 41.0, 44.5, 3.5, ?, 0.5, 2, 'totals', 'consensus', -110, -110, ?, ?, ?, ?)",
                (gid, ts.isoformat(), side, close_nv, clv, method, version),
            )
            snaps = [(kick - timedelta(hours=60), "consensus", 48.0), (kick - timedelta(hours=74), "draftkings", 40.0)]
            if snap72:
                snaps += [(kick - timedelta(hours=170), "consensus", 44.5), (kick - timedelta(hours=80), "consensus", 46.0)]
            conn.executemany(
                "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds) "
                "VALUES (?, ?, ?, 'totals', ?, -110, ?, -110)",
                [(gid, t.isoformat(), b, ln, ln) for t, b, ln in snaps],
            )

    _add("early_under", 160, "UNDER 44.5", MODEL_VERSION)
    _add("early_over", 150, "OVER 44.5", MODEL_VERSION)
    _add("late", 72, "UNDER 44.5", MODEL_VERSION)
    _add("no_quote", 160, "UNDER 44.5", MODEL_VERSION, snap72=False)
    _add("legacy", 160, "UNDER 44.5", None)
    _add("other_version", 160, "UNDER 44.5", "v9")
    _add("seen", 160, "UNDER 44.5", MODEL_VERSION, emitted=reg - timedelta(minutes=1))

    conn = sqlite3.connect(db_file)
    try:
        rows = {r["game_id"]: r for r in load_population(conn)}
    finally:
        conn.close()
    assert set(rows) == {"early_under", "early_over", "late", "no_quote"}
    assert rows["late"]["arm"] == "le72h" and rows["early_under"]["arm"] == "gt72h"
    # The 46.0 consensus quote stands at T-72h (the 48.0 one is later, DraftKings is another book)
    assert rows["early_under"]["line_72h"] == rows["early_over"]["line_72h"] == 46.0
    assert rows["early_under"]["clv_points"] == -2.5 and rows["early_under"]["clv_72h"] == -1.0
    assert rows["early_under"]["gain_72h"] == 1.5 and rows["early_over"]["gain_72h"] == -1.5
    assert rows["no_quote"]["gain_72h"] is None

    res = evaluate_rows(list(rows.values()), b=200)
    assert res["n_pairs"] == 2 and res["n_unpaired"] == 1
    assert res["status"] == "insufficient_sample"


def test_nfl_totals_entry_timing_gate_decision_rule_is_mechanical() -> None:
    """Looks 30/60/120 pairs, >= 8 season-weeks, Bonferroni CI over the 3 looks; the first terminal decision stands."""
    from scripts.eval_nfl_totals_entry_timing import evaluate_rows

    def _rows(gains: list[float], clv_early: float, weeks: int = 10) -> list[dict]:
        out = []
        for i, g in enumerate(gains):
            kick = datetime(2027, 9, 12, 17, tzinfo=timezone.utc) + timedelta(weeks=i * weeks // len(gains))
            out.append(
                {
                    "id": i, "game_id": f"g{i}", "arm": "gt72h", "recommended_side": "UNDER 44.5", "commence_time": kick.isoformat(),
                    "timestamp": (kick - timedelta(hours=150)).isoformat(), "clv_points": clv_early, "clv_method": "line_novig_sym_v2",
                    "clv_72h": clv_early + g, "gain_72h": g, "edge_72h": 3.0,
                }
            )
        return out

    good = [1.0 + 0.1 * (i % 5) for i in range(30)]
    assert evaluate_rows(_rows(good, -0.5), b=500)["status"] == "DELAY_JUSTIFIED"
    assert evaluate_rows(_rows(good, -5.0), b=500)["status"] == "TIMING_CONFIRMED_NOT_SUFFICIENT"
    assert evaluate_rows(_rows([-g for g in good], 0.5), b=500)["status"] == "EARLY_IS_BETTER"
    noise = [(3.0 if i % 2 else -3.0) for i in range(120)]
    assert evaluate_rows(_rows(noise[:30], 0.0), b=500)["status"] == "CONTINUE"
    assert evaluate_rows(_rows(noise, 0.0, weeks=20), b=500)["status"] == "CLOSED_NO_CHANGE"
    assert evaluate_rows(_rows(good[:29], -0.5), b=500)["status"] == "insufficient_sample"
    # 30 pairs in fewer than 8 weeks: the look waits
    assert evaluate_rows(_rows(good, -0.5, weeks=4), b=500)["status"] == "insufficient_sample"
    # ... and is taken at the shortest prefix that reaches both minimums (5 pairs per week: the 8th week opens at pair 36)
    slow = evaluate_rows(_rows([1.0 + 0.1 * (i % 5) for i in range(50)], -0.5), b=500)
    assert (slow["looks"][0]["n_used"], slow["looks"][0]["n_weeks"]) == (36, 8)
    # A decision taken at the first look is not re-opened by later rows
    later = _rows(good + [-20.0] * 30, -0.5, weeks=20)
    assert evaluate_rows(later, b=500)["status"] == "DELAY_JUSTIFIED"
    # Too many early signals without a T-72h quote, or a legacy CLV method -> fix the data, do not decide
    broken = _rows(good, -0.5)
    for r in broken[:5]:
        r["gain_72h"] = r["clv_72h"] = None
    assert evaluate_rows(broken, b=200)["status"] == "FAIL_PRECONDITIONS"
    legacy = _rows(good, -0.5)
    legacy[0]["clv_method"] = "line_novig_v1"
    assert evaluate_rows(legacy, b=200)["status"] == "FAIL_PRECONDITIONS"


def _seed_stale_consensus_game(db_file: Path, sport: str = "NBA", gid: str = "stale_1") -> str:
    """DAL @ GS 2026-12-22 14:25 CST: Curry ruled out, 5 books at 223.5/222.5, consensus still 227.5 from 34 min before."""
    init_db(db_path=db_file)
    now_u = datetime.now(timezone.utc)
    t_open, t_old, t_new = ((now_u - timedelta(minutes=m)).isoformat() for m in (1500, 36, 2))
    with db_session(db_path=db_file) as conn:
        conn.execute(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) "
            "VALUES (?, ?, 'Golden State Warriors', 'Dallas Mavericks', ?, 'scheduled')",
            (gid, sport, (now_u + timedelta(hours=7)).isoformat()),
        )
        conn.executemany(
            "INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, net_metric, pace_or_tempo, rest_days, injury_flag) "
            "VALUES (?, ?, ?, ?, ?, ?, 100.0, 2, 0)",
            [
                (sport, "Golden State Warriors", now_u.isoformat(), 112.0, 112.8, -0.8),
                (sport, "Dallas Mavericks", now_u.isoformat(), 113.8, 110.0, 3.8),
            ],
        )
        ins = (
            "INSERT INTO odds_snapshots (game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        conn.execute(ins, (gid, t_open, "consensus", "totals", 225.5, -111, 225.5, -116, 1))
        conn.execute(ins, (gid, t_old, "consensus", "totals", 227.5, -105, 227.5, -112, 0))
        for book, line, ov, un in (
            ("draftkings", 223.5, -110, -110),
            ("fanduel", 222.5, -110, -110),
            ("betrivers", 223.5, -115, -109),
            ("caesars", 223.5, -107, -113),
        ):
            conn.execute(ins, (gid, t_new, book, "totals", line, ov, line, un, 0))
        ml = (
            "INSERT INTO moneyline_odds (game_id, timestamp, bookmaker, home_odds, away_odds, is_opening, source) "
            "VALUES (?, ?, ?, ?, ?, ?, 'an_pregame')"
        )
        conn.execute(ml, (gid, t_open, "consensus", -150, 124, 1))
        # Moneyline consensus was refreshed in the same sync, but only half-way (-127/+107 vs books at pick'em)
        for book, h, a in (("consensus", -127, 107), ("draftkings", -110, -115), ("betrivers", -105, -120), ("caesars", -102, -117)):
            conn.execute(ml, (gid, t_new, book, h, a, 0))
    return gid


def test_stale_consensus_api_shows_live_book_line_and_skips(tmp_path: Path) -> None:
    db_file = tmp_path / "stale_api.db"
    gid = _seed_stale_consensus_game(db_file)
    client = TestClient(create_app(db_path=db_file))

    tot = next(s for s in client.get("/api/signals/active?market=totals").json()["signals"] if s["game_id"] == gid)
    assert tot["current_line"] == 223.5  # was 227.5
    assert tot["side_market_line"] == 223.5
    assert tot["stale_consensus"] is True
    assert (tot["verdict"], tot["tier"], tot["stake_units"], tot["kelly_units"]) == ("SKIP", 0, 0.0, 0.0)
    assert "consenso atrasado" in tot["verdict_reason"]
    assert tot["injury_shock"] is False

    ml = next(s for s in client.get("/api/signals/active?market=moneyline").json()["signals"] if s["game_id"] == gid)
    assert abs(ml["current_line"] - 48.43) <= 0.05  # BetRivers -105/-120, the median quote; was 53.66
    assert ml["stale_consensus"] is True
    assert ml["verdict"] == "SKIP" and ml["stake_units"] == 0.0

    hist = client.get(f"/api/odds/history/{gid}?market=totals").json()
    assert hist["current_home_line"] == 223.5
    assert [r["home_line"] for r in hist["by_bookmaker"]["consensus"]] == [225.5, 227.5]  # stored rows untouched


def test_stale_consensus_never_reaches_signals_log(tmp_path: Path) -> None:
    from engine.evaluator import run_signal_evaluation

    def _logged(stale: bool) -> list[tuple]:
        db_file = tmp_path / f"stale_log_{stale}.db"
        gid = _seed_stale_consensus_game(db_file)
        with db_session(db_path=db_file) as conn:
            # RLM + Sharp Money on the UNDER: a 2/3 signal that would be logged without the guard
            conn.execute("UPDATE odds_snapshots SET home_line = 231.5, away_line = 231.5 WHERE is_opening = 1")
            conn.execute(
                "INSERT INTO public_splits (game_id, timestamp, source, market, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct) "
                "VALUES (?, ?, 'action_network', 'totals', 70.0, 30.0, 35.0, 65.0)",
                (gid, datetime.now(timezone.utc).isoformat()),
            )
            if not stale:
                conn.execute("DELETE FROM odds_snapshots WHERE bookmaker != 'consensus'")
        run_signal_evaluation(db_path=db_file, send_alerts=False)
        with db_session(db_path=db_file, read_only=True) as conn:
            return [tuple(r) for r in conn.execute("SELECT market, recommended_side FROM signals_log WHERE market = 'totals'")]

    assert _logged(stale=False) == [("totals", "UNDER 227.5")]
    assert _logged(stale=True) == []


def test_stale_consensus_rule_boundaries() -> None:
    from engine.market_signals import live_quote_if_consensus_stale

    def row(book: str, line: float, ts: str = "2026-12-22T20:25:00+00:00", h: float | None = -110, a: float | None = -110) -> dict:
        return {"bookmaker": book, "timestamp": ts, "home_line": line, "away_line": line, "home_odds": h, "away_odds": a, "id": 1}

    old, new = "2026-12-22T19:51:00+00:00", "2026-12-22T20:25:00+00:00"
    cons = row("consensus", 227.5, old)

    def quote(books: list[dict], sport: str = "NBA", market: str = "totals", c: dict = cons) -> dict | None:
        return live_quote_if_consensus_stale(sport, market, c, books)

    three = [row("draftkings", 223.5), row("fanduel", 222.5), row("caesars", 223.5)]
    assert quote(three)["bookmaker"] == "draftkings"  # closest to the median, then configured book order
    # Only the latest quote of each book counts
    assert quote([*three, row("draftkings", 227.5, "2026-12-22T14:11:00+00:00")])["home_line"] == 223.5
    assert quote([row("draftkings", 223.5), row("fanduel", 222.5)]) is None  # two books are not enough
    assert quote([row(b, 223.5, "2026-12-22T19:31:00+00:00") for b in ("draftkings", "fanduel", "caesars")]) is None  # older than consensus
    assert quote([row(b, 227.0) for b in ("draftkings", "fanduel", "caesars")]) is None  # half a point is normal
    assert quote([row(b, 226.5) for b in ("draftkings", "fanduel", "caesars")])["home_line"] == 226.5  # one full point
    split = [row("draftkings", 223.5), row("fanduel", 222.5), row("caesars", 227.5), row("betmgm", 231.5)]
    assert quote(split) is None  # books disagree among themselves: not a stale consensus
    assert quote([row("draftkings", 223.5), row("fanduel", 222.5), row("caesars", 223.5, h=None)]) is None  # no real price
    # NHL puck lines flip between -1.5 and +1.5 at normal prices
    pl = [row(b, 1.5) for b in ("draftkings", "fanduel", "caesars")]
    assert quote(pl, sport="NHL", market="spreads", c=row("consensus", -1.5, old)) is None
    assert quote(pl, sport="NBA", market="spreads", c=row("consensus", -1.5, old)) is not None
    # Moneyline: 3 pp of no-vig probability, same-sync quotes count
    ml_cons = row("consensus", 0.0, new, -127, 107)
    ml = [row("draftkings", 0.0, new, -110, -115), row("betrivers", 0.0, new, -105, -120), row("caesars", 0.0, new, -102, -117)]
    assert quote(ml, market="moneyline", c=ml_cons)["bookmaker"] == "betrivers"
    assert quote([row(b, 0.0, new, -120, 100) for b in ("draftkings", "betrivers", "caesars")], market="moneyline", c=ml_cons) is None


def _seed_graded_prediction(conn, gid: str, sport: str, market: str, side_key: str, **over) -> None:
    """One final game plus its graded model_predictions_log row (columns overridable)."""
    now = datetime.now(timezone.utc)
    conn.execute(
        "INSERT OR IGNORE INTO games (game_id, sport, home_team, away_team, commence_time, status, home_score, away_score) "
        "VALUES (?, ?, 'Home Team', 'Away Team', ?, 'final', 110, 100)",
        (gid, sport, (now - timedelta(hours=5)).isoformat()),
    )
    row = {
        "game_id": gid, "sport": sport, "market": market, "timestamp": (now - timedelta(hours=6)).isoformat(),
        "verdict": "SKIP", "recommended_side": side_key, "side_key": side_key, "fair_line": 0.0, "market_line": 0.0,
        "stat_edge": 1.0, "cover_prob_pct": 52.0, "implied_prob_pct": 52.4, "no_vig_prob_pct": 50.0,
        "side_odds": -110.0, "ev_pct": 0.0, "bookmaker": "consensus", "closing_line": None, "clv_points": None,
        "clv_method": None, "outcome": "win", "graded_at": now.isoformat(), **over,
    }
    conn.execute(
        f"INSERT INTO model_predictions_log ({', '.join(row)}) VALUES ({', '.join(':' + k for k in row)})", row
    )


def test_legacy_null_clv_method_predictions_are_recomputed_once(tmp_path: Path) -> None:
    from validation.calibration import grade_model_predictions
    from validation.clv_tracker import CLV_METHOD_LINE, CLV_METHOD_ML

    db_file = tmp_path / "null_method.db"
    init_db(db_path=db_file)
    close_ts = (datetime.now(timezone.utc) - timedelta(hours=5, minutes=3)).isoformat()
    # -135/+115 that never moves: the legacy CLV compared the raw line with the no-vig close (vig credited as CLV)
    nv_over = round(100 * (135 / 235) / ((135 / 235) + (100 / 215)), 2)
    with db_session(db_path=db_file) as conn:
        for gid, market, side, line, h_odds, a_odds, nv in (
            ("leg_tot", "totals", "over", 220.0, -135.0, 115.0, nv_over),
            ("leg_spr", "spreads", "away", 4.5, 115.0, -135.0, nv_over),
            ("leg_1h", "totals_1h", "under", 110.5, 115.0, -135.0, nv_over),
        ):
            _seed_graded_prediction(
                conn, gid, "NBA", market, side, market_line=line, no_vig_prob_pct=nv, closing_line=line + 1.7, clv_points=1.7
            )
            home_line, away_line = (-line, line) if market == "spreads" else (line, line)
            conn.execute(
                "INSERT INTO odds_snapshots (game_id, bookmaker, market, timestamp, home_line, home_odds, away_line, away_odds, "
                "is_opening, is_closing) VALUES (?, 'consensus', ?, ?, ?, ?, ?, ?, 0, 1)",
                (gid, market, close_ts, home_line, h_odds, away_line, a_odds),
            )
        # Moneyline was always no-vig pp vs no-vig pp: only the label is missing, even if the stored close is not
        # what today's clean rows would give
        _seed_graded_prediction(
            conn, "leg_ml", "NBA", "moneyline", "home", market_line=55.0, closing_line=57.5, clv_points=2.5
        )
        conn.execute(
            "INSERT INTO moneyline_odds (game_id, bookmaker, timestamp, home_odds, away_odds, is_opening, is_closing) "
            "VALUES ('leg_ml', 'consensus', ?, -200, 170, 0, 1)",
            (close_ts,),
        )
        # No closing snapshot left: values cannot be recomputed, so the row stays unlabelled instead of passing as E-01
        _seed_graded_prediction(conn, "leg_noclose", "NBA", "totals", "over", market_line=220.0, closing_line=221.0, clv_points=1.0)

    def _rows() -> dict:
        with db_session(db_path=db_file, read_only=True) as conn:
            return {
                r["game_id"]: (r["closing_line"], r["clv_points"], r["clv_method"], r["outcome"])
                for r in conn.execute("SELECT * FROM model_predictions_log")
            }

    assert grade_model_predictions(db_path=db_file) == 4
    rows = _rows()
    for gid in ("leg_tot", "leg_spr", "leg_1h"):
        assert rows[gid][1:] == (0.0, CLV_METHOD_LINE, "win"), gid
    assert rows["leg_ml"] == (57.5, 2.5, CLV_METHOD_ML, "win")
    assert rows["leg_noclose"] == (221.0, 1.0, None, "win")
    assert grade_model_predictions(db_path=db_file) == 0  # once only
    assert _rows() == rows


def test_nhl_injury_fallback_window_signals_are_flagged_and_out_of_the_m03_clean_sample(tmp_path: Path) -> None:
    """The 10 NHL signals priced with the flat injury fallback stay in signals_log, visible, but not in M-03 counts."""
    import sqlite3

    from fastapi.testclient import TestClient

    from api.server import create_app
    from db.database import NHL_INJURY_FALLBACK_FLAG, NHL_INJURY_FALLBACK_SIGNAL_IDS
    from scripts.eval_m03_market_only_gate import evaluate_rows, load_population
    from validation.clv_tracker import compute_clv_summary

    assert NHL_INJURY_FALLBACK_SIGNAL_IDS == (381, 382, 392, 393, 399, 401, 405, 420, 421, 422)
    db_file = tmp_path / "nhl_window.db"
    init_db(db_path=db_file)
    in_window, after = "2026-12-18T13:11:20+00:00", "2026-12-21T21:51:10+00:00"
    # (id, sport, emitted): 393 and 399 in the window; 422 re-used by another sport and 405 emitted after the fix are
    # not the audited rows; 500 is an unlisted NHL row in the window (reported, never flagged by itself)
    seeds = [(391, "NBA", in_window), (393, "NHL", in_window), (399, "NHL", in_window), (405, "NHL", after),
             (422, "NBA", in_window), (500, "NHL", in_window)]
    with db_session(db_path=db_file) as conn:
        for sid, sport, ts in seeds:
            conn.execute(
                "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, home_score, away_score) "
                "VALUES (?, ?, 'Home Team', 'Away Team', '2026-12-22T01:00:00+00:00', 'final', 3, 2)",
                (f"g{sid}", sport),
            )
            conn.execute(
                "INSERT INTO signals_log (id, game_id, timestamp, fair_line, market_line_at_signal, stat_edge, rlm_detected, "
                "sharp_money_detected, recommended_side, stake_units, tier, market, side_odds, opp_odds, closing_line, "
                "clv_points, clv_method) VALUES (?, ?, ?, 1.0, 1.5, 0.5, 1, 1, 'Away Team +1.5', 0.5, 2, 'spreads', -150, 130, "
                "1.5, 0.4, ?)",
                (sid, f"g{sid}", ts, "pl_novig_prob_same_line_v1" if sport == "NHL" else "line_novig_sym_v2"),
            )
    init_db(db_path=db_file)
    init_db(db_path=db_file)  # idempotent
    with db_session(db_path=db_file, read_only=True) as conn:
        flags = {r["id"]: r["quality_flag"] for r in conn.execute("SELECT id, quality_flag FROM signals_log")}
        reports = conn.execute(
            "SELECT report_json FROM data_quality_reports WHERE kind = 'nhl_injury_fallback_signals'"
        ).fetchall()
    assert flags == {391: None, 393: NHL_INJURY_FALLBACK_FLAG, 399: NHL_INJURY_FALLBACK_FLAG, 405: None, 422: None, 500: None}
    assert len(reports) == 1
    report = json.loads(reports[0][0])
    assert report["flagged_ids"] == [393, 399] and report["unlisted_nhl_ids_in_window"] == [500]

    api = TestClient(create_app(db_path=db_file)).get("/api/validation/clv?market=spreads").json()
    assert api["overall"]["count"] == 6  # nothing deleted
    assert {r["id"] for r in api["recent_signals"] if r["quality_flag"] == NHL_INJURY_FALLBACK_FLAG} == {393, 399}
    assert api["quality_flags"] == {NHL_INJURY_FALLBACK_FLAG: 2}
    assert compute_clv_summary(db_path=db_file)["quality_flags"] == {NHL_INJURY_FALLBACK_FLAG: 2}

    conn = sqlite3.connect(db_file)
    try:
        gate = evaluate_rows(load_population(conn), b=200)
    finally:
        conn.close()
    assert gate["n_population"] == gate["n_graded"] == 4
    assert gate["excluded_quality_flag"] == {"n": 2, "ids": [393, 399]}
    assert gate["blocks"]["nhl_pp"]["all"]["n"] == 2 and gate["blocks"]["points"]["all"]["n"] == 2

    # 420 and 421 (ungraded totals) joined the list after the first eight were flagged: the next init_db flags only them
    with db_session(db_path=db_file) as conn:
        for sid in (420, 421):
            conn.execute(
                "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) "
                "VALUES (?, 'NHL', 'Home Team', 'Away Team', '2026-12-23T01:00:00+00:00', 'scheduled')",
                (f"g{sid}",),
            )
            conn.execute(
                "INSERT INTO signals_log (id, game_id, timestamp, fair_line, market_line_at_signal, stat_edge, recommended_side, "
                "stake_units, tier, market) VALUES (?, ?, '2026-12-21T10:11:27+00:00', 6.5, 6.0, 0.5, 'OVER 6.0', 0.5, 2, 'totals')",
                (sid, f"g{sid}"),
            )
    init_db(db_path=db_file)
    init_db(db_path=db_file)
    with db_session(db_path=db_file, read_only=True) as conn:
        late = conn.execute("SELECT id, quality_flag, clv_points FROM signals_log WHERE id IN (420, 421) ORDER BY id").fetchall()
        reports = conn.execute(
            "SELECT report_json FROM data_quality_reports WHERE kind = 'nhl_injury_fallback_signals' ORDER BY id"
        ).fetchall()
    assert [tuple(r) for r in late] == [(420, NHL_INJURY_FALLBACK_FLAG, None), (421, NHL_INJURY_FALLBACK_FLAG, None)]
    assert len(reports) == 2 and json.loads(reports[1][0])["flagged_ids"] == [420, 421]


def _last_card(market: str, side_key: str, side: str, line: float, odds: float, verdict: str = "PICK", **kw) -> dict:
    return {
        "game_id": "phi_lal", "market": market, "commence_time": "2026-12-25T22:00:00+00:00", "side_key": side_key,
        "recommended_side": side, "side_fair_line": line + 1, "side_market_line": line, "side_odds": odds,
        "odds_missing": False, "verdict": verdict, "stake_units": 0.0 if verdict == "SKIP" else 0.5, "tier": 2,
        "injury_shock": False, "bookmaker": "consensus", "confluence_pillars": {"rlm": True, "sharp_money": True}, **kw,
    }  # fmt: skip


def test_last_signals_record_what_the_card_said_at_kickoff(tmp_path: Path) -> None:
    """PHI @ LAL 2026-12-25: first signals on the Lakers, the card ended on Philadelphia ML. Both must be auditable."""
    from validation.last_signals import capture_last_signals

    db_file = tmp_path / "last.db"
    init_db(db_path=db_file)
    tip = datetime(2026, 12, 25, 22, 0, tzinfo=timezone.utc)
    first_ts = (tip - timedelta(hours=40)).isoformat()
    with db_session(db_path=db_file) as conn:
        conn.executemany(
            "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status) VALUES (?, 'NBA', ?, ?, ?, 'scheduled')",
            [
                ("phi_lal", "Los Angeles Lakers", "Philadelphia 76ers", tip.isoformat()),
                ("old", "Denver Nuggets", "Utah Jazz", (tip - timedelta(days=2)).isoformat()),
                ("quiet", "Boston Celtics", "Miami Heat", tip.isoformat()),
            ],
        )
        for gid, market, side, line in (
            ("phi_lal", "spreads", "Los Angeles Lakers -4.5", -4.5),
            ("phi_lal", "moneyline", "Los Angeles Lakers ML (-157)", 58.7),
            ("old", "spreads", "Denver Nuggets -3.5", -3.5),
        ):
            conn.execute(
                "INSERT INTO signals_log (game_id, timestamp, fair_line, market_line_at_signal, stat_edge, recommended_side, "
                "stake_units, closing_line, clv_points, tier, market, side_odds, opp_odds) "
                "VALUES (?, ?, -9.0, ?, 4.5, ?, 0.5, -2.0, -2.5, 2, ?, -113, -107)",
                (gid, (tip - timedelta(hours=70)).isoformat() if gid == "old" else first_ts, line, side, market),
            )

    def sync(minutes_before: float, *cards: dict) -> int:
        return capture_last_signals([{"signals": list(cards)}], db_path=db_file, now=tip - timedelta(minutes=minutes_before))

    quiet = _last_card("totals", "over", "OVER 220.5", 220.5, -110, "SKIP", game_id="quiet")
    lal_sp = _last_card("spreads", "home", "Los Angeles Lakers -4.5", -4.5, -113)
    lal_ml = _last_card("moneyline", "home", "Los Angeles Lakers ML (-157)", 58.7, -157)
    assert sync(2400, lal_sp, lal_ml, quiet) == 2  # a game that never had a signal is not stored
    lal_skip = _last_card("spreads", "home", "Los Angeles Lakers +1.5", 1.5, -114, "SKIP")
    phi_ml = _last_card("moneyline", "away", "Philadelphia 76ers ML (-105)", 48.0, -105)
    assert sync(9, lal_skip, phi_ml) == 2
    # Kickoff freezes the row, whatever a later payload says
    assert sync(0, lal_sp, lal_ml) == 0 and sync(-30, lal_sp, lal_ml) == 0

    client = TestClient(create_app(db_path=db_file))
    before = client.get("/api/validation/clv?market=spreads").json()
    assert before["last_signals"]["record"]["ALL"]["count"] == 0  # nothing graded until the game is final
    with db_session(db_path=db_file) as conn:
        conn.execute("UPDATE games SET status = 'final', home_score = 104, away_score = 126")

    res = client.get("/api/validation/clv?market=spreads").json()
    ml, sp = res["by_market"]["moneyline"], res["by_market"]["spreads"]
    # The frozen first signals and their aggregates are untouched
    assert [r["recommended_side"] for r in ml["recent_signals"]] == ["Los Angeles Lakers ML (-157)"]
    assert ml["recent_signals"][0]["outcome"] == "loss" and ml["overall"]["count"] == 1
    # The last signal has its own graded record at its own price
    (last,) = ml["last_signals"]["rows"]
    assert (last["recommended_side"], last["outcome"], last["minutes_before"]) == ("Philadelphia 76ers ML (-105)", "win", 9)
    assert last["rlm_detected"] and last["sharp_money_detected"] and last["profit_units"] == round(0.5 * 100 / 105, 2)
    assert ml["last_signals"]["record"]["ALL"] == ml["last_signals"]["record"]["NBA"] == {
        "count": 1, "wins": 1, "losses": 0, "pushes": 0, "net_units": 0.48, "roi_pct": 96.0,
    }  # fmt: skip
    assert ml["last_signals"]["record"]["NHL"]["count"] == 0
    # Each first signal says how it arrived at kickoff; the spread row points to the pick alive in Moneyline
    phi = {"side": "Philadelphia 76ers ML (-105)", "outcome": "win"}
    assert ml["recent_signals"][0]["at_start"] == {"state": "changed", **phi}
    by_game = {r["game_id"]: r["at_start"] for r in sp["recent_signals"]}
    assert by_game["phi_lal"] == {"state": "other_market", **phi}
    assert by_game["old"] is None  # finished before the record existed: unknown, never guessed
    assert sp["last_signals"]["rows"] == []  # a SKIP at kickoff is not a pick


def test_last_signals_same_side_skip_injury_shock_and_1h_grading(tmp_path: Path) -> None:
    from validation.last_signals import capture_last_signals

    db_file = tmp_path / "last_b.db"
    init_db(db_path=db_file)
    tip = datetime(2026, 12, 27, 18, 0, tzinfo=timezone.utc)
    with db_session(db_path=db_file) as conn:
        for gid in ("a", "b"):
            conn.execute(
                "INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, home_score, away_score, "
                "home_score_1h, away_score_1h) VALUES (?, 'NFL', 'Chicago Bears', 'Green Bay Packers', ?, 'final', 30, 10, 3, 7)",
                (gid, tip.isoformat()),
            )
            for market, line in (("totals", 44.5), ("spreads_1h", -1.5)):
                conn.execute(
                    "INSERT INTO signals_log (game_id, timestamp, fair_line, market_line_at_signal, stat_edge, recommended_side, "
                    "stake_units, closing_line, clv_points, tier, market, side_odds, opp_odds) "
                    "VALUES (?, ?, 41.0, ?, 3.0, ?, 0.5, 44.0, 0.5, 2, ?, -110, -110)",
                    (gid, (tip - timedelta(days=3)).isoformat(), line, "UNDER 44.5" if market == "totals" else "Chicago Bears -1.5", market),
                )
    kick = {"commence_time": tip.isoformat()}
    cards = [
        _last_card("totals", "under", "UNDER 39.5", 39.5, -108, game_id="a", **kick),  # same side, line moved
        _last_card("totals", "under", "UNDER 43.5", 43.5, -108, injury_shock=True, game_id="b", **kick),
        _last_card("spreads_1h", "away", "Green Bay Packers +0.5", 0.5, -115, game_id="a", odds_missing=True, **kick),
    ]
    assert capture_last_signals([{"signals": cards}], db_path=db_file, now=tip - timedelta(minutes=20)) == 3
    client = TestClient(create_app(db_path=db_file))
    tot = client.get("/api/validation/clv?market=spreads").json()["by_market"]["totals"]
    at = {r["game_id"]: r["at_start"] for r in tot["recent_signals"]}
    assert at == {"a": {"state": "same", "side": "UNDER 39.5", "outcome": "loss"}, "b": {"state": "skip"}}
    assert {r["game_id"]: r["outcome"] for r in tot["recent_signals"]}["a"] == "win"  # UNDER 44.5 won, 39.5 lost
    half = client.get("/api/validation/clv?market=spreads_1h").json()["by_market"]["spreads_1h"]
    (row,) = half["last_signals"]["rows"]
    assert (row["home_score"], row["away_score"], row["outcome"]) == (3, 7, "win")  # graded on the 1H score
    assert row["odds_missing"] and half["last_signals"]["record"]["NFL"]["net_units"] == 0.0  # no price, never in ROI


def test_static_bundle_captures_last_signals_and_survives_a_capture_failure(tmp_path: Path, monkeypatch) -> None:
    import scripts.export_static as exp_mod

    db_file = tmp_path / "bundle.db"
    init_db(db_path=db_file)
    files, meta = exp_mod.build_static_bundle(db_path=db_file)
    assert meta["last_signals_captured"] == 0 and files["clv.json"]["last_signals"]["rows"] == []

    def boom(*a, **k):
        raise RuntimeError("capture failed")

    monkeypatch.setattr(exp_mod, "capture_last_signals", boom)
    files, meta = exp_mod.build_static_bundle(db_path=db_file)
    assert meta["last_signals_captured"] is None and "spreads.json" in files
