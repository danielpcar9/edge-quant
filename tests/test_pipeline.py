"""End-to-end verification tests covering Steps 1 through 6 backend logic."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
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
        "games",
        "moneyline_odds",
        "odds_snapshots",
        "public_splits",
        "signals_log",
        "team_defensive_context",
        "team_injuries",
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
    # NBA Fair Line with Away B2B penalty (+1.5 to home) and 0.78 NetRtg shrinkage
    fair = calculate_nba_fair_line(
        {"team": "Oklahoma City Thunder", "off_metric": 119.0, "def_metric": 106.0, "net_metric": 13.0, "pace_or_tempo": 100.0, "rest_days": 2},
        {"team": "Denver Nuggets", "off_metric": 117.0, "def_metric": 114.0, "net_metric": 3.0, "pace_or_tempo": 100.0, "rest_days": 0},
    )
    # (13 - 3) * 0.78 * (99.8/100) + 2.5 + 1.5 = +11.78 => fair_home_spread = -11.78
    assert fair.fair_home_spread == -11.78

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
    normal_snaps = [
        {"timestamp": (t0 - timedelta(hours=5)).isoformat(), "home_line": -7.5, "is_opening": 1},
        {"timestamp": t0.isoformat(), "home_line": -9.0, "is_opening": 0},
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
    assert sig.stat_edge == 2.78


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
            VALUES ('g_rlm_only', ?, 'action_network', 'spreads', 68.0, 32.0, 69.0, 31.0)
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
    assert meta["spreads_count"] == 7
    assert meta["clv_count"] == 24
    for fname in ("spreads.json", "totals.json", "clv.json", "history.json", "meta.json"):
        assert (out_dir / fname).exists() and (out_dir / fname).stat().st_size > 10






