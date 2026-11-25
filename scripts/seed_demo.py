"""Seed realistic NFL & NBA time-series snapshots, public splits, team stats, and audited CLV history."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

from config.settings import settings
from db.database import db_session, init_db
from engine.evaluator import run_signal_evaluation
from validation.clv_tracker import export_weekly_clv_report


def seed_demo_data(db_path: Path | None = None, reset: bool = True) -> None:
    target = Path(db_path or settings.db_path)
    if reset and target.exists():
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{target}{suffix}")
            if p.exists():
                p.unlink()

    init_db(db_path=target)
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()

    # 1. Team stats (NFL weighted EPA/play + NBA NetRtg / Pace / Rest)
    nfl_teams = [
        ("Detroit Lions", 0.145, -0.055, 66.2, 7, 0, 0.200, 0.512),
        ("Green Bay Packers", 0.082, -0.024, 63.8, 7, 0, 0.106, 0.478),
        ("Buffalo Bills", 0.132, -0.041, 64.9, 7, 0, 0.173, 0.501),
        ("Kansas City Chiefs", 0.095, -0.048, 65.1, 7, 0, 0.143, 0.489),
        ("Baltimore Ravens", 0.158, 0.012, 65.8, 7, 0, 0.146, 0.519),
        ("Pittsburgh Steelers", 0.021, -0.078, 62.4, 7, 0, 0.099, 0.452),
        ("Philadelphia Eagles", 0.118, -0.052, 66.0, 7, 0, 0.170, 0.495),
        ("Washington Commanders", 0.094, 0.046, 64.5, 7, 0, 0.048, 0.476),
        ("Minnesota Vikings", 0.068, -0.088, 63.1, 7, 0, 0.156, 0.471),
        ("Chicago Bears", -0.042, -0.015, 62.0, 7, 0, -0.027, 0.431),
        ("San Francisco 49ers", 0.075, -0.012, 64.0, 7, 0, 0.087, 0.482),
        ("Seattle Seahawks", 0.015, 0.035, 63.5, 7, 0, -0.020, 0.449),
    ]

    nba_teams = [
        ("Boston Celtics", 121.4, 109.8, 97.6, 2, 0, 11.6),
        ("Cleveland Cavaliers", 120.2, 110.5, 99.8, 1, 0, 9.7),
        ("Oklahoma City Thunder", 118.9, 105.4, 100.4, 2, 0, 13.5),
        ("Denver Nuggets", 117.1, 113.2, 98.9, 0, 0, 3.9),  # B2B!
        ("New York Knicks", 119.5, 112.1, 96.4, 1, 0, 7.4),
        ("Milwaukee Bucks", 115.2, 114.6, 99.1, 0, 0, 0.6),  # B2B!
        ("Minnesota Timberwolves", 114.8, 108.9, 98.2, 2, 0, 5.9),
        ("Golden State Warriors", 116.4, 110.2, 101.2, 1, 0, 6.2),
        ("Dallas Mavericks", 117.8, 112.4, 99.5, 1, 0, 5.4),
        ("Los Angeles Lakers", 115.6, 114.9, 100.1, 1, 0, 0.7),
        ("Memphis Grizzlies", 118.2, 111.0, 103.4, 2, 0, 7.2),
        ("Phoenix Suns", 116.0, 115.2, 98.5, 1, 0, 0.8),
    ]

    with db_session(db_path=target) as conn:
        for t in nfl_teams:
            conn.execute(
                """
                INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, pace_or_tempo, rest_days, injury_flag, net_metric, success_rate)
                VALUES ('NFL', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (t[0], now_iso, t[1], t[2], t[3], t[4], t[5], t[6], t[7]),
            )

        for t in nba_teams:
            conn.execute(
                """
                INSERT INTO team_stats (sport, team, updated_at, off_metric, def_metric, pace_or_tempo, rest_days, injury_flag, net_metric, success_rate)
                VALUES ('NBA', ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (t[0], now_iso, t[1], t[2], t[3], t[4], t[5], t[6]),
            )

        # 2. Upcoming active scheduled games (3 NFL + 4 NBA)
        upcoming_specs = [
            # NFL Tier 1: RLM + Key #3 crossover + Sharp Money on Detroit Lions (Home)
            # Fair home spread ~ -((0.200 - 0.106)*65 + 1.8) = -7.9 -> Market opens -3.5, moves to -5.5 (crossed -4/-5? Let's make Chiefs @ Bills cross #3!)
            {
                "game_id": "nfl_2026_w12_kc_buf",
                "sport": "NFL",
                "home_team": "Buffalo Bills",
                "away_team": "Kansas City Chiefs",
                "commence_time": (now + timedelta(hours=18)).isoformat(),
                # Fair home spread: -((0.173 - 0.143)*65 + 1.8) = -3.75 -> Market opens -2.0, moves through -3.0 to -3.5? Wait: we want edge >= 1.5!
                # Let's give Buffalo market line -1.5 (moved from +0.5 -> -1.5, or opened -1.0 -> -2.0? No, if we want Home edge >= 1.5 with fair -3.75, market should be around -2.0!)
                # Let's make opening -0.5 -> -1.5 -> -2.0? Or use Lions vs Packers (fair -7.9, open -4.0 -> -5.5 -> -6.0)!
                "pinnacle_series": [(-0.5, -108, -108), (-1.0, -110, -106), (-1.5, -107, -109), (-2.0, -105, -111)],
                "dk_series": [(-0.5, -110, -110), (-1.5, -110, -110), (-2.0, -108, -112)],
                "splits": (34.0, 66.0, 61.0, 39.0),  # 34% bets on Bills, 61% money (+27% sharp diff!), line moved toward Bills!
            },
            # NFL Tier 1: RLM across Key Number #7 + Sharp Money on Detroit Lions (Home)
            {
                "game_id": "nfl_2026_w12_gb_det",
                "sport": "NFL",
                "home_team": "Detroit Lions",
                "away_team": "Green Bay Packers",
                "commence_time": (now + timedelta(hours=21)).isoformat(),
                # Fair home spread ~ -7.91; Market opens -4.5 -> -5.0 -> -5.5 -> -6.0 (1.5 pt RLM toward Detroit, edge 1.91 pts)
                "pinnacle_series": [(-4.5, -108, -108), (-5.0, -109, -107), (-5.5, -106, -110), (-6.0, -108, -108)],
                "dk_series": [(-4.5, -110, -110), (-5.5, -110, -110), (-6.0, -110, -110)],
                "splits": (37.0, 63.0, 58.0, 42.0),  # 37% bets, 58% money (+21% sharp diff!)
            },
            # NFL Tier 2: Pure statistical edge on Philadelphia Eagles vs Washington (fair ~ -9.7, market -7.0, no RLM)
            {
                "game_id": "nfl_2026_w12_was_phi",
                "sport": "NFL",
                "home_team": "Philadelphia Eagles",
                "away_team": "Washington Commanders",
                "commence_time": (now + timedelta(hours=24)).isoformat(),
                "pinnacle_series": [(-6.5, -108, -108), (-6.5, -112, -104), (-7.0, -108, -108)],
                "dk_series": [(-6.5, -110, -110), (-7.0, -110, -110)],
                "splits": (56.0, 44.0, 59.0, 41.0),
            },
            # NBA Tier 1: OKC Home vs Denver (Denver on B2B! Fair home spread ~ -13.6; Market opens -8.5 -> -10.5, RLM + Sharp!)
            {
                "game_id": "nba_2026_den_okc",
                "sport": "NBA",
                "home_team": "Oklahoma City Thunder",
                "away_team": "Denver Nuggets",
                "commence_time": (now + timedelta(hours=4)).isoformat(),
                "pinnacle_series": [(-8.5, -108, -108), (-9.0, -109, -107), (-9.5, -107, -109), (-10.0, -106, -110), (-10.5, -108, -108)],
                "dk_series": [(-8.5, -110, -110), (-9.5, -110, -110), (-10.5, -110, -110)],
                "splits": (36.0, 64.0, 62.0, 38.0),  # +26% sharp money on OKC + 2.0pt RLM
            },
            # NBA Tier 1: New York Knicks vs Milwaukee Bucks (Bucks B2B! Fair ~ -10.6; Market opens -6.5 -> -8.0, RLM + Sharp)
            {
                "game_id": "nba_2026_mil_nyk",
                "sport": "NBA",
                "home_team": "New York Knicks",
                "away_team": "Milwaukee Bucks",
                "commence_time": (now + timedelta(hours=5, minutes=30)).isoformat(),
                "pinnacle_series": [(-6.5, -108, -108), (-7.0, -108, -108), (-7.5, -110, -106), (-8.0, -107, -109)],
                "dk_series": [(-6.5, -110, -110), (-7.5, -110, -110), (-8.0, -110, -110)],
                "splits": (38.0, 62.0, 57.0, 43.0),  # +19% sharp money + 1.5pt RLM
            },
            # NBA Tier 2: Memphis Grizzlies vs Phoenix Suns (Fair ~ -8.9; Market -5.5 -> -5.5, Pure Stat Edge 3.4 pts)
            {
                "game_id": "nba_2026_phx_mem",
                "sport": "NBA",
                "home_team": "Memphis Grizzlies",
                "away_team": "Phoenix Suns",
                "commence_time": (now + timedelta(hours=6)).isoformat(),
                "pinnacle_series": [(-5.5, -108, -108), (-5.5, -109, -107), (-5.5, -107, -109)],
                "dk_series": [(-5.5, -110, -110), (-5.5, -110, -110)],
                "splits": (51.0, 49.0, 56.0, 44.0),
            },
            # NBA Injury Shock Blocked Example: Dallas Mavericks vs Lakers (+3.5 pt jump in 8 mins!)
            {
                "game_id": "nba_2026_lal_dal",
                "sport": "NBA",
                "home_team": "Dallas Mavericks",
                "away_team": "Los Angeles Lakers",
                "commence_time": (now + timedelta(hours=3)).isoformat(),
                "pinnacle_series": [(-7.0, -108, -108), (-7.0, -108, -108), (-3.5, -110, -106)],
                "dk_series": [(-7.0, -110, -110), (-3.5, -110, -110)],
                "splits": (33.0, 67.0, 54.0, 46.0),
                "rapid_shock": True,
            },
        ]

        for spec in upcoming_specs:
            conn.execute(
                """
                INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status)
                VALUES (?, ?, ?, ?, ?, 'scheduled')
                """,
                (spec["game_id"], spec["sport"], spec["home_team"], spec["away_team"], spec["commence_time"]),
            )

            pin = spec["pinnacle_series"]
            n_pts = len(pin)
            for idx, (hl, ho, ao) in enumerate(pin):
                if spec.get("rapid_shock") and idx == n_pts - 1:
                    ts = (now - timedelta(minutes=2)).isoformat()
                elif spec.get("rapid_shock") and idx == n_pts - 2:
                    ts = (now - timedelta(minutes=10)).isoformat()
                else:
                    ts = (now - timedelta(hours=(n_pts - idx) * 2)).isoformat()

                conn.execute(
                    """
                    INSERT INTO odds_snapshots (
                        game_id, timestamp, bookmaker, market,
                        home_line, home_odds, away_line, away_odds, is_opening, is_closing
                    ) VALUES (?, ?, 'pinnacle', 'spreads', ?, ?, ?, ?, ?, 0)
                    """,
                    (spec["game_id"], ts, hl, ho, -hl, ao, 1 if idx == 0 else 0),
                )

            for idx, (hl, ho, ao) in enumerate(spec["dk_series"]):
                ts = (now - timedelta(hours=(len(spec["dk_series"]) - idx) * 2)).isoformat()
                conn.execute(
                    """
                    INSERT INTO odds_snapshots (
                        game_id, timestamp, bookmaker, market,
                        home_line, home_odds, away_line, away_odds, is_opening, is_closing
                    ) VALUES (?, ?, 'draftkings', 'spreads', ?, ?, ?, ?, ?, 0)
                    """,
                    (spec["game_id"], ts, hl, ho, -hl, ao, 1 if idx == 0 else 0),
                )

            hb, ab, hm, am = spec["splits"]
            conn.execute(
                """
                INSERT INTO public_splits (game_id, timestamp, source, home_bets_pct, away_bets_pct, home_money_pct, away_money_pct)
                VALUES (?, ?, 'action_network', ?, ?, ?, ?)
                """,
                (spec["game_id"], now_iso, hb, ab, hm, am),
            )

        # 3. Historical completed games (24 audited signals across NFL & NBA for CLV tracker & dashboard KPIs)
        historical_cases = [
            # (gid, sport, home, away, h_score, a_score, side_str, is_home, fair_l, taken_l, close_l, rlm, sharp, tier, stake, days_ago)
            ("hist_nfl_01", "NFL", "Detroit Lions", "Minnesota Vikings", 31, 23, "Detroit Lions -2.5", True, -4.4, -2.5, -4.0, 1, 1, 1, 1.0, 14),
            ("hist_nfl_02", "NFL", "Pittsburgh Steelers", "Baltimore Ravens", 20, 17, "Pittsburgh Steelers +4.5", True, +2.4, +4.5, +3.0, 1, 1, 1, 1.0, 14),
            ("hist_nfl_03", "NFL", "Kansas City Chiefs", "Buffalo Bills", 24, 27, "Buffalo Bills +2.5", False, +0.5, +2.5, +1.0, 1, 0, 1, 1.0, 13),
            ("hist_nfl_04", "NFL", "Philadelphia Eagles", "Green Bay Packers", 28, 20, "Philadelphia Eagles -3.0", True, -5.2, -3.0, -4.5, 0, 1, 1, 1.0, 13),
            ("hist_nfl_05", "NFL", "San Francisco 49ers", "Seattle Seahawks", 24, 21, "San Francisco 49ers -5.5", True, -7.8, -5.5, -5.0, 0, 0, 2, 0.5, 12),
            ("hist_nfl_06", "NFL", "Chicago Bears", "Washington Commanders", 17, 24, "Washington Commanders -2.0", False, -4.1, -2.0, -3.0, 1, 1, 1, 1.0, 11),
            ("hist_nfl_07", "NFL", "Buffalo Bills", "Miami Dolphins", 30, 17, "Buffalo Bills -5.5", True, -7.9, -5.5, -6.5, 0, 1, 1, 1.0, 10),
            ("hist_nfl_08", "NFL", "Baltimore Ravens", "Cincinnati Bengals", 34, 31, "Cincinnati Bengals +6.5", False, +3.8, +6.5, +5.5, 0, 0, 2, 0.5, 9),
            ("hist_nfl_09", "NFL", "Green Bay Packers", "Chicago Bears", 27, 13, "Green Bay Packers -4.5", True, -6.8, -4.5, -5.5, 1, 0, 1, 1.0, 7),
            ("hist_nfl_10", "NFL", "Minnesota Vikings", "Detroit Lions", 21, 24, "Minnesota Vikings +3.5", True, +1.5, +3.5, +2.5, 0, 1, 1, 1.0, 7),
            ("hist_nfl_11", "NFL", "Seattle Seahawks", "Arizona Cardinals", 20, 23, "Seattle Seahawks -3.5", True, -5.8, -3.5, -3.0, 0, 0, 2, 0.5, 6),
            ("hist_nfl_12", "NFL", "Kansas City Chiefs", "Denver Broncos", 23, 16, "Kansas City Chiefs -6.5", True, -8.9, -6.5, -7.0, 0, 0, 2, 0.5, 5),
            # NBA historical games
            ("hist_nba_01", "NBA", "Boston Celtics", "Milwaukee Bucks", 119, 105, "Boston Celtics -6.5", True, -9.2, -6.5, -8.0, 1, 1, 1, 1.0, 12),
            ("hist_nba_02", "NBA", "Oklahoma City Thunder", "Golden State Warriors", 118, 104, "Oklahoma City Thunder -5.5", True, -8.4, -5.5, -7.0, 1, 1, 1, 1.0, 11),
            ("hist_nba_03", "NBA", "Cleveland Cavaliers", "New York Knicks", 114, 108, "Cleveland Cavaliers -3.0", True, -5.8, -3.0, -4.5, 1, 0, 1, 1.0, 10),
            ("hist_nba_04", "NBA", "Minnesota Timberwolves", "Denver Nuggets", 112, 103, "Minnesota Timberwolves -2.5", True, -5.1, -2.5, -3.5, 0, 1, 1, 1.0, 9),
            ("hist_nba_05", "NBA", "Memphis Grizzlies", "Los Angeles Lakers", 124, 111, "Memphis Grizzlies -4.0", True, -7.2, -4.0, -5.5, 1, 1, 1, 1.0, 8),
            ("hist_nba_06", "NBA", "Dallas Mavericks", "Phoenix Suns", 109, 113, "Dallas Mavericks -3.5", True, -6.4, -3.5, -3.0, 0, 0, 2, 0.5, 7),
            ("hist_nba_07", "NBA", "New York Knicks", "Boston Celtics", 104, 116, "Boston Celtics -4.5", False, -7.0, -4.5, -6.0, 1, 1, 1, 1.0, 6),
            ("hist_nba_08", "NBA", "Golden State Warriors", "Memphis Grizzlies", 115, 118, "Memphis Grizzlies +3.5", False, +0.9, +3.5, +2.0, 0, 1, 1, 1.0, 5),
            ("hist_nba_09", "NBA", "Denver Nuggets", "Oklahoma City Thunder", 106, 114, "Oklahoma City Thunder -2.0", False, -4.8, -2.0, -3.5, 1, 1, 1, 1.0, 4),
            ("hist_nba_10", "NBA", "Los Angeles Lakers", "Cleveland Cavaliers", 110, 121, "Cleveland Cavaliers -4.5", False, -7.7, -4.5, -5.0, 0, 0, 2, 0.5, 3),
            ("hist_nba_11", "NBA", "Phoenix Suns", "Minnesota Timberwolves", 108, 105, "Minnesota Timberwolves -2.5", False, -5.7, -2.5, -2.0, 0, 0, 2, 0.5, 2),
            ("hist_nba_12", "NBA", "Milwaukee Bucks", "Dallas Mavericks", 112, 119, "Dallas Mavericks +2.5", False, -0.4, +2.5, +1.0, 1, 0, 1, 1.0, 1),
        ]

        for row in historical_cases:
            gid, sp, home, away, hs, as_, side_str, is_home, fair_l, taken_l, close_l, rlm, sharp, tier, stake, days_ago = row
            commence = now - timedelta(days=days_ago)
            sig_ts = (commence - timedelta(hours=4)).isoformat()
            close_ts = (commence - timedelta(minutes=4)).isoformat()
            home_close = close_l if is_home else -close_l
            away_close = -home_close

            conn.execute(
                """
                INSERT INTO games (game_id, sport, home_team, away_team, commence_time, status, home_score, away_score)
                VALUES (?, ?, ?, ?, ?, 'final', ?, ?)
                """,
                (gid, sp, home, away, commence.isoformat(), hs, as_),
            )
            conn.execute(
                """
                INSERT INTO odds_snapshots (
                    game_id, timestamp, bookmaker, market,
                    home_line, home_odds, away_line, away_odds, is_opening, is_closing
                ) VALUES (?, ?, 'pinnacle', 'spreads', ?, -108, ?, -108, 0, 1)
                """,
                (gid, close_ts, home_close, away_close),
            )
            conn.execute(
                """
                INSERT INTO signals_log (
                    game_id, timestamp, fair_line, market_line_at_signal,
                    stat_edge, rlm_detected, sharp_money_detected,
                    recommended_side, stake_units, tier, bookmaker, injury_shock_blocked, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pinnacle', 0, ?)
                """,
                (
                    gid,
                    sig_ts,
                    fair_l,
                    taken_l,
                    round(abs(fair_l - taken_l), 2),
                    rlm,
                    sharp,
                    side_str,
                    stake,
                    tier,
                    "Tier 1 Edge + Market" if (rlm or sharp) else "Tier 2 Stat Edge",
                ),
            )

    # Run evaluator on upcoming games (no Telegram spam) and run CLV tracker on historical games
    new_sigs = run_signal_evaluation(send_alerts=False, db_path=target)
    print(f"[SEED] Active signals generated: {len(new_sigs)}")
    export_weekly_clv_report(db_path=target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed realistic demo data for sports_mvp")
    parser.add_argument("--no-reset", action="store_true", help="Do not delete existing DB before seeding")
    args = parser.parse_args()
    seed_demo_data(reset=not args.no_reset)
