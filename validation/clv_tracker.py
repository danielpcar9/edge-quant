"""Post-game Closing Line Value (CLV) tracker and weekly validation reporter (console + CSV)."""

from __future__ import annotations

import csv
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.settings import settings
from db.database import db_session
from engine.probability import no_vig_implied_probs
from ingestors.odds_api import finalize_closing_lines, parse_utc

logger = logging.getLogger(__name__)


def american_to_implied_prob(odds: float | None) -> float:
    """Convert American odds (e.g., -110, +105) to raw implied probability."""
    if odds is None or odds == 0:
        return 0.5
    if odds < 0:
        return abs(odds) / (abs(odds) + 100.0)
    return 100.0 / (odds + 100.0)


def compute_no_vig_closing_line(
    side_line: float,
    side_odds: float | None,
    opp_odds: float | None,
    sport: str = "NFL",
    is_total: bool = False,
    is_over: bool = True,
) -> float:
    """
    Compute vig-free (no-vig) closing spread or total from Pinnacle closing line & two-way odds.
    Symmetric odds (-108/-108) => exact line; shaded odds adjust smoothly by probability delta.
    """
    p_side = american_to_implied_prob(side_odds)
    p_opp = american_to_implied_prob(opp_odds)
    total = p_side + p_opp
    if total <= 0:
        return round(side_line, 2)

    novig_prob = p_side / total
    # Standard probability-to-points/goals slope near 50% (NFL ~0.045/pt, NBA ~0.032/pt, NHL ~0.17/goal)
    sp = sport.upper()
    if sp == "NFL":
        prob_per_half_pt = 0.0225
    elif sp == "NHL":
        prob_per_half_pt = 0.085
    else:
        prob_per_half_pt = 0.016
    delta_prob = novig_prob - 0.5
    point_adjustment = (delta_prob / prob_per_half_pt) * 0.5
    if is_total:
        # Higher win prob on OVER => true vig-free total is HIGHER; higher prob on UNDER => LOWER
        return round(side_line + point_adjustment if is_over else side_line - point_adjustment, 2)
    # Spreads: higher win prob on this side => true vig-free spread is tighter (more negative / less positive)
    return round(side_line - point_adjustment, 2)


def _side_is_home(recommended_side: str, home_team: str, away_team: str) -> bool:
    rec_lower = recommended_side.lower()
    if home_team.lower() in rec_lower:
        return True
    if away_team.lower() in rec_lower:
        return False
    # Fallback: check mascot match
    home_mascot = home_team.split()[-1].lower()
    return home_mascot in rec_lower


def update_clv_records(db_path: Path | None = None, now: datetime | None = None) -> int:
    """
    Match started/final games' signals_log rows with Pinnacle (or sharp fallback) closing lines,
    compute no-vig closing line and CLV in points:
        CLV (points) = market_line_at_signal - no_vig_closing_line
    """
    ref_dt = now or datetime.now(timezone.utc)
    ref_iso = ref_dt.isoformat()
    finalize_closing_lines(db_path=db_path, now=ref_dt)

    updated = 0
    with db_session(db_path=db_path) as conn:
        pending = conn.execute(
            """
            SELECT s.id, s.game_id, s.timestamp, s.market_line_at_signal, s.recommended_side,
                   COALESCE(s.market, 'spreads') AS market,
                   g.sport, g.home_team, g.away_team, g.commence_time
            FROM signals_log s
            JOIN games g ON g.game_id = s.game_id
            WHERE s.clv_points IS NULL
              AND s.injury_shock_blocked = 0
              AND s.stake_units > 0
              AND g.commence_time <= ?
            """,
            (ref_iso,),
        ).fetchall()

        for sig in pending:
            # Strict pre-game guard: never audit signals recorded at or after tipoff/kickoff (zero look-ahead)
            try:
                if parse_utc(str(sig["timestamp"])) >= parse_utc(str(sig["commence_time"])):
                    continue
            except Exception:
                continue
            sig_market = str(sig["market"] or "spreads")
            # Moneyline CLV: closing no-vig win probability (%) minus taken no-vig win probability (%)
            if sig_market == "moneyline":
                closing_ml = None
                for book in ("pinnacle", "circa", "consensus", "draftkings", "fanduel"):
                    closing_ml = conn.execute(
                        """
                        SELECT home_odds, away_odds
                        FROM moneyline_odds
                        WHERE game_id = ? AND bookmaker = ? AND is_closing = 1
                          AND home_odds IS NOT NULL AND away_odds IS NOT NULL
                        ORDER BY timestamp DESC, id DESC
                        LIMIT 1
                        """,
                        (sig["game_id"], book),
                    ).fetchone()
                    if closing_ml:
                        break
                if not closing_ml:
                    continue
                close_hp, close_ap = no_vig_implied_probs(closing_ml["home_odds"], closing_ml["away_odds"])
                if close_hp is None or close_ap is None:
                    continue
                is_home = _side_is_home(sig["recommended_side"], sig["home_team"], sig["away_team"])
                no_vig_close = round(close_hp if is_home else close_ap, 2)
                clv_points = round(no_vig_close - float(sig["market_line_at_signal"]), 2)
            else:
                # Prefer Pinnacle closing line as absolute market truth, fallback to Circa/Consensus/retail
                closing = None
                for book in ("pinnacle", "circa", "consensus", "draftkings", "fanduel"):
                    closing = conn.execute(
                        """
                        SELECT home_line, home_odds, away_line, away_odds
                        FROM odds_snapshots
                        WHERE game_id = ? AND bookmaker = ? AND market = ? AND is_closing = 1
                        ORDER BY timestamp DESC, id DESC
                        LIMIT 1
                        """,
                        (sig["game_id"], book, sig_market),
                    ).fetchone()
                    if closing:
                        break

                if not closing:
                    continue

                if sig_market in ("totals", "totals_1h"):
                    is_over = str(sig["recommended_side"]).strip().upper().startswith("OVER")
                    raw_close = float(closing["home_line"])
                    side_odds = closing["home_odds"] if is_over else closing["away_odds"]
                    opp_odds = closing["away_odds"] if is_over else closing["home_odds"]
                    no_vig_close = compute_no_vig_closing_line(
                        raw_close,
                        side_odds,
                        opp_odds,
                        sport=sig["sport"],
                        is_total=True,
                        is_over=is_over,
                    )
                    # OVER benefits when closing total rises; UNDER benefits when closing total drops
                    taken = float(sig["market_line_at_signal"])
                    clv_points = round((no_vig_close - taken) if is_over else (taken - no_vig_close), 2)
                else:
                    is_home = _side_is_home(sig["recommended_side"], sig["home_team"], sig["away_team"])
                    if is_home:
                        raw_close = float(closing["home_line"])
                        no_vig_close = compute_no_vig_closing_line(
                            raw_close,
                            closing["home_odds"],
                            closing["away_odds"],
                            sport=sig["sport"],
                        )
                    else:
                        raw_close = float(closing["away_line"]) if closing["away_line"] is not None else -float(closing["home_line"])
                        no_vig_close = compute_no_vig_closing_line(
                            raw_close,
                            closing["away_odds"],
                            closing["home_odds"],
                            sport=sig["sport"],
                        )
                    clv_points = round(float(sig["market_line_at_signal"]) - no_vig_close, 2)

            conn.execute(
                """
                UPDATE signals_log
                SET closing_line = ?, clv_points = ?
                WHERE id = ?
                """,
                (no_vig_close, clv_points, sig["id"]),
            )
            updated += 1

    logger.info("CLV tracker updated %d post-game signals.", updated)
    from validation.calibration import grade_model_predictions

    grade_model_predictions(db_path=db_path, now=ref_dt)
    return updated


def compute_clv_summary(db_path: Path | None = None, market: str = "spreads") -> dict[str, Any]:
    """Compute deduplicated (1 signal per unique game) CLV validation metrics + MAE at Signal vs Closing."""
    with db_session(db_path=db_path, read_only=False) as conn:
        rows = conn.execute(
            """
            SELECT s.*, g.sport, g.home_team, g.away_team, g.commence_time
            FROM signals_log s
            JOIN games g ON g.game_id = s.game_id
            WHERE s.clv_points IS NOT NULL
              AND COALESCE(s.market, 'spreads') = ?
              AND s.injury_shock_blocked = 0
              AND s.stake_units > 0
            ORDER BY s.timestamp ASC, s.id ASC
            """,
            (market,),
        ).fetchall()

        records: list[dict[str, Any]] = []
        seen_games: set[str] = set()
        for row in rows:
            # Strict pre-game guard: exclude any retroactive/post-tipoff backfill rows from CLV audit
            try:
                if parse_utc(str(row["timestamp"])) >= parse_utc(str(row["commence_time"])):
                    continue
            except Exception:
                continue
            gid = str(row["game_id"])
            if gid in seen_games:
                continue
            seen_games.add(gid)
            d = dict(row)
            # Apples-to-apples baseline: compare fair_line vs market_line_at_signal (same injury state) vs closing_line
            d["opening_line"] = float(d["market_line_at_signal"])
            records.append(d)

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(subset)
        if n == 0:
            return {
                "count": 0,
                "positive_clv_pct": 0.0,
                "avg_clv_points": 0.0,
                "total_clv_points": 0.0,
                "mae_vs_opening": 0.0,
                "mae_vs_closing": 0.0,
            }
        pos = sum(1 for r in subset if float(r["clv_points"]) > 0)
        avg = sum(float(r["clv_points"]) for r in subset) / n
        total = sum(float(r["clv_points"]) for r in subset)
        mae_open = sum(abs(float(r["fair_line"]) - float(r["opening_line"])) for r in subset) / n
        mae_close = sum(abs(float(r["fair_line"]) - float(r["closing_line"])) for r in subset) / n
        return {
            "count": n,
            "positive_clv_pct": round((pos / n) * 100.0, 2),
            "avg_clv_points": round(avg, 3),
            "total_clv_points": round(total, 2),
            "mae_vs_opening": round(mae_open, 2),
            "mae_vs_closing": round(mae_close, 2),
        }

    nfl_rows = [r for r in records if r["sport"] == "NFL"]
    nba_rows = [r for r in records if r["sport"] == "NBA"]
    nhl_rows = [r for r in records if r["sport"] == "NHL"]
    stats_only = [r for r in records if not r["rlm_detected"] and not r["sharp_money_detected"]]
    stats_plus_market = [r for r in records if r["rlm_detected"] or r["sharp_money_detected"]]

    return {
        "overall": _agg(records),
        "by_sport": {
            "NFL": _agg(nfl_rows),
            "NBA": _agg(nba_rows),
            "NHL": _agg(nhl_rows),
        },
        "breakdown": {
            "stats_only": _agg(stats_only),
            "stats_plus_market": _agg(stats_plus_market),
        },
        "targets": {
            "min_sample_size": 150,
            "positive_clv_pct_target": 55.0,
            "nfl_avg_clv_target": 0.5,
            "nba_avg_clv_target": 0.7,
            "nhl_avg_clv_target": 0.15,
        },
        "records": records,
    }


def export_weekly_clv_report(
    db_path: Path | None = None,
    output_csv: Path | None = None,
) -> dict[str, Any]:
    """Update pending CLV records, print console summary, and write CSV audit report."""
    update_clv_records(db_path=db_path)
    summary = compute_clv_summary(db_path=db_path)

    reports_dir = settings.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_csv or (reports_dir / f"clv_report_{datetime.now(timezone.utc).strftime('%Y%m%d')}.csv")

    fieldnames = [
        "id",
        "timestamp",
        "sport",
        "game_id",
        "away_team",
        "home_team",
        "recommended_side",
        "tier",
        "stake_units",
        "fair_line",
        "market_line_at_signal",
        "closing_line",
        "clv_points",
        "stat_edge",
        "rlm_detected",
        "sharp_money_detected",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in summary["records"]:
            writer.writerow({k: r.get(k) for k in fieldnames})

    ov = summary["overall"]
    nfl = summary["by_sport"]["NFL"]
    nba = summary["by_sport"]["NBA"]
    so = summary["breakdown"]["stats_only"]
    sm = summary["breakdown"]["stats_plus_market"]

    print("\n================ WEEKLY CLV VALIDATION REPORT ================")
    print(f"Total Audited Signals : {ov['count']} (MVP target >= 150)")
    print(f"Positive CLV %        : {ov['positive_clv_pct']:.1f}% (Target > 55.0%)")
    print(f"Global Avg CLV (pts)  : {ov['avg_clv_points']:+.3f} pts")
    print(f"MAE vs Signal / Close : {ov['mae_vs_opening']:.2f} pts / {ov['mae_vs_closing']:.2f} pts")
    print("--------------------------------------------------------------")
    print(f"NFL (n={nfl['count']:>3})           : Avg {nfl['avg_clv_points']:+.3f} pts | Pos {nfl['positive_clv_pct']:.1f}% (Target > +0.50)")
    print(f"NBA (n={nba['count']:>3})           : Avg {nba['avg_clv_points']:+.3f} pts | Pos {nba['positive_clv_pct']:.1f}% (Target > +0.70)")
    print("--------------------------------------------------------------")
    print(f"Stats Only    (n={so['count']:>3}) : Avg {so['avg_clv_points']:+.3f} pts | Pos {so['positive_clv_pct']:.1f}%")
    print(f"Stats+RLM/Shp (n={sm['count']:>3}) : Avg {sm['avg_clv_points']:+.3f} pts | Pos {sm['positive_clv_pct']:.1f}%")
    print(f"CSV Report            : {csv_path}")
    print("==============================================================\n")

    summary["csv_path"] = str(csv_path)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    export_weekly_clv_report()
