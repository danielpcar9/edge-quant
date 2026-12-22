"""Post-game Closing Line Value (CLV) tracker and weekly validation reporter (console + CSV)."""

from __future__ import annotations

import csv
import logging
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from config.settings import settings
from db.database import db_session
from engine.probability import (
    _nhl_lambdas_from_spread_total,
    no_vig_implied_probs,
    simulate_nhl_joint_goals,
)
from ingestors.odds_api import finalize_closing_lines, parse_utc

logger = logging.getLogger(__name__)

CLOSING_BOOK_PRIORITY: tuple[str, ...] = ("pinnacle", "circa", "consensus", "draftkings", "fanduel")

# CLV methods persisted in signals_log.clv_method / model_predictions_log.clv_method.
# A NULL method marks a legacy row that update_clv_records recomputes once (e.g. old NHL puck-line goal CLV).
# NFL/NBA spreads + all totals: points/goals, taken no-vig line vs closing no-vig line (both de-vigged the same
# way, so a juiced price that does not move yields 0 CLV). The legacy v1 compared the RAW taken line with the
# no-vig close, which credited the vig itself as CLV (OVER 5.5 -135/+115 -> +0.31 goals with zero movement);
# v1 rows are recomputed once with v2.
CLV_METHOD_LINE = "line_novig_sym_v2"
CLV_METHOD_LINE_RAW = "line_raw_sym_v2"  # taken odds unknown: raw taken line vs raw closing line (no de-vig either side)
LEGACY_CLV_METHOD_LINE_V1 = "line_novig_v1"
CLV_METHOD_ML = "ml_novig_prob_v1"  # Moneyline: no-vig win prob (pp) close - taken
CLV_METHOD_PL_SAME_LINE = "pl_novig_prob_same_line_v1"  # NHL puck line: same side, same line, no-vig cover prob (pp)
CLV_METHOD_PL_ML_MAPPED = "pl_novig_prob_ml_mapped_v1"  # NHL puck line flipped at close: closing ML/total -> Poisson cover prob

_LINE_EPS = 1e-6


def clv_unit_for(sport: str, market: str) -> str:
    """CLV unit by market: 'pp' (no-vig probability points) for Moneyline and NHL puck lines, else 'pts'."""
    mkt = str(market or "spreads")
    if mkt == "moneyline":
        return "pp"
    if str(sport).upper() == "NHL" and mkt in ("spreads", "spreads_1h"):
        return "pp"
    return "pts"


def _book_order(books: list[str], preferred: str | None = None) -> list[str]:
    """Order bookmakers: preferred book first, then the closing-line priority list, then the rest alphabetically."""
    pri = {b: i for i, b in enumerate(CLOSING_BOOK_PRIORITY)}
    return sorted(
        set(books),
        key=lambda b: (0 if (preferred and b == preferred) else 1, pri.get(b, len(pri)), b),
    )


def _snapshot_side(row: Any, side_key: str) -> tuple[float | None, float | None, float | None]:
    """Return (side_line, side_odds, opp_odds) of an odds_snapshots row for side_key home|away|over|under."""
    home_line = row["home_line"]
    if side_key == "over":
        return (float(home_line) if home_line is not None else None), row["home_odds"], row["away_odds"]
    if side_key == "under":
        return (float(home_line) if home_line is not None else None), row["away_odds"], row["home_odds"]
    if side_key == "home":
        return (float(home_line) if home_line is not None else None), row["home_odds"], row["away_odds"]
    if row["away_line"] is not None:
        away_line: float | None = float(row["away_line"])
    else:
        away_line = -float(home_line) if home_line is not None else None
    return away_line, row["away_odds"], row["home_odds"]


def side_key_for_signal(market: str, recommended_side: str, home_team: str, away_team: str) -> str:
    """Resolve home|away (spreads/moneyline) or over|under (totals) from a logged recommended_side label."""
    if market in ("totals", "totals_1h"):
        return "over" if str(recommended_side).strip().upper().startswith("OVER") else "under"
    return "home" if _side_is_home(str(recommended_side), str(home_team), str(away_team)) else "away"


def parse_label_american_odds(label: str) -> float | None:
    """Parse American odds from a Moneyline label like 'Team ML (+140)' or '(-135)'."""
    m = re.search(r"\(([+-]?\d+)\)", str(label or ""))
    if not m:
        return None
    val = float(m.group(1))
    return val if val != 0 else None


def find_signal_time_odds(
    conn: sqlite3.Connection,
    game_id: str,
    market: str,
    side_key: str,
    taken_line: float | None,
    signal_ts: str,
    preferred_book: str | None = None,
) -> tuple[float | None, float | None]:
    """
    Recover the real two-way odds (side, opposite) quoted at signal time: latest snapshot at or before the signal
    timestamp per book (signal's own book first, then closing priority). Spreads/totals require the side line to
    match the taken line exactly, so an alternate line's price is never used. Returns (None, None) when unknown.
    """
    try:
        sig_dt = parse_utc(str(signal_ts))
    except Exception:
        return None, None

    if market == "moneyline":
        rows = conn.execute(
            """
            SELECT bookmaker, timestamp, home_odds, away_odds FROM moneyline_odds
            WHERE game_id = ? AND home_odds IS NOT NULL AND away_odds IS NOT NULL AND quality_flag IS NULL
            ORDER BY timestamp ASC, id ASC
            """,
            (game_id,),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT bookmaker, timestamp, home_line, home_odds, away_line, away_odds FROM odds_snapshots
            WHERE game_id = ? AND market = ? AND home_line IS NOT NULL
            ORDER BY timestamp ASC, id ASC
            """,
            (game_id, market),
        ).fetchall()

    latest_by_book: dict[str, Any] = {}
    for r in rows:
        try:
            if parse_utc(str(r["timestamp"])) > sig_dt:
                continue
        except Exception:
            continue
        latest_by_book[str(r["bookmaker"])] = r

    for book in _book_order(list(latest_by_book.keys()), preferred_book):
        r = latest_by_book[book]
        if market == "moneyline":
            s_odds = r["home_odds"] if side_key == "home" else r["away_odds"]
            o_odds = r["away_odds"] if side_key == "home" else r["home_odds"]
        else:
            s_line, s_odds, o_odds = _snapshot_side(r, side_key)
            if taken_line is None or s_line is None or abs(float(s_line) - float(taken_line)) > _LINE_EPS:
                continue
        if s_odds is None or o_odds is None or float(s_odds) == 0 or float(o_odds) == 0:
            continue
        return float(s_odds), float(o_odds)
    return None, None


def _side_novig_prob(side_odds: float | None, opp_odds: float | None) -> float | None:
    p_side, _ = no_vig_implied_probs(side_odds, opp_odds)
    return round(float(p_side), 2) if p_side is not None else None


def compute_nhl_puckline_clv(
    conn: sqlite3.Connection,
    game_id: str,
    side_key: str,
    taken_line: float,
    taken_novig_prob: float,
) -> tuple[float, float, float, str] | None:
    """
    NHL puck-line CLV in no-vig probability points for the SAME side at the SAME line:
        clv_pp = closing_no_vig_cover_prob(side, taken_line) - taken_no_vig_cover_prob(side, taken_line)
    The ±1.5 puck line is never priced near 50%, so converting it to "goals" with a 50%-centred slope created a
    side artifact (+1.5 always positive, -1.5 always negative). If no closing book still quotes the taken line
    (rare -1.5 <-> +1.5 flip), the closing cover prob is mapped from the closing no-vig Moneyline + closing total
    through the market-anchored Poisson+OT/EN engine (prior weight 1.0).
    Returns (closing_side_line, closing_novig_prob, clv_pp, method) or None when no closing data exists.
    """
    closing_rows = conn.execute(
        """
        SELECT bookmaker, timestamp, home_line, home_odds, away_line, away_odds FROM odds_snapshots
        WHERE game_id = ? AND market = 'spreads' AND is_closing = 1 AND home_line IS NOT NULL
        ORDER BY timestamp DESC, id DESC
        """,
        (game_id,),
    ).fetchall()
    by_book: dict[str, Any] = {}
    for r in closing_rows:
        by_book.setdefault(str(r["bookmaker"]), r)
    ordered = _book_order(list(by_book.keys()))

    first_close_line: float | None = None
    for book in ordered:
        s_line, s_odds, o_odds = _snapshot_side(by_book[book], side_key)
        if s_line is None:
            continue
        if first_close_line is None:
            first_close_line = float(s_line)
        if abs(float(s_line) - float(taken_line)) > _LINE_EPS:
            continue
        close_prob = _side_novig_prob(s_odds, o_odds)
        if close_prob is None:
            continue
        return float(s_line), close_prob, round(close_prob - float(taken_novig_prob), 2), CLV_METHOD_PL_SAME_LINE

    # Fallback: closing line flipped for every book -> map closing ML + total into same-line cover probability
    closing_ml = None
    for book in CLOSING_BOOK_PRIORITY:
        closing_ml = conn.execute(
            """
            SELECT home_odds, away_odds FROM moneyline_odds
            WHERE game_id = ? AND bookmaker = ? AND is_closing = 1
              AND home_odds IS NOT NULL AND away_odds IS NOT NULL AND quality_flag IS NULL
            ORDER BY timestamp DESC, id DESC LIMIT 1
            """,
            (game_id, book),
        ).fetchone()
        if closing_ml:
            break
    if not closing_ml or first_close_line is None:
        return None
    ml_hp, ml_ap = no_vig_implied_probs(closing_ml["home_odds"], closing_ml["away_odds"])
    if ml_hp is None or ml_ap is None:
        return None
    side_ml_prob = float(ml_hp if side_key == "home" else ml_ap)

    closing_tot = None
    for book in CLOSING_BOOK_PRIORITY:
        closing_tot = conn.execute(
            """
            SELECT home_line, home_odds, away_odds FROM odds_snapshots
            WHERE game_id = ? AND bookmaker = ? AND market = 'totals' AND is_closing = 1
              AND home_line IS NOT NULL
            ORDER BY timestamp DESC, id DESC LIMIT 1
            """,
            (game_id, book),
        ).fetchone()
        if closing_tot:
            break
    tot_line = float(closing_tot["home_line"]) if closing_tot else 6.0
    over_prob = (
        no_vig_implied_probs(closing_tot["home_odds"], closing_tot["away_odds"])[0] if closing_tot else None
    )
    lam_side, lam_opp = _nhl_lambdas_from_spread_total(
        fair_home_spread=0.0,
        fair_total=tot_line,
        opening_total=tot_line,
        opening_home_ml_prob=side_ml_prob,
        opening_total_over_prob=over_prob,
        prior_weight=1.0,
    )
    side_goals, opp_goals, probs, _ = simulate_nhl_joint_goals(lam_side, lam_opp)
    close_prob = round(float(np.sum(probs[(side_goals - opp_goals) + float(taken_line) > 0])) * 100.0, 2)
    return first_close_line, close_prob, round(close_prob - float(taken_novig_prob), 2), CLV_METHOD_PL_ML_MAPPED


def american_to_implied_prob(odds: float | None) -> float:
    """Convert American odds (e.g., -110, +105) to raw implied probability."""
    if odds is None or odds == 0:
        return 0.5
    if odds < 0:
        return abs(odds) / (abs(odds) + 100.0)
    return 100.0 / (odds + 100.0)


def _no_vig_line_slope(sport: str) -> float:
    # Standard probability-to-points/goals slope near 50% (NFL ~0.045/pt, NBA ~0.032/pt, NHL ~0.17/goal)
    sp = str(sport).upper()
    if sp == "NFL":
        return 0.0225
    if sp == "NHL":
        return 0.085
    return 0.016


def no_vig_line_from_prob(
    side_line: float,
    novig_prob: float,
    sport: str = "NFL",
    is_total: bool = False,
    is_over: bool = True,
) -> float:
    """Shift a line by its side's no-vig probability (0..1) away from 50% with the sport's linear slope."""
    point_adjustment = ((float(novig_prob) - 0.5) / _no_vig_line_slope(sport)) * 0.5
    if is_total:
        # Higher win prob on OVER => true vig-free total is HIGHER; higher prob on UNDER => LOWER
        return round(side_line + point_adjustment if is_over else side_line - point_adjustment, 2)
    # Spreads: higher win prob on this side => true vig-free spread is tighter (more negative / less positive)
    return round(side_line - point_adjustment, 2)


def compute_no_vig_closing_line(
    side_line: float,
    side_odds: float | None,
    opp_odds: float | None,
    sport: str = "NFL",
    is_total: bool = False,
    is_over: bool = True,
) -> float:
    """
    Compute vig-free (no-vig) spread or total from a line and its two-way odds (used for the taken line AND
    the closing line, so CLV compares like with like). Symmetric odds (-108/-108) => exact line; shaded odds
    adjust smoothly by probability delta. A missing/zero price on either side returns the raw line: never
    treat an unknown price as 50% (that shifted the line as if the other side were juiced).
    """
    if side_odds is None or opp_odds is None or float(side_odds) == 0 or float(opp_odds) == 0:
        return round(float(side_line), 2)
    p_side = american_to_implied_prob(side_odds)
    p_opp = american_to_implied_prob(opp_odds)
    total = p_side + p_opp
    if total <= 0:
        return round(side_line, 2)
    return no_vig_line_from_prob(side_line, p_side / total, sport=sport, is_total=is_total, is_over=is_over)


def line_clv_symmetric(
    taken_line: float,
    taken_side_odds: float | None,
    taken_opp_odds: float | None,
    close_line: float,
    close_side_odds: float | None,
    close_opp_odds: float | None,
    sport: str,
    is_total: bool = False,
    is_over: bool = True,
    taken_novig_prob: float | None = None,
) -> tuple[float, float, str]:
    """
    Symmetric line CLV (pts/goals): (closing line used, clv, method). Both lines are de-vigged identically
    when both prices are known on both ends (taken_novig_prob, 0..1, may replace the taken odds); otherwise
    the raw taken line is compared with the raw closing line (never raw vs no-vig).
    """
    close_ok = not (
        close_side_odds is None or close_opp_odds is None or float(close_side_odds) == 0 or float(close_opp_odds) == 0
    )
    taken_ok = taken_novig_prob is not None or not (
        taken_side_odds is None or taken_opp_odds is None or float(taken_side_odds) == 0 or float(taken_opp_odds) == 0
    )
    if close_ok and taken_ok:
        if taken_novig_prob is not None:
            taken_nv = no_vig_line_from_prob(taken_line, taken_novig_prob, sport=sport, is_total=is_total, is_over=is_over)
        else:
            taken_nv = compute_no_vig_closing_line(
                taken_line, taken_side_odds, taken_opp_odds, sport=sport, is_total=is_total, is_over=is_over
            )
        close_nv = compute_no_vig_closing_line(
            close_line, close_side_odds, close_opp_odds, sport=sport, is_total=is_total, is_over=is_over
        )
        method = CLV_METHOD_LINE
    else:
        taken_nv, close_nv = round(float(taken_line), 2), round(float(close_line), 2)
        method = CLV_METHOD_LINE_RAW
    if is_total:
        clv = (close_nv - taken_nv) if is_over else (taken_nv - close_nv)
    else:
        clv = taken_nv - close_nv
    return close_nv, round(clv, 2), method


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
    Match started/final games' signals_log rows with Pinnacle (or sharp fallback) closing lines and compute CLV:
      - NFL/NBA spreads & all totals (pts/goals): CLV = market_line_at_signal - no_vig_closing_line
      - Moneyline (pp): closing no-vig win prob - taken no-vig win prob
      - NHL puck line (pp): closing no-vig cover prob - taken no-vig cover prob, same side and same line
    Also backfills the real side/opposite odds quoted at signal time (side_odds/opp_odds) so ROI is graded at the
    actual price instead of -110. Legacy rows (clv_method IS NULL) are recomputed once.
    """
    ref_dt = now or datetime.now(timezone.utc)
    ref_iso = ref_dt.isoformat()
    finalize_closing_lines(db_path=db_path, now=ref_dt)

    updated = 0
    with db_session(db_path=db_path) as conn:
        pending = conn.execute(
            """
            SELECT s.id, s.game_id, s.timestamp, s.market_line_at_signal, s.recommended_side, s.bookmaker,
                   s.side_odds, s.opp_odds, s.clv_points, s.clv_method,
                   COALESCE(s.market, 'spreads') AS market,
                   g.sport, g.home_team, g.away_team, g.commence_time
            FROM signals_log s
            JOIN games g ON g.game_id = s.game_id
            WHERE (s.clv_points IS NULL OR s.clv_method IS NULL OR s.clv_method = ?)
              AND s.injury_shock_blocked = 0
              AND s.stake_units > 0
              AND g.commence_time <= ?
            """,
            (LEGACY_CLV_METHOD_LINE_V1, ref_iso),
        ).fetchall()

        for sig in pending:
            # Strict pre-game guard: never audit signals recorded at or after tipoff/kickoff (zero look-ahead)
            try:
                if parse_utc(str(sig["timestamp"])) >= parse_utc(str(sig["commence_time"])):
                    continue
            except Exception:
                continue
            sig_market = str(sig["market"] or "spreads")
            sport = str(sig["sport"]).upper()
            side_key = side_key_for_signal(sig_market, sig["recommended_side"], sig["home_team"], sig["away_team"])
            taken = float(sig["market_line_at_signal"])

            # Real odds at signal time (persisted by the evaluator; backfilled from snapshots for legacy rows)
            side_odds = float(sig["side_odds"]) if sig["side_odds"] is not None else None
            opp_odds = float(sig["opp_odds"]) if sig["opp_odds"] is not None else None
            if side_odds is None or opp_odds is None:
                snap_side, snap_opp = find_signal_time_odds(
                    conn,
                    str(sig["game_id"]),
                    sig_market,
                    side_key,
                    None if sig_market == "moneyline" else taken,
                    str(sig["timestamp"]),
                    preferred_book=str(sig["bookmaker"] or "") or None,
                )
                if sig_market == "moneyline":
                    label_odds = parse_label_american_odds(sig["recommended_side"])
                    if label_odds is not None:
                        snap_side = label_odds
                side_odds = side_odds if side_odds is not None else snap_side
                opp_odds = opp_odds if opp_odds is not None else snap_opp
                if side_odds is not None or opp_odds is not None:
                    conn.execute(
                        "UPDATE signals_log SET side_odds = ?, opp_odds = ? WHERE id = ?",
                        (side_odds, opp_odds, sig["id"]),
                    )

            taken_prob: float | None = None
            close_prob: float | None = None
            method: str
            if sig_market == "moneyline":
                closing_ml = None
                for book in CLOSING_BOOK_PRIORITY:
                    closing_ml = conn.execute(
                        """
                        SELECT home_odds, away_odds
                        FROM moneyline_odds
                        WHERE game_id = ? AND bookmaker = ? AND is_closing = 1
                          AND home_odds IS NOT NULL AND away_odds IS NOT NULL AND quality_flag IS NULL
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
                no_vig_close = round(close_hp if side_key == "home" else close_ap, 2)
                taken_prob = taken
                close_prob = no_vig_close
                clv_points = round(no_vig_close - taken, 2)
                method = CLV_METHOD_ML
            elif sport == "NHL" and sig_market == "spreads":
                taken_prob = _side_novig_prob(side_odds, opp_odds)
                if taken_prob is None:
                    # Legacy goal-based CLV is biased by side; without real signal-time odds it cannot be fixed
                    if sig["clv_points"] is not None:
                        conn.execute(
                            """
                            UPDATE signals_log
                            SET closing_line = NULL, clv_points = NULL, taken_novig_prob = NULL,
                                closing_novig_prob = NULL, clv_method = NULL
                            WHERE id = ?
                            """,
                            (sig["id"],),
                        )
                        updated += 1
                    continue
                pl = compute_nhl_puckline_clv(conn, str(sig["game_id"]), side_key, taken, taken_prob)
                if pl is None:
                    continue
                no_vig_close, close_prob, clv_points, method = pl
            else:
                # Prefer Pinnacle closing line as absolute market truth, fallback to Circa/Consensus/retail
                closing = None
                for book in CLOSING_BOOK_PRIORITY:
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
                    is_over = side_key == "over"
                    raw_close = float(closing["home_line"])
                    c_side_odds = closing["home_odds"] if is_over else closing["away_odds"]
                    c_opp_odds = closing["away_odds"] if is_over else closing["home_odds"]
                    # OVER benefits when closing total rises; UNDER benefits when closing total drops
                    no_vig_close, clv_points, method = line_clv_symmetric(
                        taken, side_odds, opp_odds, raw_close, c_side_odds, c_opp_odds,
                        sport=sport, is_total=True, is_over=is_over,
                    )
                else:
                    raw_close, c_side_odds, c_opp_odds = _snapshot_side(closing, side_key)
                    if raw_close is None:
                        continue
                    no_vig_close, clv_points, method = line_clv_symmetric(
                        taken, side_odds, opp_odds, float(raw_close), c_side_odds, c_opp_odds, sport=sport
                    )

            conn.execute(
                """
                UPDATE signals_log
                SET closing_line = ?, clv_points = ?, taken_novig_prob = ?, closing_novig_prob = ?, clv_method = ?
                WHERE id = ?
                """,
                (no_vig_close, clv_points, taken_prob, close_prob, method, sig["id"]),
            )
            updated += 1

    logger.info("CLV tracker updated %d post-game signals.", updated)
    from validation.calibration import grade_model_predictions

    grade_model_predictions(db_path=db_path, now=ref_dt)
    return updated


def clv_bucket_stats(subset: list[dict[str, Any]], market: str) -> dict[str, Any]:
    """
    Unit-aware CLV aggregation (raw, unrounded). Positive-CLV share is unit-free; average CLV never mixes units:
    when a bucket mixes NFL/NBA points with NHL puck-line probability points, `avg_clv_points` averages only the
    'pts' rows and `avg_clv_prob_pct` the 'pp' rows. MAE excludes NHL puck lines (a goal-margin fair line vs ±1.5
    is meaningless); Moneyline MAE stays in win-probability points.
    """
    n = len(subset)
    units = [clv_unit_for(str(r.get("sport") or ""), market) for r in subset]
    pts_vals = [float(r["clv_points"]) for r, u in zip(subset, units) if u == "pts"]
    pp_vals = [float(r["clv_points"]) for r, u in zip(subset, units) if u == "pp"]
    if pts_vals and pp_vals:
        unit = "mixed"
    elif pp_vals:
        unit = "pp"
    else:
        unit = "pts"
    primary = pts_vals if unit in ("pts", "mixed") else pp_vals
    mae_rows = [
        r for r, u in zip(subset, units) if u == "pts" or market == "moneyline"
    ]
    m = len(mae_rows)
    return {
        "count": n,
        "clv_unit": unit,
        "positive_clv_pct": (sum(1 for r in subset if float(r["clv_points"]) > 0) / n * 100.0) if n else 0.0,
        "avg_clv_points": (sum(primary) / len(primary)) if primary else 0.0,
        "avg_clv_prob_pct": (sum(pp_vals) / len(pp_vals)) if pp_vals else None,
        "total_clv_points": sum(primary) if primary else 0.0,
        "mae_count": m,
        "mae_vs_opening": (
            sum(abs(float(r["fair_line"]) - float(r["opening_line"])) for r in mae_rows) / m if m else 0.0
        ),
        "mae_vs_closing": (
            sum(abs(float(r["fair_line"]) - float(r["closing_line"])) for r in mae_rows) / m if m else 0.0
        ),
    }


SELECTION_BIAS_MIN_N = 10


def _ols_slope(x: list[float], y: list[float]) -> dict[str, Any]:
    """OLS slope of y ~ x with its standard error; None below `SELECTION_BIAS_MIN_N` points or zero x-variance."""
    n = len(x)
    if n < SELECTION_BIAS_MIN_N:
        return {"slope": None, "se": None, "n": n}
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    xc = xa - xa.mean()
    sxx = float((xc**2).sum())
    if sxx <= 0.0:
        return {"slope": None, "se": None, "n": n}
    b = float((xc * (ya - ya.mean())).sum() / sxx)
    resid = ya - ya.mean() - b * xc
    se = float(np.sqrt(float((resid**2).sum()) / (n - 2) / sxx)) if n > 2 else None
    return {"slope": round(b, 4), "se": round(se, 4) if se is not None else None, "n": n}


def _is_dog_or_over(r: dict[str, Any], market: str) -> bool | None:
    """Over (totals) or underdog side (spreads: getting points; moneyline: plus price / sub-50% no-vig)."""
    side = str(r.get("recommended_side") or "").strip().upper()
    if market in ("totals", "totals_1h"):
        return side.startswith("OVER")
    if market == "moneyline":
        odds = r.get("side_odds")
        if odds is not None and float(odds) != 0.0:
            return float(odds) > 0.0
        line = r.get("market_line_at_signal")
        return float(line) < 50.0 if line is not None else None
    line = r.get("market_line_at_signal", r.get("market_line"))
    return float(line) > 0.0 if line is not None else None


def selection_bias_kpis(conn: Any, market: str, signal_records: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Reporting-only KPIs free of the signal selection bias, per league, for one market.

    `mae_vs_closing` in the CLV buckets is computed on signals only, i.e. the games where the fair line differs most
    from the market. Here, from `model_predictions_log` (one latest pre-game prediction per game, PICK/MAYBE/SKIP):
      - all_games_mae_vs_closing: |fair - no-vig close| over every graded game,
      - compression_slope: OLS slope of (close - fair) ~ close (> 0: fair compressed vs the close),
    and from the deduplicated signals passed in (same rows as the CLV buckets):
      - clv_edge_slope_signals: OLS slope of CLV ~ stat_edge,
      - dog_or_over_pct: % of signals on the underdog (spreads/ML) or the over (totals).
    There is no CLV ~ edge slope over all games (`clv_edge_slope_all`, retired 2026-12-22): every sync overwrites the
    `model_predictions_log` row until tipoff, so its market line is the one ~9 minutes before the close and its CLV is
    ~0 by construction, whatever the edge. A flat slope there says nothing about the model.
    Line-vs-fair metrics skip NHL puck lines (goal fair vs a probability close), as `clv_bucket_stats` does.
    MAE and the CLV slope are invariant to the side orientation. The compression slope is NOT (an OLS with an
    intercept over a mix of home- and away-oriented rows changes with the mix), so it is computed on lines
    re-oriented to the home side for spreads (negate away rows) and Moneyline (100 - p for away rows); totals
    need no orientation.
    """
    preds: list[dict[str, Any]] = []
    try:
        rows = conn.execute(
            """
            SELECT p.sport, p.side_key, p.fair_line, p.closing_line, p.timestamp, g.commence_time
            FROM model_predictions_log p
            JOIN games g ON g.game_id = p.game_id
            WHERE p.market = ? AND p.closing_line IS NOT NULL
            """,
            (market,),
        ).fetchall()
    except sqlite3.Error:
        rows = []
    for r in rows:
        try:
            if parse_utc(str(r["timestamp"])) >= parse_utc(str(r["commence_time"])):
                continue
        except Exception:
            continue
        preds.append(dict(r))

    def _home_oriented(r: dict[str, Any], v: float) -> float:
        if market in ("totals", "totals_1h") or str(r.get("side_key") or "home") in ("home", "over"):
            return v
        return 100.0 - v if market == "moneyline" else -v

    out: dict[str, Any] = {}
    for sport in ("NFL", "NBA", "NHL"):
        line_ok = clv_unit_for(sport, market) == "pts" or market == "moneyline"
        p_s = [r for r in preds if str(r["sport"]).upper() == sport]
        s_s = [r for r in signal_records if str(r.get("sport") or "").upper() == sport]
        p_line = [r for r in p_s if line_ok and r["fair_line"] is not None]
        s_clv = [r for r in s_s if r.get("clv_points") is not None and r.get("stat_edge") is not None]
        flags = [f for f in (_is_dog_or_over(r, market) for r in s_s) if f is not None]
        out[sport] = {
            "clv_unit": clv_unit_for(sport, market),
            "all_games_count": len(p_line),
            "all_games_mae_vs_closing": (
                round(sum(abs(float(r["fair_line"]) - float(r["closing_line"])) for r in p_line) / len(p_line), 2)
                if p_line
                else None
            ),
            "compression_slope": _ols_slope(
                [_home_oriented(r, float(r["closing_line"])) for r in p_line],
                [
                    _home_oriented(r, float(r["closing_line"])) - _home_oriented(r, float(r["fair_line"]))
                    for r in p_line
                ],
            ),
            "clv_edge_slope_signals": _ols_slope(
                [float(r["stat_edge"]) for r in s_clv], [float(r["clv_points"]) for r in s_clv]
            ),
            "signals_count": len(s_s),
            "dog_or_over_label": "over" if market in ("totals", "totals_1h") else "dog",
            "dog_or_over_pct": round(100.0 * sum(flags) / len(flags), 1) if flags else None,
        }
    return out


def quality_flag_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    """Signals per known-degraded-input flag (signals_log.quality_flag); they stay inside every aggregate."""
    return dict(Counter(str(r["quality_flag"]) for r in records if r.get("quality_flag")))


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
        st = clv_bucket_stats(subset, market)
        return {
            "count": st["count"],
            "clv_unit": st["clv_unit"],
            "positive_clv_pct": round(st["positive_clv_pct"], 2),
            "avg_clv_points": round(st["avg_clv_points"], 3),
            "avg_clv_prob_pct": round(st["avg_clv_prob_pct"], 3) if st["avg_clv_prob_pct"] is not None else None,
            "total_clv_points": round(st["total_clv_points"], 2),
            "mae_vs_opening": round(st["mae_vs_opening"], 2),
            "mae_vs_closing": round(st["mae_vs_closing"], 2),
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
            "nhl_avg_clv_target": 1.0 if clv_unit_for("NHL", market) == "pp" else 0.15,
        },
        "quality_flags": quality_flag_counts(records),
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
        "clv_method",
        "side_odds",
        "opp_odds",
        "taken_novig_prob",
        "closing_novig_prob",
        "stat_edge",
        "rlm_detected",
        "sharp_money_detected",
        "quality_flag",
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
    if summary["quality_flags"]:
        print(f"Degraded inputs       : {summary['quality_flags']} (counted above)")
    print(f"CSV Report            : {csv_path}")
    print("==============================================================\n")

    summary["csv_path"] = str(csv_path)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    export_weekly_clv_report()
