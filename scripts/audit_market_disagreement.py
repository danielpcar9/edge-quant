"""Read-only audit: does a disagreement between markets of the same game predict where the lagging line closes?

Nothing here touches the model, weights, thresholds, priors, sigma, guards or production. The database is opened
read-only (`file:...?mode=ro`) and nothing is written to it.

Pre-registered on 2026-12-19, before any production result was seen (the local 2026-11-18..12-02 dev copy has
real pre-game snapshots on 5 days only; it was used solely as a smoke test of this code):

Data (zero look-ahead)
  * Entry state uses LIVE rows only: `is_opening = 0` and an ISO timestamp with microseconds (`now.isoformat()` of a
    real sync). Opening seeds (synthetic `tip - 10h/24h` timestamp) and final backfills (`tip - 3 min`, value read
    after the game) never enter an entry state.
  * Entry times: every distinct live sync timestamp of the game in [tip - 24 h, tip - 60 min]. The state of a
    (table, market, book) at time t is its last live row with timestamp <= t (rows are stored only when they
    change). `--max-age-h` (default off) drops states older than that, as a sensitivity check.
  * One entry per game and disagreement type: the FIRST entry time where the disagreement crosses its threshold.
  * Consensus = the Action Network `consensus` book. Execution is always at a REAL book (never `consensus`): the
    best quote for the side at that same time.
  * Close and CLV are production's E-01, by name: closing row = `validation.clv_tracker.CLOSING_BOOK_PRIORITY`
    first book with `is_closing = 1` (latest row); spreads/totals `line_clv_symmetric` (`line_novig_sym_v2`, pts),
    Moneyline closing no-vig minus taken no-vig (`ml_novig_prob_v1`, pp), NHL puck line
    `compute_nhl_puckline_clv` (`pl_novig_prob_same_line_v1` / `pl_novig_prob_ml_mapped_v1`, pp).
    Secondary (pp markets and same-line closes only): EV vs close = closing no-vig prob - RAW implied prob of the
    taken price (the price advantage itself, vig included).

Disagreements and thresholds (fixed here, not searched after looking)
  D1 spread vs Moneyline, gap = P_spread(home) - P_ML_novig(home) in pp, trigger |gap| >= 3.0 pp
     (`ml_edge_prob_threshold` = `nhl_puckline_edge_prob_threshold` = 3.0).
     NFL/NBA bridge = production `simulate_joint_scores` exact Student-t ML (MARGIN_STD_BY_SPORT,
     STUDENT_T_DF_BY_SPORT, mean = -consensus home spread, 50/50 tie split); parity-checked at start.
     NHL bridge = consensus no-vig puck-line cover prob vs the ML + total mapping of
     `pl_novig_prob_ml_mapped_v1` (`_nhl_lambdas_from_spread_total(..., prior_weight=1.0)` + exact PMF).
     Legs: `ml` = the ML side the spread rates higher; `spread` = the spread side the ML rates higher.
  D2 first half vs full game (NFL/NBA), gap = 1H consensus line - production ratio x full consensus line
     (NBA_1H_SPREAD_SCALE / NFL_1H_SPREAD_SCALE, NBA_1H_TOTAL_SCALE / NFL_1H_TOTAL_SCALE), in pts; trigger at the
     production 1H thresholds: spread NBA 1.5 / NFL 1.0, total NBA 2.0 / NFL 1.5.
     Legs: `1h` = the 1H side the full line makes cheap; `full` = the full-game side the 1H line makes cheap.
  D3 between books, same line as consensus (spreads, totals, Moneyline; 1H spreads/totals for NFL/NBA):
     trigger when a real book's RAW implied prob for a side is >= 1.0 pp below the consensus no-vig prob.
     Leg `book` = that side at that book (largest gap if several).

Inference: mean CLV per (sport, disagreement, leg), 95% percentile CI from a game-day (ET) block bootstrap with
B = 4,000 and seed 20261217 (same helpers as the M-03 gates). A cut with n < 30 is reported as
`insufficient_sample` and never concluded. Convergence for D1/D2: signed gap reduction entry -> consensus close and
which market moved. Frequency: triggers with a real-book price per ET game day with eligible games.

Usage:
  .venv/bin/python scripts/audit_market_disagreement.py --db /path/to/sports_mvp.db \
      [--out-json out.json] [--out-md out.md] [--max-age-h 6]
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402

from config.settings import settings  # noqa: E402
from engine.fair_line import (  # noqa: E402
    NBA_1H_SPREAD_SCALE,
    NBA_1H_TOTAL_SCALE,
    NFL_1H_SPREAD_SCALE,
    NFL_1H_TOTAL_SCALE,
)
from engine.probability import (  # noqa: E402
    MARGIN_STD_BY_SPORT,
    STUDENT_T_DF_BY_SPORT,
    _nhl_lambdas_from_spread_total,
    _student_t_cdf_exact,
    american_to_implied_prob,
    no_vig_implied_probs,
    simulate_joint_scores,
    simulate_nhl_joint_goals,
)
from ingestors.odds_api import parse_utc  # noqa: E402
from scripts.eval_m03_market_only_gate import B, MIN_N, SEED, bootstrap_mean_ci, game_day_et  # noqa: E402
from validation.clv_tracker import (  # noqa: E402
    CLOSING_BOOK_PRIORITY,
    _snapshot_side,
    compute_nhl_puckline_clv,
    line_clv_symmetric,
)

CONSENSUS = "consensus"
ENTRY_MAX_H = 24.0
ENTRY_MIN_MIN = 60.0
D1_THRESHOLD_PP = 3.0
D3_THRESHOLD_PP = 1.0
D2_THRESHOLDS = {
    ("NBA", "spreads_1h"): float(settings.nba_1h_edge_threshold),
    ("NFL", "spreads_1h"): float(settings.nfl_1h_edge_threshold),
    ("NBA", "totals_1h"): float(settings.nba_1h_total_edge_threshold),
    ("NFL", "totals_1h"): float(settings.nfl_1h_total_edge_threshold),
}
SCALES = {
    ("NBA", "spreads_1h"): NBA_1H_SPREAD_SCALE,
    ("NFL", "spreads_1h"): NFL_1H_SPREAD_SCALE,
    ("NBA", "totals_1h"): NBA_1H_TOTAL_SCALE,
    ("NFL", "totals_1h"): NFL_1H_TOTAL_SCALE,
}
EPS = 1e-6


# --------------------------------------------------------------------------- data


def is_live_row(ts: str, is_opening: int) -> bool:
    return not int(is_opening or 0) and "." in str(ts)


class GameBook:
    """Live entry states of one game: (table, market, book) -> sorted [(ts, row)]."""

    def __init__(self) -> None:
        self.series: dict[tuple[str, str, str], list[tuple[datetime, dict[str, Any]]]] = defaultdict(list)
        self.times: set[datetime] = set()

    def add(self, table: str, market: str, book: str, ts: datetime, row: dict[str, Any]) -> None:
        self.series[(table, market, book)].append((ts, row))
        self.times.add(ts)

    def finalize(self) -> None:
        for v in self.series.values():
            v.sort(key=lambda x: x[0])
        self._keys = {k: [t for t, _ in v] for k, v in self.series.items()}

    def state(self, table: str, market: str, book: str, t: datetime, max_age: timedelta | None) -> dict | None:
        key = (table, market, book)
        ts_list = self._keys.get(key)
        if not ts_list:
            return None
        i = bisect.bisect_right(ts_list, t) - 1
        if i < 0:
            return None
        ts, row = self.series[key][i]
        if max_age is not None and t - ts > max_age:
            return None
        return row

    def books(self, table: str, market: str) -> list[str]:
        return sorted({k[2] for k in self.series if k[0] == table and k[1] == market and k[2] != CONSENSUS})


def load(conn: sqlite3.Connection) -> tuple[dict[str, dict[str, Any]], dict[str, GameBook]]:
    games: dict[str, dict[str, Any]] = {}
    now = datetime.now(timezone.utc)
    for r in conn.execute(
        "SELECT game_id, sport, home_team, away_team, commence_time FROM games WHERE sport IN ('NBA','NFL','NHL')"
    ):
        try:
            tip = parse_utc(str(r["commence_time"]))
        except Exception:
            continue
        if tip >= now:
            continue
        games[str(r["game_id"])] = {**dict(r), "tip": tip}
    books: dict[str, GameBook] = defaultdict(GameBook)
    for r in conn.execute(
        "SELECT game_id, timestamp, bookmaker, market, home_line, home_odds, away_line, away_odds, is_opening "
        "FROM odds_snapshots"
    ):
        g = games.get(str(r["game_id"]))
        if not g or not is_live_row(r["timestamp"], r["is_opening"]):
            continue
        books[str(r["game_id"])].add("odds", str(r["market"]), str(r["bookmaker"]), parse_utc(r["timestamp"]), dict(r))
    for r in conn.execute(
        "SELECT game_id, timestamp, bookmaker, home_odds, away_odds, is_opening FROM moneyline_odds"
    ):
        g = games.get(str(r["game_id"]))
        if not g or not is_live_row(r["timestamp"], r["is_opening"]):
            continue
        books[str(r["game_id"])].add("ml", "moneyline", str(r["bookmaker"]), parse_utc(r["timestamp"]), dict(r))
    for gb in books.values():
        gb.finalize()
    return games, dict(books)


def entry_times(g: dict[str, Any], gb: GameBook) -> list[datetime]:
    lo = g["tip"] - timedelta(hours=ENTRY_MAX_H)
    hi = g["tip"] - timedelta(minutes=ENTRY_MIN_MIN)
    return sorted(t for t in gb.times if lo <= t <= hi)


# --------------------------------------------------------------------------- production bridges


def p_home_from_spread(sport: str, home_line: float) -> float:
    """Exact Student-t ML win prob (pct) of `simulate_joint_scores` with the market spread as the mean."""
    df = STUDENT_T_DF_BY_SPORT.get(sport, 10.0)
    sigma = MARGIN_STD_BY_SPORT.get(sport, 12.5)
    mu = -float(home_line)
    scale = sigma * math.sqrt((df - 2.0) / df)
    p = 1.0 - 0.5 * (_student_t_cdf_exact((0.5 - mu) / scale, df) + _student_t_cdf_exact((-0.5 - mu) / scale, df))
    return min(0.99, max(0.01, p)) * 100.0


def check_bridge_parity() -> float:
    worst = 0.0
    for sport in ("NBA", "NFL"):
        for line in (-14.5, -7.0, -3.0, -1.5, 0.0, 2.5, 6.5, 11.0):
            _, _, s = simulate_joint_scores(sport, line, 220.0 if sport == "NBA" else 44.0, n_sims=10, prior_weight=0.0)
            worst = max(worst, abs(round(p_home_from_spread(sport, line), 1) - s.home_win_prob_pct))
    if worst > 0.051:
        raise SystemExit(f"bridge parity failed vs simulate_joint_scores: {worst} pp")
    return worst


def nhl_home_cover_from_ml_total(home_ml_pct: float, tot_line: float, over_pct: float | None, home_line: float) -> float:
    """`pl_novig_prob_ml_mapped_v1` mapping for the home side: ML + total -> exact-PMF cover prob (pct)."""
    lh, la = _nhl_lambdas_from_spread_total(
        fair_home_spread=0.0,
        fair_total=tot_line,
        opening_total=tot_line,
        opening_home_ml_prob=home_ml_pct,
        opening_total_over_prob=over_pct,
        prior_weight=1.0,
    )
    hg, ag, probs, _ = simulate_nhl_joint_goals(lh, la)
    return float(np.sum(probs[(hg - ag) + float(home_line) > 0])) * 100.0


# --------------------------------------------------------------------------- CLV (production E-01)


def closing_row(conn: sqlite3.Connection, game_id: str, market: str) -> dict | None:
    for book in CLOSING_BOOK_PRIORITY:
        if market == "moneyline":
            r = conn.execute(
                "SELECT home_odds, away_odds FROM moneyline_odds WHERE game_id = ? AND bookmaker = ? AND is_closing = 1 "
                "AND home_odds IS NOT NULL AND away_odds IS NOT NULL ORDER BY timestamp DESC, id DESC LIMIT 1",
                (game_id, book),
            ).fetchone()
        else:
            r = conn.execute(
                "SELECT home_line, home_odds, away_line, away_odds FROM odds_snapshots WHERE game_id = ? AND bookmaker = ? "
                "AND market = ? AND is_closing = 1 ORDER BY timestamp DESC, id DESC LIMIT 1",
                (game_id, book, market),
            ).fetchone()
        if r:
            return dict(r)
    return None


def consensus_close(conn: sqlite3.Connection, game_id: str, market: str) -> dict | None:
    table = "moneyline_odds" if market == "moneyline" else "odds_snapshots"
    extra = "" if market == "moneyline" else " AND market = ?"
    args: tuple = (game_id, CONSENSUS) if market == "moneyline" else (game_id, CONSENSUS, market)
    r = conn.execute(
        f"SELECT * FROM {table} WHERE game_id = ? AND bookmaker = ?{extra} AND is_closing = 1 "
        "ORDER BY timestamp DESC, id DESC LIMIT 1",
        args,
    ).fetchone()
    return dict(r) if r else None


def leg_clv(conn: sqlite3.Connection, g: dict, market: str, side: str, row: dict) -> dict | None:
    """E-01 CLV of taking `side` from a real-book state row. Returns dict(clv, unit, method, ev_close_pp)."""
    sport = str(g["sport"]).upper()
    gid = str(g["game_id"])
    if market == "moneyline":
        s_odds = row["home_odds"] if side == "home" else row["away_odds"]
        o_odds = row["away_odds"] if side == "home" else row["home_odds"]
        hp, ap = no_vig_implied_probs(row["home_odds"], row["away_odds"])
        close = closing_row(conn, gid, "moneyline")
        if hp is None or close is None:
            return None
        chp, cap = no_vig_implied_probs(close["home_odds"], close["away_odds"])
        if chp is None:
            return None
        taken = hp if side == "home" else ap
        c = chp if side == "home" else cap
        raw = american_to_implied_prob(s_odds)
        return {
            "clv": round(c - taken, 2),
            "unit": "pp",
            "method": "ml_novig_prob_v1",
            "ev_close_pp": round(c - raw * 100.0, 2) if raw is not None and o_odds is not None else None,
        }
    if sport == "NHL" and market == "spreads":
        s_line, s_odds, o_odds = _snapshot_side(row, side)
        p_side = no_vig_implied_probs(s_odds, o_odds)[0]
        if s_line is None or p_side is None:
            return None
        pl = compute_nhl_puckline_clv(conn, gid, side, float(s_line), float(p_side))
        if pl is None:
            return None
        _, close_prob, clv_pp, method = pl
        raw = american_to_implied_prob(s_odds)
        return {
            "clv": clv_pp,
            "unit": "pp",
            "method": method,
            "ev_close_pp": round(close_prob - raw * 100.0, 2) if raw is not None else None,
        }
    close = closing_row(conn, gid, market)
    if close is None or close.get("home_line") is None:
        return None
    is_total = market in ("totals", "totals_1h")
    if is_total:
        is_over = side == "over"
        t_line = float(row["home_line"])
        s_odds, o_odds = (row["home_odds"], row["away_odds"]) if is_over else (row["away_odds"], row["home_odds"])
        c_line = float(close["home_line"])
        c_s, c_o = (close["home_odds"], close["away_odds"]) if is_over else (close["away_odds"], close["home_odds"])
        _, clv, method = line_clv_symmetric(t_line, s_odds, o_odds, c_line, c_s, c_o, sport=sport, is_total=True, is_over=is_over)
    else:
        t_line, s_odds, o_odds = _snapshot_side(row, side)
        c_line, c_s, c_o = _snapshot_side(close, side)
        if t_line is None or c_line is None:
            return None
        _, clv, method = line_clv_symmetric(float(t_line), s_odds, o_odds, float(c_line), c_s, c_o, sport=sport)
    ev = None
    if abs(float(t_line) - float(c_line)) < EPS:
        cp = no_vig_implied_probs(c_s, c_o)[0]
        raw = american_to_implied_prob(s_odds)
        if cp is not None and raw is not None:
            ev = round(cp - raw * 100.0, 2)
    return {"clv": clv, "unit": "pts", "method": method, "ev_close_pp": ev}


# --------------------------------------------------------------------------- best real-book quotes


def side_quote(row: dict, market: str, side: str) -> tuple[float | None, float | None, float | None]:
    if market == "moneyline":
        return (None, row["home_odds"] if side == "home" else row["away_odds"], row["away_odds"] if side == "home" else row["home_odds"])
    return _snapshot_side(row, side)


def best_real_quote(gb: GameBook, market: str, side: str, t: datetime, max_age, same_line: float | None = None) -> tuple[str, dict] | None:
    """Best real-book quote for `side` at t: most favorable line (or same line if given), then lowest raw implied."""
    table = "ml" if market == "moneyline" else "odds"
    best = None
    for book in gb.books(table, market):
        row = gb.state(table, market, book, t, max_age)
        if not row:
            continue
        line, s_odds, o_odds = side_quote(row, market, side)
        if s_odds is None or o_odds is None or (market != "moneyline" and line is None):
            continue
        if same_line is not None and abs(float(line) - same_line) > EPS:
            continue
        raw = american_to_implied_prob(s_odds)
        if raw is None:
            continue
        if market == "moneyline":
            fav = 0.0
        elif side == "over":
            fav = -float(line)
        else:  # home / away / under: more points (or lower total for under) is better
            fav = float(line)
        key = (fav, -raw)
        if best is None or key > best[0]:
            best = (key, book, row)
    return (best[1], best[2]) if best else None


# --------------------------------------------------------------------------- disagreements


def d1_gap(g: dict, gb: GameBook, t: datetime, max_age) -> tuple[float, dict] | None:
    sport = str(g["sport"]).upper()
    sp = gb.state("odds", "spreads", CONSENSUS, t, max_age)
    ml = gb.state("ml", "moneyline", CONSENSUS, t, max_age)
    if not sp or not ml or sp.get("home_line") is None:
        return None
    hp_ml, _ = no_vig_implied_probs(ml["home_odds"], ml["away_odds"])
    if hp_ml is None:
        return None
    if sport == "NHL":
        tot = gb.state("odds", "totals", CONSENSUS, t, max_age)
        hp_pl, _ = no_vig_implied_probs(sp["home_odds"], sp["away_odds"])
        if not tot or tot.get("home_line") is None or hp_pl is None:
            return None
        over = no_vig_implied_probs(tot["home_odds"], tot["away_odds"])[0]
        mapped = nhl_home_cover_from_ml_total(hp_ml, float(tot["home_line"]), over, float(sp["home_line"]))
        return hp_pl - mapped, {"home_line": float(sp["home_line"]), "p_spread": hp_pl, "p_ml": mapped}
    p_sp = p_home_from_spread(sport, float(sp["home_line"]))
    return p_sp - hp_ml, {"home_line": float(sp["home_line"]), "p_spread": p_sp, "p_ml": hp_ml}


def d2_gap(g: dict, gb: GameBook, t: datetime, max_age, market_1h: str) -> tuple[float, dict] | None:
    sport = str(g["sport"]).upper()
    full_mkt = "spreads" if market_1h == "spreads_1h" else "totals"
    h1 = gb.state("odds", market_1h, CONSENSUS, t, max_age)
    fu = gb.state("odds", full_mkt, CONSENSUS, t, max_age)
    if not h1 or not fu or h1.get("home_line") is None or fu.get("home_line") is None:
        return None
    implied = SCALES[(sport, market_1h)] * float(fu["home_line"])
    return float(h1["home_line"]) - implied, {"line_1h": float(h1["home_line"]), "line_full": float(fu["home_line"])}


def run(conn: sqlite3.Connection, max_age_h: float | None) -> dict[str, Any]:
    max_age = timedelta(hours=max_age_h) if max_age_h else None
    games, books = load(conn)
    records: list[dict[str, Any]] = []
    eligible_days: dict[str, set[str]] = defaultdict(set)

    for gid, g in games.items():
        gb = books.get(gid)
        if not gb:
            continue
        sport = str(g["sport"]).upper()
        times = entry_times(g, gb)
        if not times:
            continue
        day = game_day_et(str(g["commence_time"]))
        eligible_days[sport].add(day)
        base = {"game_id": gid, "sport": sport, "day": day}

        # D1 spread vs Moneyline
        for t in times:
            res = d1_gap(g, gb, t, max_age)
            if res is None or abs(res[0]) < D1_THRESHOLD_PP:
                continue
            gap, info = res
            close_gap = None
            c_sp, c_ml = consensus_close(conn, gid, "spreads"), consensus_close(conn, gid, "moneyline")
            if c_sp and c_ml and c_sp.get("home_line") is not None and sport != "NHL":
                chp = no_vig_implied_probs(c_ml["home_odds"], c_ml["away_odds"])[0]
                if chp is not None:
                    c_psp = p_home_from_spread(sport, float(c_sp["home_line"]))
                    close_gap = {"gap": c_psp - chp, "d_ml": chp - info["p_ml"], "d_spread": c_psp - info["p_spread"]}
            sgn = 1.0 if gap > 0 else -1.0
            ml_side = "home" if gap > 0 else "away"
            sp_side = "away" if gap > 0 else "home"
            conv = None
            if close_gap:
                conv = {
                    "gap_reduction": sgn * (gap - close_gap["gap"]),
                    "ml_moved_toward": sgn * close_gap["d_ml"],
                    "spread_moved_toward": -sgn * close_gap["d_spread"],
                }
            for leg, market, side in (("ml", "moneyline", ml_side), ("spread", "spreads", sp_side)):
                same = info["home_line"] if (sport == "NHL" and market == "spreads") else None
                if same is not None and side == "away":
                    same = -same
                q = best_real_quote(gb, market, side, t, max_age, same_line=same)
                c = leg_clv(conn, g, market, side, q[1]) if q else None
                records.append({**base, "type": "D1_spread_vs_ml", "leg": leg, "gap": round(gap, 2), "t": t.isoformat(),
                                "book": q[0] if q else None, "clv": c, "convergence": conv})
            break

        # D2 first half vs full (NFL/NBA)
        if sport in ("NBA", "NFL"):
            for m1h in ("spreads_1h", "totals_1h"):
                thr = D2_THRESHOLDS[(sport, m1h)]
                for t in times:
                    res = d2_gap(g, gb, t, max_age, m1h)
                    if res is None or abs(res[0]) < thr:
                        continue
                    gap, info = res
                    full_mkt = "spreads" if m1h == "spreads_1h" else "totals"
                    if m1h == "spreads_1h":
                        side_1h = "home" if gap > 0 else "away"
                        side_full = "away" if gap > 0 else "home"
                    else:
                        side_1h = "over" if gap < 0 else "under"
                        side_full = "under" if gap < 0 else "over"
                    conv = None
                    c1, cf = consensus_close(conn, gid, m1h), consensus_close(conn, gid, full_mkt)
                    if c1 and cf and c1.get("home_line") is not None and cf.get("home_line") is not None:
                        cgap = float(c1["home_line"]) - SCALES[(sport, m1h)] * float(cf["home_line"])
                        sgn = 1.0 if gap > 0 else -1.0
                        conv = {
                            "gap_reduction": sgn * (gap - cgap),
                            "h1_moved_toward": -sgn * (float(c1["home_line"]) - info["line_1h"]),
                            "full_moved_toward": sgn * SCALES[(sport, m1h)] * (float(cf["home_line"]) - info["line_full"]),
                        }
                    for leg, market, side in (("1h", m1h, side_1h), ("full", full_mkt, side_full)):
                        q = best_real_quote(gb, market, side, t, max_age)
                        c = leg_clv(conn, g, market, side, q[1]) if q else None
                        records.append({**base, "type": f"D2_{m1h}_vs_full", "leg": leg, "gap": round(gap, 2),
                                        "t": t.isoformat(), "book": q[0] if q else None, "clv": c, "convergence": conv})
                    break

        # D3 between books, same line as consensus
        mkts = ["spreads", "totals", "moneyline"] + (["spreads_1h", "totals_1h"] if sport in ("NBA", "NFL") else [])
        for market in mkts:
            table = "ml" if market == "moneyline" else "odds"
            sides = ("over", "under") if market in ("totals", "totals_1h") else ("home", "away")
            hit = None
            for t in times:
                cons = gb.state(table, market, CONSENSUS, t, max_age)
                if not cons:
                    continue
                best = None
                for side in sides:
                    c_line, c_s, c_o = side_quote(cons, market, side)
                    c_p = no_vig_implied_probs(c_s, c_o)[0]
                    if c_p is None:
                        continue
                    for book in gb.books(table, market):
                        row = gb.state(table, market, book, t, max_age)
                        if not row:
                            continue
                        line, s_odds, o_odds = side_quote(row, market, side)
                        if s_odds is None or o_odds is None:
                            continue
                        if market != "moneyline" and (line is None or c_line is None or abs(float(line) - float(c_line)) > EPS):
                            continue
                        raw = american_to_implied_prob(s_odds)
                        if raw is None:
                            continue
                        edge = c_p - raw * 100.0
                        if edge >= D3_THRESHOLD_PP and (best is None or edge > best[0]):
                            best = (edge, side, book, row)
                if best:
                    hit = (t, best)
                    break
            if hit:
                t, (edge, side, book, row) = hit
                c = leg_clv(conn, g, market, side, row)
                records.append({**base, "type": f"D3_books_{market}", "leg": "book", "gap": round(edge, 2),
                                "t": t.isoformat(), "book": book, "clv": c, "convergence": None})

    return summarize(records, eligible_days)


# --------------------------------------------------------------------------- summary


def _ci(rows: list[dict], key) -> tuple[float | None, tuple[float, float] | None]:
    by_day: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        v = key(r)
        if v is not None:
            by_day[r["day"]].append(float(v))
    vals = [v for vs in by_day.values() for v in vs]
    if not vals:
        return None, None
    mean = sum(vals) / len(vals)
    ci = bootstrap_mean_ci(dict(by_day), b=B, seed=SEED) if len(vals) >= MIN_N else None
    return round(mean, 3), (round(ci[0], 3), round(ci[1], 3)) if ci else None


def summarize(records: list[dict], eligible_days: dict[str, set[str]]) -> dict[str, Any]:
    cuts: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in records:
        cuts[(r["sport"], r["type"], r["leg"])].append(r)
    table = []
    for (sport, typ, leg), rows in sorted(cuts.items()):
        priced = [r for r in rows if r["clv"] is not None]
        n = len(priced)
        units = sorted({r["clv"]["unit"] for r in priced})
        methods = sorted({r["clv"]["method"] for r in priced})
        mean, ci = _ci(priced, lambda r: r["clv"]["clv"])
        ev_mean, ev_ci = _ci(priced, lambda r: r["clv"]["ev_close_pp"])
        n_ev = sum(1 for r in priced if r["clv"]["ev_close_pp"] is not None)
        conv_rows = [r for r in rows if r.get("convergence")]
        conv = None
        if conv_rows:
            conv = {k: round(sum(r["convergence"][k] for r in conv_rows) / len(conv_rows), 3) for k in conv_rows[0]["convergence"]}
            conv["n"] = len(conv_rows)
        n_days = len(eligible_days.get(sport, ()))
        if n < MIN_N or ci is None:
            status = "insufficient_sample"
        elif ci[0] > 0:
            status = "positive"
        elif ci[1] < 0:
            status = "negative"
        else:
            status = "inconclusive"
        table.append({
            "sport": sport, "type": typ, "leg": leg, "n_triggers": len(rows), "n_priced": n, "unit": "/".join(units),
            "clv_methods": methods, "clv_mean": mean, "clv_ci95": ci, "n_ev": n_ev, "ev_close_pp_mean": ev_mean,
            "ev_close_pp_ci95": ev_ci, "eligible_days": n_days,
            "priced_per_day": round(n / n_days, 2) if n_days else None,
            "mean_abs_gap": round(sum(abs(r["gap"]) for r in rows) / len(rows), 2), "convergence": conv, "status": status,
        })
    return {
        "preregistered": {
            "entry_window": f"[tip - {ENTRY_MAX_H:g} h, tip - {ENTRY_MIN_MIN:g} min], live rows only",
            "d1_threshold_pp": D1_THRESHOLD_PP, "d2_thresholds": {f"{k[0]}_{k[1]}": v for k, v in D2_THRESHOLDS.items()},
            "d3_threshold_pp": D3_THRESHOLD_PP, "bootstrap": {"B": B, "seed": SEED, "block": "ET game day"}, "min_n": MIN_N,
            "closing_book_priority": list(CLOSING_BOOK_PRIORITY),
        },
        "eligible_days": {k: len(v) for k, v in eligible_days.items()},
        "table": table,
        "records": records,
    }


def to_markdown(res: dict[str, Any]) -> str:
    lines = [
        "| Deporte | Tipo | Pierna | Disparos | Con momio real | Unidad | CLV E-01 | IC95 | EV vs cierre (pp) | IC95 | Por día | Convergencia | Estado |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in res["table"]:
        conv = "" if not r["convergence"] else ", ".join(f"{k}={v}" for k, v in r["convergence"].items())
        lines.append(
            f"| {r['sport']} | {r['type']} | {r['leg']} | {r['n_triggers']} | {r['n_priced']} | {r['unit']} | "
            f"{r['clv_mean']} | {r['clv_ci95']} | {r['ev_close_pp_mean']} (n={r['n_ev']}) | {r['ev_close_pp_ci95']} | "
            f"{r['priced_per_day']} | {conv} | {r['status']} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--db", required=True, help="Path to a sports_mvp.db copy (opened read-only)")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--max-age-h", type=float, default=None, help="Sensitivity: drop entry states older than this")
    args = ap.parse_args(argv)
    worst = check_bridge_parity()
    conn = sqlite3.connect(f"file:{Path(args.db).resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    res = run(conn, args.max_age_h)
    res["bridge_parity_max_diff_pp"] = worst
    md = to_markdown(res)
    print(md)
    print(json.dumps({"eligible_days": res["eligible_days"], "bridge_parity_max_diff_pp": worst}))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=1, default=str))
    if args.out_md:
        Path(args.out_md).write_text(md + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
