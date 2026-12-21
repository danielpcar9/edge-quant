"""
Pre-registered forward test: does the entry time hurt the NFL full-game totals signals?

The rule is fixed in validation/nfl_totals_entry_timing_gate.md (registered 2026-12-21). This script only applies it;
it never changes emission, weights, thresholds, guards, priors or sigma.

Population (signals_log JOIN games): NFL, market = 'totals', injury_shock_blocked = 0, stake_units > 0,
timestamp >= REGISTERED_AT, model_version = MODEL_VERSION, timestamp < commence_time, clv_points NOT NULL.
Arms: "gt72h" (emitted more than 72 h before kickoff) and "le72h" (72 h or less).
Primary metric, one pair per "gt72h" signal: gain_72h = CLV of the SAME side at the line standing 72 h before kickoff
(latest odds_snapshots row of the signal's own book at or before that time) minus the signal's own E-01 CLV. Both use
the same no-vig close and the same de-vig, so a positive gain means waiting got the better line.
Inference: mean gain with a season-week block bootstrap (B = 10,000, seed 20261221) and a percentile CI at
1 - 0.05/3 (Bonferroni over the looks). Looks at 30 / 60 / 120 pairs: each uses the shortest kickoff-ordered prefix with
at least that many pairs and 8 season-weeks. The first terminal decision stands:
  - CI lower > 0 and mean CLV at 72 h >= 0 -> DELAY_JUSTIFIED;
  - CI lower > 0 and mean CLV at 72 h < 0  -> TIMING_CONFIRMED_NOT_SUFFICIENT (no delay);
  - CI upper < 0                           -> EARLY_IS_BETTER (no delay);
  - otherwise                              -> CONTINUE, or CLOSED_NO_CHANGE at the last look.
The raw gt72h vs le72h contrast is reported and never decides (different games, see the document).

Usage:
    .venv/bin/python scripts/eval_nfl_totals_entry_timing.py --db data/sports_mvp.db [--out validation/nfl_totals_entry_timing_results.json]
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ingestors.odds_api import parse_utc  # noqa: E402
from validation.clv_tracker import CLV_METHOD_LINE, compute_no_vig_closing_line  # noqa: E402

GATE_ID = "NFL-TOT-ENTRY-72H"
REGISTERED_AT = "2026-12-21T20:30:00+00:00"
MODEL_VERSION = "v2_ridge_passrush_rest_posinj"  # frozen: another version needs its own registration
CUTOFF_H = 72.0
LOOKS = (30, 60, 120)
MIN_WEEKS = 8
MAX_UNPAIRED_SHARE = 0.10
EDGE_THRESHOLD = 2.0  # nfl_total_edge_threshold at registration (informative "would still fire" count only)
B = 10_000
SEED = 20261221
ALPHA = 0.05 / len(LOOKS)
ET = ZoneInfo("America/New_York")

POPULATION_SQL = """
SELECT s.id, s.game_id, s.timestamp, s.fair_line, s.market_line_at_signal, s.recommended_side, s.bookmaker,
       s.closing_line, s.clv_points, s.clv_method, g.commence_time
FROM signals_log s
JOIN games g ON g.game_id = s.game_id
WHERE g.sport = 'NFL'
  AND s.market = 'totals'
  AND s.injury_shock_blocked = 0
  AND s.stake_units > 0
  AND s.model_version = ?
  AND s.clv_points IS NOT NULL
ORDER BY g.commence_time ASC, s.timestamp ASC, s.id ASC
"""


def _quote_at(conn: sqlite3.Connection, game_id: str, book: str, at: datetime) -> sqlite3.Row | None:
    """Latest two-way totals quote of `book` standing at `at` (snapshots are stored only when they change)."""
    best = None
    for r in conn.execute(
        """
        SELECT timestamp, home_line, home_odds, away_odds FROM odds_snapshots
        WHERE game_id = ? AND bookmaker = ? AND market = 'totals' AND home_line IS NOT NULL
          AND home_odds IS NOT NULL AND away_odds IS NOT NULL
        ORDER BY timestamp ASC, id ASC
        """,
        (game_id, book),
    ).fetchall():
        if parse_utc(str(r["timestamp"])) <= at:
            best = r
    return best


def load_population(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Graded forward signals with their arm and, for the early ones, the same side priced 72 h before kickoff."""
    conn.row_factory = sqlite3.Row
    registered = parse_utc(REGISTERED_AT)
    rows: list[dict[str, Any]] = []
    for r in conn.execute(POPULATION_SQL, (MODEL_VERSION,)).fetchall():
        ts, kick = parse_utc(str(r["timestamp"])), parse_utc(str(r["commence_time"]))
        if ts < registered or ts >= kick:
            continue
        row = dict(r)
        lead_h = (kick - ts).total_seconds() / 3600.0
        row["lead_h"] = round(lead_h, 2)
        row["arm"] = "gt72h" if lead_h > CUTOFF_H else "le72h"
        row["line_72h"] = row["clv_72h"] = row["gain_72h"] = row["edge_72h"] = None
        quote = _quote_at(conn, str(r["game_id"]), str(r["bookmaker"]), kick - timedelta(hours=CUTOFF_H))
        if row["arm"] == "gt72h" and quote is not None:
            is_over = str(r["recommended_side"]).strip().upper().startswith("OVER")
            line = float(quote["home_line"])
            side_odds, opp_odds = quote["home_odds"], quote["away_odds"]
            if not is_over:
                side_odds, opp_odds = opp_odds, side_odds
            line_nv = compute_no_vig_closing_line(line, side_odds, opp_odds, sport="NFL", is_total=True, is_over=is_over)
            close_nv = float(r["closing_line"])
            row["line_72h"] = line
            row["clv_72h"] = round((close_nv - line_nv) if is_over else (line_nv - close_nv), 2)
            row["gain_72h"] = round(row["clv_72h"] - float(r["clv_points"]), 2)
            fair = float(r["fair_line"])
            row["edge_72h"] = round((fair - line) if is_over else (line - fair), 2)
        rows.append(row)
    return rows


def nfl_week_start(commence_time: str) -> str:
    """Tuesday (ET) that opens the game's NFL week: the bootstrap block."""
    day = parse_utc(str(commence_time)).astimezone(ET).date()
    return (day - timedelta(days=(day.weekday() - 1) % 7)).isoformat()


def bootstrap_mean_ci(values_by_week: dict[str, list[float]], b: int = B, seed: int = SEED) -> tuple[float, float]:
    weeks = sorted(values_by_week)
    rng = random.Random(seed)
    means = []
    for _ in range(b):
        vals = [v for _w in weeks for v in values_by_week[weeks[rng.randrange(len(weeks))]]]
        means.append(sum(vals) / len(vals))
    means.sort()
    return means[int((ALPHA / 2.0) * b)], means[min(b - 1, int((1.0 - ALPHA / 2.0) * b))]


def _mean(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 4) if vals else None


def _look_sample(pairs: list[dict[str, Any]], look: int) -> list[dict[str, Any]] | None:
    """Shortest kickoff-ordered prefix with >= `look` pairs and >= MIN_WEEKS weeks (None = look not reached yet)."""
    weeks: set[str] = set()
    for i, r in enumerate(pairs, start=1):
        weeks.add(nfl_week_start(r["commence_time"]))
        if i >= look and len(weeks) >= MIN_WEEKS:
            return pairs[:i]
    return None


def _evaluate_look(used: list[dict[str, Any]], look: int, b: int, seed: int) -> dict[str, Any]:
    by_week: dict[str, list[float]] = defaultdict(list)
    for r in used:
        by_week[nfl_week_start(r["commence_time"])].append(float(r["gain_72h"]))
    lo, hi = bootstrap_mean_ci(by_week, b=b, seed=seed)
    clv_72h = sum(float(r["clv_72h"]) for r in used) / len(used)
    if lo > 0.0:
        decision = "DELAY_JUSTIFIED" if clv_72h >= 0.0 else "TIMING_CONFIRMED_NOT_SUFFICIENT"
    elif hi < 0.0:
        decision = "EARLY_IS_BETTER"
    else:
        decision = "CLOSED_NO_CHANGE" if look == LOOKS[-1] else "CONTINUE"
    return {
        "look": look,
        "n_used": len(used),
        "n_weeks": len(by_week),
        "mean_gain_72h": _mean([float(r["gain_72h"]) for r in used]),
        "ci_bonferroni": [round(lo, 4), round(hi, 4)],
        "mean_clv_emission": _mean([float(r["clv_points"]) for r in used]),
        "mean_clv_72h": round(clv_72h, 4),
        "decision": decision,
    }


def evaluate_rows(rows: list[dict[str, Any]], b: int = B, seed: int = SEED) -> dict[str, Any]:
    """Apply the pre-registered rule to the population rows (pure function, used by the tests)."""
    early = [r for r in rows if r["arm"] == "gt72h"]
    late = [r for r in rows if r["arm"] == "le72h"]
    pairs = [r for r in early if r["gain_72h"] is not None]
    unpaired = [r for r in early if r["gain_72h"] is None]
    still_fires = [r for r in pairs if float(r["edge_72h"]) >= EDGE_THRESHOLD]
    out: dict[str, Any] = {
        "gate": GATE_ID,
        "registered_at": REGISTERED_AT,
        "model_version": MODEL_VERSION,
        "bootstrap": {"B": b, "seed": seed, "block": "NFL week (Tue-Mon ET)", "ci_level": round(1.0 - ALPHA, 5)},
        "n_pairs": len(pairs),
        "n_unpaired": len(unpaired),
        "informative_never_decides": {
            "gt72h": {"n": len(early), "mean_clv": _mean([float(r["clv_points"]) for r in early])},
            "le72h": {"n": len(late), "mean_clv": _mean([float(r["clv_points"]) for r in late])},
            "gt72h_still_firing_at_72h": {
                "n": len(still_fires),
                "mean_clv_72h": _mean([float(r["clv_72h"]) for r in still_fires]),
            },
        },
        "looks": [],
    }
    bad = [r["id"] for r in rows if r["clv_method"] != CLV_METHOD_LINE]
    too_many_unpaired = len(early) >= LOOKS[0] and len(unpaired) / len(early) > MAX_UNPAIRED_SHARE
    if bad or too_many_unpaired:
        out["status"] = "FAIL_PRECONDITIONS"
        out["bad_row_ids"] = bad or [r["id"] for r in unpaired]
        return out

    out["status"] = "insufficient_sample"
    for look in LOOKS:
        used = _look_sample(pairs, look)
        if used is None:
            break
        res = _evaluate_look(used, look, b, seed)
        out["looks"].append(res)
        out["status"] = res["decision"]
        if res["decision"] != "CONTINUE":
            break
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=ROOT / "data" / "sports_mvp.db")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    try:
        rows = load_population(conn)
    finally:
        conn.close()
    res = evaluate_rows(rows)
    res["generated_at"] = datetime.now(timezone.utc).isoformat()
    text = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
