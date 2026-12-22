"""
Pre-registered gate M-03: 2/3 "solo mercado" spread signals (RLM + Sharp Money, fair pillar off).

The rule is fixed in validation/m03_market_only_gate.md (written 2026-12-17, before any such row existed in
signals_log). This script only applies it; it never changes a weight, threshold, prior, sigma or guard.

Population (signals_log JOIN games):
  market IN ('spreads', 'spreads_1h'), injury_shock_blocked = 0, stake_units > 0, tier = 2, rlm_detected = 1,
  sharp_money_detected = 1, signal timestamp < commence_time, clv_points NOT NULL (graded).
  Tier 2 with both market pillars is exactly the 2/3 market-only case (a fair-only tier 2 has neither pillar and
  3/3 is tier 1).
  Rows with signals_log.quality_flag set (known-degraded model input at emission, e.g. the 10 NHL signals priced with the
  flat injury fallback) stay in signals_log and are listed under excluded_quality_flag, but never count towards n, a look
  or a decision (amendment of 2026-12-22, section 10 of the .md, made at n = 1 / 2 with no look reached).
Blocks (never averaged together, units differ):
  - "points": NFL/NBA full-game + 1H spreads, CLV in points, clv_method in {line_novig_sym_v2, line_raw_sym_v2};
  - "nhl_pp": NHL puck lines, CLV in no-vig pp, clv_method in {pl_novig_prob_same_line_v1, pl_novig_prob_ml_mapped_v1}.
Subgroups per block: all, fair_edge >= 0, fair_edge < 0 (fair_edge = signals_log.stat_edge: market line minus model
line of the side in points, or model cover prob minus no-vig market prob in pp for NHL).
Inference: mean CLV with a game-day block bootstrap (ET date of commence_time), B = 4,000, seed 20261217,
percentile 95% CI. Decision per (block, subgroup), only at the pre-registered looks n in {30, 60, 120}
(the largest look reached is used):
  - n < 30                          -> "insufficient_sample" (no decision);
  - CI upper bound < 0              -> "block" (stop emitting AND logging that subgroup as actionable);
  - CI lower bound > 0              -> "keep_positive" (positive CLV shown);
  - otherwise                       -> "keep_inconclusive" (keep, claim nothing).
Precondition: any population row with clv_method NULL / legacy line_novig_v1 after grading, or a mixed-unit row,
-> status "FAIL_PRECONDITIONS" (fix the data, do not decide).

Usage:
    .venv/bin/python scripts/eval_m03_market_only_gate.py --db data/sports_mvp.db [--out validation/m03_market_only_gate_results.json]
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ingestors.odds_api import parse_utc  # noqa: E402
from validation.clv_tracker import (  # noqa: E402
    CLV_METHOD_LINE,
    CLV_METHOD_LINE_RAW,
    CLV_METHOD_PL_ML_MAPPED,
    CLV_METHOD_PL_SAME_LINE,
    LEGACY_CLV_METHOD_LINE_V1,
)

GATE_ID = "M-03"
PREREGISTERED_ON = "2026-12-17"
LOOKS = (30, 60, 120)
MIN_N = LOOKS[0]
B = 4000
SEED = 20261217
ALPHA = 0.05
ET = ZoneInfo("America/New_York")
POINT_METHODS = frozenset({CLV_METHOD_LINE, CLV_METHOD_LINE_RAW})
PP_METHODS = frozenset({CLV_METHOD_PL_SAME_LINE, CLV_METHOD_PL_ML_MAPPED})

POPULATION_SQL = """
SELECT s.*, g.sport, g.commence_time
FROM signals_log s
JOIN games g ON g.game_id = s.game_id
WHERE COALESCE(s.market, 'spreads') IN ('spreads', 'spreads_1h')
  AND s.injury_shock_blocked = 0
  AND s.stake_units > 0
  AND s.tier = 2
  AND s.rlm_detected = 1
  AND s.sharp_money_detected = 1
ORDER BY s.timestamp ASC, s.id ASC
"""


def load_population(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """All 2/3 market-only spread rows logged pre-game (graded or not)."""
    conn.row_factory = sqlite3.Row
    rows: list[dict[str, Any]] = []
    for r in conn.execute(POPULATION_SQL).fetchall():
        try:
            if parse_utc(str(r["timestamp"])) >= parse_utc(str(r["commence_time"])):
                continue
        except Exception:
            continue
        rows.append(dict(r))
    return rows


def game_day_et(commence_time: str) -> str:
    return parse_utc(str(commence_time)).astimezone(ET).date().isoformat()


def bootstrap_mean_ci(values_by_day: dict[str, list[float]], b: int = B, seed: int = SEED) -> tuple[float, float]:
    """Percentile CI of the mean, resampling whole game days with replacement."""
    days = sorted(values_by_day)
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(b):
        tot = 0.0
        cnt = 0
        for _d in range(len(days)):
            vals = values_by_day[days[rng.randrange(len(days))]]
            tot += sum(vals)
            cnt += len(vals)
        means.append(tot / cnt)
    means.sort()
    lo = means[int((ALPHA / 2.0) * b)]
    hi = means[min(b - 1, int((1.0 - ALPHA / 2.0) * b))]
    return lo, hi


def decide(n: int, ci: tuple[float, float] | None) -> str:
    if n < MIN_N or ci is None:
        return "insufficient_sample"
    if ci[1] < 0.0:
        return "block"
    if ci[0] > 0.0:
        return "keep_positive"
    return "keep_inconclusive"


def evaluate_rows(rows: list[dict[str, Any]], b: int = B, seed: int = SEED) -> dict[str, Any]:
    """Apply the pre-registered rule to the population rows (pure function, used by the tests)."""
    flagged = [r for r in rows if r.get("quality_flag")]
    rows = [r for r in rows if not r.get("quality_flag")]
    graded = [r for r in rows if r.get("clv_points") is not None]
    bad = [
        r["id"]
        for r in graded
        if r.get("clv_method") in (None, LEGACY_CLV_METHOD_LINE_V1)
        or (str(r["sport"]).upper() == "NHL" and r.get("clv_method") not in PP_METHODS)
        or (str(r["sport"]).upper() != "NHL" and r.get("clv_method") not in POINT_METHODS)
    ]
    out: dict[str, Any] = {
        "gate": GATE_ID,
        "preregistered_on": PREREGISTERED_ON,
        "rule": "block if 95% game-day bootstrap CI upper bound of mean E-01 CLV < 0 (n >= 30, looks 30/60/120)",
        "bootstrap": {"B": b, "seed": seed, "cluster": "ET game day of commence_time"},
        "excluded_quality_flag": {"n": len(flagged), "ids": [r["id"] for r in flagged]},
        "n_population": len(rows),
        "n_graded": len(graded),
        "n_pending": len(rows) - len(graded),
        "blocks": {},
    }
    if bad:
        out["status"] = "FAIL_PRECONDITIONS"
        out["bad_row_ids"] = bad
        return out

    blocks = {
        "points": [r for r in graded if str(r["sport"]).upper() != "NHL"],
        "nhl_pp": [r for r in graded if str(r["sport"]).upper() == "NHL"],
    }
    any_block = False
    for name, b_rows in blocks.items():
        subgroups = {
            "all": b_rows,
            "fair_edge_ge_0": [r for r in b_rows if r.get("stat_edge") is not None and float(r["stat_edge"]) >= 0.0],
            "fair_edge_lt_0": [r for r in b_rows if r.get("stat_edge") is not None and float(r["stat_edge"]) < 0.0],
        }
        res_b: dict[str, Any] = {"unit": "pp" if name == "nhl_pp" else "pts"}
        for sg, sg_rows in subgroups.items():
            n = len(sg_rows)
            look = max((k for k in LOOKS if n >= k), default=None)
            entry: dict[str, Any] = {"n": n, "look": look}
            ci = None
            if look is not None:
                # Evaluate the first `look` rows (chronological), so later rows never re-open a past look
                used = sg_rows[:look]
                by_day: dict[str, list[float]] = defaultdict(list)
                for r in used:
                    by_day[game_day_et(r["commence_time"])].append(float(r["clv_points"]))
                vals = [v for vs in by_day.values() for v in vs]
                ci = bootstrap_mean_ci(by_day, b=b, seed=seed)
                entry.update(
                    {
                        "n_used": len(used),
                        "n_days": len(by_day),
                        "mean_clv": round(sum(vals) / len(vals), 4),
                        "ci95": [round(ci[0], 4), round(ci[1], 4)],
                        "pct_clv_positive": round(100.0 * sum(v > 0 for v in vals) / len(vals), 1),
                    }
                )
            entry["decision"] = decide(n, ci)
            any_block = any_block or entry["decision"] == "block"
            res_b[sg] = entry
        out["blocks"][name] = res_b
    decided = [
        e["decision"] for blk in out["blocks"].values() for k, e in blk.items() if isinstance(e, dict)
    ]
    out["status"] = (
        "BLOCK" if any_block else ("insufficient_sample" if all(d == "insufficient_sample" for d in decided) else "KEEP")
    )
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
