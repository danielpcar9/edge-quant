"""
Pre-registered gate M-03 (totals + Moneyline): 2/3 "solo mercado" signals (RLM + Sharp Money, fair pillar off).

Mirror of scripts/eval_m03_market_only_gate.py (spreads). The rule is fixed in
validation/m03_market_only_gate_totals_ml.md (written 2026-12-17). Unlike spreads, these signals were already logged
and a sample (n = 13, Gemini audit of 2026-12-17) was seen before registration: the rule is the spreads rule unchanged,
it was not tuned on that sample, and the output reports how many rows of each look predate registration.
This script only applies the rule; it never changes a weight, threshold, prior, sigma, guard or verdict.

Population (signals_log JOIN games), each market evaluated on its own (never mixed with each other or with spreads):
  injury_shock_blocked = 0, stake_units > 0, tier = 2, rlm_detected = 1, sharp_money_detected = 1,
  signal timestamp < commence_time, clv_points NOT NULL (graded).
  In evaluate_total_matchup / evaluate_moneyline_matchup a tier 2 row with both market pillars is exactly the
  2/3 market-only case (score 2 without fair_ok -> tier 2 / 0.5u; tier 2 fair-only has no market pillar; 3/3 and
  fair + 1 market pillar are tier 1).
Markets and blocks (units never averaged together):
  - totals:    "points"    = NFL/NBA totals + totals_1h, CLV in points, clv_method in {line_novig_sym_v2, line_raw_sym_v2};
               "nhl_goals" = NHL totals, CLV in goals, same methods.
  - moneyline: "pp"        = all sports, CLV in no-vig pp, clv_method = ml_novig_prob_v1.
Subgroups per block: all, fair_edge >= 0, fair_edge < 0 (fair_edge = signals_log.stat_edge of the side taken:
  totals = model total minus line for OVER / line minus model total for UNDER; ML = model win prob minus no-vig
  market prob in pp).
Inference: identical to spreads (game-day block bootstrap on the ET date of commence_time, B = 4,000,
seed 20261217, percentile 95% CI, looks n in {30, 60, 120} per (market, block, subgroup), first n rows in
chronological order). Decision: n < 30 -> insufficient_sample (stays open, nothing concluded);
CI upper < 0 -> block; CI lower > 0 -> keep_positive; otherwise keep_inconclusive. No decision on ROI, win rate
or any single signal.

Usage:
    .venv/bin/python scripts/eval_m03_market_only_gate_totals_ml.py --db data/sports_mvp.db \
        [--out validation/m03_market_only_gate_totals_ml_results.json]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ingestors.odds_api import parse_utc  # noqa: E402
from scripts.eval_m03_market_only_gate import (  # noqa: E402
    ALPHA,
    B,
    LOOKS,
    SEED,
    bootstrap_mean_ci,
    decide,
    game_day_et,
)
from validation.clv_tracker import (  # noqa: E402
    CLV_METHOD_LINE,
    CLV_METHOD_LINE_RAW,
    CLV_METHOD_ML,
)

GATE_ID = "M-03-totals-ml"
PREREGISTERED_ON = "2026-12-17"
# Latest production export read before writing the rule (2026-12-17). Rows logged before it may have been seen.
SEEN_DATA_CUTOFF = "2026-12-17T22:31:26+00:00"
POINT_METHODS = frozenset({CLV_METHOD_LINE, CLV_METHOD_LINE_RAW})
ML_METHODS = frozenset({CLV_METHOD_ML})
MARKETS = ("totals", "moneyline")

POPULATION_SQL = """
SELECT s.id, s.game_id, COALESCE(s.market, 'spreads') AS market, s.stat_edge, s.clv_points, s.clv_method,
       s.timestamp, g.sport, g.commence_time
FROM signals_log s
JOIN games g ON g.game_id = s.game_id
WHERE COALESCE(s.market, 'spreads') IN ('totals', 'totals_1h', 'moneyline')
  AND s.injury_shock_blocked = 0
  AND s.stake_units > 0
  AND s.tier = 2
  AND s.rlm_detected = 1
  AND s.sharp_money_detected = 1
ORDER BY s.timestamp ASC, s.id ASC
"""


def gate_market(row: dict[str, Any]) -> str:
    """'totals' for totals / totals_1h, 'moneyline' for Moneyline."""
    return "moneyline" if str(row["market"]) == "moneyline" else "totals"


def load_population(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """All 2/3 market-only totals / Moneyline rows logged pre-game (graded or not)."""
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


def _bad_method(row: dict[str, Any]) -> bool:
    method = row.get("clv_method")
    if gate_market(row) == "moneyline":
        return method not in ML_METHODS
    return method not in POINT_METHODS


def _evaluate_block(b_rows: list[dict[str, Any]], unit: str, b: int, seed: int) -> tuple[dict[str, Any], bool]:
    cutoff = parse_utc(SEEN_DATA_CUTOFF)
    subgroups = {
        "all": b_rows,
        "fair_edge_ge_0": [r for r in b_rows if r.get("stat_edge") is not None and float(r["stat_edge"]) >= 0.0],
        "fair_edge_lt_0": [r for r in b_rows if r.get("stat_edge") is not None and float(r["stat_edge"]) < 0.0],
    }
    res: dict[str, Any] = {"unit": unit}
    any_block = False
    for sg, sg_rows in subgroups.items():
        n = len(sg_rows)
        look = max((k for k in LOOKS if n >= k), default=None)
        entry: dict[str, Any] = {
            "n": n,
            "look": look,
            "n_before_registration": sum(parse_utc(str(r["timestamp"])) < cutoff for r in sg_rows),
        }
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
                    "n_used_before_registration": sum(parse_utc(str(r["timestamp"])) < cutoff for r in used),
                    "n_days": len(by_day),
                    "mean_clv": round(sum(vals) / len(vals), 4),
                    "ci95": [round(ci[0], 4), round(ci[1], 4)],
                    "pct_clv_positive": round(100.0 * sum(v > 0 for v in vals) / len(vals), 1),
                }
            )
        entry["decision"] = decide(n, ci)
        any_block = any_block or entry["decision"] == "block"
        res[sg] = entry
    return res, any_block


def evaluate_rows(rows: list[dict[str, Any]], b: int = B, seed: int = SEED) -> dict[str, Any]:
    """Apply the pre-registered rule to each market separately (pure function, used by the tests)."""
    out: dict[str, Any] = {
        "gate": GATE_ID,
        "preregistered_on": PREREGISTERED_ON,
        "seen_data_cutoff": SEEN_DATA_CUTOFF,
        "rule": (
            "per market (totals, moneyline) and block: block a subgroup if the 95% game-day bootstrap CI upper bound "
            "of mean E-01 CLV < 0 at a pre-registered look (n = 30/60/120); n < 30 stays open"
        ),
        "bootstrap": {"B": b, "seed": seed, "alpha": ALPHA, "cluster": "ET game day of commence_time"},
        "markets": {},
    }
    for market in MARKETS:
        m_rows = [r for r in rows if gate_market(r) == market]
        graded = [r for r in m_rows if r.get("clv_points") is not None]
        m_out: dict[str, Any] = {
            "n_population": len(m_rows),
            "n_graded": len(graded),
            "n_pending": len(m_rows) - len(graded),
            "blocks": {},
        }
        bad = [r["id"] for r in graded if _bad_method(r)]
        if bad:
            m_out["status"] = "FAIL_PRECONDITIONS"
            m_out["bad_row_ids"] = bad
            out["markets"][market] = m_out
            continue
        if market == "totals":
            blocks = {
                "points": ([r for r in graded if str(r["sport"]).upper() != "NHL"], "pts"),
                "nhl_goals": ([r for r in graded if str(r["sport"]).upper() == "NHL"], "goals"),
            }
        else:
            blocks = {"pp": (graded, "pp")}
        any_block = False
        for name, (b_rows, unit) in blocks.items():
            res_b, blk = _evaluate_block(b_rows, unit, b, seed)
            m_out["blocks"][name] = res_b
            any_block = any_block or blk
        decided = [e["decision"] for blk in m_out["blocks"].values() for e in blk.values() if isinstance(e, dict)]
        m_out["status"] = (
            "BLOCK"
            if any_block
            else ("insufficient_sample" if all(d == "insufficient_sample" for d in decided) else "KEEP")
        )
        out["markets"][market] = m_out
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
