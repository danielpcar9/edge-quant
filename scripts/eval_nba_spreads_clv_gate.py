"""
Pre-registered forward gate: do the NBA full-game spreads of the current model beat the close?

The rule is fixed in validation/nba_spreads_clv_gate.md. This script only applies it; it never changes emission,
weights, thresholds, guards, priors, sigma or the targets shown in the app.

Input: the public `clv.json` export (its `recent_signals` lists every audited first signal, no KV access needed).
Population: NBA, market = 'spreads', model_version = MODEL_VERSION, emitted at or after REGISTERED_AT, regular season,
with the model behind the pick (the 2/3 market-only signals belong to gate M-03), no quality flag.
Metric: mean E-01 CLV in points, day-clustered t interval at 1 - 0.05/3. Looks at 60 / 120 / 200 signals, each on the
first n by tipoff. Two questions, and the first answer to each one stands:
  - beats_close:  YES if the lower bound > 0, NO if the upper bound < 0;
  - reaches_target (+0.70 pts): YES if the lower bound >= 0.70, NO if the upper bound < 0.70.

Usage:
    curl -s https://edge-quant.eldanypalomo.workers.dev/data/clv.json -o /tmp/clv.json
    .venv/bin/python scripts/eval_nba_spreads_clv_gate.py --clv /tmp/clv.json [--out validation/nba_spreads_clv_gate_results.json]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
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
from scripts.eval_nba_props_pilot import t_quantile  # noqa: E402
from validation.clv_tracker import CLV_METHOD_LINE, CLV_METHOD_LINE_RAW  # noqa: E402

GATE_ID = "NBA-SPREADS-CLV"
REGISTERED_AT = "2026-12-30T00:00:00+00:00"
MODEL_VERSION = "v1_cloud_ridge_live_anchor|inj:v6_official_pdf_single_040"  # frozen: a new version needs its own gate
SEASON_LAST_DAY = "2027-04-11"  # last regular-season day (ET), ESPN calendar
SEASON_CLOSE_AT = "2027-04-14T00:00:00+00:00"  # from here on the season's last signals are graded
LOOKS = (60, 120, 200)
MIN_DAYS = 15
ALPHA = 0.05 / len(LOOKS)
TARGET_PTS = 0.70  # nba_avg_clv_target when registered
VALID_METHODS = frozenset({CLV_METHOD_LINE, CLV_METHOD_LINE_RAW})
ET = ZoneInfo("America/New_York")


def game_day_et(commence_time: str) -> str:
    return parse_utc(str(commence_time)).astimezone(ET).date().isoformat()


def is_market_only(r: dict[str, Any]) -> bool:
    """2/3 with RLM + Sharp and without the model: the population of gate M-03."""
    return int(r["tier"]) == 2 and bool(r["rlm_detected"]) and bool(r["sharp_money_detected"])


def select_population(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[int]]:
    """(rows that count, ids left out only because of their quality flag), in tipoff order."""
    registered = parse_utc(REGISTERED_AT)
    kept: list[dict[str, Any]] = []
    flagged: list[int] = []
    for r in sorted(rows, key=lambda x: (parse_utc(str(x["commence_time"])), int(x["id"]))):
        emitted = parse_utc(str(r["timestamp"]))
        if (
            r["sport"] != "NBA"
            or r["market"] != "spreads"
            or r.get("model_version") != MODEL_VERSION
            or not registered <= emitted < parse_utc(str(r["commence_time"]))
            or game_day_et(r["commence_time"]) > SEASON_LAST_DAY
            or is_market_only(r)
        ):
            continue
        if r.get("quality_flag"):
            flagged.append(int(r["id"]))
        else:
            kept.append(r)
    return kept, flagged


def clustered_mean_ci(rows: list[dict[str, Any]]) -> tuple[float, float, float, int]:
    """(mean CLV, lower, upper, game days): day-clustered standard error, t interval with days - 1 df."""
    vals = [float(r["clv_points"]) for r in rows]
    n, mean = len(vals), sum(vals) / len(vals)
    resid: dict[str, float] = defaultdict(float)
    for r, v in zip(rows, vals):
        resid[game_day_et(r["commence_time"])] += v - mean
    g = len(resid)
    half = t_quantile(1.0 - ALPHA / 2.0, g - 1) * math.sqrt(g / (g - 1) * sum(x * x for x in resid.values())) / n
    return mean, mean - half, mean + half, g


def _answers(lo: float, hi: float) -> dict[str, str]:
    return {
        "beats_close": "YES" if lo > 0.0 else "NO" if hi < 0.0 else "OPEN",
        "reaches_target": "YES" if lo >= TARGET_PTS else "NO" if hi < TARGET_PTS else "OPEN",
    }


def _informative(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Reported next to each look; nothing here decides."""

    def record(sub: list[dict[str, Any]]) -> dict[str, Any]:
        priced = [r for r in sub if r["outcome"] in ("win", "loss") and not r.get("odds_missing")]
        risked = sum(float(r["stake_units"]) for r in priced)
        clv = [float(r["clv_points"]) for r in sub]
        return {
            "n": len(sub),
            "mean_clv": round(sum(clv) / len(clv), 3) if clv else None,
            "wins": sum(r["outcome"] == "win" for r in sub),
            "losses": sum(r["outcome"] == "loss" for r in sub),
            "roi_pct": round(100.0 * sum(float(r["profit_units"]) for r in priced) / risked, 1) if risked else None,
        }

    vals = [float(r["clv_points"]) for r in rows]
    without_top = sorted(vals, key=abs)[:-1]
    fair_only = [r for r in rows if not r["rlm_detected"] and not r["sharp_money_detected"]]
    return {
        "all": record(rows),
        "pct_clv_positive": round(100.0 * sum(v > 0 for v in vals) / len(vals), 1),
        "median_clv": round(statistics.median(vals), 3),
        "mean_clv_without_largest_move": round(sum(without_top) / len(without_top), 3),
        "model_only": record(fair_only),
        "model_plus_market": record([r for r in rows if r not in fair_only]),
    }


def evaluate_rows(all_rows: list[dict[str, Any]], as_of: datetime) -> dict[str, Any]:
    """Apply the pre-registered rule (pure function, used by the tests)."""
    rows, flagged = select_population(all_rows)
    season_over = as_of >= parse_utc(SEASON_CLOSE_AT)
    out: dict[str, Any] = {
        "gate": GATE_ID,
        "registered_at": REGISTERED_AT,
        "model_version": MODEL_VERSION,
        "ci_level": round(1.0 - ALPHA, 5),
        "n": len(rows),
        "excluded_quality_flag": flagged,
        "looks": [],
        "answers": {"beats_close": "OPEN", "reaches_target": "OPEN"},
    }
    bad = [r["id"] for r in rows if r.get("clv_method") not in VALID_METHODS or r.get("clv_points") is None]
    if bad or len({r["game_id"] for r in rows}) != len(rows):
        return {**out, "status": "FAIL_PRECONDITIONS", "bad_row_ids": bad}

    samples = [(str(n), rows[:n]) for n in LOOKS if len(rows) >= n]
    if season_over and LOOKS[0] < len(rows) < LOOKS[-1] and len(rows) not in LOOKS:
        samples.append(("season_end", rows))  # takes the place of the first look that was not reached
    for name, used in samples:
        if len({game_day_et(r["commence_time"]) for r in used}) < MIN_DAYS:
            break
        mean, lo, hi, days = clustered_mean_ci(used)
        found = _answers(lo, hi)
        for question, answer in found.items():
            if out["answers"][question] == "OPEN":
                out["answers"][question] = answer
        out["looks"].append(
            {
                "look": name,
                "n_used": len(used),
                "n_days": days,
                "mean_clv": round(mean, 4),
                "ci": [round(lo, 4), round(hi, 4)],
                **found,
                "informative_never_decides": _informative(used),
            }
        )
        if "OPEN" not in out["answers"].values():
            break

    if "OPEN" not in out["answers"].values():
        out["status"] = "ANSWERED"
    elif season_over or (out["looks"] and out["looks"][-1]["look"] == str(LOOKS[-1])):
        out["status"] = "CLOSED" if out["looks"] else "CLOSED_INSUFFICIENT_SAMPLE"
    else:
        out["status"] = "CONTINUE" if out["looks"] else "insufficient_sample"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clv", type=Path, required=True, help="fresh copy of the public /data/clv.json")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    now = datetime.now(timezone.utc)
    res = evaluate_rows(json.loads(args.clv.read_text(encoding="utf-8"))["recent_signals"], as_of=now)
    res["generated_at"] = now.isoformat()
    text = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
