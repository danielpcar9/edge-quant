"""
Forward (live) comparison of the two NBA injury sources: official NBA Injury Report PDF (`nba_pdf`) vs ESPN (`espn`).

Why forward: every historical NBA injury backtest (scripts/eval_nba_injury_oos.py, eval_nba_official_pdf_oos.py)
uses the archive of official PDFs, and ESPN's injury feed is not archived, so the incremental value of the PDF over
ESPN can only be measured from data production collects from now on:

  - `nba_injury_team_log`: append-on-change capped team impact per (game, team, source), pre-tipoff only
    (ingestors/injuries.py:_log_nba_injury_team_impacts; ESPN covers every team, the PDF its submitted teams).
  - `model_predictions_log` (market 'spreads'): latest pre-tipoff production fair line + the injury impacts it used
    (`raw_inputs_json`: raw_fair_spread, home_injury_impact, away_injury_impact).
  - `odds_snapshots` (market 'spreads'): entry and closing home lines (book priority pinnacle > circa > consensus >
    draftkings > fanduel, then any book), as in production.

Per game, the injury-free fair spread is `base = raw_fair_spread + (a_used - h_used)` (calculate_nba_fair_line:
fair_home_spread = -(... + a_inj - h_inj)), and the fair spread under source s at time T is
`base - (min(a_s(T), cap) - min(h_s(T), cap))`, with a_s(T)/h_s(T) the latest logged impacts at or before T.
Both sources share the same base, so the paired PDF - ESPN difference isolates the injury source.

Metrics (pdf minus espn, paired game-day block bootstrap, B = 4,000, seed 7):
  - spread MAE vs the closing line, with each source's state at tipoff ("close") and at the entry time ("entry");
  - spread CLV at entry: lean when |fair_s(entry) - line(entry)| >= settings.nba_edge_threshold; home CLV =
    line(entry) - close, away CLV = close - line(entry). Entry = the first time both sources have a logged state for
    both teams and a line exists (closest to the opener without lookahead).
Thresholds, guards, priors and sigma are untouched (read-only audit). Fewer than MIN_GAMES comparable games ->
status "insufficient_sample". Usage:

    .venv/bin/python scripts/eval_nba_injury_source_forward.py --db data/sports_mvp.db [--since 2026-12-08]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.settings import settings  # noqa: E402
from db.database import db_session  # noqa: E402
from engine.fair_line import MAX_NBA_INJURY_CAP  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nba_injury_source_forward_results.json"
SOURCES = ("nba_pdf", "espn")
BOOK_PRIORITY = ("pinnacle", "circa", "consensus", "draftkings", "fanduel")
MIN_GAMES = 30
DISAGREE_PTS = 0.25
ET = ZoneInfo("America/New_York")


def _ts(raw: Any) -> datetime | None:
    if raw is None:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _cap(x: float) -> float:
    return min(max(0.0, float(x)), MAX_NBA_INJURY_CAP)


def _line_at(snaps: list[dict[str, Any]], t: datetime) -> float | None:
    """Home spread line from the highest-priority book's latest valid snapshot at or before t."""
    valid = [s for s in snaps if s["ts"] is not None and s["ts"] <= t and s["home_line"] is not None]
    if not valid:
        return None
    for book in BOOK_PRIORITY:
        rows = [s for s in valid if str(s["bookmaker"]).lower() == book]
        if rows:
            return float(max(rows, key=lambda s: s["ts"])["home_line"])
    return float(max(valid, key=lambda s: s["ts"])["home_line"])


def _impact_at(log: list[dict[str, Any]], t: datetime) -> float | None:
    rows = [r for r in log if r["ts"] is not None and r["ts"] <= t]
    return float(max(rows, key=lambda r: (r["ts"], r["id"]))["impact_points"]) if rows else None


def load_games(db_path: Path | None, since: str | None = None, now: datetime | None = None) -> list[dict[str, Any]]:
    """Comparable completed NBA games with both sources logged pre-tipoff, a production base fair line and lines."""
    ref_now = now or datetime.now(timezone.utc)
    with db_session(db_path=db_path, read_only=True) as conn:
        games = conn.execute(
            """
            SELECT g.game_id, g.home_team, g.away_team, g.commence_time, m.raw_inputs_json
            FROM games g JOIN model_predictions_log m ON m.game_id = g.game_id AND m.market = 'spreads'
            WHERE g.sport = 'NBA' AND m.raw_inputs_json IS NOT NULL
            ORDER BY g.commence_time
            """
        ).fetchall()
        out: list[dict[str, Any]] = []
        for g in games:
            tip = _ts(g["commence_time"])
            if tip is None or tip > ref_now:
                continue
            if since and tip.astimezone(ET).date().isoformat() < since:
                continue
            try:
                raw = json.loads(g["raw_inputs_json"])
                base = float(raw["raw_fair_spread"]) + (
                    _cap(raw.get("away_injury_impact") or 0.0) - _cap(raw.get("home_injury_impact") or 0.0)
                )
            except (TypeError, ValueError, KeyError):
                continue
            logs: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
            for r in conn.execute(
                "SELECT id, team, source, captured_at, impact_points FROM nba_injury_team_log WHERE game_id = ?",
                (g["game_id"],),
            ).fetchall():
                logs[(str(r["team"]), str(r["source"]))].append(
                    {"id": int(r["id"]), "ts": _ts(r["captured_at"]), "impact_points": float(r["impact_points"])}
                )
            snaps = [
                {"ts": _ts(r["timestamp"]), "bookmaker": r["bookmaker"], "home_line": r["home_line"]}
                for r in conn.execute(
                    "SELECT timestamp, bookmaker, home_line FROM odds_snapshots WHERE game_id = ? AND market = 'spreads'",
                    (g["game_id"],),
                ).fetchall()
            ]
            out.append(
                {"game_id": g["game_id"], "home": g["home_team"], "away": g["away_team"], "tip": tip,
                 "day": tip.astimezone(ET).date().isoformat(), "base": base, "logs": logs, "snaps": snaps}
            )
    return out


def _fair(g: dict[str, Any], source: str, t: datetime) -> float | None:
    h = _impact_at(g["logs"].get((g["home"], source), []), t)
    a = _impact_at(g["logs"].get((g["away"], source), []), t)
    if h is None or a is None:
        return None
    return round(g["base"] - (_cap(a) - _cap(h)), 2)


def _entry_time(g: dict[str, Any]) -> datetime | None:
    firsts = []
    for src in SOURCES:
        for tm in (g["home"], g["away"]):
            rows = [r["ts"] for r in g["logs"].get((tm, src), []) if r["ts"] is not None and r["ts"] < g["tip"]]
            if not rows:
                return None
            firsts.append(min(rows))
    snap_ts = [s["ts"] for s in g["snaps"] if s["ts"] is not None and s["home_line"] is not None and s["ts"] < g["tip"]]
    if not snap_ts:
        return None
    t = max(max(firsts), min(snap_ts))
    return t if t < g["tip"] else None


def _block_ci(blocks: list[str], diffs: np.ndarray, n_boot: int = 4000, seed: int = 7) -> tuple[float, float, float]:
    by: dict[str, list[int]] = defaultdict(list)
    for i, b in enumerate(blocks):
        by[b].append(i)
    keys = sorted(by)
    sums = np.array([float(np.sum(diffs[by[k]])) for k in keys])
    cnts = np.array([len(by[k]) for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = sums[ix].sum(axis=1) / cnts[ix].sum(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(float(np.mean(diffs)), 4), round(float(lo), 4), round(float(hi), 4)


def _clv_delta(picks: dict[str, list[tuple[str, float]]], n_boot: int = 4000, seed: int = 7) -> dict[str, Any]:
    c, b = picks["nba_pdf"], picks["espn"]
    out: dict[str, Any] = {
        "n_pdf": len(c), "n_espn": len(b),
        "mean_clv_pdf": round(float(np.mean([v for _, v in c])), 4) if c else None,
        "mean_clv_espn": round(float(np.mean([v for _, v in b])), 4) if b else None,
    }
    if len(c) < 10 or len(b) < 10:
        out["note"] = "n/a (fewer than 10 leans per source)"
        return out
    keys = sorted({k for k, _ in c} | {k for k, _ in b})
    idx = {k: i for i, k in enumerate(keys)}

    def _sums(rows: list[tuple[str, float]]) -> tuple[np.ndarray, np.ndarray]:
        s_, n_ = np.zeros(len(keys)), np.zeros(len(keys))
        for k, v in rows:
            s_[idx[k]] += v
            n_[idx[k]] += 1
        return s_, n_

    cs, cn = _sums(c)
    bs, bn = _sums(b)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = cs[ix].sum(1) / np.maximum(1, cn[ix].sum(1)) - bs[ix].sum(1) / np.maximum(1, bn[ix].sum(1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    out.update(delta=round(float(out["mean_clv_pdf"] - out["mean_clv_espn"]), 4),
               ci_95=[round(float(lo), 4), round(float(hi), 4)], significant=bool(lo > 0 or hi < 0))
    return out


def evaluate(games: list[dict[str, Any]], edge_threshold: float | None = None) -> dict[str, Any]:
    thr = float(settings.nba_edge_threshold if edge_threshold is None else edge_threshold)
    rows: list[dict[str, Any]] = []
    for g in games:
        close = _line_at(g["snaps"], g["tip"])
        t_entry = _entry_time(g)
        if close is None or t_entry is None:
            continue
        entry_line = _line_at(g["snaps"], t_entry)
        fc = {s: _fair(g, s, g["tip"]) for s in SOURCES}
        fe = {s: _fair(g, s, t_entry) for s in SOURCES}
        if entry_line is None or any(v is None for v in list(fc.values()) + list(fe.values())):
            continue
        rows.append({"game_id": g["game_id"], "day": g["day"], "close": close, "entry_line": entry_line,
                     "entry_time": t_entry.isoformat(), "fair_close": fc, "fair_entry": fe})

    out: dict[str, Any] = {
        "n_games": len(rows),
        "first_day": rows[0]["day"] if rows else None,
        "last_day": rows[-1]["day"] if rows else None,
        "n_game_days": len({r["day"] for r in rows}),
        "edge_threshold": thr,
        "status": "ok" if len(rows) >= MIN_GAMES else "insufficient_sample",
        "min_games": MIN_GAMES,
    }
    if not rows:
        return out
    blocks = [r["day"] for r in rows]
    for when, key in (("close_state", "fair_close"), ("entry_state", "fair_entry")):
        e_pdf = np.array([abs(r[key]["nba_pdf"] - r["close"]) for r in rows])
        e_espn = np.array([abs(r[key]["espn"] - r["close"]) for r in rows])
        d, lo, hi = _block_ci(blocks, e_pdf - e_espn)
        disagree = [abs(r[key]["nba_pdf"] - r[key]["espn"]) >= DISAGREE_PTS for r in rows]
        sub = np.array(disagree)
        block_sub = [b for b, m in zip(blocks, disagree) if m]
        sub_res = _block_ci(block_sub, (e_pdf - e_espn)[sub]) if sub.sum() >= 2 else None
        out[f"spread_mae_vs_close_{when}"] = {
            "pdf": round(float(e_pdf.mean()), 4), "espn": round(float(e_espn.mean()), 4),
            "delta_pdf_minus_espn": d, "ci_95": [lo, hi], "significant": bool(hi < 0 or lo > 0),
            "n_disagree": int(sub.sum()),
            "disagree_delta": None if sub_res is None else {"delta": sub_res[0], "ci_95": [sub_res[1], sub_res[2]]},
        }
    picks: dict[str, list[tuple[str, float]]] = {s: [] for s in SOURCES}
    for r in rows:
        for s in SOURCES:
            f, line = r["fair_entry"][s], r["entry_line"]
            if abs(f - line) < thr:
                continue
            picks[s].append((r["day"], (line - r["close"]) if f < line else (r["close"] - line)))
    out["spread_clv_at_entry"] = _clv_delta(picks)
    return out


def run(
    db_path: Path | None = None, since: str | None = None, out_path: Path | None = OUT_JSON, now: datetime | None = None
) -> dict[str, Any]:
    res = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "description": "Forward NBA injury source comparison: official NBA PDF vs ESPN (pdf minus espn; negative MAE / positive CLV favour the PDF)",
        "since": since,
        **evaluate(load_games(db_path, since, now)),
    }
    if out_path is not None:
        Path(out_path).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", type=Path, default=None, help="SQLite DB (default: settings.db_path)")
    ap.add_argument("--since", default=None, help="first ET game day to include (YYYY-MM-DD)")
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    args = ap.parse_args()
    print(json.dumps(run(args.db, args.since, args.out), indent=2))
