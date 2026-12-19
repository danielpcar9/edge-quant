"""
Audit moneyline home/away flips (read-only).

Applies the same rule as the ingest guard (``ingestors/moneyline_guard.py``) to every book quote vs the
consensus as of the same timestamp and reports flipped rows by (sport, book), split before/after ``--since``.

Sources:
  * ``--history-url`` (default: the public ``/data/history.json`` of the production Worker): what the UI
    and every reader see. After the fix it must show 0 flipped rows (flagged rows are not exported).
  * ``--db PATH``: a local copy of the production SQLite (e.g. restored from KV); audits the raw table and
    reports rows by ``source`` / ``quality_flag``, so "0 new BetMGM NHL flipped rows" can be checked on rows
    written by the new ingest (``source = 'an_pregame'``) with ``quality_flag IS NULL``.

Examples:
  python -m scripts.audit_moneyline_flips --since 2026-12-19T12:00:00+00:00
  python -m scripts.audit_moneyline_flips --db data/sports_mvp.db --since 2026-12-19T12:00:00+00:00
Exit code 1 when a flipped clean row at or after ``--since`` exists (usable as a post-deploy gate).
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
import json
import sqlite3
import sys
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Iterable

from ingestors.moneyline_guard import classify_moneyline_flip, home_novig_prob_pct, reference_home_prob

DEFAULT_HISTORY_URL = "https://edge-quant.eldanypalomo.workers.dev/data/history.json"


def _p(ts: str) -> datetime:
    dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def audit_rows(rows: Iterable[dict[str, Any]], max_ref_age_hours: float = 6.0) -> list[dict[str, Any]]:
    """rows: dicts with game_id, sport, timestamp, bookmaker, home_odds, away_odds (+ optional extras)."""
    by_game: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_game.setdefault(str(r["game_id"]), []).append(r)
    out: list[dict[str, Any]] = []
    for gid, grows in by_game.items():
        grows.sort(key=lambda r: _p(r["timestamp"]))
        series: dict[str, list[tuple[datetime, float]]] = {}
        for r in grows:
            p = home_novig_prob_pct(r["home_odds"], r["away_odds"])
            if p is not None:
                series.setdefault(str(r["bookmaker"]), []).append((_p(r["timestamp"]), p))

        keys = {b: [dt for dt, _ in pts] for b, pts in series.items()}

        def _asof(book: str, at: datetime) -> float | None:
            i = bisect_right(keys.get(book, []), at) - 1
            if i < 0:
                return None
            dt, p = series[book][i]
            return None if (at - dt).total_seconds() > max_ref_age_hours * 3600.0 else p

        for r in grows:
            book = str(r["bookmaker"])
            p_book = home_novig_prob_pct(r["home_odds"], r["away_odds"])
            if p_book is None:
                continue
            at = _p(r["timestamp"])
            snap = {b: v for b in series if b != book and (v := _asof(b, at)) is not None}
            snap[book] = p_book
            p_ref, src = reference_home_prob(book, snap)
            reason, delta, mirror = classify_moneyline_flip(p_book, p_ref)
            if reason:
                out.append({**r, "reason": reason, "ref_source": src, "delta_pp": delta, "mirror_pp": mirror})
    return out


def _rows_from_history(url: str) -> list[dict[str, Any]]:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; oddslock-audit/1.0)"})
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 (fixed https URL by default)
        hist = json.load(resp)
    rows = []
    for key, v in hist.items():
        if not key.startswith("moneyline:"):
            continue
        g = v["game"]
        for book, snaps in (v.get("by_bookmaker") or {}).items():
            for s in snaps:
                rows.append(
                    {
                        "game_id": g["game_id"],
                        "sport": g["sport"],
                        "commence_time": g["commence_time"],
                        "timestamp": s["timestamp"],
                        "bookmaker": book,
                        "home_odds": s["home_odds"],
                        "away_odds": s["away_odds"],
                        "source": None,
                        "quality_flag": None,
                    }
                )
    return rows


def _rows_from_db(path: str) -> list[dict[str, Any]]:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    cols = {r[1] for r in conn.execute("PRAGMA table_info(moneyline_odds)")}
    extra = ", m.source, m.quality_flag" if {"source", "quality_flag"} <= cols else ", NULL AS source, NULL AS quality_flag"
    rows = [
        dict(r)
        for r in conn.execute(
            f"""
            SELECT m.game_id, g.sport, g.commence_time, m.timestamp, m.bookmaker, m.home_odds, m.away_odds{extra}
            FROM moneyline_odds m JOIN games g USING (game_id)
            WHERE m.home_odds IS NOT NULL AND m.away_odds IS NOT NULL
            """
        )
    ]
    conn.close()
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--history-url", default=DEFAULT_HISTORY_URL)
    ap.add_argument("--db", default=None)
    ap.add_argument("--since", default=None, help="ISO timestamp; rows at/after it count as 'new'")
    args = ap.parse_args(argv)

    rows = _rows_from_db(args.db) if args.db else _rows_from_history(args.history_url)
    since = _p(args.since) if args.since else None
    # Clean rows only (what readers see); flagged legacy rows are reported separately.
    clean = [r for r in rows if r.get("quality_flag") is None]
    flips = audit_rows(clean)
    pre_tip = [f for f in flips if _p(f["timestamp"]) <= _p(f["commence_time"])]
    new = [f for f in flips if since is not None and _p(f["timestamp"]) >= since]

    print(f"rows={len(rows)} clean={len(clean)} flagged={len(rows) - len(clean)} flipped_clean={len(flips)}")
    print("flipped clean rows by (sport, book, pre_tip):")
    for (sp, bk, pt), n in sorted(Counter((f["sport"], f["bookmaker"], _p(f["timestamp"]) <= _p(f["commence_time"])) for f in flips).items()):
        print(f"  {sp:4s} {bk:11s} {'pre-tip ' if pt else 'post-tip'} {n}")
    print(f"flipped clean pre-tip rows: {len(pre_tip)} in {len({f['game_id'] for f in pre_tip})} games")
    if args.db:
        flagged = Counter((r["sport"], r["bookmaker"], r["quality_flag"]) for r in rows if r.get("quality_flag"))
        print("flagged (excluded) rows by (sport, book, flag):", dict(flagged))
    if since is not None:
        new_mgm_nhl = [f for f in new if f["sport"] == "NHL" and f["bookmaker"] == "betmgm"]
        print(f"new flipped clean rows since {since.isoformat()}: {len(new)} (BetMGM NHL: {len(new_mgm_nhl)})")
        for f in new[:20]:
            print(f"  {f['game_id']} {f['timestamp']} {f['bookmaker']} {f['home_odds']}/{f['away_odds']} {f['reason']} d={f['delta_pp']:.2f} m={f['mirror_pp']:.2f}")
        return 1 if new else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
