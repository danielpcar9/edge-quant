"""Fetch the Action Network NBA opener/closer cache (full game + first half) for the 1H OOS audit.

Writes `/tmp/oddslock_audit_cache/an_nba_1h_lines.json`, read by `scripts/eval_nba_1h_scale_sigma_oos.py`.
Same public endpoint and client as the live ingestor (`ingestors/odds_api.py`, `periods=event,firsthalf`,
curl_cffi chrome impersonation, no API key, one request per date). Opener = AN book 30, closer = the first book of
`AN_BOOK_ID_MAP` (consensus first) with a valid pair, parsed with the production G2 parsers (`_parse_an_total`
with the NBA 1H [65, 180] / full [140, 320] plausibility windows, `_parse_an_spread`). Real first-half and final
scores come from the AN boxscore.

Usage: .venv/bin/python scripts/fetch_an_nba_1h_lines.py [--end YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from curl_cffi import requests as cffi_requests  # noqa: E402

from ingestors.odds_api import AN_BOOK_ID_MAP, _parse_an_spread, _parse_an_total  # noqa: E402
from ingestors.team_names import normalize_team_name  # noqa: E402

CACHE_DIR = Path("/tmp/oddslock_audit_cache")
AN_NBA_1H_CACHE = CACHE_DIR / "an_nba_1h_lines.json"
AN_BOOK_IDS_QUERY = "15,30,68,69,71,75,123,79"
SEASON_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2024-10-22", "2025-04-13"),
    ("2025-10-21", "2026-04-12"),
    ("2026-10-20", "2027-04-11"),
)


def _first_valid(mkts: dict[str, Any], parse: Any) -> tuple[Any, str | None]:
    for bid, bname in AN_BOOK_ID_MAP.items():
        if mkts.get(bid):
            v = parse(mkts[bid])
            if v[0] is not None:
                return v, bname
    return None, None


def _fetch_date(date_str: str) -> list[dict[str, Any]]:
    url = f"https://api.actionnetwork.com/web/v2/scoreboard/nba?date={date_str}&bookIds={AN_BOOK_IDS_QUERY}&periods=event,firsthalf"
    for attempt in range(4):
        try:
            resp = cffi_requests.get(url, impersonate="chrome", timeout=15)
        except Exception:
            time.sleep(0.5 * (attempt + 1))
            continue
        if resp.status_code in (403, 429) or resp.status_code >= 500:
            time.sleep(1.0 * (attempt + 1))
            continue
        if resp.status_code != 200:
            return []
        out: list[dict[str, Any]] = []
        for g in resp.json().get("games") or []:
            if str(g.get("status", "")).lower() not in ("complete", "closed", "final"):
                continue
            t_map = {t.get("id"): t.get("full_name") or t.get("display_name") or t.get("abbr") for t in g.get("teams") or []}
            ht = normalize_team_name("NBA", str(t_map.get(g.get("home_team_id"), "")))
            at = normalize_team_name("NBA", str(t_map.get(g.get("away_team_id"), "")))
            box = g.get("boxscore") or {}
            if not ht or not at or box.get("total_home_points") is None:
                continue
            mkts = g.get("markets") or {}
            if not mkts:
                continue
            op = mkts.get("30") or {}
            tot_1h_c, book_1h = _first_valid(mkts, lambda m: _parse_an_total(m, period="firsthalf", sport="NBA"))
            tot_c, book = _first_valid(mkts, lambda m: _parse_an_total(m, period="event", sport="NBA"))
            sp_1h_c, _ = _first_valid(mkts, lambda m: _parse_an_spread(m, period="firsthalf"))
            o_1h = _parse_an_total(op, period="firsthalf", sport="NBA") if op else (None,) * 4
            o_tot = _parse_an_total(op, period="event", sport="NBA") if op else (None,) * 4
            o_sp_1h = _parse_an_spread(op, period="firsthalf") if op else (None,) * 4
            out.append({
                "date_an": date_str,
                "start_time": g.get("start_time"),
                "home_team": ht,
                "away_team": at,
                "home_score": box.get("total_home_points"),
                "away_score": box.get("total_away_points"),
                "home_1h": box.get("total_home_firsthalf_points"),
                "away_1h": box.get("total_away_firsthalf_points"),
                "book_close": book,
                "book_close_1h": book_1h,
                "tot_open": list(o_tot),
                "tot_close": list(tot_c) if tot_c else None,
                "tot_1h_open": list(o_1h),
                "tot_1h_close": list(tot_1h_c) if tot_1h_c else None,
                "sp_1h_open": list(o_sp_1h),
                "sp_1h_close": list(sp_1h_c) if sp_1h_c else None,
            })
        return out
    return []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--end", default=(date.today() - timedelta(days=1)).isoformat())
    args = ap.parse_args()
    end = date.fromisoformat(args.end)
    dates: list[str] = []
    for lo, hi in SEASON_WINDOWS:
        d, last = date.fromisoformat(lo), min(date.fromisoformat(hi), end)
        while d <= last:
            dates.append(d.strftime("%Y%m%d"))
            d += timedelta(days=1)
    games: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_fetch_date, dates):
            games.extend(res)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    AN_NBA_1H_CACHE.write_text(json.dumps({"source": "action_network_v2_scoreboard", "n_dates": len(dates), "games": games}))
    n1h = sum(1 for g in games if g["tot_1h_close"])
    print(f"wrote {AN_NBA_1H_CACHE}: {len(games)} games, {n1h} with a 1H closing total, end {end}")


if __name__ == "__main__":
    main()
