"""Rebuild the Action Network NHL opener/closer cache used by the NHL OOS harnesses.

Writes `/tmp/oddslock_audit_cache/an_nhl_oos_lines_full.json` (the `AN_NHL_CACHE` read by
`scripts/eval_nhl_lambda_dispersion_oos.py`, `scripts/eval_nhl_special_teams_oos.py` and
`scripts/eval_calibration_walkforward.py`) with the same record layout as the NBA fetcher in
`scripts/eval_calibration_walkforward.py::_fetch_an_nba_date`: opener = AN book 30, closer = the first book of
`AN_BOOK_ID_MAP` (consensus first), parsed with the production G2 parsers (`_parse_an_spread`, `_parse_an_total`
with the NHL [5.0, 7.5] plausibility window, `_parse_an_moneyline`). Same public endpoint and client as the live
ingestor (`ingestors/odds_api.py`); one request per date, no API key.

Usage: .venv/bin/python scripts/fetch_an_nhl_oos_lines.py [--end YYYY-MM-DD]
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

from ingestors.odds_api import AN_BOOK_ID_MAP, _parse_an_moneyline, _parse_an_spread, _parse_an_total  # noqa: E402
from ingestors.team_names import normalize_team_name  # noqa: E402

CACHE_DIR = Path("/tmp/oddslock_audit_cache")
AN_NHL_CACHE = CACHE_DIR / "an_nhl_oos_lines_full.json"
AN_BOOK_IDS_QUERY = "15,30,68,69,71,75,123,79"
# Regular-season windows (MoneyPuck seasons 2024, 2025, 2026 = 2024-25, 2025-26, 2026-27)
SEASON_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2024-10-04", "2025-04-17"),
    ("2025-10-07", "2026-04-16"),
    ("2026-10-06", "2027-04-20"),
)


def _fetch_date(date_str: str) -> list[dict[str, Any]]:
    url = f"https://api.actionnetwork.com/web/v2/scoreboard/nhl?date={date_str}&bookIds={AN_BOOK_IDS_QUERY}"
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
            ht = normalize_team_name("NHL", str(t_map.get(g.get("home_team_id"), "")))
            at = normalize_team_name("NHL", str(t_map.get(g.get("away_team_id"), "")))
            box = g.get("boxscore") or {}
            hs, as_ = box.get("total_home_points"), box.get("total_away_points")
            if not ht or not at or hs is None or as_ is None:
                continue
            mkts = g.get("markets") or {}
            open_mkt = mkts.get("30")
            close_mkt, close_book = None, None
            for bid, bname in AN_BOOK_ID_MAP.items():
                if mkts.get(bid):
                    close_mkt, close_book = mkts[bid], bname
                    break
            if not close_mkt:
                continue
            o_sp = _parse_an_spread(open_mkt, period="event") if open_mkt else (None, None, None, None)
            c_sp = _parse_an_spread(close_mkt, period="event")
            o_tot = _parse_an_total(open_mkt, period="event", sport="NHL") if open_mkt else (None, None, None, None)
            c_tot = _parse_an_total(close_mkt, period="event", sport="NHL")
            o_ml = _parse_an_moneyline(open_mkt) if open_mkt else (None, None, None, None, None, None)
            c_ml = _parse_an_moneyline(close_mkt)
            out.append(
                {
                    "date": date_str,
                    "home_team": ht,
                    "away_team": at,
                    "home_score": int(hs),
                    "away_score": int(as_),
                    "book": close_book,
                    "sp_open": [o_sp[0], o_sp[1], o_sp[2], o_sp[3]],
                    "sp_close": [c_sp[0], c_sp[1], c_sp[2], c_sp[3]],
                    "tot_open": [o_tot[0], o_tot[1], o_tot[3]],
                    "tot_close": [c_tot[0], c_tot[1], c_tot[3]],
                    "ml_open": [o_ml[0], o_ml[1]],
                    "ml_close": [c_ml[0], c_ml[1]],
                }
            )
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
    AN_NHL_CACHE.write_text(json.dumps({"source": "action_network_v2_scoreboard", "n_dates": len(dates), "games": games}))
    print(f"wrote {AN_NHL_CACHE}: {len(games)} games over {len(dates)} dates")


if __name__ == "__main__":
    main()
