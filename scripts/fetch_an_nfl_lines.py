"""Fetch the Action Network NFL opener/closer cache (full game + first half) for the NFL threshold audit.

Writes `/tmp/oddslock_audit_cache/an_nfl_lines.json`, read by `scripts/eval_thresholds_oos.py`. Same public
endpoint and client as the live ingestor (`ingestors/odds_api.py`, `scoreboard/nfl?season=..&week=..`,
`periods=event,firsthalf`, curl_cffi chrome impersonation, no API key). Opener = AN book 30, closer = the first book
of `AN_BOOK_ID_MAP` (consensus first) with a valid pair, parsed with the production G2 parsers (`_parse_an_spread`,
`_parse_an_total` with the NFL 1H [10, 50] / full [20, 85] windows, `_parse_an_moneyline`). Real first-half and
final scores come from the AN boxscore. Regular season weeks 1-18; AN only carries book-30 openers from 2024.

Usage: .venv/bin/python scripts/fetch_an_nfl_lines.py
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from curl_cffi import requests as cffi_requests  # noqa: E402

from ingestors.odds_api import AN_BOOK_ID_MAP, _parse_an_moneyline, _parse_an_spread, _parse_an_total  # noqa: E402
from ingestors.team_names import normalize_team_name  # noqa: E402

CACHE_DIR = Path("/tmp/oddslock_audit_cache")
AN_NFL_CACHE = CACHE_DIR / "an_nfl_lines.json"
AN_BOOK_IDS_QUERY = "15,30,68,69,71,75,123,79"
SEASONS: tuple[int, ...] = (2023, 2024, 2025, 2026)


def _first_valid(mkts: dict[str, Any], parse: Any) -> Any:
    for bid in AN_BOOK_ID_MAP:
        if mkts.get(bid):
            v = parse(mkts[bid])
            if v[0] is not None:
                return v
    return None


def _fetch(sw: tuple[int, int]) -> list[dict[str, Any]]:
    season, week = sw
    url = f"https://api.actionnetwork.com/web/v2/scoreboard/nfl?season={season}&week={week}&bookIds={AN_BOOK_IDS_QUERY}&periods=event,firsthalf"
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
            ht = normalize_team_name("NFL", str(t_map.get(g.get("home_team_id"), "")))
            at = normalize_team_name("NFL", str(t_map.get(g.get("away_team_id"), "")))
            box = g.get("boxscore") or {}
            mkts = g.get("markets") or {}
            if not ht or not at or box.get("total_home_points") is None or not mkts:
                continue
            op = mkts.get("30") or {}
            rec: dict[str, Any] = {
                "season": season, "week": week, "start_time": g.get("start_time"), "home_team": ht, "away_team": at,
                "home_score": box.get("total_home_points"), "away_score": box.get("total_away_points"),
                "home_1h": box.get("total_home_firsthalf_points"), "away_1h": box.get("total_away_firsthalf_points"),
            }
            for key, per, kind in (("sp_1h", "firsthalf", "sp"), ("tot_1h", "firsthalf", "tot"), ("ml", "event", "ml"), ("sp", "event", "sp")):
                if kind == "sp":
                    parse = lambda m, p=per: _parse_an_spread(m, period=p)  # noqa: E731
                elif kind == "tot":
                    parse = lambda m, p=per: _parse_an_total(m, period=p, sport="NFL")  # noqa: E731
                else:
                    parse = lambda m: _parse_an_moneyline(m)  # noqa: E731
                o = parse(op) if op else None
                c = _first_valid(mkts, parse)
                rec[f"{key}_open"] = list(o)[:4] if o and o[0] is not None else None
                rec[f"{key}_close"] = list(c)[:4] if c else None
            out.append(rec)
        return out
    return []


def main() -> None:
    weeks = [(s, w) for s in SEASONS for w in range(1, 19)]
    games: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_fetch, weeks):
            games.extend(res)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    AN_NFL_CACHE.write_text(json.dumps({"source": "action_network_v2_scoreboard", "games": games}))
    for s in SEASONS:
        gs = [g for g in games if g["season"] == s]
        print(s, len(gs), {k: sum(1 for g in gs if g.get(k)) for k in ("sp_1h_open", "sp_1h_close", "tot_1h_open", "tot_1h_close", "ml_open", "ml_close")})
    print(f"wrote {AN_NFL_CACHE}")


if __name__ == "__main__":
    main()
