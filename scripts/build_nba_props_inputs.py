"""
Games, real tip-off times and box scores of the NBA props pilot, from ESPN (free, no key).

Reads captures/ of the private folder only to know which PropLine id is each game, and writes games.json and
boxscores.json next to it, for scripts/eval_nba_props_pilot.py. The folder must be outside this public repo.

Usage:
    .venv/bin/python scripts/build_nba_props_inputs.py --data /private/props --from 2027-01-01 --to 2027-01-10
"""

from __future__ import annotations

import argparse
import gzip
import json
import urllib.request
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/"
ET = ZoneInfo("America/New_York")
STATS = ("PTS", "REB", "AST")

GameKey = tuple[str, str]  # (ET day, home team nickname)


def fetch(path: str) -> Any:
    request = urllib.request.Request(ESPN + path, headers={"User-Agent": "python-client"})
    with urllib.request.urlopen(request, timeout=30) as r:
        return json.loads(r.read())


def _key(home_team: str, start: str) -> GameKey:
    day = datetime.fromisoformat(start.replace("Z", "+00:00")).astimezone(ET).date().isoformat()
    return day, home_team.split()[-1].lower()  # "LA Clippers" and "Los Angeles Clippers"; nicknames are unique


def captured_games(root: Path) -> dict[GameKey, str]:
    """(day, home team) -> PropLine id, the surviving one when the source merged two."""
    ids: dict[str, GameKey] = {}
    merged: set[str] = set()
    for path in sorted((root / "captures").rglob("*.json*")):
        raw = path.read_bytes()
        data = json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)["data"]
        ids[data["id"]] = _key(data["home_team"], data["commence_time"])
        merged.update(data.get("merged_from_event_ids") or ())
    return {key: event_id for event_id, key in ids.items() if event_id not in merged}


def _status(event: dict[str, Any]) -> str:
    kind = event["status"]["type"]
    if kind["completed"]:
        return "final"
    return "postponed" if kind["name"] in ("STATUS_POSTPONED", "STATUS_CANCELED") else "scheduled"


def _box_score(summary: dict[str, Any]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for team in summary["boxscore"]["players"]:
        table = team["statistics"][0]
        for row in table["athletes"]:
            stats = dict(zip(table["names"], row["stats"]))
            minutes = stats.get("MIN", "0")
            played = minutes.isdigit() and int(minutes) > 0
            out[row["athlete"]["displayName"]] = {
                "min": int(minutes) if played else 0, **{s: int(stats[s]) if played else 0 for s in STATS},
            }
    return out


def build(root: Path, first: date, last: date, get: Callable[[str], Any] = fetch) -> dict[str, int]:
    if root.resolve().is_relative_to(ROOT):
        raise ValueError("the data folder must be outside this public repo")
    captured = captured_games(root)
    games: list[dict[str, Any]] = []
    boxes: dict[str, Any] = {}
    for n in range((last - first).days + 1):
        for event in get(f"scoreboard?dates={first + timedelta(days=n):%Y%m%d}")["events"]:
            home = next(c for c in event["competitions"][0]["competitors"] if c["homeAway"] == "home")
            event_id = captured.pop(_key(home["team"]["displayName"], event["date"]), f"espn:{event['id']}")
            game = {"event_id": event_id, "commence_time": event["date"], "status": _status(event)}
            if game["status"] == "final":
                summary = get(f"summary?event={event['id']}")
                game["tipoff"] = min((p["wallclock"] for p in summary.get("plays", []) if p.get("wallclock")), default=None)
                boxes[event_id] = _box_score(summary)
            games.append(game)
    if captured:
        raise ValueError(f"captured games that ESPN does not list between {first} and {last}: {sorted(captured.values())}")
    (root / "games.json").write_text(json.dumps(games, indent=1) + "\n", encoding="utf-8")
    (root / "boxscores.json").write_text(json.dumps(boxes, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return {"games": len(games), "final": len(boxes)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--from", dest="first", type=date.fromisoformat, required=True, help="first ET day of the window")
    ap.add_argument("--to", dest="last", type=date.fromisoformat, required=True, help="last ET day")
    args = ap.parse_args(argv)
    print(json.dumps(build(args.data, args.first, args.last)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
