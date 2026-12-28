"""
Descriptive context of every entry of the NBA props pilot, from what was known when the entry was taken.

Metadata only (§12 of validation/nba_props_pilot_gate.md): it never decides, filters or prices anything. It writes
context.json in the private folder, one row per entry and without prices or value; the evaluation only uses it to
split each look into descriptive groups. Run it after scripts/build_nba_props_inputs.py, with the same folder.

Sources, all free: finished games of the season (ESPN box scores) for rest, opponent, starters and minutes, and the
official NBA injury report, whose dated versions stay published. A game counts only if it had finished before the
entry, and a report only if it is not later than the entry.

Usage:
    .venv/bin/python scripts/build_nba_props_context.py --data /private/props
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ingestors import injuries  # noqa: E402
from ingestors.nba_injury_pdf import NbaOfficialInjuryReport, fetch_latest_nba_injury_pdf_before  # noqa: E402
from ingestors.team_names import NBA_ABBR_TO_FULL, normalize_team_name  # noqa: E402
from scripts import build_nba_props_inputs as inputs  # noqa: E402
from scripts import eval_nba_props_pilot as pilot  # noqa: E402

MIN_STARTS = 5
MIN_START_SHARE = 0.5  # of the games the player played with the team this season
LAST_GAMES = 5
UNKNOWN_END = timedelta(hours=4)  # after the listed start, when ESPN has no play times
PUBLISHING_LAG = timedelta(minutes=1)  # the file appears a few seconds after the time it carries
REPORT_STEPS = 80  # quarter hours to look back for the latest report
REPORT_BUDGET_S = 120.0
SOURCES = {
    "games": "ESPN box scores, regular season to date, only games finished before the entry",
    "opponent_allowed": "ESPN box scores: what the rivals' players got per game; rank 1 = allows the most",
    "injury_report": "official NBA injury report, latest version not later than the entry",
}

_normalize_player_key = lru_cache(maxsize=None)(injuries._normalize_player_key)
Line = dict[str, Any]  # {"min", "starter", "PTS", "REB", "AST"}


@dataclass(frozen=True)
class SeasonGame:
    day: date  # ET
    finished_at: datetime
    teams: dict[str, dict[str, Line]]  # team -> player -> line


# --- sources ----------------------------------------------------------------------------------------------------


def _parse_game(event: dict[str, Any], summary: dict[str, Any]) -> SeasonGame:
    start = datetime.fromisoformat(event["date"].replace("Z", "+00:00"))
    plays = [p["wallclock"] for p in summary.get("plays", []) if p.get("wallclock")]
    end = datetime.fromisoformat(max(plays).replace("Z", "+00:00")) if plays else start + UNKNOWN_END
    lines = inputs._box_score(summary)
    return SeasonGame(day=start.astimezone(inputs.ET).date(), finished_at=end, teams={
        normalize_team_name("NBA", team["team"]["displayName"]): {
            (name := row["athlete"]["displayName"]): {**lines[name], "starter": bool(row.get("starter"))}
            for row in team["statistics"][0]["athletes"]
        }
        for team in summary["boxscore"]["players"]
    })


def _is_nba_game(event: dict[str, Any]) -> bool:
    teams = [normalize_team_name("NBA", c["team"]["displayName"]) for c in event["competitions"][0]["competitors"]]
    return event["season"]["type"] != 1 and set(teams) <= set(NBA_ABBR_TO_FULL.values())  # no preseason or All-Star


def season_games(root: Path, first: date, last: date, get: Callable[[str], Any] = inputs.fetch) -> list[SeasonGame]:
    """Every finished game from `first` to `last`; season_games.json keeps the days that are already complete."""
    path = root / "season_games.json"
    cache: dict[str, list[Any]] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    out: list[SeasonGame] = []
    try:
        for n in range((last - first).days + 1):
            day = first + timedelta(days=n)
            if (saved := cache.get(day.isoformat())) is not None:
                out += [SeasonGame(date.fromisoformat(d), datetime.fromisoformat(end), teams) for d, end, teams in saved]
                continue
            events = [e for e in get(f"scoreboard?dates={day:%Y%m%d}")["events"] if _is_nba_game(e)]
            finals = [e for e in events if inputs._status(e) == "final"]
            with ThreadPoolExecutor(4) as pool:
                summaries = pool.map(lambda e: get(f"summary?event={e['id']}"), finals)
                games = [_parse_game(e, s) for e, s in zip(finals, summaries)]
            out += games
            if events and all(inputs._status(e) != "scheduled" for e in events):
                cache[day.isoformat()] = [[g.day.isoformat(), g.finished_at.isoformat(), g.teams] for g in games]
    finally:
        path.write_text(json.dumps(cache, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


class InjuryReports:
    """Latest official report at a time. Each file is asked for once."""

    def __init__(self) -> None:
        self._seen: dict[str, Any] = {}

    def _get(self, url: str, timeout: float) -> Any:
        if url not in self._seen:
            request = urllib.request.Request(url, headers={"User-Agent": "python-client"})
            try:
                with urllib.request.urlopen(request, timeout=timeout) as r:
                    body = r.read()
                self._seen[url] = SimpleNamespace(status_code=200, content=body, text=body.decode("latin-1"))
            except urllib.error.HTTPError as e:
                if e.code == 429 or e.code >= 500:
                    raise
                self._seen[url] = SimpleNamespace(status_code=e.code, content=b"", text="")  # 403/404: never published
        return self._seen[url]

    def __call__(self, at: datetime) -> NbaOfficialInjuryReport | None:
        return fetch_latest_nba_injury_pdf_before(
            at - PUBLISHING_LAG, http_get=self._get, max_probe_steps=REPORT_STEPS, budget_s=REPORT_BUDGET_S, use_circuit_breaker=False
        )


# --- one entry --------------------------------------------------------------------------------------------------


def _find(team: dict[str, Line], keys: set[str]) -> Line | None:
    return next((line for name, line in team.items() if _normalize_player_key(name) in keys), None)


def allowed_rank(games: list[SeasonGame], team: str, stat: str) -> dict[str, Any] | None:
    """Place of `team` by what its rivals got per game (1 = the most)."""
    got: dict[str, list[int]] = defaultdict(list)
    for g in games:
        for side in g.teams:
            got[side].append(sum(line[stat] for rival, box in g.teams.items() if rival != side for line in box.values()))
    if team not in got:
        return None
    mean = {t: sum(v) / len(v) for t, v in got.items()}
    return {
        "rank": 1 + sum(v > mean[team] for v in mean.values()), "teams": len(mean),
        "per_game": round(mean[team], 1), "games": len(got[team]), "scope": "team, not by position",
    }


def _regular_starters(own: list[dict[str, Line]]) -> dict[str, int]:
    """Player -> team games missed since the last one played. `own`: the team's box scores, oldest first."""
    out: dict[str, int] = {}
    for name in {n for box in own for n in box}:
        played = [i for i, box in enumerate(own) if name in box and box[name]["min"] > 0]
        starts = sum(own[i][name]["starter"] for i in played)
        if starts >= MIN_STARTS and starts >= MIN_START_SHARE * len(played):
            out[name] = len(own) - 1 - played[-1]
    return out


def _starters_out(
    team: str, day: date, player: set[str], own: list[dict[str, Line]], report: NbaOfficialInjuryReport
) -> dict[str, Any]:
    submitted = (day.isoformat(), team) in report.submitted_team_games
    out = {
        e.player_key for e in report.entries if (e.game_date, e.team, e.status) == (day.isoformat(), team, "Out")
    } - player
    return {
        "report_time": report.report_time_utc.isoformat(),
        "submitted": submitted,
        "starters_out": [
            {"player": name, "team_games_missed": missed}
            for name, missed in sorted(_regular_starters(own).items()) if _normalize_player_key(name) in out
        ] if submitted else None,
    }


def entry_context(
    stat: str, names: list[str], teams: tuple[str, str], day: date, at: datetime,
    season: list[SeasonGame], report: NbaOfficialInjuryReport | None,
) -> dict[str, Any]:
    """Context of one entry taken at `at` on a game of `day` (ET) between `teams`. None = unknown."""
    if report is not None and report.report_time_utc > at:
        raise ValueError(f"injury report of {report.report_time_utc} is after the entry of {at}")
    keys = {_normalize_player_key(n) for n in names}
    prior = sorted((g for g in season if g.finished_at < at), key=lambda g: g.finished_at)
    # the roster of the game itself only tells the team of a player with no earlier game for either side
    tonight = [g for g in season if g.day == day and set(g.teams) == set(teams)]
    team = next((t for g in [*reversed(prior), *tonight] for t in teams if _find(g.teams.get(t, {}), keys)), None)
    minutes = [line["min"] for g in reversed(prior) for box in g.teams.values() if (line := _find(box, keys)) and line["min"] > 0]
    out: dict[str, Any] = {
        "team": team, "opponent": None, "rest_days": None, "back_to_back": None, "opponent_allowed": None,
        "injury_report": None, "minutes_last5": minutes[:LAST_GAMES],
    }
    if team is None:
        return out
    opponent = teams[1] if team == teams[0] else teams[0]
    own = [g for g in prior if team in g.teams]
    rest = (day - own[-1].day).days if own else None
    return out | {
        "opponent": opponent, "rest_days": rest, "back_to_back": None if rest is None else rest == 1,
        "opponent_allowed": allowed_rank(prior, opponent, stat),
        "injury_report": None if report is None else _starters_out(team, day, keys, [g.teams[team] for g in own], report),
    }


# --- whole pilot ------------------------------------------------------------------------------------------------


def _team_names(root: Path) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for path in sorted((root / "captures").rglob("*.json*")):
        data = pilot._read_json(path)["data"]
        out[data["id"]] = (normalize_team_name("NBA", data["home_team"]), normalize_team_name("NBA", data["away_team"]))
    return out


def _count(rows: Iterable[dict[str, Any]], field: str) -> int:
    return sum(r[field] is None for r in rows)


def build(
    root: Path,
    season_of: Callable[[Path, date, date], list[SeasonGame]] = season_games,
    report_at: Callable[[datetime], NbaOfficialInjuryReport | None] | None = None,
) -> dict[str, int]:
    if root.resolve().is_relative_to(ROOT):
        raise ValueError("the data folder must be outside this public repo")
    if root.resolve().name == "rehearsal":
        raise ValueError("no entry is ever computed with the rehearsal data")
    report_at = report_at or InjuryReports()
    data = pilot.load_inputs(root)
    captures, teams = pilot._captures_by_game(data.captures), _team_names(root)
    aliases = data.aliases.get("names", {})
    days = {g["event_id"]: pilot._et_day(pilot._utc(g["commence_time"])) for g in data.games}
    first, last = min(days.values()), max(days.values())
    season = season_of(root, date(first.year - (first.month < 8), 10, 1), last)
    rows: list[dict[str, Any]] = []
    for event_id, caps in sorted(captures.items()):
        for (player, stat), entry in sorted(pilot.build_game(caps, None).entries.items()):
            names = sorted({n for c in caps for n in c.names.get(player, ())})
            spellings = names + [aliases[n] for n in names if n in aliases]
            rows.append({
                "event_id": event_id, "player_id": player, "stat": stat, "taken_at": entry.taken_at.isoformat(),
                "player": names[0],
                **entry_context(stat, spellings, teams[event_id], days[event_id], entry.taken_at, season, report_at(entry.taken_at)),
            })
    out = {"built_at": datetime.now(timezone.utc).isoformat(), "sources": SOURCES, "rows": rows}
    (root / "context.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return {
        "entries": len(rows), "without_team": _count(rows, "team"), "without_rest": _count(rows, "rest_days"),
        "without_report": _count(rows, "injury_report"),
        "team_not_submitted": sum(r["injury_report"] is not None and not r["injury_report"]["submitted"] for r in rows),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    print(json.dumps(build(ap.parse_args(argv).data)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
