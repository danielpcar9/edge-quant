"""Builder of games.json / boxscores.json for the NBA props pilot. Every game and player here is invented."""

from __future__ import annotations

import json
from datetime import date

import pytest

from scripts import build_nba_props_inputs as bi
from scripts import eval_nba_props_pilot as pp

LABELS = ["MIN", "PTS", "FG", "REB", "AST"]


def event(eid, home, away, when, status="STATUS_FINAL"):
    return {
        "id": eid, "date": when, "status": {"type": {"name": status, "completed": status == "STATUS_FINAL"}},
        "competitions": [{"competitors": [
            {"homeAway": "home", "team": {"displayName": home}}, {"homeAway": "away", "team": {"displayName": away}},
        ]}],
    }


SUMMARY = {
    "plays": [{"text": "start"}, {"wallclock": "2027-01-05T00:12:30Z"}, {"wallclock": "2027-01-05T00:12:50Z"}],
    "boxscore": {"players": [
        {"statistics": [{"names": LABELS, "athletes": [
            {"athlete": {"displayName": "Ana Prueba"}, "didNotPlay": False, "stats": ["31", "18", "7-15", "6", "4"]},
            {"athlete": {"displayName": "Beto Prueba"}, "didNotPlay": True, "stats": []},
        ]}]},
        {"statistics": [{"names": LABELS, "athletes": [
            {"athlete": {"displayName": "Caro Prueba"}, "didNotPlay": False, "stats": ["--", "0", "0-0", "0", "0"]},
        ]}]},
    ]},
}


def fake(events, summary=SUMMARY):
    return lambda path: summary if path.startswith("summary") else {"events": events.get(path[-8:], [])}


def write(root, *caps):
    (root / "captures").mkdir()
    for i, (eid, home, when, merged) in enumerate(caps):
        data = {"id": eid, "home_team": home, "commence_time": when, "bookmakers": [], "merged_from_event_ids": merged}
        (root / "captures" / f"{i}.json").write_text(json.dumps({"captured_at": when, "data": data}))


def test_every_game_of_the_window_with_real_tip_and_box_score(tmp_path):
    write(tmp_path, ("77", "Los Angeles Clippers", "2027-01-05T00:00:00Z", None))
    events = {"20270104": [
        event("401", "LA Clippers", "Utah Jazz", "2027-01-05T00:00Z"),
        event("402", "Portland Trail Blazers", "Miami Heat", "2027-01-05T03:00Z", "STATUS_SCHEDULED"),
        event("403", "Boston Celtics", "Orlando Magic", "2027-01-05T00:30Z", "STATUS_POSTPONED"),
    ]}
    bi.build(tmp_path, date(2027, 1, 4), date(2027, 1, 5), fake(events))
    games = {g["event_id"]: g for g in json.loads((tmp_path / "games.json").read_text())}
    assert {k: g["status"] for k, g in games.items()} == {"77": "final", "espn:402": "scheduled", "espn:403": "postponed"}
    assert games["77"]["tipoff"] == "2027-01-05T00:12:30Z" and "tipoff" not in games["espn:402"]
    assert json.loads((tmp_path / "boxscores.json").read_text()) == {"77": {
        "Ana Prueba": {"min": 31, "PTS": 18, "REB": 6, "AST": 4},
        "Beto Prueba": {"min": 0, "PTS": 0, "REB": 0, "AST": 0},
        "Caro Prueba": {"min": 0, "PTS": 0, "REB": 0, "AST": 0},
    }}
    assert pp.load_inputs(tmp_path).games  # the evaluation reads what the builder writes


def test_unknown_tip_is_null_and_merged_events_use_the_surviving_id(tmp_path):
    write(tmp_path, ("old", "Utah Jazz", "2027-01-05T00:00:00Z", None), ("new", "Utah Jazz", "2027-01-05T00:00:00Z", ["old"]))
    events = {"20270104": [event("401", "Utah Jazz", "Miami Heat", "2027-01-05T00:00Z")]}
    bi.build(tmp_path, date(2027, 1, 4), date(2027, 1, 4), fake(events, SUMMARY | {"plays": []}))
    assert [(g["event_id"], g["tipoff"]) for g in json.loads((tmp_path / "games.json").read_text())] == [("new", None)]


def test_a_captured_game_that_espn_does_not_have_is_an_error(tmp_path):
    write(tmp_path, ("77", "Utah Jazz", "2027-01-05T00:00:00Z", None))
    with pytest.raises(ValueError, match="77"):
        bi.build(tmp_path, date(2027, 1, 4), date(2027, 1, 4), fake({}))


def test_private_data_is_never_written_inside_this_repo():
    with pytest.raises(ValueError, match="outside"):
        bi.build(bi.ROOT / "validation", date(2027, 1, 4), date(2027, 1, 4), fake({}))
