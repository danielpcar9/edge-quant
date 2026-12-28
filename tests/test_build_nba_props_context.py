"""Descriptive context of the props pilot entries (§12 of the gate). Every game, player and price here is invented."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

import pytest

from ingestors.nba_injury_pdf import NbaOfficialInjuryEntry, NbaOfficialInjuryReport
from scripts import build_nba_props_context as cx
from scripts import eval_nba_props_pilot as pp
from tests.test_nba_props_pilot import AS_OF, TIP, write_pilot

UTAH, MIAMI, BOSTON = "Utah Jazz", "Miami Heat", "Boston Celtics"
DAY = date(2027, 1, 4)
AT = datetime(2027, 1, 4, 14, 10, tzinfo=timezone.utc)  # ten hours before the tip


def player(minutes=30, starter=True, pts=10, reb=5, ast=3):
    return {"min": minutes, "starter": starter, "PTS": pts, "REB": reb, "AST": ast}


def game(day, teams, finished=None):
    done = finished or datetime(day.year, day.month, day.day, 4, tzinfo=timezone.utc) + timedelta(days=1)
    return cx.SeasonGame(day=day, finished_at=done, teams=teams)


def season(days=(20, 22, 24, 26, 28, 30)):
    """Utah hosts Miami; Ana and Beto start for Utah, Caro comes off the bench."""
    utah = lambda: {"Ana Prueba": player(31), "Beto Prueba": player(28), "Caro Prueba": player(12, starter=False)}  # noqa: E731
    return [game(date(2026, 12, d), {UTAH: utah(), MIAMI: {"Dani Prueba": player(34, pts=20)}}) for d in days]


def report(at=AT - timedelta(minutes=10), out=(), submitted=(UTAH, MIAMI), status="Out"):
    rows = [
        NbaOfficialInjuryEntry(at, DAY.isoformat(), "07:00 (ET)", None, "MIA@UTA", team, name,
                               cx._normalize_player_key(name), status, "Injury/Illness", "", "")
        for team, name in out
    ]
    return NbaOfficialInjuryReport(at, entries=rows, submitted_team_games={(DAY.isoformat(), t) for t in submitted})


def context(games=None, rep=None, stat="PTS", names=("Ana Prueba",), at=AT):
    return cx.entry_context(stat, list(names), (UTAH, MIAMI), DAY, at, season() if games is None else games, rep)


# --- rest -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("last,rest,b2b", [(date(2027, 1, 3), 1, True), (date(2027, 1, 2), 2, False), (date(2026, 12, 30), 5, False)])
def test_rest_is_the_days_since_the_teams_previous_game(last, rest, b2b):
    ctx = context(season() + [game(last, {UTAH: {"Beto Prueba": player()}, BOSTON: {"Eva Prueba": player()}})])
    assert (ctx["team"], ctx["opponent"], ctx["rest_days"], ctx["back_to_back"]) == (UTAH, MIAMI, rest, b2b)


def test_first_game_of_the_season_has_no_rest():
    tonight = [game(DAY, {UTAH: {"Ana Prueba": player()}, MIAMI: {}})]  # only tells which team the player is on
    ctx = context(tonight)
    assert (ctx["team"], ctx["rest_days"], ctx["back_to_back"], ctx["opponent_allowed"], ctx["minutes_last5"]) == (UTAH, None, None, None, [])


# --- nothing from the future ------------------------------------------------------------------------------------


def test_games_that_had_not_finished_when_the_entry_was_taken_do_not_count():
    late = game(date(2027, 1, 3), {UTAH: {"Ana Prueba": player(48)}, MIAMI: {"Dani Prueba": player(pts=99)}}, AT + timedelta(seconds=1))
    tonight = game(DAY, {UTAH: {"Ana Prueba": player(44)}, MIAMI: {}}, AT + timedelta(hours=13))
    assert context(season() + [late, tonight], report()) == context(season(), report())


def test_a_report_published_after_the_entry_is_an_error():
    with pytest.raises(ValueError, match="after the entry"):
        context(rep=report(at=AT + timedelta(minutes=5)))


# --- opponent ---------------------------------------------------------------------------------------------------


def test_opponent_rank_counts_what_its_rivals_got_and_one_is_the_most():
    games = [
        game(date(2026, 12, 1), {MIAMI: {"D": player(pts=1, reb=1)}, BOSTON: {"E": player(pts=30, reb=4), "F": player(pts=10, reb=4)}}),
        game(date(2026, 12, 3), {MIAMI: {"D": player(pts=1, reb=1)}, UTAH: {"Ana Prueba": player(pts=20, reb=2)}}),
        game(date(2026, 12, 5), {BOSTON: {"E": player(pts=5, reb=1)}, UTAH: {"Ana Prueba": player(pts=50, reb=1)}}),
    ]
    pts, reb = context(games)["opponent_allowed"], context(games, stat="REB")["opponent_allowed"]
    # allowed per game: Miami 30 PTS / 5 REB, Boston 25.5 / 1, Utah 3 / 1
    assert pts == {"rank": 1, "teams": 3, "per_game": 30.0, "games": 2, "scope": "team, not by position"}
    assert (reb["rank"], reb["per_game"]) == (1, 5.0)
    assert cx.allowed_rank(games, UTAH, "PTS")["rank"] == 3
    assert [cx.allowed_rank(games, t, "REB")["rank"] for t in (BOSTON, UTAH)] == [2, 2]  # a tie shares the place


# --- key teammate -----------------------------------------------------------------------------------------------


def test_a_regular_starter_out_is_recorded_with_the_games_missed():
    games = season() + [game(date(2027, 1, 2), {UTAH: {"Ana Prueba": player(), "Beto Prueba": player(0, False)}, MIAMI: {}})]
    ctx = context(games, report(out=[(UTAH, "Beto Prueba")]))
    assert ctx["injury_report"] == {
        "report_time": "2027-01-04T14:00:00+00:00", "submitted": True,
        "starters_out": [{"player": "Beto Prueba", "team_games_missed": 1}],
    }


@pytest.mark.parametrize("out,status", [
    ([(UTAH, "Caro Prueba")], "Out"),  # bench
    ([(UTAH, "Ana Prueba")], "Out"),  # the player of the entry
    ([(MIAMI, "Dani Prueba")], "Out"),  # a rival
    ([(UTAH, "Beto Prueba")], "Questionable"),
])
def test_who_is_not_a_key_teammate_out(out, status):
    assert context(rep=report(out=out, status=status))["injury_report"]["starters_out"] == []


def test_a_regular_starter_needs_five_starts_and_half_of_the_games_played():
    out = report(out=[(UTAH, "Beto Prueba")])
    assert context(season((20, 22, 24, 26)), out)["injury_report"]["starters_out"] == []
    bench = [game(date(2026, 11, d), {UTAH: {"Beto Prueba": player(starter=False), "Ana Prueba": player()}, MIAMI: {}}) for d in range(1, 8)]
    assert context(bench + season(), out)["injury_report"]["starters_out"] == []  # 6 starts in 13 games
    assert len(context(bench[:6] + season(), out)["injury_report"]["starters_out"]) == 1  # 6 in 12


def test_a_team_that_had_not_submitted_or_no_report_is_unknown():
    ctx = context(rep=report(submitted=(MIAMI,)))["injury_report"]
    assert (ctx["submitted"], ctx["starters_out"]) == (False, None)
    assert context(rep=None)["injury_report"] is None


# --- minutes ----------------------------------------------------------------------------------------------------


def test_last_five_games_played_newest_first_also_for_a_previous_team():
    games = [game(date(2026, 12, d), {BOSTON: {"Ana Prueba": player(d)}, MIAMI: {}}) for d in range(1, 5)]
    games += [
        game(date(2026, 12, 10), {UTAH: {"Ana Prueba": player(36)}, MIAMI: {}}),
        game(date(2026, 12, 12), {UTAH: {"Ana Prueba": player(0)}, MIAMI: {}}),
        game(date(2026, 12, 14), {UTAH: {"Ana Prueba": player(38)}, MIAMI: {}}),
    ]
    assert context(games)["minutes_last5"] == [38, 36, 4, 3, 2]


def test_a_player_nobody_has_seen_keeps_the_row_with_unknowns():
    ctx = context(names=("Persona Nueva",))
    assert (ctx["team"], ctx["rest_days"], ctx["opponent_allowed"], ctx["injury_report"], ctx["minutes_last5"]) == (None, None, None, None, [])


# --- ESPN -------------------------------------------------------------------------------------------------------


def espn(eid="401", when="2027-01-03T00:00Z", kind=2, status="STATUS_FINAL", home="Utah Jazz"):
    return {
        "id": eid, "date": when, "season": {"type": kind}, "status": {"type": {"name": status, "completed": status == "STATUS_FINAL"}},
        "competitions": [{"competitors": [{"homeAway": "home", "team": {"displayName": home}}, {"homeAway": "away", "team": {"displayName": "Miami Heat"}}]}],
    }


def summary(*wallclocks):
    names = ["MIN", "PTS", "REB", "AST"]
    side = lambda team, who, stats, starter: {"team": {"displayName": team}, "statistics": [{"names": names, "athletes": [  # noqa: E731
        {"athlete": {"displayName": who}, "starter": starter, "stats": stats}]}]}
    return {"plays": [{"wallclock": w} for w in wallclocks], "boxscore": {"players": [
        side("Utah Jazz", "Ana Prueba", ["31", "18", "6", "4"], True), side("Miami Heat", "Dani Prueba", [], False)]}}


def test_season_games_come_from_finals_and_are_cached(tmp_path):
    calls = []

    def get(path):
        calls.append(path)
        if path.startswith("summary"):
            return summary("2027-01-03T00:12:00Z", "2027-01-03T02:31:00Z")
        return {"events": {
            "20270102": [espn(), espn("402", kind=1), espn("403", home="Team Stars")], "20270103": [espn("404", "2027-01-04T00:00Z", status="STATUS_SCHEDULED")],
        }.get(path[-8:], [])}

    first, last = date(2027, 1, 2), date(2027, 1, 3)
    games = cx.season_games(tmp_path, first, last, get)
    assert games == [cx.SeasonGame(first, datetime(2027, 1, 3, 2, 31, tzinfo=timezone.utc), {
        "Utah Jazz": {"Ana Prueba": {"min": 31, "starter": True, "PTS": 18, "REB": 6, "AST": 4}},
        "Miami Heat": {"Dani Prueba": {"min": 0, "starter": False, "PTS": 0, "REB": 0, "AST": 0}},
    })]
    calls.clear()
    assert cx.season_games(tmp_path, first, last, get) == games
    assert calls == ["scoreboard?dates=20270103"]  # a day with a game still open is asked again


def test_a_final_without_play_times_counts_as_finished_four_hours_after_its_listed_start(tmp_path):
    get = lambda path: summary() if path.startswith("summary") else {"events": [espn()]}  # noqa: E731
    game_ = cx.season_games(tmp_path, date(2027, 1, 2), date(2027, 1, 2), get)[0]
    assert game_.finished_at == datetime(2027, 1, 3, 4, tzinfo=timezone.utc)


# --- whole file and evaluation ----------------------------------------------------------------------------------


def pilot(root):
    """The invented pilot of the evaluation tests, with team names in its captures."""
    import gzip

    write_pilot(root)
    for f in (root / "captures").iterdir():
        raw = json.loads(gzip.decompress(f.read_bytes()))
        raw["data"] |= {"home_team": UTAH, "away_team": MIAMI}
        f.write_bytes(gzip.compress(json.dumps(raw).encode()))
    return root


def build(root, **kwargs):
    return cx.build(root, season_of=lambda *_: season(), report_at=lambda at: report(at=at - timedelta(minutes=5), **kwargs))


def test_one_row_per_entry_with_the_time_it_was_taken(tmp_path):
    root = pilot(tmp_path / "d")
    assert build(root)["entries"] == 40
    rows = json.loads((root / "context.json").read_text())["rows"]
    first = min(rows, key=lambda r: (r["taken_at"], r["event_id"]))
    assert (first["event_id"], first["player_id"], first["stat"]) == ("secret-event-0-0", "Ana Prueba", "PTS")
    assert datetime.fromisoformat(first["taken_at"]) == TIP - timedelta(hours=10)
    assert not any(k in first for k in ("price", "book", "ev", "line"))


def test_the_context_never_changes_a_decision(tmp_path):
    root = pilot(tmp_path / "d")
    before = pp.evaluate(pp.load_inputs(root), as_of=AS_OF)
    assert before["entry_context"] == "not_recorded"
    build(root, out=[(UTAH, "Beto Prueba")])
    after = pp.evaluate(pp.load_inputs(root), as_of=AS_OF)
    look = after["stats"]["PTS"]["looks"][0]
    groups = look.pop("context_never_decides")
    assert after.pop("entry_context") == "recorded" and before.pop("entry_context")
    before["stats"]["PTS"]["looks"][0].pop("context_never_decides")
    assert after == before
    assert {k: sum(g["n"] for g in v.values()) for k, v in groups.items() if k != "note"} == {
        "rest": 40, "opponent_allowed": 40, "key_teammate_out": 40, "minutes_last5_mean": 40,
    }
    assert groups["minutes_last5_mean"] == {"25_to_32": {"n": 40, "mean_ev": look["ev_multiplicative"]["mean"]}}
    assert groups["key_teammate_out"]["yes"]["n"] == 4  # the invented report only covers the first day
    assert "Prueba" not in json.dumps(groups)


def test_a_missing_or_outdated_row_is_unknown_and_not_an_error(tmp_path):
    root = pilot(tmp_path / "d")
    build(root)
    data = json.loads((root / "context.json").read_text())
    data["rows"][0]["taken_at"] = "2026-12-31T00:00:00+00:00"
    del data["rows"][1]
    (root / "context.json").write_text(json.dumps(data))
    look = pp.evaluate(pp.load_inputs(root), as_of=AS_OF)["stats"]["PTS"]["looks"][0]
    assert look["context_never_decides"]["minutes_last5_mean"]["unknown"]["n"] == 2 and look["decision"] == "PASS"


@pytest.mark.parametrize("row,expected", [
    ({"rest_days": 1}, {"rest": "back_to_back"}),
    ({"rest_days": 2}, {"rest": "2_days"}),
    ({"rest_days": 6}, {"rest": "3_or_more_days"}),
    ({"opponent_allowed": {"rank": 10}}, {"opponent_allowed": "allows_most_1_10"}),
    ({"opponent_allowed": {"rank": 20}}, {"opponent_allowed": "middle_11_20"}),
    ({"opponent_allowed": {"rank": 21}}, {"opponent_allowed": "allows_least_21_30"}),
    ({"injury_report": {"starters_out": [{}]}}, {"key_teammate_out": "yes"}),
    ({"injury_report": {"starters_out": []}}, {"key_teammate_out": "no"}),
    ({"injury_report": {"starters_out": None}}, {"key_teammate_out": "unknown"}),
    ({"minutes_last5": [24, 25]}, {"minutes_last5_mean": "under_25"}),
    ({"minutes_last5": [32]}, {"minutes_last5_mean": "32_or_more"}),
])
def test_fixed_groups(row, expected):
    assert expected.items() <= pp.context_groups(row).items()


def test_rehearsal_and_public_folders_are_refused(tmp_path):
    with pytest.raises(ValueError, match="rehearsal"):
        cx.build(tmp_path / "rehearsal")
    with pytest.raises(ValueError, match="outside"):
        cx.build(cx.ROOT / "validation")


def test_the_document_has_the_same_definitions():
    doc = (cx.ROOT / "validation" / "nba_props_pilot_gate.md").read_text(encoding="utf-8")
    note = doc[doc.index("## 12. Registro de contexto"):]
    assert "al menos 5 partidos" in note and cx.MIN_STARTS == 5
    assert "la mitad o más de los que jugó" in note and cx.MIN_START_SHARE == 0.5
    assert "1–10, 11–20 y 21–30" in note and "menos de 25, de 25 a menos de 32, y 32 o más" in note
    assert "no cambia disparadores, umbrales, revisiones ni la regla de decisión" in note
