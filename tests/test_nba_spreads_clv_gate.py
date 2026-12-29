"""Rules of validation/nba_spreads_clv_gate.md. Every game here is invented."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from engine.model_versions import signal_model_version
from scripts import eval_nba_spreads_clv_gate as gate

MID_SEASON = datetime(2027, 3, 1, tzinfo=timezone.utc)
SEASON_OVER = datetime(2027, 4, 15, tzinfo=timezone.utc)


def row(i: int, clv: float = 0.0, **over: Any) -> dict[str, Any]:
    """i-th signal, three per game day, emitted 12 h before tipoff."""
    tip = datetime(2027, 1, 2, 0, 30, tzinfo=timezone.utc) + timedelta(days=i // 3, minutes=i % 3)
    return {
        "id": i, "sport": "NBA", "market": "spreads", "game_id": f"g{i}", "model_version": gate.MODEL_VERSION,
        "quality_flag": None, "tier": 1, "rlm_detected": True, "sharp_money_detected": False, "stake_units": 0.75,
        "clv_points": clv, "clv_method": "line_novig_sym_v2", "outcome": "win", "profit_units": 0.68,
        "odds_missing": False, "commence_time": tip.isoformat(), "timestamp": (tip - timedelta(hours=12)).isoformat(),
        **over,
    }  # fmt: skip


def rows(n: int, mean: float, noise: float = 0.3) -> list[dict[str, Any]]:
    """`n` signals whose day means alternate mean ± noise."""
    return [row(i, mean + (noise if (i // 3) % 2 else -noise)) for i in range(n)]


def test_registered_version_is_the_one_in_production() -> None:
    assert gate.MODEL_VERSION == signal_model_version("NBA", "spreads", nba_ot48_active=True), (
        "The NBA spreads model changed: this gate collects no more rows. Register a new one for the new version "
        "(validation/nba_spreads_clv_gate.md, section 3) instead of editing MODEL_VERSION in place"
    )


@pytest.mark.parametrize(
    "over",
    [
        {"model_version": None},
        {"model_version": gate.MODEL_VERSION + "x"},
        {"sport": "NHL"},
        {"timestamp": "2026-12-29T23:59:00+00:00"},  # emitted before the registration
        {"timestamp": "2027-01-02T01:00:00+00:00"},  # emitted after tipoff
        {"commence_time": "2027-04-13T00:00:00+00:00"},  # play-in
        {"tier": 2, "sharp_money_detected": True},  # market-only: gate M-03
    ],
)
def test_rows_outside_the_population_never_count(over: dict[str, Any]) -> None:
    assert gate.select_population([row(0, **over)]) == ([], [])


def test_model_only_signals_count_and_flagged_ones_are_listed() -> None:
    model_only = row(0, tier=2, rlm_detected=False)
    kept, flagged = gate.select_population([row(1, quality_flag="x"), model_only])
    assert kept == [model_only] and flagged == [1]


@pytest.mark.parametrize(
    ("mean", "noise", "beats", "target"),
    [
        (1.5, 0.3, "YES", "YES"),
        (0.35, 0.3, "YES", "NO"),
        (-0.5, 0.3, "NO", "NO"),
        (0.0, 0.3, "OPEN", "NO"),
        (0.70, 0.3, "YES", "OPEN"),
        (0.35, 3.0, "OPEN", "OPEN"),
    ],
)
def test_both_questions_are_answered_from_the_interval(mean: float, noise: float, beats: str, target: str) -> None:
    res = gate.evaluate_rows(rows(60, mean, noise), as_of=MID_SEASON)
    assert res["answers"] == {"beats_close": beats, "reaches_target": target}
    assert res["status"] == ("CONTINUE" if "OPEN" in (beats, target) else "ANSWERED")


def test_no_look_before_60_and_a_past_look_is_never_reopened() -> None:
    assert gate.evaluate_rows(rows(59, 1.5), as_of=MID_SEASON)["status"] == "insufficient_sample"
    first = gate.evaluate_rows(rows(60, 0.70), as_of=MID_SEASON)
    later = gate.evaluate_rows(rows(60, 0.70) + [row(i, -9.0) for i in range(60, 120)], as_of=MID_SEASON)
    assert later["looks"][0] == first["looks"][0]
    assert later["looks"][1]["beats_close"] == "NO" and later["answers"]["beats_close"] == "YES"  # first answer stands


def test_season_end_takes_one_last_look_and_closes() -> None:
    noisy = rows(90, 0.35, 3.0)
    assert len(gate.evaluate_rows(noisy, as_of=MID_SEASON)["looks"]) == 1
    res = gate.evaluate_rows(noisy, as_of=SEASON_OVER)
    assert [x["look"] for x in res["looks"]] == ["60", "season_end"] and res["status"] == "CLOSED"
    assert gate.evaluate_rows(rows(40, 1.5), as_of=SEASON_OVER)["status"] == "CLOSED_INSUFFICIENT_SAMPLE"


def test_interval_matches_a_hand_computed_case() -> None:
    # 2 days, one signal each, CLV 0 and 2: se = sqrt(2/1 * (1 + 1)) / 2 = 1; t(1 df, 1 - 0.05/6) = 38.188
    mean, lo, hi, days = gate.clustered_mean_ci([row(0, 0.0), row(3, 2.0)])
    assert (mean, days) == (1.0, 2)
    assert hi - mean == pytest.approx(38.188, abs=0.01) and mean - lo == pytest.approx(38.188, abs=0.01)


def test_legacy_clv_or_repeated_game_blocks_the_decision() -> None:
    legacy = rows(60, 1.5)
    legacy[5]["clv_method"] = "line_novig_v1"
    assert gate.evaluate_rows(legacy, as_of=MID_SEASON)["bad_row_ids"] == [5]
    repeated = rows(60, 1.5)
    repeated[5]["game_id"] = repeated[4]["game_id"]
    assert gate.evaluate_rows(repeated, as_of=MID_SEASON)["status"] == "FAIL_PRECONDITIONS"
