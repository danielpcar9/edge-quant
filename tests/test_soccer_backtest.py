"""Regression tests for the research-only EPL soccer backtest helpers."""

import numpy as np
import pandas as pd
import pytest

from research.soccer_epl.backtest import (
    ah_ev,
    ah_profit,
    dc_matrix,
    expected_total,
    fit_ratings,
    implied_lambdas,
    p_over,
    probs_1x2,
    prop_probs,
    rps,
    shin_probs,
)


def test_shin_sums_to_one_and_shrinks_longshot_more_than_proportional():
    odds = [1.5, 4.2, 7.5]
    p = shin_probs(odds)
    q = 1 / np.array(odds)
    prop = q / q.sum()
    assert p.sum() == pytest.approx(1.0)
    assert p[2] < prop[2]  # favourite-longshot: Shin removes more margin from the longshot
    assert p[0] > prop[0]


def test_prop_probs_two_way():
    a, b = prop_probs(1.90, 1.90)
    assert a == pytest.approx(0.5) and b == pytest.approx(0.5)


def test_dc_matrix_normalised_and_rho_raises_draws():
    base = dc_matrix(1.4, 1.1, 0.0)
    low = dc_matrix(1.4, 1.1, -0.1)
    assert base.sum() == pytest.approx(1.0)
    assert probs_1x2(low)[1] > probs_1x2(base)[1]
    assert expected_total(base) == pytest.approx(2.5, abs=1e-3)


@pytest.mark.parametrize(
    "margin,line,expected",
    [
        (1, -0.5, 1.0),
        (0, -0.5, -1.0),
        (0, -0.25, -0.5),  # quarter line: half lost, half pushed
        (1, -0.75, 0.5),  # half won, half pushed
        (1, -1.0, 0.0),  # push
        (0, 0.0, 0.0),
        (0, 0.25, 0.5),  # half pushed, half won
        (-1, 0.25, -1.0),
    ],
)
def test_ah_profit_quarter_lines(margin, line, expected):
    assert ah_profit(margin, line, 2.0) == pytest.approx(expected)


def test_ah_ev_matches_fair_price_for_half_line():
    m = dc_matrix(1.5, 1.2, 0.0)
    p_home = probs_1x2(m)[0]
    assert ah_ev(m, -0.5, 1.0 / p_home, "home") == pytest.approx(0.0, abs=1e-9)


def test_implied_lambdas_reproduce_market():
    lh, la = implied_lambdas(0.47, 0.55)
    m = dc_matrix(lh, la, 0.0)
    assert probs_1x2(m)[0] == pytest.approx(0.47, abs=1e-4)
    assert p_over(m) == pytest.approx(0.55, abs=1e-4)


def test_rps_bounds():
    assert rps(np.array([1.0, 0.0, 0.0]), 0) == 0.0
    assert rps(np.array([0.0, 0.0, 1.0]), 0) == 1.0


def test_fit_ratings_uses_only_matches_before_asof():
    rows = []
    d0 = pd.Timestamp("2024-08-01")
    for i in range(40):
        rows.append(dict(Date=d0 + pd.Timedelta(days=7 * i), HomeTeam="A", AwayTeam="B", FTHG=3, FTAG=0))
        rows.append(dict(Date=d0 + pd.Timedelta(days=7 * i + 1), HomeTeam="B", AwayTeam="A", FTHG=0, FTAG=2))
    hist = pd.DataFrame(rows)
    asof = d0 + pd.Timedelta(days=7 * 20)
    r1 = fit_ratings(hist, asof, ["A", "B"], {})
    # A future blowout for B must not change ratings fitted as of `asof`.
    future = pd.concat(
        [hist, pd.DataFrame([dict(Date=asof + pd.Timedelta(days=1), HomeTeam="B", AwayTeam="A", FTHG=9, FTAG=0)])]
    )
    r2 = fit_ratings(future, asof, ["A", "B"], {})
    assert r1.att["A"] > r1.att["B"]
    assert r1.att == pytest.approx(r2.att)
    lh, la = r1.lambdas("A", "B")
    assert lh > la
