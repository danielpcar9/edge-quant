"""Rules of validation/nba_props_pilot_gate.md. Every price, player and game here is invented."""

from __future__ import annotations

import gzip
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts import eval_nba_props_pilot as pp

TIP = datetime(2027, 1, 5, 0, 10, tzinfo=timezone.utc)  # Jan 4 in ET; the source lists 00:00
LISTED = timedelta(minutes=10)
PTS, REB = "player_points", "player_rebounds"
GATE_DOC = Path(__file__).resolve().parents[1] / "validation" / "nba_props_pilot_gate.md"


def two_way(p_over: float, margin: float = 0.05) -> tuple[float, float]:
    """Decimal prices whose multiplicative no-vig probability is exactly p_over."""
    return 1.0 / (p_over * (1 + margin)), 1.0 / ((1 - p_over) * (1 + margin))


def american(price: float) -> float:
    return (price - 1) * 100 if price >= 2 else -100 / (price - 1)


def payload(quotes, at=None, tip=TIP, event="ev1", age_min=1.0):
    """quotes: {(book, market, player): [(line, over, under), ...]}; a None price leaves that side out."""
    # decimal prices here, American ones in the file, as the source sends them
    at = at or tip - timedelta(hours=5)
    books: dict[str, dict[str, list]] = {}
    for (book, market, player), lines in quotes.items():
        for line, over, under in lines:
            for name, price in (("Over", over), ("Under", under)):
                if price is not None:
                    books.setdefault(book, {}).setdefault(market, []).append(
                        {"name": name, "description": player, "player_id": player, "price": american(price), "point": line}
                    )
    stamp = (at - timedelta(minutes=age_min)).isoformat()
    return {
        "captured_at": at.isoformat(),
        "data": {
            "id": event,
            "commence_time": (tip - LISTED).isoformat().replace("+00:00", "Z"),
            "bookmakers": [
                {"key": b, "markets": [{"key": m, "last_update": stamp, "suspended_at": None, "period": None, "outcomes": o} for m, o in ms.items()]}
                for b, ms in books.items()
            ],
        },
    }


def field(p=0.5, line=20.5, books=("draftkings", "fanduel", "betmgm", "thescorebet"), market=PTS, player="Ana Prueba"):
    return {(b, market, player): [(line, *two_way(p))] for b in books}


def capture(*args, **kwargs):
    return pp.parse_capture(payload(*args, **kwargs))


# --- no-vig, quotes and consensus -------------------------------------------------------------------------------


def test_devig_methods():
    assert pp.devig_over(2.10, 1.75, "multiplicative") == pytest.approx((1 / 2.10) / (1 / 2.10 + 1 / 1.75))
    p = pp.devig_over(3.0, 1.40, "power")
    k = math.log(p) / math.log(1 / 3.0)
    assert (1 / 3.0) ** k + (1 / 1.40) ** k == pytest.approx(1.0, abs=1e-9)
    assert p < pp.devig_over(3.0, 1.40, "multiplicative")  # power takes more vig from the long side
    assert pp.devig_over(1.9, 1.9, "power") == pytest.approx(0.5)


def test_valid_quote_rules():
    key = ("Ana Prueba", "PTS")
    q = {
        ("draftkings", PTS, "Ana Prueba"): [(18.5, *two_way(0.62)), (20.5, *two_way(0.52)), (22.5, *two_way(0.40))],
        ("bovada", PTS, "Ana Prueba"): [(19.5, *two_way(0.55)), (20.5, *two_way(0.45))],  # tie: lower line
        ("fanduel", PTS, "Ana Prueba"): [(20.5, 1.9, None)],  # one-sided
        ("betmgm", PTS, "Ana Prueba"): [(20.0, 1.9, 1.9)],  # integer line
        ("betparx", PTS, "Ana Prueba"): [(20.5, 1.9, 1.9)],
        ("ballybet", PTS, "Ana Prueba"): [(20.5, 1.9, 1.9)],
        ("novig", PTS, "Ana Prueba"): [(20.5, 1.9, 1.9)],
    }
    cap = capture(q)
    assert {b: v.line for b, v in cap.quotes[key].items()} == {"draftkings": 20.5, "bovada": 19.5}
    assert cap.listed == {key}
    # a pair that only excluded books list is not in the universe
    assert capture({("betparx", PTS, "Beto Prueba"): [(9.5, 1.9, 1.9)]}).listed == set()


def test_stale_quotes_and_bad_payloads():
    assert capture(field(), age_min=9.9).quotes
    assert not capture(field(), age_min=10.0).quotes
    raw = payload(field())
    raw["data"]["bookmakers"][0]["markets"][0]["outcomes"][0]["price"] = 1.91
    with pytest.raises(ValueError, match="American"):
        pp.parse_capture(raw)
    with pytest.raises(ValueError, match="bookmakers"):
        pp.parse_capture({"captured_at": TIP.isoformat(), "data": {"message": "quota"}})


def test_american_prices():
    assert [pp.decimal_price(a) for a in (110, -110, 100, -100, -400)] == pytest.approx([2.10, 1 + 1 / 1.1, 2.0, 2.0, 1.25])
    for bad in (0, 99, -99.5, 1.91):
        with pytest.raises(ValueError, match="American"):
            pp.decimal_price(bad)


def test_suspended_period_and_milestone_markets_are_not_quotes():
    for change in ({"suspended_at": TIP.isoformat()}, {"period": "1h"}):
        raw = payload(field(books=("draftkings",)))
        raw["data"]["bookmakers"][0]["markets"][0] |= change
        cap = pp.parse_capture(raw)
        assert (cap.quotes, cap.listed) == ({}, set())
    raw = payload(field(books=("draftkings",)))
    for o in raw["data"]["bookmakers"][0]["markets"][0]["outcomes"]:
        o["point"] = None
    assert pp.parse_capture(raw).listed == set()


def test_books_that_spell_a_player_differently_share_one_pair():
    raw = payload(field())
    names = ["Ana Prueba", "Ana Prueba (IND)", "A. Prueba", "Ana Prueba"]
    for bk, name in zip(raw["data"]["bookmakers"], names):
        for o in bk["markets"][0]["outcomes"]:
            o |= {"player_id": "nba:1", "description": name}
    cap = pp.parse_capture(raw)
    assert {k: len(v) for k, v in cap.quotes.items()} == {("nba:1", "PTS"): 4}
    assert cap.names == {"nba:1": {"Ana Prueba", "A. Prueba"}}


def test_consensus_excludes_the_evaluated_book_and_needs_four():
    q = field(0.5) | {("betrivers", PTS, "Ana Prueba"): [(20.5, *two_way(0.40))]}
    quotes = capture(q).quotes[("Ana Prueba", "PTS")]
    assert pp.consensus(quotes, "betrivers", "multiplicative") == {20.5: pytest.approx(0.5)}
    assert set(pp.consensus(quotes, "fanduel", "multiplicative")) == {20.5}  # four others left
    three = {b: v for b, v in quotes.items() if b != "draftkings"}
    assert pp.consensus(three, "betrivers", "multiplicative") == {}


# --- triggers ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("over,fires", [(2.04, True), (2.039, False)])
def test_price_trigger_boundary(over, fires):
    cap = capture(field(0.5) | {("betrivers", PTS, "Ana Prueba"): [(20.5, over, 1.80)]})
    got = pp.find_triggers(cap)
    assert bool(got) is fires
    if fires:
        e = got[("Ana Prueba", "PTS")]
        assert (e.book, e.side, e.kind, e.line) == ("betrivers", "Over", "price", 20.5)
        assert e.ev == pytest.approx(0.02)


def test_line_trigger_only_for_the_better_line():
    # consensus over 25.5 = 55%: over 24.5 at 1.90 is worth at least 0.55 x 1.90 - 1 = +4.5%
    better = capture(field(0.55, 25.5) | {("betrivers", PTS, "Ana Prueba"): [(24.5, 1.90, 1.90)]})
    e = pp.find_triggers(better)[("Ana Prueba", "PTS")]
    assert (e.kind, e.side, e.line, e.consensus_line) == ("line", "Over", 24.5, 25.5)
    assert e.ev == pytest.approx(0.045)
    # the same price on a worse line (over 26.5) never fires
    assert not pp.find_triggers(capture(field(0.55, 25.5) | {("betrivers", PTS, "Ana Prueba"): [(26.5, 1.90, 1.90)]}))
    under = capture(field(0.45, 25.5) | {("betrivers", PTS, "Ana Prueba"): [(26.5, 1.90, 1.90)]})
    e = pp.find_triggers(under)[("Ana Prueba", "PTS")]
    assert (e.kind, e.side, e.line, e.consensus_line) == ("line", "Under", 26.5, 25.5)


def test_best_ev_then_alphabetical_book():
    base = field(0.5, books=("draftkings", "fanduel", "thescorebet", "hardrock", "bovada"))
    out = lambda a, b: base | {  # noqa: E731
        ("betrivers", PTS, "Ana Prueba"): [(20.5, a, 1.80)],
        ("betmgm", PTS, "Ana Prueba"): [(20.5, b, 1.80)],
    }
    assert pp.find_triggers(capture(out(2.20, 2.10)))[("Ana Prueba", "PTS")].book == "betrivers"
    assert pp.find_triggers(capture(out(2.10, 2.10)))[("Ana Prueba", "PTS")].book == "betmgm"


# --- capture grid -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "minutes,slot",
    [(600, 10), (605, 10), (606, None), (595, 10), (594, None), (60, 1), (55, 1), (54, None), (20, "close"),
     (15, "close"), (5, "close"), (4, None), (21, None), (0, None), (660, None)],
)
def test_capture_slots(minutes, slot):
    assert capture(field(), at=TIP - timedelta(minutes=minutes)).slot == slot


OUTLIER = {("betrivers", PTS, "Ana Prueba"): [(20.5, 2.10, 1.75)]}


def test_first_valid_capture_wins_and_close_never_enters():
    at = lambda m: TIP - timedelta(minutes=m)  # noqa: E731
    caps = [
        capture(field() | OUTLIER, at=at(330)),  # off the grid: ignored
        capture(field(), at=at(300)),
        capture(field() | OUTLIER, at=at(240)),
        capture(field() | {("fanduel", PTS, "Ana Prueba"): [(20.5, 2.60, 1.50)]}, at=at(180)),
        capture(field(), at=at(15)),
    ]
    g = pp.build_game(caps, TIP)
    e = g.entries[("Ana Prueba", "PTS")]
    assert (e.book, e.price, e.hours_to_tip) == ("betrivers", 2.10, 4)
    assert pp.build_game([capture(field() | OUTLIER, at=at(15))], TIP).entries == {}


def test_still_available_at_next_capture():
    at = lambda m: TIP - timedelta(minutes=m)  # noqa: E731
    same = pp.build_game([capture(field() | OUTLIER, at=at(240)), capture(field() | OUTLIER, at=at(180))], TIP)
    worse = {("betrivers", PTS, "Ana Prueba"): [(20.5, 2.05, 1.75)]}
    gone = pp.build_game([capture(field() | OUTLIER, at=at(240)), capture(field() | worse, at=at(180))], TIP)
    last = pp.build_game([capture(field() | OUTLIER, at=at(240))], TIP)
    key = ("Ana Prueba", "PTS")
    assert [g.entries[key].still_there for g in (same, gone, last)] == [True, False, None]


def test_the_start_is_ten_minutes_after_the_listed_time():
    cap = capture(field(), at=TIP - timedelta(minutes=15))
    assert (cap.commence, cap.slot) == (TIP, "close")


def test_close_must_come_from_the_half_hour_before_the_real_tip():
    at = lambda m: TIP - timedelta(minutes=m)  # noqa: E731
    one = [capture(field(), at=at(15))]
    for real, valid in [(0, True), (15, True), (15.1, False), (-14.9, True), (-15, False)]:  # minutes after the start
        g = pp.build_game(one, TIP + timedelta(minutes=real))
        assert (g.close is not None, g.slots) == (valid, {"close"} if valid else set()), real
    assert pp.build_game(one, None).close is None  # real tip unknown
    # the source moved the start by mistake: the capture made during the game is dropped, not the good one
    late = TIP + timedelta(minutes=30)
    two = [capture(field(0.50), at=at(15)), capture(field(0.60), at=at(-15), tip=late)]
    assert pp.build_game(two, TIP + timedelta(minutes=1)).close.at == at(15)


def test_repeated_slot_keeps_first_and_delayed_close_keeps_last():
    at = lambda m: TIP - timedelta(minutes=m)  # noqa: E731
    late = TIP + timedelta(minutes=45)
    caps = [
        capture(field() | OUTLIER, at=at(241)),
        capture(field(), at=at(238)),  # same T-4 h slot
        capture(field(0.50), at=at(15)),
        capture(field(0.56), at=late - timedelta(minutes=15), tip=late),
    ]
    g = pp.build_game(caps, late)
    assert g.slots == {4, "close"}
    assert g.entries[("Ana Prueba", "PTS")].hours_to_tip == 4
    assert pp.price_close(g.entries[("Ana Prueba", "PTS")], g.close, "multiplicative").p_side == pytest.approx(0.56)


# --- close ------------------------------------------------------------------------------------------------------


def entry(side="Over", line=20.5, price=2.10, opp=1.75, market=PTS):
    over, under = (price, opp) if side == "Over" else (opp, price)
    base = field(0.5, line, market=market, books=("draftkings", "fanduel", "betmgm", "thescorebet", "bovada"))
    cap = capture(base | {("betrivers", market, "Ana Prueba"): [(line, over, under)]})
    return pp.find_triggers(cap)[("Ana Prueba", "PTS" if market == PTS else "REB")]


def close_at(q):
    return capture(q, at=TIP - timedelta(minutes=15))


def test_close_same_line_hand_numbers():
    e = entry()
    r = pp.price_close(e, close_at(field(0.52) | {("betrivers", PTS, "Ana Prueba"): [(20.5, 9.0, 1.05)]}), "multiplicative")
    taken = (1 / 2.10) / (1 / 2.10 + 1 / 1.75)
    assert r.moved is False
    assert r.ev == pytest.approx(0.52 * 2.10 - 1)
    assert r.clv_pp == pytest.approx(100 * (0.52 - taken))
    assert r.drift_pp == pytest.approx(2.0)
    under = entry("Under")
    assert pp.price_close(under, close_at(field(0.52)), "multiplicative").ev == pytest.approx(0.48 * 2.10 - 1)


def test_close_on_moved_line_uses_fixed_conversion():
    e = entry()
    r = pp.price_close(e, close_at(field(0.5, 21.5)), "multiplicative")
    assert r.moved is True
    assert r.p_side == pytest.approx(pp.convert_line(0.5, 21.5, 20.5, "PTS"))
    assert r.p_side > 0.5
    # most books wins; three books on a line are not a consensus
    q = field(0.5, 22.5, books=("draftkings", "fanduel", "betmgm", "thescorebet", "bovada"))
    q |= field(0.5, 21.5, books=("hardrock", "fliff", "pinnacle"))
    assert pp.price_close(e, close_at(q), "multiplicative").p_side == pytest.approx(pp.convert_line(0.5, 22.5, 20.5, "PTS"))
    assert pp.price_close(e, close_at(field(0.5, books=("draftkings", "fanduel", "betmgm"))), "multiplicative") is None
    assert pp.price_close(e, None, "multiplicative") is None


def test_close_line_count_excludes_the_taken_book():
    # four other books on 21.5 and four on 22.5: the tie goes to the closer line even if the taken book sits on 22.5
    q = field(0.5, 21.5) | field(0.4, 22.5, books=("hardrock", "fliff", "bovada", "pinnacle"))
    q[("betrivers", PTS, "Ana Prueba")] = [(22.5, *two_way(0.4))]
    r = pp.price_close(entry(), close_at(q), "multiplicative")
    assert r.p_side == pytest.approx(pp.convert_line(0.5, 21.5, 20.5, "PTS"))


def test_drift_of_a_line_entry_is_measured_at_the_taken_line():
    cap = capture(field(0.55, 25.5) | {("betrivers", PTS, "Ana Prueba"): [(24.5, 1.90, 1.90)]})
    e = pp.find_triggers(cap)[("Ana Prueba", "PTS")]
    r = pp.price_close(e, close_at(field(0.55, 25.5)), "multiplicative")
    assert r.drift_pp == pytest.approx(0.0, abs=1e-6)  # the consensus did not move


def test_convert_line_matches_known_distributions():
    poisson = lambda mu, k: 1 - sum(math.exp(-mu) * mu**i / math.factorial(i) for i in range(k + 1))  # noqa: E731
    assert pp.convert_line(poisson(5.0, 4), 4.5, 6.5, "PTS", phi=1.0) == pytest.approx(poisson(5.0, 6), abs=1e-6)
    # negative binomial, r = 4, q = 1/2: mean 4, variance 8 (phi = 2)
    nb = lambda k: 1 - sum(math.comb(i + 3, i) * 0.5**4 * 0.5**i for i in range(k + 1))  # noqa: E731
    assert pp.convert_line(nb(3), 3.5, 5.5, "REB", phi=2.0) == pytest.approx(nb(5), abs=1e-6)
    assert pp.convert_line(0.47, 7.5, 7.5, "AST") == pytest.approx(0.47, abs=1e-6)


# --- inference --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("p,df,t", [(0.975, 10, 2.2281), (0.995, 19, 2.8609), (0.975, 1, 12.7062), (0.95, 5, 2.0150)])
def test_t_quantile_against_tables(p, df, t):
    assert pp.t_quantile(p, df) == pytest.approx(t, abs=2e-3)


def test_cluster_interval_by_hand():
    # x = [1, 3] | [5]: mean 3, day sums of residuals -2 and +2, SE = sqrt(2/1 * 8) / 3 = 4/3
    r = pp.cluster_ci([("d1", 1.0), ("d1", 3.0), ("d2", 5.0)])
    t = pp.t_quantile(1 - 0.05 / 18, 1)
    assert (r.mean, r.n, r.days) == (3.0, 3, 2)
    assert r.hi - r.mean == pytest.approx(t * 4 / 3)
    assert r.mean - r.lo == pytest.approx(t * 4 / 3)
    one = pp.cluster_ci([("d1", 1.0), ("d1", 3.0)])
    assert (one.lo, one.hi) == (None, None)


# --- decision rule ----------------------------------------------------------------------------------------------


def rows(ev, days=20, per_day=6, ev_power=None, book="fanduel", br=0, br_ev=None, keep=0.03, valid=lambda i: True):
    """Invented graded entries: ev +/- noise per day; the first `br` of each day come from BetRivers."""
    out = []
    for d in range(days):
        noise = 0.004 if d % 2 else -0.004
        for i in range(per_day):
            is_br = i < br
            e = (br_ev if is_br and br_ev is not None else ev) + noise
            ok = valid(i)
            out.append(
                pp.Graded(
                    day=f"2027-01-{d + 1:02d}", stat="REB", book="betrivers" if is_br else book,
                    ev_mult=e if ok else None, ev_power=(e if ev_power is None else ev_power + noise) if ok else None,
                    ev_entry_power=keep,
                )
            )
    return out


def daily(days=20, scheduled=77, captured=77, pairs=100, covered=95):
    return {
        f"2027-01-{d + 1:02d}": pp.DayHealth(scheduled=scheduled, captured=captured, pairs=pairs, covered=covered)
        for d in range(days)
    }


def decide(r, health=None, window_closed=False):
    return pp.decide_stat(r, health if health is not None else daily(), window_closed)


def test_pass_at_first_look_is_final():
    res = decide(rows(0.03))
    assert (res["status"], res["closed"], len(res["looks"])) == ("PASS", True, 1)
    look = res["looks"][0]
    assert (look["look"], look["min_days"], look["n_used"], look["game_days"]) == (30, 10, 60, 10)
    # ten bad days later do not reopen it
    later = rows(0.03, days=10) + [pp.replace(x, ev_mult=-0.5, ev_power=-0.5) for x in rows(0.03) if x.day > "2027-01-10"]
    assert decide(later)["status"] == "PASS"


def test_discard_continue_and_close_without_evidence():
    assert decide(rows(-0.03))["status"] == "DISCARD"
    flat = rows(0.0)
    assert decide([x for x in flat if x.day <= "2027-01-10"], daily(10))["status"] == "CONTINUE"
    res = decide(flat)
    assert [k["decision"] for k in res["looks"]] == ["CONTINUE", "CONTINUE", "CLOSED_NO_EVIDENCE"]
    assert res["closed"] is True


def test_sample_needs_entries_and_days():
    assert decide(rows(0.03, days=9, per_day=50), daily(9))["status"] == "insufficient_sample"
    assert decide(rows(0.03, days=14, per_day=2), daily(14))["status"] == "insufficient_sample"
    res = decide(rows(0.03, days=15, per_day=2), daily(15))
    assert (res["status"], res["looks"][0]["n_used"], res["looks"][0]["game_days"]) == ("PASS", 30, 15)
    # entries without a close do not count toward 30
    res = decide(rows(0.03, days=10, per_day=3, valid=lambda i: i > 0), daily(10))
    assert res["status"] == "insufficient_sample"


def test_a_game_day_without_entries_still_counts_as_a_day():
    r = [x for x in rows(0.03, days=10) if x.day != "2027-01-04"]
    look = decide(r, daily(10))["looks"][0]
    assert (look["game_days"], look["ev_multiplicative"]["days"]) == (10, 9)


def test_power_and_betrivers_can_veto():
    power = decide(rows(0.03, ev_power=0.0))
    assert [k["decision"] for k in power["looks"]] == ["METHOD_OR_BOOK_ARTIFACT"] * 3
    assert (power["status"], power["closed"]) == ("METHOD_OR_BOOK_ARTIFACT", True)
    weak = decide(rows(0.03, ev_power=0.001))  # positive mean with power, but its lower bound is not
    assert weak["looks"][0]["without_betrivers"]["mean_ev_power"] > 0
    assert weak["looks"][0]["decision"] == "METHOD_OR_BOOK_ARTIFACT"
    only_br = decide(rows(-0.001, per_day=8, br=6, br_ev=0.05))
    assert only_br["looks"][0]["ev_multiplicative"]["ci"][0] > 0
    assert only_br["status"] == "METHOD_OR_BOOK_ARTIFACT"
    assert decide(rows(0.03, br=6))["status"] == "METHOD_OR_BOOK_ARTIFACT"  # nothing left without BetRivers


@pytest.mark.parametrize(
    "kwargs,flag",
    [
        (dict(ev=0.03, br=2, br_ev=0.02), "ELIGIBLE"),
        (dict(ev=0.03, br=2, br_ev=-0.01), "BETRIVERS_BIASED"),
        (dict(ev=0.03, br=2, br_ev=0.02, keep=0.01), "BETRIVERS_BIASED"),
        (dict(ev=0.03), "INSUFFICIENT_SAMPLE"),
    ],
)
def test_betrivers_flag(kwargs, flag):
    assert decide(rows(**kwargs))["looks"][0]["betrivers"]["flag"] == flag


@pytest.mark.parametrize(
    "health,r,reason",
    [
        (daily(captured=69), None, "captures"),
        (daily(covered=79), None, "coverage"),
        (daily(), rows(0.03, per_day=8, valid=lambda i: i > 0), "missing_close"),
    ],
)
def test_preconditions_block_the_look(health, r, reason):
    res = decide(r or rows(0.03), health)
    assert [k["decision"] for k in res["looks"]] == ["FAIL_PRECONDITIONS"] * 3
    assert res["looks"][0]["failed_preconditions"] == [reason]
    assert (res["status"], res["closed"]) == ("CLOSED_NO_EVIDENCE", True)


def test_exact_precondition_limits_pass():
    h = daily(scheduled=100, captured=90, covered=80)
    assert decide(rows(0.03, per_day=10, valid=lambda i: i > 0), h)["status"] == "PASS"


def test_failed_first_look_can_pass_later():
    h = daily()
    for d in list(h)[:3]:
        h[d] = pp.DayHealth(scheduled=77, captured=40, pairs=100, covered=95)
    assert [k["decision"] for k in decide(rows(0.03), h)["looks"]] == ["FAIL_PRECONDITIONS", "PASS"]


def test_window_end_closes_undecided_stats():
    r = [x for x in rows(0.0) if x.day <= "2027-01-12"]
    assert decide(r, daily(12), window_closed=True)["status"] == "CLOSED_NO_EVIDENCE"
    assert decide(r[:5], daily(2), window_closed=True)["status"] == "CLOSED_NO_EVIDENCE"


# --- end to end from files --------------------------------------------------------------------------------------


def write_pilot(root: Path, days=10, games=4, close_p=0.5, skip=lambda d, g, m: False, box_min=30, thin=0):
    """Invented season slice: one BetRivers-free outlier per game (betmgm over 2.10 on a 50% consensus)."""
    (root / "captures").mkdir(parents=True)
    listing, box = [], {}
    books = ("draftkings", "fanduel", "betrivers", "thescorebet", "hardrock", "bovada")
    for d in range(days):
        for g in range(games):
            tip, ev = TIP + timedelta(days=d), f"secret-event-{d}-{g}"
            listing.append({"event_id": ev, "commence_time": (tip - LISTED).isoformat(), "status": "final", "tipoff": tip.isoformat()})
            box[ev] = {"Ana Prueba": {"min": box_min, "PTS": 25 if g % 2 else 10, "REB": 5, "AST": 5}}
            for m in [60 * k for k in range(10, 0, -1)] + [15]:
                if skip(d, g, m):
                    continue
                q = field(0.5 if m > 15 else close_p + 0.002 * (d % 2), books=books)
                q[("betmgm", PTS, "Ana Prueba")] = [(20.5, 2.10, 1.75)]
                q |= field(0.5, 9.5, books=books[:thin], player="Beto Prueba")
                name = root / "captures" / f"{ev}-{m}.json.gz"
                name.write_bytes(gzip.compress(json.dumps(payload(q, tip - timedelta(minutes=m), tip, ev)).encode()))
    (root / "games.json").write_text(json.dumps(listing))
    (root / "boxscores.json").write_text(json.dumps(box))
    return root


AS_OF = datetime(2027, 1, 20, tzinfo=timezone.utc)


def test_end_to_end_pass_and_isolated_stats(tmp_path):
    res = pp.evaluate(pp.load_inputs(write_pilot(tmp_path / "d")), as_of=AS_OF)
    assert {s: res["stats"][s]["status"] for s in ("PTS", "REB", "AST")} == {
        "PTS": "PASS", "REB": "insufficient_sample", "AST": "insufficient_sample",
    }
    look = res["stats"]["PTS"]["looks"][0]
    assert look["n_used"] == 40
    assert look["ev_multiplicative"]["mean"] == pytest.approx(0.501 * 2.10 - 1, abs=1e-4)
    info = res["stats"]["PTS"]["informative_never_decides"]
    assert info["by_book"] == {"betmgm": {"n": 40, "mean_ev": pytest.approx(0.0521, abs=1e-4)}}
    assert info["still_there_next_capture"]["share"] == 1.0
    assert info["results"] == {
        "n": 40, "win_rate": 0.5, "mean_close_prob": pytest.approx(0.501), "roi": pytest.approx(0.05),
    }


def test_output_has_only_aggregates(tmp_path, capsys):
    out = tmp_path / "res.json"
    assert pp.main(["--data", str(write_pilot(tmp_path / "d")), "--out", str(out), "--as-of", AS_OF.isoformat()]) == 0
    text = out.read_text() + capsys.readouterr().out
    assert "Ana Prueba" not in text and "secret-event" not in text and "2.1," not in text
    assert json.loads(out.read_text())["gate"] == "NBA-PROPS-PILOT"


def test_dnp_and_postponed_are_left_out(tmp_path):
    data = pp.load_inputs(write_pilot(tmp_path / "a", box_min=0))
    res = pp.evaluate(data, as_of=AS_OF)["stats"]["PTS"]
    assert (res["status"], res["counts"]["void_dnp"], res["counts"]["entries"]) == ("insufficient_sample", 40, 0)
    root = write_pilot(tmp_path / "b")
    games = json.loads((root / "games.json").read_text())
    for g in games[:4]:
        g["status"] = "postponed"
    (root / "games.json").write_text(json.dumps(games))
    res = pp.evaluate(pp.load_inputs(root), as_of=AS_OF)
    assert res["window"]["complete_game_days"] == 9
    assert res["stats"]["PTS"]["counts"]["entries"] == 36


def test_player_missing_from_box_score(tmp_path):
    root = write_pilot(tmp_path / "a", days=1)
    box = json.loads((root / "boxscores.json").read_text())
    first = sorted(box)[0]
    box[first] = {"Otra Persona": {"min": 20, "PTS": 1, "REB": 1, "AST": 1}}
    (root / "boxscores.json").write_text(json.dumps(box))
    with pytest.raises(ValueError, match="aliases.json"):  # priced at the close but absent: probably a name mismatch
        pp.evaluate(pp.load_inputs(root), as_of=AS_OF)
    (root / "aliases.json").write_text(json.dumps({"did_not_play": [[first, "Ana Prueba"]]}))
    assert pp.evaluate(pp.load_inputs(root), as_of=AS_OF)["stats"]["PTS"]["counts"]["void_dnp"] == 1
    (root / "aliases.json").write_text(json.dumps({"names": {"Ana Prueba": "Otra Persona"}}))
    assert pp.evaluate(pp.load_inputs(root), as_of=AS_OF)["stats"]["PTS"]["counts"]["entries"] == 4


def test_missing_captures_and_close_are_counted(tmp_path):
    root = write_pilot(tmp_path / "a", skip=lambda d, g, m: g == 0 and m in (15, 600, 540))
    res = pp.evaluate(pp.load_inputs(root), as_of=AS_OF)["stats"]["PTS"]
    look = res["looks"][0]
    assert look["preconditions"]["capture_share"] == pytest.approx(1 - 3 / 44, abs=1e-4)
    assert look["preconditions"]["missing_close_share"] == pytest.approx(0.25)
    assert look["decision"] == "FAIL_PRECONDITIONS"
    # a whole game without files still counts as 11 missing captures
    root = write_pilot(tmp_path / "b", skip=lambda d, g, m: g == 0)
    look = pp.evaluate(pp.load_inputs(root), as_of=AS_OF)["stats"]["PTS"]["looks"][0]
    assert look["preconditions"]["capture_share"] == pytest.approx(0.75)


@pytest.mark.parametrize("thin,share,decision", [(4, 0.5, "FAIL_PRECONDITIONS"), (5, 1.0, "PASS")])
def test_coverage_needs_five_two_sided_books(tmp_path, thin, share, decision):
    look = pp.evaluate(pp.load_inputs(write_pilot(tmp_path / "a", thin=thin)), as_of=AS_OF)["stats"]["PTS"]["looks"][0]
    assert (look["preconditions"]["coverage_share"], look["decision"]) == (share, decision)


def test_only_complete_days_and_window(tmp_path):
    root = write_pilot(tmp_path / "a")
    games = json.loads((root / "games.json").read_text())
    games[-1]["status"] = "scheduled"
    (root / "games.json").write_text(json.dumps(games))
    res = pp.evaluate(pp.load_inputs(root), as_of=AS_OF)
    assert (res["window"]["complete_game_days"], res["stats"]["PTS"]["status"]) == (9, "insufficient_sample")
    # 30 calendar days from the first capture (Jan 4 ET): Feb 2 is the last one
    games[-1]["status"] = "final"
    (root / "games.json").write_text(json.dumps(games))
    data = pp.load_inputs(root)
    feb = lambda d: datetime(2027, 2, d, 6, tzinfo=timezone.utc)  # noqa: E731
    assert pp.evaluate(data, as_of=feb(2))["stats"]["REB"]["status"] == "insufficient_sample"
    assert pp.evaluate(data, as_of=feb(3))["stats"]["REB"]["status"] == "CLOSED_NO_EVIDENCE"


def test_games_after_the_window_do_not_count(tmp_path):
    root = write_pilot(tmp_path / "a", days=32, games=1)
    res = pp.evaluate(pp.load_inputs(root), as_of=datetime(2027, 3, 1, tzinfo=timezone.utc))
    assert res["window"]["complete_game_days"] == 30


def test_input_guards(tmp_path):
    root = write_pilot(tmp_path / "a", days=1)
    data = pp.load_inputs(root)
    data.games.pop()
    with pytest.raises(ValueError, match="games.json"):
        pp.evaluate(data, as_of=AS_OF)
    old = tmp_path / "b"
    (old / "captures").mkdir(parents=True)
    tip = datetime(2026, 12, 23, 0, 10, tzinfo=timezone.utc)
    (old / "captures" / "x.json").write_text(json.dumps(payload(field(), tip - timedelta(hours=5), tip)))
    (old / "games.json").write_text("[]")
    (old / "boxscores.json").write_text("{}")
    with pytest.raises(ValueError, match="before the amendment"):  # step 0 and audit data never enter the pilot
        pp.evaluate(pp.load_inputs(old), as_of=AS_OF)


def test_final_games_need_the_real_tip(tmp_path):
    root = write_pilot(tmp_path / "a")
    games = json.loads((root / "games.json").read_text())
    for g in games[::4]:
        g["tipoff"] = None
    (root / "games.json").write_text(json.dumps(games))
    look = pp.evaluate(pp.load_inputs(root), as_of=AS_OF)["stats"]["PTS"]["looks"][0]
    assert (look["preconditions"]["missing_close_share"], look["decision"]) == (0.25, "FAIL_PRECONDITIONS")
    del games[0]["tipoff"]
    (root / "games.json").write_text(json.dumps(games))
    with pytest.raises(ValueError, match="tipoff"):
        pp.evaluate(pp.load_inputs(root), as_of=AS_OF)


def test_merged_event_keeps_its_captures(tmp_path):
    root = write_pilot(tmp_path / "a", days=1, games=1)
    for f in (root / "captures").iterdir():
        raw = json.loads(gzip.decompress(f.read_bytes()))
        if "-600." in f.name or "-540." in f.name:
            raw["data"]["id"] = "old"
        else:
            raw["data"]["merged_from_event_ids"] = ["old"]
        f.write_bytes(gzip.compress(json.dumps(raw).encode()))
    assert pp.check_rehearsal(pp.load_inputs(root))["capture_share"] == 1.0


# --- rehearsal: operation only ----------------------------------------------------------------------------------


NINE = {(b, m, "Ana Prueba"): [(20.5, *two_way(0.5))] for b in pp.BOOKS for m in pp.STATS}


def write_rehearsal(root, games=3, skip=lambda g, m: False, quotes=NINE, tipoff=TIP):
    (root / "captures").mkdir(parents=True)
    ids = [f"ev{g}" for g in range(games)]
    for ev in ids:
        for m in [60 * k for k in range(10, 0, -1)] + [15]:
            if not skip(ev, m):
                (root / "captures" / f"{ev}-{m}.json").write_text(json.dumps(payload(quotes, TIP - timedelta(minutes=m), TIP, ev)))
    row = {"commence_time": (TIP - LISTED).isoformat(), "status": "final", "tipoff": tipoff.isoformat()}
    (root / "games.json").write_text(json.dumps([{"event_id": ev, **row} for ev in ids]))
    (root / "boxscores.json").write_text(json.dumps({ev: {"Ana Prueba": {"min": 30, "PTS": 1, "REB": 1, "AST": 1}} for ev in ids}))
    return pp.load_inputs(root)


def test_rehearsal_passes_and_shows_no_value_of_any_entry(tmp_path):
    res = pp.check_rehearsal(write_rehearsal(tmp_path / "a", quotes=NINE | {("fanduel", PTS, "Ana Prueba"): [(20.5, 2.6, 1.5)]}))
    assert (res["decision"], res["failed"], res["games"]) == ("PASS", [], 3)
    assert res["coverage_share"] == {"PTS": 1.0, "REB": 1.0, "AST": 1.0}
    assert not re.search(r"ev_|clv|entries|roi|win_rate", json.dumps(res))


@pytest.mark.parametrize("change,reason", [
    ({"games": 2}, "games"),
    ({"skip": lambda ev, m: m >= 540}, "captures"),  # 27 of 33
    ({"skip": lambda ev, m: ev == "ev0" and m == 15}, "close"),
    ({"tipoff": TIP + timedelta(minutes=40)}, "close"),
    ({"quotes": {k: v for k, v in NINE.items() if k[1] != REB or k[0] in pp.BOOKS[:4]}}, "coverage"),
    ({"quotes": {k: v for k, v in NINE.items() if k[0] != "pinnacle"}}, "books"),
])
def test_rehearsal_fails_for_each_operational_reason(tmp_path, change, reason):
    res = pp.check_rehearsal(write_rehearsal(tmp_path / "a", **change))
    assert res["decision"] == "FAIL" and reason in res["failed"]


def test_rehearsal_waits_for_the_day_to_end(tmp_path):
    data = write_rehearsal(tmp_path / "a")
    data.games[0]["status"] = "scheduled"
    with pytest.raises(ValueError, match="not final"):
        pp.check_rehearsal(data)


def test_bettable_books_are_informative_and_must_predate_the_pilot(tmp_path):
    root = write_pilot(tmp_path / "a")
    path = root / "bettable_books.json"
    status = lambda: pp.evaluate(pp.load_inputs(root), as_of=AS_OF)  # noqa: E731
    assert status()["bettable_books"]["status"] == "not_recorded"
    path.write_text(json.dumps({"recorded_at": "2027-01-10T00:00:00Z", "books": ["betmgm"]}))
    assert status()["bettable_books"]["status"] == "recorded_late"
    path.write_text(json.dumps({"recorded_at": "2027-01-01T00:00:00Z", "books": ["fanduel"]}))
    res = status()
    assert res["bettable_books"] == {"status": "ok", "books": ["fanduel"]}
    assert res["stats"]["PTS"]["informative_never_decides"]["bettable_books"]["n"] == 0
    assert res["stats"]["PTS"]["status"] == "PASS"  # never decides


# --- the script follows the closed document ---------------------------------------------------------------------


def test_constants_match_the_document():
    doc = GATE_DOC.read_text(encoding="utf-8")
    amendment = doc[doc.index("## 11. Enmienda 1"):]
    books = re.search(r"\*\*Lista fija de 9 casas\*\*.*?: (.*?)\.\n", amendment).group(1)
    assert tuple(re.findall(r"`(\w+)`", books)) == pp.BOOKS and len(pp.BOOKS) == 9
    assert "PTS 3.3, REB 1.5, AST 1.35" in doc and pp.PHI == {"PTS": 3.3, "REB": 1.5, "AST": 1.35}
    assert "30, 60 y 120 entradas" in doc and "10, 15 y 20 días" in doc
    assert pp.LOOKS == ((30, 10), (60, 15), (120, 20))
    assert "0.05 / (3 estadísticas × 3 revisiones)" in doc and pp.ALPHA == pytest.approx(0.05 / 9)
    assert (pp.MIN_EV, pp.MIN_CONSENSUS_BOOKS, pp.MAX_QUOTE_AGE_MIN, pp.WINDOW_DAYS) == (0.02, 4, 10.0, 30)
    assert pp.REGISTERED_AT == "2026-12-24T03:30:00+00:00" and "2026-12-24 a las 03:30Z" in doc
    stamp = datetime.fromisoformat(pp.AMENDED_AT)
    assert stamp.strftime("%Y-%m-%d a las %H:%MZ") in amendment and stamp.strftime("%Y-%m-%d a las %H:%MZ") in doc[:600]
    assert "`commence_time` + 10 minutos" in amendment and pp.START_DELAY_MIN == 10.0
    assert "30 minutos anteriores al salto real" in amendment and pp.MAX_CLOSE_TO_TIP_MIN == 30.0
    assert "3 partidos o más" in amendment and pp.MIN_REHEARSAL_GAMES == 3
