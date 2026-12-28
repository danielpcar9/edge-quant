"""
Pre-registered NBA player props pilot: does a price/line outside the other books' consensus keep value at their close?

The rule is fixed in validation/nba_props_pilot_gate.md (registered 2026-12-24, amended before the first capture to
use PropLine, §11) and that document wins over this script. It only reads files: no network, no database, no production import, no picks. It decides PTS, REB and AST
separately with the EV against the other books' no-vig close; CLV, ROI and every breakdown are informative.

Input folder (private, never inside this public repo):
    captures/**/*.json[.gz]  {"captured_at": ISO, "data": <PropLine v1 event odds, American>}, one file per capture;
                             a failed request must leave no file, so it counts as a missing capture
    games.json               [{"event_id", "commence_time", "status": "final" | "scheduled" | "postponed", "tipoff"}],
                             EVERY NBA game of the window, also the ones without captures; "tipoff" = real time of the
                             first play, required in final games (null = unknown, so the game has no valid close)
                             (scripts/build_nba_props_inputs.py writes this file and the next one from ESPN)
    boxscores.json           {event_id: {player: {"min", "PTS", "REB", "AST"}}} for every final game
    aliases.json             optional {"names": {odds name: box score name}, "did_not_play": [[event_id, odds name]]}
    context.json             optional, scripts/build_nba_props_context.py: what was known about the player when each entry
                             was taken. Descriptive groups of each look only (§12); it never decides
    bettable_books.json      optional {"recorded_at": ISO, "books": [...]}, informative breakdown only

The output has aggregates only (no players, games or prices), so it can be published.

Usage:
    .venv/bin/python scripts/eval_nba_props_pilot.py --data /private/props [--out validation/nba_props_pilot_results.json]
    .venv/bin/python scripts/eval_nba_props_pilot.py --data /private/rehearsal --rehearsal   # operation only, no value
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ingestors.injuries import _normalize_player_key  # noqa: E402

GATE_ID = "NBA-PROPS-PILOT"
REGISTERED_AT = "2026-12-24T03:30:00+00:00"
AMENDED_AT = "2026-12-28T01:34:00+00:00"  # nothing captured before counts
STATS = {"player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST"}
BOOKS = (
    "draftkings", "fanduel", "betmgm", "betrivers", "thescorebet", "hardrock", "fliff", "bovada", "pinnacle",
)  # PropLine keys, fixed for the whole pilot; betparx (= betrivers) and ballybet are out
START_DELAY_MIN = 10.0  # the source lists the nominal time; the pilot's start is this much later
METHODS = ("multiplicative", "power")
MAX_QUOTE_AGE_MIN = 10.0
MIN_CONSENSUS_BOOKS = 4
MIN_EV = 0.02
ENTRY_SLOTS_H = tuple(range(10, 0, -1))
SLOT_TOLERANCE_MIN = 5.0
CLOSE_WINDOW_MIN = (5.0, 20.0)
MAX_CLOSE_TO_TIP_MIN = 30.0
SLOTS_PER_GAME = len(ENTRY_SLOTS_H) + 1
PHI = {"PTS": 3.3, "REB": 1.5, "AST": 1.35}
LOOKS = ((30, 10), (60, 15), (120, 20))  # (entries with a valid close, ET game days)
ALPHA = 0.05 / (3 * len(LOOKS))
MAX_MISSING_CLOSE = 0.10
MAX_MISSING_CAPTURES = 0.10
MIN_COVERAGE = 0.80
COVERAGE_BOOKS = 5
MIN_BETRIVERS_ENTRIES = 10
MIN_BETRIVERS_KEEP = 0.5
WINDOW_DAYS = 30
MIN_REHEARSAL_GAMES = 3
ET = ZoneInfo("America/New_York")
EPS = 1e-9

Key = tuple[str, str]  # (player id, stat)


# --- no-vig and conversion --------------------------------------------------------------------------------------


def _bisect(increasing: Callable[[float], float], lo: float, hi: float) -> float:
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if increasing(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def devig_over(over: float, under: float, method: str) -> float:
    a, b = 1.0 / over, 1.0 / under
    if method == "multiplicative":
        return a / (a + b)
    if method == "power":
        return a ** _bisect(lambda k: 1.0 - (a**k + b**k), 1e-6, 64.0)
    raise ValueError(f"unknown no-vig method: {method}")


def _count_sf(mean: float, line: float, phi: float) -> float:
    """P(X > line) for a count with variance phi * mean (Poisson at phi = 1, negative binomial above)."""
    ks = range(math.floor(line) + 1)
    if phi == 1.0:
        return 1.0 - sum(math.exp(-mean + k * math.log(mean) - math.lgamma(k + 1)) for k in ks)
    r, q = mean / (phi - 1.0), 1.0 / phi
    return 1.0 - sum(
        math.exp(math.lgamma(k + r) - math.lgamma(r) - math.lgamma(k + 1) + r * math.log(q) + k * math.log(1.0 - q))
        for k in ks
    )


def convert_line(p_over: float, from_line: float, to_line: float, stat: str, phi: float | None = None) -> float:
    """P(over to_line) under the count distribution that gives p_over at from_line. Price conversion, not a projection."""
    if from_line == to_line:
        return p_over
    phi = PHI[stat] if phi is None else phi
    mean = _bisect(lambda m: _count_sf(m, from_line, phi) - p_over, 1e-3, 200.0)
    return _count_sf(mean, to_line, phi)


# --- captures ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Quote:
    line: float
    over: float
    under: float


@dataclass(frozen=True)
class Capture:
    event_id: str
    at: datetime
    commence: datetime  # the pilot's start: listed time + START_DELAY_MIN
    slot: int | str | None  # 10..1 = hours to tip, "close", or None (off the grid: ignored)
    quotes: dict[Key, dict[str, Quote]]
    listed: set[Key]  # pairs that at least one book of the panel publishes, two-sided or not
    names: dict[str, set[str]]  # player id -> how the books spell the name
    merged_from: tuple[str, ...] = ()  # older ids of the same game


def _utc(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(f"timestamp without time zone: {value}")
    return dt.astimezone(timezone.utc)


def _slot(at: datetime, commence: datetime) -> int | str | None:
    minutes = (commence - at).total_seconds() / 60.0
    if CLOSE_WINDOW_MIN[0] <= minutes <= CLOSE_WINDOW_MIN[1]:
        return "close"
    for h in ENTRY_SLOTS_H:
        if abs(minutes - 60.0 * h) <= SLOT_TOLERANCE_MIN:
            return h
    return None


def decimal_price(american: float) -> float:
    if abs(american) < 100:
        raise ValueError(f"price {american} is not an American price")
    return 1.0 + (american / 100.0 if american > 0 else 100.0 / -american)


def parse_capture(raw: dict[str, Any]) -> Capture:
    data = raw["data"]
    if "bookmakers" not in data:
        raise ValueError("capture without 'bookmakers': a failed request must not be stored as a capture")
    at = _utc(raw["captured_at"])
    commence = _utc(data["commence_time"]) + timedelta(minutes=START_DELAY_MIN)
    quotes: dict[Key, dict[str, Quote]] = defaultdict(dict)
    listed: set[Key] = set()
    names: dict[str, set[str]] = defaultdict(set)
    for bk in data["bookmakers"]:
        if bk["key"] not in BOOKS:
            continue
        for market in bk["markets"]:
            stat = STATS.get(market["key"])
            if stat is None or market.get("suspended_at") or market.get("period"):
                continue
            sides: dict[tuple[str, float], dict[str, float]] = defaultdict(dict)
            for o in market["outcomes"]:
                if o.get("point") is None:
                    continue
                name = re.sub(r"\s*\([^)]*\)$", "", o["description"])  # some books add the team: "Name (IND)"
                player = o.get("player_id") or name
                names[player].add(name)
                listed.add((player, stat))
                sides[player, float(o["point"])][o["name"]] = decimal_price(float(o["price"]))
            if (at - _utc(market["last_update"])).total_seconds() / 60.0 >= MAX_QUOTE_AGE_MIN:
                continue
            for (player, line), s in sorted(sides.items()):  # ascending line, so a tie keeps the lower one
                if line % 1 != 0.5 or "Over" not in s or "Under" not in s:
                    continue
                new, old = Quote(line, s["Over"], s["Under"]), quotes[player, stat].get(bk["key"])
                if old is None or _off_centre(new) < _off_centre(old) - EPS:
                    quotes[player, stat][bk["key"]] = new
    return Capture(
        event_id=data["id"], at=at, commence=commence, slot=_slot(at, commence),
        quotes={k: v for k, v in quotes.items() if v}, listed=listed, names=dict(names),
        merged_from=tuple(data.get("merged_from_event_ids") or ()),
    )


def _off_centre(q: Quote) -> float:
    return abs(devig_over(q.over, q.under, "multiplicative") - 0.5)


def consensus(quotes: dict[str, Quote], evaluated: str, method: str) -> dict[float, float]:
    """line -> median no-vig P(over) of the OTHER books, only where at least four of them quote that line."""
    by_line: dict[float, list[float]] = defaultdict(list)
    for book, q in quotes.items():
        if book != evaluated:
            by_line[q.line].append(devig_over(q.over, q.under, method))
    return {line: median(ps) for line, ps in by_line.items() if len(ps) >= MIN_CONSENSUS_BOOKS}


# --- entries ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Entry:
    key: Key
    book: str
    side: str
    line: float
    price: float
    quote: Quote
    kind: str  # "price" | "line"
    consensus_line: float
    ev: float
    p_consensus: dict[str, float]  # method -> P(side) at consensus_line when the entry was taken
    hours_to_tip: int | None
    taken_at: datetime
    still_there: bool | None = None

    @property
    def stat(self) -> str:
        return self.key[1]


def _side(p_over: float, side: str) -> float:
    return p_over if side == "Over" else 1.0 - p_over


def find_triggers(cap: Capture, method: str = "multiplicative") -> dict[Key, Entry]:
    """Best trigger per player and stat in one capture: highest EV, then the book in alphabetical order."""
    out: dict[Key, Entry] = {}
    for key, quotes in cap.quotes.items():
        best: Entry | None = None
        for book in sorted(quotes):
            q = quotes[book]
            fair = {m: consensus(quotes, book, m) for m in METHODS}
            for side, price in (("Over", q.over), ("Under", q.under)):
                for line, p_over in sorted(fair[method].items()):
                    if line != q.line and (line > q.line) != (side == "Over"):
                        continue  # the evaluated book offers the worse line: nothing can be concluded without a model
                    ev = _side(p_over, side) * price - 1.0
                    if ev < MIN_EV - EPS or (best is not None and ev <= best.ev + EPS):
                        continue
                    best = Entry(
                        key=key, book=book, side=side, line=q.line, price=price, quote=q,
                        kind="price" if line == q.line else "line", consensus_line=line, ev=ev,
                        p_consensus={m: _side(fair[m][line], side) for m in METHODS},
                        hours_to_tip=cap.slot if isinstance(cap.slot, int) else None, taken_at=cap.at,
                    )
        if best is not None:
            out[key] = best
    return out


@dataclass
class Game:
    slots: set[int | str]
    close: Capture | None
    entries: dict[Key, Entry]
    entries_power: dict[Key, Entry]


def _is_before_tip(at: datetime, tipoff: datetime | None) -> bool:
    return tipoff is not None and timedelta(0) < tipoff - at <= timedelta(minutes=MAX_CLOSE_TO_TIP_MIN)


def build_game(captures: Iterable[Capture], tipoff: datetime | None) -> Game:
    """Grid captures of one game -> its entries. A repeated entry slot keeps the first capture; the close, the last one
    that the real tip-off confirms (a delay the source never listed leaves the game without a close)."""
    by_slot: dict[int | str, Capture] = {}
    for cap in sorted(captures, key=lambda c: c.at):
        if cap.slot == "close" and not _is_before_tip(cap.at, tipoff):
            continue
        if cap.slot is not None and (cap.slot == "close" or cap.slot not in by_slot):
            by_slot[cap.slot] = cap
    ordered = sorted(by_slot.values(), key=lambda c: c.at)
    entries: dict[str, dict[Key, Entry]] = {m: {} for m in METHODS}
    for i, cap in enumerate(ordered):
        if cap.slot == "close":
            continue
        for method in METHODS:
            for key, e in find_triggers(cap, method).items():
                if key not in entries[method]:
                    nxt = ordered[i + 1] if i + 1 < len(ordered) else None
                    entries[method][key] = replace(e, still_there=None if nxt is None else _still_there(e, nxt))
    return Game(set(by_slot), by_slot.get("close"), entries["multiplicative"], entries["power"])


def _still_there(e: Entry, cap: Capture) -> bool:
    q = cap.quotes.get(e.key, {}).get(e.book)
    return q is not None and q.line == e.line and (q.over if e.side == "Over" else q.under) >= e.price - EPS


# --- close ------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Close:
    p_side: float
    ev: float
    clv_pp: float
    drift_pp: float
    moved: bool


def price_close(e: Entry, close: Capture | None, method: str) -> Close | None:
    """The entry against the other books' no-vig close (None = no line with four of them)."""
    if close is None:
        return None
    quotes = close.quotes.get(e.key, {})
    fair = consensus(quotes, e.book, method)
    if not fair:
        return None
    line = e.line
    if line not in fair:
        n = Counter(q.line for b, q in quotes.items() if b != e.book)
        line = min(fair, key=lambda x: (-n[x], abs(x - e.line), x))
    p = _side(convert_line(fair[line], line, e.line, e.stat), e.side)
    entry_over = _side(e.p_consensus[method], e.side)  # back to P(over) at the entry's consensus line
    p_entry = _side(convert_line(entry_over, e.consensus_line, e.line, e.stat), e.side)
    taken = _side(devig_over(e.quote.over, e.quote.under, method), e.side)
    return Close(
        p_side=p, ev=p * e.price - 1.0, clv_pp=100.0 * (p - taken), drift_pp=100.0 * (p - p_entry), moved=line != e.line
    )


# --- inference --------------------------------------------------------------------------------------------------


def t_quantile(p: float, df: int) -> float:
    """Student t quantile for p > 0.5 (Simpson on the density after x = sqrt(df) * tan(u); no SciPy in this repo)."""
    log_c = math.lgamma((df + 1) / 2.0) - math.lgamma(df / 2.0) - 0.5 * math.log(math.pi)

    def cdf(t: float) -> float:
        n, h = 400, math.atan(t / math.sqrt(df)) / 400
        total = sum((1 if i in (0, n) else 4 if i % 2 else 2) * math.cos(i * h) ** (df - 1) for i in range(n + 1))
        return 0.5 + math.exp(log_c) * total * h / 3.0

    return _bisect(lambda t: cdf(t) - p, 0.0, 1e4)


@dataclass(frozen=True)
class Interval:
    mean: float
    n: int
    days: int
    lo: float | None
    hi: float | None

    def as_dict(self) -> dict[str, Any]:
        ci = None if self.lo is None or self.hi is None else [round(self.lo, 4), round(self.hi, 4)]
        return {"mean": round(self.mean, 4), "n": self.n, "days": self.days, "ci": ci}


def cluster_ci(values: list[tuple[str, float]]) -> Interval:
    """Mean of (day, value) rows with a day-clustered standard error and a t interval at 1 - ALPHA, G - 1 df."""
    n = len(values)
    mean = sum(v for _, v in values) / n
    resid: dict[str, float] = defaultdict(float)
    for day, v in values:
        resid[day] += v - mean
    g = len(resid)
    if g < 2:
        return Interval(mean, n, g, None, None)
    half = t_quantile(1.0 - ALPHA / 2.0, g - 1) * math.sqrt(g / (g - 1) * sum(r * r for r in resid.values())) / n
    return Interval(mean, n, g, mean - half, mean + half)


# --- decision rule, one stat at a time --------------------------------------------------------------------------


@dataclass(frozen=True)
class Graded:
    """One entry that was not voided. ev_* is None when it has no valid close."""

    day: str
    stat: str
    book: str
    ev_mult: float | None
    ev_power: float | None
    ev_entry_power: float


@dataclass(frozen=True)
class DayHealth:
    scheduled: int  # captures of the day's games
    captured: int
    pairs: int  # player-stat pairs of this stat in the closing captures
    covered: int  # ... with five or more two-sided books


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _betrivers(valid: list[Graded]) -> dict[str, Any]:
    br = [r for r in valid if r.book == "betrivers"]
    out: dict[str, Any] = {"n": len(br), "flag": "INSUFFICIENT_SAMPLE"}
    if len(br) >= MIN_BETRIVERS_ENTRIES:
        ev = _mean([float(r.ev_power) for r in br])  # type: ignore[arg-type]
        keep = sum(r.ev_entry_power >= MIN_EV - EPS for r in br) / len(br)
        biased = ev is None or ev <= 0.0 or keep < MIN_BETRIVERS_KEEP
        out |= {"mean_ev_power": round(ev or 0.0, 4), "entry_ev_kept_with_power": round(keep, 4)}
        out["flag"] = "BETRIVERS_BIASED" if biased else "ELIGIBLE"
    return out


def _evaluate_look(i: int, used_days: list[str], rows: list[Graded], health: dict[str, DayHealth]) -> dict[str, Any]:
    entries_needed, days_needed = LOOKS[i]
    valid = [r for r in rows if r.ev_mult is not None]
    mult = cluster_ci([(r.day, float(r.ev_mult)) for r in valid])  # type: ignore[arg-type]
    power = cluster_ci([(r.day, float(r.ev_power)) for r in valid])  # type: ignore[arg-type]
    rest = [r for r in valid if r.book != "betrivers"]
    rest_mult = _mean([float(r.ev_mult) for r in rest])  # type: ignore[arg-type]
    rest_power = _mean([float(r.ev_power) for r in rest])  # type: ignore[arg-type]

    hs = [health[d] for d in used_days]
    scheduled, pairs = sum(h.scheduled for h in hs), sum(h.pairs for h in hs)
    missing_close = 1.0 - len(valid) / len(rows)
    captured = sum(h.captured for h in hs) / scheduled if scheduled else 0.0
    coverage = sum(h.covered for h in hs) / pairs if pairs else 0.0
    failed = []
    if missing_close > MAX_MISSING_CLOSE + EPS:
        failed.append("missing_close")
    if 1.0 - captured > MAX_MISSING_CAPTURES + EPS:
        failed.append("captures")
    if coverage < MIN_COVERAGE - EPS:
        failed.append("coverage")

    last = i == len(LOOKS) - 1
    if failed:
        decision = "FAIL_PRECONDITIONS"
    elif mult.lo is not None and mult.lo > 0.0:
        holds = power.lo is not None and power.lo > 0.0 and (rest_mult or 0.0) > 0.0 and (rest_power or 0.0) > 0.0
        decision = "PASS" if holds else "METHOD_OR_BOOK_ARTIFACT"
    elif mult.hi is not None and mult.hi < 0.0:
        decision = "DISCARD"
    else:
        decision = "CLOSED_NO_EVIDENCE" if last else "CONTINUE"
    return {
        "look": entries_needed,
        "min_days": days_needed,
        "n_used": len(valid),
        "game_days": len(used_days),
        "last_day": used_days[-1],
        "ev_multiplicative": mult.as_dict(),
        "ev_power": power.as_dict(),
        "without_betrivers": {
            "n": len(rest),
            "mean_ev_multiplicative": None if rest_mult is None else round(rest_mult, 4),
            "mean_ev_power": None if rest_power is None else round(rest_power, 4),
        },
        "betrivers": _betrivers(valid),
        "preconditions": {
            "missing_close_share": round(missing_close, 4),
            "capture_share": round(captured, 4),
            "coverage_share": round(coverage, 4),
        },
        "failed_preconditions": failed,
        "decision": decision,
    }


def decide_stat(rows: list[Graded], health: dict[str, DayHealth], window_closed: bool) -> dict[str, Any]:
    """Apply the closed rule to one stat. `health` has every complete ET game day; the first final decision stands."""
    looks: list[dict[str, Any]] = []
    status, closed = "insufficient_sample", False
    days = sorted(health)
    valid_by_day = Counter(r.day for r in rows if r.ev_mult is not None)
    for i, (entries_needed, days_needed) in enumerate(LOOKS):
        n_days, n = 0, 0
        while n_days < len(days) and (n < entries_needed or n_days < days_needed):
            n += valid_by_day[days[n_days]]
            n_days += 1
        if n < entries_needed or n_days < days_needed:
            break
        used = days[:n_days]
        res = _evaluate_look(i, used, [r for r in rows if r.day <= used[-1]], health)
        looks.append(res)
        status = res["decision"]
        closed = status in ("PASS", "DISCARD") or i == len(LOOKS) - 1
        if closed:
            break
    if not closed and window_closed:
        closed, status = True, "CLOSED_NO_EVIDENCE"
    if status == "FAIL_PRECONDITIONS" and closed:
        status = "CLOSED_NO_EVIDENCE"
    return {"status": status, "closed": closed, "looks": looks}


# --- whole pilot ------------------------------------------------------------------------------------------------


@dataclass
class Inputs:
    captures: list[Capture]
    games: list[dict[str, Any]]
    boxscores: dict[str, dict[str, dict[str, float]]]
    aliases: dict[str, Any] = field(default_factory=dict)
    bettable: dict[str, Any] | None = None
    context: dict[str, Any] | None = None


def _read_json(path: Path) -> Any:
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def load_inputs(root: Path) -> Inputs:
    files = sorted(p for p in (root / "captures").rglob("*") if p.name.endswith((".json", ".json.gz")))
    names = ("aliases.json", "bettable_books.json", "context.json")
    optional = {n: _read_json(root / n) if (root / n).exists() else None for n in names}
    return Inputs(
        captures=[parse_capture(_read_json(p)) for p in files],
        games=_read_json(root / "games.json"),
        boxscores=_read_json(root / "boxscores.json"),
        aliases=optional["aliases.json"] or {},
        bettable=optional["bettable_books.json"],
        context=optional["context.json"],
    )


@dataclass(frozen=True)
class _Settled:
    event_id: str
    entry: Entry
    day: str
    close: Close | None
    close_power: Close | None
    won: bool


def _box_line(data: Inputs, event_id: str, names: list[str], has_close: bool) -> dict[str, float] | None:
    """The player's box score line, or None when they did not play (the bet is void)."""
    if any([event_id, name] in data.aliases.get("did_not_play", []) for name in names):
        return None
    if event_id not in data.boxscores:
        raise ValueError(f"boxscores.json has no final game {event_id}")
    box = {_normalize_player_key(n): v for n, v in data.boxscores[event_id].items()}
    aliases = data.aliases.get("names", {})
    spellings = names + [aliases[n] for n in names if n in aliases]
    line = next((box[k] for k in map(_normalize_player_key, spellings) if k in box), None)
    if line is None and has_close:
        raise ValueError(
            f"{' / '.join(names)!r} was priced at the close of {event_id} but is not in its box score: "
            "add the box score name, or that the player did not play that game, to aliases.json"
        )
    return line if line is not None and float(line["min"]) > 0 else None


def _et_day(ts: datetime) -> date:
    return ts.astimezone(ET).date()


def _tipoff(game: dict[str, Any]) -> datetime | None:
    if "tipoff" not in game:
        raise ValueError(f"final game {game['event_id']} without 'tipoff' in games.json")
    return None if game["tipoff"] is None else _utc(game["tipoff"])


def _captures_by_game(captures: list[Capture]) -> dict[str, list[Capture]]:
    survivor = {old: c.event_id for c in captures for old in c.merged_from}
    out: dict[str, list[Capture]] = defaultdict(list)
    for c in captures:
        out[survivor.get(c.event_id, c.event_id)].append(c)
    return out


def _coverage(close: Capture | None) -> tuple[Counter[str], Counter[str]]:
    """Per stat, the pairs listed at the close and the ones with five or more two-sided books."""
    if close is None:
        return Counter(), Counter()
    return (
        Counter(stat for _, stat in close.listed),
        Counter(k[1] for k, q in close.quotes.items() if len(q) >= COVERAGE_BOOKS),
    )


def _bucket(items: list[_Settled], key: Callable[[_Settled], Any]) -> dict[str, Any]:
    groups: dict[str, list[float]] = defaultdict(list)
    for s in items:
        if s.close is not None:
            groups[str(key(s))].append(s.close.ev)
    return {k: {"n": len(v), "mean_ev": round(sum(v) / len(v), 4)} for k, v in sorted(groups.items())}


def _summary(items: list[_Settled]) -> dict[str, Any]:
    evs = [s.close.ev for s in items if s.close is not None]
    return {"n": len(evs), "mean_ev": None if not evs else round(sum(evs) / len(evs), 4)}


def context_groups(row: dict[str, Any]) -> dict[str, str]:
    """Fixed descriptive groups of one entry's context (§12). Anything missing is "unknown"."""
    rest = row.get("rest_days")
    rank = (row.get("opponent_allowed") or {}).get("rank")
    out = (row.get("injury_report") or {}).get("starters_out")
    minutes = row.get("minutes_last5") or []
    mean = sum(minutes) / len(minutes) if minutes else None
    return {
        "rest": "unknown" if rest is None else {1: "back_to_back", 2: "2_days"}.get(rest, "3_or_more_days"),
        "opponent_allowed": "unknown" if rank is None
        else "allows_most_1_10" if rank <= 10 else "middle_11_20" if rank <= 20 else "allows_least_21_30",
        "key_teammate_out": "unknown" if out is None else "yes" if out else "no",
        "minutes_last5_mean": "unknown" if mean is None
        else "under_25" if mean < 25 else "25_to_32" if mean < 32 else "32_or_more",
    }


def _by_context(items: list[_Settled], context: dict[str, Any] | None) -> dict[str, Any]:
    """Mean EV of the entries of one look by context group. Descriptive only: no interval and no decision."""
    rows = {
        (r["event_id"], r["player_id"], r["stat"], _utc(r["taken_at"])): r for r in (context or {}).get("rows", [])
    }
    groups = [(s, context_groups(rows.get((s.event_id, *s.entry.key, s.entry.taken_at), {}))) for s in items]
    out: dict[str, Any] = {"note": "descriptive; many small groups are compared, so some look good by chance"}
    for name in context_groups({}):
        of = {id(s): g[name] for s, g in groups}
        out[name] = _bucket(items, lambda s: of[id(s)])  # noqa: B023 - used at once
    return out


def _informative(items: list[_Settled], alt: list[_Settled], bettable: list[str] | None) -> dict[str, Any]:
    closed = [s for s in items if s.close is not None and s.close_power is not None]
    seen = [s for s in items if s.entry.still_there is not None]
    out: dict[str, Any] = {
        "note": "CLV is positive almost by construction and never decides; nothing in this block decides",
        "by_book": _bucket(items, lambda s: s.entry.book),
        "by_trigger": _bucket(items, lambda s: s.entry.kind),
        "by_side": _bucket(items, lambda s: s.entry.side),
        "by_hours_to_tip": _bucket(items, lambda s: s.entry.hours_to_tip),
        "unmoved_line_only": _summary([s for s in closed if s.close and not s.close.moved]),
        "still_there_next_capture": {
            "share": round(sum(bool(s.entry.still_there) for s in seen) / len(seen), 4) if seen else None,
            **_summary([s for s in seen if s.entry.still_there]),
        },
        "entries_chosen_with_power": _summary(alt),
    }
    if closed:
        n = len(closed)
        for name, pick in (("multiplicative", lambda s: s.close), ("power", lambda s: s.close_power)):
            out[f"clv_{name}"] = {
                "mean_clv_pp": round(sum(pick(s).clv_pp for s in closed) / n, 2),
                "mean_consensus_drift_pp": round(sum(pick(s).drift_pp for s in closed) / n, 2),
            }
        out["results"] = {
            "n": n,
            "win_rate": round(sum(s.won for s in closed) / n, 4),
            "mean_close_prob": round(sum(s.close.p_side for s in closed if s.close) / n, 4),
            "roi": round(sum(s.entry.price * s.won - 1.0 for s in closed) / n, 4),
        }
    if bettable is not None:
        out["bettable_books"] = _summary([s for s in items if s.entry.book in bettable])
    return out


def evaluate(data: Inputs, as_of: datetime | None = None) -> dict[str, Any]:
    as_of = as_of or datetime.now(timezone.utc)
    if not data.captures:
        raise ValueError("no captures: the pilot has not started")
    first = min(c.at for c in data.captures)
    if first < _utc(AMENDED_AT):
        raise ValueError("captures from before the amendment (step 0 and source audit) never count in the pilot")
    captures = _captures_by_game(data.captures)
    unknown = set(captures) - {g["event_id"] for g in data.games}
    if unknown:
        raise ValueError(f"{len(unknown)} captured game(s) missing from games.json: {sorted(unknown)[:5]}")

    start = _et_day(first)
    end = start + timedelta(days=WINDOW_DAYS - 1)
    by_day: dict[date, list[dict[str, Any]]] = defaultdict(list)
    for g in data.games:
        if g["status"] not in ("final", "scheduled", "postponed"):
            raise ValueError(f"unknown game status: {g['status']}")
        day = _et_day(_utc(g["commence_time"]))
        if g["status"] != "postponed" and start <= day <= end:
            by_day[day].append(g)
    complete: list[date] = []
    for day in sorted(by_day):  # looks use consecutive complete days from the start
        if any(g["status"] != "final" for g in by_day[day]):
            break
        complete.append(day)
    window_closed = _et_day(as_of) > end and len(complete) == len(by_day)

    health: dict[str, dict[str, DayHealth]] = {s: {} for s in STATS.values()}
    settled: dict[str, list[_Settled]] = defaultdict(list)
    settled_power: dict[str, list[_Settled]] = defaultdict(list)
    void: Counter[str] = Counter()
    for day in complete:
        captured, pairs, covered = 0, Counter[str](), Counter[str]()
        for g in by_day[day]:
            game = build_game(captures[g["event_id"]], _tipoff(g))
            captured += len(game.slots)
            listed, enough = _coverage(game.close)
            pairs += listed
            covered += enough
            names: dict[str, set[str]] = defaultdict(set)
            for c in captures[g["event_id"]]:
                for player, spellings in c.names.items():
                    names[player] |= spellings
            for source, target in ((game.entries, settled), (game.entries_power, settled_power)):
                for key, e in source.items():
                    mult, power = (price_close(e, game.close, m) for m in METHODS)
                    line = _box_line(data, g["event_id"], sorted(names[key[0]]), mult is not None)
                    if line is None:
                        void[e.stat] += target is settled
                        continue
                    won = (float(line[e.stat]) > e.line) == (e.side == "Over")
                    target[e.stat].append(_Settled(g["event_id"], e, day.isoformat(), mult, power, won))
        for s in health:
            health[s][day.isoformat()] = DayHealth(SLOTS_PER_GAME * len(by_day[day]), captured, pairs[s], covered[s])

    bettable: dict[str, Any] = {"status": "not_recorded"}
    if data.bettable is not None:
        late = _utc(data.bettable["recorded_at"]) >= first
        bettable = {"status": "recorded_late" if late else "ok", "books": sorted(data.bettable["books"])}
    stats: dict[str, Any] = {}
    for s in health:
        rows = [
            Graded(
                day=x.day, stat=s, book=x.entry.book,
                ev_mult=x.close.ev if x.close else None, ev_power=x.close_power.ev if x.close_power else None,
                ev_entry_power=x.entry.p_consensus["power"] * x.entry.price - 1.0,
            )
            for x in settled[s]
        ]
        decision = decide_stat(rows, health[s], window_closed)
        for look in decision["looks"]:  # added once the decision is taken
            look["context_never_decides"] = _by_context([x for x in settled[s] if x.day <= look["last_day"]], data.context)
        stats[s] = decision | {
            "counts": {
                "entries": len(rows), "without_close": sum(r.ev_mult is None for r in rows), "void_dnp": void[s],
            },
            "informative_never_decides": _informative(
                settled[s], settled_power[s], bettable["books"] if bettable["status"] == "ok" else None
            ),
        }
    return {
        "gate": GATE_ID,
        "registered_at": REGISTERED_AT,
        "amended_at": AMENDED_AT,
        "ci_level": round(1.0 - ALPHA, 5),
        "window": {
            "first_day": start.isoformat(), "last_day": end.isoformat(), "closed": window_closed,
            "complete_game_days": len(complete), "games": sum(len(by_day[d]) for d in complete),
        },
        "bettable_books": bettable,
        "entry_context": "not_recorded" if data.context is None else "recorded",
        "stats": stats,
    }


def check_rehearsal(data: Inputs) -> dict[str, Any]:
    """Can the source and the runner sustain the pilot? Operation only: it never looks at entries, value or results."""
    captures = _captures_by_game(data.captures)
    games = [g for g in data.games if g["status"] != "postponed"]
    if any(g["status"] != "final" for g in games):
        raise ValueError("the rehearsal day has games that are not final yet")
    captured, closes, unmatched = 0, 0, 0
    pairs, covered, by_book = Counter[str](), Counter[str](), Counter[str]()
    for g in games:
        game = build_game(captures[g["event_id"]], _tipoff(g))
        captured += len(game.slots)
        if game.close is None:
            continue
        closes += 1
        listed, enough = _coverage(game.close)
        pairs += listed
        covered += enough
        by_book.update(b for q in game.close.quotes.values() for b in q)
        for player in {k[0] for k in game.close.quotes}:
            try:
                _box_line(data, g["event_id"], sorted(game.close.names[player]), True)
            except ValueError:
                unmatched += 1
    n = len(games)
    capture_share = captured / (SLOTS_PER_GAME * n) if n else 0.0
    close_share = closes / n if n else 0.0
    coverage = {s: covered[s] / pairs[s] if pairs[s] else 0.0 for s in STATS.values()}
    failed = [
        name
        for name, ok in (
            ("games", n >= MIN_REHEARSAL_GAMES),
            ("captures", 1.0 - capture_share <= MAX_MISSING_CAPTURES + EPS),
            ("close", 1.0 - close_share <= MAX_MISSING_CLOSE + EPS),
            ("coverage", min(coverage.values()) >= MIN_COVERAGE - EPS),
            ("books", all(by_book[b] for b in BOOKS)),
        )
        if not ok
    ]
    return {
        "gate": GATE_ID,
        "rehearsal": "operation only; none of this data counts in the pilot",
        "games": n,
        "capture_share": round(capture_share, 4),
        "close_share": round(close_share, 4),
        "coverage_share": {s: round(v, 4) for s, v in coverage.items()},
        "closing_quotes_by_book": {b: by_book[b] for b in BOOKS},
        "players_missing_from_box_score": unmatched,
        "failed": failed,
        "decision": "FAIL" if failed else "PASS",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--as-of", type=_utc, default=None, help="evaluation time (default: now)")
    ap.add_argument("--rehearsal", action="store_true", help="check the rehearsal day: operation only, no value")
    args = ap.parse_args(argv)
    data = load_inputs(args.data)
    res = check_rehearsal(data) if args.rehearsal else evaluate(data, as_of=args.as_of)
    res["generated_at"] = datetime.now(timezone.utc).isoformat()
    text = json.dumps(res, indent=2, ensure_ascii=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
