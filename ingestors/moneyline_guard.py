"""
Moneyline flip guard (pure functions, no DB / network imports).

Production incident (28 Nov – 19 Dec 2026): Action Network intermittently served BetMGM NHL pre-game
moneylines with home/away swapped (412 rows, 84 games, an exact mirror of the AN consensus); Caesars NHL
had 93 such rows post-tipoff. One sync is flipped and the next one is correct again, so a stored flipped
row became the "latest quote" of that book in «Mejor precio».

Two independent checks, both applied before a moneyline row is written:

1. ``team_id`` vs ``side`` (``ingestors.odds_api._an_moneyline_side_conflict``): an AN outcome whose
   ``team_id`` is the *other* team of the game is discarded. Missing / unknown team ids cannot be checked.
2. Cross-book guard (``classify_moneyline_flip``) against the reference quote of the same sync
   (AN consensus, or the median of the other books when consensus is missing): a quote whose favourite is
   the opposite team of the reference is discarded when

   * it is the mirror of the reference: ``|p_book − p_ref| >= ML_FLIP_MIN_DELTA_PP`` (4.0 pp) and
     ``|p_book − (100 − p_ref)| <= ML_FLIP_MIRROR_TOL_PP`` (2.0 pp), or
   * the favourite disagrees grossly: ``|p_book − p_ref| >= ML_FLIP_GROSS_DELTA_PP`` (10.0 pp).

   ``p`` is the no-vig home win probability in percent.

Why these numbers (production data): legitimate same-sync gaps vs consensus are ``<= 3.28`` pp in NHL
(history.json, 2026-12-19), ``<= 2.5`` pp NBA / p99 ``2.56`` pp NFL, and the largest NBA gap seen in the
D3 audit is ``8.6`` pp (DraftKings, not a flip), the rest ``<= 4.46`` pp. The real flips sit at
``14.2–15.9`` pp (MTL@MIN, consensus −152/+130 vs BetMGM +125/−155) and ``4.6–5.0`` pp
(UTA@EDM, consensus −120/+105 vs BetMGM +100/−120), both within ``0.12–0.73`` pp of the exact mirror.
A 10 pp rule alone would let UTA@EDM through, hence the mirror rule. Known blind spot: a flip of a
near pick'em (``|Δ| < 4`` pp, e.g. −114/−106) is not detectable by price; the ``team_id`` check is the only
protection there and the price error is at most a few cents.
"""

from __future__ import annotations

import math
from statistics import median
from typing import Any

ML_FLIP_MIN_DELTA_PP = 4.0
ML_FLIP_MIRROR_TOL_PP = 2.0
ML_FLIP_GROSS_DELTA_PP = 10.0

# quality_flag values stored on moneyline_odds rows (NULL = clean); readers exclude every non-NULL flag.
ML_FLAG_FLIP_REFERENCE = "flip_vs_reference"
ML_FLAG_POST_TIP = "post_tip"

# source values stored on moneyline_odds rows (origin mark).
ML_SOURCE_AN_PREGAME = "an_pregame"
ML_SOURCE_AN_OPENING = "an_opening_book30"
ML_SOURCE_AN_FINAL_BACKFILL = "an_final_backfill"
ML_SOURCE_LEGACY = "legacy"
ML_SOURCE_LEGACY_FINAL_BACKFILL = "legacy_an_final_backfill"


def _american_implied(odds: Any) -> float | None:
    try:
        o = float(odds)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(o) or o == 0.0 or -100.0 < o < 100.0:
        return None
    return 100.0 / (o + 100.0) if o > 0 else -o / (-o + 100.0)


def home_novig_prob_pct(home_odds: Any, away_odds: Any) -> float | None:
    """No-vig home win probability in percent (None if either price is missing/invalid)."""
    ih = _american_implied(home_odds)
    ia = _american_implied(away_odds)
    if ih is None or ia is None or (ih + ia) <= 0.0:
        return None
    return 100.0 * ih / (ih + ia)


def classify_moneyline_flip(p_book: float | None, p_ref: float | None) -> tuple[str | None, float | None, float | None]:
    """
    Return ``(reason, delta_pp, mirror_pp)``; ``reason`` is None when the quote is acceptable.
    reasons: ``"mirror_of_reference"`` or ``"opposite_favorite_gross"``.
    """
    if p_book is None or p_ref is None:
        return None, None, None
    delta = abs(p_book - p_ref)
    mirror = abs(p_book - (100.0 - p_ref))
    opposite_favorite = (p_book - 50.0) * (p_ref - 50.0) < 0.0
    if not opposite_favorite:
        return None, delta, mirror
    if delta >= ML_FLIP_GROSS_DELTA_PP:
        return "opposite_favorite_gross", delta, mirror
    if delta >= ML_FLIP_MIN_DELTA_PP and mirror <= ML_FLIP_MIRROR_TOL_PP:
        return "mirror_of_reference", delta, mirror
    return None, delta, mirror


def reference_home_prob(
    book: str,
    probs_by_book: dict[str, float],
    consensus_book: str = "consensus",
) -> tuple[float | None, str | None]:
    """
    Reference no-vig home prob for ``book`` within the same sync: the consensus quote for any individual
    book; for the consensus itself (or when consensus is missing) the median of the *other* books
    (needs >= 2 of them so one flipped book can never be its own reference).
    """
    if book != consensus_book and consensus_book in probs_by_book:
        return probs_by_book[consensus_book], consensus_book
    others = [p for b, p in probs_by_book.items() if b not in (book, consensus_book)]
    if len(others) >= 2:
        return float(median(others)), "median_other_books"
    return None, None


def detect_flipped_books(probs_by_book: dict[str, float]) -> dict[str, dict[str, Any]]:
    """Run ``classify_moneyline_flip`` for every book of one sync; returns ``{book: details}`` for rejects."""
    out: dict[str, dict[str, Any]] = {}
    for book, p_book in probs_by_book.items():
        p_ref, ref_source = reference_home_prob(book, probs_by_book)
        reason, delta, mirror = classify_moneyline_flip(p_book, p_ref)
        if reason is not None:
            out[book] = {
                "reason": reason,
                "ref_source": ref_source,
                "ref_home_prob": p_ref,
                "book_home_prob": p_book,
                "delta_pp": delta,
                "mirror_pp": mirror,
            }
    return out

