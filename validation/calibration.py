"""Calibration metrics (Brier Score, Log-Loss, ECE, probability bins) and complete pre-game predictions logger."""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from db.database import db_session, init_db
from engine.probability import no_vig_implied_probs
from ingestors.odds_api import finalize_closing_lines, parse_utc

logger = logging.getLogger(__name__)

ALL_PREDICTION_MARKETS: tuple[str, ...] = (
    "moneyline",
    "spreads",
    "totals",
    "spreads_1h",
    "totals_1h",
)

CALIBRATION_BINS: tuple[tuple[str, float, float], ...] = (
    ("<50%", 0.0, 50.0),
    ("50-55%", 50.0, 55.0),
    ("55-60%", 55.0, 60.0),
    ("60-65%", 60.0, 65.0),
    ("65%+", 65.0, 100.0001),
)

FINE_ECE_EDGES: tuple[float, ...] = (0.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 100.0001)
FINE_CALIBRATION_BINS: tuple[tuple[str, float, float], ...] = (
    ("0-35%", 0.0, 35.0),
    ("35-40%", 35.0, 40.0),
    ("40-45%", 40.0, 45.0),
    ("45-50%", 45.0, 50.0),
    ("50-55%", 50.0, 55.0),
    ("55-60%", 55.0, 60.0),
    ("60-65%", 60.0, 65.0),
    ("65%+", 65.0, 100.0001),
)

_BOOK_PRIORITY: tuple[str, ...] = ("pinnacle", "circa", "consensus", "draftkings", "fanduel")


def _parse_binary_outcome(val: Any) -> int | None:
    """Map 'win'/1/True -> 1, 'loss'/0/False -> 0, and 'push'/None -> None."""
    if val is None:
        return None
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if math.isnan(float(val)):
            return None
        if float(val) == 1.0:
            return 1
        if float(val) == 0.0:
            return 0
        return None
    s = str(val).strip().lower()
    if s in ("win", "w", "1", "true"):
        return 1
    if s in ("loss", "l", "0", "false"):
        return 0
    return None


def compute_calibration_metrics(
    records: list[dict[str, Any]],
    *,
    prob_key: str = "cover_prob_pct",
    push_prob_key: str = "push_prob_pct",
    outcome_key: str = "outcome",
) -> dict[str, Any]:
    """
    Compute binary probabilistic calibration metrics (excluding pushes):
      - Brier Score, Log-Loss, ECE (5 domain bins) and fine-grained ECE (5%-step tail bins)
      - Bin breakdown: <50%, 50-55%, 55-60%, 60-65%, 65%+
    When push_prob_pct > 0 (integer spreads/totals), converts cover_prob_pct to conditional
    no-push win probability p_eff = p_cover / (1 - p_push) so scoring is apples-to-apples
    against non-push decided outcomes.
    """
    probs_eff: list[float] = []
    outcomes: list[int] = []
    n_pushes = 0

    for r in records:
        raw_p = r.get(prob_key)
        if raw_p is None:
            continue
        out_raw = r.get(outcome_key)
        if isinstance(out_raw, str) and out_raw.strip().lower() == "push":
            n_pushes += 1
            continue
        y = _parse_binary_outcome(out_raw)
        if y is None:
            continue

        p_cov = min(1.0 - 1e-6, max(1e-6, float(raw_p) / 100.0))
        raw_push = r.get(push_prob_key)
        p_push = min(0.99, max(0.0, float(raw_push) / 100.0)) if raw_push is not None else 0.0
        p_eff = min(1.0 - 1e-6, max(1e-6, p_cov / max(1e-6, 1.0 - p_push)))
        probs_eff.append(p_eff)
        outcomes.append(y)

    n_decided = len(outcomes)
    if n_decided == 0:
        empty_bins = [
            {
                "label": lbl,
                "n": 0,
                "wins": 0,
                "pred_mean_pct": None,
                "actual_rate_pct": None,
                "gap_pp": None,
            }
            for lbl, _, _ in CALIBRATION_BINS
        ]
        empty_fine_bins = [
            {
                "label": lbl,
                "n": 0,
                "wins": 0,
                "pred_mean_pct": None,
                "actual_rate_pct": None,
                "gap_pp": None,
            }
            for lbl, _, _ in FINE_CALIBRATION_BINS
        ]
        return {
            "n_decided": 0,
            "n_wins": 0,
            "n_losses": 0,
            "n_pushes": n_pushes,
            "pred_mean_pct": None,
            "actual_rate_pct": None,
            "calibration_gap_pp": None,
            "brier_score": None,
            "log_loss": None,
            "ece": None,
            "ece_pp": None,
            "ece_decile_pp": None,
            "fine_ece_pp": None,
            "bins": empty_bins,
            "fine_bins": empty_fine_bins,
        }

    p_arr = np.asarray(probs_eff, dtype=np.float64)
    y_arr = np.asarray(outcomes, dtype=np.float64)
    p_pct = p_arr * 100.0

    n_wins = int(np.sum(y_arr))
    n_losses = n_decided - n_wins
    pred_mean_pct = round(float(np.mean(p_pct)), 2)
    actual_rate_pct = round(float(np.mean(y_arr)) * 100.0, 2)
    gap_pp = round(actual_rate_pct - pred_mean_pct, 2)

    brier_score = round(float(np.mean((p_arr - y_arr) ** 2)), 5)
    log_loss = round(float(-np.mean(y_arr * np.log(p_arr) + (1.0 - y_arr) * np.log(1.0 - p_arr))), 5)

    bins_out: list[dict[str, Any]] = []
    ece_sum = 0.0
    for lbl, lo, hi in CALIBRATION_BINS:
        mask = (p_pct >= lo) & (p_pct < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins_out.append(
                {
                    "label": lbl,
                    "n": 0,
                    "wins": 0,
                    "pred_mean_pct": None,
                    "actual_rate_pct": None,
                    "gap_pp": None,
                }
            )
            continue
        wins_b = int(np.sum(y_arr[mask]))
        pred_b = float(np.mean(p_pct[mask]))
        act_b = float(np.mean(y_arr[mask])) * 100.0
        ece_sum += (cnt / n_decided) * abs((act_b - pred_b) / 100.0)
        bins_out.append(
            {
                "label": lbl,
                "n": cnt,
                "wins": wins_b,
                "pred_mean_pct": round(pred_b, 2),
                "actual_rate_pct": round(act_b, 2),
                "gap_pp": round(act_b - pred_b, 2),
            }
        )

    fine_ece_sum = 0.0
    for i in range(len(FINE_ECE_EDGES) - 1):
        lo, hi = FINE_ECE_EDGES[i], FINE_ECE_EDGES[i + 1]
        mask = (p_pct >= lo) & (p_pct < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        pred_b = float(np.mean(p_pct[mask]))
        act_b = float(np.mean(y_arr[mask])) * 100.0
        fine_ece_sum += (cnt / n_decided) * abs((act_b - pred_b) / 100.0)

    fine_bins_out: list[dict[str, Any]] = []
    fine_ece_sum_8 = 0.0
    for lbl, lo, hi in FINE_CALIBRATION_BINS:
        mask = (p_pct >= lo) & (p_pct < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            fine_bins_out.append(
                {
                    "label": lbl,
                    "n": 0,
                    "wins": 0,
                    "pred_mean_pct": None,
                    "actual_rate_pct": None,
                    "gap_pp": None,
                }
            )
            continue
        wins_b = int(np.sum(y_arr[mask]))
        pred_b = float(np.mean(p_pct[mask]))
        act_b = float(np.mean(y_arr[mask])) * 100.0
        fine_ece_sum_8 += (cnt / n_decided) * abs((act_b - pred_b) / 100.0)
        fine_bins_out.append(
            {
                "label": lbl,
                "n": cnt,
                "wins": wins_b,
                "pred_mean_pct": round(pred_b, 2),
                "actual_rate_pct": round(act_b, 2),
                "gap_pp": round(act_b - pred_b, 2),
            }
        )

    return {
        "n_decided": n_decided,
        "n_wins": n_wins,
        "n_losses": n_losses,
        "n_pushes": n_pushes,
        "pred_mean_pct": pred_mean_pct,
        "actual_rate_pct": actual_rate_pct,
        "calibration_gap_pp": gap_pp,
        "brier_score": brier_score,
        "log_loss": log_loss,
        "ece": round(ece_sum, 5),
        "ece_pp": round(ece_sum * 100.0, 2),
        "ece_decile_pp": round(fine_ece_sum * 100.0, 2),
        "fine_ece_pp": round(fine_ece_sum_8 * 100.0, 2),
        "bins": bins_out,
        "fine_bins": fine_bins_out,
    }


def _effective_no_push_prob(
    record: dict[str, Any],
    prob_key: str,
    push_prob_key: str,
) -> float | None:
    raw_p = record.get(prob_key)
    if raw_p is None:
        return None
    p_cov = min(1.0 - 1e-6, max(1e-6, float(raw_p) / 100.0))
    raw_push = record.get(push_prob_key)
    p_push = min(0.99, max(0.0, float(raw_push) / 100.0)) if raw_push is not None else 0.0
    return min(1.0 - 1e-6, max(1e-6, p_cov / max(1e-6, 1.0 - p_push)))


def compute_block_bootstrap_delta(
    baseline_records: list[dict[str, Any]],
    candidate_records: list[dict[str, Any]],
    *,
    block_key: str = "block_key",
    prob_key: str = "cover_prob_pct",
    push_prob_key: str = "push_prob_pct",
    outcome_key: str = "outcome",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Paired block-bootstrap comparing candidate vs baseline scoring rules (Brier & Log-Loss deltas).
    Resamples whole correlated blocks (NFL season_week or NHL gameDate) with replacement.
    """
    block_stats: dict[str, list[float]] = {}
    n_decided = 0
    total_db = 0.0
    total_dll = 0.0

    for idx, (rb, rc) in enumerate(zip(baseline_records, candidate_records)):
        out_b = rb.get(outcome_key)
        out_c = rc.get(outcome_key)
        if (
            isinstance(out_b, str) and out_b.strip().lower() == "push"
        ) or (
            isinstance(out_c, str) and out_c.strip().lower() == "push"
        ):
            continue
        yb = _parse_binary_outcome(out_b)
        yc = _parse_binary_outcome(out_c)
        if yb is None or yc is None or yb != yc:
            continue
        pb = _effective_no_push_prob(rb, prob_key, push_prob_key)
        pc = _effective_no_push_prob(rc, prob_key, push_prob_key)
        if pb is None or pc is None:
            continue

        y = float(yb)
        brier_b = (pb - y) ** 2
        brier_c = (pc - y) ** 2
        ll_b = -(y * math.log(pb) + (1.0 - y) * math.log(1.0 - pb))
        ll_c = -(y * math.log(pc) + (1.0 - y) * math.log(1.0 - pc))
        db = brier_c - brier_b
        dll = ll_c - ll_b

        blk = str(rc.get(block_key) or rb.get(block_key) or idx)
        if blk not in block_stats:
            block_stats[blk] = [0.0, 0.0, 0.0]
        block_stats[blk][0] += 1.0
        block_stats[blk][1] += db
        block_stats[blk][2] += dll
        n_decided += 1
        total_db += db
        total_dll += dll

    n_blocks = len(block_stats)
    if n_decided == 0 or n_blocks == 0:
        return {
            "n_decided": 0,
            "n_blocks": 0,
            "delta_brier": None,
            "delta_brier_ci95": None,
            "p_brier_worse": None,
            "delta_log_loss": None,
            "delta_log_loss_ci95": None,
            "p_log_loss_worse": None,
        }

    arr_n = np.array([v[0] for v in block_stats.values()], dtype=np.float64)
    arr_db = np.array([v[1] for v in block_stats.values()], dtype=np.float64)
    arr_dll = np.array([v[2] for v in block_stats.values()], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx_draws = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    draw_n = np.maximum(1.0, arr_n[idx_draws].sum(axis=1))
    boot_db = arr_db[idx_draws].sum(axis=1) / draw_n
    boot_dll = arr_dll[idx_draws].sum(axis=1) / draw_n

    db_lo, db_hi = np.percentile(boot_db, [2.5, 97.5])
    dll_lo, dll_hi = np.percentile(boot_dll, [2.5, 97.5])

    return {
        "n_decided": n_decided,
        "n_blocks": n_blocks,
        "delta_brier": round(total_db / n_decided, 5),
        "delta_brier_ci95": [round(float(db_lo), 5), round(float(db_hi), 5)],
        "p_brier_worse": round(float(np.mean(boot_db >= 0.0)), 4),
        "delta_log_loss": round(total_dll / n_decided, 5),
        "delta_log_loss_ci95": [round(float(dll_lo), 5), round(float(dll_hi), 5)],
        "p_log_loss_worse": round(float(np.mean(boot_dll >= 0.0)), 4),
    }


def _extract_side_opening_and_novig(sig: dict[str, Any], market: str) -> tuple[float | None, float | None]:
    """Extract side-oriented opening line and two-way no-vig implied prob (%) from an active signal payload."""
    sides = sig.get("sides") or []
    side_key = str(sig.get("side_key") or "")
    lead = next((s for s in sides if s.get("key") == side_key), None)
    opp = next((s for s in sides if s.get("key") != side_key), None)

    open_line: float | None = None
    if lead and lead.get("opening_line") is not None:
        open_line = float(lead["opening_line"])
    elif sig.get("opening_line") is not None:
        raw_open = float(sig["opening_line"])
        if market in ("totals", "totals_1h") or side_key in ("home", "over"):
            open_line = raw_open
        else:
            open_line = round(-raw_open, 2)

    no_vig: float | None = None
    if lead and lead.get("market_prob") is not None:
        no_vig = round(float(lead["market_prob"]), 2)
    elif lead and opp:
        hp, _ = no_vig_implied_probs(lead.get("odds"), opp.get("odds"))
        if hp is not None:
            no_vig = round(hp, 2)

    return open_line, no_vig


def log_active_model_predictions(
    db_path: Path | None = None,
    now: datetime | None = None,
    markets: tuple[str, ...] = ALL_PREDICTION_MARKETS,
) -> int:
    """
    Persist ALL pre-game predictions (PICK, MAYBE, and SKIP) across active markets
    into `model_predictions_log` for full out-of-sample calibration without polluting `signals_log`.
    Deduplicates to 1 latest pre-tipoff row per `(game_id, market)` and never overwrites closed/graded games.
    """
    from api.server import compute_active_signals_for_market

    init_db(db_path=db_path)
    ref_dt = now or datetime.now(timezone.utc)
    ref_iso = ref_dt.isoformat()

    rows_to_upsert: list[dict[str, Any]] = []
    for mkt in markets:
        payload = compute_active_signals_for_market(
            db_path, sport=None, market=mkt, now=ref_dt, include_raw_inputs=True
        )
        for sig in payload.get("signals") or []:
            try:
                if ref_dt >= parse_utc(str(sig["commence_time"])):
                    continue
            except Exception:
                continue

            raw_inputs = sig.get("raw_inputs")
            # Never log missing-fair placeholder rows into calibration history
            if isinstance(raw_inputs, dict):
                if raw_inputs.get("raw_fair_spread") is None:
                    continue
                if mkt in ("totals", "totals_1h") and raw_inputs.get("raw_fair_total") is None:
                    continue
            open_line, no_vig = _extract_side_opening_and_novig(sig, mkt)
            raw_inputs_json = json.dumps(raw_inputs, sort_keys=True) if raw_inputs is not None else None
            rows_to_upsert.append(
                {
                    "game_id": str(sig["game_id"]),
                    "sport": str(sig["sport"]).upper(),
                    "market": mkt,
                    "timestamp": ref_iso,
                    "verdict": str(sig["verdict"]),
                    "tier": int(sig.get("tier") or 0),
                    "confluence_score": int(sig.get("confluence_score") or 0),
                    "recommended_side": str(sig["recommended_side"]),
                    "side_key": str(sig["side_key"]),
                    "fair_line": float(sig["side_fair_line"]),
                    "market_line": float(sig["side_market_line"]),
                    "opening_line": open_line,
                    "stat_edge": float(sig["stat_edge"]),
                    "cover_prob_pct": float(sig["cover_prob_pct"]),
                    "push_prob_pct": float(sig.get("push_prob_pct") or 0.0),
                    "implied_prob_pct": float(sig["implied_prob_pct"]),
                    "no_vig_prob_pct": no_vig,
                    "side_odds": float(sig["side_odds"]),
                    "ev_pct": float(sig["ev_pct"]),
                    "rlm_detected": 1 if sig.get("rlm_detected") else 0,
                    "sharp_money_detected": 1 if sig.get("sharp_money_detected") else 0,
                    "injury_shock": 1 if sig.get("injury_shock") else 0,
                    "bookmaker": str(sig.get("bookmaker") or "consensus"),
                    "raw_inputs_json": raw_inputs_json,
                    "model_version": sig.get("model_version"),
                }
            )

    if not rows_to_upsert:
        return 0

    with db_session(db_path=db_path) as conn:
        conn.executemany(
            """
            INSERT INTO model_predictions_log (
                game_id, sport, market, timestamp, verdict, tier, confluence_score,
                recommended_side, side_key, fair_line, market_line, opening_line, stat_edge,
                cover_prob_pct, push_prob_pct, implied_prob_pct, no_vig_prob_pct, side_odds, ev_pct,
                rlm_detected, sharp_money_detected, injury_shock, bookmaker, raw_inputs_json,
                model_version
            ) VALUES (
                :game_id, :sport, :market, :timestamp, :verdict, :tier, :confluence_score,
                :recommended_side, :side_key, :fair_line, :market_line, :opening_line, :stat_edge,
                :cover_prob_pct, :push_prob_pct, :implied_prob_pct, :no_vig_prob_pct, :side_odds, :ev_pct,
                :rlm_detected, :sharp_money_detected, :injury_shock, :bookmaker, :raw_inputs_json,
                :model_version
            )
            ON CONFLICT(game_id, market) DO UPDATE SET
                timestamp = excluded.timestamp,
                verdict = excluded.verdict,
                tier = excluded.tier,
                confluence_score = excluded.confluence_score,
                recommended_side = excluded.recommended_side,
                side_key = excluded.side_key,
                fair_line = excluded.fair_line,
                market_line = excluded.market_line,
                opening_line = CASE
                    WHEN model_predictions_log.side_key = excluded.side_key
                        THEN COALESCE(model_predictions_log.opening_line, excluded.opening_line)
                    ELSE excluded.opening_line
                END,
                stat_edge = excluded.stat_edge,
                cover_prob_pct = excluded.cover_prob_pct,
                push_prob_pct = excluded.push_prob_pct,
                implied_prob_pct = excluded.implied_prob_pct,
                no_vig_prob_pct = excluded.no_vig_prob_pct,
                side_odds = excluded.side_odds,
                ev_pct = excluded.ev_pct,
                rlm_detected = excluded.rlm_detected,
                sharp_money_detected = excluded.sharp_money_detected,
                injury_shock = excluded.injury_shock,
                bookmaker = excluded.bookmaker,
                raw_inputs_json = excluded.raw_inputs_json,
                model_version = excluded.model_version
            WHERE model_predictions_log.outcome IS NULL
              AND model_predictions_log.closing_line IS NULL
            """,
            rows_to_upsert,
        )

    logger.info("Logged/updated %d pre-game model predictions (PICK/MAYBE/SKIP).", len(rows_to_upsert))
    return len(rows_to_upsert)


def grade_model_predictions(
    db_path: Path | None = None,
    now: datetime | None = None,
) -> int:
    """
    Grade started/finished rows in `model_predictions_log` with closing lines, CLV, and actual outcome.
    Enforces strict pre-game guard (timestamp < commence_time).
    """
    from validation.clv_tracker import (
        CLV_METHOD_ML,
        LEGACY_CLV_METHOD_LINE_V1,
        compute_nhl_puckline_clv,
        find_signal_time_odds,
        line_clv_symmetric,
    )

    init_db(db_path=db_path)
    ref_dt = now or datetime.now(timezone.utc)
    ref_iso = ref_dt.isoformat()
    finalize_closing_lines(db_path=db_path, now=ref_dt)

    updated = 0
    legacy_counts = {"recomputed": 0, "labelled_ml": 0, "unresolved": 0}
    with db_session(db_path=db_path) as conn:
        pending = conn.execute(
            """
            SELECT p.*, g.commence_time, g.status, g.home_score, g.away_score,
                   g.home_score_1h, g.away_score_1h
            FROM model_predictions_log p
            JOIN games g ON g.game_id = p.game_id
            WHERE (
                    p.outcome IS NULL
                 OR p.closing_line IS NULL
                 OR p.clv_method IS NULL
                 OR p.clv_method = ?
              )
              AND g.commence_time <= ?
            """,
            (LEGACY_CLV_METHOD_LINE_V1, ref_iso),
        ).fetchall()

        for row in pending:
            try:
                if parse_utc(str(row["timestamp"])) >= parse_utc(str(row["commence_time"])):
                    continue
            except Exception:
                continue

            mkt = str(row["market"])
            sport = str(row["sport"]).upper()
            side_key = str(row["side_key"])
            new_close = row["closing_line"]
            new_clv = row["clv_points"]
            new_outcome = row["outcome"]
            new_method = row["clv_method"]
            # NHL puck-line CLV is graded in same-line no-vig cover probability (pp); legacy goal-based rows recompute
            needs_pl_recompute = sport == "NHL" and mkt == "spreads" and row["clv_method"] is None
            # Legacy asymmetric line CLV (raw taken vs no-vig close) is recomputed once with the symmetric method. Rows
            # graded before clv_method existed (NULL) carry that same formula, as update_clv_records assumes
            legacy_null = row["clv_method"] is None and new_close is not None
            needs_line_recompute = row["clv_method"] == LEGACY_CLV_METHOD_LINE_V1 or (
                legacy_null and mkt != "moneyline"
            )
            if legacy_null and mkt == "moneyline" and new_clv is not None:
                # Moneyline CLV was already no-vig pp vs no-vig pp: only the label was missing
                new_method = CLV_METHOD_ML

            if new_close is None or needs_pl_recompute or needs_line_recompute:
                if sport == "NHL" and mkt == "spreads":
                    taken_line = float(row["market_line"])
                    taken_prob = float(row["no_vig_prob_pct"]) if row["no_vig_prob_pct"] is not None else None
                    if taken_prob is None:
                        s_odds_t, o_odds_t = find_signal_time_odds(
                            conn,
                            str(row["game_id"]),
                            "spreads",
                            side_key,
                            taken_line,
                            str(row["timestamp"]),
                            preferred_book=str(row["bookmaker"] or "") or None,
                        )
                        hp_t, _ = no_vig_implied_probs(s_odds_t, o_odds_t)
                        taken_prob = round(float(hp_t), 2) if hp_t is not None else None
                    pl = (
                        compute_nhl_puckline_clv(conn, str(row["game_id"]), side_key, taken_line, taken_prob)
                        if taken_prob is not None
                        else None
                    )
                    if pl is not None:
                        new_close, _close_prob, new_clv, new_method = pl
                    else:
                        new_close, new_clv, new_method = None, None, None
                elif mkt == "moneyline":
                    closing_ml = None
                    for book in _BOOK_PRIORITY:
                        closing_ml = conn.execute(
                            """
                            SELECT home_odds, away_odds FROM moneyline_odds
                            WHERE game_id = ? AND bookmaker = ? AND is_closing = 1
                              AND home_odds IS NOT NULL AND away_odds IS NOT NULL AND quality_flag IS NULL
                            ORDER BY timestamp DESC, id DESC LIMIT 1
                            """,
                            (row["game_id"], book),
                        ).fetchone()
                        if closing_ml:
                            break
                    if closing_ml:
                        c_hp, c_ap = no_vig_implied_probs(closing_ml["home_odds"], closing_ml["away_odds"])
                        if c_hp is not None and c_ap is not None:
                            new_close = round(c_hp if side_key == "home" else c_ap, 2)
                            new_clv = round(new_close - float(row["market_line"]), 2)
                            new_method = CLV_METHOD_ML
                else:
                    closing = None
                    for book in _BOOK_PRIORITY:
                        closing = conn.execute(
                            """
                            SELECT home_line, home_odds, away_line, away_odds FROM odds_snapshots
                            WHERE game_id = ? AND bookmaker = ? AND market = ? AND is_closing = 1
                            ORDER BY timestamp DESC, id DESC LIMIT 1
                            """,
                            (row["game_id"], book, mkt),
                        ).fetchone()
                        if closing:
                            break
                    if closing and closing["home_line"] is not None:
                        taken = float(row["market_line"])
                        # Taken side no-vig prob logged with the prediction (same book and time as market_line)
                        taken_nv_prob = (
                            float(row["no_vig_prob_pct"]) / 100.0 if row["no_vig_prob_pct"] is not None else None
                        )
                        if mkt in ("totals", "totals_1h"):
                            is_over = side_key == "over"
                            raw_close = float(closing["home_line"])
                            s_odds = closing["home_odds"] if is_over else closing["away_odds"]
                            o_odds = closing["away_odds"] if is_over else closing["home_odds"]
                            new_close, new_clv, new_method = line_clv_symmetric(
                                taken, None, None, raw_close, s_odds, o_odds,
                                sport=sport, is_total=True, is_over=is_over, taken_novig_prob=taken_nv_prob,
                            )
                        else:
                            if side_key == "home":
                                raw_close = float(closing["home_line"])
                                s_odds, o_odds = closing["home_odds"], closing["away_odds"]
                            else:
                                raw_close = (
                                    float(closing["away_line"])
                                    if closing["away_line"] is not None
                                    else -float(closing["home_line"])
                                )
                                s_odds, o_odds = closing["away_odds"], closing["home_odds"]
                            new_close, new_clv, new_method = line_clv_symmetric(
                                taken, None, None, raw_close, s_odds, o_odds,
                                sport=sport, taken_novig_prob=taken_nv_prob,
                            )

            if new_outcome is None and str(row["status"]) == "final":
                is_1h = mkt.endswith("_1h")
                hs = row["home_score_1h"] if is_1h else row["home_score"]
                as_ = row["away_score_1h"] if is_1h else row["away_score"]
                if hs is not None and as_ is not None:
                    hs_i, as_i = int(hs), int(as_)
                    mkt_line = float(row["market_line"])
                    if mkt in ("totals", "totals_1h"):
                        diff = (hs_i + as_i - mkt_line) if side_key == "over" else (mkt_line - (hs_i + as_i))
                    elif mkt == "moneyline":
                        diff = float(hs_i - as_i) if side_key == "home" else float(as_i - hs_i)
                    else:
                        margin = (hs_i - as_i) if side_key == "home" else (as_i - hs_i)
                        diff = margin + mkt_line

                    if diff > 0:
                        new_outcome = "win"
                    elif diff < 0:
                        new_outcome = "loss"
                    else:
                        new_outcome = "push"

            if legacy_null:
                key = "unresolved" if new_method is None else ("labelled_ml" if mkt == "moneyline" else "recomputed")
                legacy_counts[key] += 1

            changed = (
                new_close != row["closing_line"]
                or new_clv != row["clv_points"]
                or new_outcome != row["outcome"]
                or new_method != row["clv_method"]
            )
            if changed:
                graded_at = ref_iso if new_outcome is not None else row["graded_at"]
                conn.execute(
                    """
                    UPDATE model_predictions_log
                    SET closing_line = ?, clv_points = ?, clv_method = ?, outcome = ?, graded_at = ?
                    WHERE id = ?
                    """,
                    (new_close, new_clv, new_method, new_outcome, graded_at, row["id"]),
                )
                updated += 1

    if any(legacy_counts.values()):
        logger.info("Legacy predictions with clv_method NULL: %s", legacy_counts)
    logger.info("Graded/updated %d model_predictions_log rows.", updated)
    return updated


def summarize_live_predictions_calibration(
    db_path: Path | None = None,
    *,
    sport: str | None = None,
    market: str | None = None,
    verdict: str | None = None,
) -> dict[str, Any]:
    """Summarize out-of-sample calibration across logged pre-game predictions (PICK, MAYBE, SKIP)."""
    init_db(db_path=db_path)
    clauses = ["p.outcome IS NOT NULL"]
    params: list[Any] = []
    if sport:
        clauses.append("p.sport = ?")
        params.append(sport.upper())
    if market:
        clauses.append("p.market = ?")
        params.append(market)
    if verdict:
        clauses.append("p.verdict = ?")
        params.append(verdict.upper())

    where_sql = " AND ".join(clauses)
    with db_session(db_path=db_path, read_only=True) as conn:
        raw_rows = conn.execute(
            f"""
            SELECT p.*, g.commence_time
            FROM model_predictions_log p
            JOIN games g ON g.game_id = p.game_id
            WHERE {where_sql}
            ORDER BY g.commence_time ASC, p.id ASC
            """,
            params,
        ).fetchall()

        total_logged = int(conn.execute("SELECT COUNT(*) FROM model_predictions_log").fetchone()[0])

    valid_rows: list[dict[str, Any]] = []
    for r in raw_rows:
        try:
            if parse_utc(str(r["timestamp"])) >= parse_utc(str(r["commence_time"])):
                continue
        except Exception:
            continue
        valid_rows.append(dict(r))

    by_verdict = {
        v: compute_calibration_metrics([r for r in valid_rows if r["verdict"] == v])
        for v in ("PICK", "MAYBE", "SKIP")
    }
    by_sport = {
        sp: compute_calibration_metrics([r for r in valid_rows if r["sport"] == sp])
        for sp in ("NFL", "NBA", "NHL")
    }
    by_market = {
        m: compute_calibration_metrics([r for r in valid_rows if r["market"] == m])
        for m in ALL_PREDICTION_MARKETS
    }

    return {
        "total_logged": total_logged,
        "graded_count": len(valid_rows),
        "overall": compute_calibration_metrics(valid_rows),
        "by_verdict": by_verdict,
        "by_sport": by_sport,
        "by_market": by_market,
    }
