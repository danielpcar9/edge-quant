"""
Zero-leakage walk-forward revalidation of NBA spread signals anchored to the LIVE line (production since the
revert of the opening-anchored blend, commit 4ebfc00).

Production (engine/evaluator.py, api/server.py, Calc. MX):
    fair = raw model spread (calculate_nba_fair_line / calculate_first_half_fair_line)
    edge = |live_line - fair|  (signal if >= nba_edge_threshold 2.0 full-game, 1.5 1H)
    cover prob = simulate_spread_probability(..., opening_side_line = live side line)  (default prior 0.65)

Replay (reuses the causal dataset builder of scripts/eval_nba_market_blend_oos.py: ratings, usage and the
`preopen` injury snapshot strictly before the line is taken, report_time <= tipoff - 18h):
  - Primary track (selection): fair = raw_preopen, entry = OPENING line. CLV = entry - close (side points),
    ATS at the entry line vs the final margin. No post-open information leaks into the fair line.
  - Sensitivity track: fair = raw_pretip, entry = CLOSING line (ATS only; CLV undefined).
  - Hygiene: Action Network outcomes go through the production G2 parser (ingestors.odds_api._parse_an_spread),
    and games whose spread flips sign with |open - close| >= 5 are dropped (home/away swaps, bad rows).
  - Threshold grid {2.0, 2.5, 3.0, 3.5, 4.0} full-game ({1.5, 2.0, 2.5, 3.0} 1H). Nested walk-forward: for each
    season S the threshold is picked on seasons < S (max mean CLV, >= 30 triggers) and scored on S, with
    game-day block-bootstrap 95% CIs (B=2,000, seed 42) vs production. The production threshold changes only if
    the pooled nested OOS difference is significant.
  - Calibration baseline = production (raw fair, prior 0.65 at the live entry line, full n, no adverse-move filter)
    vs the rejected opening-anchored blend (w=0.30, prior 0).

Sources: ESPN BET / DraftKings open & close (billmill, 2025-26+), run anywhere. Action Network open/close
(event + firsthalf) needs api.actionnetwork.com: run locally (`--with-an`); cached in
/tmp/oddslock_audit_cache/an_nba_open_close_g2.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import scripts.eval_nba_market_blend_oos as ebl  # noqa: E402
from config.settings import settings  # noqa: E402
from engine.probability import simulate_spread_probability  # noqa: E402
from validation.calibration import compute_calibration_metrics  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nba_spread_anchor_oos_results.json"
AN_G2_CACHE = Path("/tmp/oddslock_audit_cache/an_nba_open_close_g2.json")

FULL_GRID: tuple[float, ...] = (2.0, 2.5, 3.0, 3.5, 4.0)
H1_GRID: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0)
W_CHECK: tuple[float, ...] = (0.0, 0.15, 0.30, 1.0)
MIN_TRIGGERS_SELECT = 30
SIGN_FLIP_MIN_MOVE = 5.0
B_BOOT = 2000
SEED = 42
BREAKEVEN_110 = 110.0 / 210.0


# --------------------------------------------------------------------------------------------- data loading
def _install_an_loader(with_an: bool) -> None:
    orig = ebl._load_an_open_close

    def _loader(needed_dates: set[str] | None = None) -> dict[tuple[str, str, str], dict[str, Any]]:
        if not with_an:
            return {}
        if AN_G2_CACHE.exists():
            raw = json.loads(AN_G2_CACHE.read_text(encoding="utf-8"))
            return {(g["date"], g["home_team"], g["away_team"]): g for g in raw.get("games") or []}
        if not needed_dates:
            return {}
        ebl.AN_CACHE_JSON = AN_G2_CACHE.with_suffix(".missing")  # force a fresh G2 fetch, never the legacy cache
        out = orig(needed_dates=needed_dates)
        if out:
            AN_G2_CACHE.parent.mkdir(parents=True, exist_ok=True)
            AN_G2_CACHE.write_text(json.dumps({"games": list(out.values())}), encoding="utf-8")
        return out

    ebl._load_an_open_close = _loader


def _hygiene(rows: list[dict[str, Any]], open_key: str, close_key: str) -> tuple[list[dict[str, Any]], int]:
    kept: list[dict[str, Any]] = []
    dropped = 0
    for r in rows:
        o, c = r.get(open_key), r.get(close_key)
        if o is None or c is None:
            continue
        o, c = float(o), float(c)
        if o * c < 0.0 and abs(o - c) >= SIGN_FLIP_MIN_MOVE:
            dropped += 1
            continue
        kept.append(r)
    return kept, dropped


# --------------------------------------------------------------------------------------------- statistics
def _day_groups(dates: list[str]) -> list[np.ndarray]:
    idx: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(dates):
        idx[d].append(i)
    return [np.array(v, dtype=np.int64) for v in idx.values()]


def _boot_mean_ci(dates: list[str], vals: np.ndarray) -> list[float]:
    if len(vals) < 2:
        return [float("nan"), float("nan")]
    groups = _day_groups(dates)
    rng = np.random.default_rng(SEED)
    sums = np.array([vals[g].sum() for g in groups])
    cnts = np.array([len(g) for g in groups], dtype=np.float64)
    stats = np.empty(B_BOOT)
    for b in range(B_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        stats[b] = sums[pick].sum() / max(cnts[pick].sum(), 1.0)
    return [round(float(np.percentile(stats, 2.5)), 4), round(float(np.percentile(stats, 97.5)), 4)]


def _boot_diff_ci(dates: list[str], v_a: np.ndarray, m_a: np.ndarray, v_b: np.ndarray, m_b: np.ndarray) -> dict[str, Any]:
    """Mean(v_a over mask m_a) - mean(v_b over mask m_b), resampling game-days jointly (paired on the slate)."""
    groups = _day_groups(dates)
    rng = np.random.default_rng(SEED)
    sa = np.array([(v_a * m_a)[g].sum() for g in groups])
    ca = np.array([m_a[g].sum() for g in groups], dtype=np.float64)
    sb = np.array([(v_b * m_b)[g].sum() for g in groups])
    cb = np.array([m_b[g].sum() for g in groups], dtype=np.float64)
    if ca.sum() == 0 or cb.sum() == 0:
        return {"delta": None, "ci_95": None, "significant": False}
    point = sa.sum() / ca.sum() - sb.sum() / cb.sum()
    stats = np.empty(B_BOOT)
    for b in range(B_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        stats[b] = sa[pick].sum() / max(ca[pick].sum(), 1.0) - sb[pick].sum() / max(cb[pick].sum(), 1.0)
    lo, hi = float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))
    return {"delta": round(float(point), 4), "ci_95": [round(lo, 4), round(hi, 4)], "significant": bool(hi < 0 or lo > 0)}


# --------------------------------------------------------------------------------------------- signal replay
def _side_outcomes(
    rows: list[dict[str, Any]], fair_key: str, entry_key: str, close_key: str | None, margin_key: str
) -> dict[str, Any]:
    """Per-game value side vs the live entry line: edge, CLV (side pts), ATS result at the entry line."""
    edge, clv, win, decided, dates = [], [], [], [], []
    for r in rows:
        fair = float(r[fair_key])
        entry = float(r[entry_key])
        side_home = fair < entry
        e_side = entry if side_home else -entry
        edge.append(abs(entry - fair))
        if close_key is not None:
            c = float(r[close_key])
            clv.append(e_side - (c if side_home else -c))
        else:
            clv.append(0.0)
        m = float(r[margin_key])
        cover = (m if side_home else -m) + e_side
        win.append(1.0 if cover > 0 else 0.0)
        decided.append(1.0 if cover != 0 else 0.0)
        dates.append(r["date"])
    return {
        "edge": np.array(edge),
        "clv": np.array(clv),
        "win": np.array(win),
        "decided": np.array(decided),
        "dates": dates,
    }


def _threshold_stats(o: dict[str, Any], thr: float, with_clv: bool) -> dict[str, Any]:
    mask = (o["edge"] >= thr).astype(np.float64)
    n = int(mask.sum())
    dec_mask = mask * o["decided"]
    n_dec = int(dec_mask.sum())
    dates = o["dates"]
    out: dict[str, Any] = {"threshold": thr, "n_triggered": n, "pct_of_slate": round(100.0 * n / max(len(dates), 1), 2)}
    if n == 0:
        return out
    sel = np.where(mask > 0)[0]
    if with_clv:
        clv_sel = o["clv"][sel]
        out["avg_clv_pts"] = round(float(clv_sel.mean()), 4)
        out["avg_clv_ci_95"] = _boot_mean_ci([dates[i] for i in sel], clv_sel)
        out["pct_positive_clv"] = round(100.0 * float((clv_sel > 0).mean()), 2)
    if n_dec:
        dsel = np.where(dec_mask > 0)[0]
        wins = o["win"][dsel]
        wr = float(wins.mean())
        out["n_decided"] = n_dec
        out["ats_wr_pct"] = round(100.0 * wr, 2)
        lo, hi = _boot_mean_ci([dates[i] for i in dsel], wins)
        out["ats_wr_ci_95_pct"] = [round(100.0 * lo, 2), round(100.0 * hi, 2)]
        out["roi_110_pct"] = round(100.0 * (wr * (100.0 / 110.0) - (1.0 - wr)), 2)
    return out


def _nested_threshold(
    rows: list[dict[str, Any]],
    seasons: list[str],
    grid: tuple[float, ...],
    prod_thr: float,
    fair_key: str,
    open_key: str,
    close_key: str,
    margin_key: str,
) -> dict[str, Any]:
    folds: list[dict[str, Any]] = []
    pooled_rows: list[dict[str, Any]] = []
    pooled_sel: list[float] = []
    for i, s in enumerate(seasons):
        train = [r for r in rows if r["season"] in seasons[:i]]
        test = [r for r in rows if r["season"] == s]
        if not train or not test:
            continue
        o_tr = _side_outcomes(train, fair_key, open_key, close_key, margin_key)
        best_thr, best_clv = prod_thr, -1e9
        for thr in grid:
            m = o_tr["edge"] >= thr
            if m.sum() < MIN_TRIGGERS_SELECT:
                continue
            val = float(o_tr["clv"][m].mean())
            if val > best_clv + 1e-12:
                best_thr, best_clv = thr, val
        folds.append({"test_season": s, "train_seasons": seasons[:i], "n_train": len(train), "n_test": len(test),
                      "selected_threshold": best_thr, "train_avg_clv_at_selected": round(best_clv, 4)})
        pooled_rows.extend(test)
        pooled_sel.extend([best_thr] * len(test))
    if not pooled_rows:
        return {"folds": folds, "note": "needs >= 2 seasons with lines"}
    o = _side_outcomes(pooled_rows, fair_key, open_key, close_key, margin_key)
    sel_thr = np.array(pooled_sel)
    m_sel = (o["edge"] >= sel_thr).astype(np.float64)
    m_prod = (o["edge"] >= prod_thr).astype(np.float64)
    return {
        "folds": folds,
        "pooled_oos": {
            "n_games": len(pooled_rows),
            "n_triggers_selected": int(m_sel.sum()),
            "n_triggers_production": int(m_prod.sum()),
            "clv_selected_minus_production": _boot_diff_ci(o["dates"], o["clv"], m_sel, o["clv"], m_prod),
            "ats_wr_selected_minus_production": _boot_diff_ci(
                o["dates"], o["win"], m_sel * o["decided"], o["win"], m_prod * o["decided"]
            ),
        },
    }


def _calibration(rows: list[dict[str, Any]], fair_key: str, entry_key: str, open_key: str, margin_key: str,
                 thr: float, period: str) -> dict[str, Any]:
    """Production (raw fair, prior 0.65 at the live entry line) vs rejected (w=0.30 opener blend, prior 0)."""
    cfgs = {
        "production_live_prior065": lambda r: (float(r[fair_key]), "live", None),
        "rejected_open_blend_w030_prior0": lambda r: (
            ebl.blend_nba_spread_with_opening(float(r[fair_key]), float(r[open_key]), 0.30), None, 0.0
        ),
    }
    out: dict[str, Any] = {}
    for name, fn in cfgs.items():
        recs_all: list[dict[str, Any]] = []
        recs_trig: list[dict[str, Any]] = []
        ev_pos = 0
        for r in rows:
            fair, prior_anchor, prior_w = fn(r)
            entry = float(r[entry_key])
            side_home = fair <= entry
            s_fair = fair if side_home else round(-fair, 2)
            s_mkt = entry if side_home else round(-entry, 2)
            cov, push, _, ev, _ = simulate_spread_probability(
                "NBA", s_fair, s_mkt, -110.0,
                opening_side_line=s_mkt if prior_anchor == "live" else None,
                period=period,
                prior_weight=prior_w,
            )
            m = float(r[margin_key])
            cover = (m if side_home else -m) + s_mkt
            rec = {"cover_prob_pct": cov, "push_prob_pct": push,
                   "outcome": "win" if cover > 0 else ("loss" if cover < 0 else "push")}
            recs_all.append(rec)
            if abs(entry - fair) >= thr:
                recs_trig.append(rec)
                ev_pos += int(ev > 0)
        cal_all = compute_calibration_metrics(recs_all)
        cal_trig = compute_calibration_metrics(recs_trig) if recs_trig else {}
        nopush = [
            100.0 * x["cover_prob_pct"] / max(1e-6, 100.0 - x["push_prob_pct"])
            for x in recs_trig
            if x["outcome"] != "push"
        ]
        wins = sum(1 for x in recs_trig if x["outcome"] == "win")
        dec = sum(1 for x in recs_trig if x["outcome"] != "push")
        out[name] = {
            "n_all": len(recs_all),
            "brier_all": cal_all.get("brier_score"),
            "ece_pp_all": cal_all.get("ece_pp"),
            "n_triggered": len(recs_trig),
            "ev_pos_triggered": ev_pos,
            # No-push conditional cover prob (p_cover / (1 - p_push)) so it is comparable to the push-excluded win rate.
            "mean_cover_prob_triggered_pct": round(float(np.mean(nopush)), 2) if nopush else None,
            "calibration_gap_pp_triggered": cal_trig.get("calibration_gap_pp"),
            "realized_wr_triggered_pct": round(100.0 * wins / dec, 2) if dec else None,
            "brier_triggered": cal_trig.get("brier_score"),
            "ece_pp_triggered": cal_trig.get("ece_pp"),
        }
    return out


def _w_check(rows: list[dict[str, Any]], fair_key: str, open_key: str, close_key: str, margin_key: str) -> dict[str, Any]:
    """Opener-anchored blends vs close/final (zero-leakage). Documents why w=0.30 was rejected."""
    preds = {w: np.array([ebl.blend_nba_spread_with_opening(float(r[fair_key]), float(r[open_key]), w) for r in rows])
             for w in W_CHECK}
    out: dict[str, Any] = {}
    for w in W_CHECK:
        k = f"w_{w:.2f}"
        out[k] = ebl._eval_pred_metrics(rows, preds[w], close_key=close_key, margin_key=margin_key, include_slope=False)
        if w not in (0.0, 1.0):
            out[k]["paired_vs_opener_close"] = ebl._paired_ci(rows, preds[w], preds[0.0], target_key=close_key)
            out[k]["paired_vs_raw_close"] = ebl._paired_ci(rows, preds[w], preds[1.0], target_key=close_key)
    return out


def _track(rows: list[dict[str, Any]], seasons: list[str], *, open_key: str, close_key: str, fair_open: str,
           fair_close: str, margin_key: str, grid: tuple[float, ...], prod_thr: float, period: str) -> dict[str, Any]:
    o_open = _side_outcomes(rows, fair_open, open_key, close_key, margin_key)
    o_close = _side_outcomes(rows, fair_close, close_key, None, margin_key)
    seasons_present = [s for s in seasons if any(r["season"] == s for r in rows)]
    return {
        "n_games": len(rows),
        "seasons": seasons_present,
        "entry_open_zero_leakage": {
            "fair": fair_open,
            "by_threshold": [_threshold_stats(o_open, t, True) for t in grid],
            "by_season": {
                s: [_threshold_stats(_side_outcomes([r for r in rows if r["season"] == s], fair_open, open_key, close_key, margin_key), t, True) for t in grid]
                for s in seasons_present
            },
            "nested_walk_forward": _nested_threshold(rows, seasons_present, grid, prod_thr, fair_open, open_key, close_key, margin_key),
        },
        "entry_close_pretip_sensitivity": {
            "fair": fair_close,
            "by_threshold": [_threshold_stats(o_close, t, False) for t in grid],
        },
        "calibration_entry_open": _calibration(rows, fair_open, open_key, open_key, margin_key, prod_thr, period),
        "opener_blend_check": _w_check(rows, fair_open, open_key, close_key, margin_key),
    }


def _clean(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        v = float(o)
        return None if not np.isfinite(v) else v
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def run(with_an: bool, write_json: bool = True) -> dict[str, Any]:
    _install_an_loader(with_an)
    records, _ = ebl._collect_dataset()
    seasons = [lbl for _, lbl in ebl.SEASONS]
    prod_full = float(settings.nba_edge_threshold)
    prod_1h = float(settings.nba_1h_edge_threshold)

    espn_rows, espn_drop = _hygiene(records, "espn_open", "espn_close")
    corr = float(np.corrcoef([r["raw_preopen"] for r in espn_rows], [r["espn_open"] for r in espn_rows])[0, 1]) if espn_rows else None
    assert corr is None or corr > 0.5, f"ESPN spread sign convention mismatch (corr={corr})"

    out: dict[str, Any] = {
        "description": __doc__.strip().splitlines()[0],
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "production": {
            "fair": "raw model spread, edge vs live line, prior 0.65 at the live line",
            "nba_edge_threshold": prod_full,
            "nba_1h_edge_threshold": prod_1h,
            "nba_tier2_edge_threshold": float(settings.nba_tier2_edge_threshold),
        },
        "hygiene": {
            "an_parser": "ingestors.odds_api._parse_an_spread (G2: pregame main outcomes, symmetric pair)",
            "sign_flip_rule": f"drop sign(open) != sign(close) with |open - close| >= {SIGN_FLIP_MIN_MOVE}",
            "espn_sign_flips_dropped": espn_drop,
            "espn_raw_vs_open_corr": round(corr, 4) if corr is not None else None,
        },
        "espn_bet_dk_full_game": _track(
            espn_rows, seasons, open_key="espn_open", close_key="espn_close", fair_open="raw_preopen",
            fair_close="raw_pretip", margin_key="actual_home_margin", grid=FULL_GRID, prod_thr=prod_full, period="full",
        ),
    }

    # Sensitivity: the sign-flip rule also drops some genuine star-scratch moves (DEN -4.5 -> +1.5), which are
    # favourable CLV for the stale-model side; report production stats with every ESPN row kept.
    espn_all = [r for r in records if r.get("espn_open") is not None and r.get("espn_close") is not None]
    o_all = _side_outcomes(espn_all, "raw_preopen", "espn_open", "espn_close", "actual_home_margin")
    out["espn_bet_dk_full_game"]["sensitivity_no_sign_flip_filter"] = [_threshold_stats(o_all, t, True) for t in FULL_GRID]

    an_rows, an_drop = _hygiene(records, "an_open", "an_close")
    if an_rows:
        out["hygiene"]["an_sign_flips_dropped"] = an_drop
        out["action_network_full_game"] = _track(
            an_rows, seasons, open_key="an_open", close_key="an_close", fair_open="raw_preopen",
            fair_close="raw_pretip", margin_key="actual_home_margin", grid=FULL_GRID, prod_thr=prod_full, period="full",
        )
        h1 = [r for r in records if r.get("actual_1h_home_margin") is not None]
        h1_rows, h1_drop = _hygiene(h1, "an_open_1h", "an_close_1h")
        out["hygiene"]["an_1h_sign_flips_dropped"] = h1_drop
        if h1_rows:
            out["action_network_1h"] = _track(
                h1_rows, seasons, open_key="an_open_1h", close_key="an_close_1h", fair_open="raw_1h_preopen",
                fair_close="raw_1h_pretip", margin_key="actual_1h_home_margin", grid=H1_GRID, prod_thr=prod_1h, period="1h",
            )
    else:
        out["action_network_full_game"] = {"status": "pending", "reason": "Action Network not reachable here; run with --with-an locally"}
        out["action_network_1h"] = {"status": "pending", "reason": "1H spreads only exist in the Action Network track"}

    decisions: dict[str, Any] = {}
    for key, prod_thr in (("espn_bet_dk_full_game", prod_full), ("action_network_full_game", prod_full), ("action_network_1h", prod_1h)):
        tr = out.get(key) or {}
        nested = ((tr.get("entry_open_zero_leakage") or {}).get("nested_walk_forward") or {}).get("pooled_oos")
        if not nested:
            decisions[key] = {"threshold": prod_thr, "changed": False, "reason": "no nested OOS available"}
            continue
        clv_d = nested["clv_selected_minus_production"]
        wr_d = nested["ats_wr_selected_minus_production"]
        sig_better = bool(clv_d.get("significant") and (clv_d.get("delta") or 0) > 0 and (wr_d.get("delta") or 0) >= 0)
        folds = tr["entry_open_zero_leakage"]["nested_walk_forward"]["folds"]
        decisions[key] = {
            "threshold": folds[-1]["selected_threshold"] if sig_better else prod_thr,
            "changed": sig_better,
            "reason": "nested OOS CLV gain significant" if sig_better else "nested OOS difference vs production not significant (or worse): keep production",
        }
    out["decision"] = decisions
    out = _clean(out)
    if write_json:
        OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--with-an", action="store_true", help="also fetch/use Action Network open/close (event + 1H)")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    res = run(with_an=args.with_an, write_json=not args.no_write)
    print(json.dumps({"hygiene": res["hygiene"], "decision": res["decision"]}, indent=2))
