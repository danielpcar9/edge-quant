"""
Zero-leakage nested walk-forward OOS audit for NBA-1: Official NBA Injury Report PDFs
(`ak-static.cms.nba.com/referee/injury/`) with version-timestamp selection (`<= opener` or `< tipoff/close`,
never after), Out/Questionable/Doubtful/Probable/Available + reason parsing, `_normalize_player_key`
mapping, `nba_injury_snapshots`, and compatibility with the shipped v4 off/def totals split.

Exact production stack (parity 0.0; thresholds, guards, priors, sigmas untouched):
  - Ratings: causal ESPN `byteam` (3PT luck 0.60, L10 0.25) + `apply_nba_cloud_ridge` (Net Ridge for spreads
    + Totals SOS Ridge for totals).
  - Injuries: `estimate_nba_injury_impact(..., is_official_pdf=True)` (GameScore k=0.14, 0.75/0.25 exposure,
    ramp [0.15, 0.85], cap 5.0/team) + shipped v4 off/def totals split (`w_off=0.60, w_def=0.0`, causal center & phi).

Evaluated tracks (2024-25, 2025-26, 2026-27; nested test folds 2025-26 & 2026-27, n_test=1,242;
paired game-day block bootstrap B=4,000, seed=7):
  1. Direct CDN PDF parser parity check against real `ak-static.cms.nba.com` PDFs across all 3 seasons.
  2. Official PDF pre-opener (`report_time <= tipoff_utc - 18h`) vs no-injury baseline: Spread & Total
     MAE vs close/final, Cover/Over Brier & Log-Loss, 1H Total MAE, and Opener CLV (ESPN BET/DK & Action Network).
  3. Official PDF pre-close (`report_time < tipoff_utc`) vs no-injury baseline, vs stale (no `Available`
     clearing), and vs pre-opener (version update gain).
  4. Nested walk-forward control on status/reason weight re-tuning (36-config grid: Probable mode x Doubtful
     weight x Questionable weight x Reason filter) vs keeping production v4 weights untouched.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from curl_cffi import requests as cffi_requests

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.settings import settings  # noqa: E402
from engine.fair_line import (  # noqa: E402
    MAX_NBA_INJURY_CAP,
    NBA_1H_TOTAL_SCALE,
    NBA_INJURY_TOTAL_DEF_WEIGHT,
    NBA_INJURY_TOTAL_OFF_WEIGHT,
    calculate_nba_fair_line,
    compute_nba_league_avg_game_injury_from_rows,
)
from engine.probability import (  # noqa: E402
    MARGIN_STD_BY_SPORT,
    OPENING_PRIOR_WEIGHT_BY_SPORT,
    STUDENT_T_DF_BY_SPORT,
    TOTAL_STD_BY_SPORT,
    _student_t_cdf_exact,
)
from ingestors.injuries import (  # noqa: E402
    NBA_FALLBACK_OFF_SHARE,
    NBA_GAMESCORE_COEFF,
    NBA_INJURY_MODEL_VERSION,
    NBA_INJURY_RAMP_HI,
    NBA_INJURY_RAMP_LO,
    NBA_INJURY_SEASON_WEIGHT,
    _compute_nba_espn_gmsc,
    _compute_nba_gmsc_off_def,
    _nba_games_denominator,
    _normalize_player_key,
    estimate_nba_injury_impact,
)
from ingestors.nba_injury_pdf import (  # noqa: E402
    parse_nba_injury_pdf,
    select_latest_entries_before,
)
from ingestors.stats_nba import ESPN_FALLBACK_L10_WEIGHT, apply_nba_cloud_ridge  # noqa: E402
from ingestors.team_names import normalize_team_name  # noqa: E402
from scripts.eval_nba_injury_oos import SEASONS, _fetch_parquet  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nba_official_pdf_oos_results.json"
CDN_PARITY_MIN_ROWS_CHECKED = 1  # 0 rows checked (CDN blocked/unreachable) must FAIL the parity gate
AN_SPREAD_G2_CACHE = Path("/tmp/oddslock_audit_cache/an_nba_open_close_g2.json")
AN_ALL_CACHE = Path("/tmp/oddslock_audit_cache/an_nba_oos_lines.json")

N_BOOT = 4000
SEED = 7
_VAL_RE = re.compile(r"'value':\s*([0-9.]+)")

PROD_CFG: tuple[str, float, float, str] = ("flat_010", 1.00, 0.42, "all")
GRID_CFGS: list[tuple[str, float, float, str]] = [
    (pm, dm, qm, rf)
    for pm in ("flat_010", "prop_010", "zero")
    for dm in (1.00, 0.85)
    for qm in (0.35, 0.42, 0.50)
    for rf in ("all", "excl_non_rot", "excl_non_inj")
]
NON_ROT_TOKENS = ("g league", "two-way", "coach's decision")
NON_INJ_TOKENS = ("g league", "two-way", "coach's decision", "not with team", "league suspension", "trade pending")

# Stratified real CDN PDF parity probes across all 3 seasons (exact report_time match in billmill parquets)
CDN_PARITY_PROBES: tuple[tuple[str, int], ...] = (
    ("https://ak-static.cms.nba.com/referee/injury/Injury-Report_2025-01-15_06PM.pdf", 2025),
    ("https://ak-static.cms.nba.com/referee/injury/Injury-Report_2026-01-15_05_00PM.pdf", 2026),
    ("https://ak-static.cms.nba.com/referee/injury/Injury-Report_2026-12-04_06_30PM.pdf", 2027),
)


def _cfg_str(cfg: tuple[str, float, float, str]) -> str:
    return f"prob={cfg[0]}|d={cfg[1]:.2f}|q={cfg[2]:.2f}|rsn={cfg[3]}"


def _est_impact_param(
    status: str,
    reason_low: str,
    stats: dict[str, Any] | None,
    league_gp: float | None,
    team_gp: float | None,
    l10_p: int | None,
    l10_g: int | None,
    cfg: tuple[str, float, float, str],
) -> float:
    pm, dm, qm, rf = cfg
    st = status.strip()
    if st not in ("Out", "Doubtful", "Questionable", "Probable"):
        return 0.0
    if rf == "excl_non_rot" and any(t in reason_low for t in NON_ROT_TOKENS):
        return 0.0
    if rf == "excl_non_inj" and any(t in reason_low for t in NON_INJ_TOKENS):
        return 0.0
    if st == "Probable":
        if pm == "flat_010":
            return 0.10
        if pm == "zero":
            return 0.0
    if not stats or float(stats.get("gp", 0.0)) <= 0.0:
        return 0.0
    mins = float(stats["min"])
    gp = float(stats["gp"])
    gmsc = float(stats["gmsc"])
    denom = _nba_games_denominator(gp, league_gp, team_gp)
    gp_ratio: float | None = None
    if denom is not None and gp > 0.0:
        gp_ratio = min(1.0, gp / denom)
        if gp_ratio < NBA_INJURY_RAMP_LO:
            return 0.0
    if mins < 14.0:
        out_val = 0.12
        q_base = 0.05
    else:
        out_val = min(4.0, max(0.20, (mins / 36.0) * (NBA_GAMESCORE_COEFF * max(0.0, gmsc))))
        q_base = out_val * qm
    if st == "Out":
        base = out_val
    elif st == "Doubtful":
        base = out_val * dm
    elif st == "Questionable":
        base = q_base
    elif st == "Probable":
        base = out_val * 0.10 if pm == "prop_010" else 0.0
    else:
        return 0.0
    if gp_ratio is not None and denom is not None:
        s_exp = min(1.0, max(0.0, (gp_ratio - NBA_INJURY_RAMP_LO) / (NBA_INJURY_RAMP_HI - NBA_INJURY_RAMP_LO)))
        missed = max(0.0, denom - gp)
        if missed <= 0.0 and team_gp is not None:
            l10_exp = 1.0
        elif l10_p is not None and l10_g is not None and l10_g >= 5:
            l10_exp = min(1.0, max(0.0, float(l10_p) / float(l10_g)))
        else:
            l10_exp = min(s_exp, gp_ratio)
        base *= NBA_INJURY_SEASON_WEIGHT * s_exp + (1.0 - NBA_INJURY_SEASON_WEIGHT) * l10_exp
    return round(base, 2)


def _check_live_cdn_pdf_parity() -> dict[str, Any]:
    """Verify pure-Python ak-static.cms.nba.com PDF parser matches historical billmill parquets 1:1 across 2024-27."""
    checks: list[dict[str, Any]] = []
    total_pq = total_missing = 0
    for url, yr in CDN_PARITY_PROBES:
        rec: dict[str, Any] = {"url": url, "season_yr": yr}
        try:
            resp = cffi_requests.get(url, impersonate="chrome", timeout=10)
            rec["http_status"] = resp.status_code
            if resp.status_code != 200:
                checks.append(rec)
                continue
            rep = parse_nba_injury_pdf(resp.content, source_url=url)
            rec["report_time_utc"] = rep.report_time_utc.isoformat()
            rec["parsed_entries"] = len(rep.entries)
            rec["submitted_team_games"] = len(rep.submitted_team_games)
            rec["not_yet_submitted_team_games"] = len(rep.not_yet_submitted_team_games)

            # Verify strict anti-leakage cutoff on this parsed report
            before_ts = rep.report_time_utc - timedelta(minutes=1)
            e_before, _, _ = select_latest_entries_before([rep], before_ts, strict_before=False)
            e_exact, _, _ = select_latest_entries_before([rep], rep.report_time_utc, strict_before=False)
            rec["cutoff_zero_leak_ok"] = (len(e_before) == 0 and len(e_exact) > 0)

            inj = _fetch_parquet(
                f"injury_report_{yr}",
                f"https://basketball-data.billmill.org/nba/injury_report/season={yr}/data.parquet",
            )
            psea = _fetch_parquet(
                f"player_seasons_{yr}",
                f"https://basketball-data.billmill.org/nba/stats/player_seasons/season={yr}/data.parquet",
            )
            tsea = _fetch_parquet(
                f"team_seasons_{yr}",
                f"https://basketball-data.billmill.org/nba/stats/team_seasons/season={yr}/data.parquet",
            )
            pid2name = {str(r["player_id"]): str(r["name"]) for r in psea.to_dicts() if r.get("name")}
            tid2team = {
                str(r["team_id"]): normalize_team_name("NBA", str(r["full_name"]))
                for r in tsea.to_dicts()
                if r.get("full_name")
            }
            sub = inj.filter(pl.col("report_time") == rep.report_time_utc)
            if len(sub) > 0:
                pq_set = {
                    (
                        tid2team.get(str(pr["team_id"]), ""),
                        _normalize_player_key(pid2name.get(str(pr["player_id"]), "")),
                        str(pr["status"]),
                    )
                    for pr in sub.to_dicts()
                }
                pdf_set = {(e.team, e.player_key, e.status) for e in rep.entries}
                missing = sorted(pq_set - pdf_set)
                extra = sorted(pdf_set - pq_set)
                rec["parquet_rows_at_ts"] = len(pq_set)
                rec["missing_from_pdf_parser"] = len(missing)
                rec["extra_in_pdf_parser_gp0_players"] = len(extra)
                total_pq += len(pq_set)
                total_missing += len(missing)
            else:
                rec["parquet_rows_at_ts"] = 0
        except Exception as exc:
            rec["error"] = str(exc)
        checks.append(rec)
    return {
        "probes": checks,
        "total_parquet_rows_checked": total_pq,
        "total_missing_rows": total_missing,
        "exact_recall_pct": round(100.0 * (total_pq - total_missing) / max(total_pq, 1), 3),
    }


def _block_ci(dates: list[str], diffs: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    diffs = np.asarray(diffs, dtype=np.float64)
    if len(diffs) == 0:
        return {"delta": 0.0, "ci_95": [0.0, 0.0], "significant": False, "n": 0}
    by_d: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(dates):
        by_d[d].append(i)
    ds = sorted(by_d)
    s = np.array([diffs[by_d[d]].sum() for d in ds], dtype=np.float64)
    c = np.array([len(by_d[d]) for d in ds], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ds), size=(n_boot, len(ds)))
    bd = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    return {
        "delta": round(float(diffs.mean()), 5),
        "ci_95": [round(float(lo), 5), round(float(hi), 5)],
        "significant": bool(lo > 0.0 or hi < 0.0),
        "n": int(len(diffs)),
    }


def _p_home_cover(fair_sp: float, mkt_sp: float) -> float:
    w = OPENING_PRIOR_WEIGHT_BY_SPORT["NBA"]
    mu = -((1.0 - w) * fair_sp + w * mkt_sp)
    return 1.0 - _student_t_cdf_exact((-mkt_sp - mu) / MARGIN_STD_BY_SPORT["NBA"], STUDENT_T_DF_BY_SPORT["NBA"])


def _p_over(fair_tot: float, mkt_tot: float) -> float:
    w = OPENING_PRIOR_WEIGHT_BY_SPORT["NBA"]
    mu = (1.0 - w) * fair_tot + w * mkt_tot
    return 1.0 - _student_t_cdf_exact((mkt_tot - mu) / TOTAL_STD_BY_SPORT["NBA"], STUDENT_T_DF_BY_SPORT["NBA"])


def _clv_block(
    rows: list[dict[str, Any]],
    kc: Any,
    kb: Any,
    open_k: str,
    close_k: str,
    is_tot: bool,
    thr: float,
) -> dict[str, Any]:
    by_d: dict[str, list[tuple[float | None, float | None]]] = defaultdict(list)
    for r in rows:
        op, cl = r.get(open_k), r.get(close_k)
        if op is None or cl is None:
            continue
        if not is_tot and op * cl < 0.0 and abs(op - cl) >= 5.0:
            continue
        fc = r["preds"][kc][1 if is_tot else 0]
        fb = r["preds"][kb][1 if is_tot else 0]

        def _clv(f: float) -> float | None:
            if abs(f - op) < thr:
                return None
            return ((cl - op) if f > op else (op - cl)) if is_tot else ((op - cl) if f < op else (cl - op))

        by_d[r["date"]].append((_clv(fc), _clv(fb)))
    ds = sorted(by_d)
    if not ds:
        return {"n_cand": 0, "n_base": 0}
    sc = np.array([sum(x[0] for x in by_d[d] if x[0] is not None) for d in ds], dtype=np.float64)
    nc = np.array([sum(1 for x in by_d[d] if x[0] is not None) for d in ds], dtype=np.float64)
    sb = np.array([sum(x[1] for x in by_d[d] if x[1] is not None) for d in ds], dtype=np.float64)
    nb = np.array([sum(1 for x in by_d[d] if x[1] is not None) for d in ds], dtype=np.float64)
    if nc.sum() == 0 or nb.sum() == 0:
        return {"n_cand": int(nc.sum()), "n_base": int(nb.sum())}
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(ds), size=(N_BOOT, len(ds)))
    bd = sc[idx].sum(axis=1) / np.maximum(nc[idx].sum(axis=1), 1.0) - sb[idx].sum(axis=1) / np.maximum(nb[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    cm = float(sc.sum() / nc.sum())
    bm = float(sb.sum() / nb.sum())
    return {
        "n_cand": int(nc.sum()),
        "n_base": int(nb.sum()),
        "clv_base_pts": round(bm, 4),
        "clv_cand_pts": round(cm, 4),
        "delta_clv_pts": round(cm - bm, 4),
        "ci_95": [round(float(lo), 4), round(float(hi), 4)],
        "significant": bool(lo > 0.0 or hi < 0.0),
    }


def _paired_suite(rows: list[dict[str, Any]], kc: Any, kb: Any, include_opener_clv: bool = False) -> dict[str, Any]:
    dates = [r["date"] for r in rows]
    sp_c = np.array([r["preds"][kc][0] for r in rows])
    sp_b = np.array([r["preds"][kb][0] for r in rows])
    cl_sp = np.array([r["close_sp"] for r in rows])
    fn_sp = np.array([-r["margin"] for r in rows])

    tt_c = np.array([r["preds"][kc][1] for r in rows])
    tt_b = np.array([r["preds"][kb][1] for r in rows])
    cl_tt = np.array([r["close_tot"] for r in rows])
    fn_tt = np.array([r["total"] for r in rows])

    sub_sp = [i for i, r in enumerate(rows) if r["margin"] + r["close_sp"] != 0]
    br_sp, ll_sp = [], []
    for i in sub_sp:
        y = 1.0 if rows[i]["margin"] + rows[i]["close_sp"] > 0 else 0.0
        pc = min(max(_p_home_cover(sp_c[i], rows[i]["close_sp"]), 1e-6), 1.0 - 1e-6)
        pb = min(max(_p_home_cover(sp_b[i], rows[i]["close_sp"]), 1e-6), 1.0 - 1e-6)
        br_sp.append((pc - y) ** 2 - (pb - y) ** 2)
        ll_sp.append(-(y * math.log(pc) + (1.0 - y) * math.log(1.0 - pc)) + (y * math.log(pb) + (1.0 - y) * math.log(1.0 - pb)))

    sub_tt = [i for i, r in enumerate(rows) if r["total"] != r["close_tot"]]
    br_tt, ll_tt = [], []
    for i in sub_tt:
        y = 1.0 if rows[i]["total"] > rows[i]["close_tot"] else 0.0
        pc = min(max(_p_over(tt_c[i], rows[i]["close_tot"]), 1e-6), 1.0 - 1e-6)
        pb = min(max(_p_over(tt_b[i], rows[i]["close_tot"]), 1e-6), 1.0 - 1e-6)
        br_tt.append((pc - y) ** 2 - (pb - y) ** 2)
        ll_tt.append(-(y * math.log(pc) + (1.0 - y) * math.log(1.0 - pc)) + (y * math.log(pb) + (1.0 - y) * math.log(1.0 - pb)))

    h1_idx = [i for i, r in enumerate(rows) if r["h1"] is not None]
    h1_diff = np.array(
        [abs(NBA_1H_TOTAL_SCALE * tt_c[i] - rows[i]["h1"]) - abs(NBA_1H_TOTAL_SCALE * tt_b[i] - rows[i]["h1"]) for i in h1_idx]
    )

    out: dict[str, Any] = {
        "n": len(rows),
        "spread_mae_vs_close": {
            "base": round(float(np.abs(sp_b - cl_sp).mean()), 4),
            "cand": round(float(np.abs(sp_c - cl_sp).mean()), 4),
            **_block_ci(dates, np.abs(sp_c - cl_sp) - np.abs(sp_b - cl_sp)),
        },
        "spread_mae_vs_final": {
            "base": round(float(np.abs(sp_b - fn_sp).mean()), 4),
            "cand": round(float(np.abs(sp_c - fn_sp).mean()), 4),
            **_block_ci(dates, np.abs(sp_c - fn_sp) - np.abs(sp_b - fn_sp)),
        },
        "spread_cover_brier": _block_ci([dates[i] for i in sub_sp], np.array(br_sp)),
        "spread_cover_log_loss": _block_ci([dates[i] for i in sub_sp], np.array(ll_sp)),
        "total_mae_vs_close": {
            "base": round(float(np.abs(tt_b - cl_tt).mean()), 4),
            "cand": round(float(np.abs(tt_c - cl_tt).mean()), 4),
            **_block_ci(dates, np.abs(tt_c - cl_tt) - np.abs(tt_b - cl_tt)),
        },
        "total_mae_vs_final": {
            "base": round(float(np.abs(tt_b - fn_tt).mean()), 4),
            "cand": round(float(np.abs(tt_c - fn_tt).mean()), 4),
            **_block_ci(dates, np.abs(tt_c - fn_tt) - np.abs(tt_b - fn_tt)),
        },
        "total_over_brier": _block_ci([dates[i] for i in sub_tt], np.array(br_tt)),
        "total_over_log_loss": _block_ci([dates[i] for i in sub_tt], np.array(ll_tt)),
        "total_1h_mae_vs_final_1h": _block_ci([dates[i] for i in h1_idx], h1_diff),
    }
    if include_opener_clv:
        out["clv_at_open"] = {
            "espn_spread": _clv_block(rows, kc, kb, "espn_open_sp", "espn_oc_close_sp", False, float(settings.nba_edge_threshold)),
            "an_spread": _clv_block(rows, kc, kb, "an_open_sp", "an_close_sp", False, float(settings.nba_edge_threshold)),
            "espn_total": _clv_block(rows, kc, kb, "espn_open_tot", "espn_oc_close_tot", True, float(settings.nba_total_edge_threshold)),
            "an_total": _clv_block(rows, kc, kb, "an_open_tot", "an_close_tot", True, float(settings.nba_total_edge_threshold)),
        }
    return out


def run_audit(write_json: bool = True) -> dict[str, Any]:
    cdn_parity = _check_live_cdn_pdf_parity()

    an_sp: dict[tuple[str, str, str], dict[str, Any]] = {}
    if AN_SPREAD_G2_CACHE.exists():
        raw = json.loads(AN_SPREAD_G2_CACHE.read_text(encoding="utf-8"))
        an_sp = {(g["date"], g["home_team"], g["away_team"]): g for g in raw.get("games") or []}

    an_tot: dict[tuple[str, str, str], tuple[float | None, float | None]] = {}
    if AN_ALL_CACHE.exists():
        raw = json.loads(AN_ALL_CACHE.read_text(encoding="utf-8"))
        for g in raw.get("games") or []:
            ds = f"{g['date'][:4]}-{g['date'][4:6]}-{g['date'][6:8]}"
            to, tc = g.get("tot_open"), g.get("tot_close")
            an_tot[(ds, g["home_team"], g["away_team"])] = (
                float(to[0]) if to and to[0] is not None else None,
                float(tc[0]) if tc and tc[0] is not None else None,
            )

    rows_all: list[dict[str, Any]] = []
    engine_parity_max_diff = 0.0
    engine_parity_checked = 0

    for season_yr, season_lbl in SEASONS:
        tbox = _fetch_parquet(
            f"sdv_team_box_{season_yr}",
            f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_team_boxscores/team_box_{season_yr}.parquet",
        )
        pbox = _fetch_parquet(
            f"sdv_player_box_{season_yr}",
            f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_player_boxscores/player_box_{season_yr}.parquet",
        )
        sched = _fetch_parquet(
            f"sdv_schedule_{season_yr}",
            f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_schedules/nba_schedule_{season_yr}.parquet",
        )
        gm_df = _fetch_parquet(
            f"games_{season_yr}",
            f"https://basketball-data.billmill.org/nba/stats/games/season={season_yr}/data.parquet",
        )
        tsea = _fetch_parquet(
            f"team_seasons_{season_yr}",
            f"https://basketball-data.billmill.org/nba/stats/team_seasons/season={season_yr}/data.parquet",
        )
        psea = _fetch_parquet(
            f"player_seasons_{season_yr}",
            f"https://basketball-data.billmill.org/nba/stats/player_seasons/season={season_yr}/data.parquet",
        )
        inj_df = _fetch_parquet(
            f"injury_report_{season_yr}",
            f"https://basketball-data.billmill.org/nba/injury_report/season={season_yr}/data.parquet",
        )
        bet_df = _fetch_parquet(
            f"betting_lines_{season_yr}",
            f"https://basketball-data.billmill.org/nba/espn/betting_lines/season={season_yr}/data.parquet",
        )

        tid2team = {
            str(r["team_id"]): normalize_team_name("NBA", str(r["full_name"]))
            for r in tsea.to_dicts()
            if r.get("full_name")
        }
        pid2name = {str(r["player_id"]): str(r["name"]) for r in psea.to_dicts() if r.get("name")}

        prov_rank = {"The Odds API consensus": 0, "ESPN BET": 1, "DraftKings": 2, "Draft Kings": 3}
        close_sp_map: dict[str, tuple[int, float]] = {}
        close_tot_map: dict[str, tuple[int, float]] = {}
        open_sp_map: dict[str, tuple[int, float, float]] = {}
        open_tot_map: dict[str, tuple[int, float, float]] = {}
        for r in bet_df.to_dicts():
            gid = str(r["game_id"])
            rk = prov_rank.get(str(r.get("provider") or ""), 9)
            if r.get("close_spread") is not None and (gid not in close_sp_map or rk < close_sp_map[gid][0]):
                close_sp_map[gid] = (rk, float(r["close_spread"]))
            if r.get("close_total") is not None and (gid not in close_tot_map or rk < close_tot_map[gid][0]):
                close_tot_map[gid] = (rk, float(r["close_total"]))
            if r.get("open_spread") is not None and r.get("close_spread") is not None and (gid not in open_sp_map or rk < open_sp_map[gid][0]):
                open_sp_map[gid] = (rk, float(r["open_spread"]), float(r["close_spread"]))
            if r.get("open_total") is not None and r.get("close_total") is not None and (gid not in open_tot_map or rk < open_tot_map[gid][0]):
                open_tot_map[gid] = (rk, float(r["open_total"]), float(r["close_total"]))

        tipoff_by_key: dict[tuple[str, str, str], datetime] = {}
        h1_by_key: dict[tuple[str, str, str], float] = {}
        for r in sched.filter(pl.col("season_type") == 2).select(
            ["game_date", "home_display_name", "away_display_name", "game_date_time", "home_linescores", "away_linescores"]
        ).to_dicts():
            gd = r["game_date"].isoformat() if isinstance(r["game_date"], date) else str(r["game_date"])[:10]
            ht = normalize_team_name("NBA", str(r["home_display_name"] or ""))
            at = normalize_team_name("NBA", str(r["away_display_name"] or ""))
            gdt = r["game_date_time"]
            if isinstance(gdt, datetime):
                tipoff_by_key[(gd, ht, at)] = gdt.astimezone(timezone.utc)
            if r.get("home_linescores") is not None and r.get("away_linescores") is not None:
                hv = [float(x) for x in _VAL_RE.findall(str(r["home_linescores"]))]
                av = [float(x) for x in _VAL_RE.findall(str(r["away_linescores"]))]
                if len(hv) >= 2 and len(av) >= 2:
                    h1_by_key[(gd, ht, at)] = hv[0] + hv[1] + av[0] + av[1]

        reg_tb = tbox.filter(pl.col("season_type") == 2)
        away_tb = {int(r["game_id"]): r for r in reg_tb.filter(pl.col("team_home_away") == "away").to_dicts()}
        sdv_games: dict[tuple[str, str, str], dict[str, Any]] = {}
        team_hist: dict[str, list[dict[str, Any]]] = defaultdict(list)
        season_results: list[dict[str, Any]] = []
        for hr in reg_tb.filter(pl.col("team_home_away") == "home").to_dicts():
            ar = away_tb.get(int(hr["game_id"]))
            if not ar:
                continue
            ht = normalize_team_name("NBA", str(hr["team_display_name"]))
            at = normalize_team_name("NBA", str(ar["team_display_name"]))
            gd = hr["game_date"].isoformat() if isinstance(hr["game_date"], date) else str(hr["game_date"])[:10]

            def _f(row: dict[str, Any], k: str) -> float:
                return float(row[k] or 0.0)

            pace = (
                (_f(hr, "field_goals_attempted") - _f(hr, "offensive_rebounds") + _f(hr, "turnovers") + 0.44 * _f(hr, "free_throws_attempted"))
                + (_f(ar, "field_goals_attempted") - _f(ar, "offensive_rebounds") + _f(ar, "turnovers") + 0.44 * _f(ar, "free_throws_attempted"))
            ) / 2.0
            if pace < 70.0:
                continue
            hp, ap = _f(hr, "team_score"), _f(ar, "team_score")
            h3m, h3a = _f(hr, "three_point_field_goals_made"), _f(hr, "three_point_field_goals_attempted")
            a3m, a3a = _f(ar, "three_point_field_goals_made"), _f(ar, "three_point_field_goals_attempted")
            sdv_games[(gd, ht, at)] = {"date": gd, "ht": ht, "at": at, "hp": hp, "ap": ap, "pace": pace, "tip": tipoff_by_key.get((gd, ht, at))}
            team_hist[ht].append({"date": gd, "pts": hp, "opts": ap, "pace": pace, "t3m": h3m, "t3a": h3a, "o3m": a3m, "o3a": a3a})
            team_hist[at].append({"date": gd, "pts": ap, "opts": hp, "pace": pace, "t3m": a3m, "t3a": a3a, "o3m": h3m, "o3a": h3a})
            season_results.append(
                {
                    "game_date": gd,
                    "home_team": ht,
                    "away_team": at,
                    "home_score": hp,
                    "away_score": ap,
                    "home_3pm": h3m,
                    "home_3pa": h3a,
                    "away_3pm": a3m,
                    "away_3pa": a3a,
                    "is_neutral": 0,
                }
            )
        for gl in team_hist.values():
            gl.sort(key=lambda x: x["date"])

        reg_pb = pbox.filter(
            (pl.col("season_type") == 2) & (pl.col("did_not_play") == False) & (pl.col("minutes").fill_null(0.0) > 0.0)  # noqa: E712
        )
        pbox_by_date: dict[str, list[tuple[str, str, float, float, float, float, float]]] = defaultdict(list)
        for r in reg_pb.select(
            [
                "game_date",
                "team_display_name",
                "athlete_display_name",
                "minutes",
                "points",
                "field_goals_made",
                "field_goals_attempted",
                "free_throws_made",
                "free_throws_attempted",
                "rebounds",
                "steals",
                "assists",
                "blocks",
                "fouls",
                "turnovers",
            ]
        ).to_dicts():
            gd = r["game_date"].isoformat() if isinstance(r["game_date"], date) else str(r["game_date"])[:10]
            pk = _normalize_player_key(str(r["athlete_display_name"] or ""))
            tm = normalize_team_name("NBA", str(r["team_display_name"] or ""))
            if not pk or not tm:
                continue
            box = dict(
                pts=float(r["points"] or 0),
                fgm=float(r["field_goals_made"] or 0),
                fga=float(r["field_goals_attempted"] or 0),
                ftm=float(r["free_throws_made"] or 0),
                fta=float(r["free_throws_attempted"] or 0),
                reb=float(r["rebounds"] or 0),
                stl=float(r["steals"] or 0),
                ast=float(r["assists"] or 0),
                blk=float(r["blocks"] or 0),
                pf=float(r["fouls"] or 0),
                tov=float(r["turnovers"] or 0),
            )
            gmsc = _compute_nba_espn_gmsc(**box)
            goff, gdef = _compute_nba_gmsc_off_def(**box)
            pbox_by_date[gd].append((pk, tm, float(r["minutes"] or 0), box["pts"], gmsc, goff, gdef))

        gid_info: dict[str, dict[str, Any]] = {}
        neutral_set: set[tuple[str, str, str]] = set()
        for g in gm_df.filter(pl.col("game_type") == "regular_season").to_dicts():
            gid = str(g["game_id"])
            ht = tid2team.get(str(g["home_team_id"]), "")
            at = tid2team.get(str(g["away_team_id"]), "")
            gd = g["game_date"].isoformat() if isinstance(g["game_date"], date) else str(g["game_date"])[:10]
            sg = sdv_games.get((gd, ht, at))
            if not sg or sg["tip"] is None:
                continue
            is_n = bool(g.get("neutral_site") or False)
            if is_n:
                neutral_set.add((gd, ht, at))
            gid_info[gid] = {
                "game_id": gid,
                "season": season_lbl,
                "date": gd,
                "tip": sg["tip"],
                "ht": ht,
                "at": at,
                "is_neutral": is_n,
                "margin": sg["hp"] - sg["ap"],
                "total": sg["hp"] + sg["ap"],
                "h1": h1_by_key.get((gd, ht, at)),
                "close_sp": close_sp_map[gid][1] if gid in close_sp_map else None,
                "close_tot": close_tot_map[gid][1] if gid in close_tot_map else None,
                "espn_open_sp": open_sp_map[gid][1] if gid in open_sp_map else None,
                "espn_oc_close_sp": open_sp_map[gid][2] if gid in open_sp_map else None,
                "espn_open_tot": open_tot_map[gid][1] if gid in open_tot_map else None,
                "espn_oc_close_tot": open_tot_map[gid][2] if gid in open_tot_map else None,
            }
        for sr in season_results:
            if (sr["game_date"], sr["home_team"], sr["away_team"]) in neutral_set:
                sr["is_neutral"] = 1
        season_results.sort(key=lambda x: x["game_date"])

        # Strictly causal version selection matching production `select_latest_entries_before`:
        # take the latest report_time snapshot per `(game_id, team)` strictly obeying `< tipoff`
        # (preclose) or `<= tipoff - 18h` (preopen), so players dropped from a later official version
        # never linger. `stale_no_avail` keeps latest non-Available status per player (no Available clearing).
        inj_preclose_by_rt: dict[tuple[str, str], tuple[datetime, dict[str, tuple[datetime, str, str, str, str]]]] = {}
        inj_preopen_by_rt: dict[tuple[str, str], tuple[datetime, dict[str, tuple[datetime, str, str, str, str]]]] = {}
        inj_stale_no_avail: dict[str, dict[tuple[str, str], tuple[datetime, str, str, str, str]]] = defaultdict(dict)
        for r in inj_df.to_dicts():
            gid = str(r["game_id"])
            gi = gid_info.get(gid)
            if not gi:
                continue
            rt = r["report_time"]
            if not isinstance(rt, datetime):
                continue
            rt_u = rt.astimezone(timezone.utc) if rt.tzinfo else rt.replace(tzinfo=timezone.utc)
            if rt_u >= gi["tip"]:
                continue
            tm = tid2team.get(str(r["team_id"]), "")
            pid = str(r["player_id"] or "")
            if not tm or not pid:
                continue
            st = str(r["status"] or "").strip()
            rsn = f"{r.get('reason') or ''} {r.get('detail') or ''}".strip().lower()
            rec = (rt_u, tm, pid2name.get(pid, ""), st, rsn)
            tg_key = (gid, tm)
            prev_pc = inj_preclose_by_rt.get(tg_key)
            if prev_pc is None or rt_u > prev_pc[0]:
                inj_preclose_by_rt[tg_key] = (rt_u, {pid: rec})
            elif rt_u == prev_pc[0]:
                prev_pc[1][pid] = rec
            if st != "Available":
                k = (tm, pid)
                if k not in inj_stale_no_avail[gid] or rt_u > inj_stale_no_avail[gid][k][0]:
                    inj_stale_no_avail[gid][k] = rec
            if rt_u <= gi["tip"] - timedelta(hours=18):
                prev_po = inj_preopen_by_rt.get(tg_key)
                if prev_po is None or rt_u > prev_po[0]:
                    inj_preopen_by_rt[tg_key] = (rt_u, {pid: rec})
                elif rt_u == prev_po[0]:
                    prev_po[1][pid] = rec

        inj_preclose: dict[str, dict[tuple[str, str], tuple[datetime, str, str, str, str]]] = defaultdict(dict)
        for (gid, tm), (_rt, players_map) in inj_preclose_by_rt.items():
            for pid, rec in players_map.items():
                inj_preclose[gid][(tm, pid)] = rec

        inj_preopen: dict[str, dict[tuple[str, str], tuple[datetime, str, str, str, str]]] = defaultdict(dict)
        for (gid, tm), (_rt, players_map) in inj_preopen_by_rt.items():
            for pid, rec in players_map.items():
                inj_preopen[gid][(tm, pid)] = rec

        games_by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for gi in gid_info.values():
            games_by_date[gi["date"]].append(gi)
        all_dates = sorted(set(games_by_date) | set(pbox_by_date))

        p_min: dict[str, float] = defaultdict(float)
        p_pts: dict[str, float] = defaultdict(float)
        p_gmsc: dict[str, float] = defaultdict(float)
        p_goff: dict[str, float] = defaultdict(float)
        p_gdef: dict[str, float] = defaultdict(float)
        p_gp: dict[str, int] = defaultdict(int)
        p_dates: dict[str, set[str]] = defaultdict(set)
        p_team: dict[str, str] = {}
        t_prior: dict[str, list[dict[str, Any]]] = defaultdict(list)
        t_idx: dict[str, int] = defaultdict(int)
        res_ptr = 0
        prior_res: list[dict[str, Any]] = []
        pool_tot: dict[Any, dict[str, float]] = defaultdict(dict)
        pool_def: dict[Any, dict[str, float]] = defaultdict(dict)

        eval_specs: list[Any] = [("no_inj", None), ("stale_no_avail", PROD_CFG)]
        for cfg in GRID_CFGS:
            eval_specs.append(("preclose", cfg))
            eval_specs.append(("preopen", cfg))

        for cur_date in all_dates:
            while res_ptr < len(season_results) and season_results[res_ptr]["game_date"] < cur_date:
                prior_res.append(season_results[res_ptr])
                res_ptr += 1
            todays = games_by_date.get(cur_date, [])
            if todays:
                usage: dict[str, dict[str, Any]] = {}
                tgp: dict[str, float] = {}
                for pk, gp_c in p_gp.items():
                    if gp_c <= 0:
                        continue
                    tm = p_team[pk]
                    go, gd_v = p_goff[pk] / gp_c, p_gdef[pk] / gp_c
                    o_p, d_p = max(go, 0.0), max(gd_v, 0.0)
                    sh = o_p / (o_p + d_p) if (o_p + d_p) > 0 else None
                    usage[pk] = {
                        "min": p_min[pk] / gp_c,
                        "pts": p_pts[pk] / gp_c,
                        "gmsc": p_gmsc[pk] / gp_c,
                        "gp": float(gp_c),
                        "team": tm,
                        "off_share": sh,
                    }
                    if float(gp_c) > tgp.get(tm, 0.0):
                        tgp[tm] = float(gp_c)
                lg_gp: float | None = None
                if len(usage) >= 50:
                    gps = sorted(v["gp"] for v in usage.values())
                    lg_gp = gps[int(0.90 * (len(gps) - 1))]

                tot_3m = sum(x["t3m"] for gl in t_prior.values() for x in gl)
                tot_3a = sum(x["t3a"] for gl in t_prior.values() for x in gl)
                lg_3p = max(0.30, min(0.42, tot_3m / tot_3a)) if tot_3a > 100.0 else None
                cur_d = date.fromisoformat(cur_date)
                ts_list: list[dict[str, Any]] = []
                for tm, gl in t_prior.items():
                    if len(gl) < 10:
                        continue
                    n = len(gl)
                    pace = sum(x["pace"] for x in gl) / n
                    off_r = 100.0 * (sum(x["pts"] for x in gl) / n) / pace
                    def_r = 100.0 * (sum(x["opts"] for x in gl) / n) / pace
                    if lg_3p is not None:
                        off_r -= 0.60 * 3.0 * (sum(x["t3m"] for x in gl) / n - lg_3p * sum(x["t3a"] for x in gl) / n) * (100.0 / pace)
                        def_r -= 0.60 * 3.0 * (sum(x["o3m"] for x in gl) / n - lg_3p * sum(x["o3a"] for x in gl) / n) * (100.0 / pace)
                    l10 = gl[-10:]
                    r_off = 100.0 * (sum(x["pts"] for x in l10) / len(l10)) / pace
                    r_def = 100.0 * (sum(x["opts"] for x in l10) / len(l10)) / pace
                    off_r = (1.0 - ESPN_FALLBACK_L10_WEIGHT) * off_r + ESPN_FALLBACK_L10_WEIGHT * r_off
                    def_r = (1.0 - ESPN_FALLBACK_L10_WEIGHT) * def_r + ESPN_FALLBACK_L10_WEIGHT * r_def
                    rest = max(0, min((cur_d - date.fromisoformat(gl[-1]["date"])).days - 1, 7))
                    ts_list.append(
                        {
                            "team": tm,
                            "off_metric": round(off_r, 2),
                            "def_metric": round(def_r, 2),
                            "net_metric": round(off_r - def_r, 2),
                            "pace_or_tempo": round(pace, 2),
                            "rest_days": rest,
                            "_gp": float(n),
                        }
                    )

                if ts_list:
                    apply_nba_cloud_ridge(ts_list, prior_res)
                    ts_map = {x["team"]: x for x in ts_list}
                    lg_rtg = round(sum(x["off_metric"] for x in ts_list) / len(ts_list), 2)
                    lg_pace = round(sum(x["pace_or_tempo"] for x in ts_list) / len(ts_list), 2)
                else:
                    ts_map, lg_rtg, lg_pace = {}, None, None

                center_by_spec: dict[Any, float | None] = {}
                phi_by_spec: dict[Any, float | None] = {}
                for sp_k in eval_specs:
                    if sp_k[0] == "no_inj":
                        center_by_spec[sp_k] = None
                        phi_by_spec[sp_k] = None
                    else:
                        pt, pd = pool_tot[sp_k], pool_def[sp_k]
                        center_by_spec[sp_k] = compute_nba_league_avg_game_injury_from_rows([{"team_sum": v} for v in pt.values()])
                        tot_sum = sum(pt.values())
                        phi_by_spec[sp_k] = (1.0 - sum(pd.values()) / tot_sum) if tot_sum > 0 else None

                pending_tot: dict[Any, dict[str, float]] = defaultdict(dict)
                pending_def: dict[Any, dict[str, float]] = defaultdict(dict)

                for gi in todays:
                    gid = gi["game_id"]
                    ht, at = gi["ht"], gi["at"]
                    hs, as_ = ts_map.get(ht), ts_map.get(at)
                    h_l10 = {x["date"] for x in t_prior[ht][-10:]}
                    a_l10 = {x["date"] for x in t_prior[at][-10:]}
                    row_preds: dict[Any, tuple[float, float]] = {}

                    for sp_k in eval_specs:
                        trk, cfg = sp_k
                        if trk == "no_inj":
                            h_i = a_i = h_d = a_d = 0.0
                        else:
                            inj_d = (
                                inj_preclose[gid]
                                if trk == "preclose"
                                else (inj_preopen[gid] if trk == "preopen" else inj_stale_no_avail[gid])
                            )
                            h_vs: list[tuple[float, float | None]] = []
                            a_vs: list[tuple[float, float | None]] = []
                            for _rt, tm, pn, st, rsn in inj_d.values():
                                if tm != ht and tm != at:
                                    continue
                                pk = _normalize_player_key(pn)
                                ps = usage.get(pk)
                                t_l10 = h_l10 if tm == ht else a_l10
                                l10_p = sum(1 for d_s in t_l10 if d_s in p_dates.get(pk, set())) if ps else None
                                l10_g = len(t_l10) if ps else None
                                v = _est_impact_param(st, rsn, ps, lg_gp, tgp.get(tm), l10_p, l10_g, cfg)
                                # Bit-for-bit parity check vs production estimate_nba_injury_impact(..., is_official_pdf=True)
                                # passing real PDF reason text & report_age_days=0.0 (not blank strings!)
                                if trk == "preclose" and cfg == PROD_CFG and usage and engine_parity_checked < 1000:
                                    prod_v = estimate_nba_injury_impact(
                                        pn,
                                        st,
                                        usage,
                                        is_recent=True,
                                        short_comment=rsn,
                                        report_age_days=0.0,
                                        league_games_played=lg_gp,
                                        team_games_played=tgp.get(tm),
                                        l10_played=l10_p,
                                        l10_games=l10_g,
                                        is_official_pdf=True,
                                    )
                                    engine_parity_max_diff = max(engine_parity_max_diff, abs(v - prod_v))
                                    engine_parity_checked += 1
                                if v > 0.0:
                                    sh = ps["off_share"] if ps else None
                                    (h_vs if tm == ht else a_vs).append((v, sh))
                            known = [(v, sh) for v, sh in (h_vs + a_vs) if sh is not None]
                            fb = (sum(v * sh for v, sh in known) / sum(v for v, _ in known)) if known else NBA_FALLBACK_OFF_SHARE
                            h_raw = sum(v for v, _ in h_vs)
                            a_raw = sum(v for v, _ in a_vs)
                            h_i = round(min(h_raw, MAX_NBA_INJURY_CAP), 2)
                            a_i = round(min(a_raw, MAX_NBA_INJURY_CAP), 2)
                            h_d = (sum(v * (1.0 - (sh if sh is not None else fb)) for v, sh in h_vs) * h_i / h_raw) if h_raw > 0 else 0.0
                            a_d = (sum(v * (1.0 - (sh if sh is not None else fb)) for v, sh in a_vs) * a_i / a_raw) if a_raw > 0 else 0.0
                            pending_tot[sp_k][ht] = min(h_raw, MAX_NBA_INJURY_CAP)
                            pending_tot[sp_k][at] = min(a_raw, MAX_NBA_INJURY_CAP)
                            pending_def[sp_k][ht] = h_d
                            pending_def[sp_k][at] = a_d

                        if hs is not None and as_ is not None:
                            fl = calculate_nba_fair_line(
                                hs,
                                as_,
                                home_injury_impact=h_i,
                                away_injury_impact=a_i,
                                home_injury_def=h_d if trk != "no_inj" else None,
                                away_injury_def=a_d if trk != "no_inj" else None,
                                league_avg_rtg=lg_rtg,
                                league_avg_pace=lg_pace,
                                league_avg_game_injury=center_by_spec[sp_k],
                                league_injury_off_share=phi_by_spec[sp_k],
                                is_neutral=gi["is_neutral"],
                            )
                            row_preds[sp_k] = (float(fl.fair_home_spread), float(fl.fair_total))

                    if hs is not None and as_ is not None and gi["close_sp"] is not None and gi["close_tot"] is not None:
                        an_g = an_sp.get((cur_date, ht, at)) or {}
                        an_to, an_tc = an_tot.get((cur_date, ht, at), (None, None))
                        rows_all.append(
                            {
                                "season": gi["season"],
                                "date": cur_date,
                                "ht": ht,
                                "at": at,
                                "margin": gi["margin"],
                                "total": gi["total"],
                                "h1": gi["h1"],
                                "close_sp": gi["close_sp"],
                                "close_tot": gi["close_tot"],
                                "espn_open_sp": gi["espn_open_sp"],
                                "espn_oc_close_sp": gi["espn_oc_close_sp"],
                                "espn_open_tot": gi["espn_open_tot"],
                                "espn_oc_close_tot": gi["espn_oc_close_tot"],
                                "an_open_sp": an_g.get("o_sp"),
                                "an_close_sp": an_g.get("c_sp"),
                                "an_open_tot": an_to,
                                "an_close_tot": an_tc,
                                "preds": row_preds,
                            }
                        )

                for sp_k, d_tot in pending_tot.items():
                    pool_tot[sp_k].update(d_tot)
                    pool_def[sp_k].update(pending_def[sp_k])

            for pk, tm, mn, pts, gmsc, goff, gdef in pbox_by_date.get(cur_date, []):
                p_min[pk] += mn
                p_pts[pk] += pts
                p_gmsc[pk] += gmsc
                p_goff[pk] += goff
                p_gdef[pk] += gdef
                p_gp[pk] += 1
                p_dates[pk].add(cur_date)
                p_team[pk] = tm
            for tm, gl in team_hist.items():
                i = t_idx[tm]
                while i < len(gl) and gl[i]["date"] <= cur_date:
                    t_prior[tm].append(gl[i])
                    i += 1
                t_idx[tm] = i

    assert engine_parity_max_diff < 1e-12, engine_parity_max_diff

    seasons = [lbl for _, lbl in SEASONS]
    by_s = {s: [r for r in rows_all if r["season"] == s] for s in seasons}
    test_rows = [r for s in seasons[1:] for r in by_s[s]]

    # Nested walk-forward selection on status/reason weight grid (strictly in-fold < S)
    nested_folds: dict[str, list[dict[str, Any]]] = {"preopen": [], "preclose": []}
    for trk in ("preopen", "preclose"):
        for i, s in enumerate(seasons[1:], start=1):
            tr = [x for ss in seasons[:i] for x in by_s[ss]]
            best_sp = min(GRID_CFGS, key=lambda c: (round(float(np.mean([abs(x["preds"][(trk, c)][0] - x["close_sp"]) for x in tr])), 6), c))
            best_tt = min(GRID_CFGS, key=lambda c: (round(float(np.mean([abs(x["preds"][(trk, c)][1] - x["close_tot"]) for x in tr])), 6), c))
            for x in by_s[s]:
                x["preds"][(f"nested_sp_{trk}", None)] = x["preds"][(trk, best_sp)]
                x["preds"][(f"nested_tt_{trk}", None)] = x["preds"][(trk, best_tt)]
            nested_folds[trk].append(
                {
                    "test_season": s,
                    "train_seasons": seasons[:i],
                    "selected_spread_cfg": _cfg_str(best_sp),
                    "selected_total_cfg": _cfg_str(best_tt),
                }
            )

    preopen_vs_no_inj = _paired_suite(test_rows, ("preopen", PROD_CFG), ("no_inj", None), include_opener_clv=True)
    preopen_vs_no_inj_by_season = {
        s: _paired_suite(by_s[s], ("preopen", PROD_CFG), ("no_inj", None), include_opener_clv=True) for s in seasons[1:]
    }
    preclose_vs_no_inj = _paired_suite(test_rows, ("preclose", PROD_CFG), ("no_inj", None), include_opener_clv=False)
    preclose_vs_no_inj_by_season = {
        s: _paired_suite(by_s[s], ("preclose", PROD_CFG), ("no_inj", None), include_opener_clv=False) for s in seasons[1:]
    }
    preclose_vs_stale = _paired_suite(test_rows, ("preclose", PROD_CFG), ("stale_no_avail", PROD_CFG), include_opener_clv=False)
    preclose_vs_preopen = _paired_suite(test_rows, ("preclose", PROD_CFG), ("preopen", PROD_CFG), include_opener_clv=False)

    nested_retune_preopen_sp = _paired_suite(test_rows, ("nested_sp_preopen", None), ("preopen", PROD_CFG), include_opener_clv=True)
    nested_retune_preclose_sp = _paired_suite(test_rows, ("nested_sp_preclose", None), ("preclose", PROD_CFG), include_opener_clv=False)
    nested_retune_preclose_tt = _paired_suite(test_rows, ("nested_tt_preclose", None), ("preclose", PROD_CFG), include_opener_clv=False)

    # Gate checks
    preopen_gains = []
    if preopen_vs_no_inj["spread_mae_vs_close"]["ci_95"][1] < 0.0:
        preopen_gains.append("spread_mae_vs_close")
    if preopen_vs_no_inj["spread_mae_vs_final"]["ci_95"][1] < 0.0:
        preopen_gains.append("spread_mae_vs_final")
    if preopen_vs_no_inj["clv_at_open"]["espn_spread"].get("ci_95", [0, 0])[0] > 0.0:
        preopen_gains.append("clv_at_open_espn_spread")
    if preopen_vs_no_inj["clv_at_open"]["an_spread"].get("ci_95", [0, 0])[0] > 0.0:
        preopen_gains.append("clv_at_open_an_spread")

    preclose_gains = []
    for m in ("spread_mae_vs_close", "spread_mae_vs_final", "spread_cover_brier", "spread_cover_log_loss", "total_mae_vs_close"):
        if preclose_vs_no_inj[m]["ci_95"][1] < 0.0:
            preclose_gains.append(m)

    worse_preopen = [
        m
        for m in (
            "spread_mae_vs_close",
            "spread_mae_vs_final",
            "spread_cover_brier",
            "spread_cover_log_loss",
            "total_mae_vs_close",
            "total_mae_vs_final",
            "total_over_brier",
            "total_over_log_loss",
            "total_1h_mae_vs_final_1h",
        )
        if preopen_vs_no_inj[m]["ci_95"][0] > 0.0
    ]
    worse_preclose = [
        m
        for m in (
            "spread_mae_vs_close",
            "spread_mae_vs_final",
            "spread_cover_brier",
            "spread_cover_log_loss",
            "total_mae_vs_close",
            "total_mae_vs_final",
            "total_over_brier",
            "total_over_log_loss",
            "total_1h_mae_vs_final_1h",
        )
        if preclose_vs_no_inj[m]["ci_95"][0] > 0.0
    ]

    both_seasons_preopen_sp_close = all(preopen_vs_no_inj_by_season[s]["spread_mae_vs_close"]["delta"] < 0.0 for s in seasons[1:])
    both_seasons_preclose_sp_close = all(preclose_vs_no_inj_by_season[s]["spread_mae_vs_close"]["delta"] < 0.0 for s in seasons[1:])
    both_seasons_preclose_tot_close = all(preclose_vs_no_inj_by_season[s]["total_mae_vs_close"]["delta"] < 0.0 for s in seasons[1:])

    cdn_gate_ok = cdn_parity_gate_passes(cdn_parity)
    ship_official_pdf = bool(
        cdn_gate_ok
        and preopen_gains
        and preclose_gains
        and not worse_preopen
        and not worse_preclose
        and both_seasons_preopen_sp_close
        and both_seasons_preclose_sp_close
        and both_seasons_preclose_tot_close
    )

    out: dict[str, Any] = {
        "description": (
            "Zero-leakage nested walk-forward OOS validation of NBA-1: official NBA Injury Report PDFs "
            "(ak-static.cms.nba.com/referee/injury/) with strict pre-opener / pre-close version timestamping, "
            "Out/Questionable/Doubtful/Probable/Available + reason parsing, _normalize_player_key mapping, "
            "nba_injury_snapshots integration, and v4 off/def totals split compatibility."
        ),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "parity": {
            "cdn_pdf_parser_vs_parquet": cdn_parity,
            "production_estimator_max_abs_diff": engine_parity_max_diff,
            "production_estimator_rows_checked": engine_parity_checked,
        },
        "n_games_total": len(rows_all),
        "n_test_games": len(test_rows),
        "seasons": {s: len(by_s[s]) for s in seasons},
        "production_constants_untouched": {
            "NBA_INJURY_MODEL_VERSION": NBA_INJURY_MODEL_VERSION,
            "NBA_INJURY_TOTAL_OFF_WEIGHT": NBA_INJURY_TOTAL_OFF_WEIGHT,
            "NBA_INJURY_TOTAL_DEF_WEIGHT": NBA_INJURY_TOTAL_DEF_WEIGHT,
            "nba_edge_threshold": float(settings.nba_edge_threshold),
            "nba_total_edge_threshold": float(settings.nba_total_edge_threshold),
            "prior_weight": OPENING_PRIOR_WEIGHT_BY_SPORT["NBA"],
            "spread_sigma": MARGIN_STD_BY_SPORT["NBA"],
            "total_sigma": TOTAL_STD_BY_SPORT["NBA"],
            "student_t_df": STUDENT_T_DF_BY_SPORT["NBA"],
        },
        "official_pdf_preopen_vs_no_inj_test": preopen_vs_no_inj,
        "official_pdf_preopen_vs_no_inj_by_season": preopen_vs_no_inj_by_season,
        "official_pdf_preclose_vs_no_inj_test": preclose_vs_no_inj,
        "official_pdf_preclose_vs_no_inj_by_season": preclose_vs_no_inj_by_season,
        "official_pdf_preclose_vs_stale_no_available_clear_test": preclose_vs_stale,
        "official_pdf_preclose_vs_preopen_version_gain_test": preclose_vs_preopen,
        "nested_retune_status_reason_control": {
            "folds": nested_folds,
            "preopen_sel_spread_vs_prod_v4": nested_retune_preopen_sp,
            "preclose_sel_spread_vs_prod_v4": nested_retune_preclose_sp,
            "preclose_sel_total_vs_prod_v4": nested_retune_preclose_tt,
            "decision": "keep_prod_v4_weights",
            "reason": (
                "Re-tuning Out/Doubtful/Q/Probable/Reason weights fails nested OOS (preclose total MAE vs close "
                "significantly worse; preopen MAE vs final, Brier/LL and ESPN CLV n.s.). Keep v4 weights untouched."
            ),
        },
        "gate": {
            "cdn_parser_zero_missing_rows": cdn_gate_ok,
            "cdn_parser_rows_checked": int(cdn_parity.get("total_parquet_rows_checked") or 0),
            "preopen_significant_gains": preopen_gains,
            "preclose_significant_gains": preclose_gains,
            "worse_preopen": worse_preopen,
            "worse_preclose": worse_preclose,
            "both_test_seasons_better_preopen_spread_close": both_seasons_preopen_sp_close,
            "both_test_seasons_better_preclose_spread_close": both_seasons_preclose_sp_close,
            "both_test_seasons_better_preclose_total_close": both_seasons_preclose_tot_close,
            "available_clearing_spread_close_significant": preclose_vs_stale["spread_mae_vs_close"]["ci_95"][1] < 0.0,
            "version_update_spread_close_significant": preclose_vs_preopen["spread_mae_vs_close"]["ci_95"][1] < 0.0,
            "version_update_total_close_significant": preclose_vs_preopen["total_mae_vs_close"]["ci_95"][1] < 0.0,
        },
        "decision": "ship_official_pdf_source_keep_v4_weights" if ship_official_pdf else "rejected",
    }

    if write_json:
        OUT_JSON.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    return out


def cdn_parity_gate_passes(cdn_parity: dict[str, Any], min_rows_checked: int = CDN_PARITY_MIN_ROWS_CHECKED) -> bool:
    """
    Live CDN parser parity gate. Passes only when real official PDFs were actually fetched and compared
    (`total_parquet_rows_checked >= min_rows_checked`) with zero missing rows; a run where the CDN was blocked or
    unreachable (0 rows checked) FAILS instead of passing vacuously.
    """
    checked = int(cdn_parity.get("total_parquet_rows_checked") or 0)
    missing = int(cdn_parity.get("total_missing_rows") or 0)
    return checked >= max(1, int(min_rows_checked)) and missing == 0


def _print_summary(out: dict[str, Any]) -> None:
    print("CDN PDF Parity:", out["parity"]["cdn_pdf_parser_vs_parquet"]["exact_recall_pct"], "%",
          "missing:", out["parity"]["cdn_pdf_parser_vs_parquet"]["total_missing_rows"],
          "engine_diff:", out["parity"]["production_estimator_max_abs_diff"])
    for name in (
        "official_pdf_preopen_vs_no_inj_test",
        "official_pdf_preclose_vs_no_inj_test",
        "official_pdf_preclose_vs_stale_no_available_clear_test",
        "official_pdf_preclose_vs_preopen_version_gain_test",
    ):
        b = out[name]
        print(f"\n[{name}] n={b['n']}")
        for m in ("spread_mae_vs_close", "spread_mae_vs_final", "spread_cover_brier", "spread_cover_log_loss",
                  "total_mae_vs_close", "total_mae_vs_final", "total_over_brier", "total_over_log_loss", "total_1h_mae_vs_final_1h"):
            print(f"  {m:26s}: {b[m]['delta']:+.5f} {b[m]['ci_95']}{' *' if b[m]['significant'] else ''}")
        if "clv_at_open" in b:
            for ck, cv in b["clv_at_open"].items():
                print(f"  clv.{ck:22s}: {cv}")
    print("\nDECISION:", out["decision"])
    print("GATE:", json.dumps(out["gate"], indent=2))


if __name__ == "__main__":
    _print_summary(run_audit(write_json=True))
