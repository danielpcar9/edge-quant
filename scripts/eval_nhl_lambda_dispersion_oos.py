"""
Chronological nested walk-forward OOS evaluation of NHL lambda dispersion, NHL_REG_SCALE,
and inj_tot_drag against current production (5d53eeb).

Zero-leakage causal design (2024-25, 2025-26, 2026-27 regular seasons, entry at opening line):
  - Team ratings (MoneyPuck lagging xG/goals + 32-day regulation-only SOS Bayesian Ridge with
    1.5x weight on <=12d, stripping the +1 OT deciding goal) use strictly games <= D - lag_days
    (primary lag_days=1; strict evening-before-open sensitivity lag_days=2).
  - Pre-open goalie state: strictly before the opening line (~18-24h pre-puck-drop), official
    NHL starters are NOT confirmed (is_confirmed=0 -> h/a_goalie_adj=0.0 per Paso 6 invariant;
    B2B uses full 0.24g penalty from the schedule). Injured #1 starter goalies missing >=4
    consecutive prior team games within <=14d (from official NHL goalie game logs < D) enter
    once via production estimate_nhl_injury_impact(pos='G').
  - Pre-open skater injuries: strictly prior official NHL skater game logs (< D) fed through
    production estimate_nhl_injury_impact (active regulars gp/team_gp >= 0.25 missing 1 prior
    game -> Day-To-Day, >=2 consecutive games -> Out, age <= 14d, capped at 0.75g/team).
  - Entry strictly at Action Network opening line (book 30); CLV in no-vig pp at the SAME line
    vs closing consensus (book 15); ROI graded at real American opening odds; Brier & ECE on
    both full-slate value side and triggered EV+ picks; MAE vs closing total and vs final total.
  - All metrics and paired differences vs production carry game-day block-bootstrap 95% CIs
    (B=2,000, seed=42).
  - Independent 6-season pure-model MoneyPuck verification (2021-2026, n=6,166 games).

Outputs:
  validation/nhl_lambda_dispersion_oos_results.json
"""

from __future__ import annotations

import argparse
import calendar
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import polars as pl
from curl_cffi import requests as cffi_requests

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.settings import settings  # noqa: E402
from engine.fair_line import (  # noqa: E402
    MAX_NHL_INJURY_CAP,
    NHL_DEF_SHRINKAGE,
    NHL_OFF_SHRINKAGE,
    NHL_REG_SCALE,
    calculate_nhl_fair_line,
)
from engine.probability import (  # noqa: E402
    NHL_EMPTY_NET_RATE,
    NHL_MAX_REG_GOALS,
    NHL_OT_LAMBDA_TILT,
    NHL_TIE_BOOST,
    OPENING_PRIOR_WEIGHT_BY_SPORT,
    _NHL_LOG_FACT,
    american_to_decimal_profit,
    american_to_implied_prob,
    expected_nhl_final_goals,
    invert_nhl_reg_sum_for_total,
    no_vig_implied_probs,
    simulate_joint_scores,
    simulate_spread_probability,
    simulate_total_probability,
)
from engine.ridge_ratings import solve_nhl_bayesian_goal_ratings  # noqa: E402
from ingestors.injuries import _normalize_player_key, estimate_nhl_injury_impact  # noqa: E402
from ingestors.team_names import normalize_team_name  # noqa: E402
from scripts.calibrate_nhl_model import _load_moneypuck_games, build_lagging_dataset  # noqa: E402

CACHE_DIR = Path("/tmp/oddslock_audit_cache")
AN_NHL_CACHE = CACHE_DIR / "an_nhl_oos_lines_full.json"
SKATER_LOGS_CACHE = CACHE_DIR / "nhl_skater_gamelogs_2024_2026.parquet"
GOALIE_LOGS_CACHE = CACHE_DIR / "nhl_goalie_gamelogs_2024_2026.parquet"
OUT_JSON = _ROOT / "validation" / "nhl_lambda_dispersion_oos_results.json"

B_BOOT = 2000
SEED = 42
PROD_REG_SCALE = 0.953
PROD_PRIOR_W = 0.60
LEGACY_INJ_TOTAL_WEIGHT = 0.45
LEGACY_INJ_TOTAL_CAP = 0.55

KM_GRID: tuple[float, ...] = (1.00, 1.25, 1.50, 1.75, 2.00, 2.25)
KT_GRID: tuple[float, ...] = (0.50, 0.75, 1.00, 1.25)
PW_GRID: tuple[float, ...] = (0.45, 0.55, 0.60, 0.65, 0.70)


# -------------------------------------------------------------------------------------- data loading & caching
def _ensure_nhl_player_gamelogs() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load cached official NHL 2024-2026 skater & goalie game logs, fetching from api.nhle.com if absent."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if SKATER_LOGS_CACHE.exists() and GOALIE_LOGS_CACHE.exists():
        return pl.read_parquet(SKATER_LOGS_CACHE), pl.read_parquet(GOALIE_LOGS_CACHE)

    seasons = [
        ("20242025", [(2024, 10), (2024, 11), (2024, 12), (2025, 1), (2025, 2), (2025, 3), (2025, 4)]),
        ("20252026", [(2025, 10), (2025, 11), (2025, 12), (2026, 1), (2026, 2), (2026, 3), (2026, 4)]),
        ("20262027", [(2026, 9), (2026, 10), (2026, 11)]),
    ]

    def _fetch_page(url: str) -> dict[str, Any]:
        for attempt in range(4):
            try:
                r = cffi_requests.get(url, impersonate="chrome", timeout=15)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
            time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Failed to fetch NHL gamelogs page: {url}")

    def _fetch_range(ep: str, sid: str, d1: str, d2: str, cols: list[str]) -> list[dict[str, Any]]:
        sort_q = quote('[{"property":"gameId","direction":"ASC"},{"property":"playerId","direction":"ASC"}]')
        ce = quote(f'seasonId={sid} and gameTypeId=2 and gameDate>="{d1}" and gameDate<="{d2}"')
        base = f"https://api.nhle.com/stats/rest/en/{ep}?isGame=true&limit=100&sort={sort_q}&cayenneExp={ce}"
        j0 = _fetch_page(base + "&start=0")
        tot = int(j0.get("total") or 0)
        if tot >= 10000:
            raise RuntimeError(f"Window {ep} {d1}..{d2} exceeded 10k API cap: {tot}")
        rows = [{k: row.get(k) for k in cols} for row in (j0.get("data") or [])]
        for start in range(100, tot, 100):
            j = _fetch_page(base + f"&start={start}")
            rows.extend({k: row.get(k) for k in cols} for row in (j.get("data") or []))
        return rows

    g_cols = [
        "gameDate", "gameId", "playerId", "goalieFullName", "teamAbbrev",
        "gamesStarted", "timeOnIce", "saves", "shotsAgainst", "goalsAgainst",
    ]
    g_tasks = [
        (sid, f"{yr}-{mo:02d}-01", f"{yr}-{mo:02d}-{calendar.monthrange(yr, mo)[1]:02d}")
        for sid, months in seasons
        for yr, mo in months
    ]
    g_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        for fut in as_completed([ex.submit(_fetch_range, "goalie/summary", *t, g_cols) for t in g_tasks]):
            g_rows.extend(fut.result())
    g_df = pl.DataFrame(g_rows).unique(subset=["gameId", "playerId"]).sort(["gameDate", "gameId", "playerId"])
    g_df.write_parquet(GOALIE_LOGS_CACHE)

    s_cols = ["gameDate", "gameId", "playerId", "skaterFullName", "positionCode", "teamAbbrev", "points", "timeOnIcePerGame"]
    s_tasks = []
    for sid, months in seasons:
        for yr, mo in months:
            last_d = calendar.monthrange(yr, mo)[1]
            s_tasks.append((sid, f"{yr}-{mo:02d}-01", f"{yr}-{mo:02d}-15"))
            s_tasks.append((sid, f"{yr}-{mo:02d}-16", f"{yr}-{mo:02d}-{last_d:02d}"))
    s_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for fut in as_completed([ex.submit(_fetch_range, "skater/summary", *t, s_cols) for t in s_tasks]):
            s_rows.extend(fut.result())
    s_df = pl.DataFrame(s_rows).unique(subset=["gameId", "playerId"]).sort(["gameDate", "gameId", "playerId"])
    s_df.write_parquet(SKATER_LOGS_CACHE)
    return s_df, g_df


def _season_of_iso(gd: str) -> int:
    y, m = int(gd[:4]), int(gd[5:7])
    return y if m >= 9 else y - 1


def build_causal_nhl_injuries(
    s_df: pl.DataFrame,
    g_df: pl.DataFrame,
    lag_days: int = 1,
) -> tuple[dict[tuple[int, str, str], float], dict[str, Any]]:
    """
    Build strictly pre-open causal NHL injury impact per (season, date_yyyymmdd, team)
    using only official NHL skater/goalie appearances on dates <= D - lag_days.
    """
    s_by: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    g_by: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    team_dates: dict[tuple[int, str], set[str]] = defaultdict(set)

    for r in s_df.iter_rows(named=True):
        gd = str(r["gameDate"])
        tc = normalize_team_name("NHL", str(r["teamAbbrev"]))
        if not tc:
            continue
        sn = _season_of_iso(gd)
        d8 = gd.replace("-", "")
        s_by[(sn, tc, d8)].append(r)
        team_dates[(sn, tc)].add(d8)

    for r in g_df.iter_rows(named=True):
        gd = str(r["gameDate"])
        tc = normalize_team_name("NHL", str(r["teamAbbrev"]))
        if not tc:
            continue
        sn = _season_of_iso(gd)
        d8 = gd.replace("-", "")
        g_by[(sn, tc, d8)].append(r)
        team_dates[(sn, tc)].add(d8)

    inj_map: dict[tuple[int, str, str], float] = {}
    hit1 = tot1 = hit2 = tot2 = goalie_hits = goalie_tot = 0

    for (sn, tc), dset in team_dates.items():
        dates = sorted(dset)
        dt_objs = [datetime.strptime(d, "%Y%m%d").date() for d in dates]
        p_st: dict[int, dict[str, Any]] = {}
        g_st: dict[int, dict[str, Any]] = {}
        upto = -1

        for idx, d8 in enumerate(dates):
            gdt = dt_objs[idx]
            cutoff = gdt - timedelta(days=lag_days)
            while upto + 1 < idx and dt_objs[upto + 1] <= cutoff:
                upto += 1
                ad8 = dates[upto]
                for r in s_by[(sn, tc, ad8)]:
                    pid = int(r["playerId"])
                    st = p_st.get(pid)
                    if st is None:
                        st = {
                            "gp": 0,
                            "pts": 0.0,
                            "toi": 0.0,
                            "pos": str(r["positionCode"] or "F"),
                            "name": str(r["skaterFullName"] or ""),
                            "last": upto,
                        }
                        p_st[pid] = st
                    st["gp"] += 1
                    st["pts"] += float(r["points"] or 0.0)
                    st["toi"] += float(r["timeOnIcePerGame"] or 0.0)
                    st["last"] = upto
                for r in g_by[(sn, tc, ad8)]:
                    pid = int(r["playerId"])
                    st = g_st.get(pid)
                    if st is None:
                        st = {
                            "gp": 0,
                            "toi": 0.0,
                            "name": str(r["goalieFullName"] or ""),
                            "last": upto,
                        }
                        g_st[pid] = st
                    st["gp"] += 1
                    st["toi"] += float(r["timeOnIce"] or 0.0)
                    st["last"] = upto

            team_gp = upto + 1
            if team_gp < 5:
                inj_map[(sn, d8, tc)] = 0.0
                continue

            today_skaters = {int(r["playerId"]) for r in s_by[(sn, tc, d8)]}
            today_goalies = {int(r["playerId"]) for r in g_by[(sn, tc, d8)]}

            usage: dict[str, dict[str, float]] = {}
            tot_imp = 0.0
            for pid, st in p_st.items():
                if st["gp"] < 3 or (st["gp"] / team_gp) < 0.25:
                    continue
                missed = upto - st["last"]
                if missed >= 1:
                    age = float((gdt - dt_objs[st["last"] + 1]).days)
                    if age <= 14.0:
                        if missed == 1:
                            tot1 += 1
                            if pid not in today_skaters:
                                hit1 += 1
                        else:
                            tot2 += 1
                            if pid not in today_skaters:
                                hit2 += 1
                        nk = _normalize_player_key(st["name"])
                        pg = "D" if st["pos"] == "D" else "F"
                        usage[f"{nk}|{pg}"] = {
                            "ppg": st["pts"] / st["gp"],
                            "toi_min": (st["toi"] / st["gp"]) / 60.0,
                            "gp": float(st["gp"]),
                        }
                        status = "Out" if missed >= 2 else "Day-To-Day"
                        tot_imp += estimate_nhl_injury_impact(
                            st["name"],
                            st["pos"],
                            status,
                            usage,
                            is_recent=True,
                            report_age_days=age,
                            league_games_played=float(team_gp),
                        )

            if g_st:
                spid, sst = max(g_st.items(), key=lambda kv: kv[1]["toi"])
                if sst["gp"] >= 3 and (upto - sst["last"]) >= 4:
                    age_g = float((gdt - dt_objs[sst["last"] + 1]).days)
                    if age_g <= 14.0:
                        goalie_tot += 1
                        if spid not in today_goalies:
                            goalie_hits += 1
                        glk = {
                            _normalize_player_key(sst["name"]): {
                                "gp": float(sst["gp"]),
                                "is_starter": 1.0,
                                "gsax_per_60": 0.0,
                            }
                        }
                        tot_imp += estimate_nhl_injury_impact(
                            sst["name"],
                            "G",
                            "Out",
                            {},
                            is_recent=True,
                            report_age_days=age_g,
                            league_games_played=float(team_gp),
                            goalie_lookup=glk,
                        )

            inj_map[(sn, d8, tc)] = round(min(tot_imp, MAX_NHL_INJURY_CAP), 3)

    diag = {
        "lag_days": lag_days,
        "team_games_scored": len(inj_map),
        "skater_missed1_precision_pct": round(100.0 * hit1 / max(tot1, 1), 2),
        "skater_missed1_n": tot1,
        "skater_missed2plus_precision_pct": round(100.0 * hit2 / max(tot2, 1), 2),
        "skater_missed2plus_n": tot2,
        "starter_goalie_missed4plus_precision_pct": round(100.0 * goalie_hits / max(goalie_tot, 1), 2),
        "starter_goalie_missed4plus_n": goalie_tot,
    }
    return inj_map, diag


def _valid_vig(oa: float | None, ob: float | None) -> bool:
    if oa is None or ob is None:
        return False
    pa, pb = american_to_implied_prob(float(oa)), american_to_implied_prob(float(ob))
    return pa is not None and pb is not None and 0.0 <= (pa + pb - 1.0) <= 0.12


def nhl_exact_probs(lh: float, la: float, pl_hl: float, tot_l: float) -> tuple[float, float, float, float]:
    """Exact discrete Poisson+OT/SO+Empty-Net probabilities (p_home_ml, p_home_pl, p_over, p_under)."""
    lh = max(0.4, min(6.5, float(lh)))
    la = max(0.4, min(6.5, float(la)))
    log_lh = math.log(lh)
    log_la = math.log(la)
    pmf_h = [math.exp(k * log_lh - lh - _NHL_LOG_FACT[k]) for k in range(NHL_MAX_REG_GOALS + 1)]
    pmf_a = [math.exp(k * log_la - la - _NHL_LOG_FACT[k]) for k in range(NHL_MAX_REG_GOALS + 1)]
    p_ot_h = min(0.62, max(0.38, 0.5 + NHL_OT_LAMBDA_TILT * (lh - la)))
    norm = p_h_ml = p_h_pl = p_ov = p_un = 0.0
    tie_m = 1.0 + NHL_TIE_BOOST
    for h in range(NHL_MAX_REG_GOALS + 1):
        ph = pmf_h[h]
        for a in range(NHL_MAX_REG_GOALS + 1):
            w = ph * pmf_a[a] * (tie_m if h == a else 1.0)
            norm += w
            d = h - a
            if d == 0:
                p_h_ml += w * p_ot_h
                if 1 + pl_hl > 0:
                    p_h_pl += w * p_ot_h
                if -1 + pl_hl > 0:
                    p_h_pl += w * (1.0 - p_ot_h)
                ft = h + a + 1
                if ft > tot_l:
                    p_ov += w
                elif ft < tot_l:
                    p_un += w
            elif d == 1:
                p_h_ml += w
                if 2 + pl_hl > 0:
                    p_h_pl += w * NHL_EMPTY_NET_RATE
                if 1 + pl_hl > 0:
                    p_h_pl += w * (1.0 - NHL_EMPTY_NET_RATE)
                if h + a + 1 > tot_l:
                    p_ov += w * NHL_EMPTY_NET_RATE
                elif h + a + 1 < tot_l:
                    p_un += w * NHL_EMPTY_NET_RATE
                if h + a > tot_l:
                    p_ov += w * (1.0 - NHL_EMPTY_NET_RATE)
                elif h + a < tot_l:
                    p_un += w * (1.0 - NHL_EMPTY_NET_RATE)
            elif d == -1:
                if -2 + pl_hl > 0:
                    p_h_pl += w * NHL_EMPTY_NET_RATE
                if -1 + pl_hl > 0:
                    p_h_pl += w * (1.0 - NHL_EMPTY_NET_RATE)
                if h + a + 1 > tot_l:
                    p_ov += w * NHL_EMPTY_NET_RATE
                elif h + a + 1 < tot_l:
                    p_un += w * NHL_EMPTY_NET_RATE
                if h + a > tot_l:
                    p_ov += w * (1.0 - NHL_EMPTY_NET_RATE)
                elif h + a < tot_l:
                    p_un += w * (1.0 - NHL_EMPTY_NET_RATE)
            else:
                if d > 0:
                    p_h_ml += w
                if d + pl_hl > 0:
                    p_h_pl += w
                if h + a > tot_l:
                    p_ov += w
                elif h + a < tot_l:
                    p_un += w
    return p_h_ml / norm, p_h_pl / norm, p_ov / norm, p_un / norm


def invert_ml_to_margin(ml_hp_pct: float, reg_sum: float = 5.85) -> float:
    target = float(ml_hp_pct) / 100.0
    lo, hi = -3.0, 3.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        p, _, _, _ = nhl_exact_probs(max(0.5, (reg_sum + mid) / 2.0), max(0.5, (reg_sum - mid) / 2.0), -1.5, 6.0)
        if p < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def build_causal_dataset(
    df: pl.DataFrame,
    an_lookup: dict[tuple[str, str, str], dict[str, Any]],
    inj_map: dict[tuple[int, str, str], float],
    lag_days: int = 1,
    apply_injuries: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build strictly causal pre-open NHL rows across 2024-2026 joined with Action Network open/close."""
    rows: list[dict[str, Any]] = []
    dropped_pl_mismatch = 0
    xg_w = settings.nhl_xg_weight

    for season_key, sdf in df.group_by("season", maintain_order=True):
        s_num = int(season_key[0]) if isinstance(season_key, tuple) else int(season_key)
        by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in sdf.iter_rows(named=True):
            by_date[str(r["gameDate"])].append(r)

        team_hist: dict[str, list[tuple[Any, float, float, float, float]]] = defaultdict(list)
        last_date: dict[str, Any] = {}
        all_matchups: list[tuple[Any, str, str, float, float]] = []

        for d8 in sorted(by_date.keys()):
            gdt = datetime.strptime(d8, "%Y%m%d").date()
            cutoff = gdt - timedelta(days=lag_days)
            cutoff_32 = cutoff - timedelta(days=31)
            cutoff_12 = cutoff - timedelta(days=11)
            win32 = [
                {
                    "home_team": m[1],
                    "away_team": m[2],
                    "home_goals": m[3],
                    "away_goals": m[4],
                    "weight": 1.5 if m[0] >= cutoff_12 else 1.0,
                }
                for m in all_matchups
                if cutoff_32 <= m[0] <= cutoff
            ]
            cur_sos = solve_nhl_bayesian_goal_ratings(win32, alpha=8.0) if len(win32) >= 15 else {}

            lg_gf = lg_xg = 0.0
            lg_n = 0
            team_agg: dict[str, tuple[int, float, float, float, float]] = {}
            for t, hlist in team_hist.items():
                sub = [x for x in hlist if x[0] <= cutoff]
                if sub:
                    n = len(sub)
                    team_agg[t] = (
                        n,
                        sum(x[1] for x in sub) / n,
                        sum(x[2] for x in sub) / n,
                        sum(x[3] for x in sub) / n,
                        sum(x[4] for x in sub) / n,
                    )
                    lg_gf += sum(x[1] + x[2] for x in sub)
                    lg_xg += sum(x[3] + x[4] for x in sub)
                    lg_n += 2 * n
            lg = (lg_gf / lg_n) if lg_n >= 40 else None
            lg_xg_avg = (lg_xg / lg_n) if lg_n >= 40 else None

            for r in by_date[d8]:
                ht_raw, at_raw = str(r["playerTeam"]), str(r["opposingTeam"])
                ht_can, at_can = normalize_team_name("NHL", ht_raw), normalize_team_name("NHL", at_raw)
                h_b2b = 1 if (ht_raw in last_date and (gdt - last_date[ht_raw]).days == 1) else 0
                a_b2b = 1 if (at_raw in last_date and (gdt - last_date[at_raw]).days == 1) else 0
                if lg is None or ht_raw not in team_agg or at_raw not in team_agg:
                    continue
                if team_agg[ht_raw][0] < 8 or team_agg[at_raw][0] < 8:
                    continue
                an = an_lookup.get((d8, ht_can, at_can))
                if not an or an.get("home_score") is None or an.get("away_score") is None or an["home_score"] == an["away_score"]:
                    continue

                mlo, mlc = an["ml_open"], an["ml_close"]
                spo, spc = an["sp_open"], an["sp_close"]
                to, tc = an["tot_open"], an["tot_close"]

                mho = no_vig_implied_probs(mlo[0], mlo[1])[0] if _valid_vig(mlo[0], mlo[1]) else None
                mhc = no_vig_implied_probs(mlc[0], mlc[1])[0] if _valid_vig(mlc[0], mlc[1]) else None
                pl_o_raw = spo[0] is not None and abs(abs(float(spo[0])) - 1.5) < 1e-6 and _valid_vig(spo[1], spo[3])
                pl_mismatch = bool(
                    pl_o_raw
                    and mho is not None
                    and ((float(spo[0]) == -1.5 and mho < 44.0) or (float(spo[0]) == 1.5 and mho > 56.0))
                )
                if pl_mismatch:
                    dropped_pl_mismatch += 1
                pl_o_ok = pl_o_raw and not pl_mismatch
                pl_c_ok = spc[0] is not None and abs(abs(float(spc[0])) - 1.5) < 1e-6 and _valid_vig(spc[1], spc[3])
                tot_o_ok = to[0] is not None and 5.0 <= float(to[0]) <= 7.5 and _valid_vig(to[1], to[2])
                tot_c_ok = tc[0] is not None and 5.0 <= float(tc[0]) <= 7.5 and _valid_vig(tc[1], tc[2])

                xg_ratio = lg / max(1.5, float(lg_xg_avg or lg))
                _, hgf, hga, hxgf, hxga = team_agg[ht_raw]
                _, agf, aga, axgf, axga = team_agg[at_raw]
                h_off = xg_w * (hxgf * xg_ratio) + (1.0 - xg_w) * hgf
                h_def = xg_w * (hxga * xg_ratio) + (1.0 - xg_w) * hga
                a_off = xg_w * (axgf * xg_ratio) + (1.0 - xg_w) * agf
                a_def = xg_w * (axga * xg_ratio) + (1.0 - xg_w) * aga
                if ht_can in cur_sos:
                    h_off = 0.65 * h_off + 0.35 * cur_sos[ht_can][0]
                    h_def = 0.65 * h_def + 0.35 * cur_sos[ht_can][1]
                if at_can in cur_sos:
                    a_off = 0.65 * a_off + 0.35 * cur_sos[at_can][0]
                    a_def = 0.65 * a_def + 0.35 * cur_sos[at_can][1]

                h_off_r = round(h_off, 3)
                h_def_r = round(h_def, 3)
                a_off_r = round(a_off, 3)
                a_def_r = round(a_def, 3)
                h_inj = inj_map.get((s_num, d8, ht_can), 0.0) if apply_injuries else 0.0
                a_inj = inj_map.get((s_num, d8, at_can), 0.0) if apply_injuries else 0.0

                tovo = no_vig_implied_probs(to[1], to[2])[0] if tot_o_ok else None
                tovc = no_vig_implied_probs(tc[1], tc[2])[0] if tot_c_ok else None
                ors = invert_nhl_reg_sum_for_total(float(to[0]), tovo, 0.5) if (tot_o_ok and tovo is not None) else None
                om_ex = invert_ml_to_margin(mho, ors or 5.85) if mho is not None else None

                rows.append(
                    {
                        "season": s_num,
                        "date": d8,
                        "home_team": ht_can,
                        "away_team": at_can,
                        "lg": lg,
                        "h_off_raw": h_off_r,
                        "h_def_raw": h_def_r,
                        "a_off_raw": a_off_r,
                        "a_def_raw": a_def_r,
                        "ho": lg + NHL_OFF_SHRINKAGE * (h_off_r - lg),
                        "hd": lg + NHL_DEF_SHRINKAGE * (h_def_r - lg),
                        "ao": lg + NHL_OFF_SHRINKAGE * (a_off_r - lg),
                        "ad": lg + NHL_DEF_SHRINKAGE * (a_def_r - lg),
                        "hb": h_b2b,
                        "ab": a_b2b,
                        "hi": h_inj,
                        "ai": a_inj,
                        "ah": int(an["home_score"]),
                        "aa": int(an["away_score"]),
                        "mlo": [float(mlo[0]), float(mlo[1])] if mho is not None else None,
                        "mho": float(mho) if mho is not None else None,
                        "mhc": float(mhc) if mhc is not None else None,
                        "spo": [float(spo[0]), float(spo[1]), float(spo[2]), float(spo[3])] if pl_o_ok else None,
                        "spc": [float(spc[0]), float(spc[1]), float(spc[2]), float(spc[3])] if pl_c_ok else None,
                        "pho": float(no_vig_implied_probs(spo[1], spo[3])[0]) if pl_o_ok else None,
                        "phc": float(no_vig_implied_probs(spc[1], spc[3])[0]) if pl_c_ok else None,
                        "to": [float(to[0]), float(to[1]), float(to[2])] if tot_o_ok else None,
                        "tc": [float(tc[0]), float(tc[1]), float(tc[2])] if tot_c_ok else None,
                        "tovo": float(tovo) if tovo is not None else None,
                        "tovc": float(tovc) if tovc is not None else None,
                        "ors": float(ors) if ors is not None else None,
                        "om_ex": float(om_ex) if om_ex is not None else None,
                    }
                )

            for r in by_date[d8]:
                ht_raw, at_raw = str(r["playerTeam"]), str(r["opposingTeam"])
                ht_can, at_can = normalize_team_name("NHL", ht_raw), normalize_team_name("NHL", at_raw)
                ice_hrs = max(0.85, float(r["iceTime"]) / 3600.0)
                team_hist[ht_raw].append(
                    (
                        gdt,
                        float(r["goalsFor"]) / ice_hrs,
                        float(r["goalsAgainst"]) / ice_hrs,
                        float(r["flurryScoreVenueAdjustedxGoalsFor"]) / ice_hrs,
                        float(r["flurryScoreVenueAdjustedxGoalsAgainst"]) / ice_hrs,
                    )
                )
                team_hist[at_raw].append(
                    (
                        gdt,
                        float(r["goalsAgainst"]) / ice_hrs,
                        float(r["goalsFor"]) / ice_hrs,
                        float(r["flurryScoreVenueAdjustedxGoalsAgainst"]) / ice_hrs,
                        float(r["flurryScoreVenueAdjustedxGoalsFor"]) / ice_hrs,
                    )
                )
                last_date[ht_raw] = gdt
                last_date[at_raw] = gdt
                gf, ga, ice = float(r["goalsFor"]), float(r["goalsAgainst"]), float(r["iceTime"])
                rh, ra = (float(min(gf, ga)), float(min(gf, ga))) if (ice > 3605.0 and gf != ga) else (gf, ga)
                all_matchups.append((gdt, ht_can, at_can, rh, ra))

    meta = {
        "n_rows": len(rows),
        "by_season": {str(s): sum(1 for r in rows if r["season"] == s) for s in sorted({r["season"] for r in rows})},
        "dropped_sign_inverted_pl_open": dropped_pl_mismatch,
        "mean_game_injury_impact": round(float(np.mean([r["hi"] + r["ai"] for r in rows])), 4) if rows else 0.0,
        "lag_days": lag_days,
        "apply_injuries": apply_injuries,
    }
    return rows, meta


# -------------------------------------------------------------------------------------- evaluation & bootstrap
def _compute_ece_pp(probs: np.ndarray, outcomes: np.ndarray, mask: np.ndarray) -> float:
    m = mask > 0.5
    if not m.any():
        return float("nan")
    p = probs[m]
    y = outcomes[m]
    n = len(p)
    # Standard 5-bin calibration matching validation/calibration.py (<50%, 50-55%, 55-60%, 60-65%, 65%+)
    edges = (0.0, 0.50, 0.55, 0.60, 0.65, 1.01)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_b = (p >= lo) & (p < hi)
        cnt = int(in_b.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(p[in_b].mean()) - float(y[in_b].mean()))
    return ece * 100.0


def _make_day_boot(dates: list[str], n_boot: int = B_BOOT, seed: int = SEED) -> tuple[list[np.ndarray], np.ndarray]:
    didx: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(dates):
        didx[d].append(i)
    groups = [np.array(v, dtype=np.int64) for v in didx.values()]
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    return groups, picks


def _boot_mean(
    vals: np.ndarray,
    mask: np.ndarray,
    groups: list[np.ndarray],
    picks: np.ndarray,
    mult: float = 1.0,
) -> dict[str, Any]:
    s_g = np.array([(vals * mask)[g].sum() for g in groups], dtype=np.float64)
    c_g = np.array([mask[g].sum() for g in groups], dtype=np.float64)
    n = int(c_g.sum())
    if n == 0:
        return {"n": 0, "mean": None, "ci_95": None}
    pt = float(s_g.sum() / n) * mult
    bs = (s_g[picks].sum(axis=1) / np.maximum(c_g[picks].sum(axis=1), 1.0)) * mult
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    return {"n": n, "mean": round(pt, 4), "ci_95": [round(lo, 4), round(hi, 4)]}


def _boot_diff(
    va: np.ndarray,
    ma: np.ndarray,
    vb: np.ndarray,
    mb: np.ndarray,
    groups: list[np.ndarray],
    picks: np.ndarray,
    mult: float = 1.0,
) -> dict[str, Any]:
    sa = np.array([(va * ma)[g].sum() for g in groups], dtype=np.float64)
    ca = np.array([ma[g].sum() for g in groups], dtype=np.float64)
    sb = np.array([(vb * mb)[g].sum() for g in groups], dtype=np.float64)
    cb = np.array([mb[g].sum() for g in groups], dtype=np.float64)
    if ca.sum() == 0 or cb.sum() == 0:
        return {"delta": None, "ci_95": None, "significant": False}
    pt = float(sa.sum() / ca.sum() - sb.sum() / cb.sum()) * mult
    bs = (
        sa[picks].sum(axis=1) / np.maximum(ca[picks].sum(axis=1), 1.0)
        - sb[picks].sum(axis=1) / np.maximum(cb[picks].sum(axis=1), 1.0)
    ) * mult
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    return {
        "delta": round(pt, 4),
        "ci_95": [round(lo, 4), round(hi, 4)],
        "significant": bool(hi < 0.0 or lo > 0.0),
    }


def _boot_ece(
    pa: np.ndarray,
    ya: np.ndarray,
    ma: np.ndarray,
    groups: list[np.ndarray],
    picks: np.ndarray,
    pb: np.ndarray | None = None,
    yb: np.ndarray | None = None,
    mb: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Game-day block-bootstrap 95% CI for ECE (pp) and optional paired delta ECE_a - ECE_b."""
    edges = (0.0, 0.50, 0.55, 0.60, 0.65, 1.01)
    n_bins = len(edges) - 1
    n_g = len(groups)

    def _per_day_bins(p: np.ndarray, y: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cnt = np.zeros((n_g, n_bins), dtype=np.float64)
        sp = np.zeros((n_g, n_bins), dtype=np.float64)
        sy = np.zeros((n_g, n_bins), dtype=np.float64)
        for gi, g in enumerate(groups):
            mg = m[g] > 0.5
            if not mg.any():
                continue
            pg = p[g][mg]
            yg = y[g][mg]
            for bi, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
                in_b = (pg >= lo) & (pg < hi)
                if in_b.any():
                    cnt[gi, bi] = float(in_b.sum())
                    sp[gi, bi] = float(pg[in_b].sum())
                    sy[gi, bi] = float(yg[in_b].sum())
        return cnt, sp, sy

    def _ece_from_totals(cnt: np.ndarray, sp: np.ndarray, sy: np.ndarray) -> np.ndarray:
        tot = np.maximum(cnt.sum(axis=-1), 1.0)
        return (np.abs(sp - sy).sum(axis=-1) / tot) * 100.0

    ca, spa, sya = _per_day_bins(pa, ya, ma)
    pt_a = float(_ece_from_totals(ca.sum(axis=0), spa.sum(axis=0), sya.sum(axis=0)))
    bs_a = _ece_from_totals(ca[picks].sum(axis=1), spa[picks].sum(axis=1), sya[picks].sum(axis=1))
    abs_res = {
        "n": int(ca.sum()),
        "ece_pp": round(pt_a, 3),
        "ci_95": [round(float(np.percentile(bs_a, 2.5)), 3), round(float(np.percentile(bs_a, 97.5)), 3)],
    }
    if pb is None or yb is None or mb is None:
        return abs_res, None
    cb, spb, syb = _per_day_bins(pb, yb, mb)
    pt_b = float(_ece_from_totals(cb.sum(axis=0), spb.sum(axis=0), syb.sum(axis=0)))
    bs_b = _ece_from_totals(cb[picks].sum(axis=1), spb[picks].sum(axis=1), syb[picks].sum(axis=1))
    d_bs = bs_a - bs_b
    lo, hi = float(np.percentile(d_bs, 2.5)), float(np.percentile(d_bs, 97.5))
    diff_res = {
        "delta": round(pt_a - pt_b, 3),
        "ci_95": [round(lo, 3), round(hi, 3)],
        "significant": bool(hi < 0.0 or lo > 0.0),
    }
    return abs_res, diff_res


def evaluate_arm(
    rows: list[dict[str, Any]],
    *,
    k_m: float = 1.0,
    k_t: float = 1.0,
    reg_scale: float = PROD_REG_SCALE,
    pw: float = PROD_PRIOR_W,
    exact_ml: bool = False,
    pl_tot: bool = False,
    use_inj_drag: bool = False,
    legacy_036: bool = False,
) -> dict[str, np.ndarray]:
    """Evaluate a single parameter configuration across all rows, returning per-game metric arrays."""
    n = len(rows)
    keys = [
        "pl_clv", "pl_clv_m", "pl_pnl", "pl_pnl_m", "pl_dog", "pl_dog_m",
        "pl_br", "pl_ll", "pl_m", "pl_p", "pl_y",
        "pl_t_br", "pl_t_m", "pl_t_p", "pl_t_y",
        "ml_clv", "ml_clv_m", "ml_pnl", "ml_pnl_m", "ml_dog", "ml_dog_m",
        "ml_br", "ml_ll", "ml_m", "ml_p", "ml_y",
        "ml_t_br", "ml_t_m", "ml_t_p", "ml_t_y",
        "tot_clv", "tot_clv_m", "tot_pnl", "tot_pnl_m", "tot_ov", "tot_ov_m",
        "tot_br", "tot_m", "tot_p", "tot_y",
        "mae_close", "mae_close_m", "mae_final", "mae_final_m",
        "raw_m", "raw_s",
    ]
    out = {k: np.zeros(n, dtype=np.float64) for k in keys}
    hia = settings.nhl_home_ice_advantage
    b2b_p = settings.nhl_b2b_penalty

    for i, r in enumerate(rows):
        lg = r["lg"]
        tot_dev = ((r["ho"] - lg) + (r["ao"] - lg) + (r["hd"] - lg) + (r["ad"] - lg)) / 2.0
        m_skill = ((r["ho"] - r["hd"]) - (r["ao"] - r["ad"])) / 2.0
        tot_part = 2.0 * lg + k_t * tot_dev
        m_part = k_m * m_skill
        hb = b2b_p if r["hb"] else 0.0
        ab = b2b_p if r["ab"] else 0.0
        hi, ai = r["hi"], r["ai"]
        exp_h = (tot_part + m_part) / 2.0 + hia / 2.0 - hb + 0.35 * ab - 0.55 * hi + 0.45 * ai
        exp_a = (tot_part - m_part) / 2.0 - hia / 2.0 - ab + 0.35 * hb - 0.55 * ai + 0.45 * hi
        lh0 = round(max(1.35, min(5.20, exp_h * reg_scale)), 3)
        la0 = round(max(1.35, min(5.20, exp_a * reg_scale)), 3)
        s0 = lh0 + la0
        out["raw_m"][i] = lh0 - la0
        out["raw_s"][i] = s0

        inj_drag = min(LEGACY_INJ_TOTAL_CAP, (hi + ai) * LEGACY_INJ_TOTAL_WEIGHT)
        if legacy_036:
            ft = round(max(4.5, s0 + 0.36 - 0.5 * inj_drag), 2)
        elif use_inj_drag:
            ft = round(max(4.5, expected_nhl_final_goals(lh0, la0) - 0.5 * inj_drag), 2)
        else:
            ft = round(max(4.5, expected_nhl_final_goals(lh0, la0)), 2)

        act_tot = float(r["ah"] + r["aa"])
        out["mae_final"][i] = abs(ft - act_tot)
        out["mae_final_m"][i] = 1.0
        if r["tc"] is not None:
            out["mae_close"][i] = abs(ft - r["tc"][0])
            out["mae_close_m"][i] = 1.0

        # 1. Moneyline
        if r["mho"] is not None and r["mlo"] is not None:
            om = r["om_ex"] if exact_ml else (((r["mho"] - 50.0) / 100.0) / 0.165)
            bm = (1.0 - pw) * (lh0 - la0) + pw * om
            lhm, lam = (s0 + bm) / 2.0, (s0 - bm) / 2.0
            if r["ors"] is not None and pw > 0.0:
                sc = ((1.0 - pw) * s0 + pw * r["ors"]) / s0
                lhm *= sc
                lam *= sc
            lhm = max(1.2, min(5.5, lhm))
            lam = max(1.2, min(5.5, lam))
            ph, _, _, _ = nhl_exact_probs(lhm, lam, -1.5, 6.0)
            hp, ap = ph * 100.0, (1.0 - ph) * 100.0
            he, ae = hp - r["mho"], ap - (100.0 - r["mho"])
            vh = he >= ae
            vp = (hp if vh else ap) / 100.0
            vwon = (r["ah"] > r["aa"]) if vh else (r["aa"] > r["ah"])
            y = 1.0 if vwon else 0.0
            out["ml_br"][i] = (vp - y) ** 2
            out["ml_ll"][i] = -(y * math.log(max(1e-6, vp)) + (1.0 - y) * math.log(max(1e-6, 1.0 - vp)))
            out["ml_p"][i] = vp
            out["ml_y"][i] = y
            out["ml_m"][i] = 1.0

            vo = r["mlo"][0] if vh else r["mlo"][1]
            vb = american_to_decimal_profit(vo)
            vev = vp * vb - (1.0 - vp)
            if max(he, ae) >= settings.ml_edge_prob_threshold and vev > 0.0:
                out["ml_pnl"][i] = vb if vwon else -1.0
                out["ml_pnl_m"][i] = 1.0
                out["ml_dog"][i] = 1.0 if vo > 0 else 0.0
                out["ml_dog_m"][i] = 1.0
                out["ml_t_br"][i] = (vp - y) ** 2
                out["ml_t_p"][i] = vp
                out["ml_t_y"][i] = y
                out["ml_t_m"][i] = 1.0
                if r["mhc"] is not None:
                    out["ml_clv"][i] = (r["mhc"] - r["mho"]) if vh else ((100.0 - r["mhc"]) - (100.0 - r["mho"]))
                    out["ml_clv_m"][i] = 1.0

        # 2. Puck Line
        if r["spo"] is not None and r["pho"] is not None and r["mho"] is not None:
            om = r["om_ex"] if exact_ml else (((r["mho"] - 50.0) / 100.0) / 0.165)
            bm = (1.0 - pw) * (lh0 - la0) + pw * om
            lhp, lap = (s0 + bm) / 2.0, (s0 - bm) / 2.0
            if pl_tot and r["ors"] is not None and pw > 0.0:
                sc = ((1.0 - pw) * s0 + pw * r["ors"]) / s0
                lhp *= sc
                lap *= sc
            lhp = max(1.2, min(5.5, lhp))
            lap = max(1.2, min(5.5, lap))
            _, ppl, _, _ = nhl_exact_probs(lhp, lap, r["spo"][0], 6.0)
            hc, ac = ppl * 100.0, (1.0 - ppl) * 100.0
            he, ae = hc - r["pho"], ac - (100.0 - r["pho"])
            vh = he >= ae
            vc = (hc if vh else ac) / 100.0
            vl = r["spo"][0] if vh else -r["spo"][0]
            vo = r["spo"][1] if vh else r["spo"][3]
            vwon = (((r["ah"] - r["aa"]) if vh else (r["aa"] - r["ah"])) + vl) > 0
            y = 1.0 if vwon else 0.0
            out["pl_br"][i] = (vc - y) ** 2
            out["pl_ll"][i] = -(y * math.log(max(1e-6, vc)) + (1.0 - y) * math.log(max(1e-6, 1.0 - vc)))
            out["pl_p"][i] = vc
            out["pl_y"][i] = y
            out["pl_m"][i] = 1.0

            vb = american_to_decimal_profit(vo)
            vev = vc * vb - (1.0 - vc)
            if max(he, ae) >= settings.nhl_puckline_edge_prob_threshold and vev > 0.0:
                out["pl_pnl"][i] = vb if vwon else -1.0
                out["pl_pnl_m"][i] = 1.0
                out["pl_dog"][i] = 1.0 if vl > 0 else 0.0
                out["pl_dog_m"][i] = 1.0
                out["pl_t_br"][i] = (vc - y) ** 2
                out["pl_t_p"][i] = vc
                out["pl_t_y"][i] = y
                out["pl_t_m"][i] = 1.0
                if r["spc"] is not None and r["phc"] is not None and abs(r["spc"][0] - r["spo"][0]) < 1e-6:
                    out["pl_clv"][i] = (r["phc"] - r["pho"]) if vh else ((100.0 - r["phc"]) - (100.0 - r["pho"]))
                    out["pl_clv_m"][i] = 1.0

        # 3. Totals
        if r["to"] is not None and r["tovo"] is not None and r["ors"] is not None:
            mt = r["to"][0]
            ts = "over" if ft >= mt else "under"
            sc = ((1.0 - pw) * s0 + pw * r["ors"]) / s0
            _, _, pov, pun = nhl_exact_probs(lh0 * sc, la0 * sc, -1.5, mt)
            pw_p = pov if ts == "over" else pun
            pl_p = pun if ts == "over" else pov
            vo = r["to"][1] if ts == "over" else r["to"][2]
            vb = american_to_decimal_profit(vo)
            vev = pw_p * vb - pl_p
            tadj = (act_tot - mt) if ts == "over" else (mt - act_tot)
            if tadj != 0:
                np_p = pw_p / max(1e-6, pw_p + pl_p)
                y = 1.0 if tadj > 0 else 0.0
                out["tot_br"][i] = (np_p - y) ** 2
                out["tot_p"][i] = np_p
                out["tot_y"][i] = y
                out["tot_m"][i] = 1.0
            if abs(ft - mt) >= settings.nhl_total_edge_threshold and vev > 0.0:
                out["tot_ov"][i] = 1.0 if ts == "over" else 0.0
                out["tot_ov_m"][i] = 1.0
                if tadj != 0:
                    out["tot_pnl"][i] = vb if tadj > 0 else -1.0
                    out["tot_pnl_m"][i] = 1.0
                if r["tc"] is not None and r["tovc"] is not None and abs(r["tc"][0] - mt) < 1e-6:
                    out["tot_clv"][i] = (
                        (r["tovc"] - r["tovo"]) if ts == "over" else ((100.0 - r["tovc"]) - (100.0 - r["tovo"]))
                    )
                    out["tot_clv_m"][i] = 1.0

    return out


def summarize_arm_vs_base(
    cand: dict[str, np.ndarray],
    base: dict[str, np.ndarray] | None,
    dates: list[str],
) -> dict[str, Any]:
    """Compute all metrics with game-day block-bootstrap 95% CIs (B=2000) and optional paired deltas vs base."""
    groups, picks = _make_day_boot(dates, n_boot=B_BOOT, seed=SEED)
    res: dict[str, Any] = {
        "n_games": len(dates),
        "n_game_days": len(groups),
        "puckline": {},
        "moneyline": {},
        "totals": {},
    }

    for section, prefix in (("puckline", "pl"), ("moneyline", "ml"), ("totals", "tot")):
        s_dict: dict[str, Any] = {
            "clv_novig_same_line_pp": _boot_mean(cand[f"{prefix}_clv"], cand[f"{prefix}_clv_m"], groups, picks, 1.0),
            "roi_real_odds_pct": _boot_mean(cand[f"{prefix}_pnl"], cand[f"{prefix}_pnl_m"], groups, picks, 100.0),
            "brier_full_slate": _boot_mean(cand[f"{prefix}_br"], cand[f"{prefix}_m"], groups, picks, 1.0),
        }
        ece_abs, ece_diff = _boot_ece(
            cand[f"{prefix}_p"],
            cand[f"{prefix}_y"],
            cand[f"{prefix}_m"],
            groups,
            picks,
            pb=base[f"{prefix}_p"] if base is not None else None,
            yb=base[f"{prefix}_y"] if base is not None else None,
            mb=base[f"{prefix}_m"] if base is not None else None,
        )
        s_dict["ece_full_slate_pp"] = ece_abs
        if prefix in ("pl", "ml"):
            s_dict["brier_triggered"] = _boot_mean(cand[f"{prefix}_t_br"], cand[f"{prefix}_t_m"], groups, picks, 1.0)
            tece_abs, tece_diff = _boot_ece(
                cand[f"{prefix}_t_p"],
                cand[f"{prefix}_t_y"],
                cand[f"{prefix}_t_m"],
                groups,
                picks,
                pb=base[f"{prefix}_t_p"] if base is not None else None,
                yb=base[f"{prefix}_t_y"] if base is not None else None,
                mb=base[f"{prefix}_t_m"] if base is not None else None,
            )
            s_dict["ece_triggered_pp"] = tece_abs
            s_dict["log_loss_full_slate"] = _boot_mean(cand[f"{prefix}_ll"], cand[f"{prefix}_m"], groups, picks, 1.0)
            dog_key = "plus15_share_pct" if prefix == "pl" else "underdog_share_pct"
            s_dict[dog_key] = round(
                100.0 * float((cand[f"{prefix}_dog"] * cand[f"{prefix}_dog_m"]).sum() / max(cand[f"{prefix}_dog_m"].sum(), 1.0)),
                2,
            )
        else:
            s_dict["over_share_pct"] = round(
                100.0 * float((cand["tot_ov"] * cand["tot_ov_m"]).sum() / max(cand["tot_ov_m"].sum(), 1.0)),
                2,
            )
            s_dict["mae_vs_close_total"] = _boot_mean(cand["mae_close"], cand["mae_close_m"], groups, picks, 1.0)
            s_dict["mae_vs_final_total"] = _boot_mean(cand["mae_final"], cand["mae_final_m"], groups, picks, 1.0)

        if base is not None:
            deltas: dict[str, Any] = {
                "clv_novig_same_line_pp": _boot_diff(
                    cand[f"{prefix}_clv"], cand[f"{prefix}_clv_m"], base[f"{prefix}_clv"], base[f"{prefix}_clv_m"], groups, picks, 1.0
                ),
                "roi_real_odds_pct": _boot_diff(
                    cand[f"{prefix}_pnl"], cand[f"{prefix}_pnl_m"], base[f"{prefix}_pnl"], base[f"{prefix}_pnl_m"], groups, picks, 100.0
                ),
                "brier_full_slate": _boot_diff(
                    cand[f"{prefix}_br"], cand[f"{prefix}_m"], base[f"{prefix}_br"], base[f"{prefix}_m"], groups, picks, 1.0
                ),
                "ece_full_slate_pp": ece_diff,
            }
            if prefix in ("pl", "ml"):
                deltas["log_loss_full_slate"] = _boot_diff(
                    cand[f"{prefix}_ll"], cand[f"{prefix}_m"], base[f"{prefix}_ll"], base[f"{prefix}_m"], groups, picks, 1.0
                )
                deltas["brier_triggered"] = _boot_diff(
                    cand[f"{prefix}_t_br"], cand[f"{prefix}_t_m"], base[f"{prefix}_t_br"], base[f"{prefix}_t_m"], groups, picks, 1.0
                )
                deltas["ece_triggered_pp"] = tece_diff
            else:
                deltas["mae_vs_close_total"] = _boot_diff(
                    cand["mae_close"], cand["mae_close_m"], base["mae_close"], base["mae_close_m"], groups, picks, 1.0
                )
                deltas["mae_vs_final_total"] = _boot_diff(
                    cand["mae_final"], cand["mae_final_m"], base["mae_final"], base["mae_final_m"], groups, picks, 1.0
                )
            s_dict["delta_vs_baseline"] = deltas

        res[section] = s_dict

    return res


def run_nested_walkforward(
    rows: list[dict[str, Any]],
    criterion: str = "min_combined_brier",
) -> dict[str, Any]:
    """
    Chronological nested walk-forward over NHL_MARGIN_SKILL_SCALE (k_m in KM_GRID):
      Fold 1: train on 2024 -> freeze k_m -> score OOS on 2025
      Fold 2: train on 2024+2025 -> freeze k_m -> score OOS on 2026
    """
    folds: list[dict[str, Any]] = []
    oos_dates: list[str] = []
    cand_parts: list[dict[str, np.ndarray]] = []
    base_parts: list[dict[str, np.ndarray]] = []

    for test_season in (2025, 2026):
        tr = [r for r in rows if r["season"] < test_season]
        te = [r for r in rows if r["season"] == test_season]
        tr_base = evaluate_arm(tr, k_m=1.0)
        base_comb_br = 0.5 * (
            float((tr_base["pl_br"] * tr_base["pl_m"]).sum() / max(tr_base["pl_m"].sum(), 1.0))
            + float((tr_base["ml_br"] * tr_base["ml_m"]).sum() / max(tr_base["ml_m"].sum(), 1.0))
        )
        best_km = 1.0
        best_score = -1e9
        grid_train: list[dict[str, Any]] = []
        for km in KM_GRID:
            ev = evaluate_arm(tr, k_m=km)
            pl_br = float((ev["pl_br"] * ev["pl_m"]).sum() / max(ev["pl_m"].sum(), 1.0))
            ml_br = float((ev["ml_br"] * ev["ml_m"]).sum() / max(ev["ml_m"].sum(), 1.0))
            comb_br = 0.5 * (pl_br + ml_br)
            pl_clv = float((ev["pl_clv"] * ev["pl_clv_m"]).sum() / max(ev["pl_clv_m"].sum(), 1.0))
            ml_clv = float((ev["ml_clv"] * ev["ml_clv_m"]).sum() / max(ev["ml_clv_m"].sum(), 1.0))
            comb_clv = 0.5 * (pl_clv + ml_clv)
            grid_train.append(
                {
                    "k_m": km,
                    "combined_brier": round(comb_br, 6),
                    "pl_clv_pp": round(pl_clv, 4),
                    "ml_clv_pp": round(ml_clv, 4),
                }
            )
            if criterion == "min_combined_brier":
                score = -comb_br
            else:
                if comb_br > base_comb_br + 1e-6:
                    continue
                score = comb_clv
            if score > best_score:
                best_score = score
                best_km = km

        te_dates = [r["date"] for r in te]
        te_cand = evaluate_arm(te, k_m=best_km)
        te_base = evaluate_arm(te, k_m=1.0)
        folds.append(
            {
                "train_seasons": sorted({r["season"] for r in tr}),
                "test_season": test_season,
                "selected_k_m": best_km,
                "train_grid": grid_train,
                "test_vs_baseline": summarize_arm_vs_base(te_cand, te_base, te_dates),
            }
        )
        oos_dates.extend(te_dates)
        cand_parts.append(te_cand)
        base_parts.append(te_base)

    pooled_cand = {k: np.concatenate([p[k] for p in cand_parts]) for k in cand_parts[0]}
    pooled_base = {k: np.concatenate([p[k] for p in base_parts]) for k in base_parts[0]}
    return {
        "criterion": criterion,
        "folds": folds,
        "pooled_oos_2025_2026": summarize_arm_vs_base(pooled_cand, pooled_base, oos_dates),
    }


def run_pure_6season_moneypuck_check() -> dict[str, Any]:
    """Independent 6-season (2021-2026, n=6,166) pure-model MoneyPuck nested check on k_m."""
    df6 = _load_moneypuck_games(min_season=2021)
    ds = build_lagging_dataset(df6)
    by_km: dict[str, Any] = {}
    for km in KM_GRID:
        ml_br: list[float] = []
        ml_ll: list[float] = []
        pl_br: list[float] = []
        m_mae: list[float] = []
        by_s: dict[int, list[float]] = defaultdict(list)
        for d in ds:
            lg = d["lg_g"]
            xgr = lg / max(1.5, d["lg_xg"])
            ho_r = 0.5 * (d["h_xgf"] * xgr) + 0.5 * d["h_gf"]
            hd_r = 0.5 * (d["h_xga"] * xgr) + 0.5 * d["h_ga"]
            ao_r = 0.5 * (d["a_xgf"] * xgr) + 0.5 * d["a_gf"]
            ad_r = 0.5 * (d["a_xga"] * xgr) + 0.5 * d["a_ga"]
            ho = lg + NHL_OFF_SHRINKAGE * (ho_r - lg)
            hd = lg + NHL_DEF_SHRINKAGE * (hd_r - lg)
            ao = lg + NHL_OFF_SHRINKAGE * (ao_r - lg)
            ad = lg + NHL_DEF_SHRINKAGE * (ad_r - lg)
            tot_p = 2.0 * lg + ((ho - lg) + (ao - lg) + (hd - lg) + (ad - lg)) / 2.0
            m_p = km * (((ho - hd) - (ao - ad)) / 2.0)
            hb = 0.24 if d["h_b2b"] else 0.0
            ab = 0.24 if d["a_b2b"] else 0.0
            lh = max(1.35, min(5.20, ((tot_p + m_p) / 2.0 + 0.11 - hb + 0.35 * ab) * PROD_REG_SCALE))
            la = max(1.35, min(5.20, ((tot_p - m_p) / 2.0 - 0.11 - ab + 0.35 * hb) * PROD_REG_SCALE))
            ph, ph2, _, _ = nhl_exact_probs(lh, la, -1.5, 6.0)
            _, pa2, _, _ = nhl_exact_probs(la, lh, -1.5, 6.0)
            ah, aa = float(d["actual_h"]), float(d["actual_a"])
            if ah != aa:
                y = 1.0 if ah > aa else 0.0
                br = (ph - y) ** 2
                ml_br.append(br)
                ml_ll.append(-(y * math.log(max(1e-6, ph)) + (1.0 - y) * math.log(max(1e-6, 1.0 - ph))))
                by_s[int(d["season"])].append(br)
            yh2 = 1.0 if (ah - aa) >= 2.0 else 0.0
            ya2 = 1.0 if (aa - ah) >= 2.0 else 0.0
            pl_br.append(0.5 * ((ph2 - yh2) ** 2 + (pa2 - ya2) ** 2))
            m_mae.append(abs((lh - la) - (ah - aa)))
        by_km[f"{km:.2f}"] = {
            "ml_brier": round(float(np.mean(ml_br)), 5),
            "ml_log_loss": round(float(np.mean(ml_ll)), 5),
            "pl_brier": round(float(np.mean(pl_br)), 5),
            "margin_mae": round(float(np.mean(m_mae)), 4),
            "ml_brier_by_season": {str(s): round(float(np.mean(v)), 5) for s, v in sorted(by_s.items())},
        }
    return {"seasons": "2021..2026", "n_games": len(ds), "by_k_m": by_km}


def verify_production_mc_parity(rows: list[dict[str, Any]], k_m_check: float = 2.0) -> dict[str, Any]:
    """Verify parity of exact PMF vs production calculate_nhl_fair_line + simulate_* on a deterministic sample."""
    # 1. Exact fair-line formula parity check at baseline k_m=1.0 (or current production NHL_MARGIN_SKILL_SCALE)
    max_lam_diff = 0.0
    max_tot_diff = 0.0
    mc_pl_diffs: list[float] = []
    mc_ml_diffs: list[float] = []
    sample = rows[::10]  # ~258 games spanning all 3 seasons
    for r in sample:
        fair = calculate_nhl_fair_line(
            {"team": r["home_team"], "off_metric": r["h_off_raw"], "def_metric": r["h_def_raw"], "rest_days": 0 if r["hb"] else 1},
            {"team": r["away_team"], "off_metric": r["a_off_raw"], "def_metric": r["a_def_raw"], "rest_days": 0 if r["ab"] else 1},
            home_injury_impact=r["hi"],
            away_injury_impact=r["ai"],
            league_avg_goals=r["lg"],
        )
        # Recompute with current engine constant
        from engine import fair_line as fl_mod

        km_live = float(getattr(fl_mod, "NHL_MARGIN_SKILL_SCALE", 1.0))
        lg = r["lg"]
        tot_p = 2.0 * lg + ((r["ho"] - lg) + (r["ao"] - lg) + (r["hd"] - lg) + (r["ad"] - lg)) / 2.0
        m_p = km_live * (((r["ho"] - r["hd"]) - (r["ao"] - r["ad"])) / 2.0)
        hb = settings.nhl_b2b_penalty if r["hb"] else 0.0
        ab = settings.nhl_b2b_penalty if r["ab"] else 0.0
        exp_h = (tot_p + m_p) / 2.0 + settings.nhl_home_ice_advantage / 2.0 - hb + 0.35 * ab - 0.55 * r["hi"] + 0.45 * r["ai"]
        exp_a = (tot_p - m_p) / 2.0 - settings.nhl_home_ice_advantage / 2.0 - ab + 0.35 * hb - 0.55 * r["ai"] + 0.45 * r["hi"]
        lh = round(max(1.35, min(5.20, exp_h * NHL_REG_SCALE)), 3)
        la = round(max(1.35, min(5.20, exp_a * NHL_REG_SCALE)), 3)
        ft = round(max(4.5, expected_nhl_final_goals(lh, la)), 2)
        max_lam_diff = max(max_lam_diff, abs(lh - fair.components["lambda_home"]), abs(la - fair.components["lambda_away"]))
        max_tot_diff = max(max_tot_diff, abs(ft - float(fair.fair_total or 0.0)))

        # Compare production MC simulator vs exact PMF (should match within ~0.05 pp mean diff)
        if r["mho"] is not None:
            _, _, sim = simulate_joint_scores(
                "NHL",
                fair.fair_home_spread,
                float(fair.fair_total or 6.1),
                opening_total=r["to"][0] if r["to"] else None,
                lambda_home=lh,
                lambda_away=la,
                opening_home_ml_prob=r["mho"],
                opening_total_over_prob=r["tovo"],
            )
            pw = OPENING_PRIOR_WEIGHT_BY_SPORT["NHL"]
            s0 = lh + la
            bm = (1.0 - pw) * (lh - la) + pw * (((r["mho"] - 50.0) / 100.0) / 0.165)
            lhm, lam = (s0 + bm) / 2.0, (s0 - bm) / 2.0
            if r["ors"] is not None:
                sc = ((1.0 - pw) * s0 + pw * r["ors"]) / s0
                lhm *= sc
                lam *= sc
            ph_ex, _, _, _ = nhl_exact_probs(max(1.2, min(5.5, lhm)), max(1.2, min(5.5, lam)), -1.5, 6.0)
            mc_ml_diffs.append(sim.home_win_prob_pct - ph_ex * 100.0)
        if r["spo"] is not None and r["mho"] is not None:
            hc_mc, _, _, _, _ = simulate_spread_probability(
                "NHL",
                fair.fair_home_spread,
                r["spo"][0],
                r["spo"][1],
                fair_total=fair.fair_total,
                lambda_side=lh,
                lambda_opp=la,
                opening_side_ml_prob=r["mho"],
            )
            pw = OPENING_PRIOR_WEIGHT_BY_SPORT["NHL"]
            s0 = lh + la
            bm = (1.0 - pw) * (lh - la) + pw * (((r["mho"] - 50.0) / 100.0) / 0.165)
            _, ppl_ex, _, _ = nhl_exact_probs(max(1.2, min(5.5, (s0 + bm) / 2.0)), max(1.2, min(5.5, (s0 - bm) / 2.0)), r["spo"][0], 6.0)
            mc_pl_diffs.append(hc_mc - ppl_ex * 100.0)

    from engine import fair_line as fl_mod

    km_live = float(getattr(fl_mod, "NHL_MARGIN_SKILL_SCALE", 1.0))
    return {
        "n_checked": len(sample),
        "live_nhl_margin_skill_scale": km_live,
        "selected_k_m_matches_live": abs(km_live - float(k_m_check)) < 1e-9,
        "max_lambda_abs_diff": round(max_lam_diff, 6),
        "max_fair_total_abs_diff": round(max_tot_diff, 6),
        "mc_vs_exact_ml_mean_diff_pp": round(float(np.mean(mc_ml_diffs)), 3) if mc_ml_diffs else None,
        "mc_vs_exact_pl_mean_diff_pp": round(float(np.mean(mc_pl_diffs)), 3) if mc_pl_diffs else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Nested chronological OOS evaluation of NHL lambda dispersion.")
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    args = parser.parse_args()

    t0 = time.time()
    s_df, g_df = _ensure_nhl_player_gamelogs()
    inj_lag1, inj_diag1 = build_causal_nhl_injuries(s_df, g_df, lag_days=1)
    inj_lag2, inj_diag2 = build_causal_nhl_injuries(s_df, g_df, lag_days=2)

    df = _load_moneypuck_games(min_season=2024)
    if not AN_NHL_CACHE.exists():
        raise FileNotFoundError(f"Missing cached Action Network NHL lines at {AN_NHL_CACHE}")
    an_raw = json.loads(AN_NHL_CACHE.read_text(encoding="utf-8"))
    an_games = an_raw.get("games", an_raw) if isinstance(an_raw, dict) else an_raw
    an_lookup = {
        (str(r["date"]), normalize_team_name("NHL", str(r["home_team"])), normalize_team_name("NHL", str(r["away_team"]))): r
        for r in an_games
    }

    rows, ds_meta = build_causal_dataset(df, an_lookup, inj_lag1, lag_days=1, apply_injuries=True)
    rows_lag2, _ = build_causal_dataset(df, an_lookup, inj_lag2, lag_days=2, apply_injuries=True)
    rows_noinj, _ = build_causal_dataset(df, an_lookup, {}, lag_days=1, apply_injuries=False)
    dates = [r["date"] for r in rows]

    # 1. Dispersion diagnostic on baseline (k_m=1.0) vs k_m=1.75 & k_m=2.00
    base_arm = evaluate_arm(rows, k_m=1.0)
    mkt_o_m = np.array([r["om_ex"] for r in rows if r["om_ex"] is not None])
    raw_m_base = np.array([base_arm["raw_m"][i] for i, r in enumerate(rows) if r["om_ex"] is not None])
    act_m = np.array([r["ah"] - r["aa"] for r in rows if r["om_ex"] is not None], dtype=np.float64)
    arm_175 = evaluate_arm(rows, k_m=1.75)
    arm_200 = evaluate_arm(rows, k_m=2.00)
    raw_m_200 = np.array([arm_200["raw_m"][i] for i, r in enumerate(rows) if r["om_ex"] is not None])

    def _ols(x: np.ndarray, y: np.ndarray) -> float:
        xc, yc = x - x.mean(), y - y.mean()
        return round(float(np.dot(xc, yc) / np.dot(xc, xc)), 4)

    dispersion_diag = {
        "baseline_k_m_1_00": {
            "raw_margin_mean": round(float(raw_m_base.mean()), 4),
            "raw_margin_std": round(float(raw_m_base.std()), 4),
            "mkt_open_margin_mean": round(float(mkt_o_m.mean()), 4),
            "mkt_open_margin_std": round(float(mkt_o_m.std()), 4),
            "std_ratio_raw_to_mkt_open": round(float(raw_m_base.std() / mkt_o_m.std()), 4),
            "corr_raw_to_mkt_open": round(float(np.corrcoef(raw_m_base, mkt_o_m)[0, 1]), 4),
            "ols_slope_actual_margin_on_raw": _ols(raw_m_base, act_m),
            "ols_slope_mkt_open_on_raw": _ols(raw_m_base, mkt_o_m),
        },
        "additive_k_m_2_00": {
            "raw_margin_mean": round(float(raw_m_200.mean()), 4),
            "raw_margin_std": round(float(raw_m_200.std()), 4),
            "std_ratio_raw_to_mkt_open": round(float(raw_m_200.std() / mkt_o_m.std()), 4),
            "corr_raw_to_mkt_open": round(float(np.corrcoef(raw_m_200, mkt_o_m)[0, 1]), 4),
            "ols_slope_actual_margin_on_raw": _ols(raw_m_200, act_m),
            "ols_slope_mkt_open_on_raw": _ols(raw_m_200, mkt_o_m),
        },
    }

    # 2. Nested chronological walk-forward (both proper-scoring Brier and CLV-with-Brier-guard)
    nested_brier = run_nested_walkforward(rows, criterion="min_combined_brier")
    nested_clv = run_nested_walkforward(rows, criterion="max_clv_with_brier_guard")
    nested_lag2 = run_nested_walkforward(rows_lag2, criterion="min_combined_brier")
    nested_noinj = run_nested_walkforward(rows_noinj, criterion="min_combined_brier")

    # 3. Full 3-season candidate comparisons vs Baseline (all with game-day bootstrap 95% CIs, B=2000)
    baseline_summary = summarize_arm_vs_base(base_arm, None, dates)

    # User explicit candidates (a) and (b) + dispersion grid + incremental ablations
    candidates: dict[str, Any] = {}
    cand_specs: list[tuple[str, dict[str, Any]]] = [
        ("cand_a_reg_scale_099_exact_pmf", {"reg_scale": 0.99}),
        ("cand_a_pre_5d53eeb_reg099_036_injdrag", {"reg_scale": 0.99, "legacy_036": True}),
        ("cand_b_prod_with_inj_tot_drag", {"use_inj_drag": True}),
        ("disp_km_1_25", {"k_m": 1.25}),
        ("disp_km_1_50", {"k_m": 1.50}),
        ("disp_km_1_75", {"k_m": 1.75}),
        ("disp_km_2_00_additive_net", {"k_m": 2.00}),
        ("disp_km_2_25", {"k_m": 2.25}),
        ("ablation_km_2_00_plus_pl_anchor_tot", {"k_m": 2.00, "pl_tot": True}),
        ("ablation_km_2_00_plus_exact_ml_inv", {"k_m": 2.00, "exact_ml": True}),
        ("ablation_km_2_00_kt_075", {"k_m": 2.00, "k_t": 0.75}),
        ("ablation_km_2_00_kt_125", {"k_m": 2.00, "k_t": 1.25}),
        ("ablation_km_2_00_pw_055", {"k_m": 2.00, "pw": 0.55}),
        ("ablation_km_2_00_pw_065", {"k_m": 2.00, "pw": 0.65}),
    ]
    for cname, kw in cand_specs:
        c_arm = evaluate_arm(rows, **kw)
        candidates[cname] = summarize_arm_vs_base(c_arm, base_arm, dates)

    # Also compute incremental delta of pl_tot, exact_ml, (a), and (b) directly on 2025+2026 OOS
    oos_rows = [r for r in rows if r["season"] in (2025, 2026)]
    oos_dates = [r["date"] for r in oos_rows]
    oos_base = evaluate_arm(oos_rows, k_m=1.00)
    oos_200 = evaluate_arm(oos_rows, k_m=2.00)
    oos_175 = evaluate_arm(oos_rows, k_m=1.75)
    incremental_oos = {
        "km_2_00_vs_km_1_75_oos_2025_2026": summarize_arm_vs_base(oos_200, oos_175, oos_dates),
        "pl_anchor_tot_vs_km_2_00_oos_2025_2026": summarize_arm_vs_base(
            evaluate_arm(oos_rows, k_m=2.00, pl_tot=True), oos_200, oos_dates
        ),
        "exact_ml_inv_vs_km_2_00_oos_2025_2026": summarize_arm_vs_base(
            evaluate_arm(oos_rows, k_m=2.00, exact_ml=True), oos_200, oos_dates
        ),
        "cand_a_reg_scale_099_vs_base_oos_2025_2026": summarize_arm_vs_base(
            evaluate_arm(oos_rows, k_m=1.00, reg_scale=0.99), oos_base, oos_dates
        ),
        "cand_b_inj_tot_drag_vs_base_oos_2025_2026": summarize_arm_vs_base(
            evaluate_arm(oos_rows, k_m=1.00, use_inj_drag=True), oos_base, oos_dates
        ),
        "cand_a_reg_scale_099_vs_km_2_00_full_3seasons": summarize_arm_vs_base(
            evaluate_arm(rows, k_m=2.00, reg_scale=0.99), arm_200, dates
        ),
        "cand_b_inj_tot_drag_vs_km_2_00_full_3seasons": summarize_arm_vs_base(
            evaluate_arm(rows, k_m=2.00, use_inj_drag=True), arm_200, dates
        ),
    }

    # Per-season breakdown for baseline vs k_m=2.00 and k_m=1.75
    by_season_cmp: dict[str, Any] = {}
    for s in (2024, 2025, 2026):
        sr = [r for r in rows if r["season"] == s]
        sd = [r["date"] for r in sr]
        sb = evaluate_arm(sr, k_m=1.0)
        by_season_cmp[str(s)] = {
            "baseline_k_m_1_00": summarize_arm_vs_base(sb, None, sd),
            "k_m_1_75_vs_baseline": summarize_arm_vs_base(evaluate_arm(sr, k_m=1.75), sb, sd),
            "k_m_2_00_vs_baseline": summarize_arm_vs_base(evaluate_arm(sr, k_m=2.00), sb, sd),
        }

    # Full-dataset selection (all 3 seasons 2024..2026) under the nested criterion (min combined Brier)
    full_grid_scores = []
    for km in KM_GRID:
        ev = evaluate_arm(rows, k_m=km)
        pl_br = float((ev["pl_br"] * ev["pl_m"]).sum() / max(ev["pl_m"].sum(), 1.0))
        ml_br = float((ev["ml_br"] * ev["ml_m"]).sum() / max(ev["ml_m"].sum(), 1.0))
        pl_ll = float((ev["pl_ll"] * ev["pl_m"]).sum() / max(ev["pl_m"].sum(), 1.0))
        ml_ll = float((ev["ml_ll"] * ev["ml_m"]).sum() / max(ev["ml_m"].sum(), 1.0))
        full_grid_scores.append(
            {
                "k_m": km,
                "combined_brier": round(0.5 * (pl_br + ml_br), 6),
                "combined_log_loss": round(0.5 * (pl_ll + ml_ll), 6),
                "pl_brier": round(pl_br, 5),
                "ml_brier": round(ml_br, 5),
            }
        )
    full_selected = min(full_grid_scores, key=lambda x: x["combined_brier"])["k_m"]

    # 4. Independent 6-season MoneyPuck pure-model check
    pure_6s = run_pure_6season_moneypuck_check()

    # 5. Parity check vs production functions
    parity = verify_production_mc_parity(rows, k_m_check=full_selected)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "bootstrap": {"method": "game_day_block_bootstrap", "B": B_BOOT, "seed": SEED},
        "dataset": ds_meta,
        "causal_injury_diagnostics": {"lag1": inj_diag1, "lag2": inj_diag2},
        "dispersion_diagnostic": dispersion_diag,
        "selected_production_constants": {
            "NHL_MARGIN_SKILL_SCALE": full_selected,
            "NHL_OFF_SHRINKAGE": NHL_OFF_SHRINKAGE,
            "NHL_DEF_SHRINKAGE": NHL_DEF_SHRINKAGE,
            "NHL_REG_SCALE": PROD_REG_SCALE,
            "OPENING_PRIOR_WEIGHT_NHL": PROD_PRIOR_W,
            "inj_tot_drag_restored": False,
            "dead_constants_removed": ["NHL_INJURY_TOTAL_WEIGHT", "NHL_INJURY_TOTAL_CAP"],
            "pl_anchor_total": False,
            "exact_ml_inversion": False,
        },
        "full_3season_selection_grid": full_grid_scores,
        "baseline_production_5d53eeb": baseline_summary,
        "nested_walkforward_min_combined_brier": nested_brier,
        "nested_walkforward_max_clv_brier_guard": nested_clv,
        "sensitivity_lag2_nested_min_brier": nested_lag2,
        "sensitivity_no_injuries_nested_min_brier": nested_noinj,
        "candidates_vs_baseline_full_3seasons": candidates,
        "incremental_oos_ablations": incremental_oos,
        "by_season": by_season_cmp,
        "independent_6season_moneypuck_2021_2026": pure_6s,
        "production_parity_check": parity,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {args.out} ({args.out.stat().st_size:,} bytes) in {payload['elapsed_sec']}s")
    print("Full 3-season selected k_m:", full_selected)
    po = nested_brier["pooled_oos_2025_2026"]
    print(
        "Nested OOS (min_combined_brier, 2025+2026): "
        f"PL CLV delta={po['puckline']['delta_vs_baseline']['clv_novig_same_line_pp']} | "
        f"PL Brier delta={po['puckline']['delta_vs_baseline']['brier_full_slate']} | "
        f"PL ECE delta={po['puckline']['delta_vs_baseline']['ece_full_slate_pp']} | "
        f"ML CLV delta={po['moneyline']['delta_vs_baseline']['clv_novig_same_line_pp']} | "
        f"ML ECE delta={po['moneyline']['delta_vs_baseline']['ece_full_slate_pp']}"
    )


if __name__ == "__main__":
    main()
