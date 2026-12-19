"""
NBA fine fatigue gate (pre-registered in validation/nba_fatigue_fine_gate.md on 2026-12-19, before any line was opened).

Question: does recent load add anything ON TOP of the B2B (settings.nba_b2b_penalty = 1.5 on the spread) and travel
(NBA_B2B_TRAVEL_PENALTY = 0.0) that production already applies? One attempt, no retry.

Baseline (by name): PROD_NBA_SPREAD / PROD_NBA_TOTAL_v3_sos_ot48_noshrink_inj040 = the causal replay of
scripts/eval_nba_official_pdf_oos.py (ESPN byteam ratings with 3PT luck 0.60 and L10 0.25, `apply_nba_cloud_ridge`
with the Net ridge, the totals SOS ridge and OT/48 (n_ot from the ESPN schedule linescores), official PDF injuries
through the production `estimate_nba_injury_impact(..., is_official_pdf=True)`, B2B rest_days, then the production
`calculate_nba_fair_line` with today's constants). Never a baseline without fatigue.

Candidate (3 declared variables per team, see `fatigue_features`):
    x_min = previous game was a B2B (< 36 h) that ended <= cutoff: (starters' minutes there - 150) / 10, else 0
    x_ot  = same condition and that game went to overtime, else 0
    x_34  = 3rd game in 4 ET days (counting today), else 0
    spread' = fair_home_spread + b . (x_home - x_away)      total' = fair_total + t . (x_home + x_away)
    b, t: OLS without intercept on (AN close - production fair) of the training seasons only.

Nested walk-forward: fit on 2024-25 -> test 2025-26; fit on 2024-26 -> test 2026-27.
Metrics per market and fold: MAE vs the AN close (principal, preclose injuries, features at cutoff = tip),
MAE vs the final, CLV E-01 (`line_clv_symmetric`) on the value side at the AN opener with preopen injuries and
features at cutoff = tip - 18 h (production side rule: spread edge >= nba_edge_threshold, total >= nba_total_edge_threshold).
Paired game-day (ET) bootstrap, B = 4,000, seed 7.

Data: sportsdataverse ESPN box scores / schedule (GitHub), basketball-data.billmill.org (games, team/player seasons,
official injury report archive, ESPN betting lines), api.actionnetwork.com (open and close with prices, both sides).
Run it where those hosts are reachable:

    uv run python -m scripts.eval_nba_fatigue_fine_oos

Writes validation/nba_fatigue_fine_oos_results.json and validation/nba_fatigue_fine_report.md (the single report).
Caches under /tmp/oddslock_audit_cache (reused by the other NBA audits).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import httpx
import numpy as np
import polars as pl

import engine.fair_line as fl_mod
from config.settings import settings
from engine.fair_line import (
    MAX_NBA_INJURY_CAP,
    calculate_nba_fair_line,
    compute_nba_league_avg_game_injury_from_rows,
)
from ingestors.injuries import (
    NBA_FALLBACK_OFF_SHARE,
    _compute_nba_espn_gmsc,
    _compute_nba_gmsc_off_def,
    _normalize_player_key,
    estimate_nba_injury_impact,
)
from ingestors.odds_api import _parse_an_spread, _parse_an_total
from ingestors.stats_nba import (
    ESPN_FALLBACK_L10_WEIGHT,
    apply_nba_cloud_ridge,
    nba_ot48_coverage,
)
from ingestors.team_names import normalize_team_name
from scripts.audit_nba_fatigue_data import (
    B2B_MAX_GAP_H,
    load_player_box,
    team_games,
)
from scripts.eval_nba_injury_oos import SEASONS, _fetch_parquet
from validation.clv_tracker import line_clv_symmetric

OUT_JSON = _ROOT / "validation" / "nba_fatigue_fine_oos_results.json"
OUT_MD = _ROOT / "validation" / "nba_fatigue_fine_report.md"
AN_CACHE = Path("/tmp/oddslock_audit_cache/an_nba_fatigue_event_open_close.json")
AN_URL = "https://api.actionnetwork.com/web/v2/scoreboard/nba?bookIds=15,30,68,69,71,75,79,123&periods=event&date={d}"
AN_OPEN_BOOK = "30"
AN_CLOSE_PRIORITY: tuple[str, ...] = ("15", "68", "69", "71", "75", "79", "123")
SDV = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
BILLMILL = "https://basketball-data.billmill.org/nba"

PREOPEN_HOURS = 18.0
SENSITIVITY_HOURS = 24.0  # informational only: features known 24 h before tip
STARTER_MIN_CENTER = 150.0
STARTER_MIN_SCALE = 10.0
FEATURES: tuple[str, ...] = ("x_min", "x_ot", "x_34")
N_BOOT = 4000
SEED = 7
SIGN_FLIP_MIN_MOVE = 5.0
MIN_TEST_GAMES_POOLED = 800
MIN_TEST_GAMES_PER_FOLD = 150
MIN_CLV_BETS = 100
MARKETS: tuple[str, ...] = ("spread", "total")


# --------------------------------------------------------------------------------------------------------------------
# Fatigue features (the one function a production port must reuse 1:1)
# --------------------------------------------------------------------------------------------------------------------
def fatigue_features(tg_row: dict[str, Any], cutoff_utc: datetime) -> dict[str, float]:
    """x_min, x_ot, x_34 for one team-game using only what is known at `cutoff_utc` (see the pre-registration)."""
    gap = tg_row.get("gap_h")
    prev_end = tg_row.get("prev_end_est")
    b2b = gap is not None and gap < B2B_MAX_GAP_H and prev_end is not None
    known = bool(b2b and prev_end <= cutoff_utc)
    x_min = 0.0
    if known and int(tg_row.get("prev_n_null_min") or 0) == 0 and tg_row.get("prev_starter_min") is not None:
        x_min = (float(tg_row["prev_starter_min"]) - STARTER_MIN_CENTER) / STARTER_MIN_SCALE
    prev_ot = tg_row.get("prev_n_ot")
    x_ot = 1.0 if (known and prev_ot is not None and int(prev_ot) >= 1) else 0.0
    x_34 = 1.0 if int(tg_row.get("games_in_4d") or 0) >= 3 else 0.0
    return {"x_min": x_min, "x_ot": x_ot, "x_34": x_34}


def _fatigue_index(season_yr: int) -> dict[tuple[str, str], dict[str, Any]]:
    """(ET game date, normalized team) -> team-game row of scripts.audit_nba_fatigue_data.team_games."""
    tg = team_games(load_player_box(season_yr))
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for r in tg.to_dicts():
        tm = normalize_team_name("NBA", str(r.get("team_display_name") or ""))
        gd = r["game_date"].isoformat() if isinstance(r["game_date"], date) else str(r["game_date"])[:10]
        if tm:
            out[(gd, tm)] = r
    return out


# --------------------------------------------------------------------------------------------------------------------
# Action Network open / close with prices (production G2 parsers)
# --------------------------------------------------------------------------------------------------------------------
def _parse_an_day(data: dict[str, Any], ds: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for g in data.get("games") or []:
        ht = at = ""
        for tm in g.get("teams") or []:
            name = normalize_team_name("NBA", str(tm.get("full_name") or tm.get("display_name") or ""))
            if tm.get("id") == g.get("home_team_id"):
                ht = name
            elif tm.get("id") == g.get("away_team_id"):
                at = name
        if not ht or not at:
            continue
        mk = g.get("markets") or {}
        o_sp, o_h, _o_al, o_a = _parse_an_spread(mk.get(AN_OPEN_BOOK) or {}, "event")
        o_tot, o_ov, _o_ul, o_un = _parse_an_total(mk.get(AN_OPEN_BOOK) or {}, "event", sport="NBA")
        c_sp = c_h = c_a = c_tot = c_ov = c_un = None
        for bid in AN_CLOSE_PRIORITY:
            hv, hh, _al, aa = _parse_an_spread(mk.get(bid) or {}, "event")
            if hv is not None:
                c_sp, c_h, c_a = hv, hh, aa
                break
        for bid in AN_CLOSE_PRIORITY:
            tv, ov, _ul, un = _parse_an_total(mk.get(bid) or {}, "event", sport="NBA")
            if tv is not None:
                c_tot, c_ov, c_un = tv, ov, un
                break
        rows.append(
            {
                "date": ds, "home_team": ht, "away_team": at,
                "o_sp": o_sp, "o_sp_h": o_h, "o_sp_a": o_a, "c_sp": c_sp, "c_sp_h": c_h, "c_sp_a": c_a,
                "o_tot": o_tot, "o_ov": o_ov, "o_un": o_un, "c_tot": c_tot, "c_ov": c_ov, "c_un": c_un,
            }
        )
    return rows


def _load_an(dates: set[str]) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[str, Any]]:
    cache: dict[str, Any] = {"fetched": [], "games": []}
    if AN_CACHE.exists():
        cache = json.loads(AN_CACHE.read_text(encoding="utf-8"))
    fetched = set(cache.get("fetched") or [])
    todo = sorted(d for d in dates if d not in fetched)
    failed: list[str] = []
    if todo:
        with httpx.Client(headers={"User-Agent": "oddslock-oos-audit/1.0"}, timeout=20.0, follow_redirects=True) as cl:
            for ds in todo:
                try:
                    resp = cl.get(AN_URL.format(d=ds.replace("-", "")))
                    if resp.status_code != 200:
                        failed.append(ds)
                        continue
                    cache["games"] = [g for g in cache["games"] if g["date"] != ds] + _parse_an_day(resp.json(), ds)
                    fetched.add(ds)
                except (httpx.HTTPError, ValueError):
                    failed.append(ds)
                time.sleep(0.05)
        cache["fetched"] = sorted(fetched)
        AN_CACHE.parent.mkdir(parents=True, exist_ok=True)
        AN_CACHE.write_text(json.dumps(cache), encoding="utf-8")
    out = {(g["date"], g["home_team"], g["away_team"]): g for g in cache["games"]}
    return out, {"dates_needed": len(dates), "dates_fetched_now": len(todo) - len(failed), "dates_failed": failed}


# --------------------------------------------------------------------------------------------------------------------
# Production replay (trimmed copy of scripts/eval_nba_official_pdf_oos.py, production injury estimator called directly)
# --------------------------------------------------------------------------------------------------------------------
def _n_ot_from_linescores(h: Any, a: Any) -> int | None:
    import re

    rx = re.compile(r"'value':\s*([0-9.]+)")
    hv, av = rx.findall(str(h)), rx.findall(str(a))
    if len(hv) >= 4 and len(hv) == len(av):
        return len(hv) - 4
    return None


def _iso(d: Any) -> str:
    return d.isoformat() if isinstance(d, date) else str(d)[:10]


def replay_season(season_yr: int, season_lbl: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One row per regular-season game: production fair spread / total at cutoff tip (preclose) and tip - 18 h (preopen)."""
    tbox = _fetch_parquet(f"sdv_team_box_{season_yr}", f"{SDV}/espn_nba_team_boxscores/team_box_{season_yr}.parquet")
    pbox = _fetch_parquet(f"sdv_player_box_{season_yr}", f"{SDV}/espn_nba_player_boxscores/player_box_{season_yr}.parquet")
    sched = _fetch_parquet(f"sdv_schedule_{season_yr}", f"{SDV}/espn_nba_schedules/nba_schedule_{season_yr}.parquet")
    gm_df = _fetch_parquet(f"games_{season_yr}", f"{BILLMILL}/stats/games/season={season_yr}/data.parquet")
    tsea = _fetch_parquet(f"team_seasons_{season_yr}", f"{BILLMILL}/stats/team_seasons/season={season_yr}/data.parquet")
    psea = _fetch_parquet(f"player_seasons_{season_yr}", f"{BILLMILL}/stats/player_seasons/season={season_yr}/data.parquet")
    inj_df = _fetch_parquet(f"injury_report_{season_yr}", f"{BILLMILL}/stats/injury_report/season={season_yr}/data.parquet")
    bet_df = _fetch_parquet(f"betting_lines_{season_yr}", f"{BILLMILL}/espn/betting_lines/season={season_yr}/data.parquet")

    tid2team = {str(r["team_id"]): normalize_team_name("NBA", str(r["full_name"])) for r in tsea.to_dicts() if r.get("full_name")}
    pid2name = {str(r["player_id"]): str(r["name"]) for r in psea.to_dicts() if r.get("name")}
    prov_rank = {"The Odds API consensus": 0, "ESPN BET": 1, "DraftKings": 2, "Draft Kings": 3}
    espn_close: dict[str, tuple[int, float | None, float | None]] = {}
    for r in bet_df.to_dicts():
        gid, rk = str(r["game_id"]), prov_rank.get(str(r.get("provider") or ""), 9)
        if gid not in espn_close or rk < espn_close[gid][0]:
            cs = float(r["close_spread"]) if r.get("close_spread") is not None else None
            ct = float(r["close_total"]) if r.get("close_total") is not None else None
            if cs is not None or ct is not None:
                espn_close[gid] = (rk, cs, ct)

    tip_by: dict[tuple[str, str, str], datetime] = {}
    n_ot_by: dict[tuple[str, str, str], int | None] = {}
    for r in sched.filter(pl.col("season_type") == 2).select(
        ["game_date", "home_display_name", "away_display_name", "game_date_time", "home_linescores", "away_linescores"]
    ).to_dicts():
        k = (_iso(r["game_date"]), normalize_team_name("NBA", str(r["home_display_name"] or "")), normalize_team_name("NBA", str(r["away_display_name"] or "")))
        if isinstance(r["game_date_time"], datetime):
            tip_by[k] = r["game_date_time"].astimezone(UTC)
        n_ot_by[k] = _n_ot_from_linescores(r.get("home_linescores"), r.get("away_linescores"))

    reg_tb = tbox.filter(pl.col("season_type") == 2)
    away_tb = {int(r["game_id"]): r for r in reg_tb.filter(pl.col("team_home_away") == "away").to_dicts()}
    sdv_games: dict[tuple[str, str, str], dict[str, Any]] = {}
    team_hist: dict[str, list[dict[str, Any]]] = defaultdict(list)
    season_results: list[dict[str, Any]] = []
    for hr in reg_tb.filter(pl.col("team_home_away") == "home").to_dicts():
        ar = away_tb.get(int(hr["game_id"]))
        if not ar:
            continue
        ht, at, gd = normalize_team_name("NBA", str(hr["team_display_name"])), normalize_team_name("NBA", str(ar["team_display_name"])), _iso(hr["game_date"])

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
        sdv_games[(gd, ht, at)] = {"hp": hp, "ap": ap, "tip": tip_by.get((gd, ht, at))}
        team_hist[ht].append({"date": gd, "pts": hp, "opts": ap, "pace": pace, "t3m": h3m, "t3a": h3a, "o3m": a3m, "o3a": a3a})
        team_hist[at].append({"date": gd, "pts": ap, "opts": hp, "pace": pace, "t3m": a3m, "t3a": a3a, "o3m": h3m, "o3a": h3a})
        season_results.append(
            {"game_date": gd, "home_team": ht, "away_team": at, "home_score": hp, "away_score": ap, "home_3pm": h3m,
             "home_3pa": h3a, "away_3pm": a3m, "away_3pa": a3a, "is_neutral": 0, "n_ot": n_ot_by.get((gd, ht, at))}
        )
    for gl in team_hist.values():
        gl.sort(key=lambda x: x["date"])

    reg_pb = pbox.filter((pl.col("season_type") == 2) & (pl.col("did_not_play") == False) & (pl.col("minutes").fill_null(0.0) > 0.0))
    pbox_by_date: dict[str, list[tuple[str, str, float, float, float, float, float]]] = defaultdict(list)
    for r in reg_pb.to_dicts():
        pk = _normalize_player_key(str(r["athlete_display_name"] or ""))
        tm = normalize_team_name("NBA", str(r["team_display_name"] or ""))
        if not pk or not tm:
            continue
        cols = {"pts": "points", "fgm": "field_goals_made", "fga": "field_goals_attempted", "ftm": "free_throws_made",
                "fta": "free_throws_attempted", "reb": "rebounds", "stl": "steals", "ast": "assists", "blk": "blocks",
                "pf": "fouls", "tov": "turnovers"}
        box = {k: float(r[c] or 0) for k, c in cols.items()}
        goff, gdef = _compute_nba_gmsc_off_def(**box)
        pbox_by_date[_iso(r["game_date"])].append((pk, tm, float(r["minutes"] or 0), box["pts"], _compute_nba_espn_gmsc(**box), goff, gdef))

    gid_info: dict[str, dict[str, Any]] = {}
    neutral: set[tuple[str, str, str]] = set()
    for g in gm_df.filter(pl.col("game_type") == "regular_season").to_dicts():
        gid = str(g["game_id"])
        k = (_iso(g["game_date"]), tid2team.get(str(g["home_team_id"]), ""), tid2team.get(str(g["away_team_id"]), ""))
        sg = sdv_games.get(k)
        if not sg or sg["tip"] is None:
            continue
        if bool(g.get("neutral_site") or False):
            neutral.add(k)
        ec = espn_close.get(gid)
        gid_info[gid] = {
            "game_id": gid, "season": season_lbl, "date": k[0], "tip": sg["tip"], "ht": k[1], "at": k[2],
            "is_neutral": k in neutral, "margin": sg["hp"] - sg["ap"], "total": sg["hp"] + sg["ap"],
            "espn_close_sp": ec[1] if ec else None, "espn_close_tot": ec[2] if ec else None,
        }
    for sr in season_results:
        if (sr["game_date"], sr["home_team"], sr["away_team"]) in neutral:
            sr["is_neutral"] = 1
    season_results.sort(key=lambda x: x["game_date"])

    # Latest official report version per (game, team): < tip (preclose) and <= tip - 18 h (preopen)
    by_rt: dict[str, dict[tuple[str, str], tuple[datetime, dict[str, tuple[str, str, str, str]]]]] = {"preclose": {}, "preopen": {}}
    for r in inj_df.to_dicts():
        gi = gid_info.get(str(r["game_id"]))
        rt = r["report_time"]
        if not gi or not isinstance(rt, datetime):
            continue
        rt_u = rt.astimezone(UTC) if rt.tzinfo else rt.replace(tzinfo=UTC)
        tm, pid = tid2team.get(str(r["team_id"]), ""), str(r["player_id"] or "")
        if rt_u >= gi["tip"] or not tm or not pid:
            continue
        rec = (tm, pid2name.get(pid, ""), str(r["status"] or "").strip(), f"{r.get('reason') or ''} {r.get('detail') or ''}".strip().lower())
        for trk, ok in (("preclose", True), ("preopen", rt_u <= gi["tip"] - timedelta(hours=PREOPEN_HOURS))):
            if not ok:
                continue
            key = (gi["game_id"], tm)
            prev = by_rt[trk].get(key)
            if prev is None or rt_u > prev[0]:
                by_rt[trk][key] = (rt_u, {pid: rec})
            elif rt_u == prev[0]:
                prev[1][pid] = rec
    inj: dict[str, dict[str, list[tuple[str, str, str, str]]]] = {"preclose": defaultdict(list), "preopen": defaultdict(list)}
    for trk in inj:
        for (gid, _tm), (_rt, pm) in by_rt[trk].items():
            inj[trk][gid].extend(pm.values())

    games_by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for gi in gid_info.values():
        games_by_date[gi["date"]].append(gi)
    p_acc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0])  # min, pts, gmsc, goff, gdef
    p_gp: dict[str, int] = defaultdict(int)
    p_dates: dict[str, set[str]] = defaultdict(set)
    p_team: dict[str, str] = {}
    t_prior: dict[str, list[dict[str, Any]]] = defaultdict(list)
    t_idx: dict[str, int] = defaultdict(int)
    res_ptr = 0
    prior_res: list[dict[str, Any]] = []
    pool_tot: dict[str, dict[str, float]] = {"preclose": {}, "preopen": {}}
    pool_def: dict[str, dict[str, float]] = {"preclose": {}, "preopen": {}}
    rows: list[dict[str, Any]] = []
    ot48_by_date: list[bool] = []

    for cur_date in sorted(set(games_by_date) | set(pbox_by_date)):
        while res_ptr < len(season_results) and season_results[res_ptr]["game_date"] < cur_date:
            prior_res.append(season_results[res_ptr])
            res_ptr += 1
        todays = games_by_date.get(cur_date, [])
        if todays:
            usage: dict[str, dict[str, Any]] = {}
            tgp: dict[str, float] = {}
            for pk, n in p_gp.items():
                if n <= 0:
                    continue
                a = p_acc[pk]
                o_p, d_p = max(a[3] / n, 0.0), max(a[4] / n, 0.0)
                usage[pk] = {"min": a[0] / n, "pts": a[1] / n, "gmsc": a[2] / n, "gp": float(n), "team": p_team[pk],
                             "off_share": (o_p / (o_p + d_p)) if (o_p + d_p) > 0 else None}
                tgp[p_team[pk]] = max(tgp.get(p_team[pk], 0.0), float(n))
            lg_gp = sorted(v["gp"] for v in usage.values())[int(0.90 * (len(usage) - 1))] if len(usage) >= 50 else None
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
                off_r = (1.0 - ESPN_FALLBACK_L10_WEIGHT) * off_r + ESPN_FALLBACK_L10_WEIGHT * 100.0 * (sum(x["pts"] for x in l10) / len(l10)) / pace
                def_r = (1.0 - ESPN_FALLBACK_L10_WEIGHT) * def_r + ESPN_FALLBACK_L10_WEIGHT * 100.0 * (sum(x["opts"] for x in l10) / len(l10)) / pace
                rest = max(0, min((cur_d - date.fromisoformat(gl[-1]["date"])).days - 1, 7))
                ts_list.append({"team": tm, "off_metric": round(off_r, 2), "def_metric": round(def_r, 2), "net_metric": round(off_r - def_r, 2),
                                "pace_or_tempo": round(pace, 2), "rest_days": rest, "_gp": float(n)})
            if ts_list:
                apply_nba_cloud_ridge(ts_list, prior_res)
                ot48_by_date.append(bool(nba_ot48_coverage(prior_res)["active"]))
            ts_map = {x["team"]: x for x in ts_list}
            lg_rtg = round(sum(x["off_metric"] for x in ts_list) / len(ts_list), 2) if ts_list else None
            lg_pace = round(sum(x["pace_or_tempo"] for x in ts_list) / len(ts_list), 2) if ts_list else None
            center = {t: compute_nba_league_avg_game_injury_from_rows([{"team_sum": v} for v in pool_tot[t].values()]) for t in pool_tot}
            phi = {t: ((1.0 - sum(pool_def[t].values()) / sum(pool_tot[t].values())) if sum(pool_tot[t].values()) > 0 else None) for t in pool_tot}
            pend_tot: dict[str, dict[str, float]] = {"preclose": {}, "preopen": {}}
            pend_def: dict[str, dict[str, float]] = {"preclose": {}, "preopen": {}}
            for gi in todays:
                ht, at = gi["ht"], gi["at"]
                hs, as_ = ts_map.get(ht), ts_map.get(at)
                l10 = {ht: {x["date"] for x in t_prior[ht][-10:]}, at: {x["date"] for x in t_prior[at][-10:]}}
                preds: dict[str, tuple[float, float]] = {}
                for trk in ("preclose", "preopen"):
                    vs: dict[str, list[tuple[float, float | None]]] = {ht: [], at: []}
                    for tm, pn, st, rsn in inj[trk].get(gi["game_id"], []):
                        if tm not in vs:
                            continue
                        pk = _normalize_player_key(pn)
                        ps = usage.get(pk)
                        l10_p = sum(1 for d_s in l10[tm] if d_s in p_dates.get(pk, set())) if ps else None
                        v = estimate_nba_injury_impact(
                            pn, st, usage, is_recent=True, short_comment=rsn, report_age_days=0.0, league_games_played=lg_gp,
                            team_games_played=tgp.get(tm), l10_played=l10_p, l10_games=len(l10[tm]) if ps else None, is_official_pdf=True,
                        )
                        if v > 0.0:
                            vs[tm].append((v, ps["off_share"] if ps else None))
                    known = [(v, sh) for v, sh in vs[ht] + vs[at] if sh is not None]
                    fb = (sum(v * sh for v, sh in known) / sum(v for v, _ in known)) if known else NBA_FALLBACK_OFF_SHARE
                    capped: dict[str, float] = {}
                    defs: dict[str, float] = {}
                    for tm in (ht, at):
                        raw = sum(v for v, _ in vs[tm])
                        capped[tm] = round(min(raw, MAX_NBA_INJURY_CAP), 2)
                        defs[tm] = (sum(v * (1.0 - (sh if sh is not None else fb)) for v, sh in vs[tm]) * capped[tm] / raw) if raw > 0 else 0.0
                        pend_tot[trk][tm] = min(raw, MAX_NBA_INJURY_CAP)
                        pend_def[trk][tm] = defs[tm]
                    if hs is not None and as_ is not None:
                        f = calculate_nba_fair_line(
                            hs, as_, home_injury_impact=capped[ht], away_injury_impact=capped[at], home_injury_def=defs[ht],
                            away_injury_def=defs[at], league_avg_rtg=lg_rtg, league_avg_pace=lg_pace, league_avg_game_injury=center[trk],
                            league_injury_off_share=phi[trk], is_neutral=gi["is_neutral"],
                        )
                        preds[trk] = (float(f.fair_home_spread), float(f.fair_total))
                if len(preds) == 2:
                    rows.append({
                        "season": season_lbl, "date": cur_date, "tip": gi["tip"], "ht": ht, "at": at, "margin": gi["margin"], "total": gi["total"],
                        "h_rest": hs["rest_days"], "a_rest": as_["rest_days"],
                        "prod_sp_pc": preds["preclose"][0], "prod_tot_pc": preds["preclose"][1],
                        "prod_sp_po": preds["preopen"][0], "prod_tot_po": preds["preopen"][1],
                        "espn_close_sp": gi["espn_close_sp"], "espn_close_tot": gi["espn_close_tot"],
                    })
            for trk, pt in pool_tot.items():
                pt.update(pend_tot[trk])
                pool_def[trk].update(pend_def[trk])
        for pk, tm, mn, pts, gmsc, goff, gdef in pbox_by_date.get(cur_date, []):
            a = p_acc[pk]
            a[0] += mn
            a[1] += pts
            a[2] += gmsc
            a[3] += goff
            a[4] += gdef
            p_gp[pk] += 1
            p_dates[pk].add(cur_date)
            p_team[pk] = tm
        for tm, gl in team_hist.items():
            i = t_idx[tm]
            while i < len(gl) and gl[i]["date"] <= cur_date:
                t_prior[tm].append(gl[i])
                i += 1
            t_idx[tm] = i

    meta = {
        "games_replayed": len(rows),
        "ot48_active_share_of_days": round(float(np.mean(ot48_by_date)), 4) if ot48_by_date else None,
        "n_ot_coverage_season": nba_ot48_coverage(season_results),
    }
    return rows, meta


# --------------------------------------------------------------------------------------------------------------------
# Gate mechanics
# --------------------------------------------------------------------------------------------------------------------
def attach_features(rows: list[dict[str, Any]], fat: dict[tuple[str, str], dict[str, Any]]) -> dict[str, int]:
    """Adds h_/a_ feature dicts at cutoff tip (pc), tip - 18 h (po) and tip - 24 h (s24). Counts leaks and misses."""
    stats = {"missing_team_game": 0, "leak_violations": 0, "b2b_home": 0, "b2b_away": 0}
    for r in rows:
        tip: datetime = r["tip"]
        for side, tm in (("h", r["ht"]), ("a", r["at"])):
            tg = fat.get((r["date"], tm))
            if tg is None:
                stats["missing_team_game"] += 1
                z = {k: 0.0 for k in FEATURES}
                r[f"{side}_pc"], r[f"{side}_po"], r[f"{side}_s24"] = z, dict(z), dict(z)
                continue
            for lbl, cut in (("pc", tip), ("po", tip - timedelta(hours=PREOPEN_HOURS)), ("s24", tip - timedelta(hours=SENSITIVITY_HOURS))):
                fx = fatigue_features(tg, cut)
                pe = tg.get("prev_end_est")
                if (fx["x_min"] != 0.0 or fx["x_ot"] != 0.0) and (pe is None or pe > cut):
                    stats["leak_violations"] += 1
                r[f"{side}_{lbl}"] = fx
            if (tg.get("gap_h") or 99.0) < B2B_MAX_GAP_H:
                stats[f"b2b_{'home' if side == 'h' else 'away'}"] += 1
    return stats


def design(r: dict[str, Any], market: str, lbl: str) -> np.ndarray:
    """Spread: home minus away (fatigue on the home side moves its spread); total: home plus away."""
    h, a = r[f"h_{lbl}"], r[f"a_{lbl}"]
    return np.array([h[k] - a[k] if market == "spread" else h[k] + a[k] for k in FEATURES], dtype=np.float64)


def fit_ols(rows: list[dict[str, Any]], market: str) -> np.ndarray:
    """OLS without intercept of (AN close - production fair) on the declared features, preclose."""
    pk, ck = ("prod_sp_pc", "c_sp") if market == "spread" else ("prod_tot_pc", "c_tot")
    xs = [design(r, market, "pc") for r in rows if r.get(ck) is not None]
    ys = [float(r[ck]) - float(r[pk]) for r in rows if r.get(ck) is not None]
    if not xs:
        return np.zeros(len(FEATURES))
    beta, *_ = np.linalg.lstsq(np.vstack(xs), np.asarray(ys), rcond=None)
    return beta


def cand_fair(r: dict[str, Any], market: str, lbl: str, beta: np.ndarray) -> float:
    base = r[("prod_sp_" if market == "spread" else "prod_tot_") + ("pc" if lbl == "pc" else "po")]
    return float(base) + float(design(r, market, lbl) @ beta)


def _boot_day(day_sum: dict[str, float], day_n: dict[str, float]) -> dict[str, Any]:
    ds = sorted(day_n)
    s = np.array([day_sum[d] for d in ds])
    n = np.array([day_n[d] for d in ds])
    if n.sum() == 0:
        return {"delta": None, "ci_95": None, "significant": False}
    idx = np.random.default_rng(SEED).integers(0, len(ds), size=(N_BOOT, len(ds)))
    bd = s[idx].sum(axis=1) / np.maximum(n[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    return {"delta": round(float(s.sum() / n.sum()), 5), "ci_95": [round(float(lo), 5), round(float(hi), 5)], "significant": bool(lo > 0 or hi < 0)}


def mae_block(rows: list[dict[str, Any]], market: str, beta: dict[str, np.ndarray], target: str) -> dict[str, Any]:
    """Paired candidate - production MAE (pc fairs). target 'close' (AN close) or 'final'."""
    ds: dict[str, float] = defaultdict(float)
    dn: dict[str, float] = defaultdict(float)
    ep: list[float] = []
    ec: list[float] = []
    for r in rows:
        if market == "spread":
            y = r.get("c_sp") if target == "close" else -float(r["margin"])
            base = r["prod_sp_pc"]
        else:
            y = r.get("c_tot") if target == "close" else float(r["total"])
            base = r["prod_tot_pc"]
        if y is None:
            continue
        c = cand_fair(r, market, "pc", beta[r["season"]])
        e_c, e_b = abs(c - float(y)), abs(float(base) - float(y))
        ds[r["date"]] += e_c - e_b
        dn[r["date"]] += 1.0
        ep.append(e_b)
        ec.append(e_c)
    out = _boot_day(ds, dn)
    out.update({"n": len(ep), "prod": round(float(np.mean(ep)), 4) if ep else None, "cand": round(float(np.mean(ec)), 4) if ec else None})
    return out


def _value_side_clv(r: dict[str, Any], market: str, fair: float) -> float | None:
    if market == "spread":
        op, cl = r.get("o_sp"), r.get("c_sp")
        if op is None or cl is None or (op * cl < 0.0 and abs(op - cl) >= SIGN_FLIP_MIN_MOVE):
            return None
        if abs(fair - op) < settings.nba_edge_threshold:
            return None
        if fair < op:  # home is better than the opener says
            _c, clv, _m = line_clv_symmetric(op, r.get("o_sp_h"), r.get("o_sp_a"), cl, r.get("c_sp_h"), r.get("c_sp_a"), "NBA", is_total=False)
        else:
            _c, clv, _m = line_clv_symmetric(-op, r.get("o_sp_a"), r.get("o_sp_h"), -cl, r.get("c_sp_a"), r.get("c_sp_h"), "NBA", is_total=False)
        return float(clv)
    op, cl = r.get("o_tot"), r.get("c_tot")
    if op is None or cl is None or abs(fair - op) < settings.nba_total_edge_threshold:
        return None
    over = fair > op
    so, oo = (r.get("o_ov"), r.get("o_un")) if over else (r.get("o_un"), r.get("o_ov"))
    sc, oc = (r.get("c_ov"), r.get("c_un")) if over else (r.get("c_un"), r.get("c_ov"))
    _c, clv, _m = line_clv_symmetric(op, so, oo, cl, sc, oc, "NBA", is_total=True, is_over=over)
    return float(clv)


def clv_block(rows: list[dict[str, Any]], market: str, beta: dict[str, np.ndarray], lbl: str = "po") -> dict[str, Any]:
    """CLV E-01 on the value side at the AN opener: candidate mean CLV - production mean CLV (each over its own bets)."""
    sc: dict[str, float] = defaultdict(float)
    nc: dict[str, float] = defaultdict(float)
    sb: dict[str, float] = defaultdict(float)
    nb: dict[str, float] = defaultdict(float)
    days: set[str] = set()
    for r in rows:
        days.add(r["date"])
        base = r["prod_sp_po" if market == "spread" else "prod_tot_po"]
        for fair, s_, n_ in ((cand_fair(r, market, lbl, beta[r["season"]]), sc, nc), (float(base), sb, nb)):
            v = _value_side_clv(r, market, fair)
            if v is not None:
                s_[r["date"]] += v
                n_[r["date"]] += 1.0
    ds = sorted(days)
    a_sc, a_nc = np.array([sc[d] for d in ds]), np.array([nc[d] for d in ds])
    a_sb, a_nb = np.array([sb[d] for d in ds]), np.array([nb[d] for d in ds])
    if not ds or a_nc.sum() == 0 or a_nb.sum() == 0:
        return {"n_bets_cand": int(a_nc.sum()), "n_bets_prod": int(a_nb.sum()), "delta": None, "ci_95": None, "significant": False}
    idx = np.random.default_rng(SEED).integers(0, len(ds), size=(N_BOOT, len(ds)))
    bd = a_sc[idx].sum(1) / np.maximum(a_nc[idx].sum(1), 1.0) - a_sb[idx].sum(1) / np.maximum(a_nb[idx].sum(1), 1.0)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    cm, bm = float(a_sc.sum() / a_nc.sum()), float(a_sb.sum() / a_nb.sum())
    return {"n_bets_cand": int(a_nc.sum()), "n_bets_prod": int(a_nb.sum()), "prod": round(bm, 4), "cand": round(cm, 4),
            "delta": round(cm - bm, 4), "ci_95": [round(float(lo), 4), round(float(hi), 4)], "significant": bool(lo > 0 or hi < 0)}


def gate_market(pooled: dict[str, Any], folds: dict[str, dict[str, Any]], fail: list[str]) -> tuple[str, list[str]]:
    notes: list[str] = []
    if fail:
        return "FAIL_PRECONDITIONS", fail
    main = pooled["mae_vs_close"]
    gain = bool(main["ci_95"] and main["ci_95"][1] < 0.0)
    if not gain:
        notes.append("MAE vs close: the pooled 95% CI does not sit entirely below zero")
    for s, f in folds.items():
        for m in ("mae_vs_close", "mae_vs_final"):
            if f[m]["ci_95"] and f[m]["ci_95"][0] > 0.0:
                notes.append(f"{s}: {m} significantly worse")
        if f["clv_e01"]["ci_95"] and f["clv_e01"]["ci_95"][1] < 0.0:
            notes.append(f"{s}: CLV E-01 significantly worse")
    if pooled["clv_e01"]["ci_95"] and pooled["clv_e01"]["ci_95"][1] < 0.0:
        notes.append("pooled CLV E-01 significantly worse")
    if not gain or len(notes) > 0:
        return "REJECTED", notes
    clv_sig_gain = bool(pooled["clv_e01"]["ci_95"] and pooled["clv_e01"]["ci_95"][0] > 0.0)
    if not clv_sig_gain:
        return "PASS_CLOSE_ONLY", ["fair moves toward the close; CLV E-01 not significant: no proven edge"]
    return "PASS", notes


# --------------------------------------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------------------------------------
def run(write: bool = True) -> dict[str, Any]:
    seasons = [lbl for _, lbl in SEASONS]
    fail: list[str] = []
    rows: list[dict[str, Any]] = []
    replay_meta: dict[str, Any] = {}
    feat_meta: dict[str, Any] = {}
    for yr, lbl in SEASONS:
        rs, meta = replay_season(yr, lbl)
        feat_meta[lbl] = attach_features(rs, _fatigue_index(yr))
        replay_meta[lbl] = meta
        rows.extend(rs)
    an, an_meta = _load_an({r["date"] for r in rows})
    for r in rows:
        g = an.get((r["date"], r["ht"], r["at"])) or {}
        for k in ("o_sp", "o_sp_h", "o_sp_a", "c_sp", "c_sp_h", "c_sp_a", "o_tot", "o_ov", "o_un", "c_tot", "c_ov", "c_un"):
            r[k] = g.get(k)

    # Preconditions
    if sum(m["leak_violations"] for m in feat_meta.values()):
        fail.append("fatigue features used a previous game that had not ended by the cutoff")
    zero = {s: np.zeros(len(FEATURES)) for s in seasons}
    if any(cand_fair(r, mk, "pc", zero[r["season"]]) != r["prod_sp_pc" if mk == "spread" else "prod_tot_pc"] for r in rows for mk in MARKETS):
        fail.append("candidate with zero coefficients does not reproduce production")
    for s in seasons[1:]:
        if not (replay_meta[s]["ot48_active_share_of_days"] or 0.0) > 0.5:
            fail.append(f"{s}: OT/48 not active on most days (production has it on)")

    by_s = {s: [r for r in rows if r["season"] == s] for s in seasons}
    out_markets: dict[str, Any] = {}
    for mk in MARKETS:
        ck = "c_sp" if mk == "spread" else "c_tot"
        betas: dict[str, np.ndarray] = {}
        folds: dict[str, dict[str, Any]] = {}
        mfail = list(fail)
        for i, s in enumerate(seasons[1:], start=1):
            train = [r for ss in seasons[:i] for r in by_s[ss]]
            betas[s] = fit_ols(train, mk)
        test = [r for s in seasons[1:] for r in by_s[s]]
        for s in seasons[1:]:
            tr = by_s[s]
            n_close = sum(1 for r in tr if r.get(ck) is not None)
            if n_close < MIN_TEST_GAMES_PER_FOLD:
                mfail.append(f"{s}: {n_close} test games with an AN close < {MIN_TEST_GAMES_PER_FOLD}")
            b2b = [r for r in tr if min(r["h_rest"], r["a_rest"]) == 0]
            folds[s] = {
                "coefficients": {k: round(float(v), 4) for k, v in zip(FEATURES, betas[s])},
                "train_seasons": seasons[: seasons.index(s)],
                "mae_vs_close": mae_block(tr, mk, betas, "close"),
                "mae_vs_final": mae_block(tr, mk, betas, "final"),
                "clv_e01": clv_block(tr, mk, betas, "po"),
                "b2b_games_mae_vs_close": mae_block(b2b, mk, betas, "close"),
            }
        pooled = {
            "mae_vs_close": mae_block(test, mk, betas, "close"),
            "mae_vs_final": mae_block(test, mk, betas, "final"),
            "clv_e01": clv_block(test, mk, betas, "po"),
            "clv_e01_features_tip_minus_24h_informational": clv_block(test, mk, betas, "s24"),
            "b2b_games_mae_vs_close": mae_block([r for r in test if min(r["h_rest"], r["a_rest"]) == 0], mk, betas, "close"),
        }
        if pooled["mae_vs_close"]["n"] < MIN_TEST_GAMES_POOLED:
            mfail.append(f"pooled test games with an AN close {pooled['mae_vs_close']['n']} < {MIN_TEST_GAMES_POOLED}")
        if min(pooled["clv_e01"]["n_bets_cand"], pooled["clv_e01"]["n_bets_prod"]) < MIN_CLV_BETS:
            mfail.append(f"CLV E-01 bets < {MIN_CLV_BETS}")
        decision, notes = gate_market(pooled, folds, mfail)
        out_markets[mk] = {"folds": folds, "pooled": pooled, "decision": decision, "notes": notes}

    out = {
        "gate_reference": "validation/nba_fatigue_fine_gate.md (pre-registered 2026-12-19, one attempt)",
        "baseline": {"spread": "PROD_NBA_SPREAD (B2B 1.5, travel 0.0)", "total": fl_mod.NBA_TOTAL_MODEL_VERSION},
        "production_constants": {"nba_b2b_penalty": settings.nba_b2b_penalty, "NBA_B2B_TRAVEL_PENALTY": fl_mod.NBA_B2B_TRAVEL_PENALTY,
                                 "NBA_B2B_HOME_TOTAL_PENALTY": fl_mod.NBA_B2B_HOME_TOTAL_PENALTY, "NBA_B2B_AWAY_TOTAL_PENALTY": fl_mod.NBA_B2B_AWAY_TOTAL_PENALTY,
                                 "nba_edge_threshold": settings.nba_edge_threshold, "nba_total_edge_threshold": settings.nba_total_edge_threshold},
        "features": list(FEATURES),
        "replay": replay_meta,
        "fatigue_data": feat_meta,
        "action_network": an_meta,
        "an_coverage_by_season": {s: {"spread_close": sum(1 for r in by_s[s] if r.get("c_sp") is not None),
                                      "spread_open_close": sum(1 for r in by_s[s] if r.get("c_sp") is not None and r.get("o_sp") is not None),
                                      "total_close": sum(1 for r in by_s[s] if r.get("c_tot") is not None),
                                      "games": len(by_s[s])} for s in seasons},
        "precondition_failures": fail,
        "markets": out_markets,
    }
    if write:
        OUT_JSON.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
        OUT_MD.write_text(render_report(out), encoding="utf-8")
    return out


PRODUCTION_TODO = (
    "Qué faltaría para producción: mover `fatigue_features` a un módulo de `engine/` que lean `evaluate_matchup` y "
    "`/api/signals/active` por igual; leer minutos de titulares y prórroga del box score ESPN del partido anterior en la sync; "
    "fijar los coeficientes del fold 2026-27 como constantes; prueba de paridad 1:1 harness ↔ producción; "
    "subir `NBA_TOTAL_MODEL_VERSION` si toca totales; medición forward; aprobación de Daniel antes de main."
)


def _fmt(b: dict[str, Any]) -> str:
    if b.get("delta") is None:
        return "n/d"
    star = "*" if b.get("significant") else ""
    return f"{b['delta']:+.3f} [{b['ci_95'][0]:+.3f}, {b['ci_95'][1]:+.3f}]{star}"


def render_report(out: dict[str, Any]) -> str:
    lines = ["# Fatiga fina NBA — resultado del gate", "",
             f"Pre-registro: {out['gate_reference']}. Baseline: spread `{out['baseline']['spread']}`, total `{out['baseline']['total']}`.", "",
             "Δ = candidato − producción. MAE: negativo es mejor. CLV E-01: positivo es mejor. `*` = IC95 sin cero (bootstrap por día ET, B = 4,000).", ""]
    for mk, m in out["markets"].items():
        lines += [f"## {'Spread' if mk == 'spread' else 'Totales'} — veredicto: **{m['decision']}**", "",
                  "| Fold | n | MAE vs cierre (prod → cand) | Δ MAE vs cierre | Δ MAE vs final | CLV E-01 (prod → cand, apuestas) | Δ CLV E-01 |",
                  "|---|---|---|---|---|---|---|"]
        for s, f in list(m["folds"].items()) + [("Agrupado", m["pooled"])]:
            c, cl = f["mae_vs_close"], f["clv_e01"]
            lines.append(
                f"| {s} | {c['n']} | {c['prod']} → {c['cand']} | {_fmt(c)} | {_fmt(f['mae_vs_final'])} | "
                f"{cl.get('prod')} → {cl.get('cand')} ({cl.get('n_bets_prod')} → {cl.get('n_bets_cand')}) | {_fmt(cl)} |"
            )
        lines += ["", "Coeficientes por fold: " + "; ".join(f"{s}: {f['coefficients']}" for s, f in m["folds"].items()),
                  f"Solo partidos con B2B, Δ MAE vs cierre agrupado: {_fmt(m['pooled']['b2b_games_mae_vs_close'])}",
                  f"Sensibilidad (no gate), CLV con fatiga a tip − 24 h: {_fmt(m['pooled']['clv_e01_features_tip_minus_24h_informational'])}"]
        if m["notes"]:
            lines += ["", "Notas: " + "; ".join(m["notes"])]
        if m["decision"] in ("PASS", "PASS_CLOSE_ONLY"):
            lines += ["", PRODUCTION_TODO]
        lines.append("")
    lines += ["## Datos", "", f"Fatiga: {json.dumps(out['fatigue_data'])}", f"Action Network: {json.dumps(out['an_coverage_by_season'])}",
              f"Replay: {json.dumps(out['replay'], default=str)}", f"Precondiciones fallidas: {out['precondition_failures'] or 'ninguna'}", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--no-write", action="store_true", help="print only, do not write the JSON / report files")
    args = ap.parse_args()
    o = run(write=not args.no_write)
    print(render_report(o))
