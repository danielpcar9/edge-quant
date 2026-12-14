"""
Zero-leakage nested walk-forward audit: split the NBA totals injury drag into offense vs defense.

Production full-game NBA totals subtract ONE centered drag (engine/fair_line.py:calculate_nba_fair_line):

    drag = clamp((h_inj + a_inj - center) * 0.40, -1.5, 4.5)

where h_inj / a_inj are the spread injury impacts (GameScore k = 0.14 x exposure, capped 5.0 per team) and center is
the dynamic `league_avg_game_injury`. Every injured player therefore LOWERS the total, although a defense-heavy
absence (rim protector, stopper) should raise what the opponent scores.

Candidate (pre-registered): each injured player's value v_i is split with his GameScore decomposition
(season averages before the game; fixed 25/75 offensive/defensive rebound split so local, replay and ESPN
`byathlete` production are identical):

    off = pts + 0.4 fgm - 0.7 fga - 0.4 (fta - ftm) + 0.7 ast - tov + 0.4 * 0.25 * reb
    def = stl + 0.7 blk + 0.4 * 0.75 * reb - 0.4 pf
    s_off = max(off, 0) / (max(off, 0) + max(def, 0))         (date's impact-weighted mean when undefined)

Team DEF = sum v_i (1 - s_i) rescaled so OFF + DEF = the production (capped, rounded) team impact, and

    drag = clamp(w_off * (TOT - center) + (w_def - w_off) * (DEF - center * (1 - phi)), -1.5, 4.5)

which equals w_off * (OFF - center * phi) + w_def * (DEF - center * (1 - phi)) and is bit-identical to production
at w_off = w_def = 0.40. phi = league offensive share of the current injury pool (every team's latest game sums,
updated after each date exactly like the replay's `last_team_inj_by_k`).

Control (no split): w_off = w_def = w re-tunes the single 0.40 weight; the split must beat it to ship.

Baseline = CURRENT production: exact replay (`scripts/eval_nba_large_edges_oos.py`, v3 injuries, parity 0.0) with
the cloud totals SOS blend already shipped (`scripts/eval_nba_totals_sos_oos.py` replay, production constants).
Per-player injury values are captured from the replay's own estimator (no reimplementation) and must sum to the
captured production team impacts (diff 0).

Nested walk-forward: select on 2024-25 -> test 2025-26; select on 2024-26 -> test 2026-27 (MAE vs closing total).
Metrics (paired, game-day block bootstrap B = 4,000, seed 7): total MAE vs close / final, over Brier / Log-Loss at
the close (production sigma/df/prior), totals CLV at the ESPN opener (|fair - open| >= nba_total_edge_threshold),
1H MAE vs the actual 1H total.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import scripts.eval_nba_large_edges_oos as le  # noqa: E402
import scripts.eval_nba_totals_sos_oos as sos  # noqa: E402
from config.settings import settings  # noqa: E402
from engine.fair_line import (  # noqa: E402
    MAX_NBA_INJURY_CAP,
    NBA_1H_TOTAL_SCALE,
    NBA_B2B_AWAY_TOTAL_PENALTY,
    NBA_B2B_HOME_TOTAL_PENALTY,
    NBA_INJURY_TOTAL_CAP,
    NBA_INJURY_TOTAL_NEG_CAP,
    NBA_INJURY_TOTAL_WEIGHT,
    NBA_PACE_LEAGUE_AVG,
    NBA_RATING_LEAGUE_AVG,
    NBA_TOTAL_DEF_SHRINKAGE,
    NBA_TOTAL_OFF_SHRINKAGE,
    NBA_TOTAL_PACE_SHRINKAGE,
)
from engine.fair_line import (  # noqa: E402
    NBA_INJURY_TOTAL_DEF_WEIGHT,
    NBA_INJURY_TOTAL_OFF_WEIGHT,
    nba_injury_total_drag,
)
from engine.probability import OPENING_PRIOR_WEIGHT_BY_SPORT, TOTAL_STD_BY_SPORT  # noqa: E402
from ingestors.injuries import NBA_FALLBACK_OFF_SHARE, _compute_nba_gmsc_off_def, _normalize_player_key  # noqa: E402
from ingestors.stats_nba import (  # noqa: E402
    NBA_CLOUD_TOTAL_RIDGE_ALPHA,
    NBA_CLOUD_TOTAL_RIDGE_HALF_LIFE_DAYS,
    NBA_CLOUD_TOTAL_RIDGE_RAMP_GAMES,
    NBA_CLOUD_TOTAL_RIDGE_WEIGHT,
    blend_nba_cloud_total_rating,
)
from scripts.eval_nba_injury_oos import SEASONS, _fetch_parquet  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nba_injury_split_oos_results.json"
PROD_K = 0.14
REB_OFF_SHARE = 0.25
W_OFF_GRID: tuple[float, ...] = (0.30, 0.40, 0.50, 0.60)
W_DEF_GRID: tuple[float, ...] = (0.40, 0.20, 0.0, -0.20, -0.40, -0.60)
W_CTL_GRID: tuple[float, ...] = (0.20, 0.30, 0.40, 0.50, 0.60)
FALLBACK_OFF_SHARE = NBA_FALLBACK_OFF_SHARE
INJURED_SLICE_MIN = 1.0


# ----------------------------------------------------------------------------------------------------------------------
# Pre-registered per-player offensive share
# ----------------------------------------------------------------------------------------------------------------------
# Optional hook (used by scripts/eval_nba_1h_scale_sigma_oos.py): called with the per-game rows once production
# parity is asserted; its return value replaces the audit output.
RAW_CENTER_BY_DATE: dict[str, float | None] = {}  # filled by _capture (unclamped replay center per date)
ROWS_HOOK: Any = None


def gmsc_off_def(avg: dict[str, float]) -> tuple[float, float]:
    """GameScore decomposition (ESPN-compatible, 0.40 * REB split 25/75 offense/defense)."""
    reb = float(avg["reb"])
    off = (
        float(avg["pts"])
        + 0.4 * float(avg["fgm"])
        - 0.7 * float(avg["fga"])
        - 0.4 * (float(avg["fta"]) - float(avg["ftm"]))
        + 0.7 * float(avg["ast"])
        - float(avg["tov"])
        + 0.4 * REB_OFF_SHARE * reb
    )
    dfn = float(avg["stl"]) + 0.7 * float(avg["blk"]) + 0.4 * (1.0 - REB_OFF_SHARE) * reb - 0.4 * float(avg["pf"])
    return off, dfn


def offensive_share(avg: dict[str, float] | None) -> float | None:
    if not avg:
        return None
    off, dfn = gmsc_off_def(avg)
    o, d = max(off, 0.0), max(dfn, 0.0)
    return o / (o + d) if o + d > 0.0 else None


def split_drag(tot: float, dfn: float, center: float | None, phi: float | None, w_off: float, w_def: float) -> float:
    """Split drag; tot = h_inj + a_inj (rounded, capped as production), dfn = defensive part of tot."""
    c = float(center) if center is not None else 0.0
    p = float(phi) if phi is not None else 1.0
    raw = (tot - c) * w_off
    if w_def != w_off:
        raw += (w_def - w_off) * (dfn - c * (1.0 - p))
    return max(NBA_INJURY_TOTAL_NEG_CAP, min(NBA_INJURY_TOTAL_CAP, raw))


# ----------------------------------------------------------------------------------------------------------------------
# Replay
# ----------------------------------------------------------------------------------------------------------------------
def _capture() -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    dict[str, list[tuple[bool, str, float]]],
    dict[str, tuple[str, str, str]],
    dict[str, list[tuple[str, str]]],
]:
    """Production replay + captured fair-line calls + per-player k=0.14 values per game (read from the replay's own
    estimator call frame, no reimplementation) + game teams + every game of each date (for the league pool)."""
    players: dict[str, list[tuple[bool, str, float]]] = defaultdict(list)
    game_info: dict[str, tuple[str, str, str]] = {}
    day_games: dict[str, list[tuple[str, str]]] = {}
    orig = le._estimate_impact_k

    def _wrap(*args: Any, **kw: Any) -> float:
        v = orig(*args, **kw)
        if kw.get("k_coeff") == PROD_K:
            f = sys._getframe(1).f_locals
            g = f["ginfo"]
            gid = str(g["game_id"])
            cd = str(f["cur_date"])
            players[gid].append((bool(f["is_home"]), str(f["_pname"]), float(v)))
            game_info[gid] = (cd, str(g["home_team"]), str(g["away_team"]))
            if cd not in day_games:
                day_games[cd] = [(str(x["home_team"]), str(x["away_team"])) for x in f["todays_games"]]
        return v

    # Raw (unclamped) league injury center exactly as the replay computes it (T2 audit): the replay calls
    # compute_nba_league_avg_game_injury_from_rows once per k in K_GRID order on every game date.
    orig_center = le.compute_nba_league_avg_game_injury_from_rows
    center_calls: dict[str, list[float | None]] = defaultdict(list)

    def _wrap_center(rows: list[Any]) -> float | None:
        cd = str(sys._getframe(1).f_locals["cur_date"])
        tot = sum(min(max(0.0, float(r["team_sum"] or 0.0)), MAX_NBA_INJURY_CAP) for r in rows) if rows else 0.0
        center_calls[cd].append(2.0 * tot / 30.0 if tot > 0.0 else None)
        return orig_center(rows)

    le._estimate_impact_k = _wrap  # type: ignore[assignment]
    le.compute_nba_league_avg_game_injury_from_rows = _wrap_center  # type: ignore[assignment]
    try:
        recs, calls, parity = sos._capture_production()
    finally:
        le._estimate_impact_k = orig  # type: ignore[assignment]
        le.compute_nba_league_avg_game_injury_from_rows = orig_center  # type: ignore[assignment]
    k_ix = le.K_GRID.index(PROD_K)
    RAW_CENTER_BY_DATE.clear()
    RAW_CENTER_BY_DATE.update({d: v[k_ix] for d, v in center_calls.items() if len(v) == len(le.K_GRID)})
    return recs, calls, parity, players, game_info, day_games


def _player_avgs_by_date() -> dict[str, dict[str, dict[str, float]]]:
    """Causal per-player season per-game averages (dates < D) keyed by date -> player key (same filters as replay)."""
    cols = {
        "points": "pts", "field_goals_made": "fgm", "field_goals_attempted": "fga", "free_throws_made": "ftm",
        "free_throws_attempted": "fta", "assists": "ast", "turnovers": "tov", "rebounds": "reb", "steals": "stl",
        "blocks": "blk", "fouls": "pf",
    }
    out: dict[str, dict[str, dict[str, float]]] = {}
    for season_yr, _lbl in SEASONS:
        pbox = _fetch_parquet(
            f"sdv_player_box_{season_yr}",
            f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_player_boxscores/player_box_{season_yr}.parquet",
        )
        reg = pbox.filter(
            (pl.col("season_type") == 2) & (pl.col("did_not_play") == False) & (pl.col("minutes").fill_null(0.0) > 0.0)  # noqa: E712
        )
        by_date: dict[str, list[tuple[str, dict[str, float]]]] = defaultdict(list)
        for r in reg.select(["game_date", "athlete_display_name", *cols.keys()]).to_dicts():
            gd = r["game_date"]
            gs = gd.isoformat() if isinstance(gd, date) else str(gd)[:10]
            pk = _normalize_player_key(str(r["athlete_display_name"] or ""))
            if pk:
                by_date[gs].append((pk, {v: float(r[k] or 0.0) for k, v in cols.items()}))
        sums: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        gp: dict[str, int] = defaultdict(int)
        for d in sorted(by_date):
            out[d] = {pk: {k: v / gp[pk] for k, v in s.items()} for pk, s in sums.items() if gp[pk] > 0}
            for pk, st in by_date[d]:
                for k, v in st.items():
                    sums[pk][k] += v
                gp[pk] += 1
    return out


def _strength(hs: dict[str, Any], as_: dict[str, Any], kw: dict[str, Any], ratings: tuple[float, float, float, float], lg_rtg: float) -> float:
    """Unrounded expected_home_pts + expected_away_pts - B2B drag of calculate_nba_fair_line (mirror)."""
    h_off, h_def, a_off, a_def = ratings
    lp = kw.get("league_avg_pace")
    l_pace = float(lp) if lp is not None else NBA_PACE_LEAGUE_AVG
    l_rtg = float(lg_rtg) if lg_rtg is not None else NBA_RATING_LEAGUE_AVG
    avg_pace = (float(hs.get("pace_or_tempo") or l_pace) + float(as_.get("pace_or_tempo") or l_pace)) / 2.0
    total_pace = NBA_TOTAL_PACE_SHRINKAGE * avg_pace + (1.0 - NBA_TOTAL_PACE_SHRINKAGE) * l_pace
    hca = 0.0 if kw.get("is_neutral") else settings.nba_home_court_advantage
    sh_h_off = l_rtg + NBA_TOTAL_OFF_SHRINKAGE * (h_off - l_rtg)
    sh_a_off = l_rtg + NBA_TOTAL_OFF_SHRINKAGE * (a_off - l_rtg)
    sh_h_def = l_rtg + NBA_TOTAL_DEF_SHRINKAGE * (h_def - l_rtg)
    sh_a_def = l_rtg + NBA_TOTAL_DEF_SHRINKAGE * (a_def - l_rtg)
    e_h = ((sh_h_off + sh_a_def) / 2.0) * (total_pace / 100.0) + (hca / 2.0)
    e_a = ((sh_a_off + sh_h_def) / 2.0) * (total_pace / 100.0) - (hca / 2.0)
    h_rest = int(hs.get("rest_days") if hs.get("rest_days") is not None else 1)
    a_rest = int(as_.get("rest_days") if as_.get("rest_days") is not None else 1)
    b2b = (NBA_B2B_HOME_TOTAL_PENALTY if h_rest == 0 else 0.0) + (NBA_B2B_AWAY_TOTAL_PENALTY if a_rest == 0 else 0.0)
    return e_h + e_a - b2b


def _team_def(entries: list[tuple[str, float]], avgs: dict[str, dict[str, float]], team_impact: float, fallback: float) -> tuple[float, float]:
    """(defensive part, offensive share used) of a team impact already capped/rounded as production."""
    vs = [(v, offensive_share(avgs.get(_normalize_player_key(pn)))) for pn, v in entries if v > 0.0]
    raw = sum(v for v, _ in vs)
    if raw <= 0.0 or team_impact <= 0.0:
        return 0.0, fallback
    d = sum(v * (1.0 - (s if s is not None else fallback)) for v, s in vs)
    return d * team_impact / raw, 1.0 - d / raw


def run_audit(write_json: bool = True) -> dict[str, Any]:
    recs, calls, prod_parity, players, game_info, day_games = _capture()
    by_date, h1_by_key, open_close = sos._replay_ratings()
    avgs = _player_avgs_by_date()

    # Current production ratings (cloud totals SOS shipped) per date
    sos_ratings: dict[str, tuple[dict[str, tuple[float, float]], float]] = {}
    for d, bd in by_date.items():
        rid = bd["ridge"][(NBA_CLOUD_TOTAL_RIDGE_ALPHA, NBA_CLOUD_TOTAL_RIDGE_HALF_LIFE_DAYS, True)]
        new: dict[str, tuple[float, float]] = {}
        for t, b in bd["base"].items():
            rr = rid.get(t)
            new[t] = (
                (b["off"], b["def"])
                if rr is None
                else (
                    blend_nba_cloud_total_rating(b["off"], rr[0], b["gp"], NBA_CLOUD_TOTAL_RIDGE_WEIGHT, NBA_CLOUD_TOTAL_RIDGE_RAMP_GAMES),
                    blend_nba_cloud_total_rating(b["def"], rr[1], b["gp"], NBA_CLOUD_TOTAL_RIDGE_WEIGHT, NBA_CLOUD_TOTAL_RIDGE_RAMP_GAMES),
                )
            )
        sos_ratings[d] = (new, round(sum(v[0] for v in new.values()) / len(new), 2))

    # Per-game split + causal league offensive share phi (latest team sums, committed after each date)
    gid_rec = {str(r["game_id"]): (r, c) for r, c in zip(recs, calls)}
    gids_by_date: dict[str, list[str]] = defaultdict(list)
    for gid, (d, _h, _a) in game_info.items():
        gids_by_date[d].append(gid)
    last_team: dict[str, tuple[float, float]] = {}
    phi_by_date: dict[str, float | None] = {}
    split_by_gid: dict[str, tuple[float, float, float, float]] = {}  # (h_def, a_def, h_inj, a_inj) as production
    team_sum_diff = 0.0
    shares_all: list[tuple[float, float]] = []
    for d in sorted(day_games):
        tot_pool = sum(v[0] for v in last_team.values())
        phi_by_date[d] = (1.0 - sum(v[1] for v in last_team.values()) / tot_pool) if tot_pool > 0 else None
        av = avgs.get(d, {})
        known = []
        for gid in gids_by_date.get(d, []):
            for _ih, pn, v in players[gid]:
                sh = offensive_share(av.get(_normalize_player_key(pn)))
                if v > 0.0 and sh is not None:
                    known.append((sh, v))
        shares_all.extend(known)
        fb = (sum(v * sh for sh, v in known) / sum(v for _, v in known)) if known else FALLBACK_OFF_SHARE
        pending: dict[str, tuple[float, float]] = {}
        for ht, at in day_games[d]:  # games with no captured injuries reset the team to 0 (as the replay does)
            pending[ht] = (0.0, 0.0)
            pending[at] = (0.0, 0.0)
        for gid in gids_by_date.get(d, []):
            _d, ht, at = game_info[gid]
            pl_ = players[gid]
            h_cap = min(sum(v for ih, _, v in pl_ if ih), MAX_NBA_INJURY_CAP)
            a_cap = min(sum(v for ih, _, v in pl_ if not ih), MAX_NBA_INJURY_CAP)
            h_i = round(min(max(0.0, h_cap), MAX_NBA_INJURY_CAP), 2)
            a_i = round(min(max(0.0, a_cap), MAX_NBA_INJURY_CAP), 2)
            h_d, _ = _team_def([(pn, v) for ih, pn, v in pl_ if ih], av, h_i, fb)
            a_d, _ = _team_def([(pn, v) for ih, pn, v in pl_ if not ih], av, a_i, fb)
            split_by_gid[gid] = (h_d, a_d, h_i, a_i)
            pending[ht] = (h_cap, h_d)
            pending[at] = (a_cap, a_d)
            if gid in gid_rec:
                kw = gid_rec[gid][1]["kw"]
                team_sum_diff = max(
                    team_sum_diff,
                    abs(h_cap - float(kw["home_injury_impact"])),
                    abs(a_cap - float(kw["away_injury_impact"])),
                )
        last_team.update(pending)
    assert team_sum_diff < 1e-9, team_sum_diff

    split_cfg = {f"split|w_off={wo:.2f}|w_def={wd:+.2f}": (wo, wd) for wo in W_OFF_GRID for wd in W_DEF_GRID}
    split_keys = list(split_cfg)
    ctl_cfg = {f"ctl|w={w:.2f}": (w, w) for w in W_CTL_GRID}

    rows: list[dict[str, Any]] = []
    parity_split = 0.0
    parity_sos = 0.0
    engine_diff = 0.0
    phi_none_rows = 0
    for gid, (r, c) in gid_rec.items():
        close = r["espn_close_total"] if r["espn_close_total"] is not None else r["an_close_total"]
        if close is None:
            continue
        hs, as_, kw = c["hs"], c["as"], c["kw"]
        new, lg = sos_ratings[r["date"]]
        ht, at = hs["team"], as_["team"]
        ratings = (*new[ht], *new[at])
        strength = _strength(hs, as_, kw, ratings, lg)
        h_d, a_d, h_i, a_i = split_by_gid.get(gid, (0.0, 0.0, 0.0, 0.0))
        center = kw.get("league_avg_game_injury")
        phi = phi_by_date.get(r["date"])
        base_tot = round(strength - split_drag(h_i + a_i, h_d + a_d, center, phi, NBA_INJURY_TOTAL_WEIGHT, NBA_INJURY_TOTAL_WEIGHT), 1)
        parity_sos = max(parity_sos, abs(base_tot - sos._mirror_total(hs, as_, kw, ratings, lg)))
        c_val = float(center) if center is not None else 0.0
        legacy = round(strength - max(NBA_INJURY_TOTAL_NEG_CAP, min(NBA_INJURY_TOTAL_CAP, (h_i + a_i - c_val) * NBA_INJURY_TOTAL_WEIGHT)), 1)
        parity_split = max(parity_split, abs(base_tot - legacy))
        oc = open_close.get(gid)
        row: dict[str, Any] = {
            "season": r["season"],
            "date": r["date"],
            "home_team": ht,
            "away_team": at,
            "close": float(close),
            "final": float(r["actual_total"]),
            "h1": h1_by_key.get((r["date"], ht, at)),
            "open": oc[0] if oc else None,
            "oc_close": oc[1] if oc else None,
            "inj_tot": h_i + a_i,
            "inj_def": h_d + a_d,
            "base": base_tot,
        }
        for k, (wo, wd) in {**split_cfg, **ctl_cfg}.items():
            row[k] = round(strength - split_drag(h_i + a_i, h_d + a_d, center, phi, wo, wd), 1)
        # Engine parity: production nba_injury_total_drag (pinned weights) and its legacy branch
        eng = split_drag(h_i + a_i, h_d + a_d, center, phi, NBA_INJURY_TOTAL_OFF_WEIGHT, NBA_INJURY_TOTAL_DEF_WEIGHT)
        if phi is not None:
            engine_diff = max(engine_diff, abs(nba_injury_total_drag(h_i + a_i, center, h_d + a_d, phi) - eng))
        else:
            # Empty causal pool in the replay (0 rows in practice); production's phi None = impact_def NULL -> legacy.
            phi_none_rows += 1
            engine_diff = max(engine_diff, abs(nba_injury_total_drag(h_i + a_i, center, h_d + a_d, None) - nba_injury_total_drag(h_i + a_i, center)))
        engine_diff = max(engine_diff, abs(round(strength - nba_injury_total_drag(h_i + a_i, center), 1) - base_tot))
        row["pinned"] = round(strength - eng, 1)
        # Raw per-game inputs for downstream audits (shrinkage / center cap); never written to the artifact
        row["_ctx"] = {
            "hs": hs, "as": as_, "kw": kw, "ratings": ratings, "lg": lg, "h_inj": h_i, "a_inj": a_i,
            "inj_def": h_d + a_d, "phi": phi, "raw_center": RAW_CENTER_BY_DATE.get(r["date"]),
        }
        rows.append(row)
    assert parity_sos == 0.0 and parity_split == 0.0, (parity_sos, parity_split)
    assert engine_diff < 1e-12, engine_diff
    probe = {"pts": 21.3, "fgm": 7.9, "fga": 16.2, "ftm": 3.4, "fta": 4.1, "reb": 9.7, "stl": 1.1, "ast": 4.4, "blk": 1.6, "pf": 2.3, "tov": 2.2}
    gmsc_diff = max(abs(a - b) for a, b in zip(gmsc_off_def(probe), _compute_nba_gmsc_off_def(**probe)))
    assert gmsc_diff < 1e-12, gmsc_diff
    if ROWS_HOOK is not None:
        # "pinned" = exact current production full-game fair total (SOS ratings + shipped off/def injury split)
        return ROWS_HOOK(rows)

    seasons = [lbl for _, lbl in SEASONS]
    by_season = {s: [x for x in rows if x["season"] == s] for s in seasons}

    def _mae(rs: list[dict[str, Any]], key: str) -> float:
        return float(np.mean([abs(x[key] - x["close"]) for x in rs]))

    def _select(train: list[dict[str, Any]], pool: list[str]) -> str:
        return min(pool, key=lambda k: (round(_mae(train, k), 6), k))

    folds = []
    for i, s in enumerate(seasons[1:], start=1):
        train = [x for ss in seasons[:i] for x in by_season[ss]]
        k_s = _select(train, split_keys)
        k_c = _select(train, list(ctl_cfg))
        for x in by_season[s]:
            x["nested_split"] = x[k_s]
            x["nested_ctl"] = x[k_c]
        folds.append(
            {
                "test_season": s,
                "selected_split": k_s,
                "selected_ctl": k_c,
                "train_mae_vs_close": {"base": round(_mae(train, "base"), 4), "split": round(_mae(train, k_s), 4), "ctl": round(_mae(train, k_c), 4)},
            }
        )
    test = [x for s in seasons[1:] for x in by_season[s]]
    injured = [x for x in test if x["inj_tot"] >= INJURED_SLICE_MIN]
    pooled = sos._paired_block(test, "nested_split", "base")
    ctl = sos._paired_block(test, "nested_ctl", "base")
    vs_ctl = sos._paired_block(test, "nested_split", "nested_ctl")
    per_season = {s: sos._paired_block(by_season[s], "nested_split", "base") for s in seasons[1:]}
    inj_slice = sos._paired_block(injured, "nested_split", "base")

    ship_candidates = [m for m in ("mae_vs_close", "mae_vs_final", "over_brier") if pooled[m]["ci_95"][1] < 0.0]
    clv = pooled["clv_at_open"]
    if clv.get("ci_95") and clv["ci_95"][0] > 0.0:
        ship_candidates.append("clv_at_open")
    worse = [m for m in ("mae_vs_close", "mae_vs_final", "over_brier", "over_log_loss", "mae_1h_vs_final_1h") if pooled[m]["ci_95"][0] > 0.0]
    if clv.get("ci_95") and clv["ci_95"][1] < 0.0:
        worse.append("clv_at_open")

    def _season_ok(m: str) -> bool:
        if m == "clv_at_open":
            return all(per_season[s]["clv_at_open"].get("delta_clv_pts", -1.0) >= 0.0 for s in seasons[1:])
        return all(per_season[s][m]["delta"] <= 0.0 for s in seasons[1:])

    def _beats_ctl(m: str) -> bool:
        if m == "clv_at_open":
            ci = vs_ctl["clv_at_open"].get("ci_95")
            return bool(ci and ci[0] > 0.0)
        return vs_ctl[m]["ci_95"][1] < 0.0

    passing = [m for m in ship_candidates if _season_ok(m) and _beats_ctl(m)]
    decision = "ship" if passing and not worse else "rejected"
    notes: list[str] = []
    if not ship_candidates:
        notes.append("no significant pooled nested gain on MAE close/final, over Brier or CLV")
    for m in ship_candidates:
        if not _season_ok(m):
            notes.append(f"{m}: not better in both test seasons")
        if not _beats_ctl(m):
            notes.append(f"{m}: the split does not significantly beat the single-weight (re-tuned 0.40) control")
    if worse:
        notes.append(f"significantly worse: {worse}")

    in_sample_best = _select(rows, split_keys)
    pinned_key = f"split|w_off={NBA_INJURY_TOTAL_OFF_WEIGHT:.2f}|w_def={NBA_INJURY_TOTAL_DEF_WEIGHT:+.2f}"
    pinned_test = sos._paired_block(test, "pinned", "base")
    s_arr = np.array([s for s, _ in shares_all])
    w_arr = np.array([v for _, v in shares_all])
    out: dict[str, Any] = {
        "description": (
            "Nested walk-forward OOS audit of splitting the NBA totals injury drag into offensive vs defensive "
            "GameScore parts (defensive absences may raise the total) vs the single centered 0.40 drag. "
            "Baseline = current production (exact replay incl. the cloud totals SOS)."
        ),
        "parity": {
            "production_replay": prod_parity,
            "team_injury_sum_max_diff": team_sum_diff,
            "split_at_production_weights_vs_legacy_drag_max_diff": parity_split,
            "baseline_vs_sos_production_mirror_max_diff": parity_sos,
        },
        "n_games": len(rows),
        "n_test_games": len(test),
        "player_offensive_share": {
            "impact_weighted_mean": round(float(np.average(s_arr, weights=w_arr)), 4),
            "p10_p50_p90": [round(float(v), 4) for v in np.percentile(s_arr, [10, 50, 90])],
            "n_injured_with_stats": len(shares_all),
        },
        "grid": {
            "w_off": list(W_OFF_GRID),
            "w_def": list(W_DEF_GRID),
            "control_single_weight": list(W_CTL_GRID),
            "reb_offensive_share": REB_OFF_SHARE,
            "selection": "min MAE vs closing total on training seasons (nested)",
            "note": "grid pre-registered before any OOS result; not widened after the Phase A in-sample diagnostic",
        },
        "production_constants_untouched": {
            "NBA_INJURY_TOTAL_WEIGHT": NBA_INJURY_TOTAL_WEIGHT,
            "NBA_INJURY_TOTAL_CAP": NBA_INJURY_TOTAL_CAP,
            "NBA_INJURY_TOTAL_NEG_CAP": NBA_INJURY_TOTAL_NEG_CAP,
            "NBA_1H_TOTAL_SCALE": NBA_1H_TOTAL_SCALE,
            "nba_total_edge_threshold": float(settings.nba_total_edge_threshold),
            "total_sigma": TOTAL_STD_BY_SPORT["NBA"],
            "prior_weight": OPENING_PRIOR_WEIGHT_BY_SPORT["NBA"],
        },
        "folds": folds,
        "nested_pooled_split_vs_production": pooled,
        "nested_pooled_control_vs_production": ctl,
        "nested_pooled_split_vs_control": vs_ctl,
        "per_test_season_split_vs_production": per_season,
        "injured_games_slice_split_vs_production": {"min_injury_total": INJURED_SLICE_MIN, **inj_slice},
        "in_sample_diagnostic": {
            "best_split": in_sample_best,
            "mae_vs_close": {"base": round(_mae(rows, "base"), 4), "best_split": round(_mae(rows, in_sample_best), 4)},
            "top5_split": [(k, round(_mae(rows, k), 4)) for k in sorted(split_keys, key=lambda k: _mae(rows, k))[:5]],
            "control": [(k, round(_mae(rows, k), 4)) for k in ctl_cfg],
        },
        "gate": {
            "rule": (
                "ship iff a pooled nested 95% CI < 0 on total MAE (close or final) or over Brier, or > 0 on CLV; nothing "
                "significantly worse; better in both test seasons on the ship metric; and the split significantly beats "
                "the single-weight control on that metric"
            ),
            "significant_gains": ship_candidates,
            "passing_metrics": passing,
            "significantly_worse": worse,
        },
        "decision": decision,
        "gate_notes": notes,
        "production_constants": {
            "NBA_INJURY_TOTAL_OFF_WEIGHT": NBA_INJURY_TOTAL_OFF_WEIGHT,
            "NBA_INJURY_TOTAL_DEF_WEIGHT": NBA_INJURY_TOTAL_DEF_WEIGHT,
            "legacy_fallback_NBA_INJURY_TOTAL_WEIGHT": NBA_INJURY_TOTAL_WEIGHT,
            "NBA_FALLBACK_OFF_SHARE": NBA_FALLBACK_OFF_SHARE,
            "selected_config_all_seasons": in_sample_best,
            "matches_selected_config": pinned_key == in_sample_best,
            "engine_parity_max_diff": engine_diff,
            "gmsc_off_def_engine_parity_max_diff": gmsc_diff,
            "phi_none_rows": {
                "n": phi_none_rows,
                "note": (
                    "replay rows with an empty causal injury pool (phi None); the OOS would use phi = 1.0 there as "
                    "pre-registered (0 rows, so no OOS effect), while production treats a None phi -- any impact_def "
                    "NULL row on any team -- as the legacy single drag"
                ),
            },
            "note": (
                "pinned = the nested selection rule (min MAE vs close) applied to all seasons 2024-27; it is also the "
                "2026-27 fold pick (2025-26 fold picked w_def = -0.60). w_off = 0.60 sits at the edge of the "
                "pre-registered grid; re-run this script before changing either weight"
            ),
            "pinned_config_on_test_seasons_not_nested": pinned_test,
        },
    }
    if write_json:
        OUT_JSON.write_text(json.dumps(out, indent=2, default=str) + "\n")
    return out


def _print(out: dict[str, Any]) -> None:
    print(json.dumps(out["parity"], default=str), out["player_offensive_share"])
    for f in out["folds"]:
        print(f)
    for name in ("nested_pooled_split_vs_production", "nested_pooled_control_vs_production", "nested_pooled_split_vs_control", "injured_games_slice_split_vs_production"):
        p = out[name]
        print(name, "n", p["n"])
        for m in ("mae_vs_close", "mae_vs_final", "over_brier", "over_log_loss", "mae_1h_vs_final_1h"):
            print(f"  {m}: {p[m]['delta']:+.5f} {p[m]['ci_95']}{' *' if p[m]['significant'] else ''}")
        print("  clv:", p["clv_at_open"])
    for s, ps in out["per_test_season_split_vs_production"].items():
        print(s, ps["n"], "close", ps["mae_vs_close"]["delta"], "final", ps["mae_vs_final"]["delta"], "brier", ps["over_brier"]["delta"], "clv", ps["clv_at_open"].get("delta_clv_pts"))
    print("in-sample", out["in_sample_diagnostic"])
    print("GATE", out["gate"]["significant_gains"], out["gate"]["passing_metrics"], out["gate"]["significantly_worse"], "->", out["decision"], out["gate_notes"])


if __name__ == "__main__":
    _print(run_audit(write_json=True))
