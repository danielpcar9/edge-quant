"""
Zero-leakage nested walk-forward audit: strength-of-schedule (SOS) adjustment for cloud NBA totals.

Production (Render) cannot reach stats.nba.com, so cloud NBA `off_metric` / `def_metric` (which drive full-game totals
and, via NBA_1H_TOTAL_SCALE, 1H totals) are plain ESPN `byteam` season averages (3PT luck 0.60, L10 blend 0.25) with
NO opponent adjustment; `apply_nba_cloud_ridge` only re-weights `net_metric` (spreads/ML).

Candidate (`engine/ridge_ratings.py:build_nba_off_def_design` / `fit_nba_off_def_design`, the exact code production
runs via `solve_nba_espn_results_off_def`): an opponent-adjusted weighted ridge on exactly the fields production
persists in `nba_game_results` (final scores, 3PM/3PA, neutral flag, date) plus the byteam team pace, one row per
(game, offense):

    y = 100 * (pts - 0.60 * 3 * (3PM - lg3p * 3PA)) / poss = mu + off[o] + def[d] + h * (+1/2 home, -1/2 away)

(h = 0 at neutral sites, poss = mean byteam pace of both teams, recency applied once: exponential half-life in days
or the production step weight). Ratings at a neutral venue (mu + off, mu + def, points per 100) are blended into
`off_metric` / `def_metric` only:  x = base + rho * w * (ridge - base),  rho = min(1, gp / ramp).
`lg_rtg` is recomputed as the mean of the new off_metric (as production does); everything else (shrinkage
0.85/0.88/1.00, centered injury drag, B2B, NBA_1H_TOTAL_SCALE, net_metric/spreads, thresholds, guards, prior/sigma)
is untouched.

Control (no SOS): the same ridge without the opponent term (two separate fits: offense-only and defense-only),
i.e. a recency-weighted / shrunk average. SOS must beat this control to ship (otherwise the gain is recency, not SOS).

Baseline = exact production replay (`scripts/eval_nba_large_edges_oos.py:_collect_causal_dataset`, v3 injuries);
the production fair-line call per game is captured and the replayed byteam ratings must match it exactly (diff 0).

Nested walk-forward: select on 2024-25 -> test 2025-26; select on 2024-26 -> test 2026-27 (MAE vs closing total).
Metrics (paired, game-day block bootstrap B = 4,000, seed 7): total MAE vs close / final, over Brier / Log-Loss at the
close (production Student-t sigma/df, 0.65 prior anchored at the live line), totals CLV at the ESPN opener
(|fair - open| >= nba_total_edge_threshold), 1H total MAE vs the actual 1H total (sdv linescores).

Data: sportsdataverse ESPN team box / schedules (CC-BY-4.0) + basketball-data.billmill.org ESPN betting lines/games.
"""

from __future__ import annotations

import json
import math
import re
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
    calculate_nba_fair_line,
)
from engine.probability import (  # noqa: E402
    OPENING_PRIOR_WEIGHT_BY_SPORT,
    STUDENT_T_DF_BY_SPORT,
    TOTAL_STD_BY_SPORT,
    _student_t_cdf_exact,
    simulate_total_probability,
)
from engine.ridge_ratings import build_nba_off_def_design, fit_nba_off_def_design  # noqa: E402
from ingestors.stats_nba import (  # noqa: E402
    ESPN_FALLBACK_L10_WEIGHT,
    NBA_CLOUD_TOTAL_RIDGE_ALPHA,
    NBA_CLOUD_TOTAL_RIDGE_HALF_LIFE_DAYS,
    NBA_CLOUD_TOTAL_RIDGE_RAMP_GAMES,
    NBA_CLOUD_TOTAL_RIDGE_WEIGHT,
    blend_nba_cloud_total_rating,
)
from ingestors.team_names import normalize_team_name  # noqa: E402
from scripts.eval_nba_injury_oos import SEASONS, _fetch_parquet  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nba_totals_sos_oos_results.json"
PROD_TOTAL_SHRINK: tuple[float, float, float] = (0.85, 0.88, 1.00)
PROD_K = 0.14
LUCK_W = 0.60
N_BOOT = 4000
SEED = 7

ALPHA_GRID: tuple[float, ...] = (5.0, 10.0, 20.0, 40.0)
HL_GRID: tuple[float | None, ...] = (None, 60.0, 90.0)  # None = production step weight (2x on the last 45%)
W_GRID: tuple[float, ...] = (0.25, 0.50, 0.75, 1.00)
RAMP_GRID: tuple[float | None, ...] = (None, 10.0, 20.0, 30.0)  # None = full weight from the first fit
# Edge-of-grid extension (pre-registered 2026-12-10, `--extended`): production picked alpha = 5 (lowest), w = 1.0
# (highest) and ramp = 10 (shortest). Adds alpha {1, 2, 3} and ramp 5 (ramp 0 = `None`, already in the grid; w > 1.0
# would extrapolate past the ridge). Baseline = the CURRENT production SOS config, not the pre-SOS byteam replay.
EXT_ALPHA_GRID: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 40.0)
EXT_RAMP_GRID: tuple[float | None, ...] = (None, 5.0, 10.0, 20.0, 30.0)
EXT_OUT_JSON = _ROOT / "validation" / "nba_totals_sos_grid_ext_oos_results.json"
# Optional hook (used by scripts/eval_fair_expansion_oos.py): called with (rows, production_config_key) right after
# the per-game rows are built; its return value replaces the audit output.
ROWS_HOOK: Any = None
PROV_RANK = {"The Odds API consensus": 0, "ESPN BET": 1, "DraftKings": 2, "Draft Kings": 3}
_VAL_RE = re.compile(r"'value':\s*([0-9.]+)")

def _cfg_key(arm: str, alpha: float, hl: float | None, w: float, ramp: float | None) -> str:
    return (
        f"{arm}|a={alpha:g}|hl={'step' if hl is None else f'{hl:g}d'}|w={w:.2f}"
        f"|ramp={'none' if ramp is None else f'{ramp:g}gp'}"
    )


# ----------------------------------------------------------------------------------------------------------------------
# Production replay
# ----------------------------------------------------------------------------------------------------------------------
def _capture_production() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run the parity-checked production replay and capture the k=0.14 fair-line call of every record."""
    # Read the live production shrink at call time (0.85/0.88 until T1, 1.00/1.00 after): the replay's parity
    # assert vs calculate_nba_fair_line must always check the shipped engine, never a frozen tuple.
    le.CURR_SHRINK = (NBA_TOTAL_OFF_SHRINKAGE, NBA_TOTAL_DEF_SHRINKAGE, NBA_TOTAL_PACE_SHRINKAGE)
    if le.CURR_SHRINK not in le.TOT_SHRINK_GRID:
        le.TOT_SHRINK_GRID = [*le.TOT_SHRINK_GRID, le.CURR_SHRINK]
    calls: list[dict[str, Any]] = []
    orig = le.calculate_nba_fair_line

    def _wrap(hs: dict[str, Any], as_: dict[str, Any], **kw: Any) -> Any:
        calls.append({"hs": dict(hs), "as": dict(as_), "kw": dict(kw)})
        return orig(hs, as_, **kw)

    le.calculate_nba_fair_line = _wrap  # type: ignore[assignment]
    try:
        recs, parity = le._collect_causal_dataset()
    finally:
        le.calculate_nba_fair_line = orig  # type: ignore[assignment]
    per = 1 + len(le.K_GRID)
    k_off = 1 + le.K_GRID.index(PROD_K)
    assert len(calls) == per * len(recs), (len(calls), len(recs))
    out = []
    for i, r in enumerate(recs):
        c = calls[i * per + k_off]
        fl = orig(c["hs"], c["as"], **c["kw"])
        assert abs(float(fl.fair_total) - float(r["tot_by_k"][PROD_K])) < 1e-9
        out.append(c)
    return recs, out, parity


def _base_team_stats(gl: list[dict[str, Any]], lg_3p: float | None) -> dict[str, float] | None:
    """Exact mirror of the production cloud ESPN byteam fallback (rounded like production)."""
    if len(gl) < 10:
        return None
    n = len(gl)
    pace = sum(x["pace"] for x in gl) / n
    off_r = 100.0 * (sum(x["pts"] for x in gl) / n) / pace
    def_r = 100.0 * (sum(x["opts"] for x in gl) / n) / pace
    if lg_3p is not None:
        t3m = sum(x["t3m"] for x in gl) / n
        t3a = sum(x["t3a"] for x in gl) / n
        o3m = sum(x["o3m"] for x in gl) / n
        o3a = sum(x["o3a"] for x in gl) / n
        off_r -= LUCK_W * 3.0 * (t3m - lg_3p * t3a) * (100.0 / pace)
        def_r -= LUCK_W * 3.0 * (o3m - lg_3p * o3a) * (100.0 / pace)
    l10 = gl[-10:]
    r_off = 100.0 * (sum(x["pts"] for x in l10) / len(l10)) / pace
    r_def = 100.0 * (sum(x["opts"] for x in l10) / len(l10)) / pace
    w = ESPN_FALLBACK_L10_WEIGHT
    off_r = (1.0 - w) * off_r + w * r_off
    def_r = (1.0 - w) * def_r + w * r_def
    return {"off": round(off_r, 2), "def": round(def_r, 2), "pace": round(pace, 2), "gp": float(n)}


def _replay_ratings() -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str, str], float], dict[str, tuple[float, float]]]:
    """Causal per-date team ratings: byteam base + ridge (off, def) for every (alpha, hl, sos).

    Returns (by_date, actual 1H totals by (date, home, away), ESPN opener/close totals by billmill game_id).
    """
    by_date_out: dict[str, dict[str, Any]] = {}
    h1_by_key: dict[tuple[str, str, str], float] = {}
    open_close: dict[str, tuple[float, float]] = {}
    for season_yr, _season_label in SEASONS:
        tbox = _fetch_parquet(
            f"sdv_team_box_{season_yr}",
            f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_team_boxscores/team_box_{season_yr}.parquet",
        )
        sched = _fetch_parquet(
            f"sdv_schedule_{season_yr}",
            f"https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_schedules/nba_schedule_{season_yr}.parquet",
        )
        games_df = _fetch_parquet(
            f"games_{season_yr}",
            f"https://basketball-data.billmill.org/nba/stats/games/season={season_yr}/data.parquet",
        )
        tsea = _fetch_parquet(
            f"team_seasons_{season_yr}",
            f"https://basketball-data.billmill.org/nba/stats/team_seasons/season={season_yr}/data.parquet",
        )
        bet_df = _fetch_parquet(
            f"betting_lines_{season_yr}",
            f"https://basketball-data.billmill.org/nba/espn/betting_lines/season={season_yr}/data.parquet",
        )
        best: dict[str, tuple[int, float, float]] = {}
        for r in bet_df.to_dicts():
            if r.get("open_total") is None or r.get("close_total") is None:
                continue
            gid = str(r["game_id"])
            rk = PROV_RANK.get(str(r.get("provider") or ""), 9)
            if gid not in best or rk < best[gid][0]:
                best[gid] = (rk, float(r["open_total"]), float(r["close_total"]))
        open_close.update({g: (v[1], v[2]) for g, v in best.items()})

        h1_by_espn: dict[int, float] = {}
        n_ot_by_espn: dict[int, int] = {}  # overtime periods from ESPN linescores (T3 audit; unused by the ridge)
        for r in sched.filter((pl.col("season_type") == 2) & pl.col("home_linescores").is_not_null()).select(
            ["game_id", "home_linescores", "away_linescores"]
        ).to_dicts():
            hv = [float(x) for x in _VAL_RE.findall(str(r["home_linescores"]))]
            av = [float(x) for x in _VAL_RE.findall(str(r["away_linescores"]))]
            if len(hv) >= 2 and len(av) >= 2:
                h1_by_espn[int(r["game_id"])] = hv[0] + hv[1] + av[0] + av[1]
            if len(hv) >= 4 and len(hv) == len(av):
                n_ot_by_espn[int(r["game_id"])] = len(hv) - 4

        tid_to_team = {
            str(t): normalize_team_name("NBA", str(fn))
            for t, fn in zip(tsea["team_id"].to_list(), tsea["full_name"].to_list())
            if fn
        }
        neutral_by_key: dict[tuple[str, str, str], bool] = {}
        for g in games_df.filter(pl.col("game_type") == "regular_season").to_dicts():
            gd = g["game_date"]
            gs = gd.isoformat() if isinstance(gd, date) else str(gd)[:10]
            key = (gs, tid_to_team.get(str(g["home_team_id"]), ""), tid_to_team.get(str(g["away_team_id"]), ""))
            neutral_by_key[key] = bool(g.get("neutral_site") or False)

        reg = tbox.filter(pl.col("season_type") == 2)
        away_map = {int(r["game_id"]): r for r in reg.filter(pl.col("team_home_away") == "away").to_dicts()}
        games: list[dict[str, Any]] = []
        for hr in reg.filter(pl.col("team_home_away") == "home").to_dicts():
            ar = away_map.get(int(hr["game_id"]))
            if not ar:
                continue
            ht = normalize_team_name("NBA", str(hr["team_display_name"]))
            at = normalize_team_name("NBA", str(ar["team_display_name"]))
            if not ht or not at:
                continue
            gd = hr["game_date"]
            gs = gd.isoformat() if isinstance(gd, date) else str(gd)[:10]

            def _f(row: dict[str, Any], k: str) -> float:
                return float(row[k] or 0.0)

            pace = (
                (_f(hr, "field_goals_attempted") - _f(hr, "offensive_rebounds") + _f(hr, "turnovers") + 0.44 * _f(hr, "free_throws_attempted"))
                + (_f(ar, "field_goals_attempted") - _f(ar, "offensive_rebounds") + _f(ar, "turnovers") + 0.44 * _f(ar, "free_throws_attempted"))
            ) / 2.0
            if pace < 70.0:
                continue
            if int(hr["game_id"]) in h1_by_espn:
                h1_by_key[(gs, ht, at)] = h1_by_espn[int(hr["game_id"])]
            games.append(
                {
                    "game_date": gs,
                    "home_team": ht,
                    "away_team": at,
                    "home_score": _f(hr, "team_score"),
                    "away_score": _f(ar, "team_score"),
                    "home_3pm": _f(hr, "three_point_field_goals_made"),
                    "home_3pa": _f(hr, "three_point_field_goals_attempted"),
                    "away_3pm": _f(ar, "three_point_field_goals_made"),
                    "away_3pa": _f(ar, "three_point_field_goals_attempted"),
                    "is_neutral": neutral_by_key.get((gs, ht, at), False),
                    "pace": pace,
                    "n_ot": n_ot_by_espn.get(int(hr["game_id"])),
                }
            )
        games.sort(key=lambda g: g["game_date"])
        by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for g in games:
            by_date[g["game_date"]].append(g)
        hist: dict[str, list[dict[str, Any]]] = defaultdict(list)
        prior: list[dict[str, Any]] = []
        for cur in sorted(by_date):
            t3m = sum(x["t3m"] for gl in hist.values() for x in gl)
            t3a = sum(x["t3a"] for gl in hist.values() for x in gl)
            lg_3p = max(0.30, min(0.42, t3m / t3a)) if t3a > 100.0 else None
            base = {tm: st for tm, gl in hist.items() if (st := _base_team_stats(gl, lg_3p)) is not None}
            if base:
                des = build_nba_off_def_design(prior, {tm: v["pace"] for tm, v in base.items()}, LUCK_W)
                ridges = {
                    (a, hl, sos): fit_nba_off_def_design(des, alpha=a, half_life_days=hl, opponent_adjusted=sos)
                    for a in ALPHA_GRID
                    for hl in HL_GRID
                    for sos in (True, False)
                }
                by_date_out[cur] = {"base": base, "ridge": ridges}
            for g in by_date[cur]:
                hist[g["home_team"]].append(
                    {"pts": g["home_score"], "opts": g["away_score"], "pace": g["pace"], "t3m": g["home_3pm"], "t3a": g["home_3pa"], "o3m": g["away_3pm"], "o3a": g["away_3pa"]}
                )
                hist[g["away_team"]].append(
                    {"pts": g["away_score"], "opts": g["home_score"], "pace": g["pace"], "t3m": g["away_3pm"], "t3a": g["away_3pa"], "o3m": g["home_3pm"], "o3a": g["home_3pa"]}
                )
                prior.append(g)
    return by_date_out, h1_by_key, open_close


def _mirror_total(hs: dict[str, Any], as_: dict[str, Any], kw: dict[str, Any], ratings: tuple[float, float, float, float], lg_rtg: float) -> float:
    """Exact mirror of calculate_nba_fair_line's fair_total with (h_off, h_def, a_off, a_def) and lg_rtg swapped."""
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
    h_i = round(min(max(0.0, float(kw.get("home_injury_impact") or 0.0)), MAX_NBA_INJURY_CAP), 2)
    a_i = round(min(max(0.0, float(kw.get("away_injury_impact") or 0.0)), MAX_NBA_INJURY_CAP), 2)
    c = kw.get("league_avg_game_injury")
    center = float(c) if c is not None else 0.0
    inj = max(NBA_INJURY_TOTAL_NEG_CAP, min(NBA_INJURY_TOTAL_CAP, (h_i + a_i - center) * NBA_INJURY_TOTAL_WEIGHT))
    return round(e_h + e_a - b2b - inj, 1)


# ----------------------------------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------------------------------
def _p_over(fair: float, line: float) -> float | None:
    """No-push over probability at `line` exactly as production prices totals (Student-t, prior anchored at the line)."""
    sigma = TOTAL_STD_BY_SPORT["NBA"]
    df = STUDENT_T_DF_BY_SPORT["NBA"]
    pw = OPENING_PRIOR_WEIGHT_BY_SPORT["NBA"]
    eff = (1.0 - pw) * float(fair) + pw * float(line)
    scale = sigma * math.sqrt((df - 2.0) / df)
    mkt = round(float(line), 6)
    p_win = 1.0 - _student_t_cdf_exact((math.floor(mkt) + 0.5 - eff) / scale, df)
    p_loss = _student_t_cdf_exact((math.ceil(mkt) - 0.5 - eff) / scale, df)
    den = p_win + p_loss
    return p_win / den if den > 0 else None


def _block_ci(blocks: list[str], diffs: np.ndarray) -> tuple[float, float, float]:
    delta = float(np.mean(diffs)) if len(diffs) else 0.0
    if not len(diffs):
        return 0.0, 0.0, 0.0
    by: dict[str, list[int]] = defaultdict(list)
    for i, b in enumerate(blocks):
        by[b].append(i)
    keys = sorted(by)
    sums = np.array([float(np.sum(diffs[by[k]])) for k in keys])
    cnts = np.array([len(by[k]) for k in keys], dtype=np.float64)
    rng = np.random.default_rng(SEED)
    ix = rng.integers(0, len(keys), size=(N_BOOT, len(keys)))
    boots = sums[ix].sum(axis=1) / cnts[ix].sum(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(delta, 5), round(float(lo), 5), round(float(hi), 5)


def _clv_bets(rows: list[dict[str, Any]], key: str) -> list[tuple[str, float, float]]:
    """(date, clv_pts, clv_hit) for every bet |fair - open| >= threshold on the ESPN-opener subset."""
    thr = float(settings.nba_total_edge_threshold)
    out = []
    for r in rows:
        if r["open"] is None:
            continue
        diff = r[key] - r["open"]
        if abs(diff) < thr:
            continue
        sign = 1.0 if diff > 0 else -1.0
        clv = sign * (r["oc_close"] - r["open"])
        out.append((r["date"], clv, 1.0 if clv > 0 else 0.0))
    return out


def _clv_delta_ci(rows: list[dict[str, Any]], key_c: str, key_b: str) -> dict[str, Any]:
    """Difference of per-bet mean CLV (cand - base), game-day block bootstrap over the opener subset."""
    sub = [r for r in rows if r["open"] is not None]
    days = sorted({r["date"] for r in sub})
    pos = {d: i for i, d in enumerate(days)}
    nd = len(days)

    def _agg(key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = np.zeros(nd)
        hits = np.zeros(nd)
        c = np.zeros(nd)
        for d, v, h in _clv_bets(sub, key):
            s[pos[d]] += v
            hits[pos[d]] += h
            c[pos[d]] += 1.0
        return s, hits, c

    s_c, h_c, n_c = _agg(key_c)
    s_b, h_b, n_b = _agg(key_b)
    if n_c.sum() == 0 or n_b.sum() == 0:
        return {"n_bets_cand": int(n_c.sum()), "n_bets_base": int(n_b.sum())}
    rng = np.random.default_rng(SEED)
    ix = rng.integers(0, nd, size=(N_BOOT, nd))
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = s_c[ix].sum(1) / n_c[ix].sum(1) - s_b[ix].sum(1) / n_b[ix].sum(1)
    boots = boots[np.isfinite(boots)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    d = float(s_c.sum() / n_c.sum() - s_b.sum() / n_b.sum())
    return {
        "n_bets_cand": int(n_c.sum()),
        "n_bets_base": int(n_b.sum()),
        "clv_cand_pts": round(float(s_c.sum() / n_c.sum()), 4),
        "clv_base_pts": round(float(s_b.sum() / n_b.sum()), 4),
        "hit_cand": round(float(h_c.sum() / n_c.sum()), 4),
        "hit_base": round(float(h_b.sum() / n_b.sum()), 4),
        "delta_clv_pts": round(d, 4),
        "ci_95": [round(float(lo), 4), round(float(hi), 4)],
        "significant": bool(lo > 0.0 or hi < 0.0),
    }


def _paired_block(rows: list[dict[str, Any]], key_c: str, key_b: str) -> dict[str, Any]:
    """Paired deltas (cand - base) with game-day block bootstrap for MAE close/final, Brier, LL and 1H MAE."""
    out: dict[str, Any] = {"n": len(rows)}
    dates = [r["date"] for r in rows]
    c = np.array([r[key_c] for r in rows])
    b = np.array([r[key_b] for r in rows])
    close = np.array([r["close"] for r in rows])
    final = np.array([r["final"] for r in rows])
    for name, tgt in (("mae_vs_close", close), ("mae_vs_final", final)):
        d, lo, hi = _block_ci(dates, np.abs(c - tgt) - np.abs(b - tgt))
        out[name] = {"delta": d, "ci_95": [lo, hi], "significant": bool(lo > 0.0 or hi < 0.0)}
    sub = [i for i, r in enumerate(rows) if r["final"] != r["close"]]
    br_d, ll_d = [], []
    for i in sub:
        r = rows[i]
        y = 1.0 if r["final"] > r["close"] else 0.0
        pc = min(max(_p_over(r[key_c], r["close"]) or 0.5, 1e-6), 1 - 1e-6)
        pb = min(max(_p_over(r[key_b], r["close"]) or 0.5, 1e-6), 1 - 1e-6)
        br_d.append((pc - y) ** 2 - (pb - y) ** 2)
        ll_d.append(-(y * math.log(pc) + (1 - y) * math.log(1 - pc)) + (y * math.log(pb) + (1 - y) * math.log(1 - pb)))
    sub_dates = [dates[i] for i in sub]
    for name, arr in (("over_brier", br_d), ("over_log_loss", ll_d)):
        d, lo, hi = _block_ci(sub_dates, np.array(arr))
        out[name] = {"delta": d, "ci_95": [lo, hi], "significant": bool(lo > 0.0 or hi < 0.0), "n": len(arr)}
    h1 = [i for i, r in enumerate(rows) if r["h1"] is not None]
    d, lo, hi = _block_ci(
        [dates[i] for i in h1],
        np.array([abs(NBA_1H_TOTAL_SCALE * rows[i][key_c] - rows[i]["h1"]) - abs(NBA_1H_TOTAL_SCALE * rows[i][key_b] - rows[i]["h1"]) for i in h1]),
    )
    out["mae_1h_vs_final_1h"] = {"delta": d, "ci_95": [lo, hi], "significant": bool(lo > 0.0 or hi < 0.0), "n": len(h1)}
    out["clv_at_open"] = _clv_delta_ci(rows, key_c, key_b)
    return out


def _segment(d: str) -> str:
    mo, dd = d[5:7], d[8:10]
    return "early" if (mo in ("10", "11") or (mo == "12" and dd < "16")) else "rest"


# ----------------------------------------------------------------------------------------------------------------------
# Audit
# ----------------------------------------------------------------------------------------------------------------------
def run_audit(write_json: bool = True, extended: bool = False) -> dict[str, Any]:
    global ALPHA_GRID, RAMP_GRID
    if extended:
        ALPHA_GRID, RAMP_GRID = EXT_ALPHA_GRID, EXT_RAMP_GRID
    recs, calls, prod_parity = _capture_production()
    by_date, h1_by_key, open_close = _replay_ratings()

    # Parity: replayed byteam ratings and league mean vs the captured production call
    rating_diff = lg_diff = mirror_diff = 0.0
    for r, c in zip(recs, calls):
        bd = by_date[r["date"]]["base"]
        for st in (c["hs"], c["as"]):
            b = bd[st["team"]]
            rating_diff = max(rating_diff, abs(b["off"] - st["off_metric"]), abs(b["def"] - st["def_metric"]), abs(b["pace"] - st["pace_or_tempo"]))
        lg = round(sum(v["off"] for v in bd.values()) / len(bd), 2)
        lg_diff = max(lg_diff, abs(lg - float(c["kw"]["league_avg_rtg"])))
        m = _mirror_total(c["hs"], c["as"], c["kw"], (c["hs"]["off_metric"], c["hs"]["def_metric"], c["as"]["off_metric"], c["as"]["def_metric"]), lg)
        mirror_diff = max(mirror_diff, abs(m - float(r["tot_by_k"][PROD_K])))
    assert rating_diff == 0.0 and lg_diff == 0.0 and mirror_diff == 0.0, (rating_diff, lg_diff, mirror_diff)
    # Over-probability mirror vs production simulate_total_probability (which rounds to 0.1 pp)
    prob_diff = 0.0
    for fair, line in ((228.4, 225.5), (219.0, 224.0), (231.7, 231.5), (240.0, 226.0)):
        win, push, _, _, _ = simulate_total_probability("NBA", fair, line, "over", opening_total=line)
        loss = 100.0 - win - push
        prob_diff = max(prob_diff, abs(100.0 * (_p_over(fair, line) or 0.0) - 100.0 * win / (win + loss)))
    assert prob_diff < 0.15, prob_diff

    configs = [
        (arm, a, hl, w, rg)
        for arm in ("sos", "ctl")
        for a in ALPHA_GRID
        for hl in HL_GRID
        for w in W_GRID
        for rg in RAMP_GRID
    ]
    keys = [_cfg_key(*cf) for cf in configs]

    # New ratings + league mean per (date, config), computed once per date
    new_by_date: dict[str, dict[str, tuple[dict[str, tuple[float, float]], float]]] = {}
    for d in sorted({r["date"] for r in recs}):
        bd = by_date[d]
        per: dict[str, tuple[dict[str, tuple[float, float]], float]] = {}
        for cf, k in zip(configs, keys):
            arm, a, hl, w, rg = cf
            rid = bd["ridge"][(a, hl, arm == "sos")]
            new: dict[str, tuple[float, float]] = {}
            for t, b in bd["base"].items():
                rr = rid.get(t)
                if rr is None:
                    new[t] = (b["off"], b["def"])
                else:
                    new[t] = (
                        blend_nba_cloud_total_rating(b["off"], rr[0], b["gp"], w, rg),
                        blend_nba_cloud_total_rating(b["def"], rr[1], b["gp"], w, rg),
                    )
            per[k] = (new, round(sum(v[0] for v in new.values()) / len(new), 2))
        new_by_date[d] = per

    rows: list[dict[str, Any]] = []
    for r, c in zip(recs, calls):
        close = r["espn_close_total"] if r["espn_close_total"] is not None else r["an_close_total"]
        if close is None:
            continue
        ht, at = c["hs"]["team"], c["as"]["team"]
        oc = open_close.get(str(r["game_id"]))
        row: dict[str, Any] = {
            "season": r["season"],
            "date": r["date"],
            "close": float(close),
            "final": float(r["actual_total"]),
            "h1": h1_by_key.get((r["date"], ht, at)),
            "open": oc[0] if oc else None,
            "oc_close": oc[1] if oc else None,
            "base": float(r["tot_by_k"][PROD_K]),
        }
        for k in keys:
            new, lg = new_by_date[r["date"]][k]
            row[k] = _mirror_total(c["hs"], c["as"], c["kw"], (*new[ht], *new[at]), lg)
        rows.append(row)

    prod_cfg_key = _cfg_key(
        "sos", NBA_CLOUD_TOTAL_RIDGE_ALPHA, NBA_CLOUD_TOTAL_RIDGE_HALF_LIFE_DAYS, NBA_CLOUD_TOTAL_RIDGE_WEIGHT, NBA_CLOUD_TOTAL_RIDGE_RAMP_GAMES
    )
    if ROWS_HOOK is not None:
        return ROWS_HOOK(rows, prod_cfg_key)
    if extended:
        # Baseline = current production (SOS config live since the original audit)
        for row in rows:
            row["base_byteam"] = row["base"]
            row["base"] = row[prod_cfg_key]

    seasons = [lbl for _, lbl in SEASONS]
    by_season = {s: [r for r in rows if r["season"] == s] for s in seasons}
    sos_keys = [k for k in keys if k.startswith("sos|")]
    ctl_keys = [k for k in keys if k.startswith("ctl|")]

    def _mae(rs: list[dict[str, Any]], key: str) -> float:
        return float(np.mean([abs(x[key] - x["close"]) for x in rs]))

    def _select(train: list[dict[str, Any]], pool: list[str]) -> str:
        return min(pool, key=lambda k: (round(_mae(train, k), 6), k))

    folds: list[dict[str, Any]] = []
    for i, s in enumerate(seasons[1:], start=1):
        train = [x for ss in seasons[:i] for x in by_season[ss]]
        k_sos = _select(train, sos_keys)
        k_ctl = _select(train, ctl_keys)
        for x in by_season[s]:
            x["nested_sos"] = x[k_sos]
            x["nested_ctl"] = x[k_ctl]
        folds.append(
            {
                "test_season": s,
                "train_seasons": seasons[:i],
                "selected_sos": k_sos,
                "selected_ctl": k_ctl,
                "train_mae_vs_close": {"base": round(_mae(train, "base"), 4), "sos": round(_mae(train, k_sos), 4), "ctl": round(_mae(train, k_ctl), 4)},
            }
        )

    test_rows = [x for s in seasons[1:] for x in by_season[s]]
    pooled_sos = _paired_block(test_rows, "nested_sos", "base")
    pooled_ctl = _paired_block(test_rows, "nested_ctl", "base")
    sos_vs_ctl = _paired_block(test_rows, "nested_sos", "nested_ctl")
    per_season = {
        s: {
            "n": len(by_season[s]),
            "base_mae_vs_close": round(_mae(by_season[s], "base"), 4),
            "sos_vs_base": _paired_block(by_season[s], "nested_sos", "base"),
        }
        for s in seasons[1:]
    }
    segments: dict[str, Any] = {}
    for seg in ("early", "rest"):
        sub = [x for x in test_rows if _segment(x["date"]) == seg]
        segments[seg] = {
            "n": len(sub),
            "mae_vs_close_delta": round(_mae(sub, "nested_sos") - _mae(sub, "base"), 4) if sub else None,
            "mae_vs_final_delta": round(
                float(np.mean([abs(x["nested_sos"] - x["final"]) - abs(x["base"] - x["final"]) for x in sub])), 4
            )
            if sub
            else None,
        }

    # In-sample diagnostics over all 3 seasons
    in_sample_best = _select(rows, sos_keys)
    in_sample = {
        "best_sos": in_sample_best,
        "mae_vs_close": {"base": round(_mae(rows, "base"), 4), "best_sos": round(_mae(rows, in_sample_best), 4)},
        "top10_sos": [(k, round(_mae(rows, k), 4)) for k in sorted(sos_keys, key=lambda k: _mae(rows, k))[:10]],
        "top5_ctl": [(k, round(_mae(rows, k), 4)) for k in sorted(ctl_keys, key=lambda k: _mae(rows, k))[:5]],
    }

    # Gate (pre-registered)
    ship_candidates: list[str] = []
    for m in ("mae_vs_close", "mae_vs_final", "over_brier"):
        hi = pooled_sos[m]["ci_95"][1]
        if hi < 0.0:
            ship_candidates.append(m)
    clv = pooled_sos["clv_at_open"]
    if clv.get("ci_95") and clv["ci_95"][0] > 0.0:
        ship_candidates.append("clv_at_open")

    worse = [
        m
        for m in ("mae_vs_close", "mae_vs_final", "over_brier", "over_log_loss", "mae_1h_vs_final_1h")
        if pooled_sos[m]["ci_95"][0] > 0.0
    ]
    if clv.get("ci_95") and clv["ci_95"][1] < 0.0:
        worse.append("clv_at_open")

    def _season_ok(metric: str) -> bool:
        for s in seasons[1:]:
            ps = per_season[s]["sos_vs_base"]
            if metric == "clv_at_open":
                if ps["clv_at_open"].get("delta_clv_pts", -1.0) < 0.0:
                    return False
            elif ps[metric]["delta"] > 0.0:
                return False
        return True

    def _beats_control(metric: str) -> bool:
        if metric == "clv_at_open":
            ci = sos_vs_ctl["clv_at_open"].get("ci_95")
            return bool(ci and ci[0] > 0.0)
        return sos_vs_ctl[metric]["ci_95"][1] < 0.0

    passing = [m for m in ship_candidates if _season_ok(m) and _beats_control(m)]
    decision = "ship" if passing and not worse else "rejected"
    reasons: list[str] = []
    if not ship_candidates:
        reasons.append("no significant pooled nested gain on MAE close/final, over Brier or CLV")
    for m in ship_candidates:
        if not _season_ok(m):
            reasons.append(f"{m}: not <= 0 in both test seasons")
        if not _beats_control(m):
            reasons.append(f"{m}: SOS does not significantly beat the no-SOS (recency-only) control")
    if worse:
        reasons.append(f"significantly worse: {worse}")

    out = {
        "description": (
            "Nested walk-forward OOS audit of an opponent-adjusted (SOS) off/def ridge on ESPN scoreboard fields "
            "blended into cloud NBA off_metric/def_metric (full & 1H totals only). Baseline = exact production replay."
        ),
        "parity": {
            "production_replay": prod_parity,
            "replayed_byteam_rating_max_diff": rating_diff,
            "league_avg_rtg_max_diff": lg_diff,
            "mirror_fair_total_max_diff": mirror_diff,
            "over_prob_mirror_max_diff_pp": round(prob_diff, 4),
        },
        "n_games": len(rows),
        "n_test_games": len(test_rows),
        "grid": {
            "alpha": list(ALPHA_GRID),
            "half_life_days": ["step" if h is None else h for h in HL_GRID],
            "weight": list(W_GRID),
            "ramp_games": ["none" if g is None else g for g in RAMP_GRID],
            "n_configs_per_arm": len(sos_keys),
            "arms": ["sos (opponent-adjusted)", "ctl (no opponent term, recency/shrinkage only)"],
            "selection": "min MAE vs closing total on training seasons (nested)",
        },
        "production_constants_untouched": {
            "NBA_TOTAL_OFF_SHRINKAGE": NBA_TOTAL_OFF_SHRINKAGE,
            "NBA_TOTAL_DEF_SHRINKAGE": NBA_TOTAL_DEF_SHRINKAGE,
            "NBA_TOTAL_PACE_SHRINKAGE": NBA_TOTAL_PACE_SHRINKAGE,
            "NBA_1H_TOTAL_SCALE": NBA_1H_TOTAL_SCALE,
            "nba_total_edge_threshold": float(settings.nba_total_edge_threshold),
            "total_sigma": TOTAL_STD_BY_SPORT["NBA"],
            "prior_weight": OPENING_PRIOR_WEIGHT_BY_SPORT["NBA"],
        },
        "folds": folds,
        "nested_pooled_sos_vs_production": pooled_sos,
        "nested_pooled_control_vs_production": pooled_ctl,
        "nested_pooled_sos_vs_control": sos_vs_ctl,
        "per_test_season": per_season,
        "segments_sos_vs_production": segments,
        "in_sample_diagnostic": in_sample,
        "gate": {
            "rule": (
                "ship iff a pooled nested 95% CI < 0 on total MAE (close or final) or over Brier, or > 0 on CLV; "
                "nothing significantly worse (MAE close/final, Brier, LL, 1H MAE, CLV); delta <= 0 in both test "
                "seasons on the ship metric; and SOS significantly beats the no-SOS control on that metric"
            ),
            "significant_gains": ship_candidates,
            "passing_metrics": passing,
            "significantly_worse": worse,
        },
        "decision": decision,
        "gate_notes": reasons,
    }
    prod_key = _cfg_key(
        "sos", NBA_CLOUD_TOTAL_RIDGE_ALPHA, NBA_CLOUD_TOTAL_RIDGE_HALF_LIFE_DAYS, NBA_CLOUD_TOTAL_RIDGE_WEIGHT, NBA_CLOUD_TOTAL_RIDGE_RAMP_GAMES
    )
    out["selected_config_all_seasons"] = in_sample_best
    out["production_constants"] = {
        "config_key": prod_key,
        "NBA_CLOUD_TOTAL_RIDGE_ALPHA": NBA_CLOUD_TOTAL_RIDGE_ALPHA,
        "NBA_CLOUD_TOTAL_RIDGE_HALF_LIFE_DAYS": NBA_CLOUD_TOTAL_RIDGE_HALF_LIFE_DAYS,
        "NBA_CLOUD_TOTAL_RIDGE_WEIGHT": NBA_CLOUD_TOTAL_RIDGE_WEIGHT,
        "NBA_CLOUD_TOTAL_RIDGE_RAMP_GAMES": NBA_CLOUD_TOTAL_RIDGE_RAMP_GAMES,
        "matches_selected_config": prod_key == in_sample_best and all(f["selected_sos"] == prod_key for f in folds),
        "note": (
            "selected config sits at the edge of the pre-registered grid (lowest alpha, w = 1.0, shortest ramp); "
            "the grid was not extended after seeing results"
        ),
    }
    if extended:
        out["description"] = (
            "Edge-of-grid extension of the NBA totals SOS audit (alpha {1,2,3} + ramp 5 added). Same nested walk-forward, "
            "bootstrap and gate; baseline = the current production SOS config (" + prod_key + ")."
        )
        out["production_constants"]["note"] = "extended grid (pre-registered 2026-12-10); baseline = current production config"
    if write_json:
        (EXT_OUT_JSON if extended else OUT_JSON).write_text(json.dumps(out, indent=2, default=str) + "\n")
    return out


def _print(out: dict[str, Any]) -> None:
    print(json.dumps(out["parity"], default=str))
    for f in out["folds"]:
        print(f["test_season"], f["selected_sos"], f["selected_ctl"], f["train_mae_vs_close"])
    for name in ("nested_pooled_sos_vs_production", "nested_pooled_control_vs_production", "nested_pooled_sos_vs_control"):
        p = out[name]
        print(name, "n", p["n"])
        for m in ("mae_vs_close", "mae_vs_final", "over_brier", "over_log_loss", "mae_1h_vs_final_1h"):
            print(f"  {m}: {p[m]['delta']:+.5f} {p[m]['ci_95']}{' *' if p[m]['significant'] else ''}")
        print("  clv:", p["clv_at_open"])
    for s, v in out["per_test_season"].items():
        ps = v["sos_vs_base"]
        print(s, v["n"], "close", ps["mae_vs_close"]["delta"], "final", ps["mae_vs_final"]["delta"], "brier", ps["over_brier"]["delta"], "clv", ps["clv_at_open"].get("delta_clv_pts"))
    print("segments", out["segments_sos_vs_production"])
    print("in-sample", out["in_sample_diagnostic"]["mae_vs_close"], out["in_sample_diagnostic"]["best_sos"])
    print("GATE", out["gate"], "->", out["decision"], out["gate_notes"])


if __name__ == "__main__":
    _print(run_audit(write_json=True, extended="--extended" in sys.argv[1:]))
