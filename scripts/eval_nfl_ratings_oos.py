"""
Nested walk-forward OOS audit: rebuilt NFL spread ratings (points ridge with preseason prior) vs production.

Baseline = legacy production NFL spreads (now the fallback when team_stats.power_rating is missing):
    margin = (net_epa_h - net_epa_a) * NFL_EPA_SHRINKAGE (0.78) * effective_plays / 2 + HFA 1.8 + injuries
with net EPA = 0.65 * opponent-adjusted ridge (2x weight on the last 4 weeks) + 0.35 * (0.60 L4 + 0.40 season):
recency enters three times, there is no preseason prior (current season only) and the EPA -> points scale
(0.78 * plays / 2 ~ 0.4x the per-play identity) was never fit.

Candidate (`engine/ridge_ratings.py:solve_nfl_points_ratings` + `nfl_preseason_prior`):
    y_g = lam * margin + (1 - lam) * k * (home_off_epa_sum - away_off_epa_sum)
    y_g - hfa * (1 - neutral) = r_home - r_away         (weighted Bayesian ridge, prior precision alpha)
    prior_t = rho * ((1 - mu) * prev-season margin rating + mu * prev-season closing-spread rating)
    recency = exponential half-life in weeks (applied once)
    margin_hat = r_home - r_away + hfa * (1 - neutral) + gamma * (min(inj_a, cap) - min(inj_h, cap))
with injuries from the production estimator (`ingestors/injuries.py:estimate_nfl_injury_impact`, QB usage and
games-missed from play-by-play before the game week, 2-QB dedup) fed by the nflverse weekly injury report.

Nested walk-forward: for each test season S in 2021..2026 the configuration is chosen on seasons 2018..S-1
(every season has a previous-season prior) by MAE vs the nflverse closing spread (as in the NBA cloud ridge
audit), then frozen and scored on S. Totals are untouched (off/def EPA keep feeding the totals formula), so the
ML benchmark reuses the production fair total for both arms.

Data: nflverse play-by-play / injuries parquet + nfldata games.csv (closing spread_line, results), CC-BY-4.0.
Output: validation/nfl_ratings_oos_results.json
"""

from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.settings import settings  # noqa: E402
from engine.fair_line import MAX_NFL_INJURY_CAP, NFL_INJURY_SPREAD_WEIGHT, calculate_nfl_fair_line  # noqa: E402
from engine.probability import simulate_joint_scores  # noqa: E402
from engine.ridge_ratings import (  # noqa: E402
    NFL_POINTS_EPA_SCALE,
    NFL_POINTS_HFA,
    NFL_POINTS_MARGIN_WEIGHT,
    NFL_POINTS_RIDGE_ALPHA,
    NFL_POINTS_RIDGE_HALF_LIFE_WEEKS,
    NFL_PRESEASON_CARRYOVER,
    NFL_PRESEASON_MARKET_WEIGHT,
    nfl_franchise_key,
    nfl_preseason_prior,
    solve_nfl_points_ratings,
)
from ingestors.injuries import _normalize_player_key, estimate_nfl_injury_impact  # noqa: E402
from ingestors.stats_nfl import (  # noqa: E402
    NFLVERSE_GAMES_URL,
    compute_nfl_points_ratings,
    NFLVERSE_PBP_URL,
    compute_nfl_half_profiles,
    compute_nfl_team_metrics,
)
from ingestors.team_names import normalize_team_name  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nfl_ratings_oos_results.json"
CACHE_DIR = Path(os.getenv("ODDSLOCK_NFL_CACHE", "/tmp/oddslock_nfl_cache"))
NFLVERSE_INJURIES_URL = "https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{season}.parquet"

ALL_SEASONS: tuple[int, ...] = tuple(range(2017, 2027))
TUNE_FIRST_SEASON = 2018
TEST_SEASONS: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026)
PREP_VERSION = 1

HL_GRID: tuple[float | None, ...] = (4.0, 8.0, 16.0, None)
ALPHA_GRID: tuple[float, ...] = (2.0, 4.0, 8.0, 12.0, 16.0)
RHO_GRID: tuple[float, ...] = (0.5, 0.7, 0.9, 1.0)
MU_GRID: tuple[float, ...] = (0.0, 0.5, 1.0)
LAM_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
K_GRID: tuple[float, ...] = (0.8, 1.0, 1.2, 1.5)
HFA_GRID: tuple[float, ...] = (1.0, 1.5, 2.0)
INJ_GAMMA_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
INJ_CAP_GRID: tuple[float, ...] = (2.0, 3.0, 4.5, 6.0, 9.0)  # sensitivity table; selection keeps the 4.5 cap

INJ_POS_MAP = {"T": "OT", "SS": "S", "FS": "S", "ILB": "LB", "MLB": "LB", "NT": "DT", "DB": "CB"}
PROD_PRIOR_WEIGHT_NOTE = "production prior (simulate_* prior_weight=None -> 0.65 on the market line)"


# ---------------------------------------------------------------------------------------------------------------
# Data loading (cached under CACHE_DIR; downloads only when missing)
# ---------------------------------------------------------------------------------------------------------------
def _download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    from curl_cffi import requests as cffi_requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = cffi_requests.get(url, impersonate="chrome", timeout=120)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def _load_games() -> pl.DataFrame:
    path = _download(NFLVERSE_GAMES_URL, CACHE_DIR / "games.csv")
    return pl.read_csv(path, infer_schema_length=20000)


def _load_pbp(season: int) -> pl.DataFrame:
    return pl.read_parquet(_download(NFLVERSE_PBP_URL.format(season=season), CACHE_DIR / f"pbp_{season}.parquet"))


def _load_injuries(season: int) -> pl.DataFrame | None:
    try:
        path = _download(NFLVERSE_INJURIES_URL.format(season=season), CACHE_DIR / f"inj_{season}.parquet")
        return pl.read_parquet(path)
    except Exception:
        return None


def _qb_usage_before(pbp_reg: pl.DataFrame, week: int) -> dict[str, dict[str, Any]]:
    """Replica of ingestors/injuries.py:_fetch_nfl_qb_usage restricted to REG weeks < `week` (keyed by abbr)."""
    prior = pbp_reg.filter(pl.col("week") < week)
    if prior.is_empty():
        return {}
    team_weeks: dict[str, list[int]] = {
        str(r["posteam"]): sorted(int(w) for w in r["weeks"] if w is not None)
        for r in prior.group_by("posteam").agg(pl.col("week").unique().alias("weeks")).to_dicts()
    }
    lookup: dict[str, dict[str, Any]] = {abbr: {"team_gp": len(w), "qbs": {}} for abbr, w in team_weeks.items()}
    qb = prior.filter((pl.col("qb_dropback") == 1) & pl.col("passer_player_name").is_not_null())
    for r in qb.group_by(["posteam", "passer_player_name"]).agg(
        pl.col("week").unique().alias("weeks"), pl.len().alias("dropbacks")
    ).to_dicts():
        abbr = str(r["posteam"])
        p_wks = [int(w) for w in r["weeks"] if w is not None]
        if abbr not in lookup or not p_wks:
            continue
        missed = sum(1 for w in team_weeks.get(abbr, []) if w > max(p_wks))
        key = _normalize_player_key(str(r["passer_player_name"]))
        entry = {"gp": len(p_wks), "dropbacks": int(r["dropbacks"]), "games_missed": missed}
        prev = lookup[abbr]["qbs"].get(key)
        if prev is None or entry["dropbacks"] > prev["dropbacks"]:
            lookup[abbr]["qbs"][key] = entry
    return lookup


def _team_injury_impact(rows: list[dict[str, Any]], qb_usage: dict[str, Any] | None) -> float:
    """Production aggregation (ingestors/injuries.py): per-player estimate + order-independent 2-QB dedup, uncapped."""
    total = 0.0
    best_qb = 0.0
    for r in rows:
        pos = INJ_POS_MAP.get(str(r.get("position") or "").upper(), str(r.get("position") or "").upper())
        imp = estimate_nfl_injury_impact(
            pos,
            str(r.get("report_status") or ""),
            "",
            True,
            injury_type=str(r.get("report_primary_injury") or ""),
            player_name=str(r.get("full_name") or ""),
            report_age_days=None,
            team_qb_usage=qb_usage,
        )
        if imp <= 0.0:
            continue
        if pos == "QB" and imp >= 1.0:
            if imp <= best_qb:
                imp = 0.25
            else:
                if best_qb > 0.0:
                    total -= best_qb - 0.25
                best_qb = imp
        total += imp
    return round(total, 3)


def _row_odds(row: dict[str, Any], key: str) -> float | None:
    v = row.get(key)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and f != 0.0 else None


def _row_float(row: dict[str, Any], key: str) -> float | None:
    try:
        f = float(row.get(key))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def prepare_dataset(force: bool = False) -> dict[str, Any]:
    """Causal per-game table: results, closing lines, EPA sums, production fair lines (with/without injuries)."""
    cache_json = CACHE_DIR / f"nfl_ratings_prep_v{PREP_VERSION}.json"
    if cache_json.exists() and not force:
        return json.loads(cache_json.read_text())

    games_all = _load_games()
    out_games: list[dict[str, Any]] = []
    for season in ALL_SEASONS:
        t0 = time.time()
        g = games_all.filter(pl.col("season") == season).sort(["week", "gameday", "game_id"])
        pbp = _load_pbp(season)
        plays = pbp.filter(
            pl.col("play_type").is_in(["pass", "run"]) & pl.col("epa").is_not_null() & pl.col("posteam").is_not_null()
        )
        epa_map = {
            (str(r["game_id"]), str(r["posteam"])): (float(r["epa_sum"]), int(r["n"]))
            for r in plays.group_by(["game_id", "posteam"]).agg(pl.col("epa").sum().alias("epa_sum"), pl.len().alias("n")).to_dicts()
        }
        pbp_reg_qb = pbp.filter((pl.col("season_type") == "REG") & pl.col("posteam").is_not_null()).select(
            ["posteam", "week", "passer_player_name", "qb_dropback"]
        )
        inj = _load_injuries(season)
        inj_by: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
        if inj is not None:
            for r in inj.filter(pl.col("report_status").is_in(["Out", "Doubtful", "Questionable"])).to_dicts():
                if r.get("week") is None:
                    continue
                inj_by[(int(r["week"]), nfl_franchise_key(r.get("team")))].append(r)

        prev_pbp: pl.DataFrame | None = None
        weeks = sorted(int(w) for w in g["week"].unique().to_list())
        for week in weeks:
            prior_pbp = pbp.filter(pl.col("week") < week)
            if prior_pbp.height < 200:
                # Production falls back to the previous season's full PBP when the current one is still empty.
                if prev_pbp is None and season - 1 in ALL_SEASONS:
                    prev_pbp = _load_pbp(season - 1)
                prior_pbp = prev_pbp if prev_pbp is not None else prior_pbp
            has_prior = prior_pbp is not None and prior_pbp.height >= 200
            stats_map = {m["team"]: m for m in compute_nfl_team_metrics(prior_pbp)} if has_prior else {}
            prof_map = {p["team"]: p for p in compute_nfl_half_profiles(prior_pbp)} if has_prior else {}
            qb_usage = _qb_usage_before(pbp_reg_qb, week)

            for row in g.filter(pl.col("week") == week).iter_rows(named=True):
                h_abbr = nfl_franchise_key(row["home_team"])
                a_abbr = nfl_franchise_key(row["away_team"])
                completed = row.get("home_score") is not None and row.get("away_score") is not None
                ht = normalize_team_name("NFL", h_abbr)
                at = normalize_team_name("NFL", a_abbr)
                hs, as_ = stats_map.get(ht), stats_map.get(at)
                roof = str(row.get("roof") or "outdoors").lower()
                is_indoor = roof in ("dome", "closed")
                is_neutral = str(row.get("location") or "Home").lower() != "home"
                wx: list[str] = []
                if not is_indoor:
                    if row.get("wind") is not None:
                        wx.append(f"{int(round(float(row['wind'])))} mph")
                    if row.get("temp") is not None:
                        wx.append(f"{int(round(float(row['temp'])))}°F")
                wx_cond = " | ".join(wx) if wx else None
                inj_h = _team_injury_impact(inj_by.get((week, h_abbr), []), qb_usage.get(h_abbr))
                inj_a = _team_injury_impact(inj_by.get((week, a_abbr), []), qb_usage.get(a_abbr))
                common = dict(
                    is_neutral=is_neutral,
                    is_indoor=is_indoor,
                    weather_condition=wx_cond,
                    home_half_profile=prof_map.get(ht),
                    away_half_profile=prof_map.get(at),
                )
                f0 = f1 = None
                if hs and as_:
                    f0 = calculate_nfl_fair_line(dict(hs), dict(as_), 0.0, 0.0, **common)
                    f1 = calculate_nfl_fair_line(dict(hs), dict(as_), inj_h, inj_a, **common)
                he = epa_map.get((str(row["game_id"]), h_abbr))
                ae = epa_map.get((str(row["game_id"]), a_abbr))
                out_games.append(
                    {
                        "game_id": str(row["game_id"]),
                        "season": int(season),
                        "week": int(week),
                        "game_type": str(row.get("game_type") or "REG"),
                        "gameday": str(row.get("gameday") or ""),
                        "home_team": h_abbr,
                        "away_team": a_abbr,
                        "is_neutral": bool(is_neutral),
                        "completed": bool(completed),
                        "home_score": float(row["home_score"]) if completed else None,
                        "away_score": float(row["away_score"]) if completed else None,
                        "spread_line": _row_float(row, "spread_line"),
                        "total_line": _row_float(row, "total_line"),
                        "home_moneyline": _row_odds(row, "home_moneyline"),
                        "away_moneyline": _row_odds(row, "away_moneyline"),
                        "home_spread_odds": _row_odds(row, "home_spread_odds"),
                        "away_spread_odds": _row_odds(row, "away_spread_odds"),
                        "home_epa_sum": he[0] if he else None,
                        "away_epa_sum": ae[0] if ae else None,
                        "inj_h": inj_h,
                        "inj_a": inj_a,
                        "base_margin": float(f0.expected_home_margin) if f0 else None,
                        "base_total": float(f0.fair_total or 44.0) if f0 else None,
                        "base_inj_margin": float(f1.expected_home_margin) if f1 else None,
                        "base_inj_total": float(f1.fair_total or 44.0) if f1 else None,
                    }
                )
        print(f"prep {season}: {sum(1 for x in out_games if x['season'] == season)} games ({time.time() - t0:.0f}s)", flush=True)

    data = {"version": PREP_VERSION, "games": out_games}
    cache_json.parent.mkdir(parents=True, exist_ok=True)
    cache_json.write_text(json.dumps(data))
    return data


# ---------------------------------------------------------------------------------------------------------------
# Fast causal replay of solve_nfl_points_ratings (incremental exponential decay; parity-checked below)
# ---------------------------------------------------------------------------------------------------------------
class SeasonArrays:
    def __init__(self, games: list[dict[str, Any]], teams: list[str]):
        self.games = games
        self.idx = {t: i for i, t in enumerate(teams)}
        self.n = len(teams)
        self.weeks = sorted({int(g["week"]) for g in games})
        self.by_week: dict[int, list[int]] = defaultdict(list)
        for i, g in enumerate(games):
            self.by_week[int(g["week"])].append(i)


def _prior_vec(prior: dict[str, float], teams_idx: dict[str, int], n: int) -> np.ndarray:
    v = np.zeros(n, dtype=np.float64)
    if prior:
        mu = float(np.mean(list(prior.values())))
        for t, r in prior.items():
            if t in teams_idx:
                v[teams_idx[t]] = r - mu
    return v


def replay_season(
    sa: SeasonArrays,
    prior: dict[str, float],
    alpha: float,
    hl: float | None,
    lam: float,
    k: float,
    hfa: float,
) -> np.ndarray:
    """Return predicted home margin (no injuries) for each game of the season, fit on games of earlier weeks."""
    n = sa.n
    d = 1.0 if hl is None else 0.5 ** (1.0 / hl)
    S = np.zeros((n, n), dtype=np.float64)
    bvec = np.zeros(n, dtype=np.float64)
    p = _prior_vec(prior, sa.idx, n)
    preds = np.full(len(sa.games), np.nan, dtype=np.float64)
    prev_week: int | None = None
    for wk in sa.weeks:
        if prev_week is not None:
            gap = wk - prev_week
            # decay existing evidence by the week gap, then add last week's games with weight 1 at target wk
            S *= d ** gap
            bvec *= d ** gap
            for gi in sa.by_week[prev_week]:
                g = sa.games[gi]
                if not g["completed"]:
                    continue
                y = g["home_score"] - g["away_score"]
                if lam < 1.0 and g["home_epa_sum"] is not None and g["away_epa_sum"] is not None:
                    y = lam * y + (1.0 - lam) * k * (g["home_epa_sum"] - g["away_epa_sum"])
                y -= 0.0 if g["is_neutral"] else hfa
                w = d ** (wk - 1 - prev_week)
                hi, ai = sa.idx[g["home_team"]], sa.idx[g["away_team"]]
                S[hi, hi] += w
                S[ai, ai] += w
                S[hi, ai] -= w
                S[ai, hi] -= w
                bvec[hi] += w * y
                bvec[ai] -= w * y
        A = S + alpha * np.eye(n)
        r = np.linalg.solve(A, bvec + alpha * p)
        for gi in sa.by_week[wk]:
            g = sa.games[gi]
            preds[gi] = r[sa.idx[g["home_team"]]] - r[sa.idx[g["away_team"]]] + (0.0 if g["is_neutral"] else hfa)
        prev_week = wk
    return preds


# ---------------------------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------------------------
def _block_ci(blocks: list[str], diffs: np.ndarray, n_boot: int = 4000, seed: int = 7) -> tuple[float, float, float]:
    delta = float(np.mean(diffs)) if len(diffs) else 0.0
    by: dict[str, list[int]] = defaultdict(list)
    for i, b in enumerate(blocks):
        by[b].append(i)
    keys = sorted(by)
    sums = np.array([float(np.sum(diffs[by[k]])) for k in keys])
    cnts = np.array([len(by[k]) for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = sums[ix].sum(axis=1) / cnts[ix].sum(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(delta, 4), round(float(lo), 4), round(float(hi), 4)


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or float(np.var(x)) == 0.0:
        return float("nan")
    return float(np.cov(x, y, bias=True)[0, 1] / np.var(x))


def _american_profit(odds: float | None) -> float:
    o = -110.0 if odds is None else float(odds)
    return o / 100.0 if o > 0 else 100.0 / abs(o)


def _value_side_stats(games: list[dict[str, Any]], margins: np.ndarray, thr: float) -> dict[str, Any]:
    wins = losses = pushes = 0
    units = 0.0
    bins: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for g, m in zip(games, margins):
        close = g["spread_line"]
        if close is None or not g["completed"]:
            continue
        edge = m - close  # model home margin above market expected home margin -> home side value
        if abs(edge) < thr:
            continue
        home_side = edge > 0
        act = g["home_score"] - g["away_score"]
        adj = (act - close) if home_side else (close - act)
        odds = g["home_spread_odds"] if home_side else g["away_spread_odds"]
        b = "1.5-3" if abs(edge) < 3 else ("3-5" if abs(edge) < 5 else "5+")
        if adj > 0:
            wins += 1
            units += _american_profit(odds)
            bins[b][0] += 1
        elif adj < 0:
            losses += 1
            units -= 1.0
            bins[b][1] += 1
        else:
            pushes += 1
    dec = wins + losses
    return {
        "n": dec,
        "pushes": pushes,
        "win_rate_pct": round(100.0 * wins / dec, 2) if dec else None,
        "roi_pct": round(100.0 * units / dec, 2) if dec else None,
        "by_edge": {k: {"n": v[0] + v[1], "win_rate_pct": round(100.0 * v[0] / (v[0] + v[1]), 2) if v[0] + v[1] else None} for k, v in sorted(bins.items())},
    }


def _ml_records(games: list[dict[str, Any]], margins: np.ndarray, totals: list[float]) -> list[tuple[float, int, float, str]]:
    """(model home win prob, outcome, market no-vig home prob) with the production prior on the closing lines."""
    out: list[tuple[float, int, float]] = []
    for g, m, tot in zip(games, margins, totals):
        hml, aml = g["home_moneyline"], g["away_moneyline"]
        if not g["completed"] or hml is None or aml is None or g["home_score"] == g["away_score"]:
            continue
        ph = 1.0 / (1.0 + hml / 100.0) if hml > 0 else abs(hml) / (abs(hml) + 100.0)
        pa = 1.0 / (1.0 + aml / 100.0) if aml > 0 else abs(aml) / (abs(aml) + 100.0)
        mkt = ph / (ph + pa)
        _, _, joint = simulate_joint_scores(
            "NFL",
            round(-float(m), 2),
            float(tot),
            opening_home_spread=(-float(g["spread_line"]) if g["spread_line"] is not None else None),
            opening_total=g["total_line"],
            prior_weight=None,
        )
        out.append((joint.home_win_prob_pct / 100.0, 1 if g["home_score"] > g["away_score"] else 0, mkt, f"{g['season']}_W{g['week']:02d}"))
    return out


def _brier(recs: list[tuple[float, int, float, str]], idx: int = 0) -> float:
    return float(np.mean([(r[idx] - r[1]) ** 2 for r in recs])) if recs else float("nan")


def _logloss(recs: list[tuple[float, int, float, str]], idx: int = 0) -> float:
    eps = 1e-6
    return float(np.mean([-(r[1] * math.log(max(eps, r[idx])) + (1 - r[1]) * math.log(max(eps, 1 - r[idx]))) for r in recs])) if recs else float("nan")


# ---------------------------------------------------------------------------------------------------------------
# Nested walk-forward
# ---------------------------------------------------------------------------------------------------------------
def _production_parity(
    games_all_df: pl.DataFrame,
    season_arrays: dict[int, "SeasonArrays"],
    preds: dict[tuple[int, int], np.ndarray],
    ci: int,
    probes: tuple[tuple[int, int], ...] = ((2021, 1), (2023, 10), (2025, 19), (2026, 8)),
) -> float:
    worst = 0.0
    for season, week in probes:
        sched = games_all_df.filter(
            (pl.col("season") == season - 1) | ((pl.col("season") == season) & (pl.col("week") < week))
        ).to_pandas()
        pbp = _load_pbp(season).filter(pl.col("week") < week)
        power = compute_nfl_points_ratings(sched, pbp, season)
        sa = season_arrays[season]
        for gi in sa.by_week[week]:
            g = sa.games[gi]
            hs = {"team": normalize_team_name("NFL", g["home_team"]), "off_metric": 0.0, "def_metric": 0.0,
                  "power_rating": power.get(normalize_team_name("NFL", g["home_team"]))}
            as_ = {"team": normalize_team_name("NFL", g["away_team"]), "off_metric": 0.0, "def_metric": 0.0,
                   "power_rating": power.get(normalize_team_name("NFL", g["away_team"]))}
            fair = calculate_nfl_fair_line(hs, as_, g["inj_h"], g["inj_a"], is_neutral=g["is_neutral"])
            ref = float(preds[(ci, season)][gi]) + NFL_INJURY_SPREAD_WEIGHT * (
                min(g["inj_a"], MAX_NFL_INJURY_CAP) - min(g["inj_h"], MAX_NFL_INJURY_CAP)
            )
            worst = max(worst, abs(fair.expected_home_margin - ref))
    return round(worst, 4)


def _clean_json(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_json(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def _configs() -> list[tuple[float | None, float, float, float, float, float, float]]:
    out = []
    for hl, a, rho, mu, lam, hfa in itertools.product(HL_GRID, ALPHA_GRID, RHO_GRID, MU_GRID, LAM_GRID, HFA_GRID):
        for k in (K_GRID if lam < 1.0 else (1.0,)):
            out.append((hl, a, rho, mu, lam, k, hfa))
    return out


def _cfg_dict(c: tuple[float | None, float, float, float, float, float, float]) -> dict[str, Any]:
    hl, a, rho, mu, lam, k, hfa = c
    return {"half_life_weeks": hl, "alpha": a, "carryover": rho, "market_weight": mu, "margin_weight": lam, "epa_scale": k, "hfa": hfa}


def main() -> None:
    t_start = time.time()
    data = prepare_dataset(force=bool(os.getenv("NFL_PREP_FORCE")))
    games = data["games"]
    by_season: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for g in games:
        by_season[g["season"]].append(g)
    teams = sorted({g["home_team"] for g in games} | {g["away_team"] for g in games})
    season_arrays = {s: SeasonArrays(sorted(gs, key=lambda x: (x["week"], x["game_id"])), teams) for s, gs in by_season.items()}

    # Prior cache: depends on (season, hl, alpha, hfa) for the two previous-season ridges.
    prior_parts: dict[tuple[int, float | None, float, float], tuple[dict[str, float], dict[str, float]]] = {}

    def prior_for(season: int, hl: float | None, a: float, hfa: float, rho: float, mu: float) -> dict[str, float]:
        key = (season, hl, a, hfa)
        if key not in prior_parts:
            prev = [g for g in by_season.get(season - 1, []) if g["completed"]]
            m_r = nfl_preseason_prior(prev, 1.0, 0.0, alpha=a, half_life_weeks=hl, hfa=hfa)
            k_r = nfl_preseason_prior(prev, 1.0, 1.0, alpha=a, half_life_weeks=hl, hfa=hfa)
            prior_parts[key] = (m_r, k_r)
        m_r, k_r = prior_parts[key]
        return {t: rho * ((1.0 - mu) * m_r.get(t, 0.0) + mu * k_r.get(t, m_r.get(t, 0.0))) for t in set(m_r) | set(k_r)}

    # Parity: fast replay == production solver on a sample of weeks.
    parity_max = 0.0
    for s, wk_probe in ((2019, 9), (2024, 15), (2026, 6)):
        sa = season_arrays[s]
        cfg = (8.0, 4.0, 0.7, 0.5, 0.5, 1.0, 1.5)
        pri = prior_for(s, cfg[0], cfg[1], cfg[6], cfg[2], cfg[3])
        fast = replay_season(sa, pri, cfg[1], cfg[0], cfg[4], cfg[5], cfg[6])
        done = [g for g in sa.games if g["week"] < wk_probe and g["completed"]]
        prod = solve_nfl_points_ratings(done, pri, alpha=cfg[1], half_life_weeks=cfg[0], margin_weight=cfg[4], epa_scale=cfg[5], hfa=cfg[6], target_week=wk_probe)
        for gi in sa.by_week[wk_probe]:
            g = sa.games[gi]
            pm = prod.get(g["home_team"], 0.0) - prod.get(g["away_team"], 0.0) + (0.0 if g["is_neutral"] else cfg[6])
            parity_max = max(parity_max, abs(pm - fast[gi]))
    print(f"parity max |fast - production| = {parity_max:.5f}", flush=True)

    configs = _configs()
    print(f"{len(configs)} configs", flush=True)

    # Pre-compute every config's predictions per season (2018..2026), weeks >= 1, completed games with a close.
    eval_idx: dict[int, np.ndarray] = {}
    close_arr: dict[int, np.ndarray] = {}
    for s in range(TUNE_FIRST_SEASON, 2027):
        sa = season_arrays[s]
        mask = np.array([g["completed"] and g["spread_line"] is not None for g in sa.games])
        eval_idx[s] = np.where(mask)[0]
        close_arr[s] = np.array([sa.games[i]["spread_line"] for i in eval_idx[s]], dtype=np.float64)

    abs_err_sum: dict[int, np.ndarray] = {s: np.zeros(len(configs)) for s in eval_idx}
    preds_store: dict[tuple[int, int], np.ndarray] = {}
    t0 = time.time()
    for ci, (hl, a, rho, mu, lam, k, hfa) in enumerate(configs):
        for s in eval_idx:
            pri = prior_for(s, hl, a, hfa, rho, mu)
            pr = replay_season(season_arrays[s], pri, a, hl, lam, k, hfa)
            sel = pr[eval_idx[s]]
            abs_err_sum[s][ci] = float(np.sum(np.abs(sel - close_arr[s])))
            preds_store[(ci, s)] = pr.astype(np.float32)
        if ci % 500 == 0:
            print(f"  cfg {ci}/{len(configs)} ({time.time() - t0:.0f}s)", flush=True)
    n_eval = {s: len(eval_idx[s]) for s in eval_idx}

    results: dict[str, Any] = {
        "description": __doc__.strip().splitlines()[0] if __doc__ else "",
        "data": "nflverse play_by_play + injuries parquet, nfldata games.csv (closing spread_line, moneylines, results)",
        "selection": "nested walk-forward: config chosen on seasons 2018..S-1 by MAE vs closing spread, scored on S",
        "parity_fast_vs_production_max_abs": round(parity_max, 6),
        "grid": {
            "half_life_weeks": list(HL_GRID),
            "alpha": list(ALPHA_GRID),
            "carryover": list(RHO_GRID),
            "market_weight": list(MU_GRID),
            "margin_weight": list(LAM_GRID),
            "epa_scale": list(K_GRID),
            "hfa": list(HFA_GRID),
            "injury_gamma": list(INJ_GAMMA_GRID),
            "injury_cap": list(INJ_CAP_GRID),
        },
        "folds": [],
    }

    def inj_adj(g: dict[str, Any], gamma: float, cap: float) -> float:
        return gamma * (min(g["inj_a"], cap) - min(g["inj_h"], cap))

    pooled: dict[str, list[Any]] = defaultdict(list)
    for S in TEST_SEASONS:
        inner = [s for s in range(TUNE_FIRST_SEASON, S)]
        tot = sum(abs_err_sum[s] for s in inner)
        ci_best = int(np.argmin(tot / sum(n_eval[s] for s in inner)))
        # injury gamma / cap tuned on the same inner seasons with the chosen rating config
        best_inj, best_inj_mae = (0.0, MAX_NFL_INJURY_CAP), float("inf")
        for gamma, cap in itertools.product(INJ_GAMMA_GRID, (MAX_NFL_INJURY_CAP,)):
            err = n = 0.0
            for s in inner:
                pr = preds_store[(ci_best, s)]
                for i in eval_idx[s]:
                    g = season_arrays[s].games[i]
                    err += abs(pr[i] + inj_adj(g, gamma, cap) - g["spread_line"])
                    n += 1
            if err / n < best_inj_mae - 1e-9:
                best_inj, best_inj_mae = (gamma, cap), err / n
        cfg = configs[ci_best]
        gamma, cap = best_inj
        sa = season_arrays[S]
        pr = preds_store[(ci_best, S)].astype(np.float64)
        t_idx = [i for i in eval_idx[S] if sa.games[i]["base_inj_margin"] is not None]
        test_games = [sa.games[i] for i in t_idx]
        cand = np.array([pr[i] + inj_adj(sa.games[i], gamma, cap) for i in t_idx])
        cand_noinj = np.array([pr[i] for i in t_idx])
        fold = {
            "test_season": S,
            "tuned_on": [inner[0], inner[-1]],
            "config": {**_cfg_dict(cfg), "injury_gamma": gamma, "injury_cap": cap},
            "inner_mae_vs_close": round(float(tot[ci_best] / sum(n_eval[s] for s in inner)), 4),
            "inner_mae_vs_close_with_injuries": round(best_inj_mae, 4),
        }
        results["folds"].append(fold)
        for g, c, c0 in zip(test_games, cand, cand_noinj):
            pooled["games"].append(g)
            pooled["cand"].append(float(c))
            pooled["cand_noinj"].append(float(c0))
        print(f"fold {S}: {fold['config']} inner MAE {fold['inner_mae_vs_close']:.3f} -> inj {best_inj_mae:.3f}", flush=True)

    # ---- outer evaluation -------------------------------------------------------------------------------------
    G = pooled["games"]
    cand = np.array(pooled["cand"])
    cand0 = np.array(pooled["cand_noinj"])
    base = np.array([g["base_inj_margin"] for g in G])
    base0 = np.array([g["base_margin"] for g in G])
    close = np.array([g["spread_line"] for g in G])
    act = np.array([g["home_score"] - g["away_score"] for g in G])
    weeks = np.array([g["week"] for g in G])
    seasons = np.array([g["season"] for g in G])
    blocks = [f"{g['season']}_W{g['week']:02d}" for g in G]

    def summarize(mask: np.ndarray, label: str) -> dict[str, Any]:
        bl = [b for b, m in zip(blocks, mask) if m]
        out: dict[str, Any] = {"n": int(mask.sum())}
        for name, arr in (("prod_with_injuries", base), ("prod_no_injuries", base0), ("cand", cand), ("cand_no_injuries", cand0)):
            out[name] = {
                "mae_vs_close": round(float(np.mean(np.abs(arr[mask] - close[mask]))), 4),
                "mae_vs_final": round(float(np.mean(np.abs(arr[mask] - act[mask]))), 4),
                "rmse_vs_final": round(float(np.sqrt(np.mean((arr[mask] - act[mask]) ** 2))), 4),
                "slope_model_on_close": round(_slope(close[mask], arr[mask]), 4),
                "slope_final_on_model": round(_slope(arr[mask], act[mask]), 4),
            }
        out["market_close"] = {
            "mae_vs_final": round(float(np.mean(np.abs(close[mask] - act[mask]))), 4),
            "rmse_vs_final": round(float(np.sqrt(np.mean((close[mask] - act[mask]) ** 2))), 4),
        }
        out["delta_cand_vs_prod_with_injuries"] = {
            "mae_vs_close": _block_ci(bl, np.abs(cand[mask] - close[mask]) - np.abs(base[mask] - close[mask])),
            "mae_vs_final": _block_ci(bl, np.abs(cand[mask] - act[mask]) - np.abs(base[mask] - act[mask])),
            "mse_vs_final": _block_ci(bl, (cand[mask] - act[mask]) ** 2 - (base[mask] - act[mask]) ** 2),
        }
        out["delta_cand_vs_prod_no_injuries"] = {
            "mae_vs_close": _block_ci(bl, np.abs(cand0[mask] - close[mask]) - np.abs(base0[mask] - close[mask])),
            "mae_vs_final": _block_ci(bl, np.abs(cand0[mask] - act[mask]) - np.abs(base0[mask] - act[mask])),
        }
        out["delta_injuries_in_cand"] = {
            "mae_vs_close": _block_ci(bl, np.abs(cand[mask] - close[mask]) - np.abs(cand0[mask] - close[mask])),
            "mae_vs_final": _block_ci(bl, np.abs(cand[mask] - act[mask]) - np.abs(cand0[mask] - act[mask])),
        }
        gsel = [g for g, m in zip(G, mask) if m]
        out["value_side_vs_close"] = {
            "prod_with_injuries": _value_side_stats(gsel, base[mask], settings.nfl_edge_threshold),
            "cand": _value_side_stats(gsel, cand[mask], settings.nfl_edge_threshold),
        }
        return out

    wk3 = weeks >= 3
    results["outer_pooled_weeks_ge3"] = summarize(wk3, "weeks>=3")
    results["outer_pooled_weeks_1_2"] = summarize(~wk3, "weeks 1-2")
    results["outer_pooled_all_weeks"] = summarize(np.ones(len(G), dtype=bool), "all")
    big = wk3 & (np.abs(close) >= 7.0)
    results["outer_pooled_weeks_ge3_close_abs_ge7"] = summarize(big, "|close|>=7")
    per_season: dict[str, Any] = {}
    for S in TEST_SEASONS:
        m = wk3 & (seasons == S)
        bl = [b for b, mm in zip(blocks, m) if mm]
        per_season[str(S)] = {
            "n": int(m.sum()),
            "prod_mae_vs_close": round(float(np.mean(np.abs(base[m] - close[m]))), 4),
            "cand_mae_vs_close": round(float(np.mean(np.abs(cand[m] - close[m]))), 4),
            "prod_mae_vs_final": round(float(np.mean(np.abs(base[m] - act[m]))), 4),
            "cand_mae_vs_final": round(float(np.mean(np.abs(cand[m] - act[m]))), 4),
            "delta_mae_vs_close_ci": _block_ci(bl, np.abs(cand[m] - close[m]) - np.abs(base[m] - close[m])),
        }
    results["per_season_weeks_ge3"] = per_season
    results["seasons_improved_mae_vs_close"] = sum(1 for v in per_season.values() if v["cand_mae_vs_close"] < v["prod_mae_vs_close"])
    results["seasons_improved_mae_vs_final"] = sum(1 for v in per_season.values() if v["cand_mae_vs_final"] < v["prod_mae_vs_final"])

    # Moneyline benchmark (production prior 0.65 on closing lines; production fair total for both arms)
    tot_w = [g["base_inj_total"] for g in G]
    ml_idx = [i for i, g in enumerate(G) if wk3[i]]
    ml_b = _ml_records([G[i] for i in ml_idx], base[ml_idx], [tot_w[i] for i in ml_idx])
    ml_c = _ml_records([G[i] for i in ml_idx], cand[ml_idx], [tot_w[i] for i in ml_idx])
    ml_blocks = [r[3] for r in ml_c]
    d_brier = np.array([(c[0] - c[1]) ** 2 - (b[0] - b[1]) ** 2 for b, c in zip(ml_b, ml_c)])
    results["moneyline_weeks_ge3"] = {
        "note": PROD_PRIOR_WEIGHT_NOTE,
        "n": len(ml_c),
        "prod_brier": round(_brier(ml_b), 4),
        "cand_brier": round(_brier(ml_c), 4),
        "market_novig_brier": round(_brier(ml_c, 2), 4),
        "prod_logloss": round(_logloss(ml_b), 4),
        "cand_logloss": round(_logloss(ml_c), 4),
        "market_novig_logloss": round(_logloss(ml_c, 2), 4),
        "delta_brier_cand_vs_prod": _block_ci(ml_blocks, d_brier),
    }

    # Production pick: tune on every season 2018..2026 (same objective), reported for the constants in code.
    tot_all = sum(abs_err_sum[s] for s in range(TUNE_FIRST_SEASON, 2027))
    ci_all = int(np.argmin(tot_all / sum(n_eval[s] for s in range(TUNE_FIRST_SEASON, 2027))))
    best_all, best_all_mae = (0.0, MAX_NFL_INJURY_CAP), float("inf")
    inj_grid_all: dict[str, float] = {}
    for gamma, cap in itertools.product(INJ_GAMMA_GRID, INJ_CAP_GRID):
        err = n = 0.0
        for s in range(TUNE_FIRST_SEASON, 2027):
            prs = preds_store[(ci_all, s)]
            for i in eval_idx[s]:
                g = season_arrays[s].games[i]
                err += abs(prs[i] + inj_adj(g, gamma, cap) - g["spread_line"])
                n += 1
        inj_grid_all[f"gamma={gamma:g}|cap={cap:g}"] = round(err / n, 4)
        if cap == MAX_NFL_INJURY_CAP and err / n < best_all_mae - 1e-9:
            best_all, best_all_mae = (gamma, cap), err / n
    results["production_config_all_seasons"] = {**_cfg_dict(configs[ci_all]), "injury_gamma": best_all[0], "injury_cap": best_all[1], "mae_vs_close": round(best_all_mae, 4)}
    # End-to-end parity: production ingestion (compute_nfl_points_ratings on a games.csv slice + PBP before the week)
    # and calculate_nfl_fair_line (with production constants) vs this replay with the production configuration.
    prod_cfg = (
        NFL_POINTS_RIDGE_HALF_LIFE_WEEKS, NFL_POINTS_RIDGE_ALPHA, NFL_PRESEASON_CARRYOVER, NFL_PRESEASON_MARKET_WEIGHT,
        NFL_POINTS_MARGIN_WEIGHT, NFL_POINTS_EPA_SCALE, NFL_POINTS_HFA,
    )
    results["production_constants"] = {**_cfg_dict(prod_cfg), "injury_gamma": NFL_INJURY_SPREAD_WEIGHT, "injury_cap": MAX_NFL_INJURY_CAP}
    results["production_constants_match_all_season_pick"] = bool(
        prod_cfg == configs[ci_all] and (NFL_INJURY_SPREAD_WEIGHT, MAX_NFL_INJURY_CAP) == best_all
    )
    if prod_cfg in configs:
        results["production_end_to_end_parity_max_abs_pts"] = _production_parity(
            games_all_df=_load_games(),
            season_arrays=season_arrays,
            preds=preds_store,
            ci=configs.index(prod_cfg),
        )
    results["injury_grid_mae_vs_close_all_seasons"] = {
        "note": (
            "sensitivity only: the team cap stays at the production MAX_NFL_INJURY_CAP (4.5, also applied upstream in "
            "ingestors/injuries.py and get_team_injury_impact); nested selection tunes only the spread weight gamma"
        ),
        "grid": inj_grid_all,
    }
    top = np.argsort(tot_all)[:10]
    results["top10_rating_configs_all_seasons"] = [
        {**_cfg_dict(configs[int(i)]), "mae_vs_close_no_injuries": round(float(tot_all[int(i)] / sum(n_eval[s] for s in range(TUNE_FIRST_SEASON, 2027))), 4)}
        for i in top
    ]
    results["runtime_s"] = round(time.time() - t_start, 1)

    OUT_JSON.write_text(json.dumps(_clean_json(results), indent=2) + "\n")
    print(json.dumps(_clean_json({k: results[k] for k in ("folds", "production_config_all_seasons", "seasons_improved_mae_vs_close", "seasons_improved_mae_vs_final")}), indent=1))
    print(json.dumps(_clean_json(results["outer_pooled_weeks_ge3"]), indent=1))
    print(json.dumps(_clean_json(results["moneyline_weeks_ge3"]), indent=1))


if __name__ == "__main__":
    main()
