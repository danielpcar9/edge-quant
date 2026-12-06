"""
Nested walk-forward OOS audit: NFL injury impact by player QUALITY instead of flat position values.

Production (`ingestors/injuries.py:estimate_nfl_injury_impact`):
  - non-QB high-impact positions: flat 0.55 (Out / Doubtful) and 0.20 (Questionable), whoever the player is;
  - QB: flat 3.0 (Out) / 1.0 (Questionable), times the game-based gp_ratio / games-missed decay.

Candidate (nflverse play-by-play only, the same parquet the NFL stats / totals ridge ingest already downloads;
play-by-play has no snap counts, so "snaps" = games with an involvement and "usage" = per-game share):
  - offense (WR / TE / RB / FB): share of the team's targets + carries in the games the player appeared;
    defense (DE / DT / LB / CB / S): share of the team's defensive events (tackles, sacks, QB hits, TFL, passes
    defensed, interceptions). rel = share / mean share of the team's top-K regulars (K = 5 offense, 11 defense);
    value = flat value x kappa x min(rel, rel_cap); a player with no involvement yet = flat x kappa x nu;
    optional games-missed decay (same {0:1, 1:.75, 2:.45, 3:.2, >=4:0} ladder as the QB).
    OL / K / P / LS (no play-by-play usage) keep the production values.
  - QB (Out / Doubtful): lambda x (EPA/dropback of the starter - EPA/dropback of his replacement) x dropbacks per
    game, clamped to [0.5, q_hi]; both EPA rates shrunk (k = 150 dropbacks) toward the league average (starter) /
    league backup average (replacement = the team's next QB by dropbacks, else league backup level), the league
    constants fit on TRAINING seasons only. Questionable = 1/3 of it (production ratio). Flat 3.0 when the
    starter has < 100 dropbacks or the team < 4 games. The production gp_ratio / games-missed decay and the
    order-independent 2-QB dedup are kept.
Usage is causal: regular-season plays of weeks < the game week of the same season.

Pre-registered grid: kappa {0.5, 1.0, 1.5} x rel_cap {1.5, 2.5} x nu {0.25, 0.5} x decay {off, on}
x lambda {0.5, 0.75, 1.0} x q_hi {3.0, 4.5} = 144 configs. Two arms: A selects by MAE vs the final margin,
B by MAE vs the closing spread, on 2018..S-1, frozen and scored on S in 2021..2026.

Everything else is production: points ridge + preseason prior (replay parity), 0.5 x capped (4.5) injury diff,
rest differential, totals with the >= 3.0 injury flag (-1.5). Paired season-week block bootstrap B = 4,000.
Metrics: spread / total MAE vs close & final, Brier / Log-Loss of ML, cover and over (production prior/sigma).
Gate per arm: pooled 95% CI < 0 on an MAE or Brier, Delta <= 0 in >= 4/6 seasons, and nothing significantly
worse. Component guard (added after the first run showed the QB part alone significantly worse vs the final
margin while the combined change passed): the combined change also needs neither component alone (QB-only /
non-QB-only, each nested with the other at production values) to be significantly worse; a component that passes
the full gate on its own may ship alone. Prefer combined, then lower ML + cover Brier. Two reject-only checks were
added after seeing the results: the gain must stay significant under Bonferroni over the 6 arm x variant candidates,
and the non-QB quality variant must beat a flat non-QB multiplier (nested the same way), i.e. the gain must come from
quality and not from a level change. Otherwise `rejected`.

Data: nflverse games.csv / play-by-play / injuries (CC-BY-4.0) via scripts/eval_nfl_ratings_oos.py caches.
Output: validation/nfl_injury_quality_oos_results.json
"""

from __future__ import annotations

import json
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

import scripts.eval_nfl_ratings_oos as nr  # noqa: E402
import scripts.eval_nfl_rest_oos as er  # noqa: E402
import scripts.eval_nfl_totals_ridge_oos as tr  # noqa: E402
from engine.fair_line import MAX_NFL_INJURY_CAP, NFL_INJURY_SPREAD_WEIGHT, nfl_rest_adjustments  # noqa: E402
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
)
from ingestors.injuries import NFL_HIGH_IMPACT_POS, _normalize_player_key, estimate_nfl_injury_impact  # noqa: E402

OUT_JSON = _ROOT / "validation" / "nfl_injury_quality_oos_results.json"
FIT_FIRST_SEASON = 2018
TEST_SEASONS: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026)
OFF_POS = {"WR", "TE", "RB", "FB"}
DEF_POS = {"DE", "DT", "LB", "CB", "S", "EDGE", "OLB"}
TOP_K = {"off": 5, "def": 11}
QB_SHRINK_K = 150.0
QB_MIN_DROPBACKS = 100
QB_MIN_TEAM_GP = 4
QB_FLOOR = 0.5
MISSED_LADDER = {0: 1.0, 1: 0.75, 2: 0.45, 3: 0.20}
DEF_COLS = (
    "solo_tackle_1_player_name", "solo_tackle_2_player_name", "assist_tackle_1_player_name",
    "assist_tackle_2_player_name", "assist_tackle_3_player_name", "assist_tackle_4_player_name",
    "tackle_with_assist_1_player_name", "tackle_with_assist_2_player_name", "sack_player_name",
    "half_sack_1_player_name", "half_sack_2_player_name", "qb_hit_1_player_name", "qb_hit_2_player_name",
    "tackle_for_loss_1_player_name", "tackle_for_loss_2_player_name", "pass_defense_1_player_name",
    "pass_defense_2_player_name", "interception_player_name",
)
GRID = [
    {"kappa": k, "rel_cap": c, "nu": nu, "decay": dc, "lam": lam, "q_hi": qh}
    for k in (0.5, 1.0, 1.5) for c in (1.5, 2.5) for nu in (0.25, 0.5) for dc in (False, True)
    for lam in (0.5, 0.75, 1.0) for qh in (3.0, 4.5)
]


def nfl_pbp_name_keys(full_name: str) -> tuple[str, ...]:
    """Candidate nflverse play-by-play keys for a report name: 'Amon-Ra St. Brown' -> ('abrown', 'astbrown')."""
    tokens = [t.strip(".,") for t in (full_name or "").strip().split() if t.strip(".,")]
    while len(tokens) > 2 and tokens[-1].lower().strip(".") in {"jr", "sr", "ii", "iii", "iv", "v"}:
        tokens.pop()
    if len(tokens) < 2:
        return (_normalize_player_key(full_name),)
    first = next((ch.lower() for ch in tokens[0] if ch.isalpha()), "")
    last = _normalize_player_key(tokens[-1])
    rest = _normalize_player_key(" ".join(tokens[1:]))
    return tuple(dict.fromkeys((first + last, first + rest)))


# ---------------------------------------------------------------------------------------------------------------
# Causal usage tables from play-by-play (weeks < w, regular season)
# ---------------------------------------------------------------------------------------------------------------
def _share_table(events: pl.DataFrame, team_col: str) -> dict[str, dict[str, dict[str, Any]]]:
    """{team: {player_key: {share, gp, last_week}}} with share over the games the player appeared in."""
    if events.is_empty():
        return {}
    tw = events.group_by([team_col, "week"]).agg(pl.len().alias("team_n"))
    pw = events.group_by([team_col, "week", "key"]).agg(pl.len().alias("n")).join(tw, on=[team_col, "week"])
    agg = pw.group_by([team_col, "key"]).agg(
        pl.col("n").sum(), pl.col("team_n").sum(), pl.col("week").n_unique().alias("gp"), pl.col("week").max().alias("last")
    )
    out: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in agg.to_dicts():
        out[nfl_franchise_key(r[team_col])][str(r["key"])] = {
            "share": float(r["n"]) / max(1.0, float(r["team_n"])), "gp": int(r["gp"]), "last": int(r["last"])
        }
    return out


def season_usage(pbp: pl.DataFrame, weeks: list[int]) -> dict[int, dict[str, Any]]:
    reg = pbp.filter((pl.col("season_type") == "REG") & pl.col("posteam").is_not_null())
    keyf = pl.col("name").map_elements(_normalize_player_key, return_dtype=pl.Utf8)
    off_ev = pl.concat([
        reg.filter(pl.col("receiver_player_name").is_not_null()).select(["posteam", "week", pl.col("receiver_player_name").alias("name")]),
        reg.filter((pl.col("play_type") == "run") & pl.col("rusher_player_name").is_not_null()).select(["posteam", "week", pl.col("rusher_player_name").alias("name")]),
    ]).with_columns(keyf.alias("key"))
    def_ev = pl.concat([
        reg.filter(pl.col(c).is_not_null()).select(["defteam", "week", pl.col(c).alias("name")]) for c in DEF_COLS
    ]).filter(pl.col("defteam").is_not_null()).with_columns(keyf.alias("key"))
    qb_ev = reg.filter((pl.col("qb_dropback") == 1) & pl.col("passer_player_name").is_not_null()).select(
        ["posteam", "week", pl.col("passer_player_name").alias("name"), pl.col("epa").fill_null(0.0)]
    ).with_columns(keyf.alias("key"))
    out: dict[int, dict[str, Any]] = {}
    for w in weeks:
        pr = reg.filter(pl.col("week") < w)
        team_weeks = {
            nfl_franchise_key(r["posteam"]): sorted(int(x) for x in r["weeks"])
            for r in pr.group_by("posteam").agg(pl.col("week").unique().alias("weeks")).to_dicts()
        }
        q = qb_ev.filter(pl.col("week") < w)
        qbs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for r in q.group_by(["posteam", "key"]).agg(
            pl.len().alias("db"), pl.col("epa").sum().alias("epa"), pl.col("week").unique().alias("wks")
        ).to_dicts():
            t = nfl_franchise_key(r["posteam"])
            wks = [int(x) for x in r["wks"]]
            qbs[t][str(r["key"])] = {
                "db": int(r["db"]), "epa": round(float(r["epa"]), 4), "gp": len(wks),
                "missed": sum(1 for x in team_weeks.get(t, []) if x > max(wks)),
            }
        out[w] = {
            "team_gp": {t: len(v) for t, v in team_weeks.items()},
            "team_weeks": team_weeks,
            "off": _share_table(off_ev.filter(pl.col("week") < w), "posteam"),
            "def": _share_table(def_ev.filter(pl.col("week") < w), "defteam"),
            "qbs": qbs,
        }
    return out


def _team_ref(tbl: dict[str, dict[str, Any]], team_gp: int, k: int) -> float | None:
    vals = sorted((v["share"] for v in tbl.values() if v["gp"] >= max(1, team_gp // 2)), reverse=True)[:k]
    return float(np.mean(vals)) if vals else None


def qb_league_constants(pbp_by_season: dict[int, pl.DataFrame], seasons: list[int]) -> tuple[float, float]:
    """League EPA/dropback (all) and of backups (every QB but the team's dropback leader), pooled over seasons."""
    tot_e = tot_n = bk_e = bk_n = 0.0
    for s in seasons:
        reg = pbp_by_season[s].filter(
            (pl.col("season_type") == "REG") & (pl.col("qb_dropback") == 1) & pl.col("passer_player_name").is_not_null()
        )
        g = reg.group_by(["posteam", "passer_player_name"], maintain_order=True).agg(pl.len().alias("n"), pl.col("epa").fill_null(0.0).sum().alias("e"))
        for team_rows in g.partition_by("posteam"):
            rows = sorted(team_rows.to_dicts(), key=lambda r: (-r["n"], str(r["passer_player_name"])))
            for i, r in enumerate(rows):
                tot_e += round(float(r["e"]), 4)
                tot_n += r["n"]
                if i > 0:
                    bk_e += round(float(r["e"]), 4)
                    bk_n += r["n"]
    return tot_e / max(1.0, tot_n), bk_e / max(1.0, bk_n)


# ---------------------------------------------------------------------------------------------------------------
# Candidate per-player value: cfg-independent features, then cheap per-config values
# ---------------------------------------------------------------------------------------------------------------
def player_features(pos: str, name: str, team: str, usage: dict[str, Any], prod_value: float) -> dict[str, Any]:
    keys = nfl_pbp_name_keys(name)
    team_gp = int(usage["team_gp"].get(team, 0))
    if pos == "QB":
        qbs = usage["qbs"].get(team, {})
        me_key = next((k for k in keys if k in qbs), None)
        me = qbs.get(me_key) if me_key else None
        if team_gp < QB_MIN_TEAM_GP or me is None or me["db"] < QB_MIN_DROPBACKS or prod_value < 0.9:
            return {"kind": "prod"}
        others = [v for k, v in qbs.items() if k != me_key]
        rep = max(others, key=lambda v: v["db"]) if others else None
        return {"kind": "qb", "db": me["db"], "epa": me["epa"], "gp": me["gp"],
                "rep_db": rep["db"] if rep else 0, "rep_epa": rep["epa"] if rep else 0.0}
    side = "off" if pos in OFF_POS else ("def" if pos in DEF_POS else None)
    if side is None or team_gp < 2:
        return {"kind": "prod"}
    cache = usage.setdefault("_ref", {})
    if (side, team) not in cache:
        cache[(side, team)] = _team_ref(usage[side].get(team, {}), team_gp, TOP_K[side])
    ref = cache[(side, team)]
    if not ref:
        return {"kind": "prod"}
    tbl = usage[side].get(team, {})
    me = next((tbl[k] for k in keys if k in tbl), None)
    if me is None:
        return {"kind": "missing"}
    missed = sum(1 for x in usage["team_weeks"].get(team, []) if x > me["last"])
    return {"kind": "rel", "rel": me["share"] / ref, "missed": missed}


def nonqb_value(p: dict[str, Any], cfg: dict[str, Any]) -> float:
    f, pv = p["feat"], p["prod"]
    if f["kind"] == "missing":
        return round(pv * cfg["kappa"] * cfg["nu"], 3)
    if f["kind"] == "rel":
        v = pv * cfg["kappa"] * min(cfg["rel_cap"], f["rel"])
        if cfg["decay"]:
            v *= MISSED_LADDER.get(f["missed"], 0.0)
        return round(v, 3)
    return pv


def qb_value(p: dict[str, Any], cfg: dict[str, Any], league: tuple[float, float]) -> float:
    f, pv = p["feat"], p["prod"]
    if f["kind"] != "qb":
        return pv
    lg, bk = league
    q_s = (f["epa"] + QB_SHRINK_K * lg) / (f["db"] + QB_SHRINK_K)
    q_r = (f["rep_epa"] + QB_SHRINK_K * bk) / (f["rep_db"] + QB_SHRINK_K) if f["rep_db"] > 0 else bk
    val = min(cfg["q_hi"], max(QB_FLOOR, cfg["lam"] * (q_s - q_r) * f["db"] / max(1, f["gp"])))
    flat = 3.0 if p["status"] in ("Out", "Doubtful") else 1.0
    # keep the production gp / games-missed decay: prod_value = flat x decay
    return round(pv / flat * (val if flat == 3.0 else val / 3.0), 3)


def team_impact(players: list[dict[str, Any]], value_key: str) -> float:
    """Production aggregation (order-independent 2-QB dedup: max QB + 0.25), uncapped."""
    total, best_qb = 0.0, 0.0
    for p in players:
        imp = p[value_key]
        if imp <= 0.0:
            continue
        if p["pos"] == "QB" and imp >= 1.0:
            if imp <= best_qb:
                imp = 0.25
            else:
                if best_qb > 0.0:
                    total -= best_qb - 0.25
                best_qb = imp
        total += imp
    return round(total, 3)


# ---------------------------------------------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------------------------------------------
def _build() -> tuple[list[dict[str, Any]], dict[int, pl.DataFrame], dict[str, Any]]:
    data = nr.prepare_dataset()
    comps = tr._components_prep()
    games = data["games"]
    by_season: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for g in games:
        by_season[g["season"]].append(g)
    teams = sorted({g["home_team"] for g in games} | {g["away_team"] for g in games})
    sa_map = {s: nr.SeasonArrays(sorted(gs, key=lambda x: (x["week"], x["game_id"])), teams) for s, gs in by_season.items()}
    rest = {
        str(r["game_id"]): (r.get("home_rest"), r.get("away_rest"))
        for r in nr._load_games().select(["game_id", "home_rest", "away_rest"]).to_dicts()
    }
    hl, a, rho, mu, lam, k, hfa = (
        NFL_POINTS_RIDGE_HALF_LIFE_WEEKS, NFL_POINTS_RIDGE_ALPHA, NFL_PRESEASON_CARRYOVER, NFL_PRESEASON_MARKET_WEIGHT,
        NFL_POINTS_MARGIN_WEIGHT, NFL_POINTS_EPA_SCALE, NFL_POINTS_HFA,
    )
    pbp_by_season: dict[int, pl.DataFrame] = {}
    rows: list[dict[str, Any]] = []
    parity: list[float] = []
    for s in range(FIT_FIRST_SEASON, 2027):
        t0 = time.time()
        prev = [g for g in by_season.get(s - 1, []) if g["completed"]]
        m_r = nfl_preseason_prior(prev, 1.0, 0.0, alpha=a, half_life_weeks=hl, hfa=hfa)
        k_r = nfl_preseason_prior(prev, 1.0, 1.0, alpha=a, half_life_weeks=hl, hfa=hfa)
        pri = {t: rho * ((1.0 - mu) * m_r.get(t, 0.0) + mu * k_r.get(t, m_r.get(t, 0.0))) for t in set(m_r) | set(k_r)}
        sa = sa_map[s]
        pr = nr.replay_season(sa, pri, a, hl, lam, k, hfa)
        pbp = nr._load_pbp(s)
        pbp_by_season[s] = pbp
        usage = season_usage(pbp, sorted({int(g["week"]) for g in sa.games}))
        qb_prod = pbp.filter((pl.col("season_type") == "REG") & pl.col("posteam").is_not_null()).select(
            ["posteam", "week", "passer_player_name", "qb_dropback"]
        )
        inj = nr._load_injuries(s)
        inj_by: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
        if inj is not None:
            for r in inj.filter(pl.col("report_status").is_in(["Out", "Doubtful", "Questionable"])).to_dicts():
                if r.get("week") is not None:
                    inj_by[(int(r["week"]), nfl_franchise_key(r.get("team")))].append(r)
        prod_usage_cache: dict[int, dict[str, Any]] = {}
        for gi, g in enumerate(sa.games):
            c = comps.get(g["game_id"], {})
            if not g["completed"] or "fair_total" not in c or g["total_line"] is None or g["spread_line"] is None:
                continue
            wk = int(g["week"])
            if wk not in prod_usage_cache:
                prod_usage_cache[wk] = nr._qb_usage_before(qb_prod, wk)
            sides = {}
            for side, team in (("h", g["home_team"]), ("a", g["away_team"])):
                plist = []
                for r in inj_by.get((wk, team), []):
                    pos = nr.INJ_POS_MAP.get(str(r.get("position") or "").upper(), str(r.get("position") or "").upper())
                    pv = estimate_nfl_injury_impact(
                        pos, str(r.get("report_status") or ""), "", True,
                        injury_type=str(r.get("report_primary_injury") or ""), player_name=str(r.get("full_name") or ""),
                        report_age_days=None, team_qb_usage=prod_usage_cache[wk].get(team),
                    )
                    if pv > 0.0:
                        plist.append({"pos": pos, "status": str(r.get("report_status")), "name": str(r.get("full_name") or ""), "prod": pv})
                sides[side] = plist
                parity.append(abs(team_impact(plist, "prod") - float(g[f"inj_{side}"])))
            hr, ar = rest.get(g["game_id"], (None, None))
            rm, rt = nfl_rest_adjustments(hr, ar)
            rows.append({
                "g": g, "season": s, "week": wk, "block": f"{s}_W{wk:02d}", "usage_week": wk,
                "players_h": sides["h"], "players_a": sides["a"],
                "ridge_margin": float(pr[gi]) + rm,
                "total_no_injflag": c["fair_total"] - c["inj_total_adj"] + rt,
                "act_margin": g["home_score"] - g["away_score"], "act_total": g["home_score"] + g["away_score"],
                "spread_line": g["spread_line"], "total_line": g["total_line"],
                "home_team": g["home_team"], "away_team": g["away_team"],
            })
        for r in rows:
            if r["season"] == s:
                r["_usage"] = usage[r["usage_week"]]
        print(f"season {s}: {sum(1 for r in rows if r['season'] == s)} games ({time.time() - t0:.0f}s)", flush=True)
    return rows, pbp_by_season, {"prod_injury_replica_vs_prep_max_abs": round(float(max(parity)), 4), "n_team_games": len(parity)}


NONQB_KEYS = ("kappa", "rel_cap", "nu", "decay")
QB_KEYS = ("lam", "q_hi")


def _sub(cfg: dict[str, Any], keys: tuple[str, ...]) -> tuple[Any, ...]:
    return tuple(cfg[k] for k in keys)


def nonqb_sums(rows: list[dict[str, Any]], cfg: dict[str, Any] | None) -> tuple[np.ndarray, np.ndarray]:
    out = []
    for side in ("h", "a"):
        out.append(np.array([
            sum((nonqb_value(p, cfg) if cfg else p["prod"]) for p in r[f"players_{side}"] if p["pos"] != "QB") for r in rows
        ]))
    return out[0], out[1]


def qb_aggs(rows: list[dict[str, Any]], cfg: dict[str, Any] | None, league: tuple[float, float] | None) -> tuple[np.ndarray, np.ndarray]:
    out = []
    for side in ("h", "a"):
        vals = []
        for r in rows:
            qbs = [{"pos": "QB", "v": (qb_value(p, cfg, league) if cfg else p["prod"])} for p in r[f"players_{side}"] if p["pos"] == "QB"]
            vals.append(team_impact(qbs, "v"))
        out.append(np.array(vals))
    return out[0], out[1]


def _margins(rows: list[dict[str, Any]], h: np.ndarray, a: np.ndarray) -> np.ndarray:
    hc = np.round(np.clip(h, 0.0, MAX_NFL_INJURY_CAP), 2)
    ac = np.round(np.clip(a, 0.0, MAX_NFL_INJURY_CAP), 2)
    return np.array([r["ridge_margin"] for r in rows]) + np.round(NFL_INJURY_SPREAD_WEIGHT * (ac - hc), 2)


def _apply(rows: list[dict[str, Any]], inj_h: np.ndarray, inj_a: np.ndarray, mk: str, tk: str) -> None:
    for r, h, a in zip(rows, inj_h, inj_a):
        hc = round(min(max(0.0, h), MAX_NFL_INJURY_CAP), 2)
        ac = round(min(max(0.0, a), MAX_NFL_INJURY_CAP), 2)
        r[mk] = r["ridge_margin"] + round(NFL_INJURY_SPREAD_WEIGHT * (ac - hc), 2)
        r[tk] = round(r["total_no_injflag"] + (-1.5 if (hc >= 3.0 or ac >= 3.0) else 0.0), 1)


def run(write_json: bool = True) -> dict[str, Any]:
    t0 = time.time()
    rows, pbp_by_season, parity = _build()
    assert parity["prod_injury_replica_vs_prep_max_abs"] <= 0.01, parity
    for r in rows:
        for side, team in (("h", r["home_team"]), ("a", r["away_team"])):
            for p in r[f"players_{side}"]:
                p["feat"] = player_features(p["pos"], p["name"], team, r["_usage"], p["prod"])
    nq_prod = nonqb_sums(rows, None)
    qb_prod = qb_aggs(rows, None, None)
    _apply(rows, nq_prod[0] + qb_prod[0], nq_prod[1] + qb_prod[1], "prod_margin", "prod_total")

    # League QB constants per fold (training seasons only); a test season uses the constants of its fold
    fold_league = {s: qb_league_constants(pbp_by_season, list(range(FIT_FIRST_SEASON, s))) for s in TEST_SEASONS}
    all_league = qb_league_constants(pbp_by_season, list(range(FIT_FIRST_SEASON, 2027)))

    feats = [p["feat"]["kind"] for r in rows for p in r["players_h"] + r["players_a"]]
    phase_a = {
        "n_games": len(rows),
        "injury_rows_with_impact": len(feats),
        "feature_kind_counts": {k: feats.count(k) for k in sorted(set(feats))},
        "nonqb_flat_values": {
            str(v): sum(1 for r in rows for p in r["players_h"] + r["players_a"] if p["pos"] != "QB" and p["prod"] == v)
            for v in sorted({p["prod"] for r in rows for p in r["players_h"] + r["players_a"] if p["pos"] != "QB"})
        },
        "rel_quantiles_nonqb": [
            round(float(x), 3) for x in np.quantile(
                [p["feat"]["rel"] for r in rows for p in r["players_h"] + r["players_a"] if p["feat"]["kind"] == "rel"], [0.1, 0.25, 0.5, 0.75, 0.9]
            )
        ],
        "league_qb_epa_per_dropback_all_vs_backup_2018_2026": [round(all_league[0], 4), round(all_league[1], 4)],
    }

    nq_cfgs = sorted({_sub(c, NONQB_KEYS) for c in GRID})
    qb_cfgs = sorted({_sub(c, QB_KEYS) for c in GRID})
    nq_cache = {k: nonqb_sums(rows, dict(zip(NONQB_KEYS, k))) for k in nq_cfgs}
    print(f"non-QB sums done ({time.time() - t0:.0f}s)", flush=True)

    arms = {"A_outcome": "act_margin", "B_market": "spread_line"}
    folds: dict[str, dict[str, Any]] = {a: {} for a in arms}
    abl: dict[str, dict[str, dict[str, Any]]] = {a: {"qb": {}, "nonqb": {}} for a in arms}
    season_arr = np.array([r["season"] for r in rows])
    targets = {arm: np.array([r[t] for r in rows]) for arm, t in arms.items()}
    for s in TEST_SEASONS:
        qb_cache = {k: qb_aggs(rows, dict(zip(QB_KEYS, k)), fold_league[s]) for k in qb_cfgs}
        tr_m = (season_arr >= FIT_FIRST_SEASON) & (season_arr < s)
        te_idx = [i for i in range(len(rows)) if season_arr[i] == s]
        for part in ("both", "qb", "nonqb"):
            best: dict[str, tuple[float, dict[str, Any], np.ndarray, np.ndarray]] = {}
            nq_opts = nq_cfgs if part in ("both", "nonqb") else [None]
            qb_opts = qb_cfgs if part in ("both", "qb") else [None]
            for nk in nq_opts:
                nh, na = nq_cache[nk] if nk else nq_prod
                for qk in qb_opts:
                    qh, qa = qb_cache[qk] if qk else qb_prod
                    h, a = nh + qh, na + qa
                    marg = _margins(rows, h, a)
                    for arm in arms:
                        mae = float(np.mean(np.abs(marg[tr_m] - targets[arm][tr_m])))
                        if arm not in best or mae < best[arm][0]:
                            cfg = {**(dict(zip(NONQB_KEYS, nk)) if nk else {}), **(dict(zip(QB_KEYS, qk)) if qk else {})}
                            best[arm] = (mae, cfg, h, a)
            for arm in arms:
                mae, cfg, h, a = best[arm]
                key = arm if part == "both" else f"{arm}_{part}"
                _apply([rows[i] for i in te_idx], h[te_idx], a[te_idx], f"{key}_margin", f"{key}_total")
                if part == "both":
                    folds[arm][str(s)] = {"config": cfg, "train_mae": round(mae, 4), "league_qb": [round(x, 4) for x in fold_league[s]]}
                else:
                    abl[arm][part][str(s)] = cfg
        print(f"fold {s} done ({time.time() - t0:.0f}s)", flush=True)

    # Control (diagnostic, not a ship candidate): flat non-QB multiplier without any quality signal, nested the same
    # way (B-style selection by MAE vs close), to tell a quality effect from a pure level effect.
    flat_scales = (0.25, 0.5, 0.75, 1.0)
    flat_cache = {
        k: tuple(np.array([sum(p["prod"] * (k if p["pos"] != "QB" else 1.0) for p in r[f"players_{sd}"] if p["pos"] != "QB") for r in rows]) for sd in ("h", "a"))
        for k in flat_scales
    }
    flat_folds: dict[str, float] = {}
    for s in TEST_SEASONS:
        tr_m = (season_arr >= FIT_FIRST_SEASON) & (season_arr < s)
        te_idx = [i for i in range(len(rows)) if season_arr[i] == s]
        best_k = min(flat_scales, key=lambda k: float(np.mean(np.abs(
            _margins(rows, flat_cache[k][0] + qb_prod[0], flat_cache[k][1] + qb_prod[1])[tr_m] - targets["B_market"][tr_m]))))
        flat_folds[str(s)] = best_k
        _apply([rows[i] for i in te_idx], (flat_cache[best_k][0] + qb_prod[0])[te_idx], (flat_cache[best_k][1] + qb_prod[1])[te_idx], "flat_margin", "flat_total")

    test_rows = [r for r in rows if r["season"] in TEST_SEASONS]
    base = ("prod_margin", "prod_total")
    ship_metrics = (
        "spread_mae_vs_close", "spread_mae_vs_final", "total_mae_vs_close", "total_mae_vs_final",
        "ml_brier", "cover_brier", "over_brier",
    )
    harm_metrics = ship_metrics + ("ml_logloss", "cover_logloss", "over_logloss")
    def _gate(cand: tuple[str, str]) -> dict[str, Any]:
        pooled = er._compare(test_rows, cand, base)
        per_season = {str(s): er._compare([r for r in test_rows if r["season"] == s], cand, base) for s in TEST_SEASONS}
        improved = [m for m in ship_metrics if m in pooled and pooled[m]["significant"] and pooled[m]["delta"] < 0]
        consistent = [m for m in improved if sum(1 for v in per_season.values() if m in v and v[m]["delta"] <= 0.0) >= 4]
        worse = [m for m in harm_metrics if m in pooled and pooled[m]["significant"] and pooled[m]["delta"] > 0]
        return {
            "pooled_vs_prod": pooled,
            "per_season_vs_prod": per_season,
            "gate": {"improved": improved, "consistent_4_of_6": consistent, "worse": worse, "passes": bool(consistent and not worse)},
        }

    results: dict[str, Any] = {}
    shippable: list[tuple[str, str]] = []
    for arm in arms:
        both = _gate((f"{arm}_margin", f"{arm}_total"))
        comp = {part: _gate((f"{arm}_{part}_margin", f"{arm}_{part}_total")) for part in ("qb", "nonqb")}
        # Component guard: the combined change ships only if neither component alone is significantly worse
        comp_worse = {part: comp[part]["gate"]["worse"] for part in comp if comp[part]["gate"]["worse"]}
        both["gate"]["component_worse"] = comp_worse
        both["gate"]["passes"] = bool(both["gate"]["passes"] and not comp_worse)
        cand = (f"{arm}_margin", f"{arm}_total")
        affected = [r for r in test_rows if abs(r[cand[0]] - r["prod_margin"]) > 1e-9]
        results[arm] = {
            "selection_target": arms[arm],
            "folds": folds[arm],
            **both,
            "affected_games_vs_prod": er._compare(affected, cand, base) if affected else {"n_games": 0},
            "component_qb_only": {**comp["qb"], "folds": abl[arm]["qb"]},
            "component_nonqb_only": {**comp["nonqb"], "folds": abl[arm]["nonqb"]},
        }
        for variant, res in (("both", both), ("qb", comp["qb"]), ("nonqb", comp["nonqb"])):
            if res["gate"]["passes"]:
                shippable.append((arm, variant))
        print(f"{arm}: both {both['gate']} | qb {comp['qb']['gate']} | nonqb {comp['nonqb']['gate']} ({time.time() - t0:.0f}s)", flush=True)

    test_rows_all = [r for r in rows if r["season"] in TEST_SEASONS]
    control = {
        "description": "non-QB flat multiplier (no quality), nested by MAE vs close; QB at production",
        "folds": flat_folds,
        "flat_vs_prod": {m: v for m, v in er._compare(test_rows_all, ("flat_margin", "flat_total"), base).items()
                         if m in ("n_games", "spread_mae_vs_close", "spread_mae_vs_final", "cover_brier", "ml_brier")},
        "nonqb_quality_vs_flat": {m: v for m, v in er._compare(test_rows_all, ("B_market_nonqb_margin", "B_market_nonqb_total"), ("flat_margin", "flat_total")).items()
                                  if m in ("n_games", "spread_mae_vs_close", "spread_mae_vs_final", "cover_brier", "ml_brier")},
    }
    print("control", {k: (v["delta"], v["ci_95"]) for k, v in control["nonqb_quality_vs_flat"].items() if isinstance(v, dict)}, flush=True)

    # Conservative post-hoc checks (they can only reject, never ship): (1) the improvement must stay significant
    # under Bonferroni across the 6 arm x variant candidates; (2) a non-QB quality variant must beat the flat-level
    # control, otherwise its gain is a level effect, not the requested quality distinction.
    n_tests = len(arms) * 3
    alpha_b = 0.05 / n_tests

    def _bonf(cand: tuple[str, str], metric: str) -> list[float]:
        lc = {**er._losses(test_rows_all, *cand), **er._ml_losses(test_rows_all, *cand)}[metric]
        lb = {**er._losses(test_rows_all, *base), **er._ml_losses(test_rows_all, *base)}[metric]
        ok = ~np.isnan(lc) & ~np.isnan(lb)
        diffs = (lc - lb)[ok]
        blocks = [r["block"] for r, o in zip(test_rows_all, ok) if o]
        by: dict[str, list[int]] = defaultdict(list)
        for i, b in enumerate(blocks):
            by[b].append(i)
        keys = sorted(by)
        sums = np.array([float(np.sum(diffs[by[k]])) for k in keys])
        cnts = np.array([len(by[k]) for k in keys], dtype=np.float64)
        ix = np.random.default_rng(7).integers(0, len(keys), size=(4000, len(keys)))
        boots = sums[ix].sum(axis=1) / cnts[ix].sum(axis=1)
        lo, hi = np.percentile(boots, [100 * alpha_b / 2, 100 * (1 - alpha_b / 2)])
        return [round(float(lo), 4), round(float(hi), 4)]

    post_hoc: dict[str, Any] = {"n_tests": n_tests, "bonferroni_alpha": round(alpha_b, 5), "candidates": {}}
    robust: list[tuple[str, str]] = []
    for arm, variant in shippable:
        res = results[arm] if variant == "both" else results[arm][f"component_{variant}_only"]
        cand = (f"{arm}_margin", f"{arm}_total") if variant == "both" else (f"{arm}_{variant}_margin", f"{arm}_{variant}_total")
        bonf = {m: _bonf(cand, m) for m in res["gate"]["consistent_4_of_6"]}
        survives = any(ci[1] < 0.0 for ci in bonf.values())
        beats_flat = True
        if variant == "nonqb":
            q_vs_f = control["nonqb_quality_vs_flat"]
            beats_flat = any(q_vs_f[m]["significant"] and q_vs_f[m]["delta"] < 0 for m in res["gate"]["consistent_4_of_6"] if m in q_vs_f)
        post_hoc["candidates"][f"{arm}/{variant}"] = {"bonferroni_ci": bonf, "survives_bonferroni": survives, "beats_flat_level_control": beats_flat}
        if survives and beats_flat:
            robust.append((arm, variant))
    print("post-hoc", post_hoc, flush=True)
    shippable = robust

    def _brier_key(av: tuple[str, str]) -> tuple[int, float]:
        arm, variant = av
        res = results[arm] if variant == "both" else results[arm][f"component_{variant}_only"]
        pooled = res["pooled_vs_prod"]
        return (0 if variant == "both" else 1, pooled["ml_brier"]["cand"] + pooled["cover_brier"]["cand"])

    if shippable:
        sel_arm, sel_variant = min(shippable, key=_brier_key)
        sel = sel_arm
        decision = "ship"
        qb_all = {k: qb_aggs(rows, dict(zip(QB_KEYS, k)), all_league) for k in qb_cfgs}
        nq_opts = nq_cfgs if sel_variant in ("both", "nonqb") else [None]
        qb_opts = qb_cfgs if sel_variant in ("both", "qb") else [None]
        best_all = None
        for nk in nq_opts:
            nh, na = nq_cache[nk] if nk else nq_prod
            for qk in qb_opts:
                qh, qa = qb_all[qk] if qk else qb_prod
                mae = float(np.mean(np.abs(_margins(rows, nh + qh, na + qa) - targets[sel])))
                if best_all is None or mae < best_all[0]:
                    best_all = (mae, {**(dict(zip(NONQB_KEYS, nk)) if nk else {}), **(dict(zip(QB_KEYS, qk)) if qk else {})})
        assert best_all is not None
        consts = {"variant": sel_variant, "config": best_all[1]}
        if sel_variant in ("both", "qb"):
            consts.update(league_qb_epa_per_dropback=round(all_league[0], 4), league_backup_qb_epa_per_dropback=round(all_league[1], 4))
    else:
        sel, sel_variant, decision, consts = None, None, "rejected", None
    reasons = []
    for a in arms:
        for label, res in (("both", results[a]), ("qb", results[a]["component_qb_only"]), ("nonqb", results[a]["component_nonqb_only"])):
            g = res["gate"]
            reasons.append(f"{a}/{label}: passes={g['passes']}, improved={g['improved']}, consistent={g['consistent_4_of_6']}, worse={g['worse']}"
                           + (f", component_worse={g['component_worse']}" if g.get("component_worse") else ""))
    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": (
            "NFL injury impact by player quality: non-QB value scaled by play-by-play usage share vs the team's "
            "regulars (games appeared = snaps proxy, no snap counts in play-by-play), QB value = EPA/dropback vs "
            "replacement x dropbacks/game; nested walk-forward 2021-2026 on top of the production fair line"
        ),
        "decision": decision,
        "selected_arm": sel,
        "selected_variant": sel_variant,
        "selected_constants": consts,
        "gate": {
            "rule": (
                "pooled 95% CI < 0 on an MAE/Brier, Delta <= 0 in >= 4/6 seasons, nothing significantly worse; the "
                "combined change additionally requires that neither component alone (QB-only / non-QB-only, nested "
                "with the other at production) is significantly worse; prefer combined, then lower ML + cover Brier; post hoc (reject-only): significant under Bonferroni across the 6 arm x variant candidates and, for the non-QB quality variant, better than a flat non-QB level control"
            ),
            "shippable": [list(x) for x in shippable],
            "post_hoc_checks": post_hoc,
            "reasons": reasons,
        },
        "parity": parity,
        "grid": {"n_configs": len(GRID), "kappa": [0.5, 1.0, 1.5], "rel_cap": [1.5, 2.5], "nu": [0.25, 0.5],
                 "decay": [False, True], "lam": [0.5, 0.75, 1.0], "q_hi": [3.0, 4.5], "qb_shrink_k": QB_SHRINK_K,
                 "qb_min_dropbacks": QB_MIN_DROPBACKS, "qb_floor": QB_FLOOR, "top_k": TOP_K},
        "baseline": "production: points ridge replay + 0.5 x capped injury diff (production estimator) + rest; legacy totals + rest with the >= 3.0 injury flag",
        "spread_clv_note": "n/a: no historical NFL spread openers cached (games.csv has closing lines only)",
        "test_seasons": list(TEST_SEASONS),
        "phase_a": phase_a,
        "control_flat_nonqb_scale": control,
        "arms": results,
        "runtime_s": round(time.time() - t0, 1),
    }
    out = nr._clean_json(out)
    if write_json:
        OUT_JSON.write_text(json.dumps(out, indent=2))
        print(f"wrote {OUT_JSON}")
    return out


if __name__ == "__main__":
    res = run()
    print(json.dumps({k: res[k] for k in ("decision", "selected_arm", "selected_variant", "selected_constants", "gate", "parity")}, indent=2))
    for arm, v in res["arms"].items():
        for lab, rr in (("both", v), ("qb-only", v["component_qb_only"]), ("nonqb-only", v["component_nonqb_only"])):
            print(arm, lab, {m: (x["delta"], x["ci_95"]) for m, x in rr["pooled_vs_prod"].items() if isinstance(x, dict)})
