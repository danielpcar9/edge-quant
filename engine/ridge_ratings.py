"""Opponent-Adjusted Bayesian Ridge Ratings (pure NumPy) for NFL EPA/play and NBA Net Rating."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


def solve_nfl_bayesian_epa(
    matchup_rows: list[dict[str, object]],
    alpha: float = 1.0,
) -> dict[str, tuple[float, float]]:
    """
    Estimate opponent-adjusted (off_epa, def_epa) per NFL team via weighted Bayesian Ridge:
        y_k (offense i vs defense j) = mu + off_i + def_j + eps
    where alpha is the Gaussian Bayesian prior precision pulling low-sample teams toward 0.

    Returns dict[team_abbr] -> (adj_off_epa, adj_def_epa) where higher off_epa is better
    and lower (more negative) def_epa allowed is better.
    """
    if not matchup_rows:
        return {}

    teams = sorted(
        {str(r["off_team"]) for r in matchup_rows} | {str(r["def_team"]) for r in matchup_rows}
    )
    n_teams = len(teams)
    if n_teams < 2:
        return {}

    idx_map = {t: i for i, t in enumerate(teams)}
    n_obs = len(matchup_rows)
    # Parameters: [off_0..off_{T-1}, def_0..def_{T-1}, intercept]
    p = 2 * n_teams + 1
    X = np.zeros((n_obs, p), dtype=np.float64)
    y = np.zeros(n_obs, dtype=np.float64)
    w = np.ones(n_obs, dtype=np.float64)

    for k, row in enumerate(matchup_rows):
        oi = idx_map[str(row["off_team"])]
        di = idx_map[str(row["def_team"])]
        X[k, oi] = 1.0
        X[k, n_teams + di] = 1.0
        X[k, -1] = 1.0
        y[k] = float(row["epa"])
        w[k] = float(row.get("weight", 1.0))

    # Weighted Ridge: (X^T W X + R) beta = X^T W y (do not penalize global intercept)
    Xw = X * w[:, None]
    A = Xw.T @ X
    reg = np.full(p, alpha, dtype=np.float64)
    reg[-1] = 1e-6
    A += np.diag(reg)
    b = Xw.T @ y

    beta = np.linalg.solve(A, b)
    mu = float(beta[-1])
    off_vals = beta[:n_teams]
    def_vals = beta[n_teams : 2 * n_teams]

    # Center ratings around league mean mu so off_epa and def_epa remain on the exact EPA/play scale
    off_adj = off_vals - float(np.mean(off_vals)) + mu
    def_adj = def_vals - float(np.mean(def_vals)) + mu

    return {
        team: (round(float(off_adj[i]), 4), round(float(def_adj[i]), 4))
        for i, team in enumerate(teams)
    }


def solve_nba_bayesian_net_rating(
    gamelog_df: pd.DataFrame,
    alpha: float = 1.5,
    recent_games: int = 10,
    three_pt_luck_weight: float = 0.60,
) -> dict[str, float]:
    """
    Estimate opponent-adjusted NBA Net Rating (points per ~100 possessions) via weighted Bayesian Ridge
    directly from nba_api LeagueGameFinder regular-season game logs (controlling for HCA, SOS,
    and 3PT shooting-luck variance — validated OOS across 2024-27 regular seasons).
    """
    if gamelog_df is None or gamelog_df.empty:
        return {}

    required = {"GAME_ID", "TEAM_NAME", "MATCHUP", "PLUS_MINUS"}
    if not required.issubset(set(gamelog_df.columns)):
        return {}

    df = gamelog_df.copy()
    # Filter out preseason ('001...') and exhibition games if present — only regular season ('002...') or playoffs ('004...')
    gid_str = df["GAME_ID"].astype(str)
    if gid_str.str.startswith("002").any():
        df = df[gid_str.str.startswith("002") | gid_str.str.startswith("004")].copy()
    if "GAME_DATE" in df.columns:
        df["_dt"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
        df = df.sort_values("_dt")

    # Compute league-wide 3PT% for shooting-luck regression when FG3M & FG3A are available
    use_3pt_luck = (
        three_pt_luck_weight > 0.0
        and {"FG3M", "FG3A"}.issubset(set(df.columns))
        and float(pd.to_numeric(df["FG3A"], errors="coerce").fillna(0.0).sum()) > 100.0
    )
    lg_3p_pct = 0.36
    if use_3pt_luck:
        fg3m_sum = float(pd.to_numeric(df["FG3M"], errors="coerce").fillna(0.0).sum())
        fg3a_sum = float(pd.to_numeric(df["FG3A"], errors="coerce").fillna(0.0).sum())
        lg_3p_pct = max(0.30, min(0.42, fg3m_sum / max(1.0, fg3a_sum)))

    # Pair home & away rows by GAME_ID while preserving chronological GAME_DATE order (NBA Cup IDs can be out of date order)
    matchups: list[tuple[str, str, float, float]] = []
    grouped = df.groupby("GAME_ID", sort=False)
    game_order = list(grouped.groups.keys())
    total_games = max(1, len(game_order))

    for g_idx, (_, grp) in enumerate(grouped):
        if len(grp) != 2:
            continue
        home_rows = grp[grp["MATCHUP"].astype(str).str.contains(" vs. ", regex=False)]
        away_rows = grp[grp["MATCHUP"].astype(str).str.contains(" @ ", regex=False)]
        if len(home_rows) != 1 or len(away_rows) != 1:
            continue
        h_row = home_rows.iloc[0]
        a_row = away_rows.iloc[0]
        if pd.isna(h_row["PLUS_MINUS"]):
            continue
        margin = float(h_row["PLUS_MINUS"])
        if use_3pt_luck and not (
            pd.isna(h_row["FG3M"]) or pd.isna(h_row["FG3A"]) or pd.isna(a_row["FG3M"]) or pd.isna(a_row["FG3A"])
        ):
            h_luck = 3.0 * (float(h_row["FG3M"]) - lg_3p_pct * float(h_row["FG3A"]))
            a_luck = 3.0 * (float(a_row["FG3M"]) - lg_3p_pct * float(a_row["FG3A"]))
            margin -= three_pt_luck_weight * (h_luck - a_luck)
        # Recency weight: games in the most recent third of the season get up to 2.0x weight
        recency_ratio = g_idx / total_games
        weight = 2.0 if recency_ratio >= 0.55 else 1.0
        matchups.append(
            (
                str(h_row["TEAM_NAME"]),
                str(a_row["TEAM_NAME"]),
                margin,
                weight,
            )
        )

    if len(matchups) < 10:
        return {}

    teams = sorted({m[0] for m in matchups} | {m[1] for m in matchups})
    n_teams = len(teams)
    idx_map = {t: i for i, t in enumerate(teams)}

    # Model: home_margin = r_home - r_away + hca
    p = n_teams + 1
    X = np.zeros((len(matchups), p), dtype=np.float64)
    y = np.zeros(len(matchups), dtype=np.float64)
    w = np.ones(len(matchups), dtype=np.float64)

    for k, (h_team, a_team, margin, wt) in enumerate(matchups):
        X[k, idx_map[h_team]] = 1.0
        X[k, idx_map[a_team]] = -1.0
        X[k, -1] = 1.0  # Home-court intercept
        y[k] = margin
        w[k] = wt

    Xw = X * w[:, None]
    A = Xw.T @ X
    reg = np.full(p, alpha, dtype=np.float64)
    reg[-1] = 1e-6
    A += np.diag(reg)
    b = Xw.T @ y

    beta = np.linalg.solve(A, b)
    ratings = beta[:n_teams] - float(np.mean(beta[:n_teams]))

    return {team: round(float(ratings[i]), 2) for i, team in enumerate(teams)}


def solve_nba_bayesian_off_def_pace(
    gamelog_df: pd.DataFrame,
    alpha: float = 10.0,
) -> dict[str, tuple[float, float, float]]:
    """
    Estimate opponent-adjusted (adj_off_rtg, adj_def_rtg, adj_pace) per NBA team via weighted Bayesian Ridge
    directly from nba_api LeagueGameFinder regular-season game logs so totals also control for SOS.
    """
    if gamelog_df is None or gamelog_df.empty:
        return {}

    required = {"GAME_ID", "TEAM_NAME", "MATCHUP", "PTS", "FGA", "FTA", "OREB", "TOV", "MIN"}
    if not required.issubset(set(gamelog_df.columns)):
        return {}

    df = gamelog_df.copy()
    gid_str = df["GAME_ID"].astype(str)
    if gid_str.str.startswith("002").any():
        df = df[gid_str.str.startswith("002") | gid_str.str.startswith("004")].copy()
    if "GAME_DATE" in df.columns:
        df["_dt"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
        df = df.sort_values("_dt")

    df["_poss"] = (
        df["FGA"].astype(float)
        - df["OREB"].astype(float)
        + df["TOV"].astype(float)
        + 0.44 * df["FTA"].astype(float)
    )

    matchups: list[tuple[str, str, float, float, float, float]] = []
    grouped = df.groupby("GAME_ID", sort=False)
    total_games = max(1, len(grouped))

    for g_idx, (_, grp) in enumerate(grouped):
        if len(grp) != 2:
            continue
        home_rows = grp[grp["MATCHUP"].astype(str).str.contains(" vs. ", regex=False)]
        away_rows = grp[grp["MATCHUP"].astype(str).str.contains(" @ ", regex=False)]
        if len(home_rows) != 1 or len(away_rows) != 1:
            continue
        h_row = home_rows.iloc[0]
        a_row = away_rows.iloc[0]
        game_poss = (float(h_row["_poss"]) + float(a_row["_poss"])) / 2.0
        mins = max(200.0, float(h_row["MIN"] or 240.0))
        if game_poss < 70.0:
            continue
        pace_48 = game_poss * (240.0 / mins)
        h_off = 100.0 * float(h_row["PTS"]) / game_poss
        a_off = 100.0 * float(a_row["PTS"]) / game_poss
        wt = 1.6 if (g_idx / total_games) >= 0.55 else 1.0
        matchups.append((str(h_row["TEAM_NAME"]), str(a_row["TEAM_NAME"]), h_off, a_off, pace_48, wt))

    if len(matchups) < 20:
        return {}

    teams = sorted({m[0] for m in matchups} | {m[1] for m in matchups})
    n = len(teams)
    idx_map = {t: i for i, t in enumerate(teams)}
    lg_rtg = float(np.mean([v for m in matchups for v in (m[2], m[3])]))
    lg_pace = float(np.mean([m[4] for m in matchups]))

    X_r = np.zeros((len(matchups) * 2, 2 * n), dtype=np.float64)
    y_r = np.zeros(len(matchups) * 2, dtype=np.float64)
    w_r = np.ones(len(matchups) * 2, dtype=np.float64)

    X_p = np.zeros((len(matchups), n), dtype=np.float64)
    y_p = np.zeros(len(matchups), dtype=np.float64)
    w_p = np.ones(len(matchups), dtype=np.float64)

    for k, (ht, at, h_off, a_off, pace_48, wt) in enumerate(matchups):
        hi, ai = idx_map[ht], idx_map[at]
        X_r[2 * k, hi] = 1.0
        X_r[2 * k, n + ai] = 1.0
        y_r[2 * k] = h_off - lg_rtg
        w_r[2 * k] = wt

        X_r[2 * k + 1, ai] = 1.0
        X_r[2 * k + 1, n + hi] = 1.0
        y_r[2 * k + 1] = a_off - lg_rtg
        w_r[2 * k + 1] = wt

        X_p[k, hi] = 0.5
        X_p[k, ai] = 0.5
        y_p[k] = pace_48 - lg_pace
        w_p[k] = wt

    Aw_r = X_r * np.sqrt(w_r)[:, None]
    sol_r = np.linalg.solve(Aw_r.T @ Aw_r + alpha * np.eye(2 * n), Aw_r.T @ (y_r * np.sqrt(w_r)))

    Aw_p = X_p * np.sqrt(w_p)[:, None]
    sol_p = np.linalg.solve(Aw_p.T @ Aw_p + alpha * np.eye(n), Aw_p.T @ (y_p * np.sqrt(w_p)))

    off_vals = sol_r[:n] - float(np.mean(sol_r[:n])) + lg_rtg
    def_vals = sol_r[n:] - float(np.mean(sol_r[n:])) + lg_rtg
    pace_vals = sol_p - float(np.mean(sol_p)) + lg_pace

    return {
        team: (round(float(off_vals[i]), 2), round(float(def_vals[i]), 2), round(float(pace_vals[i]), 2))
        for i, team in enumerate(teams)
    }


def solve_nba_espn_results_net_rating(
    results: list[dict[str, object]],
    team_pace: dict[str, float] | None = None,
    alpha: float = 10.0,
    half_life_days: float | None = None,
    three_pt_luck_weight: float = 0.60,
    min_games: int = 30,
) -> dict[str, float]:
    """
    Cloud-safe opponent-adjusted NBA Net Rating (points per 100 possessions) via weighted Bayesian Ridge
    fit on ESPN scoreboard final scores only (no stats.nba.com dependency):

        100 * (home_pts - away_pts - 3pt_luck) / game_poss = r_home - r_away + hca * (1 - is_neutral)

    `results` rows carry game_date ('YYYY-MM-DD'), home_team, away_team, home_score, away_score, is_neutral and
    optionally home_3pm/home_3pa/away_3pm/away_3pa (3PT shooting-luck regression at `three_pt_luck_weight`).
    `game_poss` is the mean of both teams' season pace from `team_pace` (league mean when unknown).
    Recency: exponential half-life in days relative to the latest game when `half_life_days` is set, else the
    production step weight (2.0x on the most recent 45% of games). Ratings are centered to sum zero.
    """
    rows: list[tuple[str, str, str, float, float, bool, tuple[float, float, float, float] | None]] = []
    t3m_sum = t3a_sum = 0.0
    for r in results:
        try:
            ht = str(r["home_team"])
            at = str(r["away_team"])
            gd = str(r["game_date"])[:10]
            hs = float(r["home_score"])  # type: ignore[arg-type]
            as_ = float(r["away_score"])  # type: ignore[arg-type]
        except (KeyError, TypeError, ValueError):
            continue
        if not ht or not at or ht == at or not np.isfinite(hs) or not np.isfinite(as_) or hs + as_ <= 0:
            continue
        three: tuple[float, float, float, float] | None = None
        try:
            vals = tuple(float(r[k]) for k in ("home_3pm", "home_3pa", "away_3pm", "away_3pa"))  # type: ignore[arg-type]
            if all(np.isfinite(v) and v >= 0.0 for v in vals):
                three = vals  # type: ignore[assignment]
                t3m_sum += vals[0] + vals[2]
                t3a_sum += vals[1] + vals[3]
        except (KeyError, TypeError, ValueError):
            three = None
        rows.append((gd, ht, at, hs, as_, bool(r.get("is_neutral") or False), three))

    if len(rows) < min_games:
        return {}

    lg_3p = max(0.30, min(0.42, t3m_sum / t3a_sum)) if t3a_sum > 100.0 else None
    pace_map = {str(k): float(v) for k, v in (team_pace or {}).items() if v is not None and float(v) > 70.0}
    lg_pace = float(np.mean(list(pace_map.values()))) if pace_map else 100.0

    rows.sort(key=lambda x: x[0])
    teams = sorted({x[1] for x in rows} | {x[2] for x in rows})
    n = len(teams)
    if n < 4:
        return {}
    idx = {t: i for i, t in enumerate(teams)}
    m = len(rows)
    X = np.zeros((m, n + 1), dtype=np.float64)
    y = np.zeros(m, dtype=np.float64)
    w = np.ones(m, dtype=np.float64)

    last_day = np.datetime64(rows[-1][0])
    for k, (gd, ht, at, hs, as_, neutral, three) in enumerate(rows):
        margin = hs - as_
        if three_pt_luck_weight > 0.0 and lg_3p is not None and three is not None:
            h3m, h3a, a3m, a3a = three
            margin -= three_pt_luck_weight * 3.0 * ((h3m - lg_3p * h3a) - (a3m - lg_3p * a3a))
        poss = (pace_map.get(ht, lg_pace) + pace_map.get(at, lg_pace)) / 2.0
        X[k, idx[ht]] = 1.0
        X[k, idx[at]] = -1.0
        X[k, n] = 0.0 if neutral else 1.0
        y[k] = 100.0 * margin / poss
        if half_life_days is not None and half_life_days > 0:
            age = float((last_day - np.datetime64(gd)) / np.timedelta64(1, "D"))
            w[k] = 0.5 ** (age / float(half_life_days))
        else:
            w[k] = 2.0 if (k / m) >= 0.55 else 1.0

    reg = np.full(n + 1, float(alpha), dtype=np.float64)
    reg[n] = 1e-6
    A = (X * w[:, None]).T @ X + np.diag(reg)
    b = (X * w[:, None]).T @ y
    beta = np.linalg.solve(A, b)
    ratings = beta[:n] - float(np.mean(beta[:n]))
    return {t: round(float(ratings[i]), 2) for i, t in enumerate(teams)}


def nba_ot48_factor(n_ot: object) -> float:
    """Scale of one final to 48 regulation minutes: 48 / (48 + 5 * n_ot); unknown (None) or 0 overtimes -> 1.0."""
    try:
        k = int(n_ot)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return 1.0
    return 48.0 / (48.0 + 5.0 * k) if k > 0 else 1.0


def build_nba_off_def_design(
    results: list[dict[str, object]],
    team_pace: dict[str, float] | None = None,
    three_pt_luck_weight: float = 0.60,
    ot48: bool = False,
) -> dict[str, object]:
    """
    Design of the cloud NBA totals SOS ridge from ESPN scoreboard finals: one row per (game, offense),

        y = 100 * (pts - luck_w * 3 * (3PM - lg_3p * 3PA)) / game_poss,   home = +1/2 (home offense), -1/2 (away),

    with home = 0 at neutral sites and game_poss = mean of both teams' season pace from `team_pace` (league mean when
    unknown), exactly as `solve_nba_espn_results_net_rating`. Rows lacking valid 3PT fields skip the luck term.
    Rows are ordered deterministically by (game_date, home_team, away_team).

    `ot48=True` (T3, scripts/eval_nba_totals_ot48_oos.py / eval_nba_totals_t1t3_joint_oos.py): every final with
    `n_ot` overtime periods has its points, 3PM and 3PA scaled by `nba_ot48_factor(n_ot)` and the design target `y`
    is re-leveled by a constant so its mean equals the unnormalized design's mean (league OT stays in the level; only
    per-team OT noise is removed). `n_ot` None/0 -> factor 1.0.
    """
    if ot48:
        raw = build_nba_off_def_design(results, team_pace, three_pt_luck_weight)
        scaled: list[dict[str, object]] = []
        for g in results:
            f = nba_ot48_factor(g.get("n_ot"))
            row = dict(g)
            for k in ("home_score", "away_score", "home_3pm", "home_3pa", "away_3pm", "away_3pa"):
                v = g.get(k)
                if v is not None:
                    try:
                        row[k] = float(v) * f  # type: ignore[arg-type]
                    except (TypeError, ValueError):
                        pass
            scaled.append(row)
        des = build_nba_off_def_design(scaled, team_pace, three_pt_luck_weight)
        y_raw = np.asarray(raw["y"], dtype=np.float64)
        y_n = np.asarray(des["y"], dtype=np.float64)
        if len(y_n):
            des["y"] = y_n + (float(y_raw.mean()) - float(y_n.mean()))
        return des
    parsed: list[tuple[str, str, str, float, float, bool, tuple[float, float, float, float] | None]] = []
    t3m_sum = t3a_sum = 0.0
    for r in results:
        try:
            ht = str(r["home_team"])
            at = str(r["away_team"])
            gd = str(r["game_date"])[:10]
            hs = float(r["home_score"])  # type: ignore[arg-type]
            as_ = float(r["away_score"])  # type: ignore[arg-type]
        except (KeyError, TypeError, ValueError):
            continue
        if not ht or not at or ht == at or not np.isfinite(hs) or not np.isfinite(as_) or hs + as_ <= 0:
            continue
        three: tuple[float, float, float, float] | None = None
        try:
            vals = tuple(float(r[k]) for k in ("home_3pm", "home_3pa", "away_3pm", "away_3pa"))  # type: ignore[arg-type]
            if all(np.isfinite(v) and v >= 0.0 for v in vals):
                three = vals  # type: ignore[assignment]
                t3m_sum += vals[0] + vals[2]
                t3a_sum += vals[1] + vals[3]
        except (KeyError, TypeError, ValueError):
            three = None
        parsed.append((gd, ht, at, hs, as_, bool(r.get("is_neutral") or False), three))

    parsed.sort(key=lambda x: (x[0], x[1], x[2]))
    lg_3p = max(0.30, min(0.42, t3m_sum / t3a_sum)) if t3a_sum > 100.0 else None
    pace_map = {str(k): float(v) for k, v in (team_pace or {}).items() if v is not None and float(v) > 70.0}
    lg_pace = float(np.mean(list(pace_map.values()))) if pace_map else 100.0
    teams = sorted({x[1] for x in parsed} | {x[2] for x in parsed})
    idx = {t: i for i, t in enumerate(teams)}
    m = len(parsed)
    o_i = np.zeros(2 * m, dtype=np.int64)
    d_i = np.zeros(2 * m, dtype=np.int64)
    home = np.zeros(2 * m, dtype=np.float64)
    y = np.zeros(2 * m, dtype=np.float64)
    age = np.zeros(2 * m, dtype=np.float64)
    order = np.zeros(2 * m, dtype=np.float64)
    last_day = np.datetime64(parsed[-1][0]) if parsed else None
    for k, (gd, ht, at, hs, as_, neutral, three) in enumerate(parsed):
        poss = (pace_map.get(ht, lg_pace) + pace_map.get(at, lg_pace)) / 2.0
        a_days = float((last_day - np.datetime64(gd)) / np.timedelta64(1, "D"))
        h3m, h3a, a3m, a3a = three if three is not None else (0.0, 0.0, 0.0, 0.0)
        sides = ((ht, at, hs, h3m, h3a, 0.5), (at, ht, as_, a3m, a3a, -0.5))
        for j, (o, d, pts, m3, a3, h_sign) in enumerate(sides):
            q = 2 * k + j
            adj = pts
            if three_pt_luck_weight > 0.0 and lg_3p is not None and three is not None:
                adj -= three_pt_luck_weight * 3.0 * (m3 - lg_3p * a3)
            o_i[q], d_i[q] = idx[o], idx[d]
            home[q] = 0.0 if neutral else h_sign
            y[q] = 100.0 * adj / poss
            age[q] = a_days
            order[q] = k / m
    return {"teams": teams, "o": o_i, "d": d_i, "home": home, "y": y, "age": age, "order": order, "n_games": m}


def fit_nba_off_def_design(
    design: dict[str, object],
    alpha: float = 5.0,
    half_life_days: float | None = None,
    min_games: int = 30,
    opponent_adjusted: bool = True,
) -> dict[str, tuple[float, float]]:
    """
    Weighted ridge on `build_nba_off_def_design` rows: y = mu + off[o] + def[d] + h * home (off/def shrunk with
    `alpha`, mu/h ~unpenalized). Recency: exponential half-life in days relative to the latest game when set, else the
    production step weight (2.0x on the most recent 45% of games). Returns per team (mu + off, mu + def) in points per
    100 possessions at a neutral venue (the units of ESPN byteam off_metric/def_metric). `opponent_adjusted=False` is
    the audit control: offense-only and defense-only fits without the opponent term (recency/shrinkage, no SOS).
    """
    teams: list[str] = list(design["teams"])  # type: ignore[arg-type]
    n = len(teams)
    y = np.asarray(design["y"], dtype=np.float64)
    q = len(y)
    if int(design.get("n_games", q // 2)) < min_games or n < 4:  # type: ignore[call-overload]
        return {}
    age = np.asarray(design["age"], dtype=np.float64)
    if half_life_days is not None and half_life_days > 0:
        w = 0.5 ** (age / float(half_life_days))
    else:
        w = np.where(np.asarray(design["order"], dtype=np.float64) >= 0.55, 2.0, 1.0)
    rows = np.arange(q)
    home = np.asarray(design["home"], dtype=np.float64)

    def _fit(blocks: list[np.ndarray]) -> np.ndarray:
        p = 2 + n * len(blocks)
        X = np.zeros((q, p), dtype=np.float64)
        X[:, 0] = 1.0
        for b, ix in enumerate(blocks):
            X[rows, 1 + b * n + ix] = 1.0
        X[:, p - 1] = home
        reg = np.full(p, float(alpha), dtype=np.float64)
        reg[0] = 1e-6
        reg[p - 1] = 1e-6
        Xw = X * w[:, None]
        return np.linalg.solve(Xw.T @ X + np.diag(reg), Xw.T @ y)

    o_ix = np.asarray(design["o"], dtype=np.int64)
    d_ix = np.asarray(design["d"], dtype=np.int64)
    if opponent_adjusted:
        beta = _fit([o_ix, d_ix])
        mu = float(beta[0])
        off = beta[1 : 1 + n]
        dfn = beta[1 + n : 1 + 2 * n]
    else:
        b_o = _fit([o_ix])
        b_d = _fit([d_ix])
        mu = 0.5 * float(b_o[0] + b_d[0])
        off = b_o[1 : 1 + n] + (float(b_o[0]) - mu)
        dfn = b_d[1 : 1 + n] + (float(b_d[0]) - mu)
    return {t: (mu + float(off[i]), mu + float(dfn[i])) for i, t in enumerate(teams)}


def solve_nba_espn_results_off_def(
    results: list[dict[str, object]],
    team_pace: dict[str, float] | None = None,
    alpha: float = 5.0,
    half_life_days: float | None = None,
    three_pt_luck_weight: float = 0.60,
    min_games: int = 30,
    ot48: bool = False,
) -> dict[str, tuple[float, float]]:
    """
    Cloud-safe opponent-adjusted (SOS) NBA OffRtg/DefRtg (points per 100, neutral venue) via weighted Bayesian Ridge
    fit on ESPN scoreboard finals only (scores, 3PM/3PA, neutral flag, date) plus ESPN byteam team pace:

        100 * (pts - 3pt_luck) / game_poss = mu + off[offense] + def[defense] + h * (+1/2 home, -1/2 away)

    Selected by zero-leakage nested walk-forward (scripts/eval_nba_totals_sos_oos.py). Returns {} when there are
    fewer than `min_games` usable finals.
    """
    design = build_nba_off_def_design(results, team_pace=team_pace, three_pt_luck_weight=three_pt_luck_weight, ot48=ot48)
    return fit_nba_off_def_design(design, alpha=alpha, half_life_days=half_life_days, min_games=min_games)


def solve_nhl_bayesian_goal_ratings(
    matchups: list[dict[str, object]],
    alpha: float = 8.0,
) -> dict[str, tuple[float, float]]:
    """
    Estimate opponent-adjusted NHL (adj_off_goals_60, adj_def_goals_60) per team via weighted Bayesian Ridge:
        home_goals ~ mu + off_home + def_away + hia/2
        away_goals ~ mu + off_away + def_home - hia/2
    where higher off is better and lower def (goals allowed) is better.
    """
    if len(matchups) < 15:
        return {}

    teams = sorted(
        {str(m["home_team"]) for m in matchups} | {str(m["away_team"]) for m in matchups}
    )
    n = len(teams)
    if n < 4:
        return {}

    idx_map = {t: i for i, t in enumerate(teams)}
    all_goals = [float(v) for m in matchups for v in (m["home_goals"], m["away_goals"])]
    lg_avg = float(np.mean(all_goals))

    # Parameters: [off_0..off_{n-1}, def_0..def_{n-1}, hia_half]
    p = 2 * n + 1
    X = np.zeros((len(matchups) * 2, p), dtype=np.float64)
    y = np.zeros(len(matchups) * 2, dtype=np.float64)
    w = np.ones(len(matchups) * 2, dtype=np.float64)

    for k, m in enumerate(matchups):
        hi = idx_map[str(m["home_team"])]
        ai = idx_map[str(m["away_team"])]
        wt = float(m.get("weight", 1.0))

        X[2 * k, hi] = 1.0
        X[2 * k, n + ai] = 1.0
        X[2 * k, -1] = 1.0
        y[2 * k] = float(m["home_goals"]) - lg_avg
        w[2 * k] = wt

        X[2 * k + 1, ai] = 1.0
        X[2 * k + 1, n + hi] = 1.0
        X[2 * k + 1, -1] = -1.0
        y[2 * k + 1] = float(m["away_goals"]) - lg_avg
        w[2 * k + 1] = wt

    Xw = X * w[:, None]
    A = Xw.T @ X
    reg = np.full(p, alpha, dtype=np.float64)
    reg[-1] = 1e-4
    A += np.diag(reg)
    sol = np.linalg.solve(A, Xw.T @ y)

    off_vals = sol[:n] - float(np.mean(sol[:n])) + lg_avg
    def_vals = sol[n : 2 * n] - float(np.mean(sol[n : 2 * n])) + lg_avg

    return {
        team: (round(float(off_vals[i]), 3), round(float(def_vals[i]), 3))
        for i, team in enumerate(teams)
    }


# NFL points-ridge spread ratings (nested walk-forward OOS 2021-2026, scripts/eval_nfl_ratings_oos.py,
# validation/nfl_ratings_oos_results.json): chosen by MAE vs the closing spread, pooled weeks >= 3
# MAE vs close 3.06 -> 2.19 (6/6 seasons), MSE vs final margin improved, compression slope 0.57 -> 0.85.
NFL_POINTS_RIDGE_ALPHA = 8.0  # prior precision: the preseason prior weighs like ~8 games of evidence
NFL_POINTS_RIDGE_HALF_LIFE_WEEKS = 16.0  # recency applied ONCE (exponential half-life in weeks)
NFL_POINTS_MARGIN_WEIGHT = 0.5  # target = 0.5 * points margin + 0.5 * EPA_SCALE * offensive EPA sum differential
NFL_POINTS_EPA_SCALE = 1.2  # EPA -> points scale on the per-game offensive EPA sum differential
NFL_POINTS_HFA = 1.5  # home-field advantage in points (0.0 on neutral sites)
NFL_PRESEASON_CARRYOVER = 0.9  # preseason prior = 0.9 x previous-season rating
NFL_PRESEASON_MARKET_WEIGHT = 0.5  # previous-season rating = 50% margin ridge + 50% closing-spread ridge

# Relocated NFL franchises: nflverse games.csv keeps the historical abbreviation (OAK/SD/STL) while play-by-play
# already uses the current one, so carry-over priors must map them to a single franchise key.
NFL_FRANCHISE_ALIASES: dict[str, str] = {"OAK": "LV", "SD": "LAC", "STL": "LA"}


def nfl_franchise_key(abbr: object) -> str:
    key = str(abbr or "").strip().upper()
    return NFL_FRANCHISE_ALIASES.get(key, key)


def _nfl_float(value: object) -> float | None:
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def solve_nfl_points_ratings(
    games: list[dict[str, object]],
    prior: dict[str, float] | None = None,
    alpha: float = NFL_POINTS_RIDGE_ALPHA,
    half_life_weeks: float | None = NFL_POINTS_RIDGE_HALF_LIFE_WEEKS,
    margin_weight: float = NFL_POINTS_MARGIN_WEIGHT,
    epa_scale: float = NFL_POINTS_EPA_SCALE,
    hfa: float = NFL_POINTS_HFA,
    target_week: int | None = None,
    target: str = "margin",
) -> dict[str, float]:
    """
    Opponent-adjusted NFL power rating in POINTS via weighted Bayesian ridge on game margins:

        y_g - hfa * (1 - is_neutral) = r_home - r_away + eps
        y_g = margin_weight * (home_score - away_score)
              + (1 - margin_weight) * epa_scale * (home_off_epa_sum - away_off_epa_sum)      (target="margin")
        y_g = spread_line (closing expected home margin, nflverse sign: + = home favored)    (target="spread")

    Prior: ridge penalty alpha * sum_t (r_t - prior_t)^2, i.e. the preseason prior acts like `alpha` games of
    evidence and fades naturally as the season accumulates games. Recency is applied ONCE, as an exponential
    half-life in weeks relative to `target_week` (weight 0.5 ** ((target_week - 1 - week) / half_life_weeks));
    `None` weights every game equally. Rows missing EPA sums fall back to the plain margin. Ratings are
    centered to mean zero (only differences matter).
    """
    rows: list[tuple[str, str, int, float, bool]] = []
    for g in games:
        ht = nfl_franchise_key(g.get("home_team"))
        at = nfl_franchise_key(g.get("away_team"))
        wk = _nfl_float(g.get("week"))
        if not ht or not at or ht == at or wk is None:
            continue
        if target == "spread":
            y = _nfl_float(g.get("spread_line"))
            if y is None:
                continue
        else:
            hs = _nfl_float(g.get("home_score"))
            as_ = _nfl_float(g.get("away_score"))
            if hs is None or as_ is None:
                continue
            y = hs - as_
            h_epa = _nfl_float(g.get("home_epa_sum"))
            a_epa = _nfl_float(g.get("away_epa_sum"))
            if margin_weight < 1.0 and h_epa is not None and a_epa is not None:
                y = margin_weight * y + (1.0 - margin_weight) * epa_scale * (h_epa - a_epa)
        rows.append((ht, at, int(wk), float(y), bool(g.get("is_neutral") or False)))

    prior_c: dict[str, float] = {}
    if prior:
        vals = {nfl_franchise_key(k): float(v) for k, v in prior.items() if _nfl_float(v) is not None}
        if vals:
            mu = float(np.mean(list(vals.values())))
            prior_c = {k: v - mu for k, v in vals.items()}

    teams = sorted({r[0] for r in rows} | {r[1] for r in rows} | set(prior_c))
    if len(teams) < 2 or (not rows and not prior_c):
        return {}
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    tw = int(target_week) if target_week is not None else (max((r[2] for r in rows), default=0) + 1)

    A = np.eye(n, dtype=np.float64) * float(alpha)
    b = np.array([float(alpha) * prior_c.get(t, 0.0) for t in teams], dtype=np.float64)
    for ht, at, wk, y, neutral in rows:
        if wk >= tw:
            continue
        w = 1.0
        if half_life_weeks is not None and half_life_weeks > 0:
            w = 0.5 ** (max(0, tw - 1 - wk) / float(half_life_weeks))
        resid = y - (0.0 if neutral else float(hfa))
        hi, ai = idx[ht], idx[at]
        A[hi, hi] += w
        A[ai, ai] += w
        A[hi, ai] -= w
        A[ai, hi] -= w
        b[hi] += w * resid
        b[ai] -= w * resid
    sol = np.linalg.solve(A, b)
    sol -= float(np.mean(sol))
    return {t: round(float(sol[i]), 4) for i, t in enumerate(teams)}


def nfl_preseason_prior(
    prev_games: list[dict[str, object]],
    carryover: float = NFL_PRESEASON_CARRYOVER,
    market_weight: float = NFL_PRESEASON_MARKET_WEIGHT,
    alpha: float = NFL_POINTS_RIDGE_ALPHA,
    half_life_weeks: float | None = NFL_POINTS_RIDGE_HALF_LIFE_WEEKS,
    hfa: float = NFL_POINTS_HFA,
) -> dict[str, float]:
    """
    Preseason NFL prior from the PREVIOUS season only (nflverse games.csv, no play-by-play needed):
      carryover * ((1 - market_weight) * end-of-season margin rating + market_weight * closing-spread rating),
    both fit with `solve_nfl_points_ratings` (zero prior, same recency) at the end of the previous season.
    """
    if not prev_games:
        return {}
    margin_r = solve_nfl_points_ratings(
        prev_games, None, alpha=alpha, half_life_weeks=half_life_weeks, margin_weight=1.0, hfa=hfa
    )
    market_r = solve_nfl_points_ratings(
        prev_games, None, alpha=alpha, half_life_weeks=half_life_weeks, hfa=hfa, target="spread"
    )
    teams = set(margin_r) | set(market_r)
    out: dict[str, float] = {}
    for t in teams:
        m = margin_r.get(t, 0.0)
        k = market_r.get(t, m)
        out[t] = round(float(carryover) * ((1.0 - float(market_weight)) * m + float(market_weight) * k), 4)
    return out


# ---------------------------------------------------------------------------------------------------------------
# NFL full-game TOTALS ridge (points scored + pass EPA + rush EPA, single recency, preseason prior)
# Selected by zero-leakage nested walk-forward (scripts/eval_nfl_totals_ridge_oos.py,
# validation/nfl_totals_ridge_oos_results.json, arm B: mapping fit vs the closing total). Re-run that script
# before changing any NFL_TOTAL_RIDGE_* value.
# ---------------------------------------------------------------------------------------------------------------
NFL_TOTAL_RIDGE_TARGETS: tuple[str, ...] = ("pts", "pass", "rush")
NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS = 16.0  # recency applied ONCE (no L4 / 2x / 65-35 blends)
NFL_TOTAL_RIDGE_ALPHA = 4.0  # off/def shrinkage toward the preseason prior (games of evidence)
NFL_TOTAL_RIDGE_CARRYOVER = 0.9  # preseason prior = 0.9 x end-of-previous-season off/def ratings
NFL_TOTAL_RIDGE_MU_H_PENALTY = 1.0  # weak shrinkage of league mean / home term toward their previous-season values
# total = intercept + indoor * 1{indoor} + sum_k b_k * (yhat_k(home offense) + yhat_k(away offense)) + offsets
NFL_TOTAL_RIDGE_MAPPING: dict[str, float] = {
    "intercept": 30.2762,
    "indoor": 0.9425,
    "pts": 0.3099,
    "pass": 0.2846,
    "rush": 0.1165,
}


def _nfl_total_rows(games: list[dict[str, object]], target: str) -> list[tuple[str, str, float, int, float]]:
    """(offense, defense, is_home, week, y) per completed game side; y = points / pass EPA sum / rush EPA sum."""
    keys = {"pts": ("home_score", "away_score"), "pass": ("home_pass_epa", "away_pass_epa"), "rush": ("home_rush_epa", "away_rush_epa")}
    hk, ak = keys[target]
    out: list[tuple[str, str, float, int, float]] = []
    for g in games:
        ht = nfl_franchise_key(g.get("home_team"))
        at = nfl_franchise_key(g.get("away_team"))
        wk = _nfl_float(g.get("week"))
        yh, ya = _nfl_float(g.get(hk)), _nfl_float(g.get(ak))
        if not ht or not at or ht == at or wk is None or yh is None or ya is None:
            continue
        if _nfl_float(g.get("home_score")) is None or _nfl_float(g.get("away_score")) is None:
            continue  # completed games only
        hf = 0.0 if bool(g.get("is_neutral") or False) else 1.0
        out.append((ht, at, hf, int(wk), float(yh)))
        out.append((at, ht, 0.0, int(wk), float(ya)))
    return out


def solve_nfl_total_ratings(
    games: list[dict[str, object]],
    target: str,
    prior: dict[str, object] | None = None,
    alpha: float = NFL_TOTAL_RIDGE_ALPHA,
    half_life_weeks: float | None = NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS,
    target_week: int | None = None,
    mu_h_penalty: float = NFL_TOTAL_RIDGE_MU_H_PENALTY,
    teams: list[str] | None = None,
) -> dict[str, object]:
    """
    Opponent-adjusted NFL scoring ridge for one target (pts / pass / rush), one row per (game, offense):

        y = mu + off[offense] + def[defense] + h * is_home      (is_home = 0 on neutral sites)

    Penalty: alpha * sum (off - prior_off)^2 + (def - prior_def)^2 + mu_h_penalty * ((mu - prior_mu)^2 + (h - prior_h)^2).
    Recency once: weight 0.5 ** ((target_week - 1 - week) / half_life_weeks), only weeks < target_week.
    Returns {"off": {team: x}, "def": {team: x}, "mu": float, "hfa": float} ({} when nothing to fit).
    """
    rows = _nfl_total_rows(games, target)
    pri_off: dict[str, float] = dict((prior or {}).get("off") or {})  # type: ignore[arg-type]
    pri_def: dict[str, float] = dict((prior or {}).get("def") or {})  # type: ignore[arg-type]
    tlist = sorted(set(teams or []) | {r[0] for r in rows} | {r[1] for r in rows} | set(pri_off) | set(pri_def))
    if len(tlist) < 2 or (not rows and not prior):
        return {}
    n = len(tlist)
    idx = {t: i for i, t in enumerate(tlist)}
    tw = int(target_week) if target_week is not None else (max((r[3] for r in rows), default=0) + 1)
    d = 1.0 if half_life_weeks is None or half_life_weeks <= 0 else 0.5 ** (1.0 / float(half_life_weeks))
    m = 2 * n + 2
    pen = np.full(m, float(alpha))
    pen[2 * n:] = float(mu_h_penalty)
    p = np.zeros(m)
    for t, v in pri_off.items():
        p[idx[t]] = float(v)
    for t, v in pri_def.items():
        p[n + idx[t]] = float(v)
    p[2 * n] = float((prior or {}).get("mu") or 0.0)  # type: ignore[arg-type]
    p[2 * n + 1] = float((prior or {}).get("hfa") or 0.0)  # type: ignore[arg-type]
    S = np.diag(pen)
    b = pen * p
    for off, de, hf, wk, y in rows:
        if wk >= tw:
            continue
        w = d ** max(0, tw - 1 - wk)
        x = np.zeros(m)
        x[idx[off]] = 1.0
        x[n + idx[de]] = 1.0
        x[2 * n] = 1.0
        x[2 * n + 1] = hf
        S += w * np.outer(x, x)
        b += w * y * x
    th = np.linalg.solve(S, b)
    return {
        "off": {t: float(th[i]) for t, i in idx.items()},
        "def": {t: float(th[n + i]) for t, i in idx.items()},
        "mu": float(th[2 * n]),
        "hfa": float(th[2 * n + 1]),
    }


def nfl_total_preseason_prior(
    prev_games: list[dict[str, object]],
    target: str,
    carryover: float = NFL_TOTAL_RIDGE_CARRYOVER,
    alpha: float = NFL_TOTAL_RIDGE_ALPHA,
    half_life_weeks: float | None = NFL_TOTAL_RIDGE_HALF_LIFE_WEEKS,
) -> dict[str, object]:
    """
    Preseason prior from the PREVIOUS season: end-of-season ratings (zero off/def prior, near-free mu/h, same
    recency relative to the last week), off/def centered and scaled by `carryover`; mu absorbs the centering.
    """
    done = _nfl_total_rows(prev_games, target)
    if not done:
        return {}
    last = max(r[3] for r in done)
    end = solve_nfl_total_ratings(
        prev_games, target, None, alpha=alpha, half_life_weeks=half_life_weeks, target_week=last + 1, mu_h_penalty=1e-3
    )
    if not end:
        return {}
    off: dict[str, float] = end["off"]  # type: ignore[assignment]
    de: dict[str, float] = end["def"]  # type: ignore[assignment]
    mo, md = float(np.mean(list(off.values()))), float(np.mean(list(de.values())))
    return {
        "off": {t: float(carryover) * (v - mo) for t, v in off.items()},
        "def": {t: float(carryover) * (v - md) for t, v in de.items()},
        "mu": float(end["mu"]) + mo + md,  # type: ignore[arg-type]
        "hfa": float(end["hfa"]),  # type: ignore[arg-type]
    }


def nfl_total_team_ratings(
    cur_games: list[dict[str, object]],
    prev_games: list[dict[str, object]],
    target_week: int | None = None,
    mapping: dict[str, float] | None = None,
) -> tuple[dict[str, tuple[float, float]], float] | None:
    """
    Collapse the per-target ridges through the linear mapping into per-team points contributions:
      total_off_rating = sum_k b_k (off_k + mu_k),  total_def_rating = sum_k b_k def_k,  hfa_term = sum_k b_k h_k
    so the strength block of the fair total is
      intercept + indoor + off_h + off_a + def_h + def_a + hfa_term * (not neutral).
    Returns ({team: (off, def)}, hfa_term), or None when any target cannot be fit.
    """
    mp = mapping or NFL_TOTAL_RIDGE_MAPPING
    teams = sorted(
        {nfl_franchise_key(g.get(k)) for g in list(cur_games) + list(prev_games) for k in ("home_team", "away_team")} - {""}
    )
    if target_week is None:
        target_week = max((int(r[3]) for r in _nfl_total_rows(cur_games, "pts")), default=0) + 1
    off_tot: dict[str, float] = defaultdict(float)
    def_tot: dict[str, float] = defaultdict(float)
    hfa_term = 0.0
    for tgt in NFL_TOTAL_RIDGE_TARGETS:
        prior = nfl_total_preseason_prior(prev_games, tgt)
        sol = solve_nfl_total_ratings(cur_games, tgt, prior, target_week=target_week, teams=teams)
        if not sol:
            return None
        bk = float(mp[tgt])
        for t, v in sol["off"].items():  # type: ignore[union-attr]
            off_tot[t] += bk * (float(v) + float(sol["mu"]))  # type: ignore[arg-type]
        for t, v in sol["def"].items():  # type: ignore[union-attr]
            def_tot[t] += bk * float(v)
        hfa_term += bk * float(sol["hfa"])  # type: ignore[arg-type]
    return {t: (round(off_tot[t], 4), round(def_tot[t], 4)) for t in off_tot}, round(hfa_term, 4)
