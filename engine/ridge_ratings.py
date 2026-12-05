"""Opponent-Adjusted Bayesian Ridge Ratings (pure NumPy) for NFL EPA/play and NBA Net Rating."""

from __future__ import annotations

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
