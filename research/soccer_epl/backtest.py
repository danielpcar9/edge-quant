"""Walk-forward Dixon-Coles backtest for the Premier League (research only).

Follows research/soccer_epl/PREREG.md exactly. Pure numpy/pandas (no scipy), never
imported by production code. Run:

    .venv/bin/python -m research.soccer_epl.backtest --data-dir <dir with E0_YYYY.csv>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

SEASONS = ["1415", "1516", "1617", "1718", "1819", "1920", "2021", "2122", "2223", "2324", "2425"]
WARMUP = "1415"  # ratings history only, no predictions
CALIB_START = "1617"  # first season used to calibrate the blend weight
TEST = ["1920", "2021", "2122", "2223", "2324", "2425"]

XI = 0.0019  # time decay per day (Dixon & Coles 1997)
WINDOW_DAYS = 3 * 365
KAPPA = 2.0  # ridge strength toward prior
RHO_GRID = np.round(np.arange(-0.20, 0.0501, 0.005), 3)
W_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
EV_MIN = 0.02
MAXG = 10
SEED = 20261208
N_BOOT = 2000


# ---------------------------------------------------------------- de-vig ---
def shin_probs(odds: list[float] | np.ndarray) -> np.ndarray:
    """Shin (1993) implied probabilities for an n-way market."""
    q = 1.0 / np.asarray(odds, dtype=float)
    big_q = q.sum()
    if big_q <= 1.0:
        return q / big_q

    def probs(z: float) -> np.ndarray:
        return (np.sqrt(z * z + 4.0 * (1.0 - z) * q * q / big_q) - z) / (2.0 * (1.0 - z))

    lo, hi = 0.0, 0.5
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if probs(mid).sum() > 1.0:
            lo = mid
        else:
            hi = mid
    p = probs(0.5 * (lo + hi))
    return p / p.sum()


def prop_probs(o1: float, o2: float) -> tuple[float, float]:
    q1, q2 = 1.0 / o1, 1.0 / o2
    return q1 / (q1 + q2), q2 / (q1 + q2)


# ---------------------------------------------------------- score matrix ---
_K = np.arange(MAXG + 1)
_LOGFACT = np.array([math.lgamma(i + 1) for i in _K])


def _pois(lam: float) -> np.ndarray:
    return np.exp(-lam + _K * math.log(max(lam, 1e-12)) - _LOGFACT)


def dc_matrix(lh: float, la: float, rho: float) -> np.ndarray:
    m = np.outer(_pois(lh), _pois(la))
    m[0, 0] *= 1.0 - lh * la * rho
    m[0, 1] *= 1.0 + lh * rho
    m[1, 0] *= 1.0 + la * rho
    m[1, 1] *= 1.0 - rho
    m = np.clip(m, 0.0, None)
    return m / m.sum()


_I, _J = np.meshgrid(np.arange(MAXG + 1), np.arange(MAXG + 1), indexing="ij")
_MARGIN = _I - _J
_TOTAL = _I + _J


def probs_1x2(m: np.ndarray) -> np.ndarray:
    return np.array([m[_MARGIN > 0].sum(), m[_MARGIN == 0].sum(), m[_MARGIN < 0].sum()])


def p_over(m: np.ndarray, line: float = 2.5) -> float:
    return float(m[_TOTAL > line].sum())


def expected_total(m: np.ndarray) -> float:
    return float((m * _TOTAL).sum())


# ------------------------------------------------------- asian handicap ---
def _split_line(line: float) -> list[float]:
    frac = round(abs(line) * 4) % 2
    if frac == 1:  # quarter line
        return [line - 0.25, line + 0.25]
    return [line]


def ah_profit(margin: float, line: float, odds: float) -> float:
    """Profit per 1u stake for a bet on a team with handicap `line` and goal `margin` (team - opp)."""
    parts = _split_line(line)
    total = 0.0
    for part in parts:
        adj = margin + part
        if adj > 1e-9:
            total += odds - 1.0
        elif adj < -1e-9:
            total -= 1.0
    return total / len(parts)


def ah_ev(m: np.ndarray, line: float, odds: float, side: str) -> float:
    sign = 1 if side == "home" else -1
    ev = 0.0
    for margin in range(-MAXG, MAXG + 1):
        p = float(m[_MARGIN == margin].sum())
        if p:
            ev += p * ah_profit(sign * margin, line, odds)
    return ev


def p_home_cover_half(m: np.ndarray, line: float) -> float:
    return float(m[_MARGIN + line > 0].sum())


# ------------------------------------------------- market-implied lambdas ---
def implied_lambdas(p_home: float, p_ov: float) -> tuple[float, float]:
    """Independent-Poisson (λh, λa) matching P(home win) and P(total > 2.5)."""
    lo, hi = 0.05, 8.0
    for _ in range(80):  # total goals T from P(over 2.5)
        mid = 0.5 * (lo + hi)
        k = np.arange(3)
        p_under = float(np.sum(np.exp(-mid + k * math.log(mid) - np.array([0.0, 0.0, math.log(2.0)]))))
        if 1.0 - p_under < p_ov:
            lo = mid
        else:
            hi = mid
    total = 0.5 * (lo + hi)
    lo, hi = 0.01, 0.99
    for _ in range(80):  # home share s from P(home win)
        mid = 0.5 * (lo + hi)
        ph = probs_1x2(dc_matrix(total * mid, total * (1 - mid), 0.0))[0]
        if ph < p_home:
            lo = mid
        else:
            hi = mid
    s = 0.5 * (lo + hi)
    return total * s, total * (1 - s)


def rps(probs: np.ndarray, outcome_idx: int) -> float:
    """Ranked probability score for ordered outcomes (lower is better)."""
    cum_p = np.cumsum(probs)[:-1]
    cum_o = np.cumsum(np.eye(len(probs))[outcome_idx])[:-1]
    return float(np.sum((cum_p - cum_o) ** 2) / (len(probs) - 1))


# ------------------------------------------------------------- ratings ---
@dataclass
class Ratings:
    mu: float
    home: float
    att: dict[str, float]
    dfn: dict[str, float]

    def lambdas(self, h: str, a: str) -> tuple[float, float]:
        lh = math.exp(self.mu + self.home + self.att.get(h, 0.0) - self.dfn.get(a, 0.0))
        la = math.exp(self.mu + self.att.get(a, 0.0) - self.dfn.get(h, 0.0))
        return lh, la


def fit_ratings(hist: pd.DataFrame, asof: pd.Timestamp, teams: list[str], prior: dict[str, tuple[float, float]]) -> Ratings:
    """Time-decayed ridge Poisson (IRLS) on matches strictly before `asof`."""
    win = hist[(hist.Date < asof) & (hist.Date >= asof - pd.Timedelta(days=WINDOW_DAYS))]
    teams = sorted(set(teams) | set(win.HomeTeam) | set(win.AwayTeam))
    idx = {t: i for i, t in enumerate(teams)}
    n_t = len(teams)
    n_p = 2 + 2 * n_t  # mu, home, att..., def...
    w_match = np.exp(-XI * (asof - win.Date).dt.days.to_numpy(dtype=float))
    rows, y, wts = [], [], []
    for (h, a, hg, ag), wm in zip(win[["HomeTeam", "AwayTeam", "FTHG", "FTAG"]].itertuples(index=False), w_match):
        x = np.zeros(n_p)
        x[0], x[1], x[2 + idx[h]], x[2 + n_t + idx[a]] = 1, 1, 1, -1
        rows.append(x), y.append(hg), wts.append(wm)
        x = np.zeros(n_p)
        x[0], x[2 + idx[a]], x[2 + n_t + idx[h]] = 1, 1, -1
        rows.append(x), y.append(ag), wts.append(wm)
    X, Y, W = np.array(rows), np.array(y, dtype=float), np.array(wts)
    prior_vec = np.zeros(n_p)
    for t, i in idx.items():
        pa, pd_ = prior.get(t, (0.0, 0.0))
        prior_vec[2 + i], prior_vec[2 + n_t + i] = pa, pd_
    K = np.diag([1e-6, 1e-6] + [KAPPA] * (2 * n_t))
    beta = prior_vec.copy()
    beta[0] = math.log(max(Y.mean(), 0.1)) if len(Y) else 0.3
    for _ in range(25):
        eta = X @ beta
        lam = np.exp(eta)
        z = eta + (Y - lam) / lam
        wl = W * lam
        A = X.T @ (X * wl[:, None]) + K
        b = X.T @ (wl * z) + K @ prior_vec
        new = np.linalg.solve(A, b)
        if np.max(np.abs(new - beta)) < 1e-7:
            beta = new
            break
        beta = new
    return Ratings(
        mu=float(beta[0]),
        home=float(beta[1]),
        att={t: float(beta[2 + i]) for t, i in idx.items()},
        dfn={t: float(beta[2 + n_t + i]) for t, i in idx.items()},
    )


def fit_rho(rows: pd.DataFrame) -> float:
    lh, la = rows.lam_h.to_numpy(), rows.lam_a.to_numpy()
    hg, ag = rows.FTHG.to_numpy(), rows.FTAG.to_numpy()
    best, best_ll = 0.0, -np.inf
    for rho in RHO_GRID:
        tau = np.ones(len(rows))
        tau = np.where((hg == 0) & (ag == 0), 1 - lh * la * rho, tau)
        tau = np.where((hg == 0) & (ag == 1), 1 + lh * rho, tau)
        tau = np.where((hg == 1) & (ag == 0), 1 + la * rho, tau)
        tau = np.where((hg == 1) & (ag == 1), 1 - rho, tau)
        ll = np.sum(np.log(np.clip(tau, 1e-9, None)))
        if ll > best_ll:
            best, best_ll = float(rho), ll
    return best


# ---------------------------------------------------------------- data ---
def load(data_dir: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    frames, hashes = [], {}
    for s in SEASONS:
        path = data_dir / f"E0_{s}.csv"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        df = pd.read_csv(path, encoding="latin-1")
        df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
        df["Season"] = s
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
        if "P>2.5" not in df.columns:  # pre-2019/20 training proxy (PREREG)
            df["P>2.5"], df["P<2.5"] = df.get("BbAv>2.5"), df.get("BbAv<2.5")
            df["ou_source"] = "BbAv"
        else:
            df["ou_source"] = "Pinnacle"
        frames.append(df)
    cols = [
        "Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "ou_source",
        "PSH", "PSD", "PSA", "PSCH", "PSCD", "PSCA", "P>2.5", "P<2.5", "PC>2.5", "PC<2.5",
        "AHh", "PAHH", "PAHA", "AHCh", "PCAHH", "PCAHA",
    ]
    all_df = pd.concat(frames, ignore_index=True)
    for c in cols:
        if c not in all_df.columns:
            all_df[c] = np.nan
    all_df = all_df[cols].sort_values(["Date"], kind="stable").reset_index(drop=True)
    all_df = all_df.rename(columns={"P>2.5": "PO", "P<2.5": "PU", "PC>2.5": "PCO", "PC<2.5": "PCU"})
    all_df[["FTHG", "FTAG"]] = all_df[["FTHG", "FTAG"]].astype(int)
    return all_df, hashes


# ------------------------------------------------------------ backtest ---
def walk_forward(df: pd.DataFrame) -> pd.DataFrame:
    """Pre-match model lambdas for every non-warm-up match (ratings use only earlier dates)."""
    season_teams = {s: set(df[df.Season == s].HomeTeam) for s in SEASONS}
    final_ratings: dict[str, Ratings] = {}
    lam_h = np.full(len(df), np.nan)
    lam_a = np.full(len(df), np.nan)
    for si, s in enumerate(SEASONS):
        prior: dict[str, tuple[float, float]] = {}
        if si > 0 and SEASONS[si - 1] in final_ratings:
            prev = SEASONS[si - 1]
            rel = season_teams[prev] - season_teams[s]
            pr = final_ratings[prev]
            pa = float(np.mean([pr.att.get(t, 0.0) for t in rel])) if rel else 0.0
            pdf = float(np.mean([pr.dfn.get(t, 0.0) for t in rel])) if rel else 0.0
            for t in season_teams[s] - season_teams[prev]:
                prior[t] = (pa, pdf)
        sub = df[df.Season == s]
        for d in sorted(sub.Date.unique()):
            d = pd.Timestamp(d)
            day = sub[sub.Date == d]
            if s == WARMUP:
                continue
            r = fit_ratings(df, d, sorted(season_teams[s]), prior)
            for i, row in day.iterrows():
                lam_h[i], lam_a[i] = r.lambdas(row.HomeTeam, row.AwayTeam)
        end = sub.Date.max() + pd.Timedelta(days=1)
        final_ratings[s] = fit_ratings(df, end, sorted(season_teams[s]), prior)
    out = df.copy()
    out["lam_h"], out["lam_a"] = lam_h, lam_a
    return out


@dataclass
class SeasonCtx:
    rho: float
    w: float
    rows: pd.DataFrame = field(repr=False)


def enrich(df: pd.DataFrame, rho: float, w: float) -> pd.DataFrame:
    """Blended probabilities for every row with full pre-close markets."""
    recs = []
    for row in df.itertuples(index=False):
        p_mkt = shin_probs([row.PSH, row.PSD, row.PSA])
        po_mkt, _ = prop_probs(row.PO, row.PU)
        mlh, mla = implied_lambdas(p_mkt[0], po_mkt)
        blh = row.lam_h ** w * mlh ** (1 - w)
        bla = row.lam_a ** w * mla ** (1 - w)
        m = dc_matrix(blh, bla, rho)
        recs.append((m, p_mkt, po_mkt))
    out = df.copy()
    out["mat"] = [r[0] for r in recs]
    out["pmkt"] = [r[1] for r in recs]
    out["pomkt"] = [r[2] for r in recs]
    return out


def outcome_idx(hg: int, ag: int) -> int:
    return 0 if hg > ag else (1 if hg == ag else 2)


def choose_w(train: pd.DataFrame, rho: float) -> float:
    best_w, best = 1.0, np.inf
    mkts = []
    for row in train.itertuples(index=False):
        p_mkt = shin_probs([row.PSH, row.PSD, row.PSA])
        po, _ = prop_probs(row.PO, row.PU)
        mkts.append(implied_lambdas(p_mkt[0], po))
    oi = [outcome_idx(h, a) for h, a in zip(train.FTHG, train.FTAG)]
    for w in W_GRID:
        tot = 0.0
        for (mlh, mla), lh, la, o in zip(mkts, train.lam_h, train.lam_a, oi):
            m = dc_matrix(lh ** w * mlh ** (1 - w), la ** w * mla ** (1 - w), rho)
            tot += rps(probs_1x2(m), o)
        if tot / len(train) < best - 1e-12:
            best, best_w = tot / len(train), float(w)
    return best_w


def has_markets(df: pd.DataFrame) -> pd.Series:
    need = ["PSH", "PSD", "PSA", "PO", "PU"]
    return df[need].notna().all(axis=1) & df.lam_h.notna()


def bets_for_season(rows: pd.DataFrame, rho: float) -> list[dict]:
    bets = []
    for row in rows.itertuples(index=False):
        m = row.mat
        hg, ag = row.FTHG, row.FTAG
        date = row.Date
        # 1X2
        p = probs_1x2(m)
        odds = [row.PSH, row.PSD, row.PSA]
        evs = [p[k] * odds[k] - 1 for k in range(3)]
        k = int(np.argmax(evs))
        if evs[k] >= EV_MIN and not np.isnan([row.PSCH, row.PSCD, row.PSCA]).any():
            fair = 1.0 / shin_probs([row.PSCH, row.PSCD, row.PSCA])[k]
            won = outcome_idx(hg, ag) == k
            bets.append(dict(market="1X2", date=date, side=["H", "D", "A"][k], odds=odds[k], ev=evs[k],
                             clv=odds[k] / fair - 1, profit=(odds[k] - 1) if won else -1.0))
        # O/U 2.5
        po = p_over(m)
        o_ov, o_un = row.PO, row.PU
        c_ov, c_un = row.PCO, row.PCU
        ev_o, ev_u = po * o_ov - 1, (1 - po) * o_un - 1
        if max(ev_o, ev_u) >= EV_MIN and not np.isnan([c_ov, c_un]).any():
            over = ev_o >= ev_u
            pc_o, pc_u = prop_probs(c_ov, c_un)
            o = o_ov if over else o_un
            fair = 1.0 / (pc_o if over else pc_u)
            won = (hg + ag > 2.5) == over
            bets.append(dict(market="OU25", date=date, side="O" if over else "U", odds=o, ev=max(ev_o, ev_u),
                             clv=o / fair - 1, profit=(o - 1) if won else -1.0))
        # Asian handicap
        if not np.isnan([row.AHh, row.PAHH, row.PAHA]).any():
            line = float(row.AHh)
            ev_h = ah_ev(m, line, row.PAHH, "home")
            ev_a = ah_ev(m, -line, row.PAHA, "away")
            if max(ev_h, ev_a) >= EV_MIN and not np.isnan([row.AHCh, row.PCAHH, row.PCAHA]).any():
                home = ev_h >= ev_a
                o = row.PAHH if home else row.PAHA
                bet_line = line if home else -line
                margin = (hg - ag) if home else (ag - hg)
                if abs(float(row.AHCh) - line) < 1e-9:
                    ph, pa = prop_probs(row.PCAHH, row.PCAHA)
                    clv = o / (1.0 / (ph if home else pa)) - 1
                    same = True
                else:
                    pc = shin_probs([row.PSCH, row.PSCD, row.PSCA])
                    pco, _ = prop_probs(c_ov, c_un) if not np.isnan([c_ov, c_un]).any() else (np.nan, np.nan)
                    if np.isnan(pco):
                        clv = np.nan
                    else:
                        clh, cla = implied_lambdas(pc[0], pco)
                        clv = ah_ev(dc_matrix(clh, cla, 0.0), bet_line, o, "home" if home else "away")
                    same = False
                bets.append(dict(market="AH", date=date, side=f"{'H' if home else 'A'}{bet_line:+.2f}", odds=o,
                                 ev=max(ev_h, ev_a), clv=clv, profit=ah_profit(margin, bet_line, o), same_line=same))
    return bets


def cluster_ci(df: pd.DataFrame, col: str, rng: np.random.Generator) -> tuple[float, float]:
    iso = df.date.dt.isocalendar()
    key = iso.year.astype(str) + "-" + iso.week.astype(str)
    groups = [g[col].to_numpy() for _, g in df.groupby(key)]
    sums = np.array([g.sum() for g in groups])
    cnts = np.array([len(g) for g in groups])
    draws = rng.integers(0, len(groups), size=(N_BOOT, len(groups)))
    means = sums[draws].sum(axis=1) / cnts[draws].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run(data_dir: Path, out_dir: Path) -> dict:
    df, hashes = load(data_dir)
    wf = walk_forward(df)
    wf = wf[has_markets(wf)].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    per_season, all_bets, all_rows = [], [], []
    for s in TEST:
        prior_rows = wf[(wf.Season < s) & (wf.Season != WARMUP)]
        rho = fit_rho(prior_rows)
        calib = wf[(wf.Season >= CALIB_START) & (wf.Season < s)]
        w = choose_w(calib, rho)
        rows = enrich(wf[wf.Season == s], rho, w)
        all_rows.append(rows)
        bets = pd.DataFrame(bets_for_season(rows, rho))
        bets["season"] = s
        all_bets.append(bets)
        # metrics
        o_idx = [outcome_idx(h, a) for h, a in zip(rows.FTHG, rows.FTAG)]
        rps_b = np.mean([rps(probs_1x2(m), o) for m, o in zip(rows.mat, o_idx)])
        rps_m = np.mean([rps(pm, o) for pm, o in zip(rows.pmkt, o_idx)])
        over = (rows.FTHG + rows.FTAG > 2.5).to_numpy(dtype=float)
        pob = np.array([p_over(m) for m in rows.mat])
        bri_ou_b = float(np.mean((pob - over) ** 2))
        bri_ou_m = float(np.mean((rows.pomkt.to_numpy(dtype=float) - over) ** 2))
        half = rows[(rows.AHh.notna()) & ((rows.AHh * 2) % 2 == 1)]
        cov = ((half.FTHG - half.FTAG + half.AHh) > 0).to_numpy(dtype=float)
        pcb = np.array([p_home_cover_half(m, float(l)) for m, l in zip(half.mat, half.AHh)])
        pcm = np.array([prop_probs(h, a)[0] for h, a in zip(half.PAHH, half.PAHA)])
        tot = (rows.FTHG + rows.FTAG).to_numpy(dtype=float)
        exp_b = np.array([expected_total(m) for m in rows.mat])
        closing_ok = rows[["PSCH", "PCO", "PCU"]].notna().all(axis=1).to_numpy()
        exp_c = np.full(len(rows), np.nan)
        for i, row in enumerate(rows.itertuples(index=False)):
            if closing_ok[i]:
                pc = shin_probs([row.PSCH, row.PSCD, row.PSCA])
                po, _ = prop_probs(row.PCO, row.PCU)
                exp_c[i] = sum(implied_lambdas(pc[0], po))
        mae_b = float(np.mean(np.abs(exp_b[closing_ok] - tot[closing_ok])))
        mae_c = float(np.mean(np.abs(exp_c[closing_ok] - tot[closing_ok])))
        pdraw = np.array([probs_1x2(m)[1] for m in rows.mat])
        draw = (rows.FTHG == rows.FTAG).to_numpy(dtype=float)
        rec = dict(season=s, n_matches=len(rows), rho=rho, w=w,
                   rps_1x2_blend=rps_b, rps_1x2_mkt=rps_m,
                   rps_ou_blend=bri_ou_b, rps_ou_mkt=bri_ou_m,
                   n_ah_half=len(half), rps_ah_blend=float(np.mean((pcb - cov) ** 2)),
                   rps_ah_mkt=float(np.mean((pcm - cov) ** 2)),
                   mae_blend=mae_b, mae_close=mae_c,
                   draw_pred=float(pdraw.mean()), draw_obs=float(draw.mean()))
        for mk in ("1X2", "OU25", "AH"):
            b = bets[bets.market == mk]
            bc = b.dropna(subset=["clv"])
            rec[f"{mk}_n"] = len(b)
            rec[f"{mk}_clv"] = float(bc.clv.mean()) if len(bc) else float("nan")
            rec[f"{mk}_clv_ci"] = cluster_ci(bc, "clv", rng) if len(bc) > 1 else (float("nan"),) * 2
            rec[f"{mk}_roi"] = float(b.profit.mean()) if len(b) else float("nan")
            if mk == "AH" and len(b):
                rec["AH_same_line_share"] = float(b.same_line.mean())
        per_season.append(rec)

    rows = pd.concat(all_rows, ignore_index=True)
    bets = pd.concat(all_bets, ignore_index=True)
    x = np.array([probs_1x2(m)[1] for m in rows.mat])
    y = (rows.FTHG == rows.FTAG).to_numpy(dtype=float)
    slope = float(np.cov(x, y, bias=True)[0, 1] / np.var(x))
    resid = y - (y.mean() + slope * (x - x.mean()))
    se = float(math.sqrt(np.sum(resid ** 2) / (len(x) - 2) / np.sum((x - x.mean()) ** 2)))

    ps = pd.DataFrame(per_season)
    verdicts = {}
    rps_key = {"1X2": "rps_1x2", "OU25": "rps_ou", "AH": "rps_ah"}
    c2 = int((ps.mae_blend <= ps.mae_close + 0.02).sum())
    c3 = 0.9 <= slope <= 1.1
    for mk in ("1X2", "OU25", "AH"):
        c1 = int((ps[f"{rps_key[mk]}_blend"] < ps[f"{rps_key[mk]}_mkt"]).sum())
        b = bets[bets.market == mk].dropna(subset=["clv"])
        g_clv = float(b.clv.mean()) if len(b) else float("nan")
        g_ci = cluster_ci(b, "clv", rng) if len(b) > 1 else (float("nan"),) * 2
        pos = int(((ps[f"{mk}_n"] >= 100) & (ps[f"{mk}_clv"] > 0)).sum())
        allb = bets[bets.market == mk]
        g_roi = float(allb.profit.mean()) if len(allb) else float("nan")
        g_roi_ci = cluster_ci(allb, "profit", rng) if len(allb) > 1 else (float("nan"),) * 2
        conds = {
            "1_rps_seasons_better": [c1, c1 >= 4],
            "2_mae_seasons_ok": [c2, c2 >= 4],
            "3_draw_slope": [round(slope, 3), c3],
            "4_clv": [{"mean": g_clv, "ci95": g_ci, "seasons_pos_n100": pos},
                      bool(g_clv > 0 and g_ci[0] > 0 and pos >= 4)],
            "5_roi": [{"mean": g_roi, "ci95": g_roi_ci, "n": len(allb)}, bool(g_roi >= 0)],
        }
        passed = all(v[1] for v in conds.values())
        passed_wo_roi = all(v[1] for k, v in conds.items() if k != "5_roi")
        verdicts[mk] = {"conditions": conds, "approved": passed, "approved_without_roi": passed_wo_roi}

    # Sensitivity (NOT part of the gate): model-only bets, w = 1.
    sens: dict[str, dict] = {}
    sb = []
    for s in TEST:
        rho = next(p["rho"] for p in per_season if p["season"] == s)
        b = pd.DataFrame(bets_for_season(enrich(wf[wf.Season == s], rho, 1.0), rho))
        b["season"] = s
        sb.append(b)
    sb = pd.concat(sb, ignore_index=True)
    for mk in ("1X2", "OU25", "AH"):
        b = sb[sb.market == mk].dropna(subset=["clv"])
        sens[mk] = {
            "n": len(b),
            "clv": float(b.clv.mean()) if len(b) else float("nan"),
            "clv_ci95": cluster_ci(b, "clv", rng) if len(b) > 1 else (float("nan"),) * 2,
            "roi": float(b.profit.mean()) if len(b) else float("nan"),
            "clv_by_season": {s: float(g.clv.mean()) for s, g in b.groupby("season")},
            "n_by_season": {s: int(len(g)) for s, g in b.groupby("season")},
        }

    # Baseline (NOT part of the gate): mean CLV of betting every side at pre-close = cost of the margin.
    test = wf[wf.Season.isin(TEST)]
    base = {"1X2": [], "OU25": [], "AH_same_line": []}
    for row in test.itertuples(index=False):
        if not np.isnan([row.PSCH, row.PSCD, row.PSCA]).any():
            fc = shin_probs([row.PSCH, row.PSCD, row.PSCA])
            base["1X2"] += [o * f - 1 for o, f in zip([row.PSH, row.PSD, row.PSA], fc)]
        if not np.isnan([row.PCO, row.PCU]).any():
            fo, fu = prop_probs(row.PCO, row.PCU)
            base["OU25"] += [row.PO * fo - 1, row.PU * fu - 1]
        if not np.isnan([row.AHh, row.AHCh, row.PAHH, row.PAHA, row.PCAHH, row.PCAHA]).any() and row.AHh == row.AHCh:
            fh, fa = prop_probs(row.PCAHH, row.PCAHA)
            base["AH_same_line"] += [row.PAHH * fh - 1, row.PAHA * fa - 1]
    baseline = {k: {"n_sides": len(v), "mean_clv": float(np.mean(v))} for k, v in base.items()}

    out_dir.mkdir(parents=True, exist_ok=True)
    bets.to_csv(out_dir / "bets.csv", index=False)
    result = {"data_sha256": hashes, "per_season": per_season, "draw_slope": slope, "draw_slope_se": se,
              "verdicts": verdicts, "n_test_matches": int(len(rows)),
              "sensitivity_model_only_not_gate": sens, "baseline_all_sides_clv_not_gate": baseline}
    (out_dir / "results.json").write_text(json.dumps(result, indent=2, default=float))
    (out_dir / "results.md").write_text(render_md(json.loads(json.dumps(result, default=float))))
    return result


def render_md(r: dict) -> str:
    def f(x, d=4):
        return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.{d}f}" if d else str(x)

    lines = ["# Backtest Premier League 2019/20–2024/25 · resultados", "",
             "Generado por `research/soccer_epl/backtest.py` siguiendo `PREREG.md`. CLV y ROI por apuesta de 1u.", "",
             "## Por temporada (modelo de goles)", "",
             "| Temp. | n | ρ | w | RPS 1X2 mezcla / Pinnacle | Brier O/U mezcla / Pinnacle | Brier AH (.5) mezcla / Pinnacle | MAE total mezcla / cierre | Empates pred / obs |",
             "|---|---|---|---|---|---|---|---|---|"]
    for p in r["per_season"]:
        lines.append(
            f"| {p['season'][:2]}/{p['season'][2:]} | {p['n_matches']} | {p['rho']:.3f} | {p['w']:.2f} | "
            f"{p['rps_1x2_blend']:.4f} / {p['rps_1x2_mkt']:.4f} | {p['rps_ou_blend']:.4f} / {p['rps_ou_mkt']:.4f} | "
            f"{p['rps_ah_blend']:.4f} / {p['rps_ah_mkt']:.4f} (n={p['n_ah_half']}) | "
            f"{p['mae_blend']:.3f} / {p['mae_close']:.3f} | {p['draw_pred']:.1%} / {p['draw_obs']:.1%} |")
    lines += ["", f"Pendiente de calibración del empate (6 temporadas): **{r['draw_slope']:.3f}** (EE {r['draw_slope_se']:.3f}).", ""]
    for mk, name in (("1X2", "1X2"), ("OU25", "Over/Under 2.5"), ("AH", "Hándicap asiático")):
        lines += [f"## {name}", "", "| Temp. | Apuestas | CLV medio | IC 95% | ROI |", "|---|---|---|---|---|"]
        for p in r["per_season"]:
            lo, hi = p[f"{mk}_clv_ci"]
            lines.append(f"| {p['season'][:2]}/{p['season'][2:]} | {p[f'{mk}_n']} | {f(p[f'{mk}_clv'])} | "
                         f"[{f(lo)}, {f(hi)}] | {f(p[f'{mk}_roi'], 3)} |")
        v = r["verdicts"][mk]
        c = v["conditions"]
        clv = c["4_clv"][0]
        roi = c["5_roi"][0]
        ok = lambda b: "✅" if b else "❌"
        lines += ["", f"- Global: {roi['n']} apuestas · CLV {f(clv['mean'])} [{f(clv['ci95'][0])}, {f(clv['ci95'][1])}] · "
                  f"ROI {f(roi['mean'], 3)} [{f(roi['ci95'][0], 3)}, {f(roi['ci95'][1], 3)}]",
                  f"- {ok(c['1_rps_seasons_better'][1])} 1. RPS mejor que Pinnacle pre-cierre: {c['1_rps_seasons_better'][0]}/6 temporadas (≥ 4)",
                  f"- {ok(c['2_mae_seasons_ok'][1])} 2. MAE total ≤ cierre + 0.02: {c['2_mae_seasons_ok'][0]}/6 (≥ 4)",
                  f"- {ok(c['3_draw_slope'][1])} 3. Pendiente empate {c['3_draw_slope'][0]} ∈ [0.9, 1.1]",
                  f"- {ok(c['4_clv'][1])} 4. CLV > 0 con IC sin 0 y ≥ 4/6 temporadas positivas con ≥ 100 apuestas: {clv['seasons_pos_n100']}/6",
                  f"- {ok(c['5_roi'][1])} 5. ROI ≥ 0 (apoyo)",
                  f"- **Veredicto: {'APROBADO' if v['approved'] else 'RECHAZADO'}** (sin la condición 5: {'aprobado' if v['approved_without_roi'] else 'rechazado'})", ""]
    lines += ["## Contexto (no cuenta para el gate)", "", "| Mercado | CLV de apostar todos los lados | Solo modelo (w=1): apuestas · CLV · IC 95% · ROI |", "|---|---|---|"]
    base = r["baseline_all_sides_clv_not_gate"]
    sens = r["sensitivity_model_only_not_gate"]
    for mk, bk in (("1X2", "1X2"), ("OU25", "OU25"), ("AH", "AH_same_line")):
        s_ = sens[mk]
        lines.append(f"| {mk} | {f(base[bk]['mean_clv'])} ({base[bk]['n_sides']} lados) | {s_['n']} · {f(s_['clv'])} · "
                     f"[{f(s_['clv_ci95'][0])}, {f(s_['clv_ci95'][1])}] · {f(s_['roi'], 3)} |")
    lines += ["", "Datos (SHA-256):", ""] + [f"- `{k}` `{v[:16]}…`" for k, v in r["data_sha256"].items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "results")
    args = ap.parse_args()
    res = run(args.data_dir, args.out_dir)
    print(json.dumps(res["verdicts"], indent=2, default=float))


if __name__ == "__main__":
    main()
