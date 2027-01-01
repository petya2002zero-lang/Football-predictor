"""Goals model and the betting markets derived from it.

Each team gets one attack and one defence rating, fitted on past matches with recent
ones counting more. A past match teaches the ratings in two ways: by its score, and by
the number of goals its closing odds expected. The odds say far more, because one score
is mostly luck. One model is fitted per country, so clubs keep their rating when they
move between divisions.

Every market comes from the same score matrix, so they cannot contradict each other.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import gammaln

from .odds import fair_probs, implied_goals
from .sources import season_start_year

MODEL_VERSION = "blend-2"
MAX_GOALS = 12


@dataclass(frozen=True)
class Params:
    goals_weight: float = 0.4          # what a score counts in the ratings
    odds_weight: float = 6.0           # what the goals expected by its closing odds count
    goals_half_life: float = 180.0     # days after which a score counts half
    odds_half_life: float = 40.0       # the same for odds, which need far fewer matches
    season_gap: float = 120.0          # extra days of ageing for every summer in between
    ridge_strength: float = 0.3        # pull of overall strength (attack + defence) towards average
    ridge_openness: float = 10.0       # pull of goal-richness (attack - defence) towards average
    max_age_days: int = 1460           # older matches are ignored


RATINGS = Params()
# Scores only. Comparing it with the odds shows which clubs are judged by recent results too much.
SCORES_ONLY = Params(goals_weight=1.0, odds_weight=0.0, goals_half_life=270.0, season_gap=0.0,
                     ridge_strength=2.0, ridge_openness=40.0)
EVIDENCE_HALF_LIFE = 270.0


def add_expected_goals(matches: pd.DataFrame) -> pd.DataFrame:
    """Add the goals expected by the early odds (`early_h/a`) and by the last odds known (`last_h/a`)."""
    df = matches.copy()
    df["early_h"], df["early_a"], _ = implied_goals(fair_probs(df["odds_h"], df["odds_d"], df["odds_a"]),
                                                    fair_probs(df["odds_o25"], df["odds_u25"])[:, 0])
    if "close_h" in df:
        close_h, close_a, _ = implied_goals(fair_probs(df["close_h"], df["close_d"], df["close_a"]),
                                            fair_probs(df["close_o25"], df["close_u25"])[:, 0])
        df["close_goals_h"], df["close_goals_a"] = close_h, close_a
    else:
        df["close_goals_h"] = df["close_goals_a"] = np.nan
    df["last_h"] = df["close_goals_h"].fillna(df["early_h"])
    df["last_a"] = df["close_goals_a"].fillna(df["early_a"])
    return df


class GoalsModel:
    def __init__(self, params: Params = RATINGS):
        self.params = params

    def fit(self, results: pd.DataFrame, as_of: pd.Timestamp, start: "GoalsModel | None" = None) -> "GoalsModel":
        """Fit on matches that kicked off before `as_of`. Later rows are never used.

        `start` is an earlier fit to begin the search from; it only saves time.
        """
        par = self.params
        age = (as_of - results["kickoff"]).dt.total_seconds().to_numpy() / 86400
        keep = (age > 0) & (age <= par.max_age_days)
        df, age = results[keep], age[keep]
        if len(df) < 50:
            raise ValueError(f"only {len(df)} past matches, need 50")
        teams = sorted(set(df["home"]) | set(df["away"]))
        self.teams = {t: i for i, t in enumerate(teams)}
        self.divs = {d: i for i, d in enumerate(sorted(df["div"].unique()))}
        nt, nd = len(self.teams), len(self.divs)
        h = df["home"].map(self.teams).to_numpy()
        a = df["away"].map(self.teams).to_numpy()
        d = df["div"].map(self.divs).to_numpy()

        hg, ag = df["hg"].to_numpy(float), df["ag"].to_numpy(float)
        summers = np.maximum(season_start_year(as_of.date()) - df["season"].to_numpy(), 0)
        old = age + par.season_gap * summers
        w_goals = par.goals_weight * 0.5 ** (old / par.goals_half_life)
        weight, sum_h, sum_a = w_goals, w_goals * hg, w_goals * ag
        if par.odds_weight and "last_h" in df:
            exp_h, exp_a = df["last_h"].to_numpy(float), df["last_a"].to_numpy(float)
            priced = np.isfinite(exp_h) & np.isfinite(exp_a)
            w_odds = np.where(priced, par.odds_weight * 0.5 ** (old / par.odds_half_life), 0.0)
            weight = weight + w_odds
            sum_h = sum_h + w_odds * np.where(priced, exp_h, 0)
            sum_a = sum_a + w_odds * np.where(priced, exp_a, 0)

        # Unknowns: attack (nt) | defence (nt) | division level (nd) | home advantage
        size = 2 * nt + nd + 1
        home_rows = ((h, 1), (nt + a, -1), (2 * nt + d, 1), (np.full(len(h), size - 1), 1))
        away_rows = ((a, 1), (nt + h, -1), (2 * nt + d, 1))

        # Strength and openness are shrunk separately: how good a team is shows up
        # much faster in results than whether its matches tend to be high-scoring.
        rs, ro = par.ridge_strength, par.ridge_openness
        penalty = np.diag(np.r_[np.full(2 * nt, (rs + ro) / 2), np.full(nd + 1, 1e-3)])
        ix = np.arange(nt)
        penalty[ix, nt + ix] = penalty[nt + ix, ix] = (rs - ro) / 2

        beta = np.zeros(size)
        beta[2 * nt:2 * nt + nd] = np.log(max(0.5, (sum_h + sum_a).sum() / (2 * weight.sum())))
        if start is not None:
            for t, i in self.teams.items():
                if t in start.teams:
                    beta[i], beta[nt + i] = start.attack[start.teams[t]], start.defence[start.teams[t]]
            for x, i in self.divs.items():
                if x in start.divs:
                    beta[2 * nt + i] = start.level[start.divs[x]]
            beta[-1] = start.home_adv
        for _ in range(50):
            mu_h = np.exp(np.clip(beta[2 * nt + d] + beta[-1] + beta[h] - beta[nt + a], -4, 3))
            mu_a = np.exp(np.clip(beta[2 * nt + d] + beta[a] - beta[nt + h], -4, 3))
            grad = -penalty @ beta
            cells, values = [], []
            for rows, residual, mu in ((home_rows, sum_h - weight * mu_h, weight * mu_h),
                                       (away_rows, sum_a - weight * mu_a, weight * mu_a)):
                for i, (ci, si) in enumerate(rows):
                    grad += si * np.bincount(ci, residual, size)
                    for cj, sj in rows[:i]:
                        cells.append(ci * size + cj)
                        values.append(si * sj * mu)
                    cells.append(ci * size + ci)
                    values.append(0.5 * mu)
            hess = np.bincount(np.concatenate(cells), np.concatenate(values), size * size).reshape(size, size)
            step = np.linalg.solve(hess + hess.T + penalty, grad)
            beta += np.clip(step, -1, 1)
            if np.abs(step).max() < 1e-5:
                break
        else:
            raise RuntimeError("goals model did not converge")

        self.attack, self.defence = beta[:nt], beta[nt:2 * nt]
        self.level, self.home_adv = beta[2 * nt:2 * nt + nd], beta[-1]
        # Effective number of recent matches behind each rating.
        fresh = 0.5 ** (age / EVIDENCE_HALF_LIFE)
        self.evidence = np.bincount(np.r_[h, a], weights=np.r_[fresh, fresh], minlength=nt)
        mu_h = np.exp(beta[2 * nt + d] + beta[-1] + beta[h] - beta[nt + a])
        mu_a = np.exp(beta[2 * nt + d] + beta[a] - beta[nt + h])
        self.rho = _fit_rho(hg, ag, mu_h, mu_a, fresh)
        return self

    def expected_goals(self, div, home, away) -> tuple[np.ndarray, np.ndarray]:
        hi = np.array([self.teams.get(t, -1) for t in home])
        ai = np.array([self.teams.get(t, -1) for t in away])
        di = np.array([self.divs.get(x, -1) for x in div])
        # Unknown clubs get an average rating; `evidence_for` exposes that.
        att, dfn = np.r_[self.attack, 0.0], np.r_[self.defence, 0.0]
        lvl = np.r_[self.level, self.level.mean()]
        return (np.exp(lvl[di] + self.home_adv + att[hi] - dfn[ai]),
                np.exp(lvl[di] + att[ai] - dfn[hi]))

    def evidence_for(self, home, away) -> np.ndarray:
        e = np.r_[self.evidence, 0.0]
        return np.minimum(e[[self.teams.get(t, -1) for t in home]], e[[self.teams.get(t, -1) for t in away]])


def _tau(hg, ag, lh, la, rho):
    t = np.ones(np.broadcast(hg, lh).shape)
    t = np.where((hg == 0) & (ag == 0), 1 - lh * la * rho, t)
    t = np.where((hg == 0) & (ag == 1), 1 + lh * rho, t)
    t = np.where((hg == 1) & (ag == 0), 1 + la * rho, t)
    return np.where((hg == 1) & (ag == 1), 1 - rho, t)


def _fit_rho(hg, ag, lh, la, w) -> float:
    low = (hg < 2) & (ag < 2)  # the correction leaves every other score alone
    hg, ag, lh, la, w = (v[low] for v in (hg, ag, lh, la, w))
    grid = np.arange(-0.20, 0.101, 0.01)
    ll = [np.sum(w * np.log(np.clip(_tau(hg, ag, lh, la, r), 1e-6, None))) for r in grid]
    return float(grid[int(np.argmax(ll))])


def score_matrix(lh, la, rho) -> np.ndarray:
    """Probability of every score; shape (matches, home goals, away goals)."""
    lh, la = np.atleast_1d(lh).astype(float), np.atleast_1d(la).astype(float)
    k = np.arange(MAX_GOALS + 1)
    ph = np.exp(k * np.log(lh)[:, None] - lh[:, None] - gammaln(k + 1))
    pa = np.exp(k * np.log(la)[:, None] - la[:, None] - gammaln(k + 1))
    m = ph[:, :, None] * pa[:, None, :]
    hg, ag = np.meshgrid(k, k, indexing="ij")
    rho = np.broadcast_to(np.asarray(rho, float), lh.shape)[:, None, None]
    m = m * np.clip(_tau(hg[None], ag[None], lh[:, None, None], la[:, None, None], rho), 0, None)
    return m / m.sum(axis=(1, 2), keepdims=True)


def markets(lh, la, rho, p1x2=None) -> pd.DataFrame:
    """All markets from one score matrix.

    `p1x2` sets home/draw/away exactly. It matters when a draw suits both clubs at the end of
    a season: a draw can then be 75% likely, which expected goals alone cannot express.
    """
    m = score_matrix(lh, la, rho)
    k = np.arange(MAX_GOALS + 1)
    hg, ag = np.meshgrid(k, k, indexing="ij")
    if p1x2 is not None:
        for i, mask in enumerate((hg > ag, hg == ag, hg < ag)):
            m[:, mask] *= (np.asarray(p1x2)[:, i] / m[:, mask].sum(axis=1))[:, None]
    best = m.reshape(len(m), -1).argmax(axis=1)
    p = lambda mask: m[:, mask].sum(axis=1)
    return pd.DataFrame({
        "xg_h": np.atleast_1d(lh), "xg_a": np.atleast_1d(la),
        "p_h": p(hg > ag), "p_d": p(hg == ag), "p_a": p(hg < ag),
        "p_o15": p(hg + ag > 1), "p_o25": p(hg + ag > 2), "p_o35": p(hg + ag > 3),
        "p_btts": p((hg > 0) & (ag > 0)),
        "likely_score": [f"{b // (MAX_GOALS + 1)}-{b % (MAX_GOALS + 1)}" for b in best],
    })
