"""Goals model and the betting markets derived from it.

Each team gets one attack and one defence rating, fitted on past results with
recent matches counting more (time-weighted Poisson, Dixon-Coles correction for
low scores). One model is fitted per country, so clubs keep their rating when
they move between divisions.

Every market comes from the same score matrix, so they cannot contradict each other.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import gammaln

MODEL_VERSION = "goals-1"
MAX_GOALS = 12


@dataclass(frozen=True)
class Params:
    half_life_days: float = 270.0   # a match this old counts half
    ridge_strength: float = 2.0     # pull of overall strength (attack + defence) towards average
    ridge_openness: float = 40.0    # pull of goal-richness (attack - defence) towards average
    max_age_days: int = 1460        # older matches are ignored


class GoalsModel:
    def __init__(self, params: Params = Params()):
        self.params = params

    def fit(self, results: pd.DataFrame, as_of: pd.Timestamp) -> "GoalsModel":
        """Fit on matches that kicked off before `as_of`. Later rows are never used."""
        age = (as_of - results["kickoff"]).dt.total_seconds().to_numpy() / 86400
        keep = (age > 0) & (age <= self.params.max_age_days)
        df, age = results[keep], age[keep]
        if len(df) < 50:
            raise ValueError(f"only {len(df)} past matches, need 50")
        self.teams = {t: i for i, t in enumerate(sorted(set(df["home"]) | set(df["away"])))}
        self.divs = {d: i for i, d in enumerate(sorted(df["div"].unique()))}
        nt, nd, n = len(self.teams), len(self.divs), len(df)
        weight = 0.5 ** (age / self.params.half_life_days)

        h = df["home"].map(self.teams).to_numpy()
        a = df["away"].map(self.teams).to_numpy()
        d = df["div"].map(self.divs).to_numpy()
        # columns: attack | defence | division level | home advantage
        rows = np.arange(n)
        one = np.ones(n)
        home_x = sparse.csr_matrix((np.r_[one, -one, one, one],
                                    (np.r_[rows, rows, rows, rows],
                                     np.r_[h, nt + a, 2 * nt + d, np.full(n, 2 * nt + nd)])),
                                   shape=(n, 2 * nt + nd + 1))
        away_x = sparse.csr_matrix((np.r_[one, -one, one],
                                    (np.r_[rows, rows, rows], np.r_[a, nt + h, 2 * nt + d])),
                                   shape=(n, 2 * nt + nd + 1))
        X = sparse.vstack([home_x, away_x]).tocsr()
        y = np.r_[df["hg"].to_numpy(float), df["ag"].to_numpy(float)]
        w = np.r_[weight, weight]

        # Strength and openness are shrunk separately: how good a team is shows up
        # much faster in results than whether its matches tend to be high-scoring.
        rs, ro = self.params.ridge_strength, self.params.ridge_openness
        diag = np.r_[np.full(2 * nt, (rs + ro) / 2), np.full(nd + 1, 1e-3)]
        penalty = np.diag(diag)
        ix = np.arange(nt)
        penalty[ix, nt + ix] = penalty[nt + ix, ix] = (rs - ro) / 2
        beta = np.zeros(X.shape[1])
        beta[2 * nt:2 * nt + nd] = np.log(max(0.5, np.average(y, weights=w)))
        for _ in range(50):
            mu = np.exp(np.clip(X @ beta, -4, 3))
            grad = X.T @ (w * (y - mu)) - penalty @ beta
            hess = (X.T @ X.multiply((w * mu)[:, None])).toarray() + penalty
            step = np.linalg.solve(hess, grad)
            beta += np.clip(step, -1, 1)
            if np.abs(step).max() < 1e-7:
                break
        else:
            raise RuntimeError("goals model did not converge")

        self.attack, self.defence = beta[:nt], beta[nt:2 * nt]
        self.level, self.home_adv = beta[2 * nt:2 * nt + nd], beta[-1]
        # Effective number of recent matches behind each rating.
        self.evidence = np.bincount(np.r_[h, a], weights=np.r_[weight, weight], minlength=nt)
        mu = np.exp(X @ beta)
        self.rho = _fit_rho(df["hg"].to_numpy(), df["ag"].to_numpy(), mu[:n], mu[n:], weight)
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

    def predict(self, matches: pd.DataFrame) -> pd.DataFrame:
        lh, la = self.expected_goals(matches["div"], matches["home"], matches["away"])
        out = markets(lh, la, self.rho)
        out["evidence"] = self.evidence_for(matches["home"], matches["away"])
        out.index = matches.index
        return out


def _tau(hg, ag, lh, la, rho):
    t = np.ones(np.broadcast(hg, lh).shape)
    t = np.where((hg == 0) & (ag == 0), 1 - lh * la * rho, t)
    t = np.where((hg == 0) & (ag == 1), 1 + lh * rho, t)
    t = np.where((hg == 1) & (ag == 0), 1 + la * rho, t)
    return np.where((hg == 1) & (ag == 1), 1 - rho, t)


def _fit_rho(hg, ag, lh, la, w) -> float:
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
    m = m * np.clip(_tau(hg[None], ag[None], lh[:, None, None], la[:, None, None], rho), 0, None)
    return m / m.sum(axis=(1, 2), keepdims=True)


def markets(lh, la, rho) -> pd.DataFrame:
    m = score_matrix(lh, la, rho)
    k = np.arange(MAX_GOALS + 1)
    hg, ag = np.meshgrid(k, k, indexing="ij")
    best = m.reshape(len(m), -1).argmax(axis=1)
    p = lambda mask: m[:, mask].sum(axis=1)
    return pd.DataFrame({
        "xg_h": np.atleast_1d(lh), "xg_a": np.atleast_1d(la),
        "p_h": p(hg > ag), "p_d": p(hg == ag), "p_a": p(hg < ag),
        "p_o15": p(hg + ag > 1), "p_o25": p(hg + ag > 2), "p_o35": p(hg + ag > 3),
        "p_btts": p((hg > 0) & (ag > 0)),
        "likely_score": [f"{b // (MAX_GOALS + 1)}-{b % (MAX_GOALS + 1)}" for b in best],
    })


def fair_probs(*odds) -> np.ndarray:
    """Bookmaker odds -> probabilities with the margin removed. NaN if any price is missing."""
    inv = 1 / np.column_stack([np.asarray(o, dtype=float) for o in odds])
    return inv / inv.sum(axis=1, keepdims=True)
