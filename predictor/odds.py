"""Bookmaker odds -> probabilities -> expected goals.

Missing odds are NaN all the way through; they never turn into a number.
"""
from __future__ import annotations

import numpy as np

_K = np.arange(13)
_LOGFACT = np.cumsum(np.log(np.maximum(_K, 1)))


def fair_probs(*odds) -> np.ndarray:
    """Odds -> probabilities with the margin removed. NaN if any price is missing.

    Uses the power method: 1/odds is raised to the power that makes the row sum to 1.
    Bookmakers put more of their margin on outsiders, and dividing by the sum, the
    simpler way, leaves outsiders looking too likely.
    """
    raw = np.column_stack([np.asarray(o, dtype=float) for o in odds])
    with np.errstate(divide="ignore", invalid="ignore"):
        logq = -np.log(np.where(raw > 1, raw, np.nan))
    k = np.ones(len(logq))
    for _ in range(50):
        p = np.exp(k[:, None] * logq)
        step = (p.sum(1) - 1) / -(p * logq).sum(1)
        k = k + step
        if not np.nanmax(np.abs(step), initial=0) > 1e-12:
            break
    p = np.exp(k[:, None] * logq)
    return p / p.sum(1, keepdims=True)


def _margins(lh, la, rho):
    """P(home), P(draw), P(away), P(over 2.5) of the goals model, without building markets()."""
    ph = np.exp(_K * np.log(lh)[:, None] - lh[:, None] - _LOGFACT)
    pa = np.exp(_K * np.log(la)[:, None] - la[:, None] - _LOGFACT)
    below = np.cumsum(pa, 1)
    home = (ph[:, 1:] * below[:, :-1]).sum(1)
    draw = (ph * pa).sum(1)
    total = ph.sum(1) * pa.sum(1)
    under = (ph[:, 0] * below[:, 2] + ph[:, 1] * below[:, 1] + ph[:, 2] * below[:, 0])
    # Dixon-Coles moves probability between 0-0, 1-1 (draws) and 1-0, 0-1.
    shift = lh * la * np.exp(-lh - la) * rho
    return np.column_stack([home + shift, draw - 2 * shift, total - home - draw + shift, total - under]) / total[:, None]


def implied_goals(p1x2: np.ndarray, p_over25: np.ndarray, default_rho: float = -0.05):
    """Expected goals (home, away) and rho for which the goals model repeats the given probabilities.

    With an Over 2.5 price all three are solved. Without one, rho is fixed at `default_rho`
    and the draw price shows how many goals are expected.
    """
    p1x2, over = np.asarray(p1x2, float), np.asarray(p_over25, float)
    n = len(p1x2)
    lh, la, rho = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    ok = np.isfinite(p1x2).all(1)
    for use, solve_rho in ((ok & np.isfinite(over), True), (ok & ~np.isfinite(over), False)):
        if not use.any():
            continue
        p = p1x2[use]
        target = np.column_stack([p[:, 0], p[:, 2], over[use]]) if solve_rho else p[:, [0, 2]]
        cols = [0, 2, 3] if solve_rho else [0, 2]
        x = np.column_stack([np.log(1.35) + 0.9 * (p[:, 0] - p[:, 2]), np.log(1.35) - 0.9 * (p[:, 0] - p[:, 2]),
                             np.full(len(p), default_rho)])
        f = lambda x: _margins(np.exp(x[:, 0]), np.exp(x[:, 1]), x[:, 2])[:, cols]
        m = len(cols)
        todo = np.arange(len(x))  # rows not solved yet
        for _ in range(40):
            every, x = x, x[todo]
            f0 = f(x)
            r = target[todo] - f0
            jac = np.empty((len(x), m, m))
            for j in range(m):
                e = np.zeros(3)
                e[j] = 1e-5
                jac[:, :, j] = (f(x + e) - f0) / 1e-5
            # A little damping keeps unusual prices from sending the search away.
            jtj = np.einsum("nij,nik->njk", jac, jac) + 1e-9 * np.eye(m)
            step = np.linalg.solve(jtj, np.einsum("nij,ni->nj", jac, r)[:, :, None])[:, :, 0]
            x[:, :m] += np.clip(step, -0.4, 0.4)
            x[:, :2] = np.clip(x[:, :2], np.log(0.05), np.log(7))
            x[:, 2] = np.clip(x[:, 2], -0.35, 0.25)
            moved = np.abs(x - every[todo]).max(axis=1) > 1e-9
            every[todo] = x
            x, todo = every, todo[moved & (np.abs(r).max(axis=1) > 1e-10)]
            if not len(todo):
                break
        lh[use], la[use], rho[use] = np.exp(x[:, 0]), np.exp(x[:, 1]), x[:, 2]
    return lh, la, rho
