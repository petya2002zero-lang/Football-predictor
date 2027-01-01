"""The forecast: the match's own odds, corrected by what the ratings know and the odds miss.

The odds are the best single forecast there is. They still make small, repeated mistakes:
they follow recent scores too closely, and they are slow to follow clubs whose price kept
moving in one direction before earlier matches. The size of each correction is fitted on
past seasons (`fit_weights`), never on the season being predicted.

Without odds the ratings forecast the match alone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .model import RATINGS, SCORES_ONLY, GoalsModel, markets
from .odds import fair_probs, implied_goals

FEATURES = ["ratings", "scores", "drift_45", "drift_300", "points_45", "favourite"]
PRIOR_MATCHES = 2.0   # a club's history starts as if it had this many neutral matches
RIDGE = 0.6           # keeps corrections small while there are few past seasons to learn from
NO_CORRECTION = np.r_[1.0, 0.0, np.zeros(len(FEATURES))]  # trust in the odds | draw | one per feature

# Fitted on all seasons up to 2025/26. `python -m predictor evaluate` prints new ones; update them each summer.
WEIGHTS = np.array([1.0286, 0.0365, 0.0950, -0.0161, 1.8222, -0.7720, -0.1588, 0.0304])


def _supremacy(home, away) -> np.ndarray:
    return np.log(np.asarray(home, float)) - np.log(np.asarray(away, float))


def _club_history(club, day, value, half_life) -> np.ndarray:
    """Time-weighted average of `value` over the club's earlier matches. Rows must be in date order per club."""
    out, total, weight = np.zeros(len(value)), 0.0, 0.0
    for i in range(len(value)):
        if i == 0 or club[i] != club[i - 1]:
            total = weight = 0.0
        else:
            fade = 0.5 ** ((day[i] - day[i - 1]) / half_life)
            total, weight = total * fade, weight * fade
        out[i] = total / (weight + PRIOR_MATCHES)
        if value[i] == value[i]:  # unplayed or unpriced matches add nothing
            total, weight = total + value[i], weight + 1
    return out


def add_history(matches: pd.DataFrame, country: pd.Series) -> pd.DataFrame:
    """Home-minus-away history features. Each row only sees earlier matches of its two clubs."""
    df, n = matches, len(matches)
    drift = _supremacy(df["close_goals_h"], df["close_goals_a"]) - _supremacy(df["early_h"], df["early_a"])
    p = fair_probs(df["odds_h"], df["odds_d"], df["odds_a"])
    hg, ag = df["hg"].to_numpy(float), df["ag"].to_numpy(float)
    played = np.isfinite(hg) & np.isfinite(ag)
    points = lambda won, drawn: np.where(played, 3.0 * won + drawn, np.nan)
    luck_h = points(hg > ag, hg == ag) - (3 * p[:, 0] + p[:, 1])
    luck_a = points(ag > hg, hg == ag) - (3 * p[:, 2] + p[:, 1])
    day = df["kickoff"].dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
    day = np.tile((day - pd.Timestamp("1990-01-01")).dt.days.to_numpy(), 2)
    club = pd.factorize(pd.concat([country + "|" + df["home"], country + "|" + df["away"]]))[0]
    order = np.lexsort((day, club))
    out = df.copy()
    for name, value, half_life in (("drift_45", np.r_[drift, -drift], 45), ("drift_300", np.r_[drift, -drift], 300),
                                   ("points_45", np.r_[luck_h, luck_a], 45)):
        history = np.empty(2 * n)
        history[order] = _club_history(club[order], day[order], value[order], half_life)
        out[name] = history[:n] - history[n:]
    return out


def rate(past: pd.DataFrame, block: pd.DataFrame, as_of: pd.Timestamp, start=(None, None)):
    """Forecast `block` with both rating models fitted on matches before `as_of`."""
    full = GoalsModel(RATINGS).fit(past, as_of, start[0])
    scores = GoalsModel(SCORES_ONLY).fit(past, as_of, start[1])
    lh, la = full.expected_goals(block["div"], block["home"], block["away"])
    sh, sa = scores.expected_goals(block["div"], block["home"], block["away"])
    out = pd.DataFrame({"rate_h": lh, "rate_a": la, "rate_rho": full.rho, "score_h": sh, "score_a": sa,
                        "evidence": full.evidence_for(block["home"], block["away"])}, index=block.index)
    return block.join(out), (full, scores)


def _inputs(df: pd.DataFrame):
    """Log-probabilities of the odds, and the corrections' features."""
    with np.errstate(divide="ignore"):
        log_odds = np.log(fair_probs(df["odds_h"], df["odds_d"], df["odds_a"]))
    odds = _supremacy(df["early_h"], df["early_a"])
    x = np.column_stack([_supremacy(df["rate_h"], df["rate_a"]) - odds, _supremacy(df["score_h"], df["score_a"]) - odds,
                         df["drift_45"], df["drift_300"], df["points_45"], odds * np.abs(odds)])
    return log_odds, x


def _log_probs(weights, log_odds, x) -> np.ndarray:
    push = x @ weights[2:] / 2
    u = weights[0] * log_odds + np.column_stack([push, np.full(len(push), weights[1]), -push])
    u = u - u.max(axis=1, keepdims=True)
    return u - np.log(np.exp(u).sum(axis=1, keepdims=True))


def fit_weights(past: pd.DataFrame, start=NO_CORRECTION) -> np.ndarray:
    """Corrections that would have forecast `past` best."""
    log_odds, x = _inputs(past)
    ok = np.isfinite(log_odds).all(axis=1) & np.isfinite(x).all(axis=1)
    if ok.sum() < 5000:
        return NO_CORRECTION
    log_odds, x, n, rows = log_odds[ok], x[ok], ok.sum(), np.arange(ok.sum())
    hg, ag = past["hg"].to_numpy()[ok], past["ag"].to_numpy()[ok]
    y = np.where(hg > ag, 0, np.where(hg == ag, 1, 2))

    def loss(w):
        lp = _log_probs(w, log_odds, x)
        err = np.exp(lp)
        err[rows, y] -= 1
        grad = np.r_[(err * log_odds).sum(), err[:, 1].sum(), x.T @ (err[:, 0] - err[:, 2]) / 2]
        return (-lp[rows, y].sum() + RIDGE * (w[2:] ** 2).sum()) / n, (grad + np.r_[0, 0, 2 * RIDGE * w[2:]]) / n

    fit = minimize(loss, start, jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(f"blend did not converge: {fit.message}")
    return fit.x


def forecast(rated: pd.DataFrame, weights=None) -> pd.DataFrame:
    """All markets for matches that went through `rate` and `add_history`."""
    weights = WEIGHTS if weights is None else np.asarray(weights, float)
    lh, la, rho = (rated[c].to_numpy(float).copy() for c in ("rate_h", "rate_a", "rate_rho"))
    log_odds, x = _inputs(rated)
    priced = np.isfinite(log_odds).all(axis=1) & np.isfinite(x).all(axis=1)
    out = markets(lh, la, rho)
    if priced.any():
        p = np.exp(_log_probs(weights, log_odds[priced], x[priced]))
        over = fair_probs(rated["odds_o25"], rated["odds_u25"])[:, 0]
        over = np.where(np.isfinite(over), over, out["p_o25"])
        corrected = markets(*implied_goals(p, over[priced]), p1x2=p)
        corrected.index = out.index[priced]
        out.loc[priced] = corrected
    out.index = rated.index
    return rated.join(out)
