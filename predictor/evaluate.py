"""Walk-forward evaluation: fit on the past, predict the next week, repeat.

No match is ever predicted by a model that has seen it or anything after it. The ratings are
refitted every week, the corrections to the odds once per season on all earlier seasons.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import blend
from .model import MODEL_VERSION, add_expected_goals
from .odds import fair_probs
from .sources import DIVISIONS

MIN_EVIDENCE = 5.0      # effective matches needed before a prediction counts as normal
VALUE_THRESHOLD = 0.03  # expected value needed to call something a value bet
TEST_FROM = 2000        # first season with odds
TUNED_BEFORE = 2024     # settings were chosen on seasons before this one; later ones are the clean test
_RNG_SEED = 7


def walk_forward(results: pd.DataFrame, start, end, step_days: int = 7) -> pd.DataFrame:
    """Forecast every match from `start` to `end`. Corrections learn only from seasons inside that period."""
    start, end = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    country = results["div"].map(lambda d: DIVISIONS[d][0])
    results = blend.add_history(add_expected_goals(results), country)
    jobs = [(games, start, end, step_days) for _, games in results.groupby(country)]
    jobs.sort(key=lambda j: -len(j[0]))
    if len(jobs) > 1:
        with ProcessPoolExecutor(min(len(jobs), os.cpu_count() or 1)) as pool:
            out = sum(pool.map(_rate_country, jobs), [])
    else:
        out = _rate_country(jobs[0])
    if not out:
        raise ValueError("nothing to evaluate in this period")
    rated = pd.concat(out).sort_values("kickoff").reset_index(drop=True)
    parts, weights = [], blend.NO_CORRECTION
    for season, block in rated.groupby("season"):
        past = rated[(rated["season"] < season) & (rated["evidence"] >= MIN_EVIDENCE)]
        weights = blend.fit_weights(past, weights)
        parts.append(blend.forecast(block, weights))
    df = pd.concat(parts).sort_values("kickoff").reset_index(drop=True)
    df.attrs["weights"] = [round(float(w), 4) for w in weights]  # those used for the newest season
    return df


def _rate_country(job) -> list[pd.DataFrame]:
    games, start, end, step_days = job
    games = games.sort_values("kickoff", kind="stable")
    out, t, models = [], start, (None, None)
    while t < end:
        nxt = min(t + pd.Timedelta(days=step_days), end)
        oldest, first, last = games["kickoff"].searchsorted([t - pd.Timedelta(days=blend.RATINGS.max_age_days), t, nxt])
        past, block = games.iloc[oldest:first], games.iloc[first:last]
        if len(block) and len(past) >= 50:
            rated, models = blend.rate(past, block, t, models)
            out.append(rated.join(_average_rates(past, block, t)))
        t = nxt
    return out


def _average_rates(past, block, t) -> pd.DataFrame:
    """Baseline: how often each outcome happened in that division over the previous two years."""
    past = past[past["kickoff"] >= t - pd.Timedelta(days=730)]
    rows = {}
    for div in block["div"].unique():
        g = past[past["div"] == div]
        g = g if len(g) >= 100 else past
        rows[div] = {"b_h": (g.hg > g.ag).mean(), "b_d": (g.hg == g.ag).mean(), "b_a": (g.hg < g.ag).mean(),
                     "b_o25": (g.hg + g.ag > 2).mean(), "b_btts": ((g.hg > 0) & (g.ag > 0)).mean()}
    return pd.DataFrame([rows[d] for d in block["div"]], index=block.index)


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def outcome(df) -> np.ndarray:
    return np.where(df["hg"] > df["ag"], 0, np.where(df["hg"] == df["ag"], 1, 2))


def loss_1x2(p, y) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-9, 1)
    return -np.log(p[np.arange(len(y)), y])


def loss_binary(p, y) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return -np.where(y, np.log(p), np.log(1 - p))


def interval(x, n=2000) -> list[float]:
    """95% bootstrap range of the mean."""
    x = np.asarray(x, float)
    if len(x) > 20000:  # the same answer as the bootstrap, without the wait
        half = 1.96 * x.std() / len(x) ** 0.5
        return [round(float(x.mean() - half), 4), round(float(x.mean() + half), 4)]
    rng = np.random.default_rng(_RNG_SEED)
    means = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [round(float(q), 4) for q in np.quantile(means, [0.025, 0.975])]


def main_picks(df: pd.DataFrame) -> pd.DataFrame:
    """Best pick per match, from the markets where the model has proven skill.

    Over 1.5 and Under 4.5 are left out: they land about 80% of the time in any
    match, so they used to fill the top tier without saying anything. BTTS is left
    out because the model did not clearly beat the average rate there.
    """
    options = pd.DataFrame({
        "Home win": df["p_h"], "Draw": df["p_d"], "Away win": df["p_a"],
        "Over 2.5": df["p_o25"], "Under 2.5": 1 - df["p_o25"],
    }, index=df.index)
    return pd.DataFrame({"pick": options.idxmax(axis=1), "pick_prob": options.max(axis=1)})


def pick_won(pick, hg, ag) -> np.ndarray:
    pick, hg, ag = np.asarray(pick), np.asarray(hg), np.asarray(ag)
    total = hg + ag
    known = ["Home win", "Draw", "Away win", "Over 2.5", "Under 2.5"]
    if not np.isin(pick, known).all():
        raise ValueError(f"unknown pick: {set(pick) - set(known)}")
    return np.select([pick == k for k in known],
                     [hg > ag, hg == ag, hg < ag, total > 2, total < 3]).astype(bool)


TIERS = [("Emerald", 0.75), ("Diamond+", 0.68), ("Diamond", 0.60), ("Standard", 0.0)]


def tier_of(prob: float) -> str:
    return next(name for name, floor in TIERS if prob >= floor)


def value_bets(df: pd.DataFrame, threshold: float = VALUE_THRESHOLD, price: str = "odds") -> pd.DataFrame:
    """1X2 bets where model probability x price - 1 is above the threshold.

    `price` is "odds" (average bookmaker) or "best" (highest price on offer).
    `close_ev` is the value of the same bet judged by the odds just before kickoff. It shows
    skill much sooner than profit does, because it does not depend on who won.
    """
    close = fair_probs(df["close_h"], df["close_d"], df["close_a"]) if "close_h" in df else np.full((len(df), 3), np.nan)
    rows = []
    for i, (name, s, hit) in enumerate((("Home win", "h", df["hg"] > df["ag"]), ("Draw", "d", df["hg"] == df["ag"]),
                                        ("Away win", "a", df["hg"] < df["ag"]))):
        odds = df[f"{price}_{s}"]
        ev = df[f"p_{s}"] * odds - 1
        take = (ev > threshold).to_numpy()
        rows.append(pd.DataFrame({"bet": name, "ev": ev[take], "odds": odds[take], "close_ev": close[take, i] * odds[take] - 1,
                                  "profit": np.where(hit[take], odds[take] - 1, -1.0)}))
    return pd.concat(rows)


def _returns(bets: pd.DataFrame) -> dict:
    return {"bets": int(len(bets)), "claimed_ev": round(float(bets.ev.mean()), 4), "roi": round(float(bets.profit.mean()), 4),
            "roi_range": interval(bets.profit),
            "close_ev": round(float(bets.close_ev.mean()), 4) if bets.close_ev.notna().any() else None}


def report(df: pd.DataFrame, source: str) -> dict:
    """Everything the dashboard's track-record page and the go-live gate need."""
    df = df[df["evidence"] >= MIN_EVIDENCE]
    y = outcome(df)
    model, base = df[["p_h", "p_d", "p_a"]].to_numpy(), df[["b_h", "b_d", "b_a"]].to_numpy()
    lm, lb = loss_1x2(model, y), loss_1x2(base, y)
    rep = {
        "model_version": MODEL_VERSION, "source": source,
        "from": str(df["kickoff"].min().date()), "to": str(df["kickoff"].max().date()), "matches": len(df),
        "model_1x2": {"log_loss": round(lm.mean(), 4), "accuracy": round(float((model.argmax(1) == y).mean()), 4)},
        "average_rates_1x2": {"log_loss": round(lb.mean(), 4), "accuracy": round(float((base.argmax(1) == y).mean()), 4)},
        "gain_over_average": {"mean": round((lb - lm).mean(), 4), "range": interval(lb - lm)},
    }
    for key, p, b, hit in (("over25", "p_o25", "b_o25", df.hg + df.ag > 2),
                           ("btts", "p_btts", "b_btts", (df.hg > 0) & (df.ag > 0))):
        m_, b_ = loss_binary(df[p], hit), loss_binary(df[b], hit)
        rep[key] = {"model": round(m_.mean(), 4), "average_rates": round(b_.mean(), 4), "gain_range": interval(b_ - m_)}

    picks = main_picks(df)
    picks["won"] = pick_won(picks["pick"], df["hg"], df["ag"])
    picks["tier"] = picks["pick_prob"].map(tier_of)
    rep["tiers"] = {t: {"picks": int(len(g)), "claimed": round(g.pick_prob.mean(), 4), "won": round(float(g.won.mean()), 4)}
                    for t, _ in TIERS if len(g := picks[picks.tier == t])}
    p, hit = model.ravel(), np.eye(3)[y].ravel()
    bins = np.clip((p * 10).astype(int), 0, 9)
    rep["calibration_1x2"] = [{"claimed": round(p[bins == b].mean(), 4), "happened": round(hit[bins == b].mean(), 4),
                               "n": int((bins == b).sum())} for b in range(10) if (bins == b).sum() >= 30]
    rep["by_division"] = {
        DIVISIONS[d][2]: {"matches": int(len(ix)), "log_loss": round(lm[ix].mean(), 4), "average_rates": round(lb[ix].mean(), 4)}
        for d in df["div"].unique() if len(ix := np.flatnonzero(df["div"] == d)) >= 50}

    priced = df[df["odds_h"].notna()]
    rep["market"] = None
    if len(priced) >= 200:
        yp = outcome(priced)
        l_mod = loss_1x2(priced[["p_h", "p_d", "p_a"]].to_numpy(), yp)
        l_mkt = loss_1x2(fair_probs(priced.odds_h, priced.odds_d, priced.odds_a), yp)
        bets = value_bets(priced)
        rep["market"] = {"matches": len(priced), "market_log_loss": round(l_mkt.mean(), 4),
                         "model_log_loss": round(l_mod.mean(), 4), "gap": round((l_mod - l_mkt).mean(), 4),
                         "gap_range": interval(l_mod - l_mkt), "value_bets": int(len(bets))}
        if len(bets) >= 30:
            rep["market"].update(claimed_ev=round(bets.ev.mean(), 4), roi=round(bets.profit.mean(), 4),
                                 roi_range=interval(bets.profit),
                                 by_odds=[{"odds": str(band), "bets": int(len(g)), "claimed_ev": round(g.ev.mean(), 4),
                                           "roi": round(g.profit.mean(), 4)}
                                          for band, g in bets.groupby(pd.cut(bets.odds, [1, 2, 3, 5, 10, 1000]), observed=True)])
        rep["by_season"] = []
        for season, ix in priced.reset_index(drop=True).groupby("season").groups.items():
            g, diff = priced.iloc[ix], (l_mod - l_mkt)[ix]
            best = value_bets(g, price="best")
            rep["by_season"].append({"season": f"{season}/{(season + 1) % 100:02d}", "matches": len(g), "model": round(l_mod[ix].mean(), 4),
                                     "market": round(l_mkt[ix].mean(), 4), "gap": round(diff.mean(), 5), "best_price_bets": int(len(best)),
                                     "best_price_roi": round(float(best.profit.mean()), 4) if len(best) else None})
        # Seasons that played no part in choosing the settings.
        clean = (priced["season"] >= TUNED_BEFORE).to_numpy()
        if clean.sum() >= 200:
            diff = (l_mod - l_mkt)[clean]
            rep["clean_test"] = {"from_season": TUNED_BEFORE, "matches": int(clean.sum()), "model": round(l_mod[clean].mean(), 4),
                                 "market": round(l_mkt[clean].mean(), 4), "gap": round(diff.mean(), 5), "gap_range": interval(diff)}
        # Kept apart from `market`, which decides the gate: the best price needs accounts at dozens of bookmakers.
        best = value_bets(priced, price="best")
        if len(best) >= 30:
            rep["best_price"] = _returns(best)
            newest = value_bets(priced[clean], price="best")
            if len(newest) >= 30:
                rep["best_price"]["clean_test"] = _returns(newest)
    rep["weights"] = df.attrs.get("weights")
    rep["gate"] = gate(rep)
    return rep


def gate(rep: dict) -> dict:
    """What the dashboard is allowed to show."""
    m = rep.get("market") or {}
    return {
        # Forecasts are worth showing: clearly better than knowing nothing about the teams.
        "forecasts_ok": rep["gain_over_average"]["range"][0] > 0,
        # Stakes stay hidden until value bets made money beyond luck on at least 500 bets.
        # Beating the bookmaker's forecasts by a wide margin means wrong odds or a leak, not skill.
        "staking_ok": (m.get("value_bets", 0) >= 500 and m.get("roi_range", [-1])[0] > 0
                       and m.get("gap", -1) > -0.01),
    }
