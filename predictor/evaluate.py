"""Walk-forward evaluation: fit on the past, predict the next week, repeat.

No match is ever predicted by a model that has seen it or anything after it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import MODEL_VERSION, GoalsModel, Params, fair_probs
from .sources import DIVISIONS

MIN_EVIDENCE = 5.0      # effective matches needed before a prediction counts as normal
VALUE_THRESHOLD = 0.03  # expected value needed to call something a value bet
_RNG_SEED = 7


def walk_forward(results: pd.DataFrame, start, end, params: Params = Params(), step_days: int = 7) -> pd.DataFrame:
    start, end = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    country = results["div"].map(lambda d: DIVISIONS[d][0])
    out = []
    for _, games in results.groupby(country):
        t = start
        while t < end:
            nxt = min(t + pd.Timedelta(days=step_days), end)
            block = games[(games["kickoff"] >= t) & (games["kickoff"] < nxt)]
            past = games[games["kickoff"] < t]
            if len(block) and len(past) >= 50:
                pred = GoalsModel(params).fit(past, t).predict(block)
                out.append(block.join(pred).join(_average_rates(past, block, t)))
            t = nxt
    if not out:
        raise ValueError("nothing to evaluate in this period")
    return pd.concat(out).sort_values("kickoff").reset_index(drop=True)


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


def value_bets(df: pd.DataFrame, threshold: float = VALUE_THRESHOLD) -> pd.DataFrame:
    """1X2 bets where model probability x odds - 1 is above the threshold."""
    rows = []
    for name, p, o, hit in (("Home win", "p_h", "odds_h", df["hg"] > df["ag"]),
                            ("Draw", "p_d", "odds_d", df["hg"] == df["ag"]),
                            ("Away win", "p_a", "odds_a", df["hg"] < df["ag"])):
        ev = df[p] * df[o] - 1
        take = ev > threshold
        rows.append(pd.DataFrame({"bet": name, "ev": ev[take], "odds": df[o][take],
                                  "profit": np.where(hit[take], df[o][take] - 1, -1.0)}))
    return pd.concat(rows)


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
