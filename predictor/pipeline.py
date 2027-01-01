"""Daily run: download, check, fit, predict, record, publish.

Nothing is written until every check has passed, so a bad day leaves
yesterday's files untouched and the job red.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import blend, ledger
from .evaluate import (MIN_EVIDENCE, TEST_FROM, VALUE_THRESHOLD, interval, loss_1x2, main_picks, outcome,
                       pick_won, report, tier_of, value_bets, walk_forward)
from .model import MODEL_VERSION, add_expected_goals
from .odds import fair_probs
from .sources import DIVISIONS, SourceError, season_start_year

log = logging.getLogger("predictor")


def check_fresh(results: pd.DataFrame, now: pd.Timestamp) -> None:
    age = (now - results["kickoff"].max()).days
    summer = now.month in (6, 7) or (now.month == 8 and now.day <= 14)
    if age > 14 and not summer:
        raise SourceError(f"newest result is {age} days old; the source looks stuck")


def predict_upcoming(results, fixtures, now) -> pd.DataFrame:
    fixtures = fixtures[fixtures["kickoff"] > now].drop_duplicates(["div", "home", "away", "kickoff"])
    if fixtures.empty:
        return pd.DataFrame()
    past = results[results["kickoff"] < now]
    # Fixtures go through the same calculation as past matches, with the score still empty.
    both = pd.concat([past.assign(upcoming=False), fixtures.assign(upcoming=True)], ignore_index=True)
    country = both["div"].map(lambda d: DIVISIONS[d][0])
    both = blend.add_history(add_expected_goals(both), country)
    parts = []
    for _, games in both.groupby(country):
        block = games[games["upcoming"]]
        if len(block):
            rated, _ = blend.rate(games[~games["upcoming"]], block, now)
            parts.append(blend.forecast(rated))
    out = pd.concat(parts).sort_values(["kickoff", "div", "home"]).reset_index(drop=True)
    unknown = out["evidence"] == 0
    if len(out) >= 10 and unknown.mean() > 0.2:
        names = sorted(set(out.loc[unknown, "home"]) | set(out.loc[unknown, "away"]))[:10]
        raise SourceError(f"{unknown.sum()} of {len(out)} fixtures have clubs without results, "
                          f"so names probably do not match: {names}")
    out["fixture_id"] = [ledger.fixture_id(r) for _, r in out.iterrows()]
    out["model_version"] = MODEL_VERSION
    return out


def describe(preds: pd.DataFrame) -> list[dict]:
    """Rows for the dashboard."""
    if preds.empty:
        return []
    df = preds.join(main_picks(preds))
    fair = fair_probs(df.odds_h, df.odds_d, df.odds_a)
    rows = []
    for i, (_, r) in enumerate(df.iterrows()):
        thin = bool(r.evidence < MIN_EVIDENCE)
        row = {
            "id": r.fixture_id, "div": r["div"], "league": DIVISIONS[r["div"]][2], "country": DIVISIONS[r["div"]][0],
            "kickoff": r.kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"), "has_time": bool(r.has_time),
            "home": r.home, "away": r.away,
            **{k: round(float(r[k]), 4) for k in ("p_h", "p_d", "p_a", "p_o15", "p_o25", "p_o35", "p_btts", "xg_h", "xg_a")},
            "score": r.likely_score, "thin_data": thin,
            "pick": r.pick, "pick_prob": round(float(r.pick_prob), 4),
            "tier": "Thin data" if thin else tier_of(r.pick_prob),
            "odds": None, "market": None, "best": None, "value": [],
        }
        if not np.isnan(fair[i]).any():
            row["odds"] = {"h": r.odds_h, "d": r.odds_d, "a": r.odds_a}
            row["market"] = {k: round(float(v), 4) for k, v in zip("hda", fair[i])}
        if not np.isnan([r.best_h, r.best_d, r.best_a]).any():
            row["best"] = {"h": r.best_h, "d": r.best_d, "a": r.best_a}
            if not thin:
                row["value"] = [{"bet": n, "odds": float(r["best_" + s]), "average_odds": float(r["odds_" + s]),
                                 "ev": round(float(r["p_" + s] * r["best_" + s] - 1), 4)}
                                for n, s in (("Home win", "h"), ("Draw", "d"), ("Away win", "a"))
                                if r["p_" + s] * r["best_" + s] - 1 > VALUE_THRESHOLD]
        rows.append(row)
    return rows


def live_record(settled: pd.DataFrame) -> dict:
    """Track record of predictions really made before kickoff."""
    df = settled[settled["evidence"] >= MIN_EVIDENCE].reset_index(drop=True) if len(settled) else settled
    if df.empty:
        return {"matches": 0, "recent": []}
    df = df.join(main_picks(df))
    df["won"] = pick_won(df["pick"], df["hg"], df["ag"])
    df["tier"] = df["pick_prob"].map(tier_of)
    y = outcome(df)
    rec = {"matches": len(df), "log_loss": round(float(loss_1x2(df[["p_h", "p_d", "p_a"]], y).mean()), 4),
           "tiers": {t: {"picks": int(len(g)), "claimed": round(g.pick_prob.mean(), 4), "won": round(float(g.won.mean()), 4)}
                     for t, g in df.groupby("tier")}}
    priced = df[df["odds_h"].notna()]
    if len(priced):
        yp = outcome(priced)
        rec["priced"] = {
            "matches": len(priced),
            "model_log_loss": round(float(loss_1x2(priced[["p_h", "p_d", "p_a"]], yp).mean()), 4),
            "market_log_loss": round(float(loss_1x2(fair_probs(priced.odds_h, priced.odds_d, priced.odds_a), yp).mean()), 4)}
        bets = value_bets(priced, price="best")
        if len(bets):
            rec["paper_bets"] = {"bets": int(len(bets)), "roi": round(float(bets.profit.mean()), 4)}
            if len(bets) >= 30:
                rec["paper_bets"]["roi_range"] = interval(bets.profit)
    rec["recent"] = [{"kickoff": r.kickoff.strftime("%Y-%m-%d"), "league": DIVISIONS[r["div"]][2],
                      "match": f"{r.home} - {r.away}", "score": f"{r.hg}-{r.ag}", "pick": r.pick,
                      "pick_prob": round(float(r.pick_prob), 4), "tier": r.tier, "won": bool(r.won)}
                     for _, r in df.sort_values("kickoff", ascending=False).head(300).iterrows()]
    return rec


def tables(results: pd.DataFrame, season: int) -> dict:
    """Standings from results. Ties: goal difference, then goals scored. No points deductions."""
    out, df = {}, results[results["season"] == season]
    for div, g in df.groupby("div"):
        home = pd.DataFrame({"team": g.home, "gf": g.hg, "ga": g.ag})
        away = pd.DataFrame({"team": g.away, "gf": g.ag, "ga": g.hg})
        a = pd.concat([home, away])
        a["w"], a["d"], a["l"] = a.gf > a.ga, a.gf == a.ga, a.gf < a.ga
        t = a.groupby("team").agg(played=("gf", "size"), won=("w", "sum"), drawn=("d", "sum"),
                                  lost=("l", "sum"), gf=("gf", "sum"), ga=("ga", "sum")).reset_index()
        t["gd"], t["points"] = t.gf - t.ga, 3 * t.won + t.drawn
        t = t.sort_values(["points", "gd", "gf", "team"], ascending=[False, False, False, True])
        out[DIVISIONS[div][2]] = json.loads(t.to_json(orient="records"))
    return out


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def update(source, data_dir: Path, now: pd.Timestamp | None = None, allow_stale: bool = False) -> dict:
    data_dir = Path(data_dir)
    results = source.results()
    fixtures = source.fixtures()
    # The clock is read after the download, which can take minutes. Otherwise a match that
    # kicked off meanwhile would be recorded as predicted before kickoff.
    now = now or pd.Timestamp.now(tz="UTC").ceil("s")
    if not allow_stale:
        check_fresh(results, now)
    log.info("%d results up to %s, %d fixtures listed", len(results), results.kickoff.max().date(), len(fixtures))
    preds = predict_upcoming(results, fixtures, now)
    app = {"updated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "source": source.name, "model_version": MODEL_VERSION,
           "last_result": results.kickoff.max().strftime("%Y-%m-%d"), "results_used": len(results),
           "upcoming": describe(preds), "tables": tables(results, season_start_year(now.date()))}
    # All inputs are good from here on.
    added = ledger.append(data_dir / "ledger", preds, now) if len(preds) else 0
    app["live"] = live_record(ledger.settle(ledger.load(data_dir / "ledger"), results))
    _write_json(data_dir / "app.json", app)
    log.info("%d upcoming predictions, %d ledger rows added, %d settled", len(preds), added, app["live"]["matches"])
    return app


def evaluate(source, data_dir: Path, now: pd.Timestamp | None = None) -> dict:
    now = now or pd.Timestamp.now(tz="UTC").floor("s")
    results = source.results()
    rep = report(walk_forward(results, f"{TEST_FROM}-07-01", now.strftime("%Y-%m-%d")), source.name)
    rep["made_at"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    _write_json(Path(data_dir) / "evaluation.json", rep)
    return rep
