"""Append-only record of predictions, written before kickoff.

One CSV per month in data/ledger/. Rows are never edited, and git keeps the date
each row was committed, so the live track record cannot be polished afterwards.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUMNS = ["made_at", "fixture_id", "div", "kickoff", "home", "away",
           "p_h", "p_d", "p_a", "p_o25", "p_btts", "xg_h", "xg_a", "evidence",
           "odds_h", "odds_d", "odds_a", "odds_o25", "odds_u25", "model_version",
           "best_h", "best_d", "best_a"]
_COMPARE = ["p_h", "p_d", "p_a", "p_o25", "odds_h", "odds_d", "odds_a"]


def fixture_id(row) -> str:
    return f"{row['div']}|{row['kickoff']:%Y-%m-%d}|{row['home']}|{row['away']}"


def load(folder: Path) -> pd.DataFrame:
    files = sorted(Path(folder).glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    for c in ("made_at", "kickoff"):
        df[c] = pd.to_datetime(df[c], utc=True)
    df = df.reindex(columns=COLUMNS)  # older files have no best prices
    return df


def _file_for(folder: Path, now: pd.Timestamp) -> Path:
    """This month's file. A file started with other columns is left as it is, and a new one begins."""
    for suffix in ["", *"bcdefgh"]:
        path = folder / f"{now:%Y-%m}{suffix}.csv"
        if not path.exists() or path.read_text(encoding="utf-8").split("\n", 1)[0].strip() == ",".join(COLUMNS):
            return path
    raise RuntimeError("too many ledger formats in one month")


def append(folder: Path, preds: pd.DataFrame, now: pd.Timestamp) -> int:
    """Add rows for new fixtures, and for known ones whose numbers moved by a point or more."""
    late = preds["kickoff"] <= now
    if late.any():
        raise ValueError(f"{late.sum()} predictions are for matches that already kicked off")
    new = preds.assign(made_at=now)[COLUMNS].copy()
    old = load(folder)
    if len(old):
        last = old.sort_values("made_at").groupby("fixture_id").tail(1).set_index("fixture_id")[_COMPARE].astype(float)
        prev = last.reindex(new["fixture_id"])
        cur = new[_COMPARE].astype(float)
        moved = ((cur.to_numpy() - prev.to_numpy()).__abs__() >= 0.01).any(axis=1)
        odds_came_or_went = (cur.isna().to_numpy() != prev.isna().to_numpy()).any(axis=1)
        new = new[moved | odds_came_or_went]
    if new.empty:
        return 0
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = _file_for(folder, now)
    out = new.copy()
    for c in ("made_at", "kickoff"):
        out[c] = out[c].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    out.round(4).to_csv(path, mode="a", header=not path.exists(), index=False)
    return len(out)


def settle(ledger: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Join the last prediction made before kickoff to the final score."""
    if ledger.empty:
        return ledger.assign(hg=pd.Series(dtype=int), ag=pd.Series(dtype=int))
    valid = ledger[ledger["made_at"] < ledger["kickoff"]]
    last = valid.sort_values("made_at").groupby("fixture_id").tail(1)
    res = results[["div", "home", "away", "kickoff", "hg", "ag"]].rename(columns={"kickoff": "played"})
    j = last.merge(res, on=["div", "home", "away"])
    # Same pairing can happen more than once a season; a match moved by over two days gets a new fixture.
    j = j[(j["played"] - j["kickoff"]).abs() <= pd.Timedelta(days=2)]
    # A match brought forward must not be graded with a prediction made after it started.
    j = j[j["made_at"] < j["played"]]
    return j.drop(columns="played").sort_values("kickoff").reset_index(drop=True)
