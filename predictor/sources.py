"""Match data sources.

Live runs use football-data.co.uk (free, results + bookmaker odds).
openfootball (free, results only) is for offline testing.

Rule for this module: a source either returns valid data or raises SourceError.
It never returns an empty frame in place of an error.
"""
from __future__ import annotations

import csv
import io
import json
import re
import time
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# division code -> (country, tier, display name)
DIVISIONS = {
    "E0": ("England", 1, "Premier League"),
    "E1": ("England", 2, "Championship"),
    "E2": ("England", 3, "League One"),
    "E3": ("England", 4, "League Two"),
    "EC": ("England", 5, "National League"),
    "SC0": ("Scotland", 1, "Scottish Premiership"),
    "SC1": ("Scotland", 2, "Scottish Championship"),
    "SC2": ("Scotland", 3, "Scottish League One"),
    "SC3": ("Scotland", 4, "Scottish League Two"),
    "D1": ("Germany", 1, "Bundesliga"),
    "D2": ("Germany", 2, "2. Bundesliga"),
    "I1": ("Italy", 1, "Serie A"),
    "I2": ("Italy", 2, "Serie B"),
    "SP1": ("Spain", 1, "La Liga"),
    "SP2": ("Spain", 2, "Segunda División"),
    "F1": ("France", 1, "Ligue 1"),
    "F2": ("France", 2, "Ligue 2"),
    "N1": ("Netherlands", 1, "Eredivisie"),
    "B1": ("Belgium", 1, "Jupiler Pro League"),
    "P1": ("Portugal", 1, "Primeira Liga"),
    "T1": ("Turkey", 1, "Süper Lig"),
    "G1": ("Greece", 1, "Super League Greece"),
}

# First season (start year) the source has for each division; the rest go back to 1993.
FIRST_SEASON = {"EC": 2005, "SC0": 1994, "SC2": 1997, "SC3": 1997, "I2": 1997, "F2": 1996,
                "B1": 1995, "T1": 1994, "G1": 1994}
ALL_SEASONS = 99

# odds: average over bookmakers, days before the match. best: highest price on offer at that moment.
# close: average just before kickoff, so known only after the match has started.
ODDS_COLS = ["odds_h", "odds_d", "odds_a", "odds_o25", "odds_u25", "best_h", "best_d", "best_a"]
CLOSE_COLS = ["close_h", "close_d", "close_a", "close_o25", "close_u25"]
RESULT_COLS = ["div", "season", "kickoff", "has_time", "home", "away", "hg", "ag", *ODDS_COLS, *CLOSE_COLS]
FIXTURE_COLS = ["div", "season", "kickoff", "has_time", "home", "away", *ODDS_COLS]

# First complete group wins, so the three prices always come from one column family.
_ODDS_1X2 = [("AvgH", "AvgD", "AvgA"), ("BbAvH", "BbAvD", "BbAvA")]
_BOOKS = ["B365", "WH", "IW", "GB", "LB", "SB"]  # single bookmakers in files from before 2005
_ODDS_OU = [("Avg>2.5", "Avg<2.5"), ("BbAv>2.5", "BbAv<2.5"), ("B365>2.5", "B365<2.5"), ("GB>2.5", "GB<2.5")]
_ODDS_BEST = [("MaxH", "MaxD", "MaxA"), ("BbMxH", "BbMxD", "BbMxA")]
_ODDS_CLOSE = [("AvgCH", "AvgCD", "AvgCA"), ("PSCH", "PSCD", "PSCA"), ("B365CH", "B365CD", "B365CA")]
_ODDS_CLOSE_OU = [("AvgC>2.5", "AvgC<2.5"), ("PC>2.5", "PC<2.5")]


class SourceError(RuntimeError):
    """The source did not return usable data."""


def season_start_year(day: date) -> int:
    """European season containing `day`; July starts a new one."""
    return day.year if day.month >= 7 else day.year - 1


# --------------------------------------------------------------------------
# football-data.co.uk
# --------------------------------------------------------------------------
class FootballData:
    name = "football-data.co.uk"
    base = "https://football-data.co.uk"  # the www address redirects here

    def __init__(self, cache_dir: Path | None = None, seasons: int = 6, today: date | None = None, session=None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.today = today or datetime.now(timezone.utc).date()
        self.seasons = seasons
        self.session = session or requests.Session()

    def _get(self, path: str) -> bytes:
        url, last = f"{self.base}/{path}", None
        for attempt in range(3):
            try:
                r = self.session.get(url, timeout=30)
                if r.status_code == 200 and r.content:
                    return r.content
                last = f"HTTP {r.status_code}, {len(r.content)} bytes"
                if r.status_code in (300, 404):
                    break
            except requests.RequestException as exc:
                last = repr(exc)
            time.sleep(2 * (attempt + 1))
        raise SourceError(f"{url}: {last}")

    def results(self) -> pd.DataFrame:
        current = season_start_year(self.today)
        frames, missing_current = [], []
        for start in range(max(1993, current - self.seasons + 1), current + 1):
            code = f"{start % 100:02d}{(start + 1) % 100:02d}"
            for div in DIVISIONS:
                if start < FIRST_SEASON.get(div, 1993):
                    continue
                cached = self.cache_dir / f"{code}_{div}.csv" if self.cache_dir else None
                # Finished seasons do not change, so they are downloaded once.
                if cached and start < current and cached.exists():
                    raw = cached.read_bytes()
                else:
                    try:
                        raw = self._get(f"mmz4281/{code}/{div}.csv")
                    except SourceError:
                        if start == current:
                            missing_current.append(div)
                            continue
                        raise
                    time.sleep(0.3)
                    parse_football_data(raw, results=True)  # validate before caching
                    if cached and start < current:
                        cached.parent.mkdir(parents=True, exist_ok=True)
                        cached.write_bytes(raw)
                frames.append(parse_football_data(raw, results=True))
        # Files for a new season appear one by one in July and August.
        if missing_current and self.today.month not in (7, 8):
            raise SourceError(f"current season missing for: {', '.join(missing_current)}")
        return _clean_results(pd.concat(frames, ignore_index=True))

    def fixtures(self) -> pd.DataFrame:
        """Upcoming matches. May be empty between the site's updates; that is not an error."""
        return parse_football_data(self._get("fixtures.csv"), results=False)


def _decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace").removeprefix("ï»¿")


def _first_complete(df: pd.DataFrame, groups) -> list[pd.Series]:
    n = len(groups[0])
    out = pd.DataFrame(float("nan"), index=df.index, columns=range(n))
    for group in groups:
        if all(c in df.columns for c in group):
            vals = df[list(group)].apply(pd.to_numeric, errors="coerce")
            vals.columns = range(n)
            use = out[0].isna() & (vals > 1).all(axis=1)
            out[use] = vals[use]
    return [out[i] for i in range(n)]


def _mean_of_books(df: pd.DataFrame) -> list[pd.Series]:
    """Average 1X2 price over the single bookmakers listed, for files without a ready average."""
    prices = []
    for b in _BOOKS:
        cols = [b + s for s in "HDA"]
        if all(c in df.columns for c in cols):
            v = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            prices.append(np.where((v > 1).all(axis=1)[:, None], v, np.nan))
    if not prices:
        return [pd.Series(np.nan, index=df.index)] * 3
    stack = np.stack(prices)
    count = np.isfinite(stack).sum(axis=0)
    mean = np.where(count > 0, np.nansum(stack, axis=0) / np.maximum(count, 1), np.nan)
    return [pd.Series(mean[:, i], index=df.index) for i in range(3)]


def _read_table(text: str) -> pd.DataFrame:
    """Files from 2001 to 2007 have rows with more commas than the header. Those rows are good;
    only the empty cells at the end are surplus, so they are cut off instead of skipping the match."""
    lines = [r for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
    if not lines:
        raise SourceError("empty file")
    head = [c.strip() for c in lines[0]]
    df = pd.DataFrame([[c or None for c in (r + [""] * len(head))[:len(head)]] for r in lines[1:]], columns=head, dtype=object)
    df = df.loc[:, [bool(c) for c in head]]
    return df.loc[:, ~df.columns.duplicated()]


def parse_football_data(raw: bytes, results: bool) -> pd.DataFrame:
    text = _decode(raw)
    if "<html" in text[:500].lower():
        raise SourceError("got a web page instead of CSV")
    df = _read_table(text)
    df = df.rename(columns={"HT": "HomeTeam", "AT": "AwayTeam"})
    need = ["Div", "Date", "HomeTeam", "AwayTeam"] + (["FTHG", "FTAG"] if results else [])
    lost = [c for c in need if c not in df.columns]
    if lost:
        raise SourceError(f"columns missing: {lost}; found {list(df.columns)[:12]}")
    df = df.dropna(subset=["Div", "Date", "HomeTeam", "AwayTeam"])
    df["Div"] = df["Div"].str.strip()
    df = df[df["Div"].isin(DIVISIONS)].reset_index(drop=True)

    day = pd.to_datetime(df["Date"].str.strip(), format="%d/%m/%Y", errors="coerce")
    day = day.fillna(pd.to_datetime(df["Date"].str.strip(), format="%d/%m/%y", errors="coerce"))
    if len(df) and day.isna().mean() > 0.02:
        raise SourceError("dates are not in the expected dd/mm/yyyy format")
    clock = df["Time"].str.strip() if "Time" in df.columns else pd.Series(None, index=df.index, dtype=object)
    has_time = clock.fillna("").str.fullmatch(r"\d{1,2}:\d{2}")
    delta = pd.to_timedelta(clock.where(has_time, "00:00").fillna("00:00") + ":00")
    # The site lists UK time.
    kickoff = (day + delta).dt.tz_localize("Europe/London", ambiguous=True, nonexistent="shift_forward").dt.tz_convert("UTC")

    out = pd.DataFrame({
        "div": df["Div"], "kickoff": kickoff, "has_time": has_time.astype(bool),
        "home": df["HomeTeam"].str.strip(), "away": df["AwayTeam"].str.strip(),
    })
    out["season"] = [season_start_year(d.date()) if pd.notna(d) else -1 for d in day]
    avg, books = _first_complete(df, _ODDS_1X2), _mean_of_books(df)
    have = avg[0].notna()
    for c, a, b in zip(("odds_h", "odds_d", "odds_a"), avg, books):
        out[c] = a.where(have, b)
    for c, a, best in zip(("best_h", "best_d", "best_a"), ("odds_h", "odds_d", "odds_a"), _first_complete(df, _ODDS_BEST)):
        out[c] = best.where(best < 2 * out[a])  # twice the average price is a typing error, not an offer
    out["odds_o25"], out["odds_u25"] = _first_complete(df, _ODDS_OU)
    if not results:
        return out.dropna(subset=["kickoff"])[FIXTURE_COLS].reset_index(drop=True)
    out["close_h"], out["close_d"], out["close_a"] = _first_complete(df, _ODDS_CLOSE)
    out["close_o25"], out["close_u25"] = _first_complete(df, _ODDS_CLOSE_OU)
    out["hg"] = pd.to_numeric(df["FTHG"], errors="coerce")
    out["ag"] = pd.to_numeric(df["FTAG"], errors="coerce")
    return out.dropna(subset=["kickoff", "hg", "ag"])[RESULT_COLS].reset_index(drop=True)


def _clean_results(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise SourceError("no results at all")
    df = df.astype({"hg": int, "ag": int})
    df = df.drop_duplicates(["div", "kickoff", "home", "away"], keep="last")
    return df.sort_values(["kickoff", "div", "home"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# openfootball (offline testing; no odds)
# --------------------------------------------------------------------------
_OF_FILES = {"en.1": "E0", "en.2": "E1", "en.3": "E2", "en.4": "E3", "de.1": "D1", "de.2": "D2",
             "it.1": "I1", "it.2": "I2", "es.1": "SP1", "es.2": "SP2", "fr.1": "F1", "fr.2": "F2",
             "nl.1": "N1", "be.1": "B1", "pt.1": "P1", "tr.1": "T1", "gr.1": "G1", "sco.1": "SC0"}
_TAGS = re.compile(r"\b(FC|AFC|CF|SC|AC|AS|SS|SSC|US|UD|CD|RC|RCD|SD|CA|BC|SV|VfL|VfB|TSG|FSV|OGC|SSV|1\.|\d{4}|\d{2})\b\.?")


_ALIASES = {
    "Borussia Mönchengladbach": "Bor. Mönchengladbach", "Celta de Vigo": "Celta",
    "Club Atlético de Madrid": "Atlético Madrid", "Deportivo Alavés": "Alavés",
    "Espanyol de Barcelona": "Espanyol Barcelona", "Rayo Vallecano de Madrid": "Rayo Vallecano",
    "Real Betis Balompié": "Real Betis", "Real Racing Club de Santander": "Racing Santander",
    "Real Sociedad de Fútbol": "Real Sociedad", "Ascoli Picchio": "Ascoli Calcio",
    "Internazionale Milano": "Inter", "Lazio Roma": "Lazio", "UC Sampdoria": "Sampdoria",
    "ES Troyes": "ESTAC Troyes", "Havre": "Le Havre", "Olympique de Marseille": "Olympique Marseille",
    "Racing Club de Lens": "Lens", "Strasbourg Alsace": "Strasbourg", "AZ Alkmaar": "AZ",
    "Cambuur-Leeuwarden": "Cambuur", "Feyenoord Rotterdam": "Feyenoord", "NEC Nijmegen": "NEC",
    "PSV Eindhoven": "PSV", "SBV Vitesse": "Vitesse", "Twente '": "Twente", "Willem II Tilburg": "Willem II",
    "sc Heerenveen": "Heerenveen", "GD Estoril Praia": "GD Estoril", "Sport Lisboa e Benfica": "SL Benfica",
    "Sporting Clube de Braga": "Sporting Braga", "Sporting Clube de Portugal": "Sporting CP",
}


def short_name(name: str) -> str:
    """openfootball spells clubs differently between seasons ('Arsenal', 'Arsenal FC')."""
    s = re.sub(r"\s*\([A-Z]{3}\)$", "", name)
    s = re.sub(r"\s+", " ", _TAGS.sub(" ", s)).strip(" .-")
    return _ALIASES.get(s, s) or name


class OpenFootball:
    name = "openfootball"

    def __init__(self, folder: Path, seasons: int = 8, today: date | None = None):
        self.folder = Path(folder)
        self.today = today or datetime.now(timezone.utc).date()
        self.seasons = seasons

    def _rows(self):
        current = season_start_year(self.today)
        for start in range(current - self.seasons + 1, current + 1):
            for stem, div in _OF_FILES.items():
                path = self.folder / f"{start}-{(start + 1) % 100:02d}" / f"{stem}.json"
                if not path.exists():
                    continue
                for m in json.loads(path.read_text(encoding="utf-8"))["matches"]:
                    score = m.get("score")
                    ft = score.get("ft") if isinstance(score, dict) else score
                    clock = m.get("time") or ""
                    ok = bool(re.fullmatch(r"\d{1,2}:\d{2}", clock))
                    yield {"div": div, "season": start, "has_time": ok,
                           "kickoff": pd.Timestamp(f"{m['date']} {clock if ok else '00:00'}", tz="UTC"),
                           "home": short_name(m["team1"]), "away": short_name(m["team2"]),
                           "hg": ft[0] if ft else None, "ag": ft[1] if ft else None}

    def _frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self._rows())
        if df.empty:
            raise SourceError(f"no openfootball files in {self.folder}")
        for c in ODDS_COLS + CLOSE_COLS:
            df[c] = float("nan")
        return df

    def results(self) -> pd.DataFrame:
        df = self._frame()
        return _clean_results(df.dropna(subset=["hg", "ag"])[RESULT_COLS])

    def fixtures(self) -> pd.DataFrame:
        df = self._frame()
        start = pd.Timestamp(self.today, tz="UTC")
        df = df[df["hg"].isna() & (df["kickoff"] >= start) & (df["kickoff"] < start + pd.Timedelta(days=10))]
        return df[FIXTURE_COLS].reset_index(drop=True)
