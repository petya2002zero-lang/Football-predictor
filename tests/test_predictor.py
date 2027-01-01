from datetime import date

import numpy as np
import pandas as pd
import pytest

from predictor import blend, ledger, pipeline
from predictor.evaluate import gate, main_picks, pick_won, value_bets, walk_forward
from predictor.model import GoalsModel, add_expected_goals, markets, score_matrix
from predictor.odds import fair_probs, implied_goals
from predictor.sources import (FIXTURE_COLS, ODDS_COLS, CLOSE_COLS, FootballData, SourceError,
                               parse_football_data, season_start_year)

HEAD = "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,B365H,B365D,B365A,AvgH,AvgD,AvgA,Avg>2.5,Avg<2.5,AvgCH,AvgCD,AvgCA\n"
SEASON = ("\ufeff" + HEAD +
          "E0,15/08/2025,20:00,Liverpool,Bournemouth,4,2,H,1.30,6.00,8.50,1.31,5.90,8.70,1.40,2.95,1.29,6.1,9.0\n"
          "E0,20/12/2025,15:00,Arsenal,Everton,1,1,D,1.40,,8.0,,,,1.80,2.00,,,\n"
          ",,,,,,,,,,,,,,,,,,\n").encode("utf-8")
FIXTURES = ("\ufeffDiv,Date,Time,HomeTeam,AwayTeam,Referee,B365H,B365D,B365A,AvgH,AvgD,AvgA\n"
            "E0,02/01/2027,15:00,Alpha,Beta,X,2.0,3.4,4.0,2.05,3.45,3.9\n"
            "SP1,02/01/2027,20:00,Gamma,Delta,X,3.0,3.1,2.5,3.05,3.15,2.55\n"
            "ZZ9,02/01/2027,20:00,No,League,X,3.0,3.1,2.5,3.05,3.15,2.55\n").encode("utf-8")


def fake_results(n_rounds=30, div="E0", end="2026-12-28", seed=0):
    """Eight clubs; T0 strongest, T7 weakest."""
    rng = np.random.default_rng(seed)
    teams, rows = [f"T{i}" for i in range(8)], []
    t = pd.Timestamp(end, tz="UTC") - pd.Timedelta(days=3 * n_rounds)
    for r in range(n_rounds):
        order = rng.permutation(8)
        for h, a in order.reshape(4, 2):
            rows.append({"div": div, "season": 2026, "kickoff": t + pd.Timedelta(days=3 * r), "has_time": True,
                         "home": teams[h], "away": teams[a],
                         "hg": rng.poisson(np.exp(0.35 + 0.12 * (a - h))), "ag": rng.poisson(np.exp(0.1 + 0.12 * (h - a)))})
    df = pd.DataFrame(rows)
    df[ODDS_COLS + CLOSE_COLS] = np.nan
    return df


def fixtures_for(pairs, when="2026-12-31 15:00", div="E0", odds=None):
    df = pd.DataFrame([{"div": div, "season": 2026, "kickoff": pd.Timestamp(when, tz="UTC"), "has_time": True,
                        "home": h, "away": a} for h, a in pairs])
    df[ODDS_COLS] = np.nan
    if odds:
        for i, (h, d, a) in enumerate(odds):
            df.loc[i, ["odds_h", "odds_d", "odds_a"]] = h, d, a
    return df[FIXTURE_COLS]


class Fake:
    name = "fake"

    def __init__(self, results, fixtures):
        self._r, self._f = results, fixtures

    def results(self): return self._r
    def fixtures(self): return self._f


NOW = pd.Timestamp("2026-12-30 09:00", tz="UTC")


# ---- parsing -------------------------------------------------------------
def test_parse_results():
    df = parse_football_data(SEASON, results=True)
    assert list(df.home) == ["Liverpool", "Arsenal"] and list(df.hg) == [4, 1]
    assert df.kickoff[0] == pd.Timestamp("2025-08-15 19:00", tz="UTC")   # UK summer time
    assert df.kickoff[1] == pd.Timestamp("2025-12-20 15:00", tz="UTC")
    assert (df.odds_h[0], df.odds_d[0], df.odds_a[0]) == (1.31, 5.90, 8.70)
    assert np.isnan(df.odds_h[1]), "an incomplete set of prices must be missing, not mixed or zero"


def test_parse_fixtures_keeps_each_matchs_own_odds():
    df = parse_football_data(FIXTURES, results=False).set_index("home")
    assert list(df.index) == ["Alpha", "Gamma"]
    assert df.loc["Alpha", "odds_h"] == 2.05 and df.loc["Gamma", "odds_h"] == 3.05


@pytest.mark.parametrize("raw", [b"<!DOCTYPE HTML><html>Not found</html>", b"a,b\n1,2\n"])
def test_bad_download_raises(raw):
    with pytest.raises(SourceError):
        parse_football_data(raw, results=True)


def test_season_is_not_hardcoded():
    assert season_start_year(date(2026, 12, 30)) == 2026
    assert season_start_year(date(2027, 5, 1)) == 2026
    assert season_start_year(date(2027, 8, 1)) == 2027


def test_failed_download_raises_instead_of_returning_nothing(monkeypatch):
    class Dead:
        def get(self, url, timeout):
            return type("R", (), {"status_code": 404, "content": b""})()
    with pytest.raises(SourceError):
        FootballData(session=Dead(), today=date(2026, 12, 30)).results()


# ---- model ---------------------------------------------------------------
def test_model_learns_strength_and_home_advantage():
    m = GoalsModel(blend.SCORES_ONLY).fit(fake_results(200), NOW)
    lh, la = m.expected_goals(["E0", "E0"], ["T0", "T3"], ["T7", "T4"])
    assert lh[0] > 1.5 * la[0]
    assert m.home_adv > 0.05


def test_model_never_uses_the_future():
    past = fake_results(60)
    future = past.assign(kickoff=past.kickoff + pd.Timedelta(days=400), hg=9, ag=0)
    f = fixtures_for([("T1", "T2")])
    a, _ = blend.rate(past, f, NOW)
    b, _ = blend.rate(pd.concat([past, future]), f, NOW)
    pd.testing.assert_frame_equal(a, b)


def priced_results(n_rounds=60):
    """Results with early odds, and closing odds that always move towards T0."""
    r = fake_results(n_rounds)
    gap = 0.12 * (r.away.str[1:].astype(int) - r.home.str[1:].astype(int))
    moved = gap + 0.15 * (r.home == "T0") - 0.15 * (r.away == "T0")
    for shift, names in ((gap, ("odds_h", "odds_d", "odds_a", "odds_o25", "odds_u25")),
                         (moved, ("close_h", "close_d", "close_a", "close_o25", "close_u25"))):
        m = markets(np.exp(0.35 + shift), np.exp(0.1 - shift), -0.05)
        for c, p in zip(names, (m.p_h, m.p_d, m.p_a, m.p_o25, 1 - m.p_o25)):
            r[c] = 1 / (p.to_numpy() * 1.05)
    return r


def test_implied_goals_invert_the_goals_model():
    lh, la, rho = np.array([1.6, 0.4, 3.2]), np.array([1.1, 2.9, 0.5]), np.array([-0.05, -0.12, 0.02])
    m = markets(lh, la, rho)
    got = implied_goals(m[["p_h", "p_d", "p_a"]].to_numpy(), m.p_o25.to_numpy())
    np.testing.assert_allclose(got, (lh, la, rho), atol=1e-5)
    assert np.isnan(implied_goals(np.full((1, 3), np.nan), np.array([0.5]))[0]).all()


def test_history_only_sees_earlier_matches():
    r = priced_results()
    country = pd.Series("England", index=r.index)
    a = blend.add_history(add_expected_goals(r), country)
    changed = r.copy()
    last = r.kickoff == r.kickoff.max()
    changed.loc[last, ["hg", "ag", "close_h", "close_d", "close_a"]] = [9, 0, 1.01, 20.0, 50.0]
    b = blend.add_history(add_expected_goals(changed), country)
    cols = ["drift_45", "drift_300", "points_45"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    home = a[last & (a.home == "T0")], a[last & (a.away == "T0")]
    assert (home[0].drift_45 > 0).all() and (home[1].drift_45 < 0).all(), "odds kept moving towards T0"


def test_forecast_follows_odds_and_falls_back_to_ratings():
    r = priced_results()
    fx = fixtures_for([("T2", "T5"), ("T3", "T4")], odds=[(1.27, 5.5, 12.0)])
    p = pipeline.predict_upcoming(r, fx, NOW).set_index("home")
    assert p.loc["T2", "p_h"] == pytest.approx(0.76, abs=0.05), "the match's own odds lead"
    assert 0.3 < p.loc["T3", "p_h"] < 0.6, "no odds: ratings only"
    np.testing.assert_allclose(p.p_h + p.p_d + p.p_a, 1)


def test_match_where_a_draw_suits_both_clubs():
    """Verona - Empoli 2013: the draw was 1.27. Cutting it back to a normal level invented a huge edge."""
    fx = fixtures_for([("T1", "T2"), ("T3", "T4")])
    fx.loc[1, ["odds_h", "odds_d", "odds_a", "odds_o25", "odds_u25"]] = 4.09, 1.27, 12.9, 3.2, 1.33
    p = pipeline.predict_upcoming(priced_results(), fx, NOW).set_index("home")
    assert p.loc["T3", "p_d"] > 0.65 and p.loc["T1", "p_d"] < 0.35


def test_weights_are_plausible():
    assert len(blend.WEIGHTS) == 2 + len(blend.FEATURES)
    assert 0.95 < blend.WEIGHTS[0] < 1.1, "the odds must keep leading"


def test_rows_with_surplus_commas_are_kept():
    raw = (HEAD + "E0,15/08/2003,,Arsenal,Everton,2,1,H,1.4,4,8,,,,,,,,,,,,\n").encode()
    df = parse_football_data(raw, results=True)
    assert len(df) == 1 and df.odds_h[0] == 1.4


def test_best_price_typing_errors_are_ignored():
    head = "Div,Date,HomeTeam,AwayTeam,AvgH,AvgD,AvgA,MaxH,MaxD,MaxA\n"
    raw = (head + "E0,02/01/2027,A,B,2.0,3.4,4.0,2.1,3.6,41\nE0,02/01/2027,C,D,2.0,3.4,4.0,2.1,3.6,4.2\n").encode()
    assert np.isnan(parse_football_data(raw, results=False).best_a[0]) and parse_football_data(raw, results=False).best_a[1] == 4.2


def test_walk_forward_ignores_results_of_the_block_it_predicts():
    r = fake_results(60)
    start = r.kickoff.max() - pd.Timedelta(days=6)
    a = walk_forward(r, start.tz_localize(None), "2026-12-29")
    r2 = r.copy(); r2.loc[r2.kickoff >= start, ["hg", "ag"]] = [7, 0]
    b = walk_forward(r2, start.tz_localize(None), "2026-12-29")
    np.testing.assert_allclose(a.p_h, b.p_h)


def test_markets_are_consistent():
    m = markets(np.array([1.6, 0.4]), np.array([1.1, 2.9]), -0.05)
    np.testing.assert_allclose(m.p_h + m.p_d + m.p_a, 1)
    assert (m.p_o15 > m.p_o25).all() and (m.p_o25 > m.p_o35).all()
    np.testing.assert_allclose(score_matrix(1.6, 1.1, -0.05).sum(), 1)


def test_fair_probs_remove_margin():
    p = fair_probs([2.0, 2.0], [3.4, np.nan], [4.0, 4.0])
    assert p[0].sum() == pytest.approx(1) and np.isnan(p[1]).all()


# ---- pipeline ------------------------------------------------------------
def test_predictions_carry_their_own_odds(tmp_path):
    """The old app showed every match with the previous match's odds."""
    pairs, odds = [("T0", "T1"), ("T2", "T3"), ("T4", "T5")], [(1.5, 4.0, 7.0), (2.2, 3.3, 3.4), (5.0, 4.0, 1.6)]
    app = pipeline.update(Fake(fake_results(), fixtures_for(pairs, odds=odds)), tmp_path, NOW)
    assert {(m["home"], m["odds"]["h"]) for m in app["upcoming"]} == {("T0", 1.5), ("T2", 2.2), ("T4", 5.0)}


def test_stale_source_fails_and_keeps_old_files(tmp_path):
    good = Fake(fake_results(), fixtures_for([("T0", "T1")]))
    pipeline.update(good, tmp_path, NOW)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert len(before) == 2
    with pytest.raises(SourceError):
        pipeline.update(Fake(fake_results(end="2026-11-01"), fixtures_for([("T2", "T3")])), tmp_path, NOW)
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_mismatched_club_names_fail(tmp_path):
    bad = fixtures_for([(f"X{i}", f"Y{i}") for i in range(10)])
    with pytest.raises(SourceError, match="names"):
        pipeline.update(Fake(fake_results(), bad), tmp_path, NOW)


def test_no_fixtures_is_fine(tmp_path):
    assert pipeline.update(Fake(fake_results(), fixtures_for([("T0", "T1")]).iloc[:0]), tmp_path, NOW)["upcoming"] == []


def test_ledger_is_append_only_and_settles_with_last_prematch_row(tmp_path):
    res, fx = fake_results(), fixtures_for([("T0", "T1")])
    pipeline.update(Fake(res, fx), tmp_path, NOW)
    first = (tmp_path / "ledger" / "2026-12.csv").read_text()
    pipeline.update(Fake(res, fx), tmp_path, NOW + pd.Timedelta(hours=1))
    assert (tmp_path / "ledger" / "2026-12.csv").read_text() == first, "unchanged numbers add no row"
    fx2 = fixtures_for([("T0", "T1")], odds=[(1.5, 4.0, 7.0)])
    pipeline.update(Fake(res, fx2), tmp_path, NOW + pd.Timedelta(hours=2))
    assert (tmp_path / "ledger" / "2026-12.csv").read_text().startswith(first)
    played = fixtures_for([("T0", "T1")]).assign(hg=2, ag=0)
    s = ledger.settle(ledger.load(tmp_path / "ledger"), played)
    assert len(s) == 1 and s.odds_h[0] == 1.5 and s.hg[0] == 2


def test_new_ledger_columns_start_a_new_file(tmp_path):
    folder = tmp_path / "ledger"
    folder.mkdir()
    old = "made_at,fixture_id,div,kickoff,home,away,p_h,p_d,p_a\n2026-12-01T00:00:00Z,x,E0,2026-12-02T00:00:00Z,A,B,0.5,0.3,0.2\n"
    (folder / "2026-12.csv").write_text(old)
    pipeline.update(Fake(fake_results(), fixtures_for([("T0", "T1")])), tmp_path, NOW)
    assert (folder / "2026-12.csv").read_text() == old
    assert len(pd.read_csv(folder / "2026-12b.csv")) == 1 and len(ledger.load(folder)) == 2


def test_ledger_refuses_matches_already_started(tmp_path):
    p = pipeline.predict_upcoming(fake_results(), fixtures_for([("T0", "T1")]), NOW)
    with pytest.raises(ValueError):
        ledger.append(tmp_path, p, NOW + pd.Timedelta(days=5))


def test_picks_and_value():
    df = pd.DataFrame({"p_h": [0.7], "p_d": [0.2], "p_a": [0.1], "p_o25": [0.5], "hg": [2], "ag": [1],
                       "odds_h": [1.5], "odds_d": [4.0], "odds_a": [9.0]})
    assert main_picks(df).pick[0] == "Home win"
    assert list(pick_won(["Home win", "Over 2.5", "Draw"], [2, 2, 2], [1, 1, 1])) == [True, True, False]
    b = value_bets(df)
    assert list(b.bet) == ["Home win"] and b.profit.iloc[0] == 0.5
    best = value_bets(df.assign(best_h=1.6, best_d=5.5, best_a=9.5), price="best")
    assert list(best.bet) == ["Home win", "Draw"] and list(best.profit.round(2)) == [0.6, -1.0]


def test_staking_stays_locked_without_proof():
    rep = {"gain_over_average": {"range": [0.01, 0.02]}, "market": {"value_bets": 900, "roi_range": [-0.02, 0.08]}}
    assert gate(rep) == {"forecasts_ok": True, "staking_ok": False}
    rep["market"] = None
    assert gate(rep)["staking_ok"] is False
    good = {"value_bets": 900, "roi_range": [0.01, 0.08], "gap": -0.002}
    assert gate({**rep, "market": good})["staking_ok"] is True
    assert gate({**rep, "market": {**good, "gap": -0.09}})["staking_ok"] is False, "too good to be true"


def test_match_that_kicks_off_during_the_download_is_not_recorded(tmp_path, monkeypatch):
    clock = {"now": pd.Timestamp("2026-12-30 14:59", tz="UTC")}
    monkeypatch.setattr(pipeline.pd.Timestamp, "now", staticmethod(lambda tz=None: clock["now"]), raising=False)

    class Slow(Fake):
        def fixtures(self):
            clock["now"] = pd.Timestamp("2026-12-30 15:01", tz="UTC")
            return self._f
    src = Slow(fake_results(), fixtures_for([("T0", "T1")], when="2026-12-30 15:00"))
    assert pipeline.update(src, tmp_path)["upcoming"] == []
    assert not (tmp_path / "ledger").exists()
