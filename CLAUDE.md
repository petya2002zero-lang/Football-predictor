# CLAUDE.md

Football forecasts from free data: football-data.co.uk -> club ratings -> corrected odds -> `data/app.json` -> Streamlit on Hugging Face.

## Commands
- `pip install -r requirements-dev.txt`: setup
- `python -m pytest`: run before every commit
- `python -m predictor update`: daily run
- `python -m predictor evaluate`: walk-forward test from 2000 (under 2 minutes; the first run also downloads 30 seasons)
- `python -m predictor update --openfootball <folder> --allow-stale --data-dir /tmp/x`: offline run with a clone of openfootball/football.json
- `streamlit run dashboard.py`
- `python tests/check_dashboard.py`: opens every dashboard page; run after dashboard changes. Needs `data/app.json`, which is not in git: run `update` first.

## Layout
- `predictor/sources.py`: downloads and parsing. Returns valid data or raises `SourceError`.
- `predictor/odds.py`: odds -> probabilities without margin -> expected goals.
- `predictor/model.py`: club ratings from past scores and past closing odds, one fit per country; all markets.
- `predictor/blend.py`: the forecast. Starts from the match's own early odds and corrects them; ratings alone if there are no odds.
- `predictor/evaluate.py`: walk-forward test, picks, tiers, go-live gate.
- `predictor/ledger.py`: append-only predictions in `data/ledger/*.csv`.
- `predictor/pipeline.py`: the daily run.
- `dashboard.py`: display only. Matches are listed by day (Budapest time), then tier from Emerald down, then kickoff time.
- `legacy/`: old version. Do not run it or copy features from it.

## Rules
1. Never replace good data with empty data. Missing input means the run fails.
2. Missing odds are NaN, never 0.
3. A prediction for a match may only use matches played earlier. Never shuffle matches for testing.
4. Never edit or delete ledger rows. New ledger columns start a new file.
5. The dashboard never changes a probability.
6. A model change ships only if `evaluate` shows a lower log-loss than the current one. Tune on older seasons, test on newer ones.
7. The gate uses average odds. Returns at the best price are reported next to it and never feed it. Stakes stay hidden until `gate.staking_ok` is true in `data/evaluation.json`. Do not loosen the gate to unlock it.
8. The repo is public: no keys, no bet logs.

## Current level
1X2 log-loss, lower is better (`data/evaluation.json`). "Bookmakers" is their average early odds without margin.
- All 198,270 test matches, Jul 2000 to Dec 2026: model 1.0035, average rates 1.069. Every tier has 10,000+ test picks.
- Clean test, 18,587 matches since Jul 2024: model 0.9979, bookmakers 0.9985. Small, but beyond luck.
- Same 19 leagues as the previous model since Jul 2024: previous 1.015, now 0.996. Closing odds stay better: 0.993.
- Value bets at average odds: +0.4% (range -6% to +7%), so no proof of profit. At the best price: +2.7% (+1.4% to +3.9%);
  since Jul 2024 alone +2.2% (-2.8% to +7.1%).

Most of the accuracy comes from the match's own odds. The corrections that add to them are the movement of a club's odds
before its earlier matches, and the market's overreaction to recent points. Shots and rest days added nothing.
