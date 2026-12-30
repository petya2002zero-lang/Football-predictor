# CLAUDE.md

Football forecasts from free data: football-data.co.uk -> goals model -> `data/app.json` -> Streamlit on Hugging Face.

## Commands
- `python -m pytest`: run before every commit
- `python -m predictor update`: daily run
- `python -m predictor evaluate`: walk-forward test (a few minutes)
- `python -m predictor update --openfootball <folder> --allow-stale --data-dir /tmp/x`: offline run with a clone of openfootball/football.json
- `streamlit run dashboard.py`

## Layout
- `predictor/sources.py`: downloads and parsing. Returns valid data or raises `SourceError`.
- `predictor/model.py`: time-weighted Poisson with Dixon-Coles correction, one fit per country; all markets.
- `predictor/evaluate.py`: walk-forward test, picks, tiers, go-live gate.
- `predictor/ledger.py`: append-only predictions in `data/ledger/*.csv`.
- `predictor/pipeline.py`: the daily run.
- `dashboard.py`: display only.
- `legacy/`: old version. Do not run it or copy features from it.

## Rules
1. Never replace good data with empty data. Missing input means the run fails.
2. Missing odds are NaN, never 0.
3. A prediction for a match may only use matches played earlier. Never shuffle matches for testing.
4. Never edit or delete ledger rows.
5. The dashboard never changes a probability.
6. A model change ships only if `evaluate` shows a lower log-loss than the current one. Tune on older seasons, test on newer ones.
7. Stakes stay hidden until `gate.staking_ok` is true in `data/evaluation.json`. Do not loosen the gate to unlock it.
8. The repo is public: no keys, no bet logs.

## Current level
Real run on football-data.co.uk, 16,226 unseen matches, Jul 2024 to Dec 2026: model 1.015, bookmaker 0.997,
average rates 1.076 (1X2 log-loss, `data/evaluation.json`). Value bets lost money.
Same 575 matches in spring 2026: new 1.027, bookmaker 1.010, old app 1.275 (`data/archive/old_vs_new.json`).
