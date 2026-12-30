---
title: Football AI Predictor
emoji: ⚽
colorFrom: green
colorTo: blue
sdk: streamlit
sdk_version: "1.43.2"
python_version: "3.11"
app_file: dashboard.py
pinned: false
---

# Football Predictor

Daily forecasts for 19 European league divisions from free data. No paid API and no API key.

## How it works

1. `python -m predictor update` downloads results, fixtures and odds from football-data.co.uk.
2. A goals model rates every club's attack and defence from past results, recent matches counting more.
3. Forecasts are written to `data/ledger/` before kickoff and never edited.
4. `dashboard.py` shows `data/app.json`. It calculates no forecasts of its own.

GitHub Actions runs this every day and publishes to Hugging Face. If the data is missing or looks wrong,
the job fails and yesterday's version stays online.

## Commands

```bash
pip install -r requirements-dev.txt
python -m pytest                      # tests
python -m predictor update            # refresh forecasts
python -m predictor evaluate          # walk-forward test, writes data/evaluation.json
streamlit run dashboard.py
```

Forecasts are not betting advice. In testing, betting this model against the bookmaker's odds lost money.
