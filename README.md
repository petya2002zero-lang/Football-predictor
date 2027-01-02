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

Daily forecasts for 22 European league divisions from free data. No paid API and no API key.

## How it works

1. `python -m predictor update` downloads results, fixtures and odds from football-data.co.uk.
2. Every club gets an attack and a defence rating from past scores and past closing odds, recent matches counting more.
3. The forecast starts from the bookmakers' odds for the match and corrects the small mistakes they repeat.
   Without odds, the ratings forecast the match alone.
4. Forecasts are written to `data/ledger/` before kickoff and never edited.
5. `dashboard.py` shows `data/app.json`. It calculates no forecasts of its own.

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

Forecasts are not betting advice. In testing, betting this model at the average bookmaker's odds showed no proven profit.
