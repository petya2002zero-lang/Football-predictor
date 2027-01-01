---
name: football-predictor
description: Use when changing the football model, its data source, its tests or its picks, or when judging whether a change made forecasts better.
---

# Changing the forecasts safely

1. Write down the current numbers from `data/evaluation.json`: 1X2 log-loss, Over 2.5 log-loss, tier hit rates.
2. Make one change at a time.
3. Tune only on older seasons: call `walk_forward(results, start, end)` with an `end` before `TUNED_BEFORE`.
   Results from later seasons are the clean test. If you tune on them, move `TUNED_BEFORE` forward.
4. Run `python -m predictor evaluate` once with the chosen settings.
5. Keep the change only if log-loss drops and claimed and won percentages in `tiers` still match within a few points.
6. Raise `MODEL_VERSION` in `predictor/model.py`, so ledger rows show which model made them.
7. Run `python -m pytest`.

Warning signs that a test is wrong, not that the model is good:
- log-loss more than 0.002 better than the bookmaker's early odds, or better than the closing odds
- accuracy above about 55% over all leagues
- a value-bet return above 5% on closing odds

Look for a leak first: ratings fitted on the tested matches, shuffled folds, or a match's own closing odds used as an input (closing odds of earlier matches are fine).

## Adding a data source
Write a class with `results()` and `fixtures()` that return the columns in `RESULT_COLS` and `FIXTURE_COLS`.
Raise `SourceError` for every failure, including replies that contain an error message with status 200.
Results and fixtures must spell club names the same way.
