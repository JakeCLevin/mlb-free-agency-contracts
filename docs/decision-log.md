# Decision Log

Real decisions made during this project, and the reasoning behind them — which data sources to use, which model to try, which features to include or drop, how to handle messy/missing data, what counts as a fair way to evaluate the model. Not routine debugging, styling, or one-off fixes — the actual choices, logged as they're made.

Ask Claude to log something explicitly at any point and it will, even if it doesn't obviously fit the description above.

| Date | Time | Issue/Question | Decision |
|---|---|---|---|
| 2026-07-08 | 12:1x | Does the project environment actually work end-to-end (Python, venv, installed packages, live data access)? | Ran `scripts/test_setup.py`, which looks up Aaron Judge's player ID via `pybaseball.playerid_lookup` and pulls a week of his real Statcast pitch data via `pybaseball.statcast_batter`. Both succeeded (108 rows returned), confirming the venv and all installed packages (`pandas`, `pybaseball`, etc.) work together and that pybaseball can reach live Baseball Savant data. This is the pattern we'll build future data-pulling scripts on. |
| 2026-07-16 | -- | RFECV alone risks unstable feature selection given heavy correlation among sabermetric features (e.g. wOBA/wRC+, Barrel%/exit velocity) plus the project's small sample size (~270 rows per batter/pitcher group). How should feature selection actually be run? | Two changes to the plan's RFECV step: (1) before RFECV runs, drop one of each pair of candidate features correlated above ~0.85–0.90 to reduce redundancy; (2) run RFECV once per prediction target (batter-length, batter-value, pitcher-length, pitcher-value), driven by XGBoost's feature importances, and reuse that same selected feature set for the Linear Regression baseline rather than running RFECV separately per model. This keeps the baseline comparison isolated to model choice alone and halves the number of independent feature-selection procedures run against a small dataset. |
