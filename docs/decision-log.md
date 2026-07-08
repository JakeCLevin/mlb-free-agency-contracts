# Decision Log

Real decisions made during this project, and the reasoning behind them — which data sources to use, which model to try, which features to include or drop, how to handle messy/missing data, what counts as a fair way to evaluate the model. Not routine debugging, styling, or one-off fixes — the actual choices, logged as they're made.

Ask Claude to log something explicitly at any point and it will, even if it doesn't obviously fit the description above.

| Date | Time | Issue/Question | Decision |
|---|---|---|---|
| 2026-07-08 | 12:1x | Does the project environment actually work end-to-end (Python, venv, installed packages, live data access)? | Ran `scripts/test_setup.py`, which looks up Aaron Judge's player ID via `pybaseball.playerid_lookup` and pulls a week of his real Statcast pitch data via `pybaseball.statcast_batter`. Both succeeded (108 rows returned), confirming the venv and all installed packages (`pandas`, `pybaseball`, etc.) work together and that pybaseball can reach live Baseball Savant data. This is the pattern we'll build future data-pulling scripts on. |
