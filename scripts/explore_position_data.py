"""Exploration only -- does NOT touch contracts.csv or any other project
file. Checks whether pybaseball.batting_stats() -- the FanGraphs batting
leaderboard function, on FanGraphs' current site rather than the old
"leaders-legacy.aspx" endpoint that just failed with a 403 -- already
includes a position column, so we don't need a separate position lookup
(and don't need to go anywhere near MLB's ambiguous "non-bulk use" terms
for their Stats API).
"""

import pybaseball

TEST_SEASON = 2025

print("Columns available from pybaseball.batting_stats():")
batting = pybaseball.batting_stats(TEST_SEASON, qual=0)
print(batting.columns.tolist())
print()

print("Row for Kyle Tucker in", TEST_SEASON, ":")
tucker_rows = batting[batting["Name"].str.contains("Tucker", case=False, na=False)]
print(tucker_rows.to_string())
