"""Sanity check: confirms Python, installed packages, and pybaseball's
connection to its public data source (Baseball Savant) are all working.
"""

import pandas as pd
from pybaseball import playerid_lookup, statcast_batter

# Look up Aaron Judge's player ID in pybaseball's built-in player ID table.
lookup_result = playerid_lookup("judge", "aaron")
print("Player ID lookup result:")
print(lookup_result)

judge_id = lookup_result.loc[0, "key_mlbam"]

# Pull his real Statcast pitch-by-pitch data for one week of the 2023 season.
data = statcast_batter("2023-09-08", "2023-09-14", judge_id)

print(f"\nFetched {len(data)} rows of pitch-level data for Aaron Judge.")
print("\nFirst few rows:")
print(data[["game_date", "pitch_type", "events", "launch_speed"]].head())
