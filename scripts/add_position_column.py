"""Adds a "Position" column to contracts.csv, placed right before "Player".

Each contract's position is looked up from the season immediately before
the player signed -- their "year prior to free agency," the same
convention already used for every other single-season feature in this
project (e.g. a contract signed in 2024 uses the player's 2023 position).

Primary position comes from FanGraphs' Fielding leaderboard export
(Data Collection/Player Position <year>.csv, one file per season). Each of
those files lists one row per position a player played that season (a
player who logged time at two positions gets two rows) -- Jake manually
spot-checked several players per year and confirmed the FIRST row listed
for each player is their real primary position that season, so we keep
just that first row per player rather than needing a games/innings number
to rank positions ourselves.

Matching is done by MLBAMID -- the Baseball Savant player ID that
pybaseball already tagged every player with, which is the same ID already
sitting in contracts.csv's "Baseball Savant ID" column. That means this is
a direct ID-to-ID join, not the fuzzy name matching we had to do earlier
for the original ID columns.
"""

import pandas as pd

CONTRACTS_PATH = "Data Collection/contracts.csv"

contracts = pd.read_csv(CONTRACTS_PATH)

# Build one combined lookup table covering every season a contract could
# possibly need: (year, MLBAMID) -> primary position. Contracts span
# Years Signed 2022-2026, so "year prior to free agency" only ever lands
# on 2021-2025 -- no need to touch the 2019/2020 position files here.
position_lookup_parts = []
for year in range(2021, 2026):
    season_file = f"Data Collection/Player Position {year}.csv"
    # skiprows=1 skips the stray "fangraphs-leaderboards" title line that
    # sits above the real header row in every FanGraphs export.
    season_positions = pd.read_csv(season_file, skiprows=1)
    # keep="first" keeps only each player's first-listed row -- their
    # primary position for that season, per Jake's spot check -- and
    # drops any additional rows for other positions they also played.
    primary_only = season_positions.drop_duplicates(subset="MLBAMID", keep="first")
    primary_only = primary_only[["MLBAMID", "Pos"]].copy()
    primary_only["year_prior"] = year
    position_lookup_parts.append(primary_only)

position_lookup = pd.concat(position_lookup_parts, ignore_index=True)

# "Year prior to free agency" = the season right before the contract was
# signed -- e.g. Years Signed 2024 needs the player's 2023 position.
contracts["year_prior"] = contracts["Years Signed"] - 1

merged = contracts.merge(
    position_lookup,
    left_on=["Baseball Savant ID", "year_prior"],
    right_on=["MLBAMID", "year_prior"],
    how="left",
)

# Flag anything that didn't find a match instead of silently leaving it
# blank -- a missing position usually means an ID mismatch or the player
# not appearing in that season's Fielding leaderboard, and either is worth
# knowing about before trusting the result.
missing = merged[merged["Pos"].isna()]
if len(missing):
    print(f"WARNING: {len(missing)} contracts had no matching position:")
    print(missing[["Player", "Years Signed"]].to_string())
else:
    print("Every contract found a matching position.")

# Drop the helper columns used only for the merge, rename Pos to the
# actual column name we want, and move Position to sit right before
# Player rather than wherever the merge happened to put it.
merged = merged.drop(columns=["year_prior", "MLBAMID"])
merged = merged.rename(columns={"Pos": "Position"})
cols = list(merged.columns)
cols.remove("Position")
cols.insert(cols.index("Player"), "Position")
merged = merged[cols]

merged.to_csv(CONTRACTS_PATH, index=False)
print(f"Wrote {len(merged)} rows to {CONTRACTS_PATH}")
print("Columns now:", merged.columns.tolist())
