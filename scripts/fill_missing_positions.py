"""Fills in the 12 contracts that add_position_column.py couldn't match to
a position -- each of these players either didn't appear at all in their
"year prior to free agency" season (hurt all year, or between teams) or
was a full-time DH with zero fielding innings that season, so FanGraphs'
Fielding leaderboard had no row for them that year at all. That's not a
data error -- it's a real gap in what fielding data can capture -- so
these 12 are filled in by hand from facts Jake confirmed directly, rather
than guessed at or derived from another season's data.

Run this only after add_position_column.py has already been run once --
it expects contracts.csv to already have a "Position" column with these
12 rows blank.
"""

import pandas as pd

CONTRACTS_PATH = "Data Collection/contracts.csv"

# Each entry is (player, year the contract was signed) -> position Jake
# confirmed by hand. The DH group (Ozuna, Pederson, Martinez, Cruz) were
# full-time designated hitters that year with no fielding innings at all.
# The rest simply didn't play that season (injury, or between teams), so
# their position here reflects their real primary position from other
# seasons, not the blank year itself.
KNOWN_POSITIONS = {
    ("Ozuna, Marcell", 2026): "DH",
    ("Pederson, Joc", 2025): "DH",
    ("Martinez, J.D.", 2023): "DH",
    ("Cruz, Nelson", 2023): "DH",
    ("Montgomery, Jordan", 2026): "P",
    ("Graveman, Kendall", 2025): "P",
    ("Jackson, Luke", 2023): "P",
    ("Nelson, Jimmy", 2023): "P",
    ("Verlander, Justin", 2022): "P",
    ("Yates, Kirby", 2022): "P",
    ("Hoskins, Rhys", 2024): "1B",
    ("Conforto, Michael", 2023): "RF",
}

contracts = pd.read_csv(CONTRACTS_PATH)

filled_count = 0
still_missing = []
for (player, years_signed), position in KNOWN_POSITIONS.items():
    row_mask = (contracts["Player"] == player) & (contracts["Years Signed"] == years_signed)
    if not row_mask.any():
        still_missing.append((player, years_signed))
        continue
    contracts.loc[row_mask, "Position"] = position
    filled_count += 1

if still_missing:
    print(f"WARNING: {len(still_missing)} expected rows weren't found in contracts.csv:")
    for player, years_signed in still_missing:
        print(f"  {player}, {years_signed}")

remaining_blank = contracts["Position"].isna().sum()
print(f"Filled {filled_count} of {len(KNOWN_POSITIONS)} known positions.")
print(f"Rows still missing a Position: {remaining_blank}")

contracts.to_csv(CONTRACTS_PATH, index=False)
print(f"Wrote {len(contracts)} rows to {CONTRACTS_PATH}")
