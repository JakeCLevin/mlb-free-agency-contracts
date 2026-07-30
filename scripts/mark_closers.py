"""Updates contracts.csv: changes a pitcher's Position from "P" to "CL"
if they recorded 15+ saves in their "year prior to free agency" season
(the same convention used everywhere else in this project -- e.g. a
contract signed in 2024 looks at the 2023 season).

This is deliberately a small, separate step before the full SP/RP split
and pitching.csv build -- it only touches the Position column, using
saves purely as a role label. Saves themselves will NOT be used as a
model feature anywhere else in this project; they're only being
collected to decide who counts as a closer.

Every other pitcher (fewer than 15 saves, or no saves record at all that
season) is left as "P" for now -- the SP/RP distinction for the rest of
the pitchers is a separate, later step.
"""

import pandas as pd

CONTRACTS_PATH = "Data Collection/contracts.csv"
SAVES_PATH = "Data Collection/Saves 2019-2025.csv"
CLOSER_SAVES_THRESHOLD = 15

contracts = pd.read_csv(CONTRACTS_PATH)
saves = pd.read_csv(SAVES_PATH)
saves = saves.rename(columns={"MLBAMID": "mlbam_id", "Season": "season", "SV": "saves"})

pitchers = contracts[contracts["Position"] == "P"]

closer_count = 0
for idx, contract in pitchers.iterrows():
    mlbam_id = contract["Baseball Savant ID"]
    prior_year = contract["Years Signed"] - 1

    # Look up this specific pitcher's saves in their year-prior season --
    # .empty means either they have no saves on record that year (most
    # pitchers) or no row at all for that season, both of which just mean
    # "not a closer that year," not an error.
    matching_row = saves[(saves["mlbam_id"] == mlbam_id) & (saves["season"] == prior_year)]
    if matching_row.empty:
        continue

    if matching_row.iloc[0]["saves"] >= CLOSER_SAVES_THRESHOLD:
        # .loc on the original contracts DataFrame (using idx from the
        # pitchers subset, which shares the same index) so the change
        # actually lands in the DataFrame we're about to save, not just
        # the temporary "pitchers" copy.
        contracts.loc[idx, "Position"] = "CL"
        closer_count += 1

contracts.to_csv(CONTRACTS_PATH, index=False)
print(f"Marked {closer_count} of {len(pitchers)} pitcher contracts as CL (15+ saves in year-prior season).")
print(f"Wrote {len(contracts)} rows to {CONTRACTS_PATH}")
