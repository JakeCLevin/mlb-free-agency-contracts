"""Converts Contract Data.xlsx to a plain CSV file: contracts.csv.

Why we're doing this: we're about to add a lot more variables per player,
and batters/pitchers will need mostly different columns (a hitter needs
wOBA, barrel%, etc.; a pitcher needs ERA, Stuff+, etc., with little
overlap). Cramming both into one wide Excel sheet would mean lots of blank
cells. The plan going forward is separate CSV files split by what they
hold -- this file (contracts.csv: player, IDs, age, contract terms) now,
and batting_stats.csv / pitching_stats.csv later once those stats are
actually collected. CSV also avoids the formatting bugs we hit with
openpyxl earlier (it's plain text -- no fonts, column widths, or cell
styles to accidentally corrupt), and it diffs cleanly in git, unlike
.xlsx which git just treats as an opaque binary blob.

This does NOT delete or modify Contract Data.xlsx -- it just reads it and
writes a new file alongside it, so nothing is lost if we want to go back.
"""

import pandas as pd

SOURCE_XLSX = "Data Collection/Contract Data.xlsx"
OUTPUT_CSV = "Data Collection/contracts.csv"

# Read the existing spreadsheet into a DataFrame (an in-memory table),
# exactly as it is now: Baseball Savant ID, FanGraphs ID, Player, Age 7/1,
# Years, Guarantee, Years Signed.
df = pd.read_excel(SOURCE_XLSX)

# index=False skips writing pandas' own internal row-number column into
# the file -- without it, we'd get an extra meaningless "0, 1, 2, ..."
# column in the CSV that isn't part of our actual data.
df.to_csv(OUTPUT_CSV, index=False)

print(f"Wrote {len(df)} rows and {len(df.columns)} columns to {OUTPUT_CSV}")
print("Columns:", df.columns.tolist())
