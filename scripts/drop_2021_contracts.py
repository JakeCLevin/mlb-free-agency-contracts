"""Removes the 2021 offseason contracts from Contract Data.xlsx.

Why we're dropping this cohort: every 2021 signee's "year prior to free
agency" is the 2020 season, and Stuff+/Location+ (and similar pitch-quality
metrics we plan to use) didn't exist yet in 2020. Keeping those 100 rows
would mean those two columns are blank for exactly (and only) the 2021
group -- and since "missing Stuff+/Location+" would then line up perfectly
with "signed in 2021," a model could end up treating that missingness as a
stand-in for "which year this is" rather than genuine missing pitching data.
Dropping the cohort avoids that, at the cost of ~100 rows -- judged an
acceptable trade given the feature-selection changes already decided on
(see docs/decision-log.md, 2026-07-16 entry) reduce how much data we need.

This edits Data Collection/Contract Data.xlsx in place. The file is tracked
in git, so if anything needs to be undone, `git checkout -- "Data
Collection/Contract Data.xlsx"` restores it to the last commit.
"""

import openpyxl

EXCEL_PATH = "Data Collection/Contract Data.xlsx"

# "Years Signed" is column G (7th column) in the current sheet -- the
# columns, left to right, are: Baseball Savant ID, FanGraphs ID, Player,
# Age 7/1, Years, Guarantee, Years Signed.
YEARS_SIGNED_COLUMN = 7
YEAR_TO_DROP = 2021

wb = openpyxl.load_workbook(EXCEL_PATH)
ws = wb.active

# Row 1 is the header row, so real data starts at row 2. Walk every data
# row and collect the row numbers where "Years Signed" equals 2021.
rows_to_delete = []
for row_num in range(2, ws.max_row + 1):
    if ws.cell(row=row_num, column=YEARS_SIGNED_COLUMN).value == YEAR_TO_DROP:
        rows_to_delete.append(row_num)

# Sanity check: we already counted exactly 100 contracts signed in 2021
# (see scripts/check_2021_removal_sample_size.py's output). If that number
# has changed since -- e.g. the spreadsheet was edited in the meantime --
# stop rather than silently deleting a different number of rows than
# expected.
expected_count = 100
if len(rows_to_delete) != expected_count:
    raise ValueError(
        f"Expected {expected_count} contracts signed in {YEAR_TO_DROP}, "
        f"found {len(rows_to_delete)}. Stopping without making changes -- "
        "double check the sheet before re-running."
    )

# Delete from the bottom up. Deleting a row shifts every row below it up by
# one, which would throw off the row numbers we already collected if we
# deleted top-down. Going highest-row-number first means every row we
# still need to delete keeps its original row number until we get to it.
for row_num in sorted(rows_to_delete, reverse=True):
    ws.delete_rows(row_num, 1)

wb.save(EXCEL_PATH)

remaining = ws.max_row - 1  # subtract the header row
print(f"Deleted {len(rows_to_delete)} contracts signed in {YEAR_TO_DROP}.")
print(f"Remaining contracts: {remaining}")
