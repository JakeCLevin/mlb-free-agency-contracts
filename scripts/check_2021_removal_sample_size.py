"""Counts free-agent contracts by signing year, so we can see how much data
would be left if the 2021 offseason contracts were dropped (they're the ones
whose "most recent season" stats would be the shortened 2020 season, and
whose 3-year lookback would need advanced metrics like Stuff+/Location+ that
didn't exist yet).

Read-only: just reads Contract Data.xlsx and prints counts, doesn't change
anything.
"""

# pandas is the library we use throughout this project to load spreadsheet
# data into a "DataFrame" -- basically a table in memory that we can filter,
# group, and summarize with code instead of scrolling through Excel by hand.
import pandas as pd

# read_excel loads the whole spreadsheet into a DataFrame called df. Every
# row here is one signed contract, and every column (Player, Age 7/1, Years,
# Guarantee, Years Signed, plus the Baseball Savant / FanGraphs ID columns
# added earlier) becomes a column in df that we can reference by name.
df = pd.read_excel("Data Collection/Contract Data.xlsx")

# "Years Signed" is the offseason year each contract was signed in (2021
# through 2026). value_counts() tallies how many rows share each distinct
# value in that column -- i.e., how many contracts were signed each year.
# sort_index() just puts the years in chronological order (2021, 2022, ...)
# instead of sorted by count, which is easier to read.
counts_by_year = df["Years Signed"].value_counts().sort_index()
print("Contracts by signing year:")
print(counts_by_year.to_string())

# len(df) is simply the number of rows in the table -- the total contract
# count across every year, which is our starting sample size.
total = len(df)

# df["Years Signed"] == 2021 produces a column of True/False values, one per
# row, marking which rows were signed in 2021. Summing True/False values
# treats True as 1 and False as 0, so this sum is exactly the number of 2021
# contracts. int(...) converts it from a numpy number to a plain Python int
# so it prints cleanly.
count_2021 = int((df["Years Signed"] == 2021).sum())

# This is the number of contracts we'd still have left to train on if the
# 2021 contracts were excluded entirely -- the number Jake actually needs to
# judge whether the remaining dataset is still large enough for XGBoost.
remaining = total - count_2021

print(f"\nTotal contracts: {total}")
print(f"2021 contracts: {count_2021}")
print(f"Remaining if 2021 is dropped: {remaining}")
