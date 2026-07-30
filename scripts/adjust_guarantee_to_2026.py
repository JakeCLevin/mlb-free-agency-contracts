"""Adds a "Guarantee (2026 Value)" column to contracts.csv -- each
contract's total dollar value (the "Guarantee" column), converted to
what an equivalent contract would be worth in 2026 dollars.

Why this is needed: a $100M contract signed in 2022 represented a much
bigger commitment, relative to what teams could spend, than a $100M
contract signed in 2026 -- MLB's total spending capacity has grown since
then. Comparing raw, un-adjusted dollar figures across different signing
years would make older, relatively larger contracts look artificially
smaller than newer, relatively smaller contracts just because of when
they were signed, not because of how big a commitment they actually
were. This is the "adjust historical dollar values to present-day
equivalents" step from the project's original research plan.

The adjustment proxy used here is MLB's Competitive Balance Tax (CBT)
threshold -- the payroll level above which teams start paying a luxury
tax. It's a reasonable stand-in for "how much bigger MLB's overall
spending capacity has gotten" year to year, since it's set by MLB and the
players' union specifically to track the league's growing finances.

The conversion is simple: multiply each contract's Guarantee by
(2026's CBT threshold / the CBT threshold in the year it was signed).
A $100M contract signed in 2022, when the threshold was $230M, becomes
worth $100M x (244/230) = ~$106.1M in 2026 terms -- reflecting that
MLB's overall spending capacity grew by that same ~6% between those two
years.

This only uses the CBT threshold as the inflation proxy, not the total
MLB payroll growth that Jake's original plan also mentioned as a second
possible proxy -- only CBT threshold values were provided for this pass.
"""

import pandas as pd

CONTRACTS_PATH = "Data Collection/contracts.csv"

# The Competitive Balance Tax threshold for each signing year covered by
# this dataset (in dollars, not millions, to match the raw dollar
# figures in the Guarantee column).
CBT_THRESHOLDS = {
    2022: 230_000_000,
    2023: 233_000_000,
    2024: 237_000_000,
    2025: 241_000_000,
    2026: 244_000_000,
}
TARGET_YEAR = 2026

contracts = pd.read_csv(CONTRACTS_PATH)

# Sanity check: every "Years Signed" value in the data needs a matching
# CBT threshold, or the conversion below would silently produce blanks
# for whichever years are missing. Stop rather than proceed with a
# partial conversion if that's ever not true.
missing_years = set(contracts["Years Signed"].unique()) - set(CBT_THRESHOLDS.keys())
if missing_years:
    raise ValueError(f"No CBT threshold provided for signing year(s): {sorted(missing_years)}")

adjustment_factor = contracts["Years Signed"].map(lambda year: CBT_THRESHOLDS[TARGET_YEAR] / CBT_THRESHOLDS[year])
contracts["Guarantee (2026 Value)"] = (contracts["Guarantee"] * adjustment_factor).round().astype(int)

# Place the new column right next to the original Guarantee, rather than
# at the far right of the file, so the raw and adjusted values are easy
# to compare side by side.
cols = list(contracts.columns)
cols.remove("Guarantee (2026 Value)")
cols.insert(cols.index("Guarantee") + 1, "Guarantee (2026 Value)")
contracts = contracts[cols]

contracts.to_csv(CONTRACTS_PATH, index=False)
print(f"Wrote {len(contracts)} rows to {CONTRACTS_PATH}")
print("Sample (Guarantee -> Guarantee (2026 Value), by signing year):")
print(
    contracts.drop_duplicates("Years Signed")[["Years Signed", "Guarantee", "Guarantee (2026 Value)"]]
    .sort_values("Years Signed")
    .to_string(index=False)
)
