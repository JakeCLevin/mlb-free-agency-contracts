"""One-off correction to contracts.csv: Kyle Schwarber's 2026 contract
currently shows Position "LF", picked up from incidental outfield games
in his year-prior season -- but he's actually been used as a full-time
DH for the Phillies for years. Jake asked for this specific row to be
corrected to "DH" (his 2022 contract, a different signing year, is left
untouched).
"""

import pandas as pd

CONTRACTS_PATH = "Data Collection/contracts.csv"

contracts = pd.read_csv(CONTRACTS_PATH)

row_mask = (contracts["Player"] == "Schwarber, Kyle") & (contracts["Years Signed"] == 2026)
if row_mask.sum() != 1:
    raise ValueError(f"Expected exactly 1 matching row for Schwarber, Kyle, 2026 -- found {row_mask.sum()}")

before = contracts.loc[row_mask, "Position"].iloc[0]
contracts.loc[row_mask, "Position"] = "DH"

contracts.to_csv(CONTRACTS_PATH, index=False)
print(f"Schwarber, Kyle (2026): Position changed from '{before}' to 'DH'.")
