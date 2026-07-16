"""Read-only sanity check after running drop_2021_contracts.py.

Confirms the 2021 rows are actually gone, no other data got damaged in the
process (same column headers, same widths, no rows with 2021 left, row
count matches expectations), and prints a few sample rows so we can
eyeball that the data still looks right.
"""

import openpyxl
import pandas as pd

EXCEL_PATH = "Data Collection/Contract Data.xlsx"

# Load through pandas for easy counting/inspection of the data itself.
df = pd.read_excel(EXCEL_PATH)

print("Row count:", len(df))
print("Column order:", df.columns.tolist())
print("Any 2021 rows left?:", (df["Years Signed"] == 2021).any())
print()
print("Contracts by signing year now:")
print(df["Years Signed"].value_counts().sort_index().to_string())
print()
print("First 5 rows:")
print(df.head().to_string())

# Load through openpyxl too, to check the things pandas doesn't expose:
# column widths and header formatting, which is what actually got broken
# during the earlier ID-column edit and is worth double-checking every
# time we touch this file's structure.
wb = openpyxl.load_workbook(EXCEL_PATH)
ws = wb.active
print()
print("Column widths:", {k: v.width for k, v in ws.column_dimensions.items()})
print("Header row:", [ws.cell(row=1, column=c).value for c in range(1, 8)])
