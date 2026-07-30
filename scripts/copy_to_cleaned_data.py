"""Copies contracts.csv, hitting.csv, and pitching.csv into a new
"Cleaned Data" folder, leaving the originals in Data Collection/ in
place. This gives the project a separate folder for the final,
model-ready files, distinct from Data Collection/ (which holds the raw
exports these were built from -- FanGraphs/Savant CSVs, Position files,
etc.).

Uses shutil.copy2 (rather than just copy) so the copies keep the
original files' modification timestamps -- copy2 is a straight copy,
not a move, so nothing is deleted from Data Collection/.
"""

import os
import shutil

SOURCE_DIR = "Data Collection"
DEST_DIR = "Cleaned Data"
FILES_TO_COPY = ["contracts.csv", "hitting.csv", "pitching.csv"]

# Creates the destination folder if it doesn't already exist. exist_ok=True
# means this won't raise an error if "Cleaned Data" is already there --
# it'll just reuse it.
os.makedirs(DEST_DIR, exist_ok=True)

for filename in FILES_TO_COPY:
    source_path = os.path.join(SOURCE_DIR, filename)
    dest_path = os.path.join(DEST_DIR, filename)
    shutil.copy2(source_path, dest_path)
    print(f"Copied {source_path} -> {dest_path}")

print(f"\nOriginals left untouched in {SOURCE_DIR}/.")
