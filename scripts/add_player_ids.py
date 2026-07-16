"""Adds Baseball Savant (MLBAM) and FanGraphs player IDs to Contract Data.xlsx.

Matches each free agent's name to pybaseball's Chadwick player register
(the same ID-lookup table playerid_lookup uses internally) and inserts
the matched IDs as two new columns to the left of "Player".

Run once, already applied to the tracked spreadsheet -- kept here as a
record of exactly what was run, per the project's AI-usage citation
requirement. Re-running it against the current (already-updated) file
would insert a second pair of ID columns, so don't run it again without
first restoring the pre-ID version of the spreadsheet.
"""

import copy
import unicodedata

import openpyxl
import pandas as pd
from pybaseball import chadwick_register

EXCEL_PATH = "Data Collection/Contract Data.xlsx"


def strip_accents(s):
    """Removes accent marks so e.g. 'Suárez' and 'Suarez' compare equal."""
    return "".join(c for c in unicodedata.normalize("NFD", str(s)) if unicodedata.category(c) != "Mn")


# Names where the spreadsheet's "Last, First" text doesn't match the
# register closely enough for the automated match below -- either because
# the register spells the first name differently (nicknames, or initials
# written as "J. D." with spaces/periods instead of "J.D."), or because the
# name alone is ambiguous (several MLB players share it). Each of these was
# checked by hand: for the ambiguous ones, by confirming the player's age
# rises consistently with the contract year across every row with that
# name, which pins it to one specific person.
OVERRIDES = {
    "Coulombe, Daniel": (543056, 13293),
    "Fiers, Michael": (571666, 7754),
    "Happ, J.A.": (457918, 7410),
    "Hernández, Kiké": (571771, 10472),
    "King, Michael": (650633, 19853),
    "LeMahieu, D.J.": (518934, 9874),
    "Martinez, J.D.": (502110, 6184),
    "McFarland, T.J.": (519008, 3237),
    "Minter, A.J.": (621345, 18655),
    "Pollock, A.J.": (572041, 9256),
    "Realmuto, J.T.": (592663, 11739),
    "Realmuto, J.P.": (592663, 11739),  # typo for J.T. -- same player, confirmed via age (30 in 2021, 5yr/$115.5M deal)
    "Taylor, Michael A.": (572191, 11489),
    "Velasquez, Vincent": (592826, 11189),
    "Garcia, Luis": (472610, 6984),  # veteran reliever b. ~1987, confirmed via age across all 3 rows (35/2022, 37/2024, 39/2026)
    "García, Luis": (472610, 6984),
    "Smith, Will": (519293, 8048),  # LHP reliever b. 1989, confirmed via age (34/2024 $5M, 33/2023 $1.5M), not the catcher
}


def parse_name(player):
    """Splits 'Last, First' (or 'Last First' if the comma is missing) into
    normalized (last, first) strings for matching against the register.
    """
    p = player.strip()
    if "," in p:
        last, first = p.split(",", 1)
    else:
        last, first = p.rsplit(" ", 1)
    last, first = last.strip(), first.strip()

    # Strip suffixes like "Jr." out of the last-name field -- the register
    # stores these players under their bare last name.
    for suf in ["Jr.", "Sr.", "II", "III"]:
        if last.endswith(suf):
            last = last[: -len(suf)].strip()
            break

    last_n = strip_accents(last).lower().strip()
    first_n = strip_accents(first).lower().replace(".", "").replace(" ", "").strip()
    return last_n, first_n


def build_name_to_id_map(player_names, register):
    """Matches each unique 'Last, First' name to (mlbam_id, fangraphs_id).
    Raises if any name can't be matched to exactly one register row, so a
    bad match never silently ends up in the data.
    """
    register = register.copy()
    register["last_norm"] = register["name_last"].map(strip_accents).str.lower().str.strip()
    register["first_norm"] = (
        register["name_first"].map(strip_accents).str.lower().str.replace(".", "", regex=False).str.replace(" ", "", regex=False).str.strip()
    )
    # Restrict to players active reasonably recently -- these are all
    # recent free agents, and this cuts down on same-name collisions with
    # long-retired players.
    recent = register[register["mlb_played_last"] >= 2018]

    mapping = {}
    unresolved = []
    for full_name in sorted(player_names):
        if full_name in OVERRIDES:
            mapping[full_name] = OVERRIDES[full_name]
            continue
        last_n, first_n = parse_name(full_name)
        candidates = recent[(recent["last_norm"] == last_n) & (recent["first_norm"] == first_n)]
        if len(candidates) == 1:
            row = candidates.iloc[0]
            mapping[full_name] = (int(row["key_mlbam"]), int(row["key_fangraphs"]))
        else:
            unresolved.append((full_name, len(candidates)))

    if unresolved:
        raise ValueError(f"Could not uniquely resolve these names, add overrides for them: {unresolved}")
    return mapping


def main():
    df = pd.read_excel(EXCEL_PATH)
    register = chadwick_register()
    name_to_ids = build_name_to_id_map(df["Player"].unique(), register)

    savant_ids = df["Player"].map(lambda p: name_to_ids[p][0]).tolist()
    fangraphs_ids = df["Player"].map(lambda p: name_to_ids[p][1]).tolist()

    # Edit the workbook directly with openpyxl (rather than re-exporting the
    # whole file from pandas) so existing formatting -- fonts, currency
    # formatting on the Guarantee column, etc. -- is preserved. Everything
    # below happens in one load-edit-save pass; splitting this across
    # multiple separate save/reload steps was tried during development and
    # corrupted the file (openpyxl's insert_cols does not reliably carry
    # column-width settings across repeated saves).
    wb = openpyxl.load_workbook(EXCEL_PATH)
    ws = wb.active

    orig_widths = {k: v.width for k, v in ws.column_dimensions.items()}  # A:Player B:Age C:Years D:Guarantee
    header_font = copy.copy(ws["A1"].font)
    header_fill = copy.copy(ws["A1"].fill)
    header_align = copy.copy(ws["A1"].alignment)

    ws.insert_cols(1, amount=2)

    ws.cell(row=1, column=1, value="Baseball Savant ID")
    ws.cell(row=1, column=2, value="FanGraphs ID")
    for col in (1, 2):
        cell = ws.cell(row=1, column=col)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_align

    for row_i, (savant_id, fangraphs_id) in enumerate(zip(savant_ids, fangraphs_ids), start=2):
        ws.cell(row=row_i, column=1, value=savant_id)
        ws.cell(row=row_i, column=2, value=fangraphs_id)

    # insert_cols leaves column-width settings pinned to their old letters
    # instead of shifting them with the columns, so they're reassigned here
    # by hand to the columns' new positions.
    ws.column_dimensions.clear()
    new_widths = {
        "A": 18.0,
        "B": 14.0,
        "C": orig_widths["A"],
        "D": orig_widths["B"],
        "E": orig_widths["C"],
        "F": orig_widths["D"],
    }
    for letter, width in new_widths.items():
        ws.column_dimensions[letter].width = width

    wb.save(EXCEL_PATH)
    print(f"Matched and wrote IDs for {len(name_to_ids)} unique players across {len(df)} rows.")


if __name__ == "__main__":
    main()
