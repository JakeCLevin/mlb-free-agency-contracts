"""Builds Data Collection/hitting.csv: one row per position-player
contract, combining player identity with two blocks of stats --

1. "Year prior to free agency": the single most recent season's raw
   stat values (e.g. a contract signed in 2024 uses the player's 2023
   season). Includes every hitting stat we've collected, including three
   (Out of Zone Swing%, In Zone Contact%, GB%) that only ever appear in
   this single-season form, never averaged.

2. "3-year average": a playing-time-weighted average across the 3
   seasons before signing (e.g. 2021-2023 for a 2024 contract), covering
   a smaller subset of stats. Each season's value is weighted by that
   season's plate appearances (PA), so a shortened season like 2020
   naturally counts for proportionally less rather than distorting a
   simple average -- the method we already worked out for handling that
   specific problem.

Only position players are included -- pitchers (Position == "P" in
contracts.csv) are left out of this file entirely.

Defensive value (as of 2026-07-28) comes from a single combined DRS/FRV
export (Data Collection/2019-2025 DRS and FRV.csv), with both stats
included as separate year-prior/3yr-average columns for every position,
catchers included.

Important wrinkle handled here: the DRS/FRV export has one row PER
POSITION a player logged that season (a player who played both 2B and SS
gets two rows), the same shape as the earlier Player-Position export --
but unlike that one, this file's row order does NOT reliably put the
primary position first. Checking it against the already-verified
Position column in contracts.csv showed roughly a third of multi-row
player-seasons had a different (usually just alphabetically-earlier,
e.g. "1B") position listed first. So instead of trusting row order, each
lookup here is matched on (player, season, Pos == the contract's already
-established Position) -- using the Position we already know is correct
rather than re-deriving it from this file.

Data sources combined:
- Data Collection/contracts.csv -- which contracts exist, plus each
  player's Baseball Savant ID, FanGraphs ID, Position, and Years Signed.
- Data Collection/Hitters <year>.csv (FanGraphs, one file per season,
  2019-2025) -- PA, HR/FB%, wRC+, BsR.
- Data Collection/Hitters 2019-2025.csv (Baseball Savant, one combined
  file covering all seasons) -- K%, BB%, xwOBA, xwOBAcon, Barrel%, Out
  of Zone Swing%, In Zone Contact%, Whiff%, GB%.
- Data Collection/2019-2025 DRS and FRV.csv (FanGraphs) -- DRS, FRV.
"""

import pandas as pd

CONTRACTS_PATH = "Data Collection/contracts.csv"
SAVANT_HITTERS_PATH = "Data Collection/Hitters 2019-2025.csv"
DRS_FRV_PATH = "Data Collection/2019-2025 DRS and FRV.csv"
# Baseball Savant's export covers every season in one file, but FanGraphs
# gave us one file per season instead -- this range is the list of
# per-year FanGraphs files we need to open and stack together below.
YEARS = range(2019, 2026)
OUTPUT_PATH = "Data Collection/hitting.csv"

# Every stat that gets a raw, single-season "year prior" value. DRS and
# FRV are deliberately NOT in this list -- they're handled separately
# below, since DRS is excluded entirely for catchers. This is otherwise
# the full list Jake asked for, including PA (plate appearances, renamed
# from his "late appearances," which was almost certainly an autocorrect
# typo) and the three stats (Out of Zone Swing%, In Zone Contact%, GB%)
# that only ever show up here, never in the 3-year block.
PRIOR_YEAR_STATS = [
    "PA", "K%", "BB%", "xwOBA", "xwOBAcon", "Barrel%",
    "Out of Zone Swing%", "In Zone Contact%", "Whiff%", "GB%",
    "wRC+", "HR/FB%", "BsR",
]

# The subset of stats above that ALSO gets a PA-weighted 3-year average.
# Out of Zone Swing%, In Zone Contact%, and GB% are deliberately left out
# of this second list -- Jake only asked for those three as single-season
# "year prior" values, not averaged over 3 years. DRS/FRV are added back
# in separately (see get_defense_values / the main loop) for the same
# catcher-exception reason as above.
THREE_YEAR_STATS = [
    "K%", "BB%", "xwOBA", "xwOBAcon", "Barrel%", "Whiff%",
    "wRC+", "HR/FB%", "BsR",
]


def load_season_stats():
    """Combines Baseball Savant and FanGraphs hitting data into a single
    table with one row per player per season, keyed by MLBAM player ID
    (the same ID already stored as "Baseball Savant ID" in contracts.csv,
    so later steps can look a player up with a plain numeric match
    instead of matching on name spelling). DRS/FRV live in a separate
    table (see load_defense_stats), since they need position-aware
    matching that the rest of these stats don't.
    """
    # skiprows=1 skips the "stats" title line Baseball Savant puts above
    # its real header row in every export -- without this, pandas would
    # treat that title text as the column names instead of the real ones.
    savant = pd.read_csv(SAVANT_HITTERS_PATH, skiprows=1)

    # Baseball Savant's raw column names (player_id, k_percent, etc.) are
    # its own internal naming scheme, not the readable stat names we've
    # been using everywhere else in this project (K%, Barrel%, etc.) --
    # renaming here means every later step can just refer to "K%" and not
    # have to remember Savant's internal spelling for it.
    savant = savant.rename(columns={
        "player_id": "mlbam_id",
        "year": "season",
        "k_percent": "K%",
        "bb_percent": "BB%",
        "xwoba": "xwOBA",
        "xwobacon": "xwOBAcon",
        "barrel_batted_rate": "Barrel%",
        "oz_swing_percent": "Out of Zone Swing%",
        "iz_contact_percent": "In Zone Contact%",
        "whiff_percent": "Whiff%",
        "groundballs_percent": "GB%",
    })
    # Keep only the columns we actually need -- Savant's export also
    # includes the player's name spelled two different ways, and its own
    # OAA column, which this file no longer uses at all.
    savant = savant[[
        "mlbam_id", "season", "K%", "BB%", "xwOBA", "xwOBAcon", "Barrel%",
        "Out of Zone Swing%", "In Zone Contact%", "Whiff%", "GB%",
    ]]

    # FanGraphs comes as one file per season (Hitters 2019.csv, Hitters
    # 2020.csv, ...) rather than one combined file, so we read each one
    # and stack them into a single table with a "season" column added,
    # rather than having to repeat this whole process seven times later.
    fangraphs_parts = []
    for year in YEARS:
        season_df = pd.read_csv(f"Data Collection/Hitters {year}.csv", skiprows=1)
        # FanGraphs' own column names are "MLBAMID" and "Season" (capitalized
        # differently than Savant's "player_id"/"year") and "HR/FB" instead of
        # "HR/FB%" -- renamed here so both sources line up under identical
        # column names before we combine them.
        season_df = season_df.rename(columns={"MLBAMID": "mlbam_id", "Season": "season", "HR/FB": "HR/FB%"})
        fangraphs_parts.append(season_df[["mlbam_id", "season", "PA", "HR/FB%", "wRC+", "BsR"]])
    fangraphs = pd.concat(fangraphs_parts, ignore_index=True)

    # Combine the two sources into one row per player per season. This is
    # an OUTER join (keep every row from both sides) rather than an inner
    # join, so that if, say, Savant has a player-season that FanGraphs is
    # somehow missing (or vice versa), that row still shows up here with
    # blanks in the missing columns -- rather than silently vanishing,
    # which would be much harder to notice later.
    return pd.merge(savant, fangraphs, on=["mlbam_id", "season"], how="outer")


def load_defense_stats():
    """Loads the combined DRS/FRV export as-is (one row per position
    played per player-season). Position-aware matching (picking the row
    for whichever position each contract actually needs) happens later in
    get_defense_values() -- this function just does the column renaming.
    """
    defense = pd.read_csv(DRS_FRV_PATH)
    defense = defense.rename(columns={"MLBAMID": "mlbam_id", "Season": "season"})
    return defense[["mlbam_id", "season", "Pos", "DRS", "FRV"]]


def weighted_average(seasons_df, stat_columns, weight_column):
    """PA-weighted average of stat_columns across whatever season rows
    are passed in. A season that's missing from seasons_df (e.g. the
    player didn't appear that year, or the 3-year window reaches back
    further than the data we have) simply isn't there to weigh in -- the
    average is taken over however many real seasons are actually
    available, rather than requiring exactly 3.

    Weighting by plate appearances (instead of a plain average of the 3
    seasons) is the method we already settled on for handling a shortened
    season like 2020: a 60-game season naturally ends up contributing
    only a small fraction of the total weight, roughly proportional to
    how little baseball was actually played that year, instead of
    counting just as much as a full 162-game season would.

    Each stat column is handled independently rather than sharing one
    overall weight total. This matters because a stat can be blank for
    some player-seasons even when PA is known for all 3 -- dividing by
    the full 3-year PA total regardless of which years actually have that
    stat would understate the average, and pandas' Series.sum() silently
    returns 0 (not NaN) when every value being summed is NaN -- without
    handling this per column, a stat that's blank for all 3 seasons would
    come out looking like a real, fabricated "0" instead of correctly
    coming out blank. (This is exactly the bug that was caught and fixed
    here when OAA was still part of this file.)
    """
    if seasons_df.empty:
        # No seasons at all found in the window -- there's nothing to
        # average, so every stat comes back blank rather than 0 or some
        # other value that could be mistaken for a real result.
        return {col: None for col in stat_columns}

    results = {}
    for col in stat_columns:
        # Only use rows where this specific stat actually has a value --
        # a season with real PA but a blank stat shouldn't count toward
        # that stat's weight total, even though it counts fine for every
        # other stat that season does have.
        valid_rows = seasons_df[seasons_df[col].notna()]
        if valid_rows.empty:
            results[col] = None
            continue
        weights = valid_rows[weight_column]
        total_weight = weights.sum()
        if total_weight == 0:
            # Every valid row for this stat had 0 PA on record (shouldn't
            # normally happen, but guards against a division by zero).
            results[col] = None
            continue
        # The actual weighted-average formula: multiply each season's
        # stat value by that season's PA, add those up, then divide by
        # the total PA across just the seasons that have this stat --
        # exactly the calculation we worked through by hand earlier with
        # the wOBA example.
        results[col] = (valid_rows[col] * weights).sum() / total_weight
    return results


def get_defense_values(position, mlbam_id, prior_year, window_years, player_seasons, defense_stats):
    """Returns the (year-prior, 3yr-average) values for both DRS and FRV
    for one contract, for every position including catchers.

    Each lookup is matched on (mlbam_id, season, Pos == position) rather
    than just (mlbam_id, season), because the DRS/FRV export lists one
    row per position a player played that season and its row order
    doesn't reliably put the primary position first (see the module
    docstring) -- matching on the position we already know is correct
    avoids silently picking the wrong row.
    """
    player_defense = defense_stats[defense_stats["mlbam_id"] == mlbam_id]
    player_defense_at_position = player_defense[player_defense["Pos"] == position]

    prior_row = player_defense_at_position[player_defense_at_position["season"] == prior_year]
    prior_drs = prior_row.iloc[0]["DRS"] if not prior_row.empty else None
    prior_frv = prior_row.iloc[0]["FRV"] if not prior_row.empty else None

    window_rows = player_defense_at_position[player_defense_at_position["season"].isin(window_years)]
    # Bring in PA (from the same per-season table used for every other
    # stat) so DRS/FRV can be weighted the same way as everything else.
    window_rows = window_rows.merge(player_seasons[["season", "PA"]], on="season", how="left")
    three_yr = weighted_average(window_rows, ["DRS", "FRV"], "PA")

    return prior_drs, prior_frv, three_yr["DRS"], three_yr["FRV"]


def main():
    season_stats = load_season_stats()
    defense_stats = load_defense_stats()

    # Position players only -- pitchers all have Position == "P" in
    # contracts.csv (that column was filled in a few steps ago), so
    # excluding them is just excluding that one value.
    contracts = pd.read_csv(CONTRACTS_PATH)
    hitters = contracts[contracts["Position"] != "P"].copy()

    output_rows = []
    # These three lists collect anything that looks like a real data gap
    # as we go, so we can print one clear summary of every problem found
    # at the end instead of the warnings getting buried mid-run.
    missing_prior_year = []
    partial_prior_year = []
    incomplete_3yr_window = []

    # Build the output one contract (one row) at a time, since each
    # contract needs its own player-specific lookup into season_stats and
    # its own specific year-prior/3-year window based on when it was
    # signed.
    for _, contract in hitters.iterrows():
        mlbam_id = contract["Baseball Savant ID"]
        position = contract["Position"]
        years_signed = contract["Years Signed"]
        # "Year prior to free agency" -- the same convention used
        # everywhere else in this project -- is simply the calendar year
        # right before the contract was signed.
        prior_year = years_signed - 1
        # The 3-year window is the 3 seasons ending at that same
        # year-prior season, e.g. for a 2024 contract: 2021, 2022, 2023.
        window_years = [years_signed - 3, years_signed - 2, years_signed - 1]

        # Every season of data we have for this one specific player,
        # across all years -- narrowed down further below to just the
        # year-prior season, and separately to just the 3-year window.
        player_seasons = season_stats[season_stats["mlbam_id"] == mlbam_id]

        # -- Year prior to free agency: single season, raw values --
        prior_row = player_seasons[player_seasons["season"] == prior_year]
        if prior_row.empty:
            # This player has no season_stats row at all for their
            # year-prior season -- most likely they didn't play that
            # year (injury, between teams, etc.). Record it so it can be
            # reviewed, the same way we handled missing Position data.
            missing_prior_year.append((contract["Player"], years_signed))
            prior_values = {f"{col} (Year Prior)": None for col in PRIOR_YEAR_STATS}
        else:
            # .iloc[0] because prior_row could in theory contain more
            # than one matching row; there should only ever be one
            # season_stats row per player per season, but this guards
            # against silently picking the wrong one if that's ever not
            # true.
            prior_values = {f"{col} (Year Prior)": prior_row.iloc[0][col] for col in PRIOR_YEAR_STATS}

        # -- 3-year window: PA-weighted average --
        window_rows = player_seasons[player_seasons["season"].isin(window_years)]
        if len(window_rows) < 3:
            # Fewer than 3 real seasons found in the window (rookie
            # without 3 full prior seasons, an injury-missed year, etc.)
            # -- the average below still gets computed over whatever
            # seasons are actually available, but this is recorded so we
            # know the average is based on less than the full window.
            incomplete_3yr_window.append((contract["Player"], years_signed, len(window_rows)))
        three_yr_values = weighted_average(window_rows, THREE_YEAR_STATS, "PA")
        three_yr_values = {f"{col} (3yr Avg)": val for col, val in three_yr_values.items()}
        # The total PA across the 3-year window isn't itself one of the
        # stats being averaged -- it's included as its own column mostly
        # as useful context (how much playing time actually went into the
        # average above), and it's a natural byproduct of the weighting
        # calculation anyway.
        three_yr_pa_total = {"PA (3yr Total)": window_rows["PA"].sum() if not window_rows.empty else None}

        # -- Defensive value (DRS/FRV, position-matched) --
        prior_drs, prior_frv, three_yr_drs, three_yr_frv = get_defense_values(
            position, mlbam_id, prior_year, window_years, player_seasons, defense_stats
        )
        prior_values["DRS (Year Prior)"] = prior_drs
        prior_values["FRV (Year Prior)"] = prior_frv
        three_yr_values["DRS (3yr Avg)"] = three_yr_drs
        three_yr_values["FRV (3yr Avg)"] = three_yr_frv

        # Now that DRS/FRV have been folded in, check for any remaining
        # blanks in the year-prior block.
        if any(pd.isna(v) for v in prior_values.values()):
            partial_prior_year.append((contract["Player"], years_signed))

        # Assemble this contract's full output row: identity columns
        # first, then the year-prior block, then the 3-year block --
        # dict order is preserved into the final CSV's column order.
        output_rows.append({
            "Baseball Savant ID": contract["Baseball Savant ID"],
            "FanGraphs ID": contract["FanGraphs ID"],
            "Position": position,
            "Player": contract["Player"],
            # Included even though Jake didn't explicitly list it --
            # without it, a player with more than one contract in this
            # dataset would produce two indistinguishable rows.
            "Years Signed": years_signed,
            **prior_values,
            **three_yr_pa_total,
            **three_yr_values,
        })

    hitting = pd.DataFrame(output_rows)

    # Print every data-quality issue found, grouped by type, so nothing
    # gets missed in the middle of a long run -- these aren't fatal
    # errors, just things worth a human double-checking before trusting
    # the file completely.
    if missing_prior_year:
        print(f"WARNING: {len(missing_prior_year)} contracts had NO year-prior season data at all:")
        for player, year in missing_prior_year:
            print(f"  {player}, {year}")

    if partial_prior_year:
        print(f"WARNING: {len(partial_prior_year)} contracts had a year-prior row with some stats missing:")
        for player, year in partial_prior_year:
            print(f"  {player}, {year}")

    if incomplete_3yr_window:
        print(f"WARNING: {len(incomplete_3yr_window)} contracts had fewer than 3 seasons in their 3-year window:")
        for player, year, count in incomplete_3yr_window:
            print(f"  {player}, {year} -- only {count} season(s) found")

    hitting.to_csv(OUTPUT_PATH, index=False)
    print(f"\nWrote {len(hitting)} rows to {OUTPUT_PATH}")
    print("Columns:", hitting.columns.tolist())


if __name__ == "__main__":
    main()
