"""Builds Data Collection/hitting.csv: one row per position-player
contract, combining player identity with two blocks of stats --

1. "Year prior to free agency": the single most recent season's raw
   stat values (e.g. a contract signed in 2024 uses the player's 2023
   season). Includes every hitting stat collected.

2. "3-year average": a playing-time-weighted average across the 3
   seasons before signing (e.g. 2021-2023 for a 2024 contract). Each
   season's value is weighted by that season's plate appearances (PA),
   so a shortened season like 2020 naturally counts for proportionally
   less rather than distorting a simple average -- the method we already
   worked out for handling that specific problem. As of 2026-07-30, every
   hitting stat gets a 3-year average, including Out of Zone Swing%, In
   Zone Contact%, and GB% (which used to be year-prior-only) -- Jake
   asked for these to be averaged the same as everything else.

Only position players are included -- pitchers (Position == "P" in
contracts.csv) are left out of this file entirely.

Handling gaps (added 2026-07-30, mirroring the same rules built for
pitching.csv, per Jake): neither block is restricted to a rigidly fixed
year -- both fall back sensibly when a player's data doesn't line up
cleanly with their literal year-prior season or 3-year window, using
only seasons at or before that contract's year-prior season (never a
season after it, which would leak future performance into a contract
that already happened):
- Year prior: if the literal year-prior season is missing OR incomplete
  (some stat blank because one of the two sources didn't have that
  player-season), use the most recent COMPLETE earlier season instead --
  not just the most recent season regardless of completeness. The goal
  is that a player who needs a fallback ends up with every cell filled
  from one single, real season, not blank cells patched from nowhere.
- 3-year average: if the player has fewer than 3 total MLB seasons on
  record, their whole (short) career stands in for the 3-year average.
  If they have 3+ career seasons but the literal window is missing one
  (an injury or gap year), their 3 most recent actual seasons are used
  instead, even if that reaches back further than the literal window.
- If a player has ZERO MLB seasons on record at all before signing,
  there's nothing for either fallback to work with, so that contract is
  dropped from the dataset entirely rather than included with every stat
  blank.

Defensive value (DRS, FRV) is handled a bit differently from the rest of
the stats, per Jake's instruction (updated 2026-07-31): whenever there's
no recorded defensive value for a player's contract-position in a given
season -- most commonly because they're a DH (DH never appears as a
fielding position at all, in any season), but also possible for any
position in a specific year they didn't happen to play it, OR a row
technically exists for that position/season but has a genuinely blank
DRS or FRV inside it -- DRS and FRV are carried forward from the
player's most recent real recorded value instead (preferring the same
position if they have history there, else whatever position they most
recently do have a value for), rather than left blank, excluded, or
defaulted to a fixed number. This applies to both the year-prior value
and every season feeding the 3-year average.

Every one of these carry-forwards (DH or otherwise), plus every
year-prior/3-year-window fallback used, is written out to
docs/data-manipulation-log.md by log_manipulations() below -- see that
function and scripts/data_manipulation_log.py for how the log itself
works. This is Jake's record of everything about a given player's row
that isn't the project's plain standard (real year-prior stats plus a
real 3-year average).

Data sources combined:
- Data Collection/contracts.csv -- which contracts exist, plus each
  player's Baseball Savant ID, FanGraphs ID, Position, and Years Signed.
- Data Collection/Hitters <year>.csv (FanGraphs, one file per season,
  2019-2025) -- PA, HR/FB%, wRC+, BsR.
- Data Collection/Hitters 2019-2025.csv (Baseball Savant, one combined
  file covering all seasons) -- K%, BB%, xwOBA, xwOBAcon, Barrel%, Out
  of Zone Swing%, In Zone Contact%, Whiff%, GB%.
- Data Collection/2019-2025 DRS and FRV.csv (FanGraphs) -- DRS, FRV,
  matched by position (see the important wrinkle noted in
  load_defense_stats/get_defense_values below).
"""

import pandas as pd

from data_manipulation_log import markdown_table, write_section

CONTRACTS_PATH = "Data Collection/contracts.csv"
SAVANT_HITTERS_PATH = "Data Collection/Hitters 2019-2025.csv"
DRS_FRV_PATH = "Data Collection/2019-2025 DRS and FRV.csv"
# Baseball Savant's export covers every season in one file, but FanGraphs
# gave us one file per season instead -- this range is the list of
# per-year FanGraphs files we need to open and stack together below.
YEARS = range(2019, 2026)
OUTPUT_PATH = "Data Collection/hitting.csv"

# Every stat that gets a raw, single-season "year prior" value. DRS and
# FRV are NOT in this list -- they're handled separately (see
# get_defense_values), since they need position-aware matching and their
# own carry-forward-when-missing rule that the rest of these stats don't
# have.
PRIOR_YEAR_STATS = [
    "PA", "K%", "BB%", "xwOBA", "xwOBAcon", "Barrel%",
    "Out of Zone Swing%", "In Zone Contact%", "Whiff%", "GB%",
    "wRC+", "HR/FB%", "BsR",
]

# As of 2026-07-30, every one of the stats above (except PA, which is the
# weight itself, not something to average) also gets a PA-weighted
# 3-year average -- Out of Zone Swing%, In Zone Contact%, and GB% used to
# be year-prior-only, but Jake asked for them to be averaged the same as
# everything else.
THREE_YEAR_STATS = [
    "K%", "BB%", "xwOBA", "xwOBAcon", "Barrel%",
    "Out of Zone Swing%", "In Zone Contact%", "Whiff%", "GB%",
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
    # which would be much harder to notice later. Those blanks are
    # exactly what the "prefer a complete season" fallback logic below is
    # designed to route around.
    return pd.merge(savant, fangraphs, on=["mlbam_id", "season"], how="outer")


def load_defense_stats():
    """Loads the combined DRS/FRV export (one row per position played per
    player-season). Position-aware matching (picking the row for
    whichever position each contract actually needs) happens later in
    get_defense_values() -- this function just does the column renaming.

    Note there is deliberately NO fillna() here: some rows in this export
    exist (a player really did log time at that position that season)
    but have DRS or FRV blank inside the row itself -- not just missing
    the row entirely (e.g. Carlos Santana's 2025 3B row has a real DRS
    but a blank FRV). An earlier version of this script filled both
    columns with 0 right here to paper over that case, but that's been
    replaced with a real carry-forward (get_defense_values() below checks
    each stat's actual value, not just whether the row exists, so a
    blank DRS or FRV inside an otherwise-real row correctly falls through
    to most_recent_defense_value() instead of silently becoming a fake 0.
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


def find_year_prior_row(player_history, prior_year, stat_columns):
    """Returns (row, used_fallback) for the "year prior" block. Prefers
    the literal year-prior season, but ONLY if it's actually complete
    (no blanks across stat_columns) -- if it's missing entirely, or
    present but partial (e.g. one source didn't have that player-season),
    this walks backward to the most recent season that IS fully complete.
    player_history must already be restricted to seasons at or before
    prior_year, so this never reaches into a season that happened after
    the contract was signed.

    The point of requiring completeness (not just existence) is Jake's
    instruction that a player who needs a fallback should end up with
    every cell filled from ONE real season, not a patchwork of blanks.
    """
    candidates = player_history.sort_values("season", ascending=False)
    for _, row in candidates.iterrows():
        if row[stat_columns].notna().all():
            used_fallback = row["season"] != prior_year
            return row, used_fallback
    # Nothing at all is fully complete -- fall back to just the most
    # recent row available, incomplete or not, rather than having
    # nothing. This should be rare after the universal stat defaults are
    # applied upstream.
    if not player_history.empty:
        return candidates.iloc[0], True
    return None, False


def find_three_year_window_rows(player_history, window_years):
    """Returns (rows, fallback_reason) for the "3-year average" block.
    player_history must already be restricted to seasons at or before the
    contract's year-prior season.

    - Fewer than 3 total seasons on record at all: there's no fuller
      history to fall back on, so the player's whole (short) career
      stands in for the 3-year average.
    - 3+ total seasons on record, but the literal window (e.g.
      2021-2023) doesn't contain 3 of them (an injury or gap year):
      falls back to the 3 most recent actual seasons instead, even if
      that reaches back further than the literal window.
    - Otherwise: the literal window already has 3 seasons, used as-is.
    """
    if len(player_history) < 3:
        return player_history, "career (fewer than 3 total seasons)"
    window_rows = player_history[player_history["season"].isin(window_years)]
    if len(window_rows) < 3:
        most_recent_three = player_history.sort_values("season", ascending=False).head(3)
        return most_recent_three, "3 most recent seasons (gap in literal window)"
    return window_rows, None


def most_recent_defense_value(player_defense, position, target_year, stat):
    """Finds the player's most recent real (non-null) value for `stat`
    (DRS or FRV) at or before target_year, preferring a season where they
    actually played their contract `position`, and only falling back to
    any position if they have no history at all in that specific
    position. Returns (value, source_season) -- source_season is recorded
    for docs/data-manipulation-log.md, so the log can say exactly which
    season a carried-forward number actually came from, not just what it
    is. Returns (None, None) if nothing qualifies at all (the player has
    no defensive record whatsoever before this point).

    This is the carry-forward rule Jake asked for (2026-07-31): rather
    than defaulting missing defense to a fixed neutral number, use
    whatever real value is closest in time, the same way Arm Angle is
    already carried forward in build_pitching_csv.py.
    """
    eligible = player_defense[player_defense["season"] <= target_year]

    at_position = eligible[(eligible["Pos"] == position) & (eligible[stat].notna())]
    if not at_position.empty:
        row = at_position.sort_values("season", ascending=False).iloc[0]
        return row[stat], int(row["season"])

    # Never played this exact position (or never with a real value) at or
    # before this point -- fall back to whatever position they most
    # recently do have a real value for, rather than have nothing at all.
    any_position = eligible[eligible[stat].notna()]
    if not any_position.empty:
        row = any_position.sort_values("season", ascending=False).iloc[0]
        return row[stat], int(row["season"])

    return None, None


def get_defense_values(position, mlbam_id, prior_year, window_years, player_seasons, defense_stats):
    """Returns (prior_drs, prior_frv, three_yr_drs, three_yr_frv,
    prior_drs_year, prior_frv_year) for one contract, for every position
    including catchers and DH. The two "_year" values are the actual
    season each year-prior number came from -- equal to prior_year itself
    when an exact position/season match was used, or an earlier season
    when a carry-forward was needed -- so the caller can log exactly
    which contracts needed a carry-forward and which didn't.

    The DRS/FRV export lists one row per position a player played that
    season, and its row order doesn't reliably put the primary position
    first (see the module docstring) -- so every lookup here is matched
    on (mlbam_id, season, Pos == position) rather than just
    (mlbam_id, season), using the position we already know is correct
    rather than re-deriving it from this file.

    Whenever there's no matching-position row for a given season -- DH
    always, since it's not a fielding position, but any position can be
    missing a specific year too, INCLUDING a row that technically exists
    for that exact position/season but has a genuinely blank DRS or FRV
    inside it (checked per-stat below, not just "does a row exist") --
    DRS and FRV are carried forward from the player's most recent real
    recorded value instead of left blank (see most_recent_defense_value).
    The same carried-forward value is used both for the year-prior slot
    and for filling any missing season within the 3-year window, rather
    than doing a separate lookup for each -- Jake asked for "the most
    recent stat available," a single best estimate, not a different
    reconstructed history for each gap.
    """
    player_defense = defense_stats[defense_stats["mlbam_id"] == mlbam_id]
    player_defense_at_position = player_defense[player_defense["Pos"] == position]

    prior_row = player_defense_at_position[player_defense_at_position["season"] == prior_year]

    # DRS and FRV are checked independently -- a row can exist for the
    # exact position/season and still have one of the two genuinely
    # blank inside it (e.g. Carlos Santana's 2025 3B row: real DRS, blank
    # FRV), so each stat needs its own "is this actually usable" check
    # rather than one check for the whole row.
    if not prior_row.empty and pd.notna(prior_row.iloc[0]["DRS"]):
        prior_drs = prior_row.iloc[0]["DRS"]
        prior_drs_year = prior_year
    else:
        prior_drs, prior_drs_year = most_recent_defense_value(player_defense, position, prior_year, "DRS")

    if not prior_row.empty and pd.notna(prior_row.iloc[0]["FRV"]):
        prior_frv = prior_row.iloc[0]["FRV"]
        prior_frv_year = prior_year
    else:
        prior_frv, prior_frv_year = most_recent_defense_value(player_defense, position, prior_year, "FRV")

    # Build one row per window year explicitly, rather than only the
    # years that happen to have a matching-position row -- any missing
    # year is filled with the same carried-forward value computed above
    # (as of that specific window year, so nothing here can reach into a
    # season after prior_year either).
    window_df = pd.DataFrame({"season": window_years})
    window_df = window_df.merge(player_defense_at_position[["season", "DRS", "FRV"]], on="season", how="left")
    for idx, row in window_df.iterrows():
        if pd.isna(row["DRS"]):
            value, _ = most_recent_defense_value(player_defense, position, row["season"], "DRS")
            window_df.loc[idx, "DRS"] = value
        if pd.isna(row["FRV"]):
            value, _ = most_recent_defense_value(player_defense, position, row["season"], "FRV")
            window_df.loc[idx, "FRV"] = value
    window_df = window_df.merge(player_seasons[["season", "PA"]], on="season", how="left")
    # A year with no PA on record at all means the player didn't play
    # that season, period -- there's no real playing time to attach a
    # defensive value to, so that row is dropped rather than weighted in
    # with an unknown weight.
    window_df = window_df.dropna(subset=["PA"])
    three_yr = weighted_average(window_df, ["DRS", "FRV"], "PA")

    return prior_drs, prior_frv, three_yr["DRS"], three_yr["FRV"], prior_drs_year, prior_frv_year


def main():
    season_stats = load_season_stats()
    defense_stats = load_defense_stats()

    # Position players only. Pitchers used to all be labeled "P" in
    # contracts.csv, but scripts/split_sp_rp.py (2026-07-30) split that
    # into "SP"/"RP"/"CL" -- excluding just "!= P" would silently let
    # every pitcher through as if they were a hitter, which is exactly
    # what happened the first time this ran after that split (they all
    # showed up as "zero MLB experience" hitters and got dropped, instead
    # of being excluded here in the first place). Excluding the full set
    # of pitcher position labels is what actually keeps them out.
    PITCHER_POSITIONS = ["P", "SP", "RP", "CL"]
    contracts = pd.read_csv(CONTRACTS_PATH)
    hitters = contracts[~contracts["Position"].isin(PITCHER_POSITIONS)].copy()

    output_rows = []
    no_mlb_experience = []
    partial_prior_year = []
    year_prior_fallback_used = []
    three_yr_fallback_used = []
    # Every DRS/FRV value that came from a season other than the literal
    # year-prior season -- populated below, split into DH vs. everyone
    # else when the log is written, since Jake specifically wants DH
    # listed by name. (player, years_signed, position, stat, value, source_year)
    defense_carry_forward = []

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

        # Restricted to seasons at or before prior_year -- neither
        # fallback below should ever be able to reach into a season that
        # happened after this specific contract was signed, which would
        # leak future performance into a contract that already happened.
        player_history = season_stats[
            (season_stats["mlbam_id"] == mlbam_id) & (season_stats["season"] <= prior_year)
        ]

        # A player with zero MLB seasons on record at all before this
        # contract has nothing for either block to work with, and
        # neither fallback below is designed to invent data out of
        # nothing -- these contracts are dropped from the dataset
        # entirely rather than included with every stat blank.
        if player_history.empty:
            no_mlb_experience.append((contract["Player"], years_signed))
            continue

        # -- Year prior to free agency: single season, raw values --
        # prior_row can never be None here -- player_history is
        # guaranteed non-empty by the check above, so find_year_prior_row
        # always has at least a fallback season to return.
        prior_row, used_fallback = find_year_prior_row(player_history, prior_year, PRIOR_YEAR_STATS)
        if used_fallback:
            year_prior_fallback_used.append((contract["Player"], years_signed, int(prior_row["season"])))
        prior_values = {f"{col} (Year Prior)": prior_row[col] for col in PRIOR_YEAR_STATS}

        # -- 3-year window: PA-weighted average --
        window_rows, fallback_reason = find_three_year_window_rows(player_history, window_years)
        if fallback_reason:
            three_yr_fallback_used.append((contract["Player"], years_signed, fallback_reason, len(window_rows)))
        three_yr_values = weighted_average(window_rows, THREE_YEAR_STATS, "PA")
        three_yr_values = {f"{col} (3yr Avg)": val for col, val in three_yr_values.items()}
        # The total PA across the 3-year window isn't itself one of the
        # stats being averaged -- it's included as its own column mostly
        # as useful context (how much playing time actually went into the
        # average above), and it's a natural byproduct of the weighting
        # calculation anyway.
        three_yr_pa_total = {"PA (3yr Total)": window_rows["PA"].sum() if not window_rows.empty else None}

        # -- Defensive value (DRS/FRV, position-matched, carried forward when missing) --
        prior_drs, prior_frv, three_yr_drs, three_yr_frv, prior_drs_year, prior_frv_year = get_defense_values(
            position, mlbam_id, prior_year, window_years, player_seasons=season_stats[season_stats["mlbam_id"] == mlbam_id],
            defense_stats=defense_stats,
        )
        prior_values["DRS (Year Prior)"] = prior_drs
        prior_values["FRV (Year Prior)"] = prior_frv
        three_yr_values["DRS (3yr Avg)"] = three_yr_drs
        three_yr_values["FRV (3yr Avg)"] = three_yr_frv

        # A "_year" that doesn't match prior_year means that stat's
        # year-prior value was carried forward from an earlier season
        # rather than coming from an exact position/season match --
        # that's exactly the kind of deviation Jake wants logged (DH
        # players trigger this every time, since DH is never a fielding
        # position; other players trigger it only in the specific years
        # they didn't play their contract position).
        if prior_drs_year is not None and prior_drs_year != prior_year:
            defense_carry_forward.append((contract["Player"], years_signed, position, "DRS", prior_drs, prior_drs_year))
        if prior_frv_year is not None and prior_frv_year != prior_year:
            defense_carry_forward.append((contract["Player"], years_signed, position, "FRV", prior_frv, prior_frv_year))

        # Any remaining blanks in the year-prior block at this point are
        # a genuine, otherwise-unresolvable gap (DRS/FRV shouldn't
        # produce one anymore, since they're always carried forward from
        # the player's own real recorded data -- this warning exists as a
        # safety net in case a player somehow has no defensive record at
        # any position whatsoever).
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

    if no_mlb_experience:
        print(f"REMOVED: {len(no_mlb_experience)} contracts dropped -- zero MLB seasons on record before signing:")
        for player, year in no_mlb_experience:
            print(f"  {player}, {year}")

    if partial_prior_year:
        print(f"WARNING: {len(partial_prior_year)} contracts had a year-prior row with some stats missing:")
        for player, year in partial_prior_year:
            print(f"  {player}, {year}")

    # Not warnings -- these are the fallback rules working as intended,
    # just surfaced for transparency so it's visible how often each one
    # actually kicked in.
    if year_prior_fallback_used:
        print(f"\nNOTE: {len(year_prior_fallback_used)} contracts used a fallback year-prior season:")
        for player, year, fallback_season in year_prior_fallback_used:
            print(f"  {player}, {year} -- used {fallback_season} season instead")

    if three_yr_fallback_used:
        print(f"\nNOTE: {len(three_yr_fallback_used)} contracts used a fallback for their 3-year average:")
        for player, year, reason, count in three_yr_fallback_used:
            print(f"  {player}, {year} -- used {reason}, {count} season(s)")

    hitting.to_csv(OUTPUT_PATH, index=False)
    print(f"\nWrote {len(hitting)} rows to {OUTPUT_PATH}")
    print("Columns:", hitting.columns.tolist())

    log_manipulations(defense_carry_forward, year_prior_fallback_used, three_yr_fallback_used)


def log_manipulations(defense_carry_forward, year_prior_fallback_used, three_yr_fallback_used):
    """Builds this script's half of docs/data-manipulation-log.md and
    writes it via write_section() (see scripts/data_manipulation_log.py).
    Splits defense_carry_forward into a DH-specific table (since Jake
    asked for DH players to be listed by name explicitly) and a separate
    table for every other position's occasional carry-forward.
    """
    dh_rows = [row for row in defense_carry_forward if row[2] == "DH"]
    other_rows = [row for row in defense_carry_forward if row[2] != "DH"]

    content = f"""## DH Defensive Stats (Carried Forward)

DH is never a fielding position, so every hitter whose contract Position
is "DH" has no defensive stats of their own for their year-prior season
-- there's no such thing as "this year's DH defense." DRS and FRV are
instead carried forward from the player's most recent real recorded
value at any position. This lists every DH contract's actual DRS/FRV
values used in the model, and which season they really come from.

{markdown_table(["Player", "Years Signed", "Stat", "Value Used in Model", "Source Year"], dh_rows)}

## Other Position Carry-Forwards

Non-DH position players whose year-prior DRS or FRV wasn't available for
their contract position in their literal year-prior season -- e.g. an
outfielder who didn't log time at that specific position that one year,
or a row that exists for the right position/season but has a genuinely
blank DRS or FRV inside it. Same carry-forward rule as above.

{markdown_table(["Player", "Years Signed", "Position", "Stat", "Value Used in Model", "Source Year"], other_rows)}

## Year-Prior Fallback (Injured / Gap Seasons)

Players whose literal year-prior season was missing or incomplete (most
commonly an injury that cost them their whole platform season), so a
different, earlier season stands in as "year prior" for every stat in
that block.

{markdown_table(["Player", "Years Signed", "Season Used Instead of Literal Year Prior"],
                 [(p, y, s) for p, y, s in year_prior_fallback_used])}

## 3-Year Window Fallback

Players whose literal 3-year window (the 3 seasons immediately before
their year-prior season) was missing a season, so their 3 most recent
actual seasons -- or their whole career, if they have fewer than 3 total
MLB seasons -- stand in for the 3-year average instead.

{markdown_table(["Player", "Years Signed", "Reason", "Seasons Used"], three_yr_fallback_used)}"""

    write_section("HITTING", content)
    print(f"\nWrote hitting.csv's section of docs/data-manipulation-log.md")


if __name__ == "__main__":
    main()
