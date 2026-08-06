"""Builds Data Collection/pitching.csv: one row per pitcher contract
(Position is "SP", "RP", or "CL" in contracts.csv), combining player
identity with two blocks of stats --

1. "Year prior to free agency": the single most recent season's raw
   stat values (e.g. a contract signed in 2024 uses the player's 2023
   season). Includes every pitching stat collected, including four
   that only ever appear in this single-season form, never averaged:
   Stuff+ and Location+ (Jake's reasoning: pitchers can make mechanical/
   pitch-mix adjustments that show up within a single year, so smoothing
   those two over 3 years would blur exactly the signal they're meant to
   capture), plus Fastest Pitch Velocity and Arm Angle (fastball velocity
   and arm slot can also shift season to season with mechanical changes,
   so only the most recent year's value is used).

2. "3-year average": an innings-pitched-weighted average across the 3
   seasons before signing (e.g. 2021-2023 for a 2024 contract), covering
   every stat EXCEPT the four single-season-only ones above. Each
   season's value is weighted by that season's innings pitched (IP), the
   pitcher equivalent of the PA-weighting used in hitting.csv -- a
   shortened season like 2020 naturally counts for less, proportional to
   how few innings were actually thrown that year.

Handling gaps (added 2026-07-30, per Jake): neither block is restricted
to a rigidly fixed year anymore -- both fall back sensibly when a
pitcher's data doesn't line up cleanly with their literal year-prior
season or 3-year window, using only seasons at or before that contract's
year-prior season (never a season after it, which would leak future
performance into a contract that already happened):
- Year prior: if the literal year-prior season is missing, OR present
  but incomplete (e.g. one of the two sources didn't have that
  player-season, leaving some stat blank), use the most recent COMPLETE
  earlier season instead -- not just the most recent season regardless
  of completeness. The goal is that a player who needs a fallback ends
  up with every cell filled from one real season, not a patchwork of
  blanks.
- 3-year average: if the pitcher has fewer than 3 total MLB seasons on
  record (at or before their year-prior season), their whole career
  stands in for the "3-year average" -- there's no fuller history to
  fall back on. If they DO have 3+ career seasons, but the literal
  window (e.g. 2021-2023) is missing one because of an injury or gap,
  their 3 most recent actual seasons are used instead, even if that
  reaches back further than the literal window.
- If a pitcher has ZERO MLB seasons on record at all before signing --
  e.g. a player signing straight out of a foreign league, the way
  Yoshinobu Yamamoto's real MLB contract had no MLB track record behind
  it -- there's nothing for either fallback above to work with, so that
  contract is dropped from the dataset entirely rather than included
  with every stat blank.
- Even with every fallback above, a stat can still turn out to have no
  real data anywhere in a player's history (e.g. Noah Syndergaard's 2022
  contract -- FanGraphs never covered him with Stuff+/Location+ in any
  season on record before that signing). Rather than include a
  partially-blank row, that contract is dropped from the dataset
  entirely too, per Jake's instruction (2026-07-31).
- Arm Angle, Stuff+, Location+, and Fastest Pitch Velocity are exempt
  from the "is this season complete" check above -- each is instead
  carried forward from the player's own most recent recorded value (at
  or before their year-prior season) whenever the chosen season is
  missing it, rather than needing to be present in that exact season.
  Arm Angle needs this because Baseball Savant didn't track it as far
  back as 2019; Stuff+/Location+ need it because FanGraphs occasionally
  doesn't cover a specific player-season at all; Fastest Pitch Velocity
  needs it for the same kind of export gap in the Velocity file.
  Requiring any of these four as part of "complete" would wrongly reject
  an otherwise-good fallback season just for missing one column that has
  nothing to do with how usable that season's other stats are.

2020-game-pacing (also added 2026-07-30): whenever the year-prior block
ends up using the 2020 season (2020 was a 60-game season, not the normal
162, because of COVID) -- whether 2020 is literally the contract's
year-prior season, or a fallback season -- IP (Year Prior) is scaled up
to what it would have been at that same pace over a full 162-game
season. Nothing else in the year-prior block is touched: the rest of the
stats are rate/quality metrics already normalized per opportunity (an
xwOBA or a Whiff% doesn't mean anything different in a 60-game season
than a 162-game one), so scaling them up would be meaningless at best
and mathematically wrong at worst. IP is the only true counting stat in
this file, so it's the only one that needs it.

Fastest Pitch Velocity (added 2026-07-30, replacing the old "4-Seam Avg
MPH" column): rather than a single pitch type's average velocity --
which understates a pitcher who, say, sits 94 on a sinker but only
throws an 89 mph four-seamer as a show-me pitch -- this is the fastest
of the pitcher's four-seam, sinker, and cutter average velocities that
season, taken from Data Collection/Velocity 2019-2025.csv (a per-pitch-
type export Jake collected specifically for this). Whichever of the
three pitch types was actually fastest that season is used, not always
the four-seamer. (An earlier version of this export only covered 168 of
the ~1,800 pitchers in the main Savant pitching file, which briefly
required a same-season fallback to Savant's own four-seam number --
Jake re-exported it on 2026-07-31 to cover every pitcher who threw at
least 1 inning in a season, so that fallback is no longer needed.)

Default-filling missing values (added 2026-07-30, revised 2026-07-31):
Arm Angle, Stuff+, Location+, and Fastest Pitch Velocity do NOT get a
fixed default -- Jake asked for these (and DRS/FRV over in hitting.csv)
to be carried forward from the player's own most recent real recorded
value instead of a made-up neutral number. See STATS_WITH_CARRY_FORWARD
and the backfill loop in main(), which also records the season each
carried-forward value actually came from for docs/data-manipulation-log.md
(see scripts/data_manipulation_log.py).

Data sources combined:
- Data Collection/contracts.csv -- which contracts exist, plus each
  player's Baseball Savant ID, FanGraphs ID, Position, and Years Signed.
- Data Collection/Baseball Savant Pitching 2019-2025.csv (one combined
  file covering all seasons) -- xwOBA, xwOBAcon, Barrel%, Out of Zone
  Swing%, Whiff%, First Strike%, GB%, Arm Angle, plus K% and BB% (used
  only to compute K%-BB%, not output as separate columns).
- Data Collection/Velocity 2019-2025.csv (Baseball Savant, one combined
  file covering all seasons) -- four-seam, sinker, and cutter average
  velocities, combined into Fastest Pitch Velocity (see above).
- Data Collection/Pitchers <year>.csv (FanGraphs, one file per season,
  2019-2025) -- IP, xFIP, SIERA, CSW%, Stuff+, Location+.

IP is taken from the FanGraphs file rather than Baseball Savant's own
p_formatted_ip column -- this is the same IP column that was specifically
collected for the innings-weighting calculation, so it's used as the one
canonical source rather than carrying two redundant IP columns through.
"""

import pandas as pd

from data_manipulation_log import markdown_table, write_section

# 2020 was a 60-game season (instead of the normal 162), because of
# COVID. Rate stats (xwOBA, Whiff%, xFIP, Stuff+, K%-BB%, etc.) don't
# need any adjustment for this -- they're already normalized per
# opportunity, so a shortened season doesn't change what the number
# means. But IP (innings pitched) is a counting stat, so a pitcher's raw
# 2020 IP looks tiny purely because the season was short, not because
# they pitched less per game -- this factor scales IP up to what a full
# 162-game season's worth would have looked like at that same pace,
# whenever a contract's "year prior" block ends up using the 2020 season
# (whether that's literally their year-prior season, or a fallback).
SEASON_2020_GAMES = 60
FULL_SEASON_GAMES = 162

CONTRACTS_PATH = "Data Collection/contracts.csv"
SAVANT_PITCHING_PATH = "Data Collection/Baseball Savant Pitching 2019-2025.csv"
# Per-pitch-type average velocity, one row per pitcher-season -- used to
# compute Fastest Pitch Velocity (the max of four-seam/sinker/cutter),
# rather than a single pitch type's average, which would understate a
# pitcher whose sinker or cutter is actually their hardest pitch.
VELOCITY_PATH = "Data Collection/Velocity 2019-2025.csv"
# FanGraphs gave us one file per season rather than one combined file --
# this range is the list of per-year files to open and stack together.
YEARS = range(2019, 2026)
OUTPUT_PATH = "Data Collection/pitching.csv"

PITCHER_POSITIONS = ["SP", "RP", "CL"]

# Every stat that gets a raw, single-season "year prior" value. K%-BB%
# is a derived stat (K% minus BB%), computed from two columns that came
# along as bonus columns in the Baseball Savant export -- the raw K% and
# BB% themselves aren't output as separate columns, only the difference.
PRIOR_YEAR_STATS = [
    "IP", "xwOBA", "xwOBAcon", "Barrel%", "Out of Zone Swing%", "Whiff%",
    "First Strike%", "GB%", "Fastest Pitch Velocity", "Arm Angle", "K%-BB%",
    "xFIP", "SIERA", "CSW%", "Stuff+", "Location+",
]

# Used to decide whether a candidate year-prior season counts as
# "complete" when searching for a fallback (see find_year_prior_row).
# Arm Angle, Stuff+, Location+, and Fastest Pitch Velocity are
# deliberately excluded from this check -- all four are carried forward
# separately from the player's own most recent recorded value (see
# main()) rather than required to be present in the candidate season
# itself, so requiring them here would wrongly reject an otherwise-good
# fallback season just for missing one of these (this is exactly what
# happened with Arm Angle and pre-2020 seasons, since Baseball Savant
# didn't track it that far back).
STATS_WITH_CARRY_FORWARD = ["Arm Angle", "Stuff+", "Location+", "Fastest Pitch Velocity"]
COMPLETENESS_CHECK_STATS = [stat for stat in PRIOR_YEAR_STATS if stat not in STATS_WITH_CARRY_FORWARD]

# The subset of stats above that ALSO gets an IP-weighted 3-year average.
# Stuff+ and Location+ are left out for the reason already explained
# above (pitchers can make within-season mechanical adjustments that a
# 3-year average would wash out). Fastest Pitch Velocity and Arm Angle
# are also left out, per Jake's instruction -- both are single-season-
# only (fastball velocity and arm slot are the kind of thing that can
# shift season to season with mechanical changes, so only the most
# recent year's value is used, not a multi-year blend).
THREE_YEAR_STATS = [
    "xwOBA", "xwOBAcon", "Barrel%", "Out of Zone Swing%", "Whiff%",
    "First Strike%", "GB%", "K%-BB%",
    "xFIP", "SIERA", "CSW%",
]


def load_season_stats():
    """Combines Baseball Savant and FanGraphs pitching data into a single
    table with one row per player per season, keyed by MLBAM player ID
    (the same ID already stored as "Baseball Savant ID" in contracts.csv,
    so later steps can look a player up with a plain numeric match
    instead of matching on name spelling).
    """
    # No skiprows here -- unlike the FanGraphs exports, this particular
    # Baseball Savant file's real header is already the first line, with
    # no stray title line above it.
    savant = pd.read_csv(SAVANT_PITCHING_PATH)
    savant = savant.rename(columns={
        "player_id": "mlbam_id",
        "year": "season",
        "k_percent": "K%",
        "bb_percent": "BB%",
        "xwoba": "xwOBA",
        "xwobacon": "xwOBAcon",
        "barrel_batted_rate": "Barrel%",
        "oz_swing_percent": "Out of Zone Swing%",
        "whiff_percent": "Whiff%",
        "f_strike_percent": "First Strike%",
        "groundballs_percent": "GB%",
        "arm_angle": "Arm Angle",
    })
    # K% and BB% are kept here just long enough to compute K%-BB% below --
    # Savant's own IP column isn't used at all (IP comes from FanGraphs
    # instead, so there's no need to carry two redundant IP columns).
    # This file's own ff_avg_speed (four-seam velocity) isn't used either
    # -- Fastest Pitch Velocity is computed from the separate per-pitch-
    # type Velocity export below instead, since that file also has
    # sinker/cutter velocity, which this one doesn't.
    savant = savant[[
        "mlbam_id", "season", "K%", "BB%", "xwOBA", "xwOBAcon", "Barrel%",
        "Out of Zone Swing%", "Whiff%", "First Strike%", "GB%", "Arm Angle",
    ]]
    savant["K%-BB%"] = savant["K%"] - savant["BB%"]
    savant = savant.drop(columns=["K%", "BB%"])

    # Fastest Pitch Velocity: one row per pitcher-season, four-seam/
    # sinker/cutter average velocities -- a pitcher's fastest pitch isn't
    # always their four-seamer (a two-seam/sinker-heavy or cutter-heavy
    # pitcher can easily throw one of those harder), so this takes
    # whichever of the three is actually highest that season rather than
    # always using the four-seam number. axis=1 takes the max ACROSS the
    # three columns for each row (each pitcher-season), not down a single
    # column -- and pandas' .max() here already ignores any of the three
    # that are blank for a pitcher who doesn't throw that pitch type at
    # all, rather than treating a missing pitch as some fake low value.
    # This file covers every pitcher who threw at least 1 inning in a
    # season, 2019-2025 -- the same population as the main Savant pitching
    # file above, so no separate fallback source is needed for pitchers
    # missing from it entirely; any remaining gaps (a pitcher who simply
    # doesn't throw one of these 3 pitch types at all) are handled by the
    # ordinary carry-forward logic in main(), same as Arm Angle/Stuff+/
    # Location+.
    velocity = pd.read_csv(VELOCITY_PATH)
    velocity = velocity.rename(columns={"player_id": "mlbam_id", "year": "season"})
    velocity["Fastest Pitch Velocity"] = velocity[
        ["ff_avg_speed", "si_avg_speed", "fc_avg_speed"]
    ].max(axis=1)
    velocity = velocity[["mlbam_id", "season", "Fastest Pitch Velocity"]]

    # FanGraphs comes as one file per season (Pitchers 2019.csv, Pitchers
    # 2020.csv, ...) rather than one combined file, so we read each one
    # and stack them into a single table with a "season" column added,
    # rather than having to repeat this whole process seven times later.
    fangraphs_parts = []
    for year in YEARS:
        season_df = pd.read_csv(f"Data Collection/Pitchers {year}.csv", skiprows=1)
        season_df = season_df.rename(columns={"MLBAMID": "mlbam_id", "Season": "season"})
        fangraphs_parts.append(season_df[["mlbam_id", "season", "IP", "xFIP", "SIERA", "CSW%", "Stuff+", "Location+"]])
    fangraphs = pd.concat(fangraphs_parts, ignore_index=True)

    # Combine all three sources into one row per player per season. This
    # is an OUTER join (keep every row from any side) rather than an
    # inner join, so that if, say, Savant has a player-season that
    # FanGraphs (or the velocity export) is somehow missing, that row
    # still shows up here with blanks in the missing columns -- rather
    # than silently vanishing, which would be much harder to notice
    # later.
    combined = pd.merge(savant, fangraphs, on=["mlbam_id", "season"], how="outer")
    combined = pd.merge(combined, velocity, on=["mlbam_id", "season"], how="outer")

    # No fillna() here for Fastest Pitch Velocity, Arm Angle, Stuff+, or
    # Location+ -- all four are left as genuine NaN at this stage and
    # carried forward from the player's own real recorded value instead
    # (see STATS_WITH_CARRY_FORWARD and the backfill loop in main()),
    # rather than papered over with a made-up neutral number.
    return combined


def weighted_average(seasons_df, stat_columns, weight_column):
    """IP-weighted average of stat_columns across whatever season rows
    are passed in. A season that's missing from seasons_df (e.g. the
    pitcher didn't appear that year, or the 3-year window reaches back
    further than the data we have) simply isn't there to weigh in -- the
    average is taken over however many real seasons are actually
    available, rather than requiring exactly 3.

    Weighting by innings pitched (instead of a plain average of the 3
    seasons) is the pitcher equivalent of the PA-weighting used in
    hitting.csv, for the same reason: a shortened season like 2020
    naturally ends up contributing only a small fraction of the total
    weight, roughly proportional to how few innings were actually thrown
    that year, instead of counting just as much as a full season would.

    Each stat column is handled independently rather than sharing one
    overall weight total -- see hitting.csv's weighted_average for the
    full explanation of why (a stat blank for some seasons shouldn't
    have those seasons' IP counted against it, and pandas silently sums
    an all-missing column to 0 instead of NaN, which would otherwise
    fabricate a fake value for a stat that's blank across the board).
    """
    if seasons_df.empty:
        return {col: None for col in stat_columns}

    results = {}
    for col in stat_columns:
        valid_rows = seasons_df[seasons_df[col].notna()]
        if valid_rows.empty:
            results[col] = None
            continue
        weights = valid_rows[weight_column]
        total_weight = weights.sum()
        if total_weight == 0:
            results[col] = None
            continue
        results[col] = (valid_rows[col] * weights).sum() / total_weight
    return results


def find_year_prior_row(player_history, prior_year, stat_columns):
    """Returns (row, used_fallback) for the "year prior" block. Prefers
    the literal year-prior season, but ONLY if it's actually complete (no
    blanks across stat_columns) -- if it's missing entirely, or present
    but partial (e.g. one source didn't have that player-season), this
    walks backward to the most recent season that IS fully complete.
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
      history to fall back on, so the pitcher's whole (short) career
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


def main():
    season_stats = load_season_stats()

    contracts = pd.read_csv(CONTRACTS_PATH)
    pitchers = contracts[contracts["Position"].isin(PITCHER_POSITIONS)].copy()

    output_rows = []
    no_mlb_experience = []
    removed_incomplete_data = []
    year_prior_fallback_used = []
    three_yr_fallback_used = []
    # Every Arm Angle / Stuff+ / Location+ / Fastest Pitch Velocity value
    # that had to be carried forward from an earlier season because the
    # chosen year-prior season didn't have it. (player, years_signed, stat, value, source_year)
    carry_forward_used = []
    # Every time the year-prior block ended up using the 2020 season,
    # triggering the 60-game-to-162-game IP pacing adjustment.
    # (player, years_signed, raw_2020_ip, paced_ip)
    ip_pacing_applied = []

    for _, contract in pitchers.iterrows():
        mlbam_id = contract["Baseball Savant ID"]
        years_signed = contract["Years Signed"]
        # "Year prior to free agency" -- the same convention used
        # everywhere else in this project -- is simply the calendar year
        # right before the contract was signed.
        prior_year = years_signed - 1
        window_years = [years_signed - 3, years_signed - 2, years_signed - 1]

        # Restricted to seasons at or before prior_year -- neither
        # fallback below should ever be able to reach into a season that
        # happened after this specific contract was signed, which would
        # leak future performance into a contract that already happened.
        player_history = season_stats[
            (season_stats["mlbam_id"] == mlbam_id) & (season_stats["season"] <= prior_year)
        ]

        # A pitcher with zero MLB seasons on record at all before this
        # contract (e.g. a player signing straight out of a foreign
        # league, like Yoshinobu Yamamoto's real MLB debut contract) has
        # nothing for either block to work with, and neither fallback
        # above is designed to invent data out of nothing -- these
        # contracts are dropped from the dataset entirely rather than
        # included with every stat blank.
        if player_history.empty:
            no_mlb_experience.append((contract["Player"], years_signed))
            continue

        # -- Year prior to free agency: single season, raw values --
        # prior_row can never be None here -- player_history is
        # guaranteed non-empty by the check above, so find_year_prior_row
        # always has at least a fallback season to return.
        prior_row, used_fallback = find_year_prior_row(player_history, prior_year, COMPLETENESS_CHECK_STATS)
        if used_fallback:
            year_prior_fallback_used.append((contract["Player"], years_signed, int(prior_row["season"])))
        prior_values = {f"{col} (Year Prior)": prior_row[col] for col in PRIOR_YEAR_STATS}

        # Arm Angle, Stuff+, Location+, and Fastest Pitch Velocity weren't
        # part of the completeness check above, so the chosen row can
        # still be missing any of them (Arm Angle: not tracked before
        # ~2020; Stuff+/Location+/Fastest Pitch Velocity: simply not
        # covered by FanGraphs/the Velocity export for that specific
        # player-season, an outer-join gap). Rather than leave any of
        # them blank, each is backfilled from the closest season (at or
        # before this contract's year-prior season) where the player
        # actually has a recorded value -- all four are relatively
        # stable, mechanically-driven traits, so the nearest real
        # measurement is a reasonable stand-in for a season it wasn't
        # available in.
        for stat in STATS_WITH_CARRY_FORWARD:
            if pd.isna(prior_values[f"{stat} (Year Prior)"]):
                stat_history = player_history[player_history[stat].notna()].sort_values("season", ascending=False)
                if not stat_history.empty:
                    source_row = stat_history.iloc[0]
                    prior_values[f"{stat} (Year Prior)"] = source_row[stat]
                    carry_forward_used.append((contract["Player"], years_signed, stat, source_row[stat], int(source_row["season"])))

        # If the season actually used for this block is 2020 (whether
        # that's the contract's literal year-prior season or a fallback
        # season), scale IP up to what a full 162-game season's worth
        # would have looked like at that pace -- see the SEASON_2020_GAMES
        # comment at the top of this file for why only IP needs this and
        # not the rate stats.
        if prior_row["season"] == 2020 and pd.notna(prior_values["IP (Year Prior)"]):
            raw_2020_ip = prior_values["IP (Year Prior)"]
            prior_values["IP (Year Prior)"] = raw_2020_ip * FULL_SEASON_GAMES / SEASON_2020_GAMES
            ip_pacing_applied.append((contract["Player"], years_signed, raw_2020_ip, prior_values["IP (Year Prior)"]))

        # Even after every fallback and carry-forward attempt above, a
        # stat can still end up genuinely unavailable -- e.g. Noah
        # Syndergaard's 2022 contract, where FanGraphs simply never
        # covered him with Stuff+/Location+ in any season on record
        # before that signing. There's no real data left to try, so
        # rather than include a partially-blank row, this contract is
        # dropped from the dataset entirely, the same way a player with
        # zero MLB history at all is dropped above.
        if any(pd.isna(v) for v in prior_values.values()):
            removed_incomplete_data.append((contract["Player"], years_signed))
            continue

        # -- 3-year window: IP-weighted average --
        window_rows, fallback_reason = find_three_year_window_rows(player_history, window_years)
        if fallback_reason:
            three_yr_fallback_used.append((contract["Player"], years_signed, fallback_reason, len(window_rows)))
        three_yr_values = weighted_average(window_rows, THREE_YEAR_STATS, "IP")
        three_yr_values = {f"{col} (3yr Avg)": val for col, val in three_yr_values.items()}
        three_yr_ip_total = {"IP (3yr Total)": window_rows["IP"].sum() if not window_rows.empty else None}

        output_rows.append({
            "Baseball Savant ID": contract["Baseball Savant ID"],
            "FanGraphs ID": contract["FanGraphs ID"],
            "Position": contract["Position"],
            "Player": contract["Player"],
            # Included for the same reason as hitting.csv -- without it,
            # a pitcher with more than one contract in this dataset would
            # produce two indistinguishable rows.
            "Years Signed": years_signed,
            **prior_values,
            **three_yr_ip_total,
            **three_yr_values,
        })

    pitching = pd.DataFrame(output_rows)

    if no_mlb_experience:
        print(f"REMOVED: {len(no_mlb_experience)} contracts dropped -- zero MLB seasons on record before signing:")
        for player, year in no_mlb_experience:
            print(f"  {player}, {year}")

    if removed_incomplete_data:
        print(f"REMOVED: {len(removed_incomplete_data)} contracts dropped -- some stat had no real data anywhere in their history, even after fallbacks:")
        for player, year in removed_incomplete_data:
            print(f"  {player}, {year}")

    # Not warnings -- these are the fallback rules working as intended,
    # just surfaced for transparency so it's visible how often each one
    # actually kicked in.
    if year_prior_fallback_used:
        print(f"\nNOTE: {len(year_prior_fallback_used)} contracts used a fallback year-prior season (their literal year-prior season was missing):")
        for player, year, fallback_season in year_prior_fallback_used:
            print(f"  {player}, {year} -- used {fallback_season} season instead")

    if three_yr_fallback_used:
        print(f"\nNOTE: {len(three_yr_fallback_used)} contracts used a fallback for their 3-year average:")
        for player, year, reason, count in three_yr_fallback_used:
            print(f"  {player}, {year} -- used {reason}, {count} season(s)")

    pitching.to_csv(OUTPUT_PATH, index=False)
    print(f"\nWrote {len(pitching)} rows to {OUTPUT_PATH}")
    print("Columns:", pitching.columns.tolist())

    log_manipulations(
        carry_forward_used, year_prior_fallback_used, three_yr_fallback_used,
        ip_pacing_applied, no_mlb_experience, removed_incomplete_data,
    )


def log_manipulations(carry_forward_used, year_prior_fallback_used, three_yr_fallback_used,
                       ip_pacing_applied, no_mlb_experience, removed_incomplete_data):
    """Builds this script's half of docs/data-manipulation-log.md and
    writes it via write_section() (see scripts/data_manipulation_log.py).
    """
    content = f"""## Carried-Forward Stats (Arm Angle, Stuff+, Location+, Fastest Pitch Velocity)

Every case where one of these 4 stats was missing for the season
actually used as "year prior" (Arm Angle: not tracked by Baseball Savant
before ~2020; Stuff+/Location+: FanGraphs occasionally has no row at all
for a specific player-season; Fastest Pitch Velocity: same kind of
export gap), so the player's own most recent real recorded value for
that one stat was carried forward instead.

{markdown_table(["Player", "Years Signed", "Stat", "Value Used in Model", "Source Year"], carry_forward_used)}

## Year-Prior Fallback (Injured / Gap Seasons)

Pitchers whose literal year-prior season was missing or incomplete (most
commonly an injury that cost them their whole platform season), so a
different, earlier season stands in as "year prior" for every stat in
that block except the 4 carried-forward stats above.

{markdown_table(["Player", "Years Signed", "Season Used Instead of Literal Year Prior"], year_prior_fallback_used)}

## 3-Year Window Fallback

Pitchers whose literal 3-year window (the 3 seasons immediately before
their year-prior season) was missing a season, so their 3 most recent
actual seasons -- or their whole career, if they have fewer than 3 total
MLB seasons -- stand in for the 3-year average instead.

{markdown_table(["Player", "Years Signed", "Reason", "Seasons Used"], three_yr_fallback_used)}

## 2020 Game-Pacing Applied to IP

2020 was a 60-game season, not the normal 162 -- whenever the year-prior
block ended up using the 2020 season, that pitcher's raw IP is scaled up
to what it would have been at that same pace over a full 162-game
season (see SEASON_2020_GAMES/FULL_SEASON_GAMES in build_pitching_csv.py).

{markdown_table(["Player", "Years Signed", "Raw 2020 IP", "Paced IP (Year Prior)"], ip_pacing_applied)}

## Contracts Removed From Dataset

**No MLB experience before signing** -- zero MLB seasons on record at
all before the contract, so there was nothing for any fallback above to
work with (e.g. a player signing straight out of a foreign league):

{markdown_table(["Player", "Years Signed"], no_mlb_experience)}

**Irreducible missing data** -- even after every fallback and carry-
forward above, some stat still had no real data anywhere in the
player's history before this contract (e.g. Noah Syndergaard's 2022
contract, where FanGraphs never covered him with Stuff+/Location+ in any
season on record before that signing):

{markdown_table(["Player", "Years Signed"], removed_incomplete_data)}"""

    write_section("PITCHING", content)
    print(f"\nWrote pitching.csv's section of docs/data-manipulation-log.md")


if __name__ == "__main__":
    main()
