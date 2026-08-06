"""Data loading and feature engineering for the "engineered features"
Elastic Net model -- a second, separate baseline built on Jake's own
hand-specified feature list (biographical terms, interaction terms, and a
fixed-recency-weighted 3-year average), rather than the correlation-
clustering-pruned feature set scripts/elastic_net_lib.py's original
baseline uses. That original file's two-stage CV/tuning/evaluation
machinery is reused UNCHANGED by scripts/build_engineered_features_baseline.py
-- none of it cares what's inside the feature matrix, so only the feature
ASSEMBLY needed to be new. See elastic_net_lib.py's module docstring for
definitions of the general statistics/ML terms used here.

Everything below builds one of three kinds of new column, on top of what
elastic_net_lib.load_group_data() already provides (Age, Length, Value,
Position, Years Signed, and every hitting.csv/pitching.csv "(Year Prior)"/
"(3yr Avg)" column):

1. **fWAR-based columns** -- fWAR (Year Prior), Peak WAR (Last 3 Years),
   and fWAR (Weighted 3yr) -- from two new files Jake exported,
   Data Collection/Hitters fWar 2019-2025.csv and
   Data Collection/Pitcher fWAR 2019-2025.csv. fWAR (total Wins Above
   Replacement, FanGraphs' version) was deliberately left OUT of the
   original baseline's candidate list (2026-07-16) as a fully-blended
   summary stat -- Jake wants it included here instead.

2. **The new "Weighted Stats" 3-year average** -- fWAR, and (per group)
   wRC+/DRS/PA or IP/xFIP/K%-BB%. This is NOT the same calculation as the
   3yr Avg columns already in hitting.csv/pitching.csv: those are
   weighted by playing time (PA or IP), matching how much each season
   should count based on how much baseball was actually played. This one
   uses a FIXED recency schedule instead, regardless of playing time --
   0.6 for the year-prior season, 0.3 for the season before that, 0.1 for
   the season before that (Jake's exact instruction). If one of those 3
   literal seasons has no data at all, it's dropped and the remaining
   weights are renormalized to sum back to 1 (e.g. only 2 of the 3
   seasons exist -> 0.6/0.9 and 0.3/0.9), rather than substituting a
   different season the way the rest of this project's "prefer complete
   season" fallback does -- Jake's explicit choice for this feature set.

3. **Interaction ("Multiplied Stats") terms** -- one raw feature
   multiplied by another (e.g. Age x fWAR), or a raw feature multiplied
   by each one-hot Position dummy column in turn (e.g. Age x Position_SS,
   Age x Position_C, ...), since "Position" itself isn't a single number
   to multiply by. Built from RAW (not yet standardized) values -- the
   whole final feature matrix gets standardized together, once, in the
   driver script, the same way every other continuous feature is.

Change in PA / Change in IP -- (Year-Prior value) minus (this new
weighted 3-year average) -- per Jake's answer when asked what "change"
should mean here (not a plain year-over-year difference).
"""

import numpy as np
import pandas as pd

import elastic_net_lib as lib
from build_hitting_csv import most_recent_defense_value

FWAR_HITTERS_PATH = "Data Collection/Hitters fWar 2019-2025.csv"
FWAR_PITCHERS_PATH = "Data Collection/Pitcher fWAR 2019-2025.csv"
FANGRAPHS_HITTERS_TEMPLATE = "Data Collection/Hitters {year}.csv"
FANGRAPHS_PITCHERS_TEMPLATE = "Data Collection/Pitchers {year}.csv"
DRS_FRV_PATH = "Data Collection/2019-2025 DRS and FRV.csv"
SAVANT_PITCHING_PATH = "Data Collection/Baseball Savant Pitching 2019-2025.csv"
YEARS = range(2019, 2026)

# The single-season "Year Prior" stats reused directly from
# hitting.csv/pitching.csv for this model, per Jake's feature list --
# NOT every stat those files have, just these specific ones. None of the
# OLD (playing-time-weighted) "3yr Avg" columns are used here at all --
# this model either uses the single Year-Prior season, or the NEW
# fixed-recency weighted average defined below, never both for the same
# stat.
HITTER_YEAR_PRIOR_STATS = ["wRC+", "xwOBA", "DRS", "BsR", "K%", "BB%", "Barrel%", "PA"]
PITCHER_YEAR_PRIOR_STATS = ["Stuff+", "xFIP", "K%-BB%", "CSW%", "Fastest Pitch Velocity", "IP"]

# Which stats get the new fixed-recency weighted 3-year average, per
# group (in addition to fWAR, which gets it for both groups).
HITTER_WEIGHTED_STATS = ["wRC+", "DRS", "PA"]
PITCHER_WEIGHTED_STATS = ["IP", "xFIP", "K%-BB%"]

# Recency weights for the new weighted-3-year average -- key is "how many
# years before the contract's year-prior season" (1 = the year-prior
# season itself, 2 = the season before that, 3 = the season before that).
RECENCY_WEIGHTS = {1: 0.6, 2: 0.3, 3: 0.1}


def load_fwar_table(group):
    """Loads one group's fWAR file into the same (mlbam_id, season, ...)
    shape every other per-season table in this project uses.
    """
    path = FWAR_HITTERS_PATH if group == "hitters" else FWAR_PITCHERS_PATH
    fwar = pd.read_csv(path)
    fwar = fwar.rename(columns={"MLBAMID": "mlbam_id", "Season": "season", "WAR": "fWAR"})
    return fwar[["mlbam_id", "season", "fWAR"]]


def load_hitter_weighted_source():
    """Per-season wRC+ and PA, reloaded directly from the same FanGraphs
    Hitters <year>.csv files build_hitting_csv.py already uses. Reloaded
    here (rather than reusing hitting.csv) because the new weighted-3yr
    calculation needs each individual season's own value -- hitting.csv
    only has the already-blended playing-time-weighted average, not the
    individual seasons that went into it.
    """
    parts = []
    for year in YEARS:
        season_df = pd.read_csv(FANGRAPHS_HITTERS_TEMPLATE.format(year=year), skiprows=1)
        season_df = season_df.rename(columns={"MLBAMID": "mlbam_id", "Season": "season"})
        parts.append(season_df[["mlbam_id", "season", "PA", "wRC+"]])
    return pd.concat(parts, ignore_index=True)


def load_hitter_drs_source():
    """Per-season, per-position DRS -- the same source file hitting.csv's
    defensive carry-forward uses, but looked up here directly for the
    exact (player, season, contract position) combination, with no
    carry-forward: if that exact combination isn't in the file, this
    season simply doesn't contribute to the weighted average (see
    weighted_recency_average's renormalization) -- a deliberately simpler
    rule than hitting.csv's own carry-forward logic, per Jake's choice.
    """
    defense = pd.read_csv(DRS_FRV_PATH)
    defense = defense.rename(columns={"MLBAMID": "mlbam_id", "Season": "season"})
    return defense[["mlbam_id", "season", "Pos", "DRS"]]


def load_pitcher_weighted_source():
    """Per-season IP, xFIP (FanGraphs) and K%-BB% (computed from Baseball
    Savant's K%/BB%) -- same underlying files build_pitching_csv.py uses,
    reloaded here for the same reason as load_hitter_weighted_source.
    """
    fangraphs_parts = []
    for year in YEARS:
        season_df = pd.read_csv(FANGRAPHS_PITCHERS_TEMPLATE.format(year=year), skiprows=1)
        season_df = season_df.rename(columns={"MLBAMID": "mlbam_id", "Season": "season"})
        fangraphs_parts.append(season_df[["mlbam_id", "season", "IP", "xFIP"]])
    fangraphs = pd.concat(fangraphs_parts, ignore_index=True)

    savant = pd.read_csv(SAVANT_PITCHING_PATH)
    savant = savant.rename(columns={"player_id": "mlbam_id", "year": "season", "k_percent": "K%", "bb_percent": "BB%"})
    savant["K%-BB%"] = savant["K%"] - savant["BB%"]
    savant = savant[["mlbam_id", "season", "K%-BB%"]]

    return pd.merge(fangraphs, savant, on=["mlbam_id", "season"], how="outer")


def weighted_recency_average(source_df, mlbam_id, years_signed, value_column, position=None):
    """The core of the new "Weighted Stats" feature: a fixed-recency
    (NOT playing-time-weighted) average across the 3 seasons before a
    contract's year-prior season, using RECENCY_WEIGHTS. Returns None if
    none of the 3 seasons have any data at all for this player (and
    position, if one is given -- used for DRS, which is position-
    specific).
    """
    rows = source_df[source_df["mlbam_id"] == mlbam_id]
    if position is not None:
        rows = rows[rows["Pos"] == position]

    weighted_sum = 0.0
    weight_total = 0.0
    for offset, weight in RECENCY_WEIGHTS.items():
        target_season = years_signed - offset
        match = rows[(rows["season"] == target_season) & (rows[value_column].notna())]
        if not match.empty:
            weighted_sum += weight * match.iloc[0][value_column]
            weight_total += weight

    if weight_total == 0:
        return None
    return weighted_sum / weight_total


def peak_value(source_df, mlbam_id, years_signed, value_column):
    """"Single season peak WAR last 3 years": the LARGEST single-season
    value among whichever of the 3 target seasons actually have data --
    a max, not an average, so one standout platform season shows up
    directly instead of being smoothed into a blend with quieter years.
    """
    rows = source_df[source_df["mlbam_id"] == mlbam_id]
    target_seasons = [years_signed - offset for offset in RECENCY_WEIGHTS]
    candidates = rows[rows["season"].isin(target_seasons) & rows[value_column].notna()]
    if candidates.empty:
        return None
    return candidates[value_column].max()


def add_fwar_features(df, fwar_table):
    """Adds fWAR (Year Prior), Peak WAR (Last 3 Years), and fWAR
    (Weighted 3yr) to df (train or test, either works -- called on both).
    Returns the same DataFrame with the 3 new columns added.
    """
    df = df.copy()
    year_prior_values, peak_values, weighted_values = [], [], []
    for _, row in df.iterrows():
        mlbam_id, years_signed = row["Baseball Savant ID"], row["Years Signed"]
        prior_year = years_signed - 1
        exact_match = fwar_table[
            (fwar_table["mlbam_id"] == mlbam_id) & (fwar_table["season"] == prior_year) & (fwar_table["fWAR"].notna())
        ]
        year_prior_values.append(exact_match.iloc[0]["fWAR"] if not exact_match.empty else np.nan)
        peak_values.append(peak_value(fwar_table, mlbam_id, years_signed, "fWAR"))
        weighted_values.append(weighted_recency_average(fwar_table, mlbam_id, years_signed, "fWAR"))

    df["fWAR (Year Prior)"] = year_prior_values
    df["Peak WAR (Last 3 Years)"] = peak_values
    df["fWAR (Weighted 3yr)"] = weighted_values
    return df


def add_weighted_stats_hitters(df, weighted_source, drs_source):
    """Adds wRC+ (Weighted 3yr), DRS (Weighted 3yr), PA (Weighted 3yr),
    and Change in PA (Year-Prior PA minus the new weighted PA) for
    hitters.

    DRS needs one extra wrinkle DH: DH never appears as a fielding
    position, so weighted_recency_average's position-matched lookup
    comes back completely empty for a DH player at ALL 3 of the "last 3
    years" -- not an occasional missing season, but a guaranteed,
    structural gap every single time. Plain renormalization has nothing
    to renormalize over in that case (weight_total stays 0), so DH
    players would otherwise end up with a permanently blank DRS
    (Weighted 3yr) and get dropped from this model entirely. Rather than
    lose every DH, this falls back to the SAME carry-forward rule
    build_hitting_csv.py already uses for exactly this situation (the
    player's own most recent real DRS at any position) whenever the
    weighted lookup comes back empty -- every other, non-structural
    missing-season gap still uses plain renormalization, unaffected.
    """
    df = df.copy()
    weighted_wrc, weighted_pa, weighted_drs = [], [], []
    for _, row in df.iterrows():
        mlbam_id, years_signed, position = row["Baseball Savant ID"], row["Years Signed"], row["Position"]
        weighted_wrc.append(weighted_recency_average(weighted_source, mlbam_id, years_signed, "wRC+"))
        weighted_pa.append(weighted_recency_average(weighted_source, mlbam_id, years_signed, "PA"))

        drs_value = weighted_recency_average(drs_source, mlbam_id, years_signed, "DRS", position=position)
        if drs_value is None:
            player_defense = drs_source[drs_source["mlbam_id"] == mlbam_id]
            drs_value, _ = most_recent_defense_value(player_defense, position, years_signed - 1, "DRS")
        weighted_drs.append(drs_value)

    df["wRC+ (Weighted 3yr)"] = weighted_wrc
    df["PA (Weighted 3yr)"] = weighted_pa
    df["DRS (Weighted 3yr)"] = weighted_drs
    df["Change in PA"] = df["PA (Year Prior)"] - df["PA (Weighted 3yr)"]
    return df


def add_weighted_stats_pitchers(df, weighted_source):
    """Adds IP (Weighted 3yr), xFIP (Weighted 3yr), K%-BB% (Weighted
    3yr), and Change in IP (Year-Prior IP minus the new weighted IP) for
    pitchers.
    """
    df = df.copy()
    weighted_ip, weighted_xfip, weighted_kbb = [], [], []
    for _, row in df.iterrows():
        mlbam_id, years_signed = row["Baseball Savant ID"], row["Years Signed"]
        weighted_ip.append(weighted_recency_average(weighted_source, mlbam_id, years_signed, "IP"))
        weighted_xfip.append(weighted_recency_average(weighted_source, mlbam_id, years_signed, "xFIP"))
        weighted_kbb.append(weighted_recency_average(weighted_source, mlbam_id, years_signed, "K%-BB%"))

    df["IP (Weighted 3yr)"] = weighted_ip
    df["xFIP (Weighted 3yr)"] = weighted_xfip
    df["K%-BB% (Weighted 3yr)"] = weighted_kbb
    df["Change in IP"] = df["IP (Year Prior)"] - df["IP (Weighted 3yr)"]
    return df


def add_interaction_terms(group, df, position_dummy_cols):
    """Every "Multiplied Stats" interaction from Jake's spec, built from
    RAW (not yet standardized) values. A Position interaction produces
    ONE column per position dummy (e.g. "Age x Position_C", "Age x
    Position_SS", ...) rather than a single column, since Position isn't
    a single number to multiply by -- it's already been one-hot encoded
    into several 0/1 columns by elastic_net_lib.load_group_data.

    Returns (df, interaction_column_names) -- the same df with every new
    interaction column added, plus the list of exactly those new column
    names (so the driver script knows what to include as a feature
    without needing to also re-derive Age/wRC+/etc.'s own column names).
    """
    df = df.copy()
    interaction_cols = []

    df["Age x fWAR"] = df[lib.AGE_COL] * df["fWAR (Year Prior)"]
    interaction_cols.append("Age x fWAR")

    for position_col in position_dummy_cols:
        age_interaction = f"Age x {position_col}"
        df[age_interaction] = df[lib.AGE_COL] * df[position_col]
        interaction_cols.append(age_interaction)

        fwar_interaction = f"{position_col} x fWAR"
        df[fwar_interaction] = df[position_col] * df["fWAR (Year Prior)"]
        interaction_cols.append(fwar_interaction)

    if group == "hitters":
        df["Age x wRC+"] = df[lib.AGE_COL] * df["wRC+ (Year Prior)"]
        interaction_cols.append("Age x wRC+")
        for position_col in position_dummy_cols:
            drs_interaction = f"{position_col} x DRS"
            df[drs_interaction] = df[position_col] * df["DRS (Year Prior)"]
            interaction_cols.append(drs_interaction)
    else:
        df["Age x Fastest Pitch Velocity"] = df[lib.AGE_COL] * df["Fastest Pitch Velocity (Year Prior)"]
        interaction_cols.append("Age x Fastest Pitch Velocity")
        df["Age x xFIP"] = df[lib.AGE_COL] * df["xFIP (Year Prior)"]
        interaction_cols.append("Age x xFIP")

    return df, interaction_cols


def build_engineered_dataset(group):
    """Top-level entry point the driver script calls: reuses
    elastic_net_lib.load_group_data() for the base assembly (Age, Length,
    Value, Position dummies, Years Signed, and every hitting.csv/
    pitching.csv stat column), then layers every new engineered column
    from this file on top of both train_df and test_df.

    Returns (train_df, test_df, feature_columns, position_dummy_cols) --
    feature_columns is the full, final list of every non-Position numeric
    feature this model uses (Year-Prior stats + Age/Age^2 + fWAR columns
    + weighted-3yr columns + Change-in-X + every interaction term).
    Position dummy columns are kept separate, same convention as
    elastic_net_lib, since they don't get standardized the same way.
    """
    base = lib.load_group_data(group)
    train_df, test_df = base["train_df"], base["test_df"]
    position_dummy_cols = base["position_dummy_cols"]

    fwar_table = load_fwar_table(group)
    train_df = add_fwar_features(train_df, fwar_table)
    test_df = add_fwar_features(test_df, fwar_table)

    if group == "hitters":
        weighted_source = load_hitter_weighted_source()
        drs_source = load_hitter_drs_source()
        train_df = add_weighted_stats_hitters(train_df, weighted_source, drs_source)
        test_df = add_weighted_stats_hitters(test_df, weighted_source, drs_source)
        year_prior_stats = HITTER_YEAR_PRIOR_STATS
        weighted_stats = HITTER_WEIGHTED_STATS
        change_col = "Change in PA"
    else:
        weighted_source = load_pitcher_weighted_source()
        train_df = add_weighted_stats_pitchers(train_df, weighted_source)
        test_df = add_weighted_stats_pitchers(test_df, weighted_source)
        year_prior_stats = PITCHER_YEAR_PRIOR_STATS
        weighted_stats = PITCHER_WEIGHTED_STATS
        change_col = "Change in IP"

    train_df["Age Squared"] = train_df[lib.AGE_COL] ** 2
    test_df["Age Squared"] = test_df[lib.AGE_COL] ** 2

    train_df, interaction_cols = add_interaction_terms(group, train_df, position_dummy_cols)
    test_df, _ = add_interaction_terms(group, test_df, position_dummy_cols)

    feature_columns = (
        [lib.AGE_COL, "Age Squared"]
        + [f"{stat} (Year Prior)" for stat in year_prior_stats]
        + ["fWAR (Year Prior)", "Peak WAR (Last 3 Years)", "fWAR (Weighted 3yr)"]
        + [f"{stat} (Weighted 3yr)" for stat in weighted_stats]
        + [change_col]
        + interaction_cols
    )

    return train_df, test_df, feature_columns, position_dummy_cols
