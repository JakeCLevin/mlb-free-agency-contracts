"""Shared functions for the Elastic Net baseline model (Jake's spec, given
2026-07-30 -- full text recovered from the raw session transcript after
context compaction dropped it from working memory, see docs/decision-log.md).
scripts/build_elastic_net_baseline.py imports everything in this file and
calls it once for hitters, once for pitchers.

This docstring defines the statistics/ML terms used throughout, in plain
language, the first time each shows up in this file's comments -- per
Jake's project rules, since he needs to understand every line of this for
his write-up, not just see it work.

- **Regression**: a model that predicts a number (here: contract length in
  years, or contract value in dollars) from other numbers (a player's
  stats, age, etc.).
- **Feature**: one input column the model is allowed to use to make its
  prediction (e.g. a player's Barrel% is a feature).
- **Elastic Net**: a linear regression that also "regularizes" -- it
  penalizes the model for using large coefficients, which keeps it from
  overfitting to noise in a small dataset and handles features that are
  highly correlated with each other (see "multicollinearity" below) far
  better than plain linear regression does. It has two tuning knobs:
  `alpha` (how much penalty to apply overall) and `l1_ratio` (the mix
  between two flavors of penalty -- one that can shrink a coefficient
  exactly to zero, one that just shrinks it smaller).
- **Standardizing**: rescaling every feature to have a mean of 0 and a
  standard deviation of 1, before fitting. Elastic Net's penalty compares
  coefficients directly against each other, so if one feature were
  measured in the hundreds (e.g. wRC+) and another in tiny decimals (e.g.
  Whiff%), the penalty would unfairly hit them differently just because
  of their units, not because of how useful they actually are.
- **Multicollinearity**: when two or more features carry mostly the same
  information (e.g. a stat's "last year" value and its "3-year average"
  version). This confuses plain linear regression -- it can't tell which
  of two near-identical features "deserves credit" for the prediction, so
  their individual coefficients become unstable and hard to trust.
- **Cross-validation (CV) / fold**: a way of testing how well a model
  generalizes to data it hasn't seen, without touching the true holdout
  set at all. You carve the training data into pieces ("folds") -- fit on
  some of it, check performance on the rest, repeat. This project uses a
  specific, non-random scheme (see CV_FOLDS_BY_YEAR below).
- **Out-of-fold**: a prediction for a row made by a model that did NOT
  see that row during its own fitting -- the only way to honestly check
  whether a model generalizes, rather than just memorized.
- **Leakage**: any way information from data the model "shouldn't know
  yet" sneaks into training or evaluation, making performance look better
  than it would in reality. The two-stage structure here (Stage 1's
  predicted Length feeds Stage 2) is a classic place leakage can hide if
  you're not careful -- see build_elastic_net_baseline.py's comments on
  the CV loop for exactly how this is avoided.
- **Residual**: the leftover error for one row -- actual value minus
  predicted value.
- **R-squared (R2)**: the fraction (0 to 1) of the target's variation
  that the model's predictions explain. Higher is better; 1.0 would be a
  perfect fit.
- **RMSE / MAE**: two ways of summarizing how far off predictions are, on
  average, in the target's own units (years, or dollars). RMSE penalizes
  big misses more heavily than MAE does, because it squares each error
  before averaging.
- **VIF (Variance Inflation Factor)**: a number computed per feature that
  flags multicollinearity directly -- roughly, "how much of this
  feature's information could already be predicted from the other
  features in the model." A VIF above ~10 is a common rule-of-thumb red
  flag.
- **Cook's distance**: a per-row number that flags "influential" data
  points -- rows that, if removed, would noticeably change the fitted
  model. Useful for spotting a single unusual contract quietly dragging
  the whole fit around.
- **log-transform / Duan's smearing**: contract dollar values are
  "right-skewed" (a few huge deals stretch the distribution out), which
  regression handles better after taking the natural log of the target.
  But naively undoing that (`exp(predicted log-value)`) systematically
  UNDERSTATES the true average dollar value (a mathematical fact called
  Jensen's inequality) -- Duan's smearing estimator is a correction
  factor (computed from the model's own training residuals) that fixes
  this bias when converting log-dollar predictions back into real dollars.
"""

import os

import matplotlib
matplotlib.use("Agg")  # headless plotting -- this script has no GUI, so it just saves image files instead of trying to pop open a window.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as hierarchy
import scipy.spatial.distance as ssd
import scipy.stats as stats
import seaborn as sns
import statsmodels.api as sm
from sklearn.linear_model import ElasticNet, ElasticNetCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor

CONTRACTS_PATH = "Data Collection/contracts.csv"
HITTING_PATH = "Data Collection/hitting.csv"
PITCHING_PATH = "Data Collection/pitching.csv"
OUTPUT_ROOT = "Model Output/elastic_net_baseline"

# Jake's spec: train on every contract from the 2022-2025 free agency
# classes, and hold out the entire 2026 class as the one and only true
# test set -- never touched until final evaluation, never used to choose
# features or hyperparameters.
TRAIN_YEARS = [2022, 2023, 2024, 2025]
TEST_YEAR = 2026

# The rolling-origin (a.k.a. "forward-chaining") CV scheme, redesigned
# 2026-07-30 from 3 folds down to 2 after the original 3-fold version left
# a very thin first fold (single-season training data). Each fold trains
# on whichever seasons come BEFORE its validation season -- never mixes in
# a season that happens after the one being validated, since that would
# let the model "see the future" relative to what it's being tested on.
#
# Tried restoring the 3rd (thin, single-season) fold again in 2026-08 to
# see if more folds would stabilize hyperparameter tuning -- instead it
# made the Stage 2 raw-vs-log transform choice noisier (that selection
# uses plain CV-minimum, not the one-SE rule) and flipped both groups from
# log to raw, which made Value R^2 worse for both groups and Length worse
# for hitters. Reverted back to 2 folds; see docs/decision-log.md and
# memory for the full comparison.
CV_FOLDS_BY_YEAR = [
    {"train": [2022, 2023], "validate": [2024]},
    {"train": [2022, 2023, 2024], "validate": [2025]},
]

# Contract values run into the hundreds of millions of dollars.
# ElasticNet's solver (coordinate descent) works by repeatedly nudging
# coefficients based on the size of the error it's currently making --
# when the target itself is in the 1e8 range, those internal numbers get
# so large that the solver's default stopping tolerance (calibrated for
# more ordinary-sized targets) essentially never triggers, and it burns
# through every iteration without properly converging. The fix used
# throughout this file whenever the RAW (non-logged) dollar target is
# fit directly: divide the target by this constant before fitting (so
# the model is fit in "millions of dollars," e.g. 45.0 instead of
# 45,000,000.0), then multiply predictions back by it before anything
# downstream ever sees or compares them -- purely a numerical
# convenience, never changes what the model actually predicts.
RAW_DOLLAR_SCALE = 1_000_000.0

# MLB's actual league-minimum SALARY (dollars per year), by contract
# signing year -- per Jake (2026-08-05). A real contract can never be
# worth less than this times however many years it runs; a team is never
# allowed to pay a player below the sport's own wage floor, no matter how
# little that player is actually worth on the field. Used by
# clip_predicted_value_to_minimum below to keep model predictions from
# implying a below-minimum-wage deal, which raw-dollar (non-log) Elastic
# Net has no mathematical safeguard against on its own.
LEAGUE_MINIMUM_SALARY_BY_YEAR = {
    2022: 700_000,
    2023: 720_000,
    2024: 740_000,
    2025: 760_000,
    2026: 780_000,
}

AGE_COL = "Age 7/1"
LENGTH_COL = "Years"
VALUE_COL = "Guarantee (2026 Value)"
PLAYER_COL = "Player"

# Hitter stat names that get BOTH a "Year Prior" and a "3yr Avg" column in
# hitting.csv -- exactly Jake's spec's hitter feature list, minus Age
# (which lives in contracts.csv, joined in separately below) and minus
# Position (a categorical, one-hot encoded separately, not part of the
# numeric correlation-pruning step).
HITTER_BOTH_WINDOW_METRICS = [
    "K%", "BB%", "xwOBA", "xwOBAcon", "Barrel%", "Out of Zone Swing%",
    "In Zone Contact%", "Whiff%", "GB%", "wRC+", "HR/FB%", "BsR", "DRS", "FRV",
]

# Pitcher stat names that get both windows.
PITCHER_BOTH_WINDOW_METRICS = [
    "xwOBA", "xwOBAcon", "Barrel%", "Out of Zone Swing%", "Whiff%",
    "First Strike%", "GB%", "K%-BB%", "xFIP", "SIERA", "CSW%",
]

# Pitcher stats the spec calls out as Year-Prior-only, no 3-year version
# was ever built for these (mechanical/pitch-mix traits that can shift
# season to season, so a multi-year blend isn't meaningful for them --
# see build_pitching_csv.py's module docstring for the full reasoning).
PITCHER_YEAR_PRIOR_ONLY_METRICS = [
    "Fastest Pitch Velocity", "Arm Angle", "Stuff+", "Location+",
]


def _both_window_columns(metrics):
    """Turns a list of bare stat names (e.g. "xwOBA") into the actual
    column names both windows use (e.g. "xwOBA (Year Prior)" and "xwOBA
    (3yr Avg)") -- a tiny helper so the metric lists above can stay
    readable instead of being written out twice each, once per suffix.
    """
    columns = []
    for metric in metrics:
        columns.append(f"{metric} (Year Prior)")
        columns.append(f"{metric} (3yr Avg)")
    return columns


def load_group_data(group):
    """Loads and assembles the modeling dataset for one position group
    ("hitters" or "pitchers"): joins in Age/Length/Value from
    contracts.csv, builds the full candidate numeric feature list, one-hot
    encodes Position, and splits into the 2022-2025 training set and the
    2026 holdout test set.

    Returns a dict with everything downstream code needs:
      - train_df, test_df: the two splits, each with every raw feature
        column, Age, Length, Value, Player, and Position dummy columns.
      - numeric_features: the full candidate list BEFORE pruning (every
        performance metric, both windows where they exist, plus Age).
      - position_dummy_cols: the one-hot Position/Role columns.
    """
    if group == "hitters":
        stats_path = HITTING_PATH
        numeric_features = [AGE_COL] + _both_window_columns(HITTER_BOTH_WINDOW_METRICS)
    elif group == "pitchers":
        stats_path = PITCHING_PATH
        numeric_features = (
            [AGE_COL]
            + _both_window_columns(PITCHER_BOTH_WINDOW_METRICS)
            + [f"{metric} (Year Prior)" for metric in PITCHER_YEAR_PRIOR_ONLY_METRICS]
        )
    else:
        raise ValueError(f"Unknown group '{group}' -- must be 'hitters' or 'pitchers'")

    contracts = pd.read_csv(CONTRACTS_PATH)
    stat_rows = pd.read_csv(stats_path)

    # hitting.csv/pitching.csv already carry their own Position column
    # (copied from contracts.csv when they were built), so only Age,
    # Length, and Value need to be pulled in here -- pulling in Position
    # again would just create a duplicate, conflicting column.
    contract_columns = contracts[["Baseball Savant ID", "Years Signed", AGE_COL, LENGTH_COL, VALUE_COL]]
    merged = stat_rows.merge(contract_columns, on=["Baseball Savant ID", "Years Signed"], how="left")

    # Every row in hitting.csv/pitching.csv came from exactly one
    # contracts.csv row in the first place (that's how those files were
    # built), so this join should never add or drop a row, and Age/
    # Length/Value should never come back blank. Checking this explicitly
    # rather than assuming it, since a silent join mismatch here would
    # quietly corrupt every model built on top of it.
    if len(merged) != len(stat_rows):
        raise AssertionError(f"{group}: join with contracts.csv changed row count ({len(stat_rows)} -> {len(merged)})")
    if merged[[AGE_COL, LENGTH_COL, VALUE_COL]].isna().any().any():
        raise AssertionError(f"{group}: join with contracts.csv produced blank Age/Length/Value")

    # Position (9 hitter positions, or SP/RP/CL for pitchers) is a
    # category, not a number -- one-hot encoding turns it into a set of
    # 0/1 columns, one per category, which is what a regression needs
    # (it can't use a text label like "SS" directly). drop_first=True
    # drops one category as the "reference" level -- keeping all of them
    # would make that column an exact sum of the others plus the
    # intercept, an unnecessary redundancy regression doesn't need.
    # astype(float) here matters more than it looks: pandas' get_dummies
    # returns True/False (bool dtype) columns by default. A DataFrame
    # that mixes bool columns with the float64 numeric features elsewhere
    # in this pipeline converts to a numpy "object" array instead of a
    # normal numeric one when something later calls .values on it (e.g.
    # statsmodels' OLS) -- and object arrays break plain numeric checks
    # like np.isfinite. Converting to 0.0/1.0 float here avoids that
    # entirely, and floats are what every model in this file expects.
    position_dummies = pd.get_dummies(merged["Position"], prefix="Position", drop_first=True).astype(float)
    position_dummy_cols = position_dummies.columns.tolist()
    merged = pd.concat([merged, position_dummies], axis=1)

    train_df = merged[merged["Years Signed"].isin(TRAIN_YEARS)].reset_index(drop=True)
    test_df = merged[merged["Years Signed"] == TEST_YEAR].reset_index(drop=True)

    return {
        "train_df": train_df,
        "test_df": test_df,
        "numeric_features": numeric_features,
        "position_dummy_cols": position_dummy_cols,
    }


def get_cv_fold_indices(train_df):
    """Turns CV_FOLDS_BY_YEAR (defined in terms of calendar years) into
    the (train_positions, validate_positions) index-array pairs that
    scikit-learn's CV machinery actually expects -- plain integer row
    positions within train_df, not year labels.
    """
    folds = []
    for fold in CV_FOLDS_BY_YEAR:
        train_positions = np.where(train_df["Years Signed"].isin(fold["train"]))[0]
        validate_positions = np.where(train_df["Years Signed"].isin(fold["validate"]))[0]
        folds.append((train_positions, validate_positions))
    return folds


def choose_correlation_method(train_numeric_df):
    """Decides Pearson vs. Spearman correlation for the redundancy-pruning
    step below, per Jake's spec ("Pearson (or Spearman, if distributions
    are skewed)"). Pearson measures straight-line correlation and is the
    standard choice, but it can be misleading for a heavily skewed
    feature (e.g. a few huge outlier values dominating the relationship).
    Spearman instead correlates each feature's RANK order, which is
    unaffected by skew but slightly less sensitive when data really is
    close to normal -- so this only switches to Spearman if skew turns
    out to be a real, widespread issue, not a hypothetical one.

    Threshold: if more than a quarter of the candidate features have
    |skew| > 1 (a common rule-of-thumb cutoff for "notably skewed"),
    use Spearman for the whole matrix; otherwise Pearson. Printed either
    way, per the spec's instruction to make this choice explicit rather
    than silent.
    """
    skew = train_numeric_df.skew()
    fraction_skewed = (skew.abs() > 1).mean()
    method = "spearman" if fraction_skewed > 0.25 else "pearson"
    print(f"  Correlation method chosen: {method} ({fraction_skewed:.0%} of candidate features have |skew| > 1)")
    return method, skew


def prune_correlated_features(train_numeric_df, length_train, value_train, out_dir, group_label, correlation_threshold=0.85):
    """The redundancy-pruning step from Jake's spec: cluster the
    candidate numeric features by how correlated they are with each
    other, and keep only one "representative" feature per cluster,
    rather than feeding a bunch of near-duplicate columns (e.g. a stat's
    Year-Prior and 3yr-Avg versions) into the model at once.

    Steps (all fit on the 2022-2025 training data ONLY, never the 2026
    holdout, per the spec):
      1. Correlation matrix across every candidate feature.
      2. Turn that into a "distance" (1 - |correlation|) -- two features
         that move together almost perfectly (|r| near 1) end up almost
         distance 0 apart; two unrelated features end up close to
         distance 1 apart.
      3. Hierarchical/agglomerative clustering on that distance --
         repeatedly groups the closest pair/cluster together, building a
         tree (a "dendrogram") of which features are similar to which.
         This is used INSTEAD of just dropping one feature from every
         pair above a threshold, because clustering correctly handles a
         "chain" of correlated features (A~B, B~C, but A and C aren't
         directly above threshold) that pairwise dropping handles
         inconsistently.
      4. "Cut" that tree at a distance of 1 - correlation_threshold
         (default 0.85, i.e. distance 0.15, per Jake's original spec) --
         every feature below that cut point in the same branch is
         treated as one cluster. Also reports what the cluster count
         would look like 0.05 above/below whichever threshold is
         actually used, as a lightweight sensitivity check (per the
         spec's "if time allows") -- not full separate models at each
         threshold, just how many clusters/features it would affect,
         noted here as that explicit simplification.
      5. From each cluster, keep exactly one feature: prefer whichever
         has fewer missing values (moot right now, since both hitting.csv
         and pitching.csv have zero NaNs -- kept anyway since it's a
         real tiebreak rule from the spec and costs nothing to check),
         then whichever correlates more strongly with the target.

    One assumption worth flagging explicitly (see the plan/decision log):
    the spec names TWO different tiebreak targets ("Length for Stage 1's
    pool, Value for Stage 2's pool") but also says the pruned set is
    SHARED between both stages -- those two statements only reconcile if
    the tiebreak considers both targets. This uses the AVERAGE of
    |correlation with Length| and |correlation with Value| as a single,
    shared tiebreak score, rather than picking one target arbitrarily.
    """
    os.makedirs(out_dir, exist_ok=True)

    method, skew = choose_correlation_method(train_numeric_df)
    corr = train_numeric_df.corr(method=method)

    # Force exact symmetry before squareform() -- corr should already be
    # symmetric mathematically, but tiny floating-point rounding can leave
    # corr[i][j] and corr[j][i] off by a sliver, which squareform() will
    # refuse to accept.
    corr_values = corr.values
    corr_values = (corr_values + corr_values.T) / 2
    distance = 1 - np.abs(corr_values)
    np.fill_diagonal(distance, 0)  # every feature is distance 0 from itself, by definition
    condensed_distance = ssd.squareform(distance, checks=False)

    linkage = hierarchy.linkage(condensed_distance, method="average")

    # Sensitivity check: how many clusters would exist at nearby cutoffs?
    # A cutoff of |r| = X corresponds to a clustering DISTANCE threshold
    # of 1 - X (see the distance definition above). Centered on whichever
    # threshold this call actually uses, +/- 0.05 -- for the original
    # baseline's default (0.85) this reproduces exactly [0.80, 0.85, 0.90],
    # the sensitivity check Jake's spec asked for; a caller using a
    # different primary threshold (see correlation_threshold below) still
    # gets a sensible band around ITS OWN cut point instead.
    sensitivity = {}
    for r_threshold in [correlation_threshold - 0.05, correlation_threshold, correlation_threshold + 0.05]:
        cluster_labels = hierarchy.fcluster(linkage, t=1 - r_threshold, criterion="distance")
        sensitivity[round(r_threshold, 2)] = len(set(cluster_labels))
    print(f"  Cluster-count sensitivity: {sensitivity} (feature count = {len(train_numeric_df.columns)})")

    # Primary cut -- |r| ~= 0.85 by default, per Jake's original spec.
    # correlation_threshold can be tightened for a different model (e.g.
    # the combined model uses a stricter cutoff to fight overfitting on
    # its larger, more redundant candidate pool) without changing this
    # function's default behavior for the original baseline that already
    # relies on it.
    cluster_labels = hierarchy.fcluster(linkage, t=1 - correlation_threshold, criterion="distance")
    feature_names = train_numeric_df.columns.tolist()

    missing_counts = train_numeric_df.isna().sum()
    corr_with_length = train_numeric_df.corrwith(length_train).abs()
    corr_with_value = train_numeric_df.corrwith(value_train).abs()
    tiebreak_score = (corr_with_length + corr_with_value) / 2

    kept_features = []
    report_rows = []
    for cluster_id in sorted(set(cluster_labels)):
        members = [feature_names[i] for i in range(len(feature_names)) if cluster_labels[i] == cluster_id]
        if len(members) == 1:
            chosen = members[0]
            reason = "only member of its cluster"
        else:
            # Sort by (fewest missing values, then highest shared
            # target-correlation), and take the top of that ordering.
            ranked = sorted(members, key=lambda f: (missing_counts[f], -tiebreak_score[f]))
            chosen = ranked[0]
            reason = (
                f"kept over {[m for m in members if m != chosen]} -- "
                f"tiebreak score (avg |corr w/ Length|, |corr w/ Value|) = {tiebreak_score[chosen]:.3f}"
            )
        kept_features.append(chosen)
        report_rows.append({"cluster_id": cluster_id, "cluster_members": members, "kept_feature": chosen, "reason": reason})

    report_df = pd.DataFrame(report_rows)
    report_df.to_csv(os.path.join(out_dir, "feature_pruning_report.csv"), index=False)

    # Correlation heatmap -- a visual version of the same matrix used
    # above, so Jake can eyeball which features cluster together.
    plt.figure(figsize=(max(8, len(feature_names) * 0.35), max(6, len(feature_names) * 0.3)))
    sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1, square=True)
    plt.title(f"{group_label}: candidate feature correlation ({method})")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "correlation_heatmap.png"), dpi=150)
    plt.close()

    # Dendrogram -- the actual clustering tree, with a horizontal line
    # marking where the cut actually happens.
    plt.figure(figsize=(max(8, len(feature_names) * 0.3), 6))
    hierarchy.dendrogram(linkage, labels=feature_names, leaf_rotation=90)
    plt.axhline(1 - correlation_threshold, color="red", linestyle="--", label=f"|r| = {correlation_threshold} cut")
    plt.title(f"{group_label}: feature redundancy clustering")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "dendrogram.png"), dpi=150)
    plt.close()

    print(f"  Pruned {len(feature_names)} candidate features down to {len(kept_features)}: {kept_features}")
    return kept_features, report_df, sensitivity


def compute_vif(design_df):
    """Variance Inflation Factor for every column in design_df (see the
    module docstring for what VIF means). statsmodels' VIF function needs
    an intercept column present in the design matrix to compute correctly
    -- a well-known quirk of the formula, not a preference -- so one is
    added here and excluded again from the returned report (an intercept
    doesn't have a meaningful VIF of its own).
    """
    # An empty design_df (zero columns) is a degenerate but real
    # possibility -- e.g. a post-selection refit called with zero
    # surviving features, if Elastic Net's penalty happened to shrink
    # every coefficient in a candidate model to zero. There's no VIF to
    # compute for nothing, so this returns a well-formed empty table
    # (still has a "VIF" column, just no rows) instead of crashing on a
    # DataFrame with no columns for sort_values() to sort by.
    if design_df.shape[1] == 0:
        return pd.DataFrame(columns=["feature", "VIF"])

    with_const = sm.add_constant(design_df, has_constant="add")
    vif_rows = []
    for i, column in enumerate(with_const.columns):
        if column == "const":
            continue
        vif_rows.append({"feature": column, "VIF": variance_inflation_factor(with_const.values, i)})
    return pd.DataFrame(vif_rows).sort_values("VIF", ascending=False).reset_index(drop=True)


def duan_smearing_factor(training_residuals):
    """Duan's smearing correction factor -- see the module docstring's
    "log-transform / Duan's smearing" entry for why this is needed at
    all. Computed once from a model's OWN training residuals (never
    validation or test residuals, which wouldn't be available in a real
    deployment anyway), then multiplied onto every exponentiated
    log-scale prediction to undo naive exponentiation's downward bias.
    """
    return float(np.mean(np.exp(training_residuals)))


def clip_predicted_value_to_minimum(predicted_dollars, predicted_length, years_signed):
    """A real contract's total dollar value can never be worth less than
    that signing year's league-minimum SALARY times however many years
    it runs -- see LEAGUE_MINIMUM_SALARY_BY_YEAR above. Raw-dollar
    (non-log) Elastic Net is an unconstrained straight line with no floor
    built in, and it has genuinely predicted implausible below-minimum
    (even negative) contract values for some of the cheapest reliever
    deals in this project's real output (found 2026-08 while reviewing
    predictions against actual 2026 signings).

    years_signed gives each row its OWN correct year's minimum (training
    rows span 2022-2025, holdout rows are all 2026) -- not a single flat
    number, since the minimum salary itself climbed every year. Uses
    max(predicted_length, 1.0) for the "however many years" part: every
    real contract is at least 1 year long, so even if Stage 1's
    continuous predicted Length dips below 1 for some player, the floor
    still reflects a real, full year's minimum salary rather than an
    even smaller, further-discounted fraction of one.

    Applied everywhere a dollar prediction is produced -- CV scoring, the
    official-model comparison, AND the final holdout predictions -- so
    this is one consistent guarantee, not something patched on only at
    the very last step. Applying it during CV scoring also means a
    transform/candidate that needs this floor will show worse CV accuracy
    because of it (predicting the bare minimum for a player who actually
    got millions is still a large, real error), so raw-dollar Elastic Net
    is automatically penalized for this failure mode during selection,
    without needing a separate explicit rule to detect and reject it.
    """
    minimum_per_row = np.array([LEAGUE_MINIMUM_SALARY_BY_YEAR[year] for year in years_signed])
    floor = minimum_per_row * np.maximum(np.asarray(predicted_length), 1.0)
    return np.maximum(np.asarray(predicted_dollars), floor)


def _fit_stage1_fold(X_base, length, train_idx, val_idx, alpha, l1_ratio):
    """Fits Stage 1 (Length) using ONLY one CV fold's training rows, then
    predicts Length for both that fold's own training rows (in-sample --
    used to build Stage 2's training input within this fold) and that
    fold's validation rows (out-of-fold -- the honest, unseen predictions
    Stage 2 is actually scored against). See
    build_elastic_net_baseline.py's comments for the full explanation of
    why the in-sample half of this is fine and not a leakage shortcut.
    """
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=50_000, random_state=42)
    model.fit(X_base.iloc[train_idx], length.iloc[train_idx])
    predicted_train = model.predict(X_base.iloc[train_idx])
    predicted_val = model.predict(X_base.iloc[val_idx])
    return predicted_train, predicted_val


def evaluate_stage2_candidate(X_base, length, value_dollars, years_signed, cv_folds, stage1_alpha, stage1_l1_ratio, alpha, l1_ratio, log_transform):
    """Runs ONE candidate (alpha, l1_ratio) combination for Stage 2
    through both CV folds, honoring the two-stage leakage rule described
    above, and returns its average validation performance PLUS the pooled
    out-of-fold predictions/actuals (both already back-transformed to
    dollars, if log_transform is True) -- reused both for hyperparameter
    selection and for the raw-vs-log residual comparison, so that
    decision and this one are judged on the exact same out-of-fold basis.

    years_signed: same length/index as value_dollars -- passed through to
    clip_predicted_value_to_minimum so every prediction respects that
    row's OWN signing year's league-minimum salary.
    """
    fold_mses = []
    pooled_actual = []
    pooled_predicted = []

    for train_idx, val_idx in cv_folds:
        predicted_len_train, predicted_len_val = _fit_stage1_fold(X_base, length, train_idx, val_idx, stage1_alpha, stage1_l1_ratio)

        stage2_train = X_base.iloc[train_idx].copy()
        stage2_train["Predicted Length"] = predicted_len_train
        stage2_val = X_base.iloc[val_idx].copy()
        stage2_val["Predicted Length"] = predicted_len_val

        train_dollars = value_dollars.iloc[train_idx]
        val_dollars_actual = value_dollars.iloc[val_idx]
        # See RAW_DOLLAR_SCALE's comment -- the raw branch fits on
        # millions-of-dollars, not raw dollars, purely for numerical
        # stability; the log branch doesn't need this, since a natural
        # log of a dollar value already compresses it into a small,
        # well-behaved range on its own.
        train_fit_target = np.log(train_dollars) if log_transform else train_dollars / RAW_DOLLAR_SCALE

        stage2_model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=50_000, random_state=42)
        stage2_model.fit(stage2_train, train_fit_target)

        if log_transform:
            train_residuals = train_fit_target - stage2_model.predict(stage2_train)
            smear = duan_smearing_factor(train_residuals)
            val_dollars_predicted = np.exp(stage2_model.predict(stage2_val)) * smear
        else:
            val_dollars_predicted = stage2_model.predict(stage2_val) * RAW_DOLLAR_SCALE
        val_dollars_predicted = clip_predicted_value_to_minimum(val_dollars_predicted, predicted_len_val, years_signed.iloc[val_idx])

        fold_mses.append(mean_squared_error(val_dollars_actual, val_dollars_predicted))
        pooled_actual.append(val_dollars_actual.values)
        pooled_predicted.append(val_dollars_predicted)

    return {
        "alpha": alpha,
        "l1_ratio": l1_ratio,
        "avg_mse": float(np.mean(fold_mses)),
        "pooled_actual": np.concatenate(pooled_actual),
        "pooled_predicted": np.concatenate(pooled_predicted),
    }


def tune_stage2(X_base, length, value_dollars, years_signed, cv_folds, stage1_alpha, stage1_l1_ratio, log_transform, alpha_grid, l1_ratio_grid):
    """Grid search over Stage 2's (alpha, l1_ratio) for one target
    transform (raw dollars or log dollars). This can't just call scikit-
    learn's ElasticNetCV, because Stage 2's feature matrix itself changes
    from fold to fold (the embedded Predicted-Length column is
    fold-specific, generated fresh each time by a fold-appropriate Stage
    1 fit) -- so this loops the grid manually instead, scoring every
    combination by average out-of-fold dollar-scale error across both
    folds. Returns the single best-scoring combination's full result
    (including its pooled OOF predictions, reused for the transform
    comparison in build_elastic_net_baseline.py).
    """
    best = None
    for l1_ratio in l1_ratio_grid:
        for alpha in alpha_grid:
            result = evaluate_stage2_candidate(X_base, length, value_dollars, years_signed, cv_folds, stage1_alpha, stage1_l1_ratio, alpha, l1_ratio, log_transform)
            if best is None or result["avg_mse"] < best["avg_mse"]:
                best = result
    return best


def qq_correlation(residuals):
    """A single number summarizing how close a set of residuals is to a
    perfectly normal (bell-curve) distribution: scipy's probplot lines up
    each residual against where it "should" fall if the data were
    perfectly normal, then reports the correlation coefficient of that
    comparison. Closer to 1.0 means more normal-looking residuals -- used
    here as the quantitative stand-in for "eyeballing the Q-Q plot,"
    since a script can't visually judge its own plot.
    """
    (_, _), (_, _, r) = stats.probplot(residuals, dist="norm", fit=True)
    return r


def save_residual_diagnostic_plots(residuals, fitted_values, out_path_prefix, title):
    """Saves the two residual diagnostic plots Jake's spec asks for: a
    Q-Q plot (do the residuals look normally distributed?) and a
    residuals-vs-fitted plot (is the error spread out evenly across the
    range of predictions, or does it fan out/cluster in a way that
    suggests the model is missing something systematic?).
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    stats.probplot(residuals, dist="norm", plot=axes[0])
    axes[0].set_title(f"{title}: Q-Q plot")

    axes[1].scatter(fitted_values, residuals, alpha=0.6, edgecolor="none")
    axes[1].axhline(0, color="red", linestyle="--")
    axes[1].set_xlabel("Fitted value")
    axes[1].set_ylabel("Residual")
    axes[1].set_title(f"{title}: residuals vs. fitted")

    plt.tight_layout()
    plt.savefig(f"{out_path_prefix}.png", dpi=150)
    plt.close()


def refit_ols_on_selected_features(design_df, target, selected_features, player_labels):
    """The "post-selection interpretability" step from Jake's spec:
    Elastic Net already shrank many feature coefficients to (near) zero
    -- effectively selecting a smaller feature subset. Given that list of
    surviving features (selected_features, decided by the caller by
    checking which Elastic Net coefficients are non-trivial), this refits
    a plain OLS (ordinary least squares -- classic, unregularized linear
    regression) using ONLY those features, purely so Jake can report
    normal, interpretable coefficients/standard errors/VIFs in the
    write-up. This refit is never used to generate predictions for the
    2026 holdout on its own -- see the "official baseline" comparison in
    build_elastic_net_baseline.py for how its CV accuracy is checked
    against pure Elastic Net's.

    Also returns Cook's distance (see the module docstring) for every
    training row, with player names attached, so specific unusually
    influential contracts can be called out by name.
    """
    X_selected = design_df[selected_features]
    X_with_const = sm.add_constant(X_selected, has_constant="add")
    ols_model = sm.OLS(target.values, X_with_const.values).fit()

    coef_table = pd.DataFrame({
        "feature": X_with_const.columns,
        "coefficient": ols_model.params,
        "std_err": ols_model.bse,
        "p_value": ols_model.pvalues,
    })

    vif_df = compute_vif(X_selected)

    influence = OLSInfluence(ols_model)
    cooks_d, _ = influence.cooks_distance
    cooks_df = pd.DataFrame({"Player": player_labels.values, "cooks_distance": cooks_d}).sort_values("cooks_distance", ascending=False)

    return ols_model, coef_table, vif_df, cooks_df


def elasticnet_oof_predictions(X, y, cv_folds, alpha, l1_ratio):
    """Plain (single-stage) out-of-fold Elastic Net predictions across
    the CV folds. Used for Stage 1's "pure Elastic Net vs. post-Lasso OLS
    refit" comparison -- both sides need to be scored out-of-fold, on the
    exact same rows, for the comparison to mean anything.
    """
    pooled_actual, pooled_predicted = [], []
    for train_idx, val_idx in cv_folds:
        model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=50_000, random_state=42)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        pooled_actual.append(y.iloc[val_idx].values)
        pooled_predicted.append(model.predict(X.iloc[val_idx]))
    return np.concatenate(pooled_actual), np.concatenate(pooled_predicted)


def ols_oof_predictions(X, y, cv_folds, selected_features):
    """Out-of-fold predictions from a plain OLS refit on a FIXED set of
    selected features (chosen once, from the final Elastic Net fit on
    the full training set -- not re-selected inside each fold). This is
    an explicitly-noted simplification, the same kind already used for
    feature pruning and scaling (fit once on the full training set,
    reapplied unchanged within every fold) -- a fully rigorous version
    would re-run Elastic Net's feature selection inside each fold too,
    which adds real complexity for a baseline model without changing the
    basic comparison much.
    """
    pooled_actual, pooled_predicted = [], []
    for train_idx, val_idx in cv_folds:
        X_train_const = sm.add_constant(X.iloc[train_idx][selected_features], has_constant="add")
        X_val_const = sm.add_constant(X.iloc[val_idx][selected_features], has_constant="add")
        X_val_const = X_val_const.reindex(columns=X_train_const.columns, fill_value=1.0)
        model = sm.OLS(y.iloc[train_idx].values, X_train_const.values).fit()
        pooled_actual.append(y.iloc[val_idx].values)
        pooled_predicted.append(model.predict(X_val_const.values))
    return np.concatenate(pooled_actual), np.concatenate(pooled_predicted)


def stage2_ols_oof_predictions(X_base, length, value_dollars, years_signed, cv_folds, stage1_alpha, stage1_l1_ratio, selected_features, log_transform):
    """The Stage-2 (embedded-Length) equivalent of ols_oof_predictions
    above -- same fixed-selected-features simplification, but still
    redoes the fold-local Stage 1 refit + out-of-fold Length embedding
    each fold, exactly like evaluate_stage2_candidate, since THAT part of
    the leakage handling isn't a simplification Jake's spec allows
    skipping.
    """
    pooled_actual, pooled_predicted = [], []
    for train_idx, val_idx in cv_folds:
        predicted_len_train, predicted_len_val = _fit_stage1_fold(X_base, length, train_idx, val_idx, stage1_alpha, stage1_l1_ratio)

        stage2_train = X_base.iloc[train_idx].copy()
        stage2_train["Predicted Length"] = predicted_len_train
        stage2_val = X_base.iloc[val_idx].copy()
        stage2_val["Predicted Length"] = predicted_len_val

        train_dollars = value_dollars.iloc[train_idx]
        val_dollars_actual = value_dollars.iloc[val_idx]
        fit_target = np.log(train_dollars) if log_transform else train_dollars

        X_train_const = sm.add_constant(stage2_train[selected_features], has_constant="add")
        X_val_const = sm.add_constant(stage2_val[selected_features], has_constant="add")
        X_val_const = X_val_const.reindex(columns=X_train_const.columns, fill_value=1.0)
        model = sm.OLS(fit_target.values, X_train_const.values).fit()

        if log_transform:
            train_residuals = fit_target.values - model.predict(X_train_const.values)
            smear = duan_smearing_factor(train_residuals)
            val_dollars_predicted = np.exp(model.predict(X_val_const.values)) * smear
        else:
            val_dollars_predicted = model.predict(X_val_const.values)
        val_dollars_predicted = clip_predicted_value_to_minimum(val_dollars_predicted, predicted_len_val, years_signed.iloc[val_idx])

        pooled_actual.append(val_dollars_actual.values)
        pooled_predicted.append(val_dollars_predicted)

    return np.concatenate(pooled_actual), np.concatenate(pooled_predicted)


def evaluate_predictions(actual, predicted):
    """RMSE, MAE, and R2 in one place -- see the module docstring for
    what each of these means -- so every part of this pipeline reports
    accuracy the same way instead of re-deriving these three lines
    repeatedly.
    """
    return {
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "R2": float(r2_score(actual, predicted)),
    }


def naive_baselines(train_length, train_value, test_length, test_value, predicted_length_test):
    """The two naive benchmarks Jake's spec requires the real model to
    beat "by a meaningful margin":
      (a) just guess the training set's average Length/Value for every
          2026 player, regardless of who they are.
      (b) a slightly smarter dollar guess: that 2026 free agency class's
          own overall going rate (average dollars-per-year across every
          real 2026 signing) times the MODEL's predicted Length for that
          player (not their true length, which wouldn't be known yet in
          a real deployment) -- using real, publicly-knowable aggregate
          market information, the way an agent or team would going into
          a specific negotiation, rather than that player's own outcome.
    """
    naive_length = np.full(len(test_length), train_length.mean())
    naive_value_mean = np.full(len(test_value), train_value.mean())

    market_aav_2026 = (test_value / test_length).mean()
    naive_value_aav = market_aav_2026 * predicted_length_test

    return {
        "naive_length_pred": naive_length,
        "naive_value_mean_pred": naive_value_mean,
        "naive_value_aav_pred": naive_value_aav,
        "market_aav_2026": float(market_aav_2026),
    }
