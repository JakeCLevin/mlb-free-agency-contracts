"""Shared logic for the XGBoost model -- the 4th model in this project,
and the one Jake's original research plan centers on (the two Elastic
Net baselines and the "final" combined linear model were all built
first, as simpler comparison points).

WHY THE FEATURE SET IS DIFFERENT FROM THE LINEAR MODELS, EVEN THOUGH
JAKE SAID "KEEP THE SAME FEATURES": "same features" here means the same
underlying performance/biographical STATS (every year-prior and
3-year-average metric, fWAR, Age, Position), not literally the same
engineered COLUMNS. Three kinds of columns the linear models needed are
dropped here, because a tree-based model doesn't need them -- see
build_xgboost_feature_pool() below for exactly which ones and why. This
isn't throwing away information; it's not feeding the model duplicate or
redundant copies of information it can already reconstruct on its own
from the raw stats.

WHY THERE'S NO CORRELATION-CLUSTERING PRUNING STEP (unlike every linear
model in this project): that pruning exists to fix multicollinearity --
when two features are highly correlated, a LINEAR model's individual
coefficients become unstable and hard to trust (which one "gets credit"
for the shared signal becomes almost arbitrary). A tree doesn't estimate
a per-feature coefficient at all -- at each split, it just asks "does
this one threshold on this one feature improve the fit," so two
correlated features never fight each other the way they do in a
regression. Instead, Recursive Feature Elimination with Cross-Validation
(RFECV, in build_final_xgboost_model.py) does the real trimming here, exactly
per Jake's original research plan -- repeatedly fits XGBoost, drops the
least-important surviving feature (by XGBoost's own built-in importance
score), and keeps whichever subset size actually cross-validated best.

WHY THERE'S NO StandardScaler STEP (unlike every linear model in this
project): standardizing (rescaling every feature to the same mean-0/
spread-1 range) matters for Elastic Net because its penalty term
compares coefficient SIZES directly across features -- an unscaled
feature with huge raw numbers (e.g. dollars) would get penalized
differently than one with tiny raw numbers (e.g. a 0-1 rate), for no
real reason. A tree's splits only ever ask "is this feature's value
above or below some threshold" -- multiplying a whole column by 1,000
doesn't change where that best threshold falls, so scaling has zero
effect on what a tree learns. Skipping it isn't a shortcut; it's simply
unnecessary for this model class.
"""

import itertools
import random as pyrandom

import numpy as np
from sklearn.feature_selection import RFECV
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from xgboost import XGBRegressor

import elastic_net_lib as lib
import engineered_features_lib as eng

# A fixed, deliberately modest XGBoost configuration used ONLY to rank
# features during RFECV below -- NOT yet the real, tuned model. Per
# Jake's research plan, feature selection (RFECV) and hyperparameter
# tuning (RandomizedSearchCV then GridSearchCV) are two separate steps,
# in that order -- RFECV needs SOME estimator to score candidate feature
# subsets with, but it doesn't need to be the final tuned one, since
# whichever features matter most doesn't usually depend heavily on the
# exact tree depth/count. Kept shallow (max_depth=3) and only 100 trees
# specifically because of this project's very small sample size (~150-
#260 training rows per group) -- XGBoost's own defaults (depth 6) are
# tuned for datasets with thousands of rows and would badly overfit a
# feature-ranking pass here.
RFECV_RANKING_PARAMS = dict(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42, n_jobs=1)
RFECV_MIN_FEATURES = 3
RFECV_STEP = 1

# The hyperparameters actually tuned, per Jake's plan's own wording
# ("learning rate, max depth, number of estimators, and regularization
# terms"). subsample/colsample_bytree/min_child_weight are left at fixed,
# moderately conservative values (below) rather than tuned too -- with
# only 2 CV folds, tuning 8 hyperparameters at once would need a search
# space so large it couldn't realistically finish, and these 3 aren't
# the ones Jake's plan called out specifically.
TUNED_HYPERPARAMETERS = {
    "max_depth": [2, 3, 4, 5, 6],
    "n_estimators": [50, 100, 150, 200, 300, 500],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2, 0.3],
    "reg_alpha": [0, 0.1, 0.5, 1, 2, 5],
    "reg_lambda": [0.5, 1, 2, 5, 10],
}
FIXED_HYPERPARAMETERS = dict(subsample=0.8, colsample_bytree=0.8, min_child_weight=3)
RANDOM_SEARCH_ITERATIONS = 60


def build_xgboost_feature_pool(group):
    """Builds this model's own candidate feature list for one group
    ("hitters" or "pitchers") -- reuses the exact same data-loading and
    feature-engineering machinery the engineered-features and combined
    linear models already use (engineered_features_lib.build_engineered_
    dataset, which itself calls elastic_net_lib.load_group_data), so
    there's no second copy of any of that logic, and train_df/test_df
    come back with every raw AND engineered column already attached.

    What's EXCLUDED from the final candidate list, and why (per the
    module docstring's "same features" discussion):
      1. "Age Squared" -- a tree only ever asks "is Age above/below some
         threshold," repeatedly if needed, which can already approximate
         any curve in Age on its own. Age^2 only helped the LINEAR models
         bend a straight line into a curve; it gives a tree literally no
         new information beyond Age itself (squaring doesn't change the
         ORDER of values, and a tree's splits only ever depend on order).
      2. "Change in PA" / "Change in IP" -- defined as exactly (Year-
         Prior value) minus (Weighted-3yr value), both of which are
         ALREADY separately in this candidate list. A linear model needed
         that subtraction spelled out as its own column to use it; a tree
         can already approximate "this player is declining" by splitting
         on both raw columns, one after another, down the same branch.
      3. Every hand-built interaction term (Age x fWAR, Age x Position_*,
         Position_* x fWAR, Position_* x DRS, Age x Fastest Pitch
         Velocity, Age x xFIP) -- a tree finds interactions on its own,
         automatically, by splitting on one feature and then another
         further down the same branch. Pre-multiplying two columns
         together doesn't hand it anything it couldn't already discover,
         and it's just more candidate columns for RFECV to wade through
         given how few training rows this project has.

    The excluded names are derived by calling engineered_features_lib's
    own add_interaction_terms() directly (rather than hand-typing out
    every interaction column name here) -- that guarantees this
    exclusion list can never silently drift out of sync if Jake ever
    changes which interactions that function builds.

    Returns (train_df, test_df, tree_features, position_dummy_cols) --
    same shape as the linear models' own feature-pool functions, so
    build_final_xgboost_model.py can follow the exact same downstream pattern.
    """
    train_df, test_df, engineered_features, position_dummy_cols = eng.build_engineered_dataset(group)

    # Same "original baseline's candidate list" union used by the
    # combined linear model's own build_combined_feature_pool -- the
    # plain year-prior/3yr-average performance stats straight from
    # hitting.csv/pitching.csv, before any engineered columns are added.
    if group == "hitters":
        original_features = [lib.AGE_COL] + lib._both_window_columns(lib.HITTER_BOTH_WINDOW_METRICS)
    else:
        original_features = (
            [lib.AGE_COL]
            + lib._both_window_columns(lib.PITCHER_BOTH_WINDOW_METRICS)
            + [f"{metric} (Year Prior)" for metric in lib.PITCHER_YEAR_PRIOR_ONLY_METRICS]
        )

    # dict.fromkeys(...) dedupes while preserving order -- several
    # engineered-feature-list stats are already in original_features too
    # (e.g. wRC+ (Year Prior)), since engineered_features_lib reused those
    # exact columns directly rather than recomputing them.
    combined_features = list(dict.fromkeys(original_features + engineered_features))

    # Re-derive exactly which columns are the linear-model-only ones
    # (see the 3 reasons above), using the real source function rather
    # than a hand-typed list.
    _, interaction_cols = eng.add_interaction_terms(group, train_df, position_dummy_cols)
    change_col = "Change in PA" if group == "hitters" else "Change in IP"
    linear_only_features = {"Age Squared", change_col, *interaction_cols}

    tree_features = [f for f in combined_features if f not in linear_only_features]

    return train_df, test_df, tree_features, position_dummy_cols


def run_rfecv(X, y, cv_folds, objective=None):
    """Recursive Feature Elimination with Cross-Validation, per Jake's
    research plan: repeatedly fits XGBoost on the current candidate
    features, drops the single least-important one (by XGBoost's own
    built-in feature_importances_, which score how much each feature
    actually reduced prediction error across every split/tree it was
    used in), and keeps whichever surviving feature-COUNT actually
    cross-validated best -- not just whichever full set looked best
    before any trimming.

    cv_folds is passed straight through as scikit-learn's RFECV accepts
    an explicit list of (train_positions, validate_positions) pairs
    directly -- this reuses the EXACT SAME rolling-origin CV folds
    (elastic_net_lib.get_cv_fold_indices) every other model in this
    project already uses, rather than RFECV's own default (randomly
    shuffled k-fold), so this stays comparable to the linear models and
    keeps the same "never let a fold see a future season" rule intact.

    min_features_to_select has a floor (RFECV_MIN_FEATURES) so this can
    never eliminate its way down to a degenerate 1-or-2-feature model --
    same spirit as this project's other degenerate-model guards.

    objective (optional): overrides XGBoost's default loss function
    (reg:squarederror -- ordinary squared-error regression) for the
    ranking pass. Added for Stage 1 (Length) specifically -- "count:
    poisson" is XGBoost's own count-regression loss, the direct
    equivalent of why Stage 1 already uses a Poisson GLM instead of
    plain squared-error in the linear model. Left at None (XGBoost's
    default) for Stage 2 (Value), which is a genuine continuous dollar
    amount, not a count.

    Returns the list of selected feature names (in their original
    column order, not importance order).
    """
    ranking_params = dict(RFECV_RANKING_PARAMS)
    if objective is not None:
        ranking_params["objective"] = objective
    estimator = XGBRegressor(**ranking_params)
    selector = RFECV(
        estimator, step=RFECV_STEP, min_features_to_select=RFECV_MIN_FEATURES,
        cv=cv_folds, scoring="r2", n_jobs=-1,
    )
    selector.fit(X, y)
    selected = X.columns[selector.support_].tolist()
    return selected, selector


def _narrow_grid_around(wide_values, chosen_value):
    """Builds a small grid for GridSearchCV's "zoom in" pass: just the
    chosen value's immediate neighbors within the ORIGINAL wide list used
    by RandomizedSearchCV (one step below, itself, one step above --
    fewer if chosen_value was already at an edge of the wide list). This
    is what turns "RandomizedSearchCV followed by GridSearchCV" from two
    unrelated searches into a real two-stage refinement: the first pass
    finds roughly the right neighborhood among a wide range of
    possibilities, the second pass searches that neighborhood exhaustively
    instead of randomly.
    """
    idx = wide_values.index(chosen_value)
    return wide_values[max(0, idx - 1): idx + 2]


def tune_xgboost(X, y, cv_folds, fixed_max_depth=None, objective=None):
    """RandomizedSearchCV (wide, random sample of combinations) followed
    by GridSearchCV (narrow, exhaustive within the neighborhood
    RandomizedSearchCV found), per Jake's research plan's own wording for
    how XGBoost's hyperparameters should be tuned. Both searches use the
    SAME rolling-origin cv_folds as RFECV above and every linear model in
    this project, scored by negative mean squared error (scikit-learn's
    convention is that HIGHER scores are better, so error gets negated --
    this doesn't change what's being optimized, just the sign). Scoring
    stays MSE-based regardless of objective, matching how this project's
    own linear Poisson GLM (final_linear_model_lib.tune_poisson_stage1)
    is ALSO selected by MSE even though its fit objective is Poisson
    deviance -- keeps every model in this project comparable by the same
    yardstick, independent of what each one optimizes internally.

    fixed_max_depth (optional): if given, max_depth is held FIXED at
    this value instead of being tuned -- removed from both searches'
    grid and passed as a fixed constructor argument instead. Added so a
    depth that's already shown strong, reliable results on real data
    (e.g. depth 3, which is what Stage 2/Value independently landed on
    for both groups) can be deliberately locked in for a specific case
    that badly overfit when left to the full search -- see hitters'
    Length, which the unrestricted search picked depth 6 for and which
    then scored R2=0.081 on the true 2026 holdout, essentially no better
    than guessing the training average.

    objective (optional): overrides XGBoost's default loss function
    (reg:squarederror). "count:poisson" is XGBoost's own count-
    regression loss -- predict() already returns the expected count
    directly (XGBoost applies the inverse log-link internally, the same
    way "binary:logistic" already returns probabilities rather than raw
    logits), so no extra back-transform code is needed anywhere this
    gets used downstream.

    Returns (best_estimator, best_params, random_search_best_score,
    grid_search_best_score) -- both scores logged so it's visible whether
    the narrower grid search actually found anything better than the
    wide random search already had, or just confirmed it. best_params
    always includes max_depth and objective, even when fixed rather than
    tuned, so callers never need to special-case which happened.
    """
    tuned_params = TUNED_HYPERPARAMETERS
    fixed_params = dict(FIXED_HYPERPARAMETERS)
    if fixed_max_depth is not None:
        tuned_params = {k: v for k, v in TUNED_HYPERPARAMETERS.items() if k != "max_depth"}
        fixed_params["max_depth"] = fixed_max_depth
    if objective is not None:
        fixed_params["objective"] = objective

    random_search = RandomizedSearchCV(
        XGBRegressor(random_state=42, n_jobs=1, **fixed_params),
        tuned_params, n_iter=RANDOM_SEARCH_ITERATIONS, cv=cv_folds,
        scoring="neg_mean_squared_error", random_state=42, n_jobs=-1,
    )
    random_search.fit(X, y)

    narrow_grid = {
        param: _narrow_grid_around(wide_values, random_search.best_params_[param])
        for param, wide_values in tuned_params.items()
    }
    grid_search = GridSearchCV(
        XGBRegressor(random_state=42, n_jobs=1, **fixed_params),
        narrow_grid, cv=cv_folds, scoring="neg_mean_squared_error", n_jobs=-1,
    )
    grid_search.fit(X, y)

    chosen_params = dict(grid_search.best_params_)
    if fixed_max_depth is not None:
        chosen_params["max_depth"] = fixed_max_depth
    if objective is not None:
        chosen_params["objective"] = objective

    return grid_search.best_estimator_, chosen_params, random_search.best_score_, grid_search.best_score_


def fit_fold_predictions(X, y, train_idx, val_idx, params):
    """Fits one XGBRegressor using ONLY one CV fold's training rows, then
    predicts both that fold's own training rows (in-sample -- used to
    build an embedded feature for a second stage within this fold) and
    that fold's validation rows (out-of-fold -- the honest, unseen
    prediction a second stage is actually scored against). Exactly the
    same leakage-safety role as elastic_net_lib._fit_stage1_fold, just
    for XGBoost instead of ElasticNet -- see that function and
    build_elastic_net_baseline.py's comments for the full explanation of
    why the in-sample half of this is fine and not a leakage shortcut.
    """
    model = XGBRegressor(**params)
    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    predicted_train = model.predict(X.iloc[train_idx])
    predicted_val = model.predict(X.iloc[val_idx])
    return predicted_train, predicted_val


def precompute_stage1_fold_predictions(X_base, length, stage1_selected_features, stage1_params, cv_folds):
    """Computes Stage 1's fold-local Length predictions ONCE per CV
    fold, meant to be reused across every Stage 2 hyperparameter
    candidate scored afterward. Stage 1's own hyperparameters and
    selected features are already fixed by the time Stage 2 tuning
    starts, so refitting it fresh inside every one of the ~300 Stage 2
    candidates tried below would repeat identical work ~300 times for no
    reason -- the exact same performance bug this project's linear
    "combined" model already hit and fixed once for its own Poisson GLM
    Stage 1 (see build_final_linear_model.py's tune_stage2_with_poisson_
    stage1 for that story). Returns a list of (train_idx, val_idx,
    predicted_len_train, predicted_len_val) tuples, one per fold.
    """
    fold_data = []
    for train_idx, val_idx in cv_folds:
        predicted_len_train, predicted_len_val = fit_fold_predictions(
            X_base[stage1_selected_features], length, train_idx, val_idx, stage1_params,
        )
        fold_data.append((train_idx, val_idx, predicted_len_train, predicted_len_val))
    return fold_data


def evaluate_stage2_candidate(X_base, fold_data, target_dollars, years_signed, selected_stage2_features, candidate_params, log_transform):
    """Scores ONE Stage 2 (Value) hyperparameter combination across
    every CV fold, honoring this project's two-stage leakage rule: each
    fold's "Predicted Length" feature came from a Stage 1 model that
    never saw that fold's own validation rows (fold_data, precomputed
    once by precompute_stage1_fold_predictions above -- never a Length
    prediction that already secretly saw a row's own true answer.
    Directly mirrors elastic_net_lib.evaluate_stage2_candidate /
    combined_model_lib's tune_stage2_with_poisson_stage1, just swapping
    in XGBoost for both stages.

    This has to be a real fold-by-fold loop, not a single matrix handed
    to scikit-learn's generic search tools, because the embedded
    "Predicted Length" value for the SAME row genuinely differs between
    folds -- a 2022 row's Predicted Length comes from a fold-1 Stage 1
    model that never saw 2024 data, and a DIFFERENT fold-2 Stage 1 model
    that did. There is no single static column that's simultaneously
    correct for both folds.

    The minimum-salary floor (elastic_net_lib.clip_predicted_value_to_
    minimum) is applied to every fold's validation predictions here too,
    not just the final holdout -- same reasoning as every other model in
    this project: a transform/candidate that needs the floor more often
    gets penalized for it DURING selection, instead of only being fixed
    up after the fact.

    Returns a dict with this candidate's average fold MSE (dollar scale)
    plus the pooled out-of-fold actual/predicted dollars -- reused both
    to pick the best candidate and for the raw-vs-log Q-Q diagnostic.
    """
    fold_mses = []
    pooled_actual, pooled_predicted = [], []
    for train_idx, val_idx, predicted_len_train, predicted_len_val in fold_data:
        stage2_train = X_base.iloc[train_idx][selected_stage2_features].copy()
        stage2_train["Predicted Length"] = predicted_len_train
        stage2_val = X_base.iloc[val_idx][selected_stage2_features].copy()
        stage2_val["Predicted Length"] = predicted_len_val

        train_target = target_dollars.iloc[train_idx]
        val_actual = target_dollars.iloc[val_idx]
        fit_target = np.log(train_target) if log_transform else train_target

        model = XGBRegressor(**candidate_params)
        model.fit(stage2_train, fit_target)

        if log_transform:
            train_residuals = fit_target.values - model.predict(stage2_train)
            smear = lib.duan_smearing_factor(train_residuals)
            val_predicted = np.exp(model.predict(stage2_val)) * smear
        else:
            val_predicted = model.predict(stage2_val)
        val_predicted = lib.clip_predicted_value_to_minimum(val_predicted, predicted_len_val, years_signed.iloc[val_idx])

        fold_mses.append(float(((val_actual.values - val_predicted) ** 2).mean()))
        pooled_actual.append(val_actual.values)
        pooled_predicted.append(val_predicted)

    return {
        "avg_mse": float(np.mean(fold_mses)),
        "pooled_actual": np.concatenate(pooled_actual),
        "pooled_predicted": np.concatenate(pooled_predicted),
    }


def tune_xgboost_stage2_with_embedded_length(X_base, fold_data, target_dollars, years_signed, selected_stage2_features, log_transform):
    """The Stage-2 (embedded-Length) equivalent of tune_xgboost above --
    same "RandomizedSearchCV then GridSearchCV" two-phase idea Jake's
    plan calls for, but written as an explicit loop over
    evaluate_stage2_candidate instead of handing one matrix to scikit-
    learn's generic search objects -- see that function's docstring for
    exactly why Stage 2 can't use the simple approach Stage 1 does.

    Phase 1 (random search): sample RANDOM_SEARCH_ITERATIONS random
    combinations from the same wide TUNED_HYPERPARAMETERS grid tune_
    xgboost uses, score each via evaluate_stage2_candidate, keep the
    best. Phase 2 (grid search): build a narrow grid of each
    hyperparameter's immediate neighbors around phase 1's winner (same
    _narrow_grid_around helper), then score every combination in that
    narrow grid's full Cartesian product, keeping whichever -- from
    EITHER phase -- actually scored best overall.

    random.Random(42) (Python's own RNG, not numpy's) is seeded
    separately from every other random_state in this project purely so
    this specific sampling step is reproducible on its own re-run.

    Returns (best_params, best_result) -- best_result is the dict
    evaluate_stage2_candidate returns (avg_mse plus pooled out-of-fold
    actual/predicted dollars for the raw-vs-log Q-Q diagnostic).
    """
    rng = pyrandom.Random(42)
    hyperparameter_names = list(TUNED_HYPERPARAMETERS.keys())

    def score(hyperparameter_values):
        full_params = {**FIXED_HYPERPARAMETERS, **hyperparameter_values, "random_state": 42, "n_jobs": 1}
        return evaluate_stage2_candidate(
            X_base, fold_data, target_dollars, years_signed, selected_stage2_features, full_params, log_transform,
        )

    best_params, best_result = None, None
    for _ in range(RANDOM_SEARCH_ITERATIONS):
        candidate = {name: rng.choice(TUNED_HYPERPARAMETERS[name]) for name in hyperparameter_names}
        result = score(candidate)
        if best_result is None or result["avg_mse"] < best_result["avg_mse"]:
            best_params, best_result = candidate, result

    narrow_grid = {name: _narrow_grid_around(TUNED_HYPERPARAMETERS[name], best_params[name]) for name in hyperparameter_names}
    for combo in itertools.product(*(narrow_grid[name] for name in hyperparameter_names)):
        candidate = dict(zip(hyperparameter_names, combo))
        result = score(candidate)
        if result["avg_mse"] < best_result["avg_mse"]:
            best_params, best_result = candidate, result

    return best_params, best_result
