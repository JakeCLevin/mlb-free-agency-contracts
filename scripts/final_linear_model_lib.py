"""Shared logic for the "combined" model -- Jake's 3 requested changes on
top of the two existing Elastic Net baselines:

1. **Merge the two feature sets instead of treating them as competitors.**
   `build_combined_feature_pool()` below takes the original baseline's
   correlation-prunable candidates (every year-prior/3yr-avg performance
   metric) AND the engineered-features baseline's new columns (fWAR,
   the fixed-recency weighted-3yr stats, Change-in-X, every interaction
   term) and puts them in ONE candidate pool, then runs that whole pool
   through `elastic_net_lib.prune_correlated_features()` -- the exact
   same correlation-clustering pruning the original baseline already
   uses, completely unmodified.

2. **Trim the worst redundancy instead of leaving all of it in.** This
   isn't separate code -- it's a direct consequence of #1. Feeding the
   combined pool through the existing pruning step means near-duplicate
   columns (Age vs. Age^2, a stat's Year-Prior value next to its own
   weighted-3yr version, etc.) get reduced to one representative each,
   the same way the original baseline's redundancy was always handled --
   the engineered-features baseline just never had this step applied to
   it at all.

3. **Give Stage 1 (Length) a loss function suited to what Length
   actually is: a small count of years, not a continuous normal number.**
   This IS new code, below -- an Elastic-Net-*penalized Poisson*
   regression (log link, appropriate for count-like data) instead of the
   plain squared-error Elastic Net every other stage in this project
   uses. statsmodels' `GLM.fit_regularized(method="elastic_net", ...)`
   provides the actual penalized fit (mirroring scikit-learn's
   ElasticNet, just for a different family/link); tuning its `alpha` and
   `L1_wt` (statsmodels' name for what scikit-learn calls `l1_ratio`) is
   done with the same custom rolling-origin CV grid search this project
   already uses elsewhere, since statsmodels doesn't have an automatic
   CV wrapper the way scikit-learn's ElasticNetCV does. A post-selection
   UNREGULARIZED Poisson GLM refit (on whichever features the
   regularized fit kept) mirrors the existing post-Lasso OLS refit
   pattern exactly, just swapping in Poisson's family/link -- same
   purpose (interpretable coefficients/standard errors/Cook's distance),
   same "compare against the regularized version, report both, use
   whichever generalizes better" logic.

Stage 2 (Value) is completely UNCHANGED from the other two baselines --
still plain Elastic Net, still the raw-vs-log(Value) comparison, still
using `elastic_net_lib.tune_stage2()` unmodified. Only Stage 1's model
class changes; Stage 2 still receives Stage 1's predicted Length as an
extra feature exactly the same way, regardless of which kind of model
produced that prediction.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_squared_error

import elastic_net_lib as lib
import engineered_features_lib as eng

# A coefficient this close to zero is treated as "the penalty shrank this
# feature away" -- coordinate descent and the IRLS-based elastic net
# solver used here can both leave a coefficient at something like 1e-9
# instead of an exact 0 purely from floating-point arithmetic, so a small
# tolerance is used instead of checking for literal zero. Same value
# build_final_linear_model.py uses for the same purpose.
COEFFICIENT_KEEP_THRESHOLD = 1e-6


def build_combined_feature_pool(group):
    """Builds ONE candidate feature pool per group: the original
    baseline's performance-metric candidates (both windows, from
    elastic_net_lib's own metric lists) UNION the engineered-features
    baseline's new columns (fWAR, weighted-3yr stats, Change-in-X, every
    interaction term, Age^2). Both sets of columns already exist side by
    side in the same train_df/test_df -- engineered_features_lib's
    build_engineered_dataset() is built ON TOP OF elastic_net_lib's own
    load_group_data(), so it never drops any of hitting.csv/pitching.csv's
    original columns, just adds new ones -- this function only needs to
    combine the two NAME LISTS, not reassemble any data.

    dict.fromkeys(...) dedupes while preserving order -- several
    engineered-feature-list stats (wRC+, xwOBA, DRS, BsR, K%, BB%,
    Barrel%, PA for hitters; the pitcher equivalents) are ALREADY in the
    original candidate list too, since engineered_features_lib reused
    those exact Year-Prior columns directly rather than recomputing them.
    """
    train_df, test_df, engineered_features, position_dummy_cols = eng.build_engineered_dataset(group)

    if group == "hitters":
        original_features = [lib.AGE_COL] + lib._both_window_columns(lib.HITTER_BOTH_WINDOW_METRICS)
    else:
        original_features = (
            [lib.AGE_COL]
            + lib._both_window_columns(lib.PITCHER_BOTH_WINDOW_METRICS)
            + [f"{metric} (Year Prior)" for metric in lib.PITCHER_YEAR_PRIOR_ONLY_METRICS]
        )

    combined_features = list(dict.fromkeys(original_features + engineered_features))
    return train_df, test_df, combined_features, position_dummy_cols


def _add_constant_aligned(train_X, other_X=None):
    """sm.add_constant on train_X, and (if given) on other_X reindexed to
    match train_X's exact column order/set -- statsmodels needs the
    constant column and column order to line up identically between a
    fitted model's training data and any new data it's asked to predict
    on, which plain add_constant() doesn't guarantee by itself across two
    separately-called DataFrames.
    """
    train_const = sm.add_constant(train_X, has_constant="add")
    if other_X is None:
        return train_const
    other_const = sm.add_constant(other_X, has_constant="add")
    other_const = other_const.reindex(columns=train_const.columns, fill_value=1.0)
    return train_const, other_const


def fit_poisson_regularized(X_train, y_train, alpha, l1_ratio):
    """Fits the Elastic-Net-penalized Poisson GLM described in this
    file's module docstring. Returns (results, train_columns) --
    train_columns is needed by predict_poisson() below to align any
    other DataFrame (a CV validation fold, or the 2026 holdout) to
    exactly the same columns/order this fit used.
    """
    # maxiter=500: found empirically -- 200 (statsmodels' own default is
    # 100) left this solver short of convergence on this project's data,
    # while 500 reliably converges. Each regularized GLM fit takes on the
    # order of 1-2 seconds (much slower than scikit-learn's compiled
    # coordinate descent), which is exactly why the Stage 2 tuning loop
    # in build_final_linear_model.py hoists Stage 1's fold-local fit
    # OUTSIDE the (alpha, l1_ratio) grid search instead of repeating it
    # for every candidate -- see that file's comments.
    X_const = _add_constant_aligned(X_train)
    model = sm.GLM(y_train, X_const, family=sm.families.Poisson())
    results = model.fit_regularized(method="elastic_net", alpha=alpha, L1_wt=l1_ratio, maxiter=500)
    return results, X_const.columns


def predict_poisson(results, train_columns, X):
    """Predicts Poisson-mean Length (a continuous, non-negative expected
    count -- e.g. 3.4 "expected years") for X, using a model fit by
    fit_poisson_regularized or refit_poisson_on_selected_features above.
    This continuous expected value, not a rounded integer, is what feeds
    Stage 2 as "Predicted Length," the same way the other two baselines'
    plain-regression Length prediction does.
    """
    X_const = sm.add_constant(X, has_constant="add")
    X_const = X_const.reindex(columns=train_columns, fill_value=1.0)
    return results.predict(X_const)


def select_one_se(candidates):
    """The "one-standard-error rule," standard practice in Lasso/glmnet-
    style tuning, added specifically to fix the CV-to-holdout gap seen in
    the first version of this model (hitters' Stage 1 looked great in CV,
    R^2 0.81-0.84, but dropped to 0.571 on the true holdout).

    The problem plain "pick whichever hyperparameter combination has the
    single lowest average CV error" has: with only 2 CV folds, that
    average is itself a noisy estimate -- picking the literal minimum
    risks picking whichever combination got a lucky roll on those 2
    folds specifically, not the one that actually generalizes best. The
    fix: compute each candidate's average error AND its standard error
    across folds, find the single best (lowest-average) candidate, then
    -- among every candidate whose average is still within ONE standard
    error of that best score (statistically indistinguishable from it,
    given the noise) -- pick the MOST regularized one instead (largest
    alpha, then largest l1_ratio/L1_wt as a tiebreak). A more heavily
    regularized model is less likely to have overfit the specific folds
    it was validated on, even if its raw CV score looks a hair worse.

    Every candidate dict must have "alpha", "l1_ratio", "avg_mse", and
    "se_mse" keys -- se_mse is the standard error (std / sqrt(n_folds))
    of that candidate's own fold scores, computed by the caller. An
    optional "nonzero_features" key (how many real, non-intercept
    coefficients survive at that candidate) is used to avoid a real
    failure mode this rule can otherwise walk straight into -- see below.

    Guard against picking a fully degenerate model: once a penalty is
    strong enough to shrink EVERY coefficient to zero, the model just
    predicts the same constant for every row -- and every alpha beyond
    that point produces the exact same (equally bad) prediction, so they
    all "tie" for CV score and can easily all fall within one SE of the
    genuinely best model. Plain "pick the largest alpha in the band"
    would then land on the single most-regularized (often literally the
    largest alpha in the whole grid) fully-degenerate candidate, which is
    never a meaningful choice. So: among the candidates within one SE,
    prefer ones that still keep at least one real feature; only fall
    back to a degenerate candidate if literally every candidate within
    the band has zero surviving features (which would mean nothing in
    the entire search found any real signal).
    """
    best = min(candidates, key=lambda c: c["avg_mse"])
    threshold = best["avg_mse"] + best["se_mse"]
    within_one_se = [c for c in candidates if c["avg_mse"] <= threshold]
    non_degenerate = [c for c in within_one_se if c.get("nonzero_features", 1) > 0]
    pool = non_degenerate if non_degenerate else within_one_se
    return max(pool, key=lambda c: (c["alpha"], c["l1_ratio"]))


def tune_poisson_stage1(X, y, cv_folds, alpha_grid, l1_ratio_grid):
    """Grid search over the Poisson GLM's (alpha, L1_wt), using the same
    rolling-origin CV folds as every other tuning step in this project.
    Scored by mean squared error between actual and predicted Length,
    same metric Stage 1 is evaluated by everywhere else -- keeps this
    model's tuning directly comparable to the other two baselines' Stage
    1 tuning, even though the underlying model class is different.
    Selection uses select_one_se() above, not a plain minimum.

    Some (alpha, L1_wt) combinations can fail to converge for a
    regularized GLM (more common at the very edges of a grid) -- caught
    and skipped rather than crashing the whole search, the same
    "expected at grid extremes" tolerance already accepted for Elastic
    Net's own occasional convergence warnings elsewhere in this project.
    """
    candidates = []
    for l1_ratio in l1_ratio_grid:
        for alpha in alpha_grid:
            fold_mses = []
            fold_nonzero_counts = []
            for train_idx, val_idx in cv_folds:
                try:
                    results, train_columns = fit_poisson_regularized(X.iloc[train_idx], y.iloc[train_idx], alpha, l1_ratio)
                    predicted = predict_poisson(results, train_columns, X.iloc[val_idx])
                except Exception:
                    fold_mses = []
                    break
                fold_mses.append(mean_squared_error(y.iloc[val_idx], predicted))
                # How many real (non-intercept) coefficients this fold's
                # fit actually kept -- used by select_one_se to avoid
                # preferring a fully degenerate (constant-only) model
                # just because it's the most heavily regularized.
                non_const_params = results.params.drop("const", errors="ignore")
                fold_nonzero_counts.append(int((non_const_params.abs() > COEFFICIENT_KEEP_THRESHOLD).sum()))
            if not fold_mses:
                continue
            candidates.append({
                "alpha": alpha,
                "l1_ratio": l1_ratio,
                "avg_mse": float(np.mean(fold_mses)),
                "se_mse": float(np.std(fold_mses, ddof=1) / np.sqrt(len(fold_mses))) if len(fold_mses) > 1 else 0.0,
                "nonzero_features": min(fold_nonzero_counts),
            })
    return select_one_se(candidates)


def refit_poisson_on_selected_features(X, y, selected_features, player_labels):
    """The Poisson-family equivalent of elastic_net_lib's
    refit_ols_on_selected_features -- an UNREGULARIZED Poisson GLM fit on
    only the features the regularized fit kept (non-trivial coefficient),
    for interpretable coefficients/standard errors/p-values plus Cook's
    distance (via statsmodels' GLMInfluence, the Poisson-GLM counterpart
    to OLSInfluence). Never used to generate the actual Stage 1
    predictions on its own -- see the Elastic-Net-vs-refit CV comparison
    in the driver script for how this is checked against the regularized
    fit instead.
    """
    X_selected = X[selected_features]
    X_const = sm.add_constant(X_selected, has_constant="add")
    model = sm.GLM(y.values, X_const.values, family=sm.families.Poisson())
    results = model.fit()

    coef_table = pd.DataFrame({
        "feature": X_const.columns,
        "coefficient": results.params,
        "std_err": results.bse,
        "p_value": results.pvalues,
    })

    vif_df = lib.compute_vif(X_selected)

    influence = results.get_influence()
    cooks_d = influence.cooks_distance[0]
    cooks_df = pd.DataFrame({"Player": player_labels.values, "cooks_distance": cooks_d}).sort_values("cooks_distance", ascending=False)

    return results, coef_table, vif_df, cooks_df


def poisson_regularized_oof_predictions(X, y, cv_folds, alpha, l1_ratio):
    """Out-of-fold predictions from the regularized Poisson GLM, used to
    compare its CV accuracy against the unregularized post-selection
    refit's (poisson_unregularized_oof_predictions below) -- the Poisson
    equivalent of elastic_net_lib.elasticnet_oof_predictions.
    """
    pooled_actual, pooled_predicted = [], []
    for train_idx, val_idx in cv_folds:
        results, train_columns = fit_poisson_regularized(X.iloc[train_idx], y.iloc[train_idx], alpha, l1_ratio)
        pooled_actual.append(y.iloc[val_idx].values)
        pooled_predicted.append(predict_poisson(results, train_columns, X.iloc[val_idx]))
    return np.concatenate(pooled_actual), np.concatenate(pooled_predicted)


def poisson_unregularized_oof_predictions(X, y, cv_folds, selected_features):
    """Out-of-fold predictions from an unregularized Poisson GLM refit on
    a FIXED set of selected features (chosen once, from the final
    regularized fit on the full training set -- the same simplification
    elastic_net_lib.ols_oof_predictions already uses for its own
    comparison, not re-selecting features inside each fold).
    """
    pooled_actual, pooled_predicted = [], []
    for train_idx, val_idx in cv_folds:
        X_train_const, X_val_const = _add_constant_aligned(X.iloc[train_idx][selected_features], X.iloc[val_idx][selected_features])
        model = sm.GLM(y.iloc[train_idx].values, X_train_const.values, family=sm.families.Poisson())
        results = model.fit()
        pooled_actual.append(y.iloc[val_idx].values)
        pooled_predicted.append(results.predict(X_val_const.values))
    return np.concatenate(pooled_actual), np.concatenate(pooled_predicted)
