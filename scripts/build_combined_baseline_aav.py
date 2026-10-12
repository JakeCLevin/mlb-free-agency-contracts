"""Driver script for an AAV-based variant of the "combined" model
(scripts/build_final_linear_model.py) -- Jake's request to try predicting
contract Value a different way.

WHAT'S DIFFERENT FROM build_final_linear_model.py:
Stage 2 predicts AAV (Average Annual Value -- dollars PER YEAR, e.g. a
"$20 million a year" deal) instead of predicting the contract's TOTAL
dollar value directly. AAV is defined here as (real training Value) /
(real training Length) -- e.g. a real $60M/3-year deal has an AAV of
$20M. Stage 2 is fit against THAT target instead. The final total-dollar
prediction is then built by multiplying: predicted AAV x predicted
Length. Everything else -- Stage 1 (Length, the Poisson GLM), the
correlation-pruned combined feature pool, embedding Stage 1's predicted
Length as one of Stage 2's own input features ("still use Length as a
variable for AAV in Stage 2", per Jake's instruction), the raw-vs-
log(dollars) transform comparison, the post-selection OLS refit, the
minimum-salary floor, and the 2026 holdout evaluation -- is IDENTICAL in
structure to build_final_linear_model.py. Nothing in elastic_net_lib.py
or final_linear_model_lib.py or build_final_linear_model.py is modified by
this script -- this is a fully separate, third driver, so the existing
(currently best-performing) combined model is completely unaffected no
matter what this experiment finds.

WHY THIS MIGHT HELP (the idea behind trying it): predicting a dollar
figure that's already "per year" removes contract Length from directly
scaling the size of the number Stage 2 has to get right -- a $200M/8yr
deal and a $25M/1yr deal have wildly different total Values but can have
similar AAVs, so Stage 2's own regression might have an easier target to
fit. The tradeoff: any error in Stage 1's predicted Length now gets
MULTIPLIED into the final total-Value prediction (rather than just being
one input feature among many, the way the current combined model uses
it) -- so this approach lives or dies on how good Stage 1's Length
predictions are, in a more direct way than before.

WHY THE MINIMUM-SALARY FLOOR NEEDS ITS OWN VERSION: elastic_net_lib's
existing clip_predicted_value_to_minimum(dollars, predicted_length,
years_signed) floors a TOTAL dollar prediction at (that year's minimum
salary) x max(predicted_length, 1) -- exactly right for a total-Value
prediction, but wrong for an AAV prediction, which is already a PER-YEAR
number and shouldn't be multiplied by Length again. This script reuses
that same function for AAV by passing an all-1s array in place of
predicted_length, so the floor collapses to a flat "at least this year's
minimum salary per year" -- see clip_aav_to_minimum() below. The
resulting floored AAV is then multiplied by predicted Length to get a
floored total dollar figure, AND the original total-Value floor is
applied again on top of that product as a backstop (in case a very small
predicted Length, e.g. 0.3 years, would otherwise pull the product below
a full year's minimum even after the AAV itself was floored correctly).

Output: Model Output/combined_baseline_aav/{hitters,pitchers}/
"""

import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

import final_linear_model_lib as combo
import elastic_net_lib as lib

STAGE1_ALPHA_GRID = np.logspace(-3, 1, 15)
STAGE1_L1_RATIO_GRID = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0]
STAGE2_ALPHA_GRID = np.logspace(-3, 1, 20)
L1_RATIO_GRID = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0]
COEFFICIENT_KEEP_THRESHOLD = 1e-6
OUTPUT_ROOT = "Model Output/combined_baseline_aav"


def clip_aav_to_minimum(predicted_aav, years_signed):
    """The AAV-appropriate version of elastic_net_lib.clip_predicted_
    value_to_minimum -- floors a PER-YEAR dollar prediction at that row's
    own signing year's league-minimum salary, with no multiplication by
    Length (an AAV is already a per-year figure). Implemented by calling
    the existing shared function with an all-1s "predicted_length" array,
    which makes its own max(predicted_length, 1.0) always resolve to
    exactly 1 -- reuses the same LEAGUE_MINIMUM_SALARY_BY_YEAR lookup
    without needing a second copy of that dictionary here.
    """
    ones = np.ones(len(years_signed))
    return lib.clip_predicted_value_to_minimum(predicted_aav, ones, years_signed)


def tune_stage2_aav_with_poisson_stage1(X_base, length, aav_dollars, years_signed, cv_folds, stage1_alpha, stage1_l1_ratio, log_transform, alpha_grid, l1_ratio_grid):
    """The AAV-target version of build_final_linear_model.py's
    tune_stage2_with_poisson_stage1 -- identical grid-search structure
    (same leakage-safe fold-local Stage 1 Poisson refit, same hoisting of
    that refit outside the (alpha, l1_ratio) loop for speed, same plain
    CV-minimum selection rather than the one-SE rule -- see that
    function's own docstring for why Stage 2 uses plain CV-minimum).
    ONLY real difference: aav_dollars (real training AAV, not real total
    Value) is the fit target, and the minimum-salary floor applied to
    each fold's validation predictions uses clip_aav_to_minimum (flat
    per-year floor) instead of the total-Value floor.
    """
    fold_data = []
    for train_idx, val_idx in cv_folds:
        stage1_results, stage1_columns = combo.fit_poisson_regularized(
            X_base.iloc[train_idx], length.iloc[train_idx], stage1_alpha, stage1_l1_ratio,
        )
        predicted_len_train = combo.predict_poisson(stage1_results, stage1_columns, X_base.iloc[train_idx])
        predicted_len_val = combo.predict_poisson(stage1_results, stage1_columns, X_base.iloc[val_idx])
        fold_data.append((train_idx, val_idx, predicted_len_train, predicted_len_val))

    candidates = []
    for l1_ratio in l1_ratio_grid:
        for alpha in alpha_grid:
            fold_mses = []
            fold_nonzero_counts = []
            pooled_actual, pooled_predicted = [], []
            for train_idx, val_idx, predicted_len_train, predicted_len_val in fold_data:
                stage2_train = X_base.iloc[train_idx].copy()
                stage2_train["Predicted Length"] = predicted_len_train
                stage2_val = X_base.iloc[val_idx].copy()
                stage2_val["Predicted Length"] = predicted_len_val

                train_aav = aav_dollars.iloc[train_idx]
                val_aav_actual = aav_dollars.iloc[val_idx]
                train_fit_target = np.log(train_aav) if log_transform else train_aav / lib.RAW_DOLLAR_SCALE

                stage2_model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=50_000, random_state=42)
                stage2_model.fit(stage2_train, train_fit_target)

                if log_transform:
                    train_residuals = train_fit_target - stage2_model.predict(stage2_train)
                    smear = lib.duan_smearing_factor(train_residuals)
                    val_aav_predicted = np.exp(stage2_model.predict(stage2_val)) * smear
                else:
                    val_aav_predicted = stage2_model.predict(stage2_val) * lib.RAW_DOLLAR_SCALE
                val_aav_predicted = clip_aav_to_minimum(val_aav_predicted, years_signed.iloc[val_idx])

                fold_mses.append(((val_aav_actual.values - val_aav_predicted) ** 2).mean())
                pooled_actual.append(val_aav_actual.values)
                pooled_predicted.append(val_aav_predicted)
                # See final_linear_model_lib.select_one_se's docstring -- this
                # is what lets it avoid preferring a fully degenerate
                # (constant-only-prediction) model just because it's the
                # most heavily regularized within the one-SE band. Not
                # actually used for selection here (plain CV-minimum is
                # used below, matching Stage 2's usual choice), but kept
                # for parity with the total-Value version of this
                # function in case that changes later.
                fold_nonzero_counts.append(int((np.abs(stage2_model.coef_) > combo.COEFFICIENT_KEEP_THRESHOLD).sum()))

            candidates.append({
                "alpha": alpha,
                "l1_ratio": l1_ratio,
                "avg_mse": float(np.mean(fold_mses)),
                "se_mse": float(np.std(fold_mses, ddof=1) / np.sqrt(len(fold_mses))) if len(fold_mses) > 1 else 0.0,
                "nonzero_features": min(fold_nonzero_counts),
                "pooled_actual": np.concatenate(pooled_actual),
                "pooled_predicted": np.concatenate(pooled_predicted),
            })
    return min(candidates, key=lambda c: c["avg_mse"])


def stage2_ols_oof_predictions_aav(X_base, length, aav_dollars, years_signed, cv_folds, stage1_alpha, stage1_l1_ratio, selected_features, log_transform):
    """The AAV-target version of elastic_net_lib.stage2_ols_oof_
    predictions -- same fixed-selected-features post-Lasso OLS refit
    structure, redoing the fold-local Stage 1 refit + Length embedding
    each fold exactly like tune_stage2_aav_with_poisson_stage1 above.
    ONLY real difference: fits against aav_dollars, and floors each
    fold's validation predictions with clip_aav_to_minimum instead of
    the total-Value floor.
    """
    pooled_actual, pooled_predicted = [], []
    for train_idx, val_idx in cv_folds:
        stage1_results, stage1_columns = combo.fit_poisson_regularized(
            X_base.iloc[train_idx], length.iloc[train_idx], stage1_alpha, stage1_l1_ratio,
        )
        predicted_len_train = combo.predict_poisson(stage1_results, stage1_columns, X_base.iloc[train_idx])
        predicted_len_val = combo.predict_poisson(stage1_results, stage1_columns, X_base.iloc[val_idx])

        stage2_train = X_base.iloc[train_idx].copy()
        stage2_train["Predicted Length"] = predicted_len_train
        stage2_val = X_base.iloc[val_idx].copy()
        stage2_val["Predicted Length"] = predicted_len_val

        train_aav = aav_dollars.iloc[train_idx]
        val_aav_actual = aav_dollars.iloc[val_idx]
        fit_target = np.log(train_aav) if log_transform else train_aav

        X_train_const = sm.add_constant(stage2_train[selected_features], has_constant="add")
        X_val_const = sm.add_constant(stage2_val[selected_features], has_constant="add")
        X_val_const = X_val_const.reindex(columns=X_train_const.columns, fill_value=1.0)
        model = sm.OLS(fit_target.values, X_train_const.values).fit()

        if log_transform:
            train_residuals = fit_target.values - model.predict(X_train_const.values)
            smear = lib.duan_smearing_factor(train_residuals)
            val_aav_predicted = np.exp(model.predict(X_val_const.values)) * smear
        else:
            val_aav_predicted = model.predict(X_val_const.values)
        val_aav_predicted = clip_aav_to_minimum(val_aav_predicted, years_signed.iloc[val_idx])

        pooled_actual.append(val_aav_actual.values)
        pooled_predicted.append(val_aav_predicted)

    return np.concatenate(pooled_actual), np.concatenate(pooled_predicted)


def run_group(group):
    report_lines = []

    def log(message=""):
        print(message)
        report_lines.append(message)

    log(f"\n{'=' * 70}\n{group.upper()} (combined, AAV x Length)\n{'=' * 70}")
    out_dir = os.path.join(OUTPUT_ROOT, group)
    os.makedirs(out_dir, exist_ok=True)

    # ---------------------------------------------------------------
    # 1. Data assembly -- identical to build_final_linear_model.py: the
    #    combined candidate pool (original + engineered features).
    # ---------------------------------------------------------------
    train_df, test_df, combined_features, position_dummy_cols = combo.build_combined_feature_pool(group)
    log(f"Combined candidate pool before pruning: {len(combined_features)} numeric features "
        f"+ {len(position_dummy_cols)} Position/Role dummies")

    before_train = len(train_df)
    dropped_train = train_df[train_df[combined_features].isna().any(axis=1)]
    train_df = train_df.dropna(subset=combined_features).reset_index(drop=True)
    if not dropped_train.empty:
        log(f"REMOVED {len(dropped_train)} of {before_train} training contracts -- missing at least one feature:")
        for _, row in dropped_train.iterrows():
            log(f"  {row[lib.PLAYER_COL]}, {row['Years Signed']}")

    before_test = len(test_df)
    dropped_test = test_df[test_df[combined_features].isna().any(axis=1)]
    test_df = test_df.dropna(subset=combined_features).reset_index(drop=True)
    if not dropped_test.empty:
        log(f"REMOVED {len(dropped_test)} of {before_test} test (2026 holdout) contracts -- missing at least one feature:")
        for _, row in dropped_test.iterrows():
            log(f"  {row[lib.PLAYER_COL]}, {row['Years Signed']}")

    length_train, value_train = train_df[lib.LENGTH_COL], train_df[lib.VALUE_COL]
    length_test, value_test = test_df[lib.LENGTH_COL], test_df[lib.VALUE_COL]
    log(f"Training rows (2022-2025): {len(train_df)}  |  Test rows (2026 holdout, untouched until evaluation): {len(test_df)}")

    # NEW (this script only): AAV = total Value / Length, in DOLLARS PER
    # YEAR -- e.g. a real $60M/3-year deal has an AAV of $20M. Computed
    # from each row's own REAL Length here (never a predicted one --
    # this is the true, known target Stage 2 is trained against, exactly
    # the same way Value itself was the true target in the other
    # script). Every real MLB contract runs at least 1 year, so this
    # division is always safe (no Length of 0 in the data).
    aav_train = value_train / length_train
    aav_test = value_test / length_test
    log(f"Stage 2 target is now AAV (dollars/year), computed as Value / real Length -- "
        f"training AAV range ${aav_train.min():,.0f} to ${aav_train.max():,.0f}")

    # ---------------------------------------------------------------
    # 2. Feature pruning -- identical to build_final_linear_model.py
    #    (still tiebreaks cluster representatives against real total
    #    Value, not AAV -- this step is shared groundwork that happens
    #    before Stage 2's target is even decided, so it's left exactly
    #    as-is rather than re-deriving a second, AAV-based tiebreak).
    # ---------------------------------------------------------------
    log("\n--- Feature pruning (correlation clustering, training data only) ---")
    correlation_threshold = 0.75
    pruned_features, pruning_report, cluster_sensitivity = lib.prune_correlated_features(
        train_df[combined_features], length_train, value_train, out_dir, group,
        correlation_threshold=correlation_threshold,
    )
    log(f"Correlation cutoff used: |r| = {correlation_threshold}")
    log(f"Cluster-count sensitivity: {cluster_sensitivity}")
    log(f"Kept {len(pruned_features)} of {len(combined_features)} candidate features: {pruned_features}")

    # ---------------------------------------------------------------
    # 3. Standardize the surviving features, fit on training data only.
    # ---------------------------------------------------------------
    scaler = StandardScaler()
    train_scaled = pd.DataFrame(scaler.fit_transform(train_df[pruned_features]), columns=pruned_features, index=train_df.index)
    test_scaled = pd.DataFrame(scaler.transform(test_df[pruned_features]), columns=pruned_features, index=test_df.index)

    X_base_train = pd.concat([train_scaled, train_df[position_dummy_cols].reset_index(drop=True)], axis=1)
    X_base_test = pd.concat([test_scaled, test_df[position_dummy_cols].reset_index(drop=True)], axis=1)

    vif_after_pruning = lib.compute_vif(X_base_train)
    log(f"Median VIF after pruning: {vif_after_pruning['VIF'].median():.2f}")
    still_high_vif = vif_after_pruning[vif_after_pruning["VIF"] > 10]
    if not still_high_vif.empty:
        log(f"NOTE: {len(still_high_vif)} feature(s) still have VIF > 10 after pruning: {still_high_vif['feature'].tolist()}")

    cv_folds = lib.get_cv_fold_indices(train_df)

    # ---------------------------------------------------------------
    # 4. Stage 1 (Length) -- completely unaffected by this experiment.
    #    Exactly the same Elastic-Net-penalized Poisson GLM as
    #    build_final_linear_model.py, trained against real Length.
    # ---------------------------------------------------------------
    log("\n--- Stage 1 (Length) hyperparameter tuning: Elastic-Net-penalized Poisson GLM ---")
    stage1_best = combo.tune_poisson_stage1(X_base_train, length_train, cv_folds, STAGE1_ALPHA_GRID, STAGE1_L1_RATIO_GRID)
    stage1_alpha, stage1_l1_ratio = stage1_best["alpha"], stage1_best["l1_ratio"]
    log(f"Selected (one-SE rule): alpha={stage1_alpha:.4g}, l1_ratio={stage1_l1_ratio}, "
        f"CV MSE={stage1_best['avg_mse']:.4f} (SE={stage1_best['se_mse']:.4f})")

    # ---------------------------------------------------------------
    # 5. Stage 2 (AAV) -- same raw-vs-log(dollars) comparison as before,
    #    but fit against AAV instead of total Value, and floored with
    #    clip_aav_to_minimum (flat per-year floor) instead of the
    #    total-Value floor. Stage 1's predicted Length is STILL embedded
    #    as one of Stage 2's own input features here (the "Predicted
    #    Length" column added inside tune_stage2_aav_with_poisson_stage1
    #    below), exactly as before -- per Jake's instruction to still use
    #    Length as a variable for AAV in Stage 2, only the TARGET being
    #    predicted (AAV instead of total Value) has changed.
    # ---------------------------------------------------------------
    log("\n--- Stage 2 (AAV) hyperparameter tuning: raw dollars/year vs. log(dollars/year) ---")
    stage2_results = {}
    for transform_name, log_transform_flag in [("raw", False), ("log", True)]:
        best = tune_stage2_aav_with_poisson_stage1(
            X_base_train, length_train, aav_train, train_df["Years Signed"], cv_folds,
            stage1_alpha, stage1_l1_ratio, log_transform_flag,
            STAGE2_ALPHA_GRID, L1_RATIO_GRID,
        )
        residuals = best["pooled_actual"] - best["pooled_predicted"]
        qq_r = lib.qq_correlation(residuals)
        stage2_results[transform_name] = {**best, "qq_correlation": qq_r}
        lib.save_residual_diagnostic_plots(
            residuals, best["pooled_predicted"],
            os.path.join(out_dir, f"stage2_cv_residuals_{transform_name}"),
            f"{group} (combined, AAV) Stage 2 CV, {transform_name} (in-sample/CV, not holdout)",
        )
        log(f"  {transform_name:>4} dollars/yr (plain CV-minimum): alpha={best['alpha']:.4g}, l1_ratio={best['l1_ratio']}, "
            f"CV MSE (avg of {len(cv_folds)} folds, AAV dollar scale)=${best['avg_mse']:,.0f} (SE=${best['se_mse']:,.0f}), Q-Q correlation={qq_r:.4f}")

    chosen_transform = max(stage2_results, key=lambda t: stage2_results[t]["qq_correlation"])
    log(f"Chosen AAV transform: {chosen_transform}")
    chosen_stage2 = stage2_results[chosen_transform]
    log_transform = chosen_transform == "log"
    stage2_alpha, stage2_l1_ratio = chosen_stage2["alpha"], chosen_stage2["l1_ratio"]

    # ---------------------------------------------------------------
    # 6. Final fit.
    # ---------------------------------------------------------------
    log("\n--- Final fit (full 2022-2025 training set) ---")
    final_stage1_results, stage1_train_columns = combo.fit_poisson_regularized(X_base_train, length_train, stage1_alpha, stage1_l1_ratio)
    predicted_length_train = combo.predict_poisson(final_stage1_results, stage1_train_columns, X_base_train)
    predicted_length_test = combo.predict_poisson(final_stage1_results, stage1_train_columns, X_base_test)

    stage2_train_design = X_base_train.copy()
    stage2_train_design["Predicted Length"] = predicted_length_train
    stage2_test_design = X_base_test.copy()
    stage2_test_design["Predicted Length"] = predicted_length_test

    final_stage2 = ElasticNet(alpha=stage2_alpha, l1_ratio=stage2_l1_ratio, max_iter=50_000, random_state=42)
    fit_target_train = np.log(aav_train) if log_transform else aav_train / lib.RAW_DOLLAR_SCALE
    final_stage2.fit(stage2_train_design, fit_target_train)

    if log_transform:
        final_train_residuals = fit_target_train.values - final_stage2.predict(stage2_train_design)
        smear = lib.duan_smearing_factor(final_train_residuals)
        log(f"Duan's smearing factor (from final model's own training residuals): {smear:.4f}")
        predicted_aav_test = np.exp(final_stage2.predict(stage2_test_design)) * smear
    else:
        predicted_aav_test = final_stage2.predict(stage2_test_design) * lib.RAW_DOLLAR_SCALE
    # Flat per-year minimum-salary floor on the AAV prediction itself --
    # see clip_aav_to_minimum's docstring above.
    predicted_aav_test = clip_aav_to_minimum(predicted_aav_test, test_df["Years Signed"])

    # THE KEY NEW STEP: multiply predicted AAV by predicted Length to get
    # the final total contract Value prediction, per Jake's instruction.
    # Both halves of this product come from THIS model's own predictions
    # (never the real, unknown-at-prediction-time Length or AAV) --
    # exactly how a real deployment would have to work, since the 2026
    # holdout's true Length/Value are never available beforehand either.
    predicted_value_test = predicted_aav_test * predicted_length_test
    # Backstop: re-apply the ORIGINAL total-Value floor on the PRODUCT --
    # even with a correctly-floored AAV, a very small predicted Length
    # (e.g. 0.3 years) could still pull the product below a full year's
    # minimum salary; max(predicted_length, 1.0) inside this floor
    # guards against exactly that.
    predicted_value_test = lib.clip_predicted_value_to_minimum(predicted_value_test, predicted_length_test, test_df["Years Signed"])

    # ---------------------------------------------------------------
    # 7. Post-selection refits + Elastic-Net-vs-refit (or, for Stage 1,
    #    regularized-vs-unregularized Poisson) comparison.
    # ---------------------------------------------------------------
    log("\n--- Post-selection refits (interpretability) ---")
    stage1_coefs = pd.Series(final_stage1_results.params, index=stage1_train_columns)
    stage1_selected = [f for f in stage1_train_columns if f != "const" and abs(stage1_coefs[f]) > COEFFICIENT_KEEP_THRESHOLD]
    _, stage1_coef_table, stage1_vif, stage1_cooks = combo.refit_poisson_on_selected_features(
        X_base_train, length_train, stage1_selected, train_df[lib.PLAYER_COL],
    )
    log(f"Stage 1 (Poisson) refit retained {len(stage1_selected)} of {len(X_base_train.columns)} features:")
    log(stage1_coef_table.to_string(index=False))

    stage2_selected = [f for f, c in zip(stage2_train_design.columns, final_stage2.coef_) if abs(c) > COEFFICIENT_KEEP_THRESHOLD]
    _, stage2_coef_table, stage2_vif, stage2_cooks = lib.refit_ols_on_selected_features(
        stage2_train_design, fit_target_train, stage2_selected, train_df[lib.PLAYER_COL],
    )
    log(f"Stage 2 (AAV) OLS refit retained {len(stage2_selected)} of {len(stage2_train_design.columns)} features:")
    log(stage2_coef_table.to_string(index=False))

    stage1_coef_table.to_csv(os.path.join(out_dir, "stage1_poisson_coefficients.csv"), index=False)
    stage1_vif.to_csv(os.path.join(out_dir, "stage1_vif.csv"), index=False)
    stage1_cooks.to_csv(os.path.join(out_dir, "stage1_cooks_distance.csv"), index=False)
    stage2_coef_table.to_csv(os.path.join(out_dir, "stage2_ols_coefficients.csv"), index=False)
    stage2_vif.to_csv(os.path.join(out_dir, "stage2_vif.csv"), index=False)
    stage2_cooks.to_csv(os.path.join(out_dir, "stage2_cooks_distance.csv"), index=False)

    en_length_actual, en_length_pred = combo.poisson_regularized_oof_predictions(X_base_train, length_train, cv_folds, stage1_alpha, stage1_l1_ratio)
    refit_length_actual, refit_length_pred = combo.poisson_unregularized_oof_predictions(X_base_train, length_train, cv_folds, stage1_selected)
    stage1_reg_cv = lib.evaluate_predictions(en_length_actual, en_length_pred)
    stage1_refit_cv = lib.evaluate_predictions(refit_length_actual, refit_length_pred)
    log(f"Stage 1 CV accuracy -- regularized Poisson: {stage1_reg_cv}  |  unregularized refit: {stage1_refit_cv}")
    stage1_official = "unregularized refit" if stage1_refit_cv["RMSE"] < stage1_reg_cv["RMSE"] else "regularized Poisson"
    log(f"Stage 1 'official' baseline (lower CV RMSE): {stage1_official}")

    en_aav_actual, en_aav_pred = chosen_stage2["pooled_actual"], chosen_stage2["pooled_predicted"]
    ols_aav_actual, ols_aav_pred = stage2_ols_oof_predictions_aav(
        X_base_train, length_train, aav_train, train_df["Years Signed"], cv_folds, stage1_alpha, stage1_l1_ratio, stage2_selected, log_transform,
    )
    stage2_en_cv = lib.evaluate_predictions(en_aav_actual, en_aav_pred)
    stage2_ols_cv = lib.evaluate_predictions(ols_aav_actual, ols_aav_pred)
    log(f"Stage 2 CV accuracy (AAV, dollars/yr) -- Elastic Net: {stage2_en_cv}  |  OLS refit: {stage2_ols_cv}")
    stage2_official = "OLS refit" if stage2_ols_cv["RMSE"] < stage2_en_cv["RMSE"] else "Elastic Net"
    log(f"Stage 2 'official' baseline (lower CV RMSE): {stage2_official}")

    # ---------------------------------------------------------------
    # 8. Evaluation -- 2026 holdout only. Reports Length, AAV (an
    #    intermediate diagnostic -- how good is Stage 2 at predicting
    #    AAV on its own?), AND total Value (the real headline number --
    #    predicted AAV x predicted Length, compared against actual total
    #    Value -- the number that's actually comparable to
    #    build_final_linear_model.py's own Value R2).
    # ---------------------------------------------------------------
    log(f"\n--- Evaluation on the 2026 holdout ({len(test_df)} contracts, never touched until now) ---")
    length_metrics = lib.evaluate_predictions(length_test, predicted_length_test)
    aav_metrics = lib.evaluate_predictions(aav_test, predicted_aav_test)
    value_metrics = lib.evaluate_predictions(value_test, predicted_value_test)
    log(f"Length (years) -- RMSE={length_metrics['RMSE']:.3f}, MAE={length_metrics['MAE']:.3f}, R2={length_metrics['R2']:.3f}")
    log(f"AAV (dollars/yr, diagnostic only) -- RMSE=${aav_metrics['RMSE']:,.0f}, MAE=${aav_metrics['MAE']:,.0f}, R2={aav_metrics['R2']:.3f}")
    log(f"Value (dollars, predicted AAV x predicted Length) -- RMSE=${value_metrics['RMSE']:,.0f}, MAE=${value_metrics['MAE']:,.0f}, R2={value_metrics['R2']:.3f}")

    baselines = lib.naive_baselines(length_train, value_train, length_test, value_test, predicted_length_test)
    naive_length_metrics = lib.evaluate_predictions(length_test, baselines["naive_length_pred"])
    naive_value_mean_metrics = lib.evaluate_predictions(value_test, baselines["naive_value_mean_pred"])
    naive_value_aav_metrics = lib.evaluate_predictions(value_test, baselines["naive_value_aav_pred"])
    log(f"Naive baseline -- predict training-mean Length for everyone: RMSE={naive_length_metrics['RMSE']:.3f}, R2={naive_length_metrics['R2']:.3f}")
    log(f"Naive baseline -- predict training-mean Value for everyone: RMSE=${naive_value_mean_metrics['RMSE']:,.0f}, R2={naive_value_mean_metrics['R2']:.3f}")
    log(f"Naive baseline -- 2026 market AAV (${baselines['market_aav_2026']:,.0f}/yr) x model's predicted Length "
        f"(same structure as this model, but a flat market AAV instead of a per-player predicted one): "
        f"RMSE=${naive_value_aav_metrics['RMSE']:,.0f}, R2={naive_value_aav_metrics['R2']:.3f}")

    lib.save_residual_diagnostic_plots(
        length_test.values - predicted_length_test, predicted_length_test,
        os.path.join(out_dir, "holdout_residuals_length"), f"{group} (combined, AAV) Length, 2026 holdout",
    )
    lib.save_residual_diagnostic_plots(
        aav_test.values - predicted_aav_test, predicted_aav_test,
        os.path.join(out_dir, "holdout_residuals_aav"), f"{group} (combined, AAV) AAV, 2026 holdout",
    )
    lib.save_residual_diagnostic_plots(
        value_test.values - predicted_value_test, predicted_value_test,
        os.path.join(out_dir, "holdout_residuals_value"), f"{group} (combined, AAV) Value, 2026 holdout",
    )

    # Real contracts are always signed for a whole number of years -- see
    # build_final_linear_model.py's identical comment for why rounding
    # happens only here, in the saved file, after every metric above was
    # already computed on the true continuous prediction.
    predictions_df = pd.DataFrame({
        "Player": test_df[lib.PLAYER_COL],
        "Actual Length": length_test.values,
        "Predicted Length": np.round(predicted_length_test).astype(int),
        "Actual AAV": aav_test.values,
        "Predicted AAV": predicted_aav_test,
        "Actual Value": value_test.values,
        "Predicted Value": predicted_value_test,
    })
    predictions_df.to_csv(os.path.join(out_dir, "holdout_predictions.csv"), index=False)

    with open(os.path.join(out_dir, "summary_report.md"), "w") as f:
        f.write(f"# Combined Model (AAV x Length) -- {group}\n\n```\n" + "\n".join(report_lines) + "\n```\n")

    return {
        "length_metrics": length_metrics, "aav_metrics": aav_metrics, "value_metrics": value_metrics,
        "stage1_official": stage1_official, "stage2_official": stage2_official,
        "chosen_transform": chosen_transform,
    }


def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    results = {}
    for group in ["hitters", "pitchers"]:
        results[group] = run_group(group)

    print(f"\n{'=' * 70}\nSUMMARY (combined, AAV x Length)\n{'=' * 70}")
    for group, result in results.items():
        print(f"{group}: Length R2={result['length_metrics']['R2']:.3f}, AAV R2={result['aav_metrics']['R2']:.3f} (diagnostic), "
              f"Value R2={result['value_metrics']['R2']:.3f}, transform={result['chosen_transform']}, "
              f"official Stage1={result['stage1_official']}, official Stage2={result['stage2_official']}")


if __name__ == "__main__":
    main()
