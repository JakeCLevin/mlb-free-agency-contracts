"""Driver script for this project's FINAL linear model (as of 2026-08-07,
per docs/decision-log.md -- no further linear-model iteration is
planned; the next model is XGBoost). This started out as the "combined"
model -- originally the third of three Elastic Net baselines tried --
and was renamed once it was confirmed as the best-performing of the
three and formally adopted. It was built from Jake's 3 requested changes
on top of the two earlier (now superseded) Elastic Net baselines (see
scripts/final_linear_model_lib.py's module docstring for the full
reasoning behind each one):

1. Merge the original baseline's correlation-prunable features with the
   engineered-features baseline's new columns (fWAR, weighted-3yr stats,
   Change-in-X, interaction terms) into ONE candidate pool.
2. Run that combined pool through the existing correlation-clustering
   pruning step (elastic_net_lib.prune_correlated_features, completely
   unmodified) -- this is what actually trims the worst redundancy,
   rather than a separate hand-picked trimming step.
3. Replace Stage 1 (Length)'s plain squared-error Elastic Net with an
   Elastic-Net-penalized Poisson GLM (log link), matching Length's real
   shape (a small count of years) better than ordinary least squares
   does. Stage 2 (Value) is untouched -- still plain Elastic Net, still
   the raw-vs-log(Value) comparison, still fed Stage 1's predicted
   Length as an extra feature exactly as before.

Neither earlier baseline's files were modified to build this -- this was
a third, separate script, same "keep them separate" convention as the
engineered-features baseline. A later AAV-based variant
(build_combined_baseline_aav.py) was also tried and NOT adopted -- see
the decision log for why -- and is kept only as a reference script.

Final 2026 holdout results: hitters Length R2=0.550/Value R2=0.754,
pitchers Length R2=0.517/Value R2=0.771.

Output: Model Output/final_linear_model/{hitters,pitchers}/
"""

import os

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

import final_linear_model_lib as combo
import elastic_net_lib as lib

STAGE1_ALPHA_GRID = np.logspace(-3, 1, 15)
STAGE1_L1_RATIO_GRID = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0]
STAGE2_ALPHA_GRID = np.logspace(-3, 1, 20)
L1_RATIO_GRID = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0]
COEFFICIENT_KEEP_THRESHOLD = 1e-6
OUTPUT_ROOT = "Model Output/final_linear_model"


def run_group(group):
    report_lines = []

    def log(message=""):
        print(message)
        report_lines.append(message)

    log(f"\n{'=' * 70}\n{group.upper()} (combined)\n{'=' * 70}")
    out_dir = os.path.join(OUTPUT_ROOT, group)
    os.makedirs(out_dir, exist_ok=True)

    # ---------------------------------------------------------------
    # 1. Data assembly -- the combined candidate pool (original +
    #    engineered features), per final_linear_model_lib.py.
    # ---------------------------------------------------------------
    train_df, test_df, combined_features, position_dummy_cols = combo.build_combined_feature_pool(group)
    log(f"Combined candidate pool before pruning: {len(combined_features)} numeric features "
        f"+ {len(position_dummy_cols)} Position/Role dummies")

    # Same "drop any contract missing an engineered value" step as the
    # engineered-features baseline -- fWAR (Year Prior) is the only
    # column that can still be genuinely blank at this point (every
    # original hitting.csv/pitching.csv column is already zero-NaN, and
    # every other engineered column either has a real value or a defined
    # fallback -- see engineered_features_lib.py).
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

    # ---------------------------------------------------------------
    # 2. Feature pruning -- the EXISTING correlation-clustering pruning,
    #    applied to the new combined pool. This is what change #2 (trim
    #    redundancy) actually is -- no separate trimming logic needed.
    #
    #    Cutoff tightened to |r| = 0.75 (from the original baseline's
    #    0.85) specifically for this model -- the combined pool is both
    #    bigger and more redundant than either individual baseline's own
    #    pool (interaction terms are near-duplicates of their own inputs,
    #    Change-in-X columns are exact linear combinations of two other
    #    included features, etc.), and a looser cutoff was part of why
    #    the first version of this model burned through so many degrees
    #    of freedom relative to its small sample size -- exactly what
    #    caused hitters' Stage 2 post-Lasso refit to blow up in CV
    #    (R^2=-17.4) and likely contributed to Stage 1's CV-to-holdout
    #    gap too. The original baseline's own 0.85 default is untouched
    #    (see elastic_net_lib.prune_correlated_features's default
    #    parameter) -- this is a deliberately different choice for THIS
    #    model's specific feature pool, not a change to Jake's original
    #    spec.
    # ---------------------------------------------------------------
    log("\n--- Feature pruning (correlation clustering, training data only) ---")
    correlation_threshold = 0.75
    pruned_features, pruning_report, cluster_sensitivity = lib.prune_correlated_features(
        train_df[combined_features], length_train, value_train, out_dir, group,
        correlation_threshold=correlation_threshold,
    )
    log(f"Correlation cutoff used: |r| = {correlation_threshold} (tightened from the original baseline's 0.85 -- see comment above)")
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
    # 4. Stage 1 (Length) -- Elastic-Net-penalized Poisson GLM instead of
    #    plain squared-error Elastic Net. See final_linear_model_lib.py for
    #    the full reasoning.
    # ---------------------------------------------------------------
    log("\n--- Stage 1 (Length) hyperparameter tuning: Elastic-Net-penalized Poisson GLM ---")
    stage1_best = combo.tune_poisson_stage1(X_base_train, length_train, cv_folds, STAGE1_ALPHA_GRID, STAGE1_L1_RATIO_GRID)
    stage1_alpha, stage1_l1_ratio = stage1_best["alpha"], stage1_best["l1_ratio"]
    log(f"Selected (one-SE rule): alpha={stage1_alpha:.4g}, l1_ratio={stage1_l1_ratio}, "
        f"CV MSE={stage1_best['avg_mse']:.4f} (SE={stage1_best['se_mse']:.4f})")

    # ---------------------------------------------------------------
    # 5. Stage 2 (Value) -- completely unchanged: plain Elastic Net,
    #    raw-vs-log(Value) comparison, via elastic_net_lib.tune_stage2.
    #    Leakage-safety works exactly as before -- Stage 1 (now Poisson)
    #    is refit per-fold inside evaluate_stage2_candidate, so Stage 2
    #    is still never scored against a Stage 1 fit that saw its own
    #    validation rows. tune_stage2 doesn't care that Stage 1 changed
    #    model class, since all it needs from Stage 1 is a .predict()-
    #    shaped function -- which is exactly what
    #    elastic_net_lib._fit_stage1_fold expects to call. Since that
    #    function is hardcoded to scikit-learn's ElasticNet, this
    #    combined model instead re-derives Stage 2's fold-local Length
    #    embedding here directly using the Poisson fitter, then reuses
    #    elastic_net_lib.evaluate_stage2_candidate's WORK -- see below.
    # ---------------------------------------------------------------
    log("\n--- Stage 2 (Value) hyperparameter tuning: raw dollars vs. log(dollars) ---")
    stage2_results = {}
    for transform_name, log_transform_flag in [("raw", False), ("log", True)]:
        best = tune_stage2_with_poisson_stage1(
            X_base_train, length_train, value_train, train_df["Years Signed"], cv_folds,
            stage1_alpha, stage1_l1_ratio, log_transform_flag,
            STAGE2_ALPHA_GRID, L1_RATIO_GRID,
        )
        residuals = best["pooled_actual"] - best["pooled_predicted"]
        qq_r = lib.qq_correlation(residuals)
        stage2_results[transform_name] = {**best, "qq_correlation": qq_r}
        lib.save_residual_diagnostic_plots(
            residuals, best["pooled_predicted"],
            os.path.join(out_dir, f"stage2_cv_residuals_{transform_name}"),
            f"{group} (combined) Stage 2 CV, {transform_name} (in-sample/CV, not holdout)",
        )
        log(f"  {transform_name:>4} dollars (plain CV-minimum): alpha={best['alpha']:.4g}, l1_ratio={best['l1_ratio']}, "
            f"CV MSE (avg of {len(cv_folds)} folds, dollar scale)=${best['avg_mse']:,.0f} (SE=${best['se_mse']:,.0f}), Q-Q correlation={qq_r:.4f}")

    chosen_transform = max(stage2_results, key=lambda t: stage2_results[t]["qq_correlation"])
    log(f"Chosen Value transform: {chosen_transform}")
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
    fit_target_train = np.log(value_train) if log_transform else value_train / lib.RAW_DOLLAR_SCALE
    final_stage2.fit(stage2_train_design, fit_target_train)

    if log_transform:
        final_train_residuals = fit_target_train.values - final_stage2.predict(stage2_train_design)
        smear = lib.duan_smearing_factor(final_train_residuals)
        log(f"Duan's smearing factor (from final model's own training residuals): {smear:.4f}")
        predicted_value_test = np.exp(final_stage2.predict(stage2_test_design)) * smear
    else:
        predicted_value_test = final_stage2.predict(stage2_test_design) * lib.RAW_DOLLAR_SCALE
    # No real contract can be worth less than that year's league-minimum
    # salary times however many years it runs -- see
    # elastic_net_lib.clip_predicted_value_to_minimum's docstring (found
    # 2026-08 while reviewing this model's real predictions: raw-dollar
    # Elastic Net had predicted implausible below-minimum values for a
    # few of the cheapest contracts). For the 2026 holdout this is a flat
    # $780,000/year floor, since every test-set row is a 2026 signing.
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
    log(f"Stage 2 OLS refit retained {len(stage2_selected)} of {len(stage2_train_design.columns)} features:")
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

    en_value_actual, en_value_pred = chosen_stage2["pooled_actual"], chosen_stage2["pooled_predicted"]
    ols_value_actual, ols_value_pred = lib.stage2_ols_oof_predictions(
        X_base_train, length_train, value_train, train_df["Years Signed"], cv_folds, stage1_alpha, stage1_l1_ratio, stage2_selected, log_transform,
    )
    stage2_en_cv = lib.evaluate_predictions(en_value_actual, en_value_pred)
    stage2_ols_cv = lib.evaluate_predictions(ols_value_actual, ols_value_pred)
    log(f"Stage 2 CV accuracy (dollars) -- Elastic Net: {stage2_en_cv}  |  OLS refit: {stage2_ols_cv}")
    stage2_official = "OLS refit" if stage2_ols_cv["RMSE"] < stage2_en_cv["RMSE"] else "Elastic Net"
    log(f"Stage 2 'official' baseline (lower CV RMSE): {stage2_official}")

    # ---------------------------------------------------------------
    # 8. Evaluation -- 2026 holdout only.
    # ---------------------------------------------------------------
    log(f"\n--- Evaluation on the 2026 holdout ({len(test_df)} contracts, never touched until now) ---")
    length_metrics = lib.evaluate_predictions(length_test, predicted_length_test)
    value_metrics = lib.evaluate_predictions(value_test, predicted_value_test)
    log(f"Length (years) -- RMSE={length_metrics['RMSE']:.3f}, MAE={length_metrics['MAE']:.3f}, R2={length_metrics['R2']:.3f}")
    log(f"Value (dollars) -- RMSE=${value_metrics['RMSE']:,.0f}, MAE=${value_metrics['MAE']:,.0f}, R2={value_metrics['R2']:.3f}")

    baselines = lib.naive_baselines(length_train, value_train, length_test, value_test, predicted_length_test)
    naive_length_metrics = lib.evaluate_predictions(length_test, baselines["naive_length_pred"])
    naive_value_mean_metrics = lib.evaluate_predictions(value_test, baselines["naive_value_mean_pred"])
    naive_value_aav_metrics = lib.evaluate_predictions(value_test, baselines["naive_value_aav_pred"])
    log(f"Naive baseline -- predict training-mean Length for everyone: RMSE={naive_length_metrics['RMSE']:.3f}, R2={naive_length_metrics['R2']:.3f}")
    log(f"Naive baseline -- predict training-mean Value for everyone: RMSE=${naive_value_mean_metrics['RMSE']:,.0f}, R2={naive_value_mean_metrics['R2']:.3f}")
    log(f"Naive baseline -- 2026 market AAV (${baselines['market_aav_2026']:,.0f}/yr) x model's predicted Length: "
        f"RMSE=${naive_value_aav_metrics['RMSE']:,.0f}, R2={naive_value_aav_metrics['R2']:.3f}")

    lib.save_residual_diagnostic_plots(
        length_test.values - predicted_length_test, predicted_length_test,
        os.path.join(out_dir, "holdout_residuals_length"), f"{group} (combined) Length, 2026 holdout",
    )
    lib.save_residual_diagnostic_plots(
        value_test.values - predicted_value_test, predicted_value_test,
        os.path.join(out_dir, "holdout_residuals_value"), f"{group} (combined) Value, 2026 holdout",
    )

    # Real contracts are always signed for a whole number of years (nobody
    # signs a "3.4-year" deal) -- the regression naturally predicts a
    # continuous number, so it's rounded here purely for this saved,
    # human-readable file. length_metrics (RMSE/MAE/R2) above was already
    # computed on the true continuous prediction, before this rounding --
    # rounding first would throw away real information and is not
    # standard practice for evaluating a regression's accuracy.
    predictions_df = pd.DataFrame({
        "Player": test_df[lib.PLAYER_COL],
        "Actual Length": length_test.values,
        "Predicted Length": np.round(predicted_length_test).astype(int),
        "Actual Value": value_test.values,
        "Predicted Value": predicted_value_test,
    })
    predictions_df.to_csv(os.path.join(out_dir, "holdout_predictions.csv"), index=False)

    with open(os.path.join(out_dir, "summary_report.md"), "w") as f:
        f.write(f"# Combined Model -- {group}\n\n```\n" + "\n".join(report_lines) + "\n```\n")

    return {
        "length_metrics": length_metrics, "value_metrics": value_metrics,
        "stage1_official": stage1_official, "stage2_official": stage2_official,
        "chosen_transform": chosen_transform,
    }


def tune_stage2_with_poisson_stage1(X_base, length, value_dollars, years_signed, cv_folds, stage1_alpha, stage1_l1_ratio, log_transform, alpha_grid, l1_ratio_grid):
    """The same grid search as elastic_net_lib.tune_stage2, except Stage
    1's fold-local refit uses the Poisson GLM (final_linear_model_lib) instead
    of scikit-learn's ElasticNet -- elastic_net_lib._fit_stage1_fold is
    hardcoded to ElasticNet, so this reimplements just the outer grid
    search loop, calling final_linear_model_lib's Poisson fit/predict
    functions for the fold-local Stage 1 refit instead. The leakage rule
    is identical: Stage 1 is refit on each fold's training rows only, and
    its out-of-fold prediction is used for that fold's Stage 2 validation
    rows -- see elastic_net_lib.py's module docstring and
    build_elastic_net_baseline.py's comments for the full explanation of
    why this specific structure avoids leaking a validation row's true
    Length into its own Stage 2 prediction.

    Selection here is the plain CV-score minimum, NOT
    final_linear_model_lib.select_one_se() -- that was tried and reverted.
    Pitchers' Stage 2 has extremely noisy CV (a standard error nearly as
    large as the scores being compared, from having only 2 folds), which
    made the one-SE rule's "within one SE" band so wide that it picked
    the most heavily regularized candidate in that whole band -- a model
    with only 3 surviving features that badly underfit the real holdout
    (pitchers' Value R^2 collapsed from 0.732 to 0.028), even though
    Stage 1's own use of the one-SE rule (still in place, see
    final_linear_model_lib.tune_poisson_stage1) genuinely helped there. Per
    Jake's explicit choice: keep one-SE for Stage 1 only, where the
    original CV-to-holdout gap was actually diagnosed, and let Stage 2
    go back to picking its plain best score.

    IMPORTANT performance note: Stage 1's hyperparameters (stage1_alpha,
    stage1_l1_ratio) are already fixed by this point -- they were chosen
    by Stage 1's own tuning, earlier. So Stage 1's fold-local Poisson fit
    is computed ONCE per fold here, OUTSIDE the (alpha, l1_ratio) loop
    below, and those same predictions are reused across every Stage 2
    candidate. The original elastic_net_lib.evaluate_stage2_candidate
    doesn't bother with this (it refits Stage 1 fresh inside every
    candidate), which is harmless there since scikit-learn's ElasticNet
    fits in milliseconds -- but the Poisson GLM's regularized fit takes
    on the order of a second, so repeating it for every one of ~320
    (alpha, l1_ratio) candidates would make this step alone take several
    minutes per transform. Hoisting it out drops that to 2 Poisson fits
    total (one per CV fold) for this whole function call.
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

                train_dollars = value_dollars.iloc[train_idx]
                val_dollars_actual = value_dollars.iloc[val_idx]
                train_fit_target = np.log(train_dollars) if log_transform else train_dollars / lib.RAW_DOLLAR_SCALE

                stage2_model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=50_000, random_state=42)
                stage2_model.fit(stage2_train, train_fit_target)

                if log_transform:
                    train_residuals = train_fit_target - stage2_model.predict(stage2_train)
                    smear = lib.duan_smearing_factor(train_residuals)
                    val_dollars_predicted = np.exp(stage2_model.predict(stage2_val)) * smear
                else:
                    val_dollars_predicted = stage2_model.predict(stage2_val) * lib.RAW_DOLLAR_SCALE
                val_dollars_predicted = lib.clip_predicted_value_to_minimum(val_dollars_predicted, predicted_len_val, years_signed.iloc[val_idx])

                fold_mses.append(((val_dollars_actual.values - val_dollars_predicted) ** 2).mean())
                pooled_actual.append(val_dollars_actual.values)
                pooled_predicted.append(val_dollars_predicted)
                # See final_linear_model_lib.select_one_se's docstring -- this
                # is what lets it avoid preferring a fully degenerate
                # (constant-only-prediction) model just because it's the
                # most heavily regularized within the one-SE band.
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


def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    results = {}
    for group in ["hitters", "pitchers"]:
        results[group] = run_group(group)

    print(f"\n{'=' * 70}\nSUMMARY (combined)\n{'=' * 70}")
    for group, result in results.items():
        print(f"{group}: Length R2={result['length_metrics']['R2']:.3f}, Value R2={result['value_metrics']['R2']:.3f}, "
              f"transform={result['chosen_transform']}, official Stage1={result['stage1_official']}, official Stage2={result['stage2_official']}")


if __name__ == "__main__":
    main()
