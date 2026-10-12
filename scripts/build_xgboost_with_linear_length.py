"""Driver script trying a hybrid idea: reuse the FINAL LINEAR MODEL's
own Length predictions (final_linear_model_lib.py's Poisson GLM, the
same one behind build_final_linear_model.py's 0.550/0.517 Length R2)
instead of having XGBoost predict Length at all. XGBoost only ever
builds Stage 2 (Value) here -- Predicted Length is an input it receives
ready-made, not something it computes itself.

WHY TRY THIS: XGBoost's own Length model has badly underperformed the
linear model so far (hitters R2=0.081-0.174 vs. the linear model's
0.550; pitchers 0.435 vs. 0.517) -- small-sample overfitting that proved
hard to tune away. Rather than keep tuning XGBoost's own Length model,
this takes the linear model's ALREADY-GOOD Length predictor as fixed and
only asks: does XGBoost still predict Value better than the linear model
when it gets a reliable Length input, even though its own count-based
Length model wasn't competitive?

THE REAL RISK THIS SCRIPT GUARDS AGAINST: XGBoost's own candidate
feature pool (final_xgboost_model_lib.build_xgboost_feature_pool) excludes a
few columns the linear model's pool keeps (Age^2, Change-in-PA/IP,
every interaction term -- see that function's docstring). Each model
therefore drops a DIFFERENT, independently-computed set of "missing a
required feature" rows before training. In practice those two drop
sets should end up identical (a derived column like Age^2 can only be
missing when Age itself is, so dropping derived-only columns from the
required-features check can never change WHICH rows get dropped) -- but
"should" isn't good enough when the result is directly attaching one
player's Length prediction to what might silently be a DIFFERENT
player's Value row if that assumption were ever wrong. build_linear_
length_predictions() below checks this explicitly (same Baseball Savant
ID + Years Signed, in the same row order, for every single row) and
raises an error rather than silently proceeding if it's ever not true,
instead of just trusting the reasoning above.

Nothing in final_linear_model_lib.py, build_final_linear_model.py,
elastic_net_lib.py, final_xgboost_model_lib.py, or build_final_xgboost_model.py is
modified by this script -- the linear model's own Stage 1 pipeline is
simply re-run (deterministically -- same features, same pruning, same
tuning grid, so it reproduces the exact same predictions already
reported for that model) rather than loaded from a saved file, since
statsmodels' fitted GLM result objects aren't currently saved to disk
anywhere in this project.

Output: Model Output/xgboost_with_linear_length/{hitters,pitchers}/
"""

import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

import elastic_net_lib as lib
import final_linear_model_lib as linmodel
import final_xgboost_model_lib as xgblib

OUTPUT_ROOT = "Model Output/xgboost_with_linear_length"

# Identical to build_final_linear_model.py's own Stage 1 tuning grid --
# reusing the SAME values (not re-deriving a fresh choice) is the whole
# point: this should reproduce that model's own Length predictions
# exactly, not a new, different Length model.
STAGE1_ALPHA_GRID = np.logspace(-3, 1, 15)
STAGE1_L1_RATIO_GRID = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0]


def build_linear_length_predictions(group, xgb_train_df, xgb_test_df, out_dir):
    """Rebuilds the final linear model's own Stage 1 (Length) pipeline
    exactly as build_final_linear_model.py does it: same combined
    feature pool, same |r|=0.75 correlation pruning, same
    standardization, same Poisson GLM tuning grid. See this file's
    module docstring for why this is a safe re-run rather than a risky
    re-derivation, and for the row-alignment risk this function checks
    before returning anything.

    Returns (predicted_length_train, predicted_length_test, fold_data,
    stage1_alpha, stage1_l1_ratio) -- fold_data is already in the exact
    (train_idx, val_idx, predicted_len_train, predicted_len_val) shape
    final_xgboost_model_lib.evaluate_stage2_candidate / tune_xgboost_stage2_
    with_embedded_length already expect, so XGBoost's Stage 2 machinery
    doesn't need to change AT ALL to accept a non-XGBoost Stage 1 --
    only where fold_data comes from changes.
    """
    train_df, test_df, combined_features, position_dummy_cols = linmodel.build_combined_feature_pool(group)
    train_df = train_df.dropna(subset=combined_features).reset_index(drop=True)
    test_df = test_df.dropna(subset=combined_features).reset_index(drop=True)

    # The real safety check -- see module docstring. Comparing the key
    # columns row-by-row (not just row counts) catches a misalignment
    # even if both DataFrames happened to end up the same LENGTH by
    # coincidence.
    key_cols = ["Baseball Savant ID", "Years Signed"]
    if not train_df[key_cols].equals(xgb_train_df[key_cols].reset_index(drop=True)):
        raise AssertionError(f"{group}: linear model's training rows don't line up with XGBoost's own -- cannot safely attach Predicted Length")
    if not test_df[key_cols].equals(xgb_test_df[key_cols].reset_index(drop=True)):
        raise AssertionError(f"{group}: linear model's test rows don't line up with XGBoost's own -- cannot safely attach Predicted Length")

    length_train, value_train = train_df[lib.LENGTH_COL], train_df[lib.VALUE_COL]

    pruned_features, _, _ = lib.prune_correlated_features(
        train_df[combined_features], length_train, value_train, out_dir, f"{group} (linear Stage 1 sub-model)",
        correlation_threshold=0.75,
    )
    scaler = StandardScaler()
    train_scaled = pd.DataFrame(scaler.fit_transform(train_df[pruned_features]), columns=pruned_features, index=train_df.index)
    test_scaled = pd.DataFrame(scaler.transform(test_df[pruned_features]), columns=pruned_features, index=test_df.index)
    X_base_train = pd.concat([train_scaled, train_df[position_dummy_cols].reset_index(drop=True)], axis=1)
    X_base_test = pd.concat([test_scaled, test_df[position_dummy_cols].reset_index(drop=True)], axis=1)

    cv_folds = lib.get_cv_fold_indices(train_df)

    stage1_best = linmodel.tune_poisson_stage1(X_base_train, length_train, cv_folds, STAGE1_ALPHA_GRID, STAGE1_L1_RATIO_GRID)
    stage1_alpha, stage1_l1_ratio = stage1_best["alpha"], stage1_best["l1_ratio"]

    # Fold-local refit, one per CV fold -- same leakage-safety role as
    # every other Stage-1-feeds-Stage-2 structure in this project: a
    # fold's "Predicted Length" for its OWN validation rows comes from a
    # Poisson GLM that never saw those rows' true Length.
    fold_data = []
    for train_idx, val_idx in cv_folds:
        stage1_results, stage1_columns = linmodel.fit_poisson_regularized(
            X_base_train.iloc[train_idx], length_train.iloc[train_idx], stage1_alpha, stage1_l1_ratio,
        )
        predicted_len_train = linmodel.predict_poisson(stage1_results, stage1_columns, X_base_train.iloc[train_idx])
        predicted_len_val = linmodel.predict_poisson(stage1_results, stage1_columns, X_base_train.iloc[val_idx])
        fold_data.append((train_idx, val_idx, predicted_len_train, predicted_len_val))

    # Final fit on the full training set -- same two lines build_final_
    # linear_model.py itself uses to produce the Length predictions
    # already reported for that model (0.550 hitters / 0.517 pitchers).
    final_stage1_results, stage1_train_columns = linmodel.fit_poisson_regularized(X_base_train, length_train, stage1_alpha, stage1_l1_ratio)
    predicted_length_train = linmodel.predict_poisson(final_stage1_results, stage1_train_columns, X_base_train)
    predicted_length_test = linmodel.predict_poisson(final_stage1_results, stage1_train_columns, X_base_test)

    return predicted_length_train, predicted_length_test, fold_data, stage1_alpha, stage1_l1_ratio


def _full_params(chosen_hyperparameters):
    return {**xgblib.FIXED_HYPERPARAMETERS, **chosen_hyperparameters, "random_state": 42, "n_jobs": 1}


def run_group(group):
    report_lines = []

    def log(message=""):
        print(message)
        report_lines.append(message)

    log(f"\n{'=' * 70}\n{group.upper()} (XGBoost Value, linear model's own Length)\n{'=' * 70}")
    out_dir = os.path.join(OUTPUT_ROOT, group)
    os.makedirs(out_dir, exist_ok=True)

    train_df, test_df, tree_features, position_dummy_cols = xgblib.build_xgboost_feature_pool(group)
    log(f"XGBoost's own Value candidate pool: {len(tree_features)} raw performance/bio features + {len(position_dummy_cols)} Position/Role dummies")

    before_train = len(train_df)
    dropped_train = train_df[train_df[tree_features].isna().any(axis=1)]
    train_df = train_df.dropna(subset=tree_features).reset_index(drop=True)
    if not dropped_train.empty:
        log(f"REMOVED {len(dropped_train)} of {before_train} training contracts -- missing at least one feature:")
        for _, row in dropped_train.iterrows():
            log(f"  {row[lib.PLAYER_COL]}, {row['Years Signed']}")

    before_test = len(test_df)
    dropped_test = test_df[test_df[tree_features].isna().any(axis=1)]
    test_df = test_df.dropna(subset=tree_features).reset_index(drop=True)
    if not dropped_test.empty:
        log(f"REMOVED {len(dropped_test)} of {before_test} test (2026 holdout) contracts -- missing at least one feature:")
        for _, row in dropped_test.iterrows():
            log(f"  {row[lib.PLAYER_COL]}, {row['Years Signed']}")

    length_train, value_train = train_df[lib.LENGTH_COL], train_df[lib.VALUE_COL]
    length_test, value_test = test_df[lib.LENGTH_COL], test_df[lib.VALUE_COL]
    log(f"Training rows (2022-2025): {len(train_df)}  |  Test rows (2026 holdout, untouched until evaluation): {len(test_df)}")

    all_feature_cols = tree_features + position_dummy_cols
    X_base_train = train_df[all_feature_cols]
    X_base_test = test_df[all_feature_cols]
    cv_folds = lib.get_cv_fold_indices(train_df)

    # ---------------------------------------------------------------
    # Stage 1 (Length) -- NOT XGBoost. Reuses the final linear model's
    # own Poisson GLM, re-run deterministically (see module docstring).
    # ---------------------------------------------------------------
    log("\n--- Stage 1 (Length): reusing the final linear model's own Poisson GLM (no XGBoost Length model) ---")
    predicted_length_train, predicted_length_test, fold_data, stage1_alpha, stage1_l1_ratio = build_linear_length_predictions(
        group, train_df, test_df, out_dir,
    )
    log(f"Row alignment verified -- linear model's Stage 1 used alpha={stage1_alpha:.4g}, l1_ratio={stage1_l1_ratio}")

    # ---------------------------------------------------------------
    # Stage 2 (Value) -- identical machinery to build_final_xgboost_model.py's
    # own Stage 2 (RFECV on raw features, Predicted Length forced in
    # afterward, raw-vs-log(Value) comparison). The ONLY difference is
    # fold_data now comes from the linear model above instead of a
    # fold-locally-refit XGBoost Length model.
    # ---------------------------------------------------------------
    log("\n--- Stage 2 (Value): RFECV + hyperparameter tuning, raw dollars vs. log(dollars) ---")
    stage2_results = {}
    for transform_name, log_transform_flag in [("raw", False), ("log", True)]:
        rfecv_target = np.log(value_train) if log_transform_flag else value_train
        stage2_selected, _ = xgblib.run_rfecv(X_base_train, rfecv_target, cv_folds)

        best_params, best_result = xgblib.tune_xgboost_stage2_with_embedded_length(
            X_base_train, fold_data, value_train, train_df["Years Signed"], stage2_selected, log_transform_flag,
        )
        residuals = best_result["pooled_actual"] - best_result["pooled_predicted"]
        qq_r = lib.qq_correlation(residuals)
        stage2_results[transform_name] = {
            "selected_features": stage2_selected, "params": best_params, "result": best_result, "qq_correlation": qq_r,
        }
        lib.save_residual_diagnostic_plots(
            residuals, best_result["pooled_predicted"],
            os.path.join(out_dir, f"stage2_cv_residuals_{transform_name}"),
            f"{group} (XGBoost + linear Length) Stage 2 CV, {transform_name} (in-sample/CV, not holdout)",
        )
        log(f"  {transform_name:>4} dollars: {len(stage2_selected)} RFECV-selected features, "
            f"CV MSE (avg of {len(cv_folds)} folds, dollar scale)=${best_result['avg_mse']:,.0f}, "
            f"Q-Q correlation={qq_r:.4f}, hyperparameters={best_params}")

    chosen_transform = max(stage2_results, key=lambda t: stage2_results[t]["qq_correlation"])
    log(f"Chosen Value transform: {chosen_transform}")
    chosen_stage2 = stage2_results[chosen_transform]
    log_transform = chosen_transform == "log"
    stage2_selected = chosen_stage2["selected_features"]
    stage2_params = _full_params(chosen_stage2["params"])

    # ---------------------------------------------------------------
    # Final fit.
    # ---------------------------------------------------------------
    log("\n--- Final fit (full 2022-2025 training set) ---")
    stage2_train_design = X_base_train[stage2_selected].copy()
    stage2_train_design["Predicted Length"] = predicted_length_train
    stage2_test_design = X_base_test[stage2_selected].copy()
    stage2_test_design["Predicted Length"] = predicted_length_test

    final_stage2 = XGBRegressor(**stage2_params)
    fit_target_train = np.log(value_train) if log_transform else value_train
    final_stage2.fit(stage2_train_design, fit_target_train)

    if log_transform:
        final_train_residuals = fit_target_train.values - final_stage2.predict(stage2_train_design)
        smear = lib.duan_smearing_factor(final_train_residuals)
        log(f"Duan's smearing factor (from final model's own training residuals): {smear:.4f}")
        predicted_value_test = np.exp(final_stage2.predict(stage2_test_design)) * smear
    else:
        predicted_value_test = final_stage2.predict(stage2_test_design)
    predicted_value_test = lib.clip_predicted_value_to_minimum(predicted_value_test, predicted_length_test, test_df["Years Signed"])

    stage2_importance = pd.DataFrame({
        "feature": list(stage2_train_design.columns), "importance": final_stage2.feature_importances_,
    }).sort_values("importance", ascending=False)
    log("\n--- Stage 2 (Value) feature importances ---")
    log(stage2_importance.to_string(index=False))
    stage2_importance.to_csv(os.path.join(out_dir, "stage2_feature_importance.csv"), index=False)

    # ---------------------------------------------------------------
    # Evaluation -- 2026 holdout only. Length metrics here should
    # reproduce the final linear model's own Length R2 exactly (0.550
    # hitters / 0.517 pitchers), since predicted_length_test IS that
    # model's own prediction -- included mainly as a sanity check that
    # the reused Stage 1 really did reproduce correctly.
    # ---------------------------------------------------------------
    log(f"\n--- Evaluation on the 2026 holdout ({len(test_df)} contracts, never touched until now) ---")
    length_metrics = lib.evaluate_predictions(length_test, predicted_length_test)
    value_metrics = lib.evaluate_predictions(value_test, predicted_value_test)
    log(f"Length (years, reused from the linear model) -- RMSE={length_metrics['RMSE']:.3f}, MAE={length_metrics['MAE']:.3f}, R2={length_metrics['R2']:.3f}")
    log(f"Value (dollars, XGBoost) -- RMSE=${value_metrics['RMSE']:,.0f}, MAE=${value_metrics['MAE']:,.0f}, R2={value_metrics['R2']:.3f}")

    baselines = lib.naive_baselines(length_train, value_train, length_test, value_test, predicted_length_test)
    naive_value_mean_metrics = lib.evaluate_predictions(value_test, baselines["naive_value_mean_pred"])
    naive_value_aav_metrics = lib.evaluate_predictions(value_test, baselines["naive_value_aav_pred"])
    log(f"Naive baseline -- predict training-mean Value for everyone: RMSE=${naive_value_mean_metrics['RMSE']:,.0f}, R2={naive_value_mean_metrics['R2']:.3f}")
    log(f"Naive baseline -- 2026 market AAV (${baselines['market_aav_2026']:,.0f}/yr) x model's predicted Length: "
        f"RMSE=${naive_value_aav_metrics['RMSE']:,.0f}, R2={naive_value_aav_metrics['R2']:.3f}")

    lib.save_residual_diagnostic_plots(
        value_test.values - predicted_value_test, predicted_value_test,
        os.path.join(out_dir, "holdout_residuals_value"), f"{group} (XGBoost + linear Length) Value, 2026 holdout",
    )

    predictions_df = pd.DataFrame({
        "Player": test_df[lib.PLAYER_COL],
        "Actual Length": length_test.values,
        "Predicted Length (linear model)": np.round(predicted_length_test).astype(int),
        "Actual Value": value_test.values,
        "Predicted Value (XGBoost)": predicted_value_test,
    })
    predictions_df.to_csv(os.path.join(out_dir, "holdout_predictions.csv"), index=False)

    with open(os.path.join(out_dir, "summary_report.md"), "w") as f:
        f.write(f"# XGBoost Value + Linear Model's Own Length -- {group}\n\n```\n" + "\n".join(report_lines) + "\n```\n")

    return {"length_metrics": length_metrics, "value_metrics": value_metrics, "chosen_transform": chosen_transform}


def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    results = {}
    for group in ["hitters", "pitchers"]:
        results[group] = run_group(group)

    print(f"\n{'=' * 70}\nSUMMARY (XGBoost Value, linear model's own Length)\n{'=' * 70}")
    for group, result in results.items():
        print(f"{group}: Length R2={result['length_metrics']['R2']:.3f} (reused from linear model), "
              f"Value R2={result['value_metrics']['R2']:.3f} (XGBoost), transform={result['chosen_transform']}")
    print("\nFinal linear model for comparison: hitters Value R2=0.754, pitchers Value R2=0.771")
    print("Pure XGBoost (own Length) for comparison: hitters Value R2=0.537, pitchers Value R2=0.807")


if __name__ == "__main__":
    main()
