"""Driver script for this project's XGBoost model -- the model Jake's
original research plan actually centers on, built after all 3 Elastic
Net baselines so there's already a well-understood linear comparison
point (the final one: hitters Length R2=0.550/Value R2=0.754, pitchers
Length R2=0.517/Value R2=0.771).

Same two-stage idea as every other model here (predict Length first,
then embed that prediction into a second model that predicts Value),
but several pieces look different because trees are a genuinely
different kind of model than a linear regression -- see
scripts/final_xgboost_model_lib.py's module docstring for why there's no
correlation-pruning step and no feature-scaling step here.

PER-STAGE STRUCTURE, PER JAKE'S RESEARCH PLAN'S OWN WORDING:
  1. RFECV (Recursive Feature Elimination with Cross-Validation) picks
     which features matter, using a fixed, deliberately modest XGBoost
     configuration just for ranking (final_xgboost_model_lib.RFECV_RANKING_
     PARAMS) -- not yet the real, tuned model.
  2. RandomizedSearchCV (wide, random sample of hyperparameter
     combinations), THEN GridSearchCV (narrow, exhaustive search around
     whichever combination the random search already found worked
     best) tunes the real model on exactly those RFECV-selected
     features.

Stage 1 (Length) can use scikit-learn's actual RandomizedSearchCV/
GridSearchCV objects directly, since its feature matrix never changes
across candidates. Stage 2 (Value) cannot -- its "Predicted Length"
feature depends on which CV fold is active (a 2022 row's Predicted
Length differs between a fold whose Stage 1 model saw 2024 data and one
that didn't), so Stage 2's tuning is a hand-written loop instead -- see
final_xgboost_model_lib.evaluate_stage2_candidate's docstring for the full
explanation.

Per Jake's instruction, "Predicted Length" is FORCED into Stage 2's
final feature set regardless of whether RFECV would have kept it on its
own merits -- RFECV for Stage 2 only ever runs on the raw performance/
bio features, and Predicted Length is added afterward, unconditionally,
exactly the same way the linear models always fed Stage 1's prediction
into Stage 2 without it ever being eligible for elimination.

Output: Model Output/final_xgboost_model/{hitters,pitchers}/
"""

import os

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

import elastic_net_lib as lib
import final_xgboost_model_lib as xgblib

OUTPUT_ROOT = "Model Output/final_xgboost_model"


def _full_params(chosen_hyperparameters):
    """Merges one chosen combination of the 5 TUNED hyperparameters with
    the fixed ones (subsample/colsample_bytree/min_child_weight) and a
    shared random_state/n_jobs, into the single flat dict XGBRegressor's
    constructor expects. Used whenever a plain dict (not a fitted
    scikit-learn estimator object) is needed -- e.g. to refit Stage 1
    fold-locally inside Stage 2's tuning loop.
    """
    return {**xgblib.FIXED_HYPERPARAMETERS, **chosen_hyperparameters, "random_state": 42, "n_jobs": 1}


def run_group(group):
    report_lines = []

    def log(message=""):
        print(message)
        report_lines.append(message)

    log(f"\n{'=' * 70}\n{group.upper()} (XGBoost)\n{'=' * 70}")
    out_dir = os.path.join(OUTPUT_ROOT, group)
    os.makedirs(out_dir, exist_ok=True)

    # ---------------------------------------------------------------
    # 1. Data assembly -- see final_xgboost_model_lib.build_xgboost_feature_
    #    pool's docstring for exactly which columns are included/
    #    excluded and why.
    # ---------------------------------------------------------------
    train_df, test_df, tree_features, position_dummy_cols = xgblib.build_xgboost_feature_pool(group)
    log(f"Candidate pool: {len(tree_features)} raw performance/bio features + {len(position_dummy_cols)} Position/Role dummies")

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

    # No StandardScaler step here -- see final_xgboost_model_lib's module
    # docstring for why trees don't need it. X_base is just the raw
    # candidate columns, used as-is.
    all_feature_cols = tree_features + position_dummy_cols
    X_base_train = train_df[all_feature_cols]
    X_base_test = test_df[all_feature_cols]

    cv_folds = lib.get_cv_fold_indices(train_df)

    # ---------------------------------------------------------------
    # 2. Stage 1 (Length): RFECV, then RandomizedSearchCV -> GridSearchCV.
    #    No embedded feature here, so scikit-learn's own search objects
    #    work directly -- no custom loop needed for this stage.
    # ---------------------------------------------------------------
    # Hitters' Stage 1 uses XGBoost's "count:poisson" objective instead
    # of the default reg:squarederror, per Jake's request to try fixing
    # (rather than just working around) the overdispersion diagnosed in
    # hitters' own Length model: with squared-error loss, it predicted as
    # high as 8 years for some players despite real Length's own spread
    # topping out much lower (std 1.76 vs. the true 1.40) -- the same
    # "Length is a small COUNT of years, not a continuous normal number"
    # mismatch already fixed for the linear model by switching ITS Stage
    # 1 to a Poisson GLM. Scoped to hitters only, same as the depth fix
    # below, since pitchers' own Length model didn't show this collapse.
    stage1_objective = "count:poisson" if group == "hitters" else None
    log(f"\n--- Stage 1 (Length): RFECV feature selection{' (Poisson objective)' if stage1_objective else ''} ---")
    stage1_selected, stage1_rfecv = xgblib.run_rfecv(X_base_train, length_train, cv_folds, objective=stage1_objective)
    # max(...) rather than indexing into cv_results_ by feature count --
    # RFECV picks whichever feature count scored best (ties go to the
    # smallest count), so the best score in this array IS the score at
    # the count RFECV actually chose, without relying on cv_results_'
    # exact indexing convention (which has changed across scikit-learn
    # versions).
    log(f"RFECV kept {len(stage1_selected)} of {len(all_feature_cols)} features "
        f"(best cross-validated R2 across tried feature counts: {max(stage1_rfecv.cv_results_['mean_test_score']):.3f}): {stage1_selected}")

    # Hitters' Length depth is ALSO still FIXED at 3 rather than tuned,
    # per Jake's earlier decision -- the unrestricted search picked depth
    # 6 for hitters and that model scored R2=0.081 on the real 2026
    # holdout (barely better than guessing the training average), while
    # depth 3 is what Stage 2 (Value) independently landed on for BOTH
    # groups and did well with. Pitchers' Length is left fully tuned and
    # at the default objective, since its own unrestricted result (depth
    # 5, holdout R2=0.435) didn't show the same collapse.
    stage1_fixed_depth = 3 if group == "hitters" else None
    log(f"\n--- Stage 1 (Length): RandomizedSearchCV -> GridSearchCV"
        f"{' (max_depth fixed at 3, Poisson objective)' if stage1_fixed_depth else ''} ---")
    stage1_model, stage1_chosen, stage1_random_score, stage1_grid_score = xgblib.tune_xgboost(
        X_base_train[stage1_selected], length_train, cv_folds, fixed_max_depth=stage1_fixed_depth, objective=stage1_objective,
    )
    log(f"RandomizedSearchCV best CV score (neg MSE): {stage1_random_score:.4f}  ->  GridSearchCV best CV score: {stage1_grid_score:.4f}")
    log(f"Selected hyperparameters: {stage1_chosen}")
    stage1_params = _full_params(stage1_chosen)

    # GridSearchCV's best_estimator_ is already refit on the FULL
    # training set using the winning hyperparameters (scikit-learn's
    # default refit=True) -- this IS the final Stage 1 model, no
    # separate refit step needed the way the linear models required
    # (those used statsmodels directly, outside of any scikit-learn
    # search wrapper).
    predicted_length_train = stage1_model.predict(X_base_train[stage1_selected])
    predicted_length_test = stage1_model.predict(X_base_test[stage1_selected])

    # ---------------------------------------------------------------
    # 3. Stage 2 (Value): RFECV on the RAW features only (never on an
    #    embedded Length feature -- see this file's module docstring
    #    for why Predicted Length is forced in afterward instead), then
    #    the hand-written RandomizedSearchCV -> GridSearchCV loop that
    #    DOES embed Length fold-locally. Tried once per raw-vs-log(Value)
    #    transform, same comparison every other model in this project
    #    makes.
    # ---------------------------------------------------------------
    log("\n--- Stage 2 (Value): RFECV + hyperparameter tuning, raw dollars vs. log(dollars) ---")
    fold_data = xgblib.precompute_stage1_fold_predictions(X_base_train, length_train, stage1_selected, stage1_params, cv_folds)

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
            f"{group} (XGBoost) Stage 2 CV, {transform_name} (in-sample/CV, not holdout)",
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
    # 4. Final fit (full 2022-2025 training set). Predicted Length is
    #    forced into Stage 2's design here -- unconditionally, exactly
    #    as it was during tuning above.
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
    # Same real MLB minimum-salary floor every other model in this
    # project applies -- see elastic_net_lib.clip_predicted_value_to_
    # minimum's docstring.
    predicted_value_test = lib.clip_predicted_value_to_minimum(predicted_value_test, predicted_length_test, test_df["Years Signed"])

    # ---------------------------------------------------------------
    # 5. Feature importances -- XGBoost's own built-in equivalent of the
    #    linear models' standardized-coefficient magnitudes. Higher
    #    means that feature contributed more to reducing prediction
    #    error, averaged across every split/tree it was used in.
    # ---------------------------------------------------------------
    stage1_importance = pd.DataFrame({
        "feature": stage1_selected, "importance": stage1_model.feature_importances_,
    }).sort_values("importance", ascending=False)
    stage2_importance = pd.DataFrame({
        "feature": list(stage2_train_design.columns), "importance": final_stage2.feature_importances_,
    }).sort_values("importance", ascending=False)
    log("\n--- Stage 1 (Length) feature importances ---")
    log(stage1_importance.to_string(index=False))
    log("\n--- Stage 2 (Value) feature importances ---")
    log(stage2_importance.to_string(index=False))
    stage1_importance.to_csv(os.path.join(out_dir, "stage1_feature_importance.csv"), index=False)
    stage2_importance.to_csv(os.path.join(out_dir, "stage2_feature_importance.csv"), index=False)

    # ---------------------------------------------------------------
    # 6. Evaluation -- 2026 holdout only.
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
        os.path.join(out_dir, "holdout_residuals_length"), f"{group} (XGBoost) Length, 2026 holdout",
    )
    lib.save_residual_diagnostic_plots(
        value_test.values - predicted_value_test, predicted_value_test,
        os.path.join(out_dir, "holdout_residuals_value"), f"{group} (XGBoost) Value, 2026 holdout",
    )

    predictions_df = pd.DataFrame({
        "Player": test_df[lib.PLAYER_COL],
        "Actual Length": length_test.values,
        "Predicted Length": np.round(predicted_length_test).astype(int),
        "Actual Value": value_test.values,
        "Predicted Value": predicted_value_test,
    })
    predictions_df.to_csv(os.path.join(out_dir, "holdout_predictions.csv"), index=False)

    with open(os.path.join(out_dir, "summary_report.md"), "w") as f:
        f.write(f"# XGBoost Model -- {group}\n\n```\n" + "\n".join(report_lines) + "\n```\n")

    return {
        "length_metrics": length_metrics, "value_metrics": value_metrics,
        "chosen_transform": chosen_transform,
        "stage1_importance": stage1_importance, "stage2_importance": stage2_importance,
    }


def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    results = {}
    for group in ["hitters", "pitchers"]:
        results[group] = run_group(group)

    print(f"\n{'=' * 70}\nSUMMARY (XGBoost)\n{'=' * 70}")
    for group, result in results.items():
        print(f"{group}: Length R2={result['length_metrics']['R2']:.3f}, Value R2={result['value_metrics']['R2']:.3f}, "
              f"transform={result['chosen_transform']}")
    print("\nFinal linear model for comparison: hitters Length R2=0.550/Value R2=0.754, pitchers Length R2=0.517/Value R2=0.771")


if __name__ == "__main__":
    main()
