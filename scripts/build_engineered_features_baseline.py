"""Driver script for the "engineered features" Elastic Net model -- a
second, separate baseline from the one in build_elastic_net_baseline.py,
built on Jake's own hand-specified feature list (biographical terms,
fWAR, a fixed-recency-weighted 3-year average, and interaction terms)
instead of that script's correlation-clustering-pruned feature set. See
scripts/engineered_features_lib.py's module docstring for exactly what
each new feature means and where it comes from.

This file deliberately reuses scripts/elastic_net_lib.py's two-stage
CV/tuning/evaluation machinery UNCHANGED -- tune_stage2,
evaluate_stage2_candidate, refit_ols_on_selected_features,
evaluate_predictions, naive_baselines, duan_smearing_factor, the
diagnostic plots. None of that code cares what's inside the feature
matrix, only that one is provided, so only the feature ASSEMBLY step
needed to be new (see engineered_features_lib.py) -- the leakage-safe
two-stage structure, the raw-vs-log(Value) transform selection, and the
holdout evaluation are identical in spirit and mechanics to the original
baseline. Nothing in scripts/elastic_net_lib.py or
scripts/build_elastic_net_baseline.py was modified to build this.

Output goes to Model Output/engineered_features_baseline/{hitters,pitchers}/
-- a separate folder from the original baseline's output, so neither run
overwrites the other.
"""

import os

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, ElasticNetCV
from sklearn.preprocessing import StandardScaler

import elastic_net_lib as lib
import engineered_features_lib as eng

OUTPUT_ROOT = "Model Output/engineered_features_baseline"

STAGE2_ALPHA_GRID = np.logspace(-3, 1, 20)
L1_RATIO_GRID = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0]
COEFFICIENT_KEEP_THRESHOLD = 1e-6


def run_group(group):
    report_lines = []

    def log(message=""):
        print(message)
        report_lines.append(message)

    log(f"\n{'=' * 70}\n{group.upper()} (engineered features)\n{'=' * 70}")
    out_dir = os.path.join(OUTPUT_ROOT, group)
    os.makedirs(out_dir, exist_ok=True)

    # ---------------------------------------------------------------
    # 1. Data assembly -- every engineered feature from Jake's spec,
    #    built on top of elastic_net_lib's usual Age/Length/Value/
    #    Position/Years-Signed assembly. See engineered_features_lib.py
    #    for exactly how each new column is computed.
    # ---------------------------------------------------------------
    train_df, test_df, feature_columns, position_dummy_cols = eng.build_engineered_dataset(group)
    log(f"Candidate features: {len(feature_columns)} numeric (biographical/performance/fWAR/weighted/interaction) "
        f"+ {len(position_dummy_cols)} Position/Role dummies")

    # No correlation-clustering pruning here, unlike the original
    # baseline -- this feature list is deliberately hand-curated by Jake
    # (including intentionally-correlated pairs like Age/Age^2, or a
    # stat's Year-Prior value sitting right next to its own weighted-3yr
    # version), so automatically pruning it would undo the point of
    # specifying it explicitly. Elastic Net's own regularization still
    # handles whatever collinearity results internally.

    # A handful of contracts can end up with a genuinely missing
    # engineered value -- most commonly fWAR (Year Prior), if that
    # specific player-season isn't in the fWAR export FanGraphs gave for
    # some reason. Elastic Net can't fit through a blank cell, and unlike
    # the main hitting.csv/pitching.csv build scripts, this model doesn't
    # have a carry-forward rule defined for these NEW columns (Jake's
    # instruction for missing pieces of the weighted stats was
    # "renormalize," which already happened inside
    # weighted_recency_average -- this is only about a truly blank cell
    # slipping through that, e.g. a missing Year-Prior season entirely).
    # Rather than leave a partially-blank row in, any such contract is
    # dropped here, the same way irreducible gaps are handled everywhere
    # else in this project.
    before_dropna = len(train_df)
    dropped_train = train_df[train_df[feature_columns].isna().any(axis=1)]
    train_df = train_df.dropna(subset=feature_columns).reset_index(drop=True)
    if not dropped_train.empty:
        log(f"REMOVED {len(dropped_train)} of {before_dropna} training contracts -- missing at least one engineered feature:")
        for _, row in dropped_train.iterrows():
            missing_cols = [c for c in feature_columns if pd.isna(row[c])]
            log(f"  {row[lib.PLAYER_COL]}, {row['Years Signed']} -- missing {missing_cols}")

    before_dropna_test = len(test_df)
    dropped_test = test_df[test_df[feature_columns].isna().any(axis=1)]
    test_df = test_df.dropna(subset=feature_columns).reset_index(drop=True)
    if not dropped_test.empty:
        log(f"REMOVED {len(dropped_test)} of {before_dropna_test} test (2026 holdout) contracts -- missing at least one engineered feature:")
        for _, row in dropped_test.iterrows():
            missing_cols = [c for c in feature_columns if pd.isna(row[c])]
            log(f"  {row[lib.PLAYER_COL]}, {row['Years Signed']} -- missing {missing_cols}")

    length_train, value_train = train_df[lib.LENGTH_COL], train_df[lib.VALUE_COL]
    length_test, value_test = test_df[lib.LENGTH_COL], test_df[lib.VALUE_COL]
    log(f"Training rows (2022-2025): {len(train_df)}  |  Test rows (2026 holdout, untouched until evaluation): {len(test_df)}")

    # ---------------------------------------------------------------
    # 2. Standardize every numeric feature, fit on training data only.
    #    Interaction terms and Age^2 are standardized right along with
    #    everything else here -- they were built from RAW values in
    #    engineered_features_lib, exactly so this one standardization
    #    pass is the only rescaling any of them go through.
    # ---------------------------------------------------------------
    scaler = StandardScaler()
    train_scaled = pd.DataFrame(scaler.fit_transform(train_df[feature_columns]), columns=feature_columns, index=train_df.index)
    test_scaled = pd.DataFrame(scaler.transform(test_df[feature_columns]), columns=feature_columns, index=test_df.index)

    X_base_train = pd.concat([train_scaled, train_df[position_dummy_cols].reset_index(drop=True)], axis=1)
    X_base_test = pd.concat([test_scaled, test_df[position_dummy_cols].reset_index(drop=True)], axis=1)

    vif_report = lib.compute_vif(X_base_train)
    log(f"Median VIF across all {len(X_base_train.columns)} features (no pruning applied, by design -- see above): {vif_report['VIF'].median():.2f}")
    high_vif = vif_report[vif_report["VIF"] > 10]
    if not high_vif.empty:
        log(f"NOTE: {len(high_vif)} feature(s) have VIF > 10 (expected here, since several features are deliberately "
            f"near-duplicates of each other -- e.g. Age vs. Age^2, or a stat's Year-Prior vs. its own weighted-3yr "
            f"version): {high_vif['feature'].tolist()}")

    cv_folds = lib.get_cv_fold_indices(train_df)

    # ---------------------------------------------------------------
    # 3. Stage 1 (Length) hyperparameter tuning -- identical procedure to
    #    the original baseline, just on this different feature matrix.
    # ---------------------------------------------------------------
    log("\n--- Stage 1 (Length) hyperparameter tuning ---")
    stage1_cv = ElasticNetCV(l1_ratio=L1_RATIO_GRID, alphas=100, cv=cv_folds, max_iter=50_000, random_state=42)
    stage1_cv.fit(X_base_train, length_train)
    stage1_alpha, stage1_l1_ratio = float(stage1_cv.alpha_), float(stage1_cv.l1_ratio_)
    log(f"Selected: alpha={stage1_alpha:.4g}, l1_ratio={stage1_l1_ratio}")

    # ---------------------------------------------------------------
    # 4. Stage 2 (Value) hyperparameter tuning -- raw vs. log(Value),
    #    reusing elastic_net_lib.tune_stage2 exactly as-is. See that
    #    function (and build_elastic_net_baseline.py's comments) for the
    #    full explanation of the leakage-safe fold-local Stage 1 refit
    #    this relies on.
    # ---------------------------------------------------------------
    log("\n--- Stage 2 (Value) hyperparameter tuning: raw dollars vs. log(dollars) ---")
    stage2_results = {}
    for transform_name, log_transform_flag in [("raw", False), ("log", True)]:
        best = lib.tune_stage2(
            X_base_train, length_train, value_train, train_df["Years Signed"], cv_folds,
            stage1_alpha, stage1_l1_ratio, log_transform_flag,
            STAGE2_ALPHA_GRID, L1_RATIO_GRID,
        )
        residuals = best["pooled_actual"] - best["pooled_predicted"]
        qq_r = lib.qq_correlation(residuals)
        stage2_results[transform_name] = {**best, "qq_correlation": qq_r, "residuals": residuals}
        lib.save_residual_diagnostic_plots(
            residuals, best["pooled_predicted"],
            os.path.join(out_dir, f"stage2_cv_residuals_{transform_name}"),
            f"{group} (engineered) Stage 2 CV, {transform_name} (in-sample/CV, not holdout)",
        )
        log(f"  {transform_name:>4} dollars: alpha={best['alpha']:.4g}, l1_ratio={best['l1_ratio']}, "
            f"CV MSE (avg of {len(cv_folds)} folds, dollar scale)=${best['avg_mse']:,.0f}, Q-Q correlation={qq_r:.4f}")

    chosen_transform = max(stage2_results, key=lambda t: stage2_results[t]["qq_correlation"])
    log(f"Chosen Value transform: {chosen_transform}")
    chosen_stage2 = stage2_results[chosen_transform]
    log_transform = chosen_transform == "log"
    stage2_alpha, stage2_l1_ratio = chosen_stage2["alpha"], chosen_stage2["l1_ratio"]

    # ---------------------------------------------------------------
    # 5. Final fit -- identical structure to the original baseline: fit
    #    Stage 1 on the full training set, embed its predicted Length
    #    into Stage 2 (in-sample for training, out-of-sample for the
    #    2026 holdout), fit Stage 2.
    # ---------------------------------------------------------------
    log("\n--- Final fit (full 2022-2025 training set) ---")
    final_stage1 = ElasticNet(alpha=stage1_alpha, l1_ratio=stage1_l1_ratio, max_iter=50_000, random_state=42)
    final_stage1.fit(X_base_train, length_train)
    predicted_length_train = final_stage1.predict(X_base_train)
    predicted_length_test = final_stage1.predict(X_base_test)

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
    # elastic_net_lib.clip_predicted_value_to_minimum's docstring.
    predicted_value_test = lib.clip_predicted_value_to_minimum(predicted_value_test, predicted_length_test, test_df["Years Signed"])

    # ---------------------------------------------------------------
    # 6. Post-Lasso OLS refit + Elastic-Net-vs-OLS comparison -- same as
    #    the original baseline.
    # ---------------------------------------------------------------
    log("\n--- Post-Lasso OLS refit (interpretability) ---")
    stage1_selected = [f for f, c in zip(X_base_train.columns, final_stage1.coef_) if abs(c) > COEFFICIENT_KEEP_THRESHOLD]
    _, stage1_coef_table, stage1_vif, stage1_cooks = lib.refit_ols_on_selected_features(
        X_base_train, length_train, stage1_selected, train_df[lib.PLAYER_COL],
    )
    log(f"Stage 1 OLS refit retained {len(stage1_selected)} of {len(X_base_train.columns)} features:")
    log(stage1_coef_table.to_string(index=False))

    stage2_selected = [f for f, c in zip(stage2_train_design.columns, final_stage2.coef_) if abs(c) > COEFFICIENT_KEEP_THRESHOLD]
    _, stage2_coef_table, stage2_vif, stage2_cooks = lib.refit_ols_on_selected_features(
        stage2_train_design, fit_target_train, stage2_selected, train_df[lib.PLAYER_COL],
    )
    log(f"Stage 2 OLS refit retained {len(stage2_selected)} of {len(stage2_train_design.columns)} features:")
    log(stage2_coef_table.to_string(index=False))

    stage1_coef_table.to_csv(os.path.join(out_dir, "stage1_ols_coefficients.csv"), index=False)
    stage1_vif.to_csv(os.path.join(out_dir, "stage1_vif.csv"), index=False)
    stage1_cooks.to_csv(os.path.join(out_dir, "stage1_cooks_distance.csv"), index=False)
    stage2_coef_table.to_csv(os.path.join(out_dir, "stage2_ols_coefficients.csv"), index=False)
    stage2_vif.to_csv(os.path.join(out_dir, "stage2_vif.csv"), index=False)
    stage2_cooks.to_csv(os.path.join(out_dir, "stage2_cooks_distance.csv"), index=False)

    en_length_actual, en_length_pred = lib.elasticnet_oof_predictions(X_base_train, length_train, cv_folds, stage1_alpha, stage1_l1_ratio)
    ols_length_actual, ols_length_pred = lib.ols_oof_predictions(X_base_train, length_train, cv_folds, stage1_selected)
    stage1_en_cv = lib.evaluate_predictions(en_length_actual, en_length_pred)
    stage1_ols_cv = lib.evaluate_predictions(ols_length_actual, ols_length_pred)
    log(f"Stage 1 CV accuracy -- Elastic Net: {stage1_en_cv}  |  OLS refit: {stage1_ols_cv}")
    stage1_official = "OLS refit" if stage1_ols_cv["RMSE"] < stage1_en_cv["RMSE"] else "Elastic Net"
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
    # 7. Evaluation -- 2026 holdout only.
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
        os.path.join(out_dir, "holdout_residuals_length"), f"{group} (engineered) Length, 2026 holdout",
    )
    lib.save_residual_diagnostic_plots(
        value_test.values - predicted_value_test, predicted_value_test,
        os.path.join(out_dir, "holdout_residuals_value"), f"{group} (engineered) Value, 2026 holdout",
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
        f.write(f"# Engineered-Features Elastic Net -- {group}\n\n```\n" + "\n".join(report_lines) + "\n```\n")

    return {
        "length_metrics": length_metrics, "value_metrics": value_metrics,
        "stage1_official": stage1_official, "stage2_official": stage2_official,
        "chosen_transform": chosen_transform,
    }


def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    results = {}
    for group in ["hitters", "pitchers"]:
        results[group] = run_group(group)

    print(f"\n{'=' * 70}\nSUMMARY (engineered features)\n{'=' * 70}")
    for group, result in results.items():
        print(f"{group}: Length R2={result['length_metrics']['R2']:.3f}, Value R2={result['value_metrics']['R2']:.3f}, "
              f"transform={result['chosen_transform']}, official Stage1={result['stage1_official']}, official Stage2={result['stage2_official']}")


if __name__ == "__main__":
    main()
