"""Driver script for the Elastic Net baseline model -- Jake's spec (full
text recovered from the raw session transcript, see docs/decision-log.md
and /Users/jake/.claude/plans/golden-questing-church.md for the plan this
was built from). Builds Stage 1 (contract Length) and Stage 2 (contract
Value, using Stage 1's predicted Length as an input) separately for
hitters and pitchers -- 4 models total. All the actual modeling logic
(data loading, feature pruning, the two-stage CV procedure, diagnostics)
lives in scripts/elastic_net_lib.py, which this file imports and calls
once per position group. See that file's module docstring for definitions
of every statistics/ML term used in these comments.

Output: everything gets both printed to the console AND saved into
Model Output/elastic_net_baseline/{hitters,pitchers}/ -- plots (PNG),
tables (CSV), and one combined summary_report.md per group, so the full
result persists after the terminal closes.

THE MOST IMPORTANT THING IN THIS FILE: how Stage 1's predicted Length gets
fed into Stage 2 without leaking information. Search this file for
"LEAKAGE" to find the exact spot this is handled -- Jake's spec calls this
"the most important leakage risk in this whole pipeline."
"""

import os

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, ElasticNetCV
from sklearn.preprocessing import StandardScaler

import elastic_net_lib as lib

# Candidate values Stage 2's manual grid search picks from (see
# elastic_net_lib.tune_stage2). Stage 1 doesn't need its own explicit
# alpha grid -- ElasticNetCV generates its own path of 100 alpha values
# automatically for each l1_ratio candidate, which is simpler and just as
# valid for Stage 1 since its feature matrix doesn't change per fold the
# way Stage 2's does.
STAGE2_ALPHA_GRID = np.logspace(-3, 1, 20)
L1_RATIO_GRID = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0]

# A coefficient this close to zero is treated as "Elastic Net dropped
# this feature" for the post-Lasso OLS refit -- coordinate descent (the
# algorithm behind ElasticNet) can leave a coefficient at something like
# 1e-9 instead of an exact 0 due to floating-point arithmetic, so a small
# tolerance is used instead of checking for literal zero.
COEFFICIENT_KEEP_THRESHOLD = 1e-6


def run_group(group):
    """Runs the entire pipeline (pruning -> tuning -> final fit ->
    interpretability refit -> holdout evaluation) for one position group
    ("hitters" or "pitchers"), printing a full report and saving every
    plot/table this produces.
    """
    report_lines = []

    def log(message=""):
        """Prints to the console AND appends to this group's saved
        summary report, so nothing here only exists in a terminal that
        eventually scrolls away or closes.
        """
        print(message)
        report_lines.append(message)

    log(f"\n{'=' * 70}\n{group.upper()}\n{'=' * 70}")
    out_dir = os.path.join(lib.OUTPUT_ROOT, group)
    os.makedirs(out_dir, exist_ok=True)

    # ---------------------------------------------------------------
    # 1. Data assembly
    # ---------------------------------------------------------------
    data = lib.load_group_data(group)
    train_df, test_df = data["train_df"], data["test_df"]
    numeric_features, position_dummy_cols = data["numeric_features"], data["position_dummy_cols"]

    length_train, value_train = train_df[lib.LENGTH_COL], train_df[lib.VALUE_COL]
    length_test, value_test = test_df[lib.LENGTH_COL], test_df[lib.VALUE_COL]

    log(f"Training rows (2022-2025): {len(train_df)}  |  Test rows (2026 holdout, untouched until evaluation): {len(test_df)}")
    log(f"Candidate features before pruning: {len(numeric_features)} numeric + {len(position_dummy_cols)} Position/Role dummies")

    # ---------------------------------------------------------------
    # 2. Feature pruning -- fit ONCE on the 2022-2025 training set,
    #    reused for both stages and every CV fold (an explicitly-noted
    #    simplification, per the spec). Position dummies are NOT part of
    #    this step -- the spec scopes correlation pruning to "age + every
    #    performance metric," not categoricals.
    # ---------------------------------------------------------------
    log("\n--- Feature pruning (correlation clustering, training data only) ---")
    pruned_features, pruning_report, cluster_sensitivity = lib.prune_correlated_features(
        train_df[numeric_features], length_train, value_train, out_dir, group,
    )
    log(f"Cluster-count sensitivity at |r| = 0.80/0.85/0.90: {cluster_sensitivity}")
    log(f"Kept {len(pruned_features)} of {len(numeric_features)} candidate numeric features: {pruned_features}")
    pruning_report.to_string()  # (full detail already saved to feature_pruning_report.csv)

    # ---------------------------------------------------------------
    # 3. Standardize the SURVIVING numeric features, fit on training
    #    data only (per spec: "using statistics computed from the
    #    training set only"). Position dummies are already 0/1 and don't
    #    get scaled -- standardizing a binary indicator doesn't mean
    #    anything and would just relabel its two values.
    # ---------------------------------------------------------------
    scaler = StandardScaler()
    train_scaled = pd.DataFrame(scaler.fit_transform(train_df[pruned_features]), columns=pruned_features, index=train_df.index)
    test_scaled = pd.DataFrame(scaler.transform(test_df[pruned_features]), columns=pruned_features, index=test_df.index)

    X_base_train = pd.concat([train_scaled, train_df[position_dummy_cols].reset_index(drop=True)], axis=1)
    X_base_test = pd.concat([test_scaled, test_df[position_dummy_cols].reset_index(drop=True)], axis=1)

    vif_before_pruning = lib.compute_vif(train_df[numeric_features])
    vif_after_pruning = lib.compute_vif(X_base_train[pruned_features])
    log(f"Median VIF before pruning: {vif_before_pruning['VIF'].median():.2f}  ->  after pruning: {vif_after_pruning['VIF'].median():.2f}")
    still_high_vif = vif_after_pruning[vif_after_pruning["VIF"] > 10]
    if not still_high_vif.empty:
        log(f"NOTE: {len(still_high_vif)} feature(s) still have VIF > 10 after pruning: {still_high_vif['feature'].tolist()}")

    cv_folds = lib.get_cv_fold_indices(train_df)

    # ---------------------------------------------------------------
    # 4. Stage 1 (Length) hyperparameter tuning.
    # ---------------------------------------------------------------
    log("\n--- Stage 1 (Length) hyperparameter tuning ---")
    # alphas=100 means "try 100 automatically-chosen alpha values" here --
    # newer scikit-learn versions renamed this parameter from the older
    # `n_alphas` to just `alphas` (which also accepts an explicit list of
    # alpha values instead of a count, if you wanted to hand-pick them).
    stage1_cv = ElasticNetCV(l1_ratio=L1_RATIO_GRID, alphas=100, cv=cv_folds, max_iter=50_000, random_state=42)
    stage1_cv.fit(X_base_train, length_train)
    stage1_alpha, stage1_l1_ratio = float(stage1_cv.alpha_), float(stage1_cv.l1_ratio_)
    log(f"Selected: alpha={stage1_alpha:.4g}, l1_ratio={stage1_l1_ratio}")

    length_skew = length_train.skew()
    log(f"Length skew (training): {length_skew:.3f} -- {'notable, but per spec only Value requires a mandatory dual-fit; Length keeps its raw scale here since a log version would not obviously help a mild skew like this' if abs(length_skew) <= 1 else 'notable enough that a log(Length) version would be worth comparing in a future iteration'}")

    # ---------------------------------------------------------------
    # 5. Stage 2 (Value) hyperparameter tuning -- run in full for BOTH
    #    the raw-dollar and log-dollar versions of the target, each
    #    getting its own complete grid search. This is where the
    #    two-stage LEAKAGE handling actually happens (inside
    #    lib.tune_stage2 / lib.evaluate_stage2_candidate): for every
    #    candidate (alpha, l1_ratio) and every CV fold, Stage 1 is
    #    refit using ONLY that fold's training rows, then used to
    #    predict Length for that fold's validation rows -- genuinely
    #    out-of-fold, never from a Stage 1 model that already saw those
    #    rows' true Length. Only after that is Stage 2 fit/scored. See
    #    elastic_net_lib.py's _fit_stage1_fold and
    #    evaluate_stage2_candidate for the exact mechanics, and this
    #    file's module docstring for why using Stage 1's IN-SAMPLE
    #    predictions for a fold's own TRAINING rows (as opposed to its
    #    validation rows) is fine, not a leakage shortcut.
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
            f"{group} Stage 2 CV, {transform_name} (in-sample/CV, not holdout)",
        )
        log(f"  {transform_name:>4} dollars: alpha={best['alpha']:.4g}, l1_ratio={best['l1_ratio']}, "
            f"CV MSE (avg of {len(cv_folds)} folds, dollar scale)=${best['avg_mse']:,.0f}, Q-Q correlation={qq_r:.4f}")

    chosen_transform = max(stage2_results, key=lambda t: stage2_results[t]["qq_correlation"])
    log(f"Chosen Value transform: {chosen_transform} -- higher Q-Q correlation means the out-of-fold residuals "
        f"look more like a normal distribution, which is what 'better-behaved' means here (never decided using "
        f"the 2026 holdout, which stays untouched until final evaluation below).")
    chosen_stage2 = stage2_results[chosen_transform]
    log_transform = chosen_transform == "log"
    stage2_alpha, stage2_l1_ratio = chosen_stage2["alpha"], chosen_stage2["l1_ratio"]

    # ---------------------------------------------------------------
    # 6. Final fit -- refit Stage 1 and Stage 2 on the ENTIRE 2022-2025
    #    training set (not just one fold), then generate Stage 1's
    #    predictions for the true 2026 holdout and feed those into the
    #    final Stage 2 model. This in-sample-Stage-1-into-Stage-2 setup
    #    for the training data is intentional here, not an oversight --
    #    it's exactly what a real deployment looks like (an upcoming
    #    free agent doesn't have an "out-of-fold" Length, only Stage 1's
    #    forecast), which is why training has to match it.
    # ---------------------------------------------------------------
    log("\n--- Final fit (full 2022-2025 training set) ---")
    final_stage1 = ElasticNet(alpha=stage1_alpha, l1_ratio=stage1_l1_ratio, max_iter=50_000, random_state=42)
    final_stage1.fit(X_base_train, length_train)
    predicted_length_train = final_stage1.predict(X_base_train)  # in-sample -- becomes Stage 2's training feature
    predicted_length_test = final_stage1.predict(X_base_test)  # true out-of-sample -- becomes Stage 2's test-time feature

    stage2_train_design = X_base_train.copy()
    stage2_train_design["Predicted Length"] = predicted_length_train
    stage2_test_design = X_base_test.copy()
    stage2_test_design["Predicted Length"] = predicted_length_test

    # If the raw (non-logged) transform was chosen, the model is fit on
    # value_train / RAW_DOLLAR_SCALE (millions of dollars, not raw
    # dollars) -- see RAW_DOLLAR_SCALE's comment in elastic_net_lib.py for
    # why fitting directly on numbers in the hundreds of millions makes
    # ElasticNet's solver fail to converge. fit_target_train is what
    # final_stage2 is ACTUALLY fit on, so the post-Lasso OLS refit below
    # (which reuses fit_target_train) stays on the exact same scale as
    # the Elastic Net model it's meant to reproduce/compare against.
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
    # few of the cheapest contracts).
    predicted_value_test = lib.clip_predicted_value_to_minimum(predicted_value_test, predicted_length_test, test_df["Years Signed"])

    # ---------------------------------------------------------------
    # 7. Post-Lasso OLS refits, for interpretable coefficients/SEs/VIFs,
    #    and to decide whether pure Elastic Net or the OLS refit
    #    generalizes better (Jake's spec: report both, use whichever is
    #    better as the "official" baseline).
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

    log("Top 5 most influential training contracts (Cook's distance), Stage 1:")
    log(stage1_cooks.head(5).to_string(index=False))
    log("Top 5 most influential training contracts (Cook's distance), Stage 2:")
    log(stage2_cooks.head(5).to_string(index=False))

    # Compare pure Elastic Net vs. OLS refit, both scored out-of-fold on
    # the SAME 2 CV folds, to decide which one generalizes better.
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
    # 8. Evaluation -- 2026 holdout ONLY, clearly separated from every
    #    CV/in-sample number reported above.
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
    if length_metrics["RMSE"] >= naive_length_metrics["RMSE"]:
        log("NOTE: the Length model did NOT beat the naive mean-Length baseline on the 2026 holdout.")
    if value_metrics["RMSE"] >= min(naive_value_mean_metrics["RMSE"], naive_value_aav_metrics["RMSE"]):
        log("NOTE: the Value model did NOT beat both naive Value baselines on the 2026 holdout.")

    # Holdout residual diagnostics (separate from the CV-based ones
    # above, which only existed to choose the raw-vs-log transform).
    lib.save_residual_diagnostic_plots(
        length_test.values - predicted_length_test, predicted_length_test,
        os.path.join(out_dir, "holdout_residuals_length"), f"{group} Length, 2026 holdout",
    )
    lib.save_residual_diagnostic_plots(
        value_test.values - predicted_value_test, predicted_value_test,
        os.path.join(out_dir, "holdout_residuals_value"), f"{group} Value, 2026 holdout",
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
        f.write(f"# Elastic Net Baseline -- {group}\n\n```\n" + "\n".join(report_lines) + "\n```\n")

    return {
        "length_metrics": length_metrics, "value_metrics": value_metrics,
        "stage1_official": stage1_official, "stage2_official": stage2_official,
        "chosen_transform": chosen_transform,
    }


def main():
    os.makedirs(lib.OUTPUT_ROOT, exist_ok=True)
    results = {}
    for group in ["hitters", "pitchers"]:
        results[group] = run_group(group)

    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    for group, result in results.items():
        print(f"{group}: Length R2={result['length_metrics']['R2']:.3f}, Value R2={result['value_metrics']['R2']:.3f}, "
              f"transform={result['chosen_transform']}, official Stage1={result['stage1_official']}, official Stage2={result['stage2_official']}")


if __name__ == "__main__":
    main()
