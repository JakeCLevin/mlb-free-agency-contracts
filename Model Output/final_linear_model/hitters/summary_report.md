# Combined Model -- hitters

```

======================================================================
HITTERS (combined)
======================================================================
Combined candidate pool before pruning: 64 numeric features + 8 Position/Role dummies
REMOVED 2 of 174 training contracts -- missing at least one feature:
  Hoskins, Rhys, 2024
  Conforto, Michael, 2023
Training rows (2022-2025): 172  |  Test rows (2026 holdout, untouched until evaluation): 39

--- Feature pruning (correlation clustering, training data only) ---
Correlation cutoff used: |r| = 0.75 (tightened from the original baseline's 0.85 -- see comment above)
Cluster-count sensitivity: {0.7: 33, 0.75: 36, 0.8: 39}
Kept 36 of 64 candidate features: ['Age x Position_DH', 'Position_DH x fWAR', 'Age x Position_C', 'Position_C x fWAR', 'Position_CF x fWAR', 'Age 7/1', 'BsR (Year Prior)', 'Position_SS x fWAR', 'Age x Position_RF', 'Age x Position_2B', 'BB% (Year Prior)', 'GB% (Year Prior)', 'K% (Year Prior)', 'wRC+ (Weighted 3yr)', 'xwOBA (Year Prior)', 'xwOBAcon (Year Prior)', 'HR/FB% (Year Prior)', 'PA (Year Prior)', 'fWAR (Weighted 3yr)', 'Peak WAR (Last 3 Years)', 'Change in PA', 'DRS (Weighted 3yr)', 'DRS (3yr Avg)', 'FRV (Year Prior)', 'FRV (3yr Avg)', 'Position_C x DRS', 'Position_SS x DRS', 'Position_CF x DRS', 'Position_2B x DRS', 'Position_RF x DRS', 'Age x Position_3B', 'Position_3B x DRS', 'Age x Position_LF', 'Position_LF x fWAR', 'Position_LF x DRS', 'Position_DH x DRS']
Median VIF after pruning: 5.94
NOTE: 20 feature(s) still have VIF > 10 after pruning: ['Age x Position_DH', 'Position_DH x fWAR', 'Position_DH x DRS', 'Position_DH', 'Position_LF', 'Age x Position_LF', 'Position_C', 'Age x Position_C', 'Position_RF', 'Age x Position_RF', 'Position_2B', 'Age x Position_2B', 'Position_3B', 'Age x Position_3B', 'xwOBA (Year Prior)', 'xwOBAcon (Year Prior)', 'K% (Year Prior)', 'DRS (Weighted 3yr)', 'fWAR (Weighted 3yr)', 'DRS (3yr Avg)']

--- Stage 1 (Length) hyperparameter tuning: Elastic-Net-penalized Poisson GLM ---
Selected (one-SE rule): alpha=0.3728, l1_ratio=0.7, CV MSE=0.6545 (SE=0.2462)

--- Stage 2 (Value) hyperparameter tuning: raw dollars vs. log(dollars) ---
   raw dollars (plain CV-minimum): alpha=3.793, l1_ratio=1.0, CV MSE (avg of 2 folds, dollar scale)=$1,925,528,470,960,543 (SE=$1,484,965,431,982,967), Q-Q correlation=0.5854
   log dollars (plain CV-minimum): alpha=0.01129, l1_ratio=0.9, CV MSE (avg of 2 folds, dollar scale)=$100,264,868,612,442 (SE=$28,448,514,962,405), Q-Q correlation=0.9533
Chosen Value transform: log

--- Final fit (full 2022-2025 training set) ---
Duan's smearing factor (from final model's own training residuals): 1.2000

--- Post-selection refits (interpretability) ---
Stage 1 (Poisson) refit retained 5 of 44 features:
            feature  coefficient  std_err      p_value
              const     0.537061 0.061226 1.757618e-18
            Age 7/1    -0.248677 0.066419 1.810571e-04
 Position_SS x fWAR     0.088145 0.039903 2.717414e-02
wRC+ (Weighted 3yr)     0.143022 0.120376 2.347848e-01
 xwOBA (Year Prior)     0.032976 0.099572 7.405105e-01
fWAR (Weighted 3yr)     0.264567 0.073866 3.413262e-04
Stage 2 OLS refit retained 30 of 45 features:
            feature  coefficient  std_err       p_value
              const    16.850927 0.183720 1.358950e-127
  Age x Position_DH    -0.017262 0.076357  8.214720e-01
 Position_DH x fWAR     0.015649 0.073160  8.309384e-01
   Age x Position_C     0.201680 0.108912  6.614966e-02
  Position_C x fWAR    -0.100240 0.088012  2.566613e-01
            Age 7/1    -0.396119 0.069508  6.783488e-08
   BsR (Year Prior)    -0.049667 0.070564  4.826830e-01
 Position_SS x fWAR     0.102342 0.073074  1.635562e-01
  Age x Position_RF     0.082970 0.061853  1.819451e-01
  Age x Position_2B    -0.115694 0.063874  7.222554e-02
   BB% (Year Prior)    -0.024719 0.070416  7.260831e-01
   GB% (Year Prior)    -0.059533 0.063956  3.535224e-01
    K% (Year Prior)    -0.084570 0.084880  3.207838e-01
wRC+ (Weighted 3yr)     0.022944 0.149512  8.782534e-01
 xwOBA (Year Prior)     0.247280 0.143020  8.599949e-02
HR/FB% (Year Prior)     0.107883 0.100438  2.846032e-01
    PA (Year Prior)     0.077445 0.102307  4.503214e-01
fWAR (Weighted 3yr)     1.282125 0.209253  8.446784e-09
       Change in PA     0.109380 0.072698  1.346666e-01
      DRS (3yr Avg)     0.114831 0.074825  1.271105e-01
   FRV (Year Prior)    -0.191421 0.082464  2.170561e-02
   Position_C x DRS     0.053342 0.065401  4.160900e-01
  Position_CF x DRS    -0.036992 0.058838  5.305508e-01
  Position_2B x DRS     0.065712 0.056073  2.432095e-01
  Position_RF x DRS    -0.011889 0.060138  8.435730e-01
  Age x Position_3B    -0.090254 0.068723  1.912136e-01
  Position_3B x DRS     0.040177 0.061139  5.121622e-01
  Age x Position_LF    -0.060281 0.063957  3.475412e-01
  Position_LF x DRS     0.024388 0.057272  6.708901e-01
  Position_DH x DRS    -0.020201 0.058372  7.298047e-01
   Predicted Length    -0.345225 0.097765  5.594292e-04
Stage 1 CV accuracy -- regularized Poisson: {'RMSE': 0.8237128365050561, 'MAE': 0.5500448444555439, 'R2': 0.7879993923724892}  |  unregularized refit: {'RMSE': 0.7814404226911864, 'MAE': 0.5819556950494409, 'R2': 0.8092005214467051}
Stage 1 'official' baseline (lower CV RMSE): unregularized refit
Stage 2 CV accuracy (dollars) -- Elastic Net: {'RMSE': 9873672.251906104, 'MAE': 6613628.239723275, 'R2': 0.9874145664052459}  |  OLS refit: {'RMSE': 195472197.00886008, 'MAE': 28988864.96362744, 'R2': -3.9326551786630537}
Stage 2 'official' baseline (lower CV RMSE): Elastic Net

--- Evaluation on the 2026 holdout (39 contracts, never touched until now) ---
Length (years) -- RMSE=0.926, MAE=0.623, R2=0.550
Value (dollars) -- RMSE=$29,495,604, MAE=$15,805,849, R2=0.754
Naive baseline -- predict training-mean Length for everyone: RMSE=1.400, R2=-0.028
Naive baseline -- predict training-mean Value for everyone: RMSE=$59,467,764, R2=-0.000
Naive baseline -- 2026 market AAV ($13,274,359/yr) x model's predicted Length: RMSE=$52,243,633, R2=0.228
```
