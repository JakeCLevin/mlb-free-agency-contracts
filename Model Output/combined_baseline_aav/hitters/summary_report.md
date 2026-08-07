# Combined Model (AAV x Length) -- hitters

```

======================================================================
HITTERS (combined, AAV x Length)
======================================================================
Combined candidate pool before pruning: 64 numeric features + 8 Position/Role dummies
REMOVED 2 of 174 training contracts -- missing at least one feature:
  Hoskins, Rhys, 2024
  Conforto, Michael, 2023
Training rows (2022-2025): 172  |  Test rows (2026 holdout, untouched until evaluation): 39
Stage 2 target is now AAV (dollars/year), computed as Value / real Length -- training AAV range $761,857 to $51,634,855

--- Feature pruning (correlation clustering, training data only) ---
Correlation cutoff used: |r| = 0.75
Cluster-count sensitivity: {0.7: 33, 0.75: 36, 0.8: 39}
Kept 36 of 64 candidate features: ['Age x Position_DH', 'Position_DH x fWAR', 'Age x Position_C', 'Position_C x fWAR', 'Position_CF x fWAR', 'Age 7/1', 'BsR (Year Prior)', 'Position_SS x fWAR', 'Age x Position_RF', 'Age x Position_2B', 'BB% (Year Prior)', 'GB% (Year Prior)', 'K% (Year Prior)', 'wRC+ (Weighted 3yr)', 'xwOBA (Year Prior)', 'xwOBAcon (Year Prior)', 'HR/FB% (Year Prior)', 'PA (Year Prior)', 'fWAR (Weighted 3yr)', 'Peak WAR (Last 3 Years)', 'Change in PA', 'DRS (Weighted 3yr)', 'DRS (3yr Avg)', 'FRV (Year Prior)', 'FRV (3yr Avg)', 'Position_C x DRS', 'Position_SS x DRS', 'Position_CF x DRS', 'Position_2B x DRS', 'Position_RF x DRS', 'Age x Position_3B', 'Position_3B x DRS', 'Age x Position_LF', 'Position_LF x fWAR', 'Position_LF x DRS', 'Position_DH x DRS']
Median VIF after pruning: 5.94
NOTE: 20 feature(s) still have VIF > 10 after pruning: ['Age x Position_DH', 'Position_DH x fWAR', 'Position_DH x DRS', 'Position_DH', 'Position_LF', 'Age x Position_LF', 'Position_C', 'Age x Position_C', 'Position_RF', 'Age x Position_RF', 'Position_2B', 'Age x Position_2B', 'Position_3B', 'Age x Position_3B', 'xwOBA (Year Prior)', 'xwOBAcon (Year Prior)', 'K% (Year Prior)', 'DRS (Weighted 3yr)', 'fWAR (Weighted 3yr)', 'DRS (3yr Avg)']

--- Stage 1 (Length) hyperparameter tuning: Elastic-Net-penalized Poisson GLM ---
Selected (one-SE rule): alpha=0.3728, l1_ratio=0.7, CV MSE=0.6545 (SE=0.2462)

--- Stage 2 (AAV) hyperparameter tuning: raw dollars/year vs. log(dollars/year) ---
   raw dollars/yr (plain CV-minimum): alpha=0.1274, l1_ratio=1.0, CV MSE (avg of 2 folds, AAV dollar scale)=$18,561,882,584,540 (SE=$879,257,018,209), Q-Q correlation=0.9650
   log dollars/yr (plain CV-minimum): alpha=0.001, l1_ratio=0.1, CV MSE (avg of 2 folds, AAV dollar scale)=$21,821,218,374,071 (SE=$1,227,324,719,831), Q-Q correlation=0.9821
Chosen AAV transform: log

--- Final fit (full 2022-2025 training set) ---
Duan's smearing factor (from final model's own training residuals): 1.1019

--- Post-selection refits (interpretability) ---
Stage 1 (Poisson) refit retained 5 of 44 features:
            feature  coefficient  std_err      p_value
              const     0.537061 0.061226 1.757618e-18
            Age 7/1    -0.248677 0.066419 1.810571e-04
 Position_SS x fWAR     0.088145 0.039903 2.717414e-02
wRC+ (Weighted 3yr)     0.143022 0.120376 2.347848e-01
 xwOBA (Year Prior)     0.032976 0.099572 7.405105e-01
fWAR (Weighted 3yr)     0.264567 0.073866 3.413262e-04
Stage 2 (AAV) OLS refit retained 44 of 45 features:
                feature  coefficient  std_err      p_value
                  const    16.317595 0.835398 4.477441e-40
      Age x Position_DH    -0.072012 0.062730 2.531435e-01
     Position_DH x fWAR     0.074177 0.058280 2.054225e-01
       Age x Position_C    -0.844448 0.701647 2.310131e-01
      Position_C x fWAR    -0.138737 0.071365 5.410218e-02
     Position_CF x fWAR    -0.008860 0.093569 9.247106e-01
                Age 7/1    -0.230040 0.091532 1.321445e-02
       BsR (Year Prior)    -0.060131 0.061002 3.261443e-01
     Position_SS x fWAR     0.080340 0.115420 4.876592e-01
      Age x Position_RF    -0.232125 0.678404 7.327929e-01
      Age x Position_2B     0.991727 0.579033 8.920247e-02
       BB% (Year Prior)     0.033898 0.095611 7.235220e-01
       GB% (Year Prior)    -0.074240 0.050299 1.424296e-01
        K% (Year Prior)    -0.191880 0.203598 3.477523e-01
    wRC+ (Weighted 3yr)     0.031988 0.121924 7.934676e-01
     xwOBA (Year Prior)    -0.095739 0.344333 7.814323e-01
  xwOBAcon (Year Prior)     0.293170 0.334502 3.824479e-01
    HR/FB% (Year Prior)     0.014903 0.081400 8.550256e-01
        PA (Year Prior)     0.093235 0.083799 2.679822e-01
    fWAR (Weighted 3yr)     0.820283 0.190367 3.256725e-05
Peak WAR (Last 3 Years)     0.072717 0.095863 4.495243e-01
           Change in PA     0.053417 0.059984 3.748758e-01
     DRS (Weighted 3yr)    -0.117564 0.163674 4.739049e-01
          DRS (3yr Avg)     0.171966 0.138480 2.165957e-01
       FRV (Year Prior)    -0.098709 0.083537 2.395654e-01
          FRV (3yr Avg)    -0.033090 0.104733 7.525636e-01
       Position_C x DRS     0.058988 0.067086 3.809048e-01
      Position_SS x DRS     0.057679 0.074636 4.410762e-01
      Position_CF x DRS     0.028655 0.051211 5.767663e-01
      Position_2B x DRS    -0.005329 0.056453 9.249442e-01
      Position_RF x DRS     0.047106 0.052131 3.679177e-01
      Age x Position_3B     0.085616 0.510407 8.670544e-01
      Position_3B x DRS     0.040497 0.052973 4.459965e-01
      Age x Position_LF    -0.168599 0.711865 8.131620e-01
     Position_LF x fWAR     0.025733 0.084006 7.598583e-01
      Position_LF x DRS    -0.003552 0.053477 9.471530e-01
      Position_DH x DRS     0.006917 0.045239 8.787163e-01
            Position_2B    -3.537327 1.869441 6.074294e-02
            Position_3B    -0.658885 1.593935 6.800329e-01
             Position_C     2.685278 1.944363 1.696863e-01
            Position_CF     0.045657 0.234955 8.462334e-01
            Position_LF     0.328795 2.297728 8.864415e-01
            Position_RF     0.916343 2.180090 6.749596e-01
            Position_SS    -0.243148 0.302714 4.233458e-01
       Predicted Length    -0.341349 0.104411 1.387678e-03
Stage 1 CV accuracy -- regularized Poisson: {'RMSE': 0.8237128365050561, 'MAE': 0.5500448444555439, 'R2': 0.7879993923724892}  |  unregularized refit: {'RMSE': 0.7814404226911864, 'MAE': 0.5819556950494409, 'R2': 0.8092005214467051}
Stage 1 'official' baseline (lower CV RMSE): unregularized refit
Stage 2 CV accuracy (AAV, dollars/yr) -- Elastic Net: {'RMSE': 4684117.5658952035, 'MAE': 3380989.925242448, 'R2': 0.7246970088870209}  |  OLS refit: {'RMSE': 6166887.318521408, 'MAE': 4297801.759274085, 'R2': 0.5228143418720914}
Stage 2 'official' baseline (lower CV RMSE): Elastic Net

--- Evaluation on the 2026 holdout (39 contracts, never touched until now) ---
Length (years) -- RMSE=0.926, MAE=0.623, R2=0.550
AAV (dollars/yr, diagnostic only) -- RMSE=$14,671,275, MAE=$5,767,298, R2=-0.303
Value (dollars, predicted AAV x predicted Length) -- RMSE=$42,404,172, MAE=$17,972,812, R2=0.492
Naive baseline -- predict training-mean Length for everyone: RMSE=1.400, R2=-0.028
Naive baseline -- predict training-mean Value for everyone: RMSE=$59,467,764, R2=-0.000
Naive baseline -- 2026 market AAV ($13,274,359/yr) x model's predicted Length (same structure as this model, but a flat market AAV instead of a per-player predicted one): RMSE=$52,243,633, R2=0.228
```
