# Engineered-Features Elastic Net -- hitters

```

======================================================================
HITTERS (engineered features)
======================================================================
Candidate features: 43 numeric (biographical/performance/fWAR/weighted/interaction) + 8 Position/Role dummies
REMOVED 2 of 174 training contracts -- missing at least one engineered feature:
  Hoskins, Rhys, 2024 -- missing ['fWAR (Year Prior)', 'Age x fWAR', 'Position_2B x fWAR', 'Position_3B x fWAR', 'Position_C x fWAR', 'Position_CF x fWAR', 'Position_DH x fWAR', 'Position_LF x fWAR', 'Position_RF x fWAR', 'Position_SS x fWAR']
  Conforto, Michael, 2023 -- missing ['fWAR (Year Prior)', 'Age x fWAR', 'Position_2B x fWAR', 'Position_3B x fWAR', 'Position_C x fWAR', 'Position_CF x fWAR', 'Position_DH x fWAR', 'Position_LF x fWAR', 'Position_RF x fWAR', 'Position_SS x fWAR']
Training rows (2022-2025): 172  |  Test rows (2026 holdout, untouched until evaluation): 39
Median VIF across all 51 features (no pruning applied, by design -- see above): 228.06
NOTE: 33 feature(s) have VIF > 10 (expected here, since several features are deliberately near-duplicates of each other -- e.g. Age vs. Age^2, or a stat's Year-Prior vs. its own weighted-3yr version): ['PA (Weighted 3yr)', 'Change in PA', 'PA (Year Prior)', 'Position_DH x DRS', 'Position_DH', 'Position_DH x fWAR', 'Age x Position_DH', 'fWAR (Year Prior)', 'Age 7/1', 'Age Squared', 'Age x fWAR', 'wRC+ (Year Prior)', 'Age x wRC+', 'Position_SS', 'Age x Position_SS', 'Position_CF', 'Position_C', 'Age x Position_CF', 'Age x Position_C', 'Position_RF', 'Position_LF', 'Age x Position_RF', 'Age x Position_LF', 'Position_2B', 'Age x Position_2B', 'Position_3B', 'Age x Position_3B', 'fWAR (Weighted 3yr)', 'DRS (Year Prior)', 'wRC+ (Weighted 3yr)', 'Position_SS x fWAR', 'DRS (Weighted 3yr)', 'xwOBA (Year Prior)']

--- Stage 1 (Length) hyperparameter tuning ---
Selected: alpha=0.2482, l1_ratio=0.7

--- Stage 2 (Value) hyperparameter tuning: raw dollars vs. log(dollars) ---
   raw dollars: alpha=3.793, l1_ratio=1.0, CV MSE (avg of 2 folds, dollar scale)=$3,875,062,777,136,678, Q-Q correlation=0.5895
   log dollars: alpha=0.2069, l1_ratio=0.99, CV MSE (avg of 2 folds, dollar scale)=$187,355,163,177,868, Q-Q correlation=0.8641
Chosen Value transform: log

--- Final fit (full 2022-2025 training set) ---
Duan's smearing factor (from final model's own training residuals): 1.3680

--- Post-Lasso OLS refit (interpretability) ---
Stage 1 OLS refit retained 9 of 51 features:
                feature  coefficient  std_err      p_value
                  const     2.104651 0.087877 4.192858e-55
                Age 7/1    -3.200488 1.513205 3.595635e-02
            Age Squared     2.807197 1.501909 6.341603e-02
     xwOBA (Year Prior)     0.189177 0.121811 1.223671e-01
      fWAR (Year Prior)     0.292721 0.308689 3.444046e-01
Peak WAR (Last 3 Years)    -0.001254 0.175914 9.943206e-01
    fWAR (Weighted 3yr)     0.885817 0.378241 2.040024e-02
     Position_LF x fWAR     0.313537 0.098833 1.809068e-03
     Position_SS x fWAR     0.393054 0.112607 6.212958e-04
      Position_2B x DRS     0.219279 0.089967 1.587883e-02
Stage 2 OLS refit retained 5 of 52 features:
             feature  coefficient  std_err       p_value
               const    14.953227 0.129486 1.738015e-160
  xwOBA (Year Prior)     0.035641 0.128682  7.821501e-01
Barrel% (Year Prior)     0.150786 0.083841  7.391883e-02
     PA (Year Prior)     0.178363 0.075219  1.887429e-02
 wRC+ (Weighted 3yr)     0.112175 0.120672  3.539382e-01
    Predicted Length     0.606818 0.054295  5.606714e-22
Stage 1 CV accuracy -- Elastic Net: {'RMSE': 1.1781338975378883, 'MAE': 0.7355762176556369, 'R2': 0.5663146604521825}  |  OLS refit: {'RMSE': 1.2618687630631873, 'MAE': 0.8110979362003721, 'R2': 0.5024762499810123}
Stage 1 'official' baseline (lower CV RMSE): Elastic Net
Stage 2 CV accuracy (dollars) -- Elastic Net: {'RMSE': 14016870.410388004, 'MAE': 8851321.235082284, 'R2': 0.9746362838242858}  |  OLS refit: {'RMSE': 99182733.97268707, 'MAE': 19110545.1074398, 'R2': -0.26993917130839495}
Stage 2 'official' baseline (lower CV RMSE): Elastic Net

--- Evaluation on the 2026 holdout (39 contracts, never touched until now) ---
Length (years) -- RMSE=0.988, MAE=0.772, R2=0.488
Value (dollars) -- RMSE=$40,600,825, MAE=$20,242,524, R2=0.534
Naive baseline -- predict training-mean Length for everyone: RMSE=1.400, R2=-0.028
Naive baseline -- predict training-mean Value for everyone: RMSE=$59,467,764, R2=-0.000
Naive baseline -- 2026 market AAV ($13,274,359/yr) x model's predicted Length: RMSE=$47,524,942, R2=0.361
```
