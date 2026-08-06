# Engineered-Features Elastic Net -- pitchers

```

======================================================================
PITCHERS (engineered features)
======================================================================
Candidate features: 22 numeric (biographical/performance/fWAR/weighted/interaction) + 2 Position/Role dummies
REMOVED 5 of 262 training contracts -- missing at least one engineered feature:
  Graveman, Kendall, 2025 -- missing ['fWAR (Year Prior)', 'Age x fWAR', 'Position_RP x fWAR', 'Position_SP x fWAR']
  Jackson, Luke, 2023 -- missing ['fWAR (Year Prior)', 'Age x fWAR', 'Position_RP x fWAR', 'Position_SP x fWAR']
  Nelson, Jimmy, 2023 -- missing ['fWAR (Year Prior)', 'Age x fWAR', 'Position_RP x fWAR', 'Position_SP x fWAR']
  Verlander, Justin, 2022 -- missing ['fWAR (Year Prior)', 'Age x fWAR', 'Position_RP x fWAR', 'Position_SP x fWAR']
  Yates, Kirby, 2022 -- missing ['fWAR (Year Prior)', 'Age x fWAR', 'Position_RP x fWAR', 'Position_SP x fWAR']
REMOVED 1 of 72 test (2026 holdout) contracts -- missing at least one engineered feature:
  Montgomery, Jordan, 2026 -- missing ['fWAR (Year Prior)', 'Age x fWAR', 'Position_RP x fWAR', 'Position_SP x fWAR']
Training rows (2022-2025): 257  |  Test rows (2026 holdout, untouched until evaluation): 71
Median VIF across all 24 features (no pruning applied, by design -- see above): 253.00
NOTE: 18 feature(s) have VIF > 10 (expected here, since several features are deliberately near-duplicates of each other -- e.g. Age vs. Age^2, or a stat's Year-Prior vs. its own weighted-3yr version): ['IP (Year Prior)', 'IP (Weighted 3yr)', 'Change in IP', 'Age 7/1', 'Age x Fastest Pitch Velocity', 'Position_SP', 'Position_RP', 'Age x Position_SP', 'Age x Position_RP', 'Age Squared', 'fWAR (Year Prior)', 'Age x xFIP', 'xFIP (Year Prior)', 'Age x fWAR', 'Fastest Pitch Velocity (Year Prior)', 'Position_SP x fWAR', 'fWAR (Weighted 3yr)', 'K%-BB% (Year Prior)']

--- Stage 1 (Length) hyperparameter tuning ---
Selected: alpha=0.002517, l1_ratio=0.3

--- Stage 2 (Value) hyperparameter tuning: raw dollars vs. log(dollars) ---
   raw dollars: alpha=0.001, l1_ratio=1.0, CV MSE (avg of 2 folds, dollar scale)=$3,657,632,766,608,685, Q-Q correlation=0.6068
   log dollars: alpha=0.006952, l1_ratio=0.9, CV MSE (avg of 2 folds, dollar scale)=$2,945,166,167,682,047, Q-Q correlation=0.5417
Chosen Value transform: raw

--- Final fit (full 2022-2025 training set) ---

--- Post-Lasso OLS refit (interpretability) ---
Stage 1 OLS refit retained 23 of 24 features:
                            feature  coefficient  std_err  p_value
                              const     2.346880 2.376898 0.324481
                            Age 7/1     6.223967 2.826431 0.028637
                        Age Squared    -0.311789 1.039547 0.764499
                Stuff+ (Year Prior)     0.085424 0.077997 0.274550
                  xFIP (Year Prior)    -0.729197 0.801998 0.364166
                  CSW% (Year Prior)    -0.125902 0.079818 0.116063
Fastest Pitch Velocity (Year Prior)     2.266308 0.708932 0.001581
                    IP (Year Prior)     0.086069 0.057604 0.136483
                  fWAR (Year Prior)     1.560381 0.915369 0.089588
            Peak WAR (Last 3 Years)    -0.070442 0.137861 0.609856
                fWAR (Weighted 3yr)     1.005424 0.309237 0.001318
                  IP (Weighted 3yr)     0.070061 0.076295 0.359413
                xFIP (Weighted 3yr)    -0.155430 0.142386 0.276129
              K%-BB% (Weighted 3yr)     0.117648 0.092875 0.206509
                       Change in IP     0.079977 0.077824 0.305165
                         Age x fWAR    -1.910722 0.801805 0.017970
                  Age x Position_RP     1.046948 1.288397 0.417275
                 Position_RP x fWAR    -0.010316 0.138797 0.940818
                  Age x Position_SP    -0.555534 1.327743 0.676035
                 Position_SP x fWAR    -0.052657 0.391486 0.893118
       Age x Fastest Pitch Velocity    -6.273630 2.109793 0.003251
                         Age x xFIP     0.730045 0.894714 0.415356
                        Position_RP    -2.072062 2.697512 0.443180
                        Position_SP     0.890317 2.804624 0.751188
Stage 2 OLS refit retained 23 of 25 features:
                            feature  coefficient    std_err  p_value
                              const  -118.321967 163.732439 0.470617
                            Age 7/1   279.374347 140.721873 0.048284
                        Age Squared     3.152280  52.404990 0.952086
                Stuff+ (Year Prior)     4.813664   8.173561 0.556478
                K%-BB% (Year Prior)    -3.521095   8.989506 0.695646
                  CSW% (Year Prior)     1.190968   6.527462 0.855384
Fastest Pitch Velocity (Year Prior)    94.093200  45.115157 0.038101
                  fWAR (Year Prior)   -34.526160  92.068874 0.707999
            Peak WAR (Last 3 Years)     3.743822   7.114163 0.599216
                fWAR (Weighted 3yr)    49.229658  49.740095 0.323329
                  IP (Weighted 3yr)    -0.218357   9.503206 0.981688
                xFIP (Weighted 3yr)     4.680435  11.189466 0.676121
              K%-BB% (Weighted 3yr)     5.255267   8.258597 0.525180
                       Change in IP     3.124188   6.815274 0.647085
                         Age x fWAR    -2.879436 104.820719 0.978108
                  Age x Position_RP   -18.242208  66.051252 0.782653
                 Position_RP x fWAR    -0.440832   6.963759 0.949579
                  Age x Position_SP  -123.109346  63.479222 0.053664
                 Position_SP x fWAR     9.044071  19.407451 0.641643
       Age x Fastest Pitch Velocity  -266.614172 121.292587 0.028926
                         Age x xFIP    -5.076587  11.221630 0.651407
                        Position_RP    42.654156 137.270024 0.756282
                        Position_SP   248.688649 136.775830 0.070314
                   Predicted Length     8.284573  48.961714 0.865782
Stage 1 CV accuracy -- Elastic Net: {'RMSE': 1.031027140248131, 'MAE': 0.6709015485907555, 'R2': 0.48519198554579324}  |  OLS refit: {'RMSE': 1.007140893878374, 'MAE': 0.6482384501481566, 'R2': 0.5087692273500348}
Stage 1 'official' baseline (lower CV RMSE): OLS refit
Stage 2 CV accuracy (dollars) -- Elastic Net: {'RMSE': 59757727.90455543, 'MAE': 23028078.40551855, 'R2': 0.3112935699590478}  |  OLS refit: {'RMSE': 59729467.080926076, 'MAE': 23064733.673753433, 'R2': 0.31194482660094414}
Stage 2 'official' baseline (lower CV RMSE): OLS refit

--- Evaluation on the 2026 holdout (71 contracts, never touched until now) ---
Length (years) -- RMSE=0.752, MAE=0.581, R2=0.440
Value (dollars) -- RMSE=$24,502,986, MAE=$18,460,874, R2=0.443
Naive baseline -- predict training-mean Length for everyone: RMSE=1.043, R2=-0.077
Naive baseline -- predict training-mean Value for everyone: RMSE=$33,515,841, R2=-0.043
Naive baseline -- 2026 market AAV ($8,852,347/yr) x model's predicted Length: RMSE=$27,055,431, R2=0.320
```
