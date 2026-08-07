# Combined Model (AAV x Length) -- pitchers

```

======================================================================
PITCHERS (combined, AAV x Length)
======================================================================
Combined candidate pool before pruning: 43 numeric features + 2 Position/Role dummies
REMOVED 5 of 262 training contracts -- missing at least one feature:
  Graveman, Kendall, 2025
  Jackson, Luke, 2023
  Nelson, Jimmy, 2023
  Verlander, Justin, 2022
  Yates, Kirby, 2022
REMOVED 1 of 72 test (2026 holdout) contracts -- missing at least one feature:
  Montgomery, Jordan, 2026
Training rows (2022-2025): 257  |  Test rows (2026 holdout, untouched until evaluation): 71
Stage 2 target is now AAV (dollars/year), computed as Value / real Length -- training AAV range $742,609 to $72,067,510

--- Feature pruning (correlation clustering, training data only) ---
Correlation cutoff used: |r| = 0.75
Cluster-count sensitivity: {0.7: 19, 0.75: 22, 0.8: 27}
Kept 22 of 43 candidate features: ['Age 7/1', 'fWAR (Weighted 3yr)', 'IP (Weighted 3yr)', 'Age x Position_RP', 'Position_RP x fWAR', 'Change in IP', 'Whiff% (Year Prior)', 'CSW% (3yr Avg)', 'xFIP (3yr Avg)', 'Age x xFIP', 'K%-BB% (Weighted 3yr)', 'xwOBA (Year Prior)', 'Fastest Pitch Velocity (Year Prior)', 'Stuff+ (Year Prior)', 'Out of Zone Swing% (Year Prior)', 'First Strike% (Year Prior)', 'Location+ (Year Prior)', 'GB% (Year Prior)', 'Barrel% (3yr Avg)', 'xwOBAcon (Year Prior)', 'Barrel% (Year Prior)', 'Arm Angle (Year Prior)']
Median VIF after pruning: 4.34
NOTE: 5 feature(s) still have VIF > 10 after pruning: ['Position_RP', 'Age x Position_RP', 'xwOBA (Year Prior)', 'xwOBAcon (Year Prior)', 'Age x xFIP']

--- Stage 1 (Length) hyperparameter tuning: Elastic-Net-penalized Poisson GLM ---
Selected (one-SE rule): alpha=0.7197, l1_ratio=0.1, CV MSE=1.2889 (SE=0.4966)

--- Stage 2 (AAV) hyperparameter tuning: raw dollars/year vs. log(dollars/year) ---
   raw dollars/yr (plain CV-minimum): alpha=0.01129, l1_ratio=0.1, CV MSE (avg of 2 folds, AAV dollar scale)=$34,774,533,493,938 (SE=$12,814,694,986,066), Q-Q correlation=0.8552
   log dollars/yr (plain CV-minimum): alpha=0.001, l1_ratio=1.0, CV MSE (avg of 2 folds, AAV dollar scale)=$31,771,673,788,697 (SE=$9,510,562,459,546), Q-Q correlation=0.9305
Chosen AAV transform: log

--- Final fit (full 2022-2025 training set) ---
Duan's smearing factor (from final model's own training residuals): 1.0956

--- Post-selection refits (interpretability) ---
Stage 1 (Poisson) refit retained 10 of 24 features:
                            feature  coefficient  std_err  p_value
                              const     0.464764 0.179687 0.009695
                            Age 7/1    -0.197393 0.066156 0.002847
                fWAR (Weighted 3yr)     0.159220 0.085632 0.062978
                  IP (Weighted 3yr)     0.160348 0.104486 0.124871
                     xFIP (3yr Avg)    -0.120683 0.076474 0.114545
                         Age x xFIP    -0.037312 0.085143 0.661223
              K%-BB% (Weighted 3yr)     0.043248 0.079906 0.588344
Fastest Pitch Velocity (Year Prior)     0.091649 0.063139 0.146630
                Stuff+ (Year Prior)     0.068867 0.069818 0.323948
                        Position_RP     0.007574 0.183918 0.967152
                        Position_SP    -0.064533 0.231842 0.780746
Stage 2 (AAV) OLS refit retained 23 of 25 features:
                            feature  coefficient  std_err       p_value
                              const    16.319677 0.254626 5.610108e-150
                            Age 7/1    -0.188361 0.074987  1.268536e-02
                fWAR (Weighted 3yr)     0.320623 0.102545  1.992868e-03
                  IP (Weighted 3yr)     0.291047 0.073069  9.093478e-05
                  Age x Position_RP    -0.265905 0.064728  5.527917e-05
                 Position_RP x fWAR     0.043238 0.042965  3.152820e-01
                       Change in IP    -0.009763 0.032012  7.606557e-01
                Whiff% (Year Prior)    -0.035121 0.061803  5.703989e-01
                     CSW% (3yr Avg)     0.043338 0.054024  4.232483e-01
                     xFIP (3yr Avg)    -0.334867 0.063872  3.545032e-07
                         Age x xFIP     0.117823 0.119537  3.253236e-01
              K%-BB% (Weighted 3yr)    -0.141498 0.065689  3.226015e-02
                 xwOBA (Year Prior)    -0.512589 0.161678  1.726415e-03
Fastest Pitch Velocity (Year Prior)     0.221102 0.044590  1.368004e-06
                Stuff+ (Year Prior)     0.030264 0.050006  5.456273e-01
    Out of Zone Swing% (Year Prior)    -0.026937 0.037458  4.727755e-01
             Location+ (Year Prior)    -0.022075 0.039523  5.770195e-01
                   GB% (Year Prior)     0.028119 0.060493  6.424847e-01
                  Barrel% (3yr Avg)     0.026424 0.043507  5.442162e-01
              xwOBAcon (Year Prior)     0.184862 0.122935  1.340042e-01
               Barrel% (Year Prior)     0.053685 0.047580  2.603489e-01
             Arm Angle (Year Prior)    -0.056026 0.031502  7.662786e-02
                        Position_SP     0.104911 0.148892  4.817563e-01
                   Predicted Length    -0.399580 0.168627  1.862314e-02
Stage 1 CV accuracy -- regularized Poisson: {'RMSE': 1.1284439708832072, 'MAE': 0.6043265251049679, 'R2': 0.38331255735257974}  |  unregularized refit: {'RMSE': 0.981608387947359, 'MAE': 0.6156097540030208, 'R2': 0.533360362770931}
Stage 1 'official' baseline (lower CV RMSE): unregularized refit
Stage 2 CV accuracy (AAV, dollars/yr) -- Elastic Net: {'RMSE': 5610211.111164758, 'MAE': 3803778.9986486766, 'R2': 0.6446352217811258}  |  OLS refit: {'RMSE': 5715290.183950754, 'MAE': 3894339.271420748, 'R2': 0.6311986140421922}
Stage 2 'official' baseline (lower CV RMSE): Elastic Net

--- Evaluation on the 2026 holdout (71 contracts, never touched until now) ---
Length (years) -- RMSE=0.698, MAE=0.461, R2=0.517
AAV (dollars/yr, diagnostic only) -- RMSE=$3,653,161, MAE=$2,683,264, R2=0.785
Value (dollars, predicted AAV x predicted Length) -- RMSE=$15,673,066, MAE=$8,832,620, R2=0.772
Naive baseline -- predict training-mean Length for everyone: RMSE=1.043, R2=-0.077
Naive baseline -- predict training-mean Value for everyone: RMSE=$33,515,841, R2=-0.043
Naive baseline -- 2026 market AAV ($8,852,347/yr) x model's predicted Length (same structure as this model, but a flat market AAV instead of a per-player predicted one): RMSE=$29,061,687, R2=0.216
```
