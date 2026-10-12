# Combined Model -- pitchers

```

======================================================================
PITCHERS (combined)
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

--- Feature pruning (correlation clustering, training data only) ---
Correlation cutoff used: |r| = 0.75 (tightened from the original baseline's 0.85 -- see comment above)
Cluster-count sensitivity: {0.7: 19, 0.75: 22, 0.8: 27}
Kept 22 of 43 candidate features: ['Age 7/1', 'fWAR (Weighted 3yr)', 'IP (Weighted 3yr)', 'Age x Position_RP', 'Position_RP x fWAR', 'Change in IP', 'Whiff% (Year Prior)', 'CSW% (3yr Avg)', 'xFIP (3yr Avg)', 'Age x xFIP', 'K%-BB% (Weighted 3yr)', 'xwOBA (Year Prior)', 'Fastest Pitch Velocity (Year Prior)', 'Stuff+ (Year Prior)', 'Out of Zone Swing% (Year Prior)', 'First Strike% (Year Prior)', 'Location+ (Year Prior)', 'GB% (Year Prior)', 'Barrel% (3yr Avg)', 'xwOBAcon (Year Prior)', 'Barrel% (Year Prior)', 'Arm Angle (Year Prior)']
Median VIF after pruning: 4.34
NOTE: 5 feature(s) still have VIF > 10 after pruning: ['Position_RP', 'Age x Position_RP', 'xwOBA (Year Prior)', 'xwOBAcon (Year Prior)', 'Age x xFIP']

--- Stage 1 (Length) hyperparameter tuning: Elastic-Net-penalized Poisson GLM ---
Selected (one-SE rule): alpha=0.7197, l1_ratio=0.1, CV MSE=1.2889 (SE=0.4966)

--- Stage 2 (Value) hyperparameter tuning: raw dollars vs. log(dollars) ---
   raw dollars (plain CV-minimum): alpha=0.01833, l1_ratio=1.0, CV MSE (avg of 2 folds, dollar scale)=$3,691,506,561,352,632 (SE=$3,030,107,218,241,972), Q-Q correlation=0.5377
   log dollars (plain CV-minimum): alpha=0.001, l1_ratio=0.1, CV MSE (avg of 2 folds, dollar scale)=$2,941,577,489,439,931 (SE=$2,400,807,991,601,057), Q-Q correlation=0.5512
Chosen Value transform: log

--- Final fit (full 2022-2025 training set) ---
Duan's smearing factor (from final model's own training residuals): 1.1981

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
Stage 2 OLS refit retained 25 of 25 features:
                            feature  coefficient  std_err      p_value
                              const    16.455120 0.701853 5.148414e-63
                            Age 7/1    -0.317165 0.112600 5.271256e-03
                fWAR (Weighted 3yr)     0.378482 0.145598 9.937449e-03
                  IP (Weighted 3yr)     0.385105 0.101962 2.019970e-04
                  Age x Position_RP    -0.162506 0.534911 7.615531e-01
                 Position_RP x fWAR     0.067425 0.060066 2.628108e-01
                       Change in IP     0.018180 0.045070 6.870443e-01
                Whiff% (Year Prior)    -0.063668 0.087744 4.688135e-01
                     CSW% (3yr Avg)    -0.026300 0.075328 7.273027e-01
                     xFIP (3yr Avg)    -0.420501 0.089923 4.971224e-06
                         Age x xFIP     0.161833 0.167455 3.348413e-01
              K%-BB% (Weighted 3yr)    -0.096178 0.091648 2.950758e-01
                 xwOBA (Year Prior)    -0.614363 0.225462 6.924154e-03
Fastest Pitch Velocity (Year Prior)     0.253721 0.062973 7.603472e-05
                Stuff+ (Year Prior)     0.067899 0.070987 3.398229e-01
    Out of Zone Swing% (Year Prior)    -0.037389 0.055600 5.019568e-01
         First Strike% (Year Prior)     0.013958 0.052961 7.923574e-01
             Location+ (Year Prior)     0.000120 0.057128 9.983227e-01
                   GB% (Year Prior)     0.072467 0.085229 3.960570e-01
                  Barrel% (3yr Avg)     0.071204 0.060928 2.437479e-01
              xwOBAcon (Year Prior)     0.177689 0.171470 3.011610e-01
               Barrel% (Year Prior)     0.088462 0.066340 1.836927e-01
             Arm Angle (Year Prior)    -0.076507 0.043962 8.313900e-02
                        Position_RP    -0.268449 1.084515 8.047188e-01
                        Position_SP    -0.019524 0.212987 9.270422e-01
                   Predicted Length    -0.115445 0.239351 6.300332e-01
Stage 1 CV accuracy -- regularized Poisson: {'RMSE': 1.1284439708832072, 'MAE': 0.6043265251049679, 'R2': 0.38331255735257974}  |  unregularized refit: {'RMSE': 0.981608387947359, 'MAE': 0.6156097540030208, 'R2': 0.533360362770931}
Stage 1 'official' baseline (lower CV RMSE): unregularized refit
Stage 2 CV accuracy (dollars) -- Elastic Net: {'RMSE': 53540192.749955595, 'MAE': 16312485.51993391, 'R2': 0.44715186925069594}  |  OLS refit: {'RMSE': 53558379.102813244, 'MAE': 16567826.439599916, 'R2': 0.44677622627035063}
Stage 2 'official' baseline (lower CV RMSE): Elastic Net

--- Evaluation on the 2026 holdout (71 contracts, never touched until now) ---
Length (years) -- RMSE=0.698, MAE=0.461, R2=0.517
Value (dollars) -- RMSE=$15,691,309, MAE=$9,503,019, R2=0.771
Naive baseline -- predict training-mean Length for everyone: RMSE=1.043, R2=-0.077
Naive baseline -- predict training-mean Value for everyone: RMSE=$33,515,841, R2=-0.043
Naive baseline -- 2026 market AAV ($8,852,347/yr) x model's predicted Length: RMSE=$29,061,687, R2=0.216
```
