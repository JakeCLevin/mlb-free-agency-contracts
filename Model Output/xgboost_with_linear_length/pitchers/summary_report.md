# XGBoost Value + Linear Model's Own Length -- pitchers

```

======================================================================
PITCHERS (XGBoost Value, linear model's own Length)
======================================================================
XGBoost's own Value candidate pool: 34 raw performance/bio features + 2 Position/Role dummies
REMOVED 5 of 262 training contracts -- missing at least one feature:
  Graveman, Kendall, 2025
  Jackson, Luke, 2023
  Nelson, Jimmy, 2023
  Verlander, Justin, 2022
  Yates, Kirby, 2022
REMOVED 1 of 72 test (2026 holdout) contracts -- missing at least one feature:
  Montgomery, Jordan, 2026
Training rows (2022-2025): 257  |  Test rows (2026 holdout, untouched until evaluation): 71

--- Stage 1 (Length): reusing the final linear model's own Poisson GLM (no XGBoost Length model) ---
Row alignment verified -- linear model's Stage 1 used alpha=0.7197, l1_ratio=0.1

--- Stage 2 (Value): RFECV + hyperparameter tuning, raw dollars vs. log(dollars) ---
   raw dollars: 8 RFECV-selected features, CV MSE (avg of 2 folds, dollar scale)=$3,510,462,414,710,056, Q-Q correlation=0.5193, hyperparameters={'max_depth': 4, 'n_estimators': 150, 'learning_rate': 0.3, 'reg_alpha': 0.1, 'reg_lambda': 1}
   log dollars: 11 RFECV-selected features, CV MSE (avg of 2 folds, dollar scale)=$3,018,378,142,635,891, Q-Q correlation=0.5206, hyperparameters={'max_depth': 3, 'n_estimators': 500, 'learning_rate': 0.2, 'reg_alpha': 0, 'reg_lambda': 10}
Chosen Value transform: log

--- Final fit (full 2022-2025 training set) ---
Duan's smearing factor (from final model's own training residuals): 1.0003

--- Stage 2 (Value) feature importances ---
                            feature  importance
                   Predicted Length    0.247597
                        Position_RP    0.177468
                  fWAR (Year Prior)    0.156513
                fWAR (Weighted 3yr)    0.113929
                     xFIP (3yr Avg)    0.055957
Fastest Pitch Velocity (Year Prior)    0.042463
                  xFIP (Year Prior)    0.040618
            Peak WAR (Last 3 Years)    0.038851
                  IP (Weighted 3yr)    0.037593
                            Age 7/1    0.032824
                    SIERA (3yr Avg)    0.029987
                xFIP (Weighted 3yr)    0.026199

--- Evaluation on the 2026 holdout (71 contracts, never touched until now) ---
Length (years, reused from the linear model) -- RMSE=0.698, MAE=0.461, R2=0.517
Value (dollars, XGBoost) -- RMSE=$17,869,038, MAE=$8,980,029, R2=0.704
Naive baseline -- predict training-mean Value for everyone: RMSE=$33,515,841, R2=-0.043
Naive baseline -- 2026 market AAV ($8,852,347/yr) x model's predicted Length: RMSE=$29,061,687, R2=0.216
```
