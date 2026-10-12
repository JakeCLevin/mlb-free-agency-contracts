# XGBoost Model -- pitchers

```

======================================================================
PITCHERS (XGBoost)
======================================================================
Candidate pool: 34 raw performance/bio features + 2 Position/Role dummies
REMOVED 5 of 262 training contracts -- missing at least one feature:
  Graveman, Kendall, 2025
  Jackson, Luke, 2023
  Nelson, Jimmy, 2023
  Verlander, Justin, 2022
  Yates, Kirby, 2022
REMOVED 1 of 72 test (2026 holdout) contracts -- missing at least one feature:
  Montgomery, Jordan, 2026
Training rows (2022-2025): 257  |  Test rows (2026 holdout, untouched until evaluation): 71

--- Stage 1 (Length): RFECV feature selection ---
RFECV kept 6 of 36 features (best cross-validated R2 across tried feature counts: 0.538): ['Age 7/1', 'xFIP (3yr Avg)', 'Fastest Pitch Velocity (Year Prior)', 'fWAR (Year Prior)', 'Peak WAR (Last 3 Years)', 'fWAR (Weighted 3yr)']

--- Stage 1 (Length): RandomizedSearchCV -> GridSearchCV ---
RandomizedSearchCV best CV score (neg MSE): -0.8614  ->  GridSearchCV best CV score: -0.8469
Selected hyperparameters: {'learning_rate': 0.05, 'max_depth': 5, 'n_estimators': 200, 'reg_alpha': 5, 'reg_lambda': 0.5}

--- Stage 2 (Value): RFECV + hyperparameter tuning, raw dollars vs. log(dollars) ---
   raw dollars: 8 RFECV-selected features, CV MSE (avg of 2 folds, dollar scale)=$2,955,399,072,694,220, Q-Q correlation=0.5002, hyperparameters={'max_depth': 5, 'n_estimators': 100, 'learning_rate': 0.3, 'reg_alpha': 0.5, 'reg_lambda': 0.5}
   log dollars: 11 RFECV-selected features, CV MSE (avg of 2 folds, dollar scale)=$3,085,581,085,940,964, Q-Q correlation=0.4963, hyperparameters={'max_depth': 3, 'n_estimators': 300, 'learning_rate': 0.3, 'reg_alpha': 1, 'reg_lambda': 0.5}
Chosen Value transform: raw

--- Final fit (full 2022-2025 training set) ---

--- Stage 1 (Length) feature importances ---
                            feature  importance
                fWAR (Weighted 3yr)    0.339302
                  fWAR (Year Prior)    0.212053
                            Age 7/1    0.189105
                     xFIP (3yr Avg)    0.104219
Fastest Pitch Velocity (Year Prior)    0.103559
            Peak WAR (Last 3 Years)    0.051762

--- Stage 2 (Value) feature importances ---
                            feature  importance
                   Predicted Length    0.419002
                fWAR (Weighted 3yr)    0.184525
            Peak WAR (Last 3 Years)    0.103045
Fastest Pitch Velocity (Year Prior)    0.085916
                  fWAR (Year Prior)    0.080797
       Out of Zone Swing% (3yr Avg)    0.066870
                            Age 7/1    0.035190
                     xFIP (3yr Avg)    0.014396
               Barrel% (Year Prior)    0.010258

--- Evaluation on the 2026 holdout (71 contracts, never touched until now) ---
Length (years) -- RMSE=0.755, MAE=0.509, R2=0.435
Value (dollars) -- RMSE=$14,416,397, MAE=$8,685,558, R2=0.807
Naive baseline -- predict training-mean Length for everyone: RMSE=1.043, R2=-0.077
Naive baseline -- predict training-mean Value for everyone: RMSE=$33,515,841, R2=-0.043
Naive baseline -- 2026 market AAV ($8,852,347/yr) x model's predicted Length: RMSE=$28,154,513, R2=0.264
```
