# XGBoost Model -- hitters

```

======================================================================
HITTERS (XGBoost)
======================================================================
Candidate pool: 36 raw performance/bio features + 8 Position/Role dummies
REMOVED 2 of 174 training contracts -- missing at least one feature:
  Hoskins, Rhys, 2024
  Conforto, Michael, 2023
Training rows (2022-2025): 172  |  Test rows (2026 holdout, untouched until evaluation): 39

--- Stage 1 (Length): RFECV feature selection (Poisson objective) ---
RFECV kept 8 of 44 features (best cross-validated R2 across tried feature counts: 0.256): ['Age 7/1', 'In Zone Contact% (Year Prior)', 'wRC+ (3yr Avg)', 'HR/FB% (3yr Avg)', 'FRV (3yr Avg)', 'fWAR (Year Prior)', 'Peak WAR (Last 3 Years)', 'fWAR (Weighted 3yr)']

--- Stage 1 (Length): RandomizedSearchCV -> GridSearchCV (max_depth fixed at 3, Poisson objective) ---
RandomizedSearchCV best CV score (neg MSE): -0.7605  ->  GridSearchCV best CV score: -0.7552
Selected hyperparameters: {'learning_rate': 0.3, 'n_estimators': 300, 'reg_alpha': 2, 'reg_lambda': 1, 'max_depth': 3, 'objective': 'count:poisson'}

--- Stage 2 (Value): RFECV + hyperparameter tuning, raw dollars vs. log(dollars) ---
   raw dollars: 4 RFECV-selected features, CV MSE (avg of 2 folds, dollar scale)=$2,478,030,673,813,679, Q-Q correlation=0.5041, hyperparameters={'max_depth': 5, 'n_estimators': 150, 'learning_rate': 0.3, 'reg_alpha': 0.1, 'reg_lambda': 0.5}
   log dollars: 16 RFECV-selected features, CV MSE (avg of 2 folds, dollar scale)=$1,681,131,280,517,265, Q-Q correlation=0.5302, hyperparameters={'max_depth': 6, 'n_estimators': 100, 'learning_rate': 0.3, 'reg_alpha': 0, 'reg_lambda': 0.5}
Chosen Value transform: log

--- Final fit (full 2022-2025 training set) ---
Duan's smearing factor (from final model's own training residuals): 1.0000

--- Stage 1 (Length) feature importances ---
                      feature  importance
            fWAR (Year Prior)    0.523417
          fWAR (Weighted 3yr)    0.248288
                      Age 7/1    0.085378
      Peak WAR (Last 3 Years)    0.034564
               wRC+ (3yr Avg)    0.031185
             HR/FB% (3yr Avg)    0.030717
In Zone Contact% (Year Prior)    0.027677
                FRV (3yr Avg)    0.018773

--- Stage 2 (Value) feature importances ---
                feature  importance
      fWAR (Year Prior)    0.443169
    fWAR (Weighted 3yr)    0.141720
         wRC+ (3yr Avg)    0.089987
       Predicted Length    0.051026
                Age 7/1    0.050847
Peak WAR (Last 3 Years)    0.041964
    wRC+ (Weighted 3yr)    0.041261
      Barrel% (3yr Avg)    0.026530
          FRV (3yr Avg)    0.017010
    HR/FB% (Year Prior)    0.016849
        xwOBA (3yr Avg)    0.015707
   Barrel% (Year Prior)    0.015473
     xwOBAcon (3yr Avg)    0.013196
          BsR (3yr Avg)    0.012150
  xwOBAcon (Year Prior)    0.009095
      wRC+ (Year Prior)    0.009007
     xwOBA (Year Prior)    0.005009

--- Evaluation on the 2026 holdout (39 contracts, never touched until now) ---
Length (years) -- RMSE=1.053, MAE=0.635, R2=0.419
Value (dollars) -- RMSE=$34,500,668, MAE=$17,553,484, R2=0.663
Naive baseline -- predict training-mean Length for everyone: RMSE=1.400, R2=-0.028
Naive baseline -- predict training-mean Value for everyone: RMSE=$59,467,764, R2=-0.000
Naive baseline -- 2026 market AAV ($13,274,359/yr) x model's predicted Length: RMSE=$46,192,402, R2=0.397
```
