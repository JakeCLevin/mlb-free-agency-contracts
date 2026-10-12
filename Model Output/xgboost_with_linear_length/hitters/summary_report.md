# XGBoost Value + Linear Model's Own Length -- hitters

```

======================================================================
HITTERS (XGBoost Value, linear model's own Length)
======================================================================
XGBoost's own Value candidate pool: 36 raw performance/bio features + 8 Position/Role dummies
REMOVED 2 of 174 training contracts -- missing at least one feature:
  Hoskins, Rhys, 2024
  Conforto, Michael, 2023
Training rows (2022-2025): 172  |  Test rows (2026 holdout, untouched until evaluation): 39

--- Stage 1 (Length): reusing the final linear model's own Poisson GLM (no XGBoost Length model) ---
Row alignment verified -- linear model's Stage 1 used alpha=0.3728, l1_ratio=0.7

--- Stage 2 (Value): RFECV + hyperparameter tuning, raw dollars vs. log(dollars) ---
   raw dollars: 4 RFECV-selected features, CV MSE (avg of 2 folds, dollar scale)=$1,749,099,966,365,993, Q-Q correlation=0.6066, hyperparameters={'max_depth': 5, 'n_estimators': 100, 'learning_rate': 0.3, 'reg_alpha': 0.5, 'reg_lambda': 1}
   log dollars: 16 RFECV-selected features, CV MSE (avg of 2 folds, dollar scale)=$2,217,626,541,802,620, Q-Q correlation=0.5119, hyperparameters={'max_depth': 5, 'n_estimators': 150, 'learning_rate': 0.3, 'reg_alpha': 0.1, 'reg_lambda': 0.5}
Chosen Value transform: raw

--- Final fit (full 2022-2025 training set) ---

--- Stage 2 (Value) feature importances ---
                feature  importance
       Predicted Length    0.537777
      fWAR (Year Prior)    0.163448
Peak WAR (Last 3 Years)    0.123423
      wRC+ (Year Prior)    0.096333
    fWAR (Weighted 3yr)    0.079018

--- Evaluation on the 2026 holdout (39 contracts, never touched until now) ---
Length (years, reused from the linear model) -- RMSE=0.926, MAE=0.623, R2=0.550
Value (dollars, XGBoost) -- RMSE=$27,698,265, MAE=$17,112,564, R2=0.783
Naive baseline -- predict training-mean Value for everyone: RMSE=$59,467,764, R2=-0.000
Naive baseline -- 2026 market AAV ($13,274,359/yr) x model's predicted Length: RMSE=$52,243,633, R2=0.228
```
