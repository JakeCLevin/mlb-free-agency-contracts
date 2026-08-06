# Elastic Net Baseline -- hitters

```

======================================================================
HITTERS
======================================================================
Training rows (2022-2025): 174  |  Test rows (2026 holdout, untouched until evaluation): 39
Candidate features before pruning: 29 numeric + 8 Position/Role dummies

--- Feature pruning (correlation clustering, training data only) ---
Cluster-count sensitivity at |r| = 0.80/0.85/0.90: {0.8: 14, 0.85: 17, 0.9: 22}
Kept 17 of 29 candidate numeric features: ['Out of Zone Swing% (3yr Avg)', 'BB% (Year Prior)', 'GB% (Year Prior)', 'K% (Year Prior)', 'Whiff% (3yr Avg)', 'wRC+ (3yr Avg)', 'xwOBA (Year Prior)', 'xwOBAcon (Year Prior)', 'xwOBAcon (3yr Avg)', 'HR/FB% (Year Prior)', 'DRS (3yr Avg)', 'FRV (3yr Avg)', 'FRV (Year Prior)', 'DRS (Year Prior)', 'BsR (Year Prior)', 'BsR (3yr Avg)', 'Age 7/1']
Median VIF before pruning: 17.12  ->  after pruning: 5.00
NOTE: 4 feature(s) still have VIF > 10 after pruning: ['xwOBAcon (Year Prior)', 'xwOBA (Year Prior)', 'K% (Year Prior)', 'xwOBAcon (3yr Avg)']

--- Stage 1 (Length) hyperparameter tuning ---
Selected: alpha=0.07769, l1_ratio=1.0
Length skew (training): 3.012 -- notable enough that a log(Length) version would be worth comparing in a future iteration

--- Stage 2 (Value) hyperparameter tuning: raw dollars vs. log(dollars) ---
   raw dollars: alpha=2.336, l1_ratio=0.9, CV MSE (avg of 2 folds, dollar scale)=$5,116,431,063,348,599, Q-Q correlation=0.6965
   log dollars: alpha=0.07848, l1_ratio=0.9, CV MSE (avg of 2 folds, dollar scale)=$388,179,755,056,506, Q-Q correlation=0.8695
Chosen Value transform: log -- higher Q-Q correlation means the out-of-fold residuals look more like a normal distribution, which is what 'better-behaved' means here (never decided using the 2026 holdout, which stays untouched until final evaluation below).

--- Final fit (full 2022-2025 training set) ---
Duan's smearing factor (from final model's own training residuals): 1.3830

--- Post-Lasso OLS refit (interpretability) ---
Stage 1 OLS refit retained 10 of 25 features:
            feature  coefficient  std_err      p_value
              const     1.721033 0.128058 3.431324e-28
    K% (Year Prior)    -0.260550 0.149277 8.279834e-02
     wRC+ (3yr Avg)     0.776268 0.183314 3.815555e-05
 xwOBA (Year Prior)     0.517783 0.229654 2.548885e-02
HR/FB% (Year Prior)     0.224074 0.184538 2.264125e-01
      FRV (3yr Avg)     0.088400 0.161568 5.850332e-01
   FRV (Year Prior)     0.086030 0.157725 5.861954e-01
   BsR (Year Prior)     0.356034 0.121320 3.821081e-03
            Age 7/1    -0.709030 0.111959 2.244433e-09
         Position_C     1.267407 0.338842 2.540951e-04
        Position_SS     1.701070 0.391273 2.416892e-05
Stage 2 OLS refit retained 7 of 26 features:
            feature  coefficient  std_err       p_value
              const    14.511236 0.129844 3.734875e-158
   GB% (Year Prior)    -0.112649 0.067820  9.859777e-02
HR/FB% (Year Prior)     0.094833 0.077430  2.223992e-01
      DRS (3yr Avg)     0.056602 0.098773  5.673904e-01
      FRV (3yr Avg)     0.132219 0.100298  1.892313e-01
   BsR (Year Prior)    -0.103452 0.118019  3.819868e-01
      BsR (3yr Avg)    -0.114984 0.120380  3.408783e-01
   Predicted Length     0.823727 0.053651  1.117217e-33
Top 5 most influential training contracts (Cook's distance), Stage 1:
          Player  cooks_distance
      Soto, Juan        0.455159
Bogaerts, Xander        0.155491
    Turner, Trea        0.144443
  Hedges, Austin        0.107598
  Correa, Carlos        0.085877
Top 5 most influential training contracts (Cook's distance), Stage 2:
            Player  cooks_distance
    Hedges, Austin        0.089831
   Marte, Starling        0.071483
     Rosario, Amed        0.047554
Taylor, Michael A.        0.045313
    Pérez, Roberto        0.039408
Stage 1 CV accuracy -- Elastic Net: {'RMSE': 1.4826534540645533, 'MAE': 1.017609755390465, 'R2': 0.30507425415067213}  |  OLS refit: {'RMSE': 1.5042491537032119, 'MAE': 1.0332193136030277, 'R2': 0.2846828357839787}
Stage 1 'official' baseline (lower CV RMSE): Elastic Net
Stage 2 CV accuracy (dollars) -- Elastic Net: {'RMSE': 20084336.036613505, 'MAE': 11879913.831320575, 'R2': 0.9472954180571067}  |  OLS refit: {'RMSE': 45353739.2724093, 'MAE': 15361810.32996389, 'R2': 0.7312431063049027}
Stage 2 'official' baseline (lower CV RMSE): Elastic Net

--- Evaluation on the 2026 holdout (39 contracts, never touched until now) ---
Length (years) -- RMSE=1.252, MAE=1.081, R2=0.177
Value (dollars) -- RMSE=$39,814,659, MAE=$22,026,266, R2=0.552
Naive baseline -- predict training-mean Length for everyone: RMSE=1.400, R2=-0.028
Naive baseline -- predict training-mean Value for everyone: RMSE=$59,467,756, R2=-0.000
Naive baseline -- 2026 market AAV ($13,274,359/yr) x model's predicted Length: RMSE=$50,356,390, R2=0.283
```
