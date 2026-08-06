# Elastic Net Baseline -- pitchers

```

======================================================================
PITCHERS
======================================================================
Training rows (2022-2025): 262  |  Test rows (2026 holdout, untouched until evaluation): 72
Candidate features before pruning: 27 numeric + 2 Position/Role dummies

--- Feature pruning (correlation clustering, training data only) ---
Cluster-count sensitivity at |r| = 0.80/0.85/0.90: {0.8: 20, 0.85: 22, 0.9: 26}
Kept 22 of 27 candidate numeric features: ['GB% (Year Prior)', 'xwOBAcon (3yr Avg)', 'Barrel% (3yr Avg)', 'xwOBAcon (Year Prior)', 'Barrel% (Year Prior)', 'Whiff% (Year Prior)', 'CSW% (Year Prior)', 'CSW% (3yr Avg)', 'xFIP (3yr Avg)', 'K%-BB% (3yr Avg)', 'xwOBA (3yr Avg)', 'xFIP (Year Prior)', 'xwOBA (Year Prior)', 'Fastest Pitch Velocity (Year Prior)', 'Stuff+ (Year Prior)', 'Out of Zone Swing% (Year Prior)', 'Out of Zone Swing% (3yr Avg)', 'First Strike% (Year Prior)', 'First Strike% (3yr Avg)', 'Location+ (Year Prior)', 'Age 7/1', 'Arm Angle (Year Prior)']
Median VIF before pruning: 11.34  ->  after pruning: 5.35
NOTE: 7 feature(s) still have VIF > 10 after pruning: ['xwOBA (3yr Avg)', 'xwOBAcon (3yr Avg)', 'xwOBA (Year Prior)', 'K%-BB% (3yr Avg)', 'xwOBAcon (Year Prior)', 'xFIP (Year Prior)', 'xFIP (3yr Avg)']

--- Stage 1 (Length) hyperparameter tuning ---
Selected: alpha=0.0124, l1_ratio=1.0
Length skew (training): 2.647 -- notable enough that a log(Length) version would be worth comparing in a future iteration

--- Stage 2 (Value) hyperparameter tuning: raw dollars vs. log(dollars) ---
   raw dollars: alpha=1.438, l1_ratio=1.0, CV MSE (avg of 2 folds, dollar scale)=$4,319,303,307,890,484, Q-Q correlation=0.5876
   log dollars: alpha=0.001, l1_ratio=1.0, CV MSE (avg of 2 folds, dollar scale)=$3,930,872,905,975,694, Q-Q correlation=0.5412
Chosen Value transform: raw -- higher Q-Q correlation means the out-of-fold residuals look more like a normal distribution, which is what 'better-behaved' means here (never decided using the 2026 holdout, which stays untouched until final evaluation below).

--- Final fit (full 2022-2025 training set) ---

--- Post-Lasso OLS refit (interpretability) ---
Stage 1 OLS refit retained 17 of 24 features:
                            feature  coefficient  std_err      p_value
                              const     1.462259 0.229913 9.864410e-10
                   GB% (Year Prior)    -0.098993 0.116503 3.963225e-01
                  Barrel% (3yr Avg)     0.150771 0.094063 1.102554e-01
              xwOBAcon (Year Prior)    -0.251732 0.215719 2.443728e-01
                  CSW% (Year Prior)     0.142053 0.149472 3.428691e-01
                     CSW% (3yr Avg)    -0.319989 0.150883 3.495042e-02
                     xFIP (3yr Avg)    -0.490107 0.151026 1.338032e-03
                    xwOBA (3yr Avg)    -0.191167 0.155346 2.196613e-01
                  xFIP (Year Prior)    -0.262015 0.234210 2.643601e-01
                 xwOBA (Year Prior)     0.187434 0.306656 5.416244e-01
Fastest Pitch Velocity (Year Prior)     0.047265 0.082638 5.678859e-01
                Stuff+ (Year Prior)     0.285664 0.088400 1.401101e-03
         First Strike% (Year Prior)     0.110517 0.102478 2.818981e-01
            First Strike% (3yr Avg)    -0.206242 0.110125 6.229219e-02
                            Age 7/1    -0.437271 0.068013 6.693924e-10
             Arm Angle (Year Prior)    -0.072398 0.063778 2.574234e-01
                        Position_RP    -0.159164 0.242583 5.123640e-01
                        Position_SP     0.815061 0.265010 2.340135e-03
Stage 2 OLS refit retained 9 of 25 features:
                        feature  coefficient   std_err  p_value
                          const   -42.424805 12.201390 0.000597
               GB% (Year Prior)    -1.359765  3.243219 0.675380
           Barrel% (Year Prior)     1.399961  3.131325 0.655199
                xwOBA (3yr Avg)    -4.391827  4.958723 0.376636
            Stuff+ (Year Prior)     2.859774  4.610153 0.535607
Out of Zone Swing% (Year Prior)    -3.672797  3.119173 0.240111
         Location+ (Year Prior)    -5.574339  3.179514 0.080783
                        Age 7/1     1.835895  5.058878 0.716980
                    Position_SP    21.839746 10.388524 0.036520
               Predicted Length    33.186112  8.631523 0.000153
Top 5 most influential training contracts (Cook's distance), Stage 1:
            Player  cooks_distance
    Ohtani, Shohei        0.135881
        Fried, Max        0.065093
Loáisiga, Jonathan        0.046070
       Nola, Aaron        0.040836
 Verlander, Justin        0.031172
Top 5 most influential training contracts (Cook's distance), Stage 2:
           Player  cooks_distance
   Ohtani, Shohei        1.526022
Verlander, Justin        0.036125
       Fried, Max        0.031456
   Burnes, Corbin        0.021395
    deGrom, Jacob        0.018432
Stage 1 CV accuracy -- Elastic Net: {'RMSE': 1.1459596988308152, 'MAE': 0.7248846703552242, 'R2': 0.36026479949641776}  |  OLS refit: {'RMSE': 1.1105097610815378, 'MAE': 0.7127361425532789, 'R2': 0.39923265403688046}
Stage 1 'official' baseline (lower CV RMSE): OLS refit
Stage 2 CV accuracy (dollars) -- Elastic Net: {'RMSE': 64787205.156476684, 'MAE': 23474607.97768516, 'R2': 0.18500959457441668}  |  OLS refit: {'RMSE': 64235695.961252876, 'MAE': 25012808.11204591, 'R2': 0.19882595219288224}
Stage 2 'official' baseline (lower CV RMSE): OLS refit

--- Evaluation on the 2026 holdout (72 contracts, never touched until now) ---
Length (years) -- RMSE=0.875, MAE=0.615, R2=0.233
Value (dollars) -- RMSE=$27,594,507, MAE=$20,102,008, R2=0.286
Naive baseline -- predict training-mean Length for everyone: RMSE=1.037, R2=-0.078
Naive baseline -- predict training-mean Value for everyone: RMSE=$33,340,123, R2=-0.043
Naive baseline -- 2026 market AAV ($8,746,759/yr) x model's predicted Length: RMSE=$29,170,089, R2=0.202
```
