"""Builds a single, human-readable file comparing the final linear
model's predicted 2026 free agent contracts against what those players
actually signed for -- Jake wants this to eyeball the model's real,
individual predictions himself, not just the summary RMSE/MAE/R2 numbers
already printed elsewhere.

Reads the final linear model's own saved holdout predictions (one file
per group, already written by scripts/build_final_linear_model.py)
rather than recomputing anything -- this script only reformats/combines
what that model already produced for the 2026 holdout, the true test set
it was never allowed to see during training or tuning.

Predicted Length is rounded to the nearest whole year here (a real
contract is always signed for a whole number of years -- 1, 2, 3, and so
on, never "3.4 years") -- per Jake's instruction, this same rounding was
also added directly into all 3 build scripts (build_elastic_net_baseline.py,
build_engineered_features_baseline.py, build_final_linear_model.py) so
every FUTURE run already saves whole-number Length predictions on its
own. This script rounds again here too, since the copy of
holdout_predictions.csv already on disk (from before that change) still
has the old, unrounded continuous values -- so this still works correctly
without needing to re-run the ~20-25 minute final linear model pipeline
just for this comparison file.
"""

import pandas as pd
import numpy as np

HITTERS_PATH = "Model Output/final_linear_model/hitters/holdout_predictions.csv"
PITCHERS_PATH = "Model Output/final_linear_model/pitchers/holdout_predictions.csv"
OUTPUT_PATH = "Model Output/final_linear_model/2026_predictions_vs_actual.csv"


def load_group(path, group_label):
    """Loads one group's saved holdout predictions and tags every row
    with which group it came from, so the combined file can still tell
    hitters and pitchers apart once they're stacked together.
    """
    df = pd.read_csv(path)
    df.insert(1, "Group", group_label)
    return df


def main():
    hitters = load_group(HITTERS_PATH, "Hitter")
    pitchers = load_group(PITCHERS_PATH, "Pitcher")
    combined = pd.concat([hitters, pitchers], ignore_index=True)

    # Round Predicted Length to the nearest whole year -- see the module
    # docstring for why. np.round uses "round half to even" (banker's
    # rounding) on exact .5 ties, the same standard rounding numpy/pandas
    # use everywhere else in this project, so this isn't introducing a
    # new or inconsistent rounding rule.
    combined["Predicted Length"] = np.round(combined["Predicted Length"]).astype(int)

    # Two extra columns, purely to make it faster to spot the biggest
    # misses at a glance -- positive means the model predicted MORE than
    # the player actually got (years or dollars), negative means less.
    combined["Length Difference (Predicted - Actual)"] = combined["Predicted Length"] - combined["Actual Length"]
    combined["Value Difference (Predicted - Actual)"] = combined["Predicted Value"] - combined["Actual Value"]

    # Round Predicted Value to the nearest whole dollar too -- the raw
    # model output carries floating-point noise out past the cent (e.g.
    # $45,231,884.213...), which is meaningless precision for a contract
    # value and just clutters the file.
    combined["Predicted Value"] = combined["Predicted Value"].round(0)
    combined["Value Difference (Predicted - Actual)"] = combined["Value Difference (Predicted - Actual)"].round(0)

    combined = combined.sort_values(["Group", "Player"]).reset_index(drop=True)
    combined.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(combined)} rows ({len(hitters)} hitters, {len(pitchers)} pitchers) to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
