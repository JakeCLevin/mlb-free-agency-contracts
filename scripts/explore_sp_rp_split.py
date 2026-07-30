"""Exploration only -- does NOT touch contracts.csv. Looks at each
remaining "P" pitcher's Games Started (GS) and Innings Pitched (IP) in
their year-prior season, so we can decide sensible SP/RP thresholds and
find the borderline cases that need a manual look rather than guessing at
thresholds blind.
"""

import pandas as pd

contracts = pd.read_csv("Data Collection/contracts.csv")
gs_df = pd.read_csv("Data Collection/Games Started Pitchers 2019-2025.csv")
gs_df = gs_df.rename(columns={"MLBAMID": "mlbam_id", "Season": "season", "GS": "gs"})

# IP from the Baseball Savant pitching export -- already collected for
# every pitcher-season, so no new data needed for this.
ip_df = pd.read_csv("Data Collection/Baseball Savant Pitching 2019-2025.csv")
ip_df = ip_df.rename(columns={"player_id": "mlbam_id", "year": "season", "p_formatted_ip": "ip"})
ip_df = ip_df[["mlbam_id", "season", "ip"]]

pitchers = contracts[contracts["Position"] == "P"].copy()
pitchers["prior_year"] = pitchers["Years Signed"] - 1

rows = []
for _, contract in pitchers.iterrows():
    mlbam_id = contract["Baseball Savant ID"]
    prior_year = contract["prior_year"]
    gs_row = gs_df[(gs_df["mlbam_id"] == mlbam_id) & (gs_df["season"] == prior_year)]
    ip_row = ip_df[(ip_df["mlbam_id"] == mlbam_id) & (ip_df["season"] == prior_year)]
    gs = gs_row.iloc[0]["gs"] if not gs_row.empty else None
    ip = ip_row.iloc[0]["ip"] if not ip_row.empty else None
    rows.append({"Player": contract["Player"], "Years Signed": contract["Years Signed"], "GS": gs, "IP": ip})

result = pd.DataFrame(rows)
result = result.sort_values("GS", ascending=False)
pd.set_option("display.max_rows", None)
print(result.to_string(index=False))
print()
print("GS distribution:")
print(result["GS"].describe())
