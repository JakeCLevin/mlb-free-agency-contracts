"""Updates contracts.csv: splits every remaining "P" pitcher (the ones
not already tagged "CL" by mark_closers.py) into "SP" or "RP", using
Games Started (GS) and Innings Pitched (IP) in their year-prior season,
plus a short list of manual overrides for cases where GS/IP alone would
mislead.

The mechanical rule:
- GS == 0 -> RP (no starts at all that season)
- GS >= 15 -> SP (a meaningful chunk of a rotation spot, even if an
  injury cut the season short -- the per-start workload still looks like
  real starts)
- GS between 1 and 14 -> look at innings-per-start (IP / GS). A normal
  modern starter throws roughly 4.5-7.5 innings per start. Outside that
  band in either direction means the raw start count doesn't tell the
  real story:
    - Well below 4.5: "opener" usage -- pitching one inning to start a
      game before handing off to the real workhorse, a modern bullpen
      tactic. These are relievers who happened to start a handful of
      games, not rotation pieces.
    - Well above 7.5: a handful of real starts plus a lot of additional
      long-relief innings on top -- a swingman/bulk-reliever role, not a
      standard rotation spot.

Why manual overrides are still needed on top of that rule: the GS/IP
numbers alone can't always tell a true specialist reliever's occasional
"opener" start from a real spot start, or distinguish "barely pitched
due to injury" from "genuinely used as a reliever." A handful of cases
were decided using real-world knowledge of the specific pitcher's actual
role that season instead of trusting the numbers alone -- each is
commented with the reasoning below.
"""

import pandas as pd

CONTRACTS_PATH = "Data Collection/contracts.csv"
GS_PATH = "Data Collection/Games Started Pitchers 2019-2025.csv"
IP_PATH = "Data Collection/Baseball Savant Pitching 2019-2025.csv"

STARTER_GS_THRESHOLD = 15
MIN_IP_PER_START = 4.5
MAX_IP_PER_START = 7.5

# (Player, Years Signed) -> "SP" or "RP", for cases where GS/IP alone
# would give a misleading answer. Every entry here is a deliberate
# judgment call, not derived from the data -- see the comment above each
# group for why.
MANUAL_OVERRIDES = {
    # Specialist relievers whose few "starts" were opener stints (pitch
    # one inning to open the game, then hand off) rather than real
    # rotation work -- the innings-per-start math alone can look
    # starter-like for a handful of these outings, but their overall
    # role that season was reliever.
    ("Alexander, Scott", 2024): "RP",   # career LOOGY/situational reliever
    ("Knebel, Corey", 2022): "RP",      # career closer/high-leverage reliever

    # Established starters who barely pitched at all that season due to
    # injury (1-2 total innings) -- with a sample that tiny, the GS/IP
    # ratio isn't a meaningful signal either way, so falling back to
    # their known, established role instead of trusting a couple innings
    # of noise.
    ("Syndergaard, Noah", 2022): "SP",
    ("Paxton, James", 2022): "SP",
    ("Montas, Frankie", 2024): "SP",

    # These 6 have NO year-prior season data at all (they missed that
    # entire season to injury or were between teams) -- the same 6
    # pitchers Jake identified by hand for the earlier missing-Position
    # fill. No GS/IP to go on at all, so classified from their
    # established real-world role.
    ("Montgomery, Jordan", 2026): "SP",
    ("Verlander, Justin", 2022): "SP",
    ("Graveman, Kendall", 2025): "RP",
    ("Jackson, Luke", 2023): "RP",
    ("Nelson, Jimmy", 2023): "RP",
    ("Yates, Kirby", 2022): "RP",
}


def classify(gs, ip):
    """Applies the mechanical GS/IP rule described above. Returns None
    if there's no GS data to classify from at all (handled separately in
    main() via MANUAL_OVERRIDES).
    """
    if gs is None:
        return None
    if gs == 0:
        return "RP"
    if gs >= STARTER_GS_THRESHOLD:
        return "SP"
    ip_per_start = ip / gs
    if MIN_IP_PER_START <= ip_per_start <= MAX_IP_PER_START:
        return "SP"
    return "RP"


def main():
    contracts = pd.read_csv(CONTRACTS_PATH)

    gs_df = pd.read_csv(GS_PATH)
    gs_df = gs_df.rename(columns={"MLBAMID": "mlbam_id", "Season": "season", "GS": "gs"})

    # IP from the Baseball Savant pitching export -- already collected
    # for every pitcher-season, no new data needed for this.
    ip_df = pd.read_csv(IP_PATH)
    ip_df = ip_df.rename(columns={"player_id": "mlbam_id", "year": "season", "p_formatted_ip": "ip"})
    ip_df = ip_df[["mlbam_id", "season", "ip"]]

    # Only the pitchers still generically marked "P" -- the 31 already
    # tagged "CL" by mark_closers.py are untouched here.
    pitcher_rows = contracts[contracts["Position"] == "P"]

    sp_count = 0
    rp_count = 0
    override_count = 0
    for idx, contract in pitcher_rows.iterrows():
        player = contract["Player"]
        years_signed = contract["Years Signed"]
        mlbam_id = contract["Baseball Savant ID"]
        prior_year = years_signed - 1

        override_key = (player, years_signed)
        if override_key in MANUAL_OVERRIDES:
            new_position = MANUAL_OVERRIDES[override_key]
            override_count += 1
        else:
            gs_row = gs_df[(gs_df["mlbam_id"] == mlbam_id) & (gs_df["season"] == prior_year)]
            ip_row = ip_df[(ip_df["mlbam_id"] == mlbam_id) & (ip_df["season"] == prior_year)]
            gs = gs_row.iloc[0]["gs"] if not gs_row.empty else None
            ip = ip_row.iloc[0]["ip"] if not ip_row.empty else None
            new_position = classify(gs, ip)
            if new_position is None:
                # Shouldn't happen for anything not already covered by
                # MANUAL_OVERRIDES, but stop rather than silently leave a
                # contract unclassified if it does.
                raise ValueError(f"No GS data and no override for {player}, {years_signed} -- add one to MANUAL_OVERRIDES")

        contracts.loc[idx, "Position"] = new_position
        if new_position == "SP":
            sp_count += 1
        else:
            rp_count += 1

    contracts.to_csv(CONTRACTS_PATH, index=False)
    print(f"Classified {len(pitcher_rows)} pitchers: {sp_count} SP, {rp_count} RP ({override_count} via manual override).")
    print(f"Wrote {len(contracts)} rows to {CONTRACTS_PATH}")


if __name__ == "__main__":
    main()
