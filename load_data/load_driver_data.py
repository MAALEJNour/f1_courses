import pandas as pd

from main import load_or_empty

results_df = pd.read_csv("results.csv")
race_sessions_keys = results_df["session_key"].unique().tolist()
drivers_df = pd.DataFrame()
for sk in race_sessions_keys:
    drv = load_or_empty(f"https://api.openf1.org/v1/drivers?session_key={sk}")
    if not drv.empty:
        # Add session key
        drv["session_key"] = sk
        # Append
        drivers_df = pd.concat([drivers_df, drv], ignore_index=True)

drivers_df.to_csv("drivers.csv", index=False)
