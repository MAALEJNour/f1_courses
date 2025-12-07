import pandas as pd

# load data
drivers_full = pd.read_csv("load_data/drivers.csv")
df_2025 = pd.read_csv("df_merged_2025.csv")
# ----------------------------------------
# Predicted winner per race (using pred_lr)
# ----------------------------------------

# For each session_key (race), take the row with minimum predicted duration
pred_winners = (
    df_2025
    .loc[df_2025.groupby("session_key")["pred_lr"].idxmin()]
    .copy()
)

# Keep some useful columns
pred_winners = pred_winners[[
    "session_key",
    "meeting_key",
    "driver_number",
    "pred_lr",
    "duration",      # actual race time (for comparison)
    "race_type",
]]

pred_winners = pred_winners.reset_index(drop=True)
print("Predicted winners per race (from Linear Regression):")
print(pred_winners.head())

# ----------------------------------------
# Add driver names to predicted winners
# ----------------------------------------

true_winners = (
    df_2025.loc[df_2025.groupby("session_key")["duration"].idxmin()]
    .copy()
)

true_winners = true_winners[[
    "session_key",
    "driver_number",
    "duration"
]]
true_winners = true_winners.rename(columns={"driver_number": "true_driver_number",
                                            "duration": "true_time"})


# Merge predicted winner rows with true winner rows
summary = pred_winners.merge(true_winners, on="session_key", how="left")
summary = summary.rename(columns={"driver_number": "predicted_driver_number"})

# Use whichever name column exists in your CSV
name_col = "full_name"  # change if needed

drivers_names = drivers_full[["driver_number", name_col]].rename(
    columns={name_col: "driver_name"}
)

# Add predicted driver names
summary = summary.merge(drivers_names,
                        left_on="predicted_driver_number",
                        right_on="driver_number",
                        how="left")
summary = summary.rename(columns={"driver_name": "predicted_driver_name"})
summary = summary.drop(columns=["driver_number"])


# Percentage error between predicted winner time and true winner time
summary["pct_error"] = (
    (summary["true_time"] - summary["pred_lr"]).abs()
    / summary["true_time"]
) * 100


summary = summary[[
    "session_key",
    "predicted_driver_number",
    "predicted_driver_name",
    "pred_lr",
    "true_time",
    "pct_error"
]]

print("Race winner predictions summary:")
print(summary.head())

summary.to_csv("winner_predictions_summary.csv", index=False)
