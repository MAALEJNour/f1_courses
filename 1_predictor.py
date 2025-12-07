import pandas as pd
from plotnine import ggplot, aes, geom_point, labs, theme_bw
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

# -----------------------------
# Load data
# -----------------------------
results_2025_df = pd.read_csv("load_data/results_2025.csv")
results_df = pd.read_csv("load_data/results.csv")
qualifying_2025_df = pd.read_csv("load_data/qualifying_2025.csv")
qualifying_df = pd.read_csv("load_data/qualifying.csv")

# -----------------------------
# Merge historical data (training data)
# -----------------------------
df = results_df[["session_key", "meeting_key", "driver_number", "duration"]]
df = df.merge(
    qualifying_df[["meeting_key", "driver_number", "final_qualification_time"]],
    on=["meeting_key", "driver_number"],
    how="left"
)

# -----------------------------
# Merge 2025 data (test data)
# -----------------------------
df_2025 = results_2025_df[["session_key", "meeting_key", "driver_number", "duration"]]
df_2025 = df_2025.merge(
    qualifying_2025_df[["meeting_key", "driver_number", "final_qualification_time"]],
    on=["meeting_key", "driver_number"],
    how="left"
)

# -----------------------------
# Plot (same as before)
# -----------------------------
p = (
    ggplot(df.dropna(), aes(x="final_qualification_time", y="duration"))
    + geom_point(alpha=0.6)
    + labs(
        title="Qualifying Time vs Race Duration",
        x="Final Qualifying Time (Q3/Q2/Q1)",
        y="Race Duration (seconds)"
    )
    + theme_bw()
)
p.save("one_predictor.png", dpi=300)

# -----------------------------
# Train on ALL historical data
# -----------------------------
df = df.fillna(-1)
X = df[["final_qualification_time"]]
y = df["duration"]

model = GradientBoostingRegressor(
    n_estimators=300,
    max_depth=3,
    learning_rate=0.05,
    random_state=42
)
model.fit(X, y)

# -----------------------------
# Predict on 2025 data
# -----------------------------
df_2025 = df_2025.fillna(-1)
X_2025 = df_2025[["final_qualification_time"]]

df_2025["predicted_duration"] = model.predict(X_2025)

# Evaluate MAE on 2025 real durations
mae_2025 = mean_absolute_error(df_2025["duration"], df_2025["predicted_duration"])
print(f"MAE on 2025 races: {mae_2025:.3f}")

# Save predictions
df_2025.to_csv("df_2025_predictions.csv", index=False)

# Show samples
print(df_2025.head())