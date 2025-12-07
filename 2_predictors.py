import pandas as pd
from plotnine import ggplot, aes, geom_point, labs, theme_bw, facet_wrap
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
results_2025_df = pd.read_csv ("load_data/results_2025.csv")
sessions_2025_df = pd.read_csv ("load_data/sessions_2025.csv")
sessions_df = pd.read_csv ("load_data/sessions.csv")
results_df = pd.read_csv ("load_data/results.csv")
qualifying_2025_df = pd.read_csv ("load_data/qualifying_2025.csv")
qualifying_df = pd.read_csv ("load_data/qualifying.csv")

df_2025 = results_2025_df[["session_key", "meeting_key", "driver_number", "duration"]]
df_2025 = df_2025.merge (qualifying_2025_df[["meeting_key", "driver_number", "final_qualification_time"]],
                         on=["meeting_key", "driver_number"], how="left")
df_2025 = df_2025.merge (sessions_df[["meeting_key", "session_key", "circuit_key"]],
                         on=["meeting_key", "session_key"], how="left")

df = results_df[["session_key", "meeting_key", "driver_number", "duration"]]
df = df.merge (qualifying_df[["meeting_key", "driver_number", "final_qualification_time"]], on=["meeting_key", "driver_number"], how="left")
df = df.merge (sessions_df, on=["meeting_key", "session_key"], how="left")

# ggplot-style scatter plot
p = (
    ggplot(df.dropna(), aes(x="final_qualification_time", y="duration"))
    + geom_point(alpha=0.6)
    + facet_wrap("~circuit_key", scales="free")
    + labs(
        title="Qualifying Time vs Race Duration (Facet by Circuit)",
        x="Final Qualifying Time (Q3/Q2/Q1)",
        y="Race Duration (seconds)"
    )
    + theme_bw()
)

# Save plot (since PyCharm sometimes doesn't show interactive)
p.save("scatter_by_circuit.png", dpi=300)
df = df.fillna (-1)
df["circuit_key"] = df["circuit_key"].astype("category").cat.codes
X = df[[
    "final_qualification_time",
    "circuit_key"
]]
y = df["duration"]
model = GradientBoostingRegressor (
    n_estimators=300,
    max_depth=3,
    learning_rate=0.05,
    random_state=42
)
model.fit (X, y)
df_2025 = df_2025.fillna (-1)
X_2025 = df_2025[[
    "final_qualification_time",
    "circuit_key"
]]
pred_2025 = model.predict (X_2025)
mae = mean_absolute_error (pred_2025, df_2025["duration"])
print (f"MAE: {mae:.3f}")
df_2025["predicted_duration"] = pred_2025
df_2025.to_csv ("df_2025.csv", index=False)
print (df_2025.head ())
print (df.head ())