import pandas as pd
from main import load_or_empty


results_df = pd.read_csv("qualifying.csv")
results_2025_df= pd.read_csv("qualifying_2025.csv")

qualify_session_keys = results_df["session_key"].unique().tolist()
qualify_session_2025_keys = results_2025_df["session_key"].unique().tolist()

weather_df = pd.DataFrame()
weather_2025_df = pd.DataFrame()

for sk in qualify_session_keys:
    weather = load_or_empty (f"https://api.openf1.org/v1/weather?session_key={sk}")
    if not weather.empty:
        weather["session_key"] = sk
        weather_df = pd.concat ([weather_df, weather], ignore_index=True)

for sk in qualify_session_2025_keys:
    weather = load_or_empty (f"https://api.openf1.org/v1/weather?session_key={sk}")
    if not weather.empty:
        weather["session_key"] = sk
        weather_2025_df = pd.concat ([weather_2025_df, weather], ignore_index=True)

weather_df= (
    weather_df.groupby(["session_key", "meeting_key"]).agg({
        "air_temperature": "mean",
        "track_temperature": "mean",
        "humidity": "mean",
        "wind_speed": "mean",
        "rainfall": "sum",   # total rain during race
        "wind_direction": "mean",  # or use circular mean if needed
    })
    .reset_index()
)

weather_2025_df= (
    weather_2025_df.groupby(["session_key", "meeting_key"]).agg({
        "air_temperature": "mean",
        "track_temperature": "mean",
        "humidity": "mean",
        "wind_speed": "mean",
        "rainfall": "sum",   # total rain during race
        "wind_direction": "mean",  # or use circular mean if needed
    })
    .reset_index()
)

weather_2025_df = weather_2025_df.rename(columns={"session_key": "quali_session"})
weather_df = weather_df.rename(columns={"session_key": "quali_session"})

weather_2025_df.to_csv("weather_2025.csv", index=False)
weather_df.to_csv("weather.csv", index=False)