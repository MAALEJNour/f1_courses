import ast
import pandas as pd
import requests
from main import load_or_empty

def extract_final_quali_time(x):
    try:
        arr = ast.literal_eval(x) if isinstance(x, str) else x
        arr = [t for t in arr if t is not None]
        return arr[-1] if len(arr) > 0 else None
    except:
        return None
ses = requests.get ("https://api.openf1.org/v1/sessions", params={"year": 2025}).json ()
sessions_2025 = pd.DataFrame(ses)
qualifying_2025_sessions = sessions_2025[sessions_2025["session_type"] == "Qualifying"]
qualifying_session_2025_keys = qualifying_2025_sessions["session_key"].tolist()
qualifying_2025_df = pd.DataFrame()

# Fetch Q1–Q2–Q3 data
for sk in qualifying_session_2025_keys:
    quali = load_or_empty(f"https://api.openf1.org/v1/session_result?session_key={sk}")
    if not quali.empty:
        quali["session_key"] = sk
        qualifying_2025_df = pd.concat([qualifying_2025_df, quali], ignore_index=True)

# Extract final Q time
qualifying_2025_df["final_qualification_time"] = qualifying_2025_df["duration"].apply(extract_final_quali_time)
# ---- CLEAN: Drop raw arrays completely ----
qualifying_2025_df = qualifying_2025_df.drop(columns=["duration", "gap_to_leader"], errors="ignore")
race_2025_sessions = sessions_2025[sessions_2025["session_type"] == "Race"]
race_session_2025_keys = race_2025_sessions["session_key"].tolist()
# Ensure no "header row inside CSV"
qualifying_2025_df = qualifying_2025_df.reset_index(drop=True)
results_2025_df = pd.DataFrame()
for sk in race_session_2025_keys:
    # result
    res = load_or_empty (f"https://api.openf1.org/v1/session_result?session_key={sk}")
    if not res.empty:
        res["session_key"] = sk
        results_2025_df = pd.concat ([results_2025_df, res], ignore_index=True)


years = [2022, 2023, 2024]
all_sessions = []
for yr in years:
    ses = requests.get("https://api.openf1.org/v1/sessions", params={"year": yr}).json()
    all_sessions.extend(ses)

sessions = pd.DataFrame(all_sessions)
# Qualifying sessions only
qualifying_sessions = sessions[sessions["session_type"] == "Qualifying"]
qualifying_session_keys = qualifying_sessions["session_key"].tolist()
sessions.to_csv("sessions.csv", index=False)

qualifying_df = pd.DataFrame()

# Fetch Q1–Q2–Q3 data
for sk in qualifying_session_keys:
    quali = load_or_empty(f"https://api.openf1.org/v1/session_result?session_key={sk}")
    if not quali.empty:
        quali["session_key"] = sk
        qualifying_df = pd.concat([qualifying_df, quali], ignore_index=True)

# Extract final Q time
qualifying_df["final_qualification_time"] = qualifying_df["duration"].apply(extract_final_quali_time)
# ---- CLEAN: Drop raw arrays completely ----
qualifying_df = qualifying_df.drop(columns=["duration", "gap_to_leader"], errors="ignore")

# Ensure no "header row inside CSV"
qualifying_df = qualifying_df.reset_index(drop=True)

# Save CSV cleanly
qualifying_df.to_csv("qualifying.csv", index=False)
race_sessions = sessions[sessions["session_type"] == "Race"].reset_index (drop=True)
race_sessions_keys = race_sessions["session_key"].tolist ()
results_df = pd.DataFrame()
for sk in race_sessions_keys:
    # result
    res = load_or_empty (f"https://api.openf1.org/v1/session_result?session_key={sk}")
    if not res.empty:
        res["session_key"] = sk
        results_df = pd.concat ([results_df, res], ignore_index=True)


qualifying_2025_df.to_csv("qualifying_2025.csv", index=False)
qualifying_df.to_csv("qualifying.csv", index=False)
results_2025_df.to_csv("results_2025.csv", index=False)
results_df.to_csv("results.csv", index=False)
sessions.to_csv("sessions.csv", index=False)
sessions_2025.to_csv("sessions_2025.csv", index=False)

car_features = pd.read_csv("car_features.csv")
weather_quali = pd.read_csv("weather.csv")
# put everything related to qualifications in one csv
qualifying_full = (
    qualifying_df
    .merge(weather_quali, on="quali_session", how="left")
    .merge(car_features, on=["quali_session", "driver_number"], how="left")
)