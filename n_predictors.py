import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from lightgbm import LGBMRegressor


# ------------------------------------------------------------
# Function to classify race types using DNS / DSQ / DNF flags
# and duration threshold for FullRace vs Sprint
# ------------------------------------------------------------
def classify_race(row):
    # Priority 1: Explicit race status flags
    if row["dns"]:
        return "DNS"   # Did Not Start
    if row["dsq"]:
        return "DSQ"   # Disqualified
    if row["dnf"]:
        return "DNF"   # Did Not Finish

    # Priority 2: Distinguish Sprint vs FullRace by duration
    dur = row["duration"]
    if dur < 3000:
        return "Sprint"
    else:
        return "FullRace"


# ============================================================
#                 LOAD HISTORICAL DATA (Training)
# ============================================================

qualifying_df = pd.read_csv("load_data/qualifying.csv")
weather_df     = pd.read_csv("load_data/weather.csv")
car_df         = pd.read_csv("load_data/car_features.csv")
results_df     = pd.read_csv("load_data/results.csv")
drivers_df     = pd.read_csv("load_data/drivers.csv")
sessions_df    = pd.read_csv("load_data/sessions.csv")

# Keep team name only
drivers_df = drivers_df[["driver_number", "team_name"]]

# Rename session_key → quali_session (required for merging)
qualifying_df = qualifying_df.rename(columns={"session_key": "quali_session"})

# Keep only final qualifying result for each driver/weekend (Q3 > Q2 > Q1)
qualifying_df = (
    qualifying_df
      .sort_values(by="quali_session")
      .groupby(["meeting_key", "driver_number"], as_index=False)
      .last()
)

# Merge qualifying + weather + car telemetry + team
qualifying_full = (
    qualifying_df
    .merge(weather_df, on=["quali_session", "meeting_key"], how="left")
    .merge(car_df,    on=["quali_session", "driver_number", "meeting_key"], how="left")
    .merge(drivers_df, on="driver_number", how="left")
)

# Convert categorical team names into dummy columns
qualifying_full = pd.get_dummies(qualifying_full, columns=["team_name"], drop_first=True)

# Merge race results with all qualifying/carmetrics/weather data
df = results_df[["session_key", "meeting_key", "driver_number", "duration"]]
df = df.merge(qualifying_full, on=["meeting_key", "driver_number"], how="left")
df = df.merge(sessions_df[["country_key", "session_key"]], on="session_key", how="left")

# Remove entries with missing duration
df = df.dropna(subset=["duration"]).reset_index(drop=True)

# Apply race classification function
df["race_type"] = df.apply(classify_race, axis=1)

# Save merged training dataset
df.to_csv("df_merged.csv", index=False)


# ============================================================
#                 LOAD 2025 DATA (Testing)
# ============================================================

qualifying_df_2025 = pd.read_csv("load_data/qualifying_2025.csv")
weather_df_2025    = pd.read_csv("load_data/weather_2025.csv")
car_df_2025        = pd.read_csv("load_data/car_features_2025.csv")
results_df_2025    = pd.read_csv("load_data/results_2025.csv")
drivers_df_2025    = pd.read_csv("load_data/drivers.csv")
sessions_df_2025   = pd.read_csv("load_data/sessions_2025.csv")

drivers_df_2025 = drivers_df_2025[["driver_number", "team_name"]]

# Prepare qualifying data (same logic as historical)
qualifying_df_2025 = qualifying_df_2025.rename(columns={"session_key": "quali_session"})
qualifying_df_2025 = (
    qualifying_df_2025
      .sort_values(by="quali_session")
      .groupby(["meeting_key", "driver_number"], as_index=False)
      .last()
)

# Merge all qualifying + weather + car metrics
qualifying_full_2025 = (
    qualifying_df_2025
    .merge(weather_df_2025, on=["quali_session", "meeting_key"], how="left")
    .merge(car_df_2025,    on=["quali_session", "driver_number", "meeting_key"], how="left")
    .merge(drivers_df_2025, on="driver_number", how="left")
)

# Dummy encode teams for 2025 data
qualifying_full_2025 = pd.get_dummies(qualifying_full_2025, columns=["team_name"], drop_first=True)

# Merge 2025 results with feature tables
df_2025 = results_df_2025[["session_key", "meeting_key", "driver_number", "duration"]]
df_2025 = df_2025.merge(qualifying_full_2025, on=["meeting_key", "driver_number"], how="left")
df_2025 = df_2025.merge(sessions_df_2025[["country_key", "session_key"]], on="session_key", how="left")

# Classify race type for 2025
df_2025["race_type"] = df_2025.apply(classify_race, axis=1)
df_2025 = df_2025.dropna(subset=["duration"]).reset_index(drop=True)

# Save merged 2025 dataset
df_2025.to_csv("df_merged_2025.csv", index=False)


# ============================================================
#           KEEP ONLY FULL-LENGTH RACES FOR TRAINING
# ============================================================

df      = df[df["race_type"] == "FullRace"].reset_index(drop=True)
df_2025 = df_2025[df_2025["race_type"] == "FullRace"].reset_index(drop=True)

# Identify all training team dummy columns
team_cols = [c for c in df.columns if c.startswith("team_name_")]

# Ensure 2025 has the same dummy columns
for col in team_cols:
    if col not in df_2025.columns:
        df_2025[col] = 0   # 0 = driver is not in that team


# ============================================================
#       FEATURE MATRIX (X) FOR TREE MODELS (GB, RF, LGBM)
#       Removed features such as air_temperature and speed_max
#       because they are highly correlated with track_temperature
#       and speed_mean respectively, making them redundant.
# ============================================================

X = df[[
    "final_qualification_time",
 #   "air_temperature",
    "track_temperature",
    "humidity",
    "wind_speed",
    "wind_direction",
    "speed_mean",
 #   "speed_max",
    "gear_change_count",
] + team_cols]

X_2025 = df_2025[[
    "final_qualification_time",
   # "air_temperature",
    "track_temperature",
    "humidity",
    "wind_speed",
    "wind_direction",
    "speed_mean",
  #  "speed_max",
    "gear_change_count",
] + team_cols]

y = df["duration"]


# ============================================================
#             FIT MEDIAN IMPUTER FOR ALL TREE MODELS
# ============================================================

imputer = SimpleImputer(strategy="median")
X_imputed     = imputer.fit_transform(X)
X_2025_imputed = imputer.transform(X_2025)


# ============================================================
#                   MODEL 1: GRADIENT BOOSTING
# ============================================================

model = GradientBoostingRegressor(
    n_estimators=800,
    max_depth=4,
    learning_rate=0.01,
    subsample=0.8,
    random_state=42
)
model.fit(X_imputed, y)

df_2025["pred_gb"] = model.predict(X_2025_imputed)
mae_2025 = mean_absolute_error(df_2025["duration"], df_2025["pred_gb"])
print(f"MAE on 2025 (GradientBoosting): {mae_2025:.3f}")

print(pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False))


# ============================================================
#                    MODEL 2: RANDOM FOREST
# ============================================================

model1 = RandomForestRegressor(
    n_estimators=1200,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1
)
model1.fit(X_imputed, y)

df_2025["pred_rf"] = model1.predict(X_2025_imputed)
mae_2025 = mean_absolute_error(df_2025["duration"], df_2025["pred_rf"])
print(f"MAE on 2025 (RandomForest): {mae_2025:.3f}")


# ============================================================
#                    MODEL 3: LIGHTGBM
# ============================================================

model2 = LGBMRegressor(
    n_estimators=800,
    learning_rate=0.03,
    max_depth=-1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model2.fit(X_imputed, y)

df_2025["pred_lgbm"] = model2.predict(X_2025_imputed)
mae_2025 = mean_absolute_error(df_2025["duration"], df_2025["pred_lgbm"])
print(f"MAE on 2025 (LGBM): {mae_2025:.3f}")




# ============================================================
#                MODEL 4: LINEAR REGRESSION
# ============================================================

# Training feature matrix for linear regression (different set)
X_linear = df[[
    "final_qualification_time",
    "track_temperature",
    "humidity",
    "wind_speed",
    "rainfall",
    "wind_direction",
    "position",
    "speed_max",
    "throttle_mean",
  #  "throttle_max",
    "rpm_mean",
    "brake_mean",
    "drs_on_ratio",
    "gear_change_count",
] + team_cols]

# 2025 feature matrix for linear regression
X_2025_linear = df_2025[[
    "final_qualification_time",
    "track_temperature",
    "humidity",
    "wind_speed",
    "rainfall",
    "wind_direction",
    "position",
    "speed_max",
    "throttle_mean",
    "throttle_max",
    "rpm_mean",
    "brake_mean",
    "drs_on_ratio",
    "gear_change_count",
] + team_cols]

# Fit imputer + scaler on linear regression features
imputer_lin = SimpleImputer(strategy="median")
scaler       = sklearn.preprocessing.StandardScaler()

X_linear_imp = imputer_lin.fit_transform(X_linear)
X_linear_imp = scaler.fit_transform(X_linear_imp)

# Apply same transforms to 2025 data
X_2025_linear_imp = imputer_lin.transform(X_2025_linear)
X_2025_linear_imp = scaler.transform(X_2025_linear_imp)

# Train linear regression
lin_reg = LinearRegression()
lin_reg.fit(X_linear_imp, y)

df_2025["pred_lr"] = lin_reg.predict(X_2025_linear_imp)
mae_2025 = mean_absolute_error(df_2025["duration"], df_2025["pred_lr"])
print(f"MAE on 2025 (Linear Regression): {mae_2025:.3f}")


# Save the full 2025 enriched dataset
df_2025.to_csv("df_merged_2025.csv", index=False)
pd.DataFrame(X_imputed, columns=X.columns).to_csv("X_imputed.csv", index=False)
pd.DataFrame(X, columns=X.columns).to_csv("X_raw.csv", index=False)
y.to_csv("y.csv", index=False)