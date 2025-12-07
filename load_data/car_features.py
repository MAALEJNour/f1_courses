import pandas as pd

car_data = pd.read_csv("car_data_2025.csv")

def summarize_car_data(car_df):
    """
    Input:
        car_df = raw car_data with many rows per driver per session_key

    Output:
        One row per (session_key, driver_number)
    """

    # --- Define aggregation for each metric ---
    agg_funcs = {
        "speed": ["mean", "max"],
        "throttle": ["mean", "max"],
        "rpm": "mean",
        "brake": "mean",
    }

    # --------------- BASIC AGGREGATIONS ---------------
    summary = (
        car_df.groupby(["session_key", "driver_number", "meeting_key"])
        .agg(agg_funcs)
    )

    # flatten multi-index columns
    summary.columns = [
        f"{col}_{stat}" for col, stat in summary.columns
    ]
    summary = summary.reset_index()

    # --------------- ADVANCED FEATURES ---------------

    # DRS ON (drs >= 10)
    drs_on = (
        car_df.assign(drs_on=car_df["drs"] >= 10)
        .groupby(["session_key", "driver_number", "meeting_key"])["drs_on"]
        .mean()
        .reset_index(name="drs_on_ratio")
    )

    # Brake > 0 ratio
    brake_ratio = (
        car_df.assign(brake_on=car_df["brake"] > 0)
        .groupby(["session_key", "driver_number", "meeting_key"])["brake_on"]
        .mean()
        .reset_index(name="brake_ratio")
    )

    # Gear change count
    gear_changes = (
        car_df.sort_values(["session_key", "driver_number", "date"])
        .groupby(["session_key", "driver_number", "meeting_key"])["n_gear"]
        .apply(lambda g: (g.diff().abs() > 0).sum())
        .reset_index(name="gear_change_count")
    )

    # Merge all features
    final = (
        summary
        .merge(drs_on, on=["session_key", "driver_number", "meeting_key"], how="left")
        .merge(brake_ratio, on=["session_key", "driver_number", "meeting_key"], how="left")
        .merge(gear_changes, on=["session_key", "driver_number", "meeting_key"], how="left")
    )

    return final

car_features = summarize_car_data(car_data)
car_features = car_features.rename(columns={"session_key": "quali_session"})
car_features.to_csv("car_features_2025.csv", index=False)