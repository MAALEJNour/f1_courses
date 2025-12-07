import pandas as pd
from main import load_or_empty


qualifying_2025_df = pd.read_csv ("qualifying_2025.csv")
qualifying_df = pd.read_csv ("qualifying.csv")
results_2025_df = pd.read_csv ("results_2025.csv")
results_df = pd.read_csv ("results.csv")
unique_drivers = results_df["driver_number"].unique().tolist()
unique_2025_drivers = results_2025_df["driver_number"].unique().tolist()
keys = qualifying_df["session_key"].unique().tolist()
keys_2025 = qualifying_2025_df["session_key"].unique().tolist()
#car_data = pd.DataFrame()
#for sk in keys:
#    for d in unique_drivers:
#        url = (
#            f"https://api.openf1.org/v1/car_data?"
#            f"session_key={sk}&driver_number={d}&speed>=200"
#        )
#        df = load_or_empty (url)
#        if not df.empty:
#            df["session_key"] = sk
#            df["driver_number"] = d
#            car_data = pd.concat ([car_data, df], ignore_index=True)

#car_data.to_csv ("car_data.csv")


car_data = pd.DataFrame()
for sk in keys_2025:
    for d in unique_2025_drivers:
        url = (
            f"https://api.openf1.org/v1/car_data?"
            f"session_key={sk}&driver_number={d}&speed>=200"
        )
        df = load_or_empty (url)
        if not df.empty:
            df["session_key"] = sk
            df["driver_number"] = d
            car_data = pd.concat ([car_data, df], ignore_index=True)

car_data.to_csv ("car_data_2025.csv")