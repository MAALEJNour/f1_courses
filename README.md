

# 🏎️🏁 F1 Race Duration Prediction

This project builds a machine-learning pipeline to predict Formula 1 race durations using historical race, weather, car telemetry, and qualifying data.
It trains models on past seasons (pre-2025) and evaluates performance on 2025 races, treating them as unseen future data.

⢀⣀⣀⣀⠀⠀⠀⠀⢀⣀⣀⣀⡀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⢸⣿⣿⡿⢀⣠⣴⣾⣿⣿⣿⣿⣇⡀⠀⣀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
⢸⣿⣿⠟⢋⡙⠻⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⣶⣿⡿⠓⡐⠒⢶⣤⣄⡀⠀
⠸⠿⠇⢰⣿⣿⡆⢸⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⠀⣿⣿⡷⠈⣿⣿⣉⠁
⠀⠀⠀⠀⠈⠉⠀⠈⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠀⠈⠉⠁⠀⠈⠉⠉⠀

##  What the Pipeline Does

1. Loads & Merges All Data Sources
	-	Qualifying results (Q1–Q3)
	-	Car telemetry statistics (speed, throttle, rpm, braking…)
	-	Weather data (air temperature, humidity, wind…)
	-	Driver & team information
	-	Race results (duration + DNF/DNS/DSQ flags)
	-	Session metadata (country, meeting key, session key)

All datasets are merged into a clean training table (df_merged.csv) and a 2025 test table (df_merged_2025.csv).

## Data Source

All race, session, car, and weather data was fetched from:

OpenF1 Public API

👉 https://api.openf1.org/v1


##  Race Classification

Each race result is labeled as:

	- DNS – Did Not Start
	- DSQ – Disqualified
	- DNF – Did Not Finish
	- Sprint – duration < 3000 seconds
	- FullRace – full-length race

Only FullRace entries are used for model training/testing.

##  Feature Engineering

The model uses:

Numerical predictors:

● final_qualification_time  
● track_temperature  
● humidity  
● wind_speed  
● wind_direction  
● speed_mean  
● gear_change_count  

Categorical predictors:

Team names are one-hot encoded (dummy variables), aligned across seasons.

##  Machine Learning Models

Four regression models are trained on historical data:

Model Purpose:

| Model                          |          Purpose           |
|:-------------------------------|:--------------------------:|
| GradientBoostingRegressor      |  Main non-linear benchmark |
| RandomForestRegressor          |   Robust, low-bias model   |
| LightGBM Regressor             |   Fast gradient boosting   |  
| Linear Regression              |   Baseline linear model    |


Models are trained only on past seasons and evaluated on 2025.

For every model, we compute:

	•	Predictions for 2025 races
	•	Mean Absolute Error (MAE)
	•	Feature importances
	•	Correlations between predictors and race duration

##  Predicting Winners

Using predicted race durations:

	•	For each race (session_key)
	•	The driver with the lowest predicted duration is selected as the model’s predicted winner.

A comparison with the true 2025 winner allows computing:

	•	Accuracy (%)
	•	Which drivers are over/under-estimated
	•	Per-race prediction error


## Visualizations
You can use plots.py to generate visualizations:

	•	Scatter plots (e.g., wind vs duration)
	•	Cluster visualization of duration vs mean speed (grouping of races into FullRace, Sprint, and DNF races)
	•	Feature correlation heatmap

## Output Files

● df_merged.csv (dataset from 2022 to 2024)

● df_merged_2025.csv (2025 dataset with predicted durations)


● winner_predictions_summary.csv (contains predicted winners per race and error percentage between predicted and true winning times.)


##  Requirements

Install dependencies:

pip install pandas numpy scikit-learn lightgbm seaborn matplotlib scipy


##  Future Improvements

● Predict race positions instead of duration
● Model driver pace evolution per lap
● Use XGBoost or Neural Networks

