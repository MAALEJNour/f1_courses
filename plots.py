import os
import pandas as pd
from plotnine import  labs, geom_smooth
import matplotlib.pyplot as plt
import seaborn as sns
from plotnine import ggplot, aes, geom_point, facet_wrap, theme_bw
from scipy.stats import pearsonr, spearmanr

# Load your merged dataset
df = pd.read_csv("df_merged.csv")
X_imputed = pd.read_csv("X_imputed.csv")
X = pd.read_csv("X_raw.csv")
y = pd.read_csv("y.csv")["duration"]
# save in plots directory
os.chdir("plots/")
# ggplot-style scatter plot
(
    ggplot(df, aes(x="final_qualification_time", y="duration"))
    + geom_point(alpha=0.6)
    + labs(
        title="Qualifying Time vs Race Duration",
        x="Final Qualifying Time (Q3/Q2/Q1)",
        y="Race Duration (seconds)"
    )
    + theme_bw()
)


# Wind direction vs duration
p1 = (
    ggplot(df, aes(x="wind_direction", y="duration"))
    + geom_point(alpha=0.5)
    + geom_smooth(method="lm", se=False)
    + labs(title="Wind Direction vs Race Duration")
    + theme_bw()
)
p1.save("wind_direction_vs_duration.png", dpi=300)

# Air temperature vs duration
p2 = (
    ggplot(df, aes(x="air_temperature", y="duration"))
    + geom_point(alpha=0.5)
    + geom_smooth(method="lm", se=False)
    + labs(title="Air Temperature vs Race Duration")
    + theme_bw()
)
p2.save("air_temperature_vs_duration.png", dpi=300)


p3 = (
    ggplot(df, aes(x="speed_mean", y="duration"))
    + geom_point(alpha=0.5)
    + geom_smooth(method="lm", se=False)
    + labs(title="Mean speed vs Race Duration")
    + theme_bw()
)
p3.save("mean_speed_vs_duration.png", dpi=300)



p4 = (
    ggplot(df, aes(x="speed_mean", y="duration", color="race_type"))
    + geom_point(alpha=0.7)
    + geom_smooth (method="lm", se=False)
    + facet_wrap("~ race_type")
    + theme_bw()
)
p4.save("clusters_by_race_type.png", dpi=300)



# ============================================================
#                CORRELATION HEATMAP FOR FEATURES
# ============================================================

df_corr = pd.DataFrame(X_imputed, columns=X.columns).corr()
plt.figure(figsize=(14, 10))
sns.heatmap(df_corr, annot=False, cmap="coolwarm", center=0)
plt.title("Correlation Matrix of Predictors (X)")
plt.show()



# ============================================================
#                CORRELATION WITH TARGET (Y), relevant for linear regression
# ============================================================

X_df = pd.DataFrame(X_imputed, columns=X.columns)
correlation_results = []

for col in X_df.columns:
    x = X_df[col]
    y_values = y.values

    pearson_corr, _  = pearsonr(x, y_values)
    spearman_corr, _ = spearmanr(x, y_values)

    correlation_results.append({
        "feature": col,
        "pearson_corr": pearson_corr,
        "spearman_corr": spearman_corr
    })

corr_df = pd.DataFrame(correlation_results)
corr_df = corr_df.sort_values(by="pearson_corr", key=lambda s: abs(s), ascending=False)
print(corr_df)
