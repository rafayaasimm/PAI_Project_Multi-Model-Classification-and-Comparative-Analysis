"""S16: Phishing EDA numbers and two extra plots. Run from the project root."""
# FLOW: NOT called by main.py. Run on its own (Faryal, phishing).
#   reads the CSV directly, prints EDA numbers, plots with src/visualizer.py -> figures/phishing/
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import DATASETS
from src.visualizer import Visualizer

cfg = DATASETS["phishing"]
df = pd.read_csv(cfg["path"]).drop(columns=cfg["drop_cols"])
df["y"] = (df[cfg["target"]] == cfg["positive_label"]).astype(int)
features = df.columns.drop([cfg["target"], "y"])

# 1. Size, missing values, duplicates
print("shape:", df.shape)
print("missing values:", int(df.isna().sum().sum()))
print("duplicate rows:", int(df.duplicated().sum()))

# 2. Class balance
print("\nclass counts:\n", df[cfg["target"]].value_counts())
print((df[cfg["target"]].value_counts(normalize=True) * 100).round(2))

# 3. Columns where -1 means "unknown"
minus_one = (df[features] == -1).sum()
print("\ncolumns containing -1:\n", minus_one[minus_one > 0])

# 4. Top 15 features correlated with the target
corr = df[features.tolist() + ["y"]].corr()["y"].drop("y")
print("\ntop 15 |correlation| with target:\n",corr.abs().sort_values(ascending=False).head(15).round(3))

# 5. Outliers in length_url using the IQR rule
for col in ["length_url", "nb_hyperlinks"]:
    q1, q3 = df[col].quantile([0.25, 0.75])
    high = q3 + 1.5 * (q3 - q1)
    print(f"\n{col}: upper fence = {high:.1f}, outliers = {int((df[col] > high).sum())}")
    print(df.groupby("y")[col].median().rename({0: "legit median", 1: "phishing median"}))

# 6. Plots
viz = Visualizer("figures/phishing")
viz.correlation_heatmap(df, "y", top_n=15)

plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="y", y="length_url")
plt.yscale("log")
plt.title("length_url by class (log scale)")
viz._save("length_url_outliers")
print("\nplots saved in figures/phishing/")