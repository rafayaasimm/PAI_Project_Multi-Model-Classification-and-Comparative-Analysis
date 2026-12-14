import pandas as pd
import matplotlib.pyplot as plt
from src.visualizer import Visualizer

# ---------- 1. Load ----------
df = pd.read_csv("data/drebin-215-dataset-5560malware-9476-benign.csv", low_memory=False)
print("shape:", df.shape)
print("duplicates:", df.duplicated().sum())

# ---------- 2. '?' wala column number banao ----------
col = "TelephonyManager.getSimCountryIso"
df[col] = pd.to_numeric(df[col], errors="coerce")
print("NaN in", col, ":", df[col].isna().sum())

# ---------- 3. Duplicates hatao + target 0/1 ----------
df2 = df.drop_duplicates().copy()
df2["y"] = (df2["class"] == "S").astype(int)
print("rows:", len(df), "->", len(df2))
print(df2["class"].value_counts())
print(df2["class"].value_counts(normalize=True).round(3))
print("constant columns:", [c for c in df2.columns if df2[c].nunique() == 1])

features = [c for c in df2.columns if c not in ("class", "y")]
viz = Visualizer("figures/android")

# ---------- 4. Plot 1 & 2: class balance + correlation heatmap ----------
viz.class_balance(df2["y"])
viz.correlation_heatmap(df2.drop(columns=["class"]), "y")

# ---------- 5. Plot 3: top 10 features, malware vs benign ----------
rate = df2.groupby("class")[features].mean().T
rate["diff"] = (rate["S"] - rate["B"]).abs()
top10 = rate.sort_values("diff", ascending=False).head(10)
top10[["S", "B"]].plot.barh(figsize=(9, 6))
plt.xlabel("Share of apps with flag = 1")
plt.title("Top 10 features: malware (S) vs benign (B)")
plt.tight_layout()
plt.savefig("figures/android/top10_flags_by_class.png", dpi=150)
plt.close("all")
print(top10[["S", "B"]].round(3))

# ---------- 6. Plot 4: flags per app histogram ----------
df2["flags_set"] = df2[features].sum(axis=1)
plt.figure(figsize=(8, 5))
plt.hist(df2.loc[df2["y"] == 0, "flags_set"], bins=40, alpha=0.6, label="Benign (B)")
plt.hist(df2.loc[df2["y"] == 1, "flags_set"], bins=40, alpha=0.6, label="Malware (S)")
plt.xlabel("Number of flags set per app")
plt.ylabel("Number of apps")
plt.title("Flags set per app, by class")
plt.legend()
plt.tight_layout()
plt.savefig("figures/android/flags_per_app.png", dpi=150)
plt.close("all")
print(df2.groupby("class")["flags_set"].mean().round(1))

print("plots saved")