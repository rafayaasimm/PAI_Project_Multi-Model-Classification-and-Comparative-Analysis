# android_eda.py  (S18) - Android ke do extra EDA plots
# FLOW: NOT called by main.py. Run on its own (Rameen, Android).
#   data -> src/dataset_manager.py load() + clean() -> 2 plots in figures/android/
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import DATASETS
from src.dataset_manager import DataSetManager

# saaf (cleaned) table lo, split ya scaling ki zaroorat nahi
dm = DataSetManager("android", DATASETS["android"]).load().clean()
df = dm.df.copy()
df["y"] = dm._binary_target(df)          # 1 = malware, 0 = benign
features = [c for c in df.columns if c not in ("class", "y")]

# Plot 1: top-10 flags jin mein malware aur benign ka farq sabse zyada hai
rate = df.groupby("y")[features].mean().T        # har flag ka share (0 se 1)
rate["diff"] = (rate[1] - rate[0]).abs()
top10 = rate.sort_values("diff", ascending=False).head(10)
top10[[0, 1]].rename(columns={0: "benign", 1: "malware"}).plot.barh(figsize=(8, 6))
plt.title("Top 10 flags: share of apps with flag = 1")
plt.tight_layout()
plt.savefig("figures/android/top10_flags_by_class.png", dpi=150)
plt.close("all")

# Plot 2: har app mein kitne flags set hain (malware vs benign)
df["n_flags"] = df[features].sum(axis=1)
plt.figure(figsize=(7, 4))
plt.hist(df[df["y"] == 0]["n_flags"], bins=30, alpha=0.6, label="benign")
plt.hist(df[df["y"] == 1]["n_flags"], bins=30, alpha=0.6, label="malware")
plt.xlabel("flags set per app")
plt.ylabel("number of apps")
plt.legend()
plt.title("Flags per app by class")
plt.tight_layout()
plt.savefig("figures/android/flags_per_app.png", dpi=150)
plt.close("all")

print(top10[[0, 1]])