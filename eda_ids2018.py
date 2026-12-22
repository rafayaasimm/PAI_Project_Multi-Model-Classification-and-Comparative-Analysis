# eda_ids2018.py
# Extra EDA for IDS2018 that main.py does not draw (step S20, owner: Abdul Rafay).
#   1. Attack types before and after cleaning (bar chart)
#   2. Is Dst Port giving the answer away? (table: port 21 / 22 / other vs label)
# main.py already draws: binary class balance, correlation heatmap and the
# log-scale feature boxplots (FEATURES["ids2018"]).
# Run from the project root:  python eda_ids2018.py

# FLOW: NOT called by main.py. Run on its own.
#   1. data -> src/dataset_manager.py: load() (before cleaning) then clean() (after cleaning)
#   2. bar chart -> figures/ids2018/attack_types.png
#   3. Dst Port table (printed)
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # save files without opening windows
import matplotlib.pyplot as plt

from src.config import DATASETS
from src.dataset_manager import DataSetManager

# ---------- 1. Load the 100k sample, keep a copy BEFORE cleaning ----------
dm = DataSetManager("ids2018", DATASETS["ids2018"]).load()
before = dm.df["Label"].value_counts()

dm.clean()
after = dm.df["Label"].value_counts()

# ---------- 2. Plot: attack types before vs after cleaning ----------
counts = pd.DataFrame({"before cleaning": before, "after cleaning": after}).fillna(0)
print(counts)

counts.plot.bar(figsize=(7, 4))
plt.yscale("log")                # Benign is much bigger, log scale shows the small bars too
plt.ylabel("Number of flows (log scale)")
plt.xticks(rotation=0)
plt.title("IDS2018 attack types before and after cleaning")
plt.tight_layout()
plt.savefig("figures/ids2018/attack_types.png", dpi=150)
plt.close("all")

# ---------- 3. Dst Port check: FTP uses port 21, SSH uses port 22 ----------
port = dm.df["Dst Port"].where(dm.df["Dst Port"].isin([21, 22]), "other")
print("\nDst Port vs Label:")
print(pd.crosstab(port, dm.df["Label"]))

print("\nplot saved: figures/ids2018/attack_types.png")
