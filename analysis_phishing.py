"""S17: Phishing FN vs FP analysis and RF importance vs LogReg coefficients."""
# FLOW: NOT called by main.py. Run on its own (Faryal, phishing).
#   data -> src/dataset_manager.py, models -> src/model_benchmark.py,
#   then FN vs FP table (results/phishing_fn_fp.csv) + figures/phishing/logreg_coefficients.png
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import DATASETS
from src.dataset_manager import DataSetManager
from src.model_benchmark import ModelBenchmark

dm = DataSetManager("phishing", DATASETS["phishing"]).load().clean().split().preprocess()
bench = ModelBenchmark().run(dm)
print(bench.summary().to_string(index=False))

# 1. FN vs FP for every model (sklearn layout: [[TN, FP], [FN, TP]])
rows = []
for name, cm in bench.conf_matrices.items():
    tn, fp, fn, tp = cm.ravel()
    rows.append({"model": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp})
fnfp = pd.DataFrame(rows).sort_values("FN")
print("\nFN vs FP (sorted by fewest FN):\n", fnfp.to_string(index=False))
fnfp.to_csv("results/phishing_fn_fp.csv", index=False)

# 2. RF importance vs LogReg (scaled) coefficients
names = [n.split("__", 1)[1] for n in dm.feature_names]
rf = bench.fitted["RandomForest"]
lr = bench.fitted["LogReg (scaled)"]

imp = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False)
coef = pd.Series(lr.coef_[0], index=names)
top_coef = coef.reindex(coef.abs().sort_values(ascending=False).index).head(10)

print("\nTop 10 RF importances:\n", imp.head(10).round(4))
print("\nTop 10 LogReg coefficients:\n", top_coef.round(3))
print("\nFeatures in both top-10 lists:", sorted(set(imp.head(10).index) & set(top_coef.index)))

top_coef.sort_values().plot.barh(figsize=(7, 5), color="teal")
plt.title("Top 10 LogReg (scaled) coefficients")
plt.xlabel("coefficient (positive = pushes towards phishing)")
plt.tight_layout()
plt.savefig("figures/phishing/logreg_coefficients.png", dpi=150)
plt.close()