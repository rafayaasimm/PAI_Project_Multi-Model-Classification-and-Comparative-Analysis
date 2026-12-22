"""Builds the cross-dataset F1 table (report section 6) from results/*.csv."""
# FLOW: NOT called by main.py. Run AFTER main.py has made results/phishing.csv,
# results/android.csv and results/ids2018.csv -> prints the report section 6 tables
# -> saves results/cross_dataset_f1.csv
import pandas as pd

DATASETS = {"phishing": "Phishing F1", "android": "Android F1", "ids2018": "IDS2018 F1"}
ORDER = [
    "LogReg (unscaled)", "LogReg (scaled)", "KNN k=3", "KNN k=15",
    "DecisionTree (full)", "DecisionTree (depth=10)", "RandomForest", "GradientBoosting",
]


def load_metric(metric):
    """Return a models x datasets table for one metric column of results/*.csv."""
    cols = []
    for key, label in DATASETS.items():
        df = pd.read_csv(f"results/{key}.csv").set_index("model")[metric]
        cols.append(df.rename(label))
    return pd.concat(cols, axis=1).loc[ORDER]


def to_markdown(table):
    """Convert a DataFrame to a markdown table (no extra library needed)."""
    head = "| Model | " + " | ".join(table.columns) + " |"
    sep = "|---|" + "---|" * len(table.columns)
    rows = [f"| {idx} | " + " | ".join(f"{v:.4f}" for v in row) + " |"
            for idx, row in table.iterrows()]
    return "\n".join([head, sep] + rows)


if __name__ == "__main__":
    f1 = load_metric("f1")
    gap = load_metric("overfit_gap")
    gap.columns = [c.replace("F1", "gap") for c in gap.columns]

    print("### Test F1\n" + to_markdown(f1))
    print("\n### Overfit gap (train_acc - test_acc)\n" + to_markdown(gap))

    f1.to_csv("results/cross_dataset_f1.csv")