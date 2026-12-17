# main.py
# Entry point: runs the full pipeline (DataSetManager -> Visualizer ->
# ModelBenchmark) for every dataset in src/config.py, or for one dataset
# given on the command line, and saves results/ and figures/.
# Usage (from the project root):
#   python main.py              # all datasets
#   python main.py phishing     # one dataset
# Owner: Faryal Fatima (step S13).


"""Runs the full pipeline on every dataset in src/config.py.

Owner: Faryal Fatima (step S13).
Usage (from the project root):
    python main.py              # all datasets
    python main.py phishing     # one dataset
"""
import os
import sys

from src.config import DATASETS
from src.dataset_manager import DataSetManager
from src.visualizer import Visualizer
from src.model_benchmark import ModelBenchmark

# Features to plot by class (each member fills their own list)
FEATURES = {
    "phishing": ["google_index", "page_rank", "nb_hyperlinks", "length_url"],
    "android": [],   # Rameen: add 2-3 strong features
    "ids2018": ["Flow Duration", "Tot Fwd Pkts", "Fwd Seg Size Min", "Flow Byts/s"],   # Rafay: log-scale boxplots by class
}

def run_one(name, cfg):
    """Load -> clean -> split -> preprocess -> plot EDA -> train -> evaluate -> plot results."""
    print(f"\n===== {name} =====")
    dm = DataSetManager(name, cfg).load().inspect().clean().split().preprocess()

    viz = Visualizer(f"figures/{name}")
    viz.class_balance(dm.y_train)

    # EDA on the cleaned table with a 0/1 target column added
    eda = dm.df.copy()
    eda["y"] = dm._binary_target(eda)
    viz.correlation_heatmap(eda, "y")

    for feat in FEATURES.get(name, []):
        if feat in eda.columns:
            viz.feature_by_class(eda, feat, "y", log=(name == "ids2018"))

    bench = ModelBenchmark().run(dm)
    summary = bench.summary()
    print(summary.to_string(index=False))

    os.makedirs("results", exist_ok=True)
    summary.to_csv(f"results/{name}.csv", index=False)

    viz.confusion_matrices(bench.conf_matrices)
    viz.model_comparison(summary)
    viz.train_vs_test(summary)
    viz.feature_importance(bench.fitted["RandomForest"], dm.feature_names)
    return summary

if __name__ == "__main__":
    chosen = sys.argv[1:] or list(DATASETS)
    for ds_name in chosen:
        run_one(ds_name, DATASETS[ds_name])