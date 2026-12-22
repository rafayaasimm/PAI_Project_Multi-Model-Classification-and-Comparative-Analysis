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
# ==================== HOW THE WHOLE PROJECT FLOWS (start reading here) ====================
# python main.py ids2018  ->  run_one("ids2018", settings)  does these steps in order:
#   STEP 1  settings      -> src/config.py           DATASETS["ids2018"] (file path, label column ...)
#   STEP 2  data          -> src/dataset_manager.py  DataSetManager: load -> inspect -> clean -> split -> preprocess
#   STEP 3  EDA plots     -> src/visualizer.py       class_balance, correlation_heatmap, feature_by_class
#   STEP 4  models        -> src/model_benchmark.py  ModelBenchmark.run(): train + score all 8 models
#   STEP 5  results table -> results/<dataset>.csv   (ModelBenchmark.summary())
#   STEP 6  result plots  -> src/visualizer.py       confusion_matrices, model_comparison, train_vs_test, feature_importance
# Extra scripts (run on their own, AFTER main.py): eda_ids2018.py, balanced_ids2018.py,
# ids2018_separability_check.py, cross_dataset_table.py, eda_phishing.py, analysis_phishing.py,
# android_eda.py, android_depth.py
# ==========================================================================================
import os
import sys

# STEP 1: settings of every dataset live in src/config.py
from src.config import DATASETS
from src.dataset_manager import DataSetManager
from src.visualizer import Visualizer
from src.model_benchmark import ModelBenchmark

# Features to plot by class (each member fills their own list)
# Features drawn as boxplots in STEP 3 (Visualizer.feature_by_class in src/visualizer.py)
FEATURES = {
    "phishing": ["google_index", "page_rank", "nb_hyperlinks", "length_url"],
    "android": [],   # Rameen: add 2-3 strong features
    "ids2018": ["Flow Duration", "Tot Fwd Pkts", "Fwd Seg Size Min", "Flow Byts/s"],   # Rafay: log-scale boxplots by class
}

def run_one(name, cfg):
    """Load -> clean -> split -> preprocess -> plot EDA -> train -> evaluate -> plot results."""
    print(f"\n===== {name} =====")
    # STEP 2 -> src/dataset_manager.py (each method returns self, so they chain):
    #   load()       read the CSV + stratified 100k sample   (DataSetManager.load)
    #   inspect()    print missing / inf / duplicates / class counts
    #   clean()      the 7 cleaning steps (Timestamp, inf -> NaN, duplicates, constant columns ...)
    #   split()      80% train / 20% test, stratify=y, random_state=42
    #   preprocess() fill NaN + one-hot + scale, fit on TRAIN only (no leakage)
    dm = DataSetManager(name, cfg).load().inspect().clean().split().preprocess()

    # STEP 3 -> src/visualizer.py: EDA plots, saved in figures/<dataset>/
    viz = Visualizer(f"figures/{name}")
    # Visualizer.class_balance -> figures/<dataset>/class_balance.png
    viz.class_balance(dm.y_train)

    # EDA on the cleaned table with a 0/1 target column added
    eda = dm.df.copy()
    # _binary_target is in src/dataset_manager.py: label -> 0/1 (1 = attack)
    eda["y"] = dm._binary_target(eda)
    # Visualizer.correlation_heatmap -> correlation_heatmap.png
    viz.correlation_heatmap(eda, "y")

    # Visualizer.feature_by_class -> dist_<feature>.png (log scale for ids2018)
    for feat in FEATURES.get(name, []):
        if feat in eda.columns:
            viz.feature_by_class(eda, feat, "y", log=(name == "ids2018"))

    # STEP 4 -> src/model_benchmark.py
    #   ModelBenchmark() builds the 8 models (__init__), run(dm) trains each one on dm's data
    #   and scores train + test (accuracy, precision, recall, F1, confusion matrix)
    bench = ModelBenchmark().run(dm)
    # STEP 5: summary() makes the score table, best F1 first, with overfit_gap
    summary = bench.summary()
    print(summary.to_string(index=False))

    os.makedirs("results", exist_ok=True)
    # saved as results/<dataset>.csv, e.g. results/ids2018.csv (table in report 5.4)
    summary.to_csv(f"results/{name}.csv", index=False)

    # STEP 6 -> src/visualizer.py: result plots
    viz.confusion_matrices(bench.conf_matrices)
    viz.model_comparison(summary)
    viz.train_vs_test(summary)
    viz.feature_importance(bench.fitted["RandomForest"], dm.feature_names)
    return summary

# PROGRAM STARTS HERE: no name given -> run all 3 datasets; else only the one given
if __name__ == "__main__":
    chosen = sys.argv[1:] or list(DATASETS)
    for ds_name in chosen:
        run_one(ds_name, DATASETS[ds_name])