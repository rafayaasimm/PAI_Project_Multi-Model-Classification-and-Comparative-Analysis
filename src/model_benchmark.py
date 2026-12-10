# src/model_benchmark.py
# ModelBenchmark class: holds the classifiers (Logistic Regression, KNN,
# Decision Tree, Random Forest and their variants), trains them all on the SAME
# split, and scores train + test (accuracy, precision, recall, F1, confusion
# matrix). Produces the summary table saved to results/<dataset>.csv.
# Owner: Faryal Fatima (step S10).
