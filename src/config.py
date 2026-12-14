# src/config.py
# Project-wide settings shared by every module:
#   - RANDOM_STATE = 42 and TEST_SIZE = 0.2 (never change, so results are comparable)
#   - DATASETS: one settings entry per dataset (path, target column, columns to drop,
#     positive/dangerous label, sample size, categorical columns).
# Owner: shared. Each member adds ONLY their own dataset entry:
#   Faryal Fatima -> "phishing" (step S06)
#   Rameen Ajmal  -> "android"  (step S07)
#   Abdul Rafay   -> "ids2018"  (step S08)


RANDOM_STATE = 42   # never change: all models and members must use the same split
TEST_SIZE = 0.2     # 80% train / 20% test

DATASETS = {
    # ---- Faryal Fatima (step S06) -------------------------------------------
    "phishing": {
        "path": "data/dataset_phishing.csv",
        "target": "status",                 # labels: 'legitimate' / 'phishing'
        "drop_cols": ["url"],               # raw text, not used
        "positive_label": "phishing",       # becomes class 1
        "sample_size": None,                # small dataset, use all rows
        "categorical_as_text": [],
    },
    "android": {
    "path": "data/drebin-215-dataset-5560malware-9476-benign.csv",
    "target": "class",
    "drop_cols": [],
    "positive_label": "S",
    "sample_size": None,
    "categorical_as_text": [],
},
}