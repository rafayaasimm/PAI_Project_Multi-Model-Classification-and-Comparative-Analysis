# src/config.py
# Project-wide settings shared by every module:
#   - RANDOM_STATE = 42 and TEST_SIZE = 0.2 (never change, so results are comparable)
#   - DATASETS: one settings entry per dataset (path, target column, columns to drop,
#     positive/dangerous label, sample size, categorical columns).
# Owner: shared. Each member adds ONLY their own dataset entry:
#   Faryal Fatima -> "phishing" (step S06)
#   Rameen Ajmal  -> "android"  (step S07)
#   Abdul Rafay   -> "ids2018"  (step S08)


# USED BY: src/dataset_manager.py (sample + split) and src/model_benchmark.py (trees)
RANDOM_STATE = 42   # never change: all models and members must use the same split
TEST_SIZE = 0.2     # 80% train / 20% test

# USED BY: main.py (loops over these names) and DataSetManager in src/dataset_manager.py
# (it reads path, target, drop_cols, positive_label, sample_size, categorical_as_text)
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

    # ---- Abdul Rafay (step S08) ---------------------------------------------
    # File chosen: 02-14-2018.csv (Wednesday 14 Feb 2018) from CSE-CIC-IDS2018.
    # Label counts in the full file (1,048,575 rows):
    #   Benign          667,626  (63.7%)  -> class 0
    #   FTP-BruteForce  193,360  (18.4%)  -> class 1 (attack)
    #   SSH-Bruteforce  187,589  (17.9%)  -> class 1 (attack)
    # Why this file: clear benign majority, only 2 attack types, normal size.
    "ids2018": {
        "path": "data/02-14-2018.csv",      # the ONE daily file we use
        "target": "Label",                  # column that holds the answer
        "drop_cols": ["Timestamp"],         # time would leak the attack schedule
        "positive_label": None,             # None = 'Benign' -> 0, any attack -> 1
        "sample_size": 100_000,             # stratified sample (KNN is slow on 1M rows)
        "categorical_as_text": ["Protocol"],  # 0 / 6 / 17 are codes, not amounts
    },
}
