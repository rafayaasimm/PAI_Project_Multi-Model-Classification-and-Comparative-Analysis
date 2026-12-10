# src/config.py
# Project-wide settings shared by every module:
#   - RANDOM_STATE = 42 and TEST_SIZE = 0.2 (never change, so results are comparable)
#   - DATASETS: one settings entry per dataset (path, target column, columns to drop,
#     positive/dangerous label, sample size, categorical columns).
# Owner: shared. Each member adds ONLY their own dataset entry:
#   Faryal Fatima -> "phishing" (step S06)
#   Rameen Ajmal  -> "android"  (step S07)
#   Abdul Rafay   -> "ids2018"  (step S08)
