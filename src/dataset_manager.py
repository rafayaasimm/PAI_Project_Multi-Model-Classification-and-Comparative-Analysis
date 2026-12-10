# src/dataset_manager.py
# DataSetManager class: loads one dataset from its config entry, inspects it,
# cleans it (duplicates, missing values, infinities), makes a stratified
# train/test split and does leak-free preprocessing (imputers, encoders and
# scalers fit on the TRAINING set only). Provides scaled and unscaled X for
# the models, plus 0/1 labels (1 = the dangerous class).
# Owner: Abdul Rafay (step S09).
