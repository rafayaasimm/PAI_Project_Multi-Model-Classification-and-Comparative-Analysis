# balanced_ids2018.py
# IDS2018 imbalance experiment (step S21, owner: Abdul Rafay).
#   1. The accuracy trap: a lazy model that always says "Benign"
#   2. LogReg and Random Forest, normal vs class_weight="balanced"
# Saves the table to results/ids2018_balanced.csv
# Run from the project root:  python balanced_ids2018.py

# FLOW: NOT called by main.py. Run on its own AFTER main.py.
#   1. data   -> src/dataset_manager.py (same load/clean/split/preprocess as main.py STEP 2)
#   2. lazy "always Benign" model -> shows the accuracy trap
#   3. LogReg + RandomForest, normal vs class_weight="balanced" -> results/ids2018_balanced.csv
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

from src.config import DATASETS, RANDOM_STATE
from src.dataset_manager import DataSetManager

# ---------- 1. Data: same sample, same cleaning, same split as main.py ----------
dm = DataSetManager("ids2018", DATASETS["ids2018"]).load().clean().split().preprocess()
print("attack share in test set:", round(dm.y_test.mean() * 100, 2), "%")

# ---------- 2. The accuracy trap ----------
lazy = [0] * len(dm.y_test)          # always predict "Benign"
print("\nLazy model (always Benign)")
print("Accuracy:", round(accuracy_score(dm.y_test, lazy), 4), "  <- looks good")
print("Recall  :", recall_score(dm.y_test, lazy), "       <- catches NO attack")

# ---------- 3. Normal vs balanced models ----------
# (model, uses scaled data?) -- LogReg needs scaled data, Random Forest does not
models = {
    "LogReg (scaled)": (LogisticRegression(max_iter=1000), True),
    "LogReg (scaled, balanced)": (LogisticRegression(max_iter=1000, class_weight="balanced"), True),
    "RandomForest": (RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE), False),
    "RandomForest (balanced)": (RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE,
                                                       class_weight="balanced"), False),
}

rows = []
for name, (model, scaled) in models.items():
    X_train = dm.X_train_scaled if scaled else dm.X_train
    X_test = dm.X_test_scaled if scaled else dm.X_test

    model.fit(X_train, dm.y_train)                                  # train
    predicted = model.predict(X_test)                               # predict

    tn, fp, fn, tp = confusion_matrix(dm.y_test, predicted).ravel()  # evaluate
    rows.append({
        "model": name,
        "accuracy": accuracy_score(dm.y_test, predicted),
        "precision": precision_score(dm.y_test, predicted),
        "recall": recall_score(dm.y_test, predicted),
        "f1": f1_score(dm.y_test, predicted),
        "missed_attacks_FN": fn,
        "false_alarms_FP": fp,
    })

table = pd.DataFrame(rows).round(4)
print("\n", table.to_string(index=False))
table.to_csv("results/ids2018_balanced.csv", index=False)
print("\nsaved: results/ids2018_balanced.csv")
