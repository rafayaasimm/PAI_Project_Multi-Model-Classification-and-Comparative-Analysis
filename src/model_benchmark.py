# src/model_benchmark.py
# ModelBenchmark class: holds the classifiers (Logistic Regression, KNN,
# Decision Tree, Random Forest and their variants), trains them all on the SAME
# split, and scores train + test (accuracy, precision, recall, F1, confusion
# matrix). Produces the summary table saved to results/<dataset>.csv.
# Owner: Faryal Fatima (step S10).


# src/model_benchmark.py
# ModelBenchmark class: holds the classifiers (Logistic Regression, KNN,
# Decision Tree, Random Forest and their variants), trains them all on the SAME
# split, and scores train + test (accuracy, precision, recall, F1, confusion
# matrix). Produces the summary table saved to results/<dataset>.csv.
# Owner: Faryal Fatima (step S10).

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

from src.config import RANDOM_STATE


class ModelBenchmark:
    """Holds all models, trains them on the SAME split and scores train + test.

    Each entry is name -> (model, uses_scaled_data).
    Distance / gradient models (KNN, LogReg-scaled) get scaled data;
    trees get unscaled data because scaling cannot change their splits.
    """

    def __init__(self):
        """Create the model dictionary and empty containers for the results."""
        self.models ={
            "LogReg (unscaled)": (LogisticRegression(max_iter=1000), False),
            "LogReg (scaled)": (LogisticRegression(max_iter=1000), True),

            "KNN k=3": (KNeighborsClassifier(n_neighbors=3, n_jobs=-1), True),
            "KNN k=15": (KNeighborsClassifier(n_neighbors=15, n_jobs=-1), True),

            "DecisionTree (full)": (DecisionTreeClassifier(random_state=RANDOM_STATE), False),
            "DecisionTree (depth=10)": (DecisionTreeClassifier(max_depth=10,random_state=RANDOM_STATE), False),

            "RandomForest": (RandomForestClassifier(n_estimators=200, n_jobs=-1,random_state=RANDOM_STATE), False),
            # Optional bonus (step S22):
            # "SVC": (SVC(), True),
            # "GradientBoosting": (GradientBoostingClassifier(random_state=RANDOM_STATE), False),
        }
        self.results = []        # one dict per model
        self.conf_matrices = {}  # name -> 2x2 array (test set)
        self.fitted = {}         # name -> trained model

    @staticmethod
    def _scores(y_true, y_pred):
        """Accuracy, precision, recall and F1 for the dangerous class (label 1)."""
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
        }

    def run(self, dm):
        """Train every model on dm's data and record train + test scores."""
        for name, (model, scaled) in self.models.items():
            X_tr = dm.X_train_scaled if scaled else dm.X_train
            X_te = dm.X_test_scaled if scaled else dm.X_test
            print(f"  training {name} ...")

            model.fit(X_tr, dm.y_train)
            train_pred = model.predict(X_tr)
            test_pred = model.predict(X_te)

            tr = self._scores(dm.y_train, train_pred)
            te = self._scores(dm.y_test, test_pred)

            self.results.append({
                "model": name,
                "train_acc": tr["accuracy"], "test_acc": te["accuracy"],
                "precision": te["precision"], "recall": te["recall"],
                "f1": te["f1"], "train_f1": tr["f1"]})
            
            self.conf_matrices[name] = confusion_matrix(dm.y_test, test_pred)
            self.fitted[name] = model
        return self

    def summary(self):
        """Comparison table, best test F1 first. overfit_gap = train_acc - test_acc."""
        df = pd.DataFrame(self.results)
        df["overfit_gap"] = df["train_acc"] - df["test_acc"]
        return df.sort_values("f1", ascending=False).round(4).reset_index(drop=True)