"""Checks how easily IDS2018 attacks can be separated using one or two features."""
# FLOW: NOT called by main.py. Run on its own (report section 6.7).
#   1. data -> src/dataset_manager.py (same steps as main.py STEP 2)
#   2. a tiny depth-3 tree on 1 or 2 features -> prints test F1 and the tree rules
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier, export_text

from src.config import DATASETS
from src.dataset_manager import DataSetManager

FEATURE_SETS = (
    ["numbers__Fwd Seg Size Min"],
    ["numbers__Fwd Seg Size Min", "numbers__Dst Port"],
)

if __name__ == "__main__":
    dm = DataSetManager("ids2018", DATASETS["ids2018"]).load().clean().split().preprocess()
    columns = list(dm.feature_names)

    for features in FEATURE_SETS:
        idx = [columns.index(f) for f in features]
        tree = DecisionTreeClassifier(max_depth=3, random_state=42)
        tree.fit(dm.X_train[:, idx], dm.y_train)
        score = f1_score(dm.y_test, tree.predict(dm.X_test[:, idx]))
        print(features, "test F1 =", round(score, 4))
        print(export_text(tree, feature_names=features))