# android_depth.py  (S19) - depth vs accuracy aur Hamming KNN
# FLOW: NOT called by main.py. Run on its own (Rameen, Android).
#   data -> src/dataset_manager.py -> tree depth sweep (figures/android/depth_vs_accuracy.png) + Hamming KNN
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import recall_score, f1_score

from src.config import DATASETS, RANDOM_STATE
from src.dataset_manager import DataSetManager

dm = DataSetManager("android", DATASETS["android"]).load().clean().split().preprocess()

# Part 1: alag alag depth par tree chalao
depths = [2, 4, 6, 8, 10, 15, 20, None]
train_acc, test_acc = [], []
for d in depths:
    tree = DecisionTreeClassifier(max_depth=d, random_state=RANDOM_STATE)
    tree.fit(dm.X_train, dm.y_train)
    train_acc.append(tree.score(dm.X_train, dm.y_train))
    test_acc.append(tree.score(dm.X_test, dm.y_test))
    print(d, round(train_acc[-1], 4), round(test_acc[-1], 4))

labels = [str(d) if d is not None else "None" for d in depths]
plt.figure(figsize=(7, 4))
plt.plot(labels, train_acc, marker="o", label="train")
plt.plot(labels, test_acc, marker="o", label="test")
plt.xlabel("max_depth")
plt.ylabel("accuracy")
plt.title("Decision Tree: depth vs accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("figures/android/depth_vs_accuracy.png", dpi=150)
plt.close("all")

# Part 2 (bonus): KNN, Euclidean vs Hamming (unscaled 0/1 data par)
for metric in ["euclidean", "hamming"]:
    knn = KNeighborsClassifier(n_neighbors=3, metric=metric, n_jobs=-1)
    knn.fit(dm.X_train, dm.y_train)
    pred = knn.predict(dm.X_test)
    print(metric, "recall:", round(recall_score(dm.y_test, pred), 4),
          "f1:", round(f1_score(dm.y_test, pred), 4))