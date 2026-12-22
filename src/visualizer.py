"""Visualizer: EDA and model-diagnostic plots, saved as PNG files.

Owner: Rameen Ajmal (step S11).
Pattern for every method: new figure -> draw -> title -> self._save(name).
"""
# CALLED FROM: main.py
#   STEP 3 (EDA, before the models):  class_balance, correlation_heatmap, feature_by_class
#   STEP 6 (after the models):        confusion_matrices, model_comparison, train_vs_test, feature_importance
# Every plot is saved by _save() into figures/<dataset>/ (e.g. figures/ids2018/)
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # save files without opening windows
import matplotlib.pyplot as plt
import seaborn as sns


class Visualizer:
    """Creates plots for one dataset and saves them into out_dir (e.g. figures/phishing)."""

    def __init__(self, out_dir):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)

    def _save(self, name):
        """Save the current figure as <out_dir>/<name>.png and close it (frees memory)."""
        plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir, f"{name}.png"), dpi=150)
        plt.close("all")

    # ------------------------------------------------------------------ EDA
    # main.py STEP 3 -> class_balance.png (how many benign vs attack)
    def class_balance(self, y, title="Class distribution (1 = dangerous class)"):
        """Bar chart of the number of samples in each class."""
        plt.figure(figsize=(5, 4))
        ax = sns.countplot(x=pd.Series(y, name="class"))
        for p in ax.patches:
            ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2, p.get_height()),
                        ha="center", va="bottom")
        plt.title(title)
        self._save("class_balance")

    # main.py STEP 3 -> correlation_heatmap.png (top 20 features linked to the label)
    def correlation_heatmap(self, df, target_col, top_n=20):
        """Heatmap of the top_n numeric features most correlated with the 0/1 target column."""
        corr = df.corr(numeric_only=True)
        top = (corr[target_col].drop(target_col).abs()
               .sort_values(ascending=False).head(top_n).index.tolist() + [target_col])
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr.loc[top, top], cmap="coolwarm", center=0, annot=False)
        plt.title(f"Top {top_n} features correlated with the target")
        self._save("correlation_heatmap")

    # main.py STEP 3 -> dist_<feature>.png (one boxplot per feature in FEATURES)
    def feature_by_class(self, df, feature, target_col, log=False):
        """Distribution of one feature split by class (boxplot)."""
        plt.figure(figsize=(6, 4))
        sns.boxplot(data=df, x=target_col, y=feature)
        if log:
            plt.yscale("symlog")    # IDS2018 features are very skewed
        plt.title(f"{feature} by class")
        self._save(f"dist_{feature}".replace("/", "_").replace(" ", "_"))

    # --------------------------------------------------------------- models
    # main.py STEP 6 -> confusion_matrices.png (uses ModelBenchmark.conf_matrices)
    def confusion_matrices(self, conf_matrices):
        """Grid of confusion matrices, one subplot per model."""
        n = len(conf_matrices)
        cols = 4
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.6 * rows))
        axes = np.array(axes).reshape(-1)
        for ax, (name, cm) in zip(axes, conf_matrices.items()):
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
            ax.set_title(name)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
        for ax in axes[n:]:
            ax.axis("off")
        self._save("confusion_matrices")

    # main.py STEP 6 -> model_comparison.png (uses ModelBenchmark.summary())
    def model_comparison(self, summary_df):
        """Grouped bar chart of test accuracy, precision, recall and F1 per model."""
        summary_df.set_index("model")[["test_acc", "precision", "recall", "f1"]].plot.bar(figsize=(11, 5))
        plt.ylim(0, 1.05)
        plt.ylabel("score")
        plt.xticks(rotation=30, ha="right")
        plt.title("Model comparison (test set)")
        self._save("model_comparison")

    # main.py STEP 6 -> train_vs_test.png (overfitting check)
    def train_vs_test(self, summary_df):
        """Train vs test accuracy per model: a big gap means overfitting."""
        summary_df.set_index("model")[["train_acc", "test_acc"]].plot.bar(figsize=(11, 5))
        plt.ylim(0, 1.05)
        plt.xticks(rotation=30, ha="right")
        plt.title("Train vs test accuracy")
        self._save("train_vs_test")

    # main.py STEP 6 -> rf_feature_importance.png (the trained RandomForest)
    def feature_importance(self, model, feature_names, top_n=15):
        """Horizontal bar chart of the top_n Random Forest feature importances."""
        imp = pd.Series(model.feature_importances_, index=feature_names)
        imp.sort_values().tail(top_n).plot.barh(figsize=(7, 6))
        plt.title(f"Top {top_n} features (Random Forest)")
        self._save("rf_feature_importance")