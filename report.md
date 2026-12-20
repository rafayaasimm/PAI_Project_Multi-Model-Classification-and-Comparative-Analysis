# Multi-Model Classification & Comparative Analysis

**Course:** Programming for AI · **Team:** Faryal Fatima, Rameen Ajmal, Abdul Rafay

> Each member fills their own sections (see the team guide). Faryal merges and writes 1, 6 and 7 (step S27).
> Use numbers from `results/<dataset>.csv` and figures from `figures/<dataset>/`.

## 1. Introduction  *(Faryal)*

Machine-learning classifiers are widely used in cybersecurity to triage threats automatically, but no single algorithm performs best on every kind of data. The goal of this project is to design, implement and evaluate a modular, object-oriented classification pipeline in Python, and to compare how different learning paradigms behave on three security problems: web phishing detection, Android malware detection and network intrusion detection.

**Datasets.**

| Dataset | Task | Size | Key challenge |
|---|---|---|---|
| **Web Phishing** | Phishing vs legitimate URL | 11,430 URLs, 87 features, balanced | False Negatives vs False Positives |
| **Android Malware** (Drebin) | Malware vs benign app | 15,036 apps, 215 binary features, about 37% malware | High dimensionality, overfitting |
| **Network Intrusion** (CSE-CIC-IDS2018) | Benign vs attack traffic | 100,000 sampled flows, imbalanced | Class imbalance, skewed features |

**Models.** Four model families were compared, each from a different learning paradigm, plus one optional model:

- **Logistic Regression:** linear baseline, with and without scaling.
- **K-Nearest Neighbors:** distance-based, with k = 3 and k = 15.
- **Decision Tree:** rule-based, with unlimited depth and with depth 10.
- **Random Forest:** bagging ensemble of trees.
- **Gradient Boosting:** optional fifth model.

This gives eight configurations per dataset. All of them are trained on the same stratified 80/20 train/test split (`random_state=42`). Each is evaluated on both the training and the test set using accuracy, precision, recall, F1-score and a confusion matrix, so that overfitting can be measured.

**Code structure.** The same code runs on all three datasets; only a configuration entry changes. Three classes share the work: `DataSetManager` loads, cleans, splits and preprocesses the data without leakage, `ModelBenchmark` trains and scores all models in one workflow, and `Visualizer` produces and saves all plots. `main.py` ties them together, and a demonstration notebook (`demo.ipynb`) walks through the pipeline step by step.

**Team split.** Each member owned one dataset end to end (exploratory analysis, preprocessing, all models, results and report section) plus one shared component:

- **Faryal Fatima:** the phishing dataset, the `ModelBenchmark` class, `main.py` and the merging of this report.
- **Rameen Ajmal:** the Android malware dataset, the `Visualizer` class and the demonstration notebook.
- **Abdul Rafay:** the IDS2018 dataset, the `DataSetManager` class and the leakage-free preprocessing rules.

**Report structure.** Section 2 describes the pipeline and how data leakage was avoided. Sections 3 to 5 present one dataset each, with exploratory findings, preprocessing choices, results and answers to three common questions: which model is best, which models over- or underfit, and how data characteristics affected each model family. Section 6 compares the results across the three datasets, and Section 7 concludes.

## 2. Method  *(Rafay)*

- Pipeline: DataSetManager → ModelBenchmark → Visualizer, run by `main.py`.
- Preprocessing: imputation, one-hot encoding, scaling, and **how leakage was avoided**
  (duplicates dropped before the split, stratified split with random_state=42, transformers fit on train only).
- Metrics: accuracy, precision, recall, F1 for the dangerous class, confusion matrix; train vs test.

## 3. Dataset: Web Phishing Detection  *(Faryal)*

### 3.1 Problem

The task is to build a browser-side or email-gateway filter that flags deceptive URLs before a user enters credentials. It is a **binary classification** problem: the target `status` is mapped to 1 for *phishing* (the dangerous class) and 0 for *legitimate*. The dataset contains 11,430 URLs described by 87 engineered features (URL syntax, page content and external-service attributes), split evenly in the raw file (5,715 phishing and 5,715 legitimate). After cleaning, 11,256 rows remain: 5,715 legitimate (50.77%) and 5,541 phishing (49.23%), so the data stays essentially balanced.

In this scenario a **False Negative** (a phishing link marked safe) can lead to stolen credentials, whereas a **False Positive** (a legitimate site blocked) only causes user inconvenience. Recall on the phishing class is therefore the most important metric, with F1 used as a balanced summary.

### 3.2 EDA findings

- **Missing values:** none (0 missing values in the raw file).
- **Duplicates:** the raw file contains no exact duplicate rows. However, once the raw `url` text was removed, 174 phishing rows had feature values identical to another row, and these were dropped (11,430 → 11,256 rows). This was done **before** the split, so the same feature vector cannot appear in both train and test.
- **Constant columns:** six features contain only one unique value and carry no information, so they were dropped: `nb_or`, `ratio_nullHyperlinks`, `ratio_intRedirection`, `ratio_intErrors`, `submit_email` and `sfh`. This leaves 81 features.
- **Unknown codes:** `domain_age` uses `-1` for 1,781 URLs (about 15.6%) and `domain_registration_length` for 46 URLs (about 0.4%). `-1` is a code for "unknown", not a real quantity, and these values were kept as they are.
- **Outliers:** `length_url` has 620 outliers (about 5.4%) by the 1.5 × IQR rule. They were reported but kept, because very long URLs are genuine phishing behaviour and not measurement errors. The median `length_url` is 55 for phishing URLs against 41 for legitimate ones.
- **Scale differences:** many features are 0/1 flags while others are counts on very different ranges (e.g. `length_url`, `nb_hyperlinks`), which matters for distance-based and gradient-based models.

Plots (saved in `figures/phishing/`):

1. `class_balance.png`: the two classes are almost equal in size, so accuracy is a fair headline metric here.
2. `correlation_heatmap.png`: the 15 features most correlated with the target; strongly correlated features are partly redundant.
3. `dist_google_index.png`: the two classes have clearly different distributions of `google_index`, so it separates them well.
4. `dist_page_rank.png`: legitimate sites have a median `page_rank` of 5 (middle half between 3 and 6), while phishing sites have a median of 1 (middle half between 0 and 3), so `page_rank` separates the classes strongly.
5. `dist_nb_hyperlinks.png`: the distribution of the number of hyperlinks also differs clearly between the classes.
6. `dist_length_url.png` and `length_url_outliers.png`: `length_url` has a long right tail, and phishing URLs are longer on average (median 55 vs 41).

### 3.3 Preprocessing choices and why

| Step | Choice | Reason |
|---|---|---|
| Drop `url` | Raw text removed | The 87 numeric features already describe it; using raw text would need NLP. |
| Target encoding | phishing → 1, legitimate → 0 | Makes phishing the positive class, so precision/recall/F1 refer to phishing. |
| Duplicates, constant columns | Removed before the split | Avoids leakage and useless features; leaves 81 features. |
| Imputation | Median imputer, fit on train only | No missing values were found, but the imputer stays in the pipeline for safety. |
| Encoding | OneHotEncoder has nothing to encode | All features are numeric after dropping `url`. |
| Scaling | StandardScaler, fit on train only | Used for Logistic Regression and KNN; trees use unscaled data because scaling cannot change their splits. |
| Split | Stratified 80/20, `random_state=42` | Train: 9,004 rows, test: 2,252 rows, same class ratio in both. |

### 3.4 Results

All models were trained on the same split. Precision, recall and F1 are for the phishing class on the test set. Overfit gap = train accuracy − test accuracy. Rows are sorted by test F1.

| Model | Train acc | Test acc | Precision | Recall | F1 | Overfit gap |
|---|---|---|---|---|---|---|
| RandomForest | 1.0000 | 0.9600 | 0.9603 | 0.9585 | 0.9594 | 0.0400 |
| GradientBoosting | 0.9645 | 0.9463 | 0.9403 | 0.9513 | 0.9458 | 0.0182 |
| LogReg (scaled) | 0.9490 | 0.9405 | 0.9396 | 0.9396 | 0.9396 | 0.0085 |
| DecisionTree (depth=10) | 0.9806 | 0.9383 | 0.9369 | 0.9378 | 0.9374 | 0.0423 |
| KNN k=3 | 0.9682 | 0.9347 | 0.9504 | 0.9152 | 0.9325 | 0.0335 |
| DecisionTree (full) | 1.0000 | 0.9329 | 0.9323 | 0.9315 | 0.9319 | 0.0671 |
| KNN k=15 | 0.9361 | 0.9290 | 0.9489 | 0.9044 | 0.9261 | 0.0072 |
| LogReg (unscaled) | 0.8193 | 0.8086 | 0.8060 | 0.8052 | 0.8056 | 0.0107 |

*(GradientBoosting is the optional fifth model.)*

### 3.5 Required questions

**1. Which model performed best overall? Does it change with Recall or F1?**
RandomForest is the best model overall: it has the highest test accuracy (0.9600), precision (0.9603), recall (0.9585) and F1 (0.9594). The winner does **not** change when ranking by recall or F1 instead of accuracy. GradientBoosting is second on all of them (F1 0.9458, recall 0.9513). The ranking of the middle models does change, though: KNN k=3 has the second-highest precision (0.9504) but a low recall (0.9152), so it ranks lower on recall and F1 than on precision. For a phishing filter, recall matters most, and RandomForest is also best on that.

**2. Which models underfit or overfit?**
The full Decision Tree overfits most: its train accuracy is 1.0000 against 0.9329 on test (gap 0.0671), because it grows until every leaf is pure and memorises the training data. Limiting the depth to 10 reduces the gap to 0.0423 but does not remove it. RandomForest also reaches 1.0000 on train (gap 0.0400), yet it generalises best, because averaging 200 trees trained on random samples reduces variance. Logistic Regression (scaled) and KNN k=15 have the smallest gaps (0.0085 and 0.0072), so they do not overfit, but they score slightly lower on test. Logistic Regression (unscaled) has low scores on both sets (0.8193 train, 0.8086 test) and failed to converge, so it behaves like an underfitted model caused by unscaled features. No other model shows clear underfitting.

**3. How did data characteristics affect each model family?**
- **Scaling:** for Logistic Regression, scaling raised test F1 from 0.8056 to 0.9396 and removed the `ConvergenceWarning`. Features with large ranges dominate the optimiser when unscaled. KNN uses distances, so it was run on scaled data only; the effect of skipping scaling for KNN was not tested. Trees receive unscaled data on purpose, because they split one feature at a time.
- **Class imbalance:** the dataset is almost balanced (50.77% / 49.23%), so imbalance did not distort accuracy; accuracy and F1 are consistent here.
- **Noise / neighbourhood size:** KNN with k=3 fits more noise (train 0.9682, test 0.9347) than k=15 (train 0.9361, test 0.9290). The larger k gives a smaller gap but misses more phishing (see 3.6).
- **Feature types:** Random Forest and Gradient Boosting handle the mix of flags and counts well, since tree splits do not depend on scale.

### 3.6 Confusion matrix discussion (False Negatives vs False Positives)

The test set has 1,109 phishing URLs and 1,143 legitimate ones.

| Model | TN | FP | FN | TP |
|---|---|---|---|---|
| RandomForest | 1099 | 44 | 46 | 1063 |
| GradientBoosting | 1076 | 67 | 54 | 1055 |
| LogReg (scaled) | 1076 | 67 | 67 | 1042 |
| DecisionTree (depth=10) | 1073 | 70 | 69 | 1040 |
| DecisionTree (full) | 1068 | 75 | 76 | 1033 |
| KNN k=3 | 1090 | 53 | 94 | 1015 |
| KNN k=15 | 1089 | 54 | 106 | 1003 |
| LogReg (unscaled) | 928 | 215 | 216 | 893 |

RandomForest lets the fewest phishing links through: **46 False Negatives** (about 4.1% of all phishing URLs), with 44 False Positives (about 3.8% of legitimate sites blocked). The two errors are almost equal for this model. The worst model, Logistic Regression (unscaled), lets 216 phishing links through (about 19.5%). KNN raises few false alarms (53 and 54) but misses more phishing (94 and 106 FN), so it is more cautious about flagging a URL; for a security filter this is the wrong trade-off.

**Feature importance vs coefficients.** The top Random Forest importances are `google_index` (0.1924), `page_rank` (0.1107), `nb_hyperlinks` (0.0877) and `web_traffic` (0.0768). The largest scaled Logistic Regression coefficients are `longest_words_raw` (+3.113), `page_rank` (−1.632), `google_index` (+1.566) and `phish_hints` (+1.546). Both models agree on five features among their top 10: `google_index`, `page_rank`, `nb_hyperlinks`, `nb_www` and `phish_hints`, so these are the most reliable indicators. The rankings differ elsewhere because Random Forest captures non-linear effects and feature interactions, whereas Logistic Regression only weights each feature linearly. Importances are always positive and give no direction, whereas the sign of a coefficient shows whether a feature pushes towards phishing (+) or legitimate (−). The negative `page_rank` coefficient matches the boxplot: phishing sites have lower page rank.

## 4. Dataset: Android Malware  *(Rameen)*

### 4.1 Problem
### 4.2 EDA findings
### 4.3 Preprocessing choices and why
### 4.4 Results
### 4.5 Required questions
### 4.6 Confusion matrix discussion

## 5. Dataset: Network Intrusion CSE-CIC-IDS2018  *(Rafay)*

### 5.1 Problem
### 5.2 EDA findings
### 5.3 Preprocessing choices and why
### 5.4 Results (+ class_weight="balanced" experiment)
### 5.5 Required questions
### 5.6 Confusion matrix discussion

## 6. Cross-dataset comparison  *(Faryal, input from all)*

| Model | Phishing F1 | Android F1 | IDS2018 F1 |
|---|---|---|---|
| LogReg (unscaled) | | | |
| LogReg (scaled) | | | |
| KNN k=3 | | | |
| KNN k=15 | | | |
| DecisionTree (full) | | | |
| DecisionTree (depth=10) | | | |
| RandomForest | | | |

- Does the same model win everywhere? Where did scaling help most / least?
- Where did the full tree overfit most? Which dataset was hardest and why?

## 7. Conclusion  *(Faryal)*
