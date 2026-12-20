# Multi-Model Classification & Comparative Analysis

**Course:** Programming for AI · **Team:** Faryal Fatima, Rameen Ajmal, Abdul Rafay

## Summary

We compared Logistic Regression, KNN, Decision Tree, Random Forest and Gradient Boosting (eight configurations) on three security datasets using one leak-free pipeline and one fixed split. Random Forest was the best or joint-best model on every dataset (test F1 0.9594 on Phishing, 0.9442 on Android, 1.0000 on IDS2018), although on Android scaled Logistic Regression has the higher malware recall (0.9186 vs 0.9099). Feature scaling changed Logistic Regression F1 by +0.134 on Phishing but by less than 0.01 on the other two datasets. The unrestricted Decision Tree overfitted most (train/test accuracy gap of 0.0671 on Phishing), and Android was the hardest dataset. The near-perfect IDS2018 scores reflect an easily separable capture day rather than flawless models.

## 1. Introduction

Machine-learning classifiers are widely used in cybersecurity to triage threats automatically, but no single algorithm performs best on every kind of data. The goal of this project is to design, implement and evaluate a modular, object-oriented classification pipeline in Python, and to compare how different learning paradigms behave on three security problems: web phishing detection, Android malware detection and network intrusion detection.

**Datasets.**

| Dataset | Task | Size (original → after cleaning) | Key challenge |
|---|---|---|---|
| **Web Phishing** | Phishing vs legitimate URL | 11,430 URLs, 87 features → 11,256 rows, 81 features; balanced (50/50) | False Negatives vs False Positives |
| **Android Malware** (Drebin) | Malware vs benign app | 15,036 apps, 215 binary features (36.98% malware) → 7,261 apps (23.7% malware) after removing duplicates | High dimensionality, overfitting |
| **Network Intrusion** (CSE-CIC-IDS2018, file 02-14-2018) | Benign vs attack traffic (FTP and SSH brute force) | 100,000 sampled flows (63.7% benign) → 69,097 flows (86.8% benign) after removing duplicates; almost all remaining attacks are SSH brute force | Class imbalance, skewed flow features |

**Models.** Four model families were compared, each from a different learning paradigm, plus one optional model:

- **Logistic Regression:** linear baseline, with and without scaling.
- **K-Nearest Neighbors:** distance-based, with k = 3 and k = 15.
- **Decision Tree:** rule-based, with unlimited depth and with depth 10.
- **Random Forest:** bagging ensemble of trees.
- **Gradient Boosting:** optional fifth model.

This gives eight configurations per dataset. All of them are trained on the same stratified 80/20 train/test split (`random_state=42`). Each model is scored on the test set with accuracy, precision, recall, F1-score and a confusion matrix, and training accuracy and F1 are also recorded so that overfitting can be measured as the gap between training and test accuracy.

**Code structure.** The same code runs on all three datasets; only a configuration entry changes. Three classes share the work: `DataSetManager` loads, cleans, splits and preprocesses the data without leakage, `ModelBenchmark` trains and scores all models in one workflow, and `Visualizer` produces and saves all plots. `main.py` ties them together, and a demonstration notebook (`demo.ipynb`) walks through the pipeline step by step.

**Team split.** Each member owned one dataset end to end (exploratory analysis, preprocessing, all models, results and report section) plus one shared component:

- **Faryal Fatima:** the phishing dataset, the `ModelBenchmark` class, `main.py` and the merging of this report.
- **Rameen Ajmal:** the Android malware dataset, the `Visualizer` class and the demonstration notebook.
- **Abdul Rafay:** the IDS2018 dataset, the `DataSetManager` class and the leakage-free preprocessing rules.

**Report structure.** Section 2 describes the pipeline and how data leakage was avoided. Sections 3 to 5 present one dataset each, with exploratory findings, preprocessing choices, results and answers to the three required questions: which model is best, which models over- or underfit, and how data characteristics affected each model family. Section 6 compares the results across the three datasets, and Section 7 concludes.

## 2. Method

### 2.1 Pipeline

`main.py` runs the same steps for every dataset, using three classes:

1. **DataSetManager** (`src/dataset_manager.py`): loads the CSV, prints a health check, cleans the data, splits it and preprocesses it.
2. **ModelBenchmark** (`src/model_benchmark.py`): trains 8 models on the same split and scores them on train and test.
3. **Visualizer** (`src/visualizer.py`): saves the EDA and result plots to `figures/<dataset>/`.

Every DataSetManager method returns `self`, so one line runs the whole data part:
`DataSetManager(name, cfg).load().inspect().clean().split().preprocess()`.
Each dataset only needs its own entry in `src/config.py` (file path, target column, columns to drop, which label is the dangerous class, sample size, code columns).

### 2.2 Cleaning (same code for all three datasets)

Each step does nothing if a dataset does not have that problem.

| Step | What it does | Why |
|---|---|---|
| 1 | Remove header rows repeated inside the file | Some IDS2018 files repeat the header line |
| 2 | Drop unused columns (`url`, `Timestamp`) | Raw text / time would not generalise, or would leak |
| 3 | Code columns (e.g. `Protocol`) become text | 0 / 6 / 17 are names, not amounts, so they are one-hot encoded |
| 4 | Numbers stored as text become numbers (`?` becomes missing) | Models need numbers |
| 5 | `+inf` / `-inf` become missing | Rate columns divide by a flow duration of 0; infinity breaks the scaler |
| 6 | Drop duplicate rows | The same row must not appear in both train and test |
| 7 | Drop constant columns | A column with one value teaches the model nothing |

Big files are first reduced with a **stratified sample** (IDS2018: 100,000 rows), so the benign / attack ratio of the sample is the same as in the full file.

### 2.3 Split and preprocessing

- **Split:** 80% train / 20% test with `train_test_split(..., stratify=y, random_state=42)`. Stratify keeps the class ratio the same in train and test; the fixed `random_state` gives every model and every member the same split.
- **Number columns:** missing values are filled with the **median** (the features are skewed with huge outliers, so the median is safer than the mean), then scaled with `StandardScaler` for the scaled version.
- **Text columns:** missing values are filled with the most common value, then one-hot encoded (`handle_unknown="ignore"`, so a category seen only in test does not crash the model).
- Two versions of X are made: **unscaled** for Decision Tree, Random Forest and Gradient Boosting (splits do not depend on scale) and **scaled** for Logistic Regression and KNN (distance and gradient based).

### 2.4 How data leakage was avoided

Data leakage means information from the test set reaching training, which makes test scores look better than real-world performance. We prevented it in three places:

1. **Duplicates are dropped before the split.** Otherwise an identical row could be in train and test, and the model would be tested on a row it has already seen.
2. **We split before any fitting.** `split()` always runs before `preprocess()`.
3. **Transformers learn from the training set only.** In `preprocess()` the imputer, encoder and scaler use `fit_transform` on the training set and only `transform` on the test set. The medians, categories and means/standard deviations therefore come from training data only.

We also dropped `Timestamp` in IDS2018: the attacks were run at known times of the day, so a model could learn the clock instead of the traffic.

### 2.5 Metrics

For every model we report train and test accuracy, and precision, recall and F1 for the **dangerous class (label 1)**, plus a confusion matrix. `overfit_gap = train_acc - test_acc`. On imbalanced data accuracy can be misleading (see 5.4), so recall and F1 on the dangerous class are the main measures.

## 3. Dataset: Web Phishing Detection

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

![Phishing class balance](figures/phishing/class_balance.png)

![Phishing correlation heatmap](figures/phishing/correlation_heatmap.png)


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
![Phishing model comparison](figures/phishing/model_comparison.png)

![Phishing train vs test accuracy](figures/phishing/train_vs_test.png)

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

![Phishing confusion matrices](figures/phishing/confusion_matrices.png)

## 4. Dataset: Android Malware

### 4.1 Problem

The scenario is app-store pre-screening. Given the permissions and API calls an Android app requests (215 binary flags), the classifier decides whether the app is malware. The target column is `class`: `S` (malware) is mapped to 1 and `B` (benign) to 0.

A False Negative (malware marked safe) ends up on users' phones, so recall on the malware class matters most. A False Positive (a benign app blocked) only upsets a developer, but precision should not collapse either.

| | Apps | Malware | Benign |
|---|---|---|---|
| Original data | 15,036 | 5,560 (36.98%) | 9,476 (63.02%) |
| After cleaning | 7,261 | 1,721 (23.7%) | 5,540 (76.3%) |

Removing duplicates made the imbalance stronger, from about 37/63 to about 24/76, because malware had a larger share of the 7,775 duplicate rows.

### 4.2 EDA findings

- **Missing values / duplicates:** no NaN and no infinite values in the raw file. 7,775 duplicate rows were found. One column (`TelephonyManager.getSimCountryIso`) was read as text because of `?` values. No constant columns.
- **Class balance** (`figures/android/class_balance.png`): shows the imbalance after cleaning.
- **Top-10 flags by class** (`figures/android/top10_flags_by_class.png`): every one of the top-10 flags is more common in benign apps than in malware.

| Flag | Benign | Malware |
|---|---|---|
| transact | 68.3% | 8.9% |
| onServiceConnected | 69.8% | 12.3% |
| bindService | 69.3% | 12.0% |
| android.os.Binder | 74.0% | 16.7% |
| ServiceConnection | 69.6% | 12.4% |
| attachInterface | 65.7% | 8.9% |
| Ljava.lang.Class.getCanonicalName | 52.3% | 4.4% |
| android.content.pm.Signature | 52.8% | 8.8% |
| Landroid.content.Context.registerReceiver | 69.4% | 25.8% |
| Landroid.content.Context.unregisterReceiver | 60.1% | 17.5% |

- **Flags per app** (`figures/android/flags_per_app.png`): the malware histogram peaks at roughly 25 to 38 flags, benign apps at roughly 40 to 55 with a longer tail. In our cleaned data malware sets fewer flags per app, the opposite of the common assumption. We think the remaining malware may be simpler apps that rarely use Binder/Service features, but we did not test this.
- **Correlation heatmap** (`figures/android/correlation_heatmap.png`): top features most correlated with the malware label.

![Android class balance](figures/android/class_balance.png)

![Android correlation heatmap](figures/android/correlation_heatmap.png)


### 4.3 Preprocessing choices and why

- **Text column:** the `?` column was converted with `pd.to_numeric(errors="coerce")`; NaNs are filled by the median imputer (fit on train only).
- **Duplicates:** 7,775 duplicate rows were dropped before the split, so the same app cannot appear in both train and test (data leakage).
- **Constant columns:** none found.
- **Encoding:** not needed, all features and the target are 0/1.
- **Scaling:** StandardScaler only for Logistic Regression (scaled) and KNN. Trees split one feature at a time, so scaling cannot change them.
- **Split:** stratified 80/20, `random_state=42`. Train 5,808 rows, test 1,453 rows (344 malware, 1,109 benign).

### 4.4 Results

| Model | Train acc | Test acc | Precision | Recall | F1 | Overfit gap |
|---|---|---|---|---|---|---|
| RandomForest | 0.9998 | 0.9745 | 0.9812 | 0.9099 | 0.9442 | 0.0253 |
| LogReg (scaled) | 0.9797 | 0.9697 | 0.9518 | 0.9186 | 0.9349 | 0.0100 |
| GradientBoosting | 0.9721 | 0.9683 | 0.9715 | 0.8924 | 0.9303 | 0.0038 |
| LogReg (unscaled) | 0.9764 | 0.9663 | 0.9511 | 0.9041 | 0.9270 | 0.0101 |
| KNN k=3 | 0.9819 | 0.9663 | 0.9511 | 0.9041 | 0.9270 | 0.0156 |
| KNN k=15 | 0.9592 | 0.9560 | 0.9545 | 0.8547 | 0.9018 | 0.0032 |
| DecisionTree (depth=10) | 0.9709 | 0.9498 | 0.8883 | 0.9012 | 0.8947 | 0.0211 |
| DecisionTree (full) | 0.9998 | 0.9422 | 0.8693 | 0.8895 | 0.8793 | 0.0576 |

![Android model comparison](figures/android/model_comparison.png)

![Android train vs test accuracy](figures/android/train_vs_test.png)

**Extra: Decision Tree depth vs accuracy** (`figures/android/depth_vs_accuracy.png`)

| max_depth | Train | Test |
|---|---|---|
| 2 | 0.8688 | 0.8624 |
| 4 | 0.9131 | 0.9064 |
| 6 | 0.9356 | 0.9339 |
| 8 | 0.9580 | 0.9394 |
| 10 | 0.9709 | 0.9498 |
| 15 | 0.9914 | 0.9477 |
| 20 | 0.9988 | 0.9422 |
| None | 0.9998 | 0.9422 |

**Extra: KNN (k=3) distance metric, unscaled 0/1 data**

| Metric | Recall | F1 |
|---|---|---|
| Euclidean | 0.9186 | 0.9335 |
| Hamming | 0.9244 | 0.9381 |

(These unscaled runs are not comparable to the scaled KNN k=3 row above.)

### 4.5 Required questions

1. **Best model overall?** RandomForest is best by test accuracy (0.9745) and F1 (0.9442). By recall, LogReg (scaled) wins (0.9186 vs 0.9099), so the winner changes with the metric.
2. **Underfitting / overfitting?** DecisionTree (full) overfits most: train 0.9998 vs test 0.9422, gap 0.0576. In the depth sweep, test accuracy peaks at depth 10 (0.9498) then falls to 0.9422 while train keeps rising. Depths 2 and 4 are low on both (0.86, 0.91), which is underfitting. GradientBoosting has the smallest gap (0.0038); KNN k=15 also has a small gap (0.0032) but the lowest recall (0.8547).
3. **Effect of data characteristics?** Scaling mattered little (LogReg F1 0.9349 scaled vs 0.9270 unscaled) because every feature is already 0 or 1. Hamming and Euclidean KNN differed by about 2 malware apps in recall; our explanation is that on 0/1 data both distances rank neighbours almost identically, but we did not test this. The imbalance (about 24% malware) means accuracy looks better than recall, so we report recall and F1.

### 4.6 Confusion matrix discussion

A False Negative is a malware app that passes as safe; a False Positive is a benign app that gets blocked. Test set: 344 malware, 1,109 benign.

| Model | FN (malware missed) | FP (benign blocked) |
|---|---|---|
| LogReg (scaled) | 28 | 16 |
| RandomForest | 31 | 6 |
| LogReg (unscaled) | 33 | 16 |
| KNN k=3 | 33 | 16 |
| DecisionTree (depth=10) | 34 | 39 |
| GradientBoosting | 37 | 9 |
| DecisionTree (full) | 38 | 46 |
| KNN k=15 | 50 | 14 |

![Android confusion matrices](figures/android/confusion_matrices.png)

LogReg (scaled) misses the fewest malware apps (28). RandomForest misses 31 but blocks only 6 benign apps against 16 for LogReg, the best balance for an app store. KNN k=15 misses the most (50). LogReg (unscaled) and KNN k=3 have identical confusion matrices: different models that happened to make the same errors.

## 5. Dataset: Network Intrusion CSE-CIC-IDS2018

### 5.1 Problem

We act as a junior SOC analyst building a traffic triage classifier: is a network flow **benign or malicious?**
We used one daily file, `02-14-2018.csv` (Wednesday 14 Feb 2018), with 1,048,575 flows and 80 columns. The target is `Label`; we framed it as binary: `Benign` → 0, any attack → 1.

| Label | Flows (full file) | Share | Class |
|---|---|---|---|
| Benign | 667,626 | 63.7% | 0 |
| FTP-BruteForce | 193,360 | 18.4% | 1 |
| SSH-Bruteforce | 187,589 | 17.9% | 1 |

We chose this day because it has a clear benign majority and only two attack types (the 15 Feb file was 95% benign, the 2 Mar file had a Bot attack). KNN is too slow on a million rows, so we took a **stratified sample of 100,000 flows** (63,670 benign, 36,330 attacks).

### 5.2 EDA findings

In the 100,000-row sample:
- **233 missing values** and **537 infinite values** (rate columns such as `Flow Byts/s` divided by a duration of 0).
- **8,500 duplicate rows** before dropping `Timestamp`. After `Timestamp` was dropped many more flows became exact copies, so cleaning kept **69,097 rows**.
- **10 constant columns** (e.g. `Bwd PSH Flags`, `CWE Flag Count` and the six bulk-rate averages) were dropped.
- **Most important finding:** duplicates removed almost all FTP-BruteForce flows (18,516 → 43), because the FTP attack sends the same flow again and again. After cleaning, class 1 is almost only SSH-Bruteforce (9,096 flows) and the attack share fell from 36% to **13.2%**, so the data became more imbalanced.

Plots (in `figures/ids2018/`):
- `class_balance.png`: the training set has 47,966 benign and 7,311 attack flows, so benign is the clear majority.
- `attack_types.png`: attack types before and after cleaning; the FTP bar almost disappears, the SSH bar halves.
- `correlation_heatmap.png`: the top 20 features most correlated with the target. Many features are near copies of each other: 73 pairs have correlation above 0.99 (e.g. `Tot Fwd Pkts` and `Subflow Fwd Pkts`, `Fwd Pkt Len Mean` and `Fwd Seg Size Avg`, and `Flow Duration` with the IAT and Idle times). These redundant features matter more for KNN and LogReg than for trees.
- `dist_Flow_Duration.png`, `dist_Tot_Fwd_Pkts.png`, `dist_Fwd_Seg_Size_Min.png`: log-scale boxplots of three strong features by class (log scale because the values are very skewed).
- `dist_Flow_Byts_s.png`: benign traffic has extreme outliers (up to about 10^8 bytes/s) while attack flows sit in a narrow band, which is why we impute with the median and scale.
- `rf_feature_importance.png`: the top features are `Fwd Seg Size Min`, `Fwd Header Len`, `Fwd Act Data Pkts` and `Dst Port`.

![IDS2018 class balance](figures/ids2018/class_balance.png)

![IDS2018 correlation heatmap](figures/ids2018/correlation_heatmap.png)

![IDS2018 Random Forest feature importance](figures/ids2018/rf_feature_importance.png)


**Is `Dst Port` giving the answer away?** Every attack flow uses port 21 (FTP) or 22 (SSH), and only 41 benign flows do. But a Random Forest trained **without** `Dst Port` still reached F1 = 0.9997, so the high scores are not only a port leak: brute-force flows look different from normal traffic in many features.

### 5.3 Preprocessing choices and why

- **Dropped `Timestamp`:** the attacks ran at known times, so the model would learn the clock (leakage).
- **Infinity → missing → train median:** infinity breaks the scaler; the median is robust to the huge outliers.
- **Duplicates dropped before the split:** so no flow is in both train and test.
- **`Protocol` one-hot encoded:** 0 / 6 / 17 are protocol codes, not amounts.
- **Constant columns dropped:** they carry no information.
- **Scaled copy for LogReg and KNN, unscaled for trees:** see section 2.3.
- Final shape: train 55,277 × 70, test 13,820 × 70 (11,992 benign, 1,828 attacks in test).

### 5.4 Results (+ class_weight="balanced" experiment)

From `results/ids2018.csv`:

| Model | Train acc | Test acc | Precision | Recall | F1 | Overfit gap |
|---|---|---|---|---|---|---|
| KNN k=3 | 0.9999 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | -0.0001 |
| RandomForest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| DecisionTree (depth=10) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| DecisionTree (full) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| GradientBoosting | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| KNN k=15 | 0.9997 | 0.9999 | 0.9989 | 1.0000 | 0.9995 | -0.0002 |
| LogReg (scaled) | 0.9998 | 0.9998 | 0.9984 | 1.0000 | 0.9992 | 0.0001 |
| LogReg (unscaled) | 0.9990 | 0.9992 | 0.9967 | 0.9973 | 0.9970 | -0.0002 |


![IDS2018 model comparison](figures/ids2018/model_comparison.png)

![IDS2018 train vs test accuracy](figures/ids2018/train_vs_test.png)

**The accuracy trap.** A "lazy" model that always answers Benign scores **86.8% accuracy but 0% recall**: it catches no attack. This is why we judge models by recall and F1 on the attack class, not by accuracy.

**class_weight="balanced"** (`balanced_ids2018.py`, `results/ids2018_balanced.csv`): mistakes on the rare class get a bigger weight, so the model should stop ignoring attacks.

| Model | Accuracy | Precision | Recall | F1 | Missed attacks (FN) | False alarms (FP) |
|---|---|---|---|---|---|---|
| LogReg (scaled) | 0.9998 | 0.9984 | 1.0 | 0.9992 | 0 | 3 |
| LogReg (scaled, balanced) | 0.9993 | 0.9951 | 1.0 | 0.9975 | 0 | 9 |
| RandomForest | 1.0 | 1.0 | 1.0 | 1.0 | 0 | 0 |
| RandomForest (balanced) | 1.0 | 1.0 | 1.0 | 1.0 | 0 | 0 |

Recall was already 100%, so balancing had nothing to fix: LogReg caught no extra attacks and only raised more false alarms (3 → 9), so its precision dropped a little; Random Forest did not change. Balancing helps when a model misses attacks, which was not the case here.

### 5.5 Required questions

1. **Best model overall?** Random Forest, Gradient Boosting, both Decision Trees and KNN k=3 tie with a perfect 1.0 on every test metric. Ranking by recall or F1 instead of accuracy does not change the top group; it only separates the LogReg models at the bottom (unscaled LogReg has the lowest recall, 0.9973, and F1, 0.9970).
2. **Under- or overfitting?** Neither. Every overfit gap is between -0.0002 and +0.0001; even the full Decision Tree does not overfit, because the classes are so easy to separate that a perfect tree also generalises.
3. **Effect of data characteristics:**
   - **Scaling:** the features range from 0 to about 10^8. Unscaled LogReg did not converge in 1,000 iterations and was the weakest model; scaling fixed it (F1 0.9970 → 0.9992). Trees and Random Forest do not need scaling because they split one feature at a time.
   - **Imbalance:** after cleaning only 13.2% of flows are attacks. It did not hurt here because attacks are very distinct, but it makes accuracy misleading (86.8% for the lazy model).
   - **Duplicates / noise:** the many repeated brute-force flows would have put the same rows in train and test; dropping them gives honest scores.
   - **Number of features / redundancy:** 70 features after encoding, with 73 near-duplicate pairs (correlation above 0.99). This matters more for KNN and LogReg than for trees, but with such clear classes all models still did very well.

### 5.6 Confusion matrix discussion

The best models (Random Forest, Gradient Boosting, both Decision Trees, KNN k=3) made **no mistakes** on the 13,820 test flows: 1,828 attacks caught (TP), 11,992 benign flows passed (TN), 0 false negatives, 0 false positives.

![IDS2018 confusion matrices](figures/ids2018/confusion_matrices.png)

In a SOC, a **false negative** (an attack marked benign) is the worst mistake, because an intruder gets in unnoticed. A **false positive** (benign traffic flagged as an attack) only costs an analyst some time. The weakest model, unscaled LogReg, made 5 false negatives and 6 false positives; scaling it removed all its false negatives.

**Limitation:** one day with two brute-force attacks is an easy problem. Perfect scores here do not mean the model would catch other attack types (DoS, botnets, infiltration) on other days.

## 6. Cross-dataset comparison

All three datasets were evaluated with the same stratified 80/20 split
(`random_state=42`) and the same eight models, so the scores below are
directly comparable.

### 6.1 Test F1 per model and dataset

| Model | Phishing F1 | Android F1 | IDS2018 F1 |
|---|---|---|---|
| LogReg (unscaled) | 0.8056 | 0.9270 | 0.9970 |
| LogReg (scaled) | 0.9396 | 0.9349 | 0.9992 |
| KNN k=3 | 0.9325 | 0.9270 | 1.0000 |
| KNN k=15 | 0.9261 | 0.9018 | 0.9995 |
| DecisionTree (full) | 0.9319 | 0.8793 | 1.0000 |
| DecisionTree (depth=10) | 0.9374 | 0.8947 | 1.0000 |
| RandomForest | 0.9594 | 0.9442 | 1.0000 |
| GradientBoosting | 0.9458 | 0.9303 | 1.0000 |

### 6.2 Overfit gap (train accuracy minus test accuracy)

| Model | Phishing | Android | IDS2018 |
|---|---|---|---|
| LogReg (unscaled) | 0.0107 | 0.0101 | -0.0002 |
| LogReg (scaled) | 0.0085 | 0.0100 | 0.0001 |
| KNN k=3 | 0.0335 | 0.0156 | -0.0001 |
| KNN k=15 | 0.0072 | 0.0032 | -0.0002 |
| DecisionTree (full) | 0.0671 | 0.0576 | 0.0000 |
| DecisionTree (depth=10) | 0.0423 | 0.0211 | 0.0000 |
| RandomForest | 0.0400 | 0.0253 | 0.0000 |
| GradientBoosting | 0.0182 | 0.0038 | 0.0000 |

### 6.3 Does the same model win everywhere?

Random Forest has the highest test F1 on Phishing (0.9594) and Android
(0.9442), and on IDS2018 it ties for first place at 1.0000 with KNN k=3,
both Decision Trees and Gradient Boosting. It is therefore the best or
joint-best model on every dataset, with a mean F1 of 0.9679 across the
three datasets.

The winner does change when the metric changes. On Android, Random Forest
leads on accuracy (0.9745) and precision (0.9812), but scaled Logistic
Regression has the higher recall on malware (0.9186 vs 0.9099). For an
app-store filter, where a missed malware app (False Negative) is the costly
error, recall is the more relevant metric, so the "best" model depends on
the operating priority. On Phishing, Random Forest also leads in recall
(0.9585).

### 6.4 Effect of feature scaling

Scaling mattered most on Phishing, where scaled Logistic Regression gained
0.134 F1 over the unscaled version (0.8056 to 0.9396). The unscaled model
also raised a ConvergenceWarning, because the features range from 0/1
flags to large counts. On Android the gain was only 0.008, which is
consistent with all 215 features already being binary. On IDS2018 the gain
was 0.002, because the unscaled model was already almost perfect (0.9970),
so there was little room left to improve. This differs from our initial
expectation that IDS2018 would benefit most. Tree-based models were run on
unscaled data because their splits do not depend on feature scale, and KNN
was always run on scaled data, so we did not measure the effect of scaling
on KNN.

### 6.5 Overfitting and underfitting

The full Decision Tree overfits most: train accuracy is about 1.00 while its
gap is 0.0671 on Phishing and 0.0576 on Android. Limiting the depth to 10
shrinks the gap (0.0423 and 0.0211). Random Forest also reaches near-perfect
train accuracy, but its test F1 is higher than that of the single tree
(by 0.0275 on Phishing and 0.0649 on Android) and its gap is smaller than
that of the full tree, which matches the variance reduction expected from
bagging. A small gap alone does not mean a good model: KNN k=15 has the
smallest gaps among the flexible models (0.0072 and 0.0032), but it loses
recall compared with k=3 (0.9044 vs 0.9152 on Phishing, 0.8547 vs 0.9041
on Android). The clearest case of underfitting is unscaled Logistic
Regression on Phishing, where train (0.8193) and test (0.8086) accuracy are
both low. On IDS2018 no model shows a gap.

### 6.6 Which dataset was hardest?

Android was the hardest. Its best F1 (0.9442) is lower than Phishing's
(0.9594), and its mean F1 over the eight models is also lower (0.9174 vs
0.9223), even though Phishing contains the single worst model. Removing
duplicates cut the data from 15,036 to 7,261 apps and lowered the malware
share from 36.98% to 23.7%, so the task became both smaller and more
imbalanced. Among the eight main models, malware recall never exceeded 0.9186.

### 6.7 A caution on IDS2018

Five models score a perfect F1 on IDS2018, and the other three score 0.997 or
higher. We do not read
this as the models being flawless; the chosen day is easy to separate. A
Decision Tree of depth 3 trained on a single feature, Fwd Seg Size Min,
already reaches a test F1 of 0.9846, and adding Dst Port raises it to
0.9975. The learned rule is simple: flows with Fwd Seg Size Min above 30
and a destination port of at most 22 (FTP and SSH) are labelled as attacks.
The Random Forest importance (Fwd Seg Size Min 0.164, Fwd Header Len 0.107,
Fwd Act Data Pkts 0.099, Dst Port 0.093) is spread over several features
mainly because many flow-size features are strongly correlated.

Two limitations follow. First, Fwd Seg Size Min depends on the sending machine's network stack rather than on the attack itself, so the models may partly learn which host sent the traffic. This is an interpretation that we did not test. Second, the file contains two attack types, but removing duplicates reduced FTP brute force from 18,516 to 43 flows in the sample (Section 5.2), so the task is effectively SSH brute force versus benign traffic and the rule above is in practice mostly a port-22 rule. Exact duplicates were removed before the split, but brute-force flows are repetitive, so very similar flows can still appear in both train and test. A harder capture day (for example DoS or infiltration traffic) would separate the models more.

## 7. Conclusion

We compared Logistic Regression, KNN, Decision Tree, Random Forest and
Gradient Boosting on three security datasets using one leak-free pipeline.
Random Forest was the best or joint-best model on all three, but the ranking
depends on the metric: on Android, scaled Logistic Regression catches more
malware. Feature scaling was essential for Logistic Regression on Phishing
and almost irrelevant on the binary Android features. An unrestricted
Decision Tree overfits, and limiting its depth or using a Random Forest
reduces the gap. On imbalanced or easily separable data, accuracy alone is
misleading, so recall and F1 on the dangerous class should be reported
next to it. Limitations: one day of IDS2018 traffic, effectively one attack
type after duplicate removal, a single fixed split instead of
cross-validation, and default hyperparameters apart from the depth and k
comparisons. Future work could add cross-validation, tune hyperparameters,
and test a harder IDS2018 day.