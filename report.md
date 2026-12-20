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

### 2.1 Pipeline

`main.py` runs the same steps for every dataset, using three classes:

1. **DataSetManager** (`src/dataset_manager.py`): loads the CSV, prints a health check, cleans the data, splits it and preprocesses it.
2. **ModelBenchmark** (`src/model_benchmark.py`): trains 7 models on the same split and scores them on train and test.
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
| DecisionTree (full) | 38 | 46 |
| KNN k=15 | 50 | 14 |
| GradientBoosting | 37 | 9 |

LogReg (scaled) misses the fewest malware apps (28). RandomForest misses 31 but blocks only 6 benign apps against 16 for LogReg, the best balance for an app store. KNN k=15 misses the most (50). LogReg (unscaled) and KNN k=3 have identical confusion matrices: different models that happened to make the same errors.

## 5. Dataset: Network Intrusion CSE-CIC-IDS2018  *(Rafay)*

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

In a SOC, a **false negative** (an attack marked benign) is the worst mistake, because an intruder gets in unnoticed. A **false positive** (benign traffic flagged as an attack) only costs an analyst some time. The weakest model, unscaled LogReg, made 5 false negatives and about 6 false positives; scaling it removed all its false negatives.

**Limitation:** one day with two brute-force attacks is an easy problem. Perfect scores here do not mean the model would catch other attack types (DoS, botnets, infiltration) on other days.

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
