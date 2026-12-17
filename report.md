# Multi-Model Classification & Comparative Analysis

**Course:** Programming for AI · **Team:** Faryal Fatima, Rameen Ajmal, Abdul Rafay

> Each member fills their own sections (see the team guide). Faryal merges and writes 1, 6 and 7 (step S27).
> Use numbers from `results/<dataset>.csv` and figures from `figures/<dataset>/`.

## 1. Introduction  *(Faryal)*

- Goal of the project, the three security datasets, the four model families, how the work was split.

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
- Two versions of X are made: **unscaled** for Decision Tree and Random Forest (splits do not depend on scale) and **scaled** for Logistic Regression and KNN (distance and gradient based).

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
### 3.2 EDA findings
### 3.3 Preprocessing choices and why
### 3.4 Results

| Model | Train acc | Test acc | Precision | Recall | F1 | Overfit gap |
|---|---|---|---|---|---|---|
| | | | | | | |

### 3.5 Required questions
1. Best model overall? Does it change if you rank by Recall or F1?
2. Which models under- or overfit (train vs test)?
3. How did scaling / imbalance / noise affect each model family?

### 3.6 Confusion matrix discussion (False Negatives vs False Positives)

## 4. Dataset: Android Malware  *(Rameen)*

### 4.1 Problem
### 4.2 EDA findings
### 4.3 Preprocessing choices and why
### 4.4 Results
### 4.5 Required questions
### 4.6 Confusion matrix discussion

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
| DecisionTree (depth=10) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| DecisionTree (full) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| RandomForest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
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

1. **Best model overall?** Random Forest, both Decision Trees and KNN k=3 tie with a perfect 1.0 on every test metric. Ranking by recall or F1 instead of accuracy does not change the top group; it only separates the LogReg models at the bottom (unscaled LogReg has the lowest recall, 0.9973, and F1, 0.9970).
2. **Under- or overfitting?** Neither. Every overfit gap is between -0.0002 and +0.0001; even the full Decision Tree does not overfit, because the classes are so easy to separate that a perfect tree also generalises.
3. **Effect of data characteristics:**
   - **Scaling:** the features range from 0 to about 10^8. Unscaled LogReg did not converge in 1,000 iterations and was the weakest model; scaling fixed it (F1 0.9970 → 0.9992). Trees and Random Forest do not need scaling because they split one feature at a time.
   - **Imbalance:** after cleaning only 13.2% of flows are attacks. It did not hurt here because attacks are very distinct, but it makes accuracy misleading (86.8% for the lazy model).
   - **Duplicates / noise:** the many repeated brute-force flows would have put the same rows in train and test; dropping them gives honest scores.
   - **Number of features / redundancy:** 70 features after encoding, with 73 near-duplicate pairs (correlation above 0.99). This matters more for KNN and LogReg than for trees, but with such clear classes all models still did very well.

### 5.6 Confusion matrix discussion

The best models (Random Forest, both Decision Trees, KNN k=3) made **no mistakes** on the 13,820 test flows: 1,828 attacks caught (TP), 11,992 benign flows passed (TN), 0 false negatives, 0 false positives.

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
