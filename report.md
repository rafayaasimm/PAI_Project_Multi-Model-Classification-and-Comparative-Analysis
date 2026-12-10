# Multi-Model Classification & Comparative Analysis

**Course:** Programming for AI · **Team:** Faryal Fatima, Rameen Ajmal, Abdul Rafay

> Each member fills their own sections (see the team guide). Faryal merges and writes 1, 6 and 7 (step S27).
> Use numbers from `results/<dataset>.csv` and figures from `figures/<dataset>/`.

## 1. Introduction  *(Faryal)*

- Goal of the project, the three security datasets, the four model families, how the work was split.

## 2. Method  *(Rafay)*

- Pipeline: DataSetManager → ModelBenchmark → Visualizer, run by `main.py`.
- Preprocessing: imputation, one-hot encoding, scaling, and **how leakage was avoided**
  (duplicates dropped before the split, stratified split with random_state=42, transformers fit on train only).
- Metrics: accuracy, precision, recall, F1 for the dangerous class, confusion matrix; train vs test.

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
