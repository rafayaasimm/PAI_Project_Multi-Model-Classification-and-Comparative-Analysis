# PAI Semester Project: Multi-Model Classification & Comparative Analysis

Team: Faryal Fatima · Rameen Ajmal · Abdul Rafay

Five classifiers (Logistic Regression, KNN, Decision Tree, Random Forest and Gradient Boosting, eight
configurations in total) trained and compared on three cybersecurity datasets: web phishing, Android
malware and network intrusion (CSE-CIC-IDS2018). The final report is `report.md` / `report.pdf`.

**Progress tracker:** https://docs.google.com/spreadsheets/d/1_zRyOQaBaTjmfK05_DghSvd6Ys6DwyKmmA2THw-7OHQ/edit
**Full guide:** PAI_Team_Guide.docx (shared with the team)

## Who owns what

| Member | Dataset | Shared code |
|---|---|---|
| Faryal Fatima | Web Phishing Detection | `src/model_benchmark.py`, `main.py`, final report merge |
| Rameen Ajmal | Android Malware (Drebin) | `src/visualizer.py`, `demo.ipynb` |
| Abdul Rafay | CSE-CIC-IDS2018 | `src/dataset_manager.py`, leakage-free preprocessing |

## Setup

```bash
pip install -r requirements.txt
# put your Kaggle CSV into data/  (see data/README.md)
python main.py              # all datasets
python main.py phishing     # one dataset (phishing, android or ids2018)
python cross_dataset_table.py   # cross-dataset F1 / overfit-gap tables (report section 6)
```

Run every command from this folder (the project root) so `src` can be imported.

## Layout

```
src/config.py            dataset settings (each member fixes one entry)
src/dataset_manager.py   load, inspect, clean, split, leak-free preprocessing
src/model_benchmark.py   train + evaluate all models on the same split
src/visualizer.py        EDA and diagnostic plots -> figures/<dataset>/
main.py                  runs the pipeline for every dataset
demo.ipynb               step-by-step demonstration notebook
report.md, report.pdf    final project report
results/                 score tables, one CSV per dataset + cross_dataset_f1.csv
figures/                 saved plots, one folder per dataset
data/                    Kaggle CSVs (not in git, see data/README.md)

Extra analysis scripts used in the report (run from the project root after main.py):
eda_phishing.py, analysis_phishing.py          phishing EDA, FN vs FP, importances vs coefficients
android_eda.py, android_depth.py               Android EDA, depth sweep, Hamming KNN
eda_ids2018.py, balanced_ids2018.py            IDS2018 EDA, class_weight="balanced" experiment
ids2018_separability_check.py                  how easily IDS2018 attacks separate
cross_dataset_table.py                         section 6 tables
```

Each code file starts with a short header naming its owner and step ID from the tracker (e.g. S09).
Start commit messages with the step ID too: `git commit -m "S17: phishing results"`.
