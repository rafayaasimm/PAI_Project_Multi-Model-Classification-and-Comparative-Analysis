# PAI Semester Project: Multi-Model Classification & Comparative Analysis

Team: Faryal Fatima · Rameen Ajmal · Abdul Rafay

Four classifiers (Logistic Regression, KNN, Decision Tree, Random Forest) trained and compared on three
cybersecurity datasets: web phishing, Android malware and network intrusion (CSE-CIC-IDS2018).

**Progress tracker:** https://docs.google.com/spreadsheets/d/1_zRyOQaBaTjmfK05_DghSvd6Ys6DwyKmmA2THw-7OHQ/edit
**Full guide:** PAI_Team_Guide.docx (shared with the team)

## Who owns what

| Member | Dataset | Shared code |
|---|---|---|
| Faryal Fatima | Web Phishing Detection | `src/model_benchmark.py`, `main.py`, final report merge |
| Rameen Ajmal | Android Malware (Drebin) | `src/visualizer.py`, `demo.ipynb` |
| Abdul Rafay | CSE-CIC-IDS2018 | `src/dataset_manager.py` |

## Setup

```bash
pip install -r requirements.txt
# put your Kaggle CSV into data/  (see data/README.md)
python main.py              # all datasets
python main.py phishing     # one dataset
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
report.md                project report (template)
results/                 score tables, one CSV per dataset
figures/                 saved plots, one folder per dataset
```

Each code file starts with a short header naming its owner and step ID from the tracker (e.g. S09).
Start commit messages with the step ID too: `git commit -m "S17: phishing results"`.
