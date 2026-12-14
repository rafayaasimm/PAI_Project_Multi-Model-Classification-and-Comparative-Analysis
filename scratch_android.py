import pandas as pd

df = pd.read_csv("data/drebin-215-dataset-5560malware-9476-benign.csv", low_memory=False)
print(df.shape)                      
print(df.columns[-5:])              
print(df.iloc[:, -1].value_counts())
print(df.dtypes.value_counts())
print(df.duplicated().sum())
obj_cols = df.select_dtypes(include="object").columns.drop("class")
for c in obj_cols:
    print(c, df[c].unique()[:10])
    print(df[c].value_counts().head())

col = "TelephonyManager.getSimCountryIso"
df[col] = pd.to_numeric(df[col], errors="coerce")
print(df[col].isna().sum())       # 5 aana chahiye
print(df.dtypes.value_counts())   # ab int64/float64 sirf, object sirf class
print("rows pehle:", len(df))
df2 = df.drop_duplicates()
print("rows baad mein:", len(df2))
print(df2["class"].value_counts(normalize=True).round(3))
const = [c for c in df2.columns if df2[c].nunique() == 1]
print("constant columns:", len(const), const)

from src.visualizer import Visualizer

df2 = df2.copy()
df2["y"] = (df2["class"] == "S").astype(int)
viz = Visualizer("figures/android")
viz.class_balance(df2["y"])
viz.correlation_heatmap(df2.drop(columns=["class"]), "y")
print("plots saved")