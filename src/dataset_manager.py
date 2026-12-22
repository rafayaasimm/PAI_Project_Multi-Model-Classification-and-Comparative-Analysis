# src/dataset_manager.py
# DataSetManager class: loads one dataset from its config entry, inspects it,
# cleans it (duplicates, missing values, infinities), makes a stratified
# train/test split and does leak-free preprocessing (imputers, encoders and
# scalers fit on the TRAINING set only). Provides scaled and unscaled X for
# the models, plus 0/1 labels (1 = the dangerous class).
# Owner: Abdul Rafay (step S09).

# CALLED FROM: main.py STEP 2 ->
#   DataSetManager(name, cfg).load().inspect().clean().split().preprocess()
# ORDER OF WORK IN THIS FILE:
#   load() -> _stratified_sample() -> inspect() -> clean() -> split() -> _binary_target()
#   -> preprocess() -> _make_transformer()
# NEXT: main.py gives this object (dm) to ModelBenchmark.run(dm) in src/model_benchmark.py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE, TEST_SIZE


class DataSetManager:
    """Loads, inspects, cleans, splits and preprocesses ONE dataset.

    Use it like this (every method returns self, so calls can be chained):
        dm = DataSetManager("ids2018", DATASETS["ids2018"])
        dm.load().inspect().clean().split().preprocess()

    After that these are ready for the models:
        dm.X_train, dm.X_test               -> numbers, NOT scaled (for trees)
        dm.X_train_scaled, dm.X_test_scaled -> numbers, scaled (for LogReg / KNN)
        dm.y_train, dm.y_test               -> 0/1 answers (1 = attack / phishing / malware)
        dm.feature_names                    -> column names after one-hot encoding
    """

    def __init__(self, name, cfg):
        """Save the dataset name and its settings from config.py. Nothing is loaded yet."""
        self.name = name          # e.g. "ids2018"
        self.cfg = cfg            # the settings dictionary for this dataset
        self.df = None            # the full table (filled by load)

        # filled by split()
        self.X_train_raw = None
        self.X_test_raw = None
        self.y_train = None
        self.y_test = None

        # filled by preprocess()
        self.X_train = None
        self.X_test = None
        self.X_train_scaled = None
        self.X_test_scaled = None
        self.feature_names = None

    # ------------------------------------------------------------------ 1. load
    # STEP 2a (main.py) - read the CSV; IDS2018 is 1M rows, so keep a 100k stratified sample
    def load(self):
        """Read the CSV file. If sample_size is set, keep a stratified sample of that many rows."""
        self.df = pd.read_csv(self.cfg["path"], low_memory=False)

        # Some files have spaces around column names (" Label"), so remove them
        self.df.columns = self.df.columns.str.strip()

        # Big file? Keep only sample_size rows (IDS2018 has 1 million rows)
        sample_size = self.cfg.get("sample_size")
        if sample_size is not None and len(self.df) > sample_size:
            # -> goes to _stratified_sample() just below
            self.df = self._stratified_sample(sample_size)
        return self

    def _stratified_sample(self, sample_size):
        """Return sample_size rows that keep the same benign/attack ratio as the full file.

        Trick: train_test_split with stratify already does exactly this.
        We keep the "train" part as our sample and throw the rest away.
        We stratify on the 0/1 label, so the attack share stays the same.
        """
        y = self._binary_target(self.df)
        sample, rest = train_test_split(
            self.df, train_size=sample_size, stratify=y, random_state=RANDOM_STATE)
        return sample.reset_index(drop=True)

    # --------------------------------------------------------------- 2. inspect
    # STEP 2b - only prints; changes nothing. Shows WHY cleaning is needed
    def inspect(self):
        """Print a quick health check: size, missing values, infinities, duplicates, class balance."""
        df = self.df
        target = self.cfg["target"]
        numbers = df.select_dtypes(include="number")   # only the numeric columns

        print(f"\n[{self.name}] rows, columns :", df.shape)
        print("missing values (NaN)  :", int(df.isna().sum().sum()))
        print("infinite values       :", int(np.isinf(numbers).sum().sum()))
        print("duplicate rows        :", int(df.duplicated().sum()))

        # How many rows of each label? (counts and %)
        print("class counts:")
        print(df[target].value_counts())
        print("class share (%):")
        print((df[target].value_counts(normalize=True) * 100).round(2))
        return self

    # ----------------------------------------------------------------- 3. clean
    # STEP 2c - the 7 cleaning steps (report section 2.2). Next: split()
    def clean(self):
        """Fix the data problems. Each step does nothing if the dataset does not have that problem."""
        df = self.df
        target = self.cfg["target"]
        text_cols_to_keep = self.cfg.get("categorical_as_text", [])

        # Step 1: remove header rows that are repeated inside the file
        #         (a row where the Label column literally says "Label")
        df = df[df[target].astype(str) != target]

        # Step 2: drop the columns we do not use (e.g. Timestamp, url)
        df = df.drop(columns=self.cfg.get("drop_cols", []), errors="ignore")

        # Step 3: code columns (Protocol 0/6/17) are names, not amounts -> make them text
        for col in text_cols_to_keep:
            if col in df.columns:
                df[col] = df[col].astype(str)

        # Step 4: numbers stored as text ("12", "?") -> real numbers. "?" becomes NaN.
        #         Only if MOST values are numbers; a real text column stays text.
        for col in df.columns:
            if col == target or col in text_cols_to_keep:
                continue
            if df[col].dtype == object or str(df[col].dtype) in ("str", "string"):
                as_numbers = pd.to_numeric(df[col], errors="coerce")
                if as_numbers.notna().mean() > 0.5:
                    df[col] = as_numbers

        # Step 5: infinity (from dividing by a flow duration of 0) -> NaN.
        #         NaN is filled later with the TRAIN median.
        df = df.replace([np.inf, -np.inf], np.nan)

        # Step 6: drop duplicate rows BEFORE the split,
        #         so the same row cannot be in train AND test (that would be leakage)
        df = df.drop_duplicates()

        # Step 7: drop constant columns (one value only): they teach the model nothing
        constant = [c for c in df.columns if c != target and df[c].nunique(dropna=False) <= 1]
        df = df.drop(columns=constant)
        if constant:
            print(f"[{self.name}] dropped {len(constant)} constant columns:", constant)

        print(f"[{self.name}] rows after cleaning:", len(df))
        self.df = df.reset_index(drop=True)
        return self

    # ---------------------------------------------------------------- 0/1 target
    # Helper used by _stratified_sample(), split() and main.py: label -> 0/1
    def _binary_target(self, df):
        """Turn the label column into 0/1. 1 = the dangerous class (attack / phishing / malware)."""
        labels = df[self.cfg["target"]].astype(str).str.strip()
        positive = self.cfg["positive_label"]
        if positive is None:
            # IDS2018: everything that is not "Benign" is an attack
            return (labels != "Benign").astype(int)
        return (labels == positive).astype(int)

    # ----------------------------------------------------------------- 4. split
    # STEP 2d - split BEFORE any fitting (leakage rule 2). Next: preprocess()
    def split(self):
        """Split into 80% train / 20% test, keeping the class ratio the same in both (stratify)."""
        y = self._binary_target(self.df)                      # answers (0/1)
        X = self.df.drop(columns=[self.cfg["target"]])        # inputs (everything else)

        self.X_train_raw, self.X_test_raw, self.y_train, self.y_test = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
        return self

    # ------------------------------------------------------------ 5. preprocess
    # Helper for preprocess(): builds the fill / scale / one-hot steps
    def _make_transformer(self, number_cols, text_cols, scale):
        """Build the steps for each kind of column.

        Number columns: fill NaN with the median (+ scale if scale=True).
        Text columns  : fill NaN with the most common value, then one-hot encode.
        ColumnTransformer sends each column to the right steps.
        """
        number_steps = [("fill_nan", SimpleImputer(strategy="median"))]
        if scale:
            number_steps.append(("scale", StandardScaler()))

        text_steps = [
            ("fill_nan", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]

        return ColumnTransformer([
            ("numbers", Pipeline(number_steps), number_cols),
            ("text", Pipeline(text_steps), text_cols),
        ])

    # STEP 2e - last data step. Uses _make_transformer() above.
    # fit_transform on TRAIN, transform on TEST = no leakage (leakage rule 3).
    # After this, main.py sends dm to ModelBenchmark.run(dm) in src/model_benchmark.py
    def preprocess(self):
        """Learn the fill values / encoder / scaler from TRAIN only, then apply them to train and test.

        fit_transform on train = learn + apply.
        transform on test      = only apply (the test set teaches nothing -> no leakage).
        """
        number_cols = list(self.X_train_raw.select_dtypes(include="number").columns)
        text_cols = [c for c in self.X_train_raw.columns if c not in number_cols]

        # Version 1: NOT scaled (for Decision Tree and Random Forest)
        plain = self._make_transformer(number_cols, text_cols, scale=False)
        self.X_train = plain.fit_transform(self.X_train_raw)
        self.X_test = plain.transform(self.X_test_raw)

        # Version 2: scaled (for Logistic Regression and KNN)
        scaled = self._make_transformer(number_cols, text_cols, scale=True)
        self.X_train_scaled = scaled.fit_transform(self.X_train_raw)
        self.X_test_scaled = scaled.transform(self.X_test_raw)

        # Column names after one-hot (e.g. "text__Protocol_6"), used for feature importance
        self.feature_names = plain.get_feature_names_out()

        print(f"[{self.name}] train: {self.X_train.shape}, test: {self.X_test.shape}")
        return self
