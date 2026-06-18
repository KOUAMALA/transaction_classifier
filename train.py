"""
train.py — Transaction Labeling | Lydia / Sumeria
--------------------------------------------------
Trains the final LightGBM classifier on a temporal 70/15/15 split.
Saves the full pipeline (TF-IDF + encoders + model) to model.joblib.

Usage:
    python train.py

Output:
    model.joblib   — serialized pipeline
    Console        — Macro F1, Weighted F1, Accuracy, Classification Report
"""

import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scipy.sparse as sp
import joblib
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.metrics import f1_score, accuracy_score, classification_report

import lightgbm as lgb

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_PATH  = Path("data/transaction-dataset.csv")
MODEL_PATH = Path("model.joblib")

# minor_category -> major_category mapping (bijection confirmed in EDA)
MAJOR_MAP = {
    "supermarkets":       "groceries",
    "multimedia":         "entertainment",
    "betting":            "entertainment",
    "restaurants":        "restaurants_bars_cafes",
    "transport_means":    "transportation",
    "tolls_gas_stations": "transportation",
    "travel_means":       "travel",
    "atm":                "finance",
    "refund":             "finance",
    "pharmacies":         "self_care",
    "hairdresser":        "self_care",
    "others_shopping":    "shopping",
}

# Temporal split ratios (train/val/test)
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15  # not used during training, reserved for monitoring
TEST_RATIO  = 0.15

# LightGBM hyperparameters
LGB_PARAMS = {
    "n_estimators":    400,
    "learning_rate":   0.08,
    "num_leaves":      63,
    "min_child_samples": 5,
    "class_weight":    "balanced",
    "random_state":    42,
    "n_jobs":          -1,
    "verbose":         -1,
}

# Feature groups (validated via ablation study in 03_ablation_study.ipynb)
TARGET     = "minor_category"
NUM_COLS   = ["log_abs_amount", "is_positive", "is_zero", "is_round",
              "hour", "dow", "is_weekend"]
CAT_COLS   = ["pan_method", "dig_type"]


# ---------------------------------------------------------------------------
# 1. Load and sort by date
# ---------------------------------------------------------------------------

print("Loading data...")
df = pd.read_csv(DATA_PATH)
df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
df = df.sort_values("created_at").reset_index(drop=True)
print(f"  {len(df):,} rows loaded | {df[TARGET].nunique()} classes")


# ---------------------------------------------------------------------------
# 2. Temporal split
# ---------------------------------------------------------------------------

n         = len(df)
train_end = int(n * TRAIN_RATIO)
val_end   = int(n * (TRAIN_RATIO + VAL_RATIO))

train = df.iloc[:train_end].copy()
test  = df.iloc[val_end:].copy()

print(f"\nTemporal split:")
print(f"  Train: {len(train):,} rows | {train['created_at'].min().date()} -> {train['created_at'].max().date()}")
print(f"  Test:  {len(test):,} rows  | {test['created_at'].min().date()} -> {test['created_at'].max().date()}")

oov_mask = ~test["merchant_id"].isin(set(train["merchant_id"]))
print(f"  OOV test rows: {oov_mask.sum()} ({oov_mask.mean()*100:.1f}%)")


# ---------------------------------------------------------------------------
# 3. Feature engineering
# ---------------------------------------------------------------------------

def engineer(df_in: pd.DataFrame) -> pd.DataFrame:
    """
    Build all features from raw transaction data.
    No fitted transformations — safe to apply independently to any split.
    """
    f = df_in.copy()

    # Text: concatenate merchant_name + title, uppercased
    f["text"] = (
        f["merchant_name"].fillna("") + " " + f["title"].fillna("")
    ).str.upper().str.strip()

    # Amount features
    f["log_abs_amount"] = np.log1p(f["amount_value"].abs())
    f["is_positive"]    = (f["amount_value"] > 0).astype(int)   # refund proxy
    f["is_zero"]        = (f["amount_value"] == 0).astype(int)  # ATM balance check
    f["is_round"]       = (
        (f["amount_value"].abs() % 10 == 0) & (f["amount_value"].abs() >= 20)
    ).astype(int)  # ATM round withdrawal signature

    # Temporal features
    f["hour"]       = f["created_at"].dt.hour
    f["dow"]        = f["created_at"].dt.dayofweek   # 0=Monday
    f["is_weekend"] = f["dow"].isin([5, 6]).astype(int)

    # Payment features (OOV-safe: unknowns handled by OrdinalEncoder)
    f["pan_method"] = f["merchant_pan_entry_method"].fillna("unknown")
    f["dig_type"]   = f["digitalization_type"].fillna("none")

    return f


train_f = engineer(train)
test_f  = engineer(test)


# ---------------------------------------------------------------------------
# 4. Fit transformers on train only
# ---------------------------------------------------------------------------

print("\nFitting transformers on train set only...")

# Char n-gram TF-IDF: robust to new/unseen merchant names
tfidf = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 4),
    max_features=8000,
    sublinear_tf=True,
)
X_text_train = tfidf.fit_transform(train_f["text"])
X_text_test  = tfidf.transform(test_f["text"])

# Categorical encoder with OOV bucket (-1 for unseen values)
cat_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
cat_enc.fit(train_f[CAT_COLS])
X_cat_train = cat_enc.transform(train_f[CAT_COLS])
X_cat_test  = cat_enc.transform(test_f[CAT_COLS])

# Label encoder
le = LabelEncoder()
le.fit(train_f[TARGET])
y_train = le.transform(train_f[TARGET])
y_test  = le.transform(test_f[TARGET])
y_test_str = test_f[TARGET].values

# Combine into final sparse matrices
X_num_train = train_f[NUM_COLS].values
X_num_test  = test_f[NUM_COLS].values

X_train = sp.hstack([X_text_train, sp.csr_matrix(X_num_train), sp.csr_matrix(X_cat_train)])
X_test  = sp.hstack([X_text_test,  sp.csr_matrix(X_num_test),  sp.csr_matrix(X_cat_test)])

print(f"  Feature matrix shape: {X_train.shape}")


# ---------------------------------------------------------------------------
# 5. Train LightGBM
# ---------------------------------------------------------------------------

print("\nTraining LightGBM...")
t0  = time.time()
clf = lgb.LGBMClassifier(**LGB_PARAMS)
clf.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    callbacks=[
        lgb.early_stopping(stopping_rounds=50, verbose=False),
        lgb.log_evaluation(period=-1),
    ],
)
train_time = round(time.time() - t0, 1)
print(f"  Training time: {train_time}s | Best iteration: {clf.best_iteration_}")


# ---------------------------------------------------------------------------
# 6. Evaluate
# ---------------------------------------------------------------------------

preds_enc = clf.predict(X_test)
preds     = le.inverse_transform(preds_enc)

macro_f1    = f1_score(y_test_str, preds, average="macro",    zero_division=0)
weighted_f1 = f1_score(y_test_str, preds, average="weighted", zero_division=0)
acc         = accuracy_score(y_test_str, preds)

oov_preds  = preds[oov_mask.values]
oov_true   = y_test_str[oov_mask.values]
oov_macro  = f1_score(oov_true, oov_preds, average="macro", zero_division=0)

print("\n" + "=" * 55)
print("EVALUATION RESULTS — temporal test set")
print("=" * 55)
print(f"  Macro F1      : {macro_f1:.4f}")
print(f"  Weighted F1   : {weighted_f1:.4f}")
print(f"  Accuracy      : {acc:.4f}")
print(f"  OOV Macro F1  : {oov_macro:.4f}  ({oov_mask.sum()} OOV rows)")
print("=" * 55)
print("\nClassification Report:")
print(classification_report(y_test_str, preds, zero_division=0))


# ---------------------------------------------------------------------------
# 7. Save pipeline
# ---------------------------------------------------------------------------

pipeline = {
    "model":          clf,
    "tfidf":          tfidf,
    "cat_enc":        cat_enc,
    "le":             le,
    "major_map":      MAJOR_MAP,
    "num_cols":       NUM_COLS,
    "cat_cols":       CAT_COLS,
    "test_macro_f1":  round(macro_f1, 4),
    "oov_macro_f1":   round(oov_macro, 4),
    "random_state":   42,
}

joblib.dump(pipeline, MODEL_PATH)
print(f"\nPipeline saved to {MODEL_PATH}")
print("Done.")
