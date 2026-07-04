"""
Trains a Random Forest and an XGBoost classifier on the preprocessed
NSL-KDD data, then saves both models to models/ using joblib.
Run preprocess.py before this script.
"""

import os
import sys
import time
import pickle
import joblib

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

# ── Path setup ────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")


def load_pkl(path):
    """Loads and returns a pickle file; raises a clear error if missing."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required file not found: {path}\n"
            "Run src/preprocess.py first."
        )
    with open(path, "rb") as fh:
        return pickle.load(fh)


def encode_labels(y_train, y_test):
    """
    Converts string class labels (Normal, DoS, …) to integers so XGBoost
    can accept them. Returns encoded arrays and the fitted LabelEncoder.
    """
    # Fit on training labels only; transform both splits consistently
    encoder = LabelEncoder()
    y_train_enc = encoder.fit_transform(y_train)
    y_test_enc  = encoder.transform(
        [lbl if lbl in encoder.classes_ else encoder.classes_[0]
         for lbl in y_test]
    )
    print(f"  Label classes: {list(encoder.classes_)}")
    return y_train_enc, y_test_enc, encoder


def train_random_forest(X_train, y_train):
    """
    Trains a Random Forest with balanced class weights to handle the heavy
    class imbalance between Normal/DoS and rare R2L/U2R attacks.
    Returns the fitted model and elapsed training time in seconds.
    """
    print("\nTraining Random Forest (n_estimators=100, class_weight='balanced') ...")
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",  # up-weights rare attack classes
        n_jobs=-1,                 # use all CPU cores
    )

    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start

    print(f"  Random Forest training time: {elapsed:.1f}s")
    return model, elapsed


def train_xgboost(X_train, y_train_enc):
    """
    Trains an XGBoost gradient-boosted tree classifier.
    Uses integer-encoded labels (required by XGBoost's multi:softmax).
    Returns the fitted model and elapsed training time in seconds.
    """
    print("\nTraining XGBoost (n_estimators=100, use_label_encoder=False) ...")
    model = XGBClassifier(
        n_estimators=100,
        random_state=42,
        eval_metric="mlogloss",   # suppress default warning
        n_jobs=-1,
        verbosity=0,              # suppress XGBoost internal logs
    )

    start = time.time()
    model.fit(X_train, y_train_enc)
    elapsed = time.time() - start

    print(f"  XGBoost training time: {elapsed:.1f}s")
    return model, elapsed


def save_model(model, filename):
    """Saves a trained model to the models/ directory using joblib."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, filename)
    joblib.dump(model, path)
    print(f"  Saved: {path}")
    return path


def main():
    """
    Orchestrates the full training pipeline:
      1. Load preprocessed data
      2. Encode labels for XGBoost compatibility
      3. Train Random Forest
      4. Train XGBoost
      5. Save both models and the class-label encoder
    """
    print("\n=== GlassBox IDS — Model Training ===\n")

    # ── Load preprocessed arrays ──────────────────────────────────────────────
    print("Loading preprocessed data ...")
    try:
        X_train = load_pkl(os.path.join(DATA_DIR, "X_train.pkl"))
        y_train = load_pkl(os.path.join(DATA_DIR, "y_train.pkl"))
    except FileNotFoundError as err:
        print(f"\nERROR: {err}")
        sys.exit(1)

    print(f"  X_train shape: {X_train.shape}")
    print(f"  Classes in y_train: {sorted(set(y_train))}")

    # ── Encode string labels → integers (needed by XGBoost) ──────────────────
    print("\nEncoding class labels for XGBoost ...")
    # Load test labels too so the encoder covers all classes
    y_test = load_pkl(os.path.join(DATA_DIR, "y_test.pkl"))
    y_train_enc, _y_test_enc, class_encoder = encode_labels(y_train, y_test)

    # ── Train models ──────────────────────────────────────────────────────────
    rf_model,  rf_time  = train_random_forest(X_train, y_train)
    xgb_model, xgb_time = train_xgboost(X_train, y_train_enc)

    # ── Save models and the class label encoder ───────────────────────────────
    print("\nSaving models ...")
    save_model(rf_model,      "model_rf.pkl")
    save_model(xgb_model,     "model_xgb.pkl")
    save_model(class_encoder, "class_encoder.pkl")

    # Summary banner
    print(f"\n  RF  training time : {rf_time:.1f}s")
    print(f"  XGB training time : {xgb_time:.1f}s")
    print("\n=== Training complete — run evaluate.py next ===\n")


if __name__ == "__main__":
    main()
