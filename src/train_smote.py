"""
Optional experiment: does SMOTE oversampling of the rare attack classes
(R2L, U2R) improve their recall without wrecking the macro F1?

SMOTE (Synthetic Minority Over-sampling) creates synthetic minority-class
samples by interpolating between real ones, giving the classifier more of the
rare patterns to learn from. This script trains an XGBoost model on the
SMOTE-balanced data, evaluates it on the untouched test set, and — only if it
beats the current deployed model's macro F1 — promotes it to best_model.pkl.

Run after preprocess.py + train.py. Compares against models/best_model_meta.pkl.
"""

import os
import time
import pickle
import joblib
import numpy as np

from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, f1_score

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]


def load_pkl(path):
    """Loads a pickle file from disk."""
    with open(path, "rb") as fh:
        return pickle.load(fh)


def main():
    print("\n=== GlassBox IDS — SMOTE experiment ===\n")

    # ── Load preprocessed train/test + the class encoder ─────────────────────
    X_train = load_pkl(os.path.join(DATA_DIR, "X_train.pkl"))
    y_train = load_pkl(os.path.join(DATA_DIR, "y_train.pkl"))
    X_test  = load_pkl(os.path.join(DATA_DIR, "X_test.pkl"))
    y_test  = load_pkl(os.path.join(DATA_DIR, "y_test.pkl"))
    class_encoder = joblib.load(os.path.join(MODELS_DIR, "class_encoder.pkl"))

    # Encode string labels → ints for XGBoost + SMOTE
    y_train_enc = class_encoder.transform(y_train)
    classes = list(class_encoder.classes_)   # ['DoS','Normal','Probe','R2L','U2R']
    r2l_idx = classes.index("R2L")
    u2r_idx = classes.index("U2R")

    # Current per-class training counts (for context)
    unique, counts = np.unique(y_train_enc, return_counts=True)
    print("  Train counts:", {classes[u]: int(c) for u, c in zip(unique, counts)})

    # ── Apply SMOTE only to the two rarest classes ───────────────────────────
    # Boost R2L and U2R so the model sees far more of their patterns; leave the
    # well-represented classes untouched.
    strategy = {r2l_idx: 8000, u2r_idx: 3000}
    print("\n  SMOTE target counts: R2L -> 8000, U2R -> 3000 ...")
    smote = SMOTE(sampling_strategy=strategy, random_state=42, k_neighbors=5)

    start = time.time()
    X_res, y_res = smote.fit_resample(X_train, y_train_enc)
    print(f"  Resampled train size: {X_train.shape[0]:,} -> {X_res.shape[0]:,} "
          f"({time.time()-start:.1f}s)")

    # ── Train XGBoost on the balanced data ───────────────────────────────────
    print("\n  Training XGBoost on SMOTE data ...")
    model = XGBClassifier(
        n_estimators=100, random_state=42, eval_metric="mlogloss",
        n_jobs=-1, verbosity=0,
    )
    start = time.time()
    model.fit(X_res, y_res)
    print(f"  Trained in {time.time()-start:.1f}s")

    # ── Evaluate on the untouched test set ───────────────────────────────────
    mask = y_test != "Unknown"
    preds = class_encoder.inverse_transform(model.predict(X_test).astype(int))
    print("\n--- SMOTE model — test performance ---")
    print(classification_report(y_test[mask], preds[mask], digits=4, zero_division=0))
    smote_f1 = f1_score(y_test[mask], preds[mask], average="macro")

    # ── Compare against the current deployed model ───────────────────────────
    meta = load_pkl(os.path.join(MODELS_DIR, "best_model_meta.pkl"))
    current_f1 = meta["macro_f1"]
    print(f"  SMOTE macro F1   : {smote_f1:.4f}")
    print(f"  Current macro F1 : {current_f1:.4f}  ({meta['name']})")

    # ── Promote only if it genuinely wins ────────────────────────────────────
    if smote_f1 > current_f1:
        joblib.dump(model, os.path.join(MODELS_DIR, "model_xgb_smote.pkl"))
        joblib.dump(model, os.path.join(MODELS_DIR, "best_model.pkl"))
        new_meta = {"name": "XGBoost + SMOTE", "macro_f1": float(smote_f1)}
        with open(os.path.join(MODELS_DIR, "best_model_meta.pkl"), "wb") as fh:
            pickle.dump(new_meta, fh)
        print("\n  [WIN] SMOTE model beats current -- promoted to best_model.pkl")
    else:
        print("\n  [KEEP] SMOTE did not beat the current model's macro F1 -- keeping current. "
              "(rare-class recall may still be higher; see report above)")

    print("\n=== SMOTE experiment complete ===\n")


if __name__ == "__main__":
    main()
