"""
Loads both trained models, evaluates them on the test set, prints per-class
classification reports, saves confusion matrix plots, and picks the winner
(by macro F1) as models/best_model.pkl for the dashboard to use.
Run train.py before this script.
"""

import os
import sys
import pickle
import shutil
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless backend — no display required
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)

# ── Path setup ────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")


def load_pkl(path):
    """Loads a pickle file; raises a clear error if it doesn't exist."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required file not found: {path}\n"
            "Run the appropriate preceding script first."
        )
    with open(path, "rb") as fh:
        return pickle.load(fh)


def decode_xgb_predictions(y_pred_int, class_encoder):
    """
    Converts XGBoost's integer predictions back to string class labels
    so they align with the RF output and the test ground truth.
    """
    return class_encoder.inverse_transform(y_pred_int)


def evaluate_model(model, X_test, y_test, model_name, class_encoder=None):
    """
    Runs prediction on X_test, prints a full per-class classification report,
    and returns (y_pred_str, macro_f1_score).
    class_encoder is only needed for XGBoost (integer → string labels).
    """
    print(f"\n{'='*55}")
    print(f"  Evaluation: {model_name}")
    print(f"{'='*55}")

    # Generate predictions
    y_pred_raw = model.predict(X_test)

    # XGBoost returns integers; convert to string labels for a fair comparison
    if class_encoder is not None:
        y_pred = decode_xgb_predictions(y_pred_raw.astype(int), class_encoder)
    else:
        y_pred = y_pred_raw

    # Filter out any 'Unknown' test labels (the 2 'worm' rows) before scoring
    mask = y_test != "Unknown"
    y_test_clean = y_test[mask]
    y_pred_clean = y_pred[mask]

    # Full per-class report
    print(classification_report(y_test_clean, y_pred_clean, digits=4))

    # Macro F1 (unweighted average across all classes — punishes ignoring rare classes)
    macro_f1 = f1_score(y_test_clean, y_pred_clean, average="macro")
    print(f"  Macro F1: {macro_f1:.4f}")

    return y_pred, macro_f1


def save_confusion_matrix(y_test, y_pred, class_labels, filename, title):
    """
    Generates a colour-coded confusion matrix heatmap and saves it as a .png.
    Uses log-normalised counts so rare classes (U2R, R2L) are still visible.
    """
    # Filter Unknown rows before plotting
    mask = y_test != "Unknown"
    y_test_f = y_test[mask]
    y_pred_f = y_pred[mask]

    # Only keep classes that actually appear (preserves display order)
    present_labels = [lbl for lbl in class_labels if lbl in set(y_test_f)]

    cm = confusion_matrix(y_test_f, y_pred_f, labels=present_labels)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=present_labels,
        yticklabels=present_labels,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.tight_layout()

    save_path = os.path.join(MODELS_DIR, filename)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Confusion matrix saved: {save_path}")
    return save_path


def main():
    """
    Full evaluation pipeline:
      1. Load test data and both saved models
      2. Evaluate RF and XGBoost, print classification reports
      3. Save confusion matrix plots for both
      4. Compare macro F1 → copy winner to best_model.pkl
      5. Copy scaler and label encoders to models/ for the dashboard
    """
    print("\n=== GlassBox IDS — Evaluation ===\n")

    os.makedirs(MODELS_DIR, exist_ok=True)

    # ── Load test data ────────────────────────────────────────────────────────
    print("Loading test data ...")
    try:
        X_test        = load_pkl(os.path.join(DATA_DIR, "X_test.pkl"))
        y_test        = load_pkl(os.path.join(DATA_DIR, "y_test.pkl"))
        class_encoder = joblib.load(os.path.join(MODELS_DIR, "class_encoder.pkl"))
        rf_model      = joblib.load(os.path.join(MODELS_DIR, "model_rf.pkl"))
        xgb_model     = joblib.load(os.path.join(MODELS_DIR, "model_xgb.pkl"))
    except (FileNotFoundError, Exception) as err:
        print(f"\nERROR: {err}")
        sys.exit(1)

    print(f"  X_test shape: {X_test.shape}")

    # Encode test labels to integers for XGBoost predictions
    y_test_enc = class_encoder.transform(
        [lbl if lbl in class_encoder.classes_ else class_encoder.classes_[0]
         for lbl in y_test]
    )

    # Class label order for confusion matrix axis
    class_labels = ["Normal", "DoS", "Probe", "R2L", "U2R"]

    # ── Evaluate Random Forest ────────────────────────────────────────────────
    y_pred_rf, rf_f1 = evaluate_model(
        rf_model, X_test, y_test,
        model_name="Random Forest",
        class_encoder=None,  # RF predicts string labels directly
    )
    save_confusion_matrix(
        y_test, y_pred_rf, class_labels,
        "confusion_matrix_rf.png",
        "Random Forest — Confusion Matrix",
    )

    # ── Evaluate XGBoost ──────────────────────────────────────────────────────
    # Pass original string y_test — evaluate_model decodes XGB int preds back
    # to strings before comparing, so both sides end up as strings.
    y_pred_xgb, xgb_f1 = evaluate_model(
        xgb_model, X_test, y_test,
        model_name="XGBoost",
        class_encoder=class_encoder,  # converts int preds → string labels
    )
    save_confusion_matrix(
        y_test, y_pred_xgb, class_labels,
        "confusion_matrix_xgb.png",
        "XGBoost — Confusion Matrix",
    )

    # ── Pick the winner and save as best_model.pkl ────────────────────────────
    print(f"\n  RF Macro F1  : {rf_f1:.4f}")
    print(f"  XGB Macro F1 : {xgb_f1:.4f}")

    if rf_f1 >= xgb_f1:
        best_src = os.path.join(MODELS_DIR, "model_rf.pkl")
        best_name = "Random Forest"
    else:
        best_src = os.path.join(MODELS_DIR, "model_xgb.pkl")
        best_name = "XGBoost"

    best_dest = os.path.join(MODELS_DIR, "best_model.pkl")
    shutil.copy(best_src, best_dest)
    print(f"\n  Winner: {best_name} (Macro F1 = {max(rf_f1, xgb_f1):.4f})")
    print(f"  Best model saved as: {best_dest}")

    # Save which model type won (the dashboard needs to know for SHAP)
    best_meta = {"name": best_name, "macro_f1": max(rf_f1, xgb_f1)}
    with open(os.path.join(MODELS_DIR, "best_model_meta.pkl"), "wb") as fh:
        pickle.dump(best_meta, fh)

    # ── Copy scaler + label encoders to models/ for dashboard convenience ─────
    for fname in ["scaler.pkl", "label_encoders.pkl"]:
        src  = os.path.join(DATA_DIR,   fname)
        dest = os.path.join(MODELS_DIR, fname)
        if os.path.exists(src) and not os.path.exists(dest):
            shutil.copy(src, dest)
            print(f"  Copied {fname} -> models/")

    print("\n=== Evaluation complete — run explain.py next ===\n")


if __name__ == "__main__":
    main()
