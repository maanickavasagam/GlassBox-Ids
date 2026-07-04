"""
Generates SHAP explanations for the best saved model:
  - Global feature importance summary plot (top 15 features across all test samples)
  - Per-sample waterfall plots for one Normal, one DoS, and one Probe connection

SHAP TreeExplainer works natively with both Random Forest and XGBoost,
so this script handles whichever model won in evaluate.py.
Run evaluate.py before this script.
"""

import os
import sys
import pickle
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless — no display needed
import matplotlib.pyplot as plt
import joblib
import shap

# Suppress minor deprecation warnings from SHAP internals
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ── Path setup ────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# The 41 NSL-KDD feature names in order — used as axis labels in all plots
FEATURE_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serr_rate",
    "srv_serr_rate", "rerr_rate", "srv_rerr_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serr_rate",
    "dst_host_srv_serr_rate", "dst_host_rerr_rate",
    "dst_host_srv_rerr_rate",
]


def load_pkl(path):
    """Loads a pickle file; raises a clear error if missing."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required file not found: {path}")
    with open(path, "rb") as fh:
        return pickle.load(fh)


def load_artifacts():
    """
    Loads the best model, class encoder, and test data from disk.
    Returns (model, class_encoder, X_test, y_test, model_meta).
    """
    print("Loading saved model and test data ...")

    model         = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
    class_encoder = joblib.load(os.path.join(MODELS_DIR, "class_encoder.pkl"))
    meta          = load_pkl(os.path.join(MODELS_DIR, "best_model_meta.pkl"))
    X_test        = load_pkl(os.path.join(DATA_DIR, "X_test.pkl"))
    y_test        = load_pkl(os.path.join(DATA_DIR, "y_test.pkl"))

    print(f"  Model: {meta['name']}  |  X_test: {X_test.shape}")
    return model, class_encoder, X_test, y_test, meta


def build_explainer(model, X_background, model_name):
    """
    Creates a SHAP TreeExplainer for the given model.
    Uses a small background sample (200 rows) to keep compute time reasonable.
    TreeExplainer supports both Random Forest and XGBoost natively.
    """
    print(f"Building SHAP TreeExplainer for {model_name} ...")

    # tree_path_dependent avoids the categorical-split limitation in SHAP;
    # it is the recommended mode for XGBoost and also works for Random Forest.
    explainer = shap.TreeExplainer(
        model,
        feature_perturbation="tree_path_dependent",
    )
    print("  Explainer ready.")
    return explainer


def get_shap_values(explainer, X_subset, model_name):
    """
    Computes SHAP values for a subset of the test data.
    For multi-class models, returns the full 3-D array
    (samples × features × classes).
    """
    print(f"Computing SHAP values for {len(X_subset)} samples ...")
    shap_values = explainer(X_subset)
    print(f"  SHAP values shape: {shap_values.values.shape}")
    return shap_values


def save_global_summary(shap_values, X_subset, save_path, top_n=15):
    """
    Saves a beeswarm summary plot showing the top_n most globally important
    features across all classes and all samples in X_subset.
    Each dot is one sample; colour = feature value, x-axis = SHAP impact.
    """
    print(f"Saving global SHAP summary plot -> {save_path}")

    # For multi-class outputs, average absolute SHAP across classes
    # to get a single per-feature importance score for the summary
    if shap_values.values.ndim == 3:
        # Shape: (samples, features, classes) -> mean over classes axis
        mean_abs = np.abs(shap_values.values).mean(axis=2)
        # Build a new Explanation object with the averaged values
        sv_for_plot = shap.Explanation(
            values=mean_abs,
            base_values=shap_values.base_values[:, 0] if shap_values.base_values.ndim > 1
                        else shap_values.base_values,
            data=shap_values.data,
            feature_names=FEATURE_NAMES,
        )
    else:
        sv_for_plot = shap_values

    fig, ax = plt.subplots(figsize=(10, 7))
    shap.plots.beeswarm(sv_for_plot, max_display=top_n, show=False)
    plt.title(f"Global Feature Importance — Top {top_n} Features", fontsize=13, pad=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved: {save_path}")


def predict_single(model, class_encoder, x_row, model_name):
    """
    Runs prediction on a single feature row.
    Returns (predicted_class_str, confidence_dict).
    confidence_dict maps each class name to its probability.
    """
    x_2d = x_row.reshape(1, -1)
    proba = model.predict_proba(x_2d)[0]

    # XGBoost returns integer class indices; RF returns string labels
    classes = class_encoder.classes_

    pred_idx  = int(np.argmax(proba))
    pred_class = classes[pred_idx]
    confidence = {cls: float(p) for cls, p in zip(classes, proba)}

    return pred_class, confidence


def save_waterfall(shap_values_single, class_idx, class_name,
                   pred_class, confidence, save_path):
    """
    Saves a SHAP waterfall plot for one sample and one output class.
    The waterfall shows how each feature pushed the prediction
    above or below the model's baseline (expected value).
    """
    # Extract the Explanation slice for this sample and class
    if shap_values_single.values.ndim == 2:
        # 3-D array was already sliced to (features, classes) for this sample
        sv = shap.Explanation(
            values     = shap_values_single.values[:, class_idx],
            base_values= shap_values_single.base_values[class_idx]
                         if hasattr(shap_values_single.base_values, "__len__")
                         else shap_values_single.base_values,
            data       = shap_values_single.data,
            feature_names=FEATURE_NAMES,
        )
    else:
        sv = shap_values_single

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.plots.waterfall(sv, max_display=15, show=False)

    conf_pct = confidence.get(class_name, 0.0) * 100
    plt.title(
        f"SHAP Explanation — Predicted: {pred_class}  "
        f"| Class shown: {class_name}  "
        f"| Confidence: {conf_pct:.1f}%",
        fontsize=11, pad=10,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved waterfall: {save_path}")


def explain_single(row_index, X_test, y_test, explainer, model,
                   class_encoder, model_name, label_suffix=""):
    """
    Full explanation pipeline for one test sample:
      1. Predict class + confidence
      2. Compute SHAP values for just this row
      3. Save a waterfall plot for the predicted class
    Returns (predicted_class, confidence_dict).
    """
    x_row     = X_test[row_index]
    true_label = y_test[row_index]

    pred_class, confidence = predict_single(model, class_encoder, x_row, model_name)

    print(f"\n  Sample {row_index}  |  True: {true_label}  |  Predicted: {pred_class}")
    print(f"  Confidence: { {k: f'{v*100:.1f}%' for k, v in confidence.items()} }")

    # Compute SHAP for just this one row
    sv_single = explainer(x_row.reshape(1, -1))

    # Find the class index for the predicted class
    classes   = list(class_encoder.classes_)
    class_idx = classes.index(pred_class) if pred_class in classes else 0

    fname     = f"shap_waterfall_{label_suffix or pred_class.lower()}.png"
    save_path = os.path.join(MODELS_DIR, fname)

    save_waterfall(sv_single[0], class_idx, pred_class,
                   pred_class, confidence, save_path)
    return pred_class, confidence


def find_sample_index(y_test, target_class, exclude_unknown=True):
    """
    Returns the index of the first test sample belonging to target_class.
    Skips 'Unknown' labels (the 2 worm rows).
    Returns None if no sample of that class is found.
    """
    for idx, label in enumerate(y_test):
        if exclude_unknown and label == "Unknown":
            continue
        if label == target_class:
            return idx
    return None


def main():
    """
    Full explainability pipeline:
      1. Load model and data
      2. Build SHAP TreeExplainer
      3. Compute SHAP on a 500-sample subset (for speed)
      4. Save global beeswarm summary (top 15 features)
      5. Save per-sample waterfall for Normal, DoS, Probe
    """
    print("\n=== GlassBox IDS -- SHAP Explainability ===\n")

    os.makedirs(MODELS_DIR, exist_ok=True)

    # ── Load everything ───────────────────────────────────────────────────────
    try:
        model, class_encoder, X_test, y_test, meta = load_artifacts()
    except FileNotFoundError as err:
        print(f"\nERROR: {err}")
        sys.exit(1)

    model_name = meta["name"]

    # ── Build TreeExplainer ───────────────────────────────────────────────────
    explainer = build_explainer(model, X_test, model_name)

    # ── Compute SHAP values on a capped subset for the global summary ─────────
    # 500 samples balances plot quality vs. compute time (full test = 22k rows)
    rng    = np.random.default_rng(0)
    subset = rng.choice(len(X_test), size=min(500, len(X_test)), replace=False)
    X_sub  = X_test[subset]

    print(f"\nComputing global SHAP values on {len(X_sub)}-sample subset ...")
    sv_global = get_shap_values(explainer, X_sub, model_name)

    # ── Global summary plot ───────────────────────────────────────────────────
    summary_path = os.path.join(MODELS_DIR, "shap_summary.png")
    save_global_summary(sv_global, X_sub, summary_path, top_n=15)

    # ── Per-sample waterfall plots: Normal, DoS, Probe ────────────────────────
    print("\nGenerating per-sample waterfall plots ...")
    for target in ["Normal", "DoS", "Probe"]:
        idx = find_sample_index(y_test, target)
        if idx is None:
            print(f"  WARNING: no '{target}' sample found in test set — skipping.")
            continue
        explain_single(
            row_index    = idx,
            X_test       = X_test,
            y_test       = y_test,
            explainer    = explainer,
            model        = model,
            class_encoder= class_encoder,
            model_name   = model_name,
            label_suffix = target.lower(),
        )

    # ── Summary of saved files ────────────────────────────────────────────────
    print("\n--- SHAP files saved ---")
    for fname in os.listdir(MODELS_DIR):
        if fname.startswith("shap_"):
            print(f"  models/{fname}")

    print("\n=== SHAP explainability complete -- run app.py next ===\n")


if __name__ == "__main__":
    main()
