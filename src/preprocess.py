"""
Loads raw NSL-KDD text files, maps 40+ attack subtypes to 5 traffic classes,
encodes categoricals, scales numerics, and saves ready-to-train .pkl arrays.
Run this once before train.py.
"""

import os
import sys
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ── Path setup ────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR  = os.path.join(BASE_DIR, "data")
TRAIN_RAW = os.path.join(DATA_DIR, "KDDTrain+.txt")
TEST_RAW  = os.path.join(DATA_DIR, "KDDTest+.txt")

# ── NSL-KDD column names (41 features + label + difficulty) ──────────────────
COLUMN_NAMES = [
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
    "dst_host_srv_rerr_rate", "label", "difficulty",
]

# Columns that contain string categories (need integer encoding)
CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

# ── Attack-to-class mapping ───────────────────────────────────────────────────
# Maps every known NSL-KDD attack subtype to one of 5 traffic classes.
DOS_ATTACKS = {
    "back", "land", "neptune", "pod", "smurf", "teardrop",
    "apache2", "udpstorm", "processtable", "mailbomb",
}
PROBE_ATTACKS = {
    "satan", "ipsweep", "nmap", "portsweep", "mscan", "saint",
}
R2L_ATTACKS = {
    "ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy",
    "warezclient", "warezmaster", "sendmail", "named",
    "snmpgetattack", "snmpguess", "xlock", "xsnoop", "httptunnel",
}
U2R_ATTACKS = {
    "buffer_overflow", "loadmodule", "perl", "rootkit",
    "ps", "sqlattack", "xterm",
}


def map_label_to_class(raw_label):
    """
    Converts a raw NSL-KDD attack name (e.g. 'neptune') into one of five
    traffic classes: Normal, DoS, Probe, R2L, U2R.
    Unknown labels are printed as a warning and assigned 'Unknown'.
    """
    label = raw_label.strip().lower()

    if label == "normal":
        return "Normal"

    # Substring match covers variants like 'guess_passwd.' with trailing dot
    if "dos" in label or label in DOS_ATTACKS:
        return "DoS"
    if "probe" in label or label in PROBE_ATTACKS:
        return "Probe"
    if label in R2L_ATTACKS:
        return "R2L"
    if label in U2R_ATTACKS:
        return "U2R"

    # Catch-all: flag unexpected subtypes so we can extend the mapping
    print(f"  WARNING: unmapped label '{raw_label}' — assigning 'Unknown'")
    return "Unknown"


def load_raw(filepath):
    """
    Reads a raw NSL-KDD text file (comma-separated, no header) into a
    DataFrame using the 43 standard column names.
    Raises a clear error if the file is missing.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset file not found: {filepath}\n"
            "Run src/download_data.py first."
        )

    print(f"  Loading {filepath} ...")
    dataframe = pd.read_csv(filepath, header=None, names=COLUMN_NAMES)
    print(f"  Raw shape: {dataframe.shape}")
    return dataframe


def preprocess(dataframe, label_encoders=None, scaler=None, fit=True):
    """
    Full preprocessing pipeline for one split (train or test):
      1. Drop the difficulty column (not used in training).
      2. Map raw attack names to 5 traffic classes.
      3. Label-encode the 3 categorical feature columns.
      4. Scale all numeric feature columns with StandardScaler.

    When fit=True  (training set): creates and fits new encoders/scaler.
    When fit=False (test set):     reuses encoders/scaler fitted on train.

    Returns: X (numpy array), y (numpy array), label_encoders, scaler
    """
    # 1. Drop the difficulty score column — not a feature
    dataframe = dataframe.drop(columns=["difficulty"])

    # 2. Map raw labels to 5-class traffic categories
    print("  Mapping attack labels to 5 classes ...")
    dataframe["label"] = dataframe["label"].apply(map_label_to_class)

    # 3. Encode categorical feature columns (protocol_type, service, flag)
    if fit:
        # Training path: create a fresh LabelEncoder for each categorical col
        label_encoders = {}
        for col in CATEGORICAL_COLS:
            encoder = LabelEncoder()
            dataframe[col] = encoder.fit_transform(dataframe[col])
            label_encoders[col] = encoder
            print(f"  Encoded '{col}': {list(encoder.classes_)}")
    else:
        # Test path: apply the encoders fitted on the training set.
        # Unknown categories (values not seen during training) are mapped
        # to index 0 to avoid crashes on unseen test values.
        for col in CATEGORICAL_COLS:
            encoder = label_encoders[col]
            known_classes = set(encoder.classes_)
            # Replace any unseen category with the first known class
            dataframe[col] = dataframe[col].apply(
                lambda val: val if val in known_classes else encoder.classes_[0]
            )
            dataframe[col] = encoder.transform(dataframe[col])

    # 4. Separate features (X) from labels (y)
    feature_cols = [c for c in dataframe.columns if c != "label"]
    X = dataframe[feature_cols].values.astype(np.float32)
    y = dataframe["label"].values

    # 5. Scale numeric features (StandardScaler: zero mean, unit variance)
    if fit:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    else:
        X = scaler.transform(X)

    return X, y, label_encoders, scaler


def print_class_distribution(y, split_name):
    """
    Prints a nicely formatted table showing how many samples belong
    to each traffic class (Normal / DoS / Probe / R2L / U2R).
    """
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)
    print(f"\n  {split_name} class distribution ({total} total):")
    print(f"  {'Class':<12}  {'Count':>7}  {'Pct':>7}")
    print(f"  {'-'*30}")
    for cls, cnt in sorted(zip(unique, counts)):
        pct = 100.0 * cnt / total
        print(f"  {cls:<12}  {cnt:>7}  {pct:>6.1f}%")


def save_pkl(obj, path):
    """Saves any Python object to a .pkl file using pickle."""
    with open(path, "wb") as fh:
        pickle.dump(obj, fh)
    print(f"  Saved: {path}")


def main():
    """
    Orchestrates the full preprocessing pipeline:
      1. Download check → 2. Load → 3. Preprocess → 4. Save .pkl files
    """
    print("\n=== GlassBox IDS — Preprocessing ===\n")

    # ── Load raw CSVs ─────────────────────────────────────────────────────────
    try:
        train_df = load_raw(TRAIN_RAW)
        test_df  = load_raw(TEST_RAW)
    except FileNotFoundError as err:
        print(f"\nERROR: {err}")
        sys.exit(1)

    # ── Null check on raw data ────────────────────────────────────────────────
    train_nulls = train_df.isnull().sum().sum()
    test_nulls  = test_df.isnull().sum().sum()
    print(f"\n  Null values — train: {train_nulls}, test: {test_nulls}")

    # ── Preprocess train (fit encoders/scaler here) ───────────────────────────
    print("\n--- Preprocessing train split ---")
    X_train, y_train, label_encoders, scaler = preprocess(
        train_df, fit=True
    )

    # ── Preprocess test (apply encoders/scaler fitted on train) ───────────────
    print("\n--- Preprocessing test split ---")
    X_test, y_test, _, _ = preprocess(
        test_df,
        label_encoders=label_encoders,
        scaler=scaler,
        fit=False,
    )

    # ── Print shapes and distributions ───────────────────────────────────────
    print(f"\n  X_train shape: {X_train.shape}  |  X_test shape: {X_test.shape}")
    print_class_distribution(y_train, "Train")
    print_class_distribution(y_test,  "Test")

    # ── Null check on processed arrays ───────────────────────────────────────
    train_nan = np.isnan(X_train).sum()
    test_nan  = np.isnan(X_test).sum()
    print(f"\n  NaN in processed X_train: {train_nan}, X_test: {test_nan}")

    # ── Save processed data and fitted transformers to data/ ─────────────────
    print("\n--- Saving processed data ---")
    save_pkl(X_train, os.path.join(DATA_DIR, "X_train.pkl"))
    save_pkl(y_train, os.path.join(DATA_DIR, "y_train.pkl"))
    save_pkl(X_test,  os.path.join(DATA_DIR, "X_test.pkl"))
    save_pkl(y_test,  os.path.join(DATA_DIR, "y_test.pkl"))
    save_pkl(label_encoders, os.path.join(DATA_DIR, "label_encoders.pkl"))
    save_pkl(scaler,         os.path.join(DATA_DIR, "scaler.pkl"))

    print("\n=== Preprocessing complete ===\n")


if __name__ == "__main__":
    main()
