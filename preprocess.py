import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Automatically resolve project root (FYP/) regardless of working directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Standard 41 NSL-KDD features + label + difficulty_level
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty_level"
]

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

# Complete mapping of NSL-KDD train & test attacks into 5 major classes
ATTACK_MAPPING = {
    "normal": "Normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "mailbomb": "DoS", "apache2": "DoS",
    "processtable": "DoS", "udpstorm": "DoS", "worm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "httptunnel": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R"
}

CLASS_TO_IDX = {
    "Normal": 0,
    "DoS": 1,
    "Probe": 2,
    "R2L": 3,
    "U2R": 4
}

IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}


def load_raw_nslkdd(filepath: str) -> pd.DataFrame:
    """Load raw NSL-KDD CSV file (handles files with or without header/difficulty)."""
    df = pd.read_csv(filepath, header=None)
    if df.shape[1] == 43:
        df.columns = COLUMNS
        df = df.drop(columns=["difficulty_level"])
    elif df.shape[1] == 42:
        df.columns = COLUMNS[:-1]
    else:
        raise ValueError(f"Unexpected column count ({df.shape[1]}) in {filepath}")
    return df


def clean_and_map_labels(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Clean whitespace, check nulls/duplicates, and map attack labels to 5 classes."""
    df = df.copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower().str.rstrip(".")

    missing_before = df.isnull().sum().sum()
    if missing_before > 0:
        df = df.dropna()

    dups_before = df.duplicated().sum()
    if dups_before > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    df["attack_category"] = df["label"].map(ATTACK_MAPPING)
    unmapped = df[df["attack_category"].isnull()]["label"].unique()
    if len(unmapped) > 0:
        print(f"[WARNING] Dropping unmapped labels in {name}: {unmapped}")
        df = df.dropna(subset=["attack_category"]).reset_index(drop=True)

    df["target"] = df["attack_category"].map(CLASS_TO_IDX)

    print(f"--- {name} Inspection ---")
    print(f"Rows after cleaning: {len(df)} (Removed {missing_before} nulls, {dups_before} duplicates)")
    print("Class counts:\n", df["attack_category"].value_counts(), "\n")
    return df


def run_preprocessing(
    train_path: str = None,
    test_path: str = None,
    output_dir: str = None
):
    train_path = train_path or str(BASE_DIR / "dataset" / "KDDTrain+.csv")
    test_path = test_path or str(BASE_DIR / "dataset" / "KDDTest+.csv")
    output_dir = output_dir or str(BASE_DIR / "dataset" / "processed")

    os.makedirs(output_dir, exist_ok=True)

    # 1. Load & inspect raw data
    train_raw = load_raw_nslkdd(train_path)
    test_raw = load_raw_nslkdd(test_path)

    # 2. Clean and map labels into 5 classes
    train_df = clean_and_map_labels(train_raw, "KDDTrain+")
    test_df = clean_and_map_labels(test_raw, "KDDTest+")

    feature_cols = [c for c in COLUMNS[:-2]]
    numerical_cols = [c for c in feature_cols if c not in CATEGORICAL_COLS]

    X_train_raw = train_df[feature_cols]
    y_train = train_df["target"].values

    X_test_raw = test_df[feature_cols]
    y_test = test_df["target"].values

    # 3. Fit preprocessing ONLY on training data to prevent data leakage
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
        ]
    )

    X_train_processed = preprocessor.fit_transform(X_train_raw)
    X_test_processed = preprocessor.transform(X_test_raw)

    # Reconstruct DataFrames with clean feature names
    encoded_cat_names = preprocessor.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_COLS)
    all_feature_names = numerical_cols + list(encoded_cat_names)

    train_processed_df = pd.DataFrame(X_train_processed, columns=all_feature_names)
    train_processed_df["target"] = y_train
    train_processed_df["attack_category"] = train_df["attack_category"].values

    test_processed_df = pd.DataFrame(X_test_processed, columns=all_feature_names)
    test_processed_df["target"] = y_test
    test_processed_df["attack_category"] = test_df["attack_category"].values

    # 4. Save processed files & fitted transformer
    train_out = os.path.join(output_dir, "train_processed.csv")
    test_out = os.path.join(output_dir, "test_processed.csv")
    pipe_out = os.path.join(output_dir, "preprocessor.joblib")

    train_processed_df.to_csv(train_out, index=False)
    test_processed_df.to_csv(test_out, index=False)
    joblib.dump(preprocessor, pipe_out)

    print(f"Preprocessing complete! Total input features after encoding: {len(all_feature_names)}")
    print(f"Saved: {train_out}, {test_out}, {pipe_out}")
    return train_processed_df, test_processed_df


if __name__ == "__main__":
    run_preprocessing()