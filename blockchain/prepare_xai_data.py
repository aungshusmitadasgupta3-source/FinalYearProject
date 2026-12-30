"""Safely regenerate missing gitignored train_processed.csv using existing preprocessor.joblib.

Mandatory safety checks:
- NEVER refits or overwrites dataset/processed/preprocessor.joblib.
- NEVER overwrites dataset/processed/test_processed.csv.
- Verifies that transforming raw KDDTest+.csv with the existing preprocessor matches
  the existing test_processed.csv columns and values within floating-point tolerance.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from preprocessing.preprocess import CATEGORICAL_COLS, COLUMNS, clean_and_map_labels, load_raw_nslkdd


def regenerate_train_processed() -> Path:
    processed_dir = REPO_ROOT / "dataset" / "processed"
    train_raw_path = REPO_ROOT / "dataset" / "KDDTrain+.csv"
    test_raw_path = REPO_ROOT / "dataset" / "KDDTest+.csv"
    preprocessor_path = processed_dir / "preprocessor.joblib"
    test_processed_path = processed_dir / "test_processed.csv"
    train_out_path = processed_dir / "train_processed.csv"

    if train_out_path.is_file():
        print(f"[INFO] {train_out_path} already exists; leaving untouched.")
        return train_out_path

    preprocessor = joblib.load(preprocessor_path)
    feature_cols = [c for c in COLUMNS[:-2]]
    encoded_cat_names = preprocessor.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_COLS)
    numerical_cols = [c for c in feature_cols if c not in CATEGORICAL_COLS]
    all_feature_names = numerical_cols + list(encoded_cat_names)

    # Verify preprocessor matches existing test_processed.csv exactly
    existing_test = pd.read_csv(test_processed_path)
    test_df = clean_and_map_labels(load_raw_nslkdd(str(test_raw_path)), "KDDTest+")
    X_test_check = preprocessor.transform(test_df[feature_cols])
    expected_cols = all_feature_names + ["target", "attack_category"]
    if list(existing_test.columns) != expected_cols:
        raise RuntimeError("Feature column mismatch between preprocessor.joblib and test_processed.csv!")
    if len(existing_test) != len(test_df):
        raise RuntimeError(f"Row count mismatch on test set: existing={len(existing_test)}, recomputed={len(test_df)}")
    max_diff = float(np.max(np.abs(existing_test[all_feature_names].values - X_test_check)))
    if max_diff > 1e-5:
        raise RuntimeError(f"Transformed test features differ from test_processed.csv (max_diff={max_diff})")
    print(f"[OK] Verified preprocessor.joblib matches test_processed.csv (max_diff={max_diff:.2e}, rows={len(test_df)}, features={len(all_feature_names)})")

    # Transform training set using the existing fitted preprocessor (no refitting!)
    train_df = clean_and_map_labels(load_raw_nslkdd(str(train_raw_path)), "KDDTrain+")
    X_train_processed = preprocessor.transform(train_df[feature_cols])
    train_out = pd.DataFrame(X_train_processed, columns=all_feature_names)
    train_out["target"] = train_df["target"].values
    train_out["attack_category"] = train_df["attack_category"].values
    train_out.to_csv(train_out_path, index=False)
    print(f"[OK] Regenerated {train_out_path} ({len(train_out)} rows, {len(all_feature_names)} features)")
    return train_out_path


if __name__ == "__main__":
    regenerate_train_processed()
