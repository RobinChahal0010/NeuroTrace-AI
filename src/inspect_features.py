from pathlib import Path

import pandas as pd
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent

FEATURE_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "eeg_features.csv"
)


# ============================================================
# LOAD
# ============================================================

df = pd.read_csv(FEATURE_FILE)

print("=" * 65)
print("             NEUROTRACE FEATURE AUDIT")
print("=" * 65)

print(f"\nRows       : {df.shape[0]}")
print(f"Features   : {df.shape[1]}")


# ============================================================
# DATA QUALITY
# ============================================================

print("\n" + "-" * 65)
print("DATA QUALITY")
print("-" * 65)

print(
    f"Missing values : {df.isna().sum().sum()}"
)

print(
    f"Duplicate rows : {df.duplicated().sum()}"
)


# ============================================================
# FEATURE TYPES
# ============================================================

feature_columns = [
    column
    for column in df.columns
    if column not in [
        "window",
        "start_time",
        "end_time"
    ]
]

print(
    f"\nNumerical ML features: {len(feature_columns)}"
)


# ============================================================
# CONSTANT FEATURES
# ============================================================

constant_features = [
    column
    for column in feature_columns
    if df[column].nunique() <= 1
]

print(
    f"Constant features: {len(constant_features)}"
)

if constant_features:
    for feature in constant_features:
        print(f"  - {feature}")


# ============================================================
# FEATURE STATISTICS
# ============================================================

print("\n" + "-" * 65)
print("FEATURE STATISTICS")
print("-" * 65)

stats = df[feature_columns].describe().T

stats["range"] = (
    stats["max"] - stats["min"]
)

print(
    stats[
        [
            "mean",
            "std",
            "min",
            "max",
            "range"
        ]
    ].round(6)
)


# ============================================================
# TEMPORAL OVERVIEW
# ============================================================

print("\n" + "-" * 65)
print("TEMPORAL WINDOWS")
print("-" * 65)

print(
    df[
        [
            "window",
            "start_time",
            "end_time"
        ]
    ].to_string(index=False)
)


# ============================================================
# SAVE AUDIT
# ============================================================

audit_file = (
    PROJECT_ROOT
    / "reports"
    / "feature_audit.csv"
)

audit_file.parent.mkdir(
    parents=True,
    exist_ok=True
)

stats.to_csv(audit_file)

print(f"\n✓ Audit saved to:")
print(audit_file)