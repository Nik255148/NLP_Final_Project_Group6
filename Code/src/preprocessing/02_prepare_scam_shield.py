"""Prepare Scam Shield SMS for FinBuddy (conservative category-based mapping).

Place this script in Code/src/preprocessing/ and the original files in
Code/data/raw/scam_shield/: train.csv, val.csv, test.csv

Run from any directory:
    python src/preprocessing/02_prepare_scam_shield.py

Writes exactly one file: Code/data/processed/scam_shield_clean.csv
No train/validation/test split is created at this stage.
"""
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "raw"

# Load datasets
train_df = pd.read_csv(RAW_DIR / "train.csv")
val_df = pd.read_csv(RAW_DIR / "val.csv")
test_df = pd.read_csv(RAW_DIR / "test.csv")

# Merge all three datasets
df = pd.concat([train_df, val_df, test_df], ignore_index=True)

# Display dataset information
print("Merged dataset shape:", df.shape)
print("\nColumns:", df.columns.tolist())

# Display first 5 rows
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", 100)

print("\nFirst 5 rows:")
print(df.head())

# Step 2: Explore the merged dataset

# Check column names and data types
print("\nDataset information:")
df.info()

# Check original label distribution
print("\nLabel distribution:")
print(df["label"].value_counts(dropna=False))

# Check data sources
print("\nSource distribution:")
print(df["source"].value_counts(dropna=False))

# Check scam types
print("\nScam type distribution:")
print(df["scam_type"].value_counts(dropna=False).to_string())

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Step 3: Inspect examples from each scam type

# pd.set_option("display.max_colwidth", None)
#
# # Select scam messages only
# scam_df = df[df["label"] == "scam"]
#
# # Display 3 examples for each scam type
# for scam_type, group in scam_df.groupby("scam_type"):
#     print(f"\n{'=' * 80}")
#     print(f"Scam type: {scam_type}")
#     print(f"Total messages: {len(group)}")
#
#     for i, message in enumerate(group["text"].head(3), start=1):
#         print(f"\n{i}. {message}")


# Step 4: Map labels

# Standardize original labels and scam types
df["label"] = df["label"].str.strip().str.lower()
df["scam_type"] = df["scam_type"].str.strip().str.lower()

# Categories identified as phishing
phishing_types = [
    "credential_phishing",
    "otp_theft",
    "pin_theft",
    "seed_phrase_phishing",
    "identity_theft",
    "account_takeover",
    "it_impersonation",
]

# Convert safe to ham
df.loc[df["label"] == "safe", "label"] = "ham"

# Convert selected scam types to phishing
df.loc[
    (df["label"] == "scam")
    & (df["scam_type"].isin(phishing_types)),
    "label"
] = "phishing"

# Check results
print("\nUpdated label distribution:")
print(df["label"].value_counts())

print("\nPhishing categories:")
print(df.loc[df["label"] == "phishing", "scam_type"].value_counts())

print("\nTotal rows:", len(df))


# Step 5: Check duplicate messages and conflicting labels

# Normalize text for duplicate detection
df["text_normalized"] = (
    df["text"]
    .astype(str)
    .str.strip()
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
)

# Count exact duplicate messages
duplicate_count = df.duplicated(
    subset=["text_normalized"]
).sum()

# Find messages assigned to different labels
label_counts = df.groupby("text_normalized")["label"].nunique()

conflicting_texts = label_counts[label_counts > 1].index

conflicting_rows = df[
    df["text_normalized"].isin(conflicting_texts)
]

print("\nDuplicate rows:", duplicate_count)
print("Conflicting text groups:", len(conflicting_texts))
print("Rows with conflicting labels:", len(conflicting_rows))

print("\nExamples of conflicting labels:")
print(
    conflicting_rows[
        ["text", "label", "source", "scam_type"]
    ].head(10).to_string(index=False)
)


# Step 5: Check duplicate messages and conflicting labels

# Normalize text for duplicate detection
df["text_normalized"] = (
    df["text"]
    .astype(str)
    .str.strip()
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
)

# Count exact duplicate messages
duplicate_count = df.duplicated(
    subset=["text_normalized"]
).sum()

# Find messages assigned to different labels
label_counts = df.groupby("text_normalized")["label"].nunique()

conflicting_texts = label_counts[label_counts > 1].index

conflicting_rows = df[
    df["text_normalized"].isin(conflicting_texts)
]

print("\nDuplicate rows:", duplicate_count)
print("Conflicting text groups:", len(conflicting_texts))
print("Rows with conflicting labels:", len(conflicting_rows))

print("\nExamples of conflicting labels:")
print(
    conflicting_rows[
        ["text", "label", "source", "scam_type"]
    ].head(10).to_string(index=False)
)


# Step 6: Save cleaned Scam Shield dataset

PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Track synthetic messages
df["is_synthetic"] = df["source"].isin(
    ["synthetic", "synthetic_v2"]
)

# Keep only final columns
final_df = df[
    ["text", "label", "source", "scam_type", "is_synthetic"]
].copy()

# Save cleaned dataset
output_path = PROCESSED_DIR / "sms_scam_shield_clean.csv"

final_df.to_csv(output_path, index=False)

print("\nSaved to:", output_path)
print("Final shape:", final_df.shape)

print("\nFinal label distribution:")
print(final_df["label"].value_counts())

print("\nSynthetic distribution:")
print(final_df["is_synthetic"].value_counts())

