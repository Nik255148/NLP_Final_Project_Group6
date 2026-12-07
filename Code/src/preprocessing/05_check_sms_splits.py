
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Load SMS datasets
datasets = {
    "Train": pd.read_csv(PROCESSED_DIR / "sms_train.csv"),
    "Validation": pd.read_csv(PROCESSED_DIR / "sms_validation.csv"),
    "Test": pd.read_csv(PROCESSED_DIR / "sms_test.csv")
}

# Check each split
for name, df in datasets.items():

    print(f"\n===== {name.upper()} DATASET =====")
    print(f"Total messages: {len(df):,}")

    # Label distribution
    print("\nLabel distribution:")
    print(df["label"].value_counts())

    # Convert synthetic status to readable categories
    synthetic_status = (
        df["is_synthetic"]
        .map({
            1.0: "Synthetic",
            0.0: "Non-synthetic"
        })
        .fillna("Unknown")
    )

    # Synthetic distribution
    print("\nSynthetic status distribution:")
    print(synthetic_status.value_counts())

    # Synthetic distribution by class
    print("\nSynthetic status by label:")
    print(
        pd.crosstab(
            df["label"],
            synthetic_status
        )
    )

    # Duplicate check
    print("\nDuplicate messages:")
    print(df["text"].duplicated().sum())

# Check overlap between datasets
train_texts = set(datasets["Train"]["text"])
val_texts = set(datasets["Validation"]["text"])
test_texts = set(datasets["Test"]["text"])

print("\n===== DATA LEAKAGE CHECK =====")

print("Train / Validation overlap:",
      len(train_texts & val_texts))

print("Train / Test overlap:",
      len(train_texts & test_texts))

print("Validation / Test overlap:",
      len(val_texts & test_texts))

assert train_texts.isdisjoint(val_texts)
assert train_texts.isdisjoint(test_texts)
assert val_texts.isdisjoint(test_texts)

print("\nAll checks passed!")
