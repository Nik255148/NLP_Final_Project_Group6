
import pandas as pd
from pathlib import Path

# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "processed"

FILES = {
    "train": "sms_train.csv",
    "validation": "sms_validation.csv",
    "test": "sms_test.csv"
}

SUSPICIOUS_PATTERNS = [
    "\ufffd",  # Unicode replacement character
    "Ã",       # Possible UTF-8 decoding issue
    "Â",       # Possible UTF-8 decoding issue
    "â€"      # Possible mojibake
]

# ============================================================
# 2. Clean text
# ============================================================

def clean_encoding(text):
    if pd.isna(text):
        return text

    return str(text).replace("\ufffd", " ")


# ============================================================
# 3. Load and check datasets
# ============================================================

cleaned_datasets = {}

for split_name, filename in FILES.items():

    file_path = DATA_DIR / filename

    print(f"\n===== {filename} =====")

    try:
        df = pd.read_csv(file_path, encoding="utf-8")
        print("UTF-8 decoding: PASSED")

    except UnicodeDecodeError as error:
        print(f"UTF-8 decoding: FAILED - {error}")
        continue

    original_count = len(df)

    # Detect suspicious encoding patterns
    text_series = df["text"].fillna("").astype(str)

    suspicious_mask = text_series.apply(
        lambda text: any(
            pattern in text
            for pattern in SUSPICIOUS_PATTERNS
        )
    )

    print(f"Total messages: {original_count:,}")
    print(f"Potential encoding issues: {suspicious_mask.sum():,}")

    # Clean text
    df["text"] = df["text"].apply(clean_encoding)

    # Check remaining replacement characters
    remaining = df["text"].fillna("").str.contains(
        "\ufffd", regex=False
    ).sum()

    print(f"Remaining replacement characters: {remaining:,}")

    # Check empty messages
    empty_count = (
        df["text"].isna()
        | df["text"].fillna("").eq("")
    ).sum()

    print(f"Empty messages after cleaning: {empty_count:,}")

    # Check duplicate messages
    duplicate_count = df["text"].duplicated().sum()

    print(f"Duplicate texts after cleaning: {duplicate_count:,}")

    cleaned_datasets[split_name] = df


# ============================================================
# 4. Check overlap between cleaned splits
# ============================================================

print("\n===== CROSS-SPLIT DUPLICATE CHECK =====")

if len(cleaned_datasets) == len(FILES):

    train_texts = set(cleaned_datasets["train"]["text"].dropna())
    val_texts = set(cleaned_datasets["validation"]["text"].dropna())
    test_texts = set(cleaned_datasets["test"]["text"].dropna())

    train_val = len(train_texts & val_texts)
    train_test = len(train_texts & test_texts)
    val_test = len(val_texts & test_texts)

    print(f"Train vs Validation: {train_val}")
    print(f"Train vs Test: {train_test}")
    print(f"Validation vs Test: {val_test}")

    # ========================================================
    # 5. Save cleaned datasets
    # ========================================================

    if (
        train_val == 0
        and train_test == 0
        and val_test == 0
        and all(
            not df["text"].isna().any()
            and not df["text"].eq("").any()
            and not df["text"].duplicated().any()
            for df in cleaned_datasets.values()
        )
    ):

        print("\n===== SAVING CLEANED DATASETS =====")

        for split_name, df in cleaned_datasets.items():

            output_path = (
                DATA_DIR / f"sms_{split_name}_encoding_clean.csv"
            )

            df.to_csv(
                output_path,
                index=False,
                encoding="utf-8"
            )

            print(f"Saved: {output_path.name}")

    else:
        print(
            "\nWARNING: Empty texts or duplicates detected."
            "\nCleaned datasets were NOT saved."
        )

else:
    print("\nWARNING: Not all datasets could be loaded.")

print("\nEncoding cleaning completed.")
