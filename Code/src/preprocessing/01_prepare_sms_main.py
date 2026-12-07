"""FinBuddy: clean Dataset_5971.csv before combining with Scam Shield.

Run from anywhere: python 01_prepare_sms_main.py
Input: Code/data/raw/Dataset_5971.csv
Output: Code/data/processed/sms_main_clean.csv

To support running this downloaded script directly, it searches for Code/data/raw
relative to the script and current working directory.
"""
from pathlib import Path
import pandas as pd

SEED = 42  # Reserved for later splitting; no split is done here.
VALID_LABELS = {"ham", "spam", "phishing"}
# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "raw"


def main():
    #code_dir = find_code_dir()
    #source = code_dir / "data" / "raw" / "Dataset_5971.csv"
    #output = code_dir / "data" / "processed"
    #output.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_DIR / "Dataset_5971.csv")

    #df = pd.read_csv(source, encoding="utf-8-sig", dtype="string")
    original_count = len(df)
    df.columns = df.columns.str.strip().str.lower()
    required = {"label", "text"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {required - set(df.columns)}")

    df["label"] = df["label"].str.strip().str.lower().replace({"smishing": "phishing"})
    df["text"] = df["text"].str.strip()
    missing = df["text"].isna() | df["text"].eq("").fillna(True)
    missing_labels = df["label"].isna() | ~df["label"].isin(VALID_LABELS)
    invalid = df.loc[missing | missing_labels].copy()
    df = df.loc[~(missing | missing_labels)].copy()

    # Exact text matching (after trimming outer whitespace), not fuzzy matching.
    # All rows of a conflicting-text group are quarantined, never arbitrarily relabeled.
    conflicts_count = df.groupby("text")["label"].nunique(dropna=False)
    conflicting_texts = conflicts_count[conflicts_count > 1].index
    conflicts = df[df["text"].isin(conflicting_texts)].copy()
    df = df[~df["text"].isin(conflicting_texts)].copy()

    duplicate_mask = df.duplicated(subset=["text"], keep="first")
    duplicate_rows = df.loc[duplicate_mask].copy()
    df = df.loc[~duplicate_mask].copy().reset_index(drop=True)

    # Preserve original columns and add provenance for later merging.
    PROCESSED_DIR = BASE_DIR / "data" / "processed"
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df["source"] = "Dataset_5971"
    #df["label_status"] = "original_label"
    # Do not assume real-world provenance is verified solely from the filename.
    df["is_synthetic"] = pd.NA
    assert df["text"].is_unique
    assert df["label"].isin(VALID_LABELS).all()

    output_path = PROCESSED_DIR / "sms_main_clean.csv"

    df.to_csv(output_path, index=False)
    #destination = output / "sms_main_clean.csv"
    #df.to_csv(destination, index=False, encoding="utf-8-sig")

    print(f"Original rows: {original_count:,}")
    print(f"Invalid/empty rows removed: {len(invalid):,}")
    print(f"Conflicting text groups: {len(conflicting_texts):,}")
    print(f"Rows excluded due to conflicts: {len(conflicts):,}")
    print(f"Same-label duplicate rows removed: {len(duplicate_rows):,}")
    print(f"Final rows: {len(df):,}")
    print("\nFinal label distribution:")
    print(df["label"].value_counts().to_string())
    print(f"\nSaved: {output_path}")




if __name__ == "__main__":
    main()

#%%
