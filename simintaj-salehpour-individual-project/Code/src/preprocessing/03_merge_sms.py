
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Load cleaned SMS datasets
sms_main = pd.read_csv(
    PROCESSED_DIR / "sms_main_clean.csv"
)

scam_shield = pd.read_csv(
    PROCESSED_DIR / "sms_scam_shield_clean.csv"
)

# Inspect shapes
print("SMS Main shape:", sms_main.shape)
print("Scam Shield shape:", scam_shield.shape)

# Inspect columns
print("\nSMS Main columns:")
print(sms_main.columns.tolist())

print("\nScam Shield columns:")
print(scam_shield.columns.tolist())

# Inspect label distributions
print("\nSMS Main labels:")
print(sms_main["label"].value_counts())

print("\nScam Shield labels:")
print(scam_shield["label"].value_counts())


# Standardize columns
COLUMNS = [
    "text",
    "label",
    "source",
    "scam_type",
    "is_synthetic"
]

sms_main = sms_main.reindex(columns=COLUMNS)
scam_shield = scam_shield.reindex(columns=COLUMNS)

# Combine both datasets
sms_combined = pd.concat(
    [sms_main, scam_shield],
    ignore_index=True
)

print("\n===== COMBINED SMS DATASET =====")
print("Combined shape:", sms_combined.shape)

print("\nCombined label distribution:")
print(sms_combined["label"].value_counts())

print("\nMissing values:")
print(sms_combined.isna().sum())

print("\nSource distribution:")
print(sms_combined["source"].value_counts())


# Step 3: Check duplicates and conflicting labels

# Identify texts assigned more than one label
label_counts = sms_combined.groupby("text")["label"].nunique()
conflicting_texts = label_counts[label_counts > 1].index

conflicts = sms_combined[
    sms_combined["text"].isin(conflicting_texts)
].sort_values("text")

print("\n===== CONFLICTING LABELS =====")
print("Conflicting text groups:", len(conflicting_texts))
print("Rows involved in conflicts:", len(conflicts))

if not conflicts.empty:
    print(
        conflicts[
            ["text", "label", "source"]
        ].head(30).to_string(index=False)
    )

# Check exact text duplicates
duplicate_mask = sms_combined.duplicated(
    subset=["text"],
    keep="first"
)

print("\n===== DUPLICATE MESSAGES =====")
print("Duplicate rows:", duplicate_mask.sum())

# Check duplicates shared across different sources
source_counts = sms_combined.groupby("text")["source"].nunique()
shared_texts = source_counts[source_counts > 1].index

print(
    "Messages appearing in multiple sources:",
    len(shared_texts)
)


# Step 4: Verify cross-dataset duplicates

duplicate_rows = sms_combined[
    sms_combined.duplicated(subset=["text"], keep=False)
].copy()

# Count repeated texts
text_counts = sms_combined["text"].value_counts()

print("\n===== DUPLICATE VERIFICATION =====")

print("Unique repeated texts:", (text_counts > 1).sum())

print("Total rows involved in duplicates:", len(duplicate_rows))

print("Extra duplicate rows:", len(sms_combined) - sms_combined["text"].nunique())

print("\nNumber of occurrences per repeated text:")
print(text_counts[text_counts > 1].value_counts().sort_index())

print("\nSample duplicate messages:")
print(
    duplicate_rows[
        ["text", "label", "source"]
    ].sort_values("text").head(20).to_string(index=False)
)


# Step 5: Remove conflicting labels
sms_clean = sms_combined[
    ~sms_combined["text"].isin(conflicting_texts)
].copy()

print("\nRows after removing conflicts:", len(sms_clean))

# Remove duplicate messages with matching labels
sms_clean = sms_clean.drop_duplicates(
    subset=["text"],
    keep="first"
).reset_index(drop=True)

print("Rows after removing duplicates:", len(sms_clean))

print("\nFinal label distribution:")
print(sms_clean["label"].value_counts())

print("\nRemaining duplicate texts:")
print(sms_clean.duplicated(subset=["text"]).sum())

print("\nRemaining conflicting texts:")
print(
    (sms_clean.groupby("text")["label"].nunique() > 1).sum()
)

# Step 6: Check metadata in duplicate records

same_label_overlaps = sms_combined[
    sms_combined["text"].isin(shared_texts)
    & ~sms_combined["text"].isin(conflicting_texts)
].copy()

metadata_available = same_label_overlaps[
    (same_label_overlaps["source"] != "Dataset_5971")
    & (
        same_label_overlaps["scam_type"].notna()
        | same_label_overlaps["is_synthetic"].notna()
    )
]

print("\n===== METADATA CHECK =====")
print("Non-conflicting overlapping texts:",
      same_label_overlaps["text"].nunique())

print("Scam Shield records with available metadata:",
      len(metadata_available))

print("Records with scam_type:",
      metadata_available["scam_type"].notna().sum())

print("Records with is_synthetic:",
      metadata_available["is_synthetic"].notna().sum())


# Step 7: Preserve synthetic metadata from Scam Shield

scam_shield_metadata = sms_combined[
    sms_combined["source"] != "Dataset_5971"
][["text", "is_synthetic"]].drop_duplicates(subset=["text"])

# Match metadata using message text
synthetic_lookup = scam_shield_metadata.set_index("text")["is_synthetic"]

# Fill missing synthetic status in the cleaned dataset
missing_before = sms_clean["is_synthetic"].isna().sum()

sms_clean["is_synthetic"] = sms_clean["is_synthetic"].fillna(
    sms_clean["text"].map(synthetic_lookup)
)

missing_after = sms_clean["is_synthetic"].isna().sum()

print("\n===== METADATA PRESERVATION =====")
print("Missing before:", missing_before)
print("Missing after:", missing_after)
print("Values recovered:", missing_before - missing_after)

print("\nSynthetic status distribution:")
print(sms_clean["is_synthetic"].value_counts(dropna=False))


# Step 8: Validate and save merged SMS dataset

assert len(sms_clean) == 25640
assert sms_clean["text"].is_unique
assert sms_clean["label"].isin(
    ["ham", "spam", "phishing", "scam"]
).all()

output_path = PROCESSED_DIR / "sms_merged_clean.csv"

sms_clean.to_csv(output_path, index=False)

print("\n===== FINAL MERGED SMS DATASET =====")
print("Final shape:", sms_clean.shape)
print("Unique messages:", sms_clean["text"].nunique())
print("Label distribution:")
print(sms_clean["label"].value_counts())
print("\nSaved to:", output_path)







