
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

SEED = 42

BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Load the final cleaned SMS dataset
df = pd.read_csv(PROCESSED_DIR / "sms_merged_clean.csv")

# Verify data before splitting
assert df["text"].notna().all()
assert df["label"].notna().all()
assert df["text"].is_unique

# First split: 80% training, 20% temporary
train_df, temp_df = train_test_split(df,test_size=0.20,random_state=SEED,stratify=df["label"])

# Second split: 10% validation, 10% test
val_df, test_df = train_test_split(temp_df,test_size=0.50,random_state=SEED,stratify=temp_df["label"])

print("\n===== SMS DATA SPLIT =====")
print("Training:", train_df.shape)
print("Validation:", val_df.shape)
print("Test:", test_df.shape)

print("\nTraining label distribution:")
print(train_df["label"].value_counts())

print("\nValidation label distribution:")
print(val_df["label"].value_counts())

print("\nTest label distribution:")
print(test_df["label"].value_counts())

# Verify no text overlap between splits
train_texts = set(train_df["text"])
val_texts = set(val_df["text"])
test_texts = set(test_df["text"])

assert train_texts.isdisjoint(val_texts)
assert train_texts.isdisjoint(test_texts)
assert val_texts.isdisjoint(test_texts)

print("\nNo duplicate texts across splits: PASSED")


# Step 10: Save train, validation, and test separately

train_path = PROCESSED_DIR / "sms_train.csv"
val_path = PROCESSED_DIR / "sms_validation.csv"
test_path = PROCESSED_DIR / "sms_test.csv"

train_df.to_csv(train_path, index=False)
val_df.to_csv(val_path, index=False)
test_df.to_csv(test_path, index=False)

print("\n===== SAVED SMS DATASETS =====")
print(f"Training:   {train_path} ({len(train_df):,} rows)")
print(f"Validation: {val_path} ({len(val_df):,} rows)")
print(f"Test:       {test_path} ({len(test_df):,} rows)")

