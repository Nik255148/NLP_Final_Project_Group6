"""Read-only quality checks for the three cleaned FinBuddy datasets.

Run from any working directory:
    python Code/src/preprocessing/04_validate_datasets.py
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = CODE_DIR / "data" / "processed"
FILES = {
    "SMS": "sms_final.csv",
    "SmishTank": "smishtank_cleaned.csv",
    "Email": "email_multiclass.csv",
}
VALID_EMAIL_LABELS = {"ham", "spam", "phishing", "financial_scam"}
VALID_SMS_LABELS = {"ham", "spam", "smishing"}


def normalized_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().casefold()


def choose_text_column(df: pd.DataFrame, dataset: str) -> str | None:
    # The email pipeline uses 'body'; SMS pipelines may use 'text' or 'message'.
    candidates = ("body", "text", "message", "sms", "message_text", "content") if dataset == "Email" else (
        "text", "message", "sms", "message_text", "body", "content"
    )
    cols = {str(col).strip().casefold(): col for col in df.columns}
    return next((cols[c] for c in candidates if c in cols), None)


def distribution(series: pd.Series) -> None:
    counts = series.fillna("<MISSING>").astype(str).value_counts(dropna=False)
    n = len(series)
    for label, count in counts.items():
        print(f"  {label}: {count:,} ({count / n:.2%})")


def validate(name: str, filename: str) -> tuple[pd.DataFrame, str] | None:
    path = PROCESSED_DIR / filename
    print("\n" + "=" * 70)
    print(f"{name}: {path}")
    if not path.is_file():
        print("ERROR: File not found. Check PROCESSED_DIR.")
        return None
    try:
        df = pd.read_csv(path, dtype="string", encoding="utf-8-sig", low_memory=False)
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        print(f"ERROR: Could not read CSV: {exc}")
        return None

    print(f"Rows: {len(df):,} | Columns: {list(df.columns)}")
    if df.empty:
        print("WARNING: Dataset is empty")
        return None

    text_col = choose_text_column(df, name)
    if text_col is None:
        print("ERROR: No recognized text column; adjust choose_text_column().")
        return None

    texts = df[text_col].map(normalized_text)
    empty = int((texts == "").sum())
    print(f"Text column: {text_col} | Empty/blank text: {empty:,}")
    print(f"Duplicate text rows (beyond first): {int(texts.duplicated().sum()):,}")

    if "label" in df.columns:
        print("Label distribution:")
        distribution(df["label"])
        missing_labels = int(df["label"].isna().sum() + df["label"].fillna("").str.strip().eq("").sum() - df["label"].isna().sum())
        print(f"Missing/blank labels: {missing_labels:,}")
        allowed = VALID_EMAIL_LABELS if name == "Email" else VALID_SMS_LABELS if name == "SMS" else None
        if allowed:
            observed = set(df["label"].dropna().str.strip().str.casefold().unique()) - {""}
            unexpected = observed - allowed
            print(f"Unexpected labels: {sorted(unexpected) if unexpected else 'None'}")
        labeled = pd.DataFrame({"text": texts, "label": df["label"].fillna("").str.strip().str.casefold()})
        labeled = labeled[(labeled["text"] != "") & (labeled["label"] != "")]
        conflicts = int((labeled.groupby("text")["label"].nunique() > 1).sum())
        print(f"Conflicting-label normalized text groups: {conflicts:,}")
    else:
        print("No 'label' column: cannot validate classification labels.")

    if name == "SmishTank":
        possible = [c for c in df.columns if str(c).casefold() in ("category", "original_category", "scam_type", "type")]
        for col in possible:
            print(f"SmishTank topic distribution ({col}; not verified target labels):")
            distribution(df[col])
        if "label_status" in df.columns:
            print("Label review status:")
            distribution(df["label_status"])
    if name == "Email":
        for col in ("source_dataset", "label_status"):
            if col in df.columns:
                print(f"{col} distribution:")
                distribution(df[col])
        if "source_dataset" in df.columns and "label" in df.columns:
            print("Email source x label counts:")
            print(pd.crosstab(df["source_dataset"].fillna("<MISSING>"), df["label"].fillna("<MISSING>")).to_string())
            print("NOTE: Strong source-label association can inflate random-split scores.")

    return df, text_col


def main() -> None:
    print("FinBuddy: READ-ONLY validation of cleaned datasets")
    print(f"Processed data directory: {PROCESSED_DIR}")
    seen: dict[str, set[str]] = {}
    for name, filename in FILES.items():
        result = validate(name, filename)
        if result is None:
            continue
        df, text_col = result
        seen[name] = set(df[text_col].map(normalized_text)) - {""}

    print("\n" + "=" * 70)
    print("Cross-dataset exact normalized text overlap")
    names = list(seen)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            print(f"{left} vs {right}: {len(seen[left] & seen[right]):,} shared messages")
    print("\nNOTE: This script checks exact normalized duplicates only, not near-duplicates.")
    print("NOTE: Counts and source patterns cannot independently verify label correctness.")
    print("Validation finished. No files were modified.")


if __name__ == "__main__":
    main()
